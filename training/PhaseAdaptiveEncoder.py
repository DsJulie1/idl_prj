# -*- coding: utf-8 -*-
"""
Phase-adaptive spatial encoders for ICTs (mid-term report, Sec. 3.4, Table 2, Eqs. 3-4).

HumanEgo projects every ICT with ONE shared affine map  h = W x + b  (FlowMatchingModel.state_proj).
We split the token into an ungated type/grasp part x^{tg} and pose blocks B_k (reference pose,
hand-in-entity pose(s)) and re-weight the blocks:

    linear  (B0)  h = W_tg x_tg + sum_j W_j x_j + b                         (= the baseline)
    static  (S)   h = W_tg x_tg + sum_j alpha_{type,j} W_j x_j + b           alpha = 2 sigmoid(s), learned, no conditioning
    gate    (G)   alpha_{t,k} = 2 sigmoid(f_phi([e_c || e_t^L || e_t^R || e_type]))           (Eq. 3)
    attn    (A)   a_{t,k,j} = softmax_j(q^T W_K(u_j + r_j) / sqrt d),  h = W_tg x_tg + |B| sum_j a_j u_j + b   (Eq. 4)
    phase_token (B2)  baseline projection + one extra context token carrying the task/phase embedding
                      (phase information WITHOUT weighting; built in FlowMatchingModel)

W_tg and W_j are column slices of the SAME `state_proj` Linear, and every adaptive part is
initialised so that the encoder starts as exactly the baseline (alpha = 1, uniform attention x |B|).
That keeps the parameter names of the released checkpoints and makes every variant a strict
extension of B0. Gate / attention values are cached in `last_weights` for diagnostics only; they
are not interpreted as causal feature importance (report, Sec. 6).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

SPATIAL_ENCODERS = ("linear", "static", "gate", "attn", "phase_token")
N_TYPES = 5   # TYPE_PAD, HAND_L, HAND_R, OBJ_ANCHOR, OBJ_OTHER


def ict_groups(ict_dim: int) -> Tuple[List[int], List[Tuple[int, int]], List[str]]:
    """Index layout of an ICT: [type(1) | pose_in_ref(9) | hand-in-entity 9 or 18 | grasp flag(1)]."""
    if ict_dim == 20:
        return [0, 19], [(1, 10), (10, 19)], ["ref", "hand_rel"]
    if ict_dim == 29:
        return [0, 28], [(1, 10), (10, 19), (19, 28)], ["ref", "lh_rel", "rh_rel"]
    raise ValueError(f"unsupported ict_dim {ict_dim}")


class ConditionEmbedding(nn.Module):
    """Task / per-arm phase embeddings shared by the gate, attention and phase-token variants."""

    def __init__(self, n_phases: int, n_phase_slots: int, n_tasks: int, cond_dim: int,
                 cond_on_phase: bool = True, cond_on_task: bool = False):
        super().__init__()
        self.n_phase_slots = n_phase_slots
        self.cond_on_phase = cond_on_phase
        self.cond_on_task = cond_on_task
        self.phase_emb = nn.Embedding(n_phases, cond_dim) if cond_on_phase else None
        self.task_emb = nn.Embedding(max(1, n_tasks), cond_dim) if cond_on_task else None
        self.out_dim = cond_dim * ((n_phase_slots if cond_on_phase else 0) + (1 if cond_on_task else 0))

    def forward(self, B: int, device, x_phase: Optional[torch.Tensor], x_task: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        parts = []
        if self.cond_on_task:
            xt = x_task if x_task is not None else torch.zeros(B, dtype=torch.long, device=device)
            parts.append(self.task_emb(xt.view(B).long()))
        if self.cond_on_phase:
            if x_phase is None:      # no estimate available -> UNKNOWN (0) for every arm
                xp = torch.zeros(B, self.n_phase_slots, dtype=torch.long, device=device)
            else:
                xp = x_phase.long().view(B, -1)
                if xp.size(1) != self.n_phase_slots:
                    raise ValueError(f"x_phase has {xp.size(1)} slots, model expects {self.n_phase_slots}")
            parts.append(self.phase_emb(xp).flatten(1))
        return torch.cat(parts, dim=-1) if parts else None


class CueWeightingEncoder(nn.Module):
    """Static / gate / attention re-weighting of ICT pose blocks around a shared Linear `proj`."""

    def __init__(self, mode: str, ict_dim: int, dim: int, cond: Optional[ConditionEmbedding],
                 cond_dim: int = 32, gate_hidden: int = 128, attn_dim: int = 64):
        super().__init__()
        assert mode in ("static", "gate", "attn"), mode
        self.mode = mode
        self.tg_idx, self.blocks, self.block_names = ict_groups(ict_dim)
        J = len(self.blocks)
        self.n_blocks = J
        self.cond = cond
        self.type_emb = nn.Embedding(N_TYPES, cond_dim) if mode in ("gate", "attn") else None
        in_dim = (cond.out_dim if cond is not None else 0) + cond_dim
        self.last_weights: Optional[torch.Tensor] = None

        if mode == "static":
            self.static_logits = nn.Parameter(torch.zeros(N_TYPES, J))           # alpha = 2 sigmoid(0) = 1
        elif mode == "gate":
            self.gate = nn.Sequential(nn.Linear(in_dim, gate_hidden), nn.SiLU(), nn.Linear(gate_hidden, J))
            nn.init.zeros_(self.gate[-1].weight)                                  # alpha = 1 at init
            nn.init.zeros_(self.gate[-1].bias)
        else:  # attn
            self.attn_dim = attn_dim
            self.W_q = nn.Linear(in_dim, attn_dim)
            nn.init.zeros_(self.W_q.weight)                                       # q = 0 -> uniform attention
            nn.init.zeros_(self.W_q.bias)
            self.W_k = nn.Linear(dim, attn_dim)
            self.group_id = nn.Parameter(torch.randn(J, dim) * 0.02)              # r_j

    def forward(self, x_ict: torch.Tensor, proj: nn.Linear, x_phase: Optional[torch.Tensor] = None,
                x_task: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x_ict.shape
        W, b = proj.weight, proj.bias                                              # (D, ict_dim), (D,)
        tg = x_ict[..., self.tg_idx] @ W[:, self.tg_idx].t()                       # (B, N, D)
        u = torch.stack([x_ict[..., s:e] @ W[:, s:e].t() for (s, e) in self.blocks], dim=2)   # (B, N, J, D)
        types = x_ict[..., 0].round().long().clamp(0, N_TYPES - 1)                # (B, N)

        if self.mode == "static":
            alpha = 2.0 * torch.sigmoid(self.static_logits[types])                 # (B, N, J)
            self.last_weights = alpha.detach()
            return (tg + (alpha.unsqueeze(-1) * u).sum(2) + b).to(tg.dtype)

        c = self.cond(B, x_ict.device, x_phase, x_task) if self.cond is not None else None
        e_type = self.type_emb(types)                                              # (B, N, c)
        z = e_type if c is None else torch.cat([c.unsqueeze(1).expand(B, N, c.size(-1)), e_type], dim=-1)

        if self.mode == "gate":
            alpha = 2.0 * torch.sigmoid(self.gate(z))                              # (B, N, J)
            self.last_weights = alpha.detach()
            return (tg + (alpha.unsqueeze(-1) * u).sum(2) + b).to(tg.dtype)

        q = self.W_q(z)                                                            # (B, N, d)
        k = self.W_k(u + self.group_id.view(1, 1, self.n_blocks, -1))              # (B, N, J, d)
        logits = (k * q.unsqueeze(2)).sum(-1) / math.sqrt(self.attn_dim)           # (B, N, J)
        a = torch.softmax(logits.float(), dim=-1).to(u.dtype)
        self.last_weights = a.detach()
        return (tg + self.n_blocks * (a.unsqueeze(-1) * u).sum(2) + b).to(tg.dtype)
