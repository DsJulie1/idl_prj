"""Cue-attention ICT encoders (IDL Group 47) -- replaces the linear `state_proj`.

ICT token = [TypeID(1) | Pose_in_Ref(9) | HandL_in_This(9) | (HandR_in_This(9)) | Flag(1)]

Split into cue components B = {pose, hand} (single-hand, 20-d) or {pose, hand_L, hand_R}
(bimanual, 29-d). Type tau and flag g are NOT attended (no phase leak via the constant
object flag g = -1):

    v_k = W_k x_k                         per-component value projection
    s_k = <q, W_key v_k + e_k> / sqrt(d)  per head
    a   = softmax_k(s)
    h   = W_tg [tau, g] + |B| * sum_k a_k v_k

The two variants differ ONLY in where the query comes from:

  mode="task_phase"  (proposal candidate A)   q = W_q [e_task | e_phase | e_type]
                     explicit manipulation phase from the grasp timeline (training labels;
                     online latching state in sim), phase dropout -> UNKNOWN.
  mode="content"     (content-driven)         q = MLP [e_task | e_type | x_tok | x_hand]
                     no phase input; x_tok is the token's own cues and x_hand the current
                     hand token (pose + grasp flag), so the model infers "what moment it is"
                     from the state itself.

W_q's last layer is zero-initialised: at init a is uniform and h = W_tg[tau,g] + sum_k W_k x_k,
i.e. a plain linear projection of the ICT (same function class as the baseline state_proj).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from training.PhaseLabels import TASKS, PHASES, PHASE_UNKNOWN, TOKEN_TYPES

N_TYPE_IDS = 5  # 0 pad, 1/2 hand, 3 anchor, 4 other


class CueAttention(nn.Module):
    def __init__(self, ict_dim: int, out_dim: int, mode: str = "content", n_heads: int = 4,
                 embed_dim: int = 64, phase_dropout: float = 0.1):
        super().__init__()
        assert mode in ("task_phase", "content"), mode
        assert ict_dim in (20, 29), ict_dim
        assert out_dim % n_heads == 0
        self.mode, self.n_heads, self.out_dim = mode, n_heads, out_dim
        self.head_dim = out_dim // n_heads
        self.phase_dropout = phase_dropout
        if ict_dim == 20:
            self.comp_slices = [(1, 10), (10, 19)]
            self.cue_names: List[str] = ["pose", "hand"]
        else:
            self.comp_slices = [(1, 10), (10, 19), (19, 28)]
            self.cue_names = ["pose", "hand_L", "hand_R"]
        K = len(self.comp_slices)
        self.value = nn.ModuleList([nn.Linear(b - a, out_dim) for a, b in self.comp_slices])
        self.key = nn.Linear(out_dim, out_dim)
        self.comp_emb = nn.Parameter(torch.randn(K, out_dim) * 0.02)
        self.tg_proj = nn.Linear(2, out_dim)          # [TypeID, Flag], never attended

        self.task_emb = nn.Embedding(len(TASKS), embed_dim)
        self.type_emb = nn.Embedding(N_TYPE_IDS, embed_dim)
        if mode == "task_phase":
            self.phase_emb = nn.Embedding(len(PHASES) + 1, embed_dim)
            q_in = 3 * embed_dim
            self.q_net = nn.Linear(q_in, out_dim)
            last = self.q_net
        else:
            self.phase_emb = None
            q_in = 2 * embed_dim + 2 * (ict_dim - 1)   # own cues+flag, hand token cues+flag
            self.q_norm = nn.LayerNorm(2 * (ict_dim - 1))
            self.q_net = nn.Sequential(nn.Linear(q_in, out_dim), nn.Mish(), nn.Linear(out_dim, out_dim))
            last = self.q_net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x_ict: torch.Tensor, ict_mask: torch.Tensor, task_id: Optional[torch.Tensor],
                phase_id: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        B, T, D = x_ict.shape
        dev = x_ict.device
        if task_id is None:
            task_id = torch.zeros(B, dtype=torch.long, device=dev)
        task_id = task_id.view(-1).long()
        tid = x_ict[..., 0].round().long().clamp(0, N_TYPE_IDS - 1)        # (B,T)
        e_type = self.type_emb(tid)                                           # (B,T,E)
        e_task = self.task_emb(task_id)[:, None].expand(-1, T, -1)

        if self.mode == "task_phase":
            if phase_id is None:
                phase_id = torch.full_like(task_id, PHASE_UNKNOWN)
            phase_id = phase_id.view(-1).long()
            if self.training and self.phase_dropout > 0:
                drop = torch.rand(phase_id.shape, device=dev) < self.phase_dropout
                phase_id = torch.where(drop, torch.full_like(phase_id, PHASE_UNKNOWN), phase_id)
            e_ph = self.phase_emb(phase_id)[:, None].expand(-1, T, -1)
            q = self.q_net(torch.cat([e_task, e_ph, e_type], -1))
        else:
            is_hand = ((tid == 1) | (tid == 2)) & ict_mask.bool()
            first = is_hand.float().argmax(dim=1)                             # first hand token
            hand = x_ict[torch.arange(B, device=dev), first, 1:]              # (B,D-1)
            hand = hand * is_hand.any(1, keepdim=True).float()
            feats = torch.cat([x_ict[..., 1:], hand[:, None].expand(-1, T, -1)], -1)
            q = self.q_net(torch.cat([e_task, e_type, self.q_norm(feats)], -1))

        v = torch.stack([proj(x_ict[..., a:b]) for proj, (a, b) in zip(self.value, self.comp_slices)], 2)  # (B,T,K,C)
        k = self.key(v) + self.comp_emb                                                                   # (B,T,K,C)
        H, hd = self.n_heads, self.head_dim
        K = v.size(2)
        qh = q.view(B, T, 1, H, hd)
        kh = k.view(B, T, K, H, hd)
        a = torch.softmax((qh * kh).sum(-1) / math.sqrt(hd), dim=2)           # (B,T,K,H)
        vh = v.view(B, T, K, H, hd)
        mix = (a.unsqueeze(-1) * vh).sum(2).reshape(B, T, -1) * K             # |B| * sum_k a_k v_k
        h = self.tg_proj(torch.stack([x_ict[..., 0], x_ict[..., -1]], -1)) + mix

        # per-sample mean attention per (token type, component), averaged over heads, for logging
        a_m = a.mean(-1)                                                      # (B,T,K)
        ttype = torch.where(tid >= 4, 2, torch.where(tid == 3, 1, 0))
        w = torch.nn.functional.one_hot(ttype, len(TOKEN_TYPES)).float() * ict_mask.float().unsqueeze(-1)  # (B,T,3)
        stats = torch.einsum("btn,btk->bnk", w, a_m.float()) / w.sum(1).clamp(min=1).unsqueeze(-1)
        return {"tokens": h, "attn": stats}
