"""Policies. All share HumanEgo's flow-matching decoder (D=384, 6 pre-norm layers, 8 heads, mean-pooled done head).

variant        token projection                          phase use
  plain        fixed linear (HumanEgo; B0 / B1)           -
  ptoken       fixed linear + 2 phase tokens in context   information only (B2)
  gate_static  learned per-type block gates               - (S)
  gate_task    gates from (task, type)                    - (T)
  gate_phase   gates from (task, phase_L, phase_R, type)  ours, report Sec. 3 (P)
  ifpoe        plain projection, per-frame expert streams + precision-weighted product of experts (new method)
  ifpoe_uni    same streams, uniform fusion (ablation)
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from .phases import N_PHASE
from .data import inv, o6d

ICT, ACT, K_H = 29, 20, 50


class SinEmb(nn.Module):
    def __init__(self, d): super().__init__(); self.d = d
    def forward(self, x):
        h = self.d // 2
        e = torch.exp(torch.arange(h, device=x.device) * -(math.log(10000) / (h - 1)))
        e = x * 1000.0 * e[None]
        return torch.cat([e.sin(), e.cos()], -1)


class Attn(nn.Module):
    def __init__(self, d, h, p):
        super().__init__(); self.h, self.p = h, p
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
    def forward(self, x, c, mask=None):
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(c).view(B, c.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.o(y.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, h, r, p):
        super().__init__()
        self.sa, self.ca = Attn(d, h, p), Attn(d, h, p)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * r)), nn.GELU(), nn.Dropout(p), nn.Linear(int(d * r), d), nn.Dropout(p))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
    def forward(self, q, c, mask):
        h = self.n1(q); q = q + self.sa(h, h)
        q = q + self.ca(self.n2(q), c, mask)
        return q + self.mlp(self.n3(q))


class CueProj(nn.Module):
    """Token projection written as type/grasp + three cue blocks (placement, left hand, right hand), each with a gate."""
    BLOCKS = ((1, 10), (10, 19), (19, 28))

    def __init__(self, d, gate, n_task):
        super().__init__()
        self.lin, self.gate = nn.Linear(ICT, d), gate
        if gate == "static":
            self.theta = nn.Parameter(torch.zeros(5, 3))
        elif gate in ("task", "phase"):
            e = 64
            self.task, self.typ = nn.Embedding(n_task, e), nn.Embedding(5, e)
            n_in = 2 * e
            if gate == "phase":
                self.ph = nn.ModuleList([nn.Embedding(N_PHASE, e) for _ in range(2)]); n_in += 2 * e
            self.mlp = nn.Sequential(nn.Linear(n_in, 128), nn.Mish(), nn.Linear(128, 3))
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)   # gate == 1 at init

    def gates(self, typ, task, phase_p):
        B, T = typ.shape
        if self.gate == "static":
            return 2 * torch.sigmoid(self.theta[typ])
        z = [self.typ(typ), self.task(task)[:, None].expand(B, T, -1)]
        if self.gate == "phase":
            for s in range(2):
                z.append((phase_p[:, s] @ self.ph[s].weight)[:, None].expand(B, T, -1))
        return 2 * torch.sigmoid(self.mlp(torch.cat(z, -1)))

    def forward(self, x, task, phase_p):
        if not self.gate:
            return self.lin(x), None
        g = self.gates(x[..., 0].long(), task, phase_p)
        m = torch.ones_like(x)
        m = torch.cat([m[..., :1], *(g[..., i:i + 1].expand(*g.shape[:-1], 9) for i in range(3)), m[..., -1:]], -1)
        return self.lin(x * m), g          # W (g_b x_b) == g_b W_b x_b  block-wise


class Policy(nn.Module):
    def __init__(self, variant="plain", d=384, layers=6, heads=8, mlp_ratio=4.0, dropout=0.05, n_task=2,
                 multi_task=True, phase_head=False):
        super().__init__()
        self.variant, self.multi_task, self.phase_head_on = variant, multi_task, phase_head
        self.poe = variant.startswith("ifpoe")
        gate = variant[5:] if variant.startswith("gate_") else None
        self.proj = CueProj(d, gate, n_task)
        self.pos_tok = nn.Parameter(torch.randn(1, 4, d))
        self.ctx_norm = nn.LayerNorm(d)
        self.task_tok = nn.Embedding(n_task, d) if multi_task else None
        if variant == "ptoken":
            self.ph_tok = nn.ModuleList([nn.Embedding(N_PHASE, d) for _ in range(2)])
        if phase_head:
            self.ph_head = nn.Sequential(nn.Linear(4 * ICT + 4, 256), nn.Mish(), nn.Dropout(0.1), nn.Linear(256, 128), nn.Mish(), nn.Linear(128, 2 * N_PHASE))
        self.time = nn.Sequential(SinEmb(d), nn.Linear(d, 2 * d), nn.Mish(), nn.Linear(2 * d, d))
        self.act = nn.Linear(ACT, d)
        self.pos_q = nn.Parameter(torch.randn(K_H, d))
        self.dec = nn.ModuleList([Block(d, heads, mlp_ratio, dropout) for _ in range(layers)])
        self.head_v = nn.Linear(d, ACT)
        self.head_done = nn.Sequential(nn.Linear(d, 128), nn.Mish(), nn.Linear(128, 1))
        if self.poe:
            self.frame_tok = nn.Embedding(3, d)
            self.head_s = nn.Linear(d, 6)                    # log-precision: pos/rot/grasp for each arm
            nn.init.zeros_(self.head_s.weight); nn.init.zeros_(self.head_s.bias)

    # ---------------------------------------------------------------- phase
    def phase_logits(self, b):
        x = b["x_ict"].flatten(1)
        return self.ph_head(torch.cat([x, b["ict_mask"].float()], -1)).view(-1, 2, N_PHASE)

    def phase_probs(self, b, logits):
        if logits is None or b.get("force_phase") is not None:
            return b["force_phase"] if b.get("force_phase") is not None else F.one_hot(b["phase"], N_PHASE).float()
        pr = logits.softmax(-1).detach()
        if self.training:                                     # scheduled mix of rule label / own (soft) estimate
            use = (torch.rand(len(pr), 1, 1, device=pr.device) < 0.5).float()
            pr = use * F.one_hot(b["phase"], N_PHASE).float() + (1 - use) * pr
        return pr

    # ---------------------------------------------------------------- shared context
    def encode(self, b):
        logits = self.phase_logits(b) if self.phase_head_on else None
        pp = self.phase_probs(b, logits) if (self.variant in ("ptoken", "gate_phase")) else None
        tok, gates = self.proj(b["x_ict"], b["task"], pp)
        tok = tok + self.pos_tok
        mask = b["ict_mask"]
        extra = []
        if self.task_tok is not None: extra.append(self.task_tok(b["task"])[:, None])
        if self.variant == "ptoken":
            extra += [(pp[:, s] @ self.ph_tok[s].weight)[:, None] for s in range(2)]
        if extra:
            e = torch.cat(extra, 1)
            tok = torch.cat([tok, e], 1)
            mask = torch.cat([mask, torch.ones(e.shape[:2], dtype=torch.bool, device=mask.device)], 1)
        return dict(ctx=self.ctx_norm(tok), mask=mask, logits=logits, gates=gates)

    def decode(self, x_t, t, c):
        q = self.act(x_t) + self.pos_q[None] + self.time(t)[:, None]
        am = c["mask"][:, None, None, :]
        for bl in self.dec:
            q = bl(q, c["ctx"], am)
        return q

    def done(self, c):
        m = c["mask"].float()[..., None]
        return self.head_done((c["ctx"] * m).sum(1) / m.sum(1).clamp(min=1e-6))

    # ---------------------------------------------------------------- interaction-frame product of experts
    def poe_prep(self, b):
        """Streams: 0 = reference frame (sees everything), 1 = obj1 frame (hands + obj1), 2 = obj2 frame (hands + obj2).
        The scene is re-expressed in each frame with the same weights, so streams 1/2 are invariant to where that
        object is and cannot see (or be corrupted by) the other object."""
        B = b["x_ict"].shape[0]
        x, m = b["x_ict"], b["ict_mask"]
        mean, std = b["mean"], b["std"]
        s = std.mean(-1, keepdim=True)                                    # isotropic scale for local frames
        T = torch.zeros(B, 4, 4, 4, device=x.device, dtype=x.dtype)
        T[..., :3, 3] = x[..., 1:4] * std[:, None] + mean[:, None]
        c = x[..., 4:10].view(B, 4, 3, 2)
        a1 = F.normalize(c[..., 0], dim=-1); a2 = c[..., 1]
        a2 = F.normalize(a2 - (a1 * a2).sum(-1, keepdim=True) * a1, dim=-1)
        T[..., :3, :3] = torch.stack([a1, a2, torch.cross(a1, a2, dim=-1)], -1); T[..., 3, 3] = 1
        R, p, streams_x, streams_m = [], [], [x], [m]
        ok3 = [torch.ones(B, dtype=torch.bool, device=x.device)]
        for j in (2, 3):
            Tf = T[:, j]
            L = inv(Tf)[:, None] @ T
            x2 = x.clone()
            x2[..., 1:4] = L[..., :3, 3] / s[:, None]
            x2[..., 4:10] = o6d(L)
            m2 = m.clone(); m2[:, 5 - j] = False                           # hide the other object
            streams_x.append(x2 * m2[..., None]); streams_m.append(m2)
            R.append(Tf[:, :3, :3]); p.append(Tf[:, :3, 3]); ok3.append(m[:, j])
        I = torch.eye(3, device=x.device).expand(B, 3, 3)
        return dict(x=torch.cat(streams_x), m=torch.cat(streams_m), R=[I] + R, p=[None] + p, s=s, ok=torch.stack(ok3, 1))

    def to_frame(self, x_t, f, pr, b):
        """noisy action chunk (ref frame, normalised) -> frame f coordinates."""
        if f == 0: return x_t
        B, K, _ = x_t.shape
        pos = x_t[..., :6].view(B, K, 2, 3) * b["std"][:, None, None] + b["mean"][:, None, None]
        pos = torch.einsum("bji,bkhj->bkhi", pr["R"][f], pos - pr["p"][f][:, None, None]) / pr["s"][:, None, None]
        rot = torch.einsum("bji,bkhjc->bkhic", pr["R"][f], x_t[..., 6:18].view(B, K, 2, 3, 2))
        am = b["act_mask"][:, None]
        return torch.cat([pos.flatten(2), rot.flatten(2), x_t[..., 18:]], -1) * am

    def v_to_ref(self, v, f, pr, b):
        """velocities are free vectors: they only rotate (and rescale) between frames."""
        if f == 0: return v
        B, K, _ = v.shape
        pos = torch.einsum("bij,bkhj->bkhi", pr["R"][f], v[..., :6].view(B, K, 2, 3)) * pr["s"][:, None, None] / b["std"][:, None, None]
        rot = torch.einsum("bij,bkhjc->bkhic", pr["R"][f], v[..., 6:18].view(B, K, 2, 3, 2))
        return torch.cat([pos.flatten(2), rot.flatten(2), v[..., 18:]], -1)

    def poe_encode(self, b):
        pr = self.poe_prep(b)
        B = b["x_ict"].shape[0]
        tok, _ = self.proj(pr["x"], None, None)
        tok = tok + self.pos_tok
        fid = torch.arange(3, device=tok.device).repeat_interleave(B)
        extra = [self.frame_tok(fid)[:, None]]
        if self.task_tok is not None: extra.append(self.task_tok(b["task"].repeat(3))[:, None])
        e = torch.cat(extra, 1)
        mask = torch.cat([pr["m"], torch.ones(e.shape[:2], dtype=torch.bool, device=e.device)], 1)
        ctx = self.ctx_norm(torch.cat([tok, e], 1))
        return dict(ctx=ctx, mask=mask, pr=pr, done={k: v[:B] for k, v in dict(ctx=ctx, mask=mask).items()})

    def poe_decode(self, x_t, t, c, b):
        pr = c["pr"]
        xs = torch.cat([self.to_frame(x_t, f, pr, b) for f in range(3)])
        q = self.decode(xs, t.repeat(3, 1), c)
        vf = self.head_v(q).chunk(3)
        vf = torch.stack([self.v_to_ref(v, f, pr, b) for f, v in enumerate(vf)], 1)      # (B,3,K,20) in ref frame
        s = self.head_s(q).float().clamp(-5, 5)
        s = torch.stack(s.chunk(3), 1)                                                     # (B,3,K,6) log-precision
        bad = ~pr["ok"][:, :, None, None]
        if self.variant == "ifpoe_uni": s = torch.zeros_like(s)
        w = s.masked_fill(bad, -1e4).softmax(1)                                            # product of Gaussians
        w20 = torch.cat([w[..., :2].repeat_interleave(3, -1), w[..., 2:4].repeat_interleave(6, -1), w[..., 4:6]], -1)
        return (w20 * vf).sum(1), vf, s, w

    # ---------------------------------------------------------------- API
    def context(self, b):
        return self.poe_encode(b) if self.poe else self.encode(b)

    def velocity(self, x_t, t, c, b):
        if self.poe:
            return self.poe_decode(x_t, t, c, b)[0]
        return self.head_v(self.decode(x_t, t, c))

    def done_logit(self, c):
        return self.done(c["done"] if self.poe else c)

    def loss(self, b, w_pos=5.0, w_rot=1.0, w_g=10.0, w_done=0.2, w_phase=0.2, beta=0.1):
        y, am = b["y"], b["act_mask"][:, None]
        x0 = torch.randn_like(y) * am
        t = torch.rand(len(y), 1, device=y.device)
        x_t = (1 - t[..., None]) * x0 + t[..., None] * y
        tgt = y - x0
        wd = torch.ones(ACT, device=y.device); wd[:6], wd[6:18], wd[18:] = w_pos, w_rot, w_g
        # released loss: mean over K of (sum-normalised) step weights, mean over action dims of the present hands
        scale = am / am.sum(-1, keepdim=True).clamp(min=1)
        c = self.context(b)
        out = {}
        if self.poe:
            v, vf, s, w = self.poe_decode(x_t, t, c, b)
            if self.variant == "ifpoe":                       # heteroscedastic NLL of every expert: learns the precisions
                e = ((vf.float() - tgt[:, None].float()) ** 2)
                e = torch.stack([e[..., 0:3].mean(-1), e[..., 3:6].mean(-1), e[..., 6:12].mean(-1), e[..., 12:18].mean(-1),
                                 e[..., 18], e[..., 19]], -1)                              # (B,3,K,6)
                hm = torch.stack([am[..., 0], am[..., 3], am[..., 6], am[..., 12], am[..., 18], am[..., 19]], -1)[:, None]
                okf = c["pr"]["ok"][:, :, None, None].float() * hm
                nll = (0.5 * s.exp() * e - 0.5 * s) * okf
                out["nll"] = nll.sum() / (okf.expand_as(nll).sum().clamp(min=1))
            elif self.variant == "ifpoe_uni":
                e = ((vf.float() - tgt[:, None].float()) ** 2 * wd * scale[:, None]).sum(-1)
                out["nll"] = (e * c["pr"]["ok"][:, :, None].float()).mean()
        else:
            v = self.velocity(x_t, t, c, b)
        out["flow"] = (((v.float() - tgt) ** 2) * wd * scale).sum(-1).mean()
        out["done"] = F.binary_cross_entropy_with_logits(self.done_logit(c).float(), b["y_done"])
        tot = out["flow"] + w_done * out["done"] + beta * out.get("nll", 0.0)
        if self.phase_head_on:
            out["phase"] = F.cross_entropy(c["logits"].float().flatten(0, 1), b["phase"].flatten())
            tot = tot + w_phase * out["phase"]
        out["total"] = tot
        return out

    @torch.no_grad()
    def sample(self, b, steps=20, noise=None, ret_w=False):
        c = self.context(b)
        x = (torch.randn_like(b["y"]) if noise is None else noise) * b["act_mask"][:, None]
        for i in range(steps):
            t = torch.full((len(x), 1), i / steps, device=x.device)
            v = self.velocity(x, t, c, b)
            x = x + v.float() / steps * b["act_mask"][:, None]
        if ret_w and self.poe:                                # fusion weights mid-flow (interpretable soft phase)
            w = self.poe_decode(x, torch.full((len(x), 1), 0.5, device=x.device), c, b)[3]
            return x, c, w
        return (x, c, None) if ret_w else (x, c)
