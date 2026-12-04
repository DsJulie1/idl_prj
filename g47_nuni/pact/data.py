"""GPU-resident HumanEgo dataset: every pose of every frame lives on the GPU, batches (ICT tokens, 50-step
targets, augmentation) are assembled there with indexing, so there is no CPU dataloader at all.

Token slots are fixed [left hand, right hand, obj1 (anchor), obj2]; every token is 29-D
  [type, pose_in_ref 9, left hand in entity 9, right hand in entity 9, grasp]
serve_bread is right-handed: left slot masked, left block zero (report: "zero-padded to 29").
Actions are 20-D modality-major [L_pos R_pos | L_o6d R_o6d | L_g R_g]; `act_mask` removes absent hands.
"""
import glob, json, os
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
from . import phases as P

TASKS = ["serve_bread", "water_flowers"]
FRAME = {"serve_bread": "cam0", "water_flowers": "virtual_static_anchor"}   # released per-task frame_mode
HANDS = {"serve_bread": (False, True), "water_flowers": (True, True)}
LATCH = {"serve_bread": True, "water_flowers": False}                       # released configs disable it for water_flowers
N_TEST = 5          # recordings 000..004 held out (released recipe holds out only 000)
K_H, FPS = 50, 30.0


def _load_rec(args):
    path, task, do_latch = args
    cache = path.replace("data/meta", "data/cache").replace(".json", f"_poses{'L' if do_latch else 'R'}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    m = json.load(open(path))
    ids = np.array(sorted(map(int, m["frames"])))
    F = [m["frames"][str(i)] for i in ids]
    N = len(F)
    hT, hok, g = np.tile(np.eye(4), (N, 2, 1, 1)), np.zeros((N, 2), bool), np.zeros((N, 2))
    oT = np.tile(np.eye(4), (N, 2, 1, 1)); ook = np.zeros((N, 2), bool)
    for i, f in enumerate(F):
        for s, side in enumerate(("left", "right")):
            h = (f["entities"].get("hands") or {}).get(side)
            if h is not None and HANDS[task][s]:
                hT[i, s], hok[i, s], g[i, s] = h["T_hand_to_world"], True, float(h["grasp"] > 0.5)
        for j, o in enumerate(("obj1", "obj2")):
            v = f["entities"]["objects"].get(o)
            if v is not None:
                oT[i, j], ook[i, j] = v["T_obj_to_world"], True
    lat = -np.ones(N, int)
    if do_latch and LATCH[task]:
        oT = np.tile(oT[:1], (N, 1, 1, 1))                # undo the released (mis-)latching of the plate
        oT, lat = P.relatch(hT[:, 1], hok[:, 1], g[:, 1], oT)
    # phases
    ph = np.zeros((N, 2), int)
    for s in range(2):
        tr = P.PhaseTracker(need_latch=LATCH[task] and do_latch)
        for i in range(N):
            if not hok[i, s]:
                ph[i, s] = ph[i - 1, s] if i else P.APPROACH
                continue
            p = hT[i, s, :3, 3]
            d = np.linalg.norm(oT[i, :, :3, 3] - p, axis=1)
            tgt = oT[i, 0, :3, 3] if task == "serve_bread" else oT[i, int(np.argmin(d)), :3, 3]
            ph[i, s] = tr.update(ids[i] / FPS, p, g[i, s], tgt, lat[i] >= 0)
    out = dict(ids=ids, hT=hT, hok=hok, g=g, oT=oT, ook=ook, ph=ph, lat=lat,
               done=np.array([f["metadata"]["is_finished"] for f in F], float),
               refT=np.array(F[0]["metadata"]["world_transforms"][FRAME[task]]),
               camT=np.array([f["metadata"]["c2w"] for f in F]), K=np.array(F[0]["metadata"]["k"]).reshape(3, 3))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, **out)
    return out


def list_recs(task):
    return sorted(glob.glob(f"data/meta/{task}/*_vrs.json"))


def load_task(task, do_latch=True, workers=24):
    paths = list_recs(task)
    with ProcessPoolExecutor(workers) as ex:
        return paths, list(ex.map(_load_rec, [(p, task, do_latch) for p in paths]))


def o6d(T):
    return T[..., :3, :2].reshape(*T.shape[:-2], 6)


def rotvec(r):
    th = r.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    a = r / th; z = torch.zeros_like(a[..., 0])
    K = torch.stack([z, -a[..., 2], a[..., 1], a[..., 2], z, -a[..., 0], -a[..., 1], a[..., 0], z], -1).view(*r.shape[:-1], 3, 3)
    th = th[..., None]
    return torch.eye(3, device=r.device) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def inv(T):
    R, t = T[..., :3, :3], T[..., :3, 3:]
    Ri = R.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3], out[..., :3, 3:], out[..., 3, 3] = Ri, -Ri @ t, 1
    return out


class GpuData:
    """All frames of the given recordings of one task (positions re-expressed in the task's reference frame)."""

    def __init__(self, task, recs, dev, stats=None, images=None):
        self.task, self.tid, self.dev = task, TASKS.index(task), dev
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        Rr = [np.linalg.inv(r["refT"]) for r in recs]
        self.hT = f32(np.concatenate([A @ r["hT"] for A, r in zip(Rr, recs)]))
        self.oT = f32(np.concatenate([A @ r["oT"] for A, r in zip(Rr, recs)]))
        cat = lambda k: np.concatenate([r[k] for r in recs])
        self.hok = torch.as_tensor(cat("hok"), device=dev)
        self.ook = torch.as_tensor(cat("ook"), device=dev)
        self.g, self.done = f32(cat("g")), f32(cat("done"))
        self.ph = torch.as_tensor(cat("ph"), device=dev).long()
        # row of the latest existing frame at id+k, clamped to the recording; "filled" hand pose index
        fut, hfill, off, rec_id = [], [], 0, []
        for ri, r in enumerate(recs):
            ids = r["ids"]; n = len(ids)
            want = ids[:, None] + np.arange(0, K_H + 1)[None]
            fut.append(np.clip(np.searchsorted(ids, want, side="right") - 1, 0, n - 1) + off)
            hf = np.zeros((n, 2), int)
            for s in range(2):
                ok = r["hok"][:, s]
                idx = np.where(ok, np.arange(n), -1)
                idx = np.maximum.accumulate(idx)
                hf[:, s] = np.where(idx < 0, (np.argmax(ok) if ok.any() else 0), idx) + off
            hfill.append(hf); rec_id.append(np.full(n, ri)); off += n
        self.fut = torch.as_tensor(np.concatenate(fut), device=dev)
        self.hfill = torch.as_tensor(np.concatenate(hfill), device=dev)
        self.rec_id = torch.as_tensor(np.concatenate(rec_id), device=dev)
        hands = torch.tensor(HANDS[task], device=dev)
        valid = self.hok[:, 1] if task == "serve_bread" else self.hok.any(1)     # single_hand: frame needs the hand
        self.valid = torch.nonzero(valid).squeeze(1)
        self.hands = hands
        if stats is None:                                       # positions of the hand tokens in the ref frame
            p = self.hT[..., :3, 3][self.hok]
            stats = {"pos": {"mean": p.mean(0).tolist(), "std": p.std(0).clamp(min=1e-4).tolist()}}
        self.stats = stats
        self.mean, self.std = f32(stats["pos"]["mean"]), f32(stats["pos"]["std"])
        self.images = images
        # --- counterfactual interaction synthesis (CF-ICT): per-frame transport progress, latch flag, gravity axis
        w, up, ok = [], [], []
        for A, r in zip(Rr, recs):
            n, lat = len(r["ids"]), r["lat"] == 0
            runs = np.flatnonzero(np.diff(np.r_[0, lat.astype(int), 0]))
            ww = np.zeros(n); good = task == "serve_bread" and len(runs) == 2
            if good:
                a, b_ = runs[0], runs[1]
                u = np.clip((np.arange(n) - (a + 0.15 * (b_ - a))) / (0.60 * (b_ - a)), 0, 1)
                ww = u * u * (3 - 2 * u)
            w.append(ww); up.append(np.tile(A[:3, :3] @ np.array([0, 0, 1.0]), (n, 1))); ok.append(np.full(n, good))
        self.cf_w, self.up = f32(np.concatenate(w)), f32(np.concatenate(up))
        self.cf_ok = torch.as_tensor(np.concatenate(ok), device=dev)
        self.lat0 = torch.as_tensor(np.concatenate([r["lat"] == 0 for r in recs]), device=dev)
        st = np.concatenate([np.full(len(r["ids"]), o) for r, o in zip(recs, np.cumsum([0] + [len(r["ids"]) for r in recs[:-1]]))])
        self.o0 = self.oT[torch.as_tensor(st, device=dev)][..., :3, 3]             # initial object positions (N,2,3)

    # ------------------------------------------------------------------ CF-ICT
    def cf_params(self, idx, p_cf=0.7, p_rec=0.5, dxy=0.08, yaw=25.0, rp=0.015, rr=5.0):
        """Independent planar moves of the two objects + a decaying hand perturbation (recovery)."""
        B, dev = len(idx), self.dev
        up = F.normalize(self.up[idx], dim=-1)
        e1 = F.normalize(torch.cross(up, torch.tensor([0.3, 0.5, 0.8], device=dev).expand(B, 3), dim=-1), dim=-1)
        e2 = torch.cross(up, e1, dim=-1)
        d = (torch.rand(B, 2, 2, device=dev) * 2 - 1) * dxy
        d = d[..., :1] * e1[:, None] + d[..., 1:] * e2[:, None]
        ya = torch.deg2rad((torch.rand(B, 2, device=dev) * 2 - 1) * yaw)
        sep = (self.o0[idx][:, 0] + d[:, 0] - self.o0[idx][:, 1] - d[:, 1]).norm(dim=-1)
        on = (torch.rand(B, device=dev) < p_cf) & self.cf_ok[idx] & (sep > 0.18) & (sep < 0.42)
        d, ya = d * on[:, None, None], ya * on[:, None]
        rec = (torch.rand(B, 2, 1, device=dev) < p_rec).float()
        dp = torch.randn(B, 2, 3, device=dev) * rp * rec
        dr = torch.randn(B, 2, 3, device=dev) * np.radians(rr) * rec
        return dict(up=up, d=d, ya=ya, c=self.o0[idx], dp=dp, dr=dr)

    def cf_warp(self, P_, rows, hT, dec, only_obj=None):
        """Warp hand poses (B,...,H,4,4) living at frame `rows` (B,...); dec (…) scales the recovery perturbation."""
        ex = hT.dim() - 3 - 1                              # extra dims between B and the hand axis
        v = lambda x: x.view(x.shape[0], *([1] * ex), *x.shape[1:])
        w = self.cf_w[rows][..., None, None]               # (B,...,1,1)
        p = hT[..., :3, 3]
        def G(i):
            R = rotvec(P_["up"] * P_["ya"][:, i:i + 1])
            c, d = v(P_["c"][:, i])[..., None, :], v(P_["d"][:, i])[..., None, :]
            return torch.einsum("bij,b...j->b...i", R, p - c) + c + d
        ya = (1 - self.cf_w[rows]) * v(P_["ya"][:, 0]) + self.cf_w[rows] * v(P_["ya"][:, 1])
        R = rotvec(v(P_["up"]) * ya[..., None])[..., None, :, :]
        dpk, drk = v(P_["dp"]) * dec, v(P_["dr"]) * dec
        out = hT.clone()
        out[..., :3, 3] = (1 - w) * G(0) + w * G(1) + dpk
        out[..., :3, :3] = rotvec(drk) @ (R @ hT[..., :3, :3])
        return out

    def cf_objects(self, P_, rows, hT, hT_new, oT):
        """obj1 rides the hand while latched, otherwise sits at its moved pose; obj2 stays at its moved pose."""
        def G(i, T, j):                                    # rigid move i applied to pose T
            R = rotvec(P_["up"] * P_["ya"][:, i:i + 1]); c, d = P_["c"][:, i], P_["d"][:, i]
            o = T.clone(); o[:, :3, :3] = R @ T[:, :3, :3]
            o[:, :3, 3] = torch.einsum("bij,bj->bi", R, T[:, :3, 3] - c) + c + d
            return o
        out = oT.clone()
        ride = hT_new[:, 1] @ inv(hT[:, 1]) @ oT[:, 0]
        w = self.cf_w[rows]
        free = torch.where((w >= 0.999)[:, None, None], G(1, oT[:, 0], 0), G(0, oT[:, 0], 0))
        out[:, 0] = torch.where(self.lat0[rows][:, None, None], ride, free)
        out[:, 1] = G(1, oT[:, 1], 1)
        return out

    def enc(self, T):
        return torch.cat([(T[..., :3, 3] - self.mean) / self.std, o6d(T)], -1)

    def tokens(self, hT, hok, g, oT, ook):
        return build_tokens(self.enc, hT, hok, g, oT, ook)

    def batch(self, idx, aug=False, obj_noise=None, rng=None, cf=False):
        B = len(idx)
        cp = self.cf_params(idx) if cf else None
        hT, hok, g, oT, ook = self.hT[idx], self.hok[idx], self.g[idx], self.oT[idx], self.ook[idx]
        if cf:
            one = torch.ones(1, device=self.dev)
            hN = self.cf_warp(cp, idx, hT, one)
            oT = self.cf_objects(cp, idx, hT, hN, oT); hT = hN
        if obj_noise is not None:                                # (B,2,4,4) left-multiplied about the object origin
            oT = apply_obj_noise(oT, obj_noise)
        x, m = self.tokens(hT, hok, g, oT, ook)
        alpha = torch.zeros(B, 1, 1, device=self.dev)
        if aug:                                                  # released sub-step interpolation augmentation
            nx = self.fut[idx, 1]
            h1 = self.hT[nx]; o1 = self.oT[nx]
            if cf:
                hN = self.cf_warp(cp, nx, h1, torch.exp(-one / 12)); o1 = self.cf_objects(cp, nx, h1, hN, o1); h1 = hN
            o1 = o1 if obj_noise is None else apply_obj_noise(o1, obj_noise)
            x1, m1 = self.tokens(h1, self.hok[nx], self.g[nx], o1, self.ook[nx])
            alpha = torch.rand(B, 1, 1, device=self.dev) * (torch.rand(B, 1, 1, device=self.dev) < 0.5)
            mm = (m & m1)
            xi = x + (x1 - x) * alpha; xi[..., 0] = x[..., 0]
            x = torch.where(mm[..., None], xi, x)
        f = self.fut[idx, 1:]                                     # (B,K)
        hf = self.hfill[f]                                        # (B,K,2)
        Tf = torch.stack([self.hT[hf[..., s], s] for s in range(2)], 2)          # (B,K,2,4,4)
        gf = torch.stack([self.g[hf[..., s], s] for s in range(2)], 2)           # (B,K,2)
        if cf:
            dec = torch.exp(-torch.arange(1, K_H + 1, device=self.dev) / 12.0)[None, :, None, None]
            Tf = self.cf_warp(cp, f, Tf, dec)
        pos, rot = (Tf[..., :3, 3] - self.mean) / self.std, o6d(Tf)
        if aug:
            pos = pos + torch.randn_like(pos) * 0.001 / self.std
            rot = rot + torch.randn_like(rot) * (0.5 / 180)
        hm = self.hands.float()
        y = torch.cat([(pos * hm[:, None]).flatten(2), (rot * hm[:, None]).flatten(2), gf * hm], -1)  # (B,K,20)
        am = torch.cat([hm.repeat_interleave(3), hm.repeat_interleave(6), hm])
        return dict(x_ict=x, ict_mask=m, y=y, act_mask=am.expand(B, -1), y_done=self.done[self.fut[idx, -1]][:, None],
                    phase=self.ph[idx], phase_fut=self.ph[f], task=torch.full((B,), self.tid, device=self.dev),
                    mean=self.mean.expand(B, 3), std=self.std.expand(B, 3), T_fut=Tf, g_fut=gf, idx=idx)


def build_tokens(enc, hT, hok, g, oT, ook):
    """(B,2,4,4) hands + (B,2,4,4) objects -> (B,4,29), mask (B,4)."""
    B, dev = hT.shape[0], hT.device
    E = torch.cat([hT, oT], 1)                                    # (B,4,4,4)
    ok = torch.cat([hok, ook], 1)
    rel = inv(E)[:, :, None] @ hT[:, None]                        # (B,4 entities,2 hands,4,4) hand in entity
    rel9 = enc(rel) * hok[:, None, :, None]
    typ = torch.tensor([1., 2., 3., 4.], device=dev).expand(B, 4)[..., None]
    gr = torch.cat([g, -torch.ones(B, 2, device=dev)], 1)[..., None]
    x = torch.cat([typ, enc(E), rel9.flatten(2), gr], -1)
    return x * ok[..., None], ok


def sample_obj_noise(n, dev, pos=0.01, deg=5.0, gen=None):
    """Per-sample object pose error: offset of length `pos` in a random direction, rotation `deg` about a random axis."""
    d = torch.randn(n, 2, 3, device=dev, generator=gen); d = d / d.norm(dim=-1, keepdim=True) * pos
    a = torch.randn(n, 2, 3, device=dev, generator=gen); a = a / a.norm(dim=-1, keepdim=True)
    th = torch.tensor(deg * np.pi / 180, device=dev)
    Kx = torch.zeros(n, 2, 3, 3, device=dev)
    Kx[..., 0, 1], Kx[..., 0, 2], Kx[..., 1, 0] = -a[..., 2], a[..., 1], a[..., 2]
    Kx[..., 1, 2], Kx[..., 2, 0], Kx[..., 2, 1] = -a[..., 0], -a[..., 1], a[..., 0]
    R = torch.eye(3, device=dev) + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)
    T = torch.zeros(n, 2, 4, 4, device=dev); T[..., :3, :3] = R; T[..., :3, 3] = d; T[..., 3, 3] = 1
    return T


def apply_obj_noise(oT, N):
    out = oT.clone()
    out[..., :3, :3] = N[..., :3, :3] @ oT[..., :3, :3]
    out[..., :3, 3] = oT[..., :3, 3] + N[..., :3, 3]
    return out
