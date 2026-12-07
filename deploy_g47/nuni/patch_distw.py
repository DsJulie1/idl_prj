"""IDL G47 (ours), review comment 1 / experiment E1a: optional distance-weighted fusion of Nuni's experts.

Edits OUR copy pact/sim_eval_g47.py in place (Miyeon's pact/sim_eval.py and pact/model.py stay unchanged).
A job may carry "distw": {"tau": metres, "beta": float, "grasp_aware": bool}. Without it, fusion is Nuni's
uniform average, bit-for-bit as before. With it, each object expert's log-weight gets a bonus
beta * exp(-d / tau), where d is the distance from the gripper to that object in the robot's own perceived
poses (the camera expert keeps 0), so the bread expert dominates near the bread and the plate expert near the
plate. grasp_aware: the bread bonus applies only while the gripper is open and the plate bonus only while it is
closed (the robot's own gripper state, not a human label).
Run from g47_nuni/:  python3 patch_distw.py   (idempotent)
"""
import pathlib

p = pathlib.Path("pact/sim_eval_g47.py")
s = p.read_text()
TAG = "# IDL G47 (ours) E1a distw"
if TAG in s:
    print("already patched"); raise SystemExit

a = "    from pact.data import build_tokens\n"
assert s.count(a) == 1
wrap = a + f"""
    {TAG}: optional distance-weighted fusion at inference; absent -> uniform (Nuni) unchanged.
    _orig_poe_decode = Policy.poe_decode

    def _poe_decode_distw(self, x_t, t, c, b):
        v, vf, s_, w = _orig_poe_decode(self, x_t, t, c, b)
        cfg = W.get("distw")
        if not cfg:
            return v, vf, s_, w
        pos = b["x_ict"][..., 1:4].float() * b["std"][:, None] + b["mean"][:, None]   # (B,4,3) camera frame, m
        d = (pos[:, :2, None] - pos[:, None, 2:]).norm(dim=-1)                        # (B, 2 hands, 2 objects)
        bonus = float(cfg.get("beta", 2.0)) * torch.exp(-d / float(cfg.get("tau", 0.05)))
        if cfg.get("grasp_aware"):
            g = (b["x_ict"][:, :2, -1] > 0.5).float()                                 # robot gripper closed
            bonus = torch.stack([bonus[..., 0] * (1 - g), bonus[..., 1] * g], -1)
        hc = torch.tensor([0, 1, 0, 1, 0, 1], device=v.device)                         # hand of each fused component
        sb = bonus[:, hc]                                                              # (B, 6, 2)
        s2 = torch.zeros_like(s_)                                                      # (B, 3 frames, K, 6)
        s2[:, 1] = sb[..., 0][:, None]
        s2[:, 2] = sb[..., 1][:, None]
        w = s2.masked_fill(~c["pr"]["ok"][:, :, None, None], -1e4).softmax(1)
        w20 = torch.cat([w[..., :2].repeat_interleave(3, -1), w[..., 2:4].repeat_interleave(6, -1), w[..., 4:6]], -1)
        if os.environ.get("G47_DISTW_DEBUG"):
            print("distw d_bread %.3f d_plate %.3f w(cam,bread,plate) %s" % (float(d[0, 1, 0]), float(d[0, 1, 1]),
                  [round(float(x), 2) for x in w[0, :, 0, 1]]), flush=True)
        return (w20 * vf.float()).sum(1), vf, s2, w

    Policy.poe_decode = _poe_decode_distw
"""
s = s.replace(a, wrap)

b = 'W.update(noise=j["noise"], phase=j["phase"], ep_seed=seed, blind=j["ckpt"] != "released")'
assert s.count(b) == 1
s = s.replace(b, b + '\n        W["distw"] = j.get("distw")   ' + TAG)
assert "import argparse, json, os," in s      # os is already imported at module level
p.write_text(s)
print("patched")
