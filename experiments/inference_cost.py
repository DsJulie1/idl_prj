# -*- coding: utf-8 -*-
"""
Inference cost per encoder (mid-term report Sec. 3.7: "recorded inference cost"): parameter count and
wall time of one re-plan (the full 20-step flow ODE, batch 1, as on the robot), on the current GPU.

    python experiments/inference_cost.py                 # untrained models of every condition
    python experiments/inference_cost.py --runs runs/serve_bread/phase_adaptive/*_s0_f100
Writes experiments/results/inference_cost.md
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import REPO, build_model, load_run  # noqa: E402

ENC = {"B0": "linear", "B2": "phase_token", "S": "static", "G": "gate", "A": "attn"}


def time_model(model, device, steps=20, reps=50, warm=10):
    import torch
    B, K = 1, model.pred_horizon
    x_rgb = torch.rand(B, 3, *model.img_size, device=device)
    x_ict = torch.randn(B, 8, model.ict_dim, device=device)
    x_ict[:, 0, 0], x_ict[:, 1, 0], x_ict[:, 2:, 0] = 2, 3, 4
    mask = torch.zeros(B, 8, dtype=torch.bool, device=device)
    mask[:, :3] = True
    uv = torch.rand(B, 2, device=device)
    ph = torch.ones(B, model.n_phase_slots, dtype=torch.long, device=device)

    @torch.no_grad()
    def solve():
        x = torch.randn(B, K, model.action_dim, device=device)
        for i in range(steps):
            t = torch.full((B, 1), i / steps, device=device)
            x = x + model(x_rgb=x_rgb, x_ict=x_ict, ict_mask=mask, x_t=x, t=t, anchor_uv=uv, x_phase=ph)["v_pred"] / steps
        return x

    for _ in range(warm):
        solve()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        solve()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    import torch
    rows = []
    if args.runs:
        items = [(os.path.basename(r), load_run(r)[0]) for r in args.runs]
    else:
        import yaml
        items = []
        for c, e in ENC.items():
            cfg = yaml.safe_load(open(os.path.join(REPO, "cfg", "training", "serve_bread", "phase_adaptive", f"{c}.yaml")))
            items.append((c, cfg))
    for name, cfg in items:
        m = build_model(cfg, args.device).eval()
        n = sum(p.numel() for p in m.parameters())
        n_new = sum(p.numel() for k, p in m.named_parameters() if k.startswith(("cue_encoder", "cond.", "phase_token_proj")))
        ms = time_model(m, args.device, steps=int(cfg.get("num_inference_steps", 20)))
        rows.append((name, cfg.get("spatial_encoder", "linear"), n, n_new, ms))
        print(f"{name:12s} {rows[-1][1]:12s} params {n / 1e6:.3f}M (+{n_new}) re-plan {ms:.1f} ms")
    os.makedirs(args.out, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    with open(os.path.join(args.out, "inference_cost.md"), "w") as f:
        f.write(f"Inference cost of one re-plan (20-step flow ODE, batch 1, fp32) on {gpu}\n\n")
        f.write("| Model | Encoder | Params | Added params | Re-plan (ms) |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2] / 1e6:.3f} M | {r[3]:,} | {r[4]:.1f} |\n")
    print(f"-> {os.path.join(args.out, 'inference_cost.md')}")


if __name__ == "__main__":
    main()
