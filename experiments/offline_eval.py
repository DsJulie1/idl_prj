# -*- coding: utf-8 -*-
"""
Phase-attributed action error on held-out demonstrations (mid-term report Sec. 4.2).

For every held-out frame t the policy predicts a 50-step chunk; each predicted future position
k = 1..50 is compared with the demonstration at t + k, and the error is grouped by the phase of
THAT target step (future labels are used for scoring only, never as an input). Also reported:
error by the current (input) phase, error vs horizon k, grasp accuracy, and - for G / A - the mean
cue weights per (current phase, entity type, pose block) as a descriptive diagnostic.

    python experiments/offline_eval.py --run runs/serve_bread/phase_adaptive/G_s0_f100
    python experiments/offline_eval.py --run ... --phase_override unknown   # how much does it rely on phase?

Writes <run>/offline/<tag>.json.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import REPO, load_model  # noqa: E402

TYPE_NAMES = {1: "hand_L", 2: "hand_R", 3: "anchor(bread)", 4: "other(plate)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split_file", default=None, help="default: the run's own split_file")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=None)
    ap.add_argument("--phase_override", default=None, choices=[None, "unknown", "random"],
                    help="feed UNKNOWN / random phases instead of the rule-based ones")
    ap.add_argument("--seed", type=int, default=0, help="flow-matching noise seed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from training.FlowMatchingDataloader import FlowMatchingDataloader, MPSSessions
    from utils.phase import NUM_PHASES, PHASE_NAMES

    args.run = os.path.abspath(args.run)
    os.chdir(REPO)                       # data paths in the configs / JSONs are relative to the repo root
    model, cfg, stats = load_model(args.run, args.device)
    split_file = args.split_file or cfg.get("split_file")
    with open(split_file) as f:
        split = json.load(f)
    root = os.path.join(args.data_root or cfg.get("data_root", "./data"), cfg.get("task", "serve_bread"),
                        split.get("source", "aria"))
    sessions = [MPSSessions(os.path.join(root, n)) for n in split["eval"]]
    ds = FlowMatchingDataloader(
        sessions=sessions, image_size=tuple(cfg["image_size"]), pred_horizon=cfg["pred_horizon"],
        single_hand=cfg["single_hand"], single_hand_side=cfg["single_hand_side"], max_ict=cfg["max_ict"],
        img_name=cfg["img_name"], centric_mode=cfg["centric_mode"], frame_mode=cfg["frame_mode"],
        action_mode=cfg["action_mode"], use_pcd_features=cfg.get("use_pcd_features", False),
        use_aux_obj_dynamics=False, use_aux_visual_foresight=False, use_aux_temporal_contrastive=False,
        enable_augmentation=False, hand_tracking_method=cfg.get("hand_tracking_method", "aria_mps"),
        use_legacy_image_loading=cfg.get("use_legacy_image_loading", True), stats=stats,
        cache_json=True, phase_rules=cfg.get("phase_rules"), return_future_phase=True, task_id=cfg.get("task_id", 0))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    nh = 1 if cfg["single_hand"] else 2
    K = cfg["pred_horizon"]
    pos_std = torch.tensor(np.tile(np.array(stats["pos"]["std"], np.float32), nh), device=args.device)
    steps = int(cfg.get("num_inference_steps", 20))
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    err_tp = np.zeros(NUM_PHASES); n_tp = np.zeros(NUM_PHASES)            # by target-step phase
    err_cp = np.zeros(NUM_PHASES); n_cp = np.zeros(NUM_PHASES)            # by current (input) phase
    gacc_tp = np.zeros(NUM_PHASES)
    err_k = np.zeros(K); n_k = 0
    end_err_cp = np.zeros(NUM_PHASES)                                     # k = K error by current phase
    wsum, wcnt = {}, {}
    phase_hist = np.zeros(NUM_PHASES)

    with torch.no_grad():
        for bi, batch in enumerate(dl):
            if args.max_batches and bi >= args.max_batches:
                break
            x_rgb = batch["x_rgb"].to(args.device)
            x_ict = batch["x_ict"].to(args.device)
            mask = batch["ict_mask"].to(args.device)
            x_phase = batch["x_phase"].to(args.device)
            if args.phase_override == "unknown":
                x_phase = torch.zeros_like(x_phase)
            elif args.phase_override == "random":
                x_phase = torch.from_numpy(rng.integers(1, NUM_PHASES, tuple(x_phase.shape))).to(args.device)
            x_task = batch["x_task"].to(args.device)
            uv = batch["anchor_uv"].to(args.device) if cfg.get("use_region_attn") else None
            y = batch["y_action"].to(args.device)
            B = y.shape[0]
            x_t = torch.randn(B, K, model.action_dim, generator=gen).to(args.device)
            dt = 1.0 / steps
            for i in range(steps):
                t = torch.full((B, 1), i * dt, device=args.device)
                out = model(x_rgb=x_rgb, x_ict=x_ict, ict_mask=mask, x_t=x_t, t=t, anchor_uv=uv,
                            x_phase=x_phase, x_task=x_task)
                x_t = x_t + out["v_pred"] * dt
            p_pos, y_pos = x_t[:, :, : 3 * nh], y[:, :, : 3 * nh]
            d = ((p_pos - y_pos) * pos_std).view(B, K, nh, 3).norm(dim=-1).cpu().numpy()   # (B, K, nh) metres
            g_ok = ((torch.sigmoid(x_t[:, :, 9 * nh: 10 * nh]) > 0.5) == (y[:, :, 9 * nh: 10 * nh] > 0.5)).cpu().numpy()
            fut = batch["y_phase_future"].numpy()                                      # (B, K, nh)
            cur = batch["x_phase"].numpy()                                             # (B, nh) true rule phase
            for h in range(nh):
                for p in range(NUM_PHASES):
                    m = fut[:, :, h] == p
                    err_tp[p] += d[:, :, h][m].sum(); n_tp[p] += m.sum(); gacc_tp[p] += g_ok[:, :, h][m].sum()
                    mc = cur[:, h] == p
                    err_cp[p] += d[mc, :, h].sum(); n_cp[p] += mc.sum() * K
                    end_err_cp[p] += d[mc, -1, h].sum()
                    phase_hist[p] += mc.sum()
            err_k += d.mean(axis=2).sum(axis=0); n_k += B

            enc = getattr(model, "cue_encoder", None)
            if enc is not None and enc.last_weights is not None:
                w = enc.last_weights.float().cpu().numpy()                             # (B, N, J)
                types = x_ict[..., 0].round().long().cpu().numpy()
                valid = mask.cpu().numpy()
                for b in range(B):
                    for n in range(w.shape[1]):
                        if not valid[b, n] or types[b, n] not in TYPE_NAMES:
                            continue
                        key = f"{PHASE_NAMES[int(cur[b, 0])]}|{TYPE_NAMES[int(types[b, n])]}"
                        wsum[key] = wsum.get(key, 0) + w[b, n]
                        wcnt[key] = wcnt.get(key, 0) + 1

    def per_phase(e, n):
        return {PHASE_NAMES[p]: {"pos_err_mm": float(1000 * e[p] / n[p]) if n[p] else None, "n": int(n[p])}
                for p in range(NUM_PHASES)}

    res = {
        "run": args.run, "encoder": cfg.get("spatial_encoder", "linear"), "phase_override": args.phase_override,
        "n_frames": int(n_k), "input_phase_counts": {PHASE_NAMES[p]: int(phase_hist[p]) for p in range(NUM_PHASES)},
        "pos_err_mm_mean": float(1000 * err_k.sum() / max(n_k * K, 1)),
        "pos_err_mm_k1": float(1000 * err_k[0] / max(n_k, 1)), "pos_err_mm_kK": float(1000 * err_k[-1] / max(n_k, 1)),
        "pos_err_mm_by_k": [float(1000 * x / max(n_k, 1)) for x in err_k],
        "by_target_phase": per_phase(err_tp, n_tp),
        "by_current_phase": per_phase(err_cp, n_cp),
        "endpoint_err_mm_by_current_phase": {PHASE_NAMES[p]: (float(1000 * end_err_cp[p] / (n_cp[p] / K)) if n_cp[p] else None)
                                             for p in range(NUM_PHASES)},
        "grasp_acc_by_target_phase": {PHASE_NAMES[p]: (float(gacc_tp[p] / n_tp[p]) if n_tp[p] else None)
                                      for p in range(NUM_PHASES)},
    }
    if wsum:
        blocks = model.cue_encoder.block_names
        res["cue_weights"] = {k: dict(zip(blocks, (wsum[k] / wcnt[k]).round(4).tolist())) for k in sorted(wsum)}
        res["cue_weights_note"] = ("mean gate (alpha, 1 = baseline) or attention (a, 1/|B| = uniform) per "
                                   "current phase | entity type; descriptive only, not causal importance")
    tag = args.tag or ("heldout" + (f"_{args.phase_override}" if args.phase_override else ""))
    os.makedirs(os.path.join(args.run, "offline"), exist_ok=True)
    path = os.path.join(args.run, "offline", f"{tag}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("encoder", "phase_override", "n_frames", "pos_err_mm_mean",
                                           "pos_err_mm_k1", "pos_err_mm_kK")}, indent=1))
    print("by target phase:", {k: v["pos_err_mm"] and round(v["pos_err_mm"], 1) for k, v in res["by_target_phase"].items()})
    print(f"-> {path}")


if __name__ == "__main__":
    main()
