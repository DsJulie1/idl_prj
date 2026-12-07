"""IDL G47 self-practice fine-tuning.

Fine-tunes a trained HumanEgo-style checkpoint on its own successful simulator rollouts
(collected with G47_PRACTICE_DIR on practice-only scenes), co-trained with the original
human demonstrations so the policy keeps the human prior while it learns the robot's own
state distribution (left-arm mirroring, gripper states after a missed grasp, ...).

    python -m training.SelfPractice --init_ckpt CKPT --practice DIR [DIR ...] --out runs/serve_bread/NAME
        [--steps 4000] [--lr 2e-5] [--human_frac 0.5] [--filter side|episode]

Writes NAME/{config.json, dataset_stats.json, latest.pt, practice_meta.json}; the policy loads it
like any trainer checkpoint.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import pickle
import random
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "inference"))

from training.FlowMatchingDataloader import FlowMatchingDataloader, MPSSessions  # noqa: E402
from training.FlowMatchingTrainer import EMAModel  # noqa: E402
from policy import ICTPolicy  # noqa: E402

KEYS = ("x_rgb", "x_ict", "ict_mask", "anchor_uv", "y_action", "y_done", "x_ict_hist", "ict_mask_hist")


def side_return(r: dict, t_side: float) -> float:
    """Per-arm episode return: success, placement precision, no re-grasps, speed."""
    n_close = sum(1 for ev in r.get("events", []) if ev[1] == "close")
    dist = min(float(r.get("dist_to_plate_center", 0.2)), 0.2)
    return (1.0 * bool(r.get("success")) - 5.0 * dist - 0.3 * max(0, n_close - 1) - 0.02 * t_side)


class RolloutDataset(Dataset):
    """Policy calls from practice episodes; target = the chunk the policy itself sampled.

    weighting="none": success-filtered BC (round 1).
    weighting="awr": still only successful arms are imitated, but each is weighted by
    exp(A / (tau * std A)), A = its return minus the mean return of all rollouts (successful or not)
    of the same scene and arm. Hard scenes (low group mean) and precise, re-grasp-free, fast
    successes get more weight; a scene the policy always solves the same way gets weight ~1."""

    def __init__(self, dirs, filter_mode: str = "side", K: int = 50, action_dim: int = 10, hist: bool = False,
                 weighting: str = "none", tau: float = 1.0, w_max: float = 20.0):
        self.items, self.K, self.adim, self.hist = [], K, action_dim, hist
        n_ep = n_ok = 0
        self.ep_stats = {"episodes": 0, "sides": 0, "sides_ok": 0}
        eps = []
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "ep_*.pkl.gz"))):
                with gzip.open(f, "rb") as fh:
                    eps.append(pickle.load(fh))
        groups = {}
        for ei, e in enumerate(eps):
            for sd, r in e["per_side"].items():
                ts = [st["t"] for st in e["steps"] if st["side"] == sd]
                R = side_return(r, max(ts) if ts else 0.0)
                e.setdefault("_R", {})[sd] = R
                groups.setdefault((e["seed"], sd), []).append(R)
        adv = {}
        for ei, e in enumerate(eps):
            for sd, R in e["_R"].items():
                g = groups[(e["seed"], sd)]
                adv[(ei, sd)] = R - float(np.mean(g)) if len(g) > 1 else 0.0
        sig = float(np.std(list(adv.values()))) + 1e-6
        self.weights = []
        for ei, e in enumerate(eps):
            n_ep += 1
            ok_side = {s: bool(v.get("success")) for s, v in e["per_side"].items()}
            self.ep_stats["sides"] += len(ok_side)
            self.ep_stats["sides_ok"] += sum(ok_side.values())
            ep_ok = all(ok_side.values())
            for st in e["steps"]:
                keep = ok_side.get(st["side"], False) if filter_mode == "side" else ep_ok
                if keep:
                    self.items.append(st)
                    w = 1.0 if weighting == "none" else min(w_max, float(np.exp(adv[(ei, st["side"])] / (tau * sig))))
                    self.weights.append(w)
            n_ok += ep_ok
        self.ep_stats["episodes"] = n_ep
        self.ep_stats["episodes_ok"] = n_ok
        self.ep_stats["samples"] = len(self.items)
        self.ep_stats["groups"] = len(groups)
        self.ep_stats["mean_group_size"] = round(float(np.mean([len(g) for g in groups.values()])), 2)
        if self.weights:
            w = np.asarray(self.weights)
            self.ep_stats["w_mean"], self.ep_stats["w_max"] = round(float(w.mean()), 3), round(float(w.max()), 3)
            self.ep_stats["ess_frac"] = round(float(w.sum() ** 2 / (w ** 2).sum() / len(w)), 3)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        st = self.items[i]
        img = cv2.imdecode(np.frombuffer(st["jpg"], np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        raw = np.asarray(st["raw"], np.float32)[:, : self.adim]
        out = {
            "x_rgb": torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            "x_ict": torch.from_numpy(np.asarray(st["ict"], np.float32)),
            "ict_mask": torch.from_numpy(np.asarray(st["mask"], bool)),
            "anchor_uv": torch.from_numpy(np.asarray(st["uv"] if st["uv"] is not None else [0.5, 0.5], np.float32)),
            "y_action": torch.from_numpy(raw),
            "y_done": torch.full((self.K, 1), float(st["done"] > 0.5)),
        }
        if self.hist:
            hx, hm = st["hist"] if st.get("hist") is not None else (np.repeat(st["ict"][None], 4, 0),
                                                                      np.repeat(st["mask"][None], 4, 0))
            out["x_ict_hist"] = torch.from_numpy(np.asarray(hx, np.float32))
            out["ict_mask_hist"] = torch.from_numpy(np.asarray(hm, bool))
        return out


class HumanView(Dataset):
    """The human dataset restricted to the keys both sources share."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = self.ds[i]
        return {k: s[k] for k in KEYS if k in s}


def build_human(tcfg: dict, stats: dict):
    paths = [p for p in tcfg.get("MPS_PATHS_TRAIN", []) if os.path.isdir(p)]
    if not paths:
        task = tcfg.get("task", "serve_bread")
        allp = sorted(glob.glob(os.path.join(REPO, "data", task, "aria", f"mps_{task}_*_vrs")))
        paths = allp[1:]                      # session 000 is the trainer's held-out eval session
    g = tcfg.get
    ds = FlowMatchingDataloader(
        sessions=[MPSSessions(p) for p in paths], image_size=tuple(g("image_size", [240, 320])),
        pred_horizon=g("pred_horizon", 50), single_hand=g("single_hand", True),
        single_hand_side=g("single_hand_side", "right"), max_ict=g("max_ict", 8),
        img_name=g("img_name"), centric_mode=g("centric_mode", "object_centric"),
        frame_mode=g("frame_mode", "camera_frame"), action_mode=g("action_mode", "absolute"),
        use_pcd_features=g("use_pcd_features", False), use_aux_obj_dynamics=False,
        use_aux_visual_foresight=False, use_aux_temporal_contrastive=False,
        enable_augmentation=g("enable_augmentation", True), enable_aug_img=g("enable_aug_img", True),
        enable_aug_rrc=g("enable_aug_rrc", True), enable_aug_target_jittering=g("enable_aug_target_jittering", True),
        enable_aug_cutout=g("enable_aug_cutout", True), enable_aug_temporal_stride=g("enable_aug_temporal_stride", False),
        enable_aug_interpolation=g("enable_aug_interpolation", True), hand_tracking_method=g("hand_tracking_method", "aria_mps"),
        use_legacy_image_loading=g("use_legacy_image_loading", True), use_legacy_rng=False,
        seed=g("seed", 7), stats=stats, task_name=g("task", "serve_bread"),
        use_ict_history=g("use_ict_history", False), hist_len=g("hist_len", 4),
        hist_stride=g("hist_stride", 15), hist_dropout=g("hist_dropout", 0.3),
    )
    return ds, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--practice", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--human_frac", type=float, default=0.5)
    ap.add_argument("--filter", default="side", choices=["side", "episode"])
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weighting", default="none", choices=["none", "awr"])
    ap.add_argument("--tau", type=float, default=1.0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"

    ckdir = os.path.dirname(os.path.realpath(a.init_ckpt))
    tcfg = json.load(open(os.path.join(ckdir, "config.json")))
    stats = json.load(open(os.path.join(ckdir, "dataset_stats.json")))
    pol = ICTPolicy({"ckpt": os.path.realpath(a.init_ckpt)}, device=dev)
    model = pol.model.train()
    hist = bool(tcfg.get("use_ict_history", False))
    nh = 1 if tcfg.get("single_hand", True) else 2

    roll = RolloutDataset(a.practice, a.filter, K=tcfg.get("pred_horizon", 50), action_dim=10 * nh, hist=hist,
                          weighting=a.weighting, tau=a.tau)
    human, paths = build_human(tcfg, stats)
    print("[practice] rollouts:", json.dumps(roll.ep_stats), "| human samples:", len(human), flush=True)
    assert len(roll) > 0, "no successful practice samples"
    data = ConcatDataset([HumanView(human), roll])
    w = np.concatenate([np.full(len(human), a.human_frac / len(human)),
                        (1 - a.human_frac) * np.asarray(roll.weights) / np.sum(roll.weights)])
    sampler = WeightedRandomSampler(torch.from_numpy(w), num_samples=a.steps * a.batch_size, replacement=True)
    dl = DataLoader(data, batch_size=a.batch_size, sampler=sampler, num_workers=a.num_workers,
                    pin_memory=True, drop_last=True, persistent_workers=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=tcfg.get("weight_decay", 1e-2))
    ema = EMAModel(model, decay=tcfg.get("ema_decay", 0.999))
    weights = {k: tcfg.get(k, d) for k, d in (("w_pos", 5.0), ("w_rot", 1.0), ("w_g", 10.0), ("w_done", 0.2),
                                             ("w_flow", 1.0), ("w_grasp_head", 1.0))}
    amp = torch.bfloat16
    use_uv = tcfg.get("use_region_attn", False)
    step = 0
    for batch in dl:
        b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
        x1 = b["y_action"]
        B = x1.shape[0]
        lr = a.lr * min(1.0, (step + 1) / 200) * (0.5 * (1 + np.cos(np.pi * step / a.steps)) * 0.9 + 0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        x0 = torch.randn_like(x1)
        t = torch.rand((B, 1), device=dev)
        xt = (1 - t[..., None]) * x0 + t[..., None] * x1
        hkw = {"x_ict_hist": b["x_ict_hist"], "ict_mask_hist": b["ict_mask_hist"]} if hist else {}
        with torch.amp.autocast("cuda", dtype=amp):
            preds = model(x_rgb=b["x_rgb"], x_ict=b["x_ict"], ict_mask=b["ict_mask"], x_t=xt, t=t,
                          anchor_uv=b["anchor_uv"] if use_uv else None, **hkw)
            ld = model.compute_loss(preds, {"v_target": x1 - x0, "y_done": b["y_done"][:, -1, :],
                                            "y_g": x1[:, :, 9 * nh: 10 * nh]}, weights=weights,
                                    loss_lambdas={"lambda_foresight": 0.0, "lambda_contrastive": 0.0})
        opt.zero_grad(set_to_none=True)
        ld["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
        opt.step()
        ema.update()
        step += 1
        if step % 200 == 0 or step == 1:
            print(f"[practice] step {step}/{a.steps} loss {float(ld['loss']):.4f} lr {lr:.2e}", flush=True)
        if step >= a.steps:
            break

    os.makedirs(a.out, exist_ok=True)
    ema.apply_shadow()
    torch.save({"epoch": 0, "model": model.state_dict(), "practice_steps": step}, os.path.join(a.out, "latest.pt"))
    json.dump(tcfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    json.dump(stats, open(os.path.join(a.out, "dataset_stats.json"), "w"), indent=2)
    json.dump({"init_ckpt": os.path.realpath(a.init_ckpt), "practice": a.practice, "args": vars(a),
               "rollouts": roll.ep_stats, "human_sessions": len(paths)},
              open(os.path.join(a.out, "practice_meta.json"), "w"), indent=2)
    print("[practice] saved", a.out, flush=True)


if __name__ == "__main__":
    main()
