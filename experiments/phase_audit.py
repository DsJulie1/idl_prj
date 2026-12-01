# -*- coding: utf-8 -*-
"""
Validate the rule-based phase labels on TRAINING demonstrations (mid-term report Sec. 3.5, Table 3)
and pick their thresholds (never on the eval demos).

For every training demo it runs the causal estimator (utils/phase.py) and reports
  * coverage: fraction of frames per phase,
  * ordering: share of demos whose phases appear in the order approach -> grasp -> transport -> release,
  * flicker: number of phase segments per demo (4 is ideal),
and with --sweep a small grid over the thresholds, ranked by (ordered share, fewest segments).
--plot writes per-demo timelines (hand-bread / hand-plate distance, grasp flag, phase) to check the
labels against the trajectories by eye.

    python experiments/phase_audit.py                      # defaults, training demos of the split
    python experiments/phase_audit.py --sweep --plot 6
Writes experiments/results/phase_audit.json (+ phase_timelines.png).
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from utils.phase import (NUM_PHASES, PHASE_NAMES, PhaseRuleConfig, label_demo_frames,  # noqa: E402
                         summarize_labels)
from utils.utils_io import read_json  # noqa: E402


def load_demo(session_dir: str):
    all_data = os.path.join(session_dir, "preprocess", "all_data")
    frames = []
    for fn in sorted(d for d in os.listdir(all_data) if d.isdigit()):
        d = read_json(os.path.join(all_data, fn, "training_data.json"))
        if d is not None:
            frames.append({"metadata": d.get("metadata", {}),
                           "entities": {"hands": (d.get("entities", {}) or {}).get("hands"),
                                        "objects": (d.get("entities", {}) or {}).get("objects", {})}})
    return frames


def audit(demos, cfg: PhaseRuleConfig, side: str):
    per, frac = [], np.zeros(NUM_PHASES)
    for name, frames in demos.items():
        lab = label_demo_frames(frames, hand_side=side, cfg=cfg)
        s = summarize_labels(lab)
        s["demo"] = name
        per.append(s)
        frac += np.array([s["frac"][p] for p in PHASE_NAMES])
    n = max(len(per), 1)
    return {"n_demos": len(per),
            "ordered_share": float(np.mean([s["full_ordered"] for s in per])) if per else 0.0,
            "mean_segments": float(np.mean([s["n_segments"] for s in per])) if per else 0.0,
            "mean_frac": {p: float(frac[i] / n) for i, p in enumerate(PHASE_NAMES)},
            "per_demo": per}


def plot(demos, cfg, side, out_png, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(demos)[:k]
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.1 * len(names)), squeeze=False)
    colors = ["#bbbbbb", "#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    for ax, name in zip(axes[:, 0], names):
        fr = demos[name]
        lab = label_demo_frames(fr, hand_side=side, cfg=cfg)
        t, dhb, dhp, g = [], [], [], []
        for i, d in enumerate(fr):
            md = d["metadata"]
            t.append(float(md.get("idx", i)) / float(md.get("fps", 30) or 30))
            h = (d["entities"].get("hands") or {}).get(side)
            ob = d["entities"].get("objects") or {}
            if h is None or "obj1" not in ob:
                dhb.append(np.nan); dhp.append(np.nan); g.append(np.nan)
                continue
            hp = np.asarray(h["T_hand_to_world"])[:3, 3]
            dhb.append(np.linalg.norm(hp - np.asarray(ob["obj1"]["T_obj_to_world"])[:3, 3]))
            dhp.append(np.linalg.norm(hp - np.asarray(ob["obj2"]["T_obj_to_world"])[:3, 3]) if "obj2" in ob else np.nan)
            g.append(float(h.get("grasp", 0)))
        for i in range(len(t) - 1):
            ax.axvspan(t[i], t[i + 1], color=colors[lab[i]], alpha=0.35, lw=0)
        ax.plot(t, dhb, color="#333333", lw=1.2, label="|hand - bread| (m)")
        ax.plot(t, dhp, color="#333333", lw=1.2, ls="--", label="|hand - plate| (m)")
        ax.plot(t, 0.3 * np.asarray(g), color="#d62728", lw=1.0, label="grasp x 0.3")
        ax.set_title(name, fontsize=8, loc="left")
        ax.set_ylim(0, 0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.35) for c in colors]
    axes[0, 0].legend(handles + axes[0, 0].get_lines(), PHASE_NAMES + [l.get_label() for l in axes[0, 0].get_lines()],
                      fontsize=7, ncol=4, loc="upper right")
    axes[-1, 0].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"-> {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_file", default=os.path.join(HERE, "splits", "serve_bread.json"))
    ap.add_argument("--data_root", default=os.path.join(REPO, "data"))
    ap.add_argument("--subset", default="train", choices=["train", "eval"],
                    help="choose thresholds on train only; 'eval' is for a final sanity check")
    ap.add_argument("--side", default="right")
    ap.add_argument("--rules", default="{}", help="PhaseRuleConfig overrides (JSON)")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--plot", type=int, default=0, help="plot the first N demos")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    split = json.load(open(args.split_file))
    root = os.path.join(args.data_root, split["task"], split.get("source", "aria"))
    names = split["train_order"] if args.subset == "train" else split["eval"]
    demos = {}
    for n in names:
        p = os.path.join(root, n)
        if os.path.isdir(os.path.join(p, "preprocess", "all_data")):
            demos[n] = load_demo(p)
    if not demos:
        sys.exit(f"no demos found under {root}")
    print(f"{len(demos)} {args.subset} demos")

    base = PhaseRuleConfig.from_dict(json.loads(args.rules))
    res = {"subset": args.subset, "rules": base.to_dict(), "audit": audit(demos, base, args.side)}
    a = res["audit"]
    print(f"defaults: ordered {100 * a['ordered_share']:.0f} % | segments {a['mean_segments']:.1f} | "
          f"frac " + " ".join(f"{k} {100 * v:.0f}%" for k, v in a["mean_frac"].items()))
    bad = [s for s in a["per_demo"] if not s["full_ordered"]]
    for s in bad[:8]:
        print(f"   not ordered: {s['demo']}: {' > '.join(s['sequence'])}")

    if args.sweep:
        grid = {"near_bread": [0.08, 0.12, 0.16], "pickup_radius": [0.03, 0.05, 0.08], "near_plate": [0.12, 0.15, 0.20]}
        rows = []
        for vals in itertools.product(*grid.values()):
            d = dict(zip(grid, vals))
            cfg = PhaseRuleConfig.from_dict({**base.to_dict(), **d})
            au = audit(demos, cfg, args.side)
            rows.append({**d, "ordered_share": au["ordered_share"], "mean_segments": au["mean_segments"],
                         "frac": au["mean_frac"]})
        rows.sort(key=lambda r: (-r["ordered_share"], r["mean_segments"]))
        res["sweep"] = rows
        print("best thresholds (ordered share, segments):")
        for r in rows[:5]:
            print(f"   near_bread {r['near_bread']} pickup {r['pickup_radius']} near_plate {r['near_plate']}: "
                  f"{100 * r['ordered_share']:.0f} % ordered, {r['mean_segments']:.1f} segments")
        print("-> put the chosen values in phase_rules of cfg/training/serve_bread/phase_adaptive/*.yaml")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"phase_audit_{args.subset}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if args.plot:
        plot(demos, base, args.side, os.path.join(args.out, f"phase_timelines_{args.subset}.png"), args.plot)


if __name__ == "__main__":
    main()
