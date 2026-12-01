# -*- coding: utf-8 -*-
"""
Fixed demonstration-level split for every experiment (mid-term report Sec. 3.6):
~80/20 train/eval by demonstration, and ONE fixed training order so the 25 / 50 / 100 % subsets
are nested (the 25 % demos are inside the 50 % demos, which are inside 100 %).

    python experiments/make_split.py                      # -> experiments/splits/serve_bread.json
    python experiments/make_split.py --task water_flowers

Recording 000 (HumanEgo's own held-out demo) is always in the eval set. The released checkpoint was
trained on 001-060, so it HAS seen our other eval demos: do not compare its offline (held-out)
errors with models trained on this split; its closed-loop sim numbers are fine as a reference.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="serve_bread")
    ap.add_argument("--n_sessions", type=int, default=61, help="recordings 000..N-1 on the hub")
    ap.add_argument("--eval_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_root", default=None, help="optional: check that every session exists here")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    names = [f"mps_{args.task}_{i:03d}_vrs" for i in range(args.n_sessions)]
    rest = names[1:]
    perm = list(np.random.default_rng(args.seed).permutation(len(rest)))
    n_eval = int(round(args.eval_frac * len(names)))
    eval_names = sorted([names[0]] + [rest[i] for i in perm[: n_eval - 1]])
    train_order = [rest[i] for i in perm[n_eval - 1:]]
    n = len(train_order)
    split = {
        "task": args.task, "source": "aria", "seed": args.seed,
        "eval": eval_names,
        "train_order": train_order,
        "nested_subsets": {f"{int(f * 100)}%": train_order[: max(1, int(round(f * n)))] for f in (0.25, 0.5, 1.0)},
        "note": "train on train_order[:round(frac*N)]; eval demos are never trained on; "
                "normalization stats and phase thresholds come from the training subset only",
    }
    if args.data_root:
        root = os.path.join(args.data_root, args.task, "aria")
        miss = [s for s in eval_names + train_order if not os.path.isdir(os.path.join(root, s))]
        print(f"missing sessions under {root}: {len(miss)} {miss[:5]}")
    out = args.out or os.path.join(HERE, "splits", f"{args.task}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(split, f, indent=1)
    print(f"wrote {out}: eval={len(eval_names)} train={n} "
          f"(25%={len(split['nested_subsets']['25%'])}, 50%={len(split['nested_subsets']['50%'])})")
