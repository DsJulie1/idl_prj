"""Both-arm success with scene-level bootstrap 95% intervals (seeds averaged per scene), from results/sim_success.json.

    python summarize.py
"""
import json, os
import numpy as np

D = {}
for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/sim_success.json")))["runs"]:
    D.setdefault((r["scene_seed"], r["noise"], r["id"]), {})[r["train_seed"]] = np.array(r["success"])


def boot(x, n=10000, seed=0):
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.quantile(m, [.025, .975]) * 100


for sc in (9001, 9002):
    for nz in (0, 1):
        print(f"scene seed {sc}, {'perception noise' if nz else 'no noise'}")
        both = {i: np.stack([v[s] for s in sorted(v)]).min(2).mean(0) for (a, b, i), v in D.items() if (a, b) == (sc, nz)}
        for i, x in sorted(both.items(), key=lambda t: -t[1].mean()):
            lo, hi = boot(x); print(f"  {i:9s} {x.mean()*100:5.1f}  [{lo:4.1f}, {hi:4.1f}]  ({len(D[sc, nz, i])} train seed)")
        for a, b in (("Nuni", "B0"), ("Nuni", "B1"), ("Nuni", "released"), ("B0", "B0raw")):
            if b not in both: continue
            x = both[a] - both[b]; lo, hi = boot(x)
            print(f"  {a} - {b:8s} {x.mean()*100:+5.1f}  [{lo:+5.1f}, {hi:+5.1f}]")
