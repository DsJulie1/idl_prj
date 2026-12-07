"""IDL G47 diagnostics: paired per-scene comparison + sim attention / ICT statistics.

Usage: python tests_g47/analyze_diag.py OUT.json base=DIR A=DIR content=DIR [--train A=snap.json ...]
Each DIR holds ep_<seed>.json files written by the runner when G47_DIAG_DIR is set.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

PHASES = ["approach", "onset", "transport", "release", "unknown"]
TYPES = ["hand", "anchor", "other"]


def classify(r):  # same rules as humanego_sim.evaluate.classify_failure
    if r.get("success"):
        return "success"
    if not r.get("grasped"):
        return "never_closed"
    if r.get("bread_max_z", 1.0) <= 0.07:
        return "grasp_missed"
    if r.get("dist_to_plate_center", 1.0) > 0.16:
        return "dropped_in_transit"
    if r.get("done_reason") == "timeout":
        return "timeout_after_place" if r.get("placed") else "timeout"
    return "rim_or_edge"


def placed_from_steps(e, hold_steps=2):
    """Placement-completed for episodes recorded before runner.py logged it ('placed'), rebuilt from the diag
    steps (one per policy call, ~0.3 s): after the bread was lifted above 7 cm, the gripper is open with the bread
    over the plate and below 12 cm for hold_steps consecutive steps; afterwards it is not lifted > 3 cm again, and it
    is on the plate at the end. Approximation: 'over the plate' is a circle of the plate radius (for the board the
    half diagonal of its rectangle) and the table-contact test uses the final lowest_z only."""
    r = e["per_side"]["right"]
    if "placed" in r:
        return bool(r["placed"] or r["success"])
    if r["success"]:
        return True
    R = r.get("plate_reach", 0.16) - 0.0375
    st = [s for s in e["steps"] if "ee_w" in s]
    lifted, run, z0 = False, 0, None
    for s in st:
        b, pl = s["bread_w"], s["plate_w"]
        if z0 is not None:
            if b[2] > z0 + 0.03:
                return False
            continue
        if b[2] > 0.07:
            lifted = True
        ok = lifted and s["gv"] < 0.5 and ((b[0] - pl[0]) ** 2 + (b[1] - pl[1]) ** 2) ** 0.5 < R and b[2] < 0.12
        run = run + 1 if ok else 0
        if run >= hold_steps:
            z0 = b[2]
    return bool(z0 is not None and r["dist_to_plate_center"] < R and r["lowest_z"] > 0.003 and r["bread_z"] < 0.12)


def load(d):
    eps = {}
    for f in glob.glob(os.path.join(d, "ep_*.json")):
        e = json.load(open(f))
        eps[e["seed"]] = e
    return eps


def mcnemar_p(b, c):  # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(base, other):
    out = {"by_side": {}, "discordant": []}
    for side in ("right", "left"):
        b_only = o_only = both = neither = 0
        for s in sorted(set(base) & set(other)):
            rb, ro = base[s]["per_side"].get(side), other[s]["per_side"].get(side)
            if rb is None or ro is None:
                continue
            sb, so = bool(rb["success"]), bool(ro["success"])
            both += sb and so
            neither += (not sb) and (not so)
            if sb and not so:
                b_only += 1
                out["discordant"].append({"seed": s, "side": side, "lost": classify(ro)})
            if so and not sb:
                o_only += 1
        out["by_side"][side] = {"both_ok": both, "base_only": b_only, "model_only": o_only, "both_fail": neither,
                                "mcnemar_p": round(mcnemar_p(b_only, o_only), 4)}
    modes = defaultdict(lambda: defaultdict(int))
    for d in out["discordant"]:
        modes[d["side"]][d["lost"]] += 1
    out["lost_modes"] = {k: dict(v) for k, v in modes.items()}
    return out


def attn_stats(eps):
    """mean pose weight per side x phase x token type (20-d ICT: comp 0 = pose, 1 = hand)."""
    acc = defaultdict(list)
    for e in eps.values():
        for st in e["steps"]:
            if st["attn"] is None:
                continue
            for ti, tn in enumerate(TYPES):
                acc[(st["side"], PHASES[st["phase"]], tn)].append(st["attn"][ti][0])
    return {f"{s}/{p}/{t}": [round(float(np.mean(v)), 3), len(v)] for (s, p, t), v in sorted(acc.items())}


def ict_stats(eps):
    """per side x phase x token type: mean/std of the pose (1:10) and hand-relative (10:19) blocks."""
    acc = defaultdict(list)
    for e in eps.values():
        for st in e["steps"]:
            x, m = np.asarray(st["ict"]), np.asarray(st["mask"]).astype(bool)
            for row, ok in zip(x, m):
                if not ok:
                    continue
                tid = int(round(row[0]))
                tn = "hand" if tid in (1, 2) else "anchor" if tid == 3 else "other"
                acc[(st["side"], PHASES[st["phase"]], tn)].append(row[1:19])
    out = {}
    for k, v in sorted(acc.items()):
        v = np.stack(v)
        out["/".join(k)] = {"n": len(v), "pose_mean": v[:, :9].mean(0).round(3).tolist(),
                            "hand_mean": v[:, 9:].mean(0).round(3).tolist(),
                            "pose_std": v[:, :9].std(0).round(3).tolist(), "hand_std": v[:, 9:].std(0).round(3).tolist()}
    return out


def phase_time(eps):
    """fraction of policy steps per side x phase (does one side spend much longer somewhere?)."""
    acc = defaultdict(lambda: defaultdict(int))
    for e in eps.values():
        for st in e["steps"]:
            acc[st["side"]][PHASES[st["phase"]]] += 1
    return {s: {p: n for p, n in v.items()} for s, v in acc.items()}


def main():
    out_path, rest = sys.argv[1], sys.argv[2:]
    runs, train = {}, {}
    tgt = runs
    for a in rest:
        if a == "--train":
            tgt = train
            continue
        k, v = a.split("=", 1)
        tgt[k] = v
    eps = {k: load(v) for k, v in runs.items()}
    rep = {"n_eps": {k: len(v) for k, v in eps.items()}, "paired": {}, "attn": {}, "ict": {}, "phase_steps": {}}
    for k, v in eps.items():
        rep["phase_steps"][k] = phase_time(v)
        rep["ict"][k] = ict_stats(v)
        if k != "base":
            rep["paired"][k] = paired(eps["base"], v)
            rep["attn"][k] = attn_stats(v)
    for k, f in train.items():  # held-out attention from the trainer's eval snapshot (attn_<phase>_<type>_<comp>)
        snap = json.load(open(f))
        if isinstance(snap, list):
            snap = snap[-1]
        rep.setdefault("attn_train", {})[k] = {kk.split("_", 1)[1]: round(vv, 3) for kk, vv in snap.items()
                                               if kk.startswith(("attn_", "gate_")) and kk.endswith("_pose")}
    json.dump(rep, open(out_path, "w"), indent=1)
    for k, p in rep["paired"].items():
        print(k, json.dumps(p["by_side"]), "lost:", json.dumps(p["lost_modes"]))
    for k, a in rep["attn"].items():
        print("attn", k, json.dumps(a))
    print("train", json.dumps(rep.get("attn_train", {})))


if __name__ == "__main__":
    main()
