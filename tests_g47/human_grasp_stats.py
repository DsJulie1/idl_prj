"""IDL G47: where does the human hand sit relative to the bread when the grasp starts?

python tests_g47/human_grasp_stats.py DATA_ROOT [out.json]
DATA_ROOT = data/serve_bread/aria. For every session: the first frame where the right hand's grasp turns on
(and stays on for >= 5 frames); the bread is the object whose keypoints move the most over the session.
Reports the hand-frame origin (the point the policy predicts; the sim's ee_w / pred_w are the same point)
relative to the bread's keypoint centre, in a gravity-aligned frame (world z), plus the bread's keypoint
extent (height), so the offset can be expressed either absolutely or relative to the object's top / bottom.
"""
import glob
import json
import os
import sys

import numpy as np


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def main():
    root = sys.argv[1]
    rows = []
    for sess in sorted(glob.glob(os.path.join(root, "mps_serve_bread_*_vrs"))):
        fr = sorted(glob.glob(os.path.join(sess, "preprocess", "all_data", "*", "training_data.json")))
        D = [load(f) for f in fr]
        D = [d for d in D if d and "right" in (d.get("entities", {}).get("hands") or {})]
        if len(D) < 20:
            continue
        g = np.array([float(d["entities"]["hands"]["right"]["grasp"]) > 0.5 for d in D])
        on = [i for i in range(1, len(g) - 5) if not g[i - 1] and g[i:i + 5].all()]
        if not on:
            continue
        i = on[0]
        objs = D[i].get("entities", {}).get("objects", {})
        h = np.asarray(D[i]["entities"]["hands"]["right"]["T_hand_to_world"], float)[:3, 3]
        pos = {k: np.asarray(D[max(0, i - 3)]["entities"]["objects"][k]["T_obj_to_world"], float)[:3, 3]
               for k in objs if k in D[max(0, i - 3)].get("entities", {}).get("objects", {})}
        if not pos:
            continue
        bk = min(pos, key=lambda k: np.linalg.norm(pos[k] - h))      # the object the hand closes on
        c = pos[bk]
        o = [v for k, v in pos.items() if k != bk]
        rows.append({"sess": os.path.basename(sess), "bread_key": bk, "t_on": i,
                     "dxy": float(np.linalg.norm(h[:2] - c[:2])), "dz_center": float(h[2] - c[2]),
                     "d3": float(np.linalg.norm(h - c)),
                     "other_dz": float(o[0][2] - c[2]) if o else None,
                     "hand_rel": (h - c).round(4).tolist()})
    if not rows:
        print("no sessions"); return
    A = lambda k: np.array([r[k] for r in rows])
    print(f"{len(rows)} sessions; bread key counts:", {k: sum(r['bread_key'] == k for r in rows) for k in set(A('bread_key'))})
    for k in ("dxy", "dz_center", "d3", "other_dz"):
        v = A(k) * 100
        print(f"{k:10s} median {np.median(v):6.1f} cm   IQR [{np.percentile(v, 25):6.1f}, {np.percentile(v, 75):6.1f}]")
    if len(sys.argv) > 2:
        json.dump(rows, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
