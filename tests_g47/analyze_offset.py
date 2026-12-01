"""IDL G47: where does an arm's placement offset come from?  (diag dirs written with the world-frame fields)

python tests_g47/analyze_offset.py DIAG_DIR [DIAG_DIR ...]

For every arm that grasped, at its release (last policy call with the gripper closed before it opens, or the
last call): offsets in the world xy plane, per side (median and spread):
  intent   policy's predicted chunk end  - plate centre   (where the policy wants the hand)
  hand     hand (EE + T_align) at release - plate centre  (where the hand actually is)
  track    hand at release - predicted point of the previous call (controller / IK tracking)
  carry    bread centre - hand at release                  (where the bread sits in the gripper)
  final    bread centre after the episode - plate centre   (what success is judged on)
  belief   policy's believed plate pos - true plate centre (perception error of the plate)
"""
import glob
import json
import os
import sys

import numpy as np


def release_step(steps):
    closed = [i for i, s in enumerate(steps) if s.get("gv", 0) > 0.5 and "ee_w" in s]
    if not closed:
        return None
    for i in closed:
        if i + 1 < len(steps) and steps[i + 1].get("gv", 1) < 0.5 and i > closed[0]:
            return i
    return closed[-1]


def main():
    rows = {"right": [], "left": []}
    for d in sys.argv[1:]:
        for f in sorted(glob.glob(os.path.join(d, "ep_*.json"))):
            e = json.load(open(f))
            for side in ("right", "left"):
                st = [s for s in e["steps"] if s["side"] == side]
                r = e["per_side"].get(side)
                if r is None or not r.get("grasped"):
                    continue
                i = release_step(st)
                if i is None:
                    continue
                s = st[i]
                pl = np.asarray(s["plate_w"][:2])
                ee = np.asarray(s["ee_w"][:2])
                bw = np.asarray(s["bread_w"][:2])
                row = {"intent": np.asarray(s["pred_w"][-1][:2]) - pl if s.get("pred_w") else None,
                       "hand": ee - pl, "carry": bw - ee,
                       "track": ee - np.asarray(st[i - 1]["pred_w"][0][:2]) if i > 0 and st[i - 1].get("pred_w") else None}
                bel = [v for k, v in s.get("belief_w", {}).items() if np.linalg.norm(np.asarray(v[:2]) - pl) < 0.1]
                row["belief"] = np.asarray(bel[0][:2]) - pl if bel else None
                row["final_d"] = r.get("dist_to_plate_center")
                row["success"] = bool(r.get("success"))
                rows[side].append(row)
    for side, rs in rows.items():
        print(f"== {side}: {len(rs)} grasped arms, success {sum(r['success'] for r in rs)}")
        for k in ("intent", "hand", "track", "carry", "belief"):
            v = np.stack([r[k] for r in rs if r[k] is not None]) if any(r[k] is not None for r in rs) else None
            if v is None:
                continue
            n = np.linalg.norm(v, axis=1)
            print(f"  {k:7s} median xy [{np.median(v[:, 0]) * 100:+5.1f} {np.median(v[:, 1]) * 100:+5.1f}] cm"
                  f"  |norm| median {np.median(n) * 100:4.1f} cm  p75 {np.percentile(n, 75) * 100:4.1f}  (n={len(v)})")
        fd = [r["final_d"] for r in rs if r["final_d"] is not None]
        print(f"  final   |bread-plate| median {np.median(fd) * 100:4.1f} cm  p75 {np.percentile(fd, 75) * 100:4.1f}")


if __name__ == "__main__":
    main()
