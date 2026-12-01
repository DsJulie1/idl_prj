"""IDL G47 single-arm benchmark table: python tests_g47/single_table.py ROOT/NAME [ROOT/BASE]
Two rates per condition, each successes / episodes with a 95% Wilson interval; with BASE also the paired McNemar p
and won/lost scenes:
  strict  = bread on the plate and the gripper open at the end (the simulator's success)
  placed  = placement completed: bread lifted, put on the plate and released, not picked up again, still on the
            plate at the end; the gripper may have closed again (done head never ended the episode)
Macro averages over in-distribution (id_*) and held-out (everything else)."""
import glob, json, math, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_diag import classify, mcnemar_p, placed_from_steps


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "ep_*.json")):
        e = json.load(open(f)); r = dict(e["per_side"]["right"])
        r["placed"] = placed_from_steps(e); out[e["seed"]] = r
    return out


def main():
    root, base = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    conds = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "*")) if os.path.isdir(p))
    order = ["id_default", "id_nuisance", "obj_bun", "obj_brioche", "obj_bagel", "obj_baguette", "rec_small",
             "rec_large", "rec_bowl", "rec_board", "app_table", "app_light", "combo"]
    conds = [c for c in order if c in conds] + [c for c in conds if c not in order]
    agg = {(m, g): [] for m in ("success", "placed") for g in ("id", "ood")}
    hdr = f"{'condition':14s} {'strict':>10s} {'95% CI':>11s} {'placed':>10s} {'95% CI':>11s}  top failures"
    print(hdr + ("   | vs base won/lost p: strict ; placed" if base else ""))
    for c in conds:
        r = load(os.path.join(root, c))
        if not r:
            continue
        n = len(r)
        line = f"{c:14s}"
        for m in ("success", "placed"):
            k = sum(bool(v[m]) for v in r.values())
            lo, hi = wilson(k, n)
            line += f" {k:4d} {100 * k / n:4.0f}%  [{100 * lo:3.0f},{100 * hi:3.0f}]"
            agg[(m, "id" if c.startswith("id_") else "ood")].append(k / n)
        fm = Counter(classify(v) for v in r.values() if not v["success"]).most_common(2)
        line += f"  {dict(fm)}"
        if base:
            b = load(os.path.join(base, c))
            com = set(r) & set(b)
            parts = []
            for m in ("success", "placed"):
                won = sum(bool(r[s][m]) and not b[s][m] for s in com)
                lost = sum(bool(b[s][m]) and not r[s][m] for s in com)
                parts.append(f"{won:3d}/{lost:<3d} p={mcnemar_p(lost, won):.3f}")
            line += "   | " + " ; ".join(parts)
        print(line)
    for (m, g), v in agg.items():
        if v:
            print(f"macro {g:3s} {'strict' if m == 'success' else 'placed'}: {100 * sum(v) / len(v):.1f}% over {len(v)} conditions")

if __name__ == "__main__":
    main()
