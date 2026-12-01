# -*- coding: utf-8 -*-
"""
Collect every sim / offline result into the tables and figures for the final report.

    python experiments/aggregate.py                       # runs/serve_bread/phase_adaptive -> experiments/results/

Tables (markdown + CSV in experiments/results/):
  exp1_main.md        Table 4 conditions at 100 % data: per-arm / right / left / both-arms success,
                      phase-level success (grasp, lift, transport, place), paired difference vs B0
  exp2_data_eff.md    success and held-out error at 25 / 50 / 100 % of the training demos
  exp3_phase_robust.md  phase-conditioned models with oracle / rule / corrupted / missing phase
  offline_phase_err.md  phase-attributed action error (by target-step phase)
Figures: fig_data_efficiency.png, fig_phase_error.png

Statistics: rates pool every scene of every training seed; "mean +- sd" is across training seeds;
Wilson 95 % intervals on pooled arms; paired comparisons match (training seed, scene seed, scene)
and use the simulator's exact McNemar test + scene-bootstrap CI (simulation/humanego_sim/stats.py).
"A beats B" requires McNemar p < 0.05 AND a bootstrap interval excluding 0.
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, os.path.join(REPO, "simulation"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import COND_DESC, parse_run_name  # noqa: E402
from humanego_sim.stats import paired, wilson  # noqa: E402

ORDER = ["REL", "B0", "B2", "S", "G", "A"]
# fixed categorical order (dataviz reference palette, light mode); REL is the neutral reference
COLORS = {"B0": "#257de0", "B2": "#f47230", "S": "#00b894", "G": "#f2a600", "A": "#ee7fac", "REL": "#9c9c9c"}
PHASES = ["approach", "grasp", "transport", "release"]


def load_sim(root):
    """{(cond, frac, tag): {train_seed: [results with unique pairing idx]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(os.path.join(root, "*", "sim", "*.json"))):
        run = os.path.basename(os.path.dirname(os.path.dirname(f)))
        meta = parse_run_name(run)
        if meta is None:
            continue
        d = json.load(open(f))
        tag, sseed = d["tag"], d["scene_seed"]
        for r in d["results"]:
            rr = dict(r)
            rr["idx"] = (meta["seed"], sseed, r["idx"])
            out[(meta["cond"] + meta["extra"], meta["frac"], tag)][meta["seed"]].append(rr)
    return out


def arm_rates(results):
    arms, right, left, both = [], [], [], []
    ph = {k: 0 for k in ("grasp", "lift", "transport", "place")}
    for r in results:
        ps = r.get("per_side")
        if not ps:
            ps = {"right": {"success": False}, "left": {"success": False}}
        oks = []
        for s, v in ps.items():
            ok = bool(v.get("success"))
            oks.append(ok)
            arms.append(ok)
            (right if s == "right" else left).append(ok)
            lifted = v.get("bread_max_z", 0.0) > 0.07
            tr = ok or (lifted and v.get("dist_to_plate_center", 1.0) <= 0.16)
            li = tr or lifted
            gr = li or bool(v.get("grasped"))
            for k, x in (("grasp", gr), ("lift", li), ("transport", tr), ("place", ok)):
                ph[k] += int(x)
        both.append(all(oks))
    n = max(len(arms), 1)
    return {"per_arm": np.mean(arms) if arms else 0.0, "k": int(sum(arms)), "n": len(arms),
            "right": np.mean(right) if right else 0.0, "left": np.mean(left) if left else 0.0,
            "both": np.mean(both) if both else 0.0, "both_k": int(sum(both)), "both_n": len(both),
            **{f"ph_{k}": v / n for k, v in ph.items()}}


def pct(x):
    return f"{100 * x:.1f}"


def summarize(by_seed):
    seeds = sorted(by_seed)
    per = [arm_rates(by_seed[s]) for s in seeds]
    pooled = arm_rates([r for s in seeds for r in by_seed[s]])
    lo, hi = wilson(pooled["k"], pooled["n"])
    blo, bhi = wilson(pooled["both_k"], pooled["both_n"])
    sd = lambda key: float(np.std([p[key] for p in per], ddof=1)) if len(per) > 1 else float("nan")
    return {"seeds": seeds, "pooled": pooled, "ci": (lo, hi), "both_ci": (blo, bhi),
            "sd_arm": sd("per_arm"), "sd_both": sd("both")}


def pair_vs(by_a, by_b):
    ra = [r for s in sorted(by_a) for r in by_a[s]]
    rb = [r for s in sorted(by_b) for r in by_b[s]]
    return paired(ra, rb)


def fmt_pair(p):
    if not p.get("n_scenes"):
        return "-", "-"
    lo, hi = p["boot95"]
    sig = " *" if p["mcnemar_p"] < 0.05 and (lo > 0 or hi < 0) else ""
    return f"{100 * p['diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{sig}", f"{p['mcnemar_p']:.3g}"


def write_table(path, header, rows, note=""):
    with open(path + ".md", "w") as f:
        if note:
            f.write(note.strip() + "\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"-> {path}.md")


def exp1(sim, out, tag="rules"):
    header = ["Cond.", "Model", "train seeds", "arms", "Per-arm % [95% CI]", "sd", "Right %", "Left %",
              "Both arms % [95% CI]", "Grasp %", "Lift %", "Transport %", "Place %", "Per-arm diff vs B0 (pts) [boot 95%]", "McNemar p"]
    rows = []
    base = sim.get(("B0", 100, tag))
    for c in ORDER:
        d = sim.get((c, 100, tag))
        if not d:
            continue
        s = summarize(d)
        p = s["pooled"]
        dv, pv = fmt_pair(pair_vs(d, base)) if (base and c not in ("B0", "REL")) else ("-", "-")
        rows.append([c, COND_DESC.get(c, ""), len(s["seeds"]), p["n"],
                     f"{pct(p['per_arm'])} [{pct(s['ci'][0])}, {pct(s['ci'][1])}]",
                     "-" if np.isnan(s["sd_arm"]) else pct(s["sd_arm"]),
                     pct(p["right"]), pct(p["left"]),
                     f"{pct(p['both'])} [{pct(s['both_ci'][0])}, {pct(s['both_ci'][1])}]",
                     pct(p["ph_grasp"]), pct(p["ph_lift"]), pct(p["ph_transport"]), pct(p["ph_place"]), dv, pv])
    write_table(os.path.join(out, "exp1_main"), header, rows,
                "Exp. 1 - serve_bread closed loop (tuned Trossen, bimanual), 100 % training demos, phase from the causal rules. "
                "Pooled over scene seeds and training seeds. * = McNemar p < 0.05 and bootstrap CI excludes 0.")


def exp2(sim, offline, out, tag="rules"):
    header = ["Cond.", "Train demos", "train seeds", "Per-arm % (mean +- sd)", "Both arms %", "Held-out pos. err (mm)",
              "Per-arm diff vs B0 same frac (pts)", "McNemar p"]
    rows, series = [], defaultdict(dict)
    for c in ORDER[1:]:
        for frac in (25, 50, 100):
            d = sim.get((c, frac, tag))
            if not d:
                continue
            s = summarize(d)
            per_seed = [arm_rates(d[x])["per_arm"] for x in s["seeds"]]
            off = [offline[(c, frac)][x]["pos_err_mm_mean"] for x in offline.get((c, frac), {})]
            base = sim.get(("B0", frac, tag))
            dv, pv = fmt_pair(pair_vs(d, base)) if (base and c != "B0") else ("-", "-")
            rows.append([c, f"{frac} %", len(s["seeds"]),
                         f"{pct(np.mean(per_seed))} +- {pct(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else '-'}",
                         pct(s["pooled"]["both"]), f"{np.mean(off):.1f}" if off else "-", dv, pv])
            series[c][frac] = (np.mean(per_seed), np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0.0)
    write_table(os.path.join(out, "exp2_data_eff"), header, rows,
                "Exp. 2 - data efficiency: nested 25 / 50 / 100 % subsets of the training demos, matched optimizer updates.")
    if any(len(v) > 1 for v in series.values()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for c, pts in series.items():
            if len(pts) < 2:          # 100 %-only conditions belong to Exp. 1, not to the curve
                continue
            xs = sorted(pts)
            ys = [100 * pts[x][0] for x in xs]
            es = [100 * pts[x][1] for x in xs]
            ax.errorbar(xs, ys, yerr=es, color=COLORS[c], lw=2, marker="o", ms=8, capsize=3, label=c,
                        markeredgecolor="white", markeredgewidth=2)
            ax.annotate(c, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color="#333333")
        ax.set_xticks([25, 50, 100])
        ax.set_xticklabels(["25 %", "50 %", "100 %"])
        ax.set_xlabel("training demonstrations")
        ax.set_ylabel("per-arm success (%)")
        ax.set_title("Data efficiency (mean +- sd over training seeds)", fontsize=10, loc="left")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_data_efficiency.png"), dpi=160)
        print(f"-> {os.path.join(out, 'fig_data_efficiency.png')}")


def exp3(sim, out):
    header = ["Cond.", "Phase input", "train seeds", "Per-arm %", "Both arms %", "Place %", "Per-arm diff vs rules (pts) [boot 95%]", "McNemar p"]
    rows = []
    tags = sorted({t for (_, f, t) in sim if f == 100})
    order = ["oracle", "rules"] + [t for t in tags if t not in ("oracle", "rules")]
    for c in ["B0", "B2", "G", "A"]:
        ref = sim.get((c, 100, "rules"))
        for t in order:
            d = sim.get((c, 100, t))
            if not d:
                continue
            s = summarize(d)
            dv, pv = fmt_pair(pair_vs(d, ref)) if (ref and t != "rules") else ("-", "-")
            rows.append([c, t, len(s["seeds"]), pct(s["pooled"]["per_arm"]), pct(s["pooled"]["both"]),
                         pct(s["pooled"]["ph_place"]), dv, pv])
    write_table(os.path.join(out, "exp3_phase_robust"), header, rows,
                "Exp. 3 - robustness to the phase estimate (same scenes). oracle = simulator ground truth; rules = causal "
                "estimator (deployed); unknown = phase withheld; random30 = 30 % of re-plans get a wrong phase; "
                "delay = phase from 0.9 s earlier. B0 ignores phase (sanity row: differences = GPU noise).")


def load_offline(root):
    out = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(root, "*", "offline", "heldout.json"))):
        meta = parse_run_name(os.path.basename(os.path.dirname(os.path.dirname(f))))
        if meta:
            out[(meta["cond"] + meta["extra"], meta["frac"])][meta["seed"]] = json.load(open(f))
    return out


def offline_table(offline, out):
    header = ["Cond.", "train seeds", "mean pos. err (mm)", "k=1", "k=50"] + [f"{p} (mm)" for p in PHASES] + ["unknown-phase input: mean (mm)"]
    rows, bars = [], {}
    for c in ORDER[1:]:
        d = offline.get((c, 100))
        if not d:
            continue
        v = list(d.values())
        m = lambda key: np.mean([x[key] for x in v])
        byp = [np.mean([x["by_target_phase"][p]["pos_err_mm"] for x in v if x["by_target_phase"][p]["pos_err_mm"] is not None] or [np.nan]) for p in PHASES]
        bars[c] = byp
        unk = []
        for x in v:
            f = os.path.join(x["run"], "offline", "heldout_unknown.json")
            if os.path.exists(f):
                unk.append(json.load(open(f))["pos_err_mm_mean"])
        rows.append([c, len(v), f"{m('pos_err_mm_mean'):.1f}", f"{m('pos_err_mm_k1'):.1f}", f"{m('pos_err_mm_kK'):.1f}"]
                    + [f"{b:.1f}" for b in byp] + [f"{np.mean(unk):.1f}" if unk else "-"])
    write_table(os.path.join(out, "offline_phase_err"), header, rows,
                "Phase-attributed action error on held-out demos (100 % data): every predicted future position is "
                "scored against the demo at t+k and grouped by the phase of that target step.")
    if bars:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        n = len(bars)
        w = 0.8 / n
        for i, (c, ys) in enumerate(bars.items()):
            xs = np.arange(len(PHASES)) + (i - (n - 1) / 2) * w
            ax.bar(xs, ys, width=w - 0.02, color=COLORS[c], label=c, edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(PHASES)))
        ax.set_xticklabels(PHASES)
        ax.set_ylabel("position error (mm)")
        ax.set_title("Held-out action error by phase of the target step", fontsize=10, loc="left")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8, ncol=n)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_phase_error.png"), dpi=160)
        print(f"-> {os.path.join(out, 'fig_phase_error.png')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "runs", "serve_bread", "phase_adaptive"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sim = load_sim(args.root)
    offline = load_offline(args.root)
    print(f"sim result groups: {len(sim)}  offline groups: {len(offline)}")
    for k in sorted(sim, key=str):
        print(f"   {k}: training seeds {sorted(sim[k])}")
    exp1(sim, args.out)
    exp2(sim, offline, args.out)
    exp3(sim, args.out)
    offline_table(offline, args.out)


if __name__ == "__main__":
    main()
