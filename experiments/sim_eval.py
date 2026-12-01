# -*- coding: utf-8 -*-
"""
Closed-loop success of a trained policy in the MuJoCo serve_bread simulator (mid-term report Sec. 4-5).

Same protocol as the mid-term baseline (Table 5): tuned Trossen WidowX AI controller + grasp skill,
bimanual (one right-hand model drives both arms; the left arm sees a mirrored image), randomized
scenes from the development seeds. Every condition is run on the SAME scenes (common random
numbers), so experiments/aggregate.py can use paired tests.

    # a trained run (phase from the causal rules, as deployed)
    python experiments/sim_eval.py --run runs/serve_bread/phase_adaptive/G_s0_f100 --seeds 7777 8888
    # the released checkpoint (mid-term number: 65.6 % both arms on seed 7777)
    python experiments/sim_eval.py --ckpt checkpoints/serve_bread/latest.pt --out runs/serve_bread/phase_adaptive/REL_s0_f100
    # Exp. 3: phase source / corruption
    python experiments/sim_eval.py --run ... --phase_source oracle --tag oracle
    python experiments/sim_eval.py --run ... --corrupt '{"mode": "random", "p": 0.3}' --tag rand30

Writes <run>/sim/<tag>_seed<seed>.json  ({"stats", "results", "overrides"}).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, os.path.join(REPO, "simulation")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MUJOCO_GL", "egl")


def _slim(results):
    keep = ("success", "dist_to_plate_center", "lowest_z", "success_strict", "bread_z", "grasped",
            "bread_max_z", "done_reason", "phase_first_t", "events")
    out = []
    for r in results:
        rr = {k: r[k] for k in ("idx", "seed", "scene", "success", "duration", "wall", "error") if k in r}
        if "per_side" in r:
            rr["per_side"] = {s: {k: v.get(k) for k in keep if k in v} for s, v in r["per_side"].items()}
        out.append(rr)
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="training run folder (latest.pt + config.json + dataset_stats.json)")
    g.add_argument("--ckpt", help="any checkpoint path (config.json + dataset_stats.json next to it)")
    ap.add_argument("--out", default=None, help="where to put sim/ (default: the run folder)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7777, 8888])
    ap.add_argument("--n", type=int, default=32, help="scenes per seed (mid-term: 32)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--profile", default="tuned")
    ap.add_argument("--robot", default="trossen_wxai")
    ap.add_argument("--mode", default="bimanual")
    ap.add_argument("--phase_source", default="rules", choices=["rules", "oracle"])
    ap.add_argument("--corrupt", default=None, help='JSON, e.g. {"mode": "random", "p": 0.3}')
    ap.add_argument("--tag", default=None, help="result name (default: phase source + corruption)")
    ap.add_argument("--set", action="append", default=[], help="extra sim overrides key.sub=JSON")
    ap.add_argument("--log", action="store_true", help="also save every episode (large) under <out>/sim/<tag>_seed<seed>/")
    ap.add_argument("--final", action="store_true", help="allow reserved seeds 9001-9099 (final report only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    from humanego_sim.evaluate import evaluate
    from humanego_sim.stats import check_seed, fmt_rate
    check_seed(args.seeds, args.final)

    ckpt = os.path.abspath(os.path.join(args.run, "latest.pt") if args.run else args.ckpt)
    if not os.path.exists(ckpt):
        sys.exit(f"checkpoint not found: {ckpt}")
    out_root = args.out or args.run or os.path.dirname(ckpt)
    corrupt = json.loads(args.corrupt) if args.corrupt else None
    tag = args.tag or (args.phase_source + ("" if not corrupt else "_" + corrupt.get("mode", "x")
                                            + (f"{int(100 * corrupt['p'])}" if "p" in corrupt else "")
                                            + (f"{corrupt['delay_s']}s" if "delay_s" in corrupt else "")))
    ov = {"profile": args.profile, "robot": args.robot, "mode": args.mode,
          "policy": {"ckpt": ckpt},
          "phase": {"source": args.phase_source, "corrupt": corrupt or {"mode": "none"}}}
    for s in args.set:
        k, v = s.split("=", 1)
        cur = ov
        for p in k.split(".")[:-1]:
            cur = cur.setdefault(p, {})
        cur[k.split(".")[-1]] = json.loads(v)

    os.makedirs(os.path.join(out_root, "sim"), exist_ok=True)
    for seed in args.seeds:
        path = os.path.join(out_root, "sim", f"{tag}_seed{seed}.json")
        if args.skip_existing and os.path.exists(path):
            print(f"[sim_eval] exists, skipping: {path}")
            continue
        t0 = time.time()
        log_root = os.path.join(out_root, "sim", f"{tag}_seed{seed}") if args.log else None
        st = evaluate(ov, n_episodes=args.n, workers=args.workers, seed=seed, device=args.device,
                      log_root=log_root, verbose=True, log_images=False)
        results = st.pop("results")
        errs = [r for r in results if "error" in r]
        if errs:
            print(f"[sim_eval] WARNING: {len(errs)} episodes raised; first:\n{errs[0].get('trace', errs[0]['error'])}")
        with open(path, "w") as f:
            json.dump({"stats": st, "results": _slim(results), "overrides": ov, "ckpt": ckpt,
                       "tag": tag, "scene_seed": seed, "n": args.n}, f, indent=1)
        ci = st["ci"]
        ps = st["phase_success"]
        print(f"[sim_eval] {tag} seed {seed}: per-arm {fmt_rate(ci['per_arm']['k'], ci['per_arm']['n'])} | "
              f"both {fmt_rate(ci['both']['k'], ci['both']['n'])} | right/left {st['side_success']} | "
              f"lift {ps['lift']['rate']:.2f} transport {ps['transport']['rate']:.2f} place {ps['place']['rate']:.2f} "
              f"| {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
