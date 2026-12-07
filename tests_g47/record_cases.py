"""Re-run selected dev-seed episodes with full logging and render videos (IDL G47 failure analysis).

python tests_g47/record_cases.py DIAG_DIR CKPT OUT_DIR [max_per_mode]
Picks episodes from a diag dir (ep_<seed>.json written with G47_DIAG_DIR) by per-arm outcome,
re-runs them with the same scene + episode seed as evaluate.py, saves episode logs and an mp4.
GPU nondeterminism means a re-run can end differently; the actual outcome is in the file name.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "simulation"))
sys.path.insert(0, HERE)

from analyze_diag import classify  # noqa: E402
from humanego_sim.env import load_config  # noqa: E402
from humanego_sim.runner import EpisodeRunner  # noqa: E402
from humanego_sim.replay import render_episode_video  # noqa: E402
from humanego_sim.sampling import sample_scenes  # noqa: E402


def main():
    diag, ckpt, out = sys.argv[1:4]
    per_mode = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    picks, seen = [], {}
    for f in sorted(glob.glob(os.path.join(diag, "ep_*.json"))):
        e = json.load(open(f))
        modes = {s: classify(v) for s, v in e["per_side"].items()}
        key = "all_success" if all(m == "success" for m in modes.values()) else \
            "+".join(f"{s}_{m}" for s, m in sorted(modes.items()) if m != "success")
        if seen.get(key, 0) < per_mode:
            seen[key] = seen.get(key, 0) + 1
            picks.append((e["seed"], key))
    print("picks:", picks, flush=True)
    cfg = load_config(None, {"profile": "tuned", "policy": {"ckpt": ckpt}})
    runner = EpisodeRunner(cfg)
    scenes = {}
    for ep_seed, key in picks:
        base_seed, idx = divmod(ep_seed, 1000)
        if base_seed not in scenes:
            scenes[base_seed] = sample_scenes(32, base_seed, cfg.get("mode", "bimanual"), 1.0)
        ld = os.path.join(out, f"ep{ep_seed}")
        r = runner.run(scene=scenes[base_seed][idx], seed=ep_seed, log_dir=ld, verbose=False, intro=False)
        now = {s: classify(v) for s, v in r.per_side.items()}
        tag = "_".join(f"{s}-{m}" for s, m in sorted(now.items()))
        p = render_episode_video(runner.env, ld, out_path=os.path.join(out, f"ep{ep_seed}_was-{key}_now-{tag}.mp4"))
        print(ep_seed, key, "->", tag, p, flush=True)


if __name__ == "__main__":
    main()
