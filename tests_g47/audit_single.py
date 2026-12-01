"""IDL G47 success-label audit for the single-arm benchmark.

python tests_g47/audit_single.py DIAG_DIR CKPT OUT_DIR [per_mode] [variation_json] [--set k=v ...]
Picks up to per_mode episodes per outcome (success, grasp_missed, ...) from a diag dir, re-runs them with the
same scene and episode seed (single-arm runs are deterministic), renders an mp4 and a key-frame strip
(start, 1/3, 2/3, end) with the label written on it, for checking the label by eye.
env PROFILE (default production).
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "simulation"))
sys.path.insert(0, os.path.join(REPO, "simulation", "scripts"))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402

from analyze_diag import classify  # noqa: E402
from evaluate import parse_sets  # noqa: E402
from humanego_sim.env import load_config  # noqa: E402
from humanego_sim.replay import render_episode_video  # noqa: E402
from humanego_sim.runner import EpisodeRunner  # noqa: E402
from humanego_sim.sampling import sample_scenes  # noqa: E402


def strip(mp4, label, out_png):
    rd = imageio.get_reader(mp4)
    fr = [f for f in rd]
    idx = [0, len(fr) // 3, 2 * len(fr) // 3, len(fr) - 1]
    tiles = [cv2.resize(np.asarray(fr[i]), (480, 360)) for i in idx]
    img = np.concatenate(tiles, 1).copy()
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    imageio.imwrite(out_png, img)


def main():
    sets, a = [], sys.argv[1:]
    for i, x in enumerate(a):
        if x == "--set":
            sets.append(a[i + 1])
    pos = [x for i, x in enumerate(a) if x != "--set" and (i == 0 or a[i - 1] != "--set")]
    diag, ckpt, out = pos[:3]
    per_mode = int(pos[3]) if len(pos) > 3 else 2
    variation = json.loads(pos[4]) if len(pos) > 4 else {}
    os.makedirs(out, exist_ok=True)
    picks, seen = [], {}
    for f in sorted(glob.glob(os.path.join(diag, "ep_*.json"))):
        e = json.load(open(f))
        m = classify(e["per_side"]["right"])
        if seen.get(m, 0) < per_mode:
            seen[m] = seen.get(m, 0) + 1
            picks.append((e["seed"], m))
    print("picks:", picks, flush=True)
    ov = parse_sets(sets)
    ov.setdefault("profile", os.environ.get("PROFILE", "production"))
    ov["mode"] = "single"
    ov.setdefault("policy", {})["ckpt"] = ckpt
    cfg = load_config(None, ov)
    runner = EpisodeRunner(cfg)
    scenes = {}
    for ep_seed, was in picks:
        base, idx = divmod(ep_seed, 1000)
        if base not in scenes:
            scenes[base] = sample_scenes(64, base, "single", 1.0, variation=variation)
        ld = os.path.join(out, f"ep{ep_seed}")
        r = runner.run(scene=scenes[base][idx], seed=ep_seed, log_dir=ld, verbose=False, intro=False)
        now = classify(r.per_side["right"])
        mp4 = render_episode_video(runner.env, ld, out_path=os.path.join(out, f"ep{ep_seed}_{now}.mp4"))
        strip(mp4, f"ep{ep_seed} label={now} (eval: {was})", os.path.join(out, f"ep{ep_seed}_{now}.png"))
        print(ep_seed, was, "->", now, flush=True)


if __name__ == "__main__":
    main()
