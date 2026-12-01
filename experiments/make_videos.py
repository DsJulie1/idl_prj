# -*- coding: utf-8 -*-
"""
Presentation videos for the phase-adaptive experiments (MP4, H.264, 30 fps).

Subcommands
-----------
rollout   Several policies / phase settings on the SAME simulated scene, side by side. Each panel shows
          the third-person view, the policy's input image, the causal phase of each arm as a growing
          timeline, the S/G/A block weights (hand / bread token) at every re-plan, and the outcome.
pick      Scenes where policy B succeeded and policy A did not (from the sim_eval JSONs), i.e. good
          candidates for `rollout`. Paired by scene, so it lists the McNemar discordant pairs.
demo      A human demonstration with the phase labels the training data gets (utils/phase.py).

Panel spec for rollout:  "LABEL|RUN_OR_CKPT[|PHASE]"
    RUN_OR_CKPT   a run folder (latest.pt inside) or a checkpoint path
    PHASE         rules (default) | oracle | unknown | random:0.3 | delay:0.9

    # baseline vs. gate vs. attention, one scene of dev seed 7777
    python experiments/make_videos.py rollout --scene_seed 7777 --idx 5 \
        --panel "B0 baseline|runs/serve_bread/phase_adaptive/B0_s0_f100" \
        --panel "G phase gating|runs/serve_bread/phase_adaptive/G_s0_f100" \
        --panel "A component attention|runs/serve_bread/phase_adaptive/A_s0_f100" \
        --title "Exp. 1: same scene, three encoders" --out experiments/videos/exp1_s7777_i5.mp4
    # Exp. 3: one model, four phase sources
    python experiments/make_videos.py rollout --scene_seed 7777 --idx 5 \
        --panel "G, rule phase|runs/.../G_s0_f100" --panel "G, oracle phase|runs/.../G_s0_f100|oracle" \
        --panel "G, phase withheld|runs/.../G_s0_f100|unknown" --panel "G, 30% wrong phase|runs/.../G_s0_f100|random:0.3" \
        --title "Exp. 3: robustness to the phase estimate" --out experiments/videos/exp3_s7777_i5.mp4
    # which scenes to show (B succeeds where A fails)
    python experiments/make_videos.py pick --a runs/.../B0_s0_f100 --b runs/.../G_s0_f100
    # a training demo with its phase labels
    python experiments/make_videos.py demo --session data/serve_bread/aria/mps_serve_bread_003_vrs

`python experiments/make_videos.py all` renders a default set from the finished runs (see main()).
A re-run of an episode is not bit-identical to the sim_eval run (GPU nondeterminism), so a picked
scene can occasionally end differently; the video always shows the outcome of the episode it rendered.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, os.path.join(REPO, "simulation")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402

from utils.phase import PHASE_NAMES  # noqa: E402

# same phase colors as experiments/phase_audit.py and the slides (RGB)
PHASE_RGB = [(0xBB, 0xBB, 0xBB), (0x4C, 0x78, 0xA8), (0xF5, 0x85, 0x18), (0x54, 0xA2, 0x4B), (0xB2, 0x79, 0xA2)]
PHASE_BGR = [c[::-1] for c in PHASE_RGB]
WHITE, DARK, GOOD, BAD = (255, 255, 255), (40, 40, 40), (75, 160, 60), (60, 60, 210)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, org, scale=0.5, color=WHITE, thick=1, shadow=True):
    if shadow:
        cv2.putText(img, text, (org[0] + 1, org[1] + 1), FONT, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def panel_box(img, x0, y0, x1, y1, alpha=0.55):
    sub = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (sub * (1 - alpha)).astype(np.uint8)


# ============================================================================ rollout
def parse_panel(spec: str):
    parts = spec.split("|")
    if len(parts) < 2:
        raise SystemExit(f'bad --panel "{spec}" (want "LABEL|RUN_OR_CKPT[|PHASE]")')
    label, path = parts[0], parts[1]
    phase = parts[2] if len(parts) > 2 else "rules"
    ckpt = os.path.join(path, "latest.pt") if os.path.isdir(path) else path
    if not os.path.exists(ckpt):
        raise SystemExit(f"checkpoint not found: {ckpt}")
    src, corrupt = "rules", {"mode": "none"}
    if phase == "oracle":
        src = "oracle"
    elif phase == "unknown":
        corrupt = {"mode": "unknown"}
    elif phase.startswith("random"):
        corrupt = {"mode": "random", "p": float(phase.split(":")[1]) if ":" in phase else 0.3}
    elif phase.startswith("delay"):
        corrupt = {"mode": "delay", "delay_s": float(phase.split(":")[1]) if ":" in phase else 0.9}
    elif phase != "rules":
        raise SystemExit(f"unknown phase setting {phase}")
    return {"label": label, "ckpt": os.path.abspath(ckpt), "phase": {"source": src, "corrupt": corrupt}, "phase_tag": phase}


def scene_for(scene_seed: int, idx: int, mode: str):
    """Exactly the scene evaluate() gives episode idx of a scene seed (simulation/humanego_sim/evaluate.py)."""
    from humanego_sim.sampling import sample_scene
    rng = np.random.default_rng(scene_seed)
    sc = None
    for _ in range(idx + 1):
        sc = sample_scene(rng, mode, 1.0)
    return sc, scene_seed * 1000 + idx


def run_panel(p, scene, ep_seed, args, log_dir):
    from humanego_sim.env import load_config
    from humanego_sim.runner import EpisodeRunner
    ov = {"profile": args.profile, "robot": args.robot, "mode": args.mode,
          "policy": {"ckpt": p["ckpt"]}, "phase": p["phase"]}
    runner = EpisodeRunner(load_config(None, ov), device=args.device)
    res = runner.run(scene=scene, seed=ep_seed, log_dir=log_dir, save_policy_images=True, verbose=False)
    with open(os.path.join(log_dir, "episode.json")) as f:
        ep = json.load(f)
    print(f"[rollout] {p['label']}: success={res.success} "
          + " ".join(f"{s}={'ok' if v.get('success') else 'fail'}" for s, v in res.per_side.items()), flush=True)
    return runner, ep, res


class PanelRenderer:
    """Renders one panel frame at a time from a recorded episode (keeps memory flat)."""

    def __init__(self, p, runner, ep, res, log_dir, W, H, camera):
        import mujoco
        self.mj = mujoco
        self.p, self.env, self.ep, self.res, self.log_dir = p, runner.env, ep, res, log_dir
        self.W, self.H = W, H
        self.r = mujoco.Renderer(self.env.m, H, W)
        self.camera = camera
        self.frames = [f for f in ep["frames"] if f["t"] >= 0]
        self.plog = ep["policy"]
        self.pol_t = np.array([q["t"] for q in self.plog]) if self.plog else np.zeros(0)
        self.sides = [s for s in ("right", "left") if any(s in q["sides"] for q in self.plog)]
        self.t_end = self.frames[-1]["t"] if self.frames else 0.0
        self.t_axis = self.t_end                 # timeline length; set to the longest panel so panels line up
        self.img_cache = {}
        # per-arm phase history from the re-plan log: [(t, est, fed)]
        self.ph = {s: [(q["t"], q["sides"][s].get("phase", 0), q["sides"][s].get("phase_fed", 0))
                       for q in self.plog if s in q["sides"]] for s in self.sides}

    def close(self):
        self.r.close()

    def _set_state(self, fr):
        env, d = self.env, self.env.d
        if "qfull" in fr:
            d.qpos[:] = fr["qfull"]
        else:
            for s, q in fr["qpos"].items():
                arm = env.arms[s]
                d.qpos[arm.qadr] = q[:len(arm.qadr)]
                d.qpos[arm.g_qadr] = q[len(arm.qadr)]
            for name, pq in fr["objects"].items():
                env.place_object(name, pq)
        self.mj.mj_forward(env.m, d)

    def _policy_img(self, k, side):
        if k < 0:
            return None
        for j in range(k, -1, -1):              # latest re-plan of this side with an image
            e = self.plog[j]["sides"].get(side)
            if e and "image" in e:
                fn = os.path.join(self.log_dir, "policy_view", e["image"])
                if fn not in self.img_cache:
                    self.img_cache = {fn: cv2.imread(fn)}
                return self.img_cache[fn]
        return None

    def frame(self, i):
        fr = self.frames[min(i, len(self.frames) - 1)]
        t = fr["t"]
        self._set_state(fr)
        self.r.update_scene(self.env.d, camera=self.camera)
        img = np.ascontiguousarray(self.r.render()[:, :, ::-1])
        W, H = self.W, self.H
        k = int(np.searchsorted(self.pol_t, t, side="right")) - 1

        # policy input (right arm) top-right
        pim = self._policy_img(k, "right")
        if pim is not None:
            tw = W // 4
            th = int(tw * 3 / 4)
            x, y = W - tw - 8, 8
            img[y:y + th, x:x + tw] = cv2.resize(pim, (tw, th))
            cv2.rectangle(img, (x, y), (x + tw, y + th), WHITE, 1)
            put(img, "policy input", (x + 4, y + th - 6), 0.38)

        # header
        panel_box(img, 0, 0, W - W // 4 - 16, 34)
        put(img, self.p["label"], (10, 23), 0.62, WHITE, 2)
        put(img, f"t={t:4.1f}s", (W - W // 4 - 90, 23), 0.5)

        # cue weights (S / G / A): hand and bread token, 2 blocks each
        cue = None
        if k >= 0:
            for s in ("right", "left"):
                e = self.plog[k]["sides"].get(s)
                if e and "cue_w" in e:
                    cue = e["cue_w"]
                    break
        if cue is not None:
            self._draw_cue(img, cue, 10, 46)

        # phase timelines, one per arm, at the bottom
        y = H - 22 * len(self.sides) - 8
        panel_box(img, 0, y - 8, W, H)
        for s in self.sides:
            self._draw_timeline(img, s, t, 10, y, W - 20, 14)
            y += 22

        # outcome badge for the last second of the clip (and the padded tail)
        if t >= self.t_end - 1.0:
            ps = self.res.per_side
            txt = "  ".join(f"{s}: {'placed' if ps.get(s, {}).get('success') else 'failed'}" for s in self.sides)
            ok = bool(self.res.success)
            (tw_, th_), _ = cv2.getTextSize(txt, FONT, 0.7, 2)
            x0, y0 = (W - tw_) // 2 - 12, H // 2 - 26
            cv2.rectangle(img, (x0, y0), (x0 + tw_ + 24, y0 + 44), GOOD if ok else BAD, -1)
            put(img, txt, (x0 + 12, y0 + 30), 0.7, WHITE, 2, shadow=False)
        return img

    def _draw_timeline(self, img, side, t, x, y, w, h):
        hist = self.ph.get(side, [])
        T = max(self.t_axis, 1e-3)
        L = 118                                        # label width
        X = lambda tt: x + L + int((w - L) * tt / T)  # noqa: E731
        cv2.rectangle(img, (x + L, y), (x + w, y + h), (90, 90, 90), -1)
        dt = float(np.median(np.diff([e[0] for e in hist]))) if len(hist) > 1 else 0.5
        t_last = hist[-1][0] + dt if hist else 0.0     # the policy stops re-planning here (scripted place / release)
        for j, (t0, est, fed) in enumerate(hist):
            if t0 > t:
                break
            t1 = min(hist[j + 1][0] if j + 1 < len(hist) else t_last, t)
            a, b = X(t0), X(t1)
            cv2.rectangle(img, (a, y), (max(a + 1, b), y + h // 2), PHASE_BGR[est], -1)    # estimated
            cv2.rectangle(img, (a, y + h // 2), (max(a + 1, b), y + h), PHASE_BGR[fed], -1)  # fed to policy
        if hist and t > t_last:                        # hatched: controller's scripted wrap-up, no policy calls
            a, b = X(t_last), X(t)
            cv2.rectangle(img, (a, y), (b, y + h), (70, 70, 70), -1)
            for xx in range(a - h, b, 6):
                cv2.line(img, (max(xx, a), y + h - max(0, a - xx)), (min(xx + h, b), y + max(0, xx + h - b)), (150, 150, 150), 1)
        cur = [e for e in hist if e[0] <= t]
        name = ("scripted place" if hist and t > t_last else PHASE_NAMES[cur[-1][1]]) if cur else "-"
        put(img, f"{side[0].upper()}: {name}", (x, y + h - 2), 0.42)

    @staticmethod
    def _draw_cue(img, cue, x, y):
        rows = [(nm, cue[nm]) for nm in ("hand", "anchor_obj") if nm in cue]
        if not rows:
            return
        blocks = cue.get("blocks", ["ref", "hand_rel"])
        bw, bh = 120, 12
        panel_box(img, x - 6, y - 16, x + 110 + bw + 40, y + 20 * len(rows) * len(blocks) + 6)
        put(img, f"{cue.get('mode', '')} weights (1 = baseline)", (x, y - 3), 0.4)
        yy = y + 6
        for nm, ws in rows:
            for bn, wv in zip(blocks, ws):
                lab = f"{'hand' if nm == 'hand' else 'bread'}.{bn}"
                put(img, lab, (x, yy + 10), 0.38)
                x0 = x + 105
                cv2.rectangle(img, (x0, yy), (x0 + bw, yy + bh), (90, 90, 90), -1)
                fill = int(bw * min(wv, 2.0) / 2.0)
                cv2.rectangle(img, (x0, yy), (x0 + fill, yy + bh), (0, 166, 242), -1)      # amber
                cv2.line(img, (x0 + bw // 2, yy - 2), (x0 + bw // 2, yy + bh + 2), WHITE, 1)  # alpha = 1
                put(img, f"{wv:.2f}", (x0 + bw + 6, yy + 10), 0.38)
                yy += 20


def legend_strip(W):
    bar = np.full((30, W, 3), 25, np.uint8)
    x = 10
    put(bar, "phase:", (x, 20), 0.45, shadow=False)
    x += 60
    for i, nm in enumerate(PHASE_NAMES):
        cv2.rectangle(bar, (x, 9), (x + 14, 23), PHASE_BGR[i], -1)
        put(bar, nm, (x + 19, 21), 0.45, shadow=False)
        x += 30 + 9 * len(nm)
    note = "bars: top = estimated, bottom = fed to policy; hatched = scripted place"
    if x + 10 + 7 * len(note) < W:
        put(bar, note, (x + 10, 20), 0.42, (200, 200, 200), shadow=False)
    return bar


def compose(tiles, ncol, title, W):
    rows = []
    blank = np.zeros_like(tiles[0])
    for r in range(0, len(tiles), ncol):
        row = tiles[r:r + ncol]
        row += [blank] * (ncol - len(row))
        rows.append(np.hstack(row))
    body = np.vstack(rows)
    out = [body, legend_strip(body.shape[1])]
    if title:
        tb = np.full((40, body.shape[1], 3), 25, np.uint8)
        put(tb, title, (12, 28), 0.75, WHITE, 2, shadow=False)
        out.insert(0, tb)
    img = np.vstack(out)
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


def cmd_rollout(args):
    import imageio.v2 as imageio
    panels = [parse_panel(s) for s in args.panel]
    scene, ep_seed = scene_for(args.scene_seed, args.idx, args.mode)
    if args.scene:
        scene = json.loads(args.scene)
    print(f"[rollout] scene seed {args.scene_seed} idx {args.idx} -> {scene}")
    n = len(panels)
    ncol = args.cols or (n if n <= 3 else 2)
    W = args.width or (640 if ncol <= 2 else 480)
    H = int(W * 3 / 4)
    tmp = tempfile.mkdtemp(prefix="hv_")
    rends = []
    try:
        for i, p in enumerate(panels):
            ld = os.path.join(tmp, f"p{i}")
            runner, ep, res = run_panel(p, scene, ep_seed, args, ld)
            rends.append(PanelRenderer(p, runner, ep, res, ld, W, H, args.camera_view))
        t_axis = max(r.t_end for r in rends)
        for r in rends:
            r.t_axis = t_axis
        n_fr = max(len(r.frames) for r in rends) + int(args.hold * 30)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        wr = imageio.get_writer(args.out, fps=30, codec="libx264", quality=8, macro_block_size=2)
        for i in range(0, n_fr, args.stride):
            wr.append_data(compose([r.frame(i) for r in rends], ncol, args.title, W)[:, :, ::-1])
        wr.close()
        meta = {"scene_seed": args.scene_seed, "idx": args.idx, "scene": scene,
                "panels": [{"label": r.p["label"], "ckpt": r.p["ckpt"], "phase": r.p["phase_tag"],
                            "success": bool(r.res.success),
                            "per_side": {s: bool(v.get("success")) for s, v in r.res.per_side.items()}} for r in rends]}
        with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[rollout] -> {args.out}")
    finally:
        for r in rends:
            r.close()
        if args.keep_logs:
            print(f"[rollout] episode logs kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


# ============================================================================ pick
def load_sim(run, tag):
    out = {}
    for fn in sorted(glob.glob(os.path.join(run, "sim", f"{tag}_seed*.json"))):
        d = json.load(open(fn))
        for r in d["results"]:
            ps = r.get("per_side", {})
            out[(d["scene_seed"], r["idx"])] = sum(bool(v.get("success")) for v in ps.values())
    return out


def cmd_pick(args):
    a, b = load_sim(args.a, args.tag_a), load_sim(args.b, args.tag_b)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("no common scenes; run sim_eval for both first")
    better = [(k, a[k], b[k]) for k in keys if b[k] > a[k]]
    worse = [(k, a[k], b[k]) for k in keys if b[k] < a[k]]
    better.sort(key=lambda z: -(z[2] - z[1]))
    print(f"{len(keys)} common scenes | B better on {len(better)} | A better on {len(worse)} (arms placed A -> B)")
    for (seed, idx), x, y in better[: args.top]:
        print(f"  B>A  --scene_seed {seed} --idx {idx}   arms placed {x} -> {y}")
    for (seed, idx), x, y in worse[: max(1, args.top // 3)]:
        print(f"  A>B  --scene_seed {seed} --idx {idx}   arms placed {x} -> {y}")
    return better


# ============================================================================ demo
def cmd_demo(args):
    import imageio.v2 as imageio
    from utils.phase import label_demo_frames
    from utils.utils_io import read_json
    all_data = os.path.join(args.session, "preprocess", "all_data")
    dirs = sorted(d for d in os.listdir(all_data) if d.isdigit())
    frames, imgs = [], []
    for d in dirs:
        js = read_json(os.path.join(all_data, d, "training_data.json"))
        if js is None:
            continue
        frames.append(js)
        obs = js.get("obs", {}) or {}
        cand = [os.path.basename(obs.get(k, "") or "") for k in (args.image_key, "rgb_path", "rgb_WoArm_WArmObjKpts_path")]
        imgs.append(next((os.path.join(all_data, d, c) for c in cand if c and os.path.exists(os.path.join(all_data, d, c))), None))
    lab = label_demo_frames(frames, hand_side=args.side)
    fps = float(frames[0].get("metadata", {}).get("fps", 30) or 30) if frames else 30
    out = args.out or os.path.join(HERE, "videos", f"demo_{os.path.basename(args.session.rstrip('/'))}.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    W = args.width
    wr = imageio.get_writer(out, fps=fps / args.stride, codec="libx264", quality=8, macro_block_size=2)
    n = len(frames)
    for i in range(0, n, args.stride):
        im = cv2.imread(imgs[i]) if imgs[i] else None
        if im is None:
            im = np.zeros((480, 640, 3), np.uint8)
        H = int(W * im.shape[0] / im.shape[1])
        im = cv2.resize(im, (W, H))
        hd = ((frames[i].get("entities", {}) or {}).get("hands") or {}).get(args.side) or {}
        panel_box(im, 0, 0, W, 36)
        sid = os.path.basename(os.path.normpath(args.session)).replace("mps_serve_bread_", "").replace("_vrs", "")
        put(im, f"human demo {sid} | {args.side} hand", (10, 24), 0.6, WHITE, 2)
        ph = lab[i]
        cv2.rectangle(im, (W - 190, 6), (W - 8, 30), PHASE_BGR[ph], -1)
        put(im, PHASE_NAMES[ph], (W - 182, 25), 0.6, WHITE, 2)
        # timeline of all labels with a cursor
        y = H - 34
        panel_box(im, 0, y - 10, W, H)
        x0, x1 = 10, W - 10
        for j in range(n):
            a = x0 + int((x1 - x0) * j / n)
            b = x0 + int((x1 - x0) * (j + 1) / n)
            cv2.rectangle(im, (a, y), (max(a + 1, b), y + 14), PHASE_BGR[lab[j]], -1)
        cx = x0 + int((x1 - x0) * i / max(n, 1))
        cv2.line(im, (cx, y - 5), (cx, y + 19), WHITE, 2)
        put(im, f"grasp flag {float(hd.get('grasp', 0.0)):.0f}   causal rule phase (utils/phase.py)", (10, H - 6), 0.42)
        h, w = im.shape[:2]
        wr.append_data(np.vstack([im, legend_strip(W)])[: (h + 30) - (h + 30) % 2, : w - w % 2][:, :, ::-1])
    wr.close()
    print(f"[demo] {n} frames -> {out}")


# ============================================================================ all
def cmd_all(args):
    """Default presentation set from the finished runs: Exp. 1 (B0 vs G vs A), Exp. 3 (phase settings
    for the best model), Exp. 2 (B0 vs best at 25 %), and one human demo."""
    root = os.path.join(REPO, "runs", "serve_bread", "phase_adaptive")
    out = os.path.join(HERE, "videos")
    best = args.best
    run = lambda c, f=100: os.path.join(root, f"{c}_s{args.seed}_f{f}")  # noqa: E731

    def first_pick(a, b):
        try:
            ns = argparse.Namespace(a=a, b=b, tag_a="rules", tag_b="rules", top=args.n_scenes)
            return [k for k, _, _ in cmd_pick(ns)][: args.n_scenes] or [(7777, 0)]
        except SystemExit as e:
            print(f"[all] {e}")
            return [(7777, 0)]

    def go(scenes, panels, title, stem):
        for (seed, idx) in scenes:
            ns = argparse.Namespace(**vars(args))
            ns.panel, ns.scene_seed, ns.idx, ns.title, ns.scene, ns.cols, ns.width = panels, seed, idx, title, None, None, None
            ns.out = os.path.join(out, f"{stem}_s{seed}_i{idx}.mp4")
            if os.path.exists(ns.out):
                print(f"[all] exists: {ns.out}")
                continue
            cmd_rollout(ns)

    rel = os.path.join(REPO, "checkpoints", "serve_bread", "latest.pt")
    if os.path.isdir(run("B0")) and os.path.isdir(run(best)):
        sc = first_pick(run("B0"), run(best))
        p = [f"B0 baseline|{run('B0')}", f"{best} phase-adaptive|{run(best)}"]
        other = "A" if best == "G" else "G"
        if os.path.isdir(run(other)):
            p.append(f"{other} phase-adaptive|{run(other)}")
        go(sc, p, "Exp. 1: same scene, baseline vs. phase-adaptive encoders", "exp1")
        go(sc[:1], [f"{best}, rule phase|{run(best)}", f"{best}, oracle phase|{run(best)}|oracle",
                    f"{best}, phase withheld|{run(best)}|unknown", f"{best}, 30% wrong phase|{run(best)}|random:0.3"],
           "Exp. 3: does the model use the phase?", "exp3")
        if os.path.isdir(run("B0", 25)) and os.path.isdir(run(best, 25)):
            sc25 = first_pick(run("B0", 25), run(best, 25))
            go(sc25[:1], [f"B0, 25% demos|{run('B0', 25)}", f"{best}, 25% demos|{run(best, 25)}"],
               "Exp. 2: 12 training demos", "exp2")
    elif os.path.exists(rel):
        print("[all] no trained runs yet: rendering the released checkpoint with the online phase estimate")
        go([(7777, 0)], [f"released checkpoint (B0 recipe), rule phase shown|{rel}"], "Online causal phase estimate in closed loop", "rel")
    demos = sorted(glob.glob(os.path.join(REPO, "data", "serve_bread", "aria", "mps_serve_bread_*_vrs")))
    if demos:
        sp = json.load(open(os.path.join(HERE, "splits", "serve_bread.json")))
        tr = [d for d in demos if os.path.basename(d) in set(sp["train_order"])] or demos
        ns = argparse.Namespace(session=tr[0], side="right", image_key="rgb_path", width=640, stride=1, out=None)
        cmd_demo(ns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sim_args(p):
        p.add_argument("--profile", default="tuned")
        p.add_argument("--robot", default="trossen_wxai")
        p.add_argument("--mode", default="bimanual")
        p.add_argument("--device", default="cuda")
        p.add_argument("--camera_view", default="front_view")
        p.add_argument("--hold", type=float, default=1.5, help="seconds to hold the last frame")
        p.add_argument("--stride", type=int, default=1, help="write every k-th frame (k > 1 = faster playback)")
        p.add_argument("--keep_logs", action="store_true")

    r = sub.add_parser("rollout")
    r.add_argument("--panel", action="append", required=True)
    r.add_argument("--scene_seed", type=int, default=7777)
    r.add_argument("--idx", type=int, default=0)
    r.add_argument("--scene", default=None, help="explicit scene JSON instead of seed/idx")
    r.add_argument("--title", default="")
    r.add_argument("--cols", type=int, default=None)
    r.add_argument("--width", type=int, default=None, help="panel width in px")
    r.add_argument("--out", required=True)
    sim_args(r)

    k = sub.add_parser("pick")
    k.add_argument("--a", required=True, help="reference run (e.g. B0)")
    k.add_argument("--b", required=True, help="compared run (e.g. G)")
    k.add_argument("--tag_a", default="rules")
    k.add_argument("--tag_b", default="rules")
    k.add_argument("--top", type=int, default=8)

    d = sub.add_parser("demo")
    d.add_argument("--session", required=True, help="data/serve_bread/aria/mps_serve_bread_XXX_vrs")
    d.add_argument("--side", default="right")
    d.add_argument("--image_key", default="rgb_path")
    d.add_argument("--width", type=int, default=640)
    d.add_argument("--stride", type=int, default=1)
    d.add_argument("--out", default=None)

    a = sub.add_parser("all")
    a.add_argument("--best", default="G")
    a.add_argument("--seed", type=int, default=0, help="training seed of the runs to show")
    a.add_argument("--n_scenes", type=int, default=2)
    sim_args(a)

    args = ap.parse_args()
    {"rollout": cmd_rollout, "pick": cmd_pick, "demo": cmd_demo, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
