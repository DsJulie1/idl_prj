# -*- coding: utf-8 -*-
"""IDL G47 training-time augmentations that keep the policy's input image consistent with the edited state.

The policy image (rgb_WoArm_WArmObjKpts.png) already has keypoints drawn on it: the hand as a two-finger gripper
wireframe (preprocess/VisualKpts.py: open = wide + warm colours, closed = narrow + white/purple) and every object
as its CoTracker 2D contour points. The inpainted base without keypoints is not stored, so to change the hand
state or the object geometry we erase the drawn dots (cv2.inpaint over their discs) and redraw them.

  OverlayRenderer.hand_points(pose_w, closed, K, w2c)   -> drawn dots of a gripper (same geometry as VisualKpts)
  OverlayRenderer.redraw(img, erase=[...], draw=[...])  -> erase dot lists, draw dot lists
  SessionOverlay(mps_path).frame(fn)                    -> per-frame camera, aria hand midpoint pose / grasp, obj tracks
  contact_onsets(grasp, hand_z, fps, window_s)          -> grasp label with onsets moved to the hand's lowest point (b)

All world poses here are the Aria SLAM world of aria_hands.json / aria_cam_rgb.json (what the image was drawn
with). training_data.json uses its own object-centric world; the dataloader edits tokens/targets in that frame.
"""
import json
import os
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "cfg", "preprocess", "base", "VisualKpts.yaml")


def _lerp_bgr(a, b, r):
    return [int(a[i] + (b[i] - a[i]) * r) for i in range(3)]


class OverlayRenderer:
    def __init__(self, cfg_path: str = _CFG_PATH):
        with open(cfg_path) as f:
            self.c = yaml.safe_load(f)
        self.r = int(self.c["visualkpts_radius_current"])
        self.core = int(self.c["visualkpts_white_core_radius"])

    def hand_points(self, pose_w: np.ndarray, closed: bool, K: np.ndarray, w2c: np.ndarray) -> List[Tuple]:
        """Dots (u, v, bgr, radius) of the gripper wireframe, exactly as VisualKpts draws the current hand."""
        c = self.c
        hw = (c["visualkpts_gripper_width_min"] if closed else c["visualkpts_gripper_width_max"]) / 2.0
        fl, rd = c["visualkpts_gripper_finger_len"], c["visualkpts_gripper_root_depth"]
        loc = {"lt": [-hw, 0, 0, 1], "rt": [hw, 0, 0, 1], "lb": [-hw, -fl, 0, 1], "rb": [hw, -fl, 0, 1],
               "root": [0, -(fl + rd), 0, 1]}
        P = {k: (pose_w @ np.asarray(v, float))[:3] for k, v in loc.items()}
        segs = [(P["root"], P["lb"]), (P["root"], P["rb"]), (P["lb"], P["lt"]), (P["rb"], P["rt"])]
        if closed:
            c1, c2, c3, c4 = c["color_hand_closed_1"], c["color_hand_closed_2"], c["color_hand_closed_3"], c["color_hand_closed_4"]
        else:
            c1, c2, c3, c4 = c["color_hand_1_line"], c["color_hand_2_line"], c["color_hand_3_line"], c["color_hand_4_line"]
        n = int(c["visualkpts_pts_per_line"])
        out = []
        for s, (p1, p2) in enumerate(segs):
            sc, ec = (c4, c3) if s < 2 else (c2, c1)
            L = np.linspace(p1, p2, n)
            pc = (w2c[:3, :3] @ L.T).T + w2c[:3, 3]
            uvh = (K @ pc.T).T
            for i in range(n):
                if pc[i, 2] > 0.1:
                    out.append((uvh[i, 0] / uvh[i, 2], uvh[i, 1] / uvh[i, 2], _lerp_bgr(sc, ec, i / (n - 1)), self.r))
        return out

    def obj_points(self, tracks2d: np.ndarray, color) -> List[Tuple]:
        return [(u, v, list(color), self.r + 1) for u, v in np.asarray(tracks2d, float) if not np.isnan(u)]

    def redraw(self, img: np.ndarray, erase: List[Tuple], draw: List[Tuple]) -> np.ndarray:
        out = img.copy()
        if erase:
            m = np.zeros(out.shape[:2], np.uint8)
            for u, v, _, r in erase:
                if -10 < u < out.shape[1] + 10 and -10 < v < out.shape[0] + 10:
                    cv2.circle(m, (int(u), int(v)), r + 2, 255, -1, cv2.LINE_AA)
            out = cv2.inpaint(out, m, 3, cv2.INPAINT_TELEA)
        for u, v, col, r in draw:
            if 0 <= u < out.shape[1] and 0 <= v < out.shape[0]:
                cv2.circle(out, (int(u), int(v)), r, col, -1, cv2.LINE_AA)
                cv2.circle(out, (int(u), int(v)), self.core, (255, 255, 255), -1, cv2.LINE_AA)
        return out


class SessionOverlay:
    """Per-session lookup of what VisualKpts used to draw each frame (lazy, cached)."""

    def __init__(self, mps_path: str):
        self.base = os.path.join(mps_path, "preprocess")
        self.all_data = os.path.join(self.base, "all_data")
        self._tracks = None
        self._img_frames = None

    def _load_tracks(self):
        if self._tracks is None:
            p = os.path.join(self.base, "cotracker_results.json")
            d = json.load(open(p)) if os.path.exists(p) else {}
            self._tracks = {k: np.asarray(v["tracks"], float) for k, v in d.items()
                            if k.startswith("obj") and k != "obj_and_arm" and isinstance(v, dict)}
            # CoTracker index = position in the list of frames that have the policy image
            fr = sorted(f for f in os.listdir(self.all_data) if f.isdigit())
            self._img_frames = {f: i for i, f in enumerate(
                [f for f in fr if os.path.exists(os.path.join(self.all_data, f, "rgb_WoArm_WArmObjKpts.png"))])}
        return self._tracks

    def obj_tracks(self, fn: str) -> Dict[str, np.ndarray]:
        tr = self._load_tracks()
        g = self._img_frames.get(fn)
        if g is None:
            return {}
        return {k: v[g] for k, v in tr.items() if g < len(v)}

    @staticmethod
    @lru_cache(maxsize=4096)
    def _json(path: str):
        try:
            return json.load(open(path))
        except Exception:
            return None

    def cam(self, fn: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        c = self._json(os.path.join(self.all_data, fn, "aria_cam_rgb.json"))
        if not c:
            return None
        return np.asarray(c["k"], float).reshape(3, 3), np.linalg.inv(np.asarray(c["c2w"], float))

    def hand(self, fn: str, side: str = "hand_r") -> Optional[Tuple[np.ndarray, bool]]:
        h = self._json(os.path.join(self.all_data, fn, "aria_hands.json"))
        if not h or not h.get(side) or not h[side].get("midpoint_pose_opt_world"):
            return None
        hs = h[side]
        return np.asarray(hs["midpoint_pose_opt_world"], float).reshape(4, 4), float(hs.get("grasp_state", 0)) > 0.5


def contact_onsets(grasp: np.ndarray, hand_z: np.ndarray, fps: float = 30.0, window_s: float = 0.6,
                   min_on: int = 5) -> np.ndarray:
    """(b) Move every grasp onset (0->1 that stays on >= min_on frames) to the first frame where the hand has stopped
    coming down (5-frame smoothed downward speed < v_stop, 1 cm/s), at most window_s later: the label turns on when
    the hand arrives on the object instead of when the fingertips come within 10.5 cm. On the 61 serve_bread onsets
    this moves them by median 0.13 s (p90 0.33 s). Releases are unchanged. Returns a new 0/1 array."""
    v_stop = 0.01
    g = (np.asarray(grasp, float) > 0.5).astype(float)
    z = np.asarray(hand_z, float)
    z = np.where(np.isnan(z), np.nanmean(z) if np.isfinite(z).any() else 0.0, z)
    zs = np.convolve(z, np.ones(5) / 5, mode="same")
    out = g.copy()
    W = max(1, int(round(window_s * fps)))
    for i in range(1, len(g) - min_on):
        if g[i - 1] == 0 and g[i:i + min_on].all():
            j = 0
            while j < W and i + j + 1 < len(zs) and g[i + j] == 1 and (zs[i + j] - zs[i + j + 1]) * fps >= v_stop:
                j += 1
            out[i:i + j] = 0.0
    return out


def geometric_grasp_label(grasp, hand_xyz, bread_xyz, plate_xyz, fps: float = 30.0, min_on: int = 5) -> np.ndarray:
    """(a, geometric) Gripper label from where the hand actually is, not from the thumb-index distance.
    Every closing edge of the 10.5 cm label is moved to the hand's arrival at the bread: the lowest (5-frame smoothed)
    hand height within -1 .. +1 s of the edge while the hand is within 4 cm (horizontal) of the bread centre and less
    than 4 cm above it. Every opening edge is moved to the arrival at the plate: lowest hand height within -1 .. +1 s
    while within 10 cm of the plate centre and less than 10 cm above it. An edge whose lowest point lies on the window
    border (no clear arrival) keeps its original frame. On the 61 serve_bread sessions: closing moves median +0.27 s
    (hand 0.84 cm above the bread centre instead of 1.46 cm), opening median -0.20 s. Returns a new 0/1 array."""
    g = (np.asarray(grasp, float) > 0.5).astype(int)
    H, B, P = (np.asarray(a, float) for a in (hand_xyz, bread_xyz, plate_xyz))
    n = len(g)
    z = np.convolve(np.where(np.isnan(H[:, 2]), np.nanmax(H[:, 2]) if np.isfinite(H[:, 2]).any() else 0.0, H[:, 2]),
                    np.ones(5) / 5, mode="same")
    W = int(round(fps))

    def arrive(i0, T, rxy, zmax):
        js = [j for j in range(max(2, i0 - W), min(n - 2, i0 + W))
              if np.all(np.isfinite(H[j])) and np.all(np.isfinite(T[j]))
              and np.linalg.norm(H[j, :2] - T[j, :2]) < rxy and H[j, 2] - T[j, 2] < zmax]
        if not js:
            return i0
        j = min(js, key=lambda k: z[k])
        return i0 if (j in (js[0], js[-1]) and j != i0) else j

    on = [i for i in range(1, n) if g[i] and not g[i - 1] and g[i:i + min_on].all()]
    off = [i for i in range(1, n) if g[i - 1] and not g[i] and not g[i:i + min_on].any()]
    out = g.copy()
    for i in on:
        j = arrive(i, B, 0.04, 0.04)
        out[min(i, j):max(i, j)] = 0 if j > i else 1
    for i in off:
        j = arrive(i, P, 0.10, 0.10)
        out[min(i, j):max(i, j)] = 1 if j > i else 0
    return out.astype(float)


def scale_object_pixels(bgr: np.ndarray, mask: np.ndarray, pivot_uv, s) -> np.ndarray:
    """(c) Scale one object's pixels (mask > 0) by s (scalar or (s_u, s_v)) about the image point pivot_uv (its
    bottom contact point);
    the area it no longer covers is inpainted. Keypoint dots must be erased before and redrawn after."""
    su, sv = (s, s) if np.isscalar(s) else (float(s[0]), float(s[1]))
    px, py = float(pivot_uv[0]), float(pivot_uv[1])
    M = np.array([[su, 0, (1 - su) * px], [0, sv, (1 - sv) * py]], np.float32)
    H, W = bgr.shape[:2]
    m = (mask > 127).astype(np.uint8) * 255
    warped = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wm = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_NEAREST)
    base = bgr
    if min(su, sv) < 1.0:
        hole = cv2.dilate(m, np.ones((5, 5), np.uint8))
        base = cv2.inpaint(bgr, hole, 5, cv2.INPAINT_TELEA)
    out = base.copy()
    sel = wm > 0
    out[sel] = warped[sel]
    return out


def scale_points(pts2d: np.ndarray, pivot_uv, s) -> np.ndarray:
    """s: scalar or (s_u, s_v) image-axis scales."""
    p = np.asarray(pts2d, float)
    sv = np.asarray([s, s] if np.isscalar(s) else s, float)
    return np.asarray(pivot_uv, float) + sv * (p - np.asarray(pivot_uv, float))


def contour_pivot(pts2d: np.ndarray):
    """Bottom contact point of an object in the image: mean u, max v of its contour keypoints."""
    p = np.asarray(pts2d, float)
    p = p[~np.isnan(p[:, 0])]
    return (float(p[:, 0].mean()), float(p[:, 1].max())) if len(p) else None
