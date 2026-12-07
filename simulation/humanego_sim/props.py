# -*- coding: utf-8 -*-
"""
Held-out object and appearance variants for generalization tests (sampling.apply_variation kinds
bread_type, plate_type, table_look). Everything here is off by default: the default scene uses the
light-blue plate asset and the maple table exactly as before, and none of this code runs.

    bread kinds   croissant, bun (the real rig / training demos) and the held-out brioche, baguette,
                  bagel (scripts/bread_gen.py; physics in configs/serve_bread.yaml)
    plate types   PLATE_TYPES: round plates of other sizes / colours, a shallow bowl, a wooden board.
                  Built in memory (lathe or box), collision from primitives like the default plate.
    table looks   TABLE_LOOKS: table-top materials (colour / texture only: the table's friction and
                  height are unchanged, so a look changes appearance and nothing else).

Success geometry (runner.evaluate): a round plate or bowl serves a bread whose centre is within the rim
radius R (as for the default plate); the board serves a bread whose centre lies over the board's
rectangle. Both also need the bread to rest off the table (lowest point > 3 mm).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OBJ_DIR = os.path.join(HERE, "assets", "objects")

TRAIN_BREADS = ("croissant", "bun")
HELDOUT_BREADS = ("brioche", "baguette", "bagel")
BREAD_KINDS = TRAIN_BREADS + HELDOUT_BREADS

# Bounding boxes L x W x H (m), as in scripts/bread_gen.py (assets/objects/<kind>/<kind>_meta.json wins)
BREAD_SIZE = {"croissant": (0.138, 0.062, 0.050), "bun": (0.140, 0.074, 0.060),
              "brioche": (0.080, 0.074, 0.056), "baguette": (0.200, 0.056, 0.046),
              "bagel": (0.076, 0.076, 0.032)}

# round: lathe like the default dinner plate (R rim radius, H rim height, r_well flat floor radius,
# t floor thickness, foot_h foot height, exponent of the rim's rise); board: box (half x, half y, H).
PLATE_TYPES: Dict[str, Optional[dict]] = {
    "plate": None,                                             # the default asset (light-blue, 24.5 cm)
    "plate_small_white": {"shape": "round", "R": 0.100, "H": 0.022, "r_well": 0.066, "t": 0.0045,
                          "foot_h": 0.004, "rise": 1.6, "rgba": [0.93, 0.93, 0.91, 1.0], "mass": 0.32,
                          "note": "20 cm white porcelain side plate"},
    "plate_large_terracotta": {"shape": "round", "R": 0.135, "H": 0.028, "r_well": 0.092, "t": 0.0045,
                               "foot_h": 0.004, "rise": 1.6, "rgba": [0.70, 0.35, 0.22, 1.0], "mass": 0.60,
                               "note": "27 cm terracotta dinner plate"},
    "bowl": {"shape": "round", "R": 0.105, "H": 0.050, "r_well": 0.050, "t": 0.0045, "foot_h": 0.004,
             "rise": 1.25, "rgba": [0.90, 0.86, 0.74, 1.0], "mass": 0.40,
             "note": "21 cm shallow cream bowl, 5 cm deep"},
    "board": {"shape": "board", "half": [0.120, 0.080], "H": 0.018, "rgba": [0.78, 0.56, 0.36, 1.0],
              "texture": "maple", "mass": 0.55, "note": "24 x 16 cm wooden bread board, 1.8 cm thick"},
}

# material spec: rgba (multiplies the texture), optional file texture or MuJoCo builtin texture
TABLE_LOOKS: Dict[str, Optional[dict]] = {
    "maple": None,                                              # the default pale butcher block
    "walnut": {"texture": "maple", "rgba": [0.50, 0.33, 0.21, 1.0], "specular": 0.2, "shininess": 0.35,
               "note": "dark walnut butcher block (maple grain, tinted)"},
    "white_laminate": {"rgba": [0.90, 0.90, 0.88, 1.0], "specular": 0.35, "shininess": 0.5,
                       "note": "plain white laminate"},
    "granite": {"builtin": "flat", "rgb1": [0.46, 0.46, 0.47], "rgb2": [0.46, 0.46, 0.47],
                "mark": "random", "markrgb": [0.16, 0.16, 0.17], "random": 0.25, "size": 512,
                "texrepeat": [3.0, 3.0], "rgba": [1, 1, 1, 1], "specular": 0.4, "shininess": 0.6,
                "note": "speckled grey granite"},
    "gingham": {"builtin": "checker", "rgb1": [0.78, 0.14, 0.14], "rgb2": [0.95, 0.94, 0.91], "size": 512,
                "texrepeat": [20.0, 20.0], "rgba": [1, 1, 1, 1], "specular": 0.02, "shininess": 0.05,
                "note": "red-and-white checked tablecloth (2.5 cm squares)"},
    "dark_slate": {"rgba": [0.17, 0.18, 0.20, 1.0], "specular": 0.1, "shininess": 0.2,
                   "note": "matte dark slate"},
}


def bread_size(kind: str) -> np.ndarray:
    p = os.path.join(OBJ_DIR, kind, f"{kind}_meta.json")
    if os.path.exists(p):
        with open(p) as f:
            return np.asarray(json.load(f)["size"], float)
    return np.asarray(BREAD_SIZE[kind], float)


def plate_spec(name: str) -> dict:
    """Geometry of a plate type; for the default plate the asset's plate_meta.json."""
    if name not in PLATE_TYPES:
        raise KeyError(f"unknown plate_type {name!r}; known: {sorted(PLATE_TYPES)}")
    sp = PLATE_TYPES[name]
    if sp is None:
        with open(os.path.join(OBJ_DIR, "plate", "plate_meta.json")) as f:
            pm = json.load(f)
        return dict(pm, shape="round", rise=1.6)
    return dict(sp)


def plate_outer_radius(name: str) -> float:
    sp = plate_spec(name)
    return float(sp["R"]) if sp["shape"] == "round" else float(np.hypot(*sp["half"]))


# ----------------------------------------------------------------------------- geometry
def plate_profile(R, H, r_well, r_foot, t, foot_h, rise=1.6):
    """(r, z) polyline of a plate / bowl cross-section (outer surface then inner); the default plate's
    profile (scripts/build_assets.plate_profile) with a configurable rim rise exponent."""
    top = [(0.0, foot_h + t), (r_well, foot_h + t)]
    for a in np.linspace(0, 1, 10)[1:]:
        top.append((r_well + (R - r_well) * a, foot_h + t + (H - foot_h - t) * (a ** rise)))
    top.append((R + 0.002, H - 0.0015))
    bot = []
    for a in np.linspace(1, 0, 10):
        bot.append((r_well + (R - r_well) * a - 0.001, foot_h + (H - foot_h - t) * (a ** rise)))
    bot += [(r_foot + 0.004, foot_h), (r_foot, 0.0), (r_foot - 0.004, 0.0), (r_foot - 0.008, foot_h), (0.0, foot_h)]
    return np.array(top + bot)


def lathe_mesh(sp: dict, n_seg: int = 96):
    """Visual mesh (V, F) of a round plate type, outward normals."""
    import trimesh
    prof = plate_profile(sp["R"], sp["H"], sp["r_well"], 0.9 * sp["r_well"], sp["t"], sp["foot_h"], sp.get("rise", 1.6))
    ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    V = np.concatenate([np.stack([r * np.cos(ang), r * np.sin(ang), np.full(n_seg, z)], 1) for r, z in prof], 0)
    F = []
    for i in range(len(prof) - 1):
        for j in range(n_seg):
            a, b = i * n_seg + j, i * n_seg + (j + 1) % n_seg
            c, d = (i + 1) * n_seg + j, (i + 1) * n_seg + (j + 1) % n_seg
            F += [[a, c, b], [b, c, d]]
    mesh = trimesh.Trimesh(V, np.array(F), process=True)
    mesh.merge_vertices()
    mesh.fix_normals()
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def plate_contains(plate_meta: dict, T_plate: np.ndarray, p_world: np.ndarray) -> bool:
    """Is world point p (bread centre) horizontally over the serving surface of the plate?"""
    if plate_meta.get("shape", "round") == "board":
        loc = T_plate[:3, :3].T @ (np.asarray(p_world, float) - T_plate[:3, 3])
        hx, hy = plate_meta["half"]
        return bool(abs(loc[0]) < hx and abs(loc[1]) < hy)
    return bool(np.linalg.norm(np.asarray(p_world)[:2] - T_plate[:2, 3]) < plate_meta["R"])


def _footprint(x, y, yaw_deg, L, W, n=32):
    """Points on the outline of a bread's footprint at (x, y, yaw): the ellipse inscribed in its L x W box
    (every bread here has rounded ends, so the box corners are not on the bread)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([0.5 * L * np.cos(a), 0.5 * W * np.sin(a)], 1)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return pts @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def _overlaps(plate_name: str, plate_pose, pts, margin: float) -> bool:
    sp = plate_spec(plate_name)
    d = pts - np.asarray(plate_pose[:2])
    if sp["shape"] == "board":
        c, s = np.cos(np.radians(plate_pose[2])), np.sin(np.radians(plate_pose[2]))
        loc = d @ np.array([[c, -s], [s, c]])
        hx, hy = sp["half"]
        return bool(np.any((np.abs(loc[:, 0]) < hx + margin) & (np.abs(loc[:, 1]) < hy + margin)))
    return bool(np.any(np.linalg.norm(d, axis=1) < float(sp["R"]) + margin))


def separate_from_plate(scene: dict, kinds: Dict[str, str], plate_name: str, scales: Dict[str, float],
                        margin: float = 0.003, step: float = 0.005, max_shift: float = 0.15) -> Dict[str, float]:
    """A larger bread / plate than the nominal pair can start overlapping the plate. Move such a bread away
    from the plate along world y (its side of the plate) until its footprint
    clears the plate by `margin`. sampling.apply_variation calls it only for held-out breads or plates.
    Modifies scene in place; returns the shift per side (m). Pairs that already clear are untouched."""
    out = {}
    for side, kind in kinds.items():
        key = f"bread_{side}"
        if key not in scene:
            continue
        L, W = bread_size(kind)[:2] * float(scales.get(side, 1.0))
        x, y, yaw = scene[key][:3]
        sgn = 1.0 if y >= scene["plate"][1] else -1.0
        dy = 0.0
        while dy <= max_shift and _overlaps(plate_name, scene["plate"], _footprint(x, y + sgn * dy, yaw, L, W), margin):
            dy += step
        if dy > 0:
            scene[key][1] = float(y + sgn * dy)
            out[side] = round(sgn * dy, 3)
    return out
