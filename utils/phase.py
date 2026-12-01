# -*- coding: utf-8 -*-
"""
Causal manipulation-phase estimator for serve_bread (mid-term report, Sec. 3.5 / Table 3).

One implementation is shared by
  * training  (training/FlowMatchingDataloader.py labels every demo frame from the
               human hand / object poses, in time order, using only current + past frames), and
  * execution (simulation/humanego_sim/runner.py labels every re-plan from the robot's own
               EE pose, gripper flag and perceived object poses),
so the phase a policy is conditioned on means the same thing at train and test time.

Phases (index = embedding row):
    0 UNKNOWN    hand not tracked / not enough evidence
    1 APPROACH   open hand moving toward the bread (also: re-approach after a failed grasp)
    2 GRASP      grasp closed near the bread, hand still in the pickup region (incl. initial hold)
    3 TRANSPORT  grasp held and the hand has left the pickup region
    4 RELEASE    after a grasp the hand opened near the plate (or the bread is on / near the plate)

Inputs are metric positions in ANY common frame (world for demos, camera for the robot):
distances are frame invariant, and the left arm's mirrored view preserves them too.
Grasp and kinematically latched object motion are interaction proxies, not contact
measurements (report, Sec. 3.5).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np

PHASE_UNKNOWN, PHASE_APPROACH, PHASE_GRASP, PHASE_TRANSPORT, PHASE_RELEASE = 0, 1, 2, 3, 4
PHASE_NAMES = ["unknown", "approach", "grasp", "transport", "release"]
NUM_PHASES = len(PHASE_NAMES)


@dataclass
class PhaseRuleConfig:
    """Thresholds (metres / seconds). Defaults are the starting point; select them on TRAINING
    demonstrations only (experiments/phase_audit.py sweeps them and reports coverage)."""
    near_bread: float = 0.12        # a grasp onset counts only if the hand is this close to the bread
    pickup_radius: float = 0.05     # hand displacement from the grasp-onset point that ends GRASP
    min_grasp_s: float = 0.20       # GRASP lasts at least this long (the "initial hold")
    near_plate: float = 0.15        # opening counts as RELEASE if hand or bread is this close to the plate
    debounce_on_s: float = 0.10     # raw grasp must stay closed this long before it counts (hysteresis)
    debounce_off_s: float = 0.10    # ... and open this long
    sticky_release: bool = True     # once RELEASE, stay there (the demo ends after placing)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Optional[dict]) -> "PhaseRuleConfig":
        cfg = PhaseRuleConfig()
        for k, v in (d or {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, type(getattr(cfg, k))(v))
        return cfg


class CausalPhaseEstimator:
    """Online (causal) phase estimator. Call reset() per episode, update() once per observation."""

    def __init__(self, cfg: Optional[PhaseRuleConfig] = None):
        self.cfg = cfg or PhaseRuleConfig()
        self.reset()

    def reset(self):
        self.g_stable = False            # debounced grasp state
        self._g_raw_prev = False
        self._g_change_t: Optional[float] = None
        self.has_grasped = False
        self.onset_t: Optional[float] = None
        self.onset_pos: Optional[np.ndarray] = None
        self.in_transport = False
        self.released = False
        self.phase = PHASE_UNKNOWN

    # ------------------------------------------------------------------
    def _debounce(self, t: float, g_raw: bool) -> bool:
        c = self.cfg
        if g_raw != self._g_raw_prev:
            self._g_change_t = t
            self._g_raw_prev = g_raw
        if g_raw != self.g_stable and self._g_change_t is not None:
            need = c.debounce_on_s if g_raw else c.debounce_off_s
            if t - self._g_change_t >= need - 1e-9:
                self.g_stable = g_raw
        return self.g_stable

    def update(self, t: float, hand_pos: Optional[Sequence[float]], grasp: float,
               bread_pos: Optional[Sequence[float]], plate_pos: Optional[Sequence[float]]) -> int:
        """t in seconds; positions (3,) metres in a common frame; grasp in [0, 1] (>0.5 = closed)."""
        c = self.cfg
        if hand_pos is None:
            self.phase = PHASE_UNKNOWN
            return self.phase
        h = np.asarray(hand_pos, dtype=np.float64)
        g = self._debounce(float(t), float(grasp) > 0.5)
        d_hb = float(np.linalg.norm(h - np.asarray(bread_pos))) if bread_pos is not None else np.inf
        d_hp = float(np.linalg.norm(h - np.asarray(plate_pos))) if plate_pos is not None else np.inf
        d_bp = (float(np.linalg.norm(np.asarray(bread_pos) - np.asarray(plate_pos)))
                if (bread_pos is not None and plate_pos is not None) else np.inf)

        if self.released and c.sticky_release:
            self.phase = PHASE_RELEASE
            return self.phase

        if not self.has_grasped:
            if g and d_hb < c.near_bread:
                self.has_grasped, self.onset_t, self.onset_pos = True, float(t), h.copy()
                self.in_transport = False
                self.phase = PHASE_GRASP
            else:
                self.phase = PHASE_APPROACH
            return self.phase

        if g:   # holding
            moved = float(np.linalg.norm(h - self.onset_pos)) > c.pickup_radius
            if self.in_transport or (moved and float(t) - self.onset_t >= c.min_grasp_s):
                self.in_transport = True
                self.phase = PHASE_TRANSPORT
            else:
                self.phase = PHASE_GRASP
            return self.phase

        # opened after a grasp
        if d_hp < c.near_plate or d_bp < c.near_plate:
            self.released = True
            self.phase = PHASE_RELEASE
        else:   # opened away from the plate: a failed / aborted grasp -> re-approach
            self.has_grasped, self.onset_t, self.onset_pos, self.in_transport = False, None, None, False
            self.phase = PHASE_APPROACH
        return self.phase


# ----------------------------------------------------------------------
# Offline labelling of a demonstration (training_data.json dicts, in time order)
# ----------------------------------------------------------------------
def _pos(T) -> Optional[np.ndarray]:
    if T is None:
        return None
    return np.asarray(T, dtype=np.float64)[:3, 3]


def label_demo_frames(frames: List[dict], hand_side: str = "right", hand_key: str = "hands",
                      bread_key: str = "obj1", plate_key: str = "obj2",
                      cfg: Optional[PhaseRuleConfig] = None, fps_default: float = 30.0) -> List[int]:
    """Causal phase labels for a time-ordered list of training_data.json dicts (one demo).
    Uses only the current and earlier frames, so a label is what an online estimator would say."""
    est = CausalPhaseEstimator(cfg)
    out = []
    for i, d in enumerate(frames):
        md = d.get("metadata", {})
        fps = float(md.get("fps", fps_default) or fps_default)
        t = float(md.get("idx", i)) / fps
        hands = (d.get("entities", {}) or {}).get(hand_key) or {}
        objs = (d.get("entities", {}) or {}).get("objects") or {}
        hd = hands.get(hand_side)
        hand_pos = _pos(hd["T_hand_to_world"]) if hd else None
        grasp = float(hd.get("grasp", 0.0)) if hd else 0.0
        bread = _pos(objs[bread_key]["T_obj_to_world"]) if bread_key in objs else None
        plate = _pos(objs[plate_key]["T_obj_to_world"]) if plate_key in objs else None
        out.append(est.update(t, hand_pos, grasp, bread, plate))
    return out


def summarize_labels(labels: Sequence[int]) -> Dict:
    """Coverage / ordering diagnostics for one demo's labels."""
    lab = list(labels)
    n = max(len(lab), 1)
    frac = {PHASE_NAMES[p]: lab.count(p) / n for p in range(NUM_PHASES)}
    seq = []
    for p in lab:
        if not seq or seq[-1] != p:
            seq.append(p)
    order = [p for p in seq if p != PHASE_UNKNOWN]
    first = {}
    for p in order:
        first.setdefault(p, len(first))
    full = all(p in first for p in (1, 2, 3, 4)) and first[1] < first[2] < first[3] < first[4]
    return {"frac": frac, "n_segments": len(seq), "sequence": [PHASE_NAMES[p] for p in seq][:12],
            "full_ordered": bool(full)}
