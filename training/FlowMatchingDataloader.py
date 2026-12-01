# -*- coding: utf-8 -*-
# @FileName: FlowMatchingDataloader.py
"""
The Ultimate FlowMatchingDataloader for Multi-Object Flow Matching & Paradigm Ablations.

Features & Ablations Supported:
- Variable Object Topology: Parses N objects and hands into a sequence of Interaction-Centric Tokens (ICTs).
- Visual Input Ablation: Supports raw RGB, inpainted RGB, or no visual input (State-only).
- Coordinate System Ablation: Toggles between Object-Centric and Ego-Centric reference frames.
- Action Representation Ablation: Supports 'absolute' or 'delta' action spaces.
- Kinematic Latching: Freezes T_obj_in_hand upon grasp to fix visual occlusion jitter via FK.
- Safe Temporal Stride: Dynamically caps stride near sequence end to prevent frozen-time bugs.
- 3D Geometry Injection: Explicitly extracts point clouds (PCD) for spatial boundary awareness.
- Dual-Hand Ready: Automatically expands Action and Heatmap dimensions for dual-arm tasks.
"""

from __future__ import annotations

import os
import json
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple, Any, Dict

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from scipy.spatial.transform import Rotation as ScipyR
from scipy.spatial.transform import Slerp

# --- Custom Unified Utils ---
from utils.utils_io import read_json, safe_imread_gray, safe_imread_rgb
from utils.utils_math import (
    clip01, 
    rotmat_to_o6d, 
    o6d_to_rotmat, 
    normalize_o6d, 
    normalize_pos, 
    unnormalize_pos, 
    interpolate_pose, 
    get_rrc_params, 
    apply_photometric_aug,
    apply_random_erasing
)

# =========================================================
# ---- Hyperparameters & Constants ----
# =========================================================

JSON_NAME = "training_data.json"
IMG_NAME = "rgb_WoArm_WArmObjKpts.png"

# Mapping from hand_tracking_method → entity key in training_data.json
HAND_METHOD_ENTITY_KEY = {
    "aria_mps":   "hands",
    "mediapipe":  "hands_mediapipe",
    "wilor":      "hands_wilor",
    "hamer":      "hands_hamer",
}
DEFAULT_STATS = {
    'pos': {
        'mean':[0.0, 0.0, 0.0],
        'std':[1.0, 1.0, 1.0]
    }
}

# Token Type IDs (For Transformer Positional / Semantic Identification)
TYPE_PAD = 0.0
TYPE_HAND_L = 1.0
TYPE_HAND_R = 2.0
TYPE_OBJ_ANCHOR = 3.0
TYPE_OBJ_OTHER = 4.0

# Number of points sampled per entity for explicit Geometry Injection
MAX_PTS_PER_ENTITY = 64 

# --- Augmentation Switches ---
AUG_ENABLE_DEFAULT = True

# Photometric Augmentation
AUG_IMG = True
AUG_IMG_PROB = 0.8
AUG_BRIGHTNESS_DELTA = 0.20
AUG_CONTRAST_DELTA = 0.20
AUG_GAMMA_DELTA = 0.15
AUG_NOISE_STD = 0.02
AUG_BLUR_PROB = 0.15
AUG_BLUR_KSIZE = 3
AUG_GRAY_PROB = 0.10
AUG_HUE_DELTA = 10
AUG_SAT_RANGE = (0.6, 1.4)

# Random Resized Crop (Viewpoint variability)
AUG_RRC = True
AUG_RRC_PROB = 0.5          
AUG_RRC_SCALE = (0.7, 1.0) 
AUG_RRC_RATIO = (0.9, 1.1)

# Target Action Jittering
AUG_TARGET_JITTERING = True
AUG_TARGET_POS_STD = 0.001
AUG_TARGET_ROT_STD = 0.5 

# Random Erasing (Cutout)
AUG_CUTOUT = True
AUG_CUTOUT_PROB = 0.5 
AUG_CUTOUT_N_HOLES = (3, 8)
AUG_CUTOUT_SIZE = (0.05, 0.2)

# Sub-step Interpolation (Temporal Stride)
AUG_TEMPORAL_STRIDE = False
AUG_STRIDE_RANGE = (1, 3)

# Sub-step Interpolation (Legacy Feature: interpolate between adjacent frames)
AUG_INTERP_PROB = 0.5

# =========================================================
# -------- Dataset Class --------
# =========================================================

@dataclass
class MPSSessions:
    mps_path: str



def latch_objects_over_session(paths, grasp, T_hand, objs, dist_gate: float = 0.20) -> Dict[str, Dict[str, list]]:
    """IDL G47 (B) kinematic latching over one session, as the released inference (inference/run_inference.py
    latch_objects) and the simulator do: when the hand closes (after having been open), the nearest object INCLUDING
    the anchor is locked to the hand if within dist_gate; while closed its pose = T_hand @ T_lock; after the release it
    stays where it was put. Returns {json path: {obj key: T_obj_to_world (list)}} for the frames whose pose changed.
    preprocess/DatasetGen.py skips the anchor here, so in the released serve_bread JSONs the bread never moves."""
    out, dyn, lock, closed_prev, released = {}, None, None, False, False
    for jp, g, Th, O in zip(paths, grasp, T_hand, objs):
        if dyn is None:
            dyn = {k: T.copy() for k, T in O.items()}
        closed = float(g) > 0.5
        if not closed:
            released = True
        if closed and not closed_prev and released and Th is not None and dyn:
            k, dmin = min(((k, float(np.linalg.norm(Th[:3, 3] - T[:3, 3]))) for k, T in dyn.items()), key=lambda x: x[1])
            lock = (k, np.linalg.inv(Th) @ dyn[k]) if dmin < dist_gate else None
        elif not closed and closed_prev:
            lock = None
        if closed and lock is not None and Th is not None:
            dyn[lock[0]] = Th @ lock[1]
        closed_prev = closed
        moved = {k: T.tolist() for k, T in dyn.items() if k in O and not np.allclose(T, O[k], atol=1e-6)}
        if moved:
            out[jp] = moved
    return out

class FlowMatchingDataloader(Dataset):
    """
    The Ultimate ICT Dataloader for Paradigm Ablations.
    """

    def __init__(
        self,
        sessions: List[MPSSessions],
        image_size: Tuple[int, int] = (240, 320),
        pred_horizon: int = 50,
        single_hand: bool = True,
        single_hand_side: str = "right",
        max_ict: int = 8,
        
        # --- Global Paradigm Ablation Switches ---
        img_name: Optional[str] = IMG_NAME,
        centric_mode: str = 'object_centric',       # 'object_centric' | 'ego_centric'
        frame_mode: str = 'anchor_frame',            # 'anchor_frame' | 'camera_frame'
        action_mode: str = 'absolute',              # 'absolute' or 'delta'
        use_pcd_features: bool = True,              # Explicit 3D Point Cloud Injection
        
        # --- Aux Switches ---
        use_aux_obj_dynamics: bool = True,         
        use_aux_visual_foresight: bool = True,     
        use_aux_temporal_contrastive: bool = True,
        
        enable_augmentation: bool = AUG_ENABLE_DEFAULT,
        enable_aug_img: bool = AUG_IMG,
        enable_aug_rrc: bool = AUG_RRC,
        enable_aug_target_jittering: bool = AUG_TARGET_JITTERING,
        enable_aug_cutout: bool = AUG_CUTOUT,
        enable_aug_temporal_stride: bool = AUG_TEMPORAL_STRIDE,
        enable_aug_interpolation: bool = False,
        seed: int = 7,
        stats: Optional[Dict] = None,
        disable_kinematic_latching: bool = False,

        # --- Hand Tracking Method ---
        hand_tracking_method: str = "aria_mps",   # "aria_mps" | "mediapipe" | "wilor" | "hamer"

        # --- Legacy Compatibility Switches ---
        use_legacy_image_loading: bool = False,   # True: read from JSON abs path at original res
        use_legacy_rng: bool = False,             # True: deterministic RNG per sample (seed + idx*N)

        # --- IDL G47: task / manipulation-phase conditioning labels ---
        task_name: str = "serve_bread",
        phase_onset_s: float = 0.5,

        # --- IDL G47: strided ICT history (recovery-aware policy) ---
        use_ict_history: bool = False,
        hist_len: int = 4,
        hist_stride: int = 15,          # frames (30 fps) between history entries
        hist_dropout: float = 0.3,      # P(replace the whole history by the current frame), training only
        g47_relabel_contact: bool = False,   # IDL G47 (b): grasp onset at contact (hand's lowest point)
        g47_contact_window_s: float = 0.6,
        g47_lag_aug: float = 0.0,            # IDL G47 (a): P(shown hand pose from t - d)
        g47_lag_max: int = 15,
        g47_flag_lag: float = 0.0,           # IDL G47 (a): P(shown grasp flag from d frames before the shown hand)
        g47_geo_label: bool = False,         # IDL G47 (a): gnow target / shown flag from the hand's arrival (geometric)
        g47_flag_noise: float = 0.0,         # IDL G47 (a): P(shown flag + drawn gripper replaced by a coin flip)
        g47_flag_lag_max: int = 15,
        g47_scale_aug: float = 0.0,          # IDL G47 (c): P(grasped object scaled about its bottom, hand follows)
        g47_scale_range: Tuple[float, float] = (0.7, 1.3),    # horizontal (length / width) scale
        g47_scale_z_range: Tuple[float, float] = (0.5, 1.2),  # vertical (height) scale, drawn independently
        g47_obj_height: float = 0.05,        # croissant height (m) used for the centre shift
        g47_latch_anchor: bool = False,      # IDL G47 (B): the released JSONs never latch the anchor (obj1 = the bread),
                                             # so its token stays on the table while it is carried; latch it as the
                                             # released inference / simulator do (nearest object incl. anchor, 0.20 m)
    ):
        super().__init__()
        self.use_ict_history, self.hist_len = use_ict_history, hist_len
        self.hist_stride, self.hist_dropout = hist_stride, hist_dropout
        self.g47_relabel_contact, self.g47_contact_window_s = g47_relabel_contact, g47_contact_window_s
        self.g47_lag_aug, self.g47_lag_max = g47_lag_aug, g47_lag_max
        self.g47_flag_lag, self.g47_flag_lag_max = g47_flag_lag, g47_flag_lag_max
        self.g47_geo_label, self.g47_flag_noise = g47_geo_label, g47_flag_noise
        self.g47_scale_aug, self.g47_scale_range, self.g47_obj_height = g47_scale_aug, tuple(g47_scale_range), g47_obj_height
        self.g47_scale_z_range = tuple(g47_scale_z_range)
        self._g47_dz = 0.0                                  # (c) world-z shift applied to hand + anchor object reads
        self._g47_pos: Dict[str, Tuple[int, int]] = {}     # json path -> (session id, index in session list)
        self._g47_sess: List[List[str]] = []               # session id -> frame json paths (with a hand)
        self._g47_mps: List[str] = []
        self._g47_label: Dict[str, float] = {}             # json path -> grasp label in use (relabelled or not)
        self.g47_latch_anchor = g47_latch_anchor
        self._g47_objpose: Dict[str, Dict[str, list]] = {}  # (B) json path -> {obj key: T_obj_to_world} while moved
        self._g47_orig: Dict[str, float] = {}              # json path -> label the image was drawn with
        self._g47_overlay = {}
        assert pred_horizon >= 1, "pred_horizon must be >= 1"

        self.sessions = sessions
        self.H, self.W = image_size
        self.pred_horizon = pred_horizon
        self.single_hand = single_hand
        self.single_hand_side = single_hand_side
        self.max_ict = max_ict
        
        self.img_name = img_name
        self.centric_mode = centric_mode
        self.frame_mode = frame_mode
        self.action_mode = action_mode
        self.use_pcd_features = use_pcd_features
        self.use_object_tokens = (centric_mode != 'ego_centric')  # derived from centric_mode
        
        self.use_aux_obj_dynamics = use_aux_obj_dynamics
        self.use_aux_visual_foresight = use_aux_visual_foresight
        self.use_aux_temporal_contrastive = use_aux_temporal_contrastive
        
        self.enable_augmentation = enable_augmentation
        self.enable_aug_img = enable_aug_img
        self.enable_aug_rrc = enable_aug_rrc
        self.enable_aug_target_jittering = enable_aug_target_jittering
        self.enable_aug_cutout = enable_aug_cutout
        self.enable_aug_temporal_stride = enable_aug_temporal_stride
        self.enable_aug_interpolation = enable_aug_interpolation
        self.seed = seed

        self.disable_kinematic_latching = disable_kinematic_latching
        self.hand_tracking_method = hand_tracking_method
        self.hand_entity_key = HAND_METHOD_ENTITY_KEY.get(hand_tracking_method, "hands")
        self.use_legacy_image_loading = use_legacy_image_loading
        self.use_legacy_rng = use_legacy_rng

        self.stats = stats if stats is not None else DEFAULT_STATS
        self.pos_mean = np.array(self.stats['pos']['mean'], dtype=np.float32)
        self.pos_std  = np.array(self.stats['pos']['std'], dtype=np.float32)

        # Token Dimension:[TypeID(1) + Pose_in_Ref(9) + HandL_in_This(9) + (Optional HandR_in_This(9)) + Flag(1)]
        self.ict_dim = 20 if self.single_hand else 29

        from training.PhaseLabels import task_index
        self.task_id = task_index(task_name)
        self.phase_onset_s = phase_onset_s
        self.sample_phase: Dict[str, int] = {}

        self.samples: List[str] = []
        self._build_index()

        print(f"[FlowMatchingDataloader] Built {len(self.samples)} samples.")
        print(f"  - Hand Method  : {self.hand_tracking_method} (key='{self.hand_entity_key}')")
        print(f"  - Image Input  : {self.img_name if self.img_name else 'DISABLED (State-only)'}")
        print(f"  - Frame Mode   : {self.frame_mode.upper()}")
        print(f"  - Action Mode  : {self.action_mode.upper()}")
        print(f"  - Aux  : ObjDynamics={self.use_aux_obj_dynamics} | VisForesight={self.use_aux_visual_foresight} | TempContrastive={self.use_aux_temporal_contrastive}")
        print(f"  - 3D PCD Feats : {self.use_pcd_features}")

    def __len__(self):
        return len(self.samples)
    
    # ---------------------
    # Index Builder
    # ---------------------
    def _build_index(self):
        self.samples.clear()
        for spec in self.sessions:
            all_data_dir = os.path.join(spec.mps_path, "preprocess", "all_data")
            if not os.path.isdir(all_data_dir):
                continue

            frame_names = sorted([d for d in os.listdir(all_data_dir) if d.isdigit()])
            sess_paths, sess_g, sess_t, sess_z = [], [], [], []
            sess_h, sess_b, sess_p = [], [], []                 # IDL G47 geometric label: hand / bread / plate xyz
            sess_T, sess_O = [], []                             # IDL G47 (B): hand pose / object poses per frame
            for fn in frame_names:
                jpath = os.path.join(all_data_dir, fn, JSON_NAME)
                if not os.path.exists(jpath):
                    continue

                d0 = read_json(jpath)
                if d0 is None or not self._frame_has_required_fields(d0):
                    continue

                self.samples.append(jpath)
                sess_paths.append(jpath)
                sess_g.append(self._grasp_of(d0))
                _h = (d0.get("entities", {}).get(self.hand_entity_key) or {}).get(self.single_hand_side)
                sess_z.append(float(np.asarray(_h["T_hand_to_world"])[2, 3]) if isinstance(_h, dict) else np.nan)
                if self.g47_geo_label:
                    _o = d0.get("entities", {}).get("objects") or {}
                    _xyz = lambda e, k: (np.asarray(e[k], float)[:3, 3] if isinstance(e, dict) and k in e
                                         else np.full(3, np.nan))
                    sess_h.append(_xyz(_h, "T_hand_to_world"))
                    sess_b.append(_xyz(_o.get("obj1"), "T_obj_to_world"))
                    sess_p.append(_xyz(_o.get("obj2"), "T_obj_to_world"))
                if self.g47_latch_anchor:
                    sess_T.append(np.asarray(_h["T_hand_to_world"], float) if isinstance(_h, dict) and "T_hand_to_world" in _h else None)
                    sess_O.append({k: np.asarray(v["T_obj_to_world"], float) for k, v in
                                   (d0.get("entities", {}).get("objects") or {}).items()
                                   if isinstance(v, dict) and "T_obj_to_world" in v})
                md = d0.get("metadata", {})
                sess_t.append(float(md.get("idx", int(fn))) / float(md.get("fps", 30) or 30))

            from training.PhaseLabels import phases_from_grasp
            for jp, ph in zip(sess_paths, phases_from_grasp(sess_g, sess_t, self.phase_onset_s)):
                self.sample_phase[jp] = ph

            # IDL G47: session bookkeeping for lag augmentation / relabelling
            sid = len(self._g47_sess)
            self._g47_sess.append(sess_paths); self._g47_mps.append(spec.mps_path)
            new_g = sess_g
            if self.g47_relabel_contact and len(sess_g):
                from training.G47Aug import contact_onsets
                new_g = list(contact_onsets(np.asarray(sess_g), np.asarray(sess_z), 30.0, self.g47_contact_window_s))
            if self.g47_geo_label and len(sess_g):
                from training.G47Aug import geometric_grasp_label
                new_g = list(geometric_grasp_label(sess_g, sess_h, sess_b, sess_p, 30.0))
            if self.g47_latch_anchor and len(sess_paths):
                self._g47_objpose.update(latch_objects_over_session(sess_paths, sess_g, sess_T, sess_O))
            for i, jp in enumerate(sess_paths):
                self._g47_pos[jp] = (sid, i)
                self._g47_orig[jp] = 1.0 if sess_g[i] > 0.5 else 0.0
                self._g47_label[jp] = 1.0 if new_g[i] > 0.5 else 0.0

    def _read(self, path: str):
        """read_json + IDL G47 relabelled grasp (b) for this frame's hand."""
        d = read_json(path)
        if d and path in self._g47_objpose:                 # (B) latched object poses (before the (c) shift)
            objs = d.get("entities", {}).get("objects") or {}
            for k, T in self._g47_objpose[path].items():
                if isinstance(objs.get(k), dict):
                    objs[k]["T_obj_to_world"] = T; objs[k]["is_dynamic"] = True
        if d and self.g47_relabel_contact and path in self._g47_label:
            h = (d.get("entities", {}).get(self.hand_entity_key) or {}).get(self.single_hand_side)
            if isinstance(h, dict):
                h["grasp"] = self._g47_label[path]
        if d and self._g47_dz != 0.0:
            self._g47_shift(d)
        return d

    def _g47_shift(self, d: dict) -> None:
        """(c) Shift this frame's hand and anchor (grasped) object down/up by _g47_dz in world z (in place)."""
        ents = d.get("entities", {})
        h = (ents.get(self.hand_entity_key) or {}).get(self.single_hand_side)
        if isinstance(h, dict) and "T_hand_to_world" in h:
            T = np.array(h["T_hand_to_world"], dtype=np.float64); T[2, 3] += self._g47_dz; h["T_hand_to_world"] = T.tolist()
        ak = d.get("metadata", {}).get("anchor_key", "obj1")
        o = (ents.get("objects") or {}).get(ak)
        if isinstance(o, dict) and "T_obj_to_world" in o:
            T = np.array(o["T_obj_to_world"], dtype=np.float64); T[2, 3] += self._g47_dz; o["T_obj_to_world"] = T.tolist()

    def _g47_rel(self, jpath: str, k: int) -> str:
        """Session frame k positions away from jpath (clipped to the session)."""
        sid, i = self._g47_pos[jpath]
        L = self._g47_sess[sid]
        return L[min(max(i + k, 0), len(L) - 1)]

    def _grasp_of(self, d: dict) -> float:
        hands = d.get("entities", {}).get(self.hand_entity_key, {}) or {}
        side = self.single_hand_side if self.single_hand else ("right" if "right" in hands else "left")
        h = hands.get(side)
        return float(h.get("grasp", 0.0)) if isinstance(h, dict) else 0.0

    def _frame_has_required_fields(self, d: dict) -> bool:
        if not isinstance(d, dict): return False

        # Legacy mode: require image path exists in JSON
        if self.use_legacy_image_loading:
            obs = d.get("obs", {})
            if not isinstance(obs, dict): return False
            if obs.get("rgb_WoArm_WArmObjKpts_path") is None: return False

        hands = d.get("entities", {}).get(self.hand_entity_key, {})
        if hands is None:
            hands = {}  # method not generated → treat as empty
        if self.single_hand and self.single_hand_side not in hands:
            return False
        return True

    def _get_future_json_path(self, json_path: str, step: int) -> str:
        frame_dir = os.path.dirname(json_path)
        all_data_dir = os.path.dirname(frame_dir)
        try:
            t = int(os.path.basename(frame_dir))
        except Exception: 
            return ""
        fut_dir = os.path.join(all_data_dir, f"{t + step:05d}")
        return os.path.join(fut_dir, JSON_NAME)

    # ---------------------
    # Geometry Architecture
    # ---------------------
    def _get_T_w2ref(self, d: dict) -> np.ndarray:
        w_trans = d["metadata"]["world_transforms"]
        if self.frame_mode == 'anchor_frame':
            T_ref_w = np.array(w_trans["virtual_static_anchor"], dtype=np.float32)
        elif self.frame_mode == 'camera_frame':
            T_ref_w = np.array(w_trans["cam0"], dtype=np.float32)
        else:
            raise ValueError(f"Unknown frame_mode: {self.frame_mode}")
        return np.linalg.inv(T_ref_w)

    def _encode_geometry(self, T_matrix: np.ndarray) -> np.ndarray:
        pos = normalize_pos(T_matrix[:3, 3], self.pos_mean, self.pos_std)
        o6d = normalize_o6d(rotmat_to_o6d(T_matrix[:3, :3]))
        return np.concatenate([pos, o6d])

    def _pad_point_cloud(self, pts: np.ndarray) -> np.ndarray:
        out = np.zeros((MAX_PTS_PER_ENTITY, 3), dtype=np.float32)
        if pts is None or len(pts) == 0:
            return out
        n = len(pts)
        if n >= MAX_PTS_PER_ENTITY:
            indices = np.linspace(0, n - 1, MAX_PTS_PER_ENTITY, dtype=int)
            out[:] = pts[indices]
        else:
            out[:n] = pts
            pad_indices = np.random.choice(n, MAX_PTS_PER_ENTITY - n, replace=True)
            out[n:] = pts[pad_indices]
        return out

    # ---------------------
    # ICT Building
    # ---------------------
    def _build_ict(self, d: dict, T_w2ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        tokens = []
        pcds =[]
        
        ents = d.get("entities", {})
        hands = ents.get(self.hand_entity_key, {})
        if hands is None: hands = {}  # null means method not generated
        objs = ents.get("objects", {})
        anchor_key = d["metadata"].get("anchor_key", "obj1")
        obs_kpts = d.get("obs", {}).get("objects_kpts", {})

        T_hL_w = np.array(hands["left"]["T_hand_to_world"]) if "left" in hands else None
        T_hR_w = np.array(hands["right"]["T_hand_to_world"]) if "right" in hands else None

        def calc_hand_relations(T_ent_w: np.ndarray) -> np.ndarray:
            rels =[]
            T_w2ent = np.linalg.inv(T_ent_w)
            if self.single_hand:
                T_h = T_hR_w if self.single_hand_side == "right" else T_hL_w
                rels.append(self._encode_geometry(T_w2ent @ T_h) if T_h is not None else np.zeros(9, dtype=np.float32))
            else:
                rels.append(self._encode_geometry(T_w2ent @ T_hL_w) if T_hL_w is not None else np.zeros(9, dtype=np.float32))
                rels.append(self._encode_geometry(T_w2ent @ T_hR_w) if T_hR_w is not None else np.zeros(9, dtype=np.float32))
            return np.concatenate(rels)

        # 1. Add Hand Tokens
        n_hand_rel = 9 if self.single_hand else 18   # size of hand_in_hand vector
        hand_sides = [self.single_hand_side] if self.single_hand else ["left", "right"]
        for side in hand_sides:
            if side in hands:
                T_h_w = np.array(hands[side]["T_hand_to_world"])
                grasp = float(hands[side]["grasp"])
                # Binarize grasp for consistency (aria=binary, teleop may be continuous)
                grasp = 1.0 if grasp > 0.5 else 0.0
                type_id = TYPE_HAND_L if side == "left" else TYPE_HAND_R

                pose_in_ref = self._encode_geometry(T_w2ref @ T_h_w)
                if self.use_object_tokens:
                    hand_in_hand = calc_hand_relations(T_h_w)
                else:
                    # Pure ego: zero out hand-to-entity relations
                    hand_in_hand = np.zeros(n_hand_rel, dtype=np.float32)
                tok = np.concatenate([[type_id], pose_in_ref, hand_in_hand, [grasp]])
                tokens.append(tok.astype(np.float32))

                p_hand_ref = (T_w2ref @ T_h_w)[:3, 3]
                pcds.append(self._pad_point_cloud(np.array([p_hand_ref])))
            else:
                tokens.append(np.zeros(self.ict_dim, dtype=np.float32))
                pcds.append(np.zeros((MAX_PTS_PER_ENTITY, 3), dtype=np.float32))

        if self.use_object_tokens:
            # 2. Add Anchor Object Token
            if anchor_key in objs:
                T_anc_w = np.array(objs[anchor_key]["T_obj_to_world"])
                pose_in_ref = self._encode_geometry(T_w2ref @ T_anc_w)
                hand_in_anc = calc_hand_relations(T_anc_w)

                tok = np.concatenate([[TYPE_OBJ_ANCHOR], pose_in_ref, hand_in_anc, [-1.0]])
                tokens.append(tok.astype(np.float32))

                pts_w = np.array(obs_kpts.get(anchor_key, {}).get("world", []))
                pts_ref = (T_w2ref[:3, :3] @ pts_w.T).T + T_w2ref[:3, 3] if len(pts_w) > 0 else np.array([(T_w2ref @ T_anc_w)[:3, 3]])
                pcds.append(self._pad_point_cloud(pts_ref))

            # 3. Add Other Object Tokens
            for k, v in objs.items():
                if k == anchor_key: continue
                T_obj_w = np.array(v["T_obj_to_world"])
                pose_in_ref = self._encode_geometry(T_w2ref @ T_obj_w)
                hand_in_obj = calc_hand_relations(T_obj_w)

                tok = np.concatenate([[TYPE_OBJ_OTHER], pose_in_ref, hand_in_obj, [-1.0]])
                tokens.append(tok.astype(np.float32))

                pts_w = np.array(obs_kpts.get(k, {}).get("world", []))
                pts_ref = (T_w2ref[:3, :3] @ pts_w.T).T + T_w2ref[:3, 3] if len(pts_w) > 0 else np.array([(T_w2ref @ T_obj_w)[:3, 3]])
                pcds.append(self._pad_point_cloud(pts_ref))

        # 4. Final Padding & Masking
        state = np.zeros((self.max_ict, self.ict_dim), dtype=np.float32)
        pcd_state = np.zeros((self.max_ict, MAX_PTS_PER_ENTITY, 3), dtype=np.float32)
        mask = np.zeros(self.max_ict, dtype=bool)
        n_tok = min(len(tokens), self.max_ict)
        
        for i in range(n_tok):
            if tokens[i][0] == TYPE_PAD: continue
            state[i] = tokens[i]
            pcd_state[i] = pcds[i]
            if tokens[i][0] != TYPE_PAD: 
                mask[i] = True

        return state, pcd_state, mask

    # ---------------------
    # Legacy Sub-step Interpolation Helpers
    # ---------------------
    def _interpolate_T_w2ref(self, d0: dict, d1: dict, alpha: float) -> np.ndarray:
        """Interpolates the snapshot reference frame for sub-step training (legacy feature)."""
        T_w2ref_0 = self._get_T_w2ref(d0)
        T_w2ref_1 = self._get_T_w2ref(d1)

        T_ref0_w = np.linalg.inv(T_w2ref_0)
        T_ref1_w = np.linalg.inv(T_w2ref_1)

        p0, R0 = T_ref0_w[:3, 3], T_ref0_w[:3, :3]
        p1, R1 = T_ref1_w[:3, 3], T_ref1_w[:3, :3]

        p_a, R_a = interpolate_pose(p0, R0, p1, R1, alpha)
        T_ref_a_w = np.eye(4, dtype=np.float32)
        T_ref_a_w[:3, :3] = R_a
        T_ref_a_w[:3, 3] = p_a

        return np.linalg.inv(T_ref_a_w)

    def _build_ict_interpolated(self, d0: dict, d1: dict, T_w2ref_a: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linearly interpolates tokens between two frames for sub-step augmentation (legacy feature)."""
        state0, pcd0, mask0 = self._build_ict(d0, T_w2ref_a)
        state1, pcd1, mask1 = self._build_ict(d1, T_w2ref_a)

        state_interp = np.zeros_like(state0)
        pcd_interp = np.zeros_like(pcd0)
        mask_interp = mask0 & mask1  # Token must be valid in both frames

        for i in range(self.max_ict):
            if mask_interp[i]:
                state_interp[i] = state0[i] + (state1[i] - state0[i]) * alpha
                state_interp[i, 0] = state0[i, 0]  # Keep TypeID exact
                pcd_interp[i] = pcd0[i] + (pcd1[i] - pcd0[i]) * alpha

        return state_interp, pcd_interp, mask_interp

    # ---------------------
    # Aux Targets & Trajectory Building
    # ---------------------
    def _build_targets(self, json_path0: str, T_w2ref_base: np.ndarray, idx: int, stride: int, d0: dict) -> Dict[str, torch.Tensor]:
        K = self.pred_horizon
        
        # Dual-Hand dynamic dimension mapping
        hand_sides =[self.single_hand_side] if self.single_hand else ["left", "right"]
        num_hands = len(hand_sides)
        
        y_pos = np.zeros((K, num_hands, 3), dtype=np.float32)
        y_o6d = np.zeros((K, num_hands, 6), dtype=np.float32)
        y_g = np.zeros((K, num_hands, 1), dtype=np.float32)
        
        y_obj_pos = np.zeros((K, 3), dtype=np.float32)
        y_obj_o6d = np.zeros((K, 6), dtype=np.float32)
        
        # --- 2D TRACE TARGET (Replaces Heatmap) ---
        num_trace_targets = num_hands + (1 if self.use_aux_obj_dynamics else 0)
        y_2d_trace = np.zeros((K, num_trace_targets, 2), dtype=np.float32)

        # Target Array for the 'Done' flag
        y_done = np.zeros((K, 1), dtype=np.float32)
        
        anchor_key = d0["metadata"].get("anchor_key", "obj1")
        c2w = np.array(d0["metadata"]["c2w"])
        K_cam = np.array(d0["metadata"]["k"]).reshape(3, 3)
        w2c = np.linalg.inv(c2w)

        # get resolution of orig image
        orig_w = int(d0["metadata"].get("w", 640))
        orig_h = int(d0["metadata"].get("h", 480))

        # Base poses for Delta Action
        T_h_ref_base = {side: None for side in hand_sides}
        T_obj_ref_base = None

        # Kinematic Latching Tracking
        latched_T_obj_in_hand = None

        for k in range(1, K + 1):
            fut_idx = k * stride 
            dk = self._read(self._get_future_json_path(json_path0, fut_idx))
            
            # Forward Fill if JSON is missing
            if not dk:
                if k > 1: 
                    y_pos[k-1] = y_pos[k-2]; y_o6d[k-1] = y_o6d[k-2]; y_g[k-1] = y_g[k-2]
                    y_obj_pos[k-1] = y_obj_pos[k-2]; y_obj_o6d[k-1] = y_obj_o6d[k-2]
                    y_2d_trace[k-1] = y_2d_trace[k-2]
                    y_done[k-1] = y_done[k-2]
                continue

            # Parse Done Flag from Metadata
            y_done[k-1, 0] = float(dk.get("metadata", {}).get("is_finished", 0.0))
            
            hands = dk.get("entities", {}).get(self.hand_entity_key, {})
            if hands is None: hands = {}  # null means method not generated
            objs = dk.get("entities", {}).get("objects", {})

            # ---------------------------------------------
            # Extract Hand Trajectories
            # ---------------------------------------------
            for h_idx, side in enumerate(hand_sides):
                if side in hands:
                    T_hk_w = np.array(hands[side]["T_hand_to_world"], dtype=np.float32)
                    T_hk_ref = T_w2ref_base @ T_hk_w
                    
                    if T_h_ref_base[side] is None: 
                        T_h_ref_base[side] = T_hk_ref.copy()
                    
                    if self.action_mode == 'delta':
                        T_delta = np.linalg.inv(T_h_ref_base[side]) @ T_hk_ref
                        y_pos[k-1, h_idx] = normalize_pos(T_delta[:3, 3], self.pos_mean, self.pos_std)
                        y_o6d[k-1, h_idx] = normalize_o6d(rotmat_to_o6d(T_delta[:3, :3]))
                    else:
                        y_pos[k-1, h_idx] = normalize_pos(T_hk_ref[:3, 3], self.pos_mean, self.pos_std)
                        y_o6d[k-1, h_idx] = normalize_o6d(rotmat_to_o6d(T_hk_ref[:3, :3]))
                    
                    raw_g = float(hands[side]["grasp"])
                    y_g[k-1, h_idx, 0] = 1.0 if raw_g > 0.5 else 0.0  # binarize

                    # Visual Foresight Projection (Hands)
                    if self.use_aux_visual_foresight:
                        y_2d_trace[k-1, h_idx] = self._project_to_2d_trace(T_hk_w[:3, 3], w2c, K_cam, orig_w, orig_h)
                else:
                    # Forward Fill Hand if momentarily missing tracking
                    if k > 1:
                        y_pos[k-1, h_idx] = y_pos[k-2, h_idx]; y_o6d[k-1, h_idx] = y_o6d[k-2, h_idx]; y_g[k-1, h_idx] = y_g[k-2, h_idx]
                        if self.use_aux_visual_foresight: 
                            y_2d_trace[k-1, h_idx] = y_2d_trace[k-2, h_idx]

            # ---------------------------------------------
            # Extract Object Dynamics (with Kinematic Latching)
            # ---------------------------------------------
            if self.use_aux_obj_dynamics and anchor_key in objs:
                T_ok_w_raw = np.array(objs[anchor_key]["T_obj_to_world"], dtype=np.float32)
                
                # --- KINEMATIC LATCHING LOGIC ---
                # Check if dominant hand is grasping the object
                dominant_hand = self.single_hand_side if self.single_hand else "right"
                is_grasped = (dominant_hand in hands) and (float(hands[dominant_hand]["grasp"]) > 0.5)
                
                if is_grasped and not self.disable_kinematic_latching:
                    T_hk_w = np.array(hands[dominant_hand]["T_hand_to_world"])
                    if latched_T_obj_in_hand is None:
                        # Compute relative transform at the exact moment of grasp
                        latched_T_obj_in_hand = np.linalg.inv(T_hk_w) @ T_ok_w_raw
                    # Override visual tracking with Forward Kinematics
                    T_ok_w = T_hk_w @ latched_T_obj_in_hand
                else:
                    # Unlatch
                    latched_T_obj_in_hand = None
                    T_ok_w = T_ok_w_raw

                T_ok_ref = T_w2ref_base @ T_ok_w
                
                if T_obj_ref_base is None: 
                    T_obj_ref_base = T_ok_ref.copy()
                
                if self.action_mode == 'delta':
                    T_obj_delta = np.linalg.inv(T_obj_ref_base) @ T_ok_ref
                    y_obj_pos[k-1] = normalize_pos(T_obj_delta[:3, 3], self.pos_mean, self.pos_std)
                    y_obj_o6d[k-1] = normalize_o6d(rotmat_to_o6d(T_obj_delta[:3, :3]))
                else:
                    y_obj_pos[k-1] = normalize_pos(T_ok_ref[:3, 3], self.pos_mean, self.pos_std)
                    y_obj_o6d[k-1] = normalize_o6d(rotmat_to_o6d(T_ok_ref[:3, :3]))
                    
                # Visual Foresight Projection (Object is the last channel)
                if self.use_aux_visual_foresight:
                    y_2d_trace[k-1, -1] = self._project_to_2d_trace(T_ok_w[:3, 3], w2c, K_cam, orig_w, orig_h)
        # ---------------------------------------------
        # Jittering & Flattening
        # ---------------------------------------------
        if self.enable_augmentation and self.enable_aug_target_jittering:
            rng = np.random.RandomState(self.seed + idx * 123) if self.use_legacy_rng else np.random.RandomState()
            y_pos += (rng.randn(*y_pos.shape).astype(np.float32) * AUG_TARGET_POS_STD) / self.pos_std
            y_o6d += rng.randn(*y_o6d.shape).astype(np.float32) * (AUG_TARGET_ROT_STD / 180.0)

        # Flatten Hand Trajectories (B, K, 10) or (B, K, 20)
        y_action_flat = np.concatenate([y_pos.reshape(K, -1), y_o6d.reshape(K, -1), y_g.reshape(K, -1)], axis=-1)
        y_action_tensor = torch.from_numpy(y_action_flat).float()

        # Object Trajectory (B, K, 9)
        y_obj_action_tensor = torch.cat([torch.from_numpy(y_obj_pos), torch.from_numpy(y_obj_o6d)], dim=-1).float()

        return {
            "y_action": y_action_tensor,
            "y_obj_action": y_obj_action_tensor,
            "y_2d_trace": torch.from_numpy(y_2d_trace).float(),
            "y_done": torch.from_numpy(y_done).float()
        }


    def _project_to_2d_trace(self, pt_w: np.ndarray, T_w2c: np.ndarray, K_cam: np.ndarray, orig_W: float, orig_H: float) -> Tuple[float, float]:
        """ PROJECTS 3D POINT TO 2D NORMALIZED UV[0, 1] """
        pt_c = (T_w2c[:3, :3] @ pt_w.reshape(3) + T_w2c[:3, 3])
        if pt_c[2] < 1e-4: return 0.5, 0.5 
        u = K_cam[0, 0] * pt_c[0] / pt_c[2] + K_cam[0, 2]
        v = K_cam[1, 1] * pt_c[1] / pt_c[2] + K_cam[1, 2]
        return float(np.clip(u / orig_W, 0.0, 1.0)), float(np.clip(v / orig_H, 0.0, 1.0))
    

    # ---------------------
    # Images Loader
    # ---------------------
    def _g47_edit_image(self, bgr: np.ndarray, json_path0: str, jp_hand: str, flag: float,
                        dz: float = 0.0, sc=None) -> np.ndarray:
        """Erase the drawn gripper + object dots of this frame and redraw them with the shown hand (pose of jp_hand
        shifted by dz in world z, grasp state flag); with sc != 1 the anchor object's pixels and contour are scaled
        about its bottom point. Works at the image's native resolution (640x480)."""
        from training.G47Aug import OverlayRenderer, SessionOverlay, scale_object_pixels, scale_points, contour_pivot
        sid, _ = self._g47_pos[json_path0]
        so = self._g47_overlay.get(sid)
        if so is None:
            so = self._g47_overlay[sid] = SessionOverlay(self._g47_mps[sid])
        if not hasattr(self, "_g47_R"):
            self._g47_R = OverlayRenderer()
        R = self._g47_R
        fn = os.path.basename(os.path.dirname(json_path0))
        fh = os.path.basename(os.path.dirname(jp_hand))
        cam, h0, hh = so.cam(fn), so.hand(fn), so.hand(fh)
        if cam is None or h0 is None or hh is None:
            return bgr
        K, w2c = cam
        sx, sy = bgr.shape[1] / 640.0, bgr.shape[0] / 480.0
        pal = R.c["obj_colors"]
        tracks = so.obj_tracks(fn)
        objs, objs_new = [], []
        pivot = None
        for i, (k, v) in enumerate(tracks.items()):
            objs += R.obj_points(v, pal[i % len(pal)])
            if sc is not None and k == "obj1":
                pivot = contour_pivot(v)
                v = scale_points(v, pivot, sc) if pivot is not None else v
            objs_new += R.obj_points(v, pal[i % len(pal)])
        Th = hh[0].copy(); Th[2, 3] += dz
        rs = lambda P: [(u * sx, v * sy, c, r) for u, v, c, r in P]
        out = R.redraw(bgr, rs(R.hand_points(h0[0], h0[1], K, w2c) + objs), [])
        if pivot is not None:
            m = cv2.imread(os.path.join(so.all_data, fn, "mask_obj1.png"), 0)
            if m is not None:
                m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                out = scale_object_pixels(out, m, (pivot[0] * sx, pivot[1] * sy), sc)
        return R.redraw(out, [], rs(R.hand_points(Th, flag > 0.5, K, w2c) + objs_new))

    def _load_image_tensor(self, d0: dict, idx: int, edit=None) -> torch.Tensor:
        if not self.img_name:
            return torch.zeros((3, self.H, self.W), dtype=torch.float32)

        # --- Path Resolution ---
        if self.use_legacy_image_loading:
            # Legacy: read absolute path from JSON, load at original resolution
            img_path = d0.get("obs", {}).get("rgb_WoArm_WArmObjKpts_path", "")
            md = d0.get("metadata", {})
            h0 = int(md.get("h", 640) or 640)
            w0 = int(md.get("w", 640) or 640)
            raw = safe_imread_rgb(img_path, h0, w0)
            rgb = cv2.cvtColor(edit(raw) if edit is not None else raw, cv2.COLOR_BGR2RGB)
        else:
            # New: construct path from frame_dir + img_name, load at target resolution
            frame_dir = os.path.dirname(d0["obs"]["rgb_path"])
            img_path = os.path.join(frame_dir, self.img_name)
            if edit is not None:                       # IDL G47: edit at native resolution, then resize
                raw = cv2.resize(edit(cv2.imread(img_path)), (self.W, self.H), interpolation=cv2.INTER_AREA)
            else:
                raw = safe_imread_rgb(img_path, self.H, self.W)
            rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        # --- RNG Strategy ---
        def _make_rng(salt: int) -> np.random.RandomState:
            if self.use_legacy_rng:
                return np.random.RandomState(self.seed + idx * salt)
            return np.random.RandomState()

        # --- Random Resized Crop (at current resolution, before final resize) ---
        if self.enable_augmentation and self.enable_aug_rrc:
            rng_rrc = _make_rng(7)
            if rng_rrc.rand() < AUG_RRC_PROB:
                y, x, h, w = get_rrc_params(rgb.shape[0], rgb.shape[1], AUG_RRC_SCALE, AUG_RRC_RATIO, rng_rrc)
                rgb = rgb[y:y+h, x:x+w]

        # --- Final Resize ---
        rgb = cv2.resize(rgb, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        rgb_f = rgb.astype(np.float32) / 255.0

        # --- Cutout ---
        if self.enable_augmentation and self.enable_aug_cutout:
            rng_cutout = _make_rng(888)
            if rng_cutout.rand() < AUG_CUTOUT_PROB:
                rgb_f = apply_random_erasing(rgb_f, rng_cutout, AUG_CUTOUT_PROB, AUG_CUTOUT_N_HOLES, AUG_CUTOUT_SIZE)

        # --- Photometric ---
        if self.enable_augmentation and self.enable_aug_img:
            rng_photo = _make_rng(9973)
            rgb_f = apply_photometric_aug(rgb_f, rng_photo, AUG_IMG_PROB, AUG_BRIGHTNESS_DELTA, AUG_CONTRAST_DELTA, AUG_GAMMA_DELTA, AUG_NOISE_STD, AUG_BLUR_PROB, AUG_BLUR_KSIZE, AUG_GRAY_PROB, AUG_HUE_DELTA, AUG_SAT_RANGE)

        return torch.from_numpy(np.transpose(rgb_f, (2, 0, 1))).float()

    # ---------------------
    # __getitem__
    # ---------------------
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        json_path0 = self.samples[idx]
        self._g47_dz = 0.0
        d0 = self._read(json_path0)
        # IDL G47 (a): the shown hand (token + drawn gripper) may lag the true frame and its grasp flag may be
        # stale; y_gnow = grasp label of the frame whose hand is shown ("should it be closed now").
        d_in, g47_edit, y_gnow = d0, None, None
        if json_path0 in self._g47_pos:
            aug = self.enable_augmentation
            dp = np.random.randint(1, self.g47_lag_max + 1) if aug and np.random.rand() < self.g47_lag_aug else 0
            jp_hand = self._g47_rel(json_path0, -dp) if dp else json_path0
            y_gnow = self._g47_label[jp_hand]
            flag = y_gnow
            if aug and self.g47_flag_noise > 0 and np.random.rand() < self.g47_flag_noise:
                # the shown gripper state carries no information about y_gnow: the head must use where the hand is
                flag = float(np.random.rand() < 0.5)
            elif aug and np.random.rand() < self.g47_flag_lag:
                # stale flag: the gripper state of up to g47_flag_lag_max frames earlier, preferring one that
                # differs from now (otherwise the head just copies the input flag; transitions are rare)
                for k in range(1, self.g47_flag_lag_max + 1):
                    f = self._g47_label[self._g47_rel(jp_hand, -k)]
                    if f != y_gnow:
                        flag = f
                        break
            sc = None
            if aug and np.random.rand() < self.g47_scale_aug:
                # anisotropic: horizontal s_xy and vertical s_z drawn independently; the centre height follows
                # s_z only. Image: u scaled by s_xy; v (oblique view: depth + height) by the mean of both.
                s_xy = float(np.random.uniform(*self.g47_scale_range))
                s_z = float(np.random.uniform(*self.g47_scale_z_range))
                sc = (s_xy, 0.5 * (s_xy + s_z))
                self._g47_dz = -(1.0 - s_z) * self.g47_obj_height / 2.0   # every later read is shifted
                d0 = self._read(json_path0)
            if dp or sc is not None or flag != self._g47_orig[json_path0]:
                d_h = self._read(jp_hand) if dp else d0
                hk, sd = self.hand_entity_key, self.single_hand_side
                h_new = dict(d_h["entities"][hk][sd]); h_new["grasp"] = flag
                ents = dict(d0["entities"]); ents[hk] = dict(ents.get(hk) or {}); ents[hk][sd] = h_new
                d_in = dict(d0); d_in["entities"] = ents
                g47_edit = (json_path0, jp_hand, flag, self._g47_dz, sc)

        # 1. Temporal Speed Perturbation: Safe Dynamic Stride Sample
        stride = 1
        if self.enable_augmentation and self.enable_aug_temporal_stride:
            rng = np.random.RandomState()
            max_s = AUG_STRIDE_RANGE[1]

            while max_s > 1:
                test_path = self._get_future_json_path(json_path0, self.pred_horizon * max_s)
                if os.path.exists(test_path):
                    break
                max_s -= 1

            if max_s >= AUG_STRIDE_RANGE[0]:
                stride = rng.randint(AUG_STRIDE_RANGE[0], max_s + 1)

        # 2. Sub-step Interpolation (Legacy Feature)
        alpha = 0.0
        json_path1 = self._get_future_json_path(json_path0, 1)
        exists_next = os.path.exists(json_path1)

        if self.enable_augmentation and self.enable_aug_interpolation and exists_next:
            if np.random.rand() < AUG_INTERP_PROB:
                alpha = np.random.rand()

        d1 = self._read(json_path1) if alpha > 0 else d0
        d_vis = d1 if alpha > 0.5 else d0  # Use visually closer frame for image

        # 3. Load Visual Representation
        x_rgb = self._load_image_tensor(d_vis, idx, edit=(
            (lambda bgr: self._g47_edit_image(bgr, *g47_edit)) if g47_edit is not None and d_vis is d0 else None))

        # 4. Build Base Reference Frame & Tokens
        if alpha > 0 and d1 is not None:
            T_w2ref_base = self._interpolate_T_w2ref(d0, d1, alpha)
            x_ict_np, x_pcd_np, ict_mask_np = self._build_ict_interpolated(d0, d1, T_w2ref_base, alpha)
        else:
            T_w2ref_base = self._get_T_w2ref(d0)
            x_ict_np, x_pcd_np, ict_mask_np = self._build_ict(d_in, T_w2ref_base)

        anchor_uv = np.array([0.5, 0.5], dtype=np.float32)
        anchor_key = d0["metadata"].get("anchor_key", "obj1")
        if anchor_key in d0.get("entities", {}).get("objects", {}):
            T_anc_w = np.array(d0["entities"]["objects"][anchor_key]["T_obj_to_world"], dtype=np.float32)
            c2w = np.array(d0["metadata"]["c2w"])
            w2c = np.linalg.inv(c2w)
            K_cam = np.array(d0["metadata"]["k"]).reshape(3, 3)
            orig_w, orig_h = K_cam[0, 2] * 2.0, K_cam[1, 2] * 2.0
            u_norm, v_norm = self._project_to_2d_trace(T_anc_w[:3, 3], w2c, K_cam, orig_w, orig_h)
            anchor_uv = np.array([u_norm, v_norm], dtype=np.float32)

        # 5. Build Action Trajectories
        y_dict = self._build_targets(json_path0, T_w2ref_base, idx, stride, d0)

        out = {
            "x_rgb": x_rgb,
            "x_ict": torch.from_numpy(x_ict_np).float(),
            "x_pcd": torch.from_numpy(x_pcd_np).float() if self.use_pcd_features else torch.zeros(1),
            "ict_mask": torch.from_numpy(ict_mask_np).bool(),

            "meta_t": torch.tensor(int(d0.get("metadata", {}).get("idx", 0)), dtype=torch.int64),
            "temporal_stride": torch.tensor(stride, dtype=torch.int64),
            "json_path": json_path0,

            "anchor_uv": torch.from_numpy(anchor_uv).float(),

            "task_id": torch.tensor(self.task_id, dtype=torch.int64),
            "phase_id": torch.tensor(self.sample_phase.get(json_path0, 0), dtype=torch.int64),
            "y_gnow": torch.tensor([y_gnow if y_gnow is not None else 0.0], dtype=torch.float32),
        }

        # 5b. IDL G47: strided ICT history, expressed in the CURRENT reference frame.
        # Missing past frames (session start / no hand) repeat the next more recent entry,
        # which is also what the robot sees at the start of an episode.
        if self.use_ict_history:
            hist, hmask = [], []
            prev_ict, prev_mask = x_ict_np, ict_mask_np
            for k in range(1, self.hist_len + 1):
                pth = self._get_future_json_path(json_path0, -k * self.hist_stride)
                dk = self._read(pth) if os.path.exists(pth) else None
                if dk is not None and self._frame_has_required_fields(dk):
                    prev_ict, _, prev_mask = self._build_ict(dk, T_w2ref_base)
                hist.append(prev_ict); hmask.append(prev_mask)
            if self.enable_augmentation and np.random.rand() < self.hist_dropout:
                hist = [x_ict_np] * self.hist_len; hmask = [ict_mask_np] * self.hist_len
            out["x_ict_hist"] = torch.from_numpy(np.stack(hist)).float()          # (H, T, D)
            out["ict_mask_hist"] = torch.from_numpy(np.stack(hmask)).bool()        # (H, T)

        # 6. Temporal Contrastive Target Extraction (t + K)
        if self.use_aux_temporal_contrastive:
            future_idx_offset = self.pred_horizon * stride
            future_path = self._get_future_json_path(json_path0, future_idx_offset)
            d_fut = self._read(future_path)

            if not d_fut:
                d_fut = d0

            x_ict_fut_np, _, ict_mask_fut_np = self._build_ict(d_fut, T_w2ref_base)
            out["x_ict_future"] = torch.from_numpy(x_ict_fut_np).float()
            out["ict_mask_future"] = torch.from_numpy(ict_mask_fut_np).bool()

        out.update(y_dict)
        self._g47_dz = 0.0
        return out


# =========================================================
# --------- Main for Testing ----------
# =========================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mps_path", type=str, required=True)
    parser.add_argument("--dual_hand", action="store_true")
    args = parser.parse_args()

    ds = FlowMatchingDataloader(
        sessions=[MPSSessions(mps_path=args.mps_path)],
        single_hand=(not args.dual_hand)
    )

    if len(ds) > 0:
        sample = ds[0]
        print(f"\n[FlowMatchingDataloader Check]")
        print(f"Total samples: {len(ds)}")
        print(f"x_rgb shape: {sample['x_rgb'].shape}")
        print(f"x_ict shape: {sample['x_ict'].shape}  Valid Tokens: {sample['ict_mask'].sum().item()}")
        print(f"x_pcd shape: {sample['x_pcd'].shape}")
        
        if "x_ict_future" in sample:
            print(f"x_ict_future shape: {sample['x_ict_future'].shape}")
            
        print(f"y_action shape: {sample['y_action'].shape} (10D per hand * num_hands)")
        print(f"y_obj_action shape: {sample['y_obj_action'].shape}")
        print(f"y_2d_trace shape: {sample['y_2d_trace'].shape}")
        print(f"Temporal Stride Sampled: {sample['temporal_stride'].item()}")
        
        print("\n--- First Valid Token (Features) ---")
        idx = torch.where(sample['ict_mask'])[0][0]
        tok = sample['x_ict'][idx]
        print(f"Type={tok[0]:.0f} | Pose_in_Ref={tok[1:4].numpy().round(3)} | Flag={tok[-1]:.1f}")

# python -m training.FlowMatchingDataloader --mps_path  "./data/serve_bread/serve_bread_0/mps_serve_bread_0_029_vrs/"