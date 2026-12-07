# -*- coding: utf-8 -*-
"""
EpisodeRunner — HumanEgo's real bimanual inference loop, closed in simulation.

This is `AriaMimic inference/Inference.py: run_bimanual` (independent bimanual:
one single-hand model drives both arms; the left arm sees a horizontally
flipped world) with the hardware replaced by `ServeBreadSim`, and wall-clock
threads replaced by a deterministic sim-time schedule:

    every policy_period  : observe -> clean image + ICT -> released ICTPolicy
                           -> decode -> SimController.update_target
    every 1/control_freq : SimController.tick()   (production async controller)
    every physics step   : SimArm.update()        (driver interpolation + IK)

The policy is the *released* `inference/policy.py: ICTPolicy` loading the
released checkpoint — the simulator never touches the network.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from .controller import SimController
from .driver import T_to_p
from .env import REPO_ROOT, ServeBreadSim
from .perception import SideObjects, SimPerception, mirror_pose, split_mask_by_x

for _p in (os.path.join(REPO_ROOT, "inference"), REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from interfaces import ObjectState  # noqa: E402  (released inference template)
from policy import ICTPolicy  # noqa: E402

T_ALIGN_ARIA = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def _fresh_hand_state():
    return {"is_grasping": False, "latched_obj": None, "T_lock_h2obj": None,
            "has_released": False, "has_ever_grasped": False, "phase_t0": None}


@dataclass
class SideCtx:
    side: str
    is_flip: bool
    objs: SideObjects
    hand: dict = field(default_factory=_fresh_hand_state)
    is_active: bool = False
    is_done: bool = False
    wrap_phase: Optional[str] = None      # None | "open" | "home" | "finished"
    wrap_t0: float = 0.0
    grasp_start_time: Optional[float] = None
    forced_lift_counter: int = 0
    forced_lift_anchor_p_base: Optional[np.ndarray] = None
    pred_done_prob: float = 0.0
    done_reason: str = ""


@dataclass
class EpisodeResult:
    success: bool
    per_side: Dict[str, dict]
    duration: float
    n_policy_steps: int
    wall_time: float
    log_dir: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)


def load_policy(cfg: dict, device: str = "cuda") -> ICTPolicy:
    pc = cfg["policy"]
    ckpt = pc["ckpt"]
    if not os.path.isabs(ckpt):
        ckpt = os.path.normpath(os.path.join(REPO_ROOT, ckpt))
    torch.manual_seed(int(pc.get("seed", 0)))
    return ICTPolicy({"ckpt": ckpt, "num_inference_steps": int(pc.get("num_inference_steps", 20))}, device=device)


class EpisodeRunner:
    def __init__(self, cfg: dict, policy: Optional[ICTPolicy] = None, device: str = "cuda",
                 env: Optional[ServeBreadSim] = None):
        self.cfg = cfg
        self.device = device
        self.env = env or ServeBreadSim(cfg)
        self.policy = policy or load_policy(cfg, device)
        if self.policy.frame_mode != "camera_frame" or self.policy.action_mode != "absolute":
            raise NotImplementedError("sim runner currently supports camera_frame + absolute checkpoints")
        cc = cfg["control"]
        self.cc = cc
        self.T_align = T_ALIGN_ARIA
        self.anchor_key = "obj1"
        self.forced_lift_height = float(cc.get("forced_lift_height", 0.05))
        self.forced_lift_frames = int(cc.get("forced_lift_frames", 15))
        self.forced_lift_ramp = max(1, int(cc.get("forced_lift_ramp_frames", 5)))
        self.latch_dist = float(cfg.get("perception", {}).get("latch_dist_thresh", 0.20))
        # IDL G47 robot-side residual grasp policy (g47_residual.py) and the RL episode cut (g47_rl_stop)
        self._g47_res = None
        if cc.get("g47_residual"):
            from .g47_residual import ResidualRunner
            self._g47_res = ResidualRunner(cc["g47_residual"])
        self._g47_rl_stop = cc.get("g47_rl_stop") or None
        # How the gripper reading becomes the ICT grasp flag. The real loop uses
        # measured gq < 0.5: the real fingers pinch the bread's end flat, so it fires on a
        # held bread. The sim crumb does not squash that far, so "measured_or_stalled" also
        # counts a gripper that finished closing and stalled on an object; "measured" alone
        # never latches the bread (success 52 -> 6 %; README, "Grasp state").
        self.grasp_source = cc.get("grasp_state_source", "measured_or_stalled")
        # parity trace (scripts/parity_test.py): when a dict, run() records the physics state at t = 0
        # and at every control tick, the perception, every policy call and every controller command
        self.trace: Optional[dict] = None
        self.diag: Optional[list] = None      # IDL G47: per-step attention/ICT log when G47_DIAG_DIR is set

    # ------------------------------------------------------------------
    def _seed_policy_noise(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.policy.noise = torch.randn(self.policy.noise.shape, generator=g).to(self.policy.noise.device)

    def _phys_state(self) -> dict:
        d = self.env.d
        return {k: getattr(d, k).astype(float).tolist() for k in ("qpos", "qvel", "act", "qacc_warmstart")}

    def _trace_tick(self, controller, ctxs, t: float):
        """After a controller tick: what every arm was commanded, and where the breads are."""
        env, out = self.env, {"t": round(t, 6), "sides": {}}
        for s, arm in env.arms.items():
            gs = controller.gs[s]
            lc = controller.last_cmd[s]
            out["sides"][s] = {
                "cmd": None if lc is None else np.asarray(lc, float).tolist(),
                "ee": arm.get_p_in_cam().tolist(), "g_to": float(arm._g_to), "g_cmd": float(arm.g_cmd),
                "skill": gs["state"], "tries": int(gs["tries"]), "wrap": ctxs[s].wrap_phase if s in ctxs else None,
                "grasping": bool(ctxs[s].hand["is_grasping"]) if s in ctxs else False,
                "n_events": len(controller.events[s]), "bread": env.object_pos(f"bread_{s}").tolist(),
                "goal": arm.cinterp.p_goal.tolist(), "mode": arm.mode}
        return out

    def _grasp_val(self, arm) -> float:
        if self.grasp_source == "commanded":
            return 1.0 if arm.gripper_cmd_closed() else 0.0
        closed = arm.get_gripper_q() < 0.5
        if self.grasp_source == "measured_or_stalled":
            closed = closed or arm.gripper_settled_closed()
        return 1.0 if closed else 0.0

    def _g47_pose_noise(self, side_objs: dict) -> None:
        """IDL G47 robustness test, perception.g47_pose_noise {enabled, trans_m, rot_deg}: an error in the
        robot's t = 0 estimate of each object. Per episode and per arm, every perceived object is shifted by
        trans_m in a random horizontal direction and turned by +-rot_deg about the vertical through its
        origin (world frame). Pose, 3D keypoints and the dynamic pose move together, so the tokens, the
        drawn contour dots and the perceived geometry stay consistent; heights are unchanged. Drawn from
        its own stream, so every policy sees the same errors on the same scene."""
        pn = (self.cfg.get("perception", {}) or {}).get("g47_pose_noise") or {}
        self._g47_noise_info = None
        if not pn.get("enabled"):
            return
        from scipy.spatial.transform import Rotation
        from . import robustness as rb
        rng = rb.child_rng(self.env.rng, 47)
        trans, rot = float(pn.get("trans_m", 0.01)), float(pn.get("rot_deg", 5.0))
        Tcw = self.env.T_cam_in_world
        Twc = np.linalg.inv(Tcw)
        info = {}
        for s in sorted(side_objs):
            so = side_objs[s]
            for k in sorted(so.objs_meta):
                if pn.get("objects") and k not in pn["objects"]:   # IDL G47 E12 objects filter
                    continue
                th, sg = float(rng.uniform(0.0, 2 * np.pi)), float(rng.choice([-1.0, 1.0]))
                m = so.objs_meta[k]
                T = np.asarray(m["T_obj_in_cam_static"], float)
                Tc = mirror_pose(T) if s == "left" else T          # left-arm perception lives in the mirrored image
                Tw = Tcw @ Tc
                Tw2 = Tw.copy()
                Tw2[:3, :3] = Rotation.from_euler("z", sg * rot, degrees=True).as_matrix() @ Tw[:3, :3]
                Tw2[:3, 3] = Tw[:3, 3] + trans * np.array([np.cos(th), np.sin(th), 0.0])
                Tc2 = Twc @ Tw2
                T2 = mirror_pose(Tc2) if s == "left" else Tc2
                D = T2 @ np.linalg.inv(T)                            # the same rigid error in this side's frame
                m["T_obj_in_cam_static"] = T2
                k3 = np.asarray(m.get("kpts_3d", []), float).reshape(-1, 3)
                if len(k3):
                    m["kpts_3d"] = (D[:3, :3] @ k3.T).T + D[:3, 3]
                if k in so.dynamic_obj_poses:
                    so.dynamic_obj_poses[k] = D @ np.asarray(so.dynamic_obj_poses[k], float)
                if k == self.anchor_key and so.T_anchor_in_cam_static is not None:
                    so.T_anchor_in_cam_static = T2.copy()
                info[f"{s}/{k}"] = {"dir_deg": round(np.degrees(th), 1), "yaw_deg": sg * rot}
        self._g47_noise_info = info

    def _perceived_geometry(self, side: str, so) -> dict:
        """What the robot knows about the scene from its own perception at t = 0 (world frame):
        bread centre / long axis / extent from its keypoints, and a place height over the plate."""
        env, out = self.env, {}
        Tcw = env.T_cam_in_world
        pts = {}
        for key, m in so.objs_meta.items():
            T, kl = np.asarray(m["T_obj_in_cam_static"]), np.asarray(m["kpts_local"]).reshape(-1, 3)
            if side == "left":                       # perception of the left arm lives in the mirrored image
                T, kl = mirror_pose(T), kl * np.array([-1.0, 1.0, 1.0])
            pc = (T[:3, :3] @ kl.T).T + T[:3, 3]
            pts[key] = (Tcw[:3, :3] @ pc.T).T + Tcw[:3, 3]
        b = pts.get(self.anchor_key)
        if b is not None and len(b) >= 3:
            c = b.mean(0)
            # centre height: the contour keypoints lie on the visible upper surface, so their mean sits
            # above the centre (+0.25 cm croissant, +0.5 cm danish); the bread rests on the table
            # (world z = 0), so half its top height is the centre (within 1 mm on both breads)
            if self.cfg.get("perception", {}).get("bread_centre_height", "half_top") == "half_top":
                c[2] = 0.5 * float(np.sort(b[:, 2])[-3:].mean())
            xy = b[:, :2] - c[:2]
            ev, evec = np.linalg.eigh(xy.T @ xy)
            a2 = evec[:, np.argmax(ev)]
            a = np.array([a2[0], a2[1], 0.0])
            w = np.array([-a[1], a[0], 0.0])
            out["bread"] = {"c": c.tolist(), "a": a.tolist(), "half_len": float(np.abs(xy @ a2).max()),
                            "half_wid": float(np.abs(xy @ w[:2]).max())}
            plate = pts.get("obj2")
            # place height: bread centre height on the table + the plate's floor (rim keypoints - 1.35 cm)
            floor = float(plate[:, 2].mean()) - 0.0135 if plate is not None else 0.0085
            out["place_z"] = float(c[2]) + max(floor, 0.0)
            if plate is not None and len(plate) >= 3:          # the plate's centre and rim radius (horizontal)
                pc = plate[:, :2].mean(0)
                out["plate"] = {"c": pc.tolist(), "r": float(np.linalg.norm(plate[:, :2] - pc, axis=1).mean())}
        return out

    def _side_mask(self, side: str, masks: Optional[dict] = None) -> np.ndarray:
        """This arm's bread in the detector's mask (robot occluding, as DINO-SAM sees it)."""
        per = self.perception
        full = (masks or per.detect_masks())["obj1"]
        if len(self.env.sides) > 1:
            full = split_mask_by_x(full, int(per.W * per.split_x_ratio))[side]
        return full > 0

    def _reperceive(self, side: str, ctx, controller, geoms: dict) -> bool:
        """Before a re-grasp: run the released perception again for this arm once its bread is visible and still
        (the failed grasp may have pushed it, or it dropped elsewhere) and update the grasp skill's bread geometry
        and, with grasp_assist.reperceive = "policy", the policy's object state (the bread's pose and keypoints;
        the plate keeps its t = 0 keypoints, its frame re-oriented to the new bread centre as at t = 0)."""
        so = self._reperceive_observe(side)
        if self.trace is not None:
            self.trace.setdefault("reperceive", []).append({"t": round(controller.t, 6), "side": side, "so": None if so is None else {
                "meta": {k: {"T_static": np.asarray(v["T_obj_in_cam_static"], float).tolist(),
                             "kpts_local": np.asarray(v["kpts_local"], float).tolist()} for k, v in so.objs_meta.items()},
                "dynamic": {k: np.asarray(v, float).tolist() for k, v in so.dynamic_obj_poses.items()},
                "T_anchor_static": np.asarray(so.T_anchor_in_cam_static, float).tolist()}})
        return so is not None and self._reperceive_apply(side, so, ctx, controller, geoms)

    def _reperceive_observe(self, side: str):
        """The camera part: None while the bread is hidden or moving, else the released perception's result."""
        ga = self.cc.get("grasp_assist", {}) or {}
        a0 = self._mask_area0.get(side, 0)
        m, prev = self._side_mask(side), self._rp_mask.get(side)
        self._rp_mask[side] = m
        if a0 <= 0 or np.count_nonzero(m) < float(ga.get("reperceive_visible", 0.6)) * a0:
            return None                                       # still hidden under the hand: try again next tick
        if prev is None or np.count_nonzero(m & prev) < float(ga.get("reperceive_iou", 0.9)) * np.count_nonzero(m | prev):
            return None                                       # still moving (e.g. bouncing after a drop)
        self._rp_mask[side] = None
        return self.perception.estimate_objects(self.env.sides, shared_context=True)[side]

    def _reperceive_apply(self, side: str, so, ctx, controller, geoms: dict) -> bool:
        g = self._perceived_geometry(side, so)
        b = g.get("bread")
        if not b or b["c"][2] > 0.06:                          # nothing usable, or not lying on the table
            return False
        pl = geoms[side].get("plate")
        if pl and np.linalg.norm(np.subtract(b["c"][:2], pl["c"])) < pl["r"]:
            # it slipped out over the plate and lies on it: served, release and go home instead of re-grasping
            controller.reperceive[side] = None
            controller.events[side].append((round(controller.t, 2), "reperceive:on_plate"))
            ctx.is_done, ctx.done_reason = True, "dropped_on_plate"
            return True
        geoms[side]["bread"] = b
        controller.reperceived(side, b)
        if controller.ga_reperceive == "policy" and self.anchor_key in so.objs_meta:
            from preprocess.OrientAnything import estimate_frame_pca1
            m1 = so.objs_meta[self.anchor_key]
            obj, st = ctx.objs, ctx.hand
            obj.objs_meta[self.anchor_key] = m1
            obj.T_anchor_in_cam_static = m1["T_obj_in_cam_static"].copy()
            obj.dynamic_obj_poses[self.anchor_key] = m1["T_obj_in_cam_static"].copy()
            for k, m in obj.objs_meta.items():
                if k == self.anchor_key or len(m.get("kpts_3d", [])) < 3:
                    continue
                k3d = np.asarray(m["kpts_3d"], float)
                T = estimate_frame_pca1(k3d, is_anchor=False, anchor_center_cam=m1["T_obj_in_cam_static"][:3, 3])[0]
                Ti = np.linalg.inv(T)
                obj.objs_meta[k] = dict(m, T_obj_in_cam_static=T, kpts_local=(Ti[:3, :3] @ k3d.T + Ti[:3, 3:4]).T)
                obj.dynamic_obj_poses[k] = T.copy()
            st["latched_obj"], st["T_lock_h2obj"] = None, None    # the hand is empty: nothing rides with it
        return True

    # ---------------- IDL G47: free-space placement guidance (control.g47_place_guide) ----------------
    def _g47_guide(self, ctx):
        """Guidance context for this side's policy call, or None. Only while this hand holds its bread and the
        other arm's bread (its own belief: perceived at t = 0, carried while latched, left where released)
        lies on the receptacle. Receptacle = this side's perceived plate (t = 0 rim keypoints)."""
        gc = self.cc.get("g47_place_guide") or {}
        gc = gc if isinstance(gc, dict) else {}
        st = ctx.hand
        if not st["is_grasping"]:
            return None
        geo = getattr(self, "_geoms", {}).get(ctx.side, {})
        pl = geo.get("plate")
        if pl is None:
            return None
        Tcw = self.env.T_cam_in_world
        obstacles = []
        for s2, c2 in getattr(self, "_ctxs", {}).items():
            placed = c2.is_done or c2.wrap_phase is not None      # finished arms stop updating their hand state
            if s2 == ctx.side or (c2.hand.get("is_grasping") and not placed):
                continue
            T2 = c2.objs.dynamic_obj_poses.get(self.anchor_key)
            if T2 is None:
                continue
            T2 = mirror_pose(np.asarray(T2, float)) if c2.is_flip else np.asarray(T2, float)   # left: mirrored frame
            o = (Tcw @ T2)[:2, 3]
            if np.linalg.norm(o - np.asarray(pl["c"])) < pl["r"] + 0.03:
                obstacles.append(o.tolist())
        if not obstacles:
            return None
        S = np.diag([-1.0, 1.0, 1.0]) if ctx.is_flip else np.eye(3)
        M = np.concatenate([Tcw[:3, :3] @ S, Tcw[:3, 3:4]], 1)
        return {"M": M, "obstacles": obstacles, "rad": float(gc.get("rad", 0.075)),
                "center": list(pl["c"]), "R_in": max(0.02, float(pl["r"]) - float(gc.get("margin", 0.035))),
                "t_start": float(gc.get("t_start", 0.5)), "lam": float(gc.get("lam", 1.0)),
                "k0": int(gc.get("k0", 25))}

    # ---------------- IDL G47: object-relative grasp guidance (control.g47_grasp_guide) ----------------
    def _g47_grasp_guide(self, ctx, so):
        """Guidance context while this hand has not grasped yet: the grasp target is the perceived object
        (belief pose, i.e. perception only, no ground truth) plus a world offset measured on the human demos.
        zref "center": target z = object centre + off[2]; "top": object's highest perceived keypoint + off[2]."""
        gc = self.cc.get("g47_grasp_guide") or {}
        gc = gc if isinstance(gc, dict) else {}
        if ctx.hand["is_grasping"]:
            return None
        key = gc.get("obj", self.anchor_key)
        T = so.dynamic_obj_poses.get(key)
        if T is None:
            return None
        T = mirror_pose(np.asarray(T, float)) if ctx.is_flip else np.asarray(T, float)
        Tcw = self.env.T_cam_in_world
        Tw = Tcw @ T
        tgt = Tw[:3, 3].copy()
        off = np.asarray(gc.get("off", [0.0, 0.0, 0.0]), float)
        if gc.get("zref", "center") == "top":
            kl = np.asarray(so.objs_meta.get(key, {}).get("kpts_local", []), float).reshape(-1, 3)
            if len(kl):
                tgt[2] = float((Tw[:3, :3] @ kl.T).T[:, 2].max() + Tw[2, 3])
        tgt = tgt + off
        S = np.diag([-1.0, 1.0, 1.0]) if ctx.is_flip else np.eye(3)
        M = np.concatenate([Tcw[:3, :3] @ S, Tcw[:3, 3:4]], 1)
        return {"kind": "grasp", "M": M, "target": tgt.tolist(),
                "axes": list(gc.get("axes", [1.0, 1.0, 1.0])), "t_start": float(gc.get("t_start", 0.5)),
                "lam": float(gc.get("lam", 1.0)), "ramp": int(gc.get("ramp", 10)),
                "max_shift": float(gc.get("max_shift", 0.06)), "logit_th": float(gc.get("logit_th", 0.405))}

    # ---------------- IDL G47: live object state (control.g47_live_objects) ----------------
    def _g47_live_update(self, side: str, ctx, controller, geoms: dict):
        """Every policy call: when this arm's bread is visible and still, re-run the released perception and
        replace the policy's object belief (t = 0 perception + kinematic latching) with what the camera sees.
        A bread seen lying still away from a 'latched' hand is not in the hand: the latch is dropped."""
        if self._mask_area0.get(side, 0) <= 0 or ctx.is_done or ctx.wrap_phase is not None:
            return
        m = self._side_mask(side)
        a0, prev, last = self._mask_area0[side], self._lv_mask.get(side), self._lv_used.get(side)
        self._lv_mask[side] = m
        iou = lambda x, y: np.count_nonzero(x & y) / max(1, np.count_nonzero(x | y))
        if np.count_nonzero(m) < 0.6 * a0 or prev is None or iou(m, prev) < 0.9:
            return                                    # hidden under the hand, or moving
        if last is not None and iou(m, last) > 0.9:
            return                                    # nothing changed since the last estimate
        so = self.perception.estimate_objects(self.env.sides, shared_context=True)[side]
        g = self._perceived_geometry(side, so)
        bread = g.get("bread")
        if not bread or bread["c"][2] > 0.06 or self.anchor_key not in so.objs_meta:
            return
        st, arm = ctx.hand, self.env.arms[side]
        if st["latched_obj"] is not None:
            ee_w = (self.env.T_cam_in_world @ (arm.get_T_ee_in_cam() @ self.T_align))[:3, 3]
            if float(np.linalg.norm(ee_w[:2] - np.asarray(bread["c"][:2]))) < 0.06:
                return                                # bread under the closed hand: really held
            st["latched_obj"], st["T_lock_h2obj"] = None, None
            self._lv_events.setdefault(side, []).append((round(controller.t, 2), "unlatch"))
        self._lv_used[side] = m
        from preprocess.OrientAnything import estimate_frame_pca1
        m1 = so.objs_meta[self.anchor_key]
        obj = ctx.objs
        obj.objs_meta[self.anchor_key] = m1
        obj.T_anchor_in_cam_static = m1["T_obj_in_cam_static"].copy()
        obj.dynamic_obj_poses[self.anchor_key] = m1["T_obj_in_cam_static"].copy()
        for k, mm in obj.objs_meta.items():
            if k == self.anchor_key or len(mm.get("kpts_3d", [])) < 3:
                continue
            k3d = np.asarray(mm["kpts_3d"], float)
            T = estimate_frame_pca1(k3d, is_anchor=False, anchor_center_cam=m1["T_obj_in_cam_static"][:3, 3])[0]
            Ti = np.linalg.inv(T)
            obj.objs_meta[k] = dict(mm, T_obj_in_cam_static=T, kpts_local=(Ti[:3, :3] @ k3d.T + Ti[:3, 3:4]).T)
            obj.dynamic_obj_poses[k] = T.copy()
        old = geoms[side].get("bread")
        geoms[side]["bread"] = bread
        controller.geom[side] = bread                 # the grasp skill aims at the bread where it is now
        moved = float(np.linalg.norm(np.subtract(bread["c"][:2], old["c"][:2]))) if old else 0.0
        self._lv_events.setdefault(side, []).append((round(controller.t, 2), "live", round(moved, 4)))

    def _g47_apply_residual(self, ctx, so, arm, t, raw, pT_world, grasp):
        """IDL G47: residual offset / yaw on every pose of the chunk (in place) and the gripper override.
        The residual sees each arm in that arm's policy domain (the left arm mirrored, like the policy and its
        perceived objects), so a residual trained on the right arm applies to the left; its offset and turn are
        mirrored back before they touch the real chunk (raw / pT_world are real camera / world frame)."""
        from scipy.spatial.transform import Rotation as Rot
        env = self.env
        Tcw = env.T_cam_in_world
        S = np.diag([-1.0, 1.0, 1.0]) if ctx.is_flip else np.eye(3)
        Tee_c = arm.get_T_ee_in_cam()
        Tee = Tcw @ (mirror_pose(Tee_c) if ctx.is_flip else Tee_c)
        Tb = so.dynamic_obj_poses.get(self.anchor_key)
        bread_w = None if Tb is None else (Tcw @ np.asarray(Tb, float))[:3, 3]
        k3 = (so.objs_meta.get(self.anchor_key) or {}).get("kpts_3d")
        kpts_w = None if k3 is None or len(k3) < 3 else (Tcw[:3, :3] @ np.asarray(k3, float).T).T + Tcw[:3, 3]
        g = np.asarray(grasp, float).ravel()
        Rcw = Tcw[:3, :3]
        tw = np.asarray(pT_world[min(10, len(pT_world) - 1)], float)
        tgt = Rcw @ (S @ (Rcw.T @ (tw - Tcw[:3, 3]))) + Tcw[:3, 3] if ctx.is_flip else tw   # into this arm's domain
        dp, yaw, gov = self._g47_res.step(ctx.side, t, Tee[:3, 3], Tee[:3, :3], bread_w, kpts_w,
                                          tgt, float(g[:10].mean()),
                                          float(arm.finger_opening()), bool(arm.gripper_cmd_closed()))
        if np.any(dp) or yaw:
            dpc = Rcw.T @ dp
            Ry = Rcw.T @ Rot.from_rotvec([0.0, 0.0, yaw]).as_matrix() @ Rcw
            if ctx.is_flip:                                                 # back to the real camera frame
                dpc, Ry = S @ dpc, S @ Ry @ S
                dp = Rcw @ dpc
            for k in range(len(raw)):
                raw[k] = np.r_[raw[k][:3] + dpc, Rot.from_matrix(Ry @ Rot.from_rotvec(raw[k][3:6]).as_matrix()).as_rotvec(),
                               raw[k][6:]]
                pT_world[k] = np.asarray(pT_world[k]) + dp
        if gov is not None:
            grasp = np.full_like(np.asarray(grasp, float), gov)
        return grasp

    def _g47_rl_done(self) -> bool:
        """IDL G47 RL episode cut: the bread is held lifted (grasp outcome known) or the time cap is reached."""
        c = self._g47_rl_stop
        for s in self._g47_rl_out:
            if (self.env.object_pos(f"bread_{s}")[2] > float(c.get("lift_z", 0.10))
                    and self.env.arms[s].gripper_cmd_closed()):
                self._g47_rl_out[s]["lifted"] = True
        return all(v["lifted"] for v in self._g47_rl_out.values()) or self.env.t >= float(c.get("t_max", 20.0))

    def _apply_forced_lift(self, pt_cam, arm, counter, anchor_p_base):
        if counter <= 0:
            return pt_cam
        elapsed = self.forced_lift_frames - counter + 1
        bias = self.forced_lift_height * min(1.0, elapsed / float(self.forced_lift_ramp))
        pb = arm.p_in_cam_to_p_in_base(pt_cam)
        if self.cc.get("forced_lift_lock_xy", False) and anchor_p_base is not None:
            pb[0], pb[1], pb[2] = anchor_p_base[0], anchor_p_base[1], anchor_p_base[2] + bias
        else:
            pb[2] += bias
        return arm.p_in_base_to_p_in_cam(pb)

    # ------------------------------------------------------------------
    def _run_side(self, ctx: SideCtx, clean_bg: np.ndarray, t: float):
        """Port of Inference._run_side for camera_frame / absolute checkpoints."""
        env, pol, arm = self.env, self.policy, self.env.arms[ctx.side]
        so, st = ctx.objs, ctx.hand
        Tr = arm.get_T_ee_in_cam() @ self.T_align
        Tv = mirror_pose(Tr) if ctx.is_flip else Tr
        gv = self._grasp_val(arm)
        is_grasp = gv > 0.5

        # ---- kinematic latching state machine ----
        if not is_grasp:
            st["has_released"] = True
        if is_grasp and not st["is_grasping"] and st["has_released"]:
            st["is_grasping"] = True
            st["has_ever_grasped"] = True
            st["phase_t0"] = t
            ctx.forced_lift_counter = self.forced_lift_frames
            ctx.forced_lift_anchor_p_base = arm.get_p()[:3].copy()
            best, bd = None, float("inf")
            for ok, To in so.dynamic_obj_poses.items():
                dd = float(np.linalg.norm(Tv[:3, 3] - To[:3, 3]))
                if dd < bd:
                    best, bd = ok, dd
            if best and bd < self.latch_dist:
                st["latched_obj"] = best
                st["T_lock_h2obj"] = np.linalg.inv(Tv) @ so.dynamic_obj_poses[best]
            else:
                st["latched_obj"] = None
        elif not is_grasp and st["is_grasping"]:
            st["is_grasping"] = False
            st["latched_obj"] = None
            st["T_lock_h2obj"] = None
        if st["is_grasping"] and st["latched_obj"]:
            so.dynamic_obj_poses[st["latched_obj"]] = Tv @ st["T_lock_h2obj"]

        # ---- idle-done (release over the plate) ----
        if self.cc.get("use_idle_done", False) and st["is_grasping"]:
            if ctx.grasp_start_time is None:
                ctx.grasp_start_time = t
            if t - ctx.grasp_start_time >= float(self.cc.get("idle_time_limit", 3.0)):
                for ok, To in so.dynamic_obj_poses.items():
                    if ok == self.anchor_key:
                        continue
                    near = float(np.linalg.norm(Tv[:3, 3] - To[:3, 3])) < float(self.cc.get("idle_dist_threshold", 0.05))
                    gR = getattr(ctx, "g47_R_in", None)      # IDL G47: guided placement -> idle anywhere over the receptacle
                    if gR is not None and not near:
                        d = Tv[:3, 3] - To[:3, 3]
                        # horizontal / vertical split in the world frame (Tv is in the side's, possibly mirrored, camera frame)
                        Tw = self.env.T_cam_in_world
                        S = np.diag([-1.0, 1.0, 1.0]) if ctx.is_flip else np.eye(3)
                        dw = Tw[:3, :3] @ (S @ d)
                        near = float(np.linalg.norm(dw[:2])) < gR + 0.01 and abs(float(dw[2])) < float(self.cc.get("idle_dist_threshold", 0.05))
                    if near:
                        ctx.is_done = True
                        ctx.done_reason = "idle_over_plate"
                        break
        elif not st["is_grasping"]:
            ctx.grasp_start_time = None

        # ---- policy input image ----
        vis = self.perception.make_side_image(ctx.side, so, clean_bg, arm, is_grasp)

        # ---- ICT + inference (released ICTPolicy) ----
        hs = pol.single_hand_side
        objs = {k: ObjectState(v.copy()) for k, v in so.dynamic_obj_poses.items()}
        x_ict, mask = pol.build_ict({hs: Tv}, {hs: gv}, objs, self.anchor_key)
        x_rgb = pol.prepare_image(vis)
        active_K = self.perception.K_flip if ctx.is_flip else self.perception.K
        a_uv = pol.compute_anchor_uv(ObjectState(so.dynamic_obj_poses.get(self.anchor_key, so.T_anchor_in_cam_static)),
                                     active_K, env.W, env.H)
        phase_id = None
        if getattr(pol, "uses_phase", False):   # IDL G47: phase from the latching state machine
            from training.PhaseLabels import phase_from_runtime
            phase_id = phase_from_runtime(st["is_grasping"], st["has_ever_grasped"], t,
                                          st.get("phase_t0"), pol.phase_onset_s)
        hkw = {}
        if getattr(pol, "use_ict_history", False):   # IDL G47: strided history from this side's buffer
            buf = self._hist.setdefault(ctx.side, [])
            hx, hm = [], []
            for k in range(1, pol.hist_len + 1):
                tgt = t - k * pol.hist_dt
                past = [e for e in buf if e[0] <= tgt + 1e-6]
                e = past[-1] if past else (buf[0] if buf else (t, x_ict, mask))
                hx.append(e[1]); hm.append(e[2])
            hkw = {"x_ict_hist": torch.stack(hx, 1), "ict_mask_hist": torch.stack(hm, 1)}
            buf.append((t, x_ict, mask))
        pol.cur_side, pol.cur_t = ctx.side, t           # IDL G47: per-side state for select_chunk
        pol.guide = self._g47_guide(ctx) if self.cc.get("g47_place_guide") else None
        if pol.guide is not None:
            ctx.g47_R_in = pol.guide["R_in"]
        elif self.cc.get("g47_grasp_guide"):
            pol.guide = self._g47_grasp_guide(ctx, so)
        traj, done_prob = pol.infer(x_rgb, x_ict, mask, a_uv, phase_id=phase_id, **hkw)
        if self.practice is not None:           # IDL G47 self-practice log (G47_PRACTICE_DIR)
            img = (x_rgb[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.practice.append({"side": ctx.side, "t": round(t, 4), "jpg": jpg.tobytes(),
                                  "ict": x_ict[0].cpu().numpy().astype(np.float32),
                                  "mask": mask[0].cpu().numpy().astype(bool),
                                  "uv": None if a_uv is None else a_uv[0].cpu().numpy().astype(np.float32),
                                  "raw": pol.last_raw.astype(np.float32), "done": float(done_prob),
                                  "hist": None if not hkw else (hkw["x_ict_hist"][0].cpu().numpy(),
                                                                hkw["ict_mask_hist"][0].cpu().numpy())})
        if self.diag is not None:               # IDL G47 diagnostics (G47_DIAG_DIR)
            from training.PhaseLabels import phase_from_runtime
            ph = phase_id if phase_id is not None else phase_from_runtime(
                st["is_grasping"], st["has_ever_grasped"], t, st.get("phase_t0"), getattr(pol, "phase_onset_s", 0.5))
            att = getattr(pol, "last_attn", None)
            self.diag.append({"t": round(t, 4), "side": ctx.side, "phase": int(ph), "gv": float(gv),
                              "latched": st["latched_obj"], "done": float(done_prob),
                              "gp": (lambda g: [round(float(g[0]), 3), round(float(g[:10].mean()), 3), round(float(g.min()), 3),
                                                round(float(g.max()), 3)])(np.asarray(traj[pol.single_hand_side][2]).ravel()),
                              "attn": None if att is None else att.round(4).tolist(),
                              "ict": x_ict[0].detach().cpu().numpy().round(5).tolist(),
                              "mask": mask[0].detach().cpu().numpy().astype(int).tolist()})
        if self.trace is not None:
            p_, o_, g_ = traj[hs]
            self.trace["policy"].append({
                "t": round(t, 6), "side": ctx.side, "gv": gv, "Tv": np.asarray(Tv, float).tolist(),
                "ict": x_ict.detach().cpu().numpy().ravel().astype(float).tolist(),
                "uv": None if a_uv is None else a_uv.detach().cpu().numpy().ravel().astype(float).tolist(),
                "pos": np.asarray(p_, float).tolist(), "o6d": np.asarray(o_, float).tolist(),
                "grasp": np.asarray(g_, float).ravel().tolist(), "done": float(done_prob),
                "latched": st["latched_obj"], "lift": int(ctx.forced_lift_counter),
                "mask": mask.detach().cpu().numpy().ravel().astype(float).tolist()})
            if sum(r["side"] == ctx.side for r in self.trace["policy"]) <= 2:     # the first images, for the browser
                self.trace["policy"][-1]["img"] = (x_rgb[0] * 255).round().byte().cpu().numpy().ravel().tolist()
        ctx.pred_done_prob = done_prob
        if done_prob > float(self.cc.get("done_threshold", 0.8)):
            if not self.cc.get("done_requires_grasp", False) or st["has_ever_grasped"]:
                ctx.is_done = True
                ctx.done_reason = "policy_done"

        # ---- decode (camera_frame, absolute) ----
        he = min(int(self.cc.get("exec_horizon", pol.pred_horizon)), pol.pred_horizon)
        pos, o6d, grasp = traj[hs]
        if self.cc.get("g47_grasp_now") and getattr(pol, "last_gnow", None) is not None:
            # IDL G47: gripper from the closed-now head (decided on the arm's actual state), whole chunk
            grasp = np.full_like(np.asarray(grasp, float), pol.last_gnow)
        raw, pT_world = [], []
        for k in range(he):
            Tv_k = pol.decode_ee_in_cam(pos[k], o6d[k], None, self.T_align)   # hand(ref=cam) @ inv(T_align)
            Treal = mirror_pose(Tv_k) if ctx.is_flip else Tv_k
            pt = T_to_p(Treal)
            pt = self._apply_forced_lift(pt, arm, ctx.forced_lift_counter, ctx.forced_lift_anchor_p_base)
            if not np.any(np.isnan(pt)):
                raw.append(pt)
                pT_world.append((env.T_cam_in_world @ np.append(pt[:3], 1.0))[:3])
        if self._g47_res is not None and len(raw):
            grasp = self._g47_apply_residual(ctx, so, arm, t, raw, pT_world, grasp)
        off = self.cc.get("g47_left_offset_w")      # IDL G47 E6/E7: constant world shift of the left arm's targets (off by default)
        if off and ctx.is_flip and len(raw):
            d_w = np.asarray(off, float)
            d_c = env.T_cam_in_world[:3, :3].T @ d_w
            for k in range(len(raw)):
                raw[k] = np.r_[raw[k][:3] + d_c, raw[k][3:]]
                pT_world[k] = np.asarray(pT_world[k]) + d_w
        if ctx.forced_lift_counter > 0:
            ctx.forced_lift_counter -= 1
        if self.diag and self.diag[-1]["side"] == ctx.side and self.diag[-1]["t"] == round(t, 4):
            # IDL G47: world-frame geometry for the placement-offset decomposition
            Tcw = env.T_cam_in_world
            w = lambda T: np.round((Tcw @ np.asarray(T, float))[:3, 3], 4).tolist()
            self.diag[-1].update({
                "ee_w": w(arm.get_T_ee_in_cam()), "bread_w": np.round(env.body_T_world(f"bread_{ctx.side}")[:3, 3], 4).tolist(),
                "plate_w": np.round(env.body_T_world("plate")[:3, 3], 4).tolist(),
                "belief_w": {k: w(v) for k, v in so.dynamic_obj_poses.items()},
                "pred_w": np.round(np.asarray(pT_world), 4)[[0, len(pT_world) // 2, -1]].tolist() if len(pT_world) else None})
            if self.cc.get("g47_log_orient"):           # IDL G47 E6/E7: orientations for the drop analysis (off by default)
                Re = (Tcw @ np.asarray(arm.get_T_ee_in_cam(), float))[:3, :2]
                Rb = np.asarray(env.body_T_world(f"bread_{ctx.side}"), float)[:3, :2]
                self.diag[-1].update({"ee_R2": np.round(Re, 4).tolist(), "bread_R2": np.round(Rb, 4).tolist()})
        return raw, grasp, vis, np.array(pT_world), float(done_prob)

    # ------------------------------------------------------------------
    def _intro_drop(self, rng, record_hz: float, drop_h=(0.05, 0.09), t_total: float = 1.6) -> list:
        """Objects appear in mid-air one after another and fall onto the table under physics.
        Recorded with negative time stamps, before perception runs at t = 0."""
        env = self.env
        names = ["plate"] + sorted(n for n in env.obj_names if n != "plate")
        rest = {n: np.asarray(env.object_pose7(n)) for n in names}
        release = {n: 0.15 + 0.22 * i for i, n in enumerate(names)}
        air = {}
        for n in names:
            q = rest[n].copy()
            q[2] += rng.uniform(*drop_h) if n != "plate" else 0.035
            if n != "plate":   # a little tilt so the landing looks natural
                from scipy.spatial.transform import Rotation as R
                r0 = R.from_quat([q[4], q[5], q[6], q[3]])
                r1 = R.from_euler("xy", rng.uniform(-12, 12, 2), degrees=True) * r0
                x, y, z, w = r1.as_quat()
                q[3:7] = [w, x, y, z]
            air[n] = q
        frames, t, nxt = [], 0.0, 0.0
        dt = env.dt
        while t < t_total:
            for n in names:
                if t < release[n]:
                    env.place_object(n, air[n])
            if t >= nxt - 1e-9:
                snap = env.snapshot()
                snap["t"] = round(t - t_total, 4)
                snap["grip_cmd"] = {s: float(env.arms[s].g_cmd) for s in env.sides}
                snap["hidden"] = [n for n in names if t < release[n] - 0.12]
                frames.append(snap)
                nxt += 1.0 / record_hz
            env.step()
            t += dt
        env.t = 0.0
        for arm in env.arms.values():
            arm.t = 0.0
            arm._g_t0 = 0.0
        return frames

    def run(self, scene: Optional[dict] = None, seed: int = 0, log_dir: Optional[str] = None,
            record_hz: float = 30.0, save_policy_images: bool = True, verbose: bool = True,
            intro: bool = True) -> EpisodeResult:
        wall0 = time.time()
        env, cc = self.env, self.cc
        env.rng = np.random.default_rng(seed)
        self._seed_policy_noise(int(self.cfg["policy"].get("seed", 0)) + seed)
        pc_ = self.cfg["policy"]                          # IDL G47 inference-time chunk selection
        self.policy.n_samples = int(pc_.get("g47_n_samples", 1))
        self.policy.sel_mode = str(pc_.get("g47_sel_mode", "coherent"))
        self.policy.sel_gen = torch.Generator().manual_seed(int(seed) + 4242)
        self.policy._prev_chunk = {}
        env.reset(scene, settle=0.0 if intro else 0.4)
        intro_frames = self._intro_drop(np.random.default_rng(seed + 99), record_hz) if intro else []
        sides = env.sides
        self.perception = SimPerception(env, split_x_ratio=float(cc.get("split_x_ratio", 0.5)),
                                        n_init_frames=int(self.cfg.get("perception", {}).get("n_init_frames", 10)),
                                        depth_noise=bool(self.cfg.get("perception", {}).get("depth_noise", True)))
        self.diag = [] if os.environ.get("G47_DIAG_DIR") else None
        self._hist = {}                          # IDL G47: per-side ICT history buffer
        self.practice = [] if os.environ.get("G47_PRACTICE_DIR") else None
        if self.practice is not None:            # stochastic policy for exploration, reproducible per episode
            self._prep = int(os.environ.get("G47_PRACTICE_REP", 0))   # repeat index: same scene, new noise
            self.policy.stoch_gen = torch.Generator().manual_seed(int(seed) + 12345 + 7919 * self._prep)
        tr = self.trace
        self._prev_state = None
        if tr is not None:
            tr.update(init_state=self._phys_state(), policy=[], ticks=[], pre=[],
                      noise=self.policy.noise.detach().cpu().numpy().reshape(-1).astype(float).tolist())
        side_objs = self.perception.estimate_objects(sides, shared_context=True)
        self._g47_pose_noise(side_objs)
        if tr is not None:
            tr["perception"] = {s: {"meta": {k: {"T_static": np.asarray(v["T_obj_in_cam_static"], float).tolist(),
                                                 "kpts_local": np.asarray(v["kpts_local"], float).tolist()}
                                             for k, v in so.objs_meta.items()},
                                    "dynamic": {k: np.asarray(v, float).tolist() for k, v in so.dynamic_obj_poses.items()},
                                    "T_anchor_static": np.asarray(so.T_anchor_in_cam_static, float).tolist()}
                                for s, so in side_objs.items()}
        ctxs = {s: SideCtx(side=s, is_flip=(s == "left"), objs=side_objs[s]) for s in sides}
        self._ctxs = ctxs                                  # IDL G47: the other arm's state for guidance
        ctxs["right"].is_active = True
        controller = SimController(env.arms, cc)
        geoms = {s: self._perceived_geometry(s, side_objs[s]) for s in sides}
        self._geoms = geoms
        for s in sides:
            if geoms[s].get("bread"):
                controller.set_geometry(s, geoms[s]["bread"], env.T_cam_in_world)
        self._controller = controller
        self._mask_area0, self._rp_mask = {}, {}
        self._g47_live = bool(cc.get("g47_live_objects", False))
        self._lv_mask, self._lv_used, self._lv_events = {}, {}, {}
        if controller.ga_reperceive != "off" or self._g47_live:
            m0 = self.perception.debug.get(sides[0], {}).get("masks")
            self._mask_area0 = {s: int(np.count_nonzero(self._side_mask(s, m0))) for s in sides}
        if tr is not None:
            tr["geoms"] = geoms
        start_delay = float(cc.get("bimanual_start_delay", 6.0))
        if self._g47_res is not None:
            self._g47_res.reset(seed)
        rl_sides = (self._g47_rl_stop or {}).get("sides") or sides     # g47_rl_stop.sides: arms whose grasp ends the episode
        self._g47_rl_out = {s: {"lifted": False, "bread0": env.object_pos(f"bread_{s}")[:2].copy()} for s in sides if s in rl_sides}

        P = float(cc.get("policy_period", 0.3))
        Tc = 1.0 / float(cc.get("control_freq", 10.0))
        T_max = float(cc.get("max_episode_time", 40.0))
        rec_dt = 1.0 / record_hz
        next_pol, next_ctl, next_rec = 0.0, 0.0, 0.0
        pending = None          # (deliver_time, payload) — inference latency
        frames, policy_log = list(intro_frames), []
        self._bread_max_z = {}
        # IDL G47 placement-completed metric: bread lifted, then resting on the plate with the gripper open for
        # PLACE_HOLD_S; it must not be lifted again (> 3 cm above where it was put down) and still be on the plate
        # at the end. Separates pick-and-place from whether the done head ends the episode.
        self._place = {s: {"run": 0.0, "t": None, "z": None, "relift": False} for s in sides}
        next_place = 0.0
        img_dir = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            if save_policy_images:
                img_dir = os.path.join(log_dir, "policy_view")
                os.makedirs(img_dir, exist_ok=True)
        n_pol = 0

        while env.t < T_max:
            t = env.t
            if tr is not None and t >= next_ctl - 1e-9:
                # state before the last physics step + the controls it ran with: replaying that one step
                # reproduces the state this tick (and a re-plan) sees, including the kinematics (site / body
                # poses), which mj_step leaves at the pre-step positions
                tr["pre"].append(dict(self._prev_state, ctrl=env.d.ctrl.astype(float).tolist())
                                 if getattr(self, "_prev_state", None) else None)
            # ---- deliver the previous inference, then observe again ----
            if t >= next_pol - 1e-9:
                if pending is not None:
                    controller.update_target(*pending)
                    pending = None
                if not ctxs["right"].is_active:
                    ctxs["right"].is_active = True
                if len(sides) > 1 and not ctxs["left"].is_active and t >= start_delay:
                    ctxs["left"].is_active = True
                if self._g47_live:
                    for s in sides:
                        if ctxs[s].is_active:
                            self._g47_live_update(s, ctxs[s], controller, geoms)
                clean = self.perception.clean_background()
                all_rt, all_g = {}, {}
                step_log = {"t": t, "sides": {}}
                for s in ("right", "left"):
                    if s not in ctxs:
                        continue
                    ctx = ctxs[s]
                    if not ctx.is_active or ctx.wrap_phase is not None:
                        continue
                    rt, g, vis, pW, dp = self._run_side(ctx, clean, t)
                    all_rt[s], all_g[s] = rt, g
                    entry = {"traj_world": np.round(pW, 4).tolist(), "grasp": np.round(np.asarray(g).ravel(), 3).tolist(),
                             "done": round(dp, 4), "grasping": ctx.hand["is_grasping"],
                             "latched": ctx.hand["latched_obj"]}
                    if img_dir is not None:
                        fn = f"{n_pol:04d}_{s}.jpg"
                        cv2.imwrite(os.path.join(img_dir, fn), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
                        entry["image"] = fn
                    step_log["sides"][s] = entry
                pending = (all_rt, all_g)
                policy_log.append(step_log)
                n_pol += 1
                next_pol += P
                # ---- per-side wrap-up trigger ----
                for s, ctx in ctxs.items():
                    if ctx.is_active and ctx.is_done and ctx.wrap_phase is None:
                        ctx.wrap_t0 = t
                        controller.muted[s] = True
                        controller.clear(s)
                        arm = env.arms[s]
                        arm.move_p(arm.get_p(), duration=0.05)      # halt
                        rel = cc.get("release", {}) or {}
                        if rel.get("place_down") and arm.gripper_cmd_closed() and geoms[s].get("place_z") is not None:
                            # lower the bread onto the plate before opening (instead of dropping it)
                            T = arm.T_base_in_world @ arm.get_T_ee_in_base()
                            z_goal = geoms[s]["place_z"] + float(rel.get("margin", 0.012))
                            if T[2, 3] > z_goal + 0.005:
                                T[2, 3] = z_goal
                                Tb = np.linalg.inv(arm.T_base_in_world) @ T
                                arm.move_p(T_to_p(Tb), duration=float(rel.get("place_time", 0.9)),
                                           safe_z_min=controller.safe_z_min)
                                ctx.wrap_phase = "place"
                        if ctx.wrap_phase is None and float(rel.get("settle", 0.0)) > 0:
                            ctx.wrap_phase = "settle"            # hold still a moment before opening
                        if ctx.wrap_phase is None:
                            ctx.wrap_phase = "open"
                            arm.open_gripper(goal_time=float(rel.get("open_time", 1.0)))
                        if verbose:
                            print(f"[sim] {s} done ({ctx.done_reason}) at t={t:.1f}s -> open + home")
            # ---- wrap-up sequencing (open -> home) ----
            for s, ctx in ctxs.items():
                rel = cc.get("release", {}) or {}
                # Real wrap-up (AriaMimic inference/Inference.py, RobotArmTrossen.open_gripper(goal_time=1.0)):
                # two arms (_wrap_up_side) halt, open blocking, then go_home(3.0); one arm (run) opens
                # non-blocking, sleeps 0.5 s and starts go_home while the gripper is still opening.
                open_t = float(rel.get("open_time", 1.0))
                home_after = rel.get("home_after")
                home_after = float(home_after) if home_after is not None else (open_t if len(ctxs) > 1 else 0.5)
                if (ctx.wrap_phase == "place" and t - ctx.wrap_t0 >= float(rel.get("place_time", 0.9)) + 0.15
                        + float(rel.get("settle", 0.0))) or (ctx.wrap_phase == "settle" and t - ctx.wrap_t0 >= float(rel.get("settle", 0.0))):
                    ctx.wrap_phase = "open"
                    ctx.wrap_t0 = t
                    env.arms[s].open_gripper(goal_time=open_t)
                elif ctx.wrap_phase == "open" and t - ctx.wrap_t0 >= home_after:
                    ctx.wrap_t0 = t
                    d_back = float(rel.get("retreat", 0.0))
                    d_up = float(rel.get("lift", 0.0))
                    if d_up > 0 and d_back <= 0:
                        # lift the open hand straight up first: a bread pinned under a finger is
                        # freed instead of being dragged along by the move home
                        arm = env.arms[s]
                        T = arm.T_base_in_world @ arm.get_T_ee_in_base()
                        T[2, 3] += d_up
                        Tb = np.linalg.inv(arm.T_base_in_world) @ T
                        arm.move_p(T_to_p(Tb), duration=0.8, safe_z_min=controller.safe_z_min)
                        ctx.wrap_phase = "retreat"
                    elif d_back > 0:
                        # back the open fingers out along the approach before going home, so a bread
                        # resting on the plate is not dragged along
                        arm = env.arms[s]
                        T = arm.T_base_in_world @ arm.get_T_ee_in_base()
                        T[:3, 3] -= d_back * T[:3, 2]
                        T[2, 3] += float(rel.get("retreat_up", 0.02))
                        Tb = np.linalg.inv(arm.T_base_in_world) @ T
                        arm.move_p(T_to_p(Tb), duration=0.8, safe_z_min=controller.safe_z_min)
                        ctx.wrap_phase = "retreat"
                    else:
                        ctx.wrap_phase = "home"
                        env.arms[s].go_home(duration=3.0)
                elif ctx.wrap_phase == "retreat" and t - ctx.wrap_t0 >= 0.9:
                    ctx.wrap_phase = "home"
                    ctx.wrap_t0 = t
                    env.arms[s].go_home(duration=3.0)
                elif ctx.wrap_phase == "home" and t - ctx.wrap_t0 >= 3.1:
                    ctx.wrap_phase = "finished"
            # ---- controller ----
            if t >= next_ctl - 1e-9:
                controller.tick()
                next_ctl += Tc
                for s in sides:
                    if controller.reperceive[s] is not None:
                        self._reperceive(s, ctxs[s], controller, geoms)
                if tr is not None:
                    tr["ticks"].append(self._trace_tick(controller, ctxs, t))
            if tr is not None:
                self._prev_state = self._phys_state()
            # ---- record ----
            if t >= next_rec - 1e-9:
                snap = env.snapshot()
                snap["grip_cmd"] = {s: float(env.arms[s].g_cmd) for s in sides}
                frames.append(snap)
                next_rec += rec_dt
            env.step()
            for s in sides:
                bz = env.object_pos(f"bread_{s}")[2]
                if bz > self._bread_max_z.get(s, 0.0):
                    self._bread_max_z[s] = float(bz)
                pl = self._place[s]
                if pl["t"] is not None and bz > pl["z"] + 0.03:
                    pl["relift"] = True
            if env.t >= next_place - 1e-9:
                next_place += self.PLACE_DT
                for s in sides:
                    pl = self._place[s]
                    if pl["t"] is not None:
                        continue
                    ok = (self._bread_max_z.get(s, 0.0) > 0.07 and not env.arms[s].gripper_cmd_closed()
                          and self._bread_on_plate(s)[0])
                    pl["run"] = pl["run"] + self.PLACE_DT if ok else 0.0
                    if pl["run"] >= self.PLACE_HOLD_S - 1e-9:
                        pl["t"], pl["z"] = float(env.t), float(env.object_pos(f"bread_{s}")[2])
            if self._g47_rl_stop and self._g47_rl_done():
                break
            if all(c.wrap_phase == "finished" for c in ctxs.values()):
                # keep recording a short tail so the viewer can ease out
                tail_end = env.t + 0.6
                while env.t < tail_end:
                    if env.t >= next_rec - 1e-9:
                        snap = env.snapshot()
                        snap["grip_cmd"] = {s: float(env.arms[s].g_cmd) for s in sides}
                        frames.append(snap)
                        next_rec += rec_dt
                    env.step()
                break

        per_side = self.evaluate(ctxs)
        for s_ in per_side:
            if controller.events.get(s_):
                per_side[s_]["events"] = controller.events[s_][:24]
                if getattr(self, "_lv_events", None):
                    per_side[s_]["live_events"] = self._lv_events.get(s_, [])[:24]
        success = all(v["success"] for v in per_side.values())
        res = EpisodeResult(success=success, per_side=per_side, duration=env.t, n_policy_steps=n_pol,
                            wall_time=time.time() - wall0, log_dir=log_dir,
                            metrics={"ik_fail": float(sum(controller.n_ik_fail.values()))})
        if self._g47_res is not None or self._g47_rl_stop:
            res.metrics["g47_rl"] = {
                "steps": [] if self._g47_res is None else self._g47_res.log,
                "out": {s: {"lifted": bool(v["lifted"]),
                            "shift": float(np.linalg.norm(env.object_pos(f"bread_{s}")[:2] - v["bread0"])),
                            "max_z": float(self._bread_max_z.get(s, 0.0))} for s, v in self._g47_rl_out.items()},
                "t_end": float(env.t)}
        if log_dir:
            self._save(log_dir, frames, policy_log, res, scene, side_objs)
        if self.practice is not None:
            import pickle, gzip
            pd_ = os.environ["G47_PRACTICE_DIR"]
            os.makedirs(pd_, exist_ok=True)
            with gzip.open(os.path.join(pd_, f"ep_{seed}.pkl.gz" if not self._prep else f"ep_{seed}_r{self._prep}.pkl.gz"), "wb") as f:
                pickle.dump({"seed": seed, "rep": self._prep, "scene": scene, "per_side": per_side, "steps": self.practice}, f)
        if self.diag is not None:
            dd = os.environ["G47_DIAG_DIR"]
            os.makedirs(dd, exist_ok=True)
            with open(os.path.join(dd, f"ep_{seed}.json"), "w") as f:
                json.dump({"seed": seed, "success": success, "per_side": per_side, "steps": self.diag}, f)
        if verbose:
            print(f"[sim] episode: success={success} {json.dumps(per_side)} t={env.t:.1f}s "
                  f"policy_steps={n_pol} wall={res.wall_time:.1f}s")
        return res

    PLACE_DT = 0.1          # s, how often the placement check runs
    PLACE_HOLD_S = 0.5      # s, bread resting on the plate with the gripper open

    def _bread_on_plate(self, s):
        """(on_plate, dxy, lowest_z, T_bread): bread centre over the plate and no part touching the table
        (the plate's floor sits 8.5 mm above the table top)."""
        env = self.env
        Tp = env.body_T_world("plate")
        pmeta = env.meta["objects"]["plate"]
        Tb = env.body_T_world(f"bread_{s}")
        dxy = float(np.linalg.norm(Tb[:2, 3] - Tp[:2, 3]))
        low = env.object_lowest_z(f"bread_{s}")
        if pmeta.get("shape") == "board":           # held-out board (props.PLATE_TYPES): over its rectangle
            from .props import plate_contains
            over = plate_contains(pmeta, Tp, Tb[:3, 3])
        else:
            over = dxy < pmeta["R"]
        return bool(over and low > 0.003 and Tb[2, 3] < 0.12), dxy, low, Tb

    # ------------------------------------------------------------------
    def evaluate(self, ctxs: Dict[str, SideCtx]) -> Dict[str, dict]:
        """Success = the bread was released and rests on the plate: its centre is over the plate and
        no part of it touches the table (the plate's floor sits 8.5 mm above the table top)."""
        env = self.env
        R_plate = env.meta["objects"]["plate"]["R"]
        pmeta = env.meta["objects"]["plate"]
        out = {}
        for s, ctx in ctxs.items():
            on_plate, dxy, low, Tb = self._bread_on_plate(s)
            released = not env.arms[s].gripper_cmd_closed()
            pl = getattr(self, "_place", {}).get(s, {})
            placed = bool(pl.get("t") is not None and not pl.get("relift") and on_plate)
            out[s] = {"success": bool(on_plate and released), "placed": placed,
                      "placed_t": None if pl.get("t") is None else round(pl["t"], 2),
                      "dist_to_plate_center": round(dxy, 4),
                      "lowest_z": round(low, 4),
                      "success_strict": bool(dxy < R_plate - 0.02 and 0.004 < Tb[2, 3] < 0.12 and released),
                      "bread_z": round(float(Tb[2, 3]), 4), "grasped": bool(ctx.hand["has_ever_grasped"]),
                      "bread_max_z": round(getattr(self, "_bread_max_z", {}).get(s, 0.0), 4),
                      "done_reason": ctx.done_reason or "timeout"}
            if "type" in pmeta:                          # held-out plate type: its size for classify_failure
                out[s]["plate_type"] = pmeta["type"]
                out[s]["plate_reach"] = round(float(pmeta["R"]) + 0.0375, 4)
        return out

    def _save(self, log_dir, frames, policy_log, res, scene, side_objs):
        env = self.env
        meta = dict(env.meta)
        meta["scene_init"] = scene or env.default_scene()
        meta["result"] = {"success": res.success, "per_side": res.per_side, "duration": res.duration}
        meta["perception"] = {s: {k: {"T_obj_in_cam_static": np.round(v["T_obj_in_cam_static"], 5).tolist(),
                                      "kpts_local": np.round(v["kpts_local"], 5).tolist()}
                                  for k, v in so.objs_meta.items()} for s, so in side_objs.items()}
        with open(os.path.join(log_dir, "episode.json"), "w") as f:
            json.dump({"meta": meta, "frames": frames, "policy": policy_log}, f)
