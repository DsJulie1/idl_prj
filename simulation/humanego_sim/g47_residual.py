# -*- coding: utf-8 -*-
"""IDL G47 residual grasp policy (robot-side learning on top of the frozen human-data policy).

While the gripper is open and the hand is within GATE_FAR of the perceived bread, a small network adds to every pose
of the human policy's chunk:
  * a position offset along the perceived bread's long / short axis and in world z (each <= MAX_D),
  * a turn of the hand about the world vertical (<= MAX_YAW),
and picks how the gripper closes: follow the human policy / keep it open (at most DELAY_MAX s per episode) / close
now (then held closed for CLOSE_HOLD s). Its inputs are what a real rig has (perceived bread, proprioception).
It acts only until the perceived bread has first been lifted (LIFT_DZ above where it was first seen): training
episodes end at the lift, and after release the perceived bread stays next to the hand, which would otherwise keep
the gate open in a state the network never saw (cfg until_lift: false restores the old behaviour).
Trained with PPO in simulation (scripts in tests_g47/rl_*.py); runner.py calls `ResidualRunner.step`.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 16
ACT_DIM = 4                     # d_long, d_short, d_z, d_yaw (tanh-squashed, scaled below)
N_CLOSE = 3                     # 0 follow the human policy, 1 keep open, 2 close now
MAX_D = 0.03                    # m
MAX_YAW = np.radians(30.0)
GATE_FAR, GATE_NEAR = 0.10, 0.05   # m from the perceived bread centre: residual weight 0 -> 1
DELAY_MAX = 1.5                 # s of "keep open" per episode
CLOSE_HOLD = 1.5                # s the gripper stays closed after "close now"
LIFT_DZ = 0.05                  # m the perceived bread must rise for the residual to switch off for good
OBS_SCALE = np.array([0.05, 0.05, 0.05,  0.10, 0.05, 0.05,  0.05, 0.05, 0.05,  1.0,  1.0, 1.0,  0.08, 1.0,  0.02, 10.0],
                     np.float32)


class ResidualNet(nn.Module):
    def __init__(self, hidden: int = 64, scratch: bool = False):   # IDL G47 E10 scratch: scratch keeps the default random init
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, ACT_DIM)
        self.close = nn.Linear(hidden, N_CLOSE)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), float(np.log(0.3))))
        self.v = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        if not scratch:
            nn.init.zeros_(self.mu.weight); nn.init.zeros_(self.mu.bias)          # starts as the human policy
            nn.init.zeros_(self.close.weight)
            with torch.no_grad():
                self.close.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))              # P(follow) ~ 0.78 at the start

    def dist(self, obs: torch.Tensor):
        h = self.pi(obs)
        return (torch.distributions.Normal(self.mu(h), self.log_std.exp().expand(obs.shape[0], -1)),
                torch.distributions.Categorical(logits=self.close(h)))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs)[:, 0]


def _axes_xy(kpts_w: Optional[np.ndarray]) -> Tuple[np.ndarray, float, float, float]:
    """Perceived bread long axis (unit, xy) and extents (long, short, z span) from its contour points (world)."""
    if kpts_w is None or len(kpts_w) < 3:
        return np.array([1.0, 0.0]), 0.0, 0.0, 0.0
    c = kpts_w[:, :2] - kpts_w[:, :2].mean(0)
    w, V = np.linalg.eigh(np.cov(c.T))
    ax = V[:, int(np.argmax(w))]
    pr = c @ np.c_[ax, [-ax[1], ax[0]]]
    ext = pr.max(0) - pr.min(0)
    return ax / (np.linalg.norm(ax) + 1e-9), float(ext[0]), float(ext[1]), float(np.ptp(kpts_w[:, 2]))


class ResidualRunner:
    """Per-episode state + the network, used inside EpisodeRunner (one per worker)."""

    def __init__(self, cfg: dict):
        self.path = cfg.get("path")
        self.mode = str(cfg.get("mode", "sample"))            # sample | mean | zero
        self.until_lift = bool(cfg.get("until_lift", True))
        self.sides = cfg.get("sides")                         # None = every arm; e.g. ["left"] while training the left arm
        self.path_left = cfg.get("path_left")                 # separate network for the left arm (None = share `path`)
        self.scratch = bool(cfg.get("scratch", False))        # IDL G47 E10 scratch
        self.net, self._mtime = ResidualNet(), None
        self.net_left, self._mtime_left = ResidualNet(), None
        self.net.eval(); self.net_left.eval()

    def reset(self, seed: int):
        if self.path and os.path.exists(self.path):
            m = os.path.getmtime(self.path)
            if m != self._mtime:
                self.net.load_state_dict(torch.load(self.path, map_location="cpu", weights_only=False))
                self._mtime = m
        if self.path_left and os.path.exists(self.path_left):
            m = os.path.getmtime(self.path_left)
            if m != self._mtime_left:
                self.net_left.load_state_dict(torch.load(self.path_left, map_location="cpu", weights_only=False))
                self._mtime_left = m
        self.gen = torch.Generator().manual_seed(int(seed) + 777)
        self.state: Dict[str, dict] = {}
        self.log = []

    def step(self, side: str, t: float, ee_w: np.ndarray, ee_R_w: np.ndarray, bread_w: Optional[np.ndarray],
             kpts_w: Optional[np.ndarray], bc_target_w: np.ndarray, bc_grasp: float, opening: float,
             cmd_closed: bool):
        """Returns (dp_world (3,), yaw (rad), grasp override or None) for this policy call."""
        if self.sides is not None and side not in self.sides:
            return np.zeros(3), 0.0, None
        net = self.net_left if (side == "left" and self.path_left) else self.net
        st = self.state.setdefault(side, {"hold_until": -1.0, "delay_used": 0.0, "prev_cmd_z": None, "n": 0,
                                          "last_t": None, "z0": None, "lifted": False})
        if bread_w is not None:
            if st["z0"] is None:
                st["z0"] = float(bread_w[2])
            elif self.until_lift and cmd_closed and bread_w[2] > st["z0"] + LIFT_DZ:
                st["lifted"] = True
        if st["lifted"]:
            return np.zeros(3), 0.0, None
        hold = t < st["hold_until"]
        dt = 0.0 if st["last_t"] is None else t - st["last_t"]
        st["last_t"] = t
        z_err = 0.0 if st["prev_cmd_z"] is None else float(ee_w[2] - st["prev_cmd_z"])
        st["prev_cmd_z"] = float(bc_target_w[2])
        if hold:
            return np.zeros(3), 0.0, 1.0
        if bread_w is None or cmd_closed:
            return np.zeros(3), 0.0, None
        d = float(np.linalg.norm(ee_w - bread_w))
        if d > GATE_FAR:
            return np.zeros(3), 0.0, None
        w = float(np.clip((GATE_FAR - d) / (GATE_FAR - GATE_NEAR), 0.0, 1.0))
        ax, L, W, H = _axes_xy(kpts_w)
        P = np.c_[ax, [-ax[1], ax[0]]]                          # xy -> (long, short)
        rel = np.r_[(ee_w[:2] - bread_w[:2]) @ P, ee_w[2] - bread_w[2]]
        tgt = np.r_[(bc_target_w[:2] - bread_w[:2]) @ P, bc_target_w[2] - bread_w[2]]
        fx = ee_R_w[:2, 0]; fx = fx / (np.linalg.norm(fx) + 1e-9)     # finger-opening axis in xy
        c2 = 2.0 * np.arctan2(fx[1] * ax[0] - fx[0] * ax[1], fx @ ax)   # axis-symmetric angle to the long axis
        if self.scratch:                                        # IDL G47 E10 scratch: no human target / command in the input
            tgt, bc_grasp = np.zeros(3), 0.0
        obs = np.r_[rel, L, W, H, tgt, bc_grasp, np.cos(c2), np.sin(c2), opening, float(cmd_closed), z_err,
                    st["n"] / 10.0].astype(np.float32) / OBS_SCALE
        st["n"] += 1
        o = torch.from_numpy(obs)[None]
        with torch.no_grad():
            nd, cd = net.dist(o)
            if self.mode == "zero":
                u, c = torch.zeros(1, ACT_DIM), torch.zeros(1, dtype=torch.long)
            elif self.mode == "mean":
                u, c = nd.mean, cd.probs.argmax(-1)
            else:
                u = nd.mean + nd.stddev * torch.randn(nd.mean.shape, generator=self.gen)
                c = torch.multinomial(cd.probs, 1, generator=self.gen)[:, 0]
            logp = float(nd.log_prob(u).sum(-1) + cd.log_prob(c))
        a = torch.tanh(u)[0].numpy()
        c = int(c)
        if c == 1 and st["delay_used"] >= DELAY_MAX:
            c_eff = 0
        else:
            c_eff = c
        if c_eff == 1:
            st["delay_used"] += max(dt, 0.3)
        self.log.append({"side": side, "t": round(t, 3), "obs": obs.tolist(), "u": u[0].tolist(), "c": c,
                         "logp": logp, "w": w})
        if self.scratch:                                        # IDL G47 E10 scratch: absolute grasp target, own gripper decision
            tw = np.r_[bread_w[:2] + P @ np.array([a[0], a[1]]) * 0.05, bread_w[2] + a[2] * 0.05]
            dp = w * (tw - np.asarray(bc_target_w, float))
            psi = 0.5 * c2                                          # finger angle to the long axis (axis-symmetric)
            err = (a[3] * np.pi / 2 - psi + np.pi / 2) % np.pi - np.pi / 2
            if c == 2:
                st["hold_until"] = t + 1e9                          # closed until the lift
                return dp, float(w * err), 1.0
            return dp, float(w * err), 0.0
        dl, ds, dz, dyaw = a[0] * MAX_D * w, a[1] * MAX_D * w, a[2] * MAX_D * w, a[3] * MAX_YAW * w
        dp = np.r_[P @ np.array([dl, ds]), dz]
        g = None
        if c_eff == 1:
            g = 0.0
        elif c_eff == 2:
            g = 1.0
            st["hold_until"] = t + CLOSE_HOLD
        return dp, float(dyaw), g
