# -*- coding: utf-8 -*-
"""IDL G47 evaluation sanity check: is serve_bread (single arm) physically solvable in this simulator?

A scripted expert with ground-truth poses does top-down pick -> carry -> lower -> open on the same scenes,
physics, arm driver and success rule as the policy evaluation (no policy, no perception, no grasp skill).
If it serves (almost) every bread, policy failures are the policy's; if not, the gap is the simulator's.

    python simulation/scripts/g47_oracle.py --n 64 --seed 7777 --workers 12 [--finger y] [--set scene.single.bread.type="bun"]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from humanego_sim.env import ServeBreadSim, load_config  # noqa: E402
from humanego_sim.sampling import sample_scenes  # noqa: E402
from evaluate import parse_sets  # noqa: E402

SAFE_Z = -0.20
_ENV = None


def _init(cfg):
    global _ENV
    _ENV = ServeBreadSim(cfg, render=False)


def episode(args):
    scene, finger, dzg, carry_z = args
    env = _ENV
    env.reset(scene)
    arm = env.arms["right"]
    name = "bread_right"
    to_cam = lambda T: arm.T_base_in_cam @ np.linalg.inv(arm.T_base_in_world) @ T

    def rot(axis, deg):
        a = np.deg2rad(deg); k = np.asarray(axis, float) / np.linalg.norm(axis)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

    def go(T, dur, extra=0.15):
        """Move to T's position; if that orientation is unreachable, try yaw / tilt variants (keeps T's position)."""
        base_xy = arm.T_base_in_world[:2, 3]
        to_base = np.append(base_xy - T[:2, 3], 0.0)
        tilt_ax = np.cross([0, 0, 1.0], to_base) if np.linalg.norm(to_base) > 1e-6 else np.array([1.0, 0, 0])
        for yaw in (0, 30, -30, 60, -60, 90, -90):
            for tilt in (0, 20, 35, 50):
                Tt = T.copy(); Tt[:3, :3] = rot(tilt_ax, tilt) @ rot([0, 0, 1.0], yaw) @ T[:3, :3]
                if arm.move_p_in_cam(arm.T_to_p(to_cam(Tt)), duration=dur, safe_z_min=SAFE_Z):
                    env.step(int((dur + extra) / env.dt))
                    return Tt
        env.step(int((dur + extra) / env.dt))
        return None

    Tb = env.body_T_world(name)
    ext = env.meta["objects"][name].get("extents", [0.14, 0.07, 0.05])
    long_ax = Tb[:3, 0].copy(); long_ax[2] = 0; long_ax /= np.linalg.norm(long_ax) + 1e-9
    short_ax = np.array([-long_ax[1], long_ax[0], 0.0])
    z = np.array([0.0, 0.0, -1.0])                        # approach straight down
    close_ax = short_ax                                    # fingers close across the bread
    if finger == "y":
        y = close_ax; x = np.cross(y, z)
    else:
        x = close_ax; y = np.cross(z, x)
    Tg = np.eye(4); Tg[:3, :3] = np.stack([x, y, z], 1); Tg[:3, 3] = Tb[:3, 3] + np.array([0, 0, dzg])
    Tpre = Tg.copy(); Tpre[2, 3] += 0.08
    go(Tpre, 1.6); go(Tg, 1.0)
    arm.close_gripper(goal_time=0.5); env.step(int(0.9 / env.dt))
    Tl = Tg.copy(); Tl[2, 3] = carry_z; go(Tl, 1.2)
    Tp = env.body_T_world("plate")
    Tc = Tl.copy(); Tc[:2, 3] = Tp[:2, 3]; go(Tc, 1.8)
    held = env.object_pos(name)[2] > 0.08
    Td = Tc.copy(); Td[2, 3] = Tp[2, 3] + 0.0085 + ext[2] / 2 + 0.012 + (Tg[2, 3] - Tb[2, 3]); go(Td, 1.2, 0.4)
    arm.open_gripper(goal_time=0.5); env.step(int(0.8 / env.dt))
    Tu = Td.copy(); Tu[2, 3] += 0.10; go(Tu, 1.0, 1.0)
    Tb2 = env.body_T_world(name); Tp = env.body_T_world("plate")
    dxy = float(np.linalg.norm(Tb2[:2, 3] - Tp[:2, 3]))
    R_plate = env.meta["objects"]["plate"]["R"]
    low = env.object_lowest_z(name)
    ok = dxy < R_plate and low > 0.003 and Tb2[2, 3] < 0.12
    return {"success": bool(ok), "held_in_transit": bool(held), "dist_cm": round(dxy * 100, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--finger", default="y", choices=["x", "y"])
    ap.add_argument("--dz", type=float, default=0.0, help="grasp height relative to the bread centre (m)")
    ap.add_argument("--carry_z", type=float, default=0.15)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    ov = parse_sets(a.set); ov.setdefault("profile", "production"); ov["mode"] = "single"
    cfg = load_config(None, ov)
    scenes = sample_scenes(a.n, a.seed, "single", 1.0)
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        res = pool.map(episode, [(s, a.finger, a.dz, a.carry_z) for s in scenes])
    k = sum(r["success"] for r in res); h = sum(r["held_in_transit"] for r in res)
    print(json.dumps({"oracle_success": f"{k}/{len(res)}", "held_in_transit": f"{h}/{len(res)}", "finger": a.finger,
                      "dz": a.dz, "sets": a.set, "fails": [r for r in res if not r["success"]][:8]}))


if __name__ == "__main__":
    main()
