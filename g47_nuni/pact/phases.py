"""Causal, rule-based manipulation phases (report Sec. 3, "Phases").

The same tracker labels human demos (30 Hz) and runs online in simulation (3.3 Hz), so train and
deploy phases have identical semantics. Only past/current signals are used.

  HOLD       gripper closed (with an object latched, when the task has latchable objects)
  RELEASE    gripper reopened after a latch: < 1 s ago and hand within 5 cm of where it let go
  IDLE       gripper open and the hand moved < 2 cm during the last 1 s
  PRE-GRASP  gripper open, hand within PRE_D of the target object
  APPROACH   otherwise
The PRE-GRASP distance is missing from the midterm text; 10 cm is our choice (cfg PRE_D).
"""
from collections import deque
import numpy as np

APPROACH, PRE_GRASP, HOLD, RELEASE, IDLE = range(5)
NAMES = ["APPROACH", "PRE_GRASP", "HOLD", "RELEASE", "IDLE"]
N_PHASE = 5
PRE_D, REL_T, REL_D, IDLE_T, IDLE_D, LATCH_D = 0.10, 1.0, 0.05, 1.0, 0.02, 0.20


class PhaseTracker:
    """One arm. update(t, hand_pos, grasp01, target_pos|None, latched|None) -> phase id."""

    def __init__(self, need_latch: bool):
        self.need_latch, self.hist = need_latch, deque()
        self.was_hold, self.t_rel, self.p_rel = False, -1e9, None

    def update(self, t, p, grasp, target=None, latched=None):
        p = np.asarray(p, float)
        self.hist.append((t, p))
        while len(self.hist) > 1 and self.hist[1][0] <= t - IDLE_T:
            self.hist.popleft()
        hold = bool(grasp > 0.5) and (bool(latched) if self.need_latch else True)
        if self.was_hold and not hold and grasp <= 0.5:
            self.t_rel, self.p_rel = t, p
        if hold or grasp <= 0.5:
            self.was_hold = hold
        if hold:
            return HOLD
        if grasp <= 0.5:
            if self.p_rel is not None and t - self.t_rel < REL_T and np.linalg.norm(p - self.p_rel) < REL_D:
                return RELEASE
            if t - self.hist[0][0] >= IDLE_T - 1e-6 and max(np.linalg.norm(q - p) for _, q in self.hist) < IDLE_D:
                return IDLE
        if target is not None and np.linalg.norm(p - np.asarray(target)) < PRE_D:
            return PRE_GRASP
        return APPROACH


def relatch(hand_T, hand_ok, grasp, obj_T, thresh=LATCH_D):
    """Replay the DEPLOYMENT latch rule (runner._run_side) on a demo, so the object tokens seen in training
    move with the hand exactly as at test time. hand_T (N,4,4), obj_T (N,M,4,4) -> (obj_T', latched idx or -1)."""
    N, M = obj_T.shape[:2]
    cur = obj_T[0].copy()
    out, lat = obj_T.copy(), -np.ones(N, int)
    released, grasping, li, lock = False, False, -1, None
    for i in range(N):
        if hand_ok[i]:
            g = grasp[i] > 0.5
            if not g:
                released = True
            if g and not grasping and released:
                grasping = True
                d = np.linalg.norm(cur[:, :3, 3] - hand_T[i, :3, 3], axis=1)
                j = int(np.argmin(d))
                li, lock = (j, np.linalg.inv(hand_T[i]) @ cur[j]) if d[j] < thresh else (-1, None)
            elif not g and grasping:
                grasping, li, lock = False, -1, None
            if grasping and li >= 0:
                cur[li] = hand_T[i] @ lock
        out[i], lat[i] = cur, li if grasping else -1
    return out, lat
