"""Task ids, manipulation-phase labels and ICT token types (IDL Group 47).

Manipulation phases are derived from the hand's grasp timeline (the dataset's
`aria_phases.json` is the wearer's locomotion state, not manipulation phase):

    0 APPROACH  before the first grasp
    1 ONSET     first `onset_s` seconds of a grasp (contact being established)
    2 TRANSPORT grasp held after the onset window
    3 RELEASE   hand open again after having grasped (place / retreat)
    4 UNKNOWN   used for phase dropout and when no phase is supplied

Used as model input only by the proposal-A cue attention (cue_attn_mode="task_phase");
for the content-driven variant phases are used for per-phase eval logging only.
"""
from __future__ import annotations

from typing import List, Optional, Sequence


TASKS: List[str] = ["serve_bread", "water_flowers"]
PHASES: List[str] = ["approach", "onset", "transport", "release"]
PHASE_UNKNOWN = len(PHASES)          # extra embedding row
TOKEN_TYPES: List[str] = ["hand", "anchor", "other"]   # TypeID 1|2 -> hand, 3 -> anchor, 4 -> other
DEFAULT_ONSET_S = 0.5


def task_index(task: str) -> int:
    return TASKS.index(task) if task in TASKS else 0


def phases_from_grasp(grasp: Sequence[float], ts_s: Sequence[float], onset_s: float = DEFAULT_ONSET_S) -> List[int]:
    """Label every frame of one recording (frames in temporal order)."""
    out, ever, t_on, prev = [], False, None, False
    for g, t in zip(grasp, ts_s):
        g = g > 0.5
        if g and not prev:
            t_on = t
        if g:
            ever = True
            out.append(1 if (t - t_on) < onset_s else 2)
        else:
            out.append(3 if ever else 0)
        prev = g
    return out


def phase_from_runtime(is_grasping: bool, has_ever_grasped: bool, t: float,
                       grasp_t0: Optional[float], onset_s: float = DEFAULT_ONSET_S) -> int:
    """Same labelling, online, from the closed-loop controller's latching state."""
    if is_grasping:
        return 1 if (grasp_t0 is not None and t - grasp_t0 < onset_s) else 2
    return 3 if has_ever_grasped else 0
