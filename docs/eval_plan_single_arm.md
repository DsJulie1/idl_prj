# IDL G47 evaluation plan v3: single-arm generalization from human demonstrations

## Why we change the evaluation
- HumanEgo's claim: a manipulation policy learned **only from egocentric human videos** (no robot data) transfers to a robot.
  The question worth measuring is therefore *how far that transfer generalizes*, not the last points on one fixed scene.
- The bimanual serve_bread setting (the sim's "teaser" layout) is dropped:
  - the left arm's deficit comes from the shared 24.5 cm plate (left arm 31/31 when the plate is still empty,
    ~70 % when the right arm's bread is already on it), not from the policy;
  - outcomes are dominated by scripted controller rules (grasp assist, idle-done release);
  - GPU nondeterminism flips ~10 left-arm scenes out of 64 between identical runs.
- Perception perturbations (mask noise, depth, calibration, latency) are dropped: they test the perception stack, not the policy.

## Setting
- Simulator: `simulation/` (MuJoCo, soft bread), **single-arm mode** (right arm, the paper layout), Trossen WXAI with the shipped tuned profile.
- Policy input exactly as released: robot-inpainted RGB with object keypoints + ICT tokens; one policy per task, no language goal.
- **Main setting (policy-only, v3):** production servo profile with no grasp assist, no grasp latch and no idle-done release.
  The gripper follows the policy's grasp prediction for the chunk step the arm is being sent to (`should_grasp_method=aligned`).
  It closes only once the arm has reached that grasp point (`g47_settle_close.tol=0.01`, at most 1 s).
  The episode ends when the policy's done probability exceeds 0.8, or after 40 s.
  The scripted grasp assist (author-tuned profile) is reported only as a reference.
- Baseline: the **released HumanEgo serve_bread checkpoint** (not retrained).

## Conditions (each: 64 scenes x 2 dev seeds = 128 episodes)
| group | condition | what changes | in the human demos? |
|---|---|---|---|
| A in-distribution | `id_default` | nominal layout randomization only | yes (croissant, plate) |
| | `id_nuisance` | + bread scale +-12 %, yaw +-15 deg, plate +-3 cm, table height +-1 cm | same objects |
| B novel bread | `obj_bun`, `obj_brioche`, `obj_bagel`, `obj_baguette` | bread shape / size / stiffness | no |
| C novel receptacle | `rec_small` (20 cm), `rec_large` (27 cm), `rec_bowl`, `rec_board` | target geometry, success region | no |
| D novel appearance | `app_table` (5 table looks), `app_light` | visual only | no |
| E compositional | `combo` | novel bread x receptacle x table x light x size, drawn per scene | no |

Headline metrics, both reported for every condition, as macro averages over A (in-distribution) and over B-E (held-out), plus per-group averages:
- **strict success**: the bread rests on the plate and the gripper is open at the end of the episode (the simulator's success).
- **placement completed**: the bread was lifted, put on the plate and released (resting there with the gripper open for 0.5 s), was not lifted again by more than 3 cm, and is still on the plate at the end; the gripper may have closed again afterwards.
  The difference between the two is the done head: when it does not end the episode the policy starts the next
  pick and re-closes the empty gripper (failure mode `timeout_after_place`). Logged live as `placed` / `placed_t` in
  `runner.evaluate`; for episodes recorded earlier it is rebuilt from the diagnostic steps (`tests_g47/analyze_diag.placed_from_steps`, agrees with the live metric on the checked episodes).
The new breads and receptacles were checked to be graspable / placeable (replayed grasps, perception error comparable to the croissant).

## Statistics
- Per condition: success rate with 95 % Wilson interval; failure-mode breakdown (never_closed, grasp_missed, dropped, rim/edge, timeout_after_place, timeout). Table: `tests_g47/single_table.py RUN [BASE]` (both rates, paired won/lost and McNemar p for each).
- Method vs baseline: **paired** per scene (same scene and episode seed); McNemar per condition, and a pooled paired test over all held-out conditions.
- Noise floor: the baseline is run twice on the same machine (`released`, `released_rep`); a method must beat the run-to-run flip rate.
- All comparisons on the same machine (cerlab23, torch 2.5). Dev seeds 7777 / 8888 for development; seed 9001 once for the final report.

## What a method must show
1. Held-out macro success above the baseline beyond the noise floor (paired), without losing in-distribution success.
2. Gains that are not tied to one condition (report every condition, not only the best).
3. Follow-ups once the pipeline check passes: data-efficiency curve (25 / 50 / 100 % of the human demos)
   and additional tasks from public human datasets (HOT3D, DexYCB), so results do not hinge on one task.

## Open items
- Control run (released recipe, our code, seed 7, epoch 400) evaluated, see below: lower strict success than the
  released checkpoint, but higher placement completion; the gap is the done head, which fits run-to-run variance
  rather than a pipeline fault (the recipe audit found no difference). Methods are compared with our own baselines
  (control seed 7, `HumanEgo_s8` seed 8 training) as well as with the released checkpoint.
- Human videos checked (16 of 61 sessions, frames from every 4th session): always the **same croissant** and the
  **same light-blue plate**, right hand only, plate left / bread right, in 3-4 rooms (wood desks, a dark countertop)
  with varying light. So every bread other than the croissant (bun included) and every receptacle other than the
  plate is held-out; table look and lighting already vary somewhat in the human data.

## Validity checks of the policy-only setting (id_default, 128 episodes each)
- Solvable: a ground-truth scripted expert serves 52-64 of 64 scenes per bread/receptacle (brioche 52, baguette 55, large plate 55, board 56).
- Deterministic: an identical rerun flips 0/128 scenes.
- Insensitive to arbitrary knobs: done threshold 0.8 vs 0.5 gives identical results; alignment window 1/3/6 gives 66-67%; grasp threshold 0.6 vs 0.65 gives 66 vs 68% (0.55 drops to 56%).
- Labels: 11 rendered episodes audited. Loose vs strict success disagrees on 1/128 (bread leaning on the rim).
- The done head rarely fires (9 of 84 successes); success is judged at the end of the episode.

## Released baseline, policy-only + close-on-arrival (paired vs policy-only without it)
| condition | success | won/lost vs no-settle |
|---|---|---|
| id_default | 77% | 20/5 |
| id_nuisance | 75% | 27/3 |
| obj_bun | 48% | 16/4 |
| obj_brioche | 82% | 14/5 |
| obj_bagel | 32% | 36/0 |
| obj_baguette | 48% | 17/3 |
| rec_small | 72% | 17/11 |
| rec_large | 81% | 24/3 |
| rec_bowl | 70% | 26/3 |
| rec_board | 79% | 30/3 |
| app_table | 76% | 18/6 |
| app_light | 77% | 19/4 |
| combo | 48% | 23/5 |

Macro: in-distribution 76.2%, held-out 64.8% (without close-on-arrival: 60.9 / 51.1).

Remaining failures:
- Missed grasps close 1-2 cm higher and about 1 cm further off-centre than successful grasps (bun +2.2 cm, bagel +1.9, baguette +1.7, croissant +1.0).
- Timeouts on the small plate and the board are releases next to the target.

## Control run (our training, released recipe, seed 7) vs released, same setting
| condition | control strict | released strict | control placed | released placed | placed won/lost |
|---|---|---|---|---|---|
| id_default | 69% | 77% | 85% | 78% | 15/6 |
| id_nuisance | 66% | 75% | 80% | 76% | 14/9 |
| obj_bun | 54% | 48% | 62% | 48% | 23/5 |
| obj_brioche | 73% | 82% | 91% | 82% | 19/7 |
| obj_bagel | 35% | 32% | 37% | 35% | 16/14 |
| obj_baguette | 30% | 48% | 34% | 48% | 7/25 |
| rec_small | 74% | 72% | 92% | 73% | 26/2 |
| rec_large | 77% | 81% | 93% | 83% | 16/3 |
| rec_bowl | 62% | 70% | 75% | 71% | 20/15 |
| rec_board | 76% | 79% | 94% | 81% | 20/4 |
| app_table | 70% | 76% | 84% | 77% | 16/7 |
| app_light | 68% | 77% | 84% | 79% | 14/8 |
| combo | 44% | 48% | 52% | 49% | 18/15 |

Macro strict: control 67.2 / 60.3, released 76.2 / 64.8 (in-distribution / held-out).
Macro placed: control 82.4 / 72.6, released 77.0 / 66.2.

- Most timeouts of the control run (about 200 of its 303) are completed placements followed by a re-close of the empty
  gripper about 10 s later; the released checkpoint has 26 of these.
- The done head is the difference: after a placement it peaks at a median of 0.37 (control) vs 0.67 (released),
  and ends 13 vs 160 episodes. Nearly all strict successes of both models are episodes that ran to the 40 s limit
  without re-closing.
- Baguette is the one condition where the control run places less (missed grasps, 76 of 128).

