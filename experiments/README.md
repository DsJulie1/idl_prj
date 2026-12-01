# Phase-adaptive interaction representations: experiments

Code and protocol for the experiments that follow the mid-term report (Group 47). They put
the planned work of Sections 3.4-4.3 into practice on `serve_bread`. Section 5 of the report
covers only the released checkpoint in MuJoCo: 65.63 % both-arm success, 32 scenes.

## What was built (vs. the mid-term plan)

| Mid-term plan | Where it is |
|---|---|
| Phase estimator: causal rules from hand-object / object-target distances, grasp changes, hysteresis (Sec. 3.5, Table 3) | `utils/phase.py`: one implementation, used for both the training labels and the online estimate in the simulator |
| Cue gating G, Eq. 3 (gate MLP -> 2 sigma, zero-init so alpha = 1) | `training/PhaseAdaptiveEncoder.py` (`spatial_encoder: gate`) |
| Component attention A, Eq. 4 (zero-init query -> uniform, x abs(B_k)) | same file (`spatial_encoder: attn`) |
| Static weights S, direct phase token B2 | same file (`static`, `phase_token`) |
| Encoder starts as the baseline (W_j are slices of the baseline projection) | `state_proj` is kept and sliced. At init S / G / A match B0 to 1e-6, and released checkpoints still load |
| 80/20 demo-level split, nested 25/50/100 % subsets, stats from training data only | `experiments/make_split.py`, `split_file` / `train_frac` in the trainer |
| 3 seeds, common optimizer, matched updates, inference cost | `train_steps` (same number of updates for every condition and fraction), `experiments/inference_cost.py` |
| Success with Wilson 95 % CI; phase-level success (lift / transport / place) | `experiments/sim_eval.py` + `simulation/humanego_sim/evaluate.py` (`phase_success`) |
| Phase-attributed action error on held-out demos | `experiments/offline_eval.py` |
| Robustness to inaccurate phase estimates; oracle vs. rule phase | `phase.source` / `phase.corrupt` in `simulation/humanego_sim/runner.py` |

**Scope decision: single task (serve_bread).** Table 4 also lists multi-task rows (B1, T,
T+P with water_flowers). Those are not run here, for two reasons:
1. The simulator only exists for serve_bread, and its runner only drives single-hand
   camera-frame checkpoints. A water_flowers or shared 29D model can only be scored offline.
2. Shared training needs a common 29D layout with absent-arm masks (report Sec. 3.2), which
   is a separate engineering step.

The plumbing is in place (`cond_on_task`, `n_tasks`, `task_id`, per-arm phase slots), so T and
T+P are config changes once multi-task data loading exists. For the single-task study,
**B0 (retrained) is the reference** in place of B1.

## The three experiments

All closed-loop numbers use the mid-term protocol: tuned Trossen controller with the grasp
skill, bimanual (one right-hand model drives both arms, the left arm sees a mirrored image),
and development scene seeds 7777 + 8888 (2 x 32 scenes = 128 arms per model). Every
condition sees **the same scenes**, so differences are tested with the paired exact McNemar
test plus a scene-bootstrap CI (`simulation/humanego_sim/stats.py`). Scene seeds 9001+ are
reserved; use them once, with `--final`, for the headline numbers after every choice is made.

### Exp. 1: Does phase-adaptive weighting beat static weighting and plain phase information?
Five conditions x 3 training seeds, 100 % of the training demos:

| ID | `spatial_encoder` | Tests |
|---|---|---|
| B0 | `linear` | baseline: original ICT, shared projection (retrained on our split) |
| B2 | `phase_token` | phase *information* without re-weighting (an extra context token) |
| S | `static` | static learned per-type block weights (rescaling without adaptivity) |
| G | `gate` | phase-conditioned scalar gating |
| A | `attn` | phase-conditioned component attention |

Reported: per-arm, right, left and both-arm success [Wilson CI]; phase-level success
(grasp, lift, transport, place); paired difference vs. B0; offline phase-attributed error;
inference cost. The released checkpoint (REL) is evaluated on the same scenes as the
mid-term anchor.
Reading: G/A > S says adaptivity matters beyond rescaling. G/A > B2 says *weighting* matters
beyond giving the model the phase. G/A = B2 > B0 says the phase information is what helps.

### Exp. 2: Data efficiency
B0 and the best adaptive encoder from Exp. 1 (`BEST`, default G) at 25 % and 50 % of the
training demos (100 % comes from Exp. 1), 3 seeds each, **same number of updates**. This
gives a per-arm success vs. demos curve (`fig_data_efficiency.png`) and held-out error per
fraction. The hypothesis (report, abstract) is that the gap to B0 widens as data shrinks.

### Exp. 3: Robustness to the phase estimate
The phase-conditioned models (G, A) at 100 %, evaluated in closed loop with the phase from:
`oracle` (simulator ground truth), `rules` (deployed), `unknown` (withheld), `random30`
(30 % of re-plans get a wrong phase) and `delay0.9s` (a late detector). Offline, the
held-out error is also measured with UNKNOWN phase. B0 is re-run with `unknown`: it ignores
phase, so this measures the run-to-run noise floor (3-4 points of GPU nondeterminism, per
the sim README). This answers whether the models *use* the phase and how much an imperfect
estimator costs (report Sec. 4.2, "robustness to inaccurate phase estimates").

## How to run (A100 box, Linux)

```bash
# 0. environment: a plain venv, no conda / sudo needed. Python 3.10-3.12 (3.13+/3.14 has no wheels for this stack);
#    no such python on the box?  pip install --user uv && ~/.local/bin/uv venv --python 3.12 .venv
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # see experiments/requirements.txt for older drivers
pip install -r experiments/requirements.txt
# headless rendering check (the simulator renders the policy camera, so sim_eval needs it):
MUJOCO_GL=egl python -c "import mujoco; mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 64, 64); print('egl ok')"
# if that fails and you cannot install libEGL: SIM=0 on the GPU box (train + offline eval only),
# copy runs/ back and run the same stages with TRAIN=0 on a machine where rendering works

# ALL stages in one go (inside `screen`; GPU 1, 32 cores; stops after the pilot if the budget is too small):
#   bash experiments/run_all.sh 2>&1 | tee -a experiments/run_all.log
# or stage by stage:
# 1. data + split + released checkpoint (~88 GB; resumable)
bash experiments/run_experiments.sh setup

# 2. check the phase labels on the TRAINING demos; look at experiments/results/phase_timelines_train.png
bash experiments/run_experiments.sh audit

# 3. pilot: calibrate the update budget (B0 seed 0 vs. the released checkpoint)
TRAIN_STEPS=80000 bash experiments/run_experiments.sh pilot

# 4. the experiments (same TRAIN_STEPS as the pilot you accepted)
TRAIN_STEPS=80000 bash experiments/run_experiments.sh exp1
python experiments/aggregate.py                  # read exp1_main.md, pick BEST (G or A)
TRAIN_STEPS=80000 BEST=G bash experiments/run_experiments.sh exp2
TRAIN_STEPS=80000 EXP3_CONDS="G A" bash experiments/run_experiments.sh exp3
bash experiments/run_experiments.sh aggregate    # -> experiments/results/*.md, *.csv, *.png
```

Every stage can be re-run: finished trainings (`.done`) and finished sim evaluations are
skipped, and an interrupted training resumes from `latest.pt`. Logs go to
`runs/serve_bread/phase_adaptive/_logs/`.

Single commands, if you want to run things by hand:
```bash
python -m training.FlowMatchingTrainer --task serve_bread --exp phase_adaptive --job G --use_cfg \
    --run_name G_s0_f100 --seed 0 --train_frac 1.0 --train_steps 80000
python experiments/offline_eval.py --run runs/serve_bread/phase_adaptive/G_s0_f100
python experiments/sim_eval.py --run runs/serve_bread/phase_adaptive/G_s0_f100 --seeds 7777 8888 --n 32
```
Run names must stay `<COND>_s<seed>_f<pct>`; the aggregation script parses them.

## Budget and compute

- **Runs:** Exp. 1 = 15 trainings, Exp. 2 = 12, Exp. 3 = 0 (evaluation only). That is 27
  trainings of `TRAIN_STEPS` updates each.
- **Training speed is set by the dataloader** (a 640x480 PNG decode + augmentation per
  sample; the 50 future targets now come from RAM via `cache_json`). The model is small
  (15.2 M params), so `PAR_TRAIN=2` or `3` concurrent trainings fit on one A100 if the box has
  >= 24 CPU cores. The pilot log prints batches/epoch and elapsed time:
  hours per run = `TRAIN_STEPS` / (steps per second).
- **Why the pilot:** the released model trained 400 epochs (~600 k updates on ~60 demos).
  80 k updates per run keeps 27 runs affordable. If pilot B0 lands far below REL in closed
  loop, raise `TRAIN_STEPS` for **every** run. Matched budgets matter more than the absolute
  value, but a badly under-trained B0 makes every comparison uninformative.
- **Sim evaluation:** 64 episodes per model per phase setting. Episodes are CPU-bound
  (MuJoCo + rendering); size `SIM_WORKERS` to the cores. Exp. 1 = 15 evaluations, Exp. 2 = 12,
  Exp. 3 = 25.
- **Trimming if short on time:** `SEEDS="0 1"`, `SIM_SEEDS=7777`, and `EXP3_CONDS=G`. Say so
  in the report, because the CI widths grow (sim README, "Sample size").

## Outputs for the final report (`experiments/results/`)

| File | Content |
|---|---|
| `exp1_main.md/.csv` | main comparison table (Table 4 rows that were run) |
| `exp2_data_eff.md/.csv`, `fig_data_efficiency.png` | data-efficiency table + curve |
| `exp3_phase_robust.md/.csv` | phase source / corruption table |
| `offline_phase_err.md/.csv`, `fig_phase_error.png` | phase-attributed held-out error |
| `phase_audit_train.json`, `phase_timelines_train.png` | phase-label coverage, ordering, flicker (Sec. 3.5 validation) |
| `inference_cost.md` | parameters and re-plan latency per encoder |

## Slides and videos for the presentation

- `experiments/presentation/phase_adaptive_architecture.pptx`: 11 slides with speaker notes. It covers the
  original architecture, the changed ICT encoder, the five encoders, the phase estimator, the three
  experiments and what each comparison tests, the protocol, and caveats. It has no result numbers yet;
  add the tables and figures from `experiments/results/` after the runs.
- `experiments/make_videos.py` renders MP4s (H.264, 30 fps) from the simulator. Each panel shows
  the third-person view, the policy's input image, a per-arm phase timeline (top half = estimated,
  bottom half = fed to the policy, hatched = the controller's scripted place/release), the live
  S/G/A block weights (1 = baseline), and the outcome.
  ```bash
  bash experiments/run_experiments.sh videos     # default set from finished runs -> experiments/videos/
  # or by hand: scenes where G placed more bread than B0, then a side-by-side video
  python experiments/make_videos.py pick --a runs/serve_bread/phase_adaptive/B0_s0_f100 --b runs/serve_bread/phase_adaptive/G_s0_f100
  python experiments/make_videos.py rollout --scene_seed 7777 --idx 5       --panel "B0|runs/serve_bread/phase_adaptive/B0_s0_f100" --panel "G|runs/serve_bread/phase_adaptive/G_s0_f100"       --title "Same scene, baseline vs. phase gating" --out experiments/videos/b0_vs_g.mp4
  python experiments/make_videos.py demo --session data/serve_bread/aria/mps_serve_bread_003_vrs
  ```
  A panel's phase setting can be `|oracle`, `|unknown`, `|random:0.3` or `|delay:0.9` (Exp. 3). Re-running
  an episode is not bit-identical to the sim_eval run (GPU nondeterminism), so a picked scene can end
  differently. The video shows the outcome of the episode it actually rendered, and a `.json` next to
  each video records it. One episode takes about 1-3 min per panel.
- `experiments/videos/released_phase_s7777_i0.mp4` already exists: the released checkpoint on dev scene
  7777/0, both arms placed, with the online phase estimate overlaid.

## Caveats to state in the report

- **Phase labels are proxies.** They come from the gripper/grasp flag and kinematic
  latching, not contact. In simulation a gripper that stalls on the bread counts as a grasp,
  so "transport" can fire while the bread is still on the table. Labels are causal (current
  and past frames only), so training and execution use the same estimator.
- **B2 does not start equal to B0.** It adds a context token. S, G and A do start equal.
- **Gate and attention magnitudes** (`cue_weights` in `offline/heldout.json`) are
  descriptive, not causal feature importance (report Sec. 6).
- **REL is not a matched comparison.** It was trained on demos 001-060 with ~7x more
  updates, and it saw 11 of our eval demos, so do not compare its *offline* error. Its
  closed-loop numbers are a fair reference.
- **GPU nondeterminism** moves a repeated evaluation by 3-4 points. Use the paired test, and
  the B0 noise row in Exp. 3, before claiming an effect.
- **Thresholds come from the training demos only.** Change `phase_rules` (if at all) after
  the audit and before any training, never after seeing sim results.

## Code changes outside `experiments/`

- `utils/phase.py` (new): phase definitions, causal estimator, demo labelling, label summary.
- `training/PhaseAdaptiveEncoder.py` (new): S / G / A encoders, phase/task embeddings.
- `training/FlowMatchingModel.py`: `spatial_encoder` and related arguments; `forward(..., x_phase, x_task)`.
  With the default (`linear`), parameter names and outputs are the released ones.
- `training/FlowMatchingDataloader.py`: per-frame phase labels (`x_phase`), future-step
  phases for scoring, `cache_json`, phase dropout, task id. Also an image-path fallback: a
  missing image used to load silently as a black frame.
- `training/FlowMatchingTrainer.py`: new config fields, split file / train fraction /
  matched `train_steps`, phase passed in train and eval, `--run_name`, `--data_root`.
  Normalization statistics are now computed on the subset actually trained on.
- `inference/policy.py`: builds phase-adaptive checkpoints and takes `phase=` in `infer()`.
- `simulation/humanego_sim/runner.py`: online phase per arm (rules / oracle / corruption),
  logged per re-plan and summarized per arm (`phase_first_t`).
- `simulation/humanego_sim/evaluate.py`: phase-level success in the summary.
- `cfg/training/serve_bread/phase_adaptive/{B0,B2,S,G,A}.yaml`: the released recipe plus the
  experiment protocol, differing only in `spatial_encoder`.
