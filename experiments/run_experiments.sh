#!/usr/bin/env bash
# =============================================================================
# Phase-adaptive interaction representations - experiment driver (Linux, A100).
# Run from the repo root:   bash experiments/run_experiments.sh <stage>
#
#   setup      split file + data (~88 GB) + released checkpoint
#   audit      validate the phase labels on the TRAINING demos (+ threshold sweep, plots)
#   pilot      B0 seed 0 at full data + sim eval vs the released checkpoint -> choose TRAIN_STEPS
#   exp1       Table 4 conditions B0 B2 S G A x SEEDS at 100 % data  (train, offline eval, sim eval)
#   exp2       data efficiency: B0 + $BEST at 25 % / 50 % (100 % comes from exp1)
#   exp3       phase robustness: oracle / unknown / random30 / delay for $EXP3_CONDS (+ B0 noise check)
#   aggregate  tables + figures -> experiments/results/
#   videos     presentation videos -> experiments/videos/ (side-by-side rollouts, phase settings, a demo)
#   all        exp1 exp2 exp3 aggregate
#
# Knobs (environment variables):
#   TRAIN_STEPS   optimizer updates per run, identical for every condition and data fraction (default 80000)
#   SEEDS         training seeds (default "0 1 2")
#   PAR_TRAIN     trainings run concurrently on the one GPU (default 2; the dataloader is CPU-bound)
#   WORKERS       dataloader workers per training (default 12)
#   SIM_WORKERS   parallel sim episodes (default 8)
#   SIM_SEEDS     scene sets (default "7777 8888" = 2 x 32 scenes; 9001+ are reserved for --final)
#   SIM_N         scenes per scene set (default 32, as in the mid-term)
#   BEST          adaptive encoder for exp2 (default G; set it from the exp1 table)
#   EXP3_CONDS    phase-conditioned encoders for exp3 (default "G A")
#   SIM           1 = run the closed-loop sim evaluations (default); 0 = skip them (e.g. a GPU box without
#                 working headless OpenGL: train + offline-eval there, copy runs/ back, simulate elsewhere)
#   TRAIN         1 = train + offline-eval (default); 0 = skip both (the machine that only simulates; it needs
#                 no data/, just the copied run folders)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

TRAIN_STEPS=${TRAIN_STEPS:-80000}
SEEDS=${SEEDS:-"0 1 2"}
PAR_TRAIN=${PAR_TRAIN:-2}
WORKERS=${WORKERS:-12}
SIM_WORKERS=${SIM_WORKERS:-8}
SIM_SEEDS=${SIM_SEEDS:-"7777 8888"}
SIM_N=${SIM_N:-32}
BEST=${BEST:-G}
EXP3_CONDS=${EXP3_CONDS:-"G A"}
SIM=${SIM:-1}
TRAIN=${TRAIN:-1}
ROOT=runs/serve_bread/phase_adaptive
LOGS=$ROOT/_logs
mkdir -p "$LOGS"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONIOENCODING=utf-8

frac_pct() { python -c "print(int(round(100*float('$1'))))"; }

# ---------------------------------------------------------------- training
train_one() {   # cond seed frac
  local cond=$1 seed=$2 frac=$3
  local name="${cond}_s${seed}_f$(frac_pct "$frac")"
  if [ -f "$ROOT/$name/latest.pt" ] && [ -f "$ROOT/$name/.done" ]; then
    echo "[train] $name done, skipping"; return 0
  fi
  echo "[train] $name  (steps=$TRAIN_STEPS)"
  python -m training.FlowMatchingTrainer --task serve_bread --exp phase_adaptive --job "$cond" --use_cfg \
      --run_name "$name" --seed "$seed" --train_frac "$frac" --train_steps "$TRAIN_STEPS" \
      --num_workers "$WORKERS" > "$LOGS/train_$name.log" 2>&1 \
    && touch "$ROOT/$name/.done" \
    || { echo "[train] $name FAILED - see $LOGS/train_$name.log"; return 1; }
}
export -f train_one frac_pct
export ROOT LOGS TRAIN_STEPS WORKERS

train_many() {  # list of "cond seed frac" lines on stdin
  if [ "$TRAIN" = "0" ]; then cat > /dev/null; echo "[train] TRAIN=0: skipping training"; return 0; fi
  xargs -P "$PAR_TRAIN" -L 1 bash -c 'train_one $0 $1 $2'
}

# ---------------------------------------------------------------- evaluation
offline_one() { # run_dir [extra args]
  local run=$1; shift
  [ "$TRAIN" = "0" ] && return 0
  python experiments/offline_eval.py --run "$run" --num_workers "$WORKERS" "$@" \
    >> "$LOGS/offline_$(basename "$run").log" 2>&1 || echo "[offline] $run FAILED"
}
sim_one() {     # run_dir [extra args]
  local run=$1; shift
  [ "$SIM" = "0" ] && return 0
  [ -f "$run/latest.pt" ] || { echo "[sim] $run: no latest.pt, skipping"; return 0; }
  python experiments/sim_eval.py --run "$run" --seeds $SIM_SEEDS --n "$SIM_N" --workers "$SIM_WORKERS" \
      --skip_existing "$@" 2>&1 | tee -a "$LOGS/sim_$(basename "$run").log" | grep "\[sim_eval\]" || true
}

# ---------------------------------------------------------------- stages
stage_setup() {
  python experiments/make_split.py
  python experiments/download_data.py --num all
  python experiments/make_split.py --data_root ./data      # reports any missing demo
}

stage_audit() {
  python experiments/phase_audit.py --sweep --plot 8
  echo "Check experiments/results/phase_timelines_train.png. If you change thresholds, put them in"
  echo "phase_rules: {...} of every cfg/training/serve_bread/phase_adaptive/*.yaml BEFORE training."
}

stage_pilot() {
  # Released checkpoint = the mid-term number (65.6 % both arms on seed 7777)
  [ "$SIM" = "0" ] || python experiments/sim_eval.py --ckpt checkpoints/serve_bread/latest.pt --out "$ROOT/REL_s0_f100" \
      --seeds $SIM_SEEDS --n "$SIM_N" --workers "$SIM_WORKERS" --skip_existing
  echo "B0 0 1.0" | train_many
  offline_one "$ROOT/B0_s0_f100"
  sim_one "$ROOT/B0_s0_f100"
  echo
  echo "Compare B0_s0_f100 with REL_s0_f100 (per-arm / both arms). The released model trained ~600k"
  echo "updates on 60 demos; if B0 is far below it, raise TRAIN_STEPS (e.g. 150000) and re-run the pilot"
  echo "(delete $ROOT/B0_s0_f100 first). Use the SAME TRAIN_STEPS for every later stage."
}

stage_exp1() {
  for c in B0 B2 S G A; do for s in $SEEDS; do echo "$c $s 1.0"; done; done | train_many
  for c in B0 B2 S G A; do for s in $SEEDS; do
    r="$ROOT/${c}_s${s}_f100"
    [ -f "$r/offline/heldout.json" ] || offline_one "$r"
    sim_one "$r"
  done; done
}

stage_exp2() {
  for c in B0 $BEST; do for s in $SEEDS; do for f in 0.25 0.5; do echo "$c $s $f"; done; done; done | train_many
  for c in B0 $BEST; do for s in $SEEDS; do for f in 25 50; do
    r="$ROOT/${c}_s${s}_f${f}"
    [ -f "$r/offline/heldout.json" ] || offline_one "$r"
    sim_one "$r"
  done; done; done
}

stage_exp3() {
  for c in $EXP3_CONDS; do for s in $SEEDS; do
    r="$ROOT/${c}_s${s}_f100"
    sim_one "$r" --phase_source oracle
    sim_one "$r" --corrupt '{"mode": "unknown"}'
    sim_one "$r" --corrupt '{"mode": "random", "p": 0.3}'
    sim_one "$r" --corrupt '{"mode": "delay", "delay_s": 0.9}'
    [ -f "$r/offline/heldout_unknown.json" ] || offline_one "$r" --phase_override unknown
  done; done
  # B0 never reads the phase: re-running it with phase withheld measures the run-to-run (GPU) noise floor
  sim_one "$ROOT/B0_s0_f100" --corrupt '{"mode": "unknown"}'
}

stage_aggregate() { python experiments/aggregate.py; python experiments/inference_cost.py; }

stage_videos() { python experiments/make_videos.py all --best "$BEST" --seed 0 --n_scenes 2; }

case "${1:-}" in
  setup) stage_setup ;;
  audit) stage_audit ;;
  pilot) stage_pilot ;;
  exp1) stage_exp1 ;;
  exp2) stage_exp2 ;;
  exp3) stage_exp3 ;;
  aggregate) stage_aggregate ;;
  videos) stage_videos ;;
  all) stage_exp1; stage_exp2; stage_exp3; stage_aggregate ;;
  *) sed -n '2,32p' "$0"; exit 1 ;;
esac
