#!/usr/bin/env bash
# IDL G47 held-out evaluation (inside the container): every held-out object / plate / table look and
# perception perturbation, 32 scenes on seed 7777, with per-episode diag logs for paired comparison.
# Usage: bash /workspace/deploy/heldout_eval.sh NAME CKPT [workers] [n_scenes]
# Writes /workspace/heldout/NAME/<cond>/ep_<seed>.json and /workspace/heldout/NAME/<cond>.log
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); W=${3:-8}; N=${4:-32}; S=7777
export MUJOCO_GL=egl
OUT=/workspace/heldout/$NAME; mkdir -p $OUT
run() {  # cond, then extra evaluate.py args
  local c=$1; shift
  [ -f $OUT/$c.done ] && return
  export G47_DIAG_DIR=$OUT/$c; mkdir -p $G47_DIAG_DIR
  python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers $W \
    --set "policy.ckpt=\"$CKPT\"" "$@" 2>&1 | grep -v ICTPolicy > $OUT/$c.log && touch $OUT/$c.done
}
run bread_baguette  --variation '{"bread_type": "baguette"}'
run plate_board     --variation '{"plate_type": "board"}'
run plate_small     --variation '{"plate_type": "plate_small_white"}'
run bread_brioche   --variation '{"bread_type": "brioche"}'
run bread_bagel     --variation '{"bread_type": "bagel"}'
run plate_large     --variation '{"plate_type": "plate_large_terracotta"}'
run plate_bowl      --variation '{"plate_type": "bowl"}'
run table_look      --variation '{"table_look": ["walnut", "white_laminate", "granite", "gingham", "dark_slate"]}'
run distractors     --variation '{"distractors": {"n": [1, 3]}}' --set 'perception.distractor_confusion.enabled=true'
run masks           --set 'perception.mask_noise.enabled=true'
run depth           --set 'perception.depth_artifacts.enabled=true'
run calib           --set 'perception.calib_error.enabled=true'
run latency         --set 'perception.latency.enabled=true'
echo DONE > $OUT/ALL.done
