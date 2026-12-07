#!/usr/bin/env bash
# IDL G47 self-practice round 2 (inside the container): practice-only scene seeds, each scene rolled out
# REPS times with fresh policy noise (G47_PRACTICE_REP) so returns can be compared within a scene.
# Practice objects: croissant/bun/brioche on default/large-terracotta plate/bowl. Held out for eval only:
# baguette, bagel, board, small plate, table looks, perception perturbations.
# Usage: bash practice_collect_r2.sh NAME CKPT "111 112 ..." [n_per_seed] [reps] [workers]
set -e
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); SEEDS=$3; N=${4:-32}; REPS=${5:-4}; W=${6:-12}
VAR='{"bread_scale":0.12,"bread_yaw":15,"plate_xy":0.03,"table_dz":0.01,"light":{"intensity":0.35,"tint":0.12,"dir_deg":25},"bread_type":["croissant","bun","brioche"],"plate_type":["plate","plate_large_terracotta","bowl"]}'
export MUJOCO_GL=egl G47_PRACTICE_DIR=/workspace/practice/$NAME
mkdir -p $G47_PRACTICE_DIR
for S in $SEEDS; do for R in $(seq 0 $((REPS-1))); do
  G47_PRACTICE_REP=$R python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers $W \
    --variation "$VAR" --set "policy.ckpt=\"$CKPT\"" 2>&1 | grep -v ICTPolicy | grep "\[eval\]" \
    | sed "s/^/seed $S rep $R /" | tee -a /workspace/logs/practice_$NAME.log
done; done
echo DONE >> /workspace/logs/practice_$NAME.log
