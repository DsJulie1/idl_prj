#!/usr/bin/env bash
# IDL G47 self-practice rollouts (inside the container). Practice scenes use their own seeds
# (PRACTICE_SEEDS, never 7777/8888/9001+) and the practice variation set; the policy samples
# fresh noise per call. Usage: bash practice_collect.sh NAME CKPT "101 102 ..." [n_per_seed] [workers]
set -e
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); SEEDS=$3; N=${4:-64}; W=${5:-12}
VAR='{"bread_scale":0.12,"bread_yaw":15,"plate_xy":0.03,"table_dz":0.01,"light":{"intensity":0.35,"tint":0.12,"dir_deg":25}}'
export MUJOCO_GL=egl G47_PRACTICE_DIR=/workspace/practice/$NAME
mkdir -p $G47_PRACTICE_DIR
for S in $SEEDS; do
  python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers $W --variation "$VAR" \
    --set "policy.ckpt=\"$CKPT\"" 2>&1 | grep -v ICTPolicy | grep "\[eval\]" | sed "s/^/seed $S /" | tee -a /workspace/logs/practice_$NAME.log
done
echo DONE >> /workspace/logs/practice_$NAME.log
