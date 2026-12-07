#!/usr/bin/env bash
# Like g47_eval.sh but with a scene variation. Usage: g47_eval_var.sh NAME CKPT WORKERS N 'VARIATION_JSON' [--set ...]
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); W=$3; N=$4; VAR=$5; shift 5
export MUJOCO_GL=egl G47_DIAG_DIR=/workspace/diag/$NAME
mkdir -p $G47_DIAG_DIR
for S in 7777 8888; do
  python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers $W --variation "$VAR" \
    --set "policy.ckpt=\"$CKPT\"" "$@" 2>&1 | grep -v ICTPolicy > /workspace/logs/diag_${NAME}_$S.log
done
echo DONE > /workspace/logs/diag_$NAME.done
