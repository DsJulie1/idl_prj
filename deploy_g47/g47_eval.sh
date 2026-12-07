#!/usr/bin/env bash
# IDL G47 paired dev eval with diag logs and optional overrides (inside the container).
# Usage: bash /workspace/deploy/g47_eval.sh NAME CKPT [workers] [n_scenes] [--set k=v ...]
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); W=${3:-8}; N=${4:-32}; shift 4
export MUJOCO_GL=egl G47_DIAG_DIR=/workspace/diag/$NAME
mkdir -p $G47_DIAG_DIR
for S in 7777 8888; do
  python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers $W \
    --set "policy.ckpt=\"$CKPT\"" "$@" 2>&1 | grep -v ICTPolicy > /workspace/logs/diag_${NAME}_$S.log
done
echo DONE > /workspace/logs/diag_$NAME.done
