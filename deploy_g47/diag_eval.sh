#!/usr/bin/env bash
# IDL G47 diagnostics: sim eval (dev seeds 7777/8888) that also writes per-episode attention/ICT logs.
# Usage (inside the container): bash /workspace/deploy/diag_eval.sh NAME CKPT [n_scenes]
# Writes /workspace/diag/NAME/ep_<seed>.json and /workspace/logs/diag_NAME_<seed>.log
set -e
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); N=${3:-32}
export MUJOCO_GL=egl G47_DIAG_DIR=/workspace/diag/$NAME
mkdir -p $G47_DIAG_DIR
python simulation/scripts/build_assets.py >/dev/null 2>&1 || true
for S in 7777 8888; do
  python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers 6 \
    --set "policy.ckpt=\"$CKPT\"" 2>&1 | grep -v ICTPolicy | tee /workspace/logs/diag_${NAME}_$S.log
done
echo DONE > /workspace/logs/diag_$NAME.done
