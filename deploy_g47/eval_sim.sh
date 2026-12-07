#!/usr/bin/env bash
# Closed-loop sim success rate for a trained checkpoint (dev seeds 7777/8888 only).
# Usage: bash /workspace/deploy/eval_sim.sh runs/serve_bread/HumanEgo/latest.pt [n_scenes]
set -e
cd ${REPO:-/workspace/HumanEgo}
CKPT=$(realpath "$1"); N=${2:-32}
export MUJOCO_GL=egl
python simulation/scripts/build_assets.py >/dev/null 2>&1 || true
for S in 7777 8888; do
  python simulation/scripts/evaluate.py --profile tuned --n $N --seed $S --workers 6 \
    --set "policy.ckpt=\"$CKPT\"" 2>&1 | tee -a /workspace/logs/eval_$(basename $(dirname $CKPT))_$S.log
done
