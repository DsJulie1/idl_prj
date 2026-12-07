#!/usr/bin/env bash
# Run inside the qianqian-idl container.
# Usage: REPO=/workspace/HumanEgo-adaptive bash /workspace/deploy/train.sh <job> [extra trainer flags]
# job = YAML in cfg/training/serve_bread/ (HumanEgo = released baseline; CueAttnA_task_phase = proposal A; CueAttn_content = content-driven)
set -e
cd ${REPO:-/workspace/HumanEgo}
JOB=${1:-HumanEgo}; shift || true
mkdir -p /workspace/logs
python -m training.FlowMatchingTrainer --task serve_bread --use_cfg --job "$JOB" "$@" \
  2>&1 | tee -a /workspace/logs/train_${JOB}.log
