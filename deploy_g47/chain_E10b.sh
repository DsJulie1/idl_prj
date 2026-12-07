#!/usr/bin/env bash
# E10b (review comment 6): full single-arm episodes with the from-scratch grasp policy (E10, rl/e10_scratch it040) in the
# residual's window, same benchmark as rel_9k / rl_gate_9k (13 conditions x seeds 9001/9002 x 64, production + V3, --final).
# Usage inside qianqian-idl: [NAME=.. RES=policy.pt] WORKERS=14 ONLY="cond ..." bash /workspace/deploy/chain_E10b.sh
export PROFILE=production SEEDS="9001 9002" FINAL=1
bash /workspace/deploy/eval_single.sh ${NAME:-scratch_9k} /workspace/HumanEgo/checkpoints/serve_bread/latest.pt ${WORKERS:-14} ${N:-64} \
  --set control.grasp_latch=false --set control.use_idle_done=false --set control.should_grasp_method=\"aligned\" \
  --set control.done_threshold=0.8 --set control.g47_settle_close.tol=0.01 \
  --set control.g47_residual.path=\"${RES:-/workspace/rl/e10_scratch/policy_it040.pt}\" --set control.g47_residual.mode=\"mean\" \
  --set control.g47_residual.scratch=true
