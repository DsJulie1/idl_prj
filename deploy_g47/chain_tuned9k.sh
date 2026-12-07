#!/usr/bin/env bash
# Released policy with the hand-written grasp routine (tuned profile), single arm, 13 conditions x seeds 9001/9002 x 64,
# the same scenes as rel_9k / rl_gate_9k / scratch_9k. Usage inside qianqian-idl: WORKERS=14 ONLY="cond ..." bash chain_tuned9k.sh
export PROFILE=tuned SEEDS="9001 9002" FINAL=1
bash /workspace/deploy/eval_single.sh ${NAME:-tuned_9k} /workspace/HumanEgo/checkpoints/serve_bread/latest.pt ${WORKERS:-14} ${N:-64}
