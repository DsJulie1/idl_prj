#!/usr/bin/env bash
# cerlab23 host-side: practice r1 -> fine-tune -> paired dev eval (+ diag logs) of the fine-tuned policy.
L=$HOME/qianqian-idl/logs
until grep -q "^DONE" $L/practice_r1_released.log 2>/dev/null; do sleep 60; done
docker exec -w /workspace/HumanEgo-adaptive -e PYTHONPATH=/workspace/HumanEgo-adaptive qianqian-idl \
  python -m training.SelfPractice --init_ckpt /workspace/HumanEgo/checkpoints/serve_bread/latest.pt \
  --practice /workspace/practice/r1_released --out /workspace/HumanEgo-adaptive/runs/serve_bread/practice_r1 \
  --steps 4000 --num_workers 12 > $L/finetune_practice_r1.log 2>&1
docker exec qianqian-idl bash /workspace/deploy/diag_eval.sh practice_r1 /workspace/HumanEgo-adaptive/runs/serve_bread/practice_r1/latest.pt
echo "$(date +%T) CHAIN_DONE" >> $L/finetune_practice_r1.log
