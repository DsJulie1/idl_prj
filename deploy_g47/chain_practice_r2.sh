#!/usr/bin/env bash
# cerlab23 host-side: wait for the held-out eval, then practice r2 -> AWR fine-tune -> dev eval -> held-out eval.
L=$HOME/qianqian-idl/logs; H=$HOME/qianqian-idl/heldout
until [ -f $H/base/ALL.done ] && [ -f $H/practice_r1/ALL.done ]; do sleep 120; done
CK=/workspace/HumanEgo/checkpoints/serve_bread/latest.pt
OUT=/workspace/HumanEgo-adaptive/runs/serve_bread/practice_r2_awr
docker exec qianqian-idl bash /workspace/deploy/practice_collect_r2.sh r2_released $CK "111 112 113 114" 32 4 14
docker exec -w /workspace/HumanEgo-adaptive -e PYTHONPATH=/workspace/HumanEgo-adaptive qianqian-idl \
  python -m training.SelfPractice --init_ckpt $CK --practice /workspace/practice/r2_released \
  --out $OUT --steps 4000 --num_workers 12 --weighting awr --tau 1.0 > $L/finetune_practice_r2_awr.log 2>&1
docker exec qianqian-idl bash /workspace/deploy/diag_eval.sh practice_r2_awr $OUT/latest.pt
docker exec qianqian-idl bash /workspace/deploy/heldout_eval.sh practice_r2_awr $OUT/latest.pt 14
echo "$(date +%T) CHAIN_DONE" >> $L/finetune_practice_r2_awr.log
