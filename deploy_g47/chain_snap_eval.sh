#!/usr/bin/env bash
# host-side: copy latest.pt of RUN when it reaches each epoch in EPOCHS, then diag-eval that copy.
# Usage: bash chain_snap_eval.sh RUN "100 200 300 400"
RUN=$1; EPOCHS=$2; L=$HOME/qianqian-idl/logs
R=$HOME/qianqian-idl/HumanEgo-adaptive/runs/serve_bread
for E in $EPOCHS; do
  until python3 -c "import torch" 2>/dev/null || true; [ -f $R/$RUN/latest.pt ] && \
     docker exec qianqian-idl python -c "import torch,sys; sys.exit(0 if torch.load('/workspace/HumanEgo-adaptive/runs/serve_bread/$RUN/latest.pt',map_location='cpu',weights_only=False)['epoch']>=$E else 1)" 2>/dev/null; do sleep 120; done
  D=$R/${RUN}_ep$(printf %03d $E); mkdir -p $D
  cp $R/$RUN/latest.pt $R/$RUN/config.json $R/$RUN/dataset_stats.json $D/
  echo "$(date +%T) snapshot $D" >> $L/snap_$RUN.log
  docker exec qianqian-idl bash /workspace/deploy/diag_eval.sh ${RUN}_ep$(printf %03d $E) /workspace/HumanEgo-adaptive/runs/serve_bread/$(basename $D)/latest.pt
  echo "$(date +%T) evaluated $D" >> $L/snap_$RUN.log
done
