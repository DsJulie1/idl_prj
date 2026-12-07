#!/usr/bin/env bash
# cerlab26 host-side: after the Recov_hist ep400 snapshot eval, run base (this machine's torch) and N=8 chunk selection.
L=$HOME/qianqian-idl/logs
until [ -f $L/diag_Recov_hist_ep400.done ]; do sleep 120; done
CK=/workspace/HumanEgo/checkpoints/serve_bread/latest.pt
docker exec -d qianqian-idl bash -c "bash /workspace/deploy/g47_eval.sh base26 $CK 8 32"
docker exec qianqian-idl bash -c "bash /workspace/deploy/g47_eval.sh sel8 $CK 8 32 --set policy.g47_n_samples=8"
