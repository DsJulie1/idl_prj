#!/usr/bin/env bash
# cerlab26 host-side: when Recov_hist finishes, train Control_plain (released recipe, our code) + snapshot evals.
L=$HOME/qianqian-idl/logs
until ! docker exec qianqian-idl tmux has-session -t recov_hist 2>/dev/null; do sleep 60; done
docker exec qianqian-idl tmux new-session -d -s control "REPO=/workspace/HumanEgo-adaptive bash /workspace/deploy/train.sh Control_plain --num_workers 12"
echo "$(date +%T) Control_plain started" >> $L/setup.log
cd $HOME/qianqian-idl/deploy && bash chain_snap_eval.sh Control_plain 100 200 300 400
