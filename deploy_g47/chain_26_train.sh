#!/usr/bin/env bash
# cerlab26 host-side: wait for the data download, then start the history-only ablation.
L=$HOME/qianqian-idl/logs
until grep -q SETUP_DONE $L/setup.log 2>/dev/null; do sleep 60; done
grep -q "^DONE" $L/download.log || { echo "$(date +%T) download incomplete" >> $L/setup.log; exit 1; }
docker exec qianqian-idl tmux new-session -d -s recov_hist "REPO=/workspace/HumanEgo-adaptive bash /workspace/deploy/train.sh Recov_hist --num_workers 12"
echo "$(date +%T) Recov_hist training started" >> $L/setup.log
