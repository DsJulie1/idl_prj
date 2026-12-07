#!/usr/bin/env bash
# Keep a copy of every saved checkpoint of run $1, and at time $2 (e.g. 20:10) sim-eval the newest copy.
# Host-side (outside docker). Usage: nohup bash snapshot_and_eval.sh CueAttnA_task_phase 20:10 &
RUN=$1; AT=$2; N=${3:-32}
D=$HOME/qianqian-idl/HumanEgo-adaptive/runs/serve_bread/$RUN
DEADLINE=$(date -d "$AT" +%s)
last=""
while :; do
  if [ -f $D/latest.pt ]; then
    m=$(stat -c %Y $D/latest.pt)
    if [ "$m" != "$last" ] && [ $(( $(date +%s) - m )) -gt 20 ]; then
      ep=$(ls $D/eval_snapshots | tail -1 | grep -o '[0-9]\+' | sed 's/^0*//'); ep=$(( ep / 5 * 5 ))
      S=${D}_ep$(printf %03d $ep); mkdir -p $S
      cp $D/latest.pt $D/config.json $D/dataset_stats.json $S/ && last=$m && echo "$(date +%T) saved $S"
    fi
  fi
  [ $(date +%s) -ge $DEADLINE ] && [ -n "$last" ] && break
  sleep 30
done
S=$(ls -d ${D}_ep* | sort | tail -1); echo "$(date +%T) eval $S"
docker exec qianqian-idl tmux new-session -d -s eval_$RUN \
  "REPO=/workspace/HumanEgo-adaptive bash /workspace/deploy/eval_sim.sh /workspace/HumanEgo-adaptive/runs/serve_bread/$(basename $S)/latest.pt $N; echo DONE > /workspace/logs/eval_$RUN.done"
