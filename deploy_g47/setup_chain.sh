#!/usr/bin/env bash
# cerlab27 bring-up: wait for image build, start container, smoke test, download data.
L=$HOME/qianqian-idl/logs
until grep -qE "naming to|ERROR" $L/build.log; do sleep 15; done
grep -q ERROR $L/build.log && { echo "$(date +%T) build failed" >> $L/setup.log; exit 1; }
cd $HOME/qianqian-idl/deploy
bash run.sh "python /workspace/deploy/smoke_env.py" >> $L/setup.log 2>&1
docker exec qianqian-idl bash -lc "python /workspace/deploy/download.py" > $L/download.log 2>&1
echo "$(date +%T) SETUP_DONE" >> $L/setup.log
