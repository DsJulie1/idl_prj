#!/usr/bin/env bash
# Start (or attach to) the persistent qianqian-idl container on cerlab23.
# Usage: ./run.sh            -> interactive shell
#        ./run.sh <cmd...>   -> run a command inside the container
set -e
ROOT=$HOME/qianqian-idl
NAME=qianqian-idl
if ! docker ps --format '{{.Names}}' | grep -qx $NAME; then
  docker rm -f $NAME >/dev/null 2>&1 || true
  docker run -d --name $NAME --gpus all --ipc=host --shm-size=32g \
    -e NVIDIA_DRIVER_CAPABILITIES=all -e MUJOCO_GL=egl \
    -v $ROOT:/workspace -w /workspace/HumanEgo \
    --user $(id -u):$(id -g) -e HOME=/workspace \
    qianqian-idl sleep infinity >/dev/null
fi
if [ $# -eq 0 ]; then exec docker exec -it $NAME bash; else exec docker exec $NAME bash -lc "$*"; fi
