#!/usr/bin/env bash
# IDL G47 single-arm generalization benchmark (inside the container). Right arm (paper layout), Trossen tuned profile.
# Usage: [SEEDS="9001 9002" FINAL=1] bash /workspace/deploy/eval_single.sh NAME CKPT [workers] [n_per_seed] [--set k=v ...]
# Writes /workspace/single/NAME/<cond>/ep_<seed>.json (+ <cond>_<seed>.log); finished conditions are skipped.
cd ${REPO:-/workspace/HumanEgo-adaptive}
NAME=$1; CKPT=$(realpath "$2"); W=${3:-12}; N=${4:-64}; shift 4
export MUJOCO_GL=egl
OUT=/workspace/single/$NAME; mkdir -p $OUT
run() {  # cond, variation json
  local c=$1 v=$2
  [ -f $OUT/$c.done ] && return
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $c "* ]]; then return; fi
  export G47_DIAG_DIR=$OUT/$c; mkdir -p $G47_DIAG_DIR
  for S in ${SEEDS:-7777 8888}; do
    python simulation/scripts/evaluate.py --profile ${PROFILE:-tuned} --mode single --n $N --seed $S --workers $W ${FINAL:+--final} \
      --variation "$v" --set "policy.ckpt=\"$CKPT\"" "${EXTRA[@]}" 2>&1 | grep -v ICTPolicy > $OUT/${c}_$S.log || return
  done
  touch $OUT/$c.done
}
EXTRA=("$@")
L='{"intensity": 0.35, "tint": 0.12, "dir_deg": 25}'
T='["walnut", "white_laminate", "granite", "gingham", "dark_slate"]'
# A. in-distribution
run id_default   '{}'
run id_nuisance  '{"bread_scale": 0.12, "bread_yaw": 15, "plate_xy": 0.03, "table_dz": 0.01}'
# B. novel breads
run obj_bun      '{"bread_type": "bun"}'
run obj_brioche  '{"bread_type": "brioche"}'
run obj_bagel    '{"bread_type": "bagel"}'
run obj_baguette '{"bread_type": "baguette"}'
# C. novel receptacles
run rec_small    '{"plate_type": "plate_small_white"}'
run rec_large    '{"plate_type": "plate_large_terracotta"}'
run rec_bowl     '{"plate_type": "bowl"}'
run rec_board    '{"plate_type": "board"}'
# D. novel appearance
run app_table    "{\"table_look\": $T}"
run app_light    "{\"light\": $L}"
# E. compositional: everything held out at once, drawn per scene
run combo        "{\"bread_type\": [\"bun\", \"brioche\", \"bagel\", \"baguette\"], \"plate_type\": [\"plate_small_white\", \"plate_large_terracotta\", \"bowl\", \"board\"], \"table_look\": $T, \"light\": $L, \"bread_scale\": 0.12, \"bread_yaw\": 15}"
touch $OUT/ALL.done
