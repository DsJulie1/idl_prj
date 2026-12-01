#!/usr/bin/env bash
# =============================================================================
# Whole pipeline in one go: setup -> audit -> pilot -> exp1 -> exp2 -> exp3 -> aggregate -> videos.
# Run from the repo root inside `screen`, with the venv active:
#
#   screen -S exp
#   cd /data/Rachit/idl_prj && source .venv/bin/activate
#   bash experiments/run_all.sh 2>&1 | tee -a experiments/run_all.log
#   (detach: Ctrl-a d   reattach: screen -r exp)
#
# Safe to re-run after a crash or reboot: finished downloads, trainings and sim evaluations are skipped,
# an interrupted training resumes from latest.pt.
#
# Knobs (environment variables, defaults below):
#   GPU               CUDA device to use (default 1)
#   TRAIN_STEPS       updates per training run, the same for all 27 runs (default 80000)
#   PILOT_MAX_GAP     stop after the pilot if B0's per-arm success is more than this below the released
#                     checkpoint's (default 0.25 = 25 points): the budget is then too small; raise TRAIN_STEPS,
#                     delete runs/serve_bread/phase_adaptive/B0_s0_f100 and re-run. Set to 1 to never stop.
#   BEST              force the exp2 encoder (G or A); default = the better of G / A in exp1
#   START_AT          skip earlier stages, e.g. START_AT=exp2
# Worker counts are set for a 32-core box; override WORKERS / PAR_TRAIN / SIM_WORKERS if needed.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

export GPU=${GPU:-1}
export CUDA_VISIBLE_DEVICES=$GPU
export TRAIN_STEPS=${TRAIN_STEPS:-80000}
export WORKERS=${WORKERS:-12} PAR_TRAIN=${PAR_TRAIN:-2} SIM_WORKERS=${SIM_WORKERS:-16}
export MUJOCO_GL=egl PYTHONIOENCODING=utf-8
PILOT_MAX_GAP=${PILOT_MAX_GAP:-0.25}
START_AT=${START_AT:-setup}
ROOT=runs/serve_bread/phase_adaptive
STAGES=(setup audit pilot exp1 exp2 exp3 aggregate videos)

log() { echo "[run_all $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ---------------------------------------------------------------- preflight
log "GPU=$GPU TRAIN_STEPS=$TRAIN_STEPS WORKERS=$WORKERS PAR_TRAIN=$PAR_TRAIN SIM_WORKERS=$SIM_WORKERS"
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, '->', torch.cuda.get_device_name(0))" \
  || { log "torch cannot see GPU $GPU (is the venv active?)"; exit 1; }
# render on the same GPU as compute if EGL allows it, otherwise let MuJoCo pick
egl_test='import mujoco; mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 64, 64)'
if MUJOCO_EGL_DEVICE_ID=$GPU python -c "$egl_test" 2>/dev/null; then
  export MUJOCO_EGL_DEVICE_ID=$GPU; log "EGL rendering on device $GPU"
elif python -c "$egl_test"; then
  unset MUJOCO_EGL_DEVICE_ID; log "EGL rendering on MuJoCo's default device"
else
  log "headless rendering (EGL) does not work: cannot run the simulator"; exit 1
fi
[ "$(head -c 200 experiments/run_experiments.sh | tr -d -c '\r' | wc -c)" = "0" ] \
  || { log "experiments/run_experiments.sh has Windows line endings: run  sed -i 's/\r\$//' experiments/*.sh"; exit 1; }

# ---------------------------------------------------------------- helpers
run_stage() {   # stage [VAR=value ...]
  local st=$1; shift
  log "===== $st: start"
  local t0=$SECONDS
  if env "$@" bash experiments/run_experiments.sh "$st"; then
    log "===== $st: done in $(( (SECONDS - t0) / 60 )) min"
  else
    log "===== $st: FAILED (see $ROOT/_logs/). Fix it and re-run this script; finished work is kept."
    exit 1
  fi
}

# per-arm success pooled over scene seeds (and training seeds); prints "<rate> <arms>"
arm_rate() {
  python - "$@" <<'EOF'
import glob, json, sys
k = n = 0
for run in sys.argv[1:]:
    for f in glob.glob(f"{run}/sim/rules_seed*.json"):
        for r in json.load(open(f))["results"]:
            for v in (r.get("per_side") or {}).values():
                n += 1
                k += bool(v.get("success"))
print(f"{k / n:.4f} {n}" if n else "nan 0")
EOF
}

pilot_check() {
  read -r rel nrel < <(arm_rate "$ROOT/REL_s0_f100")
  read -r b0 nb0 < <(arm_rate "$ROOT/B0_s0_f100")
  log "pilot: per-arm success  REL $rel ($nrel arms)  |  B0 $b0 ($nb0 arms)  at TRAIN_STEPS=$TRAIN_STEPS"
  if python -c "import sys; r, b, g = map(float, sys.argv[1:]); sys.exit(0 if b == b and r == r and r - b > g else 1)" "$rel" "$b0" "$PILOT_MAX_GAP"; then
    log "B0 is more than $PILOT_MAX_GAP below REL: the update budget is too small for a fair study."
    log "Raise it, e.g.:  rm -rf $ROOT/B0_s0_f100 && TRAIN_STEPS=150000 bash experiments/run_all.sh"
    log "(or accept the gap: PILOT_MAX_GAP=1 START_AT=exp1 bash experiments/run_all.sh with the SAME TRAIN_STEPS)"
    exit 2
  fi
}

pick_best() {
  if [ -n "${BEST:-}" ]; then log "BEST=$BEST (forced)"; return; fi
  read -r g ng < <(arm_rate $ROOT/G_s*_f100)
  read -r a na < <(arm_rate $ROOT/A_s*_f100)
  BEST=$(python -c "import sys; g, a = map(float, sys.argv[1:]); print('A' if a == a and (g != g or a > g) else 'G')" "$g" "$a")
  export BEST
  log "exp1 per-arm success: G $g ($ng arms), A $a ($na arms) -> BEST=$BEST for exp2 / videos"
}

# ---------------------------------------------------------------- pipeline
started=0
for st in "${STAGES[@]}"; do
  [ "$st" = "$START_AT" ] && started=1
  [ $started = 1 ] || { log "skip $st (START_AT=$START_AT)"; continue; }
  case $st in
    pilot) run_stage pilot; pilot_check ;;
    exp2|videos) pick_best; run_stage "$st" BEST="$BEST" ;;
    *) run_stage "$st" ;;
  esac
done
log "ALL DONE. Tables/figures: experiments/results/   videos: experiments/videos/"
