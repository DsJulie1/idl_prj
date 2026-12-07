#!/usr/bin/env bash
# Review comment 5, cerlab26 (inside the qianqian-idl container).
# E6: released policy, no residual, left-arm targets shifted -5 mm in world y (toward the right arm's mirrored grasp
#     offset); plain (V3 flags) and tuned, 9001/9002 x 100.
# E7: setting A residual config (tuned + right residual mirrored to the left) rerun with orientation logging, 9001/9002 x 100.
cd /workspace/HumanEgo-adaptive; export MUJOCO_GL=egl
CK=/workspace/HumanEgo/checkpoints/serve_bread/latest.pt
V3=(--set control.grasp_latch=false --set control.use_idle_done=false --set 'control.should_grasp_method="aligned"' --set control.done_threshold=0.8 --set control.g47_settle_close.tol=0.01)
OFF=(--set "control.g47_left_offset_w=[0.0,-0.005,0.0]")
run() { OUT=$1; shift; [ -f $OUT.done ] && return; mkdir -p $OUT
  G47_DIAG_DIR=$OUT python simulation/scripts/evaluate.py --n 100 --final --workers 14 --set "policy.ckpt=\"$CK\"" "$@" 2>&1 | grep -v ICTPolicy > $OUT.log && touch $OUT.done; }
for S in 9001 9002; do run /workspace/E6/plain/$S --profile production --seed $S "${V3[@]}" "${OFF[@]}"; done
for S in 9001 9002; do run /workspace/E6/tuned/$S --profile tuned --seed $S "${OFF[@]}"; done
for S in 9001 9002; do run /workspace/E7/res/$S --profile tuned --seed $S --set control.g47_log_orient=true \
  --set 'control.g47_residual={"path": "/workspace/rl/ck/run2_it040.pt", "mode": "mean"}'; done
mkdir -p /workspace/E7; echo E6E7_DONE > /workspace/E7/ALL.done
