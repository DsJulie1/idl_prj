#!/usr/bin/env bash
# E10d: two-arm from-scratch grasp policy. Train a left-arm scratch policy with the left1 recipe (left arm, two-arm
# practice scenes 60000+, t_max 26 s, 40 x 112) but --scratch and no action cost (as E10), then evaluate two arms on
# seeds 9001/9002 x 100: plain controller (V3 flags) and tuned controller, right = rl/e10_scratch, left = new policy.
# cerlab26 inside qianqian-idl; waits for its share of tuned_9k (one heavy job per GPU).
cd /workspace/HumanEgo-adaptive; export MUJOCO_GL=egl
until [ -f /workspace/single/tuned_9k/ALL.done ]; do sleep 60; done
OUT=/workspace/rl/e10_scratch_left
[ -f $OUT/policy_it040.pt ] || python tests_g47/rl_train.py --out $OUT --arm left --seed_base 60000 --t_max 26 --scratch --act_cost 0 --iters 40 --seed 0 > /workspace/rl/e10_scratch_left.log 2>&1
[ -f $OUT/policy_it040.pt ] || { echo "training failed"; exit 1; }
CK=/workspace/HumanEgo/checkpoints/serve_bread/latest.pt
V3=(--set control.grasp_latch=false --set control.use_idle_done=false --set 'control.should_grasp_method="aligned"' --set control.done_threshold=0.8 --set control.g47_settle_close.tol=0.01)
SC=(--set 'control.g47_residual={"path": "/workspace/rl/e10_scratch/policy_it040.pt", "path_left": "/workspace/rl/e10_scratch_left/policy_it040.pt", "mode": "mean", "scratch": true}')
run() { OUT=$1; shift; [ -f $OUT.done ] && return; mkdir -p $OUT
  G47_DIAG_DIR=$OUT python simulation/scripts/evaluate.py --n 100 --final --workers 14 --set "policy.ckpt=\"$CK\"" "$@" 2>&1 | grep -v ICTPolicy > $OUT.log && touch $OUT.done; }
for S in 9001 9002; do run /workspace/E10d/plain/$S --profile production --seed $S "${V3[@]}" "${SC[@]}"; done
for S in 9001 9002; do run /workspace/E10d/tuned/$S --profile tuned --seed $S "${SC[@]}"; done
echo E10D_DONE > /workspace/E10d/ALL.done
