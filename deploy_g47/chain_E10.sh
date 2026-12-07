#!/usr/bin/env bash
# E10 (review comment 6), cerlab26 inside qianqian-idl, after E13 (one heavy job per GPU).
# Train a grasp policy from scratch in the residual's window (patch_e10_scratch.py): same PPO recipe, 40 iterations x
# 112 episodes = 4,480 practice grasps on the same practice scenes as run2 (seeds 50000+), right arm, no action cost.
# Then deterministic lift rate (112 episodes each) for frozen policy / residual run2 it040 / scratch it040 on held-out
# practice scenes (seeds 95000+, croissant/bun/brioche +-20 %), bagel and baguette.
cd /workspace/HumanEgo-adaptive; export MUJOCO_GL=egl
until grep -q E13_DONE /workspace/nuni/g47_nuni/logs/e13_eval.log 2>/dev/null; do sleep 60; done
OUT=/workspace/rl/e10_scratch
[ -f $OUT/policy_it040.pt ] || python tests_g47/rl_train.py --out $OUT --scratch --act_cost 0 --iters 40 --seed 0 > /workspace/rl/e10_scratch.log 2>&1
PR='{"bread_type": ["croissant", "bun", "brioche"], "bread_scale": 0.2}'
for set in "practice|$PR" 'bagel|{"bread_type": ["bagel"]}' 'baguette|{"bread_type": ["baguette"]}'; do
  name=${set%%|*}; var=${set#*|}
  for pol in frozen residual scratch; do
    E=/workspace/rl/e10_eval/$name/$pol; [ -f $E/log.jsonl ] && continue
    case $pol in
      frozen)   X=(--mode zero) ;;
      residual) X=(--mode mean --init /workspace/rl/ck/run2_it040.pt) ;;
      scratch)  X=(--mode mean --init $OUT/policy_it040.pt --scratch) ;;
    esac
    python tests_g47/rl_train.py --out $E --iters 1 --eps 112 --seed_base 95000 --variation "$var" "${X[@]}" > $E.log 2>&1
  done
done
echo E10_DONE > /workspace/rl/e10_eval/ALL.done
