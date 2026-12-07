#!/usr/bin/env bash
# E10c (review comment 6): second training seed of the from-scratch grasp policy, same recipe as E10 but with the
# residual's seed-2 settings (torch seed 1, practice scenes 70000+), then the 13-condition benchmark for its share of
# conditions (the other share runs on cerlab23 once the checkpoint is copied there).
cd /workspace/HumanEgo-adaptive; export MUJOCO_GL=egl
OUT=/workspace/rl/e10c_scratch
[ -f $OUT/policy_it040.pt ] || python tests_g47/rl_train.py --out $OUT --scratch --act_cost 0 --iters 40 --seed 1 --seed_base 70000 > /workspace/rl/e10c_scratch.log 2>&1
[ -f $OUT/policy_it040.pt ] || exit 1
NAME=scratch2_9k RES=$OUT/policy_it040.pt WORKERS=14 ONLY="${ONLY:-rec_large rec_bowl rec_board app_table app_light combo}" bash /workspace/deploy/chain_E10b.sh
