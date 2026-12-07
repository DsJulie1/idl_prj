#!/usr/bin/env bash
# E14 (review comments 11 and 8): train the matched token-only control B1 with Miyeon's recipe (multi-task, same data
# and batch as Nuni, 6000 steps, bs 1024, seeds 0-2), then evaluate on 9002 x 100, two arms:
#   tuned (clean)  -> reproduces her 46.0 and pairs with Nuni's 66.0
#   plain          -> does Nuni's +18 over token-only hold without the grasp routine? (Nuni plain 18.7)
#   tuned + L1     -> our 1 cm / 5 deg horizontal pose noise, as E12 (Nuni 66.0 -> 52.0)
# Training and tuned/plain on cerlab26; L1 needs the pose-noise hook, which only cerlab23's runner has:
#   cerlab26: bash chain_E14.sh            cerlab23 (after copying the 3 checkpoints): CELLS=L1 TRAIN=0 bash chain_E14.sh
cd /workspace/nuni/g47_nuni; export HUMANEGO=/workspace/HumanEgo-adaptive MUJOCO_GL=egl
CELLS=${CELLS:-tuned plain}
if [ "${TRAIN:-1}" = 1 ]; then
[ -f data/FETCH.done ] || { echo "data missing"; exit 1; }
for s in 0 1 2; do
  [ -f results/ckpt/B1_s$s/model.pt ] || python -m pact.train --id B1 --seed $s --steps 6000 --bs 1024 > logs/train_B1_s$s.log 2>&1
done
fi
CELLS="$CELLS" python3 - <<'PY'
import os
import json
PLAIN = {"grasp_latch": False, "use_idle_done": False, "should_grasp_method": "aligned", "done_threshold": 0.8,
         "g47_settle_close": {"tol": 0.01}}
L1 = {"perception": {"g47_pose_noise": {"enabled": True, "trans_m": 0.01, "rot_deg": 5.0}}}
J = []
for s in (0, 1, 2):
    for cell, prof, ov in (("tuned", "tuned", {}), ("plain", "production", {"control": dict(PLAIN)}), ("L1", "tuned", L1)):
        if cell not in os.environ["CELLS"].split(): continue
        J.append(dict(name=f"B1__{cell}__9002__s{s}", tag="g47_e14", id="B1", tseed=s, ckpt=f"results/ckpt/B1_s{s}/model.pt",
                      phase="rule", noise=0, profile=prof, overrides=ov, seed=9002, n=100, final=True))
json.dump(J, open("jobs_e14_%s.json" % os.environ["CELLS"].replace(" ", "_"), "w"), indent=1)
PY
python -m pact.sim_eval_g47 --jobs jobs_e14_${CELLS// /_}.json --out results/e14 --workers 12 --gpus 1 > logs/e14_eval_${CELLS// /_}.log 2>&1
echo E14_DONE >> logs/e14_eval_${CELLS// /_}.log
