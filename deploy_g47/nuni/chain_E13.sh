#!/usr/bin/env bash
# E13 (review comment 1, replaces Q1-Q3 to Miyeon): train her variant N (learned precision-weighted fusion, "ifpoe")
# with her recipe at c0aad6f code (6000 steps, batch 1024, seeds 0-2), then evaluate like Nuni (tuned, two arms,
# 9001 and 9002 x 100). cerlab26 inside qianqian-idl; one heavy job at a time.
cd /workspace/nuni/g47_nuni; export HUMANEGO=/workspace/HumanEgo-adaptive MUJOCO_GL=egl
[ -f data/FETCH.done ] || { python -m pact.fetch_data json > logs/fetch_json.log 2>&1 && touch data/FETCH.done; }
[ -f data/FETCH.done ] || { echo "fetch failed"; exit 1; }
for s in 0 1 2; do
  [ -f results/ckpt/N_s$s/model.pt ] || python -m pact.train --id N --seed $s --steps 6000 --bs 1024 > logs/train_N_s$s.log 2>&1
done
python3 - <<'PY'
import json
J = [dict(name=f"N__tuned__{sc}__s{s}", tag="g47_e13", id="N", tseed=s, ckpt=f"results/ckpt/N_s{s}/model.pt", phase="rule",
          noise=0, profile="tuned", overrides={}, seed=sc, n=100, final=True) for sc in (9001, 9002) for s in (0, 1, 2)]
json.dump(J, open("jobs_e13.json", "w"), indent=1)
PY
python -m pact.sim_eval_g47 --jobs jobs_e13.json --out results/e13 --workers 12 --gpus 1 > logs/e13_eval.log 2>&1
echo E13_DONE >> logs/e13_eval.log
