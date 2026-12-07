#!/usr/bin/env bash
# E12 (review comment 8), cerlab23 inside qianqian-idl: pose-error sweep, tuned controller, seed 9002 x 100, two arms.
# Our perception.g47_pose_noise (horizontal shift trans_m, +-rot_deg yaw, per episode and object; "objects" filter).
# Nuni seeds 0-2 through pact.sim_eval_g47; the released model through simulation/scripts/evaluate.py (same runner).
# Clean references already exist: Nuni = E0 tuned cells; released = settingA/rel; released 1 cm/5 deg = settingA_noise/rel.
export HUMANEGO=/workspace/HumanEgo-adaptive MUJOCO_GL=egl
CK=/workspace/HumanEgo/checkpoints/serve_bread/latest.pt
cd /workspace/nuni/g47_nuni
python3 - <<'PY'
import json
C = {"L1": (0.01, 5.0, None), "L2": (0.02, 10.0, None), "L3": (0.03, 15.0, None),
     "B2": (0.02, 10.0, ["obj1"]), "P2": (0.02, 10.0, ["obj2"])}
J = []
for c, (t, r, o) in C.items():
    pn = {"enabled": True, "trans_m": t, "rot_deg": r}
    if o: pn["objects"] = o
    for s in (0, 1, 2):
        J.append(dict(name=f"Nuni__tuned-{c}__9002__s{s}", tag="g47_e12", id="Nuni", tseed=s, ckpt=f"results/ckpt/Nuni_s{s}/model.pt",
                      phase="rule", noise=0, profile="tuned", overrides={"perception": {"g47_pose_noise": pn}}, seed=9002, n=100, final=True))
json.dump(J, open("jobs_e12.json", "w"), indent=1)
PY
python -m pact.sim_eval_g47 --jobs jobs_e12.json --out results/e12 --workers 14 --gpus 1 > logs_e12_nuni.log 2>&1
echo "nuni done" >> logs_e12_nuni.log
cd /workspace/HumanEgo-adaptive
for c in "L2 0.02 10.0" "L3 0.03 15.0" "B2 0.02 10.0 obj1" "P2 0.02 10.0 obj2"; do
  set -- $c; OUT=/workspace/E12/released/$1/9002; [ -f $OUT.done ] && continue; mkdir -p $OUT
  OBJ=""; [ -n "$4" ] && OBJ=", \"objects\": [\"$4\"]"
  G47_DIAG_DIR=$OUT python simulation/scripts/evaluate.py --profile tuned --n 100 --seed 9002 --final --workers 14 \
    --set "policy.ckpt=\"$CK\"" --set "perception.g47_pose_noise={\"enabled\": true, \"trans_m\": $2, \"rot_deg\": $3$OBJ}" \
    2>&1 | grep -v ICTPolicy > $OUT.log && touch $OUT.done
done
echo E12_DONE > /workspace/E12/ALL.done
