"""IDL G47 E1a (review comment 1): jobs for distance-weighted fusion of Nuni's experts, for pact/sim_eval_g47.py
after patch_distw.py. Tuned controller (her setting), two arms.

  dev   : choose the weighting on development seeds only (7777, 8888; 50 scenes each), Nuni seed 0
          python make_jobs_distw.py --stage dev > jobs_distw_dev.json
  final : the chosen config on the held-out seed 9002, Nuni seeds 0-2 (uniform Nuni on 9002 = E0's tuned cells)
          python make_jobs_distw.py --stage final --cfg L5 > jobs_distw_9002.json
"""
import argparse, json

CFGS = {"uni": None,                                                   # Nuni as trained (uniform average)
        "L3": {"tau": 0.03, "beta": 2.0}, "L5": {"tau": 0.05, "beta": 2.0}, "L10": {"tau": 0.10, "beta": 2.0},
        "G5": {"tau": 0.05, "beta": 2.0, "grasp_aware": True}}

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "final"], required=True)
ap.add_argument("--cfg", nargs="+", default=None)
ap.add_argument("--n", type=int, default=None)
a = ap.parse_args()
J = []
if a.stage == "dev":
    plan = [(c, s, sc, a.n or 50) for c in (a.cfg or list(CFGS)) for s in [0] for sc in (7777, 8888)]
else:
    plan = [(c, s, 9002, a.n or 100) for c in a.cfg for s in (0, 1, 2)]
for c, s, sc, n in plan:
    j = dict(name=f"Nuni__tuned-{c}__{sc}__s{s}", tag="g47_distw", id="Nuni", tseed=s, ckpt=f"results/ckpt/Nuni_s{s}/model.pt",
             phase="rule", noise=0, profile="tuned", overrides={}, seed=sc, n=n, final=sc >= 9001)
    if CFGS[c]:
        j["distw"] = CFGS[c]
    J.append(j)
print(json.dumps(J, indent=1))
