"""IDL G47: jobs for Nuni in Table 2 (two arms, 100 scenes, 3 training seeds), for pact/sim_eval_g47.py.

    python make_jobs_g47.py --scene 9002 --res_right RL/run2/policy_it040.pt --res_left RL/left1/policy_it040.pt > jobs.json
cells: tuned  = her setting (reproduces Table 3, 64.0 on 9002)
       plain  = production controller with the flags of our released-policy runs (Table 2 "Plain")
       resid  = plain + our residual grasp policy, separate left-arm network (Table 2 "+ residual")
PLAIN and the residual match deploy/chain_relP.sh (released 22.0) and chain_left.sh (released 30.0).
"""
import argparse, json

PLAIN = {"grasp_latch": False, "use_idle_done": False, "should_grasp_method": "aligned", "done_threshold": 0.8,
         "g47_settle_close": {"tol": 0.01}}          # V3 flags from tests_g47/rl_train.py

ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, default=9002)
ap.add_argument("--ids", nargs="+", default=["Nuni"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--cells", nargs="+", default=["tuned", "plain", "resid"])
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--res_right"); ap.add_argument("--res_left")
ap.add_argument("--ckpt_dir", default="results/ckpt")
a = ap.parse_args()
J = []
for i in a.ids:
    for s in ([0] if i == "released" else a.seeds):
        ck = "released" if i == "released" else f"{a.ckpt_dir}/{i}_s{s}/model.pt"
        for cell in a.cells:
            ov, prof = {}, "tuned"
            if cell in ("plain", "resid"):
                prof, ov = "production", {"control": dict(PLAIN)}
            if cell == "resid":
                assert a.res_right and a.res_left, "--res_right/--res_left"
                ov["control"]["g47_residual"] = {"path": a.res_right, "path_left": a.res_left, "mode": "mean"}   # as chain_left.sh (released 30.0)
            J.append(dict(name=f"{i}__{cell}__{a.scene}__s{s}", tag="g47", id=i, tseed=s, ckpt=ck, phase="rule", noise=0,
                          profile=prof, overrides=ov, seed=a.scene, n=a.n, final=a.scene >= 9001))
print(json.dumps(J, indent=1))
