"""IDL G47: single-arm Table 2 jobs (seed 9002, default condition, right arm), for pact/sim_eval_g47.py with patch_single.
    python make_jobs_single.py --ids released B1 --n 100 > jobs_single_a.json
cells: plain (production + V3 flags), tuned (hand-written grasp routine), resid (plain + right residual run2 it040),
       scratch (plain + the from-scratch grasp policy of E10, rl/e10_scratch it040)."""
import argparse, json
PLAIN = {"grasp_latch": False, "use_idle_done": False, "should_grasp_method": "aligned", "done_threshold": 0.8,
         "g47_settle_close": {"tol": 0.01}}
ap = argparse.ArgumentParser()
ap.add_argument("--ids", nargs="+", default=["released", "B1", "Nuni"]); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--scene", type=int, default=9002); ap.add_argument("--cells", nargs="+", default=["plain", "tuned", "resid"]); ap.add_argument("--tag", default="g47_single")
a = ap.parse_args()
J = []
for i in a.ids:
    for s in ([0] if i == "released" else [0, 1, 2]):
        ck = "released" if i == "released" else f"results/ckpt/{i}_s{s}/model.pt"
        for cell in a.cells:
            prof, ov = ("tuned", {}) if cell == "tuned" else ("production", {"control": dict(PLAIN)})
            if cell == "resid":
                ov["control"]["g47_residual"] = {"path": "/workspace/rl/ck/run2_it040.pt", "mode": "mean"}
            if cell == "scratch":
                ov["control"]["g47_residual"] = {"path": "/workspace/rl/e10_scratch/policy_it040.pt", "mode": "mean", "scratch": True}
            J.append(dict(name=f"{i}__single-{cell}__{a.scene}__s{s}", tag=a.tag, id=i, tseed=s, ckpt=ck, phase="rule", noise=0,
                          profile=prof, overrides=ov, seed=a.scene, n=a.n, final=a.scene >= 9001, mode="single"))
print(json.dumps(J, indent=1))
