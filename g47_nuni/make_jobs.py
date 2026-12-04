"""Write a sim_eval job list for Nuni and its comparison runs.

    python make_jobs.py --scene 9001 --ids Nuni B0 B1 released > jobs.json
Checkpoints are expected at results/ckpt/<name>/model.pt (train.py's default output).
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, default=9001, help="9001 = official reserved scene set")
ap.add_argument("--ids", nargs="+", default=["Nuni", "B0", "B1", "released"], help="also B0raw")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--n", type=int, default=100, help="scenes per run")
a = ap.parse_args()
J = []
for i in a.ids:
    for s in ([0] if i == "released" else a.seeds):
        ck = "released" if i == "released" else f"results/ckpt/{i}{'_serve_bread' if i in ('B0', 'B0raw') else ''}_s{s}/model.pt"
        for nz in (0, 1):
            J.append(dict(name=f"{i}__{'noise' if nz else 'clean'}__{a.scene}__s{s}", tag="nuni", id=i, tseed=s, ckpt=ck,
                          phase="rule", noise=nz, profile="tuned", seed=a.scene, n=a.n, final=True))
print(json.dumps(J, indent=1))
