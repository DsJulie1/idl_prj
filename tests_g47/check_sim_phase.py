"""One closed-loop sim episode with a cue-attention checkpoint; counts the phase ids fed to the policy.
Usage (repo root, in container): python tests_g47/check_sim_phase.py <ckpt> [seed]"""
import collections, json, os, sys
sys.path.insert(0, "simulation")
from humanego_sim.env import load_config
from humanego_sim.runner import EpisodeRunner
import policy as P

seen = collections.Counter()
_orig = P.ICTPolicy.infer
def infer(self, *a, phase_id=None, **k):
    seen[phase_id] += 1
    return _orig(self, *a, phase_id=phase_id, **k)
P.ICTPolicy.infer = infer

ckpt = os.path.abspath(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7777
cfg = load_config(None, {"profile": "tuned", "policy": {"ckpt": ckpt}})
res = EpisodeRunner(cfg).run(seed=seed)
print("success", res.success, {s: v.get("success") for s, v in res.per_side.items()})
print("phase ids fed to policy:", dict(seen))
