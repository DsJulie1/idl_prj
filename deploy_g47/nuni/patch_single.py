"""IDL G47: opt-in single-arm jobs for pact/sim_eval_g47.py (our copy of Miyeon's evaluator).
A job with "mode": "single" samples single-arm scenes and runs the simulator in single mode (right arm only),
exactly as simulation/scripts/evaluate.py --mode single; jobs without "mode" run two arms as before.
Run from g47_nuni:  python3 patch_single.py   (idempotent; keeps pact/sim_eval_g47.py.bak_single)"""
import pathlib, shutil
TAG = "# IDL G47 single"
p = pathlib.Path("pact/sim_eval_g47.py"); s = p.read_text()
if TAG in s:
    print("already patched"); raise SystemExit
shutil.copy(p, p.with_name("sim_eval_g47.py.bak_single"))
rep = [
    ('        ov = deep_update(ov, j.get("overrides", {}))   # IDL G47 (ours)\n',
     '        ov = deep_update(ov, j.get("overrides", {}))   # IDL G47 (ours)\n'
     f'        if j.get("mode"):                                  {TAG}: single-arm jobs\n'
     '            ov["mode"] = j["mode"]\n'),
    ('        scs = [sample_scene(rng, "bimanual", 1.0) for _ in range(j["n"])]     # identical to humanego_sim.evaluate\n',
     f'        scs = [sample_scene(rng, j.get("mode", "bimanual"), 1.0) for _ in range(j["n"])]     # identical to humanego_sim.evaluate  {TAG}\n'),
]
for a, b in rep:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
p.write_text(s); print("patched")
