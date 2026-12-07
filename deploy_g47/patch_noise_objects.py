"""IDL G47 E12 (review comment 8): perception.g47_pose_noise gains an optional "objects" list (e.g. ["obj1"] = bread
only, ["obj2"] = plate only). Without it every perceived object is perturbed, exactly as before.
Run from the HumanEgo-adaptive root: python3 patch_noise_objects.py  (idempotent; keeps runner.py.bak_e12)"""
import pathlib, shutil
p = pathlib.Path("simulation/humanego_sim/runner.py"); s = p.read_text()
TAG = "# IDL G47 E12 objects filter"
if TAG in s:
    print("already patched"); raise SystemExit
shutil.copy(p, p.with_name("runner.py.bak_e12"))
a = "            for k in sorted(so.objs_meta):\n                th, sg ="
assert s.count(a) == 1, s.count(a)
s = s.replace(a, "            for k in sorted(so.objs_meta):\n"
                 f"                if pn.get(\"objects\") and k not in pn[\"objects\"]:   {TAG}\n"
                 "                    continue\n                th, sg =")
p.write_text(s); print("patched")
