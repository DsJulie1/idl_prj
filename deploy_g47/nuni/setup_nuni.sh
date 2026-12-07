#!/bin/bash
# IDL G47: deploy Miyeon's Nuni code (idl_prj branch kmy/nuni, pinned commit) next to our code, without touching it.
# Run on the Mac:  bash deploy/nuni/setup_nuni.sh yqq-cerlab23
# - our code (~/qianqian-idl/HumanEgo-adaptive) and rl/ are only backed up and imported read-only;
# - her code goes to ~/qianqian-idl/nuni/g47_nuni (her files unchanged) plus one patched copy of her evaluator,
#   pact/sim_eval_g47.py, that also deep-merges a job's "overrides" into the simulator config
#   (needed for the plain controller and our residual).
set -euo pipefail
H=${1:?host}; C=${NUNI_COMMIT:-10fec8e}   # 10fec8e = c0aad6f code + Nuni_s{0,1,2} checkpoints
cd "$(dirname "$0")/../../idl_prj"
git fetch -q origin kmy/nuni
git cat-file -e "$C^{commit}"
TMP=$(mktemp -d); git archive "$C" g47_nuni | tar -x -C "$TMP"
STAMP=$(date +%Y%m%d_%H%M)
ssh "$H" "set -e; cd ~/qianqian-idl; mkdir -p backup nuni
  { find HumanEgo-adaptive \( -path '*/.git' -o -path '*/__pycache__' -o -path '*/runs' -o -path '*/docs' \) -prune -o -type f \( -name '*.py' -o -name '*.json' -o -name '*.yaml' -o -name '*.sh' -o -name '*.md' \) -size -2M -print; ls -d rl/ck/*.pt rl/*/policy_it040.pt deploy/*.sh 2>/dev/null || true; } > backup/list_$STAMP.txt
  tar czf backup/ours_code_$STAMP.tgz -T backup/list_$STAMP.txt
  test ! -e nuni/g47_nuni || mv nuni/g47_nuni nuni/g47_nuni_old_$STAMP"
rsync -a "$TMP/g47_nuni" "$H:qianqian-idl/nuni/"
echo "$C" | ssh "$H" "cat > ~/qianqian-idl/nuni/g47_nuni/COMMIT"
ssh "$H" 'cd ~/qianqian-idl/nuni/g47_nuni && python3 - <<PY
s = open("pact/sim_eval.py").read()
a = "        ov = {\"profile\": j[\"profile\"]}\n"
assert s.count(a) == 1
s = s.replace(a, a + "        from humanego_sim.env import deep_update\n        ov = deep_update(ov, j.get(\"overrides\", {}))   # IDL G47 (ours)\n")
b = "if W[\"env\"].get(\"k\") != j[\"profile\"]:"
assert s.count(b) == 1
s = s.replace(b, "if W[\"env\"].get(\"k\") != json.dumps(ov, sort_keys=True):").replace(
    "W[\"env\"] = {\"k\": j[\"profile\"], \"e\": ServeBreadSim(cfg)}", "W[\"env\"] = {\"k\": json.dumps(ov, sort_keys=True), \"e\": ServeBreadSim(cfg)}")
c = "        def infer(self, x_rgb, x_ict, mask, anchor_uv=None):"
assert s.count(c) == 1
s = s.replace(c, "        def infer(self, x_rgb, x_ict, mask, anchor_uv=None, phase_id=None, **_kw):   # IDL G47 (ours): our runner passes phase_id/history kwargs; Nuni ignores them")
open("pact/sim_eval_g47.py", "w").write(s)
PY
ls pact; ls ~/qianqian-idl/backup | tail -2'
rm -rf "$TMP"
