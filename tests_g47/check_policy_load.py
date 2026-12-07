"""Strict-load checkpoints with the current ICTPolicy. Usage: python tests_g47/check_policy_load.py ckpt [ckpt ...]"""
import sys
sys.path.insert(0, "."); sys.path.insert(0, "inference")
from policy import ICTPolicy
for c in sys.argv[1:]:
    p = ICTPolicy({"ckpt": c}, device="cuda")
    print("OK", c, "| cue_attn", p.use_cue_attn, "| uses_phase", p.uses_phase)
