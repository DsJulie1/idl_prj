# IDL G47 deployment and experiment scripts

Scripts we ran on the lab GPU servers (inside the `qianqian-idl` container, repo mounted at `/workspace/HumanEgo-adaptive`).

- `eval_single.sh`: single-arm 13-condition benchmark (seeds 9001/9002 with `FINAL=1`).
- `chain_*.sh`: experiment chains. Review follow-ups: `chain_E6E7.sh` (left-arm offset, orientation logging),
  `chain_E10*.sh` (grasp policy from scratch: training, 13 conditions, second seed, two arms),
  `chain_tuned9k.sh` (hand-written routine on the 13-condition benchmark).
- `patch_*.py`: the opt-in hooks as applied on the servers; they are already merged into this repo
  (`runner.py`, `g47_residual.py`, `tests_g47/rl_train.py`) and are kept for reference.
- `nuni/`: running Miyeon's Nuni code (`kmy/nuni`) in our simulator: setup, our patches to her evaluator
  (`patch_distw.py` distance weighting, `patch_single.py` single-arm jobs), job makers and chains for E1a, E12-E14.
