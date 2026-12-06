# Nuni: interaction-frame experts with uniform fusion (G47)

ICT-only `serve_bread` policy. Highest both-arm success among the ICT-only models we trained, in the official
HumanEgo MuJoCo simulator.

## Method

The policy keeps HumanEgo's flow-matching decoder (D=384, 6 layers, 8 heads, 50-step action chunk, 20-D actions)
and its 29-D ICT tokens `[left hand, right hand, obj1, obj2]`. What changes:

1. **Three frame streams.** The same tokens are re-expressed in three frames and decoded by the same weights:
   - stream 0: the reference frame (all tokens),
   - stream 1: the obj1 frame (hands + obj1; obj2 hidden),
   - stream 2: the obj2 frame (hands + obj2; obj1 hidden).
   The noisy action chunk is moved into each frame, each stream predicts a flow velocity, and the velocities are
   rotated back to the reference frame (`Policy.poe_prep`, `to_frame`, `v_to_ref` in `pact/model.py`).
2. **Uniform fusion.** The three velocities are averaged with equal weights (streams whose object is missing are
   masked out). Variant `ifpoe_uni` in `pact/model.py`.
3. **Loss.** HumanEgo's weighted flow loss on the fused velocity, plus 0.1 x the same weighted loss on each stream.
4. **Multi-task training.** One model on `serve_bread` + `water_flowers`, with a task token.
5. **Label fix.** In the released labels the grasped bread stays at its first pose; we re-attach it to the hand
   from the grasp onward (`phases.relatch`). The simulator moves the bread with the hand, so without this the
   ICT-only policy fails almost always (B0raw: 3.3%, see Baseline).

Recordings 000-004 of each task are held out; everything else is used for training.

| id | model | batch |
|---|---|---|
| **Nuni** | three frame streams, uniform fusion, multi-task | 1024 |
| B0 | HumanEgo ICT-only + label fix, `serve_bread` only | 512 |
| B1 | B0 architecture, multi-task (same data and batch as Nuni) | 1024 |
| released | HumanEgo released checkpoint (vision + ICT) | - |

All: 6000 steps, AdamW, lr 1e-4 x sqrt(batch/32), cosine schedule, EMA, bf16, 3 training seeds (0, 1, 2).

## Baseline (B0)

B0 is HumanEgo's flow-matching policy trained on ICT tokens only (no image input) for `serve_bread`. Two things
differ from the HumanEgo release, and Nuni and B1 share both:

1. **Label fix** (`phases.relatch`, applied in `data.load_task`). In the released `training_data.json`, the obj
   tokens keep the bread at its first pose after the hand closes on it. The simulator moves the grasped bread with
   the hand, so at test time the policy sees obj tokens it never saw in training. `relatch` replays the
   simulator's grasp rule on each demo and moves the bread with the hand from the grasp onward.
2. **Training schedule.** Batch 512 (1024 for multi-task), 6000 steps, lr scaled by sqrt(batch/32); HumanEgo's
   optimiser settings and loss are otherwise kept.

B0raw is B0 trained on the released labels without the fix (`--id B0raw`). On scene seed 9001 (3 training seeds,
600 arm episodes per condition):

| | both-arm success, no noise | noise | arms dropped in transit, no noise |
|---|---|---|---|
| B0raw | 3.3 [1.3, 5.7] | 2.0 [0.3, 4.0] | 43.5% |
| B0 | 53.3 [46.3, 60.3] | 46.3 [38.7, 54.0] | 11.8% |
| B0 - B0raw | +50.0 [+42.7, +57.3] | +44.3 [+36.7, +52.0] | |

93.5% of B0raw arms grasp and lift the bread; the failures come after that (dropped in transit 43.5%, time out
30.7% of arms). B0raw was not run on 9002.

## Results

Both-arm success rate (%) on `serve_bread`, 100 scenes, `tuned` controller profile. Interval: scene-level
bootstrap 95% (training seeds averaged per scene). Noise: per-episode object pose error of 1 cm / 5 deg.

Scene seed 9001 (official reserved set):

| | no noise | noise |
|---|---|---|
| **Nuni** | **62.7** [56.0, 69.3] | **65.3** [58.7, 72.0] |
| released | 63.0 [53.0, 72.0] | 58.0 [48.0, 68.0] |
| B0 | 53.3 [46.3, 60.3] | 46.3 [38.7, 54.0] |
| B1 | 51.0 [44.0, 58.0] | 47.0 [39.3, 55.0] |
| Nuni - B0 | +9.3 [+2.0, +17.0] | +19.0 [+11.7, +26.3] |
| Nuni - B1 | +11.7 [+4.3, +19.0] | +18.3 [+10.3, +26.3] |
| Nuni - released | -0.3 [-10.7, +10.0] | +7.3 [-3.0, +17.7] |

Scene seed 9002 (new set, same checkpoints):

| | no noise | noise |
|---|---|---|
| **Nuni** | **64.0** [56.7, 71.3] | **60.0** [52.7, 67.3] |
| released | 61.0 [52.0, 71.0] | 58.0 [48.0, 67.0] |
| B0 | 48.0 [40.7, 55.7] | 43.7 [36.0, 51.7] |
| B1 | 46.0 [38.7, 53.3] | 42.0 [34.7, 49.3] |
| Nuni - B0 | +16.0 [+7.7, +24.0] | +16.3 [+9.3, +23.3] |
| Nuni - B1 | +18.0 [+10.3, +26.0] | +18.0 [+10.7, +25.3] |
| Nuni - released | +3.0 [-7.0, +13.0] | +2.0 [-7.7, +11.7] |

`python summarize.py` reproduces both tables from `results/sim_success.json` (per-scene success of every run).

- Nuni is above B0 and B1 on both scene sets, with and without noise. Nuni and the released vision + ICT model are
  not distinguishable (intervals include 0).
- Nuni started as an ablation of a precision-weighted variant (N, learned per-stream weights with a
  heteroscedastic loss) and was found on 9001 after the fact; 9002 was run afterwards to check it.
- N differs from Nuni in both the fusion and the per-stream loss, so the gain cannot be attributed to uniform
  fusion alone.
- B0 is "HumanEgo ICT-only + label fix", not the number in the HumanEgo report.

## Running

Requirements: the HumanEgo code (`github.com/TX-Leo/HumanEgo`, we used commit `bd8d507`) with its released
checkpoint; the simulator in this repository's `main` is the same code. Python packages: `torch`, `mujoco`,
`numpy`, `requests`, `opencv-python` and HumanEgo's `simulation/requirements.txt`.

```bash
cd g47_nuni
export HUMANEGO=/path/to/HumanEgo          # default: g47_nuni/third_party/HumanEgo

# 1. data: training_data.json of every recording via HTTP range reads (no full 175 GB download) -> data/meta
python -m pact.fetch_data json

# 2. train (results/ckpt/<name>/model.pt)
for s in 0 1 2; do
  python -m pact.train --id Nuni --seed $s --steps 6000 --bs 1024
  python -m pact.train --id B1   --seed $s --steps 6000 --bs 1024
  python -m pact.train --id B0   --seed $s --steps 6000 --bs 512
  python -m pact.train --id B0raw --seed $s --steps 6000 --bs 512   # optional: released labels, no fix
done

# 3. closed-loop evaluation in the HumanEgo simulator (results/sim/<job>.json)
python make_jobs.py --scene 9001 > jobs_9001.json
python -m pact.sim_eval --jobs jobs_9001.json --workers 96 --gpus 4
```

Trained Nuni checkpoints (seeds 0, 1, 2; 6000 steps, batch 1024) are in `results/ckpt/Nuni_s{0,1,2}/model.pt`,
each with its `train.json` (loss history). `model.pt` also stores the variant, task list and dataset stats, so
`pact.sim_eval` can load it directly (`torch.load(..., weights_only=False)`).

One Nuni run took about 36 min on one GPU. `train.py` and `model.py` also contain the other variants we tried
(phase gates, phase tokens, precision-weighted fusion, counterfactual synthesis); only Nuni, B0, B0raw and B1 are
described here.
