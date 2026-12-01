Exp. 1 - serve_bread closed loop (tuned Trossen, bimanual), 100 % training demos, phase from the causal rules. Pooled over scene seeds and training seeds. * = McNemar p < 0.05 and bootstrap CI excludes 0.

| Cond. | Model | train seeds | arms | Per-arm % [95% CI] | sd | Right % | Left % | Both arms % [95% CI] | Grasp % | Lift % | Transport % | Place % | Per-arm diff vs B0 (pts) [boot 95%] | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REL | released HumanEgo checkpoint (mid-term baseline) | 1 | 128 | 87.5 [80.7, 92.2] | - | 93.8 | 81.2 | 75.0 [63.2, 84.0] | 100.0 | 96.9 | 92.2 | 87.5 | - | - |
| B0 | original ICT, shared linear projection (retrained) | 3 | 384 | 58.1 [53.1, 62.9] | 5.8 | 79.7 | 36.5 | 24.5 [18.9, 31.0] | 99.7 | 93.2 | 80.5 | 58.1 | - | - |
| B2 | B0 + direct phase token, no weighting | 3 | 384 | 47.7 [42.7, 52.7] | 10.2 | 68.2 | 27.1 | 15.6 [11.2, 21.4] | 100.0 | 94.3 | 74.0 | 47.7 | -10.4 [-15.6, -5.5] * | 0.000198 |
| S | static learned component weights (per entity type) | 3 | 384 | 58.6 [53.6, 63.4] | 2.7 | 72.4 | 44.8 | 29.2 [23.2, 36.0] | 100.0 | 92.2 | 77.9 | 58.6 | +0.5 [-3.9, +4.9] | 0.917 |
| G | phase-conditioned scalar gating (Eq. 3) | 3 | 384 | 35.4 [30.8, 40.3] | 10.5 | 52.6 | 18.2 | 9.4 [6.0, 14.3] | 99.2 | 91.9 | 76.3 | 35.4 | -22.7 [-27.1, -18.2] * | 9.55e-17 |
| A | phase-conditioned component attention (Eq. 4) | 3 | 384 | 10.4 [7.7, 13.9] | 12.0 | 14.6 | 6.2 | 0.0 [0.0, 2.0] | 100.0 | 86.2 | 52.6 | 10.4 | -47.7 [-52.3, -43.0] * | 4.14e-43 |
