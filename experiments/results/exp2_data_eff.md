Exp. 2 - data efficiency: nested 25 / 50 / 100 % subsets of the training demos, matched optimizer updates.

| Cond. | Train demos | train seeds | Per-arm % (mean +- sd) | Both arms % | Held-out pos. err (mm) | Per-arm diff vs B0 same frac (pts) | McNemar p |
|---|---|---|---|---|---|---|---|
| B0 | 100 % | 3 | 58.1 +- 5.8 | 24.5 | 16.8 | - | - |
| B2 | 100 % | 3 | 47.7 +- 10.2 | 15.6 | 16.3 | -10.4 [-15.6, -5.5] * | 0.000198 |
| S | 100 % | 3 | 58.6 +- 2.7 | 29.2 | 16.8 | +0.5 [-3.9, +4.9] | 0.917 |
| G | 100 % | 3 | 35.4 +- 10.5 | 9.4 | 16.9 | -22.7 [-27.1, -18.2] * | 9.55e-17 |
| A | 100 % | 3 | 10.4 +- 12.0 | 0.0 | 16.2 | -47.7 [-52.3, -43.0] * | 4.14e-43 |
