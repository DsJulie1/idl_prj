Phase-attributed action error on held-out demos (100 % data): every predicted future position is scored against the demo at t+k and grouped by the phase of that target step.

| Cond. | train seeds | mean pos. err (mm) | k=1 | k=50 | approach (mm) | grasp (mm) | transport (mm) | release (mm) | unknown-phase input: mean (mm) |
|---|---|---|---|---|---|---|---|---|---|
| B0 | 3 | 16.8 | 3.9 | 24.8 | 13.3 | 15.9 | 18.1 | 18.0 | - |
| B2 | 3 | 16.3 | 3.8 | 24.1 | 12.6 | 13.8 | 17.7 | 17.7 | - |
| S | 3 | 16.8 | 4.0 | 24.7 | 13.2 | 15.2 | 18.1 | 18.4 | - |
| G | 3 | 16.9 | 3.9 | 24.9 | 13.0 | 14.2 | 18.6 | 17.5 | - |
| A | 3 | 16.2 | 3.5 | 24.3 | 13.2 | 14.7 | 17.2 | 18.7 | - |
