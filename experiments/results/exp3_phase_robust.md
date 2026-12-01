Exp. 3 - robustness to the phase estimate (same scenes). oracle = simulator ground truth; rules = causal estimator (deployed); unknown = phase withheld; random30 = 30 % of re-plans get a wrong phase; delay = phase from 0.9 s earlier. B0 ignores phase (sanity row: differences = GPU noise).

| Cond. | Phase input | train seeds | Per-arm % | Both arms % | Place % | Per-arm diff vs rules (pts) [boot 95%] | McNemar p |
|---|---|---|---|---|---|---|---|
| B0 | rules | 3 | 58.1 | 24.5 | 58.1 | - | - |
| B2 | rules | 3 | 47.7 | 15.6 | 47.7 | - | - |
| G | rules | 3 | 35.4 | 9.4 | 35.4 | - | - |
| A | rules | 3 | 10.4 | 0.0 | 10.4 | - | - |
