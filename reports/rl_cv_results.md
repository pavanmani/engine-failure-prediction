### 5-fold engine cross-validation, C_f/C_m = 10 (every engine evaluated once, unseen)

Failures are counted out of 100 engines. Q-learning and DQN: mean over 3 seeds, per-seed counts in brackets. The 95 % interval is the Wilson interval for the failure rate (for seeded policies: of the pooled 300 engine-runs, which is optimistic because seeds share engines).

| Policy | Failures / 100 | 95 % interval (%) | Avg wasted life | Avg reward |
|---|---|---|---|---|
| Fixed schedule | 8.0 | 4.1–15.0 | 56.1 | 114.8 |
| Threshold rule | 0.0 | 0.0–3.7 | 8.9 | 176.4 |
| Q-learning | 0.0 (0, 0, 0) | 0.0–1.3 | 10.0 ± 0.0 | 175.3 ± 0.0 |
| DQN | 4.3 (2, 7, 4) | 2.5–7.3 | 7.7 ± 0.2 | 169.8 ± 3.5 |
| Oracle | 0.0 | 0.0–3.7 | 1.0 | 184.3 |

Paired comparison with the threshold rule (reward per engine, policy minus rule, same 100 engines; a difference within ±0.5 counts as a tie):

| Policy | Mean difference | 95 % CI | Engines better / tie / worse |
|---|---|---|---|
| Q-learning | -1.1 | -1.3 to -1.0 | 0 / 20 / 80 |
| DQN | -6.6 | -12.4 to -0.9 | 45 / 36 / 19 |

Tuned on each fold's 80 training engines: fold 0 k=9 N=150, fold 1 k=9 N=150, fold 2 k=9 N=150, fold 3 k=9 N=155, fold 4 k=9 N=150
