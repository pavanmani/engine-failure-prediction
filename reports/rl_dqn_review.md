# Why the first DQN failed engines, and what fixed it

Readers: the project report (RL section) and the teammate presenting the RL part.

## The problem
The first DQN failed 11.7 % of the unseen engines (81–100) at cost ratio C_f/C_m = 10.
A threshold rule ("maintain when predicted RUL < 9") failed none.

## What was checked
| Suspect | Finding |
|---|---|
| Terminal state in the target | **Correct.** Maintenance and failure transitions are stored with `done = 1`, so the target is just the reward, with no bootstrapped future value. |
| Reward signal near failure | Correct as designed (+1 per cycle, −C_m to maintain, −C_f to fail). It is a **fine-grained** decision, though. Maintaining one cycle later gains only +1, while failing costs −200. The agent must place its "maintain" boundary to within a cycle or two. |
| Exploring starts | Correct. They apply only to training resets on a random engine. Evaluation always starts at cycle 1, and the env self-test checks both. |
| Engines that fail | At its last cycle, the CNN–LSTM still predicts 5–10 cycles left for these engines. The threshold rule (k = 9) fires there; the DQN's effective threshold was about 6. On training engines the largest prediction at the failure cycle is 8.5, so 9 is exactly the cut-off that catches every engine. |
| **Over-estimation** | **The cause.** Q(continue) was 5–9 cycles too optimistic at true RUL 5–29, compared with the actual return of continuing (`tools/diagnose_dqn.py`). Plain DQN bootstraps from `max_a Q_target(s', a)`, and the max of noisy estimates is biased upwards. "Continue" therefore looked better than it was, and the agent maintained too late. The agent also failed 4–5 % of its *training* engines, so this is a biased value estimate, not overfitting. |
| Instability | The greedy policy's training-engine reward swings between snapshots, so the last snapshot is partly luck. |

## Fixes tried (ratio 10, 3 seeds; variant chosen on training engines 1–80 only)
| Variant | Train reward | Train fail % | Eval reward (81–100) | Eval fail % |
|---|---|---|---|---|
| Original DQN | 165.5 ± 0.8 | 4.6 | 175.5 ± 4.7 | 11.7 ± 2.4 |
| + Double DQN target | 167.2 ± 5.9 | 3.3 | 178.5 ± 11.3 | 10.0 ± 7.1 |
| + keep best snapshot (scored on training engines) | 172.4 ± 0.1 | 0.0 | 189.2 ± 8.3 | 3.3 ± 4.7 |
| + replay buffer 100k (was 20k) | **172.9 ± 0.5** | 0.0 | 186.9 ± 6.8 | 5.0 ± 4.1 |

- **Double DQN**: the online net picks the next action and the target net scores it. This removes most of the bias, which fell to between −4 and +6 cycles at true RUL 5–29.
- **Snapshot selection**: every 5,000 steps the greedy policy is scored on the training engines, and the best weights are kept. No evaluation engine is used.
- The bigger buffer was a tie with the 20k buffer. It was kept because the rule fixed in advance was "highest training reward".

## What remains
Engines 81 and 95 still fail for some seeds. Their predictions sit at 9–10 cycles right up to failure, which is the exact edge of the decision. Bias also remains at true RUL 0–4 (+6 to +26). That is aliasing, not a bug: the prediction alone cannot tell "2 cycles left" from "8 cycles left".

## Full cost-ratio sweep with the new agent
Unseen engines 81–100, 3 seeds. The threshold rule, Q-learning and the other baselines are unchanged; the reruns gave identical numbers.

| C_f/C_m | Old DQN fail % | Old DQN reward | **New DQN fail %** | **New DQN reward** | Threshold rule fail % / reward |
|---|---|---|---|---|---|
| 2 | 23.3 ± 4.7 | 195.0 ± 1.0 | 18.3 ± 2.4 | 195.7 ± 0.2 | 15 / 193.6 |
| 5 | 15.0 ± 14.7 | 184.2 ± 9.8 | 5.0 ± 4.1 | 192.2 ± 3.4 | 0 / 194.1 |
| 10 | 11.7 ± 2.4 | 175.5 ± 4.7 | 5.0 ± 4.1 | 186.9 ± 6.8 | 0 / 194.1 |
| 20 | 8.3 ± 6.2 | 164.1 ± 21.9 | 6.7 ± 2.4 | 170.4 ± 8.3 | 0 / 194.1 |

The new DQN is better at every ratio and much less seed-dependent. It is still not better than the well-tuned threshold rule, which gets 0 % failures from ratio 5 upwards. At ratio 2, where a failure is cheap, the DQN has the best reward of the non-oracle policies. The honest conclusion for the report: with an accurate RUL predictor, a one-parameter threshold is already close to optimal. The DQN learns a similar cost-aware rule from reward alone, without being told what a threshold is.

## Cross-validation check (all 100 engines)
With only 20 evaluation engines, one engine is 5 percentage points. The comparison at ratio 10 was therefore repeated with 5-fold engine cross-validation (`src/rl/crossval.py`, `reports/rl_cv_results.md`). Each block of 20 engines is evaluated by policies trained on the other 80. The last fold (81–100) reproduced the numbers above exactly.

- Over all 100 engines, the threshold rule failed 0 and the DQN 4.3 (2, 7 and 4 by seed).
- Engine by engine, the DQN earns more than the rule on 45 engines, ties on 36 and loses on 19.
- Its mean reward difference is −6.6 per engine (95 % CI −12.4 to −0.9).

The gap is therefore real but modest, and the conclusion above holds.

The original results are kept in `reports/archive_dqn_v1/` and `models/archive_dqn_v1/`. The ablation runs are in `reports/dqn_variants/`. To reproduce: `python tools/dqn_variants.py --variant <name> --seed <s>`, then `--summary`; for the diagnosis, `python tools/diagnose_dqn.py`.
