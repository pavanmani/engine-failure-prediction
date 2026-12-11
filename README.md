# Predictive Maintenance with CNN–LSTM and an RL Maintenance Scheduler

Mini project — Deep Learning and Reinforcement Learning (UX25CS641B), Executive M.Tech DSAI, PES University.

1. A **CNN–LSTM** predicts the remaining useful life (RUL) of turbofan engines from sensor sequences (NASA C-MAPSS FD001), compared against LSTM and GRU baselines.
2. A **Deep Q-Network** agent uses those predictions to decide when to schedule maintenance, balancing the cost of maintaining too early against the cost of failure.
3. A **Streamlit dashboard** replays an engine's life and shows predictions and the agent's decisions.

See [`PLAN.md`](PLAN.md) for the full design, roles and timeline (§10 lists what changed during implementation and why).

## Results at a glance

**RUL prediction** (100 FD001 test engines, true RUL capped at 125, mean ± std over 3 seeds; `reports/results_table.md`):

| Model | Test RMSE | Test MAE | NASA score (lower = fewer late predictions) | Parameters |
|---|---|---|---|---|
| LSTM | 13.65 ± 0.25 | 9.82 ± 0.07 | 333 ± 39 | 33,185 |
| GRU | 13.30 ± 0.19 | 9.36 ± 0.09 | 324 ± 28 | 25,313 |
| **CNN–LSTM** | 13.35 ± 0.20 | 9.54 ± 0.25 | **286 ± 15** | 43,617 |

All three beat the deep-LSTM reference of Zheng et al. (2017), RMSE 16.14. The CNN–LSTM ties the GRU on RMSE but has the best and most stable NASA score.

**Maintenance scheduling** (cost ratio C_f/C_m = 10, 5-fold engine cross-validation so all 100 engines are unseen; `reports/rl_cv_results.md`):

| Policy | Failed engines / 100 | Avg wasted life (cycles) | Avg reward |
|---|---|---|---|
| Fixed schedule | 8 | 56.1 | 114.8 |
| Threshold rule (predicted RUL < 9) | 0 | 8.9 | 176.4 |
| Q-learning | 0 | 10.0 | 175.3 |
| DQN (Double DQN, 3 seeds) | 4.3 (2 / 7 / 4) | 7.7 | 169.8 ± 3.5 |
| Oracle (knows true RUL) | 0 | 1.0 | 184.3 |

The DQN learns a cost-aware rule from reward alone and services engines later than the rule (less wasted life), but it still fails a few engines whose predictions sit at the decision edge. With a predictor this accurate a tuned one-parameter threshold is close to optimal; see `reports/rl_dqn_review.md`.

## Setup

**Use Python 3.11 or 3.12.** Newer versions (e.g. 3.14, the default on recent Ubuntu) have no TensorFlow 2.21/2.22 wheels, so `pip install` fails with "no matching distribution".

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux / macOS (if `python3` is 3.13+, get 3.12 first, e.g. with [uv](https://docs.astral.sh/uv/): `uv venv --python 3.12 .venv`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- `python -m venv .venv` creates an isolated Python environment in the `.venv` folder so project packages don't clash with other projects.
- Activating it (`activate`) switches the current terminal to use that environment.
- `pip install -r requirements.txt` installs every package the project needs (TensorFlow on CPU, which is enough to run the demo and all scripts).

**Optional: NVIDIA GPU training (Linux only).** Install `requirements-gpu.txt` instead. It adds the CUDA libraries to TensorFlow 2.22 and was tested on Ubuntu with an RTX 5060. Training is about 4x faster than CPU, but results differ slightly from the CPU runs reported here (e.g. CNN–LSTM test RMSE 12.86 vs 13.28 for one seed).

**Just want to see the demo?** You don't need the dataset or any training: after installing, run `streamlit run app/dashboard.py`. The dashboard uses `data/processed/predictions.csv` and the saved RL policies in `models/`, which are in the repo.

## Data

Download `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` from NASA's "CMAPSS Jet Engine Simulated Data" (data.nasa.gov) or the mirror at https://github.com/edwardzjl/CMAPSSData, and place them in `data/raw/`.

## Running (from the repo root, venv active)

```powershell
python -m src.data                                   # data pipeline + shape check
python -m src.train --model cnn_lstm --window 40 --dropout 0.2   # train one model
python -m src.tune --model cnn_lstm                  # grid search; add --final for 3 seeds
python -m src.evaluate                               # tables + figures for the 3 models
python -m src.oof                                    # out-of-fold predictions -> data/processed/predictions.csv
python -m src.train --summaries                      # per-layer model summaries -> reports/summary_*.txt
python -m src.rl.env ; python -m src.rl.baselines    # env self-test, baseline policies
python -m src.rl.evaluate_policies --ratio 10        # train/evaluate all policies (repeat for 2, 5, 20)
python -m src.rl.evaluate_policies --ratio 10 --qlearning-only   # re-run only Q-learning (3 seeds)
python -m src.rl.crossval --fold 0 --baselines       # 5-fold RL cross-validation: folds 0-4 ...
python -m src.rl.crossval --fold 0 --dqn-seed 42     # ... and DQN seeds 42/43/44 per fold (run in parallel)
python -m src.rl.crossval --report                   # -> reports/rl_cv_results.md + figure
python -m src.rl.evaluate_policies --noise --report  # noise sensitivity, RL tables + figures
python -m src.rl.numpy_policy                        # export DQN weights to .npz (dashboard runs them without TensorFlow)
streamlit run app/dashboard.py                       # demo
python tools/test_dashboard.py                       # headless dashboard smoke test
python tools/diagnose_dqn.py --ratio 10              # where/why the DQN fails, Q over-estimation check
python tools/dqn_variants.py --summary               # DQN ablation table (see reports/rl_dqn_review.md)
```

Results are in `reports/` (`results_table.md`, `rl_results.md`) and figures in `reports/figures/`.

## References

- Saxena, A., Goebel, K., Simon, D. and Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *PHM 2008*. (The C-MAPSS dataset.)
- Heimes, F. O. (2008). Recurrent neural networks for remaining useful life estimation. *PHM 2008*. (Capped RUL target.)
- Zheng, S., Ristovski, K., Farahat, A. and Gupta, C. (2017). Long short-term memory network for remaining useful life estimation. *IEEE ICPHM*. (FD001 LSTM baseline, RMSE 16.14.)
- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518. (DQN.)
- van Hasselt, H., Guez, A. and Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*. (Double DQN.)

## Team

| Member | SRN | Area |
|---|---|---|
| Nethra Bhaskar | PES1PGE25DS039 | Data preparation and feature engineering: RUL labelling and capping, sensor selection, scaling, windowing, engine-level splits, EDA |
| Anil Kumar B G | PES1PGE25DS007 | Deep learning models for RUL prediction: LSTM, GRU and CNN–LSTM, hyper-parameter tuning, evaluation, out-of-fold predictions |
| Maroju Manikanta Pavan Acharya | PES1PGE25DS072 | Reinforcement learning for maintenance scheduling: MDP environment, baselines, Q-learning, Double DQN, cost-ratio analysis; Streamlit dashboard |

The same split is in the project report (§9) and the presentation. The code was developed with AI assistance (Claude Code).
