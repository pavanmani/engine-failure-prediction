# Predictive Maintenance with CNN–LSTM and an RL Maintenance Scheduler

Mini project — Deep Learning and Reinforcement Learning (UX25CS641B), Executive M.Tech DSAI, PES University.

1. A **CNN–LSTM** predicts the remaining useful life (RUL) of turbofan engines from sensor sequences (NASA C-MAPSS FD001), compared against LSTM and GRU baselines.
2. A **Deep Q-Network** agent uses those predictions to decide when to schedule maintenance, balancing the cost of maintaining too early against the cost of failure.
3. A **Streamlit dashboard** replays an engine's life and shows predictions and the agent's decisions.

See [`PLAN.md`](PLAN.md) for the full design, roles and timeline.

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

- `python -m venv .venv` creates an isolated Python environment in the `.venv` folder so project packages don't clash with other projects.
- `.venv\Scripts\activate` switches the current terminal to use that environment.
- `pip install -r requirements.txt` installs every package the project needs.

## Data

Download `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` from NASA's "CMAPSS Jet Engine Simulated Data" (data.nasa.gov) or the mirror at https://github.com/edwardzjl/CMAPSSData, and place them in `data/raw/`.

## Running (from the repo root, venv active)

```powershell
python -m src.data                                   # data pipeline + shape check
python -m src.train --model cnn_lstm --window 40 --dropout 0.2   # train one model
python -m src.tune --model cnn_lstm                  # grid search; add --final for 3 seeds
python -m src.evaluate                               # tables + figures for the 3 models
python -m src.oof                                    # out-of-fold predictions -> data/processed/predictions.csv
python -m src.rl.env ; python -m src.rl.baselines    # env self-test, baseline policies
python -m src.rl.evaluate_policies --ratio 10        # train/evaluate all policies (repeat for 2, 5, 20)
python -m src.rl.evaluate_policies --noise --report  # noise sensitivity, RL tables + figures
streamlit run app/dashboard.py                       # demo
python tools/test_dashboard.py                       # headless dashboard smoke test
python tools/diagnose_dqn.py --ratio 10              # where/why the DQN fails, Q over-estimation check
python tools/dqn_variants.py --summary               # DQN ablation table (see reports/rl_dqn_review.md)
```

Results are in `reports/` (`results_table.md`, `rl_results.md`) and figures in `reports/figures/`.

## Team

Three-member team. Implementation of all parts (data pipeline, prediction models, RL scheduler, dashboard) by Manikanta; presentation sections shared across the team.
