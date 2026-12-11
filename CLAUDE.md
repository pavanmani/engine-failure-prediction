# CLAUDE.md — context for Claude Code sessions in this repo

## What this is
M.Tech DSAI mini project for Deep Learning and Reinforcement Learning (PES University), **deadline 6 Dec 2026**. Team of 3, one stage each (README "Team" and report §9): Nethra — data preparation; Anil — prediction models; Manikanta — RL scheduler and dashboard. Manikanta works with you on the code.
Predict turbofan engine remaining useful life (NASA C-MAPSS FD001) with a **CNN–LSTM** (LSTM/GRU baselines), then a **DQN agent** decides when to schedule maintenance from those predictions. Streamlit demo.

**Read `PLAN.md` first** — it is the agreed plan (data pipeline, model architectures, metrics, RL environment/rewards, repo layout, roles, timeline). Follow it; if something in it turns out wrong, say so and propose the change rather than silently deviating.

## The person you're working with
- Manikanta: experienced full-stack .NET/React developer, newer to ML. He owns the RL scheduler and dashboard.
- **When suggesting commands, explain what the step does overall and what each command does.**
- Every member must explain their own stage in the evaluation → favour readable, well-commented code over clever code. Keep functions small with docstrings explaining the *why*. After finishing each part, give a short plain-language summary of what was built and why, suitable for the report.
- Time is tight and he starts a new job on 4 Dec: work through the parts in order, keep each step runnable, and follow the cut order in PLAN.md §8 if behind schedule.

## Environment
- Windows (native), Python 3.11/3.12, virtual env at `.venv` in the repo.
- **TensorFlow / Keras, CPU only** (native-Windows TF has no GPU after 2.10; dataset is small). Do not attempt CUDA/WSL2 setup. A PyTorch CUDA install exists on the machine — not used here.
- Verify TF: `python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"` → version and `[]` is expected.
- Set seeds (`random`, `numpy`, `tf.random.set_seed`) from `config.py` for reproducibility.

## Conventions
- All constants (paths, `RUL_CAP=125`, `WINDOW=30`, sensor list, seeds, `C_m`, `C_f`) live in `config.py`.
- Split train/validation **by engine unit**, never by row.
- Scaler is fitted on training engines only and saved for reuse.
- `data/processed/predictions.csv` (`unit, cycle, true_rul, pred_rul, fold`) is the interface between the prediction models and the RL code. The RL env should also accept the stub generator (true RUL + noise) for testing.
- Scripts are runnable from the repo root as modules, e.g. `python -m src.train --model cnn_lstm`.
- Save figures to `reports/figures/` (PNG, 150 dpi, labelled axes) — they go straight into the report/PPT.
- Raw data and large model files are gitignored.

## Order of work (see PLAN.md §8 for dates)
1. Setup: `.venv`, `pip install -r requirements.txt`, download FD001 into `data/raw/`, `config.py`.
2. `src/data.py` + EDA notebook.
3. `src/models.py`, `src/train.py`, `src/evaluate.py` → LSTM baseline, then GRU, CNN–LSTM.
4. `src/oof.py` → `predictions.csv`.
5. `src/rl/env.py` + `baselines.py`.
6. `src/rl/qlearning.py`, `src/rl/dqn.py`, `src/rl/evaluate_policies.py` (incl. cost-ratio sweep).
7. `app/dashboard.py`.

## Status
- [ ] Repo initialised and pushed to GitHub
- [x] Data downloaded
- [x] Data pipeline (src/data.py + notebooks/01_eda)
- [x] LSTM baseline
- [x] GRU / CNN–LSTM
- [x] predictions.csv
- [x] RL env + baselines
- [x] Q-learning / DQN
- [x] Dashboard
- [x] Figures exported

Update this checklist as work completes.
