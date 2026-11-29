# Predictive Maintenance with CNN–LSTM + RL Maintenance Scheduler — Project Plan

**Course:** Deep Learning and Reinforcement Learning (UX25CS641B), Executive M.Tech DSAI, PES University
**Team:** 3 members on paper; **all implementation done by Manikanta** (with Claude Code) · **Submission:** 6 December 2026
**Deliverables (from course guidelines):** project report, source code, dataset details, presentation (PPT), working demonstration. Every member must be able to explain their own contribution.

---

## 1. Goal

1. **Predict remaining useful life (RUL)** of turbofan engines from multivariate sensor sequences using a hybrid **CNN–LSTM** (with LSTM and GRU baselines).
2. **Decide when to schedule maintenance** with a **reinforcement learning agent** (DQN) that reads the CNN–LSTM's RUL predictions and trades off running longer against the risk of failure.
3. **Demo:** a Streamlit dashboard that replays a test engine cycle by cycle, shows predicted vs actual RUL, and shows the agent's decision and alert.

Framework: **TensorFlow / Keras** (matches the course labs). Runs on CPU — native-Windows TensorFlow has no GPU support after 2.10, and the dataset is small enough that CPU training takes minutes. Do not spend time on CUDA/WSL2.

---

## 2. Dataset — NASA C-MAPSS, subset FD001

- Source: NASA "CMAPSS Jet Engine Simulated Data" (data.nasa.gov / catalog.data.gov). Convenient mirror: `https://github.com/edwardzjl/CMAPSSData` (contains `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`).
- Files are space-separated, 26 columns, no header (rows have trailing spaces → drop empty columns):
  `unit, cycle, op1, op2, op3, s1 … s21`
- FD001: 100 training engines run to failure, 100 test engines cut off before failure, one operating condition, one fault mode (HPC degradation).
- `RUL_FD001.txt`: true RUL at the last recorded cycle of each test engine (one value per line, in unit order).

### Preprocessing (`src/data.py`)
1. Load train/test/RUL files; name the 26 columns.
2. **Training labels:** `RUL = max_cycle(unit) − cycle`, then **cap at 125** (piecewise-linear labelling: engines are "healthy" early in life). Keep `RUL_CAP` as a config constant.
3. **Features:** keep the 14 informative sensors `s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`. Drop `op1–op3` and the 7 near-constant sensors (`s1, s5, s6, s10, s16, s18, s19`). Confirm with a variance check in EDA.
4. **Scaling:** `MinMaxScaler` fitted on **training engines only**; save it (`joblib`) for the demo.
5. **Windows:** sliding windows of `WINDOW = 30` cycles, stride 1 → `X: (n, 30, 14)`, `y: RUL at window end`.
6. **Validation split by engine** (e.g. 80 / 20 units, fixed seed) — never by row, or windows from the same engine leak into both sets.
7. **Test set:** the **last window** of each test engine (pad at the start by repeating the first row if an engine has fewer than `WINDOW` cycles) → 100 predictions vs `RUL_FD001.txt`. Also clip true test RUL at 125 for the main metric, and state this in the report.

---

## 3. Prediction models (`src/models.py`, `src/train.py`)

| Model | Architecture (Keras) |
|---|---|
| LSTM baseline | `LSTM(64, return_sequences=True) → Dropout → LSTM(32) → Dense(16, relu) → Dense(1)` |
| GRU baseline | same shape with `GRU` layers |
| **CNN–LSTM (main)** | `Conv1D(32, 5, relu, padding="same") → Conv1D(64, 3, relu, padding="same") → LSTM(64) → Dropout → Dense(32, relu) → Dense(1)` |

- Loss MSE, optimiser Adam (lr 1e-3), batch 256, up to ~60 epochs.
- Callbacks: `EarlyStopping(patience=10, restore_best_weights=True)`, `ReduceLROnPlateau`, `ModelCheckpoint`.
- Tuning grid (small): window ∈ {20, 30, 40}, dropout ∈ {0.2, 0.3}. Pick on validation RMSE.
- Final models: **3 seeds each**, report mean ± std.
- Save: `models/<name>.keras`, scaler, and `reports/metrics_<name>.json`.
- Use `model.summary()` output in the report (layer shapes + parameter counts — viva-friendly).

### Metrics (`src/evaluate.py`)
- **RMSE**, **MAE**
- **NASA score:** `d = pred − true`; `s = Σ (exp(−d/13) − 1)` if `d < 0`, else `Σ (exp(d/10) − 1)` — late predictions cost more.
- Plots: predicted vs true RUL on test engines (sorted), error histogram, training curves, per-cycle RUL trajectory for a few engines.
- **Targets:** beat Zheng et al. deep LSTM on FD001 (RMSE 16.14). Stretch: ~14 or lower (a 2026 comparison reports 14.93 for a single-layer LSTM, 16.97 for a 1D-CNN).

### Out-of-fold predictions for RL (`src/oof.py`)
The RL agent must see predictions on engines the model never trained on.
- 5-fold cross-validation **by engine** over the 100 training engines with the final CNN–LSTM config.
- For each held-out engine, predict RUL at **every cycle** (pad early cycles as above).
- Output **`data/processed/predictions.csv`** — this is the hand-off contract:

```
unit, cycle, true_rul, pred_rul, fold
```
(`true_rul` here is the **uncapped** true RUL = cycles left until failure; `pred_rul` is the model output.)

---

## 4. RL maintenance scheduler (`src/rl/`)

### Environment — `MaintenanceEnv` (gymnasium)
- **Episode** = one engine's life, read from `predictions.csv` (cycle 1 → failure).
- **State (3 floats):** predicted RUL / 125, slope of predicted RUL over the last 5 cycles (scaled), fraction of life elapsed proxy (cycle / 400).
- **Actions:** `0 = continue`, `1 = schedule maintenance`.
- **Rewards:**

| Event | Reward | Episode |
|---|---|---|
| Continue, engine still running | `+1` | continues |
| Schedule maintenance | `−C_m` | ends |
| Continue at the engine's last cycle (failure) | `−C_f` | ends |

- Defaults: `C_m = 20`, `C_f = 200` (cost ratio 10×). Make both configurable — the cost-ratio sweep is a key result.
- The env also supports a **stub** data source: `pred_rul = true_rul + Gaussian noise (σ ≈ 15)`. Useful for unit-testing the env and for a sensitivity check (how the policy changes as prediction noise grows).
- Train RL on engines 1–80, evaluate on 81–100.

### Policies compared
1. **Fixed schedule:** maintain every N cycles (N tuned on training engines). Traditional time-based maintenance.
2. **Threshold rule:** maintain when predicted RUL < k (k tuned on training engines).
3. **Tabular Q-learning** on discretised predicted RUL (e.g. 26 bins of 5 cycles) — links to course Session 8.
4. **DQN (main):** Keras MLP `Dense(64) → Dense(64) → Dense(2)`, replay buffer (~20k), target network (sync every ~500 steps), ε-greedy with decay, γ = 0.99, Huber loss. Custom training step (~100 lines). Fallback if it misbehaves: Stable-Baselines3 DQN.
5. **Oracle:** maintain exactly one cycle before failure (upper bound).

### RL metrics (`src/rl/evaluate_policies.py`)
- Failure rate (%)
- Average wasted life (true RUL remaining when maintenance was done)
- Average reward per engine
- **Cost-ratio sweep:** C_f/C_m ∈ {2, 5, 10, 20} → plot how the learned policy's maintenance point shifts (more cautious as failure gets costlier).
- Honest expectation: DQN may behave like a well-tuned threshold rule; the contribution is a cost-aware policy and the analysis around it.

---

## 5. Demo (`app/dashboard.py`, Streamlit + Plotly)

- Sidebar: pick a test/validation engine, cost ratio, playback speed.
- Main: replay cycles; line chart of predicted vs actual RUL; per-cycle agent decision; red **"Schedule maintenance"** alert when the agent fires; summary (cycle maintained, wasted life, failure avoided?).
- Comparison panel: DQN vs threshold rule vs fixed schedule on the same engine.
- Uses **precomputed** files (`predictions.csv`, saved policies/models) so the demo works offline and cannot break live.
- Run: `streamlit run app/dashboard.py`

---

## 6. Repository layout

```
pdm-cnn-lstm/
├── PLAN.md, CLAUDE.md, README.md, requirements.txt, .gitignore
├── config.py                 # paths, RUL_CAP, WINDOW, SENSORS, seeds, costs
├── data/
│   ├── raw/                  # CMAPSS txt files (gitignored)
│   └── processed/            # predictions.csv etc.
├── src/
│   ├── data.py               # load, label, scale, window
│   ├── models.py             # build_lstm / build_gru / build_cnn_lstm
│   ├── train.py              # CLI: --model --window --dropout --seed
│   ├── evaluate.py           # metrics + plots
│   ├── oof.py                # 5-fold out-of-fold predictions
│   └── rl/
│       ├── env.py            # MaintenanceEnv
│       ├── baselines.py      # fixed schedule, threshold, oracle
│       ├── qlearning.py      # tabular Q-learning
│       ├── dqn.py            # Keras DQN
│       └── evaluate_policies.py
├── app/dashboard.py          # Streamlit demo
├── notebooks/                # 01_eda, 02_model_results, 03_rl_results
├── models/                   # saved .keras models, scaler, policies (gitignored if large)
└── reports/figures/          # plots for report and PPT
```

---

## 7. Ownership

One developer (Manikanta, working with Claude Code) builds all three parts in order: **data pipeline → prediction models → RL scheduler → dashboard**. Each part depends on the one before it, so work is sequential. Every part ends with a runnable script and saved outputs before the next part starts.

| Part | Files | Output that unlocks the next part |
|---|---|---|
| 1. Data | `config.py`, `src/data.py`, `notebooks/01_eda.ipynb` | windowed arrays with correct shapes, scaler saved |
| 2. Prediction models | `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/oof.py` | final CNN–LSTM + `predictions.csv` |
| 3. RL scheduler | `src/rl/*` | trained DQN + policy comparison tables |
| 4. Demo | `app/dashboard.py` | dashboard runs offline end to end |

**Evaluation note:** the course guidelines say every member must be able to explain their contribution. Before the evaluation, split the *presentation* (e.g. one member presents data + models, one presents RL, one runs the demo) and walk teammates through their section using the report and `model.summary()` outputs.

---

## 8. Timeline (single developer)

| Date | Work | Done when |
|---|---|---|
| Sun 29 Nov | Repo + env setup, data download, `config.py`, `data.py`, EDA | window shape check passes, EDA plots saved |
| Mon 30 Nov | `models.py`, `train.py`, `evaluate.py`; LSTM baseline, GRU, CNN–LSTM; quick tuning | test RMSE for all three models reported |
| Tue 1 Dec | Final CNN–LSTM (3 seeds, can run in background); `oof.py` → `predictions.csv`; `MaintenanceEnv` + baselines (fixed, threshold, oracle) | OOF file written; baselines evaluated |
| Wed 2 Dec | Tabular Q-learning, DQN, `evaluate_policies.py`, cost-ratio sweep | all RL tables and plots produced |
| Thu 3 Dec | Dashboard; export all figures; freeze code; push to GitHub | demo runs end to end offline |
| Fri 4 Dec | (new job starts) Evenings: report draft from the saved figures and tables | draft complete |
| Sat 5 Dec | PPT; brief teammates on their presentation sections; rehearse demo | — |
| Sun 6 Dec | Submit | — |

**If behind schedule, cut in this order:** stretch goals → extra seeds for LSTM/GRU (keep 3 for CNN–LSTM) → tuning grid down to window 30 only → fewer cost-sweep points → Q-learning (keep DQN + rule baselines). Never cut the dashboard: a working demo is a required deliverable.

---

## 9. Risks & fallbacks

| Risk | Fallback |
|---|---|
| CNN–LSTM doesn't beat LSTM | Report honestly; tune window/filters; still a valid comparison |
| DQN unstable | Lower lr, larger replay buffer, longer ε decay; else Stable-Baselines3 DQN; tabular Q-learning always available |
| Test engines shorter than window | Front-pad with first row (already in plan) |
| Time pressure | Drop GRU seeds / cost sweep points before dropping the demo |

## 10. Stretch goals (only if ahead of schedule)
- Run the pipeline on FD003 (two fault modes).
- Attention layer on top of CNN–LSTM.
- Monte-Carlo dropout uncertainty on RUL fed into the RL state.
