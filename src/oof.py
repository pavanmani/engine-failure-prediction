"""Out-of-fold (OOF) RUL predictions for the RL agent (PLAN.md s3).

Why: the RL agent must see predictions on engines the model NEVER trained on.
If it saw in-sample predictions they would look unrealistically accurate and the
agent would learn to over-trust them.

How: split the 100 training engines into 5 folds (by engine). For each fold,
train a CNN-LSTM on the other 4 folds and predict RUL at EVERY cycle of the
held-out engines. Stack the 5 folds -> data/processed/predictions.csv

    python -m src.oof            # uses the tuned CNN-LSTM config

Columns: unit, cycle, true_rul (UNCAPPED cycles to failure), pred_rul, fold
"""
import json

import numpy as np
import pandas as pd
from tensorflow import keras

import config
from src import data, models
from src.evaluate import rmse

N_FOLDS = 5


def fold_units(units, n_folds=N_FOLDS, seed=config.SEED):
    """Shuffle engine ids and cut them into n_folds groups."""
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units))
    rng.shuffle(units)
    return [np.sort(f) for f in np.array_split(units, n_folds)]


def train_fold(train_df, val_df, window, dropout, seed, epochs=60):
    """Train one CNN-LSTM; the scaler is fitted on this fold's training engines only."""
    scaler = data.fit_scaler(train_df, save=False)
    Xtr, ytr, _ = data.make_windows(data.apply_scaler(train_df, scaler), window)
    Xva, yva, _ = data.make_windows(data.apply_scaler(val_df, scaler), window)
    keras.backend.clear_session()
    config.set_seeds(seed)
    model = models.build_cnn_lstm(window, config.N_FEATURES, dropout)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(Xtr, ytr / config.RUL_CAP, validation_data=(Xva, yva / config.RUL_CAP), epochs=epochs, batch_size=256, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-5)])
    return models.to_cycles(model, 'cnn_lstm_fold'), scaler


def main():
    cfg = json.loads((config.REPORTS_DIR / "best_config_cnn_lstm.json").read_text())
    window, dropout = cfg["window"], cfg["dropout"]
    raw = data.load_raw(config.TRAIN_FILE)
    max_cycle = raw.groupby("unit")["cycle"].transform("max")
    raw["true_rul"] = max_cycle - raw["cycle"]                 # uncapped, for RL
    labelled = data.add_rul(raw)                               # capped 'rul', for training
    folds = fold_units(raw["unit"].unique())

    rows = []
    for k, held in enumerate(folds):
        train_units = np.setdiff1d(raw["unit"].unique(), held)
        # inner validation engines (10%) just for early stopping, never the held-out fold
        tr_u, va_u = data.split_units(train_units, val_fraction=0.1, seed=config.SEED + k)
        model, scaler = train_fold(labelled[labelled.unit.isin(tr_u)],
                                   labelled[labelled.unit.isin(va_u)], window, dropout, config.SEED + k)
        held_df = data.apply_scaler(labelled[labelled.unit.isin(held)], scaler)
        for unit, g in held_df.groupby("unit"):
            w = data.per_cycle_windows(g[config.SENSORS].to_numpy(np.float32), window)
            pred = model.predict(w, verbose=0).ravel()
            rows.append(pd.DataFrame({"unit": unit, "cycle": g["cycle"].to_numpy(),
                                      "true_rul": raw.loc[g.index, "true_rul"].to_numpy(),
                                      "pred_rul": pred, "fold": k}))
        part = pd.concat(rows[-len(held):])
        capped_true = np.minimum(part["true_rul"], config.RUL_CAP)
        print(f"fold {k}: {len(held)} engines, per-cycle RMSE vs capped truth = "
              f"{rmse(capped_true, part['pred_rul']):.2f}", flush=True)

    out = pd.concat(rows).sort_values(["unit", "cycle"]).reset_index(drop=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.PREDICTIONS_PATH, index=False)
    print("wrote", config.PREDICTIONS_PATH, out.shape)


if __name__ == "__main__":
    main()
