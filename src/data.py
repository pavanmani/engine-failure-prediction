"""Data pipeline for C-MAPSS FD001: load -> label -> split -> scale -> window.

Run a shape check from the repo root:  python -m src.data
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config


# ---- Loading ---------------------------------------------------------------
def load_raw(path) -> pd.DataFrame:
    """Read a space-separated C-MAPSS file and name its 26 columns.

    Rows end with trailing spaces, which pandas reads as 2 empty columns,
    so we keep only the first 26.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(config.COLUMNS)]
    df.columns = config.COLUMNS
    return df


def load_rul(path=config.RUL_FILE) -> np.ndarray:
    """True RUL at the last recorded cycle of each test engine (unit order)."""
    return np.loadtxt(path).astype(float)


def add_rul(df: pd.DataFrame, cap: int = config.RUL_CAP) -> pd.DataFrame:
    """Add the training label.

    RUL = (last cycle of the engine) - (current cycle), then capped at `cap`.
    The cap reflects that a fresh engine shows no measurable wear, so
    distinguishing 200 from 150 cycles left is noise the model cannot learn.
    """
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (max_cycle - df["cycle"]).clip(upper=cap)
    return df


# ---- Splitting & scaling ---------------------------------------------------
def split_units(units, val_fraction=config.VAL_FRACTION, seed=config.SEED):
    """Split engine IDs (not rows!) into train / validation sets.

    Splitting by row would put windows from the same engine in both sets,
    leaking information and giving over-optimistic validation scores.
    """
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units))
    rng.shuffle(units)
    n_val = int(round(len(units) * val_fraction))
    return np.sort(units[n_val:]), np.sort(units[:n_val])


def fit_scaler(train_df: pd.DataFrame, save: bool = True) -> MinMaxScaler:
    """Fit a MinMaxScaler on the given (training-only) engines and save it."""
    scaler = MinMaxScaler().fit(train_df[config.SENSORS])
    if save:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, config.SCALER_PATH)
    return scaler


def apply_scaler(df: pd.DataFrame, scaler: MinMaxScaler) -> pd.DataFrame:
    """Return a copy of df with the sensor columns scaled."""
    df = df.copy()
    df[config.SENSORS] = scaler.transform(df[config.SENSORS])
    return df


# ---- Windowing -------------------------------------------------------------
def pad_front(features: np.ndarray, window: int) -> np.ndarray:
    """Front-pad an engine's sensor array to `window` rows by repeating row 0."""
    missing = window - len(features)
    if missing <= 0:
        return features
    return np.vstack([np.repeat(features[:1], missing, axis=0), features])


def make_windows(df: pd.DataFrame, window: int = config.WINDOW):
    """Sliding windows (stride 1) over every engine in df.

    Returns X (n, window, n_features), y (n,) = RUL at the window's last
    cycle, and units (n,) so callers know which engine each window came from.
    Engines shorter than `window` are front-padded so none are dropped.
    """
    xs, ys, us = [], [], []
    for unit, g in df.groupby("unit"):
        feats = pad_front(g[config.SENSORS].to_numpy(dtype=np.float32), window)
        rul = g["rul"].to_numpy(dtype=np.float32)
        rul = np.concatenate([np.full(len(feats) - len(rul), rul[0]), rul])
        for end in range(window, len(feats) + 1):
            xs.append(feats[end - window: end])
            ys.append(rul[end - 1])
            us.append(unit)
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(us)


def per_cycle_windows(features: np.ndarray, window: int = config.WINDOW):
    """One window per cycle of a single engine (window ends AT that cycle).

    The first `window-1` cycles are front-padded with the first row, so we
    get a prediction for every cycle. Used for RUL trajectories and for the
    out-of-fold predictions that feed the RL agent.
    """
    padded = np.vstack([np.repeat(features[:1], window - 1, axis=0), features])
    return np.stack([padded[i: i + window] for i in range(len(features))])


def make_test_windows(test_df: pd.DataFrame, window: int = config.WINDOW):
    """One window per test engine: its LAST `window` cycles (front-padded)."""
    xs = []
    for _, g in test_df.groupby("unit"):
        feats = pad_front(g[config.SENSORS].to_numpy(dtype=np.float32), window)
        xs.append(feats[-window:])
    return np.stack(xs)


# ---- One-call entry point --------------------------------------------------
def prepare_data(window: int = config.WINDOW, cap: int = config.RUL_CAP):
    """Run the whole pipeline and return a dict of arrays ready for Keras.

    Scaler is fitted on TRAINING engines only (not validation or test).
    Test targets are clipped at `cap` to match the capped training labels.
    """
    train_all = add_rul(load_raw(config.TRAIN_FILE), cap)
    test_df = load_raw(config.TEST_FILE)

    train_units, val_units = split_units(train_all["unit"].unique())
    train_df = train_all[train_all["unit"].isin(train_units)]
    val_df = train_all[train_all["unit"].isin(val_units)]

    scaler = fit_scaler(train_df)
    X_train, y_train, _ = make_windows(apply_scaler(train_df, scaler), window)
    X_val, y_val, _ = make_windows(apply_scaler(val_df, scaler), window)
    X_test = make_test_windows(apply_scaler(test_df, scaler), window)
    y_test_true = load_rul()

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test,
        "y_test": np.minimum(y_test_true, cap),  # capped: main metric
        "y_test_uncapped": y_test_true,
        "train_units": train_units, "val_units": val_units,
        "scaler": scaler,
    }


if __name__ == "__main__":
    d = prepare_data()
    print("train engines:", len(d["train_units"]), "| val engines:", len(d["val_units"]))
    for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
        print(f"{k:8s} {d[k].shape}")

    # Sanity checks: these fail loudly if the pipeline is wrong.
    n_feat = config.N_FEATURES
    assert d["X_train"].shape[1:] == (config.WINDOW, n_feat)
    assert d["X_test"].shape == (100, config.WINDOW, n_feat)
    assert d["y_test"].shape == (100,)
    assert d["y_train"].max() <= config.RUL_CAP
    assert not set(d["train_units"]) & set(d["val_units"]), "engine leak!"
    # Scaler fitted on train only -> train features lie exactly in [0, 1].
    assert d["X_train"].min() >= 0 and d["X_train"].max() <= 1
    print("All shape checks passed.")
