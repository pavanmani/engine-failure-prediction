"""Wider hyper-parameter sweep, made practical by GPU training.

    python -m src.sweep --model cnn_lstm

The original grid (src/tune.py) was window {20,30,40} x dropout {0.2,0.3},
sized for CPU. On the GPU a run takes ~25 s, so we can afford a finer grid:
window {20,30,40,50,60} x dropout {0.1,0.2,0.3,0.4}.

Why it is safe to run next to the report results:
  * train() skips any run whose metrics file exists, so the report's runs
    are reused, not retrained; only the NEW cells are trained (on the GPU).
  * It writes reports/sweep_<model>.csv and never touches best_config_<model>.json.
  * Ranking is by VALIDATION rmse; test rmse is shown for information only.
"""
import argparse

import pandas as pd

import config
from src.train import train

WINDOWS = [20, 30, 40, 50, 60]
DROPOUTS = [0.1, 0.2, 0.3, 0.4]


def sweep(model: str) -> pd.DataFrame:
    """Train every missing (window, dropout) cell with the base seed; save + print the ranking."""
    rows = []
    for w in WINDOWS:
        for dr in DROPOUTS:
            r = train(model, w, dr, config.SEEDS[0])
            rows.append({"model": model, "window": w, "dropout": dr, "val_rmse": r["val_rmse"],
                         "test_rmse": r["test_rmse"], "test_nasa": r["test_nasa_score"],
                         "epochs": r["epochs_run"], "seconds": r["train_seconds"]})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows).sort_values("val_rmse")
    df.to_csv(config.REPORTS_DIR / f"sweep_{model}.csv", index=False)
    print(df.round(2).to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["lstm", "gru", "cnn_lstm"])
    sweep(ap.parse_args().model)
