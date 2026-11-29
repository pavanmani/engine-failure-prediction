"""Grid search over window and dropout, then final multi-seed runs.

    python -m src.tune --model cnn_lstm     # grid (seed 42) -> best config
    python -m src.tune --model cnn_lstm --final   # 3 seeds at the best config

Grid: window in {20,30,40} x dropout in {0.2,0.3} (PLAN.md s3). The best
config per model is the lowest VALIDATION rmse (never the test set).
Results accumulate in reports/tuning.csv and reports/best_config.json.
"""
import argparse
import json

import pandas as pd

import config
from src.train import train

WINDOWS = [20, 30, 40]
DROPOUTS = [0.2, 0.3]


def best_config_path(model):
    """One file per model so parallel tuning jobs never overwrite each other."""
    return config.REPORTS_DIR / f"best_config_{model}.json"


def grid(model):
    rows = [train(model, w, dr, config.SEEDS[0]) for w in WINDOWS for dr in DROPOUTS]
    df = pd.DataFrame([{k: r[k] for k in ("model", "window", "dropout", "val_rmse",
                                          "test_rmse", "epochs_run")} for r in rows])
    df.to_csv(config.REPORTS_DIR / f"tuning_{model}.csv", index=False)
    best = df.sort_values("val_rmse").iloc[0]
    cfg = {"window": int(best["window"]), "dropout": float(best["dropout"])}
    best_config_path(model).write_text(json.dumps(cfg, indent=2))
    print(df.to_string(index=False))
    print("best:", cfg)


def final(model):
    cfg = json.loads(best_config_path(model).read_text())
    for s in config.SEEDS:
        r = train(model, cfg["window"], cfg["dropout"], s)
        print(model, s, round(r["val_rmse"], 2), round(r["test_rmse"], 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    final(a.model) if a.final else grid(a.model)
