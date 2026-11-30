"""Train one RUL model.   python -m src.train --model cnn_lstm [--window 30 --dropout 0.2 --seed 42]

Saves models/<run>.keras, reports/metrics_<run>.json (incl. history) and
reports/summary_<model>.txt (model.summary() for the report).
    python -m src.train --summaries   # just rewrite the three summary files
"""
import argparse
import json
import time

import numpy as np
from tensorflow import keras

import config
from src import data, models
from src.evaluate import all_metrics, metrics_path, rmse, run_name


def train(model_name, window=config.WINDOW, dropout=0.2, seed=config.SEED,
          epochs=60, skip_if_exists=True, verbose=0) -> dict:
    """Train, evaluate on val + test, save everything. Returns the metrics dict."""
    name = run_name(model_name, window, dropout, seed)
    if skip_if_exists and metrics_path(name).exists():
        return json.loads(metrics_path(name).read_text())

    keras.backend.clear_session()
    config.set_seeds(seed)
    d = data.prepare_data(window)

    model = models.BUILDERS[model_name](window, config.N_FEATURES, dropout)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    config.MODELS_DIR.mkdir(exist_ok=True)
    # EarlyStopping(restore_best_weights) keeps the best epoch, so it does the
    # job of ModelCheckpoint(save_best_only); we save once after training.
    callbacks = [
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-5),
    ]
    t0 = time.time()
    cap = config.RUL_CAP   # targets scaled to 0-1 for stable training (see models.to_cycles)
    hist = model.fit(d["X_train"], d["y_train"] / cap,
                     validation_data=(d["X_val"], d["y_val"] / cap),
                     epochs=epochs, batch_size=256, callbacks=callbacks, verbose=verbose)

    write_summary(model, model_name)              # inner net: shows every layer's shape
    model = models.to_cycles(model, model_name)   # from here on, outputs are cycles
    model.save(config.MODELS_DIR / f"{name}.keras")
    val_pred = model.predict(d["X_val"], verbose=0).ravel()
    test_pred = model.predict(d["X_test"], verbose=0).ravel()
    test = all_metrics(d["y_test"], test_pred)
    result = {
        "run": name, "model": model_name, "window": window, "dropout": dropout,
        "seed": seed, "epochs_run": len(hist.history["loss"]),
        "train_seconds": round(time.time() - t0, 1), "params": model.count_params(),
        "val_rmse": rmse(d["y_val"], val_pred),
        "test_rmse": test["rmse"], "test_mae": test["mae"],
        "test_nasa_score": test["nasa_score"],
        # same predictions vs uncapped true RUL, for comparison with papers
        "test_rmse_uncapped": rmse(d["y_test_uncapped"], test_pred),
        # loss history converted back to cycles^2 (MSE) for the report plots
        "history": {k: [float(v) * cap ** 2 for v in vals] for k, vals in hist.history.items()
                    if k in ("loss", "val_loss")},
    }
    config.REPORTS_DIR.mkdir(exist_ok=True)
    metrics_path(name).write_text(json.dumps(result, indent=2))
    return result


def write_summary(net: keras.Model, model_name: str):
    """Save model.summary() of the network itself (before the to_cycles wrapper).

    The wrapped model would only show two rows (the inner Sequential and the
    Rescaling layer); the report and viva need each layer's output shape and
    parameter count.
    """
    # Plain-text table (Keras' own summary is cut at the console width).
    lines = [f'Model: "{model_name}"', f"{'Layer (type)':<28}{'Output shape':<20}{'Params':>10}", "-" * 58]
    for layer in net.layers:
        shape = str(tuple(layer.output.shape)).replace("None", "batch")
        lines.append(f"{layer.name + ' (' + type(layer).__name__ + ')':<28}{shape:<20}{layer.count_params():>10,}")
    lines += ["-" * 58, f"{'Total trainable parameters':<48}{net.count_params():>10,}"]
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / f"summary_{model_name}.txt").write_text("\n".join(lines), encoding="utf-8")


def write_all_summaries():
    """Rebuild each model with its tuned window/dropout and save its summary (no training)."""
    from src.tune import best_config_path
    for m in models.BUILDERS:
        best = json.loads(best_config_path(m).read_text())
        keras.backend.clear_session()            # fresh layer names (lstm, not lstm_2)
        write_summary(models.BUILDERS[m](best["window"], config.N_FEATURES, best["dropout"]), m)
        print((config.REPORTS_DIR / f"summary_{m}.txt").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(models.BUILDERS))
    ap.add_argument("--summaries", action="store_true",
                    help="only write reports/summary_<model>.txt for all three tuned models")
    ap.add_argument("--window", type=int, default=config.WINDOW)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--force", action="store_true", help="retrain even if results exist")
    a = ap.parse_args()
    if a.summaries:
        return write_all_summaries()
    if not a.model:
        ap.error("--model is required (or use --summaries)")
    r = train(a.model, a.window, a.dropout, a.seed, a.epochs,
              skip_if_exists=not a.force, verbose=2)
    print({k: v for k, v in r.items() if k != "history"})


if __name__ == "__main__":
    main()
