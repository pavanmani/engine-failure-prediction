"""Metrics and plots for the RUL prediction models (PLAN.md s3).

* Library use : `from src.evaluate import all_metrics`
* CLI         : `python -m src.evaluate`  -> aggregates the final runs
                (mean +/- std over seeds) and writes all report figures.
"""
import json

import matplotlib
matplotlib.use("Agg")  # write PNG files, never open a window
import matplotlib.pyplot as plt
import numpy as np

import config


# ---- Metrics ---------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    """Root mean squared error: penalises large mistakes."""
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error: average miss in cycles."""
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def nasa_score(y_true, y_pred) -> float:
    """NASA asymmetric score. d = pred - true.

    d < 0 (early prediction):  exp(-d/13) - 1   (mild penalty)
    d >= 0 (late prediction):  exp( d/10) - 1   (harsher: engine may fail)
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def all_metrics(y_true, y_pred) -> dict:
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
            "nasa_score": nasa_score(y_true, y_pred)}


# ---- Plots (150 dpi PNG, labelled axes) ------------------------------------
def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curves(histories: dict, name="training_curves.png"):
    """histories: {label: {'loss': [...], 'val_loss': [...]}} (MSE loss)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (label, h) in enumerate(histories.items()):
        c = f"C{i}"
        ax.plot(np.sqrt(h["loss"]), color=c, label=f"{label} train")
        ax.plot(np.sqrt(h["val_loss"]), color=c, ls="--", label=f"{label} val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("Training curves (seed 42)")
    ax.legend(fontsize=8)
    return _save(fig, name)


def plot_pred_vs_true(y_true, y_pred, title, name):
    """Test engines sorted by true RUL; prediction closer to the line = better."""
    order = np.argsort(y_true)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.asarray(y_true)[order], "k-", label="True RUL")
    ax.plot(np.asarray(y_pred)[order], "o", ms=4, color="C0", label="Predicted RUL")
    ax.set_xlabel("Test engine (sorted by true RUL)")
    ax.set_ylabel("RUL (cycles)")
    ax.set_title(title)
    ax.legend()
    return _save(fig, name)


def plot_error_hist(y_true, y_pred, title, name):
    """Histogram of pred - true. Right of zero = late prediction (dangerous)."""
    err = np.asarray(y_pred) - np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(err, bins=25, color="C0", edgecolor="white")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Prediction error: predicted - true RUL (cycles)")
    ax.set_ylabel("Number of test engines")
    ax.set_title(title)
    return _save(fig, name)


def plot_model_comparison(summary: dict, name="model_comparison.png"):
    """Bar chart of test RMSE (mean +/- std over seeds) per model."""
    labels = list(summary)
    means = [summary[m]["test_rmse"]["mean"] for m in labels]
    stds = [summary[m]["test_rmse"]["std"] for m in labels]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(labels, means, yerr=stds, capsize=5, color=["C1", "C2", "C0"][: len(labels)])
    ax.axhline(16.14, color="k", ls=":", label="Zheng et al. LSTM (16.14)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Test RMSE (cycles, lower is better)")
    ax.set_title("FD001 test RMSE, mean +/- std over 3 seeds")
    ax.legend(fontsize=8)
    return _save(fig, name)


def plot_trajectories(trajs: list, name="rul_trajectories.png"):
    """trajs: list of (unit, true_rul_per_cycle, pred_rul_per_cycle)."""
    fig, axes = plt.subplots(1, len(trajs), figsize=(4 * len(trajs), 3.6), sharey=True)
    for ax, (unit, true, pred) in zip(np.atleast_1d(axes), trajs):
        ax.plot(true, "k-", label="True (capped)")
        ax.plot(pred, color="C0", label="CNN-LSTM")
        ax.set_title(f"Test engine {unit}")
        ax.set_xlabel("Cycle")
    np.atleast_1d(axes)[0].set_ylabel("RUL (cycles)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    return _save(fig, name)


# ---- Aggregation over seeds ------------------------------------------------
def metrics_path(run_name):
    return config.REPORTS_DIR / f"metrics_{run_name}.json"


def run_name(model, window, dropout, seed):
    return f"{model}_w{window}_d{dropout}_s{seed}"


def aggregate(model, window, dropout, seeds=config.SEEDS) -> dict:
    """mean/std of every metric over the seed runs of one model config."""
    runs = [json.loads(metrics_path(run_name(model, window, dropout, s)).read_text())
            for s in seeds]
    out = {"window": window, "dropout": dropout, "n_runs": len(runs)}
    for key in ["val_rmse", "test_rmse", "test_mae", "test_nasa_score",
                "test_rmse_uncapped", "params"]:
        vals = [r[key] for r in runs]
        out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def main():
    """Aggregate final runs, write the summary JSON/markdown and all figures."""
    from tensorflow import keras
    from src import data

    best = {m: json.loads((config.REPORTS_DIR / f"best_config_{m}.json").read_text())
            for m in ["lstm", "gru", "cnn_lstm"]}
    summary = {m: aggregate(m, c["window"], c["dropout"]) for m, c in best.items()}
    (config.REPORTS_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["| Model | Window | Dropout | Val RMSE | Test RMSE | Test MAE | NASA score |",
             "|---|---|---|---|---|---|---|"]
    for m, s in summary.items():
        f = lambda k: f"{s[k]['mean']:.2f} ± {s[k]['std']:.2f}"
        lines.append(f"| {m} | {s['window']} | {s['dropout']} | {f('val_rmse')} | "
                     f"{f('test_rmse')} | {f('test_mae')} | {f('test_nasa_score')} |")
    (config.REPORTS_DIR / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot_model_comparison(summary)

    # Plots from the seed-42 model of each architecture
    hists, preds = {}, {}
    for m, c in best.items():
        name = run_name(m, c["window"], c["dropout"], config.SEEDS[0])
        hists[m] = json.loads(metrics_path(name).read_text())["history"]
        d = data.prepare_data(c["window"])
        model = keras.models.load_model(config.MODELS_DIR / f"{name}.keras")
        preds[m] = (model.predict(d["X_test"], verbose=0).ravel(), d)
    plot_training_curves(hists)
    for m, (p, d) in preds.items():
        plot_pred_vs_true(d["y_test"], p, f"{m}: predicted vs true RUL (test)",
                          f"pred_vs_true_{m}.png")
        plot_error_hist(d["y_test"], p, f"{m}: test error distribution",
                        f"error_hist_{m}.png")

    # Per-cycle trajectories for 3 test engines with the CNN-LSTM
    c = best["cnn_lstm"]
    name = run_name("cnn_lstm", c["window"], c["dropout"], config.SEEDS[0])
    model = keras.models.load_model(config.MODELS_DIR / f"{name}.keras")
    scaler = preds["cnn_lstm"][1]["scaler"]
    test_df = data.apply_scaler(data.load_raw(config.TEST_FILE), scaler)
    rul_final = data.load_rul()
    trajs = []
    for unit in [24, 34, 76]:   # arbitrary fixed engines, for reproducible figures
        g = test_df[test_df["unit"] == unit]
        w = data.per_cycle_windows(g[config.SENSORS].to_numpy(np.float32), c["window"])
        pred = model.predict(w, verbose=0).ravel()
        true = np.minimum(rul_final[unit - 1] + np.arange(len(g) - 1, -1, -1), config.RUL_CAP)
        trajs.append((unit, true, pred))
    plot_trajectories(trajs)
    print("figures written to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
