"""5-fold engine cross-validation of the maintenance policies (cost ratio 10).

Why: the main RL results use one split (train 1-80, evaluate 81-100). With
only 20 evaluation engines, one engine is 5 percentage points of failure rate,
so "DQN 5 % vs threshold 0 %" is really "one engine vs none". Rotating the
evaluation block over all 100 engines gives every engine one unseen
evaluation, and the comparison becomes "failures out of 100 engines".

Folds are contiguous blocks of 20 engines: fold 0 = engines 1-20, ...,
fold 4 = engines 81-100 (the main split, so fold 4 must reproduce
reports/rl_ratio_10.json). Within each fold, every policy is tuned or
trained on the other 80 engines only.

    python -m src.rl.crossval --fold 3 --baselines     # rules + Q-learning (minutes)
    python -m src.rl.crossval --fold 3 --dqn-seed 42   # one DQN run (~tens of minutes)
    python -m src.rl.crossval --report                 # merge -> table + figure

The predictions are out-of-fold for every engine (src/oof.py), so any engine
can serve as an unseen evaluation engine.
"""
import argparse
import json
import math

import numpy as np

import config

CV_DIR = config.REPORTS_DIR / "rl_cv"
RATIO = 10
N_FOLDS = 5


def fold_units(fold: int) -> tuple:
    """(train_units, eval_units) for one fold: eval = a block of 20 consecutive engines."""
    eval_units = list(range(20 * fold + 1, 20 * fold + 21))
    train_units = [u for u in range(1, 101) if u not in eval_units]
    return train_units, eval_units


def _envs(fold):
    from src.rl.env import MaintenanceEnv, load_predictions
    episodes = load_predictions()
    train_units, eval_units = fold_units(fold)
    c_m, c_f = config.C_M, RATIO * config.C_M
    train_env = MaintenanceEnv(episodes, c_m, c_f, units=train_units, random_start=True)
    eval_env = MaintenanceEnv(episodes, c_m, c_f)
    return episodes, train_units, eval_units, train_env, eval_env, c_m, c_f


def run_baselines(fold: int):
    """Fixed schedule, threshold rule, oracle and Q-learning (3 seeds) for one fold."""
    from src.rl.baselines import fixed_schedule, oracle, run_episode, threshold_rule, tune_fixed, tune_threshold
    from src.rl.qlearning import q_policy, train_qlearning
    _, train_units, eval_units, train_env, eval_env, _, _ = _envs(fold)

    def per_engine(policy):
        return [run_episode(eval_env, u, policy) for u in eval_units]

    k, n = tune_threshold(train_env, train_units), tune_fixed(train_env, train_units)
    out = {"fold": fold, "eval_units": eval_units, "threshold_k": k, "fixed_n": n,
           "Fixed schedule": per_engine(fixed_schedule(n)),
           "Threshold rule": per_engine(threshold_rule(k)),
           "Oracle": per_engine(oracle()),
           "Q-learning": {str(s): per_engine(q_policy(train_qlearning(train_env, seed=s))) for s in config.SEEDS}}
    CV_DIR.mkdir(parents=True, exist_ok=True)
    (CV_DIR / f"fold{fold}_baselines.json").write_text(json.dumps(out, indent=1))
    print(f"fold {fold}: k={k} N={n} saved", flush=True)


def run_dqn(fold: int, seed: int, steps=150_000):
    """Train one DQN on the fold's 80 training engines; store per-engine outcomes."""
    from src.rl.dqn import q_network_outcomes, train_dqn
    episodes, _, eval_units, train_env, _, c_m, c_f = _envs(fold)
    agent, log = train_dqn(train_env, total_steps=steps, seed=seed)
    rows = q_network_outcomes(agent.q, episodes, eval_units, c_m, c_f)
    out = {"fold": fold, "seed": seed, "selected_step": log["selected_step"], "engines": rows}
    CV_DIR.mkdir(parents=True, exist_ok=True)
    (CV_DIR / f"fold{fold}_dqn_s{seed}.json").write_text(json.dumps(out, indent=1))
    fails = sum(r["failed"] for r in rows)
    print(f"fold {fold} seed {seed}: {fails} failures / 20, "
          f"reward {np.mean([r['reward'] for r in rows]):.1f}", flush=True)


# ---- Merge and report ------------------------------------------------------
def wilson_ci(k: int, n: int, z=1.96) -> tuple:
    """95 % Wilson interval for a proportion k/n; sensible even when k = 0."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load_all() -> dict:
    """{policy: {seed or 'all': [engine rows over all 100 engines]}} plus per-fold tuned values."""
    pol = {p: {"all": []} for p in ["Fixed schedule", "Threshold rule", "Oracle"]}
    pol["Q-learning"], pol["DQN"] = {}, {}
    tuned = []
    for f in range(N_FOLDS):
        b = json.loads((CV_DIR / f"fold{f}_baselines.json").read_text())
        tuned.append((f, b["threshold_k"], b["fixed_n"]))
        for p in ["Fixed schedule", "Threshold rule", "Oracle"]:
            pol[p]["all"] += b[p]
        for s, rows in b["Q-learning"].items():
            pol["Q-learning"].setdefault(s, []).extend(rows)
        for s in config.SEEDS:
            d = json.loads((CV_DIR / f"fold{f}_dqn_s{s}.json").read_text())
            pol["DQN"].setdefault(str(s), []).extend(d["engines"])
    return {"policies": pol, "tuned": tuned}


def summarise(runs: dict) -> dict:
    """Failures out of 100 and mean reward / wasted life; mean and spread over seeds."""
    fails = [sum(r["failed"] for r in rows) for rows in runs.values()]
    reward = [float(np.mean([r["reward"] for r in rows])) for rows in runs.values()]
    wasted = [float(np.mean([r["wasted_life"] for r in rows])) for rows in runs.values()]
    n = len(next(iter(runs.values())))
    return {"n_engines": n, "failures": fails, "failures_mean": float(np.mean(fails)),
            "reward_mean": float(np.mean(reward)), "reward_std_seeds": float(np.std(reward)),
            "wasted_mean": float(np.mean(wasted)), "wasted_std_seeds": float(np.std(wasted))}


def paired_vs_threshold(pol: dict, name: str) -> dict:
    """Per-engine reward difference (policy, averaged over seeds) minus threshold rule.

    The same 100 engines face both policies, so comparing engine by engine
    removes the engine-to-engine variation that dominates a plain mean.
    """
    def by_unit(rows):
        return {r["unit"]: r["reward"] for r in rows}
    thr = by_unit(pol["Threshold rule"]["all"])
    seeds = [by_unit(rows) for rows in pol[name].values()]
    diff = np.array([np.mean([s[u] for s in seeds]) - thr[u] for u in sorted(thr)])
    half = 1.984 * diff.std(ddof=1) / math.sqrt(len(diff))          # t(99) 95 % interval
    return {"mean_diff": float(diff.mean()), "ci95": [float(diff.mean() - half), float(diff.mean() + half)],
            "better": int((diff > 0.5).sum()), "worse": int((diff < -0.5).sum()),
            "tie": int((abs(diff) <= 0.5).sum())}


def report():
    data = load_all()
    pol = data["policies"]
    order = ["Fixed schedule", "Threshold rule", "Q-learning", "DQN", "Oracle"]
    summ = {p: summarise(pol[p]) for p in order}
    paired = {p: paired_vs_threshold(pol, p) for p in ["Q-learning", "DQN"]}

    md = [f"### 5-fold engine cross-validation, C_f/C_m = {RATIO} (every engine evaluated once, unseen)", "",
          "Failures are counted out of 100 engines. Q-learning and DQN: mean over 3 seeds, "
          "per-seed counts in brackets. The 95 % interval is the Wilson interval for the failure rate "
          "(for seeded policies: of the pooled 300 engine-runs, which is optimistic because seeds share engines).",
          "", "| Policy | Failures / 100 | 95 % interval (%) | Avg wasted life | Avg reward |", "|---|---|---|---|---|"]
    for p in order:
        s = summ[p]
        n_runs = s["n_engines"] * len(s["failures"])
        lo, hi = wilson_ci(int(sum(s["failures"])), n_runs)
        f_txt = f"{s['failures_mean']:.1f}" + (f" ({', '.join(map(str, s['failures']))})" if len(s["failures"]) > 1 else "")
        sd = lambda v: f" ± {v:.1f}" if len(s["failures"]) > 1 else ""
        md.append(f"| {p} | {f_txt} | {100 * lo:.1f}–{100 * hi:.1f} | {s['wasted_mean']:.1f}{sd(s['wasted_std_seeds'])} "
                  f"| {s['reward_mean']:.1f}{sd(s['reward_std_seeds'])} |")
    md += ["", "Paired comparison with the threshold rule (reward per engine, policy minus rule, "
           "same 100 engines; a difference within ±0.5 counts as a tie):", "",
           "| Policy | Mean difference | 95 % CI | Engines better / tie / worse |", "|---|---|---|---|"]
    for p, d in paired.items():
        md.append(f"| {p} | {d['mean_diff']:+.1f} | {d['ci95'][0]:+.1f} to {d['ci95'][1]:+.1f} "
                  f"| {d['better']} / {d['tie']} / {d['worse']} |")
    md += ["", "Tuned on each fold's 80 training engines: " +
           ", ".join(f"fold {f} k={k} N={n}" for f, k, n in data["tuned"]), ""]
    (config.REPORTS_DIR / "rl_cv_results.md").write_text("\n".join(md), encoding="utf-8")
    (config.REPORTS_DIR / "rl_cv_results.json").write_text(json.dumps({"summary": summ, "paired": paired,
                                                                        "tuned": data["tuned"]}, indent=2))
    print("\n".join(md))
    _figure(summ)


def _figure(summ):
    """Failures out of 100 and average reward per policy, seed range as error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = list(summ)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, label in [(axes[0], "failures", "Failed engines (out of 100)"),
                           (axes[1], "reward", "Avg reward per engine")]:
        if key == "failures":
            vals = [summ[p]["failures_mean"] for p in order]
            lo = [summ[p]["failures_mean"] - min(summ[p]["failures"]) for p in order]
            hi = [max(summ[p]["failures"]) - summ[p]["failures_mean"] for p in order]
            err = [lo, hi]
        else:
            vals = [summ[p]["reward_mean"] for p in order]
            err = [summ[p]["reward_std_seeds"] for p in order]
        bars = ax.bar(range(len(order)), vals, yerr=err, capsize=4, color=[f"C{i}" for i in range(len(order))])
        # value labels, so a zero bar still reads as "0" rather than as missing
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=3, fontsize=9)
        ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
        ax.set_ylabel(label)
        ax.margins(y=0.15)
    fig.suptitle("5-fold engine cross-validation, all 100 engines unseen (C_f/C_m = 10; bars = seed range / std)")
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "rl_cv_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--dqn-seed", type=int)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.baselines:
        run_baselines(a.fold)
    if a.dqn_seed is not None:
        run_dqn(a.fold, a.dqn_seed, a.steps)
    if a.report:
        report()
