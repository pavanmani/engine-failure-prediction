"""Train and compare all maintenance policies (PLAN.md s4).

    python -m src.rl.evaluate_policies --ratio 10   # one cost ratio C_f/C_m (run 2,5,10,20)
    python -m src.rl.evaluate_policies --noise      # stub-noise sensitivity (cheap)
    python -m src.rl.evaluate_policies --report     # merge results -> tables + figures

Protocol: baselines are tuned and agents trained on engines 1-80; every number
reported comes from the unseen engines 81-100 (out-of-fold predictions).
Maintenance cost C_m stays 20; the ratio sets C_f = ratio * C_m.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.rl.baselines import (EVAL_UNITS, TRAIN_UNITS, evaluate_policy, fixed_schedule, oracle,
                              threshold_rule, tune_fixed, tune_threshold)
from src.rl.dqn import evaluate_q_network, train_dqn
from src.rl.env import MaintenanceEnv, load_predictions, stub_episodes
from src.rl.qlearning import q_policy, train_qlearning

POLICIES = ["Fixed schedule", "Threshold rule", "Q-learning", "DQN", "Oracle"]
METRICS = ["failure_rate_pct", "avg_wasted_life", "avg_reward"]


def ratio_path(ratio):
    return config.REPORTS_DIR / f"rl_ratio_{ratio}.json"


# ---- One cost ratio --------------------------------------------------------
def run_ratio(ratio: int, dqn_steps=150_000, seeds=config.SEEDS, episodes=None):
    """Tune/train every policy at C_f = ratio * C_m and evaluate on engines 81-100."""
    c_m, c_f = config.C_M, ratio * config.C_M
    episodes = episodes or load_predictions()
    train_env = MaintenanceEnv(episodes, c_m, c_f, units=TRAIN_UNITS, random_start=True)
    eval_env = MaintenanceEnv(episodes, c_m, c_f)

    k = tune_threshold(train_env, TRAIN_UNITS)
    n = tune_fixed(train_env, TRAIN_UNITS)
    res = {"ratio": ratio, "c_m": c_m, "c_f": c_f, "threshold_k": k, "fixed_n": n,
           "Fixed schedule": evaluate_policy(eval_env, EVAL_UNITS, fixed_schedule(n)),
           "Threshold rule": evaluate_policy(eval_env, EVAL_UNITS, threshold_rule(k)),
           "Oracle": evaluate_policy(eval_env, EVAL_UNITS, oracle())}
    res.update(qlearning_seeds(train_env, eval_env, ratio, seeds))

    per_seed, curves = [], {}
    for s in seeds:
        agent, log = train_dqn(train_env, total_steps=dqn_steps, seed=s)
        per_seed.append({**evaluate_q_network(agent.q, episodes, EVAL_UNITS, c_m, c_f),
                         "selected_step": log["selected_step"]})
        agent.q.save(config.MODELS_DIR / f"dqn_cr{ratio}_s{s}.keras")
        if s == seeds[0]:
            curves = {"ep_returns": [float(x) for x in log["ep_returns"]],
                      "snapshots": log["snapshots"]}
        print(f"ratio {ratio} seed {s}: {per_seed[-1]}", flush=True)
    res["DQN"] = {m: float(np.mean([p[m] for p in per_seed])) for m in METRICS}
    res["DQN_std"] = {m: float(np.std([p[m] for p in per_seed])) for m in METRICS}
    res["DQN_per_seed"] = per_seed
    res["dqn_learning_curve"] = curves
    ratio_path(ratio).write_text(json.dumps(res, indent=2))
    print("saved", ratio_path(ratio))


def qlearning_seeds(train_env, eval_env, ratio, seeds=config.SEEDS) -> dict:
    """Train tabular Q-learning once per seed, like the DQN, and report mean +/- std.

    The Q-table of the first seed is saved for the dashboard/notebooks.
    """
    per_seed = []
    for s in seeds:
        Q = train_qlearning(train_env, seed=s)
        per_seed.append(evaluate_policy(eval_env, EVAL_UNITS, q_policy(Q)))
        if s == seeds[0]:
            config.MODELS_DIR.mkdir(exist_ok=True)
            np.save(config.MODELS_DIR / f"qtable_cr{ratio}.npy", Q)
    return {"Q-learning": {m: float(np.mean([p[m] for p in per_seed])) for m in METRICS},
            "Q-learning_std": {m: float(np.std([p[m] for p in per_seed])) for m in METRICS},
            "Q-learning_per_seed": per_seed}


def update_qlearning(ratio: int):
    """Re-run only Q-learning (3 seeds) in an existing rl_ratio_<r>.json; the DQN is untouched."""
    c_m, c_f = config.C_M, ratio * config.C_M
    episodes = load_predictions()
    train_env = MaintenanceEnv(episodes, c_m, c_f, units=TRAIN_UNITS, random_start=True)
    eval_env = MaintenanceEnv(episodes, c_m, c_f)
    res = json.loads(ratio_path(ratio).read_text())
    res.update(qlearning_seeds(train_env, eval_env, ratio))
    ratio_path(ratio).write_text(json.dumps(res, indent=2))
    print(f"ratio {ratio}: Q-learning per seed", [p["avg_reward"] for p in res["Q-learning_per_seed"]], flush=True)


# ---- Noise sensitivity (stub predictor) -----------------------------------
NOISE_SIGMAS = [0, 5, 10, 15, 25, 40]


def run_noise(sigmas=NOISE_SIGMAS, draws=config.SEEDS):
    """How do the rule and Q-learning behave as prediction noise sigma grows?

    Stub predictor = true RUL + time-correlated noise (env.stub_episodes).
    Each sigma is repeated for 3 independent noise draws (the draw seed is also
    the Q-learning seed); tuning on engines 1-80, evaluation on 81-100.
    """
    out = []
    for sigma in sigmas:
        per_draw = []
        for d in draws:
            eps = stub_episodes(sigma, seed=d)
            tr, ev = MaintenanceEnv(eps, units=TRAIN_UNITS, random_start=True), MaintenanceEnv(eps)
            k = tune_threshold(tr, TRAIN_UNITS)
            per_draw.append({"draw": d, "k": k,
                             "Threshold rule": evaluate_policy(ev, EVAL_UNITS, threshold_rule(k)),
                             "Q-learning": evaluate_policy(ev, EVAL_UNITS, q_policy(train_qlearning(tr, seed=d)))})
        row = {"sigma": sigma, "k": [p["k"] for p in per_draw], "per_draw": per_draw}
        for name in ["Threshold rule", "Q-learning"]:
            row[name] = {m: float(np.mean([p[name][m] for p in per_draw])) for m in METRICS}
            row[f"{name}_std"] = {m: float(np.std([p[name][m] for p in per_draw])) for m in METRICS}
        out.append(row)
        print(sigma, row["k"], row["Threshold rule"]["failure_rate_pct"], row["Q-learning"]["failure_rate_pct"],
              flush=True)
    (config.REPORTS_DIR / "rl_noise.json").write_text(json.dumps(out, indent=2))


# ---- Report: tables and figures -------------------------------------------
def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def report():
    res = {r: json.loads(ratio_path(r).read_text()) for r in config.COST_RATIOS if ratio_path(r).exists()}
    labels = {"failure_rate_pct": "Failure rate (%)", "avg_wasted_life": "Avg wasted life (cycles)",
              "avg_reward": "Avg reward per engine"}

    # Markdown tables for every ratio
    md = []
    for r, d in res.items():
        md += [f"### Cost ratio C_f/C_m = {r} (C_m={d['c_m']}, C_f={d['c_f']}); threshold k={d['threshold_k']}, "
               f"fixed N={d['fixed_n']}", "", "| Policy | Failure rate (%) | Avg wasted life | Avg reward |",
               "|---|---|---|---|"]
        for p in POLICIES:
            m = d[p]
            if f"{p}_std" in d:          # seeded policies (DQN, Q-learning): mean ± std over 3 seeds
                s = d[f"{p}_std"]
                cells = [f"{m[x]:.1f} ± {s[x]:.1f}" for x in METRICS]
            else:
                cells = [f"{m[x]:.1f}" for x in METRICS]
            md.append(f"| {p} | " + " | ".join(cells) + " |")
        md.append("")
    (config.REPORTS_DIR / "rl_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    # Figure 1: policy comparison at the default ratio (10)
    if 10 in res:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, m in zip(axes, METRICS):
            vals = [res[10][p][m] for p in POLICIES]
            err = [res[10].get(f"{p}_std", {}).get(m, 0) for p in POLICIES]
            ax.bar(range(len(POLICIES)), vals, yerr=err, capsize=4, color=[f"C{i}" for i in range(5)])
            ax.set_xticks(range(len(POLICIES)), POLICIES, rotation=30, ha="right")
            ax.set_ylabel(labels[m])
        fig.suptitle("Maintenance policies on unseen engines 81-100 (C_f/C_m = 10)")
        _save(fig, "rl_policy_comparison.png")

    # Figure 2: cost-ratio sweep
    if len(res) > 1:
        ratios = sorted(res)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, m in zip(axes, METRICS):
            for i, p in enumerate(POLICIES):
                ax.plot(ratios, [res[r][p][m] for r in ratios], "o-", color=f"C{i}", label=p)
            ax.set_xscale("log")
            ax.minorticks_off()
            ax.set_xticks(ratios, [str(r) for r in ratios])
            ax.set_xlabel("Cost ratio C_f / C_m")
            ax.set_ylabel(labels[m])
        axes[0].legend(fontsize=7)
        fig.suptitle("Cost-ratio sweep on unseen engines 81-100 (C_m fixed at 20, C_f = ratio x C_m)")
        _save(fig, "rl_cost_sweep.png")

    # Figure 3: DQN learning curve (ratio 10, seed 42), smoothed episode return
    if 10 in res:
        curve = res[10]["dqn_learning_curve"]
        ret = np.array(curve["ep_returns"])
        sm = np.convolve(ret, np.ones(100) / 100, mode="valid")
        snaps = curve.get("snapshots", [])
        fig, axes = plt.subplots(1, 2 if snaps else 1, figsize=(12 if snaps else 6.5, 4))
        axes = np.atleast_1d(axes)
        axes[0].plot(sm)
        axes[0].set_xlabel("Training episode (exploring starts, epsilon-greedy)")
        axes[0].set_ylabel("Episode return (100-episode mean)")
        axes[0].set_title("Training episodes")
        if snaps:
            # Greedy policy scored on the training engines every 5k steps: it
            # oscillates, which is why the best snapshot is kept, not the last.
            steps = [s["step"] for s in snaps]
            axes[1].plot(steps, [s["avg_reward"] for s in snaps], "o-", ms=3)
            sel = res[10]["DQN_per_seed"][0].get("selected_step")
            if sel:
                axes[1].axvline(sel, color="C3", ls="--", label=f"kept snapshot (step {sel})")
                axes[1].legend(fontsize=8)
            axes[1].set_xlabel("Environment step")
            axes[1].set_ylabel("Greedy avg reward, training engines 1-80")
            axes[1].set_title("Snapshot selection")
        fig.suptitle("DQN learning (C_f/C_m = 10, seed 42)")
        _save(fig, "rl_dqn_learning_curve.png")

    # Figure 4: noise sensitivity
    p = config.REPORTS_DIR / "rl_noise.json"
    if p.exists():
        rows = json.loads(p.read_text())
        sig = [r["sigma"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
        for name in ["Threshold rule", "Q-learning"]:
            for ax, m in zip(axes, METRICS):
                ax.errorbar(sig, [r[name][m] for r in rows], yerr=[r[f"{name}_std"][m] for r in rows],
                            fmt="o-", capsize=3, label=name)
        for ax, m in zip(axes, METRICS):
            ax.set_xlabel("Prediction error std sigma (cycles, AR(1) rho = 0.95)")
            ax.set_ylabel(labels[m])
        axes[0].legend()
        fig.suptitle("Sensitivity to prediction noise: stub predictor, engines 81-100, C_f/C_m = 10, "
                     "mean ± std over 3 noise draws")
        _save(fig, "rl_noise_sensitivity.png")
        md = ["### Noise sensitivity (stub predictor, C_f/C_m = 10, mean ± std over 3 noise draws)", "",
              "| sigma | Threshold k (per draw) | Rule fail % | Rule reward | Q-learning fail % | Q-learning reward |",
              "|---|---|---|---|---|---|"]
        for r in rows:
            t, ts, q, qs = r["Threshold rule"], r["Threshold rule_std"], r["Q-learning"], r["Q-learning_std"]
            md.append(f"| {r['sigma']} | {', '.join(map(str, r['k']))} "
                      f"| {t['failure_rate_pct']:.1f} ± {ts['failure_rate_pct']:.1f} | {t['avg_reward']:.1f} ± {ts['avg_reward']:.1f} "
                      f"| {q['failure_rate_pct']:.1f} ± {qs['failure_rate_pct']:.1f} | {q['avg_reward']:.1f} ± {qs['avg_reward']:.1f} |")
        (config.REPORTS_DIR / "rl_noise.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=int)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--qlearning-only", action="store_true",
                    help="with --ratio: only re-run Q-learning (3 seeds) in the existing results file")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.ratio and a.qlearning_only:
        update_qlearning(a.ratio)
    elif a.ratio:
        run_ratio(a.ratio, a.steps)
    if a.noise:
        run_noise()
    if a.report:
        report()
