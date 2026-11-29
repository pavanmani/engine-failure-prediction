"""Rule-based maintenance policies + the generic policy evaluator (PLAN.md s4).

A policy is any function  policy(obs, info) -> 0 (continue) | 1 (maintain).
`info` carries cycle / pred_rul / true_rul; only the oracle may read true_rul.
"""
import numpy as np

import config
from src.rl.env import MaintenanceEnv

TRAIN_UNITS = list(range(1, 81))     # RL trains on engines 1-80 ...
EVAL_UNITS = list(range(81, 101))    # ... and is evaluated on engines 81-100


# ---- Policies --------------------------------------------------------------
def fixed_schedule(n_cycles):
    """Traditional time-based maintenance: service every `n_cycles` cycles."""
    return lambda obs, info: int(info["cycle"] >= n_cycles)


def threshold_rule(k):
    """Maintain as soon as the PREDICTED RUL drops below k cycles."""
    return lambda obs, info: int(info["pred_rul"] < k)


def oracle():
    """Upper bound: knows the true RUL, maintains exactly one cycle before failure."""
    return lambda obs, info: int(info["true_rul"] <= 1)


# ---- Evaluation ------------------------------------------------------------
def run_episode(env: MaintenanceEnv, unit: int, policy) -> dict:
    """Play one engine's life with `policy`; return what happened."""
    obs, info = env.reset(options={"unit": unit})
    total, done = 0.0, False
    while not done:
        obs, r, done, _, info = env.step(policy(obs, info))
        total += r
    return {"unit": unit, "cycle": info["cycle"], "failed": bool(info["failed"]),
            # life thrown away: true RUL left when we serviced (0 if it failed)
            "wasted_life": 0.0 if info["failed"] else info["true_rul"],
            "reward": total}


def evaluate_policy(env: MaintenanceEnv, units, policy) -> dict:
    """Average the per-engine outcomes into the RL metrics of PLAN.md s4."""
    rows = [run_episode(env, u, policy) for u in units]
    return {"failure_rate_pct": 100 * float(np.mean([r["failed"] for r in rows])),
            "avg_wasted_life": float(np.mean([r["wasted_life"] for r in rows])),
            "avg_reward": float(np.mean([r["reward"] for r in rows])),
            "n_engines": len(rows)}


# ---- Tuning on training engines -------------------------------------------
def tune_threshold(env, train_units, ks=range(0, 126)):
    """Best k by average reward on the TRAINING engines (never the eval ones)."""
    scores = [(evaluate_policy(env, train_units, threshold_rule(k))["avg_reward"], k) for k in ks]
    return max(scores)[1]


def tune_fixed(env, train_units, ns=range(5, 365, 5)):
    """Best fixed interval N by average reward on the training engines."""
    scores = [(evaluate_policy(env, train_units, fixed_schedule(n))["avg_reward"], n) for n in ns]
    return max(scores)[1]


if __name__ == "__main__":
    from src.rl.env import stub_episodes
    env = MaintenanceEnv(stub_episodes(sigma=15), config.C_M, config.C_F)
    k, n = tune_threshold(env, TRAIN_UNITS), tune_fixed(env, TRAIN_UNITS)
    print("stub sigma=15  k =", k, " N =", n)
    for name, pol in [("fixed", fixed_schedule(n)), ("threshold", threshold_rule(k)), ("oracle", oracle())]:
        print(f"{name:10s}", evaluate_policy(env, EVAL_UNITS, pol))
