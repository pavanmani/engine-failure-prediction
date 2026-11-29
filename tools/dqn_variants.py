"""Ablation: which DQN fix helps?  One run = one variant x one seed at one cost ratio.

    python tools/dqn_variants.py --variant ddqn_sel --seed 42 [--ratio 10]
    python tools/dqn_variants.py --summary [--ratio 10]

Variants (each adds one change to the previous):
    dqn           plain DQN target, last snapshot      (the original agent)
    ddqn          Double DQN target
    ddqn_sel      + keep best snapshot by TRAINING-engine reward
    ddqn_sel_buf  + replay buffer 100k instead of 20k (keeps rare failure transitions)

The variant is CHOSEN on training engines 1-80 only; engines 81-100 are
reported but never used for the choice.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

VARIANTS = {
    "dqn": dict(double=False, select_every=0),
    "ddqn": dict(double=True, select_every=0),
    "ddqn_sel": dict(double=True, select_every=5_000),
    "ddqn_sel_buf": dict(double=True, select_every=5_000, buffer_size=100_000),
}
OUT = config.REPORTS_DIR / "dqn_variants"


def run(variant, seed, ratio):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)   # many runs share the CPU
    tf.config.threading.set_inter_op_parallelism_threads(2)
    from src.rl.baselines import EVAL_UNITS, TRAIN_UNITS
    from src.rl.dqn import evaluate_q_network, train_dqn
    from src.rl.env import MaintenanceEnv, load_predictions

    c_m, c_f = config.C_M, ratio * config.C_M
    eps = load_predictions()
    env = MaintenanceEnv(eps, c_m, c_f, units=TRAIN_UNITS, random_start=True)
    agent, log = train_dqn(env, seed=seed, **VARIANTS[variant])
    res = {"variant": variant, "seed": seed, "ratio": ratio, "selected_step": log["selected_step"],
           "train": evaluate_q_network(agent.q, eps, TRAIN_UNITS, c_m, c_f),
           "eval": evaluate_q_network(agent.q, eps, EVAL_UNITS, c_m, c_f),
           "snapshots": log["snapshots"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{variant}_cr{ratio}_s{seed}.json").write_text(json.dumps(res, indent=2))
    agent.q.save(OUT / f"{variant}_cr{ratio}_s{seed}.keras")
    print(variant, seed, "train", res["train"], "eval", res["eval"], flush=True)


def summary(ratio):
    rows = []
    for v in VARIANTS:
        runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{v}_cr{ratio}_s*.json"))]
        if not runs:
            continue
        f = lambda split, m: (np.mean([r[split][m] for r in runs]), np.std([r[split][m] for r in runs]))
        rows.append((v, len(runs), f("train", "avg_reward"), f("train", "failure_rate_pct"),
                     f("eval", "avg_reward"), f("eval", "failure_rate_pct"), f("eval", "avg_wasted_life")))
    print(f"ratio {ratio}: variant | n | TRAIN reward | TRAIN fail% | EVAL reward | EVAL fail% | EVAL wasted")
    for v, n, tr, tf_, er, ef, ew in rows:
        print(f"{v:13s} {n} | {tr[0]:6.1f} ± {tr[1]:4.1f} | {tf_[0]:5.1f} ± {tf_[1]:4.1f} | "
              f"{er[0]:6.1f} ± {er[1]:4.1f} | {ef[0]:5.1f} ± {ef[1]:4.1f} | {ew[0]:5.1f} ± {ew[1]:4.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--ratio", type=int, default=10)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary(a.ratio) if a.summary else run(a.variant, a.seed, a.ratio)
