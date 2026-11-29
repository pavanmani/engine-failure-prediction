"""Diagnose why the DQN fails engines the threshold rule saves.

    python tools/diagnose_dqn.py [--ratio 10] [--prefix dqn]

For each saved DQN seed it reports:
  1. failures on train (1-80) and eval (81-100) engines, recomputed with the
     batched evaluator (and checked against the stored results);
  2. for failed engines: predicted RUL and the Q-gap Q(maintain)-Q(continue)
     over the last cycles (did it never fire, or nearly fire?);
  3. over-estimation: Q(s, continue) vs the actual discounted return of
     continuing then following the greedy policy, near end of life.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.rl.baselines import EVAL_UNITS, TRAIN_UNITS  # noqa: E402
from src.rl.env import episode_observations, load_predictions, outcome_from_first_action  # noqa: E402

GAMMA, SCALE = 0.99, 0.01


def mc_return_continue(true, maintain, t, c_m, c_f):
    """Discounted (unscaled) return of: continue at t, then act greedily from t+1."""
    T, g, ret = len(true), 1.0, 0.0
    if t == T - 1:
        return -c_f
    ret += 1.0          # survived cycle t
    for u in range(t + 1, T):
        g *= GAMMA
        if maintain[u]:
            return ret + g * -c_m
        if u == T - 1:
            return ret + g * -c_f
        ret += g
    return ret


def main():
    from tensorflow import keras
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=int, default=10)
    ap.add_argument("--prefix", default="dqn")
    ap.add_argument("--dir", default=None, help="folder with the .keras files (default models/)")
    a = ap.parse_args()
    c_m, c_f = config.C_M, a.ratio * config.C_M
    eps = load_predictions()
    stored = json.loads((config.REPORTS_DIR / f"rl_ratio_{a.ratio}.json").read_text())

    for i, seed in enumerate(config.SEEDS):
        path = Path(a.dir or config.MODELS_DIR) / f"{a.prefix}_cr{a.ratio}_s{seed}.keras"
        q_net = keras.models.load_model(path, compile=False)
        print(f"\n===== {path.name} =====")
        over = []
        for label, units in [("train", TRAIN_UNITS), ("eval", EVAL_UNITS)]:
            outs, fails = [], []
            for u in units:
                true, pred = eps[u]
                q = q_net(episode_observations(pred), training=False).numpy() / SCALE
                maintain = q[:, 1] > q[:, 0]
                o = outcome_from_first_action(true, maintain, c_m, c_f)
                outs.append(o)
                if o["failed"]:
                    gap = q[-8:, 1] - q[-8:, 0]
                    fails.append((u, len(true), np.round(pred[-8:]).astype(int).tolist(),
                                  np.round(gap, 1).tolist()))
                # over-estimation check on states 1..30 cycles before failure
                for t in range(max(0, len(true) - 30), len(true)):
                    over.append((true[t], q[t, 0], mc_return_continue(true, maintain, t, c_m, c_f)))
            fr = 100 * np.mean([o["failed"] for o in outs])
            rw = np.mean([o["reward"] for o in outs])
            wl = np.mean([o["wasted_life"] for o in outs])
            print(f"{label:5s}: failure {fr:5.1f}%  wasted {wl:5.1f}  reward {rw:6.1f}")
            if label == "eval" and a.prefix == "dqn":
                ref = stored["DQN_per_seed"][i]
                assert abs(ref["avg_reward"] - rw) < 1e-6, (ref, rw)   # batched == env stepping
            for u, T, p, gap in fails:
                print(f"   FAIL engine {u:3d} (T={T}): pred last 8 = {p}")
                print(f"        Q(maint)-Q(cont) last 8 = {gap}")
        over = np.array(over)
        for lo, hi in [(0, 4), (5, 9), (10, 19), (20, 29)]:
            m = (over[:, 0] >= lo) & (over[:, 0] <= hi)
            print(f"   true RUL {lo:2d}-{hi:2d}: mean Q(cont) {over[m, 1].mean():7.1f}  "
                  f"actual return {over[m, 2].mean():7.1f}  bias {over[m, 1].mean() - over[m, 2].mean():+6.1f}")


if __name__ == "__main__":
    main()
