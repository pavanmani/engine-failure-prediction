"""Tabular Q-learning on discretised predicted RUL (PLAN.md s4, course Session 8).

State  = which 5-cycle bin the predicted RUL falls in (26 bins: 0-4, 5-9, ... 125+)
Action = 0 continue / 1 maintain
Update : Q[s,a] += alpha * (r + gamma * max_a' Q[s',a'] - Q[s,a])
"""
import numpy as np

import config
from src.rl.env import EXPLORE_P_MAINTAIN, MaintenanceEnv

N_BINS = 26
BIN_WIDTH = 5


def to_state(pred_rul: float) -> int:
    """Predicted RUL (cycles) -> bin index 0..25."""
    return int(min(max(pred_rul, 0) // BIN_WIDTH, N_BINS - 1))


def train_qlearning(env: MaintenanceEnv, episodes=6000, alpha=0.1, gamma=0.99,
                    eps_start=1.0, eps_end=0.05, seed=config.SEED) -> np.ndarray:
    """Learn a Q-table by playing `episodes` random training engines."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    Q = np.zeros((N_BINS, 2))
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (0.7 * episodes))
        _, info = env.reset()
        s, done = to_state(info["pred_rul"]), False
        while not done:
            if rng.random() < eps:                        # explore (biased to "continue")
                a = int(rng.random() < EXPLORE_P_MAINTAIN)
            else:                                         # exploit
                a = int(Q[s, 1] > Q[s, 0])
            _, r, done, _, info = env.step(a)
            s2 = to_state(info["pred_rul"])
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s = s2
    return Q


def q_policy(Q: np.ndarray):
    """Greedy policy from a Q-table."""
    return lambda obs, info: int(Q[to_state(info["pred_rul"]), 1] > Q[to_state(info["pred_rul"]), 0])
