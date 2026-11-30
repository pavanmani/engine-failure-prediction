"""MaintenanceEnv: one episode = one engine's life (PLAN.md s4).

Each cycle the agent sees the model's RUL *prediction* (not the truth) and
chooses 0 = continue or 1 = schedule maintenance.

Rewards
    continue, engine survives this cycle ......  +1      (episode goes on)
    schedule maintenance ......................  -C_m    (episode ends)
    continue on the engine's last cycle .......  -C_f    (failure, episode ends)

Data source: a dict {unit: (true_rul[T], pred_rul[T])}, built either from
data/processed/predictions.csv (real model output) or from `stub_episodes`
(true RUL + Gaussian noise) for testing.

Run the self-test:  python -m src.rl.env
"""
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

import config

CYCLE_SCALE = 400.0   # cycle / 400 is the "life elapsed" feature
SLOPE_LAG = 5         # slope of predicted RUL over the last 5 cycles
# When an agent explores it picks "maintain" only this often. A fair coin would
# end almost every episode within ~2 cycles and the agent would never see the
# risky late-life states where the real decision is made.
EXPLORE_P_MAINTAIN = 0.05
# Cycle-to-cycle correlation of the stub's noise. Measured on the real CNN-LSTM
# out-of-fold errors (pred - capped true RUL): autocorrelation 0.97 at lag 1,
# 0.82 at lag 5, 0.62 at lag 10. AR(1) with rho = 0.95 gives 0.95 / 0.77 / 0.60.
STUB_RHO = 0.95


# ---- Data sources ----------------------------------------------------------
def load_predictions(path=config.PREDICTIONS_PATH) -> dict:
    """predictions.csv (unit, cycle, true_rul, pred_rul, fold) -> episodes dict."""
    df = pd.read_csv(path).sort_values(["unit", "cycle"])
    return {int(u): (g["true_rul"].to_numpy(float), g["pred_rul"].to_numpy(float))
            for u, g in df.groupby("unit")}


def stub_episodes(sigma=15.0, seed=config.SEED, rho=STUB_RHO) -> dict:
    """Stub predictor: pred = true RUL (capped) + time-correlated Gaussian noise.

    The noise is an AR(1) process, e[t] = rho * e[t-1] + sqrt(1 - rho^2) * sigma * z[t],
    so every cycle's error has standard deviation sigma but consecutive errors
    are similar, as with a real model (see STUB_RHO). Independent noise each
    cycle would be unrealistic: a rule then gets many independent chances to see
    a low prediction before failure and almost never misses, at any sigma.
    The prediction is not clipped at 0 (the real model can also go slightly
    negative); clipping made "predicted RUL < 1" an artificial failure detector.

    Uses the real engine lifetimes from the training file, so it can be used
    before any model exists and for noise-sensitivity experiments.
    """
    rng = np.random.default_rng(seed)
    lives = pd.read_csv(config.TRAIN_FILE, sep=r"\s+", header=None).iloc[:, 0] \
        .value_counts().sort_index()
    eps = {}
    for unit, T in lives.items():
        true = np.arange(T - 1, -1, -1, dtype=float)
        z = rng.normal(0, 1, T)
        err = np.empty(T)
        err[0] = sigma * z[0]
        for t in range(1, T):
            err[t] = rho * err[t - 1] + np.sqrt(1 - rho ** 2) * sigma * z[t]
        eps[int(unit)] = (true, np.clip(true, 0, config.RUL_CAP) + err)
    return eps


def episode_observations(pred: np.ndarray) -> np.ndarray:
    """All observations of one engine at once, shape (T, 3).

    The observation at cycle t depends only on the predictions, never on past
    actions (an action can only END the episode). So a greedy policy can be
    evaluated by scoring every cycle in one batch, instead of stepping the env
    cycle by cycle. Must match MaintenanceEnv._obs (checked in the self-test).
    """
    t = np.arange(len(pred))
    slope = (pred - pred[np.maximum(0, t - SLOPE_LAG)]) / SLOPE_LAG
    slope = np.clip(slope, -5, 5) / 5
    return np.stack([pred / config.RUL_CAP, slope, (t + 1) / CYCLE_SCALE], axis=1).astype(np.float32)


def outcome_from_first_action(true: np.ndarray, maintain: np.ndarray, c_m: float, c_f: float) -> dict:
    """Episode outcome when the policy maintains at the first cycle where maintain[t] is True.

    Same reward accounting as MaintenanceEnv: +1 per survived cycle, then -C_m
    (maintained) or -C_f (continued on the last cycle = failure).
    """
    T = len(true)
    if maintain.any():
        i = int(np.argmax(maintain))
        return {"cycle": i + 1, "failed": False, "wasted_life": float(true[i]), "reward": i - c_m}
    return {"cycle": T, "failed": True, "wasted_life": 0.0, "reward": (T - 1) - c_f}


# ---- Environment -----------------------------------------------------------
class MaintenanceEnv(gym.Env):
    def __init__(self, episodes: dict, c_m=config.C_M, c_f=config.C_F, units=None, seed=config.SEED,
                 random_start=False):
        super().__init__()
        # Exploring starts (training only): begin each episode at a random cycle so the
        # agent sees the rare, decisive late-life states as often as early-life ones.
        self.random_start = random_start
        self.episodes = episodes
        self.units = sorted(units if units is not None else episodes)
        self.c_m, self.c_f = float(c_m), float(c_f)
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-1.0, 3.0, shape=(3,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.unit = self.true = self.pred = None
        self.t = 0

    # -- helpers
    def _obs(self) -> np.ndarray:
        """State (3 floats): predicted RUL/125, slope of prediction, cycle/400."""
        t, p = self.t, self.pred
        slope = (p[t] - p[max(0, t - SLOPE_LAG)]) / SLOPE_LAG       # cycles per cycle
        slope = np.clip(slope, -5, 5) / 5                           # scaled to [-1, 1]
        return np.array([p[t] / config.RUL_CAP, slope, (t + 1) / CYCLE_SCALE], dtype=np.float32)

    def _info(self) -> dict:
        return {"unit": self.unit, "cycle": self.t + 1,
                "true_rul": float(self.true[self.t]), "pred_rul": float(self.pred[self.t])}

    # -- gym API
    def reset(self, *, seed=None, options=None):
        """Start an episode: a given engine (options={'unit': u}) or a random one."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        unit = unit_given = (options or {}).get("unit")
        if unit is None:
            unit = int(self.rng.choice(self.units))
        self.unit = unit
        self.true, self.pred = self.episodes[unit]
        self.t = int(self.rng.integers(0, len(self.true))) if (self.random_start and unit_given is None) else 0
        return self._obs(), self._info()

    def step(self, action: int):
        info = self._info()
        if action == 1:                                   # schedule maintenance now
            info.update(maintained=True, failed=False)
            return self._obs(), -self.c_m, True, False, info
        if self.t == len(self.true) - 1:                  # kept running to the end
            info.update(maintained=False, failed=True)
            return self._obs(), -self.c_f, True, False, info
        self.t += 1                                       # survived one more cycle
        return self._obs(), 1.0, False, False, self._info()


# ---- Self-test -------------------------------------------------------------
if __name__ == "__main__":
    env = MaintenanceEnv(stub_episodes(sigma=0.0), c_m=20, c_f=200)

    # 1) never maintain -> must fail on the last cycle
    obs, info = env.reset(options={"unit": 1})
    T, total, done = len(env.true), 0.0, False
    while not done:
        obs, r, done, _, info = env.step(0)
        total += r
    assert info["failed"] and info["true_rul"] == 0 and total == (T - 1) - 200, total

    # 2) maintain immediately -> -C_m
    env.reset(options={"unit": 1})
    _, r, done, _, info = env.step(1)
    assert r == -20 and done and not info["failed"]

    # 3) observation is bounded and has 3 floats
    obs, _ = env.reset(options={"unit": 2})
    assert obs.shape == (3,) and env.observation_space.contains(obs)

    # 4) the batched observations match stepping the env cycle by cycle
    noisy = MaintenanceEnv(stub_episodes(sigma=15.0), c_m=20, c_f=200)
    obs, _ = noisy.reset(options={"unit": 3})
    stepped = [obs]
    for _ in range(len(noisy.true) - 1):
        stepped.append(noisy.step(0)[0])
    assert np.allclose(np.array(stepped), episode_observations(noisy.pred), atol=1e-6)

    # 5) exploring starts only apply to random-engine resets, never to a chosen engine
    rs = MaintenanceEnv(stub_episodes(sigma=0.0), random_start=True)
    assert rs.reset(options={"unit": 1})[1]["cycle"] == 1
    assert len({rs.reset()[1]["cycle"] for _ in range(50)}) > 1
    print("MaintenanceEnv self-test passed (T of engine 1 =", T, ")")
