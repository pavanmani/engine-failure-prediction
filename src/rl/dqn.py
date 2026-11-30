"""Deep Q-Network for maintenance scheduling (PLAN.md s4).

Network : Dense(64) -> Dense(64) -> Dense(2)  (one Q-value per action)
Ingredients
  * replay buffer         : random old transitions break the correlation between
                            consecutive cycles, which stabilises learning
  * target network        : a frozen copy, synced every 500 steps, gives steady
                            regression targets
  * Double DQN target     : y = r + gamma * Q_target(s', argmax_a' Q_online(s', a'))
                            The ONLINE net picks the next action, the TARGET net
                            scores it. Plain DQN uses max_a' Q_target(s', a'), which
                            over-estimates: the max of noisy estimates is biased
                            upwards. Here that bias made "continue" look ~5-9 cycles
                            better than it was, so the agent maintained too late.
  * snapshot selection    : every few thousand steps the greedy policy is scored on
                            the TRAINING engines (from cycle 1, as in deployment) and
                            the best weights are kept. DQN performance oscillates
                            between snapshots; this removes the "last snapshot lottery".
  * epsilon-greedy        : explore early, exploit later (decays linearly)
  * Huber loss            : like MSE for small errors, but robust to big ones
Run quickly:  python -m src.rl.dqn   (trains one agent, prints eval)
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config
from src.rl.env import EXPLORE_P_MAINTAIN, MaintenanceEnv, episode_observations, outcome_from_first_action

REWARD_SCALE = 0.01   # keeps Q-values small (~1-3) so the network trains smoothly


def build_q_network() -> keras.Model:
    return keras.Sequential([
        layers.Input(shape=(3,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(2),
    ])


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', done) transitions."""

    def __init__(self, capacity=20_000):
        self.cap, self.n, self.i = capacity, 0, 0
        self.s = np.zeros((capacity, 3), np.float32)
        self.s2 = np.zeros((capacity, 3), np.float32)
        self.a = np.zeros(capacity, np.int32)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)

    def add(self, s, a, r, s2, d):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.n, batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


class DQNAgent:
    def __init__(self, gamma=0.99, lr=1e-3, double=True):
        self.gamma, self.double = gamma, double
        self.q, self.target = build_q_network(), build_q_network()
        self.target.set_weights(self.q.get_weights())
        self.opt = keras.optimizers.Adam(lr)
        self.huber = keras.losses.Huber()

    @tf.function
    def _greedy(self, s):
        return tf.argmax(self.q(s, training=False), axis=1)

    def act(self, obs) -> int:
        """Greedy action for one observation."""
        return int(self._greedy(tf.constant(obs[None], tf.float32))[0])

    @tf.function
    def _train_step(self, s, a, r, s2, d):
        """One gradient step on a minibatch (the heart of DQN).

        d = 1 for terminal transitions (maintenance or failure): the target is
        then just the reward, with no bootstrapped future value.
        """
        q_target_next = self.target(s2, training=False)
        if self.double:   # online net chooses a', target net evaluates it
            a_next = tf.argmax(self.q(s2, training=False), axis=1)
            q_next = tf.reduce_sum(q_target_next * tf.one_hot(a_next, 2), axis=1)
        else:             # plain DQN: max over the target net (biased upwards)
            q_next = tf.reduce_max(q_target_next, axis=1)
        y = r + self.gamma * (1.0 - d) * q_next
        with tf.GradientTape() as tape:
            q_all = self.q(s, training=True)
            q_sa = tf.reduce_sum(q_all * tf.one_hot(a, 2), axis=1)   # Q(s, a taken)
            loss = self.huber(y, q_sa)
        grads = tape.gradient(loss, self.q.trainable_variables)
        self.opt.apply_gradients(zip(grads, self.q.trainable_variables))
        return loss

    def policy(self):
        return lambda obs, info: self.act(obs)


def q_network_outcomes(q_net, episodes: dict, units, c_m, c_f) -> list:
    """Per-engine outcome of q_net's greedy policy, all engines scored in ONE batch.

    Gives exactly the same numbers as stepping the env with baselines.run_episode
    (checked in tools/diagnose_dqn.py) but ~100x faster, which makes snapshot
    selection during training affordable.
    """
    obs = [episode_observations(episodes[u][1]) for u in units]
    q = q_net(np.concatenate(obs), training=False).numpy()
    rows, start = [], 0
    for u, o in zip(units, obs):
        qu = q[start: start + len(o)]
        start += len(o)
        rows.append({"unit": int(u), **outcome_from_first_action(episodes[u][0], qu[:, 1] > qu[:, 0], c_m, c_f)})
    return rows


def evaluate_q_network(q_net, episodes: dict, units, c_m, c_f) -> dict:
    """Average the per-engine outcomes of q_net's greedy policy (PLAN.md s4 metrics)."""
    rows = q_network_outcomes(q_net, episodes, units, c_m, c_f)
    return {"failure_rate_pct": 100 * float(np.mean([r["failed"] for r in rows])),
            "avg_wasted_life": float(np.mean([r["wasted_life"] for r in rows])),
            "avg_reward": float(np.mean([r["reward"] for r in rows])),
            "n_engines": len(rows)}


def train_dqn(env: MaintenanceEnv, total_steps=150_000, batch=128, warmup=1_000, train_every=2,
              target_sync=500, eps_start=1.0, eps_end=0.05, eps_decay_frac=0.4,
              seed=config.SEED, log_every=0, reward_scale=REWARD_SCALE, lr=1e-3,
              double=True, buffer_size=100_000, select_every=5_000) -> tuple:
    """Train a DQN by interacting with `env` (its engines = the training engines).

    select_every > 0 keeps the snapshot with the best greedy reward on the
    training engines (scored every `select_every` steps); 0 keeps the last one.
    Returns (agent, log dict).
    """
    keras.backend.clear_session()
    config.set_seeds(seed)
    rng = np.random.default_rng(seed)
    agent, buf = DQNAgent(lr=lr, double=double), ReplayBuffer(buffer_size)
    obs, _ = env.reset(seed=seed)
    losses, ep_returns, ep_ret = [], [], 0.0
    best = {"score": -np.inf, "step": None, "weights": None}
    snapshots = []

    for step in range(1, total_steps + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (eps_decay_frac * total_steps))
        if rng.random() < eps:
            a = int(rng.random() < EXPLORE_P_MAINTAIN)     # explore, biased to "continue"
        else:
            a = agent.act(obs)
        obs2, r, done, _, _ = env.step(a)
        buf.add(obs, a, r * reward_scale, obs2, float(done))
        ep_ret += r
        obs = obs2
        if done:
            ep_returns.append(ep_ret)
            obs, _ = env.reset()
            ep_ret = 0.0

        if buf.n >= warmup and step % train_every == 0:
            s, aa, rr, s2, d = buf.sample(batch, rng)
            loss = agent._train_step(tf.constant(s), tf.constant(aa), tf.constant(rr),
                                     tf.constant(s2), tf.constant(d))
            losses.append(float(loss))
        if step % target_sync == 0:
            agent.target.set_weights(agent.q.get_weights())   # refresh the frozen copy
        if select_every and step % select_every == 0 and buf.n >= warmup:
            m = evaluate_q_network(agent.q, env.episodes, env.units, env.c_m, env.c_f)
            snapshots.append({"step": step, **m})
            if m["avg_reward"] > best["score"]:
                best = {"score": m["avg_reward"], "step": step, "weights": agent.q.get_weights()}
        if log_every and step % log_every == 0:
            print(f"step {step:6d} eps {eps:.2f} loss {np.mean(losses[-200:]):.4f} "
                  f"mean ep return {np.mean(ep_returns[-100:]):.1f}", flush=True)

    if best["weights"] is not None:
        agent.q.set_weights(best["weights"])
    return agent, {"loss": losses, "ep_returns": ep_returns, "snapshots": snapshots,
                   "selected_step": best["step"] if best["weights"] is not None else total_steps}


if __name__ == "__main__":
    import sys
    from src.rl.baselines import EVAL_UNITS, TRAIN_UNITS
    from src.rl.env import load_predictions, stub_episodes
    eps = stub_episodes(15) if "--stub" in sys.argv else load_predictions()
    env = MaintenanceEnv(eps, config.C_M, config.C_F, units=TRAIN_UNITS, random_start=True)
    agent, log = train_dqn(env, log_every=10_000)
    print("selected snapshot at step", log["selected_step"])
    print("eval:", evaluate_q_network(agent.q, eps, EVAL_UNITS, config.C_M, config.C_F))
