"""Run a trained DQN with plain NumPy, so the dashboard never has to import TensorFlow.

Why: TensorFlow's background threads slow the Streamlit server down enough that the
dashboard's playback timer stalls (measured: a minimal Streamlit app dropped from ~8 to
~2 updates per second just by loading TensorFlow). The DQN is a tiny network,
Dense(64, relu) -> Dense(64, relu) -> Dense(2), i.e. three matrix multiplications, so
NumPy runs it exactly and in well under a millisecond.

Export the weights once after training (this step does use TensorFlow):
    python -m src.rl.numpy_policy
This writes models/dqn_cr{ratio}_s{seed}.npz next to each saved .keras model and checks
that NumPy reproduces the Keras Q-values.
"""
from pathlib import Path

import numpy as np

import config


def weights_path(ratio: int, seed: int = config.SEEDS[0]) -> Path:
    return config.MODELS_DIR / f"dqn_cr{ratio}_s{seed}.npz"


def load_policy(ratio: int, seed: int = config.SEEDS[0]) -> list:
    """The network as a list of (weights, bias) pairs, one per Dense layer."""
    data = np.load(weights_path(ratio, seed))
    n_layers = len(data.files) // 2
    return [(data[f"W{i}"], data[f"b{i}"]) for i in range(n_layers)]


def q_values(policy: list, obs: np.ndarray) -> np.ndarray:
    """Q-values for a batch of observations, shape (T, 2): [continue, maintain].

    Same maths as the Keras model: ReLU after every layer except the last (linear).
    """
    x = obs.astype(np.float32)
    for i, (w, b) in enumerate(policy):
        x = x @ w + b
        if i < len(policy) - 1:
            x = np.maximum(x, 0.0)
    return x


def export_all(seed: int = config.SEEDS[0]) -> None:
    """Save each trained .keras DQN's weights as .npz and verify NumPy matches Keras."""
    from tensorflow import keras            # only needed for the export
    from src.rl.env import episode_observations, load_predictions

    obs = np.concatenate([episode_observations(pred) for _, pred in load_predictions().values()])
    for ratio in config.COST_RATIOS:
        path = config.MODELS_DIR / f"dqn_cr{ratio}_s{seed}.keras"
        if not path.exists():
            continue
        model = keras.models.load_model(path, compile=False)
        arrays = {}
        for i, layer in enumerate(model.layers):
            w, b = layer.get_weights()
            arrays[f"W{i}"], arrays[f"b{i}"] = w, b
        np.savez(weights_path(ratio, seed), **arrays)
        diff = np.abs(q_values(load_policy(ratio, seed), obs) - model(obs, training=False).numpy()).max()
        same_actions = (q_values(load_policy(ratio, seed), obs).argmax(1)
                        == model(obs, training=False).numpy().argmax(1)).mean()
        print(f"ratio {ratio:2d}: saved {weights_path(ratio, seed).name}, "
              f"max |Q diff| = {diff:.2e}, same action on {same_actions:.2%} of {len(obs)} cycles")


if __name__ == "__main__":
    export_all()
