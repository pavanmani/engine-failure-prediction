"""Keras model builders: LSTM and GRU baselines and the CNN-LSTM (PLAN.md s3).

All builders share one signature so train.py can pick one by name.
Input  : (window, n_features) sensor window
Output : one number = predicted RUL (in cycles, on the capped scale)
"""
from tensorflow import keras
from tensorflow.keras import layers

import config


def build_lstm(window=config.WINDOW, n_features=config.N_FEATURES, dropout=0.2):
    """Baseline: two stacked LSTMs read the window as a time series."""
    return keras.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.LSTM(64, return_sequences=True),   # keep every time step for the next LSTM
        layers.Dropout(dropout),                  # regularisation against over-fitting
        layers.LSTM(32),                          # only the final state is passed on
        layers.Dense(16, activation="relu"),
        layers.Dense(1),                          # linear output = RUL regression
    ], name="lstm")


def build_gru(window=config.WINDOW, n_features=config.N_FEATURES, dropout=0.2):
    """Baseline: same shape as the LSTM but with GRU cells (fewer parameters)."""
    return keras.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.GRU(64, return_sequences=True),
        layers.Dropout(dropout),
        layers.GRU(32),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ], name="gru")


def build_cnn_lstm(window=config.WINDOW, n_features=config.N_FEATURES, dropout=0.2):
    """Main model: Conv1D layers extract local sensor patterns, LSTM models
    how those patterns evolve over time.

    padding="same" keeps the sequence length so the LSTM still sees `window`
    time steps.
    """
    return keras.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.Conv1D(32, 5, activation="relu", padding="same"),
        layers.Conv1D(64, 3, activation="relu", padding="same"),
        layers.LSTM(64),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ], name="cnn_lstm")


BUILDERS = {"lstm": build_lstm, "gru": build_gru, "cnn_lstm": build_cnn_lstm}


def to_cycles(net: keras.Model, name: str) -> keras.Model:
    """Wrap a net trained on RUL/RUL_CAP (0-1 scale) so it outputs cycles.

    Training on 0-1 targets keeps gradients well-behaved: with raw 0-125
    targets several LSTM runs got stuck predicting the mean RUL (RMSE ~41).
    The saved model contains the rescaling, so every user (evaluate, oof,
    dashboard) just gets RUL in cycles.
    """
    return keras.Sequential([net, layers.Rescaling(config.RUL_CAP)], name=name)
