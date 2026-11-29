"""Central configuration: every constant used across the project lives here.

Keeping them in one place means the report can quote one file, and changing
e.g. the window size never requires hunting through scripts.
"""
import random
from pathlib import Path

import numpy as np

# ---- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_FILE = RAW_DIR / "train_FD001.txt"
TEST_FILE = RAW_DIR / "test_FD001.txt"
RUL_FILE = RAW_DIR / "RUL_FD001.txt"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
PREDICTIONS_PATH = PROCESSED_DIR / "predictions.csv"

# ---- Data ------------------------------------------------------------------
# Raw file has 26 columns: unit, cycle, 3 operating settings, 21 sensors.
COLUMNS = (
    ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
)

# The 14 sensors that actually change over an engine's life in FD001.
# Dropped: s1, s5, s6, s10, s16, s18, s19 (near-constant) and op1-op3
# (FD001 has a single operating condition).
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11",
           "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
N_FEATURES = len(SENSORS)

RUL_CAP = 125      # piecewise-linear RUL label: early life is "healthy" = 125
WINDOW = 30        # cycles of history fed to the model
VAL_FRACTION = 0.2  # share of training ENGINES held out for validation

# ---- Reproducibility -------------------------------------------------------
SEED = 42

# ---- RL costs (PLAN.md section 4) ------------------------------------------
C_M = 20    # cost of scheduled maintenance
C_F = 200   # cost of an in-service failure (10x maintenance)


def set_seeds(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf  # imported lazily: data code doesn't need TF
    tf.random.set_seed(seed)

# Seeds used for the "mean +/- std over 3 runs" results (PLAN.md section 3)
SEEDS = [42, 43, 44]
# Cost ratios C_f / C_m for the RL sweep (PLAN.md section 4)
COST_RATIOS = [2, 5, 10, 20]
