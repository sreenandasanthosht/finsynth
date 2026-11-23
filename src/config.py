"""Central configuration for FinSynth.

All paths resolve relative to the project root, so the same code runs locally,
in the project VM, or in Google Colab. Override the root with the FINSYNTH_ROOT
environment variable if the project is copied elsewhere.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
ROOT = Path(os.environ.get("FINSYNTH_ROOT", Path(__file__).resolve().parents[1]))

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
METRIC_DIR = ROOT / "results" / "metrics"
CKPT_DIR = ROOT / "checkpoints"

RAW_CSV = RAW_DIR / "creditcard.csv"
SPLIT_NPZ = PROC_DIR / "splits.npz"
SCALER_PKL = PROC_DIR / "scaler.joblib"
MANIFEST_JSON = PROC_DIR / "manifest.json"

for _d in (RAW_DIR, PROC_DIR, FIG_DIR, METRIC_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20

# Feature engineering keeps the dimensionality at 30:
#   Hour        replaces Time (seconds since first transaction)
#   AmountLog   replaces Amount (log1p, because Amount is heavily skewed)
#   V1 to V28   used unchanged (already PCA components)
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Hour", "AmountLog"] + V_COLS
N_FEATURES = len(FEATURES)
TARGET = "Class"

# Generator output layer is tanh, so features are scaled to this range.
SCALE_RANGE = (-1.0, 1.0)

# --------------------------------------------------------------------------
# generative models
# --------------------------------------------------------------------------
NOISE_DIM = 32
LABEL_EMB_DIM = 16
BATCH_SIZE = 256
G_LR = 2e-4
D_LR = 2e-4
ADAM_BETA1 = 0.5
LABEL_SMOOTHING = 0.9  # one-sided, applied to real labels in the discriminator

# The cGAN is fitted on all fraud rows plus a random subsample of this many
# legitimate rows, which cuts epoch time from 10.8 s to roughly 2.4 s while
# still giving the cGAN far more data than the baseline GAN sees.
# This subsample applies ONLY to fitting the generative models. Every
# downstream classifier condition trains on the full training partition.
MAJORITY_SUBSAMPLE = 50_000

# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
CLF_SEEDS = [0, 1, 2, 3, 4]
# Fraud-to-legitimate ratios to sweep when augmenting the training partition.
AUGMENT_RATIOS = [0.01, 0.05, 1.0]
PRECISION_FLOOR = 0.80  # recall is also reported at this fixed precision

# Standard deviation of Gaussian noise added to discriminator inputs. This is a
# standard GAN stabilisation trick: it stops the discriminator separating real
# from fake too easily early in training, which would starve the generator of
# gradient.
D_INPUT_NOISE = 0.05

# Target epochs per model. Training runs in time-limited segments and resumes
# from the last checkpoint until the target is reached.
EPOCHS_BASELINE = 3000   # 394 fraud rows only, so epochs are very cheap
EPOCHS_CGAN = 300        # full subsampled fitting set
SEGMENT_SECONDS = 150    # stop and checkpoint before the 180 s command limit
