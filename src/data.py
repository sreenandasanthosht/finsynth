"""Loading, feature engineering, splitting and scaling for FinSynth.

Methodology rule enforced here: the stratified train/test split happens before
any scaling or resampling. The scaler is fitted on the training partition only,
and the test partition is written once and never resampled or refitted. Running
this module is the only place where the split is created, so every later
experiment loads the identical partitions from disk.
"""

import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


# --------------------------------------------------------------------------
# raw data
# --------------------------------------------------------------------------
def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_raw():
    """Read creditcard.csv and fail with a clear message if it is absent."""
    if not C.RAW_CSV.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {C.RAW_CSV}\n"
            "Download 'Credit Card Fraud Detection' (Machine Learning Group ULB) "
            "from Kaggle and place creditcard.csv in data/raw/."
        )
    df = pd.read_csv(C.RAW_CSV)
    expected = {"Time", "Amount", "Class", *C.V_COLS}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Columns missing from raw CSV: {sorted(missing)}")
    return df


# --------------------------------------------------------------------------
# feature engineering
# --------------------------------------------------------------------------
def engineer(df):
    """Return (X, y) with the 30 model features and the binary target.

    Time is converted to hour of day, because the raw value (seconds since the
    first transaction in the file) carries no meaning beyond this dataset.
    Amount is log1p transformed, because it is heavily right skewed.
    """
    out = pd.DataFrame(index=df.index)
    out["Hour"] = (df["Time"] / 3600.0) % 24.0
    out["AmountLog"] = np.log1p(df["Amount"])
    for col in C.V_COLS:
        out[col] = df[col]
    return out[C.FEATURES], df[C.TARGET].astype(int)


# --------------------------------------------------------------------------
# split and scale
# --------------------------------------------------------------------------
def build_splits(verbose=True):
    """Create the locked splits, fit the scaler on train only, save everything."""
    df = load_raw()
    X, y = engineer(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X.values.astype("float32"),
        y.values.astype("int32"),
        test_size=C.TEST_SIZE,
        random_state=C.SEED,
        stratify=y.values,
    )

    # Fitted on the training partition only. The test partition is transformed
    # with these parameters and never used to fit anything.
    scaler = MinMaxScaler(feature_range=C.SCALE_RANGE).fit(X_train)
    X_train_s = scaler.transform(X_train).astype("float32")
    X_test_s = scaler.transform(X_test).astype("float32")

    np.savez_compressed(
        C.SPLIT_NPZ,
        X_train=X_train_s,
        y_train=y_train,
        X_test=X_test_s,
        y_test=y_test,
    )
    joblib.dump(scaler, C.SCALER_PKL)

    manifest = {
        "raw_csv": str(C.RAW_CSV),
        "raw_sha256": file_sha256(C.RAW_CSV),
        "raw_rows": int(len(df)),
        "raw_fraud": int(y.sum()),
        "seed": C.SEED,
        "test_size": C.TEST_SIZE,
        "features": C.FEATURES,
        "scale_range": list(C.SCALE_RANGE),
        "train_rows": int(len(y_train)),
        "train_fraud": int(y_train.sum()),
        "test_rows": int(len(y_test)),
        "test_fraud": int(y_test.sum()),
    }
    C.MANIFEST_JSON.write_text(json.dumps(manifest, indent=2))

    if verbose:
        pct = 100.0 * manifest["raw_fraud"] / manifest["raw_rows"]
        print(f"raw        {manifest['raw_rows']:>7,} rows  "
              f"{manifest['raw_fraud']:>4} fraud ({pct:.3f}%)")
        print(f"train      {manifest['train_rows']:>7,} rows  "
              f"{manifest['train_fraud']:>4} fraud")
        print(f"test       {manifest['test_rows']:>7,} rows  "
              f"{manifest['test_fraud']:>4} fraud  (locked)")
        print(f"scaled to  {C.SCALE_RANGE}  range on train only")
        print(f"saved      {C.SPLIT_NPZ.name}, {C.SCALER_PKL.name}, "
              f"{C.MANIFEST_JSON.name}")
    return manifest


def load_splits():
    """Load the locked splits. Raises if build_splits has not been run."""
    if not C.SPLIT_NPZ.exists():
        raise FileNotFoundError(
            f"{C.SPLIT_NPZ} not found. Run: python src/data.py"
        )
    d = np.load(C.SPLIT_NPZ)
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"]


def load_scaler():
    return joblib.load(C.SCALER_PKL)


def inverse_transform(X_scaled):
    """Map scaled features back to Hour, AmountLog and V1 to V28 units."""
    return load_scaler().inverse_transform(np.asarray(X_scaled, dtype="float64"))


# --------------------------------------------------------------------------
# training data for the generative models
# --------------------------------------------------------------------------
def gan_fit_data(X_train, y_train, subsample=None, seed=None):
    """Return the data used to FIT the generative models.

    Keeps every fraud row and a random subsample of legitimate rows, which cuts
    epoch time substantially. This affects generator fitting only. Downstream
    classifier conditions always train on the full training partition.
    """
    subsample = C.MAJORITY_SUBSAMPLE if subsample is None else subsample
    seed = C.SEED if seed is None else seed
    rng = np.random.default_rng(seed)

    fraud_idx = np.flatnonzero(y_train == 1)
    legit_idx = np.flatnonzero(y_train == 0)
    if subsample and subsample < len(legit_idx):
        legit_idx = rng.choice(legit_idx, size=subsample, replace=False)

    idx = np.concatenate([fraud_idx, legit_idx])
    rng.shuffle(idx)
    return X_train[idx], y_train[idx]


if __name__ == "__main__":
    build_splits()
