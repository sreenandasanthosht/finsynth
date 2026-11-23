"""Downstream fraud-classification evaluation across all augmentation conditions.

Every condition builds a different TRAINING set from the training partition.
All of them are scored on the same locked test partition, which was written
once in data.py and is never resampled, rescaled or refitted.

Conditions:
    A  original      no augmentation
    B  ros           random oversampling of real fraud rows
    C  smote         SMOTE interpolation
    D  gan           synthetic fraud from the baseline GAN
    E  cgan          synthetic fraud from the naive cGAN
    F  cgan_bal      synthetic fraud from the balanced cGAN

The runner is resumable. Each invocation processes pending work until its time
budget expires, appending finished runs to results/metrics/evaluation_runs.csv.
Re-running skips everything already recorded.
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score,
                             roc_auc_score)
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import sampling as SA

RUNS_CSV = C.METRIC_DIR / "evaluation_runs.csv"

CONDITIONS = {
    "A_original": None,
    "B_ros": None,
    "C_smote": None,
    "D_gan": "baseline",
    "E_cgan": "cgan",
    "F_cgan_bal": "cgan_bal",
}
CLASSIFIERS = ["logreg", "xgboost"]


# --------------------------------------------------------------------------
# training set construction
# --------------------------------------------------------------------------
def build_condition(cond, ratio, seed, X_train, y_train):
    """Return the training set for one condition at one fraud:legit ratio."""
    if cond == "A_original":
        return X_train, y_train

    n_legit = int((y_train == 0).sum())
    target_fraud = int(round(ratio * n_legit))
    n_real_fraud = int((y_train == 1).sum())
    if target_fraud <= n_real_fraud:
        return X_train, y_train

    if cond == "B_ros":
        sampler = RandomOverSampler(
            sampling_strategy={0: n_legit, 1: target_fraud}, random_state=seed)
        return sampler.fit_resample(X_train, y_train)

    if cond == "C_smote":
        sampler = SMOTE(sampling_strategy={0: n_legit, 1: target_fraud},
                        random_state=seed, k_neighbors=5)
        return sampler.fit_resample(X_train, y_train)

    # Generative conditions: draw the shortfall from the model's synthetic pool.
    tag = CONDITIONS[cond]
    pool = SA.load_pool(tag, "fraud")
    need = target_fraud - n_real_fraud
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=need, replace=need > len(pool))
    X_aug = np.vstack([X_train, pool[idx]]).astype("float32")
    y_aug = np.concatenate([y_train, np.ones(need, dtype=y_train.dtype)])
    return X_aug, y_aug


def make_classifier(name, seed):
    """Hyperparameters are identical across every condition, by design.

    No class_weight and no scale_pos_weight: those are themselves imbalance
    remedies and would confound the comparison between augmentation methods.
    """
    if name == "logreg":
        return LogisticRegression(max_iter=1000, random_state=seed)
    return XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="aucpr", n_jobs=2, random_state=seed, verbosity=0)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def score(y_true, proba, floor=C.PRECISION_FLOOR):
    pred = (proba >= 0.5).astype(int)
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ok = prec[:-1] >= floor
    rec_at_floor = float(rec[:-1][ok].max()) if ok.any() else 0.0
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        f"recall_at_p{int(floor*100)}": rec_at_floor,
    }


# --------------------------------------------------------------------------
# work queue
# --------------------------------------------------------------------------
def all_work():
    items = []
    for seed, clf in itertools.product(C.CLF_SEEDS, CLASSIFIERS):
        items.append(("A_original", 0.0, seed, clf))
    for cond in ["B_ros", "C_smote", "D_gan", "E_cgan", "F_cgan_bal"]:
        for ratio, seed, clf in itertools.product(
                C.AUGMENT_RATIOS, C.CLF_SEEDS, CLASSIFIERS):
            items.append((cond, ratio, seed, clf))
    return items


def done_keys():
    if not RUNS_CSV.exists():
        return set()
    df = pd.read_csv(RUNS_CSV)
    return {(r.condition, round(float(r.ratio), 4), int(r.seed), r.classifier)
            for r in df.itertuples()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=C.SEGMENT_SECONDS)
    args = ap.parse_args()

    X_train, y_train, X_test, y_test = D.load_splits()
    pending = [w for w in all_work()
               if (w[0], round(w[1], 4), w[2], w[3]) not in done_keys()]
    total = len(all_work())
    print(f"{total - len(pending)}/{total} runs complete, "
          f"{len(pending)} pending")

    t0, written = time.time(), 0
    for cond, ratio, seed, clf_name in pending:
        if time.time() - t0 > args.max_seconds:
            break
        ts = time.time()
        Xa, ya = build_condition(cond, ratio, seed, X_train, y_train)
        clf = make_classifier(clf_name, seed)
        clf.fit(Xa, ya)
        proba = clf.predict_proba(X_test)[:, 1]
        row = {"condition": cond, "ratio": ratio, "seed": seed,
               "classifier": clf_name, "train_rows": int(len(ya)),
               "train_fraud": int(ya.sum()), "fit_seconds": time.time() - ts,
               **score(y_test, proba)}
        pd.DataFrame([row]).to_csv(
            RUNS_CSV, mode="a", header=not RUNS_CSV.exists(), index=False)
        written += 1
        print(f"  {cond:12s} r={ratio:<5} seed={seed} {clf_name:8s} "
              f"PR-AUC={row['pr_auc']:.4f} ({row['fit_seconds']:.0f}s)")

    remaining = len(pending) - written
    print(f"wrote {written} runs in {time.time()-t0:.0f}s | "
          f"{remaining} remaining")
    print("COMPLETE" if remaining == 0 else "RESUME NEEDED")


if __name__ == "__main__":
    main()
