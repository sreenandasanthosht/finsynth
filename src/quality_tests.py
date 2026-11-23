"""Phase 5 tests: can synthetic fraud stand in for real fraud?

Three tests that the per-feature statistics in similarity.py cannot answer:

  detection    train a classifier to tell real fraud from synthetic fraud.
               ROC-AUC near 0.5 means the two are indistinguishable, near 1.0
               means the synthetic rows are trivially identifiable.

  TSTR         replace the real fraud rows in the training set with synthetic
               ones, train, and score on the locked real test set. Compares
               against TRTR, the same classifier trained on real fraud.

  memorisation distance from synthetic rows to the nearest real training row,
               against the real-to-real baseline. Values far below the
               baseline mean the generator is copying rather than generating.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import evaluate as E
import sampling as SA

MODELS = ["baseline", "cgan", "cgan_bal"]


def detection_test(real, synth, seed=C.SEED):
    """Five-fold ROC-AUC separating real fraud from synthetic fraud."""
    n = min(len(real), len(synth))
    rng = np.random.default_rng(seed)
    syn = synth[rng.choice(len(synth), n, replace=False)]
    X = np.vstack([real[:n], syn])
    y = np.concatenate([np.ones(n), np.zeros(n)]).astype(int)

    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True,
                                  random_state=seed).split(X, y):
        clf = E.make_classifier("xgboost", seed).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def tstr(real_legit, real_fraud, synth, X_test, y_test, seeds=C.CLF_SEEDS):
    """Train on synthetic fraud only, test on real. Compared against TRTR."""
    out = {"tstr": [], "trtr": []}
    for s in seeds:
        rng = np.random.default_rng(s)
        syn = synth[rng.choice(len(synth), len(real_fraud), replace=False)]

        for key, fraud_rows in (("trtr", real_fraud), ("tstr", syn)):
            X = np.vstack([real_legit, fraud_rows]).astype("float32")
            y = np.concatenate([np.zeros(len(real_legit)),
                                np.ones(len(fraud_rows))]).astype(int)
            clf = E.make_classifier("xgboost", s).fit(X, y)
            out[key].append(average_precision_score(
                y_test, clf.predict_proba(X_test)[:, 1]))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}


def memorisation(real, synth, n=5000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    syn = synth[rng.choice(len(synth), min(n, len(synth)), replace=False)]
    d_syn = NearestNeighbors(n_neighbors=1).fit(real).kneighbors(syn)[0].ravel()
    d_real = NearestNeighbors(n_neighbors=2).fit(real).kneighbors(real)[0][:, 1]
    return {
        "median_synth_to_real": float(np.median(d_syn)),
        "median_real_to_real": float(np.median(d_real)),
        "ratio": float(np.median(d_syn) / np.median(d_real)),
        "p5_synth_to_real": float(np.percentile(d_syn, 5)),
        "p5_real_to_real": float(np.percentile(d_real, 5)),
    }


def main():
    X_train, y_train, X_test, y_test = D.load_splits()
    real_fraud = X_train[y_train == 1]
    real_legit = X_train[y_train == 0]

    results = {}
    for tag in MODELS:
        synth = SA.load_pool(tag, "fraud")
        det_m, det_s = detection_test(real_fraud, synth)
        t = tstr(real_legit, real_fraud, synth, X_test, y_test)
        mem = memorisation(real_fraud, synth)
        results[tag] = {"detection_auc": det_m, "detection_auc_sd": det_s,
                        "tstr_pr_auc": t["tstr"][0], "tstr_sd": t["tstr"][1],
                        "trtr_pr_auc": t["trtr"][0], "trtr_sd": t["trtr"][1],
                        "tstr_retention": t["tstr"][0] / t["trtr"][0],
                        **mem}
        print(f"  {tag} done")

    (C.METRIC_DIR / "quality_tests.json").write_text(json.dumps(results, indent=2))
    df = pd.DataFrame(results).T
    df.to_csv(C.METRIC_DIR / "quality_tests.csv")

    print("\nDetection test (0.5 = indistinguishable from real)")
    for t in MODELS:
        r = results[t]
        print(f"  {t:10s} ROC-AUC {r['detection_auc']:.3f} "
              f"(SD {r['detection_auc_sd']:.3f})")

    print("\nTrain on synthetic, test on real (PR-AUC on locked test set)")
    for t in MODELS:
        r = results[t]
        print(f"  {t:10s} TSTR {r['tstr_pr_auc']:.3f} vs TRTR "
              f"{r['trtr_pr_auc']:.3f}  retention "
              f"{100*r['tstr_retention']:.0f}%")

    print("\nMemorisation (synthetic to nearest real training row)")
    for t in MODELS:
        r = results[t]
        print(f"  {t:10s} median ratio {r['ratio']:.3f} | "
              f"5th pct {r['p5_synth_to_real']:.3f} vs real "
              f"{r['p5_real_to_real']:.3f}")


if __name__ == "__main__":
    main()
