"""Exploratory analysis of the locked training partition.

Every figure and table here is produced from the training partition only. The
test partition is not read, so nothing in the EDA can inform modelling choices
in a way that leaks test information.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})
LEGIT_C, FRAUD_C = "#4C78A8", "#E45756"


def _save(fig, name):
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {name}")


def fig_class_balance(y):
    counts = np.bincount(y)
    fig, ax = plt.subplots(figsize=(4, 3))
    bars = ax.bar(["Legitimate", "Fraud"], counts, color=[LEGIT_C, FRAUD_C])
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title(f"Class balance in training partition\n"
                 f"{counts[1]} fraud of {counts.sum():,} "
                 f"({100*counts[1]/counts.sum():.3f}%)")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width()/2, c, f"{c:,}",
                ha="center", va="bottom")
    _save(fig, "01_class_balance.png")


def fig_amount_and_hour(X_raw, y):
    df = pd.DataFrame(X_raw, columns=C.FEATURES)
    df["Class"] = y
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))

    for cls, col, lab in [(0, LEGIT_C, "Legitimate"), (1, FRAUD_C, "Fraud")]:
        sub = df.loc[df.Class == cls, "AmountLog"]
        axes[0].hist(sub, bins=50, density=True, alpha=0.55, color=col, label=lab)
    axes[0].set_xlabel("log1p(Amount)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Transaction amount by class")
    axes[0].legend()

    for cls, col, lab in [(0, LEGIT_C, "Legitimate"), (1, FRAUD_C, "Fraud")]:
        sub = df.loc[df.Class == cls, "Hour"]
        axes[1].hist(sub, bins=24, range=(0, 24), density=True,
                     alpha=0.55, color=col, label=lab)
    axes[1].set_xlabel("Hour of day")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Transaction time by class")
    axes[1].legend()
    _save(fig, "02_amount_and_hour.png")


def table_feature_separation(X, y):
    """Two-sample KS statistic per feature, fraud against legitimate."""
    rows = []
    for j, name in enumerate(C.FEATURES):
        a, b = X[y == 1, j], X[y == 0, j]
        ks = stats.ks_2samp(a, b)
        rows.append({
            "feature": name,
            "ks_stat": ks.statistic,
            "p_value": ks.pvalue,
            "mean_fraud": a.mean(),
            "mean_legit": b.mean(),
            "std_fraud": a.std(),
            "std_legit": b.std(),
        })
    tab = (pd.DataFrame(rows)
           .sort_values("ks_stat", ascending=False)
           .reset_index(drop=True))
    out = C.METRIC_DIR / "eda_feature_separation.csv"
    tab.to_csv(out, index=False)
    print(f"  saved {out.name}")
    return tab


def fig_top_features(X, y, tab, k=6):
    top = tab.head(k)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    for ax, name in zip(axes.ravel(), top):
        j = C.FEATURES.index(name)
        for cls, col, lab in [(0, LEGIT_C, "Legitimate"), (1, FRAUD_C, "Fraud")]:
            ax.hist(X[y == cls, j], bins=60, density=True, alpha=0.55,
                    color=col, label=lab)
        ks = tab.loc[tab.feature == name, "ks_stat"].iloc[0]
        ax.set_title(f"{name}  (KS = {ks:.2f})")
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Six features separating fraud from legitimate most strongly "
                 "(scaled units, training partition)")
    fig.tight_layout()
    _save(fig, "03_top_separating_features.png")


def fig_correlation(X, y):
    """Correlation structure per class. Reused as the Phase 5 reference."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, cls, title in [(axes[0], 0, "Legitimate"), (axes[1], 1, "Fraud")]:
        corr = np.corrcoef(X[y == cls].T)
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(f"{title} (n = {int((y == cls).sum()):,})")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson r")
    fig.suptitle("Feature correlation structure by class")
    _save(fig, "04_correlation_by_class.png")

    np.save(C.METRIC_DIR / "real_fraud_corr.npy", np.corrcoef(X[y == 1].T))
    print("  saved real_fraud_corr.npy (reference for synthetic comparison)")


def main():
    X_train, y_train, _, _ = D.load_splits()
    X_raw = D.inverse_transform(X_train)
    print(f"EDA on training partition: {X_train.shape[0]:,} rows, "
          f"{int(y_train.sum())} fraud")

    fig_class_balance(y_train)
    fig_amount_and_hour(X_raw, y_train)
    tab = table_feature_separation(X_train, y_train)
    fig_top_features(X_train, y_train, tab, k=6)
    fig_correlation(X_train, y_train)

    print("\nTop 8 separating features:")
    print(tab.head(8)[["feature", "ks_stat", "mean_fraud", "mean_legit"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
