"""Aggregate evaluation runs into the tables and figures used in the report."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import evaluate as E

plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})

LABELS = {"A_original": "A: original", "B_ros": "B: random oversample",
          "C_smote": "C: SMOTE", "D_gan": "D: baseline GAN",
          "E_cgan": "E: cGAN naive", "F_cgan_bal": "F: cGAN balanced"}
COLORS = {"A_original": "#79706E", "B_ros": "#4C78A8", "C_smote": "#F58518",
          "D_gan": "#E45756", "E_cgan": "#B279A2", "F_cgan_bal": "#54A24B"}


def summary_table(df):
    g = (df.groupby(["classifier", "condition", "ratio"])
           .agg(pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
                roc_auc=("roc_auc", "mean"),
                recall_at_p80=("recall_at_p80", "mean"),
                f1=("f1", "mean"), precision=("precision", "mean"),
                recall=("recall", "mean"), train_rows=("train_rows", "mean"))
           .reset_index()
           .sort_values(["classifier", "pr_auc"], ascending=[True, False]))
    g.to_csv(C.METRIC_DIR / "evaluation_summary.csv", index=False)
    print("  saved evaluation_summary.csv")
    return g


def fig_pr_auc_by_condition(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, clf in zip(axes, ["xgboost", "logreg"]):
        sub = df[df.classifier == clf]
        base = sub[sub.condition == "A_original"].pr_auc
        conds = [c for c in LABELS if c != "A_original"]
        width = 0.26
        for i, ratio in enumerate(C.AUGMENT_RATIOS):
            means = [sub[(sub.condition == c) & (sub.ratio == ratio)].pr_auc.mean()
                     for c in conds]
            sds = [sub[(sub.condition == c) & (sub.ratio == ratio)].pr_auc.std()
                   for c in conds]
            ax.bar(np.arange(len(conds)) + (i - 1) * width, means, width,
                   yerr=sds, capsize=2,
                   label=f"ratio {ratio:g}", alpha=0.85)
        ax.axhline(base.mean(), ls="--", c="k", lw=1)
        ax.fill_between([-0.6, len(conds) - 0.4],
                        base.mean() - base.std(), base.mean() + base.std(),
                        color="k", alpha=0.08)
        ax.text(len(conds) - 0.5, base.mean(), " no augmentation",
                fontsize=7, va="bottom", ha="right")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([LABELS[c].split(": ")[1] for c in conds],
                           rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("PR-AUC")
        ax.set_title(clf)
        ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.legend(fontsize=7)
    fig.suptitle("Fraud detection on the locked test set, mean of 5 seeds "
                 "(error bars = 1 SD)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "20_pr_auc_by_condition.png"); plt.close(fig)
    print("  saved 20_pr_auc_by_condition.png")


def fig_pr_curves(best_ratio=0.05):
    """PR curves for the best configuration of each condition, XGBoost."""
    X_train, y_train, X_test, y_test = D.load_splits()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for cond in LABELS:
        ratio = 0.0 if cond == "A_original" else best_ratio
        Xa, ya = E.build_condition(cond, ratio, 0, X_train, y_train)
        clf = E.make_classifier("xgboost", 0).fit(Xa, ya)
        proba = clf.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        ax.plot(rec, prec, lw=1.4, color=COLORS[cond],
                label=f"{LABELS[cond]} ({ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall, XGBoost, ratio {best_ratio:g}\n"
                 "98 real fraud cases in the test set")
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(C.FIG_DIR / "21_pr_curves.png"); plt.close(fig)
    print("  saved 21_pr_curves.png")


def fig_delta(df):
    paired = pd.read_csv(C.METRIC_DIR / "paired_vs_baseline.csv")
    sub = paired[paired.classifier == "xgboost"].sort_values("delta_pr_auc")
    names = [f"{LABELS[c].split(': ')[1]}  r={r:g}"
             for c, r in zip(sub.condition, sub.ratio)]
    colors = ["#54A24B" if d > 0 else "#E45756" for d in sub.delta_pr_auc]
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.barh(names, sub.delta_pr_auc, color=colors, alpha=0.85)
    for y, (d, p) in enumerate(zip(sub.delta_pr_auc, sub.p_value)):
        ax.text(d + (0.0008 if d > 0 else -0.0008), y,
                f"p={p:.3f}", va="center", fontsize=6.5,
                ha="left" if d > 0 else "right")
    ax.axvline(0, c="k", lw=1)
    ax.set_xlabel("Change in PR-AUC against no augmentation")
    ax.set_title("Paired by seed, XGBoost\nNo method gives a significant gain")
    ax.tick_params(axis="y", labelsize=7)
    fig.savefig(C.FIG_DIR / "22_delta_vs_baseline.png"); plt.close(fig)
    print("  saved 22_delta_vs_baseline.png")


def main():
    df = pd.read_csv(C.METRIC_DIR / "evaluation_runs.csv")
    print(f"{len(df)} runs loaded")
    summary_table(df)
    fig_pr_auc_by_condition(df)
    fig_delta(df)
    fig_pr_curves()


if __name__ == "__main__":
    main()
