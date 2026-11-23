"""Synthetic data quality assessment, shared by the baseline GAN and the cGAN.

Classification gains alone do not show that generated rows resemble real
transactions, so this module measures the synthetic distribution directly:

  per-feature KS statistic and Wasserstein distance
  correlation structure difference against the real fraud reference
  spread of generated samples, which detects mode collapse
  PCA overlay of real against synthetic fraud
  nearest-neighbour distance, which detects memorisation of training rows
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import train as T

plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
REAL_C, SYN_C = "#E45756", "#54A24B"


def load_trainer(tag):
    tr = T.GANTrainer(conditional=tag.startswith("cgan"), tag=tag)
    if not tr.maybe_restore():
        raise FileNotFoundError(f"No checkpoint for '{tag}'. Train it first.")
    return tr


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def quality_metrics(real, synth, real_all=None):
    """Compare synthetic fraud rows against real fraud rows (scaled space)."""
    ks, wd = [], []
    for j in range(real.shape[1]):
        ks.append(stats.ks_2samp(real[:, j], synth[:, j]).statistic)
        wd.append(stats.wasserstein_distance(real[:, j], synth[:, j]))
    ks, wd = np.array(ks), np.array(wd)

    corr_real = np.corrcoef(real.T)
    corr_syn = np.corrcoef(synth.T)
    corr_diff = np.linalg.norm(np.nan_to_num(corr_real - corr_syn), "fro")

    # memorisation: distance from each synthetic row to the closest real
    # training row, against the real-to-real baseline. Much smaller distances
    # mean the generator is copying rather than generating.
    nn = NearestNeighbors(n_neighbors=1).fit(real)
    d_syn = nn.kneighbors(synth[:min(len(synth), 2000)])[0].ravel()
    d_real = NearestNeighbors(n_neighbors=2).fit(real).kneighbors(real)[0][:, 1]

    return {
        "ks_mean": float(ks.mean()), "ks_max": float(ks.max()),
        "wasserstein_mean": float(wd.mean()),
        "corr_frobenius": float(corr_diff),
        "std_real": float(real.std(axis=0).mean()),
        "std_synth": float(synth.std(axis=0).mean()),
        "std_ratio": float(synth.std(axis=0).mean() / real.std(axis=0).mean()),
        "nn_dist_synth_to_real": float(np.median(d_syn)),
        "nn_dist_real_to_real": float(np.median(d_real)),
        "_ks_per_feature": ks.tolist(),
    }


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig_training_curves(tag):
    log = C.METRIC_DIR / f"train_log_{tag}.csv"
    if not log.exists():
        return
    h = pd.read_csv(log)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    axes[0].plot(h.epoch, h.d_loss, label="discriminator", lw=1)
    axes[0].plot(h.epoch, h.g_loss, label="generator", lw=1)
    axes[0].set_title("Losses"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(h.epoch, h.d_real, label="D(real)", lw=1)
    axes[1].plot(h.epoch, h.d_fake, label="D(fake)", lw=1)
    axes[1].axhline(0.5, ls="--", c="k", lw=0.8)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Discriminator output\n(0.5 = cannot tell apart)")
    axes[1].set_xlabel("Epoch"); axes[1].legend()

    axes[2].plot(h.epoch, h.gen_std, c=SYN_C, lw=1)
    axes[2].set_title("Spread of generated samples\n(falling = mode collapse)")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Mean per-feature SD")
    fig.suptitle(f"{tag} training diagnostics")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"10_{tag}_training_curves.png"); plt.close(fig)
    print(f"  saved 10_{tag}_training_curves.png")


def fig_quality(tag, real, synth, m):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))

    order = np.argsort(m["_ks_per_feature"])[::-1]
    axes[0].bar(range(len(order)), np.array(m["_ks_per_feature"])[order],
                color=SYN_C)
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels([C.FEATURES[i] for i in order], rotation=90,
                            fontsize=5)
    axes[0].set_ylabel("KS statistic"); axes[0].set_ylim(0, 1)
    axes[0].set_title(f"Per-feature mismatch\n(mean {m['ks_mean']:.2f}, "
                      "0 = identical)")

    axes[1].bar(np.arange(len(C.FEATURES)) - 0.2, real.std(axis=0), 0.4,
                color=REAL_C, label="Real fraud")
    axes[1].bar(np.arange(len(C.FEATURES)) + 0.2, synth.std(axis=0), 0.4,
                color=SYN_C, label="Synthetic")
    axes[1].set_xticks([]); axes[1].set_ylabel("Standard deviation")
    axes[1].set_title(f"Spread per feature\n(ratio {m['std_ratio']:.2f}, "
                      "1.0 = matched")
    axes[1].legend(fontsize=7)

    p = PCA(n_components=2).fit(real)
    pr, ps = p.transform(real), p.transform(synth[:len(real) * 3])
    axes[2].scatter(ps[:, 0], ps[:, 1], s=6, alpha=0.3, c=SYN_C,
                    label="Synthetic")
    axes[2].scatter(pr[:, 0], pr[:, 1], s=10, alpha=0.7, c=REAL_C,
                    label="Real fraud")
    axes[2].set_title("PCA of real against synthetic")
    axes[2].set_xlabel("PC1"); axes[2].set_ylabel("PC2"); axes[2].legend(fontsize=7)

    fig.suptitle(f"{tag} synthetic fraud quality")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"11_{tag}_quality.png"); plt.close(fig)
    print(f"  saved 11_{tag}_quality.png")


def fig_amount_check(tag, real_raw, synth_raw):
    """Does the generator reproduce the card-testing spike at Amount = 1.00?"""
    fig, ax = plt.subplots(figsize=(5, 3))
    bins = np.linspace(0, 9, 70)
    ax.hist(real_raw[:, 1], bins=bins, density=True, alpha=0.55, color=REAL_C,
            label="Real fraud")
    ax.hist(synth_raw[:, 1], bins=bins, density=True, alpha=0.55, color=SYN_C,
            label="Synthetic")
    ax.axvline(np.log1p(1.0), ls="--", c="k", lw=0.9)
    ax.text(np.log1p(1.0), ax.get_ylim()[1] * 0.92, " Amount = 1.00",
            fontsize=7, va="top")
    ax.set_xlabel("log1p(Amount)"); ax.set_ylabel("Density")
    ax.set_title(f"{tag}: amount distribution"); ax.legend(fontsize=7)
    fig.savefig(C.FIG_DIR / f"12_{tag}_amount.png"); plt.close(fig)
    print(f"  saved 12_{tag}_amount.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    choices=["baseline", "cgan", "cgan_bal"], required=True)
    ap.add_argument("--n", type=int, default=5000)
    args = ap.parse_args()
    tag = args.model

    X_train, y_train, _, _ = D.load_splits()
    real = X_train[y_train == 1]

    tr = load_trainer(tag)
    synth = tr.generate(args.n, label=1, seed=C.SEED)
    print(f"[{tag}] epoch {tr.epoch} | real fraud {len(real)} | "
          f"synthetic {len(synth)}")

    m = quality_metrics(real, synth)
    fig_training_curves(tag)
    fig_quality(tag, real, synth, m)
    fig_amount_check(tag, D.inverse_transform(real), D.inverse_transform(synth))

    out = C.METRIC_DIR / f"quality_{tag}.json"
    out.write_text(json.dumps(m, indent=2))
    print(f"  saved {out.name}")

    print(f"\n{tag} quality summary")
    for k in ("ks_mean", "ks_max", "wasserstein_mean", "corr_frobenius",
              "std_real", "std_synth", "std_ratio",
              "nn_dist_synth_to_real", "nn_dist_real_to_real"):
        print(f"  {k:24s} {m[k]:.4f}")


if __name__ == "__main__":
    main()
