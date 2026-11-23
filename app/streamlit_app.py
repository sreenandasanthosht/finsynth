"""FinSynth demonstration app.

Runs the trained conditional generator directly in numpy from the weights
exported by src/export_web.py, so the app needs neither TensorFlow nor the
training checkpoints. That keeps the deployed environment small enough for
Streamlit Community Cloud.

Run locally:   streamlit run app/streamlit_app.py
"""

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"

REAL_C, SYN_C, ACCENT = "#c7444a", "#227d72", "#b7791f"
SHOW_COLS = ["Hour", "Amount", "V14", "V10", "V12", "V4", "V17"]


# --------------------------------------------------------------------------
# model, reimplemented in numpy
# --------------------------------------------------------------------------
def _decode(s, shape=None):
    a = np.frombuffer(base64.b64decode(s), dtype="float32")
    return a.reshape(shape) if shape is not None else a


@st.cache_resource
def load_model():
    spec = json.loads((DATA_DIR / "generator.json").read_text())
    spec["_emb"] = _decode(spec["embedding"], (2, spec["embedding_dim"]))
    for blk in spec["blocks"]:
        blk["_W"] = _decode(blk["W"], tuple(blk["shape"]))
        blk["_b"] = _decode(blk["b"])
        if blk["act"] == "relu":
            blk["_scale"] = _decode(blk["bn_scale"])
            blk["_shift"] = _decode(blk["bn_shift"])
    return spec


def generate(spec, n, label, rng=None):
    """Forward pass identical to the trained Keras generator.

    Batch normalisation is folded into a scale and shift, which is exactly what
    it computes at inference time with fixed statistics.
    """
    rng = rng or np.random.default_rng()
    z = rng.standard_normal((n, spec["noise_dim"])).astype("float32")
    emb = np.repeat(spec["_emb"][label][None, :], n, axis=0)
    h = np.hstack([z, emb])
    for blk in spec["blocks"]:
        h = h @ blk["_W"] + blk["_b"]
        if blk["act"] == "relu":
            h = np.maximum(h * blk["_scale"] + blk["_shift"], 0)
        else:
            h = np.tanh(h)
    return h


@st.cache_resource
def load_support():
    scaler = json.loads((DATA_DIR / "scaler.json").read_text())
    ref = json.loads((DATA_DIR / "reference.json").read_text())
    metrics = json.loads((DATA_DIR / "metrics.json").read_text())
    ref["_fraud"] = _decode(ref["real_fraud"], tuple(ref["real_fraud_shape"]))
    ref["_legit"] = _decode(ref["real_legit_sample"],
                            tuple(ref["real_legit_shape"]))
    scaler["_min"] = np.array(scaler["min"], dtype="float64")
    scaler["_max"] = np.array(scaler["max"], dtype="float64")
    return scaler, ref, metrics


def inverse(scaler, X):
    return (X + 1) / 2 * (scaler["_max"] - scaler["_min"]) + scaler["_min"]


def ks_stat(a, b):
    x, y = np.sort(a), np.sort(b)
    allv = np.concatenate([x, y])
    cdf_x = np.searchsorted(x, allv, side="right") / len(x)
    cdf_y = np.searchsorted(y, allv, side="right") / len(y)
    return float(np.abs(cdf_x - cdf_y).max())


def to_frame(spec, scaler, raw):
    cols = spec["features"]
    df = pd.DataFrame(inverse(scaler, raw), columns=cols)
    df.insert(1, "Amount", np.expm1(df["AmountLog"]))
    return df


# --------------------------------------------------------------------------
# views
# --------------------------------------------------------------------------
def view_generate(spec, scaler):
    st.subheader("Generate synthetic transactions")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    cls = c1.radio("Class", ["Fraud (1)", "Legitimate (0)"], horizontal=True)
    n = c2.number_input("Rows", 1, 5000, 15, step=5)
    seed = c3.number_input("Seed", 0, 9999, 0, step=1)

    label = 1 if cls.startswith("Fraud") else 0
    raw = generate(spec, int(n), label, np.random.default_rng(int(seed)))
    df = to_frame(spec, scaler, raw)

    st.dataframe(df[SHOW_COLS].round(4), width="stretch", height=360)
    st.caption("Showing hour, amount and the five features that separate the "
               "classes most strongly. The download holds all 30 features.")
    st.download_button(
        "Download CSV",
        df.drop(columns=["AmountLog"]).to_csv(index=False).encode(),
        file_name=f"finsynth_{'fraud' if label else 'legitimate'}_{n}.csv",
        mime="text/csv")

    st.info("Each row is a fresh sample from a 32-dimensional noise vector "
            "conditioned on the class label, mapped back to transaction units "
            "through the scaler fitted on the training partition.")


def view_compare(spec, scaler, ref):
    st.subheader("Synthetic against real fraud")
    feats = spec["features"]
    c1, c2 = st.columns([1, 1])
    feat = c1.selectbox("Feature", feats, index=feats.index("V14"))
    n = c2.select_slider("Synthetic rows", [500, 2000, 5000], value=2000)

    j = feats.index(feat)
    synth = generate(spec, int(n), 1, np.random.default_rng(0))[:, j]
    real = ref["_fraud"][:, j]
    legit = ref["_legit"][:, j]

    fig, ax = plt.subplots(figsize=(7, 3))
    bins = np.linspace(min(real.min(), synth.min()),
                       max(real.max(), synth.max()), 45)
    ax.hist(real, bins=bins, density=True, alpha=0.6, color=REAL_C,
            label=f"Real fraud ({len(real)})")
    ax.hist(synth, bins=bins, density=True, alpha=0.6, color=SYN_C,
            label=f"Synthetic ({n})")
    ax.set_xlabel(f"{feat}, scaled units"); ax.set_ylabel("Density")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    st.pyplot(fig, width="stretch")

    a, b = st.columns(2)
    a.metric("KS, synthetic against real fraud", f"{ks_stat(real, synth):.3f}",
             help="0 means the two distributions match")
    b.metric("KS, real legitimate against real fraud",
             f"{ks_stat(real, legit):.3f}",
             help="How far apart the two real classes sit")
    st.warning("Marginal distributions match closely, yet a classifier trained "
               "to tell real fraud from synthetic fraud still reaches ROC-AUC "
               "0.95. Matching one feature at a time is not the same as "
               "matching the joint distribution.")


def view_results(metrics):
    st.subheader("Does synthetic data improve fraud detection?")
    names = {"A_original": "original", "B_ros": "oversample", "C_smote": "SMOTE",
             "D_gan": "GAN", "E_cgan": "cGAN", "F_cgan_bal": "cGAN balanced"}
    clf = st.radio("Classifier", ["xgboost", "logreg"], horizontal=True)

    summ = pd.DataFrame(metrics["summary"])
    summ = summ[summ.classifier == clf].copy()
    summ["condition"] = summ.condition.map(names)
    base = summ[summ.condition == "original"].pr_auc.iloc[0]

    best = (summ[summ.condition != "original"]
            .sort_values("pr_auc", ascending=False)
            .groupby("condition", as_index=False).first()
            .sort_values("pr_auc", ascending=False))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(best.condition, best.pr_auc, yerr=best.pr_auc_sd, capsize=3,
           color=[ACCENT if "cGAN" in c else SYN_C for c in best.condition],
           alpha=0.9)
    ax.axhline(base, color=REAL_C, lw=1.5)
    ax.text(len(best) - 0.5, base, f" no augmentation {base:.3f}",
            ha="right", va="bottom", fontsize=8, color=REAL_C)
    ax.set_ylim(min(best.pr_auc.min(), base) - 0.02, max(best.pr_auc) + 0.015)
    ax.set_ylabel("PR-AUC"); ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3, axis="y")
    for i, (v, r) in enumerate(zip(best.pr_auc, best.ratio)):
        ax.text(i, v, f"{v:.3f}\nr={r:g}", ha="center", va="bottom", fontsize=7)
    st.pyplot(fig, width="stretch")
    st.caption("Best ratio per condition. Mean of 5 seeds, error bars one "
               "standard deviation, all scored on the locked test partition.")

    paired = pd.DataFrame(metrics["paired"])
    paired = paired[paired.classifier == clf].copy()
    paired["condition"] = paired.condition.map(names)
    paired["verdict"] = np.where(
        paired.p_value >= 0.05, "no difference",
        np.where(paired.delta_pr_auc > 0, "better", "worse"))
    st.dataframe(
        paired[["condition", "ratio", "delta_pr_auc", "p_value", "verdict"]]
        .sort_values("delta_pr_auc", ascending=False).round(4),
        width="stretch", hide_index=True)
    st.error("No method improves PR-AUC significantly. Two results reach the "
             "0.05 level and both are losses, not gains.")


def view_quality(metrics):
    st.subheader("Can synthetic fraud stand in for real fraud?")
    names = {"baseline": "Baseline GAN", "cgan": "cGAN naive",
             "cgan_bal": "cGAN balanced"}
    q = metrics["quality"]

    cols = st.columns(3)
    for col, (k, nm) in zip(cols, names.items()):
        col.metric(nm, f"{100*q[k]['tstr_retention']:.0f}%",
                   help="Share of real-data PR-AUC retained when the "
                        "classifier is trained on synthetic fraud only")

    st.markdown("**Test detail**")
    rows = [{"model": nm,
             "detection ROC-AUC": q[k]["detection_auc"],
             "TSTR PR-AUC": q[k]["tstr_pr_auc"],
             "TRTR PR-AUC": q[k]["trtr_pr_auc"],
             "NN distance ratio": q[k]["ratio"]}
            for k, nm in names.items()]
    st.dataframe(pd.DataFrame(rows).round(3), width="stretch",
                 hide_index=True)
    st.caption("Detection: 0.5 would mean indistinguishable from real. "
               "TSTR: trained on synthetic fraud, tested on real. "
               "NN distance ratio: distance to the nearest real training row "
               "over the real-to-real distance, so values near 1 mean no "
               "memorisation.")

    st.markdown("**Distributional fidelity**")
    st.dataframe(pd.DataFrame(metrics["fidelity"]).round(3),
                 width="stretch", hide_index=True)
    st.info("The naive cGAN is four times worse on every fidelity measure, "
            "because fraud was only 0.78 percent of each training batch. "
            "Drawing batches half fraud and half legitimate fixed it with no "
            "architectural change.")


# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="FinSynth", page_icon="•", layout="wide")
    spec = load_model()
    scaler, ref, metrics = load_support()
    m = metrics["manifest"]

    st.title("FinSynth")
    st.caption("Conditional GAN for synthetic financial transactions, tested "
               "on imbalanced fraud classification")

    a, b, c = st.columns(3)
    a.metric("Transactions", f"{m['raw_rows']:,}")
    b.metric("Fraud", f"{m['raw_fraud']}",
             f"{100*m['raw_fraud']/m['raw_rows']:.3f}% of the data")
    c.metric("Fraud in locked test set", f"{m['test_fraud']}")

    t1, t2, t3, t4 = st.tabs(["Generate", "Compare", "Detection results",
                              "Synthetic quality"])
    with t1:
        view_generate(spec, scaler)
    with t2:
        view_compare(spec, scaler, ref)
    with t3:
        view_results(metrics)
    with t4:
        view_quality(metrics)

    st.divider()
    st.caption(
        "Generator: conditional GAN with balanced batching, 300 epochs, "
        "48,574 parameters, running in numpy from exported weights. "
        "Dataset: ULB credit card fraud detection. The train and test split "
        "was fixed before any scaling or resampling, and the test partition "
        "was never resampled or used to fit anything.")


if __name__ == "__main__":
    main()
