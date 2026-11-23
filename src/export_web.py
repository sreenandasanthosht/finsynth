"""Export everything the React demonstration app needs into app/data/.

The generator is small enough to run in the browser. Batch normalisation is
folded into a single affine transform per layer, because at inference time
BN is exactly scale and shift with fixed statistics. Weights are written as
base64 float32, which is about half the size of JSON numbers.
"""

import base64
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import similarity as S

OUT = C.ROOT / "app" / "data"
OUT.mkdir(parents=True, exist_ok=True)


def b64(arr):
    return base64.b64encode(np.asarray(arr, dtype="float32").tobytes()).decode()


def export_generator(tag="cgan_bal"):
    tr = S.load_trainer(tag)
    g = tr.G
    emb = [l for l in g.layers
           if l.__class__.__name__ == "Embedding"][0]
    dense = [l for l in g.layers if l.__class__.__name__ == "Dense"]
    bns = [l for l in g.layers if "BatchNormalization" in l.__class__.__name__]

    blocks = []
    for i, dl in enumerate(dense):
        W, b = dl.get_weights()
        block = {"W": b64(W), "b": b64(b), "shape": list(W.shape)}
        if i < len(bns):
            gamma, beta, mmean, mvar = bns[i].get_weights()
            eps = bns[i].epsilon
            # fold BN: y = scale * x + shift
            scale = gamma / np.sqrt(mvar + eps)
            shift = beta - mmean * scale
            block["bn_scale"] = b64(scale)
            block["bn_shift"] = b64(shift)
            block["act"] = "relu"
        else:
            block["act"] = "tanh"
        blocks.append(block)

    spec = {
        "tag": tag,
        "noise_dim": C.NOISE_DIM,
        "embedding": b64(emb.get_weights()[0]),
        "embedding_dim": C.LABEL_EMB_DIM,
        "blocks": blocks,
        "features": C.FEATURES,
    }
    (OUT / "generator.json").write_text(json.dumps(spec))
    kb = (OUT / "generator.json").stat().st_size / 1024
    print(f"  generator.json  {kb:.0f} KB  ({len(blocks)} dense blocks)")
    return tr


def export_scaler():
    sc = D.load_scaler()
    (OUT / "scaler.json").write_text(json.dumps({
        "min": sc.data_min_.tolist(),
        "max": sc.data_max_.tolist(),
        "features": C.FEATURES,
    }))
    print("  scaler.json")


def export_reference_data():
    """Real fraud rows for the comparison view, plus class summary."""
    X_train, y_train, _, _ = D.load_splits()
    real_fraud = X_train[y_train == 1]
    rng = np.random.default_rng(C.SEED)
    legit_sample = X_train[y_train == 0][
        rng.choice(int((y_train == 0).sum()), 1500, replace=False)]
    (OUT / "reference.json").write_text(json.dumps({
        "real_fraud": b64(real_fraud),
        "real_fraud_shape": list(real_fraud.shape),
        "real_legit_sample": b64(legit_sample),
        "real_legit_shape": list(legit_sample.shape),
        "features": C.FEATURES,
        "counts": {"train_rows": int(len(y_train)),
                   "train_fraud": int(y_train.sum())},
    }))
    kb = (OUT / "reference.json").stat().st_size / 1024
    print(f"  reference.json  {kb:.0f} KB")


def export_metrics():
    import pandas as pd
    runs = pd.read_csv(C.METRIC_DIR / "evaluation_runs.csv")
    summary = (runs.groupby(["classifier", "condition", "ratio"])
               .agg(pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
                    recall_at_p80=("recall_at_p80", "mean"),
                    f1=("f1", "mean"), train_rows=("train_rows", "mean"))
               .reset_index())
    payload = {
        "summary": summary.to_dict("records"),
        "paired": pd.read_csv(C.METRIC_DIR / "paired_vs_baseline.csv")
                    .to_dict("records"),
        "quality": json.loads((C.METRIC_DIR / "quality_tests.json").read_text()),
        "fidelity": pd.read_csv(C.METRIC_DIR / "quality_comparison.csv")
                      .to_dict("records"),
        "manifest": json.loads((C.PROC_DIR / "manifest.json").read_text()),
    }
    (OUT / "metrics.json").write_text(json.dumps(payload))
    kb = (OUT / "metrics.json").stat().st_size / 1024
    print(f"  metrics.json  {kb:.0f} KB")


def verify(tr):
    """Reimplement the forward pass in numpy exactly as the browser will."""
    spec = json.loads((OUT / "generator.json").read_text())

    def dec(s, shape=None):
        a = np.frombuffer(base64.b64decode(s), dtype="float32")
        return a.reshape(shape) if shape else a

    rng = np.random.default_rng(0)
    z = rng.normal(size=(8, C.NOISE_DIM)).astype("float32")
    emb = dec(spec["embedding"], (2, C.LABEL_EMB_DIM))
    h = np.hstack([z, np.repeat(emb[1:2], 8, axis=0)])
    for blk in spec["blocks"]:
        W = dec(blk["W"], tuple(blk["shape"]))
        h = h @ W + dec(blk["b"])
        if blk["act"] == "relu":
            h = h * dec(blk["bn_scale"]) + dec(blk["bn_shift"])
            h = np.maximum(h, 0)
        else:
            h = np.tanh(h)

    import tensorflow as tf
    ref = tr.G([tf.constant(z), tf.constant(np.ones((8, 1), dtype="int32"))],
               training=False).numpy()
    err = float(np.abs(h - ref).max())
    print(f"  forward-pass check: max abs difference {err:.2e} "
          f"({'OK' if err < 1e-4 else 'MISMATCH'})")
    return err < 1e-4


if __name__ == "__main__":
    print("Exporting web app data")
    tr = export_generator()
    export_scaler()
    export_reference_data()
    export_metrics()
    verify(tr)
