"""Pre-generate pools of synthetic fraud rows, one per trained generator.

Evaluation draws from these pools instead of invoking the generators on every
run, which keeps the evaluation loop free of TensorFlow and makes repeated runs
cheap and reproducible.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import similarity as S

MODELS = ["baseline", "cgan", "cgan_bal"]
POOL_SIZE = 250_000


def pool_path(tag):
    return C.PROC_DIR / f"synth_{tag}.npz"


def build_pool(tag, n=POOL_SIZE, seed=C.SEED):
    tr = S.load_trainer(tag)
    fraud = tr.generate(n, label=1, seed=seed)
    arrays = {"fraud": fraud.astype("float32")}
    if tag.startswith("cgan"):
        # The conditional models can also produce legitimate rows, which the
        # demonstration app uses to show both classes.
        arrays["legit"] = tr.generate(20_000, label=0,
                                      seed=seed + 1).astype("float32")
    np.savez_compressed(pool_path(tag), **arrays)
    print(f"  {tag}: fraud pool {fraud.shape}"
          + (f", legit pool {arrays['legit'].shape}" if "legit" in arrays else ""))


def load_pool(tag, kind="fraud"):
    p = pool_path(tag)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing. Run: python src/sampling.py")
    return np.load(p)[kind]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=POOL_SIZE)
    args = ap.parse_args()
    print(f"Generating synthetic pools of {args.n:,} fraud rows")
    for tag in MODELS:
        build_pool(tag, args.n)


if __name__ == "__main__":
    main()
