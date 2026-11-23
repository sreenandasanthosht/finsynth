"""Resumable GAN and cGAN training for FinSynth.

Training runs in time-limited segments. Each segment trains until either the
target epoch count or the time budget is reached, then writes a checkpoint
containing generator weights, discriminator weights, both optimiser states and
the epoch counter. The next segment resumes exactly where the previous one
stopped, so Adam's moment estimates are preserved across segments.

Usage:
    python src/train.py --model baseline
    python src/train.py --model cgan
Repeat the same command until it reports that the target epochs are reached.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import data as D
import models as M


# --------------------------------------------------------------------------
# checkpointing
# --------------------------------------------------------------------------
class Checkpoint:
    """Saves and restores everything needed to resume training mid-run."""

    def __init__(self, tag):
        self.tag = tag
        self.g_w = C.CKPT_DIR / f"{tag}_generator.weights.h5"
        self.d_w = C.CKPT_DIR / f"{tag}_discriminator.weights.h5"
        self.opt = C.CKPT_DIR / f"{tag}_optimizers.npz"
        self.state = C.CKPT_DIR / f"{tag}_state.json"

    def exists(self):
        return all(p.exists() for p in (self.g_w, self.d_w, self.state))

    def save(self, g, d, g_opt, d_opt, epoch, history):
        g.save_weights(self.g_w)
        d.save_weights(self.d_w)
        np.savez(
            self.opt,
            **{f"g{i}": v.numpy() for i, v in enumerate(g_opt.variables)},
            **{f"d{i}": v.numpy() for i, v in enumerate(d_opt.variables)},
        )
        self.state.write_text(json.dumps({"epoch": epoch, "tag": self.tag}))
        pd.DataFrame(history).to_csv(
            C.METRIC_DIR / f"train_log_{self.tag}.csv", index=False)

    def restore(self, g, d, g_opt, d_opt):
        g.load_weights(self.g_w)
        d.load_weights(self.d_w)
        if self.opt.exists():
            z = np.load(self.opt)
            for i, v in enumerate(g_opt.variables):
                if f"g{i}" in z:
                    v.assign(z[f"g{i}"])
            for i, v in enumerate(d_opt.variables):
                if f"d{i}" in z:
                    v.assign(z[f"d{i}"])
        epoch = json.loads(self.state.read_text())["epoch"]
        log = C.METRIC_DIR / f"train_log_{self.tag}.csv"
        history = pd.read_csv(log).to_dict("list") if log.exists() else None
        return epoch, history


# --------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------
class GANTrainer:
    def __init__(self, conditional, tag, seed=C.SEED):
        keras.utils.set_random_seed(seed)
        self.conditional = conditional
        self.tag = tag
        self.G, self.Dsc = M.build_pair(conditional)
        self.g_opt = keras.optimizers.Adam(C.G_LR, beta_1=C.ADAM_BETA1)
        self.d_opt = keras.optimizers.Adam(C.D_LR, beta_1=C.ADAM_BETA1)
        self.g_opt.build(self.G.trainable_variables)
        self.d_opt.build(self.Dsc.trainable_variables)
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)
        self.ckpt = Checkpoint(tag)
        self.epoch = 0
        self.history = {k: [] for k in
                        ("epoch", "d_loss", "g_loss", "d_real", "d_fake", "gen_std")}

    # -- model calls hide the conditional/unconditional difference -----------
    def _g(self, z, lab, training):
        return self.G([z, lab], training=training) if self.conditional \
            else self.G(z, training=training)

    def _d(self, x, lab, training):
        return self.Dsc([x, lab], training=training) if self.conditional \
            else self.Dsc(x, training=training)

    @tf.function(reduce_retracing=True)
    def _step(self, xb, lb):
        bs = tf.shape(xb)[0]
        z = tf.random.normal((bs, C.NOISE_DIM))

        # discriminator: real labelled 0.9 (one-sided smoothing), fake 0.0
        with tf.GradientTape() as tape_d:
            fake = self._g(z, lb, True)
            xb_n = xb + tf.random.normal(tf.shape(xb), stddev=C.D_INPUT_NOISE)
            fk_n = fake + tf.random.normal(tf.shape(fake), stddev=C.D_INPUT_NOISE)
            d_real = self._d(xb_n, lb, True)
            d_fake = self._d(fk_n, lb, True)
            d_loss = (self.bce(tf.ones_like(d_real) * C.LABEL_SMOOTHING, d_real)
                      + self.bce(tf.zeros_like(d_fake), d_fake))
        self.d_opt.apply_gradients(
            zip(tape_d.gradient(d_loss, self.Dsc.trainable_variables),
                self.Dsc.trainable_variables))

        # generator: wants the discriminator to call its output real
        z2 = tf.random.normal((bs, C.NOISE_DIM))
        with tf.GradientTape() as tape_g:
            fake2 = self._g(z2, lb, True)
            d_out = self._d(fake2, lb, True)
            g_loss = self.bce(tf.ones_like(d_out), d_out)
        self.g_opt.apply_gradients(
            zip(tape_g.gradient(g_loss, self.G.trainable_variables),
                self.G.trainable_variables))

        return (d_loss, g_loss,
                tf.reduce_mean(tf.sigmoid(d_real)),
                tf.reduce_mean(tf.sigmoid(d_fake)))

    def generate(self, n, label=1, seed=None):
        """Sample n synthetic rows in scaled feature space."""
        if seed is not None:
            tf.random.set_seed(seed)
        z = tf.random.normal((n, C.NOISE_DIM))
        lab = tf.fill((n, 1), int(label))
        return self._g(z, lab, False).numpy()

    def fit(self, X, y, target_epochs, max_seconds, balanced=False):
        """Train in a time-limited segment, then checkpoint.

        balanced=True draws every batch half fraud and half legitimate.
        Without it, fraud is 0.78 percent of the fitting set, so the
        generator receives almost no minority-class gradient signal and the
        label-conditioned fraud output stays poor.
        """
        n = len(X)
        bs = C.BATCH_SIZE if n >= 4 * C.BATCH_SIZE else max(32, n // 4)
        steps = max(1, n // bs)
        rng = np.random.default_rng(C.SEED + self.epoch)
        fraud_idx = np.flatnonzero(y == 1)
        legit_idx = np.flatnonzero(y == 0)
        t0 = time.time()
        done_this_segment = 0

        while self.epoch < target_epochs and time.time() - t0 < max_seconds:
            idx = rng.permutation(n)
            agg = np.zeros(4)
            for s in range(steps):
                if balanced:
                    sl = np.concatenate([
                        rng.choice(fraud_idx, bs // 2, replace=True),
                        rng.choice(legit_idx, bs - bs // 2, replace=False)])
                else:
                    sl = idx[s * bs:(s + 1) * bs]
                out = self._step(
                    tf.constant(X[sl]),
                    tf.constant(y[sl].reshape(-1, 1).astype("int32")))
                agg += np.array([float(v) for v in out])
            agg /= steps
            self.epoch += 1
            done_this_segment += 1

            if self.epoch % 10 == 0 or self.epoch == target_epochs:
                sample = self.generate(512, label=1)
                self.history["epoch"].append(self.epoch)
                self.history["d_loss"].append(agg[0])
                self.history["g_loss"].append(agg[1])
                self.history["d_real"].append(agg[2])
                self.history["d_fake"].append(agg[3])
                # mean per-feature spread of generated samples. Collapse toward
                # zero is the signature of mode collapse.
                self.history["gen_std"].append(float(sample.std(axis=0).mean()))

        self.ckpt.save(self.G, self.Dsc, self.g_opt, self.d_opt,
                       self.epoch, self.history)
        return done_this_segment, time.time() - t0

    def maybe_restore(self):
        if self.ckpt.exists():
            self.epoch, hist = self.ckpt.restore(
                self.G, self.Dsc, self.g_opt, self.d_opt)
            if hist:
                self.history = hist
            return True
        return False


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def get_fit_data(model):
    X_train, y_train, _, _ = D.load_splits()
    if model == "baseline":
        # Baseline GAN sees fraud rows only: 394 examples.
        mask = y_train == 1
        return X_train[mask], y_train[mask]
    # cGAN sees both classes, majority class subsampled.
    return D.gan_fit_data(X_train, y_train)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    choices=["baseline", "cgan", "cgan_bal"], required=True)
    ap.add_argument("--target-epochs", type=int, default=None)
    ap.add_argument("--max-seconds", type=float, default=C.SEGMENT_SECONDS)
    args = ap.parse_args()

    target = args.target_epochs or (
        C.EPOCHS_BASELINE if args.model == "baseline" else C.EPOCHS_CGAN)
    X, y = get_fit_data(args.model)

    tr = GANTrainer(conditional=args.model.startswith("cgan"),
                    tag=args.model)
    resumed = tr.maybe_restore()
    print(f"[{args.model}] fit set {X.shape[0]:,} rows, "
          f"{int(y.sum())} fraud | resumed={resumed} | start epoch {tr.epoch}")

    if tr.epoch >= target:
        print(f"[{args.model}] COMPLETE at {tr.epoch}/{target} epochs")
        return

    did, secs = tr.fit(X, y, target, args.max_seconds,
                       balanced=(args.model == "cgan_bal"))
    h = tr.history
    print(f"[{args.model}] +{did} epochs in {secs:.0f}s -> {tr.epoch}/{target}")
    if h["epoch"]:
        print(f"  d_loss {h['d_loss'][-1]:.3f} | g_loss {h['g_loss'][-1]:.3f} "
              f"| D(real) {h['d_real'][-1]:.2f} | D(fake) {h['d_fake'][-1]:.2f} "
              f"| gen_std {h['gen_std'][-1]:.3f}")
    print("COMPLETE" if tr.epoch >= target else "RESUME NEEDED")


if __name__ == "__main__":
    main()
