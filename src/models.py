"""Generator and discriminator architectures for FinSynth.

Two variants share one builder:

  conditional = False   baseline GAN, fitted on fraud rows only
  conditional = True    cGAN, fitted on both classes with the class label as a
                        conditioning input

The conditioning mechanism is a learned embedding of the binary class label,
concatenated to the generator's noise vector and to the discriminator's feature
vector. This is what lets the cGAN learn transaction structure from the whole
training partition while still being asked to produce a specific class.
"""

import sys
from pathlib import Path

import keras
from keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def build_generator(conditional=True, name=None):
    """Noise (and optionally a class label) to one synthetic transaction."""
    noise_in = keras.Input(shape=(C.NOISE_DIM,), name="noise")
    inputs = [noise_in]
    h = noise_in

    if conditional:
        label_in = keras.Input(shape=(1,), dtype="int32", name="label")
        inputs.append(label_in)
        emb = layers.Embedding(2, C.LABEL_EMB_DIM, name="g_label_emb")(label_in)
        h = layers.Concatenate()([noise_in, layers.Flatten()(emb)])

    for units in (128, 256):
        h = layers.Dense(units)(h)
        h = layers.BatchNormalization()(h)
        h = layers.ReLU()(h)

    # tanh matches the [-1, 1] feature scaling applied in data.py
    out = layers.Dense(C.N_FEATURES, activation="tanh", name="transaction")(h)
    return keras.Model(inputs, out, name=name or
                       ("cgan_generator" if conditional else "gan_generator"))


def build_discriminator(conditional=True, name=None):
    """One transaction (and optionally a class label) to a realness logit.

    No BatchNormalization here, which is standard practice: it couples samples
    within a batch and destabilises the discriminator. Dropout provides the
    regularisation instead.
    """
    feat_in = keras.Input(shape=(C.N_FEATURES,), name="transaction")
    inputs = [feat_in]
    h = feat_in

    if conditional:
        label_in = keras.Input(shape=(1,), dtype="int32", name="label")
        inputs.append(label_in)
        emb = layers.Embedding(2, C.LABEL_EMB_DIM, name="d_label_emb")(label_in)
        h = layers.Concatenate()([feat_in, layers.Flatten()(emb)])

    for units in (256, 128):
        h = layers.Dense(units)(h)
        h = layers.LeakyReLU(negative_slope=0.2)(h)
        h = layers.Dropout(0.3)(h)

    # Logits, not probabilities. The loss uses from_logits=True, which is
    # numerically more stable than a sigmoid followed by log.
    out = layers.Dense(1, name="logit")(h)
    return keras.Model(inputs, out, name=name or
                       ("cgan_discriminator" if conditional else "gan_discriminator"))


def build_pair(conditional=True):
    return build_generator(conditional), build_discriminator(conditional)


if __name__ == "__main__":
    for cond in (False, True):
        g, d = build_pair(cond)
        tag = "cGAN" if cond else "baseline GAN"
        print(f"{tag:14s} G params {g.count_params():>7,} | "
              f"D params {d.count_params():>7,}")
