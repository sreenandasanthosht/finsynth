"""Build and execute the submission notebooks.

Usage: python tools/build_nb.py <01|02|03|04>
Each notebook is written to notebooks/ with its outputs embedded.
"""
import sys, time
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)

BOOTSTRAP = '''\
# Setup. Works locally and in Google Colab.
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Mount Drive and point FINSYNTH_ROOT at the project folder you copied there.
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["FINSYNTH_ROOT"] = "/content/drive/MyDrive/finsynth"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "tensorflow-cpu", "imbalanced-learn", "xgboost"], check=False)

ROOT = Path(os.environ.get("FINSYNTH_ROOT", Path.cwd().parent))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
print("project root:", ROOT)
'''

def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)


def nb_01():
    return "01_eda.ipynb", [
md("""# 01. Data preparation and exploratory analysis

FinSynth: conditional GAN-based synthetic financial transaction generation for
imbalanced fraud classification.

This notebook creates the locked train and test partitions and explores the
training partition. The split is created before any scaling or resampling, and
the test partition is never touched again in any later notebook."""),
code(BOOTSTRAP),
md("""## Load the raw dataset

The ULB credit card fraud detection dataset. Features `V1` to `V28` are already
PCA components, `Time` is seconds since the first transaction and `Amount` is
the transaction value."""),
code('''import config as C, data as D

df = D.load_raw()
print(f"{len(df):,} transactions, {int(df.Class.sum())} fraud "
      f"({100*df.Class.mean():.3f}%)")
df.head(3)'''),
md("""## Feature engineering

`Time` becomes hour of day, because seconds since the start of the file carries
no meaning outside this dataset. `Amount` is log1p transformed because it is
heavily right skewed. This keeps the feature count at 30."""),
code('''X, y = D.engineer(df)
X.describe().T[["mean", "std", "min", "max"]].head(4)'''),
md("""## Create the locked split

Stratified 80/20, seed 42. The scaler is fitted on the training partition only
and the result is written to disk, so every later notebook loads identical
partitions."""),
code('''manifest = D.build_splits()'''),
md("""### Finding

The training partition holds 394 fraud rows and the test partition 98. With so
few positive test cases, single-run metrics are unstable, so all later results
are reported as the mean of five seeds."""),
code('''X_train, y_train, X_test, y_test = D.load_splits()
print(f"train range [{X_train.min():.3f}, {X_train.max():.3f}]")
print(f"test  range [{X_test.min():.3f}, {X_test.max():.3f}]")'''),
md("""### Finding

The training partition scales to exactly [-1, 1] while the test partition falls
outside it. That is direct evidence the scaler never saw the test data."""),
md("## Class balance"),
code('''counts = np.bincount(y_train)
fig, ax = plt.subplots(figsize=(4, 3))
bars = ax.bar(["Legitimate", "Fraud"], counts, color=["#4C78A8", "#E45756"])
ax.set_yscale("log"); ax.set_ylabel("Transactions (log scale)")
ax.set_title(f"{counts[1]} fraud of {counts.sum():,} ({100*counts[1]/counts.sum():.3f}%)")
for b, c in zip(bars, counts):
    ax.text(b.get_x()+b.get_width()/2, c, f"{c:,}", ha="center", va="bottom")
plt.show()'''),
md("## Which features separate the classes?"),
code('''import eda
tab = eda.table_feature_separation(X_train, y_train)
tab.head(8)[["feature", "ks_stat", "mean_fraud", "mean_legit"]]'''),
md("""### Finding

V14 separates the classes most strongly with a KS statistic of 0.84, followed by
V10, V12 and V4. The fraud class is well separated in the PCA feature space, so
a classifier can already perform reasonably on the raw imbalanced data."""),
code('''eda.fig_top_features(X_train, y_train, tab, k=6)
from IPython.display import Image, display
display(Image(filename=str(C.FIG_DIR / "03_top_separating_features.png")))'''),
md("## Amount and time of day"),
code('''X_raw = D.inverse_transform(X_train)
eda.fig_amount_and_hour(X_raw, y_train)
display(Image(filename=str(C.FIG_DIR / "02_amount_and_hour.png")))'''),
md("""### Finding

Fraud amounts spike sharply at exactly 1.00, the card-testing probe used to
validate a stolen card, and again near 99. Fraud also concentrates between
02:00 and 04:00 while legitimate traffic dips overnight."""),
md("## Correlation structure"),
code('''eda.fig_correlation(X_train, y_train)
display(Image(filename=str(C.FIG_DIR / "04_correlation_by_class.png")))'''),
md("""## Summary

The dataset holds 284,807 transactions of which 492 are fraudulent. The split
was created before any scaling, giving 227,845 training rows with 394 fraud and
56,962 locked test rows with 98 fraud. Fraud is strongly separable in the PCA
features, with V14 reaching a KS statistic of 0.84. The fraud amount
distribution contains two discrete spikes, at 1.00 and near 99, which later
notebooks use as a test of generator quality."""),
    ]


def nb_02():
    return "02_baseline_gan.ipynb", [
md("""# 02. Baseline GAN

An unconditional GAN fitted on the 394 fraud rows in the training partition.
This is the comparison point for the conditional models in notebook 03."""),
code(BOOTSTRAP),
code('''import config as C, data as D, models as M, train as T, similarity as S
X_train, y_train, X_test, y_test = D.load_splits()
real_fraud = X_train[y_train == 1]
print(f"fitting data: {real_fraud.shape[0]} fraud rows, {real_fraud.shape[1]} features")'''),
md("""## Architecture

The generator maps a 32-dimensional noise vector through two hidden layers to a
30-dimensional transaction, with a tanh output matching the [-1, 1] feature
scaling. The discriminator has no batch normalisation, which is standard
practice because it couples samples within a batch and destabilises training."""),
code('''g, d = M.build_pair(conditional=False)
g.summary()'''),
code('''d.summary()'''),
md("""## Training loop

Training uses one-sided label smoothing (real labels at 0.9) and Gaussian noise
added to discriminator inputs. Both stop the discriminator from separating real
from fake too easily, which would starve the generator of gradient.

The cell below runs a short demonstration under a separate tag. The full 3,000
epoch model was trained with `python src/train.py --model baseline`."""),
code('''demo = T.GANTrainer(conditional=False, tag="baseline_demo")
done, secs = demo.fit(real_fraud, y_train[y_train == 1], target_epochs=300, max_seconds=60)
print(f"demonstration run: {done} epochs in {secs:.0f}s")
pd.DataFrame(demo.history).tail(3)'''),
md("## Diagnostics of the fully trained model"),
code('''tr = S.load_trainer("baseline")
print(f"loaded checkpoint at epoch {tr.epoch}")
hist = pd.read_csv(C.METRIC_DIR / "train_log_baseline.csv")

fig, axes = plt.subplots(1, 3, figsize=(11, 3))
axes[0].plot(hist.epoch, hist.d_loss, lw=1, label="discriminator")
axes[0].plot(hist.epoch, hist.g_loss, lw=1, label="generator")
axes[0].set_title("Losses"); axes[0].set_xlabel("Epoch"); axes[0].legend()
axes[1].plot(hist.epoch, hist.d_real, lw=1, label="D(real)")
axes[1].plot(hist.epoch, hist.d_fake, lw=1, label="D(fake)")
axes[1].axhline(0.5, ls="--", c="k", lw=0.8); axes[1].set_ylim(0, 1)
axes[1].set_title("Discriminator output"); axes[1].set_xlabel("Epoch"); axes[1].legend()
axes[2].plot(hist.epoch, hist.gen_std, lw=1, c="#54A24B")
axes[2].axhline(real_fraud.std(axis=0).mean(), ls="--", c="k", lw=0.8)
axes[2].set_title("Spread of generated samples"); axes[2].set_xlabel("Epoch")
plt.tight_layout(); plt.show()'''),
md("""### Finding

Both discriminator outputs sit near 0.45, meaning it cannot reliably separate
real from generated rows. The spread of generated samples converges on the real
fraud spread rather than falling toward zero, so there is no mode collapse."""),
md("## Quality of the synthetic fraud"),
code('''synth = tr.generate(5000, label=1, seed=C.SEED)
m = S.quality_metrics(real_fraud, synth)
pd.Series({k: v for k, v in m.items() if not k.startswith("_")}).round(4)'''),
md("""### Finding

Mean KS of 0.10 across 30 features and a spread ratio of 0.95 indicate a close
distributional match. Nearest-neighbour distance exceeds the real-to-real
baseline, so the generator is not memorising training rows."""),
code('''S.fig_quality("baseline", real_fraud, synth, m)
from IPython.display import Image, display
display(Image(filename=str(C.FIG_DIR / "11_baseline_quality.png")))'''),
md("## The discrete amount modes"),
code('''S.fig_amount_check("baseline", D.inverse_transform(real_fraud),
                   D.inverse_transform(synth))
display(Image(filename=str(C.FIG_DIR / "12_baseline_amount.png")))'''),
md("""### Finding

The generator produces a smooth amount distribution and reproduces neither the
spike at 1.00 nor the one near 99. A tanh output layer cannot place point
masses, so the aggregate statistics look healthy while the discrete
behavioural structure is lost."""),
md("""## Summary

A GAN trained on only 394 fraud rows reached a mean KS of 0.10 against the real
fraud distribution with no mode collapse and no memorisation. Its weakness is
specific rather than general: the discrete amount values characteristic of card
testing are smoothed away."""),
    ]


def nb_03():
    return "03_conditional_gan.ipynb", [
md("""# 03. Conditional GAN

The conditional model takes the class label as an input, so one generator can
produce either class. This notebook compares two versions that differ only in
how training batches are drawn."""),
code(BOOTSTRAP),
code('''import config as C, data as D, models as M, train as T, similarity as S
from scipy import stats
X_train, y_train, X_test, y_test = D.load_splits()
real_fraud = X_train[y_train == 1]
real_legit = X_train[y_train == 0]
X_fit, y_fit = D.gan_fit_data(X_train, y_train)
print(f"fitting set: {len(X_fit):,} rows, {int(y_fit.sum())} fraud "
      f"({100*y_fit.mean():.2f}%)")'''),
md("""## Conditioning mechanism

The class label passes through a learned 16-dimensional embedding. That vector
is concatenated to the generator's noise input and to the discriminator's
feature input. Everything else matches the baseline architecture."""),
code('''g, d = M.build_pair(conditional=True)
g.summary()'''),
md("""## Short demonstration run

The full models were trained with `python src/train.py --model cgan` and
`--model cgan_bal`, 300 epochs each."""),
code('''demo = T.GANTrainer(conditional=True, tag="cgan_demo")
done, secs = demo.fit(X_fit, y_fit, target_epochs=20, max_seconds=45)
print(f"demonstration run: {done} epochs in {secs:.0f}s")'''),
md("""## Two batching strategies

`cgan` draws batches uniformly, so fraud is 0.78 percent of each batch.
`cgan_bal` draws every batch half fraud and half legitimate. Architecture,
epochs, learning rates and seeds are identical."""),
code('''def mean_ks(a, b):
    return float(np.mean([stats.ks_2samp(a[:, j], b[:, j]).statistic
                          for j in range(a.shape[1])]))

rng = np.random.default_rng(0)
legit_sample = real_legit[rng.choice(len(real_legit), 5000, replace=False)]

rows = []
for tag in ["cgan", "cgan_bal"]:
    t = S.load_trainer(tag)
    s1 = t.generate(3000, label=1, seed=1)
    s0 = t.generate(3000, label=0, seed=1)
    rows.append({"model": tag, "epoch": t.epoch,
                 "label1 vs real fraud": mean_ks(s1, real_fraud),
                 "label0 vs real legit": mean_ks(s0, legit_sample),
                 "label0 vs label1": mean_ks(s0, s1)})
comp = pd.DataFrame(rows).round(3)
comp.loc[len(comp)] = ["real reference", None, mean_ks(real_fraud, legit_sample), 0.0, None]
comp'''),
md("""### Finding

With uniform batching the label-1 output sits at KS 0.40 from real fraud; with
balanced batching it reaches 0.10. The label embedding separates the two
outputs in both cases, so the failure is a shortage of minority-class gradient,
not a broken conditioning mechanism."""),
md("## Fidelity comparison across all three generators"),
code('''import json
rows = []
for tag, name in [("baseline", "Baseline GAN"), ("cgan", "cGAN naive"),
                  ("cgan_bal", "cGAN balanced")]:
    q = json.loads((C.METRIC_DIR / f"quality_{tag}.json").read_text())
    rows.append({"model": name, "KS mean": q["ks_mean"], "KS max": q["ks_max"],
                 "Wasserstein": q["wasserstein_mean"],
                 "Correlation error": q["corr_frobenius"],
                 "Spread ratio": q["std_ratio"],
                 "NN distance": q["nn_dist_synth_to_real"]})
pd.DataFrame(rows).round(3)'''),
md("""### Finding

The naive cGAN is roughly four times worse on every fidelity measure. Balanced
batching brings the conditional model level with the baseline and slightly ahead
on correlation structure."""),
code('''tr = S.load_trainer("cgan_bal")
synth = tr.generate(5000, label=1, seed=C.SEED)
m = S.quality_metrics(real_fraud, synth)
S.fig_quality("cgan_bal", real_fraud, synth, m)
from IPython.display import Image, display
display(Image(filename=str(C.FIG_DIR / "11_cgan_bal_quality.png")))'''),
md("""## Summary

Class conditioning alone does not solve imbalance. The embedding gives the
generator the ability to target a class, but with fraud at 0.78 percent of each
batch it receives too little minority-class gradient to learn that class
accurately. Drawing batches half fraud and half legitimate fixed the problem
with no change to architecture, loss or epoch budget, taking fraud fidelity
from a mean KS of 0.40 to 0.10."""),
    ]


def nb_04():
    return "04_evaluation.ipynb", [
md("""# 04. Fraud detection evaluation

Six augmentation conditions, three ratios, five seeds and two classifiers, all
scored on the locked test partition of 56,962 transactions containing 98 real
fraud cases."""),
code(BOOTSTRAP),
code('''import config as C, data as D, evaluate as E
runs = pd.read_csv(C.METRIC_DIR / "evaluation_runs.csv")
print(f"{len(runs)} runs")
runs.head(3)'''),
md("""## Protocol

Every condition changes only the training set. The classifier hyperparameters
are identical throughout, with no `class_weight` or `scale_pos_weight`, because
those are themselves imbalance remedies and would confound the comparison.

| Condition | Training data |
|---|---|
| A | original imbalanced |
| B | random oversampling |
| C | SMOTE |
| D | baseline GAN synthetic fraud |
| E | cGAN naive synthetic fraud |
| F | cGAN balanced synthetic fraud |"""),
code('''summary = (runs.groupby(["classifier", "condition", "ratio"])
           .agg(pr_auc=("pr_auc", "mean"), sd=("pr_auc", "std"),
                recall_at_p80=("recall_at_p80", "mean"), f1=("f1", "mean"))
           .reset_index().round(4))
summary[summary.classifier == "xgboost"].sort_values("pr_auc", ascending=False)'''),
md("""### Finding

Random oversampling at ratio 0.05 gives the highest mean PR-AUC at 0.877, with
no augmentation at 0.864. The best generative condition reaches 0.868."""),
md("## Is any difference significant?"),
code('''paired = pd.read_csv(C.METRIC_DIR / "paired_vs_baseline.csv")
p = paired[paired.classifier == "xgboost"].sort_values("delta_pr_auc", ascending=False)
p[["condition", "ratio", "delta_pr_auc", "p_value"]].round(4)'''),
md("""### Finding

No condition improves PR-AUC significantly against no augmentation. Two results
are significant at the 0.05 level and both are losses: SMOTE at ratio 1.0 and
the balanced cGAN at ratio 0.01."""),
code('''from IPython.display import Image, display
display(Image(filename=str(C.FIG_DIR / "22_delta_vs_baseline.png")))'''),
md("## Precision-recall curves"),
code('''display(Image(filename=str(C.FIG_DIR / "21_pr_curves.png")))'''),
md("""### Finding

The curves are nearly indistinguishable and all collapse at around 0.85 recall,
which is where the 98 test fraud cases run out of separable signal."""),
md("""## Can synthetic fraud replace real fraud?

Three tests that per-feature statistics cannot answer: a detection test, a
train-on-synthetic test-on-real evaluation, and a nearest-neighbour
memorisation check."""),
code('''q = pd.read_csv(C.METRIC_DIR / "quality_tests.csv", index_col=0)
q[["detection_auc", "tstr_pr_auc", "trtr_pr_auc", "tstr_retention",
   "ratio"]].round(3)'''),
md("""### Finding

A classifier trained only on synthetic fraud retains 93 to 95 percent of the
PR-AUC achieved with real fraud, and no model memorises training rows. Every
model is still detectable as synthetic at ROC-AUC 0.95 or above, so matching
marginal distributions is not the same as matching the joint distribution."""),
md("""## Summary

No augmentation method, conventional or generative, improved fraud detection
over the original imbalanced training data on this dataset. SMOTE at full
balance significantly degraded it. The synthetic records nevertheless retain
most of the discriminative signal of real fraud and show no memorisation, which
points to privacy-preserving data sharing rather than augmentation as the
practical use of conditional generative modelling here.

Limitations: neither generator reproduces the discrete amount modes, synthetic
records remain easily detectable, the conditional models were fitted on a
50,000-row subsample of the legitimate class, and results are specific to a
dataset whose features are already PCA components."""),
    ]


BUILDERS = {"01": nb_01, "02": nb_02, "03": nb_03, "04": nb_04}

if __name__ == "__main__":
    which = sys.argv[1]
    name, cells = BUILDERS[which]()
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}}
    t0 = time.time()
    client = NotebookClient(nb, timeout=160, kernel_name="python3",
                            resources={"metadata": {"path": str(NB_DIR)}},
                            allow_errors=True)
    client.execute()
    out = NB_DIR / name
    nbf.write(nb, out)

    errs = [c for c in nb.cells if c.cell_type == "code"
            and any(o.get("output_type") == "error" for o in c.get("outputs", []))]
    print(f"{name}: {len(nb.cells)} cells, executed in {time.time()-t0:.0f}s, "
          f"{len(errs)} cell errors")
    for c in errs[:3]:
        for o in c.outputs:
            if o.get("output_type") == "error":
                print("  ERROR:", o["ename"], str(o["evalue"])[:200])
