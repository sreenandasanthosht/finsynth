# FinSynth

Conditional GAN-based synthetic financial transaction generation for imbalanced
fraud classification.

MSc Data Science, Generative AI semester project.
Course: MDS 510A-5 Applied Generative AI, CHRIST (Deemed to be University).
Author: Sreenanda T (2548051)

## Submission map

The assignment has four phases. Each is located as follows.

| Phase | Deliverable | Where |
|---|---|---|
| 1 | Comparative study (report) | `docs/phase1_comparative_study.md`, Section 5 of `docs/FinSynth_Project_Report.pdf` |
| 2 | Bottleneck selection (proposal) | `docs/phase2_bottleneck_proposal.md`, Section 6 of the report |
| 3 | Implementation and benchmarking (code) | `src/`, `notebooks/`, `checkpoints/`, `results/`, Section 7 of the report, `RESULTS.md` |
| 4 | Real-world deployment (demo) | `app/streamlit_app.py`, screenshots in `results/screenshots/`, Section 8 of the report |

The full report is `docs/FinSynth_Project_Report.pdf`. References are in
`docs/references.md`.

## Headline results

- Class-balanced batching cut the mean Kolmogorov-Smirnov statistic against
  real fraud from 0.401 to 0.102 and raised train-on-synthetic test-on-real
  retention from 39 to 93 percent, with no change to the architecture.
- No augmentation method significantly improved Precision-Recall AUC over the
  original imbalanced data across 160 runs, and SMOTE at full balance
  significantly degraded it.
- The exported generator produces about 570,000 records per second on two CPU
  cores.

## Research question

Does class-conditioned synthetic data generation provide measurable benefit over
conventional oversampling when training fraud classifiers on highly imbalanced
transaction data?

Phase 3 benchmarks a baseline conditional GAN (uniform batching) against an
improved one (class-balanced batching), with an unconditional GAN as a
reference. Synthetic augmentation is compared against the original imbalanced
dataset, random oversampling, and SMOTE.

## Dataset

ULB credit card fraud detection dataset (Kaggle).

- 284,807 transactions, 492 fraudulent (0.172 percent)
- 30 features: `Time`, `Amount`, and `V1` to `V28` (already PCA components)
- All features numeric, so no mixed-type handling is required

The CSV is not tracked in git. Download it from Kaggle and place it at:

    data/raw/creditcard.csv

## Methodology rule

The train/test split happens before any resampling, scaling, or synthetic data
generation.

1. Stratified 80/20 split with a fixed seed. Roughly 394 fraud rows in train and
   98 in test.
2. The test partition is then locked. No oversampling, no SMOTE, no synthetic
   rows, and no scaler fitting ever touches it.
3. Every augmentation method is applied to the training partition only.
4. All five experimental conditions are scored on the same locked test set using
   an identical downstream classifier.

Resampling before splitting leaks minority-class information into the test set
and inflates recall, which is the most common way this project type produces
invalid results.

## Experimental conditions

| Condition | Training data |
|---|---|
| A | Original imbalanced |
| B | Random oversampling |
| C | SMOTE |
| D | Unconditional GAN augmented |
| E | cGAN augmented (naive batching) |
| F | cGAN augmented (balanced batching) |

Three generative models are trained:

- `baseline`: unconditional GAN fitted on the 394 fraud rows only.
- `cgan`: conditional GAN fitted on both classes, batches drawn uniformly, so
  fraud is 0.78 percent of each batch.
- `cgan_bal`: identical architecture, but every batch is drawn half fraud and
  half legitimate.

The naive cGAN is kept as a condition rather than discarded, because the gap
between `cgan` and `cgan_bal` is itself a result: class conditioning alone does
not fix imbalance if the minority class is still rare inside each batch.

Primary metric: PR-AUC. Accuracy and ROC-AUC are misleading at 0.172 percent
positives. Every condition is run with 5 random seeds and reported as mean and
standard deviation, because 98 fraud cases in the test set make single-run
results unstable.

## Repository layout

    docs/                  report, Phase 1 and Phase 2 documents, references
    data/raw/              creditcard.csv (not tracked)
    data/processed/        locked splits and fitted scaler
    notebooks/             01_eda, 02_baseline_gan, 03_conditional_gan, 04_evaluation
    src/
      data.py              loading, splitting, scaling
      models.py            Generator and Discriminator (GAN and cGAN)
      train.py             training loops
      sampling.py          synthetic row generation
      evaluate.py          downstream classifier and metrics
      similarity.py        KS, Wasserstein, correlation, detection test
    results/figures/       plots
    results/metrics/       metrics CSVs
    checkpoints/           final generator and discriminator weights (optimiser state not tracked)
    app/streamlit_app.py   demonstration app
    results/screenshots/   application screenshots used in the report

## Setup

    pip install -r requirements.txt

## Demonstration app

`app/streamlit_app.py` is the demonstration application. It runs the trained
generator directly in numpy from the weights exported by `src/export_web.py`,
so it needs neither TensorFlow nor the training checkpoints. Four tabs cover
live generation, distribution comparison against real fraud, the detection
results, and the synthetic quality tests.

Run it locally from the repository root:

    pip install -r requirements.txt
    streamlit run app/streamlit_app.py

### Deploying to Streamlit Community Cloud

1. Push this repository to GitHub. `app/data/*.json` must be committed, since
   the app loads the generator weights from there. The dataset, the processed
   splits and the checkpoints are excluded by `.gitignore` and are not needed.
2. On share.streamlit.io, create an app pointing at this repository with
   `app/streamlit_app.py` as the entrypoint file.
3. Dependencies come from `requirements.txt` at the repository root, which
   lists only what the app needs. The full training environment is in
   `requirements-dev.txt` under a different filename on purpose, because
   Community Cloud uses the first dependency file it finds and installing
   TensorFlow there would be slow and unnecessary.

A React build of the same application also exists at `app/index.html`, with its
vendored libraries in `app/vendor/`. It runs the same generator in JavaScript
and needs no Python at all.

## Environment notes

Framework: TensorFlow 2.21 (CPU build) with Keras 3.12, not PyTorch. The project
compute environment has no GPU, and the PyTorch Linux wheel on PyPI requires
roughly 2.5 GB of NVIDIA CUDA libraries that cannot be installed there. The
`tensorflow-cpu` build is 274 MB and runs without CUDA. The models are small
MLPs, so the framework choice does not affect the research question or results.

Measured training cost on 2 CPU cores, batch size 256:

- cGAN on the full training partition (227,845 rows): 10.8 s per epoch, so 300
  epochs is roughly 54 minutes.
- Baseline GAN on 394 fraud rows: 2 steps per epoch, effectively instant.

Training runs in 180-second segments, so `train.py` saves a checkpoint and an
optimiser state after every segment and resumes from the last checkpoint. Long
runs proceed as a sequence of resumed segments rather than one continuous
process. Checkpoints go to `checkpoints/` and the epoch counter and loss history
go to `results/metrics/train_log_<model>.csv`.

## Notebooks

Four executed notebooks with outputs embedded are in `notebooks/`:

    01_eda.ipynb               data preparation, the locked split, exploratory analysis
    02_baseline_gan.ipynb      unconditional GAN on the 394 fraud rows
    03_conditional_gan.ipynb   cGAN, and the effect of balanced batch sampling
    04_evaluation.ipynb        six augmentation conditions on the locked test set

They load the trained checkpoints rather than retraining, apart from short
demonstration runs under separate tags. Rebuild and re-execute any of them with:

    python tools/build_nb.py 01

Each notebook starts with a setup cell that also works in Google Colab: it
mounts Drive, expects the project at `/content/drive/MyDrive/finsynth`, and
installs the dependencies.
