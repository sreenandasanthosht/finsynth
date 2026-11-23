# FinSynth results

All numbers produced by the scripts in `src/`. Raw per-run data is in
`results/metrics/evaluation_runs.csv` (160 runs).

## 1. Data

| | Rows | Fraud | Share |
|---|---|---|---|
| Full dataset | 284,807 | 492 | 0.173% |
| Training partition | 227,845 | 394 | 0.173% |
| Test partition (locked) | 56,962 | 98 | 0.172% |

Raw file SHA-256 recorded in `data/processed/manifest.json`. Split seed 42,
stratified, 80/20. Scaler fitted on the training partition only. Evidence of no
leakage: the training partition scales to exactly [-1.000, 1.000] while the test
partition lands at [-1.053, 1.121], because the scaler never saw it.

## 2. Generative models

| Model | Fitted on | Epochs | Batch composition |
|---|---|---|---|
| `baseline` | 394 fraud rows | 3,000 | fraud only |
| `cgan` | 394 fraud + 50,000 legitimate | 300 | uniform (0.78% fraud) |
| `cgan_bal` | 394 fraud + 50,000 legitimate | 300 | 50% fraud, 50% legitimate |

Architecture is identical for `cgan` and `cgan_bal`. Generator 48,574
parameters, discriminator 45,089.

### Fidelity of synthetic fraud

| Model | KS mean | KS max | Wasserstein | Correlation error | Spread ratio |
|---|---|---|---|---|---|
| baseline | 0.104 | 0.223 | 0.023 | 3.35 | 0.95 |
| cgan | 0.401 | 0.843 | 0.129 | 17.14 | 0.98 |
| cgan_bal | 0.102 | 0.273 | 0.022 | 3.18 | 0.96 |

Finding: uniform batching left fraud at 0.78 percent of each batch, so the
generator received almost no minority-class gradient and its label-1 output sat
between the two real distributions. Balanced batching fixed this with no change
to the architecture, loss or epoch count.

## 3. Downstream fraud detection

XGBoost, identical hyperparameters across all conditions, 5 seeds, scored on the
locked test partition. Best ratio shown per condition.

| Condition | Ratio | PR-AUC | SD | Change vs no augmentation | p |
|---|---|---|---|---|---|
| Random oversampling | 0.05 | 0.8767 | 0.0022 | +0.0125 | 0.073 |
| cGAN (naive) | 0.05 | 0.8678 | 0.0033 | +0.0037 | 0.462 |
| No augmentation | n/a | 0.8641 | 0.0109 | reference | n/a |
| cGAN (balanced) | 0.05 | 0.8622 | 0.0088 | -0.0020 | 0.819 |
| Baseline GAN | 0.05 | 0.8591 | 0.0011 | -0.0050 | 0.367 |
| SMOTE | 0.05 | 0.8564 | 0.0050 | -0.0077 | 0.317 |

Finding: no method improves PR-AUC significantly. Two results are significant at
the 0.05 level and both are losses: SMOTE at ratio 1.0 (-0.0241, p = 0.010) and
the balanced cGAN at ratio 0.01 (-0.0126, p = 0.035). Logistic regression shows
the same pattern more severely, with GAN augmentation at ratio 1.0 dropping
PR-AUC from 0.710 to 0.504.

## 4. Can synthetic fraud replace real fraud?

| Model | Detection ROC-AUC | TSTR PR-AUC | TRTR PR-AUC | Retention | NN distance ratio |
|---|---|---|---|---|---|
| baseline | 0.961 | 0.817 | 0.860 | 95% | 1.11 |
| cgan | 1.000 | 0.335 | 0.860 | 39% | 2.04 |
| cgan_bal | 0.949 | 0.797 | 0.860 | 93% | 0.98 |

Finding: a classifier trained only on synthetic fraud retains 93 to 95 percent
of the PR-AUC achieved with real fraud, and no model memorises training rows
(nearest-neighbour distances match or exceed the real-to-real baseline of
0.433). However, every model remains easily identifiable as synthetic
(detection ROC-AUC 0.95 or above), so matching marginal distributions does not
mean matching the joint distribution.

## 5. Limitations

- Neither generator reproduces the discrete spikes in the real fraud amount
  distribution at exactly 1.00 (card-testing probes) and near 99. A tanh output
  layer produces a continuous distribution and cannot place point masses.
- Detection ROC-AUC of 0.95 means the synthetic records are not interchangeable
  with real ones for any purpose requiring indistinguishability.
- Results are specific to this dataset, whose features are already PCA
  components and whose fraud class is tightly clustered.
- The cGAN models were fitted on a 50,000-row subsample of the legitimate class
  rather than all 227,451, to keep training time practical.
