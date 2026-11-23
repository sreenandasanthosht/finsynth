# FinSynth: Conditional GAN-Based Synthetic Financial Transaction Generation for Imbalanced Fraud Classification

## Abstract (revised after experiments)

Financial fraud detection is a significant challenge in the banking and
financial services industry, particularly due to the highly imbalanced nature
of transaction datasets, where fraudulent transactions constitute only a small
proportion of the total records. This project presents FinSynth, a synthetic
financial transaction generation framework based on Conditional Generative
Adversarial Networks (cGANs), and evaluates whether synthetic minority-class
augmentation improves fraud classification.

The approach extends the conventional GAN architecture by concatenating a
learned embedding of the class label to the generator's noise vector and to the
discriminator's feature vector, enabling generation of transaction records
belonging to a specified class. Three generative models are trained: an
unconditional GAN fitted on the fraud rows alone, a cGAN fitted on both classes
with uniform batch sampling, and a cGAN fitted with class-balanced batch
sampling. Synthetic fraud records augment the minority class at three ratios and
are compared against the original imbalanced dataset, random oversampling and
the Synthetic Minority Over-sampling Technique (SMOTE).

Experiments use the publicly available ULB credit card fraud detection dataset
(284,807 transactions, 492 fraudulent, 0.173 percent). The train and test
partitions were fixed before any scaling or resampling, and the test partition
of 56,962 transactions containing 98 fraud cases was never resampled or used to
fit any component. Six augmentation conditions were evaluated with identical
downstream classifiers across five random seeds, measured by precision, recall,
F1-score and Precision-Recall Area Under the Curve, alongside statistical
similarity measures, a real-against-synthetic detection test, a
train-on-synthetic test-on-real evaluation and a nearest-neighbour memorisation
check.

The results show that no augmentation method produced a statistically
significant improvement in PR-AUC over the original imbalanced data, and that
SMOTE at full balance significantly degraded performance. Two secondary findings
carry more weight than the primary comparison. First, class conditioning alone
is insufficient under extreme imbalance: with uniform batch sampling the
minority class formed 0.78 percent of each batch and fraud fidelity collapsed
(mean KS 0.40), while class-balanced batching restored it (mean KS 0.10) with no
architectural change. Second, although the synthetic records do not improve
classification, they retain 93 percent of the discriminative signal of real
fraud under train-on-synthetic test-on-real evaluation and show no evidence of
memorising training rows, which supports privacy-preserving data sharing rather
than augmentation as the practical application of conditional generative
modelling in this setting. A React application demonstrates live synthetic
transaction generation in the browser together with the comparative results.
