> Section, table and figure numbers in this file follow the full report, `docs/FinSynth_Project_Report.pdf`. Citations are listed in `docs/references.md`.

# 6. Phase 2: Bottleneck Selection

## 6.1 Selected architecture

The conditional GAN was selected. Four properties of the comparison in Section 5 drive the choice.
Generation needs a single network pass, which keeps the Phase 4 application small enough to run in
NumPy without a deep learning framework. The class label enters the model directly, so one generator
produces fraud or legitimate records on request, which is the operation the downstream task needs.
Training is practical on two CPU cores, with 3,000 epochs of the unconditional GAN taking 43
seconds. And the known weaknesses of the family, in particular mode coverage, are structural and
therefore open to a structural remedy. The choice has a cost that the comparison makes explicit:
published tabular benchmarks favour diffusion models on fidelity, so the selection prioritises
speed, controllability and deployability over the highest expected fidelity.

## 6.2 Selected limitation: starvation of the minority class

GANs are known to cover the modes of the data distribution poorly (Salimans et al., 2016; Xiao et
al., 2022). A conditional GAN trained on imbalanced data meets a sharper form of that limitation.
Each training batch is a sample of the data, so the generator learns the distribution of a class
from a number of records per batch proportional to the share of that class. With 394 fraud records
and a 50,000 record legitimate subsample, fraud makes up 0.78 percent of the data, so a batch of 256
contains about two fraud records. The generator receives almost no gradient from the class that
matters most.

The limitation was identified empirically. The first conditional model, trained with uniform
batching, reached a mean Kolmogorov-Smirnov statistic of 0.401 against real fraud, about four times
that of the unconditional GAN at 0.104. A diagnostic showed that the label embedding itself worked:
output conditioned on fraud differed from output conditioned on legitimate by a mean statistic of
0.607, more than the 0.448 separation between the two real classes. The failure therefore lay in how
much fraud the generator saw, not in whether it could be told which class to produce. The
modification below was formulated after that observation and then tested in Phase 3 as a controlled
comparison in which only the batch composition differs.

## 6.3 Proposed modification: class-balanced batch sampling

Let y denote the class label, p(x | y) the data distribution of class y, and q(y) the class
distribution from which each batch is drawn. The conditional GAN objective is

$$\min_G \max_D V(D,G) = \mathbb{E}_{y\sim q}\left[\mathbb{E}_{x\sim p(x|y)}\log D(x|y) + \mathbb{E}_{z\sim N(0,I)}\log\left(1 - D(G(z|y)|y)\right)\right]$$

Under uniform batching q(y = 1) equals the fraud share, 394 / 50,394 = 0.0078, so the fraud term of
the objective, and the gradient it passes to the generator, carries a weight of 0.0078. The proposed
modification sets q(y = 1) = 0.5. Every batch of 256 draws 128 fraud records, sampled with
replacement from the 394 available, and 128 legitimate records. This multiplies the weight of the
fraud term by 0.5 / 0.0078, about 64, and lowers the weight of the legitimate term from 0.992 to
0.5. Table 4 lists the two batch compositions.

The change is structural and does not change the target. With an optimal discriminator, the
generator matches p(x | y) for every class with q(y) greater than zero, whatever the value of q(y).
Changing q therefore alters how much gradient each class receives under finite training, not the
distribution the generator is meant to learn. The architecture, loss function, optimiser, epoch
count and parameter count are untouched, so inference cost is unchanged. The idea is related to the
training-by-sampling procedure of CTGAN, which draws the conditioning category by log frequency so
that rare categories are visited often enough to be learned (Xu et al., 2019). The proposal here
applies the same principle to a binary label at an imbalance of about 1 to 127, and the contribution
of the project is a controlled measurement of its effect, not a new algorithm.

## 6.4 Hypotheses

- **H1.** Balanced batching lowers the distance between generated and real fraud (Kolmogorov-Smirnov
  statistic, Wasserstein distance, correlation error) relative to uniform batching.
- **H2.** Records from the balanced model retain more of the discriminative signal of real fraud
  under train-on-synthetic test-on-real evaluation.
- **H3.** The modification adds no inference cost, since the architecture is unchanged.
- **H4 (secondary).** The improved fidelity carries through to fraud classification when synthetic
  records augment the minority class.

Phase 3 tests all four on a locked test partition. The baseline for the comparison is the uniformly
batched conditional GAN and the improved model is the balanced one.

