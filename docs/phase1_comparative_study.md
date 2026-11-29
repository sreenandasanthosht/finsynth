> Section, table and figure numbers in this file follow the full report, `docs/FinSynth_Project_Report.pdf`. Citations are listed in `docs/references.md`.

# 5. Phase 1: Comparative Study of GAN, VAE and Diffusion Models

## 5.1 Scope and evidence base

This phase compares the three mainstream families of deep generative model, generative adversarial
networks (GANs), variational autoencoders (VAEs) and denoising diffusion probabilistic models, on
four criteria: training stability, output quality, generation speed and latent space
interpretability. The comparison draws on the published literature. Where the project produced a
measurement, which was possible only for the GAN, the measurement is reported alongside. No VAE or
diffusion model was trained in this project, so statements about those two families rest on
published results and not on experiments on the fraud dataset. Evidence from tabular benchmarks is
preferred over image benchmarks wherever both exist, since the target domain is tabular.

## 5.2 The three architectures

A GAN trains a generator and a discriminator against each other. The generator maps random noise to
a record and the discriminator estimates whether a record is real or generated, so the two are
optimised as a minimax game (Goodfellow et al., 2014). A VAE trains an encoder that maps a record to
a distribution over a latent code and a decoder that reconstructs the record from a sample of that
code. It maximises a lower bound on the data likelihood, which combines a reconstruction term with a
divergence that keeps the latent distribution close to a standard Gaussian prior (Kingma and
Welling, 2014). A diffusion model fixes a forward process that adds Gaussian noise to a record over
many steps until only noise remains, and trains a network to undo one step of that process. Sampling
starts from pure noise and applies the learned network repeatedly (Ho et al., 2020).

## 5.3 Training stability

**GAN.** GAN training has no single objective that falls as the model improves. The generator and
discriminator losses move against each other and do not measure sample quality. Convergence of
gradient-based GAN training was long unproven (Heusel et al., 2017), and the objective is known to
be delicate, which motivated the Wasserstein formulation (Arjovsky et al., 2017) and its gradient-
penalty variant (Gulrajani et al., 2017). Practical stabilisers include one-sided label smoothing
(Salimans et al., 2016) and noise on discriminator inputs, and the project applied both. The
unconditional GAN fitted on 394 fraud records trained for 3,000 epochs without collapse, with
discriminator outputs settling near 0.45 and a generated-to-real spread ratio of 0.95. The failure
of the uniformly batched conditional model was found by comparing generated records against real
fraud records, because the adversarial loss alone offers no measure of quality.

**VAE and diffusion.** A VAE optimises a single objective, and the beta-VAE study reports it as
stable to train in contrast to adversarial alternatives (Higgins et al., 2017). The cost is a trade-
off set by the weight on the divergence term, which controls how much structure the latent code
retains against how accurately records are reconstructed. A diffusion model is trained by regressing
the noise added at a randomly chosen step, an objective that Ho et al. (2020) describe as
straightforward to define and efficient to train. Of the three, diffusion training is the easiest to
keep stable, and its cost appears at sampling time instead.

## 5.4 Output quality

On images, diffusion models reached a Frechet Inception Distance of 3.17 on CIFAR-10, a state-of-
the-art result when published, and matched ProgressiveGAN quality on 256 by 256 LSUN images (Ho et
al., 2020). GANs produce sharp samples quickly but are known for poor mode coverage, and the
generative learning trilemma places VAEs and normalising flows on the side of fast sampling and mode
coverage rather than sample quality (Xiao et al., 2022).

Tabular data adds heterogeneous feature types, skewed continuous columns and imbalanced categories.
CTGAN was introduced with mode-specific normalisation and a training-by-sampling scheme for these
reasons, together with the VAE variant TVAE (Xu et al., 2019). TabDDPM later reported that a
diffusion model outperformed GAN-based and VAE-based tabular generators on a wide set of benchmarks
(Kotelnikov et al., 2023). For tabular synthesis the published evidence therefore favours diffusion
on fidelity.

The results of this project are consistent with the tabular motivation. The plain multilayer GAN
matched per-feature marginals well, with a mean Kolmogorov-Smirnov statistic of 0.102, yet a
classifier separated its output from real fraud with a ROC-AUC of 0.949, and it did not reproduce
the discrete amount spikes at 1.00 and near 99 (Section 7.3). Matching marginals is not the same as
matching the joint distribution.

## 5.5 Generation speed

A GAN or VAE draws a record with one forward pass. A diffusion model needs one network evaluation
per denoising step, and the original formulation uses on the order of a thousand steps. Song et al.
(2021) report that sampling 50,000 images of 32 by 32 pixels takes around 20 hours with a DDPM and
under a minute with a GAN on the same GPU. Deterministic DDIM sampling is 10 to 50 times faster than
a DDPM at comparable quality (Song et al., 2021), and denoising diffusion GANs report a speed-up of
2,000 times over the original diffusion model on CIFAR-10 (Xiao et al., 2022).

The exported generator of this project produces one record in 0.016 ms and about 570,000 records per
second at batch sizes of 1,000 to 10,000 on two CPU cores (Table 9). If a diffusion denoiser of the
same size were evaluated for 1,000 steps, the cost per record would scale by roughly that factor,
giving about 17.5 seconds for 10,000 records against the measured 17.5 milliseconds. That figure is
an extrapolation under an assumption, not a measurement.

## 5.6 Latent space interpretability

- **GAN.** The generator has no encoder, so a real record cannot be mapped to its noise vector, and
  the noise coordinates carry no designed meaning. InfoGAN adds a mutual information term so that a
  small subset of latent variables captures interpretable factors (Chen et al., 2016). In a
  conditional GAN the interpretable control is the class label. In this project the learned
  16-dimensional label embedding lets one generator produce either class on request.
- **VAE.** The encoder gives every record an explicit latent coordinate under a known prior, which
  supports encoding, interpolation and inspection of the latent space. Raising the weight on the
  divergence term encourages factorised latent factors (Higgins et al., 2017), although that
  evidence comes from image data.
- **Diffusion model.** The latent is the noisy end of the chain. Stochastic sampling gives no stable
  code for a given record, whereas deterministic DDIM sampling defines a consistent mapping between
  noise and data and supports interpolation in that space (Song et al., 2021).

## 5.7 Summary of the comparison

| Criterion | GAN | VAE | Diffusion model |
|---|---|---|---|
| Training stability | Minimax game with no convergence guarantee; mode collapse risk; needs stabilisers | Single stable objective; divergence weight trades reconstruction against latent structure | Simple noise regression objective; stable and efficient to train |
| Output quality | Sharp samples and good marginals; weak mode coverage; joint structure and discrete modes need tabular-specific design | Good mode coverage; sample quality generally below GANs and diffusion | Leading on images and on tabular benchmarks |
| Generation speed | One network pass | One decoder pass | Many sequential passes, up to thousands; reduced by DDIM or distillation |
| Latent interpretability | No encoder; latent unstructured unless an InfoGAN-style term is added; class label gives control | Explicit encoder and prior; disentanglement encouraged by a larger divergence weight | Noise latent; usable codes only with deterministic DDIM sampling |

*Table 2. Comparison of the three generative families on the four Phase 1 criteria, drawn from the cited literature.*

No family leads on all four criteria. GANs and VAEs sample cheaply, VAEs and diffusion models train
stably, diffusion models lead on tabular fidelity, and VAEs offer the most direct latent structure.
Phase 2 uses this comparison to select an architecture and a limitation.

