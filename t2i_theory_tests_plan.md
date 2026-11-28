# Testing the concept-algebra framework on open image/video diffusion models

**Rev 2, 2026-11-22.** Plan only; nothing has been run. Rev 1 (2026-11-20, subagent) was written against the brief *Concept Algebra for GPT-2*, rev. 2026-11-19. Rev 2 keeps rev 1's models, pitfalls and sources and reorganises the experiments into three layers. Rev 1's X0–X7 are kept below as protocol detail.

## What changed from rev 1, and why
Rev 1 gated everything on **data faithfulness**: X0 compared samples with ImageNet latents. That repeats the GPT-2 setup, and SiT-XL/2 will probably fail it too (FID 8.3 at w = 1, and 4096-d C2ST is very powerful).

Most of the theory, though, is **identities that hold for any consistent family of conditional velocities**. They can be tested against the model's own joint law of (Y, Z_t), without reference to ImageNet. Data faithfulness is needed only for claims about *ImageNet's* concepts, not for claims about the theory. So rev 2 splits the work into three layers:

1. **Identities.** These are theorems, so their residual measures how far the model is from a consistent conditional expectation. That residual is the tolerance, and it replaces the Girsanov τ-gate that was unusable on GPT-2.
2. **Conjectures, judged as excess over a Gaussian null.** Hierarchy, linear-representation (LRH) constancy and composition. These are the science claims.
3. **Head-to-head.** The algebra against existing steering methods. This is the contribution to the field.

**Model world.** Y ~ Uniform over a class set 𝒞, then a g* ancestral path under v_Y. All of Layer 1 is computed from this, with no data side.

## Layer 1 · Identity tests (model-internal verification layer)
**I1 · Tower identity for the null.**
- Statement: v_∅(z,t) = Σ_c p(c|z,t) v_c(z,t).
- Test: at model-world points z_t (all 1000 classes), fit simplex weights w(z,t) minimising ‖v_∅ − Σ w_c v_c‖². This takes 1001 forwards per point, at a few hundred points per t.
- Readouts:
  - the residual relative to ‖v_∅‖;
  - whether the fitted w matches the label posterior from I3 (KL or calibration).
- A mismatch means the null head and the class heads are not one consistent family. That is the GPT-2 failure mode, detected directly.

**I2 · Two estimators of I(Z_t;Y).**
- (a) The velocity integral ∫_t^1 (1−u)/u E‖v_Y − v_∅‖² du.
- (b) H(Y) − E H(p(·|Z_t)), with the posterior from I1 or I3.
- Equality is the I-MMSE identity, and monotonicity in t is data processing. Rev 1's X1 data-probe bound stays as a third line, for context only.

**I3 · Markov and martingale.**
- Train a noise-conditioned probe on model-world (Z_t, Y). Samples are free.
- **Markov defect:** a probe given the history (Z_t, Z_{t+Δ}) should not beat a probe given Z_t alone.
- **Martingale:** run K = 32 ancestral branches from Z_t to s. E[probe(Z_s)] should equal probe(Z_t).
- **Euler control:** ODE paths should break the martingale (framework §3). This is the framework's most distinctive prediction.

**I4 · Two estimators of K_t.**
- (a) The Girsanov velocity integral.
- (b) The posterior log-ratio, E_{κ_a^t}[log p(a|Z_t) − log p(b|Z_t)] − log(π_a/π_b).
- Agreement validates the split-time machinery on the model's own law.

**Pass rule.**
- Report every residual as a function of t.
- The working range [t_lo, 1] is where all four residuals are small relative to their own signal.
- Layers 2 and 3 report results only on that range.

## Layer 2 · Conjectures with nulls (SiT, the 48-leaf WordNet set of rev-1 X2)
- **C1 · Hierarchy and speciation** (rev-1 X2 + X3).
  - Predictions: split times from K_t and commitment times from I3's paths both order coarse > mid > leaf.
  - The cophenetic correlation with WordNet beats the Gaussian null's.
  - New piece: union velocities are exact, v_B = Σ_{c∈B} p(c|z) v_c / p(B|z). So coarse commitment is computed through the algebra itself, not from a separately trained probe.
- **C2 · LRH as a measurable property** (rev-1 X4, promoted).
  - The concept field is ∇log M_c = −(1−t)/t (v_c − v_∅). Measure two things vs t:
    - its spatial variability over z;
    - its alignment with existing steering directions (h-space or mean differences).
  - The result is the t-band where the field is constant, minus the band where the full-covariance null is already constant.
- **C3 · Boolean cells.**
  - Exact posterior-weighted velocities for unions and complements, e.g. "dog AND NOT husky".
  - Compare against two ad-hoc alternatives: naively averaging velocities and negative CFG.
  - Score with a classifier on cell membership and on naturalness.

## Layer 3 · Text-to-image (SD3.5-Medium; RF, not distilled)
**Define the world as a designed finite prompt grid** with a uniform prior, e.g. object × colour × style, 4×4×4. Do not use the empty prompt as the null: it is the training-caption marginal, not our world.

Concepts are then exact events on the grid ("red" = all red prompts). Posteriors come from a model-world probe, so no data side and no per-prompt likelihoods are needed. On this grid:
- Layer-1 identities.
- Commitment order across factors: does style, object or colour commit first?
- The interaction field R for colour × object binding, against Composable Diffusion (rev-1 X6).
- Per-t constancy of factor contrasts, against Wang et al. and Concept Sliders (rev-1 X5).

## Order
1. **Setup.**
   - SiT velocity adapter.
   - Time-sign unit test (see Pitfalls).
   - Throughput measured inside a job.
2. **Layer 1 on SiT** (about 5–8 GPU-h). **Go/no-go:** a non-empty t-range.
3. **C1 + C2**, then C3.
4. **Rev-1 X0** (data faithfulness), run in parallel as context. It gates only claims phrased about ImageNet.
5. **Layer 3 on SD3.5-M.**
6. **Replication** on LightningDiT/VA-VAE (RF, velocity, SiT codebase; reportedly much stronger without CFG). Its no-CFG FID and label-dropout support are unverified.

**Verification first.** Every identity test runs on a closed-form Gaussian-mixture "model" before touching SiT. It must show residual ≈ 0 there and detect an injected inconsistency, such as a perturbed v_∅.

## Code isolation and cluster rules
- **Code location.** All code goes in a separate top-level `image_cx/` (models/, estimators/, scripts/, slurm/, tests/) on branch `image-cx`, in its own worktree cut from `rev8-ldm`.
- **No edits to the LLM side.**
  - `specdec_af/` and `scripts/` are never edited.
  - Estimators are vendor-copied into `image_cx/estimators/` with a provenance header.
  - Separate env tarball, sbatch wrapper and `$SCRATCH/image_cx/outputs/`.
- **Explorer only.**
  - Login node is for sbatch, git pull and scp. No conda or python, and no polling loops.
  - Chain stages with `--dependency=afterok`. Check once (sacct + scp of the summary), when asked.

## Candidate models

| Model | License | Size / VRAM | Parameterization | Concept structure | Verdict |
|---|---|---|---|---|---|
| **SiT-XL/2 256** | MIT | 675M; one GPU | Linear interpolant + velocity. **RF coordinates directly** (code time is reversed, see pitfalls) | 1000 ImageNet classes + null; WordNet tree | **Primary.** FID 8.3 without CFG (7M iters); 2.06 at CFG 1.5 (SDE) |
| DiT-XL/2 256/512 | CC-BY-NC | 675M | VP-DDPM, ε-pred + learned Σ, 1000 steps | Same as SiT | Backup / replication. Needs the ε→RF conversion. Diffusion-classifier baseline exists (77.5% / 79.1% top-1) |
| EDM2-XS (ImageNet-512) | CC BY-NC-SA (unverified) | small | EDM / VE | Same | Handke et al.'s model, so a direct comparison point. Needs conversion |
| **SD3.5-Medium** | Stability Community (free below $1M revenue) | 2B MMDiT-X; CLIP-G + CLIP-L + T5-XXL | Rectified flow, z_t = (1−t)x₀ + tε, target ε−x₀, logit-normal t | Free text; null = empty prompt | **Primary for text-to-image** (X4–X6) |
| SD3 / SD3.5-Large | same | 2B / 8B | RF | text | Scale check only |
| SD1.5 / SD2.1 | CreativeML OpenRAIL | 0.9B U-Net | VP; ε (1.5) / v (2.1) | text; h-space | Kong et al. (SD2.1) and Handke et al. (SD1.5) baselines. Needs conversion |
| FLUX.1-dev | non-commercial | 12B | RF, **guidance-distilled** | text | **Avoid for identities.** There is no v_∅, and v is not E[ε−Z \| z, c] |
| FLUX.1-schnell, SDXL-Turbo, SD3.5-L-Turbo | various | — | timestep/adversarially distilled | text | **Avoid.** The score identities fail. SDXL-Turbo SAEs (Surkov) apply only to the "SAE features" arm |
| Wan2.1-T2V-1.3B | Apache 2.0 | 1.3B; 8.2 GB | Flow matching; 3D causal VAE; T5 cross-attention | text → video | Optional X7 (temporal concepts) |

## Rev-1 experiment protocols (X0–X7; detail for the layers above)

Compute assumptions:
- SiT-XL/2 costs 119 GFLOPs per forward. I assume about 1k forwards/s on an A100 and about 3k/s on an H100 in bf16 at large batch. Measure this before submitting.
- SD-VAE decodes and classifier passes come on top.
- All runs use CFG w = 1. Each result names its sampler: ancestral (§5), SiT SDE, or Euler.
- Data latents are `vae.encode(x).sample()·0.18215` with flips, to match training.

### X0 · Faithfulness gate (§6, §6.4; the E3/E4 analogs)
- **Model / family.** SiT-XL/2, using the 48 classes of X2 plus the null.
- **Protocol.**
  1. Data side: encode the train images of those 48 classes, about 62k latents, plus flips.
  2. Model side: 1,000 samples per class under each of three samplers: g* ancestral at 250 steps, SiT SDE at 250, and Euler at 250.
  3. Endpoint tests per class: C2ST in latent space (4096-d) and in DINOv2 feature space, against a **random-half** real-vs-real floor. GPT-2 E4 lost a run to ordered halves.
  4. Endpoint tests on atoms: restricted TV over the classifier-atom vocabulary (§6), at the 48-leaf and 4-coarse levels. Compare the classifier's top-1 on decoded samples with its top-1 on VAE reconstructions of real images (the R1 analog).
  5. Path marginals: run 2k null and class-conditioned ancestral paths. At 12 values of t, compare the path states with forward-noised real latents using C2ST. This gives t_lo.
- **Pass.**
  - Decoded-sample top-1 ≥ 0.8 × the VAE-reconstruction top-1.
  - Feature C2ST ≤ 0.65 for ≥ 75% of classes.
  - t_lo ≤ 0.5, so a usable working range exists. GPT-2 gave 0.8.
- **Fail.** Switch to DiT-XL/2 or EDM2 before going further. Do not run X2–X3 on a failing model.
- **Reuse.** `concepts/two_sample.py` (C2ST, MMD, bootstrap), `ldm/flow.py::ancestral_sample`. Flatten 4×32×32 to [B, 1, 4096]. New code: a SiT velocity adapter, about 50 lines.
- **Compute.** 144k samples × 250 NFE ≈ 36M NFE ≈ 3.5 H100-h, plus decodes.

### X1 · I-MMSE label-information sandwich (§10, §6.4)
- **Model / family.** SiT-XL/2, all 1000 classes. Y is uniform, so H(Y) = 6.91 nats.
- **Protocol.**
  1. Model curve: 10k real val latents with their labels, forward-noised on a 32-point log grid in u. Compute ∫_t^1 (1−u)/u ‖v_y − v_∅‖², which is 2 forwards per point.
  2. Data-side lower bound: train a noise-conditioned 1000-way probe on forward-noised real latents, with t as an input (§7 estimator). Then I(Z_t;Y) ≥ H(Y) − CE_probe(t).
  3. Upper bound: log 1000.
  4. Repeat at the WordNet coarse level, where H is the entropy of the superclass law. This uses v_B = Σ_c p(c | z, B) v_c with the probe's posterior.
- **Pass.** For all t ≥ t_lo, the model curve lies in [probe bound, 6.91] (bootstrap CI).
  - Model curve above 6.91: velocity error inflated by (1−u)/u. This is a quantitative tolerance readout.
  - Model curve below the probe bound: the generator is under-informative. That was the GPT-2 failure mode, now detectable without C2ST.
- **Reuse.** `concepts/empirical.py::tail_integral`, `u_grid`.
- **Compute.** 640k NFE ≈ 0.3 H100-h, plus probe training ≈ 1 h. This needs ImageNet latents for the probe; a 100k-image subset is enough.

### X2 · Speciation dendrogram vs WordNet, with the Gaussian null (§8; E8)
- **Model / family.** SiT-XL/2. 48 leaf classes from WordNet: 4 coarse groups (e.g. dog, bird, wheeled vehicle, musical instrument) × 3 mid-level synsets × 4 leaves.
- **Protocol.**
  1. Compute K_t(i,j) over a 32-point grid on [t_lo, 1]. The expectation is over **real** class-i latents forward-noised to u (the exact measure), with velocities under all 48 labels from one noised point. Repeat with model samples.
  2. From K_t: split times t^δ for δ ∈ {0.5, 1, 2} nats, then the single-linkage dendrogram.
  3. Compare against WordNet: cophenetic correlation with LCA depth, and Baker's γ.
  4. Nulls: per-class Gaussians on real latents (Ledoit–Wolf in 4096-d, N ≈ 2.6k with flips) with closed-form noised KL, and the shared-covariance (mean-only) null. Also report Biroli's spectral prediction, t_S ↔ the top covariance eigenvalue, converted to RF time.
- **Pass.** Split times order coarse > mid > leaf, and cophenetic-ρ(model, WordNet) − ρ(Gaussian null, WordNet) > 0 with a CI excluding 0. If the null already matches WordNet, speciation here is spectral or low-level. That is a reportable negative and the point of the null.
- **Reuse.** `concepts/divergence.py` (`kt_integrand` is dimension-agnostic; `split_times`, `single_linkage`, `classical_mds`), `concepts/gauss.py` (`noised_gauss_kl`, `ledoit_wolf`; eigendecompose each Σ once).
- **Compute.** 48 × 256 × 32 × 49 ≈ 19M NFE ≈ 2 H100-h (5 A100-h). The null takes minutes.

### X3 · Commitment martingale and coarse-before-fine (§7; E5, E6, E12)
- **Model / family.** SiT-XL/2, with the X2 classes as a 48-way world.
- **Protocol.**
  1. Paths: draw c uniformly and sample 50 paths per class with the g* sampler (2.4k paths, 250 steps). Store Z_t at 24 levels.
  2. M_B from a calibrated noise-conditioned 48-way probe trained on forward-noised real latents. By finite additivity this one probe gives M_B for every leaf, mid and coarse union.
  3. Commitment times τ^δ (δ = 0.1) per level.
  4. Martingale test: start from real forward-noised z_t and run K = 32 ancestral branches to s < t. Compare mean probe(Z_s) with probe(Z_t) over windows inside [t_lo, 1]. Euler is the control, with one branch per start.
  5. Model-only cross-check: the committor (branch to t = 0 and classify the decoded image), as in Biroli's cloning experiment.
  6. Null: the same pipeline on paths and posteriors from the fitted Gaussian mixture (closed form in `gauss.py`).
- **Pass.**
  - Martingale deviation ≤ the probe's ECE plus an empirical tolerance, and visibly larger under Euler.
  - τ_coarse > τ_mid > τ_leaf, with positive excess over the null.
  - Report the ratio τ_coarse/τ_leaf against Khilar's "roughly twice" on CIFAR-10.
- **Reuse.** `ancestral_sample(return_path=True)`, `two_sample.auc`, the probe recipe from E5.
- **Compute.** About 0.6M NFE (paths) + 4M (branches) + 1 h (probe) ≈ 3 H100-h.

### X4 · Contrast-field constancy (§9; E10)
- **Model / family.** First SiT, with sibling pairs (tabby / tiger cat, husky / malamute) against distant pairs (cat / truck). Then SD3.5-Medium at 512² with minimal prompt pairs of equal token length ("a photo of a man/woman", "…by day/at night", two styles), each contrasted with its partner and never with the empty prompt.
- **Protocol.** Spread ratio ρ(t) = E‖Δ − δ‖²/‖δ‖² on a t grid, at real or sampled z. Compare with the shared-covariance null (ρ ≡ 0) and the full-covariance Gaussian null (closed form; SiT only). The large-t constancy is automatic, so the readout is near t_lo.
- **Pass / readout.** Whether ρ falls (linear representation) or rises as t decreases, sibling vs distant, and the excess over the full-covariance null.
- **Compute.** SiT ≈ 0.5 H100-h. SD3.5-M: 20 pairs × 256 z × 24 t × 2 ≈ 250k forwards ≈ 6–8 H100-h (to be measured).

### X5 · Reproduce Wang et al. and Kong et al., then add the noise index (§9, §10)
- **Wang.** In SD3.5-M, and in SD1.5 for fidelity to the original, rebuild their concept subspace: the SVD of score differences across about 29 style prompts with the content held fixed. Do it **per t**. Report three things:
  - principal angles between subspaces across t;
  - the subspace dimension at a fixed variance threshold vs t;
  - split times between style cells and between content cells.

  Their paper uses a fixed time window (e.g. the original prompt for the first 20% of steps) and never indexes by noise. The framework's addition is *where in t* the subspace is stable, and a null for it.
- **Kong.** Reproduce the MMSE/CMI curves on SD2.1 for a few ARO items, then compute the same quantities as K_t and as I(Z_t; word) on SD3.5-M.
- **Pass.** Reproduction within their reported tolerances; this is a setup check. Then report the t-band where the subspace is constant.
- **Compute.** About 8 H100-h.

### X6 · Interaction field R and score additivity (§9)
- **Model / family.** SD3.5-M with attribute-binding conjunctions (T2I-CompBench-style "a red cube" / "a blue sphere") and style × object pairs as presumed-independent controls.
- **Protocol.**
  1. Four conditions: neither ("a photo of an object"), B, B′, and both.
  2. Compute R = Δ_both − Δ_B − Δ_B′ and the ratio ‖R‖²/‖Δ_both‖² vs t.
  3. Sample with summed scores (Composable Diffusion AND) and score binding accuracy with a VQA or CLIP judge.
- **Pass.** R is small for the style × object controls and large for binding pairs. The t-band where R concentrates predicts which composed samples fail. Rank correlation > 0.5 across 50 prompts.
- **Caveat.** "Revealing B" in free text is not a clean σ-algebra event. Treat X6 as exploratory.
- **Compute.** About 10 H100-h.

### X7 (optional) · Video
Wan2.1-1.3B (Apache 2.0, flow matching): commitment and K_t for prompt pairs that differ in motion verb vs in object noun. Hypothesis: appearance splits at larger t than motion. Run it only after X0–X3 work, because there is no data side to check.

## Pitfalls

- **CFG.** With w ≠ 1, v = v_∅ + w(v_c − v_∅) is not a conditional expectation. K_t, I-MMSE, Girsanov and the martingale all assume w = 1. SiT's headline FID (2.06) uses w = 1.5; at w = 1 the FID is 8.3, which is what we test.
- **Distillation.** Guidance-distilled (FLUX-dev) and step-distilled (schnell, Turbo) models break every identity. Use them only for SAE and steering reproduction.
- **SiT code time convention.** The paper has t = 0 at the data, matching the brief. My recollection is that the repo's `transport` code runs t from noise (0) to data (1) with target x − ε, which would mean t_brief = 1 − t_code and v_brief = −v_code. **Verify in `transport/path.py`** with a unit test against `gauss.py` before anything else.
- **ε / v conversion** for DiT, SD1.5 and SD2.1. Use z = x_t/(√ᾱ + √(1−ᾱ)) and t = √(1−ᾱ)/(√ᾱ + √(1−ᾱ)), with x̂₀ = (x_t − √(1−ᾱ)ε̂)/√ᾱ and v = ε̂ − x̂₀. DiT's learned Σ is ignored for the mean. The grid is the discrete 1000 steps, so the quadrature is on a non-uniform t grid.
- **SD3 timestep shift** (α = 3 at 1024²) changes the training density over t, not the forward process. Keep the quadrature in raw t.
- **The image VAE is the GPT-2 lesson again.** Time-indexed quantities depend on the latent coordinates (§1: isotropic noise in the 0.18215-scaled SD-VAE latent). Endpoint classifiers see VAE decodes, so measure classifier accuracy on VAE reconstructions (R1) and report all accuracies relative to that.
- **High-dimensional statistics.** C2ST in 4096-d is very powerful, so lean on feature-space C2ST and restricted TV. Gaussian nulls need shrinkage (N ≈ 2.6k against d = 4096). The empirical-mixture velocity (E1) is one-hot except near t ≈ 1, as on GPT-2, so the X1 sandwich replaces it as the tolerance check.
- **Null label ≠ true marginal.** v_∅ is learned from 10% of batches. X1 tests it indirectly.
- **Small t.** Velocity error is amplified by (1−t)/t. Report results only on [t_lo, 1] from X0.
- **Hierarchy choice.** Some WordNet mid-levels are visually incoherent ("device"). Choose synsets by hand and fix the list before the run.

## Prior art, and what is new

- **Already done.** Coarse-before-fine commitment by committor on CIFAR-10 (Khilar 2026) and class-entropy speciation on EDM2-XS and SD1.5 with one-vs-rest partitions (Handke 2026). Neither uses a WordNet hierarchy or a Gaussian null.
- **New here.** Excess-over-null split and commitment times, the K_t dendrogram against WordNet on ImageNet, the I-MMSE sandwich as a faithfulness gate, and noise-indexed versions of Wang et al. and Composable Diffusion.

## Sources

**Opened:**
- Wang, Gui, Negrea, Veitch, Concept Algebra: https://arxiv.org/abs/2302.03693, https://arxiv.org/html/2302.03693
- Kong et al., Interpretable Diffusion via Information Decomposition (SD2.1, ARO): https://arxiv.org/abs/2310.07972, https://arxiv.org/html/2310.07972v3
- Biroli et al., Dynamical Regimes (t_S = ½ log Λ; cloning protocol): https://arxiv.org/abs/2402.18491, https://arxiv.org/html/2402.18491
- Sclocchi, Favero, Wyart (ImageNet DDPM, ConvNeXt, threshold near T/2): https://arxiv.org/abs/2402.16991, https://arxiv.org/html/2402.16991
- Handke et al., Entropic Signature (EDM2-XS, SD1.5): https://arxiv.org/abs/2602.09651, https://arxiv.org/html/2602.09651
- Achilli et al., Speciation with general class structure (theory only): https://arxiv.org/abs/2602.04404
- Li et al., Diffusion Classifier (DiT-XL/2 77.5% / 79.1%): https://arxiv.org/abs/2303.16203, https://arxiv.org/html/2303.16203v3
- Surkov et al., Unpacking SDXL Turbo: https://arxiv.org/abs/2410.22366
- Esser et al., SD3 (z_t = (1−t)x₀ + tε, logit-normal, shift 3): https://arxiv.org/abs/2403.03206, https://arxiv.org/html/2403.03206
- Liu et al., Composable Diffusion: https://arxiv.org/abs/2206.01714
- Kwon et al., h-space: https://arxiv.org/abs/2210.10960
- Raya & Ambrogioni: https://arxiv.org/abs/2305.19693
- SiT paper and repo: https://arxiv.org/html/2401.08740, https://github.com/willisma/SiT
- DiT repo: https://github.com/facebookresearch/DiT
- Model cards: https://huggingface.co/black-forest-labs/FLUX.1-dev, https://huggingface.co/stabilityai/stable-diffusion-3.5-medium, https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B
- Khilar, When Does a Diffusion Model Decide What to Draw? (CIFAR-10 committor, coarse ≈ 2× fine noise): https://arxiv.org/abs/2610.05645
- Wang, Singaravadivelan, MacLellan, Diffusion Models and Concept Formation (MNIST and F-MNIST basic level): https://arxiv.org/abs/2609.13047
- Koulischer, Handke et al., Feedback Guidance (the posterior-guidance framing behind Handke's estimator; search result only): https://arxiv.org/html/2506.06085v1

**Repo notes:**
- `concept_algebra_framework_1101.md`: Biroli, Raya, Sclocchi as speciation prior art; "composable diffusion exact iff R ≡ 0"; Wang et al. naming clash.
- `concept_algebra_1027.md`: Kong et al. as the closest prior art; SD3 RF reference.
- `brainstorming_recap_0928.md` (§"Pragmatic framing"): the image-interp toolkit list (SDEdit projection, coarse-to-fine critical windows, guidance and score arithmetic, DAAM / Prompt-to-Prompt, ESD / Concept Sliders / UCE).
- `brainstorming_recap_1011.md` §4: define filtrations via forward-noising posteriors, not ODE paths; prior-art list including Li & Chen critical windows.
- `math_study_guide_0929.md`: the steering and diffusion-interp reading list (h-space, Haas et al., Concept Sliders, DAAM, Surkov).
- `ldm_brainstorm_1014.md`: the SD / SD3 / FLUX conditioning-toolkit taxonomy; RF ↔ x̂₀ conversion; "p(image | prompt) is broad, unlike a Dirac trace".
- `halloween_todos.md`: "Stable Diffusion trick" (latent scaling), noted for the VAE-coordinate pitfall.
- `concept_tests_push1.md`: GPT-2 lessons (random-half floors, an undertrained C2ST looks like a pass, t_lo ≈ 0.8, the conditional-fidelity failure) and the validated estimator inventory.
