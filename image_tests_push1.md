# Image-model concept-algebra tests, push 1: methods and results (running notebook)

Plan: `t2i_theory_tests_plan.md` rev 2 (2026-11-22).
Code: `image_cx/`, an untracked folder in the repo root (no branch; rsync'd to `/home/biggs.s/sdaf-gpt2/SDAF/image_cx` on Explorer). It is isolated from `specdec_af/` and `scripts/`.

## System under test
- **Model:** SiT-XL/2, ImageNet 256 (github.com/willisma/SiT, MIT).
  - 1000 classes, plus a null label (1000) from 10% label dropout.
  - Latents are SD-VAE, 4×32×32, scaled by 0.18215.
- **Coordinates (brief convention):** x_t = (1 − t)z + tε, t = 1 is noise, v = ε − z.
- **SiT's own code convention:** in `transport/path.py`, ICPlan has x_t = t·x₁ + (1 − t)·x₀ with x₀ = noise and target x₁ − x₀; the network gets raw t.
  - So the adapter uses t_brief = 1 − t_code and v_brief = −u_code. Checked on the model itself (see S0).
- **Defaults:** CFG w = 1 always; g* ancestral sampler; single seed unless stated.

## Status
| Step | What | Status |
|---|---|---|
| L0 | Layer-1 estimators on a closed-form Gaussian-mixture world | **done**, 10/10 tests |
| S0 | SiT setup job: sign, throughput, model-world paths, I1 tower smoke | **done**, job 12073613 (31 min, COMPLETED) |
| I1–I4 | Full Layer 1 on SiT | not started |
| C1–C3 | Layer 2 | not started |

## L0 · Identity estimators on a Gaussian-mixture world (local, CPU)
**Method.**
- **The stand-in model (`GaussWorld`):** K = 4 classes in d = 6, each class a 2-component Gaussian mixture.
  - Class velocities and the null velocity are exact.
  - The null is the prior-weighted mixture of all classes.
- **Injected inconsistencies:**
  - a constant bias on v_∅, which moves it off the convex hull of the class velocities;
  - v_∅ built from a wrong prior (6:1:1:1), which keeps it in the hull but with the wrong weights.
- **Tests (`image_cx/tests/test_identities.py`):**
  - g* ancestral marginal at t = 0.5 matches the forward law (mean and covariance).
  - **I1, tower.** Simplex least squares of v_∅ on {v_c}. With the consistent null the relative residual is < 1e-6 at t ∈ {0.3, 0.6, 0.9}, and the weights match the exact posterior (TV < 0.02).
    - The bias is detected: median relative residual > 0.05.
    - The wrong prior is detected through the weights (TV > 0.05 at t = 0.9) while the residual stays ≈ 0. At t = 0.6 the posteriors are nearly one-hot, so a prior tilt is invisible there.
  - **I2, I-MMSE.** The velocity tail integral ∫_t (1−u)/u E‖v_Y − v_∅‖² du equals H(Y) − E H(p(·|Z_t)) within 5% at t = 0.2 and 0.5. This confirms the constant (no factor ½).
  - **I4, K_t.** The Girsanov velocity integral and the posterior log-ratio both match the closed-form noised Gaussian KL.
  - **I3, martingale.** With 64 ancestral branches from t = 0.6 to 0.35, the gap stays within the branch-noise floor. Euler (ODE) branches give a gap > 3× the ancestral gap.

**Result.** 10/10 pass in about 5 s. The estimators recover the identities when the model is consistent, and flag both kinds of inconsistency.

**Note for SiT.** The I1 weights can only reveal a wrong prior where posteriors are soft. Read the weight readouts at large t, and the residual at all t.

## S0 · SiT setup job (`image_cx/scripts/sit_setup.py`), job 12073613
**What it does:**
1. **Sign check, without data:** cos(v, x) at t = 0.99 under the null should be ≈ +1. After sampling, re-noise the endpoints and compare the denoising error of x̂₀ = x − t·v with the flipped convention.
2. **Throughput:** fp32, TF32 and bf16 autocast at batch 128.
3. **Model-world paths:** 8 classes × 4 paths, 250 ancestral steps. Decoded endpoint grid as a PNG.
4. **I1 tower smoke** at t ∈ {0.9, 0.6, 0.3}, run in fp32 with TF32 off. At each point, all 1001 labels are evaluated. Readouts:
   - relative residual;
   - argmax-weight accuracy, cross-entropy and true-label mass;
   - the I2 integrand E‖v_Y − v_∅‖².
   - **Control:** leave the true class out and fit v_Y from the other 999 class velocities. This gives the scale a "small" residual should be judged against.

**How it runs:** `image_cx/slurm/submit_imagecx.sh` on sharing/L40S, 1 h wall.
- The first run builds a separate env tarball, `$SCRATCH/cx_envs/imagecx_torch251_cu121.tar.gz`.
- SiT is cloned and its checkpoint downloaded on the compute node.
- Outputs go to `$SCRATCH/image_cx/outputs/sit_setup/`.
- The CPU smoke with a tiny random stand-in network passes.

### S0 results (job 12073613, node d4042, L40S; SiT commit cbde832; 2026-11-22)
**Setup.**
- The env build took about 10 minutes, including packing the tarball.
- The checkpoint is 2.5 GB and downloaded at about 49 MB/s (52 s).
- The decoded endpoint grid is at `$SCRATCH/image_cx/outputs/sit_setup/endpoints.png`, with a copy in the scratchpad. All 8 classes are clearly recognisable at w = 1, with typical no-CFG artefacts.

**Sign.** The conversion t_brief = 1 − t_code, v = −u is confirmed.
- Data-free check: cos(v, x) at t = 0.99 is 0.993 on average (minimum 0.982).
- Re-noise check, mean squared error to z:

| t | brief x̂₀ | flipped | x_t itself |
|---|---|---|---|
| 0.3 | 0.077 | 0.369 | 0.149 |
| 0.7 | 0.319 | 2.278 | 0.808 |

**Throughput** (batch 128, forwards/s):

| fp32 | TF32 | bf16 autocast |
|---|---|---|
| 113 | 216 | 341 |

This is 3–10× below rev 1's assumed 1–3k/s, so every compute estimate scales up. The tower step ran in fp32: 32 points × 1001 labels per t took about 370 s.

**I1 tower smoke** (n = 32 model-world points, 4 per class × 8 classes; fp32):

| t | rel residual (median / q90) | control: leave true class out (median) | argmax-w accuracy | true-label mass | entropy of w (nats) | CE of y under w | E‖v_Y − v_∅‖² |
|---|---|---|---|---|---|---|---|
| 0.9 | 4.2e-4 / 7.2e-4 | 0.13 | 0.00 | 0.004 | 4.79 | 19.3 | 127 |
| 0.6 | 0.11 / 0.23 | 0.53 | 0.13 | 0.066 | 2.95 | 9.0 | 121 |
| 0.3 | 0.20 / 0.28 | 0.58 | 0.22 | 0.081 | 3.06 | 3.5 | 58 |

**Reading.**
- **Residual.** At t = 0.9 the null head is consistent with the class heads: the residual is about 300× below the control. The defect grows as t falls: about 5× below the control at 0.6, and only about 3× at 0.3. So the tower holds well near noise and only loosely at mid and low t. That is the same pattern as GPT-2's t ≳ 0.8, but here it is measured model-internally.
- **Weights.** The tower weights are poor as a posterior. At t = 0.3 the images are already largely decided, yet the weights put only 8% on the true class and have entropy around 3 nats. There are two explanations, and this run can't separate them:
  - (a) v_∅ is not the posterior mixture of the class heads, i.e. the null head is inconsistent;
  - (b) the weights are poorly identified: 1000 velocity differences in 4096 dimensions, with near-duplicate classes (dog breeds, for example) able to share weight.
- **What separates them:** a reference posterior. That means I3's noise-conditioned probe on model-world (Z_t, Y), or a diffusion-classifier posterior, together with a look at whether the top-weighted classes are semantic neighbours.
- **Precision.** At t = 0.9, rel_norm is about 1e-5. So the class differences are a tiny fraction of ‖v‖, and bf16 (relative error about 4e-3) is too coarse for I1 and I2 near noise. Keep the class-difference quantities in fp32, or check TF32 against fp32 first.

**Caveats.** Single seed; n = 32; 8 classes; uniform 250-step grid.
