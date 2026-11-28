# Concept-algebra tests, push 1 (Tier 0 + E8/E9)

Running notebook of methods and results. I update it at each stage: tests green, each smoke run, each job submitted or finished, and each pause point.

Source brief: *Concept Algebra for GPT-2*, rev. 2026-11-19, §13 (artifact HQEvNxWqzGr6yZZyLj1ukS). Plan: `~/.claude/plans/take-a-look-at-woolly-thimble.md`.

## System under test

| Item | Value |
|---|---|
| Generator | `S2-ldm256-B-flow`, EMA weights, `$SCRATCH/specdec_af/outputs/ldm/S2-ldm256-B-flow/checkpoints/final.pt` (Explorer) |
| VAE | `S2-vae256` (path stored as `cfg.vae_checkpoint` in the DiT checkpoint) |
| Corpus | `$SCRATCH/specdec_af/tokens/s1/{train,val}.npy`, 256-token sequences |
| Coordinates | DiT coordinates (`LatentInterface.encode`: standardized, dead dims → 0). Every norm, MMD, FD and KL is over the **1,784 live coordinates** (`ldm.latents.keep`) only. The DiT's velocity on dead coordinates was never trained (the loss mask is `flow_weights × keep`). |
| Sampler default | Euler ODE, 50 steps, CFG w = 1, unless a section says otherwise |
| Seeds | Single DiT seed. Every result is provisional until E15. |

## Predictions recorded before running

1. **E1's trusted range is narrow.** Same-token latents at fixed T are roughly ‖Zi−Zj‖² ~ 10³ apart. The empirical-mixture weights are then non-degenerate only for u ≳ 0.9.
2. **The Girsanov gate √(½B) ≤ 0.05 likely fails at every t.** Passing needs B ≤ 0.005 nats over the full 1784-d law. I report the B_c(t) curve, but Tier 1 is not hard-gated on τ. The working t-range for E8/E9 comes from E4 (intermediate marginals) and E3 (floors).

## Status

| Exp | What | Status | Job id | Verdict |
|---|---|---|---|---|
| E0 | Estimator unit tests (analytic Gaussian mixtures) | **done** 11-19 | local CPU | pass (22/22) |
| Export | Token-pattern export (Ψ, r_ℓ, suffix tokens) | **done** 11-20 | T128/64/224 = 12003159/60/61 ✓ (21 / 14 / 29 min) | ✓, see counts |
| E7 | Record-constraint residuals | **done** 11-20 | 12013649 (144 s) | **go** (DiT ≈ VAE); VAE mid-block MLP far off-manifold |
| E2 | Token tower | **done** 11-20 | 12013650 (55 min) | **fail** (C2ST 0.87–0.98; truncation confound for controls) |
| E3 | Calibration to data, m ≤ 4 | **done** 11-20 | 12013651 (18 min) | **fail**: m_max = None (m=0 already outside the floor) |
| E1 | Exact-target velocity error, t_min, T pooling | **done** 11-20 | 12013652 (24 min) | trusted only at u ≈ 1; mean offset ~0.2σ/coord; pool ±8 only |
| E4 | g* ancestral sampler | **done** 11-20 | 12015557 (41 min) | not a sampler problem; marginals faithful only for t ≥ 0.8 |
| E8 | Token-cell K_t, split times, dendrogram vs Gaussian null | **done** 11-20 | 12018674/75/76 + 12018677 | calendar structure present, but **≈ Gaussian null** (generator adds nothing) |
| E9 | Weekday / month circles | **done** 11-20 | 12028086 | circle real in GPT-2 (R0), weakened by VAE (R1), generator ≈ Gaussian null; gone at t ≥ 0.8 |

---

## E0 · Estimator unit tests
**Method.** `tests/test_concepts_estimators.py`, run on CPU. Every estimator is checked against a closed form, using Gaussian mixtures (`specdec_af/concepts/gauss.py`: exact noised laws, posterior mean, velocity and score).

| Estimator | Check |
|---|---|
| `ldm/flow.py::ancestral_step` / `ancestral_sample` (brief §5) | t=1 limit = N((1−s)x̂₀, s²I); s=0 returns x̂₀. Driven by the analytic velocity of a 2-component d=6 mixture, 100 steps: endpoint mean/cov match the mixture, and the t=0.5 path marginal matches the forward law. Endpoint mean agrees with Euler. |
| Score identity (§1) | s = −(x + (1−t)v)/t, and s = ∇log p_t by finite differences |
| `concepts/empirical.py::v_emp` (§6.4) | Converges to the analytic velocity (N=40k, d=4, u ∈ {0.3, 0.7}); chunked log-sum-exp is exact; ESS(u=0.95) ≫ ESS(u=0.05) |
| `excess_flow_loss` | Exact velocity gives ε̂ ≈ 0 within 4 SE; a known constant shift δ recovers ‖δ‖²; the per-block split sums to the total |
| `tail_integral` | ∫(1−u)/u du against ln u − u |
| `concepts/divergence.py` K_t quadrature (§8) | Equal covariances (d=16 and **d=1784**) and unequal covariances (d=16, both KL directions): K_t matches the closed-form noised Gaussian KL within 3–5%; K_t non-increasing in t; per-block attribution sums correctly |
| `SharedCovNull` | Matches the full Gaussian KL when covariances are equal |
| Split times + single linkage | Far pairs get larger t^δ (dissimilarity sign as corrected in the brief); the dendrogram merges the two tight pairs first; the ultrametric = merge heights |
| Circulant fit / permutation null, classical MDS, Rips H1 | Circle: r²=1, p<0.01, one long H1 bar, MDS recovers a circle. Line: no H1 bar. |
| `two_sample.py` RBF-MMD², C2ST, AUC | Null ≈ 0 / AUC ≈ 0.5; a 0.25σ mean shift in 20-d is detected |
| `constraints.py` record residuals | < 0.02 on real GPT-2 records (fp16 storage); ≫ on shuffled records |
| `velocity.py` glue | LiveCoords round trip; token_cond layout; batched `live_all` = single `live_at` on the tiny test DiT; dead outputs replaced by x/t |

**Results.** 22/22 pass (15 s). The existing `tests/test_ldm_model.py` still passes.

**Notes / surprises.**
- In the first C2ST draft the classifier was undertrained: about 30 optimizer steps, giving AUC 0.48 on a shift it should have caught. It now uses a fixed budget of 600 AdamW steps. A C2ST AUC from a classifier that hasn't trained enough looks like a pass, so every real C2ST will also be reported next to its real-vs-real AUC.
- **Coordinate decision (affects everything downstream).** Dead coordinates were always z = 0 in training, so their DiT input was exactly u·ε and their velocity never entered the loss. All velocity queries therefore:
  - fill the dead inputs with u·ε;
  - read only the live outputs;
  - when sampling, replace the dead outputs with their exact optimum x/u.

  The existing `LatentLDM.sample` lets the dead coordinates evolve under the untrained output instead. E4 will measure whether that changes endpoints.
- The E1 estimator uses the cross-product E[(v_θ − v_A1)·(v_θ − v_A2)] over two disjoint reference halves. It is unbiased up to the self-normalized-ratio bias of v_emp, which is second order where the ESS is large. The floor ½E‖v_A1 − v_A2‖² is reported next to it.

**Open questions for Scott.** None.

## Export · token patterns
**Method.** `scripts/concepts/export_patterns.py --T0 {64,128,224}`, one sharing/L40S job each (≤1 h).
- **Scan.** `concepts/patterns.py::scan` reads `tokens/s1/train.npy` (2.0B tokens, 7.81M sequences) and `val.npy` once, recording every occurrence of the 44 cell tokens in columns T0 ± 16, together with x_{T−4..T}.
- **Cell vocabulary** (`concepts/system.py`):
  - 7 weekdays and 12 months, all with a leading space;
  - 10 frequent controls: ` the` `,` `.` ` of` ` and` ` to` ` in` ` is` ` that` ` for`;
  - 14 others: ` one` … ` five`, ` king` ` queen` ` man` ` woman` ` he` ` she` ` dog` ` house` ` said`.

  All 44 are single GPT-2 tokens (checked).
- **Caps per token.** Up to 20k at exactly T0 for the controls (E1 needs large reference sets) and 5k for the other cells, plus up to 5k from the rest of the band. Val is capped the same way.
- **Per row.** GPT-2 runs on x_{0..T}. The 12-block record at T is rounded to fp16, as in the original export, and encoded to the VAE mean. It is then mapped through `LatentInterface.encode`, and the 1,784 live coordinates are stored as Ψ (fp16).
- **Also stored.**
  - The residual stream r_ℓ for the first 2k rows per (token, split) at exactly T0 (R0 of E9).
  - The raw record for the first 64 (E7).

**Smoke.** Local end-to-end test on a synthetic token array and the tiny test DiT passes (`tests/test_concepts_pipeline.py::test_export_smoke`). It includes the check that the stored raw records re-encode to the stored Ψ. The cluster smoke (2 tokens, first 200k sequences) is job 11997804, estimated start 17:10.

**Results.** —

**Notes / surprises.**
- **11-19, 17:13. Cluster smoke 11997804 FAILED before any Python ran.** `/scratch/biggs.s/conda_envs/specdec_af/bin/python` is missing.
  - The env directory was last modified 11-04 08:41, after the last good jobs on 11-03. `bin/` keeps only 34 entry-point scripts, and `lib/` is partial.
  - Data, checkpoints and latents are intact.
  - Your call: build a **new** env at `conda_envs/specdec_af_cx` with `setup_env.sh` (job 11998673, short partition), leaving the broken one untouched. `submit_concepts.sh` now defaults to the new env.
  - Every other repo sbatch script still points at the broken env.
- The three full exports were cancelled with the failed dependency. They are resubmitted once the env is up.
- **11-19, 18:11. Env build 11998673** (conda, short partition) **TIMED OUT** after 1 h. It solved the environment and then hung on download/link. Nothing was written to the prefix.
- **11-19, 22:06. Env build 12001458** (`python -m venv` + pip, pip cache on scratch) **also TIMED OUT** after 1 h, right after it printed the base Python (anaconda3/2024.06, 3.12.4).
- **11-19, ~22:10. A scratch write test** (50 MB `dd` plus 200 small files) did not finish within 5 min. **Explorer `/scratch` is unresponsive for writes right now.** That probably also explains the lost env files (11-04) and the slow `git pull`s.
- Cluster work is paused here. No further jobs are queued. The code is ready at `3d58adf`.
- **Resolved, 11-19, 22:30–23:35.** Scratch is online, but its performance is lopsided:
  - large sequential reads run at ~100 MB/s;
  - large writes at ~9 MB/s;
  - small-file creates at **~5 s each** (200 files took 17 min).

  A pip install into scratch creates tens of thousands of files, which is why every earlier build hung.

  **The fix** (`scripts/slurm/submit_concepts.sh`, `ENV_MODE=local`):
  - The env is built once on node-local disk: python 3.12.4 venv, torch 2.5.1+cu121, and the pins in `scripts/slurm/concepts_requirements.txt` (transformers 4.57.1, since transformers 5.x needs torch ≥ 2.6, which the cu121 index lacks).
  - It is packed as one tarball, `$SCRATCH/cx_envs/cxenv_torch251_cu121.tar.gz`.
  - Each job unpacks it into `/tmp` in ~3 min.
  - The repo goes on `PYTHONPATH` rather than `pip -e`.

  Env build 12003149 ✓: `ENV_OK 2.5.1+cu121 4.57.1`.
- **Cluster smoke 12003158 ✓** (6 min; T0=128, ` Monday` + ` the`, first 200k train sequences):
  - the scan finds 263k train and 50.8k val matches of the two tokens in cols 112..144, in 5 s;
  - 406 rows exported, d_live = 1784, matching the checkpoint's interface.

**Results (11-20).** All three exports completed: 530,621 / 530,713 / 530,717 rows at T0 = 128 / 64 / 224, d_live = 1784. Output is in `$SCRATCH/specdec_af/outputs/concepts/export/T{64,128,224}/`. Counts per token (train at exactly T0 / train in the band / val at exactly T0 / val in the band) are nearly identical across T0. T0 = 128:

| Group | train exact T0 | train band | val exact T0 | val band |
|---|---|---|---|---|
| weekdays | 374 (Sat) – 491 (Mon) | 5000 (cap) | 1–5 | 46–89 |
| months | 565 (Feb) – 1000 (May) | 5000 (cap) | 2–7 | 79–164 |
| 10 controls | 20000 (cap) | 5000 (cap) | 280 (` for`) – 1535 (`,`) | 5000 (cap) |
| ` one` / ` two` / ` three` | 5000 (cap) / 5000 (cap) / 3250 | 5000 | 69 / 33 / 21 | 2068 / 1148 / 525 |
| ` man` / ` woman` | 1930 / 880 | 5000 | 9 / 5 | 352 / 115 |
| ` king` / ` queen` | 293 / **69** | 5000 / 2074 (all) | 4 / 0 | 65 / 14 |
| ` he` / ` she` / ` said` | 5000 / 4600 / 5000 | 5000 | 79 / 23 / 58 | 2533 / 792 / 1793 |

**What this means for the plan.**
- **E1** is fine. Every control has ≥ 280 val rows at T0, so the held-out B points (256) come from val for all of them. The reference halves are 9k each.
- **E3 m=0** for weekdays sits right at `--min-n 400`. ` Saturday` (374) is skipped at T0 = 128. Months pass.
- **E8 / E9 Gaussian nulls** have to pool the T0 ± 16 band to get 5k rows for weekdays and months, against ~450 at T0 alone. That pooling stands only if E1's position check shows the laws barely move across the band.
- **R0 / R1 of E9** use the stored residual streams at exactly T0: ~450 rows per weekday, enough for cell means.
- **For later (E11, push 2):** ` queen` has only 69 exact rows (2.1k in the band), and val is nearly empty for weekdays and months. Held-out comparisons for those cells use disjoint train halves.

**Open questions for Scott.** Review point 1: OK to proceed to E7 / E2 / E3 with these counts?

## E7 · Record-constraint residuals
**Method.** `scripts/concepts/e7_constraints.py --T0 128`. The residuals of `concepts/constraints.py` are computed per block on six sources:
- **Real records** (fp16, as exported).
- **VAE reconstructions** of those records.
- **Decoded generator samples**, under conditions taken from the same real rows: m=0, m=1, the full window (mfull) and the null. Euler 50, CFG 1, n=1024.
- **The m=0 run again without the dead-output fix**, as a check of the coordinate decision in E0.

There are six constraints: c_attn, c_fc and mlp_proj (each within one block); and ln_2, ln_1 and ln_f (each through the record's own residual stream, so they also carry earlier blocks' errors). ln_1 and ln_f are additions to the brief's four. Each is ‖lhs − rhs‖/‖lhs‖.
**Results (11-20, job 12013649, 144 s; n = 1024 real rows at T0 = 128, all from the exported raw records).** The table gives the median relative residual ‖lhs − rhs‖/‖lhs‖ for selected blocks. Full per-block medians and 90th percentiles are in `$SCRATCH/.../concepts/e7/T128/metrics.json`, and the figure is `e7_residuals.png`.

| constraint | source | b0 | b1 | b3 | b5 | b7 | b9 | b10 | b11 |
|---|---|---|---|---|---|---|---|---|---|
| c_attn | real | 2.4e-4 | 2.5e-4 | 2.7e-4 | 2.7e-4 | 2.8e-4 | 2.7e-4 | 2.8e-4 | 2.9e-4 |
| | VAE recon | 0.111 | 0.177 | 0.101 | 0.172 | 0.190 | 0.223 | 0.229 | 0.185 |
| | DiT m0 | 0.111 | 0.177 | 0.101 | 0.172 | 0.190 | 0.214 | 0.222 | 0.182 |
| | DiT mfull | 0.112 | 0.177 | 0.101 | 0.172 | 0.189 | 0.216 | 0.225 | 0.180 |
| | DiT null | 0.140 | 0.130 | 0.090 | 0.149 | 0.167 | 0.190 | 0.196 | 0.175 |
| c_fc | VAE recon | 0.063 | 0.131 | 0.121 | 0.155 | 0.177 | 0.178 | 0.169 | 0.121 |
| | DiT m0 | 0.062 | 0.130 | 0.121 | 0.157 | 0.175 | 0.168 | 0.163 | 0.118 |
| mlp_proj | real | 3.3e-4 | 5.2e-4 | 4.5e-4 | 4.3e-4 | 4.2e-4 | 3.9e-4 | 3.0e-4 | 3.3e-4 |
| | VAE recon | 0.256 | **1.88** | **2.58** | **2.38** | **1.81** | **1.29** | 0.616 | 1.01 |
| | DiT m0 | 0.252 | 1.87 | 2.61 | 2.45 | 1.82 | 1.29 | 0.619 | 1.06 |
| | DiT null | 0.473 | 2.03 | 2.94 | 2.71 | 2.01 | 1.26 | 0.586 | 1.18 |
| ln_2 | VAE recon | 0.196 | 0.328 | 0.457 | 0.429 | 0.439 | 0.454 | 0.476 | 0.520 |
| | DiT m0 | 0.197 | 0.327 | 0.441 | 0.414 | 0.436 | 0.453 | 0.482 | 0.517 |
| ln_1 | VAE recon | 0.202 | 0.283 | 0.247 | 0.339 | 0.363 | 0.425 | 0.475 | 0.566 |
| ln_f (b11) | VAE / DiT m0 / null | | | | | | | | 0.147 / 0.144 / 0.141 |

The m1 rows and the no-fix-dead m0 rows match the m0 rows to within ±0.01 everywhere.

**Verdict: go, by the plan's criterion.** Decoded generator samples violate GPT-2's constraints exactly as much as the VAE's own reconstructions do, in every block and for every constraint, at m = 0, m = 1 and mfull. Most values agree to 2–3 significant figures. The generator adds no measurable off-manifold error beyond the decoder.

**Notes / surprises.**
- **The VAE floor is itself far off GPT-2's manifold in the mid blocks.**
  - The `mlp_proj` residual is 1.3–2.6× the slot's own norm in blocks 1–9. The decoded `mlp.c_proj` output is essentially unrelated to W_proj·GELU(decoded c_fc).
  - Likely cause: a small relative error in the 3,072-d pre-GELU c_fc, multiplied through W_proj, swamps the small mlp_proj slot.
  - This is the mid-block regression seen from the constraint side.
  - Consequence: **any R1/R2 statement about MLP outputs, or about r_ℓ reconstructions (which sum m_j), in blocks 1–9 inherits this error.** The brief's §11 R1 gate should catch it per result. E18 (VAE v3) is the fix.
- c_attn and c_fc (projections of LN outputs) are off by 6–23%. The LN constraints are off by 20–57%, growing with depth as residual-stream errors accumulate.
- Null-condition samples have *lower* c_attn/c_fc residuals than conditioned samples in blocks 1–10, but higher at block 0 and in the LN constraints. The null law presumably sits nearer the latent mean, where the decoder is more self-consistent. This is not a quality signal.
- **Dead-coordinate check.** Without the fix, the dead coordinates drift to mean |x| = 0.44 by t = 0, versus exactly 0 with the fix. The live coordinates differ by only 0.021 RMS, and every residual is unchanged. The convention does not matter for Euler endpoints. E4 checks the ancestral sampler.

**Open questions for Scott.** Is the mlp_proj gap (>1× the slot norm in blocks 1–9) already known from the VAE v2 evaluations, or is it new? It is the strongest single argument for E18 before any per-block MLP claims.

## E2 · Token tower
**Method.** `scripts/concepts/e2_tower.py --T0 128`. Tokens: ` the` `,` `.` ` of` ` and` ` to` ` in` ` is` ` May` ` March`. For each token w, three sets of 5,000 samples each:
- **A:** m = 0 samples.
- **A2:** m = 0 samples with fresh noise. A vs A2 is the floor.
- **mix:** m = 1 samples. The previous token a is drawn from the data's Pr(x_{T−1} = a | x_T = w) at exactly T0 (train rows), truncated to the top 64 tokens and renormalized.

Tests on A vs mix: per-block FD, RBF-MMD², C2ST. Euler 50, CFG 1.

**Results (11-20, job 12013650, 55 min).**

| token | prev mass kept (k = 64) | C2ST AUC (floor) | FD ratio median [b0 / b5 / b11] |
|---|---|---|---|
| ` the` | 0.71 | 0.870 (0.498) | 9.3 [6.8 / 13.1 / 1.6] |
| ` May` | 0.78 | 0.959 (0.500) | 24.6 [19.6 / 29.5 / 5.8] |
| ` March` | 0.86 | 0.967 (0.497) | 14.3 [12.3 / 18.8 / 3.7] |
| ` is` | 0.41 | 0.959 | 56 |
| ` to` | 0.32 | 0.960 | 36 |
| ` and` / ` of` | 0.27 / 0.26 | 0.941 / 0.978 | 115 / 59 |
| ` in` | 0.22 | 0.955 | 48 |
| `.` / `,` | 0.16 / 0.12 | 0.904 / 0.914 | 124 / 75 |

**Verdict: fail.** The generator is not self-consistent across masking levels.

**Notes / surprises.**
- **Truncation confound.** With k capped at 64, the frequent tokens keep only 12–41% of the previous-token mass, so their mix is a biased subset by construction. Only ` the`, ` May` and ` March` (71–86% kept) are clean tests, and all three still fail (AUC 0.87–0.97). A clean rerun would need k in the hundreds to thousands for punctuation and function words.
- The FD ratios are inflated. The floor is two m = 0 sample sets of the *same* generator, which is very tight. C2ST is the informative column.
- 55 min is close to the 1 h wall. Any rerun should split tokens across jobs.

**Open questions for Scott.** None beyond review point 2.

## E3 · Calibration to data
**Method.** `scripts/concepts/e3_calibration.py --T0 128`.
- **Tokens:** the 10 controls plus ` May`, ` March`, ` Monday`, ` January`.
- **Pattern:** for each m ∈ {0, 1, 2, 4}, the most frequent suffix (x_{T−m..T} = …, w) among the train rows at exactly T0. Skipped if it has fewer than 400 matches.
- **Real set R:** Ψ of every train row matching the pattern, capped at 8k, split into disjoint halves R1 and R2.
- **Generator set G:** |R|/2 samples (Euler 50, CFG 1, dead-output fix) under that pattern at T0.
- **Tests, G vs R2** against the floor R1 vs R2: per-block FD, RBF-MMD² (median bandwidth), C2ST AUC (MLP, 600 steps, held-out half), and atom KL(p_R2 ‖ q) on the decoded next-token class (weekday / month / number / punct / other; both sides decoded through the same VAE).
- **Pass:** MMD² ratio ≤ 1.5 and AUC ≤ floor + 0.02.

**Results (11-20, job 12013651, 18 min).**

| token | m | n | C2ST AUC (floor) | FD ratio, median over blocks [b0 / b5 / b11] | atom KL (floor) |
|---|---|---|---|---|---|
| ` the` | 0 | 4000 | 0.862 (0.495) | 2.58 [4.36 / 2.58 / 1.50] | 0.0024 (0.0004) |
| ` the` | 1 | 1356 | 0.903 (0.493) | 4.05 [2.91 / 5.77 / 1.56] | 0.0048 (0.0005) |
| `,` | 0 | 4000 | 0.850 (0.513) | 2.66 [4.17 / 2.64 / 2.30] | 0.0007 (0.0021) |
| `.` | 0 | 4000 | 0.890 (0.504) | 2.34 [5.47 / 2.34 / 1.84] | 0.0010 (0.0004) |
| ` of` | 0 | 4000 | 0.898 (0.503) | 3.64 [4.92 / 3.64 / 2.23] | 0.0019 (0.0009) |
| ` and` | 0 / 1 | 4000 / 1791 | 0.922 / 0.958 (0.51 / 0.50) | 2.70 / 7.51 [8.44 / 2.66 / 2.10] | 0.0012 / 0.0003 |
| ` to` | 0 | 4000 | 0.908 (0.501) | 4.34 [6.83 / 4.34 / 2.48] | 0.0019 (0.0016) |
| ` in` | 0 / 1 | 4000 / 331 | 0.923 / 0.822 | 3.77 / 1.98 [10.0 / 3.69 / 2.67] | 0.0001 / 0.0035 |
| ` is` | 0 / 1 / 2 | 4000 / 658 / 254 | 0.967 / 0.927 / 0.874 | 4.98 / 3.73 / 2.51 | 0.0028 / 0.0253 / 0.0025 |
| ` that` | 0 / 1 | 4000 / 312 | 0.968 / 0.888 | 5.81 / 3.36 [9.08 / 5.81 / 2.96] | 0.0092 / 0.0014 |
| ` for` | 0 / 1 | 4000 / 312 | 0.970 / 0.959 | 4.90 / 2.62 [11.3 / 5.18 / 3.08] | 0.0034 / 0.0031 |
| ` May` | 0 | 500 | 0.993 (0.535) | 4.35 [12.6 / 4.35 / 2.30] | 0.0446 (0.0028) |
| ` March` | 0 | 446 | 0.991 (0.467) | 2.86 [12.2 / 2.57 / 1.93] | 0.0364 (0.0003) |
| ` Monday` | 0 | 245 | 0.967 (0.561) | 3.25 [3.25 / 3.27 / 2.49] | 0.0590 (0.0057) |
| ` January` | 0 | 333 | 0.991 (0.563) | 2.96 [7.13 / 2.68 / 1.73] | 0.0025 (0.0000) |

Most m = 2 and all m = 4 patterns had fewer than 400 matches at exactly T0 and were skipped (the largest m = 2 count was 272, the largest m = 4 count 58).

**Verdict: fail. m_max = None.** At m = 0, the generator's 1784-d law is clearly distinguishable from encoded GPT-2 at the same (x_T, T), for every token tested. The atom KL is small, though: the coarse decoded next-token behaviour is roughly right while the full latent law is wrong.

**Notes / surprises.**
- **Not a target mismatch.** The flow run's training log (ldm-11583200.out) shows `data=stream z_source=mu half=all`, the same μ-based coordinates as Ψ. The export uses the same fp16 record rounding as the training stream.
- **Block 0 is the worst block** for almost every token (FD 4–12× the floor). Given x_T and T, block 0's record is nearly deterministic: `boundary_in` = wte + wpe exactly, with ln_1 and c_attn on top of it, and only the attention output depends on context. The real law there is nearly a point mass, and the generator samples are too diffuse around it.
- **The MMD² ratio is unreliable as a gate.** The unbiased floor estimate is often ≤ 0, so the ratio is dominated by noise. C2ST AUC and the per-block FD ratio are the informative columns. The pass rule should drop MMD for those two in future runs.
- **Rare-cell sample sizes are small** (245–500 per side), which makes a high C2ST AUC there more striking, not less.
- **By the go/no-go table ("m=0 already fails against data → E8 cells untrustworthy") this is a stop-and-rethink signal.** E8's K_t would describe the generator's conditional laws, not GPT-2's.

**Open questions for Scott.** Review point 2, decided together with E1, E2 and E4 (sampler and step count could matter, since this used Euler 50). Options to discuss:
1. Run E8 anyway, labelled "generator laws", next to the data-only Gaussian null. Then the readout becomes: does the generator's K_t reproduce the data null's structure?
2. Look for the failure mode first: per-block C2ST, and the variance of generated vs real block-0 latents.
3. Retrain-side fixes (Tier 2).

## E1 · Exact-target velocity error
**Method.** `scripts/concepts/e1_exact_target.py --T0 128 --pool`.
- **Data, per control token:** real Ψ at exactly T0. Two disjoint train reference halves A1, A2 of 9,000 rows each, and B = 256 held-out val rows.
- **Grid:** 48 log-spaced u on [10⁻³, 0.999].
- **Estimate:** ε̂(u) = E_B[(v_θ − v_A1)·(v_θ − v_A2)], with the floor ½E‖v_A1 − v_A2‖² and the 10th-percentile ESS of the empirical weights. The empirical-velocity distances use the fp32 fast path.
- **Trusted range:** ESS₁₀ ≥ 10.
- **Pooling check:** RBF-MMD² between generator m = 0 samples at T0 and at T0 ± 8 and ± 16, n = 2,000, for 4 tokens.

**Results (11-20, job 12013652, 24 min).** The pattern is the same for all 10 tokens. ` the` as an example (squared norms over the 1,784 live coordinates):

| u | 0.010 | 0.053 | 0.095 | 0.31 | 0.56 | 0.86 | 0.999 |
|---|---|---|---|---|---|---|---|
| ε̂ | 1.2e6 | 4.6e4 | 1.4e4 | 1150 | 290 | 46 | **55** |
| floor | 2.3e6 | 9.0e4 | 2.8e4 | 2640 | 770 | 72 | 0.06 |
| ESS₁₀ | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 2.8 | 8992 |

Across tokens, ε̂(0.999) is 55–112, against floors of 0.06–0.20.

**Verdict.**
- **Prediction 1 is confirmed, and it is worse than predicted.** The empirical-mixture weights are one-hot (ESS = 1) for every u ≤ 0.86. Only the top grid point is trusted, so B_c(t) and t_min cannot be measured with this estimator (all `t_min` = None). In 1,784 dimensions with 9k references, the exact-target estimator covers only the noise end, roughly u ≳ 0.95. Below that, the floor exceeds the estimate.
- **The trusted point is informative anyway.** As u → 1, v_c → x − E[Z | c], so ε̂(0.999) ≈ ‖μ̂_c − μ_c‖²: the squared error of the DiT's implied conditional *mean* of the cell. A value of 55–112 over 1,784 standardized coordinates is an RMS offset of ≈ 0.18–0.25σ per coordinate, on the simplest target the network has. This agrees with the E3 failure.
- **Pooling.** For all 4 tokens, generator laws at T0 ± 8 are inside the sampling floor (MMD² −1e-4 to −2e-5 against a floor of about −7e-5). At ± 16 they are outside (7–12e-4). E8/E9 nulls should therefore pool T0 ± 8, not ± 16. That needs an `exact=None` band filter of ± 8 in `e8_divergence.py` before any E8 run.

**Notes / surprises.**
- The per-block split of ε̂(0.999) is in `metrics.json` (`eps_block`). It is the place to see which blocks carry the mean error, and is worth plotting before E18.
- A usable velocity-error estimate below u ≈ 0.9 needs something other than the empirical mixture: a Gaussian or low-rank reference model per cell, or far more data per cell than the corpus has.

**Open questions for Scott.** None beyond review point 2.

## E4 · g* ancestral sampler
**Method.** `scripts/concepts/e4_sampler.py --T0 128`. Two parts:
- **Endpoints.** Euler and ancestral samplers at 25 / 50 / 100 / 200 steps, n = 3000, against real Ψ: RBF-MMD² and C2ST, each next to a real-vs-real floor. Three conditions:
  - null, with the S2-vae256 latent export's val rows as reference;
  - m0 ` the`;
  - m2, the top 3-token suffix ending in ` the`.

  The m0 condition also runs once without the dead-output fix.
- **Intermediate marginals.** Under the null, 100-step paths from both samplers at 12 noise levels t, against forward-noised real latents.

**First run (11-20, job 12013852, 41 min): floors invalid, my bug.** The real reference was split into its first and second half *in row order*. Rows follow the corpus layout (`train.npy` is FineWeb-Edu then OpenWebText; the latent export's val shards are ordered too), so the two halves were mostly different corpora. The real-vs-real C2ST floor came out at **0.72 (null) and 0.85 (m0)**, where it should be about 0.5. Every endpoint and marginal comparison in that run is against a corrupted floor and is discarded. Fixed in `2d3ec18` with random halves, and rerun as job 12015557.
- **By-product:** the corpus source is highly decodable from Ψ at m = 0. A classifier separates FineWeb-Edu-heavy from OWT-heavy halves at AUC ≈ 0.85. This bears on the E5 source probe (push 2).
- No other script splits by order: E3 and E1 use random permutations, and E2's floor is generator vs generator.

**Results (11-20, job 12015557, 41 min; random halves, floors ≈ 0.5).** Each cell is C2ST AUC; RBF-MMD² is in `metrics.json`.

| condition (reference) | floor | Euler 25 / 50 / 100 / 200 | ancestral 25 / 50 / 100 / 200 |
|---|---|---|---|
| null (latent-export val rows) | 0.494 | 0.668 / 0.670 / 0.623 / 0.633 | 0.754 / 0.682 / 0.650 / 0.639 |
| m0 ` the` @ 128 | 0.499 | 0.834 / 0.828 / 0.823 / 0.848 | 0.890 / 0.867 / 0.869 / 0.896 |
| m2 top suffix of ` the` (n ≈ 80 per side; noisy) | 0.449 | 0.620 / 0.697 / 0.719 / 0.709 | 0.641 / 0.677 / 0.699 / 0.639 |
| m0, Euler 50 **without** the dead-output fix | | 0.918 | |

Intermediate marginals under the null (100-step paths, n = 3000, against forward-noised real latents at the same t):

| t | 0.98 | 0.90 | 0.80 | 0.70 | 0.60 | 0.50 | 0.40 | 0.30 | 0.20 | 0.10 | 0.05 | 0.02 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ancestral AUC | 0.511 | 0.511 | 0.515 | 0.555 | 0.552 | 0.588 | 0.610 | 0.621 | 0.649 | 0.642 | 0.656 | 0.655 |
| Euler AUC | 0.514 | 0.516 | 0.517 | 0.542 | 0.557 | 0.595 | 0.603 | 0.617 | 0.642 | 0.646 | 0.647 | 0.645 |
| floor | 0.479 | 0.518 | 0.506 | 0.508 | 0.506 | 0.497 | 0.488 | 0.492 | 0.495 | 0.488 | 0.492 | 0.497 |

**Verdict.**
- **It is not a sampling problem.** More steps help only slightly, and the ancestral sampler is never better than Euler at equal steps; it needs ≥ 100 steps to catch up. The gap is in the learned velocity field.
- **Working range.** The generator's path marginals are faithful to forward-noised data down to t ≈ 0.8 (AUC ≤ 0.52). Below that the excess grows steadily toward t → 0, the same for both samplers. **For time-indexed quantities, t_lo ≈ 0.8 under the null**, and presumably higher under m = 0, where the endpoint is worse. This replaces E1's unmeasurable t_min.
- **The dead-output fix matters for the law** (AUC 0.828 with it vs 0.918 without, m0 Euler 50), even though E7's record residuals did not show it. Keep it.

**Notes / surprises.**
- The null endpoint (0.62–0.67) is much better than m0 (0.82–0.85). Conditioning on a single token makes things worse, in line with E3 and E2.
- The ancestral sampler is implemented and validated, both analytically (E0) and on the trained model. It is ready for the martingale and commitment work (E6, E12) once a better latent space exists.
**Notes / surprises.**
- **Git (11-20).** Another session checked out `llama1b` in this working tree after `e24f826`. My E4 fix was committed there first (`c18377f`, on top of that session's commits). It was cherry-picked onto `rev8-ldm` as `2d3ec18` from a separate worktree and pushed. I did not touch `llama1b`, so the stray commit is still on it. It is harmless (`scripts/concepts/e4_sampler.py` only), and keeping or dropping it is Scott's call. From now on I work in a separate `rev8-ldm` worktree.

**Open questions for Scott.** Keep or drop `c18377f` on `llama1b`?

---

## Review point 2 · Tier 0 summary (11-20)

| exp | finding |
|---|---|
| E0 | all estimators correct against closed forms (24 tests) |
| E7 | decoded samples are as consistent with GPT-2's internal relations as VAE reconstructions; the VAE itself is far off in the mid-block MLPs (mlp_proj residual 1.3–2.6× the slot norm) |
| E3 | m = 0 conditionals are clearly distinguishable from encoded GPT-2 (C2ST 0.85–0.99), worst in block 0; m_max = None |
| E2 | not self-consistent across masking levels (0.87–0.97 on cleanly covered tokens) |
| E1 | exact-target estimator only usable at u ≈ 1 in 1,784-d; per-cell mean off by ≈ 0.2σ per coordinate; T pooling OK within ± 8 |
| E4 | not a sampler problem; marginals faithful only for t ≳ 0.8 |

Scott's reading, which I agree with: the bottleneck is the VAE latent space. The DiT targets the encoded law, so it is the latent geometry that makes that law hard to learn. Block-0 near-point-mass conditionals are the clearest symptom. The theory's time-indexed objects (K_t, split times, commitment) are currently trustworthy only at the coarse end, t ≳ 0.8.

### Per-block diagnostics for VAE v3 (from E1 and E3, T0 = 128)

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| live dims | 256 | 128 | 127 | 127 | 127 | 126 | 126 | 127 | 127 | 128 | 129 | 256 |
| E1 ε̂(0.999) per live dim, mean over 10 tokens (≈ conditional-mean error²) | 0.007 | 0.016 | 0.019 | 0.029 | 0.040 | 0.049 | 0.054 | 0.059 | 0.061 | 0.062 | 0.061 | 0.070 |
| E1 share of ε̂(0.999) | 0.02 | 0.03 | 0.03 | 0.05 | 0.07 | 0.08 | 0.09 | 0.10 | 0.10 | 0.10 | 0.10 | 0.23 |
| E3 m = 0 FD ratio vs real-vs-real, median over 14 tokens | 7.8 | 4.6 | 4.4 | 4.3 | 3.9 | 3.5 | 3.0 | 3.0 | 2.8 | 2.8 | 2.7 | 2.3 |

**There are two failure modes.**
1. **Block 0: right mean, wrong spread.** Block 0 has the smallest conditional-mean error but the largest FD excess. Given (x_T, T), block 0's record is nearly deterministic: wte + wpe, then ln_1 and c_attn, with only attn.c_proj depending on context. The real law is close to a point mass, and generator samples are too diffuse around a correct centre.
2. **Depth-growing mean bias.** The per-dim conditional-mean error rises about 10× from block 0 to block 11. The FD ratios there are smaller because the real conditional laws are wider.

**For VAE v3 (E18).**
- Block 0 could be computed or conditioned on directly from (x_T, T) rather than generated.
- The mid blocks lose about half their dims to the free-bits floor, versus 256/256 live at blocks 0 and 11, which had the ×4 loss weight.
- E7's mid-block mlp_proj inconsistency points at the same blocks.

## E8 · Token-cell divergences
**Method.** `scripts/concepts/e8_divergence.py --T0 128`, run as 3 parts plus a finalize job to fit 1 h walls (`--part/--parts/--finalize`, `973c438`).
- **Cells:** 27 m = 0 cells at T0 = 128: 7 weekdays, 12 months, ` one` ` two` ` three` ` king` ` queen` ` man` ` woman`, and a sanity cell (` Monday` at T0 + 1).
- **Samples:** 512 Euler-50 endpoint samples per cell.
- **u grid:** 32 log-spaced points on [0.02, 0.999] plus 12 linear points on [0.8, 0.99].
- **Integrand:** E‖v_i − v_j‖² per block, with all 27 conditions evaluated at each noised point.
- **Nulls:** fitted to real Ψ pooled over T0 ± 8 (train). `full` uses per-cell Ledoit–Wolf fits (float64, CPU); `shared` uses one pooled covariance.
- **Split times** at δ ∈ {0.1, 1, 10}, on the full grid and on the trusted range t ≥ 0.8 only.

**Results (11-20).**
- **Sanity check passes.** K_t(Monday, Monday@T+1) = 0.61 at t = 0.02, against a median off-diagonal K of 2,940. It merges first in every dendrogram.
- **Excess over the nulls.** The median log₁₀(K_gen / K_null) is −0.83 at t = 0.02, rising monotonically to −0.10 at t = 0.78 and ≈ 0 for t ≥ 0.9 (full null; the shared null gives −0.72 → 0). In the trusted range the generator's divergences equal the Gaussian null's within about 20%. Below it they are smaller, down to 15% of the null: the generator under-separates cells, as its diffuse m = 0 samples (E3) would predict.
- **Calendar structure.** On the trusted range (δ = 1), the first merges in both the generator and the full null are: Jan + Feb (0.850 / 0.858), Thu + Fri, Oct + Dec, Jul + Aug, then Sat + Sun. Calendar-adjacent pairs come out closest, and **the data-only Gaussian null gives almost the same dendrogram.**
- **Block attribution at t = 0.02:** block 0 carries 78% of K_t, block 1 10%, block 2 5%. K_t between token cells is mostly the token's own embedding.
- The MC relative error between the two sample halves prints as 0.00 (2 d.p.) at every t. That is plausible because K is large and the contrast field is nearly constant in z, but it still needs a check that this is not a bookkeeping artefact.

**Verdict.** This is the "K_t ≈ Gaussian null → generator adds nothing beyond second moments" outcome of the go/no-go table. The machinery recovers real coarse structure, but with this VAE and DiT all of it is already in class-conditional Gaussians fitted to the data.

**Open questions for Scott.** None beyond the VAE v3 decision.

## E9 · Weekday and month circles
**Method.** `scripts/concepts/e9_circles.py --T0 128` (job 12028086, 98 s).
- **R0:** the 7 weekday and 12 month cell means of GPT-2's raw residual stream r_ℓ (exact-T0 train rows from the export).
- **R1:** the same on r_ℓ rebuilt from VAE-decoded records.
- **R2:** √K^sym_t from E8, with the same readouts on the two Gaussian nulls.
- **Readouts:** circulant r² of the distance matrix with a cyclic-relabelling permutation p (2,000 permutations), whether the 2-D MDS angular order is the calendar cycle, and Rips H1 max persistence relative to the max distance.

**Results.**

| | weekdays | months |
|---|---|---|
| **R0** raw GPT-2, circulant r² by block | 0.72–0.77 in blocks 0–6, falling to 0.35 at block 11; p ≤ 0.01 everywhere | ≈ 0.6 in blocks 0–8, 0.14 at block 11; p ≤ 0.001 |
| R0 MDS order = calendar cycle | **all 12 blocks** | blocks 0–10 |
| **R1** decoded, r² | 0.50 → 0.22 | 0.39 → 0.15 |
| R1 MDS order = calendar | none | blocks 0–4, 9–10 |
| **R2** generator √K, r² at t = 0.02 / 0.25 / 0.80 | 0.65 / 0.37 / 0.20 (p 0.01 / 0.03 / 0.14) | 0.46 / 0.28 / 0.12 (p 0.000 / 0.000 / 0.04) |
| R2 full null at the same t | 0.56 / 0.31 / 0.20 | 0.45 / 0.22 / 0.12 |
| R2 MDS order = calendar | only at t = 0.02 | t ≤ 0.07 |
| H1 max persistence (relative), all layers and t | ≤ 0.14 | ≤ 0.07 |
| mean-term share K_shared / K_gen, t = 0.02 → 0.97 | 3.5 → 0.95 | 3.5 → 0.99 |

**Verdict.**
- **The circle is real in GPT-2 small** at this last position (R0): strongly cyclic distance profiles, with the calendar order recovered in every block for weekdays.
- **The VAE degrades it** (R1): r² drops by about 30–40%, and the weekday cyclic order is lost.
- **The generator reproduces it only at low noise** (t ≲ 0.1, outside the trusted range), and there it is no stronger than the data-only Gaussian nulls. In the trusted range (t ≥ 0.8) the circle is not significant for weekdays (p ≈ 0.14) and weak for months (r² 0.12).
- There is no robust loop in the topology anywhere: H1 bars are short. The cyclic structure shows in the distance *profile*, not as a persistent 1-cycle, at 7 and 12 points.
- In short, the theory's circle readout behaves as intended on the data side and on the nulls. The generator side carries no independent information with this VAE.

**Notes.** The mean-term share > 1 at small t is the E8 under-separation again: the shared-covariance null separates the cells more than the generator does.

---

## Review point 2 · Tier 0 summary (11-20)

| exp | finding |
|---|---|
| E0 | all estimators correct against closed forms (24 tests) |
| E7 | decoded samples are as consistent with GPT-2's internal relations as VAE reconstructions; the VAE itself is far off in the mid-block MLPs (mlp_proj residual 1.3–2.6× the slot norm) |
| E3 | m = 0 conditionals are clearly distinguishable from encoded GPT-2 (C2ST 0.85–0.99), worst in block 0; m_max = None |
| E2 | not self-consistent across masking levels (0.87–0.97 on cleanly covered tokens) |
| E1 | exact-target estimator only usable at u ≈ 1 in 1,784-d; per-cell mean off by ≈ 0.2σ per coordinate; T pooling OK within ± 8 |
| E4 | not a sampler problem; marginals faithful only for t ≳ 0.8 |

Scott's reading, which I agree with: the bottleneck is the VAE latent space. The DiT targets the encoded law, so it is the latent geometry that makes that law hard to learn. Block-0 near-point-mass conditionals are the clearest symptom. The theory's time-indexed objects (K_t, split times, commitment) are currently trustworthy only at the coarse end, t ≳ 0.8.

### Per-block diagnostics for VAE v3 (from E1 and E3, T0 = 128)

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| live dims | 256 | 128 | 127 | 127 | 127 | 126 | 126 | 127 | 127 | 128 | 129 | 256 |
| E1 ε̂(0.999) per live dim, mean over 10 tokens (≈ conditional-mean error²) | 0.007 | 0.016 | 0.019 | 0.029 | 0.040 | 0.049 | 0.054 | 0.059 | 0.061 | 0.062 | 0.061 | 0.070 |
| E1 share of ε̂(0.999) | 0.02 | 0.03 | 0.03 | 0.05 | 0.07 | 0.08 | 0.09 | 0.10 | 0.10 | 0.10 | 0.10 | 0.23 |
| E3 m = 0 FD ratio vs real-vs-real, median over 14 tokens | 7.8 | 4.6 | 4.4 | 4.3 | 3.9 | 3.5 | 3.0 | 3.0 | 2.8 | 2.8 | 2.7 | 2.3 |

**There are two failure modes.**
1. **Block 0: right mean, wrong spread.** Block 0 has the smallest conditional-mean error but the largest FD excess. Given (x_T, T), block 0's record is nearly deterministic: wte + wpe, then ln_1 and c_attn, with only attn.c_proj depending on context. The real law is close to a point mass, and generator samples are too diffuse around a correct centre.
2. **Depth-growing mean bias.** The per-dim conditional-mean error rises about 10× from block 0 to block 11. The FD ratios there are smaller because the real conditional laws are wider.

**For VAE v3 (E18).**
- Block 0 could be computed or conditioned on directly from (x_T, T) rather than generated.
- The mid blocks lose about half their dims to the free-bits floor, versus 256/256 live at blocks 0 and 11, which had the ×4 loss weight.
- E7's mid-block mlp_proj inconsistency points at the same blocks.

## E8 · Token-cell divergences
**Method.** `scripts/concepts/e8_divergence.py --T0 128`, run as 3 parts plus a finalize job to fit 1 h walls (`--part/--parts/--finalize`, `973c438`).
- **Cells:** 27 m = 0 cells at T0 = 128: 7 weekdays, 12 months, ` one` ` two` ` three` ` king` ` queen` ` man` ` woman`, and a sanity cell (` Monday` at T0 + 1).
- **Samples:** 512 Euler-50 endpoint samples per cell.
- **u grid:** 32 log-spaced points on [0.02, 0.999] plus 12 linear points on [0.8, 0.99].
- **Integrand:** E‖v_i − v_j‖² per block, with all 27 conditions evaluated at each noised point.
- **Nulls:** fitted to real Ψ pooled over T0 ± 8 (train). `full` uses per-cell Ledoit–Wolf fits (float64, CPU); `shared` uses one pooled covariance.
- **Split times** at δ ∈ {0.1, 1, 10}, on the full grid and on the trusted range t ≥ 0.8 only.

**Results (11-20).**
- **Sanity check passes.** K_t(Monday, Monday@T+1) = 0.61 at t = 0.02, against a median off-diagonal K of 2,940. It merges first in every dendrogram.
- **Excess over the nulls.** The median log₁₀(K_gen / K_null) is −0.83 at t = 0.02, rising monotonically to −0.10 at t = 0.78 and ≈ 0 for t ≥ 0.9 (full null; the shared null gives −0.72 → 0). In the trusted range the generator's divergences equal the Gaussian null's within about 20%. Below it they are smaller, down to 15% of the null: the generator under-separates cells, as its diffuse m = 0 samples (E3) would predict.
- **Calendar structure.** On the trusted range (δ = 1), the first merges in both the generator and the full null are: Jan + Feb (0.850 / 0.858), Thu + Fri, Oct + Dec, Jul + Aug, then Sat + Sun. Calendar-adjacent pairs come out closest, and **the data-only Gaussian null gives almost the same dendrogram.**
- **Block attribution at t = 0.02:** block 0 carries 78% of K_t, block 1 10%, block 2 5%. K_t between token cells is mostly the token's own embedding.
- The MC relative error between the two sample halves prints as 0.00 (2 d.p.) at every t. That is plausible because K is large and the contrast field is nearly constant in z, but it still needs a check that this is not a bookkeeping artefact.

**Verdict.** This is the "K_t ≈ Gaussian null → generator adds nothing beyond second moments" outcome of the go/no-go table. The machinery recovers real coarse structure, but with this VAE and DiT all of it is already in class-conditional Gaussians fitted to the data.

**Open questions for Scott.** None beyond the VAE v3 decision.

## E9 · Weekday and month circles
**Method.** —
**Results.** —
**Notes / surprises.** —
**Open questions for Scott.** —
