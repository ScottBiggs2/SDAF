# Concept-algebra tests, push 2 (Llama-3.2-1B-Instruct): methods and results (running notebook)

This notebook records the methods and results of the concept push, updated at each stage. The plan is `~/.claude/plans/ok-so-we-have-iterative-newell.md`, approved 2026-12-04.

## Aim and framing
**Aim.** Demonstrate the thesis chapter *Concept σ-Algebras* on Llama-1B. **Discovery** is the main result (Scott, 12-04). The other experiments are there to show that a discovery result is real.

**Framing:**
- **(a) Agreement.** G's dendrogram agrees with the data-side one wherever there is enough data.
- **(b) Extension.** G extends it to cells that data cannot support, such as rare and partial-evidence patterns.
- **(c) Checkable content.** It shows structure we can check against Llama itself: depth, senses, cycles.

Matching a Gaussian null where the data can fit one counts as agreement, not failure. Excess over the null remains the bar for commitment claims.

## System under test

| Item | Value |
|---|---|
| LM | `meta-llama/Llama-3.2-1B-Instruct`, fp32, eager attention |
| VAE | `vae_v3_rtx` final (d=512 per block, 16 blocks) |
| Generator | DiT-B `dit_B_plain` step 60,476, EMA, for smoke and sanity checks. **DiT-L for the headline runs** once it lands |
| Coordinates | DiT coordinates (`LatentInterface`), `[16, 512]` = 8192. `keep` is all-True, so live = all |
| **Sampler** | **The canonical g* SDE only**: exact Gaussian-posterior ancestral steps (`ldm/flow.py::ancestral_step`) through `concepts/edits.py`, 100 steps, CFG w = 1. **No ODE anywhere** (Scott, 12-04). Paired runs share the source and every per-step draw |
| Positions | T ∈ [32, 255] (the training range). Cells sit at T0 = 128, with data pooled over T0 ± 8 (push 1 E1) |

## Lessons carried over from push 1 (GPT-2, `concept_tests_push1.md`)

| Push 1 finding | How this push handles it |
|---|---|
| Full-law C2ST in high dimensions rejects every generator | Gate on the statistic each claim uses |
| 𝒯_c cannot be measured (exact-target estimator, u ≈ 1 only) | Use model-internal identities (X4) and path-marginal floors (X0b) |
| Faithful only for t ≳ 0.8 | Remeasure t_lo on Llama (X0b, X4.1) |
| K_t ≈ Gaussian null; block 0 carries 78% of token-cell K_t | Headline blocks ≥ 1; run the null through the same estimator as the generator |

## Code (12-04, uncommitted; laptop tests green)
- `specdec_af/concepts/lm.py` · `LMTap`. Records, the residual stream, and edits at the last position: replace or add to r_b, rewrite the MLP output. `resid_from_record`.
  - **The counterfactual swap is exact.** Replacing r_b(p) with r_b(p′) reproduces the p′ logits at every b (test).
- `specdec_af/concepts/edits.py` · All SDE primitives:
  - `sde_sample`, and `sde_from`, which starts at level t0, can keep chosen levels and can stop at t_end;
  - `sdedit`;
  - paired runs;
  - `cond_mean`, G's E[Z|c] = z − v_c(z, 1), the DiffMeans slice.
  - `sde_from` is bit-identical to `ancestral_sample` on the same grid and generator (test).
- `specdec_af/concepts/nulls.py` · `EigenNull`, a per-cell Ledoit–Wolf Gaussian null in eigenbasis form, for 8192-d on the GPU.
  - Its KL matches `gauss.noised_gauss_kl` to 1e-6, and its velocity matches `GaussMix`.
  - Its Girsanov quadrature converges to its closed form within 6% (test).
- `specdec_af/concepts/push2.py` · `System` (DiT, VAE, LM tap and the latent maps), suffix conditions, real-cell gathering.
- **Ported** (GPT-2 tests still pass, 34/34):
  - `velocity.MASK_ID` comes from `ldm/data.py`;
  - the `patterns.scan` lookup table covers uint32 / 128k-token vocabularies;
  - `system.load_system(with_lm)` is family-aware;
  - `export_patterns.py` is family-aware, with bf16 rounding of the cache on Llama.
- **Scripts:**
  - `scripts/concepts/x0_gates.py`, `x1_counterfactual.py`, `x2_diffmeans.py`, `x3_discovery.py` (`--study d1|d2|d3`), `x4_identities.py`;
  - `scripts/aicr/concepts.sbatch`.
- **Tests:** `tests/test_concepts_llama.py` (11, both families) and `tests/test_concepts_push2_scripts.py` (7). The second runs every script end to end on the tiny GPT-2 DiT; the push-2 code is family-agnostic.
- **AICR sync:** only these files (md5 list in `~/SDAF/CONCEPTS2_SYNC`). The remote copies of the 4 modified tracked files were checked equal to HEAD before overwriting.
- **Concurrent session.** A separate steering session is editing `ldm/flow.py` (`tie=`, `partial_ancestral`), `ldm/dit.py` and `specdec_af/steering/`. This push does not touch or sync those files. At 18:06 that session briefly rewrote this push's modified tracked files (a stash and pop?); their content was intact afterwards.

## Bug fixed 12-04: the Llama window layout
The Llama corpora (`tokens/l1b`, meta `window_stride` 255, `window_bos_id` 128000) store windows as `[BOS] + tokens[i·255:(i+1)·255]` (`data.stream.TokenSequences`). The push-2 code read `tokens[i·256:(i+1)·256]`, so smoke 1 had misaligned windows with no BOS (the attention sink), and x3 d1 crashed on `reshape(-1, 256)`.
- **Fix:** every window read now follows the meta: `patterns.window_layout` / `window_block` (used by `scan`), `push2.load_windows` / `random_positions` (via `TokenSequences`), x3 `build_cells` d1, `export_patterns.py`, and push-1 `runs.seq_tokens`. Sequence ids are now window ids everywhere. GPT-2 corpora (no meta) keep stride 256 with no BOS.
- **Test:** `test_window_layout_bos_stride` uses a synthetic stride-255 array with BOS. It checks that scan, the suffix columns, `load_windows` and the d1 column read all agree with `TokenSequences`. Both families pass (50 GPT-2 concept tests, 12 Llama tests). Synced to AICR, md5 verified.

## Null cost fix 12-04 (`nulls.EigenNull`)
In smoke 2 the x3 null phase cost about 30 s per cell. The cause was the fp64 8192² eigendecomposition on the RTX Pro 6000, which has weak fp64. Each ordered pair also cost two more fp64 8192³ products. At D1's C = 128 this is about 1 h of eigendecompositions plus about 16k pair products.
- **Fix:** A_ij = diag(U_jᵀΣ_iU_j) = (U_jᵀU_i)² λ_i is the same algebra in one product, without rebuilding Σ_i. A `--null-dtype` option (x2, x3; default float32) sets the precision of the eigendecomposition and the products. Ledoit–Wolf stays in fp64, and the KL sums accumulate in fp64.
- **Test:** `test_eigen_null_fp32_close_to_fp64` uses d = 256 with a spectrum spread over three decades. The fp32 KL is within 1e-3 relative of fp64 at t ∈ {0.05, 0.3, 0.8, 0.99}. X3's own quadrature-vs-closed-form check still runs on every job.

**D1 cell count.** The integrand costs C²·n·n_u DiT forwards: 50M at C = 128, n = 128, n_u = 24. The DiT-B sanity run uses C = 64 (12.6M). Its measured throughput will set C for DiT-L.

## Design changes against the plan
- **The "paired ODE" primitive becomes the paired SDE:** shared source plus shared per-step noise, averaged over seeds. The ODE is excluded.
- **No Euler control in X4.** The martingale test uses plain model-world SDE paths:
  - the in-bin test E[M(Z_s) | Z_t] = M(Z_t);
  - plus the **Markov-defect probe**: does Z_{t′} with t′ > t add information about Y beyond Z_t? This is the non-trivial identity.
  - Branching each path under its own Y would condition on Y and test a different expectation.
- **X4.1 adds a model-internal t_lo.** It compares path states with forward-noised endpoints of the same G, by C2ST.
- **X3 runs the null through the same Girsanov quadrature** as the generator, using the null's exact velocities. This gives the same per-block attribution for both. The null's closed-form KL checks the quadrature at d = 8192.

## Job ledger

**Tiers.**
1. **Smoke** (`smoke_dB`): every script with tiny sizes and 20 steps. It checks plumbing only; the numbers mean nothing.
2. **Sanity** (`sanity_dB`): DiT-B at full default sizes. It shows whether each readout is measurable and gives the timings.
3. **Headline:** DiT-L, the same jobs, with DiT-B as the comparison row.

**Common setup.**
- Every job is one sbatch (`scripts/aicr/concepts.sbatch`, `STAGE=x0..x4`): 1 rtx-batch GPU, 4 CPU.
- G is sampled only with the g* SDE: 100 exact ancestral steps, CFG w = 1.
- Conditions are suffix cells: the last m + 1 visible tokens x_{T−m..T} at position T.
- Real rows come from Llama val windows (BOS + stride 255).

| Exp | Sanity job | Question (thesis claim) | How | Size (defaults) | Pass / read |
|---|---|---|---|---|---|
| **X0 gates** | 2058413 | Before any concept claim: (a) does G model a *distribution* given partial evidence, or collapse to a point? (b) Down to which noise level t_lo are G's path marginals faithful? (c) Which blocks does the SAE see through the VAE/DiT? | (a) 64 real rows; condition on each row's own suffix, m ∈ {null, 0, 1, 2, 4, 16, full}; 16 SDE samples each. Within-condition spread / unconditional variance, per block. (b) SDE path states kept at 12 levels vs forward-noised real Ψ: C2ST AUC next to a real-vs-real floor, for the null and 4 frequent tokens (" the", ",", " and", " of"); 2000 paths. (c) Eleuther TopK SAE on real MLP outputs vs VAE round trip vs full-prefix DiT samples: active-set recall/precision per block | 4000 ref rows | (a) spread falls with m toward 0 at full (Prop. 1); data m = 0 spread as reference. (b) t_lo feeds X3's readout range. (c) blocks fit for the SAE arm |
| **X4 identities** | 2058414 | Are G's conditional velocities one consistent family, which the framework assumes? Model world only, no data | Y uniform over the 7 weekdays at T0 = 128; 1024 SDE paths per Y, states at 11 levels. (1) path state vs forward-noised endpoint, C2ST (model-internal t_lo). (2) Markov defect: does a noisier earlier state add information about Y beyond Z_t? (probe CE gap, nats). (3) In-bin martingale of the probe posterior. (4) K_t two ways: Girsanov integral vs probe log-ratio | probe 4000 steps, 128 for K_t | (2) ≈ 0 nats, (3) ≈ 0 deviation, (4) the two estimates agree. This validates the estimator X3 relies on |
| **X2 DiffMeans** | 2058415 | Is G's t = 1 conditional mean the DiffMeans slice, and how linear are its contrast fields? | Swap-family m = 0 cells at T0 ± 8 (weekday, month, pronoun, number), up to 2000 real rows per cell. (1) E_G[Z\|c] = z − v_c(z, 1) vs data cell means: error, pairwise DiffMeans cosine. (2) Decoded residual-stream DiffMeans vs the LM's own. (3) Contrast-field spread ρ(t) vs the per-cell Gaussian null (EigenNull). (4) Paired-SDE (shared noise) edit spread over 32 seeds | 256 SDE samples per cell | high cosine at t = 1; ρ(t) compared with the null, not with zero |
| **X1 counterfactual** | 2058416 | Do G-based edits move Llama like a real counterfactual? This is the only test with exact ground truth | Real prompt ending in a family token; swap it (Monday → Friday). The swap is the last token, so Llama's counterfactual logits are exact. Edit the residual stream at blocks {1, 4, 8, 12} and score KL(p′‖edit) and gap closed. Methods: VAE floor; SDEdit (m ∈ {0, 1, 4}, 8 levels t); paired SDE; G-DiffMeans; data DiffMeans; residual DiffMeans; SAE swap; α ∈ {0.5..3} | 256 fit + 256 eval rows per family | G methods vs the standard baselines (residual DiffMeans, SAE), under the VAE floor |
| **X3 D1** | 2058417 | **Discovery:** what concept hierarchy does G's K_t induce over the vocabulary, with no labels? | The 64 most frequent tokens at T0 = 128 (m = 0 cells). 128 SDE samples per cell. Girsanov integrand per block on 24 u-levels, in two disjoint halves. K_t by tail quadrature, then split times and single-linkage dendrograms on [t_lo, 1]. The like-for-like Gaussian null runs through the same quadrature, and its closed form checks the quadrature | C = 64 (DiT-L: C from this run's throughput) | stable between halves; agrees with the data side (null) where the data is dense; excess over the null = commitment structure |
| **X3 D2** | 2058418 | **Discovery under partial evidence:** does G split polysemous tokens into senses by context? | 6 polysemous words (" bank", " bat", " spring", …). Cells (a, w) for the top ≤ 8 preceding tokens a (m = 1), plus bare (w); same K_t pipeline as D1 | about 54 cells | context cells of one sense cluster together; the bare (w) sits between senses |
| **X3 D3** | 2058419 | **Checkable structure:** does K_t recover cycles (weekdays, months)? | 7 weekday + 12 month m = 0 cells, plus a sanity cell (Monday at T0 + 1). K_t pipeline, then a circulant fit with a permutation p-value and MDS order, against the LM's own residual-stream cell means (R0) | 20 cells | circulant fit beats the permutation null; MDS order is cyclic; agrees with R0 |

**Dependencies.** X0(b) and X4(1) set t_lo, the lower end of X3's readout range (default 0.3 until measured). X4(4) validates the K_t estimator. X0(a) shows that G does more than regress to a point. X3 counts as discovery only when these hold.

## Status

| Exp | What | Status | Jobs | Verdict |
|---|---|---|---|---|
| tests | laptop CPU | **done** 12-04 | | 11 + 7 new tests pass; push-1 concept tests pass (34) |
| smoke 1 | DiT-B, all scripts `--smoke`, `outputs/concepts/smoke_dB` | 12-04: 6 COMPLETED, x3 d1 FAILED | x0 2056579 (7 min), x1 2056580, x2 2056581, x3 d1/d2/d3 2056582–4, x4 2056585 | **invalid** for x0–x3: windows misread (see the layout bug below); x4 valid |
| smoke 2 | x0–x3 rerun after the layout fix | **done** 12-04, all 6 COMPLETED | x0 2057037 (9.4 min, MaxRSS 33.5G), x1 2057038 (23 s, 13.7G), x2 2057039 (56 s, 16.1G), x3 d1/d2/d3 2057040–2 (≈2.8 min each; 25.0 / 13.7 / 18.6G) | **plumbing valid.** Every metrics file is tagged `g*-ancestral` and finite. The one exception is the x3 d3 circle fit at t = 0.999 (NaN r², 8 leaves; degenerate at the noise end). Sizing for real runs: **x0 48G** (over its 32G request in the smoke), x3 d1 40G, others 32G |
| sanity v1 | DiT-B, full default sizes (D1 at C = 64), `outputs/concepts/sanity_dB` | **done** 12-04, all 7 COMPLETED | x0 2058413 (32 min, 13.7G), x4 2058414 (9.5 min, 12.0G), x2 2058415 (11 min, 25.7G), x1 2058416 (58 min, 13.7G), x3 d1 2058417 (69 min, **47.3G**), d2 2058418 (36 min), d3 2058419 (9 min) | readouts found broken in 4 places (below); D3 cycles already clear |
| sanity v2 | v1 + the readout fixes, `outputs/concepts/sanity_dB_v2` | **done** 12-05, all 7 COMPLETED | x0 2058811 (34 min, 33.5G), x4 2058812 (14 min, 15.0G), x2 2058813 (10 min, 14.1G), x1 2058814 (83 min, 14.1G), x3 d1 2058815 (79 min, 44.0G), d2 2058816 (45 min, 18.1G), d3 2058819 (10 min, 13.7G) | readouts valid; results below |
| X0 | gates: breadth vs m, t_lo, SAE floor | | | |
| X4 | identities | | | |
| X2 | DiffMeans slice, linearity | | | |
| X1 | counterfactual edits | | | |
| X3 | discovery D1/D2/D3 | | | |

## Results

### DiT-B sanity v1 (12-04, `sanity_dB`)
These are readings of a smoke-and-sanity generator. Use them to judge the readouts, not as headline numbers.

**Throughput (sets D1's C for DiT-L).**
- The DiT-B Girsanov integrand runs at **4.7k rows/s** (6.3M rows = C²·n·n_u per half, in 1,340 s).
- D1 at C = 64 took 69 min. Real-cell Ψ (64 × 2000 LM forwards) took 13 min.

**X0 gates.**
- *(a) Breadth falls monotonically with m.* Spread/var at block 8: null 0.73 → m=0 0.56 → m=1 0.50 → m=4 0.40 → m=16 0.33 → full 0.30. Block 0 goes to 0.007 at full prefix, as Proposition 1 predicts.
- *G is narrower than the data at m = 0.* The data analogue is 0.87 against G's 0.56 at block 8, but the data side pools T ∈ [32, 255] and only 10 tokens have ≥ 30 rows. Read this as G under-dispersed by ≲ 1.5×, pending a matched-T comparison.
- *(b) C2ST t_lo = None for every condition.* Path vs noised-real AUC (null condition):
  - t = 0.9: 0.53 (floor 0.52); t = 0.5: 0.86; t = 0.02: 0.975.
  - Token conditions reach 0.99 by t = 0.3.
  - This repeats push 1's lesson that full-law C2ST at d = 8192 rejects. v2 adds per-block moment ratios, so the effect size behind each AUC is visible.
- *(c) SAE active-set recall is low even for the VAE round trip at mid blocks.* Recall per block, VAE / DiT:
  - blocks 0 and 15: 0.50 / 0.48 and 0.58 / 0.42;
  - blocks 5–10: 0.14–0.17 / 0.05–0.08.
  - So the SAE arm is fair only at the first and last blocks. Mid-block SAE comparisons are limited by the VAE, not by G.

**X4 identities.**
- *Commitment window.* The probe's held-out CE is 0.86 nats at t = 0.8, 0.065 at 0.7, and ≈ 0 at t ≤ 0.6. The weekday identity is fixed by t ≈ 0.7, so the identities are informative only on t ∈ [0.7, 0.98].
- *The probe was miscalibrated at high t.* CE was 4.98 and 3.61 nats at t = 0.95 and 0.9, above log 7 = 1.95. So the v1 Markov defect (+0.78, −0.53 nats) and martingale deviations (0.14, 0.12) at t ≥ 0.9 are probe noise. v2 adds early stopping, a temperature fitted on a held-out slice, and 13 levels dense in [0.7, 0.98] with 2048 paths per cell.
- *Model-internal marginal consistency fails.* Path state vs G's own forward-noised endpoint: AUC 0.87 at t = 0.8, 0.999 at t = 0.3–0.5, 0.72 at 0.05, with floors near 0.5.
  - In 8192 dimensions a few-percent variance mismatch alone separates perfectly.
  - v2 reports per-block variance and norm ratios to size it.
  - If these ratios are far from 1, G's path marginals are not the noised endpoint law. That would matter for the posterior-map reading.
- *K_t two ways.* Ranks agree: Spearman 0.86–0.91 across weekday pairs at every t ≤ 0.9.
  - Magnitudes agree where the probe is valid: 18.8 vs 15.8 nats at t = 0.8; 3.2 vs 5.7 at 0.9.
  - Below that, Girsanov keeps growing (3,092 at t = 0.05) while the probe log-ratio saturates (78).
  - The Girsanov quadrature used only the 11 probe levels, so K(0.95) = 0. v2 uses a dense grid.

**X2 DiffMeans.**
- *G's t = 1 conditional mean, DiffMeans cosine with data (median over pairs, blocks ≥ 1):* weekday 0.58, month 0.62, pronoun 0.55, number 0.74. Block 0 is 0.95–0.98. Norm ratios are 0.8–1.2.
- *Decoded residual-stream DiffMeans vs the LM's own:* 0.5–0.7 at mid blocks, 0.9–0.99 at early blocks for pronoun and number.
- *There is no reliability ceiling yet.* Weekday cells have about 160 rows, so data DiffMeans are noisy. v2 adds the split-half ceiling and the sampling-noise floor of the cell mean.
- ***Contrast fields are nearly translation-invariant.*** The spread ρ(t) for G is 0.02–0.08 (all blocks) and 0.04–0.19 (blocks ≥ 1), at every t, in every family.
  - The per-cell Ledoit–Wolf Gaussian null gives 1–6, and the shared-covariance null gives 0.
  - So G's within-family contrasts are close to the mean-shift (linear-representation) geometry, much closer than to a per-cell-covariance law.
  - Caveat: the per-cell null's ρ is inflated by covariance estimation noise (8192 dims, 150–5000 rows).
- *Paired-SDE edit spread is 0.1–0.6 per block,* highest for pronouns at late blocks.

**X1 counterfactual.** Gap closed, best over α or t on the eval set for every method alike:

| family (KL p′‖p) | block | VAE floor | pair-SDE | SDEdit | G-DiffMeans | resid DiffMeans | SAE |
|---|---|---|---|---|---|---|---|
| number (3.80) | 1 / 4 / 8 / 12 | .99 / .94 / .90 / .72 | .98 / .93 / .87 / .60 | .99 / .92 / .84 / .45 | .98 / .92 / .83 / .52 | .97 / .91 / .83 / .63 | .93 / .08 / .06 / .17 |
| month (0.26) | 1 / 4 / 8 / 12 | .90 / .60 / .50 / −1.3 | .89 / .60 / .38 / −1.5 | .90 / .59 / .31 / −1.4 | .90 / .58 / .36 / −1.6 | .98 / .68 / .51 / .24 | .75 / .30 / .12 / .08 |
| weekday (0.23) | 1 / 4 / 8 / 12 | .68 / .16 / −.29 / −3.2 | .69 / .16 / −.43 / −3.4 | .67 / .15 / −.47 / −3.4 | .67 / .16 / −.45 / −3.4 | .97 / .76 / .53 / .23 | .78 / .33 / .13 / .10 |

- **G's edits reach the VAE floor** at blocks 1–4 in every family. For numbers they match residual DiffMeans at blocks 1–8.
- Where the counterfactual is small (weekday, month), the floor itself is the limit. The absolute splice r̂_b = boundary_in + Σ_{l<b}(â_l + m̂_l) adds the reconstruction error of 2b decoded slots, and that error grows past the counterfactual KL from block 8.
- v2 adds the **delta splice** r_b(p) + r̂_b(edit) − r̂_b(Ψ(p)). The shared reconstruction error then cancels, which is the fair comparison with live-LM methods.

**X3 discovery.**
- ***D3 recovers both calendar cycles.***
  - The MDS order of √K^sym is exactly cyclic for weekdays (e.g. [Wed, Thu, Fri, Sat, Sun, Mon, Tue]) and months (e.g. [Nov, Dec, Jan, …, Oct]), at every t read (0.02–0.71), on all blocks and on blocks ≥ 1.
  - Circulant fit r²: weekday 0.52–0.62 against permutation p95 0.26–0.31 (p = 0.0105, the floor for 7 items); month 0.37–0.50 against p95 0.09–0.13 (p = 0.0005, the floor for 2000 permutations).
  - Llama's own residual-stream cell means (R0) give r² of 0.26–0.62 (weekday) and 0.32–0.77 (month), with month peaking at blocks 4–8.
  - The sanity cell (Monday at T0 + 1 vs T0) has K ≤ 0.03. Position shifts do not register.
- *The split-time readouts were degenerate.* Every pair split between the top two grid points (t = 0.843 and 0.999). As a result:
  - every split time is 0.843;
  - the "stability" of 0.999 and the cophenetic correlations are not meaningful.
  - The one-sided log grid from 0.02 had 2 of its 25 points above 0.8, where X4 shows commitment happens.
  - v2 uses 24 levels on [0.5, 0.999], log-spaced in 1 − u, plus 6 below. It also adds readouts that do not depend on split times: the rank correlation of log K, generator vs each null and half vs half.
- *G's K is below the per-cell Gaussian null.* The median log10 of K_gen / K_null on blocks ≥ 1 is −1.1 to −0.5 (3–13× smaller) for D1, D2 and D3, and the null quadrature checks to ≤ 2% for t ≤ 0.6.
  - The per-cell null's KL carries covariance-difference terms summed over 8192 dimensions from about 200 rows, so it is an upper bracket. v2 reports the excess over the shared-covariance null too.
  - D1 gen-vs-null cophenetic (on the degenerate split times): 0.77–0.80.
- *Data support.* D2 has only 3 of 54 cells with ≥ 200 real rows. This is expected: most (a, w) partial-evidence cells are rare, which is the extension regime. D3 has 12 of 20 cells, D1 64 of 64.
- *Block attribution.* Block 0 holds 69% of K for D3 and 36% at t = 0.3 for D1, so the headline uses blocks ≥ 1.

### DiT-B sanity v2 (12-05, `sanity_dB_v2`)
**Throughput.** The integrand runs at 4.9k rows/s on the 31-level grid (8.1M rows per half in 1,665 s). D1 at C = 64 took 79 min.

**G's fidelity: under-dispersed, nearly unbiased.**
- *X0b, gen path vs noised real.* The variance ratio (median over blocks) is 1.00 for t ≥ 0.8. It then falls to 0.95 (t = 0.6), 0.80 (0.3) and **0.69–0.72 at t = 0.02**, for the null condition and the four token conditions alike. The mean shift is ≤ 1.4% of the variance.
  - So G's samples carry about 70% of the data variance. That is why every full-latent C2ST rejects.
- *X4, path vs G's own noised endpoint.* The variance ratio is 1.000 at t = 0.98, 1.012 at 0.8, 1.05 at 0.6, peaks at **1.13 at t = 0.3**, and is 1.09 at 0.1.
  - The contraction happens mostly in the last part of sampling (t < 0.3): mid-path states are wider than the endpoints imply.
  - This is a property of DiT-B's learned velocity near t = 0, not of the sampler's form (exact Gaussian ancestral steps).
  - DiT-L should show whether it shrinks with scale.

**X4 identities.**
- *Calibrated probe.* Held-out CE is 2.54 / 2.30 / 2.02 at t = 0.98 / 0.95 / 0.92, still above log 7 = 1.95. A single fitted temperature does not fully calibrate the near-noise levels. CE is 0.49 at 0.8, 0.056 at 0.7 and ≈ 0 at t ≤ 0.6.
- *Markov defect ≤ 0 at every level* (−0.01 to −0.11 nats). The history probe never beats the current-state probe, so there is no detectable non-Markov information about Y. Power is limited by probe quality at t ≥ 0.9.
- *Martingale mean |dev|:* 0.087 (t = 0.98), 0.059, 0.036, 0.040, 0.034, 0.026 (t = 0.84), then 0.010 at 0.8 and below 0.001 after. The non-zero values sit where the probe is miscalibrated.
- *K_t two ways (median over weekday pairs), Girsanov path KL vs probe marginal-KL estimate:*

  | t | 0.98 | 0.95 | 0.92 | 0.90 | 0.87 | 0.84 | 0.80 | 0.75 |
  |---|---|---|---|---|---|---|---|---|
  | Girsanov | 0.15 | 0.95 | 2.6 | 4.2 | 7.4 | 11.8 | 19.7 | 33.6 |
  | probe | 0.22 | 0.67 | 1.8 | 2.7 | 3.9 | 5.8 | 7.8 | 9.6 |

  - The ordering Girsanov ≥ probe is the one expected (path KL ≥ marginal KL ≥ a probe estimate), and they agree within 1.5× for t ≥ 0.9.
  - Below that the probe saturates (35.6 vs 2,462 at t = 0.1).

**X2 DiffMeans.**
- *Reliability is not the issue.* G-vs-data DiffMeans cosine (median over pairs, blocks ≥ 1) against the data split-half ceiling: weekday 0.58 / 0.97, month 0.62 / 0.99, pronoun 0.55 / 0.99, number 0.74 / 1.00.
- *G's cell means are biased.* The per-dim error of the t = 1 conditional mean is 0.07–0.17 against a cell-mean sampling floor of 0.0002–0.0035. G's t = 1 conditional mean is a biased estimate of the data cell mean, by 50–500× the noise floor.
- *Open question:* is the bias in the t = 1 velocity (the formula z − v(z, 1)) or in G's law? The diagnostic is to compare G's SDE sample means with the data means, which is cheap. Add it for DiT-L.
- Contrast-field linearity (ρ) is as in v1.

**X1 counterfactual, absolute vs delta splice** (gap closed, best α/t, abs/delta):

| family | block | VAE floor | G-DiffMeans | data DiffMeans | pair-SDE | resid DiffMeans | SAE |
|---|---|---|---|---|---|---|---|
| weekday | 1 / 4 / 8 / 12 | .68/.51, .16/.27, −.29/.39, −3.2/.32 | .67/.63, .16/.39, −.45/.30, −3.4/.09 | .68/.63, .14/.38, −.43/.23, −3.4/.06 | .69/.46, .16/.23, −.43/.24, −3.4/.08 | .97, .76, .53, .23 | .78, .33, .13, .10 |
| month | 1 / 4 / 8 / 12 | .90/.74, .60/.36, .50/.47, −1.3/.51 | .90/.84, .58/.46, .36/.40, −1.6/.12 | .90/.82, .56/.42, .31/.30, −1.5/.08 | .89/.67, .60/.32, .38/.31, −1.5/.19 | .98, .68, .51, .24 | .75, .30, .12, .08 |
| pronoun | 1 / 4 / 8 / 12 | .96/.97, .49/.21, .46/.33, −.32/.28 | .95/.95, .50/.28, .23/.21, −.65/.04 | .96/.96, .51/.32, .25/.22, −.65/.00 | .94/.94, .34/.13, .23/.09, −.65/.02 | .97, .56, .24, .03 | .27, .03, .03, .03 |
| number | 1 / 4 / 8 / 12 | .99/.96, .94/.75, .90/.80, .72/.68 | .98/.98, .92/.87, .83/.79, .52/.58 | .98/.98, .92/.88, .83/.80, .52/.58 | .98/.94, .93/.68, .87/.69, .60/.55 | .97, .91, .83, .63 | .93, .08, .06, .17 |

- The delta splice removes the deep-block collapse: weekday block-12 floor goes from −3.2 to 0.32, month from −1.3 to 0.51. At shallow blocks it is weaker than the absolute splice, because the decoded difference under-shoots the true difference. **Neither splice dominates.** Per block, the floor is the larger of the two.
- **G-DiffMeans ≈ data DiffMeans** at every block and family, under either splice. G's t = 1 contrast is as good an edit direction as the data's, despite the cosine of 0.55–0.74. That bias does not carry over into edit efficacy.
- **Live residual DiffMeans is the strongest method for small counterfactuals** (weekday, month). For numbers, G-DiffMeans matches it at blocks 1–8 (0.98 / 0.87 / 0.79 vs 0.97 / 0.91 / 0.83).
- At block 12 under the delta splice, every latent edit stays well below the latent floor (0.04–0.19 vs 0.28–0.68).
- Read: **the VAE, not G, limits latent steering.** G's directions match the data's wherever the latent carries the counterfactual.

**X3 discovery.**
- *Split times are informative on the dense grid.* D1, blocks ≥ 1, δ = 10: split times range 0.66–0.94, median 0.91. With δ = 1: 0.88–0.98. The hierarchy sits in a narrow band, t ∈ [0.85, 0.95].
- *Half-vs-half stability* (rank correlation of log K): ≥ 0.997 at every t ≥ 0.3 in all three studies.
  - The halves share G, so this measures Monte-Carlo noise only. **n = 128 samples per cell is ample.**
  - Model-level stability needs a second G (DiT-L vs DiT-B).
- **(a) Agreement with the data Gaussian geometry (D1, 64 cells, 2,016 pairs).** Rank correlation of log K, gen vs null:
  - per-cell Ledoit–Wolf null: 0.63 at t = 0.3, 0.84 at 0.71, **0.95–0.96 for t ≥ 0.87**;
  - shared-covariance null: 0.86–0.95;
  - D3: 0.90–0.95.
  - Gen-vs-null cophenetic correlation: D1 0.91–0.95, D3 0.83–0.96.
- *Magnitudes.* G's K is a near-constant 10^−0.2 ≈ **0.6× the shared-null KL** at all t (D1 and D3), and 0.1–0.6× the per-cell null.
  - This fits X2's DiffMeans norm ratios of 0.8–1.0: G's cell contrasts are about 15–20% shorter than the data's.
  - So **no excess over the null**. G reproduces the data's Gaussian pair geometry at rank level, slightly contracted.
  - Discovery claims live in the 4–5% of rank structure where G departs from the data Gaussian, and in cells the data cannot fit (D2). They have to be shown as checkable structure, not as excess.
- **D2 senses (54 cells).**
  - *Head word first.* Every within-word pair splits later than every across-word pair: within median 0.78, max 0.89; across median 0.92, min 0.89.
  - *Within words, contexts group by the reading they imply:*
    - match: ' not'↔'’t' (0.33) and ' to'↔' can' (0.59), the verb readings, vs ' the'↔' a' (0.71), the noun readings;
    - spring: ' early'↔' late' (0.39), the season sense;
    - bank: ' central'↔' investment' (0.72), the financial sense;
    - right: '’s'↔"'s" (0.30) with ' his' next (0.59);
    - bat: ' devastated' / ' broken' / ' blue' together (0.60–0.61).
  - *But it is partly the context token itself.* For contexts shared by two head words, the within-word split-time rankings correlate 0.2–0.9 across head words (median 0.58, only 4–5 shared contexts). So part of the within-word structure is the similarity of the context tokens, not of the sense.
  - The null covers only 3 of 54 cells, so its "agreement 1.0" is vacuous.
  - **D2 needs a redesign for DiT-L:** curated sense-diagnostic contexts (e.g. "river"/"muddy" vs "investment"/"central" bank) with sense labels fixed in advance, a context-only control (the same contexts before a neutral head), and Llama's own R0 similarity of the same cells.
- **D3 cycles, on the dense grid.**
  - *Weekdays:* exactly cyclic MDS order at every t from 0.02 to 0.998, on all blocks and on blocks ≥ 1. r² 0.52–0.62; p = 0.0105, the floor for 7 items.
  - *Months on all blocks:* cyclic at t ≤ 0.71. Near the noise end (0.87–0.998) the order is cyclic except that January and February swap. r² 0.23–0.42, p = 0.0005.
  - *Months on blocks ≥ 1:* not cyclic for t ≥ 0.87 (scrambled order, r² 0.17–0.24, though still above the permutation null). Cyclic by t ≤ 0.71 (r² 0.35–0.50).
  - Read: **the weekday cycle is present from the noise end; the month cycle in blocks ≥ 1 forms as t falls through about 0.8.** This is the kind of commitment ordering the framework predicts. It is provisional on DiT-B.

**DiT-L sizing.** The D1 integrand is separable by the source cell i: for each i, the samples of cell i are scored against every v_j. So D1 can shard over i across GPUs (`--row-shard k/K`, not yet written). At C = 128, n = 128, 31 levels it costs 65M rows: 3.7 h at DiT-B's rate, more for DiT-L. Four shards at 72G each fit easily.

### v2 changes (12-04)
- **X1:** delta splice `<name>|d` for every latent method.
- **X3:** two-sided u-grid (`empirical.u_grid_two_sided`), log-K rank agreement (gen vs per-cell null, gen vs shared null, half vs half), excess over the shared null.
- **X4:**
  - the probe has early stopping and a fitted temperature;
  - levels are dense in [0.7, 0.98], with 2048 paths;
  - the Girsanov K uses the dense grid;
  - per-block moment ratios sit next to the C2ST.
- **X0b:** per-block moment ratios (`push2.moment_gap`) next to the C2ST.
- **X2:** split-half reliability ceiling (Spearman–Brown) for the DiffMeans cosine, and the sampling-noise floor of the data cell mean.
