# Steering with the DiT-B prior: nudges, manifold paths, AxBench-mini (rev 2, 2026-12-04)

## Context
DiT-B `dit_B_plain` @60,476 (EMA) over VAE `vae_v3_rtx` is the working model until DiT-L lands. What we know about fidelity: a VAE round trip at block 7 costs 0.081 nats of ΔCE and a DiT round trip 0.15; a full-stack DiT costs 3.55 nats, and the null-condition DiT about 9 (`llama1b_eval_plan_1202.md` §7). There is no steering, DiffMean or AxBench code yet. The GPT-2 `concepts/` code (weekday/month circles, concept fields) is a design reference only.

The goal is steering in the spirit of GLP (arXiv 2602.06964), using what GLP does not have:
1. **Text conditioning.** Our DiT samples p(z₁..₁₆ | x≤T), the joint 16-block trace at position T given its window.
2. **Block scope.** We can steer one block, a set of blocks, a prefix chain, or the whole stack.
3. **Measured on-manifoldness.** Every steered trace is scored under the conditional prior.

Scott's rev-2 steer: the main mode is a **small nudge of varying strength, added to the live activation**, like SAE feature steering. Whole-trace substitution is only a control.

**Related work:**
- GLP is unconditional. It applies SDEdit at t=0.5 with 20 Euler steps and fires a forward hook at every decode step. It never ran AxBench.
- AxBench uses Concept500 with 5+5 Alpaca instructions per concept, a 14-value factor grid, 128-token generations, and a gpt-4o-mini judge that scores concept, instruction and fluency on 0–2 each, combined by harmonic mean. On Gemma-2B L20: Prompt 0.731, DiffMean 0.178, SAE 0.151.
- **Goodfire manifold steering** (Wurgaft et al., arXiv 2605.05115): PCA-64 of Llama-3.1-8B L28 activations, concept centroids (weekdays, months, letters, ages), and cubic splines through the centroids. The path π_m(t)=s((1−t)u₀+t·u₁) runs in the spline chart. Its outputs follow the behaviour manifold (geodesic correlation r=0.99 for weekdays vs 0.89 for linear; for months, 0.89 vs 0.53).
- Anthropic's "When Models Manipulate Manifolds" (linebreaks, 2025) supplies the geometry: curved count manifolds read out by pairs of features. It gives no steering method.
- Related: Curveball (kernel PCA, 2603.09313), Riemannian-manifold steering (pullback Hellinger metric, 2605.24942), and the Marbut LW replication (steering from the natural state's projection onto the spline).
- Our angle: replace the hand-fit spline with the **learned conditional prior**. The chart is the flow's noise space, and the endpoints come from counterfactual text rather than labelled centroids.

## Design space (three axes)

### Axis A: how the DiT's information enters (the "nudge family")
The write at every block l in scope is **a_l, m_l += α·δ_l**. Only S0 overwrites the activations.
- **S0 substitute** (control only): overwrite with decoded DiT writes. Same as `fidelity.py`.
- **S1 contrast nudge**: δ = D(x′) − D(x), where D is the decoded writes of a DiT sample. The two samples share **common noise** (same ε and Euler path), so most generator error cancels. δ is contextual and per position. α is the strength.
- **S2 tangent nudge** (SAE-like, no sampling): encode the live chunk to z, noise it lightly to t_s, and take the concept field Δz = −t_s·(v(z_t|x′) − v(z_t|x)). This is the x̂₀ difference. Push it through the VAE decoder with a JVP: δ = J_dec(z)·Δz. That gives a state-dependent "decoder direction" for two DiT evals and one JVP, with no ODE. t_s sets the scale of locality.
- **S3 amortized direction**: the constant vector E_T[δ_T] from S1 or S2, averaged over a fit set. It is a DiT-derived DiffMean. **S1/S2 vs S3** tests directly whether contextuality matters, which is §5 of the concept-algebra framework: "is a concept a constant vector?"
- **S4 path steering**: deterministic ODE inversion of the live latent and the counterfactual latent to noise level t*. Interpolate in the noise chart (u = (1−s)u₀ + s·u₁), then integrate back to 0 and splice. This is Goodfire's π_m with the flow's noise space as the chart, and s is the strength. A variant iterates S2 nudges with a small re-projection step (partial denoise at small t) between them.

### Axis B: block scope
`B_L` (one block; default L=7, the GLP layer), `S={…}` (a set of blocks), `P_L` (prefix chain 0..L), `Full` (all 16).

### Axis C: the counterfactual window x′
- (i) instruction: "(Talk about ⟨concept⟩.)" prepended to x;
- (ii) exemplar: one Concept500 positive text prepended to x;
- (iii) **token edit** (manifold tasks): swap one value token, e.g. "Monday"→"Wednesday", in place.

Baselines: `prompt` (AxBench's strongest), `diffmean` (residual r_{L+1}, plus a per-block m_l version for multi-block scopes), and `diffmean+proj[null|cond]` (GLP analogue: add the vector, then inpaint the block-L latent with the other 15 clamped, using per-token t). On the manifold testbed only: a Goodfire spline reimplementation (PCA-64 plus splines over centroids at r_{L+1}).

## Testbeds

### T1, manifold tasks (cheap, judge-free; run first)
- Tasks: weekday and month arithmetic in the Goodfire/Engels style ("Two days after Monday is"), on Llama-1B-Instruct.
- Prompts are padded so that steered positions are ≥32 (a few-shot prefix or the default system header), because our DiT never saw positions below 32.
- Metrics: the behaviour trajectory along the strength path, compared with the behaviour manifold (Hellinger-space splines of output centroids); the Bhattacharyya energy E_BC; target-hit rate; geodesic-vs-behaviour correlation. Methods: linear, Goodfire spline, S1, S2, S4.
- This is where "on-manifold" is easiest to show, so it comes first.

### T2, AxBench-mini
- 20 Concept500 concepts (text genre), 5+5 Alpaca instructions, factor grid pruned after T1/G2, 128 tokens, gpt-4o-mini judge with the AxBench templates verbatim, harmonic mean, factor chosen on split A and reported on split B.
- Methods: `prompt`, `diffmean`, `diffmean+proj`, S1[i, ii], S2[i, ii], S3, each at B_7, the best S, and `Full`.

### On-manifold measures (every condition, both testbeds)
1. **Prior excess loss.** Encode the post-intervention live trace, including the blocks after L that Llama recomputes. Score its flow-matching loss at a fixed t-grid and fixed ε under the DiT conditioned on x (and on null). Report it as a z-score against clean traces.
2. **Downstream VAE consistency** for blocks after L: round-trip error and KL(q‖N(0,I)).
3. **FD** of the standardized residual at L+1 and at {11, 15} against clean, via `ldm/metrics.py`; comparable with GLP Table 1.
4. **Teacher PPL** of the generations.

The claim to test: **at a matched effect (concept score or target-hit rate), the nudges give lower excess loss and FD than linear/DiffMean, and higher fluency.**

## Implementation
New package `specdec_af/steering/` (Llama family only):
- `hooks.py`: `SteerHook`, block pre/post-hooks that add (or, for S0, overwrite) `r_in + a′ + m′` for a block set and a position mask. It must be **KV-cache compatible**: each decode step is a length-1 forward at T. It keeps a no-cache parity path. It reuses the hook pattern and `_splice` arithmetic from `analysis/fidelity.py:444-477, 660-671`, plus `_blocks` from `substitution.py:137-166`.
- `sources.py`: `DiffMean`, `ProjectInpaint`, `ContrastNudge` (S1), `TangentNudge` (S2, `torch.func.jvp` through `TraceVAE.decode`), `Amortized` (S3) and `PathSteer` (S4). DiT and VAE access goes through `fidelity.DiTHandle`, `LatentInterface` (`ldm/dit.py:374-409`), `training/checkpoint.load_vae_checkpoint` and `train_ldm.load_ldm_checkpoint`. The x′ windows are built with the `ldm/data.py:246-252` window code.
- `manifold.py`: excess-loss scorer, downstream VAE stats, FD wrapper, and Hellinger behaviour manifold / E_BC.
- `spline_baseline.py`: Goodfire reimplementation (PCA-64, centroid cubic splines, `scipy.interpolate`).
- `tasks.py`: T1 prompt sets (weekday, month) and T2 `axbench_mini` (loads `pyvene/axbench-concept500` and Alpaca-Eval, applies the chat template, writes `generations.jsonl`).
- `judge.py`: **runs on the laptop.** It uses the AxBench templates with gpt-4o-mini and selects the factor; statistics use `analysis/stats.cluster_bootstrap` with concepts as clusters.

Edits to `specdec_af/ldm/flow.py`:
- `noise_to(z0, t0, eps)`;
- `partial_denoise(model, z_t, t0, steps, per_token_t=None, clamp_mask=None, v_fn=None)` (SDEdit/inpaint);
- `invert(model, z0, t_star, steps, cond)` (forward ODE from 0 to t*, for S4).

`euler_sample` is left unchanged. `dit.py` (already modified in the working tree) is touched only if a passthrough turns out to be necessary.

Also new:
- `scripts/aicr/steer.sbatch` and `submit_steer.sh`: rtx-batch, 1 GPU, 4 CPU, 32–48G, staged fit → gen → manifold; modelled on `eval_fidelity.sbatch`.
- Running notebook `steering_plan_1204.md` at the repo root.
- `tests/test_steering.py` on the random 2-layer Llama with the `IdentityVAE`/`_FakeLDM` stubs (`tests/test_fidelity.py:34-118`).

## Gates (no cluster run without Scott's go)
- **G0, laptop unit tests:**
  - α=0, x′=x, t_s→0 and s=0 each give bit-identical logits;
  - KV-cache and no-cache runs match;
  - the inpaint clamp holds;
  - with common noise, δ≡0 when x′=x;
  - the S2 JVP matches a finite difference;
  - `invert` followed by `euler` round-trips within tolerance;
  - the hook touches only the masked positions.
- **G1, distribution check (1 rtx job):**
  - DiT B_7/P_7 `@all` ΔCE on chat-formatted Alpaca prompts and responses, and on the padded T1 prompts, against the in-distribution 0.15;
  - ‖δ‖ for x′ forms (i)/(ii)/(iii) against a shuffled-concept x′ (does the conditioner respond at all?);
  - a plain-text fallback format if the chat format is far out of distribution.
- **G2, T1 manifold tasks:** all methods on weekdays and months; pick L, t_s, t*, and the α grid.
- **G3, T2 AxBench-mini** at 20 concepts. Then rerun G2 and G3 with DiT-L, changing only the checkpoint.

**Out of scope for now** (noted in the notebook):
- pullback-metric geodesics through the VAE decoder (Riemannian steering);
- CFG-guided full resampling;
- steering prompt positions;
- generation past T=255;
- the persona and SAE-feature suites from GLP.

## Verification
- `SPECDEC_FAMILY=llama32_1b pytest tests/test_steering.py tests/test_fidelity.py` covers G0.
- G1 numbers are logged in `steering_plan_1204.md` before G2 is unlocked.
- On T1, the Goodfire-spline reimplementation should reproduce the qualitative result "manifold tracks behaviour better than linear" before our methods are compared against it.
- On T2, the judge is rescored twice on 20 generations to measure its noise. The `prompt` and `diffmean` scores should be on the same order as AxBench's (≈0.7 and ≈0.2).

---

## Decisions (Scott, 2026-12-04)
- x′ forms: both instruction and exemplar, plus token edits; steering at one block, at block sets, or across the whole stack.
- Judge: gpt-4o-mini, with AxBench's templates verbatim.
- First AxBench run: about 20 concepts.
- The default is a small additive nudge at varying strength (SAE-like). Substitution is only a control.
- **Only the canonical g* SDE sampler is used (`flow.ancestral_sample`), never the Euler ODE.** Consequences:
  - Paired draws tie both the starting noise and the per-step noise (`tie=`), and they are also shared across the rows of the strength grid.
  - S4 path steering uses forward noising with a shared ε followed by partial SDE denoising, not ODE inversion.
  - Projection/inpainting is a partial SDE denoise from t₀, with the clamped blocks held at t=0.

## Implementation as built (12-04)
- `specdec_af/ldm/flow.py` gains three changes:
  - a `tie=` argument on `ancestral_sample` (common per-step noise across groups);
  - `noise_to` and `partial_ancestral` (SDEdit with the SDE);
  - `clamped_velocity` (inpainting with per-token t=0).
  - `euler_sample` and the default behaviour are unchanged.
- `specdec_af/steering/`:
  - `hooks.py`: `SteerHooks` adds the nudges (da, dm) at the **o_proj / down_proj outputs**, so the model recomputes everything downstream; `generate` (KV cache, plus a probe pass and cache crop for sources that need the live trace) and `teacher_forced`.
  - `prior.py`: `DiTPrior` (VAE + EMA DiT; full-window conditions, the null condition, SDE pairs/SDEdit with tied noise, FM-loss scorer).
  - `sources.py`: `Constant`, `Contrast` (S1), `Tangent` (S2, JVP through the VAE decoder), `PathSteer` (S4), `ProjectInpaint` (GLP analogue; `ref=live|paired`), `Substitute` (S0); `Counterfactual` (insert or replace).
  - `fit.py`: DiffMean (response tokens; residual for one block, MLP-write for several; unit × mean ‖r‖), `amortize` (S3).
  - `manifold.py`: `ManifoldRecorder` (posterior mean, VAE round-trip relative error and rate per block, residuals), `prior_loss` (fixed t-grid {.1,.3,.5,.7,.9}, ε keyed by position), z-scores, standardized FD.
  - `axbench_mini.py`: the generation driver. `judge.py` runs on the laptop: gpt-4o-mini, factor selection on split A, report on B, concept-cluster CIs, manifold measures at the chosen factor.
- `scripts/steering/prep_axbench_mini.py` (laptop; data at `outputs/steer/axbench_mini`, 20 text concepts, 216 shared negatives, 699 Alpaca-Eval instructions of at most 60 tokens). `scripts/steering/build_chat_set.py` (G1 set).
- `scripts/aicr/steer.sbatch` + `submit_steer.sh` (stages smoke, clean, g1, gen).
- Tests: `tests/test_steering.py`, 17 passing (G0).

**Deviations from AxBench (also stated in `axbench_mini.py`):**
- the steering prompt is a fixed template, where AxBench used a per-concept prompt written by gpt-4o-mini;
- DiffMean strength is in units of the mean residual norm, where AxBench scales by max activation;
- the Concept500 texts were written for Gemma, but the activations are Llama-1B-Instruct's.

**Prior-loss caveat for `prompt`:** the steered methods are scored under p(z | x), x being the real prompt. The `prompt` baseline is scored under its own window, which includes the steering text.

## Log
- **12-04 G0:** 17/17 unit tests pass on the random 2-layer Llama with a fake prior:
  - α=0 and x′=x give bit-identical outputs;
  - KV-cache generation matches teacher forcing;
  - writes stay in their columns;
  - the JVP matches a finite difference;
  - tied noise makes Δ≡0;
  - the inpainting clamp holds;
  - path and projection give 0 at s=0 or α=0.
- `tests/test_ldm_llama.py` has 3 errors (a GPT-2 fixture under the Llama family). They are present without these changes too (checked against a stash).
- **Overlap:** the concept-algebra push-2 session (`specdec_af/concepts/edits.py`, `scripts/concepts/x1_counterfactual.py`, `x2_diffmeans.py`) already does exact-logit weekday/month counterfactual edits at one position with paired SDE. T1 should reuse its swap families and ground truth rather than reimplement them.
- **12-04 laptop smoke** (CPU, real Llama-1B-Instruct, no DiT; concept 0 "rental services", instruction 0, 24 tokens, T=1.0):
  - the plumbing runs end to end;
  - DiffMean@B7 teacher NLL is 0.37 at α=0, 3.24 at α=0.5 (topic drift begins: "Seneca"), and 9.42 at α=1.0 (word salad). S{3,7,11} behaves the same way.
  - Changes made: the default `grid_rel` is now 0.05–0.8; sampling now uses one generator per row with the same seed, so α=0 rows reproduce the clean run (common random numbers). This is tested; 18/18 pass.
- **12-04 AICR launch:**
  - Synced to `~/SDAF` (rsync of the steering files only; `COMMIT` is still `516ea2e`; `COMMIT_NOTE_steering` lists the untracked additions). The md5 sums of `flow.py` and `hooks.py` were checked.
  - Data: `/scratch/biggs_s_neu/specdec_af_llama/steer/axbench_mini`.
  - Submitted: smoke `2058407`; clean `2058408` → g1 `2058409` (afterok). All run on rtx-batch with 1 GPU, 4 CPU and 32G.
  - Outputs: `$SDAF_OUT/steer/axb_1204/{smoke,clean,g1}`.
- **12-04 sampler audit** (Scott asked):
  - In `specdec_af/steering/`, the only sampler calls are `prior.py:129,136` (`ancestral_sample`) and `:152` (`partial_ancestral` → `ancestral_sample`). There is no `euler_sample` or `LatentLDM.sample`.
  - The deployed AICR copies are md5-identical. The g1 stage passes `--dit-sampler sde`.
  - New test `test_only_sde_sampler_is_used`: the ODE entry points raise, and Contrast, Substitute, PathSteer and ProjectInpaint each take stochastic ancestral steps. 19/19 pass.
  - Not samplers by design: `Tangent` (two velocity evaluations at a forward-noised live state) and `manifold.prior_loss` (flow-matching scoring).
- **12-04 AICR smoke `2058407`:** COMPLETED in 2:41 (concept 0, instruction 0, 32 tokens, 50 SDE steps). Per call with 3 rows:

  | method | time |
  |---|---|
  | diffmean | 1.2 s |
  | contrast (B7 or F) | ~15 s |
  | proj | 12–15 s |
  | path | 26 s |
  | tangent | 2–3 s |

  - α=0 rows equal clean exactly for every additive method.
  - **`proj_x` / `proj_null` give identical output at every α.** The projection (`ref=live`) erases the DiffMean edit entirely; the result is a pure SDEdit of block 7 (teacher NLL 0.80 vs 0.81 clean). Hypothesis: the trace VAE infers `mlp_proj_out` from the other slots of the chunk (gate/up determine it), so a one-slot edit is off-manifold within the chunk and gets denoised away. Fix to discuss: apply the vector to the live forward, then project the downstream blocks that already reflect it, instead of editing one slot.
  - **`tangent` (t_s=0.2) is identical to clean even at α=4**, at B7 and at F, so the write is tiny.
  - **`contrast@B7` is weak** at α≤4 (the text moves slightly, no concept, NLL 0.62–0.66).
  - **`contrast@F` α=4** moves off topic ("parking garages", loosely rental-related) at NLL 5.1.
  - `path@B7` changes the wording without bringing in the concept.
  - `sub_instr@B7` costs NLL 3.56.
  - The prior loss barely moves (0.79–0.87) except for DiffMean word salad (1.03), so it is not yet a sensitive on-manifold score.
  - Added: a `delta_rel` diagnostic per row (Σ_l ‖δ_l‖ / mean ‖r_l‖) and stage `smoke2` (`2058446`): tangent at t_s ∈ {0.3, 0.6, 0.9} with α up to 256, contrast up to 32 at B7, F and P7, and path s up to 4.
- **12-04 smoke2 `2058446`** (17 min; concepts 0–1, instructions 0–1, 48 tokens). Columns:
  - drel = Σ_l ‖δ_l‖ / mean ‖r_l‖, averaged over rows;
  - nll = teacher NLL of the text under the unsteered prompt. It also rises for on-concept text, so it is not a fluency measure;
  - prior loss: clean 0.875–0.880.

  | method | α | drel | nll | prior loss | sample (concept 0 "rental services and equipment") |
  |---|---|---|---|---|---|
  | diffmean@B7 | 0.2 / 0.5 | 0.2 / 0.5 | 2.8 / 5.5 | 0.88 / 0.91 | drifting / "Realistic tomb decorations tail…" |
  | contrast_instr@B7 | 16 / 32 | 0.42 / 0.89 | 1.3 / 4.4 | 0.92 / 0.98 | no concept / degrading |
  | contrast_instr@F | 4 / 8 | 1.4 / 2.9 | 4.7 / 6.5 | 0.85 / 0.94 | "project areas include parking garages" / "records for equipment jobs" |
  | **tangent_instr@F, t_s=0.9** | **4** | **1.11** | 1.84 | **0.883** | **"You're interested in the equipment mentioned in The Twelve Caesars…"** |
  | tangent_instr@F, t_s=0.9 | 16 | 3.8 | 8.1 | 1.03 | "Customer support services include equipment services…" |
  | tangent t_s=0.3 / 0.6 @F | 16 | 0.68 / 1.9 | 0.95 / 1.7 | 0.91 / 0.96 | off-topic paraphrase; no concept |
  | path_instr@F | 0.5 / 1 | 1.4 / 2.8 | 2.9 / 8.3 | 0.85 / 0.88 | breaks fast |

  - **Single blocks tolerate little.** At B7 every method garbles once drel is above about 0.3–0.5, before the concept appears.
  - **Whole-stack DiT nudges tolerate a total write of 1–3× the residual norm** and still bring in the concept fluently.
  - **The tangent works only near t_s → 1.** At t_s=1 the tangent is −(v(z|x′) − v(z|x)) = E_G[Z|x′] − E_G[Z|x], a state-independent conditional-mean contrast (the "G DiffMeans" of concept push 2), pushed through the decoder Jacobian at the live state. At low t_s the DiT trusts x_t and the field vanishes.
  - **The prior loss tracks this qualitatively:** about unchanged (0.883) for the fluent on-concept tangent@F, versus 0.91 for diffmean@B7 at α=0.5 (garbled). This needs z-scores and many rows before it is a claim.
  - **Missing comparison:** `diffmean@F` (per-block MLP-write DiffMean). The fair matched-drel comparison against the whole-stack DiT nudges needs it.
- **12-04 Scott:**
  - **G3 is on hold until DiT-L is done**, to avoid spending GPU time on a prototype.
  - Intended DiT method: generate activations, extract the residual from them, weight it, and add it to the original residual at the target block. Our `contrast@B7` did *not* do this: it added only block 7's own write difference δa_7+δm_7, not the residual difference r̂_8(x′) − r̂_8(x) = Σ_{l≤7}(δa_l+δm_l). That explains why it was weak at B7. To add: a residual-injection mode (one write at the target block's output: α·[r̂_{b}(z_cf) − r̂_{b}(z_x)], common noise, r̂ from the decoded trace as in `concepts/lm.resid_from_record`).
- **12-04 G1 `2058409`** (43 min, SDE sampler, 50 steps, 200 sequences each, p ≥ 32, `@all`). ΔCE in nats, KL(P‖Q) in brackets:

  | condition | chat_alpaca | val (in-distribution) | ratio |
  |---|---|---|---|
  | vae.B7 | 0.169 (0.20) | 0.070 (0.10) | 2.4× |
  | dit.B7 | 0.256 (0.31) | 0.123 (0.17) | 2.1× |
  | dit_null.B7 | 0.399 (0.46) | 0.266 (0.33) | 1.5× |
  | vae.P7 | 4.54 | 3.01 | 1.5× |
  | dit.P7 | 2.80 | 1.61 | 1.7× |
  | vae.B15 | 0.338 | 0.345 | 1.0× |
  | dit.B15 | 0.546 | 0.496 | 1.1× |

  Clean CE is 1.34 (chat: the model's own responses) vs 2.91 (val). Reading:
  - Chat format is **moderately out of distribution at mid blocks, about 2× the round-trip cost, and not out of distribution at B15**.
  - **The VAE degrades as much as the DiT** (2.4× vs 2.1×), so the encoder/decoder is the weaker link on chat text.
  - The conditioner still helps on chat text: dit − dit_null is −0.14 nats on chat and −0.14 on val.
  - Decision under the plan's rule: keep the chat format, no plain-text fallback. It is a caveat for the write-up.
  - Note: the chat set's positions ≥ 32 include template and instruction tokens as well as response tokens.

## Gear 2: DiT-L (12-05)

**Scott's decisions (12-05):**
- The SDE sampler always runs 20 steps, as in GLP, for every DiT-L run (DiT-B runs above used 50).
- G3 runs only on DiT-L.
- The steering files are committed to main before the runs.
- Plan: `~/.claude/plans/fancy-zooming-flame.md`.

**Code changes (laptop, 25/25 tests):**

1. **Residual injection** (`inject="resid"`, method names `rcontrast_*@B<L>` / `rtangent_*@B<L>`). It adds one write at the output of block L: α·[r̂_{L+1}(z_cf) − r̂_{L+1}(z_x)] = α·Σ_{l≤L}(δa_l+δm_l). This is Scott's recipe. boundary_in cancels out because the token embedding is the same in both runs. The per-block-write modes stay as the "spread" variants (`contrast@F`, `tangent@F`).
2. **`ProjectConsequence` (`projc_{x,null}@B<L>`)** replaces the GLP analogue that erased the edit.
   - Mechanism:
     1. The probe forward applies the DiffMean write α·v at L through a new `probe_writes` hook, so blocks after L are Llama's consistent recompute.
     2. We encode the full steered trace and the unsteered trace.
     3. Both are SDE-denoised jointly over all 16 blocks from t₀ (common noise, no clamp).
     4. The write is r̂_{L+1}(proj_steered) − r̂_{L+1}(proj_unsteered) at L.
   - Diagnostic `dmu_rel`: ‖μ_steered − μ_live‖ / ‖μ_live‖ per block, measured before denoising. It separates "the encoder ignores the edit" from "the denoiser erases it".
3. **`diffmean@F`** (per-block MLP-write DiffMean) joins the method set as the matched whole-stack baseline.
4. **Tangent t_s = 1.0** is allowed: the conditional-mean contrast E[Z|x′] − E[Z|x] (two DiT evaluations per token, no sampling).
5. **Plumbing:**
   - `--grid method=…`, and `--grid-file` taking JSON {method: alphas}.
   - `steer.sbatch` defaults: DiT-L `dit_L_plain/checkpoints/final.pt`, `STEPS=20`, 48G.
   - New stages: `smoke3` (2 concepts × 2 instructions, every G3 method on the grids in `scripts/steering/grids_smoke3.json`, tangent at t_s 1.0 and 0.9); `g1` (now writes to `g1_L` and reuses the existing chat_alpaca set).
   - `submit_steer.sh g3 GRID_FILE [T_S] [TIME]` submits 20 one-GPU jobs: 4 concept quarters × method groups A (clean, prompt, diffmean@B7/F), B (projc), C (rcontrast), D (contrast@F) and E (rtangent@B7, tangent@F). `judge.py` merges the `generations.jsonl` files.

**Run order (each after Scott's go):** G1-L → smoke3-L, which sets `--time`, the G3 grids (from drel) and t_s → G3 → judge.
