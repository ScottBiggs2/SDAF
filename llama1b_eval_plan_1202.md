# Llama-1B VAE + DiT-B evaluation plan and notebook (2026-12-02)


Deliverable of this planning phase: this document, saved to the repo root as **`llama1b_eval_plan_1202.md`**. It also serves as the running notebook for the eval push, updated at each stage. Nothing runs on a cluster until Scott says go.

## Context

The trace VAE `vae_v3_rtx` is final: step 519,317, in-flight top-1 0.5285. DiT-B `dit_B_plain` is paused at step 60,476 and is the frozen working model. Both have smoke-level evals only; no real eval has run (`llama1b_artifact_ledger.md`). The existing eval suite was built for GPT-2 and grew piecemeal: `substitution.py`, `evaluate.py`, `evaluate_ldm.py`, `glp_compare.py` and `benchmarks.py`. It mixes three different teachers, scores about 78 sequences with iid CIs, and has no all-position splice at an arbitrary block, no prefix-chain curve, no OOD wiring, and no free-running decoding alignment. The goal is one focused, statistically sound suite that gives functional (LM-behaviour) and data-level (activation and latent) quality measures for both models. Each measure is taken at single blocks, along compounding chains, and under wholesale substitution.

---

## 1. My understanding of the system (verified in code)

**Trace.** One position of the Llama-3.2-1B-Instruct trace is `[16 blocks, 31,744]`. Each block chunk has 9 slots (`specdec_af/models/family.py:65-79`, `chunk_index.py:42-97`):

| slot | width | notes |
|---|---|---|
| `boundary_in` | 2048 | `embed_tokens` output; non-zero only at block 0 |
| `ln_1_out` | 2048 | |
| `qkv_out` | 3072 | q 2048 ‖ k 512 ‖ v 512, before RoPE |
| `attn_proj_out` (o_proj) | 2048 | a_l |
| `ln_2_out` | 2048 | |
| `gate_out` | 8192 | |
| `up_out` | 8192 | |
| `mlp_proj_out` (down_proj) | 2048 | m_l |
| `boundary_out` | 2048 | final-norm output; non-zero only at block 15 |

The residual stream itself is not stored. It follows exactly as r_{l+1} = r_l + a_l + m_l.

**VAE.**
- One latent of d=512 per (position, block) item, so 8,192 dims per position.
- The encoder takes the ChunkNorm-standardized chunk and is not told the block.
- The decoder is block-conditioned (embedding + FiLM) and emits raw activations ("option D"); ChunkNorm is never inverted (`models/vae.py`, `models/chunk_norm.py`).

**DiT.**
- Generates the 16 block latents of one position jointly, as `[16, 512]` standardized by `LatentInterface`.
- Conditioned on the window x_{≤T}, which includes the token at T. The conditioner is the frozen Instruct embeddings plus layers 0-1 fine-tuned and run bidirectionally, with cross-attention into the DiT.
- Rectified flow, Euler ODE, 50 steps, EMA weights, no CFG by default. The target is the VAE posterior mean μ (`ldm/dit.py`, `ldm/flow.py`, `ldm/prefix_block.py`, `ldm/data.py`).
- There is no cross-position coherence model: each position is sampled independently given its prefix.

**Data geometry.**
- Windows are 256 tokens with BOS (128000) first. The corpus is FineWeb-Edu + OWT with no chat template.
- Traced positions are p ∈ [32, 255], excluding BOS; positions 0-31 are out of distribution for both models.
- Teacher traces were stored in bf16.

**Existing substitution mechanics** (`analysis/substitution.py:174-349`) are reusable:
- `SubstitutionHooks` records the live chunk per block. At an active block it overwrites the block-output hidden state at position p with `r_in + a' + m'`.
- Conditions: `vae_b`, `identity_b`, `noise_b` (isotropic, norm-matched), `meanabl_b`, `stack_closed`, `stack_open`, `dit_b`, `dit_stack(_open)`.
- Metrics: KL(P‖Q), top-1, top-5 overlap, acceptance α = 1−TV, gold CE/ΔCE, logit lens per layer, residual relative error/cosine, per-slot errors.
- Single position only: each item runs on `seq[:p+1]`.

`glp_compare._splice_pass` (:434) does the SAE-style **all-position** splice, but only for the layer-7 residual.

### Problems found in the current tooling (each will be fixed or worked around)
1. **Effective sample is tiny and the CIs are wrong.**
   - `val_positions=5000` at 64 positions per sequence is about 78 sequences.
   - `stats.bootstrap_ci` resamples positions iid, which is anti-conservative.
   - There is no paired-difference or sequence-cluster bootstrap.
2. **Three different teachers.**
   - Live fp32 LM: substitution, benchmarks.
   - Cached bf16 `boundary_out` → `lm_head`: `evaluate.py`, LDM suite.
   - `evaluate.py` "CE" is CE against the teacher's argmax, not the gold token.
   - The baselines are therefore not interchangeable.
3. **`evaluate.load_frozen_lm` bug** (`evaluate.py:97`). It calls `load_frozen_llama(name, dtype)` against the signature `(name, device, dtype="bf16")`. The model loads in bf16, then `.to(fp32)`, so it is fp32 only by accident. If the call is "fixed" to bf16, `new.to(hs.dtype)` at `substitution.py:238` silently quantizes splices.
4. **Single-position only** at arbitrary blocks. There is no wholesale (all-position) substitution except at the layer-7 residual, and no prefix-chain (blocks 0..b) curve.
5. **No OOD wiring** (`ood_cache_dir: null`). The WikiText cache exists only on AICR (`cache_l1b_wt`).
6. **Hard-coding and staleness.**
   - `DiTSampler` sizes from the import-time global `J`.
   - Stale strings: "block 11", "gpt2=".
   - `scripts/slurm/submit_substitution.sh` is GPT-2/V100 only.
   - `benchmarks.py` `acc_mean` is per token, not lm-eval's `acc_norm`.
   - Each MC candidate gets different DiT noise.
7. **The noise control is isotropic.** Gurnee 2024 shows that SAE errors are worse than isotropic noise of equal norm, so the isotropic control alone is too weak.

---

## 2. Measurement design

### 2.1 Two axes of substitution
**Block scope × position scope.** Every condition is a cell in this grid, so single-block and wholesale results share one code path and one metric set.

| Block scope | Meaning (VAE) | Meaning (DiT) |
|---|---|---|
| `B_b`: single block b | a_b, m_b ← decoded round trip of the live chunk; other blocks live | a_b, m_b ← decoded DiT sample; other blocks live |
| `P_b`: prefix chain 0..b, **free-running** | each block in 0..b round-trips its *live* chunk, computed on the already-perturbed residual; blocks > b live | DiT writes for 0..b (they do not depend on live state); blocks > b live. This is "DiT generates the first b+1 blocks, Llama finishes" |
| `P_b^tf`: prefix chain, **teacher-forced** | writes 0..b decoded from *clean* chunks (no compounding through the encoder); blocks > b live | same as `P_b` |
| `Full`: all 16 blocks | `P_15` (free-running) and `P_15^tf`. The second equals the existing `stack_open` | residual = embed + Σ DiT writes, read through final-norm + `lm_head` |
| `B_b^m`: MLP-write only at block b | m_b ← decoded m̂_b; a_b live. Like-for-like with the Eleuther MLP-out SAE | m_b ← DiT-decoded m̂_b |
| `Term`: terminal readout | `lm_head(decoded boundary_out_15)` | same, from the DiT sample. This is the current in-flight metric |

- Position scope `@p` (one position, exact localization, the existing method) is an **upper bound** on fidelity.
- Position scope `@all` (every position p ≥ 32 of the window replaced; positions < 32 are kept clean and reported separately) is the **SAE / wholesale protocol**. Later positions attend to substituted K/V.
- **Primary = `@all`**, the standard SAE ΔCE protocol (Bricken 2023, Gao 2024, SAEBench). `@p` is reported beside it, and the gap `@all − @p` is the cross-position (attention) contribution to the error.

The **prefix-chain curve** ΔCE(b) for b = 0..15 is the balancing object between single blocks and total substitution. It shows where compounding starts. Comparing free-running against teacher-forced separates decoder error from encoder robustness to off-distribution inputs, a limitation already noted in `docs/block_substitution_method.tex`. An optional suffix chain (live 0..b−1, substituted b..15) is the complement.

### 2.2 Controls, so that every number has a scale
- `identity` through the same splice: must give exactly 0 (fp32).
- `teacher_bf16`: the bf16 teacher against the fp32 teacher. This is the "harmless perturbation" floor (the 0.974 top-1 agreement already measured).
- `meanabl_b` / `zero_b`: the ablation ceiling, and the denominator of the % of loss recovered.
- `noise_iso_b`: isotropic noise, matched in norm.
- `noise_cov_b`: Gaussian noise from each slot's empirical covariance, matched in norm (Gurnee-style). This is the stricter control.
- **External SAE baseline (Q4): `EleutherAI/sae-Llama-3.2-1B-131k`.**
  - Its root `config.json`: hookpoints `layers.0.mlp`–`layers.15.mlp`, which is the **MLP output, the same tensor as our `mlp_proj_out` slot**; TopK k=32; 131,072 latents (32×); trained on `meta-llama/Llama-3.2-1B` **base**, RPJ-v2 sample, ctx 2048.
  - Like-for-like condition `B_b^m`: only m_b is replaced, by the VAE-decoded m̂_b, with a_b left live. The SAE splice `sae_b` replaces m_b with SAE(m_b) at the same hook.
  - Both run at `@all` on every set.
  - The SAE is also run on the base model, so the base→Instruct transfer penalty is measured rather than assumed. Kissane et al. 2024 find that SAEs mostly transfer between base and chat models.
  - Loader: a minimal TopK encode/decode from the safetensors (encoder, b_enc, W_dec, b_dec). No `sparsify` dependency; one parity check against `sparsify` on the laptop.
  - Optional extras, not in the core run: Eleuther `skip-transcoder-Llama-3.2-1B-131k`, a transcoder from MLP input to MLP output (closer to how our decoder writes m), and third-party Instruct SAEs (Aquinlabs layers 0–15, qresearch l9), which are unvetted.
- For DiT conditions:
  - `vae_floor`: decode(μ of the clean chunk). It isolates the generator's error from the VAE's.
  - `vae_sample`: μ+σε.
  - `dit_shuffled` and `dit_null`: these show that the conditioning is used.

### 2.3 Metrics (every metric per token, stored, then aggregated)
**Functional (LM behaviour)**, P = clean fp32 teacher, Q = treated:
1. **ΔCE** on gold next tokens. Per-token mean over p ∈ [32, 254], paired with clean; also the **% of CE recovered** relative to mean ablation (SAE convention), reported only where the denominator is ≥ 0.1 nat, since it is unstable for mid blocks.
2. **ΔPPL** = exp(mean CE_treat) − exp(mean CE_clean), and the PPL ratio exp(ΔCE). The CI comes from the paired cluster bootstrap of ΔCE.
3. **KL(P‖Q)** at the final logits (the "downstream KL" of Braun 2024 / Gao 2024), plus KL(Q‖P) and TV/acceptance α = Σ min(P, Q) (Leviathan 2023).
4. **Top-k decoding alignment.**
   - Teacher-forced: top-1 agreement; top-k overlap for k ∈ {5, 10}; rank of the teacher's argmax under Q; rank of the gold token.
   - Free-running (new): greedy continuation of 64 tokens from 64-token OOD prompts under each treatment, with the DiT sampling each new position from its prefix. Report the token match rate, the first-divergence index, and Kendall-τ of the top-10 lists.
5. **PPL alignment.**
   - Per-sequence log-PPL, Pearson/Spearman between teacher and treatment.
   - Slope and intercept of the regression.
   - The teacher-scored PPL of each treatment's free-running continuations, against the teacher's own continuations.

**Data-level (activations and latents)**:
6. **Latent KL, per block (Q1: both output KL and latent KL, plus FD).**
   - The output KL is item 3 (the headline).
   - For the VAE, closed-form diagonal-Gaussian KL( q(z | C_l^clean) ‖ q(z | C̃_l^live) ):
     - at single blocks, for the downstream blocks l > b after `B_b`;
     - along the free-running chain `P_b`.
     - This measures latent drift under compounding.
   - For the DiT, there is no density, so:
     - the standardized NLL of the sample under q(z | C_l^clean), and the Mahalanobis distance;
     - **FD** and KID per block, and FD jointly over 16×512 in latent space (`ldm/metrics.py`).
   - The latent-level floor is VAE μ+σε against μ.
6b. **Fréchet distances, GLP-matched (Q1).**
   - FD on the per-dim standardized 2048-d residual, n = 50k, with the real-vs-real lower bound at the same n. The standardization statistics come from a set disjoint from R (this fixes the `glp_compare` leak).
   - Computed at layer 7 (GLP's layer) and at layers {3, 11, 15}.
   - Sources compared: VAE reconstruction, DiT conditional, DiT null (GLP's prior is unconditional, so null is the closest match), and SAE reconstruction (MLP-out, so the residual is rebuilt with only the m-slot replaced).
   - FD is also computed for the *treated* residual stream under `@all` substitutions (`B_b`, `P_b`, `Full`). This is the distribution-level analogue of ΔCE.
   - We also report FD on the GLP geometry (`owt_glp`, all non-BOS positions) next to our geometry (p ≥ 32). GLP's 0.22 / 1.99 / 0.53 are then directly comparable, up to the base-vs-Instruct difference.
7. **Residual stream at every layer.**
   - Relative error and cosine.
   - FVU against the dataset mean (SAE convention).
   - Logit-lens KL/top-1 against the clean lens (nostalgebraist 2020). Compare within a layer only.
   - FD on the standardized 2048-d residual at layers {3, 7, 11, 15}; the layer-7 number is the GLP-comparable one.
8. **Per-slot fidelity of the whole trace.** Relative error and cosine for all 9 slots, including the internal ones (ln, qkv, gate, up) that the residual splice never uses.
9. **Whole-activation-space functional checks** (circuit-style). The splice is done at the *component* input, so the model recomputes everything after it:
   - **(a) Slot splices.** Each is done at both `@p` and `@all`:
     - replace `ln_1_out` → q/k/v are recomputed;
     - replace k, v only (pre-RoPE, so RoPE still applies) → this tests the attention-interface slots;
     - replace `gate_out` and `up_out` → down_proj recomputes the MLP write.
     - Each gives a ΔCE/KL per slot group.
   - **(b) Internal consistency.**
     - `down_proj(silu(ĝ)·û)` against the decoded m̂;
     - W_qkv·LN-input against the decoded qkv.
     - Reuse `analysis/consistency.py`.
   - **(c) Attention-pattern divergence.** Per head, KL between the clean and treated attention distributions at each query position, under the `@all` conditions. This captures circuit-level disruption that the residual relative error hides (Heimersheim & Nanda 2024 on patching metrics).

### 2.4 Data (Q2 resolved)

What the literature does, checked 12-02:
- **GLP** (arXiv 2602.06964 §ΔLM loss) uses "2048 OpenWebText sequences (max length 128), held out" and injects "all tokens in the sequence except special tokens like beginning-of-sentence". It reports this only for Llama-8B (SAE = LlamaScope: 0.1976 base / 0.2224 instruct; GLP 0.0513 / 0.0860). FD (its Table 1) uses Llama1B layer 7, 50k samples: lower bound 0.22, SAE 1.99, GLP 0.68–0.53.
- **SAEs** conventionally report ΔCE / loss recovered on *held-out text from the training distribution*; it is not an OOD measure. We follow that convention and add OOD sets.

Eval sets:
1. **`owt_glp` (in-distribution, GLP-matched):**
   - 2048 OWT documents from our *doc-hash val holdout*. They are re-tokenized with `mixture.tokenize_source`'s hash and salt `l1b-v1`, so they are guaranteed disjoint from training.
   - Truncated to 128 tokens after BOS.
   - Scored on all non-BOS positions, and also on positions ≥ 32, since our models never saw positions < 32.
   - This is the row to read against GLP and the SAE.
2. **`lambada` (OOD task):** `EleutherAI/lambada_openai` test, the loader already in `analysis/benchmarks.py` (family-aware, BOS kept).
   - Substitution at every passage position.
   - Metrics: ΔCE / ΔPPL on the target-word tokens, ΔCE over the whole passage, and the change in accuracy (all target tokens correct under greedy decoding).
3. **`wikitext` (OOD text):**
   - WikiText-103 test windows: 512 × 256 tokens, scored on p ∈ [32, 254].
   - Tokens come from the AICR `cache_l1b_wt` source. If they are missing, re-tokenize the HF dataset.
4. **`val` (in-distribution, our geometry):** 512 windows from `tokens/l1b/val.npy`. This is the row comparable with training numbers.

Further notes:
- **Eval from tokens, not from caches.** Every chunk is recomputed live in the fp32 teacher; caches are needed only for ChunkNorm statistics. This removes the three-teacher problem.
- **Size:**
  - 512–2048 sequences per set, against about 78 sequences today. The full grid runs on `owt_glp` and `wikitext`.
  - `lambada` (5,153 items) and `val` get the core conditions: `B_b`, `P_b`, `Full`, `Term`, the DiT and the SAE.
  - Free-running decoding uses 256 WikiText prompts.

### 2.5 Statistics
- **Cluster (sequence) bootstrap,** B = 2000, of paired differences against clean. Ratios are taken of resampled sums (Miller 2024 "Adding error bars to evals"; Field & Welsh 2007).
- Per-sequence aggregates are stored so that any later metric can be re-bootstrapped.
- The multiple-comparison note covers the 16-block curves, which are read as curves; no per-block significance claims.
- Report the DiT seed variance across 3 noise seeds for the main DiT conditions.

### 2.6 Precision policy
- The teacher and all metric arithmetic run in fp32. Splices are written in fp32. KL/α are computed in fp64.
- The VAE consumes live fp32 chunks. It trained on bf16 chunks, so the `teacher_bf16` row gives the scale of that shift.
- DiT and VAE inference run in fp32 (a bf16 DiT parity check is still outstanding).

---

## 3. Implementation plan

**Reuse.**
- `substitution.SubstitutionHooks` and `_block_modules`: hook plumbing.
- `round_trip`, `open_loop`, `block_means`, `per_item_metrics` (the metric math).
- `DiTSampler`.
- `evaluate.encode_traces` / `decode_traces`.
- `ldm/metrics.py`: FD, KID, residual_stream.
- `glp_compare` `ReconStats`/`TraceReconStats` (FVU/NMSE) and `_splice_pass` (the all-position pattern).
- `analysis/consistency.py`.
- The random 2-layer Llama fixture in `tests/test_eval_llama.py`.

**New / changed files.**
1. `specdec_af/analysis/stats.py`: add `cluster_bootstrap(per_seq_num, per_seq_den, paired_with=None)`, a ratio-of-sums bootstrap paired over sequences.
2. `specdec_af/evaluate.py:97`: fix the `load_frozen_llama` call so it passes `device` and `dtype` by keyword. Add an assert in the splice path that the hidden-state dtype is fp32.
3. **New** `specdec_af/analysis/fidelity.py`, the core suite.
   - `Condition(block_scope, position_scope, source, slots)` registry.
   - `SpliceHooks`: a generalization of `SubstitutionHooks` that takes a position mask (single position or all positions ≥ 32) and a slot group: residual write, ln_1, kv, or gate/up.
   - One fp32 forward per (sequence batch, condition).
   - Per-token metric arrays are written to `per_token.npz`, with a `metrics.json` and a `summary.md`.
4. **New** `specdec_af/analysis/dit_bank.py`: pre-samples DiT latents for every scored position of the eval windows (3 seeds; 512 × 223 × 16 × 512, about 1.9 GB per seed in bf16) and also stores the VAE μ/σ of the clean chunks. Every `fidelity` DiT condition then reads from the bank, so the DiT conditions are paired and cheap.
5. **New** `specdec_af/analysis/decode_align.py`: free-running greedy decoding under a treatment, with a full recompute each step (no KV cache; short sequences); the DiT samples per new position.
5b. **New** `specdec_af/analysis/sae_baseline.py`: a minimal TopK SAE loader for `EleutherAI/sae-Llama-3.2-1B-131k`, `layers.N.mlp` (safetensors), and `encode`/`decode`. It is registered as source `sae` in the `fidelity` condition registry, so it shares the hooks and metrics.
5c. **New** `scripts/aicr/build_eval_sets.py`: writes token arrays for `owt_glp` (2048 hash-held-out OWT docs, ≤128 tokens, using the `data/mixture.py` holdout hash with salt `l1b-v1`), `wikitext`, `val`, and the LAMBADA index from `benchmarks.lambada_items`. CPU only. Each array has a manifest with its sha256.
6. **New** `scripts/aicr/eval_fidelity.sh`: sbatch for b200-devel/rtx-batch with stages bank → fidelity (in-dist, OOD) → decode_align. It sets `SPECDEC_FAMILY=llama32_1b` and the paths from the ledger.
7. `tests/test_fidelity.py`, on the random 2-layer Llama with an identity VAE:
   - identity → 0 at `@p` and `@all`;
   - `@p` localization (logits at q < p bit-identical);
   - prefix-chain `P_15^tf` equals `stack_open`;
   - with an identity VAE, free-running equals teacher-forced;
   - the cluster bootstrap reproduces the iid result when there is one position per sequence;
   - Gaussian KL is 0 for identical posteriors;
   - the noise norm matches.

GPT-2-only modules are left alone (no deletions). Stale strings are fixed only where touched.

---

## 4. Methods sources

The arXiv IDs below are from memory; verify them before citing in a write-up.
- Bricken et al. 2023, *Towards Monosemanticity* (transformer-circuits.pub): splice ΔCE and the % of loss recovered.
- Gao et al. 2024, *Scaling and evaluating sparse autoencoders*, arXiv 2406.04093: ΔLM-loss and downstream KL.
- Rajamanoharan et al. 2024, Gated SAE (arXiv 2404.16014) and JumpReLU (arXiv 2407.14435): delta LM loss and FVU conventions.
- Karvonen et al. 2025, *SAEBench*, arXiv 2503.09532.
- Braun et al. 2024, *Identifying functionally important features with end-to-end SAEs*, arXiv 2405.12241: downstream KL and downstream-layer reconstruction (our chain).
- Dunefsky, Chlenski & Nanda 2024, *Transcoders*, arXiv 2406.11944: replacing a block's MLP output, the closest analogue to `B_b`.
- Ameisen et al. 2025, *Circuit Tracing: Revealing Computational Graphs in Language Models* (transformer-circuits.pub): the cross-layer replacement model and next-token agreement of a replacement model, the closest analogue to the free-running full chain.
- Lindsey et al. 2024, *Sparse Crosscoders* (transformer-circuits.pub): a multi-layer joint code, like our 16-block joint latent.
- Gurnee 2024, *SAE reconstruction errors are (empirically) pathological* (LessWrong/AF): the norm-matched random-perturbation control.
- Heimersheim & Nanda 2024, *How to use and interpret activation patching*, arXiv 2404.15255; Zhang & Nanda 2023, arXiv 2309.16042: patching metric choice.
- nostalgebraist 2020, *logit lens*; Belrose et al. 2023, *Tuned lens*, arXiv 2303.08112.
- Leviathan et al. 2023, *Speculative decoding*, arXiv 2211.17192: α = 1 − TV.
- Sun et al. 2024, *Massive activations*, arXiv 2402.17762: the BOS outlier, the reason for keeping BOS clean.
- Heusel et al. 2017 (FID); Bińkowski et al. 2018 (KID).
- GLP: Luo, Feng, Darrell, Radford & Steinhardt 2026, *Learning a Generative Meta-Model of LLM Activations*, arXiv 2602.06964 (https://arxiv.org/html/2602.06964v1). The eval protocol was read 12-02: 2048 held-out OWT sequences, max length 128, no BOS, layer 7 for 1B, FD Table 1.
- EleutherAI `sae-Llama-3.2-1B-131k` (https://huggingface.co/EleutherAI/sae-Llama-3.2-1B-131k): `config.json` read 12-02.
- Kissane et al. 2024, *SAEs (usually) transfer between base and chat models* (AF/LessWrong): justifies the base-SAE-on-Instruct row and its caveat.
- LlamaScope (He et al. 2024, arXiv 2410.20526): the SAE in GLP's Table 2.
- Miller 2024, *Adding error bars to evals*, arXiv 2411.00640: clustered standard errors.
- In-repo: `docs/block_substitution_method.tex` (the substitution method this generalizes).

---

## 5. Questions: resolved 12-02, and still open
**Resolved:**
- **Q1, latent KL:** both. Output KL is the headline; posterior KL gives latent drift; FD is added at the latent and residual levels, GLP-matched.
- **Q2, OOD:** GLP uses held-out OWT (in-distribution for us). SAEs report held-out training-distribution text. So the sets are `owt_glp` (literature-matched), `lambada` (OOD task, existing loader), `wikitext` (OOD text) and `val`.
- **Q3, generator:** DiT-B `dit_B_plain` step 60,476 (EMA) only.
- **Q4, external baseline:** Eleuther `sae-Llama-3.2-1B-131k` (MLP-out, base model), plus the internal controls.

**Still open (defaults in brackets; proceeding with these unless Scott says otherwise):**
- **Positions < 32** (never trained on) inside `@all`. [Keep them clean in our geometry, and substitute them in `owt_glp` to match GLP; report both.]
- **The DiT under free-running decoding** samples each new position from a prefix that contains generated tokens. [Yes; it is the only way to get true generative alignment.]
- **Optional extras** (skip-transcoder, third-party Instruct SAEs, suffix chain, chat-templated OOD). [Leave them out of the first pass.]
- **Compute placement.** [AICR rtx-batch / b200-devel small jobs; artifacts are already on AICR scratch.]

---

## 6. Verification
- `pytest tests/test_fidelity.py tests/test_eval_llama.py tests/test_substitution.py` (the GPT-2 tests must still pass) on the laptop, CPU, random 2-layer Llama.
- AICR smoke, only on Scott's go:
  - fidelity on 8 sequences, all conditions;
  - check identity = 0, `P_15^tf` = `stack_open`, live-vs-cache relative error at bf16 level, and `teacher_bf16` top-1 ≈ 0.97;
  - check the SAE parity against `sparsify`, and that the SAE ΔCE on base Llama is in the published ballpark (sanity check, not a target).
- Full run on Scott's go. Results are appended to this notebook and to the ledger.

---

## 7. Notebook log
- 2026-12-02: plan written and approved (questions Q1-Q4 answered).
- 2026-12-02 (implementation, uncommitted; synced to AICR `~/SDAF`, file list + md5 in `~/SDAF/FIDELITY_SYNC`):
  - `specdec_af/analysis/fidelity.py`: the suite. One `Engine` hooks the fp32 eager-attention teacher; `prepare` runs the clean pass and fills a per-batch bank (clean writes, posteriors, decoded `vae_tf` / `vae_sample` / DiT / SAE writes, per-slot recon, latent scores, clean logits and lens logits); `run` evaluates one condition `<source>.<scope>[:<slots>][@p]` (grammar in the module docstring; presets `core`, `full`, `smoke`, `base_sae`). DiT samples are drawn once per batch at every eligible position, so all DiT conditions are paired.
  - `specdec_af/analysis/fidelity_report.py`: `summary.json` / `summary.md` from saved arrays (CPU, re-runnable): sequence-cluster bootstrap CIs, paired ΔCE / PPL ratio / ΔPPL, KL, TV/acceptance, top-1/5/10, Δgold acc, % CE recovered vs mean and zero ablation (flagged unstable when the ablation ΔCE < 0.1 nat), KL ratio vs isotropic and covariance noise, @p vs @all on the same positions, PPL alignment (Pearson / Spearman of per-sequence log-PPL, slope), LAMBADA item accuracy, FD tables, per-layer drift.
  - `specdec_af/analysis/decode_align.py`: free-running greedy decoding (64-token prompts, 64 steps); DiT latents of earlier positions are cached across steps.
  - `specdec_af/analysis/sae_baseline.py`: minimal sparsify-format TopK loader for `EleutherAI/sae-Llama-3.2-1B-131k`.
  - `specdec_af/analysis/stats.py`: `cluster_bootstrap` (ratio of per-sequence sums) and `cluster_bootstrap_stat` (any function of column sums, used for ΔPPL).
  - `specdec_af/evaluate.py`: `load_frozen_lm` now passes `device` / `dtype` to `load_frozen_llama` by keyword. The final dtype is unchanged for every existing caller (all use fp32).
  - `scripts/aicr/build_eval_sets.py`, `scripts/aicr/eval_fidelity.sbatch` (`STAGE=sets|smoke|fidelity|sae_base|decode`), `scripts/aicr/submit_fidelity.sh` (`smoke` / `main`).
  - Tests: `tests/test_fidelity.py`, 11 passed (CPU, random 2-layer Llama). They check:
    - an identity VAE reproduces clean exactly in every scope and slot group, including `@p` and `T`;
    - `@p` at the first eligible position equals `@all`;
    - free-running = teacher-forced only for a perfect VAE;
    - noise norm = VAE error norm;
    - decoding alignment with an identity VAE = teacher;
    - the DiT cache is reused;
    - the cluster bootstrap is wider than iid on clustered data.
  - Regressions: `test_eval_llama` 13 passed; GPT-2 `test_evaluate` / `test_substitution` / `test_benchmarks` / `test_eval_family` 31 passed.
  - Deviations from the plan: the DiT "bank" is in memory per batch instead of on disk (same pairing, no 4 GB files). `vae_tf.P15` uses the real embedding, not the decoded `boundary_in`, so it equals `stack_open` only up to that slot. Latent FD runs per block only (no joint 8192-d). Figures are not drawn yet (tables only).
- 2026-12-02 22:47 UTC: AICR jobs `fid-sets` 2025295 (cpu) → `fid-smoke` 2025296 (rtx-devel, 1 GPU; preset:smoke on 8 seqs of owt_glp + wikitext).
- 2026-12-02/03: `fid-sets` 2025295 failed: HF online mode tried to fetch the gated Instruct tokenizer (401). Fix: the sets stage stays offline, and only the public SAE download runs with `HF_HUB_OFFLINE=0`. Rerun as `fid-sets` 2025548, completed: calib 256, val 512, owt_glp 2048 (≤128 tok), wikitext 512, lambada 5153.
- `fid-smoke` 2025549 failed on a CPU/GPU index mismatch. `seq_ids` stayed on the CPU, and the CPU-only tests cannot catch this. Fix: `prepare` moves `seq_ids` to the device. Rerun as `fid-smoke` 2030146, completed in 2.5 min.
- Smoke results (8 seqs per set; indicative only; `smoke/{owt_glp,wikitext}/summary.md`):
  - Sanity checks:
    - identity.B0 and identity.F give exactly 0 on every metric;
    - teacher_bf16: top-1 0.978 (owt) / 0.974 (wt), ΔCE 0.002;
    - all values finite.
  - Block 0 at all positions on owt_glp:
    - vae.B0: ΔCE 0.37, top-1 0.70;
    - dit.B0: ΔCE 0.38 (the DiT is at the VAE floor at block 0);
    - vae.B0@p: ΔCE 0.03, so about 0.22 of the 0.25 nats on matched positions comes from cross-position (attention) error.
  - Block 0 against the noise controls: the VAE's KL is 2.2× isotropic noise and 1.5× covariance noise of the same norm.
  - SAE against VAE at block 0 on the MLP output: sae.B0:mlp ΔCE 0.02, vae.B0:mlp 0.33.
  - Wholesale substitution, ΔCE: vae_tf.F 1.44, vae.P15 (free-running) 3.64, dit.F 2.97 (owt) and 4.29 (wt); meanabl.B0 4.57.
  - FD at n=504 < d=2048 is sampling-bias dominated (real-vs-real about 2000) and says nothing yet.
  - The latent-drift KL is large (1e4 nats summed over 512 dims) because the posteriors are sharp; the DiT NLL and Mahalanobis distances show the same effect.
  - Timing: the DiT sampling in `prepare` dominates, at 15–27 s per batch of 4; each condition costs about 0.2–0.3 s per batch.
- GLP's FD definition (arXiv 2602.06964, re-read 12-03). Table 1 is "FD between 50k generated and real activations"; the real activations are "50k activations sampled from the FineWeb dataset … a single token per document"; the lower bound is "FD between real training and validation activations". The paper gives no feature normalization and does not say which token is used. So the FD table now reports both our per-dim standardized FD and the raw FD. A new set `fd_docs` (≤50k val documents, BOS + 64 tokens, calib documents excluded, scored only at position 63) gives one token per document. Comparability with GLP's 0.22 / 1.99 / 0.53 stays approximate: base vs Instruct model, unknown normalization, and our real-vs-real split is about 50k/2 per side.
- 2026-12-03, Scott: "See how closely you can compare/match the SAE and VAE in your setting. Can we do an MLP output to MLP output comparison too?" Added a like-for-like MLP-out comparison (`preset:mlp`, `STAGE=mlp`):
  - Same tensor: m_b, the down_proj output and the SAE's hookpoint `layers.b.mlp`. Only m_b is replaced and a_b stays live; same positions (p ≥ 32 on both sets via `--sub-min 32`, the VAE's training range); same splice and metrics.
  - Data level, per block: FVU = Σ‖m̂−m‖²/Σ‖m−m̄‖² (SAE convention, with m̄ the calibration mean), NMSE and cosine for `sae`, `vae_tf` (= the live round trip at a single block) and `dit`.
  - Functional, per block: ΔCE, KL and top-1, with these controls:
    - % CE recovered vs zero-ablation of m (SAE convention) and vs mean-ablation of m;
    - noise on m at the VAE's error norm (`noise_iso`) and at the SAE's (`noise_iso_sae`, `noise_cov_sae`; Gurnee's control);
    - KL ratio vs SAE-norm noise.
  - Chains `P_b:mlp`: m-only splices at every block 0..b. They are free-running for `sae` (each SAE now reads its LIVE input, the standard multi-layer splice; at a single block live = clean, so earlier numbers are unchanged) and for `vae`; teacher-forced `vae_tf`; `dit`. `@p` runs at blocks 0, 3, 7, 11 and 15.
  - Rate: VAE KL(q‖N(0,I)) per block in nats/bits, next to the SAE's k=32 of 131k (≲ 426 index bits + 32 values). This is a caveat, not a match: the VAE's 512-d code covers the whole 31,744-d chunk, not m alone.
  - The base-model SAE also runs at p ≥ 32 (`sae_base_sub32`), so the base→Instruct transfer penalty is measured on the same positions.
  - What still cannot be matched: the VAE encoder sees the whole chunk (a, qkv, gate/up, …) and the SAE sees only m. The SAE was trained on the base model with RPJ-v2 and ctx 2048; the VAE on Instruct traces at p ∈ [32, 255]. A strict m→m VAE would need retraining.
  - Tests: 14 passed. New tests check: m-only chains are exact for an identity VAE; the SAE chain reads the perturbed live input; the SAE-norm noise matches ‖SAE(m)−m‖; the mlp preset runs end to end and reports.
- 2026-12-03, devel checks before the main run (`OUT_ROOT=.../smoke2`): mlp on owt_glp, 16 docs, batch 16 (2035269); `fd_docs` set build (2035270) → fd on 512 docs (2035271); full preset on owt_glp, 16 docs, batch 16 (2035272), for memory and timing at the main batch size.
  - Resized 12-03 (Scott: the requests were far too large). The first checks asked 16 CPU / 200G, copied from the template. Smoke 2030146 measured a 13 GB peak RSS and about 2.2 busy cores. The checks were cancelled and resubmitted at 4 CPU / 32G as 2036837 (mlp), 2036838 (fd) and 2036839 (full16).
  - Check results (all COMPLETED; the reports carry the MLP-out table and the raw FD column):

    | job | wall | MaxRSS | throughput |
    |---|---|---|---|
    | mlp | 11 min | 28 GB | 100 s per 16 docs |
    | fd | 8 min | 32 GB (at the limit) | 38 s per 512 docs |
    | full16 | 8 min | 9 GB | 231 s per 16 docs |

  - Host memory does not scale with documents. The suspected cause is the SAE load: `safetensors.load_file` staged about 34 GB of fp32 weights on the host through mmap before the copy to the GPU. The SAEs now load straight to the device.
  - First numbers (owt_glp, 16 docs, small-n CIs): sae.B0:mlp ΔCE 0.010, KL 0.027; noise_iso_sae.B0 KL 0.024; noise_cov_sae.B0 KL 0.036. So the SAE error at block 0 behaves like covariance-shaped noise of the same norm. sae.B7:mlp on fd_docs: ΔCE 0.019, KL 0.031.
  - Main-run sizing: 1 RTX GPU, 4 CPU, 48G each. Walltimes are measured throughput × about 1.4:

    | job | walltime |
    |---|---|
    | owt_glp full | 12 h |
    | wikitext full | 6 h |
    | val core | 4 h |
    | lambada core | 12 h |
    | mlp owt | 5 h |
    | mlp wikitext | 3 h |
    | sae_base | 3 h each |
    | fd | 1.5 h |
    | decode | 12 h (not measured) |
  - Main run launched 12-03: fidelity owt_glp 2039710, wikitext 2039711, val 2039712, lambada 2039713; mlp owt 2039714, wikitext 2039715; sae_base 2039716, sae_base_sub32 2039717; fd_docs set 2039718 → fd 2039719; decode 2039720 (after wikitext). Output: `$SDAF_OUT/eval/fidelity_1202/{main,mlp,fd,sae_base*,decode_align}`.
  - sae_base 2039716 / 2039717 failed in `prepare` ("these conditions need a VAE"): the `noise_*_sae` sources matched the `noise` prefix, which adds the VAE round trip for the noise scale. Fixed (the SAE-norm variants take their scale from the SAE error alone) and added the test `test_base_sae_preset_runs_without_vae`. Resubmitted as 2040428 (sae_base) and 2040429 (sae_base_sub32). The other 8 jobs do not use that code path and kept running.
- 2026-12-04, first main results (8 of 10 jobs done; owt_glp full and lambada still running). Local copies are in the scratchpad `main/`.
  - **Sizing.** MaxRSS sits at the 48G cap (about 50.3 GB) for the long jobs, with no OOM. fd peaked at 9 GB after the SAE device-load fix, so the long jobs are probably filling the cap with reclaimable file cache. Check this before the next sizing.
  - **MLP-out, VAE vs SAE (owt_glp, 2048 docs, p ≥ 32; Instruct).**
    - FVU: SAE 0.14–0.53 at blocks 0–14; VAE (decode μ) 0.51–0.97, with the worst at blocks 1–2 (0.91, 0.97); DiT 0.52–0.94.
    - Single-block ΔCE: SAE 0.02–0.06 at blocks 0–14; VAE 0.06–0.33; DiT about VAE + 0.02–0.03 at blocks ≥ 3, and equal to the VAE at blocks 0–2.
    - KL ratio vs noise of the SAE's error norm: SAE 1.1–1.4, VAE 1.9–12.
    - % CE recovered vs zero-ablation: SAE 0.71–0.995, VAE 0.20–0.92.
    - Block 15 is the exception: SAE FVU 0.69, ΔCE 2.17 (zero-ablation is only 0.80); VAE FVU 0.29, ΔCE 0.36. On the base model the same SAE gives FVU 0.17 and ΔCE 0.16 at block 15, so this is a base→Instruct transfer failure at the last MLP. At blocks 0–14 the Instruct penalty is moderate (base ΔCE 0.04–0.07, FVU 0.07–0.40).
    - Chains (m-only, 0..b), ΔCE: SAE 0.02 → 1.65 (b = 14) → 5.11 (b = 15); VAE free-running 0.33 → 3.65; vae_tf 2.07; DiT 3.34. Without the block-15 SAE failure, the SAE chain stays below the VAE at every depth.
  - **FD on fd_docs** (one token per document, n ≈ 19.4k per side). Layer 7, raw:

    | source | FD (raw) |
    |---|---|
    | real–real | 0.59 |
    | SAE | 4.07 |
    | VAE (decode μ) | 6.29 |
    | DiT | 6.57 |
    | DiT null | 8.07 |

    GLP Table 1: lower bound 0.22, SAE 1.99, GLP 0.53. Our lower bound is inflated by the smaller per-side n, and the SAE and model differ (Eleuther MLP-out on Instruct vs GLP's). Even so, the DiT sits about 11× above our real–real floor, while GLP sits about 2.4× above theirs.
  - **Decoding** (wikitext, 256 × 64 greedy steps), teacher NLL of the continuation, Δ vs the teacher's own:

    | condition | Δ NLL | trajectory top-1 |
    |---|---|---|
    | sae.B7:mlp | +0.03 | 0.905 |
    | vae.B7 | −0.02 | 0.892 |
    | dit.B7 | −0.03 | 0.874 |
    | vae.F | +0.13 | — |
    | vae_tf.F | +0.25 | — |
    | dit.F | +1.89 | 0.35 |

    Exact token match is low everywhere (0.02–0.19), because greedy continuations diverge within 0–4 tokens.
- 2026-12-04, **all 10 main jobs COMPLETED** (owt_glp 8.4 h, lambada 9.6 h; both inside their limits).
  - Headline, band `late` (positions p ≥ 32), all-position splice. Each cell is ΔCE in nats / top-1.
  - Controls: identity is exactly 0 everywhere; teacher_bf16 ΔCE ≈ 0 with top-1 0.975–0.981.

    | condition | owt_glp | wikitext | val | lambada (passage) |
    |---|---|---|---|---|
    | vae.B0 | 0.48 / 0.66 | 0.46 / 0.71 | 0.43 / 0.71 | 0.29 / 0.66 |
    | dit.B0 | 0.49 / 0.66 | 0.47 / 0.71 | 0.44 / 0.71 | 0.29 / 0.66 |
    | vae.B7 | 0.081 / 0.80 | 0.10 / 0.83 | 0.078 / 0.82 | 0.066 / 0.78 |
    | dit.B7 | 0.15 / 0.75 | 0.17 / 0.78 | 0.14 / 0.77 | 0.10 / 0.73 |
    | sae.B7:mlp | 0.048 / 0.85 | 0.042 / 0.87 | 0.042 / 0.86 | 0.055 / 0.84 |
    | meanabl.B7 | 0.24 / 0.70 | 0.28 / 0.74 | 0.25 / 0.72 | 0.18 / 0.68 |
    | noise_cov.B7 (VAE-norm) | 0.070 / 0.83 | 0.080 / 0.85 | — | — |
    | vae.B15 | 0.38 / 0.74 | 0.43 / 0.72 | 0.35 / 0.74 | 0.31 / 0.75 |
    | dit.B15 | 0.55 / 0.70 | 0.73 / 0.65 | 0.52 / 0.70 | 0.45 / 0.72 |
    | vae_tf.F (P15 teacher-forced) | 1.78 / 0.37 | 2.57 / 0.30 | 1.71 | 1.45 |
    | vae.P15 (free-running) | 4.16 / 0.13 | 4.59 / 0.12 | 3.95 / 0.14 | 3.95 / 0.11 |
    | dit.F (all 16 blocks) | 3.55 / 0.21 | 4.56 | 3.38 | 2.95 |
    | dit_null.F | 8.97 / 0.03 | 9.33 / 0.03 | 8.90 / 0.03 | 8.51 / 0.03 |
    | vae.T (terminal readout) | 1.00 / 0.51 | 1.53 / 0.43 | 0.96 / 0.52 | 0.83 / 0.49 |
    | dit.T | 2.92 / 0.22 | 3.79 / 0.18 | 2.81 / 0.24 | 2.52 / 0.22 |

  - Reading the table:
    - The DiT sits at the VAE floor at block 0 and costs about 2× the VAE at mid and late blocks.
    - Wholesale, the DiT (3.55) beats the free-running VAE chain (4.16) but is 2× the teacher-forced VAE (1.78). The free-running VAE chain loses mostly to encoder compounding.
    - The conditioning is clearly used: dit_null.F and dit_shuf.F sit at about 9 nats.
    - The VAE single-block error at block 7 is near covariance noise of the same norm (0.081 vs 0.070). The like-for-like m-only comparison is in the mlp report, entry above.
  - LAMBADA item accuracy (clean 0.601), Δacc:
    - teacher_bf16 −0.006; sae.B7:mlp −0.042; vae.B7 −0.070; dit.B7 −0.133; meanabl.B7 −0.181;
    - vae.B15 −0.144; dit.B15 −0.283;
    - vae.T −0.46; vae_tf.F −0.56; vae.P15, dit.F and dit.T about −0.60 (accuracy at about 0).
    - On target-word tokens, ΔCE is roughly 1.5–3× the passage ΔCE (vae.B7 0.25, dit.B7 0.47, sae 0.14).

## 8. Figures, tables and follow-up runs (12-04)

Scott asked for clean visuals: CE, PPL, KL and FD heatmaps over every block, with noise, mean and SAE baselines; separate charts for the complete stack; a limited DiT sampling sweep; a holistic set of extras; and an ODE-vs-SDE check.

Figure style: large fonts; one centered title per figure, main terms capitalized; no subtitles or captions; brief legends.

Decisions:
- a new per-block FD job;
- a steps and guidance sweep;
- all four extras: acceptance α and slot breakdown; DiT seed variance; calibration and diversity; error vs position and noise chains;
- OWT for the main figures, WikiText and LAMBADA in the appendix.

**Sampler finding (verified in code).** Every eval run up to 12-04 used the **deterministic Euler probability-flow ODE**, not an SDE: `LDM.sample` → `euler_sample` (`specdec_af/ldm/dit.py`), 50 steps, `cfg_w = 1`. The canonical g* reverse SDE is `ancestral_sample` (`specdec_af/ldm/flow.py`, exact Gaussian-posterior steps). It existed but was not wired into the eval path. `em_sample` is only a constant-diffusion stub. At the optimum the ODE and the g* SDE share their marginals, so per-position eval numbers should agree; the R3 jobs below test this. If they differ beyond seed noise, the headline DiT rows are rerun with the SDE.

Code changes (tests: 21 in `test_fidelity.py`, all passing, plus `test_eval_llama.py`):
- **Sampler flags.**
  - `LDM.sample(sampler="ode"|"sde", generator=)`; `DiTHandle(sampler=)`; `--dit-sampler`.
  - `--dit-seed`, which seeds the DiT noise only; positions and controls keep `--seed`.
  - The ODE path is bit-identical to before (same noise keys).
- **FD flags.** `--fd-layers`, `--fd-treated-layers` and `--fd-treated` (ints, tags or `all`).
- **New presets:**
  - `fd_blocks_B` / `fd_blocks_P`: per-block FD;
  - `sampler`: dit.B0/B7/B15/F/T, plus vae.B7, vae_tf.F, vae.T and sae.B7:mlp as references;
  - `noise_chains_write`: noise_{iso,cov}.P_b at the VAE-error norm, at the set's own sub_min;
  - `noise_chains_mlp`: noise_{iso,cov}_sae.P_b:mlp at sub_min 32.
  - The parser now allows `noise_*.P_b`; ablations stay single-block.
  - The noise presets are split because the main owt_glp grid substitutes from p = 1 (GLP geometry) while the MLP runs substitute from 32.
- **Calibration fields.** `token_metrics` gains `ent_q` and `conf_q` (Q entropy and top-1 probability; with `gold_top1` they give ECE and reliability). The clean row has them too, computed in chunks.
- **`--dump-latents N`.** VAE μ / log σ² plus every banked latent at the first N probe positions, written to `latents.pt`. The probe positions are seeded by `--seed`, so they are identical across sampler and seed runs (tested).
- **`scripts/figures/extract_position.py`** plus `STAGE=position` (CPU): ΔCE vs position from the multi-GB `arrays.npz`, sequence-clustered SE.
- **`scripts/figures/llama1b_eval.py`.** Figures go to `figures/llama1b_eval_1202/{owt_glp,wikitext,lambada,stack,fd,sampler}/`, tables to `figures/llama1b_eval_1202/tables/*.tex`. Figures whose runs are missing are skipped.
  - Built now from the existing runs:
    - full-write heatmaps for ΔCE, PPL ratio, KL and α (VAE, DiT, Noise Iso/Cov, Mean, Zero);
    - MLP-output heatmaps (SAE, VAE, DiT, Noise at the SAE norm, Mean, Zero) and FVU;
    - the slot-group heatmap (owt_glp, wikitext);
    - chain curves (full write; MLP output);
    - complete-stack and readout bars;
    - tables: headline per set, LAMBADA, FD vs GLP.
- **Submission.** `submit_fidelity.sh followup_check` first sizes the jobs, then `followup` submits them:
  - position (cpu);
  - fd_blocks B and P;
  - ODE steps {5, 10, 20, 100};
  - ODE guidance w ∈ {1.5, 2, 3};
  - ODE and SDE × seeds {0, 1, 2} with latent dumps;
  - SDE at 100 and 200 steps;
  - noise chains (write and mlp) × {owt_glp, wikitext}.
- Check jobs: 2053513 (fd_blocks_B, 512 docs), 2053514 (sde, 16 docs, dump 64), 2053515 (cfg 2.0) and 2053516 (noise write).

A first look at the figures: the WikiText complete-stack PPL ratio is ×96 for the DiT against ×99 for the free-running VAE. On the other sets the DiT sits clearly between the clean-input VAE and the free-running VAE (OWT: ×5.9 / ×64 / ×35).
- Checks all COMPLETED. MaxRSS 31–33 GB (13 GB for the noise chains). Throughput: fd_blocks 195 s / 512 docs; sampler 38 s (sde) and 60 s (cfg) / 16 seqs; noise chains 20 s / 16 seqs. Follow-ups submitted 12-04 as 2055843–2055864: position 2055843 (cpu); fd_blocks B/P 2055844/5 (7 h); ode steps 5/10/20/100 2055846–9; ode w 1.5/2/3 2055850–2; ode seeds 0–2 2055853–5; sde seeds 0–2 2055856–8; sde 100/200 steps 2055859/60; noise chains 2055861–4.
- **Sampler sweep results** (owt_glp, 256 seqs, ODE, KL band late):

  | run | B0 | B7 | B15 | F (all blocks) | T (readout) |
  |---|---|---|---|---|---|
  | 5 steps | 0.604 | 0.224 | 0.538 | 3.83 | 3.14 |
  | 10 steps | 0.604 | 0.225 | 0.543 | 3.82 | 3.17 |
  | 20 steps | 0.604 | 0.226 | 0.544 | 3.81 | 3.17 |
  | 50 steps | 0.604 | 0.226 | 0.544 | 3.80 | 3.18 |
  | 100 steps | 0.605 | 0.226 | 0.545 | 3.80 | 3.18 |
  | w 1.5 (50 steps) | 0.601 | 0.214 | 0.526 | 3.49 | 2.89 |
  | w 2.0 | 0.602 | 0.210 | 0.530 | 3.38 | 2.81 |
  | w 3.0 | 0.604 | 0.211 | 0.557 | 3.35 | 2.85 |
  | seed 1 (50 steps) | 0.604 | 0.226 | 0.546 | 3.81 | 3.18 |

  - **Steps do not matter** (5 → 100 changes KL by less than 1%). The learned flow is nearly straight and the conditional is narrow; the generator behaves almost like a regressor at this point in training. This is a design-relevant finding: few-step sampling is free.
  - **Guidance helps the complete stack** (F: −11% KL at w = 2; ΔCE 3.58 → 3.17) and saturates by w = 3. It does nothing for single blocks.
  - Seed-to-seed variation is tiny.
  - SDE runs are still going. The position curves are flat across 32–255 (no growth of error with context).
