# Dead-dim mask ablation (S2 VAE, DiT-B, 5k steps) — started 2026-11-28

## DECISION (2026-11-28, Scott): dead-dim mask and both head-KL terms REMOVED; one branch (`main`)
This section supersedes an earlier same-day version (which only made `drop_dead: false` the default).

**Why.**
- *Dead-dim mask:* Scott judged `drop_dead: false` clearly better from the 5k A/B in-flight evals (training job 12220597 finished in 32:51; the suite evals 12220598/9 came later).
- *Head-KL terms:* Scott: they "don't do anything".
- Per-dim standardization stays; Scott discussed it and considers it correct.

**What was removed** (on `main`; the trainers refuse the removed options):
| Removed | Where | Behaviour now |
|---|---|---|
| Dead-dim mask (`latent_interface.drop_dead`, `dead_kl`) | `ldm/dit.py` `LatentInterface.fit(mu)` (standardization only, every dim); `ldm/train_ldm.py` `fit_latent_interface`, `check_removed_options` | `drop_dead: true` or any `dead_kl` → `ValueError`; `drop_dead: false` is accepted. The `keep` buffer stays so pre-11-28 checkpoints load and decode as trained. |
| DiT decode-through-head KL (`HeadLoss`, `ldm.loss_weights.terminal_logit_kl`, `head_t_power`, `--terminal-logit-kl`, `head_kl` CSV column) | `ldm/train_ldm.py` | `terminal_logit_kl > 0` → `ValueError`; 0 accepted; `head_t_power` ignored. |
| VAE terminal-readout KL (`losses.terminal_logit_kl`, `vae.loss_weights.terminal_logit_kl`, `--terminal-logit-kl`, `train/logit_kl`, `val_logit_kl`) | `training/losses.py`, `training/train.py` | `resolve_loss_weights` raises on > 0 and drops a 0. |

Also updated:
- configs `scale2.yaml` and `llama1b.yaml` (the `llama1b_d*` configs inherit via `base:`); `configs/scale2_nomask.yaml` deleted (its run's `training_summary.json` records the config);
- launchers: `scripts/aicr/{_train_core.sh, submit_all.sh, train_dit.sbatch, devel_smoke.sbatch, e2e_cpu_smoke.sh, README.md}`, `scripts/slurm/{submit_train.sh, submit_train_ldm.sh}`;
- tests.

**Branches** (same day):
- Everything was consolidated onto **`main`**: `llama1b-integ` + `llama1b` (with the WIP and notes from earlier sessions) + `rev8-ldm`'s e8/e9 commits.
- `rev8-ldm` is kept as tag `archive/rev8-ldm`.
- The merged agent/feature branches and worktrees were deleted.
- Cluster checkouts follow `main`; see the sync log below.

**Caveats for future sessions:**
- **VAE comparisons now differ by the readout KL.** Every VAE trained before 11-28 used it at λ 0.1: S2-vae256, the AICR and Explorer `sweep_vae_v3_*` arms, and smoke VAEs. vae-main (AICR 1906989) and the Explorer `sw-d*` arms (12177317–20) start without it, so comparisons against older VAEs carry that difference.
- **DiT comparisons have the same issue.** S2-ldm256-B trained with the head-KL (λ 0.1) and the dead-dim mask; S2-ldm256-B-flow with the mask only.
- **Old runs can't be resumed.** Both trainers refuse a resume when `loss_weights` or `latent_interface` differs from the checkpoint's config, and the removed options can no longer be set, so pre-11-28 runs with λ > 0 or the mask cannot be resumed on `main`. Use `archive/rev8-ldm` if that is ever needed.
- **Old masked checkpoints still sample with the mismatch.** They decode with their saved mask, and `LatentLDM.sample` still leaves their masked coordinates at ε (training saw t·ε). `concepts/velocity.py` `fix_dead` handles it for the concepts code.
- **Coordinate counts differ.** S2 concept results were computed over 1,784 live coordinates (`LiveCoords`); new DiTs have every coordinate live.

## Question
What does the latent interface's dead-dim mask (`drop_dead`, `LatentInterface` in `specdec_af/ldm/dit.py`) do to the DiT? Per-dim standardization stays as is (Scott: discussed and correct).

Why the mask is suspect (from the 11-28 code read):
1. **Wrong test for "dead".** A dim counts as dead if its mean KL is ≤ the free-bits value + 0.01, which is 0.11 nats. Free bits removes the gradient below 0.1 nats, so those dims carry up to about 0.1 nats each at no cost to the VAE. S2 has active units at 256/256 in every block (Var(μ) > 0.01), so all 1,288 "dead" dims have nonzero variance in μ.
2. **Mismatch between training and sampling.** Dead coordinates get zero loss weight, so the DiT's output on them is exactly 0. During training their input is t·ε; during Euler sampling they stay at ε, so the network sees unit-variance noise where training had about 0 near t = 0. `LatentLDM.sample` (used by the suite and in-flight eval) has no `fix_dead`; `concepts/velocity.py` does.
3. **Hidden cost.** The eval floor is `decode(raw μ)`, so the cost of pinning dead dims to their mean is counted in the DiT gap.

## Design
| | Control | Ablation |
|---|---|---|
| Run | `S2-ldm256-B-flow`, `step_005000.pt` (existing) | `S2-ldm256-B-flow-nomask5k` (new) |
| Config | `configs/scale2.yaml` | `configs/scale2_nomask.yaml` (= scale2 + `latent_interface.drop_dead: false`) |
| Interface | 1,784 live / 1,288 dead, standardized | 3,072 live, standardized |
| VAE / latents | S2-vae256 `final.pt` / `outputs/latents/S2-vae256` | same |
| DiT | DiT-B (159.3M), MDLM blocks 0–1 trainable at 0.1× LR, block weights {0: 4, 11: 4}, head-KL λ = 0 | same |
| LR | cosine over 100k (factor ≈ 0.997 at step 5k) | constant, 5k steps (factor 1.0); difference < 0.5% |
| Precision / hardware | bf16, L40S (`sharing`) | bf16, L40S (`sharing`) |
| Seed / data | seed 0, stream seed 1302, bs 256 | same |

Control arm = the flow-only run (pure flow target; the mask acts on the flow loss).

**Readout.** Both checkpoints are scored with `evaluate_ldm suite --weights raw` on the 5,000 fixed val positions, 50 Euler steps, w = 1, on V100. **The weights must be raw:** at 5k steps the EMA (decay 0.9999) is still about 60% initial weights; the control's EMA in-flight top-1 at 10k is only 0.03. Validation flow loss is **not** comparable across the arms, because the loss mask changes which dims are averaged. Compare decoded metrics only: top-1 / KL / ppl per condition, gap to floor, recon cosine by block.

## Log
- 11-28: configuration written; `configs/scale2_nomask.yaml` copied to the Explorer repo (branch rev8-ldm, the code the control ran on). Submitted:
  - `12220597` dit-nomask: training on `sharing` L40S. Self-chaining via `chain_train_ldm.sh`, CHAIN_LEFT=2, MAX_WALL_MINUTES=45. The control ran at about 0.38 s/step, so 5k steps should fit in one job. Env: N_STEPS=5000, LR_SCHEDULE=constant, TERMINAL_LOGIT_KL=0, DIT_SIZE=B, INFLIGHT_EVERY_STEPS=0, W&B group `s2-deadmask`.
  - `12220598` eval-mask5k: suite on the control's `step_005000.pt`, raw weights, V100, wrote to `S2-ldm256-B-flow/eval_step5000_raw` (W&B off, so the control run's post/* stays untouched).
  - `12220599` eval-nomask5k: the same suite on the ablation's `final.pt`, afterok on 12220597 → `S2-ldm256-B-flow-nomask5k/eval_step5000_raw`.
  - **Check at startup:** the log should show `live_dims` 3,072 / `dead_dims` 0 and 159,276,544 DiT params.
  - **If training needs a second chain hop,** 12220599 will fail on a missing `final.pt`. Resubmit it by hand.
