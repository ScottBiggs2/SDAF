# Dead-dim mask ablation (S2 VAE, DiT-B, 5k steps) — started 2026-11-28

## DECISION (2026-11-28, Scott): dead-dim mask retired; `drop_dead: false` is the default
Scott judged `drop_dead: false` clearly better. When he made this call, training job 12220597 had finished (32:51) and the two suite evals (12220598/9) were still queued, so the suite numbers below come after the decision. Per-dim standardization stays.

What changed:
| Where | Change |
|---|---|
| `specdec_af/ldm/dit.py` `LatentInterface.fit` | `drop_dead` default `True` → `False`; module and fit docstrings say why. Both the `llama1b` branch (main checkout) and `llama1b-integ` (`.claude/worktrees/integ`) |
| `configs/scale2.yaml` | `drop_dead: true` → `false` (both trees) |
| `configs/llama1b.yaml` (integ; `llama1b_d256/_d512_r3/_d1024` inherit it via `base:`) | `drop_dead: true` → `false` |
| `configs/scale2_nomask.yaml` | comment only: now redundant, kept as provenance for this run |
| `train_ldm.fit_latent_interface` | unchanged; it already treats a missing key as `False` |
| Tests (`tests/test_scale2_ldm.py`) | unchanged; they pass `drop_dead=True` explicitly to test the mask path; 5/5 pass in both trees |

Synced by scp (md5-verified) to every cluster checkout:
- Explorer `/home/biggs.s/sdaf-gpt2/SDAF` (rev8-ldm; the copy is now uncommitted local changes)
- Explorer `/home/biggs.s/sdaf-llama`
- AICR `/home/biggs_s_neu/SDAF`

Before the edit, every cluster copy was md5-identical to its local source, so nothing that existed only on a cluster was overwritten.

Queued jobs at the time:
- Explorer `sw-d256/d512/d512_r3/d1024` (12177317–20, `sweep_devel.sbatch`): the DiT probe stage reads `configs/llama1b.yaml` when it starts and launches fresh runs (no `--resume`), so it will now fit without the mask.
- AICR `vae-main` (1906989): VAE stage; the interface is not involved, but any later DiT stage will pick up the new config.
- Explorer evals 12220598/9: the interface is loaded from each checkpoint, so they are unaffected.

**Caveats for future sessions:**
- `train_ldm` refuses to resume when `latent_interface` differs from the checkpoint's config. A run started with the mask (S2-ldm256-B, S2-ldm256-B-flow, or anything launched before 11-28 with `drop_dead: true`) can only be resumed with an explicit override back to `true`.
- Existing checkpoints keep their saved `keep` buffer and still decode with the mask. Their `LatentLDM.sample` evals carry the dead-coordinate mismatch (ε vs t·ε).
- Comparisons with S2 DiT concept results computed over the 1,784 live coordinates (`LiveCoords`) are not like for like with new runs, which have 3,072 coordinates.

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
