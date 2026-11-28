# DiT data path, val set, and the latent interface (dead dims + standardization) - 2026-11-28

Catch-up document. Everything here was read from the code (`specdec_af/ldm/train_ldm.py`, `specdec_af/ldm/dit.py`, `specdec_af/ldm/data.py`, `specdec_af/export_latents.py`, `configs/*.yaml`) or from the Explorer run records (`training_summary.json` of `S2-ldm256-B` and `-B-flow`, `latents/S2-vae256/index.json`). Where something is my inference, it says so.

## 1. Where the DiT's training data comes from

**Streamed, not exported.** Both v2 DiT runs have `data_source: stream` in their saved config (`training_summary.json`). The producer-consumer path (`specdec_af/data/stream.py`, `ldm/data.py:build_stream_batches`) runs live GPT-2 on token windows from `tokens/s1/train.npy` (`n_pos` 32, seed 1302), encodes the traces with the **frozen VAE**, and yields μ (`z_source: mu`) as the latent batch. This is the same producer the VAE trained on. `StaticLatentBatches` (training from the export) exists too, selected by `data_source: static`; it is used for overfit smokes (`max_train_rows`), not for the real runs.

So the answer to "do we need an export to train the DiT?" is no.

## 2. Why an export still exists, and what is in it

`train_ldm.py` always builds a `LatentTable` from `latents_dir` (`train_ldm.py:395`) even when streaming. The table is used for three things:

| Use | Where | Needs the export? |
|---|---|---|
| **Val set**: the fixed 5,000 val positions (`val_positions: 5000`) | `table.eval_rows(...)` -> `Validator` (`train_ldm.py:402-403`) | As coded, yes. The *positions* are the VAE report's pinned val set (first 5k positions of the pinned val shards in `PositionSet` order; `eval_rows` raises if the export and the cache disagree). But their latents (μ, logvar) are read from the export, so the set must be re-encoded by whatever VAE the DiT sits on. |
| **Interface fit**: statistics for the dead-dim mask and standardization (section 3) | `fit_latent_interface` (`train_ldm.py:187-209`): samples up to `fit_rows` (100k) from the export's *train* rows | As coded, yes. Only 20,000 train rows exist in the S2 export, so the fit used 20k rows, not 100k. |
| **Guard**: stream mode checks the VAE checkpoint's sha256 against the export's `index.json` (`train_ldm.py:377-380`) | `build_train_source` | Yes: it stops you pairing a DiT stream with the wrong VAE. |

**Contents of `latents/S2-vae256`** (verified on Explorer): `mu.npy` and `logvar.npy` for **30,000 positions** (fp16, [30000, 3072], 184 MB each); `index.json` says 10,000 are val positions and 20,000 train (from the cache `cache_s1` shards; the export is produced by `python -m specdec_af.export_latents`).

**Consequence:** the export is a derived cache of (a) the fixed val set and (b) a small train sample for the interface fit. It carries no training signal. Because it is derived from a VAE, a new VAE needs a new export under the code as it stands.

**You are right that the export is conceptually unnecessary.** It could go if two things change in `train_ldm.py`: encode the val positions on the fly with the frozen VAE (the positions are already pinned), and fit the interface from the first N stream batches. That is a code change, not something that exists today. The sha guard would go with it (it would be moot).

## 3. The latent interface: dead-dim mask + per-dim standardization

> **Update, 11-28 (later the same day):** the dead-dim mask has been **removed** from the code (setting `drop_dead: true` now raises), along with both head-KL terms. See `dead_dim_ablation_1128.md`. The statement below that a dim at the floor "carries no information" is **wrong**: free bits removes the gradient below 0.1 nats, so those dims carry up to about 0.1 nats each at no cost to the VAE, and S2 had AU 256/256. Per-dim standardization stays (Scott confirmed it was intended).

Class `LatentInterface` (`specdec_af/ldm/dit.py:309-348`). It maps the VAE's raw latent z to the DiT's coordinates x and back. It holds three buffers per (block, dim): `mean`, `std`, `keep` (bool), saved inside the DiT checkpoint.

```
encode(z) = keep ? (z - mean) / std : 0        # DiT trains and samples in x
decode(x) = keep ? x * std + mean : mean       # back to raw z for the VAE decoder
```

**Fit** (`LatentInterface.fit`, called once at the start of a fresh run on the export's train rows):
- **Dead dims.** Per (block, dim), mean KL over rows: `KL = 0.5 * (mu^2 + exp(logvar) - 1 - logvar)`. A dim is dead if mean KL <= `dead_kl`, which defaults to the VAE's free-bits value + 0.01 (0.1 + 0.01 = 0.11 nats for the S2 VAE). Free bits clamps per-dim KL at 0.1 in the loss, so a dim at the floor is one the VAE did not use: its posterior matches the prior and carries no information. Result for S2: **1,288 dead / 1,784 live** of 3,072 dims.
- **Standardization.** `mean` = per-(block, dim) mean of μ, `std` = per-(block, dim) std of μ, clamped at >= 1e-3. Every live dim becomes zero-mean, unit-variance in the DiT's coordinates.
- Dead dims are pinned to 0 in x (the DiT never models them) and decode to the dim's mean (so the VAE decoder sees a constant there).
- Flow loss is also masked by `keep`, so the DiT is not trained on dead dims (`train_ldm.py:171`).

**Why it exists (provenance).**
- `halloween_todos.md` (your wishlist) lists, under the VAE, "Retrain w/ latent dim 256 with fixed free bits/beta to reduce the odds of dead dimensions", and, as a separate item, "Apply the Stable Diffusion trick (here or to the DiT system)".
- The 11-01 plan (`we-are-getting-ready-tidy-breeze.md`, rewritten from that wishlist; summarized in my project notes) turned the second item into "latent interface: drop dead dims, then standardize". `configs/scale2.yaml` describes it as "the SD latent-scale trick, per dim".
- S1-vae256 left about 920 of 3,072 dims at the free-bits floor (`outputs/scale1_joblog.md`), which is the practical motivation for masking.

**Where it conflicts with an earlier decision, and what I could not find.**
- **D13 (10-21, `ldm_brainstorm_1014.md` section 4.3):** "Latent untransformed ... no standardization, no scale factor", which superseded per-dim standardization (D5). D13 was never marked as amended in the brainstorm or `agent_plan_rev8.md` (both still say "z untransformed").
- **Stable Diffusion** uses a single global scalar (0.18215), not per-dim whitening. Per-dim standardization is closer to GLP, which D5 followed and D13 rejected.
- **Dead-dim dropping** is not part of the SD trick at all. It is a masking step added in the same plan. I found no decision record (no D-number) approving either piece specifically, only the 11-01 plan listing them. Treat both as agent-implemented from a wishlist line, not as a recorded choice, unless you remember otherwise.
- The interface is a *fixed* affine map (per-dim shift and scale) plus a mask; it is applied in the training loss and sampler path and is stored in the checkpoint. The mask is the part that is not invertible: dead dims decode to a constant, not to a sample.
- Relevant to your earlier distinction (fixed affine coordinate change = loss only; architectural commitment = inference path): standardization is the former, the dead-dim mask is closer to a commitment because decode drops those dims from the model.

## 4. What this means for a DiT on VAE v3

- The interface must be **refit** on v3: dead dims, means and stds all depend on the VAE. With the new loss weights (edge blocks 2, mid 1) and 5M steps, the dead-dim count will differ from 1,288.
- Under the current code a v3 export (30k positions, same recipe) is required for the val set, the fit and the sha guard. That is a few-minute small job.
- Options: (A) keep the interface as is (per-dim standardize + dead mask) and refit; (B) revert to D13 (raw z, no interface), which is the config with `latent_interface: {}` (the interface then stays the identity, per `is_identity`); (C) remove the export dependency in code as above. These are independent of each other.

## 5. Corrections to my earlier statements
- I said the v2 export was 15,000 positions in fp32. It is 30,000 positions in fp16 (10k val + 20k train).
- I said the DiT "needs the re-exported latents" as if for training. Training is streamed. The export is needed only for the val set, the interface fit and the sha guard, as coded.
- I said the interface was fit on up to 100k rows. `fit_rows` is 100,000 but the export only has 20,000 train rows, so the fit used 20,000.
