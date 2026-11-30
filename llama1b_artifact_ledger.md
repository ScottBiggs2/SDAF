# Llama-3.2-1B-Instruct VAE / DiT: artifact ledger (where everything is)

Model: `meta-llama/Llama-3.2-1B-Instruct` (GLP used the base model: deliberate deviation, state it in the report). Updated 2026-11-30 17:50.
AICR user `biggs_s_neu`, Explorer user `biggs.s`. Code: repo `main` (`COMMIT` file in `~/SDAF` on AICR and `~/sdaf-llama` on Explorer). The GPT-2 pipeline lives in separate paths (`~/sdaf-gpt2`, `/scratch/biggs.s/specdec_af`, `/scratch/biggs.s/huggingface_cache`); `aicr_env.sh` refuses to run a Llama job against it (`scripts/aicr/assert_llama_env.py`).

## Inputs (frozen)
| What | AICR | Explorer |
|---|---|---|
| Instruct snapshot `9213176726f5...` | `/scratch/biggs_s_neu/hf_cache/hub/models--meta-llama--Llama-3.2-1B-Instruct` | `/scratch/biggs.s/hf_cache/hub/models--meta-llama--Llama-3.2-1B-Instruct` |
| Token array, full (7,897,134,782 tokens, 30,969,156 seqs, uint32, sha256 `c6a4581e...0f460c`) | `/scratch/biggs_s_neu/specdec_af_llama/tokens/l1b/{train,val}.npy` (30 G) | not present (400M-token slice only: `/scratch/biggs.s/specdec_af_llama/tokens/l1b`, 1.6 G) |
| Instruct cache (ChunkNorm `chunk_norm_stats.pt` 4.6 MB, shards 0-19 train slice, 20-29 val; roundtrip 1.0) | `.../specdec_af_llama/cache_l1b` (30 G) | `/scratch/biggs.s/specdec_af_llama/cache_l1b` (slice-based, sweep use only) |
| WikiText-103 OOD cache | `.../cache_l1b_wt` (9.7 G) | none |
| Base-model caches (superseded, kept) | `.../cache_l1b_base` (30 G), `cache_l1b_wt_base` (empty) | none |

## VAE run `vae_v3_rtx` (the run that feeds the DiT)
- Recipe: d_latent 512, hidden 4096, 2 residual blocks, 402,007,040 params; global batch 8192 (micro 1024), lr 5e-4, beta 0.003 (anneal 400k steps), grad clip 1.0, bf16 autocast, block weights {0:4, 15:4}; **no terminal-readout KL** (removed 11-28, commit ba78168); schedule warmup-stable-decay, nominal 2,343,750 steps; **decay triggered at step 451,580** (linear to 0.1x over 67,737 steps, ends at step 519,317 = about 266M positions).
- Run dir (AICR): `/scratch/biggs_s_neu/specdec_af_llama/outputs/train/vae_v3_rtx/`
  - `checkpoints/step_*.pt` resume checkpoints with optimizer (4.8 GB each, newest 3 kept, scratch only) -> **`checkpoints/final.pt`** (4.8 GB, written when the decay ends; this is what the DiT loads)
  - `milestones/step_00023438.pt`, `step_00234375.pt` (weights only, 1.6 GB each; the 0.2 milestone is at step 468,750)
  - `launch_effective.env` (LR=5e-4), `launch_provenance.txt` (one line per link), `manifest.json`, `training_log.csv`, `inflight.jsonl` (+ `inflight_figs/`), `training_summary.json`, `DECAY_NOW`, `ACTIVE_LINK` (lock; removed when a link ends)
- W&B: project `specdec-af-llama1b`, run `f96803c3b313` (https://forge.coreweave.com/wandb/scottbiggs2001-northeastern-university/specdec-af-llama1b/runs/f96803c3b313)
- /work mirror (written at the end of every link; milestones, final, manifest, logs; never resume checkpoints): `/work/neu/p2026_0038_neu/biggs_s_neu/llama1b/outputs/train/vae_v3_rtx` (3.1 G now; 196 GB free on /work)
- Links so far (elastic, same run, one W&B run): 1 = 1971500 rtx-devel 2xRTX (steps 0-90,736), 2/3 = 1983103 b200-devel 2xB200 (to 427,392, about 13k pos/s), 4 = 1984431 rtx-batch 1xRTX (from 427,392; world 2 -> 1 resume, data chunk 53,424). Next links are queued as 6 shapes each; the first to start cancels its siblings.
- In-flight top-1 (val): 0.38 @25k, 0.47 @50k, 0.50 @75k, 0.52 @175k-325k (plateau at constant lr; the decay is what moves it). Not comparable with the sweep (those arms trained with the readout KL).

## Other VAE runs (AICR `outputs/train/`, 122 G total; scratch is purged after 30 days)
- `smoke_vae_*`, `rehearsal_vae` (chain rehearsal, mirror deleted), `sweep_vae_v3_*` (9 arms, all failed at start on 11-24, empty), kept only as provenance.
- Explorer `/scratch/biggs.s/specdec_af_llama/outputs/train/sweep_vae_v3_x_d512_{lr5e-4,lr2e-3,w2,flat}`: the four finished 20k-step arms (global batch 2048, trained WITH the readout KL): top-1 0.688 / 0.360 / 0.405 / 0.417.

## DiT (planned; fill in when the VAE finishes)
- VAE input: `.../outputs/train/vae_v3_rtx/checkpoints/final.pt` (sha256 recorded in each DiT's manifest)
- Latent table (index.json, mu.npy) is exported inside each DiT chain's first link to `.../outputs/latents/<run>_src/`
- Runs: `dit_B_plain`, `dit_L_plain` -> `.../outputs/ldm/<run>/` (checkpoints, milestones, final.pt, manifest, inflight.jsonl, samples/), W&B project `specdec-af-llama1b`, groups `dit-B` / `dit-L`
- Recipe: flow objective, plain DiT (no head-KL, no dead-dim mask since 11-28), Instruct conditioner (blocks 0-1), global batch 4096 (micro 512), lr B 1e-4 / L 7e-5 (unvalidated at this batch), wsd, nominal 122,070 steps (0.5B positions)

## Scratch usage worth cleaning later (not touched)
- AICR `outputs/ldm/` 252 G: `smoke_dit_*` (8 dirs). Candidates for deletion once nothing references them.
- AICR `outputs/latents/smoke_vae_*` 2.9 G.

## Queue (2026-11-30 17:50)
- AICR `vae-main` 1906989 (8xB200, cosine, run `vae_v3_main`): still pending; will be cancelled if the VAE above finishes first.
- AICR `vae_v3_rtx` current link 1984431 (1xRTX, 2 h) + 6 queued next-link seeds (1991155-1991160).
- Explorer: nothing of mine queued (the `vae_v3_exp` seeds were cancelled; `/scratch/biggs.s/specdec_af_llama_full` holds only `outputs/launch/vae_v3_exp.env` and logs).
