# Scale-2 state (GPT-2): VAE v2 and DiT-B, as of 2026-11-22

Snapshot of the latest trained GPT-2 models on Explorer. "Verified" means checked by read-only `ls`/`grep` on Explorer on 11-22; everything else comes from the repo, `configs/scale2.yaml`, `outputs/scale1_joblog.md` and project notes. Control for everything below is the scale-1 series (S1-vae256 / S1-ldm256-mu).

## Paths (verified)
All under `/scratch/biggs.s/specdec_af/outputs/`.

| Artifact | Path | Size | Finished |
|---|---|---|---|
| VAE v2 | `train/S2-vae256/checkpoints/final.pt` (+ `step_*.pt` every 5k, last 960k-995k kept) | 560 MB | 11-01 22:02 |
| VAE v2 latents (mu, logvar) | `latents/S2-vae256/` | 2 x 184 MB | 11-01 22:07 |
| DiT-B head-KL | `ldm/S2-ldm256-B/checkpoints/final.pt` | 3.2 GB | 11-03 20:16 |
| DiT-B flow-only | `ldm/S2-ldm256-B-flow/checkpoints/final.pt` | 3.2 GB | 11-03 20:13 |
| DiT evals | `ldm/<run>/eval_step100000_{v2,train}/` (`summary.txt`, `metrics.json`, PNGs) | | 11-03 |

Run dirs also hold `training_log.csv`, `training_summary.json`, `inflight.jsonl`, `wandb_url.txt`. VAE wandb run: `d251c5b44c8b`. Explorer repo is at commit `973c438` (e8 branch state).

## VAE v2 (`S2-vae256`)
- **Architecture** (`specdec_af/models/vae.py`): MLP encoder tower d_chunk -> 2048 -> 1024 -> 512 (LayerNorm + GELU) with mu/logvar heads; d_latent 256 per block x 12 blocks = 3,072 dims/position; decoder has a 64-d block embedding. **46,596,096 params, 23,254,016 in the decoder** (verified, `training_summary.json`).
- **Loss** (verified): mode `option_d`; block weights 4.0 on blocks 0 and 11, 1.0 elsewhere, grid normalized to mean 1 (norm factor 1.537); terminal-logit KL lambda 0.1; beta_max 0.003 annealed over 400k steps; free bits 0.1; grad clip 1.0; cosine LR to 0.1x (final LR 5e-5); ChunkNorm.
- **Budget** (verified): 1,000,000 steps, batch 256, not resumed, wall 20,813 s (5.8 h). Config: `configs/scale2.yaml` over `scale1.yaml` over `default.yaml`.
- **Data coverage**: 1M steps x 256 = 256M (position, block) items = ~21.3M positions = ~171M tokens, **about 8.5% of the 2B-token corpus** (earlier "one pass" claim was 12x off).
- **Final val** (verified): recon 0.523 (S1 0.404), weighted recon 0.491, terminal MSE (unnorm) 5.61 (S1 1.26), logit KL 0.416.
- **Notes-sourced results**: top-1 train/val 0.719/0.713 (S1 0.563/0.534), WikiText OOD 0.623 (S1 0.460); floor dims 1,280 (S1 889); active units 256/256 in every block; LAMBADA acc 0.074 (S1 0.016), HellaSwag agreement 0.883. DiT eval floor decode(mu): top-1 0.713 / KL 0.423.
- **Known regression**: mid-block recon worse than S1 (unweighted MSE 0.495 vs 0.378); KL moved into blocks 0 and 11 (~545-570 per edge block vs ~295-325 in the middle at step 1M, verified in `training_log.csv`); spliced floor 0.191 vs 0.212 while terminal floor improved 0.354 vs 0.270.

## DiT-B pair (`S2-ldm256-B`, `S2-ldm256-B-flow`)
- **Architecture**: DiT-B, depth 12, d_model 768, 12 heads; **159,276,544 params** (verified). Latent interface: drop dead dims (1,288 dead, 1,784 live), per-dim standardization, trainable MDLM encoder blocks 0-1 at 0.1x LR; bf16; cosine LR.
- **Training** (verified): 100,000 steps, batch 256, on `latents/S2-vae256` with `vae_checkpoint=S2-vae256/final.pt`. B (head-KL, lambda 0.1, head_t_power 2) resumed from `step_098899.pt`, wall 38,320 s; flow (lambda 0) resumed from `step_092876.pt`, wall 37,836 s. Flow loss weights blocks 0/11 x4.
- **Eval at step 100k** (`eval_step100000_v2/summary.txt`, 5000 positions, 50 sampler steps, w=1.0, EMA, z_source=mu):

| | head-KL | flow-only | reference |
|---|---|---|---|
| mfull top-1 (agree w/ GPT-2) | 0.327 | 0.319 | VAE floor 0.713 |
| true next-token acc, mfull | 0.183 | 0.179 | GPT-2 0.397, floor 0.354 |
| true ppl, mfull | 250 | 274 | GPT-2 26.3, floor 41.0 |
| m0 true ppl | 3620 | 3858 | |
| shuffled-context top-1 | 0.025 | 0.024 | null 0.018 |
| CFG w=2, mfull: true top-1 / ppl | 0.195 / 186 | 0.182 / 202 | |
| K=8 readout @ w=1: true top-1 / ppl | 0.219 / 117 | 0.194 / 128 | |
| val-train loss gap | 0.0076 | 0.0072 | nn_ratio 1.12 / 1.11 |

  Head-KL is modestly better on every readout; sampler step count (25/50/100) barely matters. Conditioning is used (shuffled context collapses to null).
- Single-block substitution (notes): dit_0 dCE 0.206/0.202 (S1 0.287), dit_11 0.215/0.222. Remaining gap is the joint 12-block sample and the terminal slot.

## Open issues
1. VAE coverage (8.5%) and mid-block regression -> VAE v3 (below).
2. DiT was trained on v2 latents; any new VAE requires a latent re-export and a new DiT.
3. No bf16 DiT parity check done.
4. The S2 launch command is not recorded in the repo (reconstruct from `scripts/slurm/README.md` S1 pattern + `configs/scale2.yaml`).
5. The latents export is 30,000 positions (`mu.npy` 184 MB = 30,000 x 3,072 fp16; `index.json`: 10,000 val + 20,000 train). It is not DiT training data: both DiTs trained with `data_source: stream`. See `ldm_data_and_latent_interface_1128.md`.

## Reproduce / extend
`scripts/slurm/submit_train.sh` -> `python -m specdec_af.training.train` with `CONFIG=configs/scale2.yaml RUN_NAME=<name> N_STEPS=<n> BETA_ANNEAL_STEPS=<n>`; optional `BLOCK_WEIGHT`, `BETA_MAX`, `D_LATENT`. Default 4 h wall, `RESUME=auto`. Resume guards reject changed `loss_weights` (`train.py:566-578`), so v3 is a fresh run.
