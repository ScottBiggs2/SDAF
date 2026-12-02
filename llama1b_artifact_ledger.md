# Llama-3.2-1B-Instruct VAE / DiT: artifact ledger (where everything is)

Model: `meta-llama/Llama-3.2-1B-Instruct` (GLP used the base model: deliberate deviation, state it in the report). Updated 2026-12-01 19:30.
AICR user `biggs_s_neu`, Explorer user `biggs.s`. Code: repo `main` (`COMMIT` file in `~/SDAF` on AICR and `~/sdaf-llama` on Explorer). The GPT-2 pipeline lives in separate paths (`~/sdaf-gpt2`, `/scratch/biggs.s/specdec_af`, `/scratch/biggs.s/huggingface_cache`); `aicr_env.sh` refuses to run a Llama job against it (`scripts/aicr/assert_llama_env.py`).

## Inputs (frozen)
| What | AICR | Explorer |
|---|---|---|
| Instruct snapshot `9213176726f5...` | `/scratch/biggs_s_neu/hf_cache/hub/models--meta-llama--Llama-3.2-1B-Instruct` | `/scratch/biggs.s/hf_cache/hub/models--meta-llama--Llama-3.2-1B-Instruct` |
| Token array, full (7,897,134,782 tokens, 30,969,156 seqs, uint32, sha256 `c6a4581e...0f460c`) | `/scratch/biggs_s_neu/specdec_af_llama/tokens/l1b/{train,val}.npy` (30 G) | not present (400M-token slice only: `/scratch/biggs.s/specdec_af_llama/tokens/l1b`, 1.6 G) |
| Instruct cache (ChunkNorm `chunk_norm_stats.pt` 4.6 MB, shards 0-19 train slice, 20-29 val; roundtrip 1.0) | `.../specdec_af_llama/cache_l1b` (30 G) | `/scratch/biggs.s/specdec_af_llama/cache_l1b` (slice-based, sweep use only) |
| WikiText-103 OOD cache | `.../cache_l1b_wt` (9.7 G) | none |
| Base-model caches (superseded, kept) | `.../cache_l1b_base` (30 G), `cache_l1b_wt_base` (empty) | none |

## VAE run `vae_v3_rtx` (COMPLETE 2026-11-30 20:38; this is the VAE the DiTs use)
- Recipe: d_latent 512, hidden 4096, 2 residual blocks, 402,007,040 params; global batch 8192 (micro 1024), lr 5e-4, beta 0.003 (anneal 400k steps), grad clip 1.0, bf16 autocast, block weights {0:4, 15:4}; **no terminal-readout KL** (removed 11-28); warmup-stable-decay, nominal 2,343,750 steps, **decay triggered at step 451,580**, ended at **step 519,317 = 265,890,304 positions** (11.7 h of training across 8 links on 2xRTX / 2xB200 / 1xRTX; worlds 2 -> 2 -> 1 -> 2, all elastic, one W&B run).
- Final numbers: val recon 0.4429 (weighted 0.398), val KL 2.45, terminal_mse 1.152; in-flight (val) **top-1 0.5285, top-5 0.5755, KL(teacher||student) 0.976**, min recon-cos 0.866, 8192/8192 latent units active, 343 dims at the free-bits floor, latent KL total 20,076. Top-1 trajectory: 0.38 @25k, 0.50 @75k, 0.52 @175k-325k (plateau), 0.529 @500k (the decay added about +0.007). NOT comparable with the 11-27 sweep arms (top-1 0.69), which trained with the terminal-readout KL that was removed 11-28.
- Run dir (AICR): `/scratch/biggs_s_neu/specdec_af_llama/outputs/train/vae_v3_rtx/`
  - **`checkpoints/final.pt`** (4,828,728,345 B, step 519,317; sha256 prefix `31fd59fdbf273305`, also `outputs/launch/vae_v3_rtx.final.sha16`); resume checkpoints `step_00483944/496152/508312.pt` (4.8 GB, scratch only)
  - `milestones/step_00023438.pt`, `step_00234375.pt`, `step_00468750.pt` (weights only, 1.6 GB each)
  - `launch_effective.env` (LR=5e-4), `launch_provenance.txt` (one line per link), `manifest.json` (git commit of the last link `516ea2e`; the code changed between links only by unrelated commits, see git log), `training_log.csv`, `inflight.jsonl` + `inflight_figs/`, `training_summary.json`, `DECAY_NOW`
- W&B: project `specdec-af-llama1b`, run `f96803c3b313` (https://forge.coreweave.com/wandb/scottbiggs2001-northeastern-university/specdec-af-llama1b/runs/f96803c3b313)
- /work mirror (verified 21:26): `/work/neu/p2026_0038_neu/biggs_s_neu/llama1b/outputs/train/vae_v3_rtx/` = `checkpoints/final.pt` + the 3 milestones + manifest/logs, 9.1 GB; /work has 190 GB free.
- Still to do for the VAE: E1/E2 + substitution + glp_compare + benchmarks (eval-suite dry run passed on smoke artifacts; real run not yet queued).

## Other VAE runs (AICR `outputs/train/`, 122 G total; scratch is purged after 30 days)
- `smoke_vae_*`, `rehearsal_vae` (chain rehearsal, mirror deleted), `sweep_vae_v3_*` (9 arms, all failed at start on 11-24, empty), kept only as provenance.
- Explorer `/scratch/biggs.s/specdec_af_llama/outputs/train/sweep_vae_v3_x_d512_{lr5e-4,lr2e-3,w2,flat}`: the four finished 20k-step arms (global batch 2048, trained WITH the readout KL): top-1 0.688 / 0.360 / 0.405 / 0.417.

## DiT-B and DiT-L (RUNNING since 2026-11-30 21:26; elastic multi-shape chains, ~22 h in, near-continuous duty)
- Inputs: VAE `final.pt` (sha256 prefix `31fd59fdbf273305`). Launch values `outputs/launch/dit_{B,L}_plain.env` (recorded per run in `launch_effective.env`): N_STEPS 122,070 nominal (0.5B positions), global batch 4096 / micro 512, LR 1e-4 (B) / 7e-5 (L), flow, z_source mu, train_half all, seed 0, lr_schedule wsd (decay not triggered yet; `bash scripts/aicr/decay_now.sh dit dit_B_plain`), no head-KL / dead-dim mask, Instruct conditioner.
- Progress at 2026-12-01 19:25: DiT-B step ~32.3k (26%), DiT-L step ~34.3k (28%) after 7-8 links each (shapes that started: b200-devel 2xB200, rtx-devel 1-2xRTX, rtx-batch 1xRTX). Train loss B 0.715 / L 0.619; val raw loss at 30k: B 0.725 / L 0.633 (EMA still warming: 0.90 / 0.76). In-flight (val subset, 25 Euler steps) top-1 at full prefix: B 0.195 / L 0.203 at step 30k (0.057 / 0.066 at 10k), ppl@mfull 586 / 626 vs teacher 22.3; shuffled-minus-full top-1 -0.16 / -0.18 (the conditioner is used). At about 1.45k steps/h each, the nominal end is ~60 h away; stop earlier with the decay trigger.
- Run dirs (AICR): `/scratch/biggs_s_neu/specdec_af_llama/outputs/ldm/dit_{B,L}_plain/`: `checkpoints/step_*.pt` (resume, newest 3), `milestones/step_00001221/12207/24414.pt` (weights+EMA), `training_log.csv`, `val_history.json`, `inflight.jsonl`, `samples/`, `launch_*`, `wandb_*`, `ACTIVE_LINK` (lock). Latent tables: `outputs/latents/dit_{B,L}_plain_src/`.
- W&B (project `specdec-af-llama1b`): DiT-B run `ad0bf83b2440`, DiT-L run `3cf2770e32e0` (https://forge.coreweave.com/wandb/scottbiggs2001-northeastern-university/specdec-af-llama1b/runs/<id>).
- /work mirror: `/work/neu/p2026_0038_neu/biggs_s_neu/llama1b/outputs/ldm/dit_{B,L}_plain/` (the whole llama1b mirror is 29 GB; /work 171 GB free: watch it, each DiT milestone is multi-GB).
- Evaluations (VAE and DiT): ON HOLD per the user (12-01), the eval suite may be revamped. The dry run on smoke artifacts passed (job 1906996).

## Scratch usage worth cleaning later (not touched)
- AICR `outputs/ldm/` 252 G: `smoke_dit_*` (8 dirs). Candidates for deletion once nothing references them.
- AICR `outputs/latents/smoke_vae_*` 2.9 G.

## Queue (2026-12-01 19:25)
- AICR: DiT-B link 2007306 (2xB200 b200-devel, running) + 6 queued seeds for its next link (2009642-2009647); DiT-L link 2008964 (1xRTX rtx-devel, running) + 6 queued seeds (2009813-2009818).
- AICR `vae-main` 1906989 (separate 1.2B-position VAE `vae_v3_main`): CANCELLED 2026-12-01 (redundant after `vae_v3_rtx`); no `vae_v3_main` run dir was ever created.
- Explorer: nothing of mine queued.
