# Llama-3.2-1B-Instruct VAE / DiT: artifact ledger (where everything is)

Model: `meta-llama/Llama-3.2-1B-Instruct` (GLP used the base model: deliberate deviation, state it in the report). Updated 2026-12-05.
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
- Recipe: d_latent 512, hidden 4096, 2 residual blocks, 402,007,040 params; global batch 8192 (micro 1024), lr 5e-4, beta 0.003 (anneal 400k steps), grad clip 1.0, bf16 autocast, block weights {0:4, 15:4}; **no terminal-readout KL** (removed 11-28); warmup-stable-decay, nominal 2,343,750 steps, **decay triggered at step 451,580**, ended at **step 519,317 = 265,890,304 positions** (11.7 h of training across 4 links: 2xRTX, 2xB200, 1xRTX, 2xRTX; worlds 2 -> 2 -> 1 -> 2, all elastic, one W&B run).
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

## Working set for analysis / evaluation / writing (frozen 2026-12-02)
- **VAE** `vae_v3_rtx` final: `/scratch/biggs_s_neu/specdec_af_llama/outputs/train/vae_v3_rtx/checkpoints/final.pt` (sha256 prefix `31fd59fdbf273305`; mirror `/work/neu/p2026_0038_neu/biggs_s_neu/llama1b/outputs/train/vae_v3_rtx/checkpoints/final.pt`), 519,317 steps, 265.9M positions, in-flight top-1 0.5285.
- **DiT-B** `dit_B_plain`, **PAUSED** (no decay) at step **60,476 / 122,070** (~247M positions, lr 1e-4 constant phase). Use `outputs/ldm/dit_B_plain/saved/step_00060476_resume.pt` (full train state with EMA; sha256 `9dd6d60262c138c4...5258a110`, identical copies on scratch `checkpoints/step_00060476.pt`, scratch `saved/`, and `/work/.../llama1b/outputs/ldm/dit_B_plain/saved/`). Weights+EMA milestones (scratch and /work): steps 1,221 / 12,207 / 24,414 / 36,621 / 48,828. Latent table: scratch `outputs/latents/dit_B_plain_src` and `/work/.../llama1b/outputs/latents/dit_B_plain_src` (961 MB). `PAUSED.md` in the run dir (scratch and /work) has the exact resume command. Last in-flight at 60k: top-1 at full prefix 0.27, ppl 333 (teacher 22.3); val raw loss 0.664, EMA 0.679.

## DiT-L `dit_L_plain` (COMPLETE 2026-12-05 09:51 EST)
- Inputs: VAE `final.pt` above. Launch values `outputs/launch/dit_L_plain.env` / run-dir `launch_effective.env`: N_STEPS 122,070 (0.5B positions), global batch 4096 / micro 512, LR 7e-5 (Llama layers 7e-6), flow, z_source mu, train_half all, seed 0, wsd (decay from step 103,760), no head-KL / dead-dim mask, Instruct conditioner.
- Result: **step 122,070 = 499,998,720 positions**, 99.5 h of training (358,077 s) over 35 elastic links (28 RTX Pro 6000, 7 B200; 19 single-GPU, 16 dual), one W&B run. Final val loss 0.5124 raw / 0.5151 EMA; in-flight (step 122,070) top-1 at full prefix 0.297, null 0.029, shuffled 0.023, ppl 233 (teacher 22.3, VAE floor 54.7), latent cosine 0.750. Top-1 trajectory (mfull): 0.066 @10k, 0.203 @30k, 0.26 @50k, 0.271 @70k, 0.279 @90k, 0.285 @110k, 0.297 @122k.
- Run dir: `/scratch/biggs_s_neu/specdec_af_llama/outputs/ldm/dit_L_plain/`: **`checkpoints/final.pt`** (10,475,142,937 B; sha256 prefix `c35e3b7035052413`; full state incl. EMA), resume checkpoints `step_00120794/121394/121994.pt` (scratch only, deletable), `milestones/` weights+EMA at steps 1,221 / 12,207 / 24,414 / 36,621 / 48,828 / 61,035 / 73,242 / 85,449 / 97,656 / 109,863 (4.99 GB each), logs, `val_history.json`, `inflight.jsonl`, `training_summary.json`; latent table `outputs/latents/dit_L_plain_src/`; W&B run `3cf2770e32e0`.
- /work mirror (final.pt + 10 milestones + logs, 57 GB): `/work/neu/p2026_0038_neu/biggs_s_neu/llama1b/outputs/ldm/dit_L_plain/`; /work has 121 GB free (12-05).
- DiT-B W&B run `ad0bf83b2440` (project `specdec-af-llama1b`).
- Evaluations (VAE and DiT): ON HOLD per the user (12-01), the eval suite is being revamped (see `llama1b_eval_plan_1202.md`).

## HuggingFace backup (private; account ScottBiggs2; upload from the laptop because the AICR token is read-only)
Uploaded 2026-12-05 (finished 17:06 EST), all private, every file's sha256 verified against the hub and against the sha256 computed on AICR. Each repo has a model card with the Llama 3.2 licence note ("Built with Llama"; the DiT conditioner holds fine-tuned Llama layers, so keep private unless the licence terms are checked). Staging copy deleted. Upload script: `scripts/aicr/hf_upload_llama1b.py` (`--print-map` lists sources, `--stage DIR` uploads).
| Repo | Contents | Size |
|---|---|---|
| `ScottBiggs2/Llama-3.2-1B-Instruct-trace-VAE-v3` | `checkpoints/final.pt` (sha `31fd59fd...`), 3 milestones, `chunk_norm_stats.pt`, config, run logs | 9.7 GB |
| `ScottBiggs2/Llama-3.2-1B-Instruct-trace-DiT-L` | `checkpoints/final.pt` (sha `c35e3b70...`), `milestones/step_00061035.pt`, latent index, run logs | 15.5 GB |
| `ScottBiggs2/Llama-3.2-1B-Instruct-trace-DiT-B` | `checkpoints/step_00060476_resume.pt` (sha `9dd6d602...`), `PAUSED.md`, latent index, run logs | 4.1 GB |
Not on the hub: DiT-L milestones other than 61,035, the latent tables (regenerable from the VAE), the VAE resume checkpoints. The AICR HF token is read-only (`repo.content.read`); the upload ran from the laptop with the local write token.

## Scratch usage worth cleaning later (not touched)
- AICR `outputs/ldm/` 252 G: `smoke_dit_*` (8 dirs). Candidates for deletion once nothing references them.
- AICR `outputs/latents/smoke_vae_*` 2.9 G.

## Queue (2026-12-05)
- AICR and Explorer: nothing of mine queued or running (DiT-L finished 12-05 09:51).
