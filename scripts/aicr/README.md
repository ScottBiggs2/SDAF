# AICR launch scripts (Llama-3.2-1B port)

Runbook for the B200 cluster (login.aicr.ai, account `p2026_0038_neu`). Rules encoded here come from the
`aicr-cluster` skill: explicit `--time` and `--mem` everywhere, all outputs under `/scratch/$USER`, never home,
whole-node `b200-fullnode` jobs for the main runs (QOS minimum is 8 GPU), `b200-devel` (2 GPU, 4 h) for gates.

## Files

| File | Role |
|---|---|
| `aicr_env.sh` | Sourced by every job: venv `/scratch/$USER/envs/specdec_llama`, `SPECDEC_FAMILY=llama32_1b`, caches on scratch, NCCL/torch env, W&B online + `aicr_wandb_check`. Repo expected at `$HOME/SDAF`. |
| `_train_core.sh` | Builds and runs the `torchrun` command for `STAGE=vae|dit`; epilogue = `mirror_to_work.sh` + `wandb sync` fallback. Not submitted directly. |
| `train_vae.sbatch`, `train_dit.sbatch` | One 24 h fullnode job (no chaining). |
| `chain.sh` | Self-chaining 24 h link (the main-run launcher). |
| `eval_node.sbatch` | One node, up to 8 concurrent single-GPU tasks from a task file. |
| `capacity_sweep.sbatch` | 4 VAE arms x 2 GPU in one node. Arms in `sweep_arms.txt`. |
| `devel_smoke.sbatch` | Phase 0c gates on `b200-devel`. |
| `preflight.sbatch` | 5-minute plan-section-8 pre-flight. |
| `submit_all.sh` | Prints (default) or submits the whole dependency graph. |

Owned by other engineers and only called from here: `setup_env.sh`, `mirror_to_work.sh`, tokenization scripts,
`audit_activations.py`.

## One-time setup

1. `bash scripts/aicr/setup_env.sh` (builds the venv, pulls the Llama snapshot into `/scratch/$USER/hf_cache`).
2. **`wandb login`** on AICR (you run it; the scripts never touch the key). Writes `~/.netrc`. Training jobs abort before using any GPU time if
   online W&B cannot authenticate (`aicr_wandb_check`). Escape hatch: `AICR_WANDB=offline` (the epilogue runs `wandb sync`) or `off`.
3. `mkdir -p /scratch/$USER/specdec_af_llama/logs` (the `--output` directory must pre-exist; `submit_all.sh` does this).
4. `sbatch scripts/aicr/preflight.sbatch` and read `logs/preflight-<id>.out`: it must end in `PREFLIGHT: ALL PASS`.
5. Check the partition name: `sinfo -s; sacctmgr show qos format=name,maxtrespu`. The scripts assume `b200-fullnode` is a partition. If it is
   a QOS on `b200-batch`, export `AICR_PARTITION=b200-batch AICR_QOS=b200-fullnode` (honoured by `submit_all.sh` and propagated to chain
   successors) and for direct sbatch use `sbatch -p b200-batch --qos=b200-fullnode ...`.

## Job graph

```
preflight ----------------------------+
tokenize ---------------------------afterok--> gates (devel_smoke) --afterok--> capacity sweep --afterok--> VAE chain (held)
                                                                                                           |
                       VAE final.pt  ==ON_DONE_CMD (PHASE=post_vae)==>  VAE eval node (export + evals)
                                                                    ==>  DiT-L chain  ||  DiT-B chain
        DiT-x final.pt ==ON_DONE_CMD (PHASE=post_dit_x)==> DiT-x eval node
```

Print it: `bash scripts/aicr/submit_all.sh` (DRY_RUN=1 default). Submit it: `DRY_RUN=0 bash scripts/aicr/submit_all.sh` from the login node.
Review points: after the gates (read the A2/A3 JSONs, fix `n_steps`, loss weights, batch) and after the sweep (choose the arm, set `CONFIG`).
The VAE chain is submitted `--hold`; release it with `scontrol release <id>`. Downstream stages are started by the chain's own
`ON_DONE_CMD` when `final.pt` appears, because the number of links a stage needs is not known in advance.

## Artifacts

All under `/scratch/$USER/specdec_af_llama/` (30-day purge!):

- `outputs/train/<vae_run>/` and `outputs/ldm/<dit_run>/`: `checkpoints/{resume rotation, milestones, final.pt}`, `train.csv`, `inflight.jsonl`,
  `manifest.json` (trainer), plus `launch_provenance.txt`, `STOP_CHAIN`, `ON_DONE_FIRED`, `MIRROR_FAILED` (these scripts)
- `outputs/eval/<name>/`, `outputs/latents/<run>/`, `outputs/sweep/<tag>/<arm>/eval`, `outputs/gates/<job>/`
- `tasks/*.txt` (generated eval task lists), `logs/` (`<name>-<jobid>.out|err`, `eval_<label>/task_NN_gpuG.log`, `sweep_<job>/<arm>.log`), `wandb/`
- Mirror (milestones, finals, stats, manifests, configs, latents; never resume checkpoints): `/work/neu/p2026_0038_neu/$USER/llama1b/`
  (about 35-45 GB; `/work` is 88% full: the pre-flight demands >= 70 GB free and the project owners should be told first).
- Override roots with `SDAF_ROOT`, `SDAF_OUT`, `SDAF_WORK_MIRROR`, `SDAF_REPO`.

## Chains: resume, stop, observe

- **Start by hand:** `STAGE=vae RUN_NAME=vae_v3_main CONFIG=configs/llama1b.yaml N_STEPS=3910000 BETA_ANNEAL_STEPS=1564000 CHAIN_LEFT=3 sbatch -J vae-main scripts/aicr/chain.sh`
  (DiT: `STAGE=dit DIT_SIZE=L RUN_NAME=dit_L_plain VAE_CHECKPOINT=... N_STEPS=980000 ...`). Defaults for the plain DiT recipe:
  `OBJECTIVE=flow TERMINAL_LOGIT_KL=0.0 Z_SOURCE=mu TRAIN_HALF=all`.
- **Each link** is 24 h (`--time=24:00:00`), trainer `MAX_WALL_MINUTES=1400`, `--exclusive`, 8 GPU, 112 CPU, `--mem=1200G`, `--no-requeue`.
  It queues its successor (`afterany`) before training, then trains with `RESUME=auto`.
- **Resume after a crash / dead chain:** resubmit the same command (same `RUN_NAME`); `RESUME=auto` takes the latest resume checkpoint.
  A chain that stopped on its own wrote `<run_dir>/STOP_CHAIN`; delete it first.
- **Stop a chain:** `touch <run_dir>/STOP_CHAIN` (one run) or `touch $SDAF_OUT/STOP_CHAIN` (all), then `scancel` the running link; pending links
  start, see the file and exit 0 immediately. Also `scancel` them to free the queue (`squeue -u $USER -n vae-main`).
- **Completion:** `checkpoints/final.pt` exists -> later links exit 0 at once, the finishing link cancels its own pending successor.
- **Crash-loop guard:** a link failing in under 10 minutes writes `STOP_CHAIN` and cancels the successor.
- **Progress:** W&B project `specdec-af-llama1b` (groups `vae`, `dit-L`, `dit-B`, `vae-sweep`, `eval`; one run per stage, fixed id = run name,
  `resume=allow`); `tail -f logs/<name>-<jobid>.out`; `squeue -u $USER -o "%.10i %.12j %.9P %.4D %.10T %.11l %.11M %R"`;
  `sacct -j <id> --format=JobID,State,Elapsed,ExitCode`; `tail -n3 outputs/train/<run>/train.csv`; `inflight.jsonl` for the in-flight evals.
- State=COMPLETED is not success: check `final.pt` and the `manifest.json`.

## Sizing (plan section 3; planning numbers, Phase 0 replaces them)

| Run | GPUs | Link | Chain links | Est. wall | Positions seen | Steps |
|---|---|---|---|---|---|---|
| Pre-flight | 2 (devel) | 15 min | 1 | 5 min | - | - |
| Gates / smokes | 2 (devel) | 4 h | 1 | 1-3 h | smokes 2k steps | 2k |
| VAE capacity sweep | 8 (4 arms x 2) | 6 h | 1 | 3-6 h | 4 x ~30k steps | 30k/arm |
| VAE main | 8 | 24 h | 3 (2 expected) | ~28 h (14-48) | 2.0B (31.25M seqs x 64) | 3.91M (8,192 items) |
| DiT-B plain | 8 | 24 h | 3 | ~23 h (12-48) | 1.0B (31.25M seqs x 32) | 0.98M (1,024 pos) |
| DiT-L plain | 8 | 24 h | 4 | ~35 h (18-70) | 1.0B (identical to B) | 0.98M |
| VAE evals / DiT evals | 8 procs on 1 GPU each | 6 h | 1 each | ~4 h | - | - |

If the bench says 2.0B VAE positions miss two links (44 h of training), reduce `N_STEPS` per the plan rule; do not shrink the model first.

## Assumptions about other packages

- Trainers accept the old CLI flags (`--config --run-name --n-steps --beta-anneal-steps --resume auto --max-wall-minutes --data-source
  --wandb-project --dit-size --objective --terminal-logit-kl --z-source --train-half --vae-checkpoint ...`), are launched by `torchrun`, handle
  rank/world, and take `--dit-size L`. `BATCH_SIZE` is passed through unchanged (global vs per-rank is the trainer's definition).
- Configs expand `${SDAF_ROOT}` (and `${SCRATCH}`, which we set to the same root). `configs/llama1b.yaml` and the sweep yamls exist.
- `mirror_to_work.sh <run_dir>` (env `STAGE RUN_NAME RUN_DIR` set) copies and sha256-verifies; nonzero exit on mismatch.
- `scripts/aicr/audit_activations.py --config --out`; `python -m specdec_af.data.stream verify|bench --config` serve as parity and bench gates
  (override with `AUDIT_CMD`, `PARITY_CMD`, `BENCH_CMD`).
- Tokenization is submitted as `scripts/aicr/tokenize.sbatch` (override `TOKENIZE_SCRIPT`).
- Extra eval measures (substitution, benchmarks, GLP measures) go in `EXTRA_VAE_TASKS` / `EXTRA_DIT_TASKS` task files, one single-GPU command per line.

## Laptop CPU integration smoke

`scripts/aicr/e2e_cpu_smoke.sh` runs the real CLIs end to end on a laptop CPU before cluster GPU time is spent: random Llama at the real
widths (`scripts/aicr/e2e_make_fixture.py`, no download), a tiny BOS-prefixed uint32 corpus, then `collect_v2` (calibration / train slice /
val / roundtrip as in `phase0_node.sbatch`), `train` (stream, plus a resume after extending `n_steps`), `export_latents`, `evaluate`
(val + train), `train_ldm` (stream, plus resume), `evaluate_ldm suite` (val + train), `substitution`, `glp_compare`, under
`SPECDEC_FAMILY=llama32_1b` with the production flag shapes and the real family schema (D_CHUNK 31,744, 16 blocks).

    E2E_ROOT=/private/tmp/claude-501/e2e bash scripts/aicr/e2e_cpu_smoke.sh      # STAGES="vae export" for a subset

Stages skip when their output exists (delete the scratch dir to redo). Needs about 4 GB RAM and roughly an hour or more on 8 CPUs. It does
not cover bf16 numerics (the DiT stages use `--precision fp32`: bf16 autocast backward is pathologically slow on CPU), DDP, throughput,
or `benchmarks` (needs LAMBADA / HellaSwag downloads).

## Teacher precision decision (bf16), 2026-11-22
The teacher Llama-3.2-1B forward and the stored traces are **bf16** (Llama's native dtype). Phase-0 audit (job 1877986,
1,000 FineWeb/OWT windows, 223,771 positions): bf16-vs-fp32 top-1 agreement **0.9740** (gate was >= 0.99; max |dlogit| 2.22),
global max |x| = 296 (`mlp_proj_out`), no fp16 overflow. Decision: accept bf16 (faster; matches the model as GLP runs it).
Consequence for reporting: every "teacher ceiling" (VAE top-1 agreement, DiT floor, substitution recovery) is measured against
the **bf16 teacher's** logits. The bf16 teacher agrees with an fp32 teacher on only ~97.4% of top-1 predictions, so treat that
~2.6% as a noise floor on top-1 agreement when reading VAE/generator ceilings.

## Elastic resume + anytime schedule (2026-11-28)

Why: big fixed-size allocations wait days; small, short jobs get through (the GPT-2 chains on V100s). So a run must be able to
continue on **whatever GPUs the next link gets** (1, 2, 4 or 8, on either cluster), and must be **stoppable at any time on an
annealed model**.

* **Elastic**: set `GLOBAL_BATCH` (items per optimizer step over all ranks; VAE reference 8192) and `MICRO_BATCH` (items per
  forward/backward; VAE reference 1024 = what one rank sees in the 8-GPU run). Per-rank batch = `GLOBAL_BATCH / NPROC`; the step
  accumulates `per_rank / MICRO_BATCH` micro-batches (`no_sync` on all but the last), so 1/2/4/8 GPUs take the same optimizer step
  up to float order. `NPROC` defaults to the GPUs Slurm gave the job (`SLURM_GPUS_ON_NODE`). DiT: global 4096, micro 512.
* **Cursor**: resume checkpoints (periodic and wall-stop) are written only at *round boundaries* (every rank has finished its
  chunk-epoch; at 8 GPUs a round is 64 steps, at 1 GPU 8 steps). A checkpoint therefore records an exact *global chunk frontier*; a
  resume on a different world size continues at that frontier (`chunk_offset` in the checkpoint geometry): no chunk repeated or
  skipped. Same world size still resumes exactly, mid-epoch included. Elastic needs `data_source=stream`.
* **Anytime**: `LR_SCHEDULE=wsd` = warmup, constant LR, then a linear decay to `lr_min_ratio`. By default the decay is the last
  `WSD_DECAY_FRAC` (0.15) of `N_STEPS` (a normal WSD run). To stop early on an annealed model: `bash scripts/aicr/decay_now.sh
  <vae|dit> <run> [decay_steps]` (touches `<run_dir>/DECAY_NOW`; polled every `sync_every` steps) or `DECAY_AT_STEP=<step>`. The
  decay then lasts `max(WSD_MIN_DECAY_STEPS, 0.15 x steps_so_far)` (capped at the nominal end), the run ends there and writes
  `final.pt`. Milestone fractions stay keyed to the nominal `N_STEPS`.
* Chain on small allocations: `NPROC` unset, `GLOBAL_BATCH`/`MICRO_BATCH` set, `MAX_WALL_MINUTES` ~ 10 min below the link's `--time`,
  successor via `chain*.sh` (afterany). Tests: `tests/test_elastic.py`, `tests/test_elastic_ldm.py`.
