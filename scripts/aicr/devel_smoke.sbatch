#!/bin/bash
# Phase 0c gates on b200-devel (2 GPUs, 4 h): audit, parity, bench, 2k-step smokes. Fails loudly at the first gate
# that fails (set -e); every gate writes its JSON/log under $SDAF_OUT/gates/<job>/ (artifact A2/A3).
#
#   sbatch scripts/aicr/devel_smoke.sbatch            # CONFIG=configs/llama1b.yaml by default
#   GATES="audit parity" sbatch scripts/aicr/devel_smoke.sbatch     # subset (order kept)
#
# Exact commands (GPU 0 for single-GPU gates, both GPUs for the DDP smokes):
#   audit   : python scripts/aicr/audit_activations.py --tokens $SDAF_ROOT/tokens/l1b/train.npy --n-windows 1000 --out $G/audit
#             massive-activation audit; fits the ChunkNorm stats on 1,000 seqs (A2)
#   parity  : python -m specdec_af.data.stream verify --config $CONFIG          (bf16 teacher vs fp32, top-1 >= 0.99)
#   bench   : python -m specdec_af.data.stream bench  --config $CONFIG          (producer vs n_pos, VAE step, DDP 1 vs 2 GPU)
#   vae     : torchrun --standalone --nproc_per_node=2 -m specdec_af.training.train --config $CONFIG --run-name smoke_vae
#             --n-steps 2000 --beta-anneal-steps 800 --data-source stream --max-wall-minutes 60 --resume none --wandb-project none
#   resume  : same command with N_STEPS 2200 and --resume auto; proves resume at the checkpoint written by 'vae'
#   dit     : torchrun --standalone --nproc_per_node=2 -m specdec_af.ldm.train_ldm --config $CONFIG --run-name smoke_dit
#             --dit-size B --objective flow --terminal-logit-kl 0.0 --vae-checkpoint <smoke_vae final.pt> --n-steps 2000 ...
# Overridable per-gate commands: AUDIT_CMD, PARITY_CMD, BENCH_CMD (full command strings). Smokes run with W&B off
# (AICR_WANDB=off) unless AICR_WANDB=online is passed. LR / loss-weight sanity runs (4x vs 2x vs flat) are launched
# separately with train_vae.sbatch-style runs on 2 GPUs; they need no special script.
#SBATCH --job-name=devel-smoke
#SBATCH --partition=b200-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=28
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

export AICR_WANDB="${AICR_WANDB:-off}"
CONFIG="${CONFIG:-configs/llama1b.yaml}"
GATES="${GATES:-audit parity bench vae resume export dit}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
G="$SDAF_OUT/gates/${SLURM_JOB_ID:-local}"
[[ "${DRY_RUN:-0}" == "1" ]] || mkdir -p "$G"

AUDIT_CMD="${AUDIT_CMD:-python scripts/aicr/audit_activations.py --tokens $SDAF_ROOT/tokens/l1b/train.npy --n-windows 1000 --out $G/audit}"
PARITY_CMD="${PARITY_CMD:-python -m specdec_af.data.stream verify --config $CONFIG --interleave}"
BENCH_CMD="${BENCH_CMD:-python -m specdec_af.data.stream bench --config $CONFIG}"
SMOKE_N="${SMOKE_N:-2000}"
VAE_RUN="${VAE_RUN:-smoke_vae_${SLURM_JOB_ID:-local}}"   # override to reuse an earlier smoke VAE (GATES="export dit")
DIT_SIZES="${DIT_SIZES:-B}"                              # e.g. "B L": the dit gate runs one smoke per size (throughput / memory bench)
DIT_RUN="smoke_dit_${SLURM_JOB_ID:-local}"

run() {  # run <label> <cmd...>
  local label="$1"; shift
  echo "=== gate: $label ==="; printf 'CMD:'; printf ' %q' "$@"; echo
  [[ "${DRY_RUN:-0}" == "1" ]] && return 0
  "$@" 2>&1 | tee "$G/$label.log"
  return "${PIPESTATUS[0]}"
}

if [[ "${GPUMEM:-0}" == "1" && "${DRY_RUN:-0}" != "1" ]]; then   # peak-memory trace (nvidia-smi, 10 s) for the throughput bench
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 10 > "$G/gpumem.csv" &
  trap 'kill %1 2>/dev/null || true' EXIT
fi

for gate in $GATES; do
  case "$gate" in
    audit)  # shellcheck disable=SC2086
            CUDA_VISIBLE_DEVICES=0 run audit $AUDIT_CMD ;;
    parity) # shellcheck disable=SC2086
            CUDA_VISIBLE_DEVICES=0 run parity $PARITY_CMD ;;
    bench)  # shellcheck disable=SC2086
            run bench $BENCH_CMD ;;
    vae)
      run vae torchrun --standalone --nproc_per_node=2 -m specdec_af.training.train --config "$CONFIG" \
        --run-name "$VAE_RUN" --n-steps "$SMOKE_N" --beta-anneal-steps $((SMOKE_N * 2 / 5)) --data-source stream \
        --val-every-steps 1000 --log-every 50 --max-wall-minutes 60 --wandb-project none ;;
    resume)
      # relaunch the same run with a larger budget: must continue from the saved checkpoint (cursor check)
      run resume torchrun --standalone --nproc_per_node=2 -m specdec_af.training.train --config "$CONFIG" \
        --run-name "$VAE_RUN" --n-steps $((SMOKE_N + 200)) --beta-anneal-steps $((SMOKE_N * 2 / 5)) --data-source stream \
        --resume auto --log-every 50 --max-wall-minutes 60 --wandb-project none ;;
    export) # the DiT needs a latent table (val rows, d_latent, vae sha) even when it trains from the stream
      CUDA_VISIBLE_DEVICES=0 run export python -m specdec_af.export_latents --config "$CONFIG" --run-name "$VAE_RUN" \
        --checkpoint "$(aicr_run_dir vae "$VAE_RUN")/checkpoints/final.pt" --pos-batch 256 ;;
    dit)
      for sz in $DIT_SIZES; do
        run "dit_${sz}${DIT_TAG:-}" torchrun --standalone --nproc_per_node=2 -m specdec_af.ldm.train_ldm --config "$CONFIG" \
          --run-name "${DIT_RUN}_${sz}${DIT_TAG:-}" --dit-size "$sz" --objective flow --terminal-logit-kl 0.0 --z-source mu --train-half all --data-source stream \
          --latents-dir "$SDAF_OUT/latents/$VAE_RUN" --vae-checkpoint "$(aicr_run_dir vae "$VAE_RUN")/checkpoints/final.pt" --n-steps "$SMOKE_N" \
          --val-every-steps 1000 --log-every 50 --max-wall-minutes 60 --wandb-project none ${DIT_EXTRA:-}
      done ;;
    *) echo "FATAL: unknown gate '$gate' (audit parity bench vae resume export dit)" >&2; exit 2 ;;
  esac
done
echo "devel_smoke: all gates ran; artifacts in $G"
