#!/bin/bash
# Shared training launcher: builds and runs the torchrun command for one stage, then the epilogue
# (mirror to /work + wandb sync). EXECUTED (bash) by train_vae.sbatch / train_dit.sbatch / chain.sh,
# which inherit their env into it. Not meant to be sbatch'ed itself.
#
# Required env:  STAGE=vae|dit   RUN_NAME
# Common env (all optional; unset => the config / trainer default, flag omitted):
#   CONFIG (configs/llama1b.yaml)  NPROC (8)  RESUME (auto)  MAX_WALL_MINUTES (1400)
#   GLOBAL_BATCH MICRO_BATCH (elastic: resume on any number of GPUs, see below)  LR_SCHEDULE (constant|cosine|wsd)
#   WSD_DECAY_FRAC WSD_MIN_DECAY_STEPS DECAY_AT_STEP (anytime schedule)
#   N_STEPS BATCH_SIZE LR SEED LOG_EVERY VAL_EVERY_STEPS CHECKPOINT_EVERY_STEPS NUM_WORKERS
#   WANDB_PROJECT (specdec-af-llama1b) WANDB_ENTITY WANDB_RUN_GROUP WANDB_TAGS
#   EXTRA_TRAIN_ARGS   free-form extra CLI args appended verbatim (e.g. "--n-pos 64")
# vae only:  MODE BETA_MAX BETA_ANNEAL_STEPS FREE_BITS GRAD_CLIP_NORM LR_WARMUP_STEPS DATA_SOURCE (stream)
# dit only:  DIT_SIZE (B|L, required)  OBJECTIVE (flow)  TERMINAL_LOGIT_KL (0.0)  Z_SOURCE (mu)
#            TRAIN_HALF (all)  VAE_CHECKPOINT  LATENTS_DIR  EMA_DECAY  LR_SCHEDULE  PRECISION
#            DATA_SOURCE  SELF_ATTN_MASK  INFLIGHT_EVERY_STEPS
# Control:   DRY_RUN=1 prints the command and exits.   SKIP_EPILOGUE=1 skips mirror/wandb sync.
set -euo pipefail

STAGE="${STAGE:?set STAGE=vae|dit}"
RUN_NAME="${RUN_NAME:?set RUN_NAME}"
CONFIG="${CONFIG:-configs/llama1b.yaml}"
NPROC="${NPROC:-${SLURM_GPUS_ON_NODE:-8}}"   # = the GPUs Slurm gave this link (elastic: any of 1,2,4,8 works with GLOBAL_BATCH set)
RESUME="${RESUME:-auto}"
MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-1400}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"

# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"

RUN_DIR="$(aicr_run_dir "$STAGE" "$RUN_NAME")"
export RUN_DIR STAGE RUN_NAME

# W&B: one run per stage, resumed across chain links (fixed id derived from the run name).
export WANDB_RUN_ID="${WANDB_RUN_ID:-${RUN_NAME//[^A-Za-z0-9_-]/_}}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-$STAGE}"
if [[ "$STAGE" == "vae" ]]; then
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-vae}"
else
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-dit-${DIT_SIZE:-?}}"
fi

A=()   # trainer args
add() { local flag="$1" val="${2:-}"; [[ -n "$val" ]] && A+=("$flag" "$val"); return 0; }

if [[ "$STAGE" == "vae" ]]; then
  MODULE="specdec_af.training.train"
  add --data-source "${DATA_SOURCE:-stream}"
  add --mode "${MODE:-}"
  add --beta-max "${BETA_MAX:-}"
  add --beta-anneal-steps "${BETA_ANNEAL_STEPS:-}"
  add --free-bits "${FREE_BITS:-}"
  add --grad-clip-norm "${GRAD_CLIP_NORM:-}"
  add --lr-warmup-steps "${LR_WARMUP_STEPS:-}"
  add --num-workers "${NUM_WORKERS:-4}"
  add --val-every-steps "${VAL_EVERY_STEPS:-25000}"
  add --lr-schedule "${LR_SCHEDULE:-}"
elif [[ "$STAGE" == "dit" ]]; then
  MODULE="specdec_af.ldm.train_ldm"
  : "${DIT_SIZE:?set DIT_SIZE=B|L}"
  # The DiT needs an exported latent table (index.json + mu.npy: val rows, d_latent, VAE sha) even when it trains from the
  # stream. configs/default.yaml's ldm.latents_dir is a stale GPT-2 path, so ALWAYS pass one: default = a per-run table
  # exported from VAE_CHECKPOINT below (per-run dir => the L and B chains cannot race on one export).
  if [[ -z "${LATENTS_DIR:-}" && -n "${VAE_CHECKPOINT:-}" ]]; then LATENTS_DIR="$SDAF_OUT/latents/${RUN_NAME}_src"; fi
  export LATENTS_DIR
  add --dit-size "$DIT_SIZE"
  add --objective "${OBJECTIVE:-flow}"
  add --terminal-logit-kl "${TERMINAL_LOGIT_KL:-0.0}"
  add --z-source "${Z_SOURCE:-mu}"
  add --train-half "${TRAIN_HALF:-all}"
  add --data-source "${DATA_SOURCE:-}"
  add --vae-checkpoint "${VAE_CHECKPOINT:-}"
  add --latents-dir "${LATENTS_DIR:-}"
  add --ema-decay "${EMA_DECAY:-}"
  add --lr-schedule "${LR_SCHEDULE:-}"
  add --precision "${PRECISION:-}"
  add --self-attn-mask "${SELF_ATTN_MASK:-}"
  add --inflight-every-steps "${INFLIGHT_EVERY_STEPS:-}"
  add --val-every-steps "${VAL_EVERY_STEPS:-}"
else
  echo "FATAL: STAGE must be vae|dit (got $STAGE)" >&2; exit 2
fi
add --global-batch "${GLOBAL_BATCH:-}"      # ELASTIC: items per optimizer step over all ranks (per-rank = GLOBAL_BATCH / NPROC);
add --micro-batch "${MICRO_BATCH:-}"        #   MICRO_BATCH = items per forward/backward (accumulation unit)
add --wsd-decay-frac "${WSD_DECAY_FRAC:-}"  # LR_SCHEDULE=wsd: decay length / N_STEPS (default 0.15)
add --wsd-min-decay-steps "${WSD_MIN_DECAY_STEPS:-}"
add --decay-at-step "${DECAY_AT_STEP:-}"    # or `touch <run_dir>/DECAY_NOW` (see scripts/aicr/decay_now.sh) to start the decay now
add --n-steps "${N_STEPS:-}"
add --batch-size "${BATCH_SIZE:-}"
add --lr "${LR:-}"
add --seed "${SEED:-}"
add --log-every "${LOG_EVERY:-50}"
add --checkpoint-every-steps "${CHECKPOINT_EVERY_STEPS:-}"
add --resume "$RESUME"
add --max-wall-minutes "$MAX_WALL_MINUTES"
add --wandb-project "$WANDB_PROJECT"
add --wandb-entity "${WANDB_ENTITY:-}"

CMD=(torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" -m "$MODULE"
     --config "$CONFIG" --run-name "$RUN_NAME" "${A[@]}")
if [[ -n "${EXTRA_TRAIN_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  CMD+=(${EXTRA_TRAIN_ARGS})
fi

echo "=== train core: stage=$STAGE run=$RUN_NAME dir=$RUN_DIR ==="
echo "wandb: id=$WANDB_RUN_ID group=$WANDB_RUN_GROUP resume=$WANDB_RESUME mode=$WANDB_MODE"
printf 'CMD:'; printf ' %q' "${CMD[@]}"; echo
if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "[dry] not executing"; exit 0; fi

if [[ "$STAGE" == "dit" && -n "${VAE_CHECKPOINT:-}" && ! -f "${LATENTS_DIR}/index.json" ]]; then
  echo "=== exporting latents for the DiT: $VAE_CHECKPOINT -> $LATENTS_DIR ==="
  [[ -f "$VAE_CHECKPOINT" ]] || { echo "FATAL: VAE_CHECKPOINT not found: $VAE_CHECKPOINT" >&2; exit 3; }
  CUDA_VISIBLE_DEVICES=0 python -m specdec_af.export_latents --config "$CONFIG" --checkpoint "$VAE_CHECKPOINT" \
    --run-name "${RUN_NAME}_src" --out "$LATENTS_DIR" --pos-batch 256 || { echo "FATAL: latent export failed" >&2; exit 4; }
fi

aicr_wandb_check   # hard fail (rc 1) BEFORE any GPU time is spent if W&B online cannot authenticate

epilogue() {
  local rc=$?
  trap - EXIT
  set +e
  if [[ "${SKIP_EPILOGUE:-0}" != "1" ]]; then
    echo "=== epilogue (train rc=$rc) ==="
    # /work mirror: milestones, finals, stats, manifests, configs (never resume checkpoints).
    # Interface (owned by the mirror engineer): mirror_to_work.sh <run_dir>, env STAGE/RUN_NAME/RUN_DIR set.
    if [[ -x "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" || -f "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" ]]; then
      if ! bash "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" "$RUN_DIR"; then
        echo "WARN: mirror_to_work FAILED for $RUN_DIR (see log); run it by hand before the 30-day purge" >&2
        mkdir -p "$RUN_DIR" && date > "$RUN_DIR/MIRROR_FAILED"
      fi
    else
      echo "WARN: mirror_to_work.sh not found; skipping mirror" >&2
    fi
    # wandb sync fallback: push any offline runs (no-op if everything streamed online).
    if command -v wandb >/dev/null 2>&1 && [[ -d "$WANDB_DIR" ]]; then
      find "$WANDB_DIR" -maxdepth 2 -type d -name 'offline-run-*' 2>/dev/null | while read -r d; do
        echo "wandb sync $d"; wandb sync "$d" || echo "WARN: wandb sync failed for $d" >&2
      done
    fi
  fi
  exit "$rc"
}
trap epilogue EXIT

mkdir -p "$RUN_DIR"
{
  echo "job=${SLURM_JOB_ID:-local} node=$(hostname) date=$(date -Is)"
  echo "git=$(git -C "$SDAF_REPO" rev-parse HEAD 2>/dev/null || echo n/a)"
  printf 'cmd:'; printf ' %q' "${CMD[@]}"; echo
} >> "$RUN_DIR/launch_provenance.txt"

"${CMD[@]}"
echo "train core: DONE stage=$STAGE run=$RUN_NAME final=$([[ -f $RUN_DIR/checkpoints/final.pt ]] && echo yes || echo NO)"
