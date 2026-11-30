#!/bin/bash
# AICR: small, short, ELASTIC, MULTI-SHAPE chain for the VAE or a DiT. Run on the AICR login node.
#   STAGE=vae RUN_NAME=vae_v3_rtx N_STEPS=2343750 BETA_ANNEAL_STEPS=400000 bash scripts/aicr/submit_chain_aicr_small.sh
# Every link is queued in several allocation SHAPES at once (the first to start wins; siblings cancel themselves and each link fans out
# the same shapes for the next link). SHAPES: space-separated "partition|gres|cpus|mem|time". The trainer's wall budget is taken from
# each job's own time limit. Elastic: any GPU count per link (GLOBAL_BATCH / MICRO_BATCH). Launch values: $SDAF_OUT/launch/<run>.env.
set -euo pipefail
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
: "${STAGE:?STAGE=vae|dit}" "${RUN_NAME:?RUN_NAME}"
DEFAULT_SHAPES="rtx-devel|gpu:2|28|200G|04:00:00 rtx-devel|gpu:1|14|100G|04:00:00 rtx-devel|gpu:1|14|100G|02:00:00 b200-devel|gpu:2|28|200G|04:00:00 preemptable|gpu:2|28|200G|04:00:00 rtx-batch|gpu:1|14|100G|02:00:00"
export CHAIN_SHAPES="${SHAPES:-$DEFAULT_SHAPES}"
export CHAIN_LEFT="${LINKS:-60}" CONFIG="${CONFIG:-configs/llama1b.yaml}" AICR_WANDB="${AICR_WANDB:-online}"
if [[ "$STAGE" == vae ]]; then export GLOBAL_BATCH="${GLOBAL_BATCH:-8192}" MICRO_BATCH="${MICRO_BATCH:-1024}"
else export GLOBAL_BATCH="${GLOBAL_BATCH:-4096}" MICRO_BATCH="${MICRO_BATCH:-512}"; fi
export LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
unset NPROC MAX_WALL_MINUTES   # NPROC = GPUs of each link; the wall budget comes from each job's time limit
DRY_RUN=1 source "$SDAF_REPO/scripts/aicr/aicr_env.sh" >/dev/null 2>&1 || true   # path variables only (no venv / torch on the login node)
mkdir -p "$SDAF_OUT/launch" "$SDAF_LOGS"
ids=()
for sh in $CHAIN_SHAPES; do
  IFS='|' read -r sp sg sc sm st <<< "$sh"
  id=$(sbatch --parsable -J "${JOB_NAME:-rtx-$RUN_NAME}" -p "$sp" --gres="$sg" --cpus-per-task="$sc" --mem="$sm" --time="$st" "$SDAF_REPO/scripts/aicr/chain_aicr_small.sh")
  ids+=("$id"); echo "seed $sh -> job $id" >&2
done
printf '%s\n' "${ids[@]}" > "$SDAF_OUT/launch/$RUN_NAME.seeds"
echo "${ids[*]}"
