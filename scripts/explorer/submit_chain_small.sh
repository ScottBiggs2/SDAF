#!/bin/bash
# Explorer: submit a SMALL, SHORT, ELASTIC chain for the VAE or a DiT (default 1 x H200, 8 h links, multigpu partition).
#   STAGE=vae RUN_NAME=vae_v3_exp bash scripts/explorer/submit_chain_small.sh
#   STAGE=dit DIT_SIZE=L RUN_NAME=dit_L VAE_CHECKPOINT=... GLOBAL_BATCH=4096 MICRO_BATCH=512 N_STEPS=122070 ... same script
# Allocation shape knobs: PART(multigpu) GRES(gpu:h200:1) TIME(08:00:00) CPUS(8) MEM(96G) LINKS(40: max links, each queued afterany)
#   e.g. PART=gpu GRES=gpu:a100:2 TIME=08:00:00 ; PART=gpu-short GRES=gpu:h200:1 TIME=02:00:00 (backfills fastest, many links)
# Training knobs (env, passed through): GLOBAL_BATCH(8192 vae) MICRO_BATCH(1024 vae) LR_SCHEDULE(wsd) N_STEPS BETA_ANNEAL_STEPS LR ...
# One run = one run directory; the first link's launch values are recorded (chain.sh), later links reuse them.
set -euo pipefail
export SDAF_ROOT="${SDAF_ROOT:-/scratch/biggs.s/specdec_af_llama_full}"
source "$(dirname "$0")/common.sh"
PART="${PART:-multigpu}"; GRES="${GRES:-gpu:h200:1}"; TIME="${TIME:-08:00:00}"; CPUS="${CPUS:-16}"; MEM="${MEM:-64G}"
: "${STAGE:?STAGE=vae|dit}" "${RUN_NAME:?RUN_NAME}"
h=${TIME%%:*}; m=${TIME#*:}; m=${m%%:*}
export MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-$(( 10#$h * 60 + 10#$m - 15 ))}"
export CHAIN_LEFT="${LINKS:-40}" CONFIG="${CONFIG:-configs/llama1b.yaml}" AICR_WANDB="${AICR_WANDB:-online}"
if [[ "$STAGE" == vae ]]; then
  export GLOBAL_BATCH="${GLOBAL_BATCH:-8192}" MICRO_BATCH="${MICRO_BATCH:-1024}"
else
  export GLOBAL_BATCH="${GLOBAL_BATCH:-4096}" MICRO_BATCH="${MICRO_BATCH:-512}"
fi
export LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
# SHAPES: space-separated "GRES@PART@TIME" seeds for link 1 (all for the SAME run; first to start wins, siblings cancel themselves).
# Default: an H200 and an A100 80G, both 8 h on multigpu (H200s are contended; A100s are what has been getting through).
SHAPES="${SHAPES:-$GRES@$PART@$TIME gpu:a100:1@multigpu@$TIME}"
unset NPROC   # = the GPUs of each link
export PAR="${PAR:-12}"   # first-link data prologue (tokenization) parallelism; sized for CPUS=16
mkdir -p "$SDAF_ROOT/outputs/launch"; ids=()
for sh in $SHAPES; do
  IFS=@ read -r g p t <<< "$sh"
  export CHAIN_SBATCH_ARGS="-p $p --gres=$g --cpus-per-task=$CPUS --mem=$MEM --time=$t -A $ACCOUNT"
  ids+=("$(sbatch --parsable -J "${JOB_NAME:-sm-$RUN_NAME}" $CHAIN_SBATCH_ARGS "$SDAF_REPO/scripts/aicr/chain_small.sh")")
  echo "seed $sh -> job ${ids[-1]}" >&2
done
printf '%s\n' "${ids[@]}" > "$SDAF_ROOT/outputs/launch/$RUN_NAME.seeds"
echo "${ids[*]}"
