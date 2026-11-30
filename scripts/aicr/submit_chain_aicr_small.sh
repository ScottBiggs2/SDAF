#!/bin/bash
# AICR: small, short, ELASTIC chain (default 2 x RTX Pro 6000, 4 h links on rtx-devel) for the VAE or a DiT. Run on the AICR login node.
#   STAGE=vae RUN_NAME=vae_v3_rtx N_STEPS=2343750 BETA_ANNEAL_STEPS=400000 bash scripts/aicr/submit_chain_aicr_small.sh
# Shape knobs: PART(rtx-devel) GRES(gpu:2) TIME(04:00:00) CPUS(28) MEM(200G) LINKS(60). Launch values: $SDAF_OUT/launch/<run>.env.
set -euo pipefail
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
PART="${PART:-rtx-devel}"; GRES="${GRES:-gpu:2}"; TIME="${TIME:-04:00:00}"; CPUS="${CPUS:-28}"; MEM="${MEM:-200G}"
: "${STAGE:?STAGE=vae|dit}" "${RUN_NAME:?RUN_NAME}"
h=${TIME%%:*}; m=${TIME#*:}; m=${m%%:*}
export MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-$(( 10#$h * 60 + 10#$m - 15 ))}"
export CHAIN_LEFT="${LINKS:-60}" CONFIG="${CONFIG:-configs/llama1b.yaml}" AICR_WANDB="${AICR_WANDB:-online}"
if [[ "$STAGE" == vae ]]; then export GLOBAL_BATCH="${GLOBAL_BATCH:-8192}" MICRO_BATCH="${MICRO_BATCH:-1024}"
else export GLOBAL_BATCH="${GLOBAL_BATCH:-4096}" MICRO_BATCH="${MICRO_BATCH:-512}"; fi
export LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
export CHAIN_SBATCH_ARGS="-p $PART --gres=$GRES --cpus-per-task=$CPUS --mem=$MEM --time=$TIME"
unset NPROC
sbatch --parsable -J "${JOB_NAME:-rtx-$RUN_NAME}" $CHAIN_SBATCH_ARGS "$SDAF_REPO/scripts/aicr/chain_aicr_small.sh"
