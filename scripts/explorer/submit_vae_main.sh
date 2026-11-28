#!/bin/bash
# Explorer RACER for the main VAE: 8 x H200, whole node, 24 h links, own run name (vae_v3_exp) and root (full 7.9B-token
# array), so it can never collide with the AICR run vae_v3_main. Whichever cluster starts first keeps running; cancel the other.
#   bash scripts/explorer/submit_vae_main.sh            # prints the job id
# First link: ~15-30 min of tokenize+merge+cache on the allocated node before training starts.
# Launch values: $SDAF_ROOT/outputs/launch/vae_v3_exp.env (read by chain.sh at link start), defaults below (lr 5e-4, see 11-27 sweep).
set -euo pipefail
export SDAF_ROOT="${SDAF_ROOT:-/scratch/biggs.s/specdec_af_llama_full}"
source "$(dirname "$0")/common.sh"
mkdir -p "$SDAF_ROOT/outputs/launch" "$SDAF_ROOT/logs"
[[ -f "$SDAF_ROOT/outputs/launch/vae_v3_exp.env" ]] || printf 'LR=5e-4\n' > "$SDAF_ROOT/outputs/launch/vae_v3_exp.env"
# data (tokens + cache) are built inside the first link by scripts/explorer/prep_full_data.sh (CPU queue here is ~1 day, so no separate job)
export STAGE=vae RUN_NAME="${RUN_NAME:-vae_v3_exp}" CONFIG=configs/llama1b.yaml N_STEPS="${N_STEPS:-2343750}" \
       BETA_ANNEAL_STEPS="${BETA_ANNEAL_STEPS:-937500}" CHAIN_LEFT="${CHAIN_LEFT:-2}" SEED=0 NPROC=8 AICR_WANDB=online
sbatch --parsable -J vae-exp "$SDAF_REPO/scripts/aicr/chain_explorer.sh"
