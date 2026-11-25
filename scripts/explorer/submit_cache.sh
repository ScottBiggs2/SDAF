#!/bin/bash
# Explorer: build the Instruct cache (ChunkNorm calibration + train slice + val + roundtrip + WikiText OOD) from the
# 400M-token slice already staged under $SDAF_ROOT/tokens/l1b. 1 H200, short. Prints the job id.
#   bash scripts/explorer/submit_cache.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
export STAGES="wbcheck cache" SDAF_ROOT_SMOKE="$SDAF_ROOT" AICR_WANDB=online   # wbcheck verifies the W&B login the sweep arms need
sbatch --parsable "${SB_COMMON[@]}" -p multigpu --gres=gpu:h200:1 --cpus-per-task=12 --mem=96G --time=00:40:00 \
  -J l1b-cache-exp "$SDAF_REPO/scripts/aicr/phase0_devel.sbatch"
