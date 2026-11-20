#!/bin/bash
# Single (non-chained) DiT training job on one full B200 node, 8 GPUs DDP.
# Plain DiT recipe (plan): OBJECTIVE=flow, TERMINAL_LOGIT_KL=0 (defaults below), Z_SOURCE=mu, TRAIN_HALF=all.
#
#   DIT_SIZE=L RUN_NAME=dit_L_plain VAE_CHECKPOINT=/scratch/$USER/specdec_af_llama/outputs/train/vae_v3_main/checkpoints/final.pt \
#     CONFIG=configs/llama1b.yaml N_STEPS=980000 sbatch scripts/aicr/train_dit.sbatch
#   resume: resubmit with the same RUN_NAME (RESUME=auto). Matched pair: same VAE_CHECKPOINT/SEED/N_STEPS/BATCH_SIZE
#           for DIT_SIZE=B and DIT_SIZE=L, different RUN_NAME.
#   Env knobs: see scripts/aicr/_train_core.sh header.
#
# Partition/QOS: see train_vae.sbatch (override with sbatch -p ... --qos=... if b200-fullnode is a QOS).
#SBATCH --job-name=dit
#SBATCH --partition=b200-fullnode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=112
#SBATCH --mem=1200G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail
export STAGE=dit
export MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-1400}"
exec bash "${SDAF_REPO:-$HOME/SDAF}/scripts/aicr/_train_core.sh"
