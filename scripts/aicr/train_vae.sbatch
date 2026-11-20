#!/bin/bash
# Single (non-chained) VAE training job on one full B200 node, 8 GPUs DDP.
# Use chain.sh for the 24 h self-chained main run; use this for one-offs / re-runs.
#
#   RUN_NAME=vae_v3_main CONFIG=configs/llama1b.yaml N_STEPS=3910000 BETA_ANNEAL_STEPS=1500000 \
#     BATCH_SIZE=1024 sbatch scripts/aicr/train_vae.sbatch
#   resume: just resubmit with the same RUN_NAME (RESUME=auto picks the latest resume checkpoint);
#           RESUME=/path/to/ckpt.pt to force a specific one.
#   shorter job (e.g. 4 h): sbatch --time=04:00:00 --export=ALL,MAX_WALL_MINUTES=215 ...
#   Env knobs: see scripts/aicr/_train_core.sh header. DRY_RUN=1 bash scripts/aicr/train_vae.sbatch prints the command.
#
# Partition/QOS: b200-fullnode (whole node, exclusive, >= 8 GPU). If it is a QOS on b200-batch rather than a
# partition, override at submit: sbatch -p b200-batch --qos=b200-fullnode ...
#SBATCH --job-name=vae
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
export STAGE=vae
export MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-1400}"
exec bash "${SDAF_REPO:-$HOME/SDAF}/scripts/aicr/_train_core.sh"
