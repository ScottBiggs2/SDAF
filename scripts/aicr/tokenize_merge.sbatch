#!/bin/bash
# Merge the tokenization parts into tokens/l1b/{train,val}.npy (+ _meta.json with sha256, per-source counts).
# Writes ~32 GB uint32 and hashes it once: IO bound, few CPUs.
#
#SBATCH --job-name=tok-l1b-merge
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/logs/%x-%j.out
#SBATCH --error=/scratch/%u/logs/%x-%j.err

set -euo pipefail
ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/specdec_llama}"
REPO_DIR="${REPO_DIR:-$HOME/SDAF}"
S="/scratch/$USER"
TOK_ROOT="${TOK_ROOT:-$S/specdec_af_llama/tokens}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
source "$ENV_PREFIX/bin/activate"
cd "$REPO_DIR"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/aicr/tokenize_merge.py --parts "$TOK_ROOT/l1b_parts" --root "$TOK_ROOT/l1b"
ls -la "$TOK_ROOT/l1b"
echo "DONE $SLURM_JOB_ID"
