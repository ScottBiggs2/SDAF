#!/bin/bash
# Llama-3 corpus tokenization, one array task = one shard of one source (cpu partition, small ask).
# Index layout: idx = source_index * N_TASKS + task; sources in tokenize_shard.SOURCES order
# (fineweb_edu, owt). 2 sources x 32 tasks -> --array=0-63; %4 keeps us inside the 64-CPU cpu ceiling.
# Submit through scripts/aicr/tokenize_submit.sh (it creates the log dir, which must pre-exist).
#
#SBATCH --job-name=tok-l1b
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-63%4
#SBATCH --output=/scratch/%u/logs/%x-%A_%a.out
#SBATCH --error=/scratch/%u/logs/%x-%A_%a.err

set -euo pipefail
N_TASKS="${N_TASKS:-32}"
ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/specdec_llama}"
REPO_DIR="${REPO_DIR:-$HOME/SDAF}"
S="/scratch/$USER"
export TOK_ROOT="${TOK_ROOT:-$S/specdec_af_llama/tokens}"
export HF_HOME="$S/hf_cache" HF_DATASETS_CACHE="$S/hf_cache/datasets"
export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"   # gated meta-llama tokenizer
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" OMP_NUM_THREADS=4
mkdir -p "$S/logs" "$HF_HOME" "$TOK_ROOT"
source "$ENV_PREFIX/bin/activate"
cd "$REPO_DIR"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

SOURCES=(fineweb_edu owt)
IDX="${SLURM_ARRAY_TASK_ID:?run as an array job}"
SRC="${SOURCES[$((IDX / N_TASKS))]}"
TASK=$((IDX % N_TASKS))
echo "host=$(hostname) job=$SLURM_JOB_ID idx=$IDX source=$SRC task=$TASK/$N_TASKS"
python scripts/aicr/tokenize_shard.py --source "$SRC" --task "$TASK" --n-tasks "$N_TASKS" \
    --out "$TOK_ROOT/l1b_parts"
echo "DONE $SLURM_JOB_ID idx=$IDX"
