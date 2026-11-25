#!/bin/bash
# Explorer (Northeastern) settings for the Llama-3.2-1B-Instruct scripts. SOURCED by the submit_*.sh helpers; every value
# reaches the jobs through sbatch's default --export=ALL. The AICR scripts are reused unchanged (scripts/aicr/aicr_env.sh
# honours SDAF_CONDA_PREFIX); only partition / GPU / account flags differ and are passed on the sbatch command line.
#   Run on the Explorer LOGIN node: only sbatch / rsync / tiny checks (login node is shared; no conda or python there).
export SDAF_REPO="${SDAF_REPO:-$HOME/sdaf-llama}"                     # NOT ~/sdaf-gpt2 (the GPT-2 repo, used by your running chains)
export SDAF_ROOT="${SDAF_ROOT:-/scratch/biggs.s/specdec_af_llama}"
export SDAF_CONDA_PREFIX="${SDAF_CONDA_PREFIX:-/scratch/biggs.s/conda_envs/specdec_af}"   # torch 2.5.1+cu121, transformers 4.57.1
export HF_HOME="${HF_HOME:-/scratch/biggs.s/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/scratch/biggs.s/hf_cache}"
export SDAF_WORK_MIRROR="${SDAF_WORK_MIRROR:-/dev/null}"             # no /work mirror on Explorer
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/biggs.s/triton_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/biggs.s/xdg_cache}"
export NCCL_IB_DISABLE=1
ACCOUNT="${ACCOUNT:-a.paul}"                                           # research account (course accounts are the other associations)
LOGS="$SDAF_ROOT/logs"
SB_COMMON=(-A "$ACCOUNT" --nodes=1 --ntasks=1 --no-requeue --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.err")
mkdir -p "$LOGS" "$SDAF_ROOT/tasks"
