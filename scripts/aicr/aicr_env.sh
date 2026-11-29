#!/bin/bash
# Shared environment header for every AICR job (Llama-3.2-1B port). SOURCED, not executed:
#
#   source "${SDAF_REPO:-$HOME/SDAF}/scripts/aicr/aicr_env.sh"
#
# (Slurm runs sbatch scripts from a spool copy, so never locate this file via $0.)
#
# Knobs (set before sourcing / via `sbatch --export=ALL,K=V`):
#   SDAF_REPO          repo checkout (default $HOME/SDAF; code only, no outputs inside)
#   SDAF_VENV          venv (default /scratch/$USER/envs/specdec_llama; built by setup_env.sh)
#   SDAF_CONDA_PREFIX  conda env prefix instead of the venv (Explorer: /scratch/biggs.s/conda_envs/specdec_af; see scripts/explorer/)
#   SDAF_ROOT          artifact root (default /scratch/$USER/specdec_af_llama)
#   SDAF_WORK_MIRROR   /work mirror (default /work/neu/p2026_0038_neu/$USER/llama1b)
#   AICR_HF_OFFLINE    1 (default): HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE/HF_DATASETS_OFFLINE=1, a
#                      deliberate fail-fast against the local snapshot. 0 for tokenize/download jobs.
#   AICR_WANDB         online (default) | offline | off.  online => aicr_wandb_check must pass.
#   DRY_RUN=1          compute variables only: no venv, no mkdir, no cd, no checks. Lets the
#                      scripts be exercised on a laptop.
#
# Provided functions: aicr_wandb_check, aicr_run_dir <stage> <run_name>, aicr_banner.

: "${USER:=$(id -un)}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
SDAF_VENV="${SDAF_VENV:-/scratch/$USER/envs/specdec_llama}"
SDAF_ROOT="${SDAF_ROOT:-/scratch/$USER/specdec_af_llama}"
SDAF_WORK_MIRROR="${SDAF_WORK_MIRROR:-/work/neu/p2026_0038_neu/$USER/llama1b}"
SDAF_OUT="${SDAF_OUT:-$SDAF_ROOT/outputs}"          # train/<run>, ldm/<run>, latents/<run>, eval/<name>, sweep/
SDAF_LOGS="${SDAF_LOGS:-$SDAF_ROOT/logs}"
export SDAF_REPO SDAF_VENV SDAF_ROOT SDAF_WORK_MIRROR SDAF_OUT SDAF_LOGS

# --- model family + config path expansion ---
export SPECDEC_FAMILY="${SPECDEC_FAMILY:-llama32_1b}"
# Configs expand ${SCRATCH}/... and (llama1b.yaml, by assumption) ${SDAF_ROOT}/...; point SCRATCH at the
# artifact root too so a config that still says ${SCRATCH}/specdec_af/... stays on /scratch.
export SCRATCH="${SCRATCH:-$SDAF_ROOT}"
export SPECDEC_ROOT="${SPECDEC_ROOT:-$SDAF_ROOT}"   # configs/llama1b.yaml paths expand ${SPECDEC_ROOT}

# --- python hygiene ---
export PYTHONNOUSERSITE=1            # never import ~/.local packages (shadowed torch bites)
export PYTHONUNBUFFERED=1
export PYTHONPATH="$SDAF_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false

# --- caches: scratch only, never $HOME (100 GiB quota; a full home kills jobs in ~1 s) ---
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/scratch/$USER/hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/scratch/$USER/triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/scratch/$USER/inductor_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/$USER/xdg_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${AICR_HF_OFFLINE:-1}" == "1" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi

# --- NCCL: single node, 8x B200 on NVLink. No InfiniBand/NIC probing needed. ---
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1            # a dead rank aborts the job instead of hanging 24 h
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT=1

# --- W&B: online by default, with a hard pre-check (see aicr_wandb_check) ---
export WANDB_DIR="${WANDB_DIR:-$SDAF_ROOT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/scratch/$USER/wandb_cache}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-/scratch/$USER/wandb_config}"
export WANDB_PROJECT="${WANDB_PROJECT:-specdec-af-llama1b}"
case "${AICR_WANDB:-online}" in
  online)  export WANDB_MODE=online ;;
  offline) export WANDB_MODE=offline ;;
  off)     export WANDB_MODE=disabled ;;
  *) echo "aicr_env: bad AICR_WANDB=${AICR_WANDB}" >&2; return 2 2>/dev/null || exit 2 ;;
esac

# Hard W&B pre-check: fail fast instead of silently running with W&B off (the S1 failure mode).
# Call from training sbatch scripts after sourcing. No-op when AICR_WANDB != online.
aicr_wandb_check() {
  if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "[dry] aicr_wandb_check skipped"; return 0; fi
  if [[ "${AICR_WANDB:-online}" != "online" ]]; then echo "wandb check: mode=${AICR_WANDB}, not required"; return 0; fi
  # Ask wandb itself (it knows its configured host: wandb 0.31 logs in against api.forge.coreweave.com, not
  # api.wandb.ai, so grepping ~/.netrc for one hostname is wrong).
  python - <<'PY' || { echo "FATAL: no usable W&B login (run 'wandb login' once on AICR, in the specdec_llama venv), or the key was rejected / the host is unreachable." >&2; echo "       To run anyway: AICR_WANDB=offline (the epilogue will 'wandb sync')." >&2; return 1; }
import sys, wandb
# wandb >= 0.31: wandb.api is deprecated; login(prompt=False) checks credentials without prompting.
ok = wandb.login(prompt=False, verify=True)
print("wandb check: login verified =", ok)
sys.exit(0 if ok else 1)
PY
}

# Run directory for a stage: vae -> $SDAF_OUT/train/<run>, dit -> $SDAF_OUT/ldm/<run>
aicr_run_dir() {
  case "$1" in
    vae) echo "$SDAF_OUT/train/$2" ;;
    dit) echo "$SDAF_OUT/ldm/$2" ;;
    *) echo "aicr_run_dir: stage must be vae|dit" >&2; return 2 ;;
  esac
}

aicr_banner() {
  echo "--- aicr env ---"
  echo "host=$(hostname)  job=${SLURM_JOB_ID:-local}  part=${SLURM_JOB_PARTITION:-local}  node=${SLURMD_NODENAME:-?}"
  echo "cpus=${SLURM_CPUS_ON_NODE:-?}  mem=${SLURM_MEM_PER_NODE:-?}M  gpus=${SLURM_GPUS_ON_NODE:-?}"
  echo "repo=$SDAF_REPO  venv=$SDAF_VENV  root=$SDAF_ROOT  family=$SPECDEC_FAMILY"
  echo "wandb=${WANDB_MODE}  project=$WANDB_PROJECT  hf_offline=${HF_HUB_OFFLINE:-0}"
  echo "git=$(git -C "$SDAF_REPO" rev-parse --short HEAD 2>/dev/null || echo n/a)"
  echo "----------------"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry] aicr_env: venv/mkdir/cd skipped (root=$SDAF_ROOT)"
else
  if [[ -n "${SDAF_CONDA_PREFIX:-}" ]]; then
    # Explorer: a conda env prefix (no bin/activate). Put its bin first; `source activate` can silently leave base python active in batch jobs.
    [[ -x "$SDAF_CONDA_PREFIX/bin/python" ]] || { echo "FATAL: conda env missing: $SDAF_CONDA_PREFIX" >&2; return 1 2>/dev/null || exit 1; }
    export PATH="$SDAF_CONDA_PREFIX/bin:$PATH"
  else
    [[ -f "$SDAF_VENV/bin/activate" ]] || { echo "FATAL: venv missing: $SDAF_VENV (run scripts/aicr/setup_env.sh)" >&2; return 1 2>/dev/null || exit 1; }
    # shellcheck disable=SC1091
    source "$SDAF_VENV/bin/activate"
  fi
  mkdir -p "$SDAF_LOGS" "$SDAF_OUT" "$WANDB_DIR" "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
           "$XDG_CACHE_HOME" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR"
  cd "$SDAF_REPO" || { echo "FATAL: repo not found: $SDAF_REPO" >&2; return 1 2>/dev/null || exit 1; }
  aicr_banner
  # Never let a Llama job run GPT-2 code / family (or the reverse): Explorer's shared conda env has an editable specdec_af install
  # pointing at the GPT-2 repo; the right code is selected only by PYTHONPATH above. Fail loudly instead of silently mixing.
  if [[ "${SDAF_SKIP_FAMILY_GUARD:-0}" != "1" ]]; then
    python "$SDAF_REPO/scripts/aicr/assert_llama_env.py" || { echo "FATAL: aicr_env: Llama/GPT-2 guard failed" >&2; return 1 2>/dev/null || exit 1; }
  fi
  python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'gpus',torch.cuda.device_count(),'sm',[torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())])" 2>&1 || true
fi
