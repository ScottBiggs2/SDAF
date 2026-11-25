#!/bin/bash
# [devel/smoke variant of phase0_node.sbatch: 400M-token corpus slice, own SDAF_ROOT] Phase 0a/0c in ONE whole-node job (the `cpu` partition is saturated: 16-CPU asks start ~3 days out, while
# `b200-fullnode` starts within hours and gives 120 CPUs): tokenize -> merge -> build caches -> gates.
#
#   sbatch scripts/aicr/phase0_node.sbatch                    # everything
#   STAGES="cache gates" sbatch scripts/aicr/phase0_node.sbatch   # subset (order kept): tokenize merge cache gates
#
# 1. tokenize : 46 tasks (FineWeb-Edu 14 = its 14 parquet files, OWT 32) over 7 concurrent processes (online: parquet downloads)
# 2. merge    : tokens/l1b/{train,val}.npy (+ meta, sha256)
# 3. cache    : cache_l1b (ChunkNorm calibration, train slice, val) + cache_l1b_wt (WikiText OOD) via collect_v2
#               (the same pipeline as scale-1's cache_s1; every contiguous range is 50/50 FineWeb-Edu / OWT)
# 4. gates    : devel_smoke.sbatch gates (audit, parity, bench, 2k-step smokes) on GPUs 0-1
# Interpretation of the gates' output is a human checkpoint: this job does not decide n_steps.
#SBATCH --job-name=phase0dev
#SBATCH --partition=b200-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=28
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
set -euo pipefail

STAGES="${STAGES:-tokenize merge cache gates}"   # also: wtcache (WikiText OOD only)
PAR="${PAR:-8}"
CONFIG="${CONFIG:-configs/llama1b.yaml}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
# SMOKE-SIZED copy for b200-devel (2 GPU / 4 h): small token slice in an ISOLATED root, so the full phase0 job is untouched.
export SDAF_ROOT="${SDAF_ROOT_SMOKE:-/scratch/$USER/specdec_af_llama_smoke}"
QUOTA="${QUOTA:-200000000}"; N_TASKS_FW="${N_TASKS_FW:-4}"; N_TASKS_OWT="${N_TASKS_OWT:-4}"; export N_TASKS_FW N_TASKS_OWT
export AICR_HF_OFFLINE=0          # tokenize downloads parquet shards; the cache stage re-enables offline below
export AICR_WANDB="${AICR_WANDB:-off}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
cd "$SDAF_REPO"
TOK="$SDAF_ROOT/tokens"
CACHE="$SDAF_ROOT/cache_l1b"
CACHE_WT="$SDAF_ROOT/cache_l1b_wt"
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=16
mkdir -p "$TOK" "$SDAF_LOGS"
echo "phase0 job=${SLURM_JOB_ID:-local} node=$(hostname) git=$(git rev-parse --short HEAD 2>/dev/null || echo n/a) stages=[$STAGES]"
nvidia-smi -L || true

stage_tokenize() {
  # Per-source task counts: sample/10BT has only 14 parquet files (a task needs >= 1 file; with 32 tasks the
  # quota would fall 56% short), OWT has 80. The shard quota is source_quota / n_tasks, so n_tasks is per source.
  export TOK_ROOT="$TOK"
  { for t in $(seq 0 $((${N_TASKS_FW:-14} - 1))); do echo "fineweb_edu $t ${N_TASKS_FW:-14}"; done
    for t in $(seq 0 $((${N_TASKS_OWT:-32} - 1))); do echo "owt $t ${N_TASKS_OWT:-32}"; done; } \
  | xargs -P "$PAR" -L 1 bash -c '
    src=$0; task=$1; n=$2; tag="${src}_${task}"
    echo "[tok] source=$src task=$task/$n"
    python scripts/aicr/tokenize_shard.py --source "$src" --task "$task" --n-tasks "$n" --out "$TOK_ROOT/l1b_parts" --quota "'"$QUOTA"'" --shard-tokens 25000000 \
      > "'"$SDAF_LOGS"'/tok-$tag.log" 2>&1 || { echo "[tok] FAILED $tag (see tok-$tag.log)"; exit 255; }'
}

stage_merge() {
  python scripts/aicr/tokenize_merge.py --parts "$TOK/l1b_parts" --root "$TOK/l1b"
  ls -la "$TOK/l1b"
}

stage_cache() {
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # Llama is in the local snapshot (download_assets.sh)
  export CUDA_VISIBLE_DEVICES=0
  local C=(python -m specdec_af.data.collect_v2 --config "$CONFIG" --cache-dir "$CACHE")
  # train slice 320 seqs x 64 pos = 20.5k positions (shards 0000-0019); val 160 seqs = 10.2k positions (shards 0020-0029)
  "${C[@]}" --stage calibration --tokens "$TOK/l1b/train.npy" --interleave
  "${C[@]}" --stage main --tokens "$TOK/l1b/train.npy" --interleave --n-seq 320 --shard-offset 0 --no-write-split
  "${C[@]}" --stage main --tokens "$TOK/l1b/val.npy" --interleave --n-seq 160 --seq-offset 0 --shard-offset 20 --val-shards 10
  "${C[@]}" --stage roundtrip
  cat "$CACHE/split.json"; du -sh "$CACHE"
  stage_wtcache
}

stage_wtcache() {
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
  # WikiText-103 validation (OOD): a non-fatal extra; its ChunkNorm stats are copied from the main cache (before and after, in case collect needs them).
  mkdir -p "$CACHE_WT"; cp -n "$CACHE/chunk_norm_stats.pt" "$CACHE_WT/" 2>/dev/null || true
  if HF_DATASETS_OFFLINE=1 python -m specdec_af.data.collect_v2 --config "$CONFIG" --cache-dir "$CACHE_WT" --stage main \
        --split validation --n-seq 160 --val-shards 10; then
    cp -n "$CACHE/chunk_norm_stats.pt" "$CACHE_WT/" 2>/dev/null || true
    du -sh "$CACHE_WT"
  else
    echo "WARN: WikiText OOD cache failed; E1/E4 OOD splits will be skipped until it is built" >&2
  fi
}

stage_wbcheck() {   # W&B login check (Explorer: the sweep arms need it online); never fatal
  if aicr_wandb_check; then echo "WBCHECK OK"; else echo "WBCHECK FAILED (arms would need AICR_WANDB=offline)"; fi
}

stage_gates() {
  unset CUDA_VISIBLE_DEVICES
  export CONFIG
  bash scripts/aicr/devel_smoke.sbatch
}

for s in $STAGES; do
  echo "=== phase0 stage: $s  $(date -Is) ==="
  "stage_$s"
done
echo "phase0: DONE $(date -Is)"
