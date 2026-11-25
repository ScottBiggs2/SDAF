#!/bin/bash
# [GENERATED from eval_node.sbatch by text substitution: devel-sized (b200-devel, 2 GPU, no --exclusive) for the eval-suite DRY RUN on smoke artifacts.]
# One full-node job that runs up to 8 independent single-GPU eval processes concurrently.
#
#   TASKS_FILE=scripts/aicr/tasks/vae_evals.txt sbatch scripts/aicr/eval_node.sbatch
#
# TASKS_FILE: one shell command per line (blank lines and lines starting with '#' ignored). Commands run from
# the repo root with CUDA_VISIBLE_DEVICES pinned to one free GPU, so each must be single-GPU. Example lines:
#   python -m specdec_af.evaluate --checkpoint $SDAF_OUT/train/vae_v3_main/checkpoints/final.pt --config configs/llama1b.yaml --splits val --out $SDAF_OUT/eval/vae_val
#   python -m specdec_af.export_latents --checkpoint ... --run-name vae_v3_main --config configs/llama1b.yaml
#   python -m specdec_af.ldm.evaluate_ldm suite --checkpoint $SDAF_OUT/ldm/dit_L_plain/checkpoints/final.pt --split val
# ($SDAF_OUT, $SDAF_ROOT etc. are exported by aicr_env.sh and expanded when the line runs.)
#
# Env: TASKS_FILE (required), NGPU (default 8; lower it on a partial node), EVAL_LABEL (log subdir, default job id),
#      AICR_WANDB (default online; eval jobs log to group 'eval': tasks should set WANDB_RUN_GROUP=eval / pass
#      their own project flags). Per-task logs: $SDAF_LOGS/eval_<label>/task_NN_gpuG.log.
# Exit code: nonzero if ANY task failed (failed task numbers are listed); all tasks always get to run.
# --time is an honest estimate (plan: ~4 h for the export + suite phase) + slack; raise for bigger task lists.
#SBATCH --job-name=evaldev
#SBATCH --partition=b200-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=28
#SBATCH --mem=300G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

TASKS_FILE="${TASKS_FILE:?set TASKS_FILE}"
NGPU="${NGPU:-2}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-eval}"
export WANDB_JOB_TYPE="${WANDB_JOB_TYPE:-eval}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
[[ "${DRY_RUN:-0}" == "1" ]] || aicr_wandb_check
[[ -f "$TASKS_FILE" ]] || { echo "FATAL: TASKS_FILE not found: $TASKS_FILE" >&2; exit 2; }

LABEL="${EVAL_LABEL:-${SLURM_JOB_ID:-local}}"
LOGDIR="$SDAF_LOGS/eval_$LABEL"
[[ "${DRY_RUN:-0}" == "1" ]] || mkdir -p "$LOGDIR"

TASKS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "${line// }" || "${line#"${line%%[![:space:]]*}"}" == \#* ]] && continue
  TASKS+=("$line")
done < "$TASKS_FILE"
echo "eval_node: ${#TASKS[@]} tasks, $NGPU GPUs, logs in $LOGDIR"

PID=(); TNUM=()           # per-GPU running pid and task index (bash 3.2-safe indexed arrays)
for ((g = 0; g < NGPU; g++)); do PID[g]=""; TNUM[g]=""; done
FAILED=(); next=0; running=0

reap() {   # reap finished GPU slots
  local g rc
  for ((g = 0; g < NGPU; g++)); do
    if [[ -n "${PID[g]}" ]] && ! kill -0 "${PID[g]}" 2>/dev/null; then
      rc=0; wait "${PID[g]}" || rc=$?
      echo "eval_node: task ${TNUM[g]} (gpu $g) finished rc=$rc"
      (( rc != 0 )) && FAILED+=("${TNUM[g]}")
      PID[g]=""; TNUM[g]=""; running=$((running - 1))
    fi
  done
  return 0
}

while (( next < ${#TASKS[@]} || running > 0 )); do
  reap
  for ((g = 0; g < NGPU && next < ${#TASKS[@]}; g++)); do
    [[ -n "${PID[g]}" ]] && continue
    cmd="${TASKS[next]}"; n=$(printf '%02d' "$next")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      echo "[dry] gpu=$g task=$n: CUDA_VISIBLE_DEVICES=$g bash -c '$cmd'"
    else
      echo "eval_node: launch task $n on gpu $g: $cmd"
      CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" > "$LOGDIR/task_${n}_gpu${g}.log" 2>&1 &
      PID[g]=$!; TNUM[g]=$n; running=$((running + 1))
    fi
    next=$((next + 1))
  done
  [[ "${DRY_RUN:-0}" == "1" ]] && continue
  sleep 5
done

if [[ "${DRY_RUN:-0}" != "1" && -f "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" ]]; then
  # evals produce small artifacts (metrics.json, latents): mirror them too
  RUN_DIR="$SDAF_OUT/eval" STAGE=eval RUN_NAME="$LABEL" bash "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" "$SDAF_OUT/eval" \
    || echo "WARN: mirror of eval outputs failed" >&2
fi
if [[ "${DRY_RUN:-0}" != "1" ]] && command -v wandb >/dev/null 2>&1; then
  find "$WANDB_DIR" -maxdepth 2 -type d -name 'offline-run-*' 2>/dev/null | while read -r d; do wandb sync "$d" || true; done
fi

if (( ${#FAILED[@]} > 0 )); then
  echo "eval_node: FAILED tasks: ${FAILED[*]}" >&2; exit 1
fi
echo "eval_node: all ${#TASKS[@]} tasks OK"
