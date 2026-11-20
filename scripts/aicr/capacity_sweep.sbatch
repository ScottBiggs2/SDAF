#!/bin/bash
# VAE capacity sweep (plan Phase 0d): up to 4 arms x 2 GPUs each, concurrently, in ONE full-node job.
# (Fullnode QOS has min 8 GPU, so the skill's "one job per arm" rule cannot apply; this is its closest equivalent:
# arms are isolated processes with their own logs/exit codes, a crashed arm does not stop the others.)
#
#   ARMS_FILE=scripts/aicr/sweep_arms.txt sbatch scripts/aicr/capacity_sweep.sbatch
#
# ARMS_FILE: one arm per line, '|'-separated:  name | config | extra trainer args   ('#' comments / blanks ignored)
#   base_d256   | configs/llama1b_d256.yaml |
#   d512_w4096  | configs/llama1b_d512.yaml |
#   d512_w4096_r3 | configs/llama1b_d512_r3.yaml |
#   d1024       | configs/llama1b_d1024.yaml |
# The VAE engineer decides how an arm is expressed (per-arm yaml is the safest; third field is appended verbatim to
# `python -m specdec_af.training.train`). Up to 4 arms (NGPU_PER_ARM=2 x 4 = 8).
#
# Env: ARMS_FILE (req), SWEEP_TAG (default vae_v3), N_STEPS (30000), BATCH_SIZE (fixed across arms; trainer
#      default if unset), SEED (0), NGPU_PER_ARM (2), SWEEP_EVAL (1: after each arm's training run
#      `python -m specdec_af.evaluate` on its final.pt, val split, on that arm's first GPU).
# Run names: sweep_<SWEEP_TAG>_<arm>.  Outputs: $SDAF_OUT/train/<run>, eval in $SDAF_OUT/sweep/<SWEEP_TAG>/<arm>/eval.
# Logs: $SDAF_LOGS/sweep_<job>/<arm>.log. W&B group 'vae-sweep'. Exit nonzero if any arm fails.
# 30k steps x (about 3 h worst case) fits 5 h; raise --time with N_STEPS.
#SBATCH --job-name=vae-sweep
#SBATCH --partition=b200-fullnode
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=112
#SBATCH --mem=1200G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

ARMS_FILE="${ARMS_FILE:?set ARMS_FILE}"
SWEEP_TAG="${SWEEP_TAG:-vae_v3}"
N_STEPS="${N_STEPS:-30000}"
SEED="${SEED:-0}"
NGPU_PER_ARM="${NGPU_PER_ARM:-2}"
SWEEP_EVAL="${SWEEP_EVAL:-1}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-vae-sweep}"
export WANDB_JOB_TYPE=sweep
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
aicr_wandb_check
[[ -f "$ARMS_FILE" ]] || { echo "FATAL: ARMS_FILE not found: $ARMS_FILE" >&2; exit 2; }

trim() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; s="${s%"${s##*[![:space:]]}"}"; printf '%s' "$s"; }

NAMES=(); CFGS=(); EXTRAS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  l="$(trim "$line")"; [[ -z "$l" || "$l" == \#* ]] && continue
  IFS='|' read -r a b c <<< "$l"
  NAMES+=("$(trim "$a")"); CFGS+=("$(trim "${b:-configs/llama1b.yaml}")"); EXTRAS+=("$(trim "${c:-}")")
done < "$ARMS_FILE"
NARMS=${#NAMES[@]}
(( NARMS >= 1 && NARMS * NGPU_PER_ARM <= 8 )) || { echo "FATAL: need 1..$((8 / NGPU_PER_ARM)) arms, got $NARMS" >&2; exit 2; }

LOGDIR="$SDAF_LOGS/sweep_${SLURM_JOB_ID:-local}"
[[ "${DRY_RUN:-0}" == "1" ]] || mkdir -p "$LOGDIR"
echo "capacity_sweep: $NARMS arms x $NGPU_PER_ARM GPUs, N_STEPS=$N_STEPS"

run_arm() {   # run_arm <idx>
  local i="$1" name="${NAMES[$1]}" cfg="${CFGS[$1]}" extra="${EXTRAS[$1]}"
  local first=$((i * NGPU_PER_ARM)) devs="" g
  for ((g = first; g < first + NGPU_PER_ARM; g++)); do devs="${devs:+$devs,}$g"; done
  local run="sweep_${SWEEP_TAG}_${name}"
  local rundir; rundir="$(aicr_run_dir vae "$run")"
  echo "[$name] devices=$devs run=$run config=$cfg"
  CUDA_VISIBLE_DEVICES="$devs" STAGE=vae RUN_NAME="$run" CONFIG="$cfg" NPROC="$NGPU_PER_ARM" N_STEPS="$N_STEPS" \
    SEED="$SEED" MAX_WALL_MINUTES=330 SKIP_EPILOGUE=1 VAL_EVERY_STEPS=10000 WANDB_RUN_GROUP="$WANDB_RUN_GROUP" EXTRA_TRAIN_ARGS="$extra" \
    BETA_ANNEAL_STEPS="${BETA_ANNEAL_STEPS:-$((N_STEPS * 2 / 5))}" \
    bash "$SDAF_REPO/scripts/aicr/_train_core.sh"
  [[ -f "$rundir/checkpoints/final.pt" ]] || { echo "[$name] no final.pt"; return 1; }
  if [[ "$SWEEP_EVAL" == "1" ]]; then
    CUDA_VISIBLE_DEVICES="$first" python -m specdec_af.evaluate --checkpoint "$rundir/checkpoints/final.pt" \
      --config "$cfg" --splits val --out "$SDAF_OUT/sweep/$SWEEP_TAG/$name/eval"
  fi
}

PIDS=()
for ((i = 0; i < NARMS; i++)); do
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    DRY_RUN=1 run_arm "$i" || true; PIDS+=("0")
  else
    run_arm "$i" > "$LOGDIR/${NAMES[$i]}.log" 2>&1 &
    PIDS+=($!)
  fi
done

FAILED=()
for ((i = 0; i < NARMS; i++)); do
  [[ "${DRY_RUN:-0}" == "1" ]] && continue
  rc=0; wait "${PIDS[$i]}" || rc=$?
  echo "capacity_sweep: arm ${NAMES[$i]} rc=$rc"
  (( rc != 0 )) && FAILED+=("${NAMES[$i]}")
done

if [[ "${DRY_RUN:-0}" != "1" && -f "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" ]]; then
  bash "$SDAF_REPO/scripts/aicr/mirror_to_work.sh" "$SDAF_OUT/sweep" || echo "WARN: sweep mirror failed" >&2
fi
if (( ${#FAILED[@]} > 0 )); then echo "capacity_sweep: FAILED arms: ${FAILED[*]}" >&2; exit 1; fi
echo "capacity_sweep: DONE (summarise per-arm val top-1 / AU / floor dims into sweep_vae_v3.json)"
