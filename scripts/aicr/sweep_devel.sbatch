#!/bin/bash
# Devel-sized phase 0d: (1) DiT throughput probe at per-rank batch 512, (2) the VAE capacity / LR / loss-weight / batch
# arms, run SEQUENTIALLY on 2 GPUs of b200-devel (the fullnode capacity_sweep.sbatch needs 8 GPUs; devel is capped at
# 2 GPUs per user, and each devel job waited ~12 h in the queue, so everything goes into ONE job).
#
#   sbatch scripts/aicr/sweep_devel.sbatch                       # ARMS_FILE=scripts/aicr/sweep_arms_devel.txt, N_STEPS=30000
#   PROBE=0 sbatch ...      skip the DiT probe        ARMS_FILE=... N_STEPS=... SWEEP_TAG=...  override
# Arms that fail do not stop the job; each arm logs to $SDAF_LOGS/sweep_<job>/<arm>.log. Run names sweep_<tag>_<arm>
# (W&B group vae-sweep). Summarise afterwards with scripts/aicr/sweep_summary.py (per-arm val top-1 / AU / floor dims).
#SBATCH --job-name=l1b-sweepdev
#SBATCH --partition=b200-devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=28
#SBATCH --mem=300G
#SBATCH --time=03:55:00
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -uo pipefail

SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
ARMS_FILE="${ARMS_FILE:-$SDAF_REPO/scripts/aicr/sweep_arms_devel.txt}"
SWEEP_TAG="${SWEEP_TAG:-vae_v3}"
N_STEPS="${N_STEPS:-30000}"
PROBE="${PROBE:-1}"
NPROC="${NPROC:-2}"               # GPUs per arm (Explorer single-GPU arms: NPROC=1 + EXTRA_ALL="--batch-size 2048" keeps global batch 2048)
EXTRA_ALL="${EXTRA_ALL:-}"       # appended to every arm's extra args
PROBE_VAE_RUN="${PROBE_VAE_RUN:-smoke_vae_1895701}"      # an earlier smoke VAE + its latent table (d_latent 512)
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-vae-sweep}" WANDB_JOB_TYPE=sweep
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
aicr_wandb_check || exit 1
cd "$SDAF_REPO"
LOGDIR="$SDAF_LOGS/sweep_${SLURM_JOB_ID:-local}"; mkdir -p "$LOGDIR"
trim() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; s="${s%"${s##*[![:space:]]}"}"; printf '%s' "$s"; }
FAILED=()

if [[ "$PROBE" == "1" ]]; then
  echo "=== DiT probe (per-rank batch 512, global 1024) $(date -Is) ==="
  GPUMEM=1 GATES=dit VAE_RUN="$PROBE_VAE_RUN" DIT_SIZES="B L" DIT_TAG=_b512 DIT_EXTRA="--batch-size 512" SMOKE_N=1000 \
    bash scripts/aicr/devel_smoke.sbatch > "$LOGDIR/dit_probe.log" 2>&1 || { echo "probe FAILED (see dit_probe.log)"; FAILED+=(dit_probe); }
fi

while IFS= read -r line || [[ -n "$line" ]]; do
  l="$(trim "$line")"; [[ -z "$l" || "$l" == \#* ]] && continue
  IFS='|' read -r a b c <<< "$l"
  name="$(trim "$a")"; cfg="$(trim "${b:-configs/llama1b.yaml}")"; extra="$(trim "${c:-}")"; extra="$(trim "$EXTRA_ALL $extra")"
  run="sweep_${SWEEP_TAG}_${name}"; rundir="$(aicr_run_dir vae "$run")"
  echo "=== arm $name  cfg=$cfg extra=[$extra]  $(date -Is) ==="
  STAGE=vae RUN_NAME="$run" CONFIG="$cfg" NPROC="$NPROC" N_STEPS="$N_STEPS" SEED=0 MAX_WALL_MINUTES=200 SKIP_EPILOGUE=1 \
    VAL_EVERY_STEPS=10000 EXTRA_TRAIN_ARGS="$extra" BETA_ANNEAL_STEPS=$((N_STEPS * 2 / 5)) RESUME=auto \
    bash scripts/aicr/_train_core.sh > "$LOGDIR/$name.log" 2>&1
  if [[ -f "$rundir/checkpoints/final.pt" ]]; then
    CUDA_VISIBLE_DEVICES=0 python -m specdec_af.evaluate --checkpoint "$rundir/checkpoints/final.pt" --config "$cfg" \
      --splits val --out "$SDAF_OUT/sweep/$SWEEP_TAG/$name/eval" >> "$LOGDIR/$name.log" 2>&1 || { echo "[$name] eval FAILED"; FAILED+=("$name:eval"); }
  else
    echo "[$name] no final.pt"; FAILED+=("$name")
  fi
  echo "arm $name done $(date -Is)"
done < "$ARMS_FILE"

echo "sweep_devel: FAILED=[${FAILED[*]:-}]"
echo "sweep_devel: DONE $(date -Is)  logs in $LOGDIR"
