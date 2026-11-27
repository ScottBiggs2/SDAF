#!/bin/bash
# Explorer: VAE capacity / LR / loss-weight / batch sweep, ONE 2-GPU H200 job per arm (arms from sweep_arms_devel.txt),
# each running scripts/aicr/sweep_devel.sbatch with PROBE=0 and a single-arm file. Optional dependency on the cache job.
#   DEP=<cache jobid> bash scripts/explorer/submit_sweep.sh                   # all arms
#   ONLY="d256 d512" DEP=... bash scripts/explorer/submit_sweep.sh            # subset
# Env: N_STEPS(30000) SWEEP_TAG(vae_v3_h200) GRES(gpu:h200:1) PART(gpu-short) CONSTRAINT NPROC(1) EXTRA_ALL(--batch-size 2048) TIME(02:00:00) ARMS_FILE(sweep_arms_devel.txt) DEP
set -euo pipefail
source "$(dirname "$0")/common.sh"
ARMS_FILE="${ARMS_FILE:-$SDAF_REPO/scripts/aicr/sweep_arms_devel.txt}"
export N_STEPS="${N_STEPS:-20000}" SWEEP_TAG="${SWEEP_TAG:-vae_v3_h200}" PROBE=0 AICR_WANDB="${AICR_WANDB:-online}"
GRES="${GRES:-gpu:h200:1}"; TIME="${TIME:-02:00:00}"; ONLY="${ONLY:-}"
PART="${PART:-gpu-short}"; CONSTRAINT="${CONSTRAINT:-}"   # 2 h cap partition backfills fastest; single-GPU arms
export NPROC="${NPROC:-1}" EXTRA_ALL="${EXTRA_ALL:---batch-size 2048}"   # 1 GPU x 2048 items = the 2 GPU x 1024 global batch of the AICR sweep
cons=(); [[ -n "$CONSTRAINT" ]] && cons=(--constraint="$CONSTRAINT")
dep=(); [[ -n "${DEP:-}" ]] && dep=(--dependency=afterok:"$DEP")
while IFS= read -r line || [[ -n "$line" ]]; do
  l="${line#"${line%%[![:space:]]*}"}"; [[ -z "$l" || "$l" == \#* ]] && continue
  name="$(printf '%s' "${l%%|*}" | tr -d '[:space:]')"
  [[ -n "$ONLY" && " $ONLY " != *" $name "* ]] && continue
  f="$SDAF_ROOT/tasks/arm_${SWEEP_TAG}_${name}.txt"; printf '%s\n' "$l" > "$f"
  id=$(ARMS_FILE="$f" sbatch --parsable "${SB_COMMON[@]}" -p "$PART" --gres="$GRES" --cpus-per-task=8 --mem=96G --time="$TIME" \
        ${cons[@]+"${cons[@]}"} ${dep[@]+"${dep[@]}"} -J "sw-$name" "$SDAF_REPO/scripts/aicr/sweep_devel.sbatch")
  echo "arm $name -> job $id"
done < "$ARMS_FILE"
