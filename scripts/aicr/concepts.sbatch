#!/bin/bash
# Concept push 2 (notebook: concept_tests_push2.md). One experiment per job (AICR rule 2); g* SDE sampling only.
#
#   STAGE=x0|x1|x2|x3|x4   which script (scripts/concepts/x*_*.py); STUDY=d1|d2|d3 for x3
#   ARGS="..."             extra arguments (e.g. "--smoke", "--t-lo 0.5 --n 256")
#   DIT_CKPT / SAE_DIR / OUT_ROOT  default: the frozen working set (llama1b_artifact_ledger.md), $SDAF_OUT/concepts
#
# Sizing: GPU-bound eval-style jobs; 4 CPU / 32G until measured (feedback: size from MaxRSS x ~1.5).
#SBATCH --job-name=cx2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

STAGE="${STAGE:?set STAGE (x0|x1|x2|x3|x4)}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export AICR_WANDB="${AICR_WANDB:-off}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"
export SPECDEC_FAMILY=llama32_1b

DIT_CKPT="${DIT_CKPT:-$SDAF_OUT/ldm/dit_B_plain/saved/step_00060476_resume.pt}"
SAE_DIR="${SAE_DIR:-$SDAF_ROOT/sae/sae-Llama-3.2-1B-131k}"
OUT_ROOT="${OUT_ROOT:-$SDAF_OUT/concepts}"
TOK="$SDAF_ROOT/tokens/l1b"
read -r -a EXTRA <<< "${ARGS:-}"
COMMON=(--ldm-checkpoint "$DIT_CKPT" --out "$OUT_ROOT")
echo "stage=$STAGE study=${STUDY:-} dit=$DIT_CKPT out=$OUT_ROOT args=${ARGS:-} commit=$(cat "$SDAF_REPO/COMMIT" 2>/dev/null || echo ?)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

case "$STAGE" in
  x0) python scripts/concepts/x0_gates.py "${COMMON[@]}" --tokens-dir "$TOK" --sae-dir "$SAE_DIR" "${EXTRA[@]}" ;;
  x1) python scripts/concepts/x1_counterfactual.py "${COMMON[@]}" --tokens-dir "$TOK" --sae-dir "$SAE_DIR" "${EXTRA[@]}" ;;
  x2) python scripts/concepts/x2_diffmeans.py "${COMMON[@]}" --tokens-dir "$TOK" "${EXTRA[@]}" ;;
  x3) python scripts/concepts/x3_discovery.py "${COMMON[@]}" --tokens-dir "$TOK" --study "${STUDY:?set STUDY}" "${EXTRA[@]}" ;;
  x4) python scripts/concepts/x4_identities.py "${COMMON[@]}" "${EXTRA[@]}" ;;
  *) echo "unknown STAGE=$STAGE"; exit 2 ;;
esac
