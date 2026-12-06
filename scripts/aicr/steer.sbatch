#!/bin/bash
# Steering with the DiT-B prior (plan / notebook: steering_plan_1204.md). One stage per job; submit with
# scripts/aicr/submit_steer.sh. All DiT sampling is the g* SDE (specdec_af/steering/prior.py).
#
#   STAGE=smoke   one concept, one instruction, 32 new tokens, every method at B7 (+ F for the contextual DiT
#                 methods): timings + sanity (alpha = 0 rows equal clean, no NaN)
#   STAGE=clean   clean + prompt generations for every concept x instruction (G1 input; clean z-score reference)
#   STAGE=g1      chat-format distribution check: build the chat_alpaca set from the clean generations, then the
#                 fidelity suite (SDE sampler) on chat_alpaca and on val (in-distribution reference)
#   STAGE=gen     METHODS="..." CONCEPTS="lo hi" TAG=<name> [GRID_FILE=json]: AxBench-mini generations
#                 (+ on-manifold measures); G3 jobs are gen jobs (submit_steer.sh g3)
#   STAGE=smoke3  DiT-L: 2 concepts x 2 instructions, every G3 method on wide grids (scripts/steering/grids_smoke3.json),
#                 tangent at t_s 0.9 and 1.0, projection diagnostic (dmu_rel)
#   STAGE=g1      (DiT-L default) chat_alpaca vs val fidelity; OUT subdir g1_<TAG_G1> (default L)
#
# 12-05: defaults switched to DiT-L (dit_L_plain final.pt) and 20 SDE steps for every run (Scott).
#
# Env: STAGE (required), OUT_ROOT (default $SDAF_OUT/steer/axb_1204), DATA (default $SDAF_ROOT/steer/axbench_mini,
#      rsynced from the laptop), DIT_CKPT (default: the frozen DiT-B working set), STEPS (DiT steps, default 50),
#      N_NEW (default 128), EXTRA (extra args for axbench_mini).
#SBATCH --job-name=steer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# sizing: fp32 Llama-1B + VAE + DiT; DiT-B smoke stack peaked at 13 GB RSS; DiT-L's 10.5 GB checkpoint is read on CPU first
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

STAGE="${STAGE:?set STAGE (smoke|smoke2|smoke3|clean|g1|gen)}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export AICR_WANDB="${AICR_WANDB:-off}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"

OUT_ROOT="${OUT_ROOT:-$SDAF_OUT/steer/axb_1204}"
DATA="${DATA:-$SDAF_ROOT/steer/axbench_mini}"
DIT_CKPT="${DIT_CKPT:-$SDAF_OUT/ldm/dit_L_plain/checkpoints/final.pt}"
VAE_CKPT="${VAE_CKPT:-$SDAF_OUT/train/vae_v3_rtx/checkpoints/final.pt}"
SETS_DIR="${SETS_DIR:-$SDAF_ROOT/eval_sets}"
STEPS="${STEPS:-20}"
N_NEW="${N_NEW:-128}"
EXTRA_A=(); [[ -n "${EXTRA:-}" ]] && read -r -a EXTRA_A <<< "$EXTRA"
AXB=(python -m specdec_af.steering.axbench_mini --data "$DATA" --ldm-checkpoint "$DIT_CKPT" --dit-steps "$STEPS")
echo "stage=$STAGE out=$OUT_ROOT data=$DATA dit=$DIT_CKPT steps=$STEPS"

case "$STAGE" in
  smoke)
    "${AXB[@]}" --out "$OUT_ROOT/smoke" --concept-range 0 1 --instructions 0 --n-new "${SMOKE_NEW:-32}" \
      --methods clean prompt diffmean@B7 proj_x@B7 proj_null@B7 contrast_instr@B7 contrast_exemplar@B7 \
                tangent_instr@B7 path_instr@B7 sub_instr@B7 contrast_instr@F tangent_instr@F \
      --grid-rel 0 0.5 1.0 --grid-raw 0 1 4 --grid-path 0 0.5 1.0 "${EXTRA_A[@]}"
    ;;
  clean)
    "${AXB[@]}" --out "$OUT_ROOT/clean" --concept-range 0 20 --n-new "$N_NEW" --methods clean prompt "${EXTRA_A[@]}"
    ;;
  g1)
    [[ -f "$SETS_DIR/chat_alpaca/manifest.json" ]] || \
      python scripts/steering/build_chat_set.py --gen "$OUT_ROOT/clean/generations.jsonl" --out "$SETS_DIR"
    for st in chat_alpaca val; do
      python -m specdec_af.analysis.fidelity --sets-dir "$SETS_DIR" --sets "$st" --out "$OUT_ROOT/g1_${TAG_G1:-L}" \
        --ldm-checkpoint "$DIT_CKPT" --vae-checkpoint "$VAE_CKPT" --batch-size 8 --max-seqs "${MAX_SEQS:-200}" \
        --sub-min 32 --dit-sampler sde --dit-steps "$STEPS" --no-attn --no-drift \
        --conditions clean vae.B7 dit.B7 dit_null.B7 vae.P7 dit.P7 vae.B15 dit.B15
    done
    ;;
  smoke2)
    # magnitudes: wide grids, tangent at several noise levels (12-04 smoke: tangent / contrast@B7 had no visible effect)
    for ts in 0.3 0.6 0.9; do
      "${AXB[@]}" --out "$OUT_ROOT/smoke2/ts$ts" --concept-range 0 2 --instructions 0 1 --n-new "${SMOKE_NEW:-48}" \
        --t-s "$ts" --methods tangent_instr@B7 tangent_instr@F --grid-raw 0 4 16 64 256 "${EXTRA_A[@]}"
    done
    "${AXB[@]}" --out "$OUT_ROOT/smoke2/main" --concept-range 0 2 --instructions 0 1 --n-new "${SMOKE_NEW:-48}" \
      --methods clean prompt diffmean@B7 contrast_instr@B7 contrast_exemplar@B7 contrast_instr@F contrast_instr@P7 \
                path_instr@B7 path_instr@F \
      --grid-rel 0 0.1 0.2 0.3 0.5 --grid-raw 0 2 4 8 16 32 --grid-path 0 0.5 1 2 4 "${EXTRA_A[@]}"
    ;;
  smoke3)
    G=scripts/steering/grids_smoke3.json
    "${AXB[@]}" --out "$OUT_ROOT/smoke3/main" --concept-range 0 2 --instructions 0 1 --n-new "${SMOKE_NEW:-48}" \
      --grid-file "$G" --t-s 1.0 --methods clean prompt diffmean@B7 diffmean@F projc_x@B7 projc_null@B7 \
      rcontrast_instr@B7 rcontrast_exemplar@B7 contrast_instr@F contrast_exemplar@F rtangent_instr@B7 \
      tangent_instr@F "${EXTRA_A[@]}"
    "${AXB[@]}" --out "$OUT_ROOT/smoke3/ts0.9" --concept-range 0 2 --instructions 0 1 --n-new "${SMOKE_NEW:-48}" \
      --grid-file "$G" --t-s 0.9 --methods rtangent_instr@B7 tangent_instr@F "${EXTRA_A[@]}"
    ;;
  gen)
    METHODS="${METHODS:?set METHODS}"; CONCEPTS="${CONCEPTS:-0 20}"; TAG="${TAG:?set TAG}"
    read -r -a MA <<< "$METHODS"; read -r -a CA <<< "$CONCEPTS"
    GA=(); [[ -n "${GRID_FILE:-}" ]] && GA=(--grid-file "$GRID_FILE")
    TSA=(); [[ -n "${T_S:-}" ]] && TSA=(--t-s "$T_S")
    "${AXB[@]}" --out "$OUT_ROOT/gen/$TAG" --concept-range "${CA[@]}" --n-new "$N_NEW" --methods "${MA[@]}" \
      "${GA[@]}" "${TSA[@]}" "${EXTRA_A[@]}"
    ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
echo "done: $STAGE"
