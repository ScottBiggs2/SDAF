#!/bin/bash
# Fidelity suite for the Llama-1B VAE + DiT-B (plan: llama1b_eval_plan_1202.md). One stage per job (AICR rule 2);
# chain them with scripts/aicr/submit_fidelity.sh, which picks partition / GPUs / time per stage.
#
#   STAGE=sets      CPU: build the token sets (offline, HF cache) + download the Eleuther SAE (online, public);
#                   BUILD_SETS="fd_docs" builds only those sets
#   STAGE=smoke     preset:smoke on 8 sequences of owt_glp + wikitext (timings + sanity: identity ~ 0, teacher_bf16)
#   STAGE=fidelity  SET=<owt_glp|wikitext|val|lambada> PRESET=<full|core>: the main grid on one set
#   STAGE=sae_base  the Eleuther SAE on the BASE model (its native setting): preset:base_sae on owt_glp + wikitext
#                   (SUBMIN=32: at the VAE's position range, matched with STAGE=mlp)
#   STAGE=mlp       SET=<owt_glp|wikitext>: MLP-out -> MLP-out, VAE vs SAE vs DiT, like for like (preset:mlp), p >= 32
#   STAGE=fd        GLP's FD protocol: one token per document (set fd_docs, ~50k documents), preset:fd
#   STAGE=decode    free-running decoding alignment on wikitext prompts
#   STAGE=fd_blocks PART=<B|P>: per-block FD heatmaps on fd_docs (all 16 layers for the source rebuilds, layer 15 for
#                   the treated stream after every single-block (B) or chain (P) replacement)
#   STAGE=sampler   DiT sampling sweep on owt_glp (MAX_SEQS, default 256): SAMPLER=<ode|sde> STEPS CFGW DITSEED DUMP
#   STAGE=noise_chains SET=<owt_glp|wikitext> NC=<write|mlp>: norm-matched noise chains (complete-stack baselines)
#
# Env: STAGE (required), SET, PRESET, MAX_SEQS, BATCH (default 4), OUT_ROOT (default $SDAF_OUT/eval/fidelity_1202),
#      VAE_CKPT / DIT_CKPT / SAE_DIR (defaults: the frozen working set in llama1b_artifact_ledger.md).
#SBATCH --job-name=fidelity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# sized from smoke 2030146: peak RSS 13 GB, ~2.2 cores busy (GPU-bound). Main runs pass --mem=48G (metric arrays
# accumulate on the host: ~4 GB for the largest set).
#SBATCH --output=/scratch/%u/specdec_af_llama/logs/%x-%j.out
#SBATCH --error=/scratch/%u/specdec_af_llama/logs/%x-%j.err
#SBATCH --no-requeue
set -euo pipefail

STAGE="${STAGE:?set STAGE (sets|smoke|fidelity|sae_base|mlp|fd|decode|fd_blocks|sampler|noise_chains)}"
SDAF_REPO="${SDAF_REPO:-$HOME/SDAF}"
export AICR_WANDB="${AICR_WANDB:-off}"
# shellcheck disable=SC1091
source "$SDAF_REPO/scripts/aicr/aicr_env.sh"

OUT_ROOT="${OUT_ROOT:-$SDAF_OUT/eval/fidelity_1202}"
SETS_DIR="${SETS_DIR:-$SDAF_ROOT/eval_sets}"
VAE_CKPT="${VAE_CKPT:-$SDAF_OUT/train/vae_v3_rtx/checkpoints/final.pt}"
DIT_CKPT="${DIT_CKPT:-$SDAF_OUT/ldm/dit_B_plain/saved/step_00060476_resume.pt}"
SAE_DIR="${SAE_DIR:-$SDAF_ROOT/sae/sae-Llama-3.2-1B-131k}"
BATCH="${BATCH:-4}"
MAXA=(); [[ -n "${MAX_SEQS:-}" ]] && MAXA=(--max-seqs "$MAX_SEQS")
COMMON=(--sets-dir "$SETS_DIR" --ldm-checkpoint "$DIT_CKPT" --vae-checkpoint "$VAE_CKPT" --batch-size "$BATCH")
echo "stage=$STAGE set=${SET:-} preset=${PRESET:-} out=$OUT_ROOT vae=$VAE_CKPT dit=$DIT_CKPT sae=$SAE_DIR"

case "$STAGE" in
  sets)
    BSA=(); [[ -n "${BUILD_SETS:-}" ]] && read -r -a BSA <<< "--sets $BUILD_SETS"
    python scripts/aicr/build_eval_sets.py --val-tokens "$SDAF_ROOT/tokens/l1b/val.npy" --out "$SETS_DIR" "${BSA[@]}"
    if [[ ! -f "$SAE_DIR/config.json" ]]; then
      # the only online step (public repo); the gated Llama files and the datasets come from the local HF cache
      HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as d; d('EleutherAI/sae-Llama-3.2-1B-131k', local_dir='$SAE_DIR')"
    fi
    python -c "from transformers import AutoModelForCausalLM as M; M.from_pretrained('meta-llama/Llama-3.2-1B')" \
      && echo "base model cached"
    ;;
  smoke)
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets owt_glp wikitext --out "$OUT_ROOT/smoke" \
      --conditions preset:smoke --sae-dir "$SAE_DIR" --teacher-bf16 --max-seqs "${MAX_SEQS:-8}"
    ;;
  fidelity)
    SET="${SET:?set SET}"
    PRESET="${PRESET:-full}"
    FDA=(); [[ "$SET" == "owt_glp" ]] && FDA=(--fd-per-seq 25)     # ~50k FD positions over 2048 docs (GLP's n)
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets "$SET" --out "$OUT_ROOT/main" \
      --conditions "preset:$PRESET" --sae-dir "$SAE_DIR" --teacher-bf16 "${MAXA[@]}" "${FDA[@]}"
    ;;
  sae_base)
    # no VAE / DiT: the SAE in its native (base-model) setting, same sets and splice
    SMA=(); OUTB="$OUT_ROOT/sae_base"
    [[ -n "${SUBMIN:-}" ]] && SMA=(--sub-min "$SUBMIN") && OUTB="$OUT_ROOT/sae_base_sub$SUBMIN"
    python -m specdec_af.analysis.fidelity --sets-dir "$SETS_DIR" --sets owt_glp wikitext --out "$OUTB" \
      --model meta-llama/Llama-3.2-1B --conditions preset:base_sae --sae-dir "$SAE_DIR" --batch-size "$BATCH" \
      "${MAXA[@]}" "${SMA[@]}"
    ;;
  mlp)
    SET="${SET:?set SET}"
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets "$SET" --out "$OUT_ROOT/mlp" --sub-min 32 \
      --conditions preset:mlp --sae-dir "$SAE_DIR" --teacher-bf16 --no-attn "${MAXA[@]}"
    ;;
  fd)
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets fd_docs --out "$OUT_ROOT/fd" \
      --conditions preset:fd --sae-dir "$SAE_DIR" --fd-per-seq 1 --no-attn --no-drift "${MAXA[@]}"
    ;;
  decode)
    python -m specdec_af.analysis.decode_align --sets-dir "$SETS_DIR" --set wikitext --out "$OUT_ROOT/decode_align" \
      --ldm-checkpoint "$DIT_CKPT" --vae-checkpoint "$VAE_CKPT" --sae-dir "$SAE_DIR" \
      --calib "$OUT_ROOT/main/calib.pt" --n-prompts "${N_PROMPTS:-256}" --batch-size "${DEC_BATCH:-16}"
    ;;
  fd_blocks)
    PART="${PART:?set PART (B|P)}"
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets fd_docs --out "$OUT_ROOT/fd_blocks_$PART" \
      --conditions "preset:fd_blocks_$PART" --sae-dir "$SAE_DIR" --fd-per-seq 1 --fd-layers all --fd-treated all \
      --fd-treated-layers 15 --no-attn --no-drift "${MAXA[@]}"
    ;;
  sampler)
    SAMPLER="${SAMPLER:-ode}"; STEPS="${STEPS:-50}"; CFGW="${CFGW:-1.0}"; DITSEED="${DITSEED:-0}"
    TAG="${SAMPLER}_s${STEPS}_w${CFGW}_seed${DITSEED}"
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets owt_glp --out "$OUT_ROOT/sampler/$TAG" \
      --conditions preset:sampler --sae-dir "$SAE_DIR" --max-seqs "${MAX_SEQS:-256}" --dit-sampler "$SAMPLER" \
      --dit-steps "$STEPS" --dit-cfg-w "$CFGW" --dit-seed "$DITSEED" --dump-latents "${DUMP:-0}" --no-attn --no-drift
    ;;
  noise_chains)
    # NC=write: full-write noise chains at the set's own sub_min (= the main grid); NC=mlp: SAE-norm m-only chains
    # at sub_min 32 (= STAGE=mlp)
    SET="${SET:?set SET}"; NC="${NC:?set NC (write|mlp)}"
    SMA=(); [[ "$NC" == "mlp" ]] && SMA=(--sub-min 32)
    python -m specdec_af.analysis.fidelity "${COMMON[@]}" --sets "$SET" --out "$OUT_ROOT/noise_chains_$NC" \
      --conditions "preset:noise_chains_$NC" --sae-dir "$SAE_DIR" --no-attn --no-drift "${SMA[@]}" "${MAXA[@]}"
    ;;
  position)
    # CPU: ΔCE vs token position from the (multi-GB) arrays.npz files -> small JSONs for the figures
    for st in owt_glp wikitext lambada; do
      python scripts/figures/extract_position.py --run "$OUT_ROOT/main/$st" --out "$OUT_ROOT/position/main_$st.json" \
        --conds vae.B7 dit.B7 vae.B15 dit.B15 vae_tf.P15 vae.P15 dit.P15
    done
    for st in owt_glp wikitext; do
      python scripts/figures/extract_position.py --run "$OUT_ROOT/mlp/$st" --out "$OUT_ROOT/position/mlp_$st.json" \
        --conds sae.B7:mlp vae.B7:mlp dit.B7:mlp sae.P15:mlp
    done
    ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
echo "done: $STAGE"
