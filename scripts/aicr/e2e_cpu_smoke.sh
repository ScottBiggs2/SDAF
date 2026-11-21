#!/bin/bash
# Laptop CPU integration smoke of the Llama-3.2-1B pipeline (no cluster, no network, no real weights).
#
#   E2E_ROOT=/private/tmp/claude-501/e2e bash scripts/aicr/e2e_cpu_smoke.sh            # all stages
#   STAGES="vae export eval" bash scripts/aicr/e2e_cpu_smoke.sh                        # subset (order kept)
#
# Builds a random Llama at the real widths (16 layers, 2048/8192, 32/8 heads, vocab 128,256; ~2.5 GB bf16) and a
# tiny BOS-prefixed uint32 token corpus under $E2E_ROOT, then runs the real CLIs under SPECDEC_FAMILY=llama32_1b with
# the same flag shapes as submit_all.sh / phase0_node.sbatch / _train_core.sh (family schema NOT shrunk: D_CHUNK
# 31,744, 16 blocks). Stages (each is skipped when its marker output exists; `rm -rf $E2E_ROOT/<dir>` to redo):
#   fixture cache vae vae_resume export eval dit dit_resume suite subst glp
# CPU != GPU: bf16 autocast on CPU is pathologically slow in the DiT's backward, so the DiT stages use
# --precision fp32; nothing here validates bf16 numerics, DDP, or throughput. Peak RSS ~3-4 GB; ~1 h+ on 8 CPUs
# (the cache stage dominates: CPU bf16 Llama forwards).
set -euo pipefail
cd "$(dirname "$0")/../.."
E="${E2E_ROOT:-/private/tmp/claude-501/e2e}"
STAGES="${STAGES:-fixture cache vae vae_resume export eval dit dit_resume suite subst glp}"
export SPECDEC_FAMILY=llama32_1b PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= TOKENIZERS_PARALLELISM=false
mkdir -p "$E"
CFG="$E/e2e.yaml"
CACHE="$E/cache_l1b"; OUT="$E/outputs"; TOK="$E/tokens/l1b"
VAE_CK="$OUT/train/vae_e2e/checkpoints/final.pt"; DIT_CK="$OUT/ldm/dit_e2e/checkpoints/final.pt"
LAT="$OUT/latents/vae_e2e"

write_config() {
  cat > "$CFG" <<EOF
base: $PWD/configs/llama1b.yaml
model: {name: $E/llama_rand}
paths: {cache_dir: $CACHE, output_dir: $OUT}
cache_v2: {n_pos: 4, n_calibration_seq: 8, seqs_per_shard: 4, val_shards: 2, val_positions: 16}
stream: {tokens_path: $TOK/train.npy, n_pos: 4, n_pos_vae: 4, n_pos_dit: 4, seqs_per_chunk: 2, micro_bs: 1}
vae: {d_latent: 64, hidden: 256, n_res_blocks: 1}
training: {batch_size: 32, lr_warmup_steps: 2, beta_anneal_steps: 3, n_steps: 6, log_every: 1, val_every_steps: 3, val_max_batches: 1, inflight_every_steps: 3, inflight_positions: 8, checkpoint: {every_minutes: 1000}}
ldm:
  encoder: {path: $E/llama_rand}
  dit: {depth: 2, d_model: 128, n_heads: 4}
  training: {batch_size: 32, n_steps: 4, lr_warmup_steps: 1, val_every_steps: 2, val_positions: 16, val_max_positions: 16, inflight_every_steps: 2, inflight_positions: 8, inflight_sampler_steps: 3, log_every: 1}
logging: {require_wandb: false}
EOF
}

stage_fixture() { python scripts/aicr/e2e_make_fixture.py --root "$E"; write_config; }

stage_cache() {   # == phase0_node.sbatch stage_cache (calibration, train slice, val, roundtrip), tiny --n-seq
  [[ -f "$CACHE/roundtrip.json" ]] && { echo "[skip] cache"; return; }
  local C=(python -m specdec_af.data.collect_v2 --config "$CFG" --cache-dir "$CACHE" --cpu --batch-size 2)
  "${C[@]}" --stage calibration --tokens "$TOK/train.npy" --interleave
  "${C[@]}" --stage main --tokens "$TOK/train.npy" --interleave --n-seq 16 --shard-offset 0 --no-write-split
  "${C[@]}" --stage main --tokens "$TOK/val.npy" --interleave --n-seq 8 --seq-offset 0 --shard-offset 4 --val-shards 2
  "${C[@]}" --stage roundtrip --n-roundtrip 8
  cat "$CACHE/split.json"
}

vae() {  # vae <n_steps>   (flags as _train_core.sh stage vae; world=1 python instead of torchrun)
  python -m specdec_af.training.train --config "$CFG" --run-name vae_e2e --data-source stream --cpu --num-workers 0 \
    --n-steps "$1" --batch-size 32 --checkpoint-every-steps 3 --resume auto --val-every-steps 3 --log-every 1 \
    --wandb-project none --max-wall-minutes 1400 --beta-anneal-steps 3 --lr-warmup-steps 2 --abort-on-nan
}
stage_vae() { [[ -f "$VAE_CK" ]] && { echo "[skip] vae"; return; }; vae 6; }
stage_vae_resume() {   # extends n_steps: --resume auto must pick up final.pt (step 6) and finish at 8
  [[ "$(python -c "import json;print(json.load(open('$OUT/train/vae_e2e/training_summary.json')).get('n_steps_completed'))" 2>/dev/null)" == 8 ]] \
    && { echo "[skip] vae_resume"; return; }
  vae 8
}

stage_export() {   # == post_vae task line 1
  [[ -f "$LAT/mu.npy" ]] && { echo "[skip] export"; return; }
  python -m specdec_af.export_latents --checkpoint "$VAE_CK" --run-name vae_e2e --config "$CFG" --pos-batch 8 --cpu
}
stage_eval() {     # == post_vae task lines 2-3 (val, train)
  local s; for s in val train; do
    python -m specdec_af.evaluate --checkpoint "$VAE_CK" --config "$CFG" --splits $s --out "$OUT/eval/vae_e2e_$s" \
      --n-positions 8 --pos-batch 4 --cpu
  done
}

dit() {  # dit <n_steps>   (flags as _train_core.sh stage dit; DiT dims from the tiny config, not --dit-size)
  python -m specdec_af.ldm.train_ldm --config "$CFG" --run-name dit_e2e --objective flow --terminal-logit-kl 0.0 \
    --z-source mu --train-half all --data-source stream --vae-checkpoint "$VAE_CK" --latents-dir "$LAT" \
    --n-steps "$1" --batch-size 32 --checkpoint-every-steps 2 --resume auto --max-wall-minutes 1400 \
    --wandb-project none --log-every 1 --precision fp32 --cpu
}
stage_dit() { [[ -f "$DIT_CK" ]] && { echo "[skip] dit"; return; }; dit 4; }
stage_dit_resume() {   # same for the DiT: final.pt at step 4 -> resume to 6
  [[ -f "$OUT/ldm/dit_e2e/.resumed_ok" ]] && { echo "[skip] dit_resume"; return; }
  dit 6 | tee "$OUT/ldm/dit_e2e/resume.log"
  grep -q "resumed from" "$OUT/ldm/dit_e2e/resume.log" && touch "$OUT/ldm/dit_e2e/.resumed_ok"
}

stage_suite() {    # == post_dit task lines (val, train)
  local s; for s in val train; do
    python -m specdec_af.ldm.evaluate_ldm suite --checkpoint "$DIT_CK" --split $s --out "$OUT/eval/dit_e2e_$s" \
      --n-positions 8 --steps 3 --batch 4 --cpu
  done
}
stage_subst() {
  python -m specdec_af.analysis.substitution --checkpoint "$VAE_CK" --config "$CFG" --out "$OUT/eval/subst" \
    --n-positions 4 --batch-size 2 --n-mean-positions 8 --ldm-checkpoint "$DIT_CK" --ldm-steps 3 --cpu
}
stage_glp() {
  python -m specdec_af.analysis.glp_compare --vae-checkpoint "$VAE_CK" --ldm-checkpoint "$DIT_CK" \
    --tokens-path "$TOK/val.npy" --out "$OUT/eval/glp" --model-name "$E/llama_rand" --layer 7 --n-fd 16 \
    --positions-per-seq 2 --splice-seqs 2 --splice-batch 1 --n-per-position 2 --batch 2 --ldm-steps 3 --cpu
}

[[ -f "$CFG" ]] || write_config
for s in $STAGES; do echo "=== e2e stage: $s $(date '+%FT%T') ==="; "stage_$s"; done
echo "e2e_cpu_smoke: DONE"
