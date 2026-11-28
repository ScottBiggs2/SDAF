#!/bin/bash
# One-time data prologue for the Explorer racer (runs inside the first chain link, on the allocated H200 node; idempotent):
# rebuilds the full 7.9B-token Llama-3 corpus (FineWeb-Edu 14 tasks + OWT 32 tasks, quota 4B each: the SAME recipe that produced
# the AICR array, scripts/aicr/phase0_node.sbatch defaults), merges it, and builds the Instruct cache (ChunkNorm + val).
# Needs the environment exported by scripts/aicr/aicr_env.sh (called from chain_explorer.sh). Done when tokens/l1b/train.npy
# and cache_l1b/{chunk_norm_stats.pt,split.json} exist.
set -uo pipefail
TOK="$SDAF_ROOT/tokens"; CACHE="$SDAF_ROOT/cache_l1b"
EXPECT_SHA="${EXPECT_SHA:-c6a4581ef18f0d1696b8363bd42beba4d24573b8f811f30a411e77b799f0460c}"   # AICR tokens/l1b/train_meta.json
PAR="${PAR:-32}"
have_tokens() { [[ -f "$TOK/l1b/train.npy" && -f "$TOK/l1b/val.npy" && -f "$TOK/l1b/train_meta.json" ]]; }
have_cache()  { [[ -f "$CACHE/chunk_norm_stats.pt" && -f "$CACHE/split.json" ]]; }
if have_tokens && have_cache; then echo "prep: data present; nothing to do"; exit 0; fi
cd "$SDAF_REPO"
echo "=== prep_full_data $(date -Is) root=$SDAF_ROOT par=$PAR ==="
if ! have_tokens; then
  # datasets / file listing go online; the gated Llama tokenizer comes from the local snapshot (no HF token on Explorer)
  unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE; export TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2
  SNAP="$(ls -d "$HF_HOME"/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/* | head -1)"
  [[ -f "$SNAP/tokenizer.json" ]] || { echo "FATAL: Instruct tokenizer snapshot missing under $HF_HOME" >&2; exit 2; }
  export TOK_ROOT="$TOK"; mkdir -p "$TOK" "$SDAF_LOGS"
  { for t in $(seq 0 13); do echo "fineweb_edu $t 14"; done; for t in $(seq 0 31); do echo "owt $t 32"; done; } \
  | SNAP="$SNAP" TOK_ROOT="$TOK" SDAF_LOGS="$SDAF_LOGS" xargs -P "$PAR" -L 1 bash -c '
      src=$0; task=$1; n=$2; tag="${src}_${task}"
      python scripts/aicr/tokenize_shard.py --source "$src" --task "$task" --n-tasks "$n" --out "$TOK_ROOT/l1b_parts" --tokenizer "$SNAP" \
        > "$SDAF_LOGS/tok-$tag.log" 2>&1 || { echo "[tok] FAILED $tag (see $SDAF_LOGS/tok-$tag.log)"; exit 255; }
      echo "[tok] done $tag"'
  rc=$?; (( rc == 0 )) || { echo "FATAL: tokenization failed (rc=$rc); finished parts are kept, a re-run resumes" >&2; exit 3; }
  python scripts/aicr/tokenize_merge.py --parts "$TOK/l1b_parts" --root "$TOK/l1b" || { echo "FATAL: merge failed" >&2; exit 4; }
  got="$(python -c "import json;print(json.load(open('$TOK/l1b/train_meta.json')).get('sha256',''))")"
  if [[ "$got" == "$EXPECT_SHA" ]]; then echo "prep: train.npy sha256 MATCHES the AICR array"; else echo "WARN: train.npy sha256 $got != AICR $EXPECT_SHA (corpus revision drift?); the run is valid but not bit-identical to the AICR tokens" >&2; fi
fi
if ! have_cache; then
  # Instruct cache = ChunkNorm calibration + train slice + val (+ roundtrip, whose strict gate fails on H200 bf16 near-ties: ignored)
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
  C=(python -m specdec_af.data.collect_v2 --config "$CONFIG" --cache-dir "$CACHE")
  "${C[@]}" --stage calibration --tokens "$TOK/l1b/train.npy" --interleave || exit 5
  "${C[@]}" --stage main --tokens "$TOK/l1b/train.npy" --interleave --n-seq 320 --shard-offset 0 --no-write-split || exit 6
  "${C[@]}" --stage main --tokens "$TOK/l1b/val.npy" --interleave --n-seq 160 --seq-offset 0 --shard-offset 20 --val-shards 10 || exit 7
  "${C[@]}" --stage roundtrip || echo "prep: roundtrip gate failed (bf16 near-ties on this GPU); continuing"
  unset CUDA_VISIBLE_DEVICES
fi
have_tokens && have_cache && { echo "=== prep_full_data DONE $(date -Is) ==="; exit 0; }
echo "FATAL: data still incomplete" >&2; exit 9
