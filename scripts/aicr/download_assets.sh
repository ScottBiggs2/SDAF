#!/bin/bash
# One-time: pull every external asset the Llama pipeline reads into /scratch/$USER/hf_cache, from the LOGIN node
# (network reachable there; compute jobs then run with HF_HUB_OFFLINE=1, see aicr_env.sh).
#   bash scripts/aicr/download_assets.sh            # model + tokenizer + eval datasets (~3 GB)
# Corpora (FineWeb-Edu, OpenWebText) are fetched by the tokenization job itself (parquet shards, online).
set -euo pipefail
: "${USER:=$(id -un)}"
SDAF_VENV="${SDAF_VENV:-/scratch/$USER/envs/specdec_llama}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-/scratch/$USER/hf_cache}"
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"   # gated meta-llama repo
export PYTHONNOUSERSITE=1
mkdir -p "$HF_HOME"
# shellcheck disable=SC1091
source "$SDAF_VENV/bin/activate"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("meta-llama/Llama-3.2-1B-Instruct", allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"])
print("llama snapshot:", p, sorted(os.listdir(p)))
from datasets import load_dataset
for args in [("Salesforce/wikitext", "wikitext-103-raw-v1"), ("EleutherAI/lambada_openai", "default"),
             ("Rowan/hellaswag", None), ("cais/mmlu", "all")]:
    try:
        ds = load_dataset(*[a for a in args if a])
        print("ok", args, {k: len(v) for k, v in ds.items()})
    except Exception as e:  # report, do not abort: benchmarks are optional extras
        print("WARN", args, type(e).__name__, str(e)[:200])
PY
echo "ASSETS READY under $HF_HOME"
