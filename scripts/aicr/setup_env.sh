#!/usr/bin/env bash
# Build the SpecDec-AF Llama-3.2-1B env on AICR (B200 = sm_100 -> needs a cu128+ torch wheel).
# Venv lives on /scratch (home quota); site miniforge supplies python 3.12.
#   bash scripts/aicr/setup_env.sh      (login node is fine; light pip work)
set -euo pipefail
ENV_PREFIX="${ENV_PREFIX:-/scratch/$USER/envs/specdec_llama}"
REPO_DIR="${REPO_DIR:-$HOME/SDAF}"
PY=/apps/aicr/packages/miniforge3/25.3.0-3/3fiwftn/bin/python
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
mkdir -p "$(dirname "$ENV_PREFIX")"
[[ -d $ENV_PREFIX ]] || "$PY" -m venv "$ENV_PREFIX"
export PYTHONNOUSERSITE=1
# shellcheck disable=SC1091
source "$ENV_PREFIX/bin/activate"
pip install --upgrade pip wheel
pip install "torch>=2.7" --index-url "$TORCH_INDEX"
pip install "transformers==4.57.1" "datasets>=3.0,<4" "wandb>=0.17" pyyaml numpy tqdm matplotlib scipy scikit-learn safetensors huggingface_hub pytest pyarrow
pip install -e "$REPO_DIR" --no-deps
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)
print("arch list (empty on a login node; verify on a GPU node):", torch.cuda.get_arch_list())
PY
echo "ENV READY: $ENV_PREFIX"
