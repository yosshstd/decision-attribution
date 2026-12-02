#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/.." && pwd)"
cache_root="${DECISION_ATTRIBUTION_HOME:-/content/decision-attribution-cache}"
export DECISION_ATTRIBUTION_HOME="$cache_root"
export DECISION_ATTRIBUTION_OUTPUTS="${DECISION_ATTRIBUTION_OUTPUTS:-$cache_root/outputs}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi was not found; select a GPU runtime in Colab" >&2
  exit 2
fi

mkdir -p "$cache_root"
cd "$project_dir"

uv sync --no-dev
uv run python scripts/fetch_assets.py --component all

gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
cuda_version="$(nvcc --version | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)"
build_key="$(printf '%s-%s' "$gpu_name" "$cuda_version" | tr -cs '[:alnum:]._-' '_')"
export LLAMA_TQ_DIR="$cache_root/llama-tq"
export LLAMA_TQ_BUILD_DIR="$cache_root/build/llama-tq-$build_key"
export LLAMA_ATTRIBUTION_BIN="$LLAMA_TQ_BUILD_DIR/bin/llama-attribution"
export DECIDER_GGUF="$cache_root/models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-Q4_K_M.gguf"
export DECIDER_MMPROJ="$cache_root/models/pplx-decider-flash-v1.3/mmproj-pplx-decider-flash-v1.3-F16.gguf"
export DECIDER_TOKENIZER="$cache_root/models/pplx-decider-flash-v1.3/tokenizer.json"
export DECIDER_DECISION_CONFIG="$cache_root/models/pplx-decider-flash-v1.3/decision_config.json"

scripts/build_native.sh cuda
ENV_FILE="$cache_root/colab-env.json" \
CACHE_ROOT="$cache_root" \
BUILD_DIR="$LLAMA_TQ_BUILD_DIR" \
BIN="$LLAMA_ATTRIBUTION_BIN" \
python3 - <<'PY'
import json
import os
from pathlib import Path

payload = {
    "DECISION_ATTRIBUTION_HOME": os.environ["CACHE_ROOT"],
    "DECISION_ATTRIBUTION_OUTPUTS": os.path.join(os.environ["CACHE_ROOT"], "outputs"),
    "LLAMA_TQ_DIR": os.path.join(os.environ["CACHE_ROOT"], "llama-tq"),
    "LLAMA_TQ_BUILD_DIR": os.environ["BUILD_DIR"],
    "LLAMA_ATTRIBUTION_BIN": os.environ["BIN"],
    "DECIDER_GGUF": os.path.join(os.environ["CACHE_ROOT"], "models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-Q4_K_M.gguf"),
    "DECIDER_MMPROJ": os.path.join(os.environ["CACHE_ROOT"], "models/pplx-decider-flash-v1.3/mmproj-pplx-decider-flash-v1.3-F16.gguf"),
    "DECIDER_TOKENIZER": os.path.join(os.environ["CACHE_ROOT"], "models/pplx-decider-flash-v1.3/tokenizer.json"),
    "DECIDER_DECISION_CONFIG": os.path.join(os.environ["CACHE_ROOT"], "models/pplx-decider-flash-v1.3/decision_config.json"),
}
Path(os.environ["ENV_FILE"]).write_text(json.dumps(payload, indent=2) + "\n")
PY
uv run decision-attribution status
