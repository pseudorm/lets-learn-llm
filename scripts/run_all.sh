#!/usr/bin/env bash
# Build all notebooks, then run every solution notebook.
#
# All caches stay inside this folder. On a GPU or Trainium host, run:
#   LLMLAB_RUN_GPU=1 scripts/run_all.sh
# To run some notebooks only:
#   scripts/run_all.sh 00 01
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.uv-cache}"
export HF_HOME="${HF_HOME:-$ROOT/data/hf}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-$ROOT/data/tiktoken}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/data/torch}"
export XDG_CACHE_HOME="$ROOT/.cache"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export IPYTHONDIR="$ROOT/.cache/ipython"
export JUPYTER_DATA_DIR="$ROOT/.cache/jupyter"
export JUPYTER_CONFIG_DIR="$ROOT/.cache/jupyter-config"
export JUPYTER_PLATFORM_DIRS=1
export MPLBACKEND=module://matplotlib_inline.backend_inline

PY="${PYTHON:-$ROOT/.venv/bin/python}"
"$PY" scripts/build_notebooks.py "$@"
"$PY" scripts/run_notebooks.py "$@"
