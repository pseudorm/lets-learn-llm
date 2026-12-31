#!/usr/bin/env bash
# Create a conda environment for the notebooks and register it as a Jupyter kernel.
#
# Use it on a remote JupyterLab server: open a terminal in JupyterLab, go to this
# repository, and run the script. Then select the kernel in each notebook.
#
#   scripts/setup_conda_kernel.sh                  # environment "llmlab", kernel "Python (llmlab)"
#   scripts/setup_conda_kernel.sh --name myenv     # another environment and kernel name
#   scripts/setup_conda_kernel.sh --prefix /data/envs/llmlab   # the environment in a folder that persists
#   scripts/setup_conda_kernel.sh --torch cpu      # the CPU build of torch (cpu, cuda, or auto)
#   scripts/setup_conda_kernel.sh --uninstall      # remove the kernel and the environment
#
# Options:
#   --name NAME          The environment name and the kernel name (default: llmlab).
#   --prefix PATH        Create the environment in PATH, not in the envs/ folder of conda.
#   --python VERSION     The Python version (default: 3.12).
#   --torch MODE         auto (default): the CUDA build if nvidia-smi finds a GPU, else the CPU build.
#                        cpu: the CPU build. cuda: the default build of PyPI, with CUDA.
#   --kernel-prefix PATH Install the kernel spec into PATH/share/jupyter/kernels, not into
#                        ~/.local/share/jupyter. Use it if `jupyter --paths` does not list ~/.local.
#   --uninstall          Remove the kernel spec and the environment.
#
# If conda is not installed, the script installs Miniforge into ~/miniforge3 (no root access).
# You can run the script again: it uses the environment that exists and updates the packages.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="llmlab"
PREFIX=""
PYTHON_VERSION="3.12"
TORCH_MODE="auto"
KERNEL_PREFIX=""
UNINSTALL=0

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) NAME="$2"; shift 2 ;;
        --prefix) PREFIX="$2"; shift 2 ;;
        --python) PYTHON_VERSION="$2"; shift 2 ;;
        --torch) TORCH_MODE="$2"; shift 2 ;;
        --kernel-prefix) KERNEL_PREFIX="$2"; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        -h | --help) usage 0 ;;
        *) echo "error: unknown option $1" >&2; usage 1 ;;
    esac
done
case "$TORCH_MODE" in
    auto | cpu | cuda) ;;
    *) echo "error: --torch must be auto, cpu, or cuda" >&2; exit 1 ;;
esac

step() { printf '\n==> %s\n' "$*"; }

# --- 1. Find conda, or install Miniforge -------------------------------------------
find_conda() {
    if command -v conda > /dev/null 2>&1; then
        command -v conda
        return
    fi
    local candidate
    for candidate in "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda; do
        if [[ -x "$candidate/bin/conda" ]]; then
            echo "$candidate/bin/conda"
            return
        fi
    done
}

CONDA="$(find_conda || true)"
if [[ -z "$CONDA" ]]; then
    if [[ "$UNINSTALL" == 1 ]]; then
        echo "conda is not installed: there is no environment to remove." >&2
        exit 1
    fi
    step "conda is not installed. Installing Miniforge into ~/miniforge3"
    installer="$(mktemp -d)/miniforge.sh"
    curl -fsSL -o "$installer" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
    bash "$installer" -b -p "$HOME/miniforge3"
    rm -f "$installer"
    CONDA="$HOME/miniforge3/bin/conda"
fi
echo "conda: $CONDA"

# The environment is named (-n NAME) or in a folder (-p PREFIX).
if [[ -n "$PREFIX" ]]; then
    ENV_ARGS=(-p "$PREFIX")
    ENV_PATH="$PREFIX"
else
    ENV_ARGS=(-n "$NAME")
    ENV_PATH="$("$CONDA" info --base)/envs/$NAME"
fi
ENV_PYTHON="$ENV_PATH/bin/python"

# --- Uninstall ---------------------------------------------------------------------
if [[ "$UNINSTALL" == 1 ]]; then
    step "Removing the kernel $NAME and the environment $ENV_PATH"
    if [[ -x "$ENV_PYTHON" ]]; then
        "$ENV_PYTHON" -m jupyter kernelspec remove -y "$NAME" 2> /dev/null || true
    fi
    jupyter kernelspec remove -y "$NAME" 2> /dev/null || true
    if [[ -n "$KERNEL_PREFIX" ]]; then
        rm -rf "$KERNEL_PREFIX/share/jupyter/kernels/$NAME"
    fi
    "$CONDA" env remove -y "${ENV_ARGS[@]}" || true
    echo "Done."
    exit 0
fi

# --- 2. Create the environment -----------------------------------------------------
if [[ -x "$ENV_PYTHON" ]]; then
    step "The environment $ENV_PATH exists. Its packages are updated"
else
    step "Creating the environment $ENV_PATH with Python $PYTHON_VERSION"
    "$CONDA" create -y "${ENV_ARGS[@]}" "python=$PYTHON_VERSION" pip
fi

# --- 3. Install torch, then the requirements ---------------------------------------
# Run pip as "python -m pip" of the environment, so that no other pip is used.
pip_install() { "$ENV_PYTHON" -m pip install --upgrade "$@"; }

if [[ "$TORCH_MODE" == "auto" ]]; then
    if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi -L > /dev/null 2>&1; then
        TORCH_MODE="cuda"
    else
        TORCH_MODE="cpu"
    fi
fi
if [[ "$TORCH_MODE" == "cpu" && "$(uname)" == "Linux" ]]; then
    # The default torch on Linux is the CUDA build (several GB). The CPU build is much smaller.
    step "Installing the CPU build of torch"
    pip_install --index-url https://download.pytorch.org/whl/cpu torch
else
    step "Installing torch ($TORCH_MODE)"
    pip_install torch
fi

step "Installing requirements.txt"
pip_install -r "$ROOT/requirements.txt"

# --- 4. Register the kernel --------------------------------------------------------
step "Registering the kernel \"Python ($NAME)\""
KERNEL_ARGS=(--name "$NAME" --display-name "Python ($NAME)")
if [[ -n "$KERNEL_PREFIX" ]]; then
    KERNEL_ARGS+=(--prefix "$KERNEL_PREFIX")
else
    KERNEL_ARGS+=(--user)
fi
"$ENV_PYTHON" -m ipykernel install "${KERNEL_ARGS[@]}"

# --- 5. Check the result -----------------------------------------------------------
step "Checking the environment"
(
    # The same check as the setup cell of a notebook: start in notebooks/, find llmlab.
    cd "$ROOT/notebooks"
    "$ENV_PYTHON" - << 'EOF'
import sys
from pathlib import Path

root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llmlab").is_dir())
sys.path.insert(0, str(root))

import torch

import llmlab.env

print(f"python: {sys.executable}")
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
print(f"llmlab found in {root}")
EOF
)

# The kernel must be visible to the Jupyter server. The server can use another Python,
# so ask the jupyter on the PATH if there is one, else the jupyter of the environment.
if command -v jupyter > /dev/null 2>&1; then
    JUPYTER=(jupyter)
else
    JUPYTER=("$ENV_PYTHON" -m jupyter)
fi
if "${JUPYTER[@]}" kernelspec list 2> /dev/null | awk '{print $1}' | grep -qx "$NAME"; then
    echo "kernel: $NAME is registered"
else
    echo "WARNING: jupyter kernelspec list does not show $NAME." >&2
    echo "Run 'jupyter --paths' and run this script again with --kernel-prefix <a data folder>." >&2
fi

UNINSTALL_ARGS=""
if [[ "$NAME" != "llmlab" ]]; then UNINSTALL_ARGS+=" --name $NAME"; fi
if [[ -n "$PREFIX" ]]; then UNINSTALL_ARGS+=" --prefix $PREFIX"; fi
cat << EOF

Done. In JupyterLab:
  1. Reload the page in the browser.
  2. Open a notebook in notebooks/.
  3. Select Kernel > Change Kernel... > Python ($NAME).
To remove the kernel and the environment: scripts/setup_conda_kernel.sh --uninstall$UNINSTALL_ARGS
EOF
