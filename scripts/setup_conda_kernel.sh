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
#   scripts/setup_conda_kernel.sh --recreate       # remove the environment, then create it again
#   scripts/setup_conda_kernel.sh --uninstall      # remove the kernel and the environment
#
# Options:
#   --name NAME          The environment name and the kernel name (default: llmlab).
#   --prefix PATH        Create the environment in PATH. PATH must be a folder for this environment
#                        only. The default is ~/work/.conda/envs/NAME if ~/work exists (the folder
#                        that persists on the Jupyter server), else the envs/ folder of conda.
#   --python VERSION     The Python version: 3.10, 3.11, or 3.12 (default: 3.12). Python 3.13 and
#                        later do not work: fasttext-wheel (notebook 05) has no wheel for them, and
#                        its source does not compile with a new GCC.
#   --torch MODE         auto (default): the CUDA build if nvidia-smi finds a GPU, else the CPU build.
#                        cpu: the CPU build. cuda: the default build of PyPI, with CUDA.
#   --kernel-prefix PATH Install the kernel spec into PATH/share/jupyter/kernels, not into
#                        ~/.local/share/jupyter. Use it if `jupyter --paths` does not list ~/.local.
#   --recreate           Remove the environment if it exists, then create it again. Use it if
#                        the environment has a Python version that does not work.
#   --uninstall          Remove the kernel spec and the environment.
#
# If conda is not installed, the script installs Miniforge into ~/miniforge3 (no root access).
# You can run the script again: it uses the environment that exists and updates the packages.
# It stops if the Python of that environment is not 3.10, 3.11, or 3.12.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="llmlab"
PREFIX=""
PYTHON_VERSION="3.12"
TORCH_MODE="auto"
KERNEL_PREFIX=""
UNINSTALL=0
RECREATE=0
SUPPORTED_PYTHONS="3.10 3.11 3.12"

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
        --recreate) RECREATE=1; shift ;;
        -h | --help) usage 0 ;;
        *) echo "error: unknown option $1" >&2; usage 1 ;;
    esac
done
case "$TORCH_MODE" in
    auto | cpu | cuda) ;;
    *) echo "error: --torch must be auto, cpu, or cuda" >&2; exit 1 ;;
esac

step() { printf '\n==> %s\n' "$*"; }

is_supported_python() { [[ " $SUPPORTED_PYTHONS " == *" $1 "* ]]; }

if ! is_supported_python "$PYTHON_VERSION"; then
    echo "error: --python $PYTHON_VERSION does not work. Use one of: $SUPPORTED_PYTHONS." >&2
    echo "fasttext-wheel (notebook 05) has wheels only up to Python 3.12." >&2
    exit 1
fi

# Packages in ~/.local or on PYTHONPATH must not hide the packages of the environment:
# pip skips a package that it can see there, and the kernel then imports the wrong copy.
export PYTHONNOUSERSITE=1
unset PYTHONPATH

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
if [[ -z "$PREFIX" && -d "$HOME/work" ]]; then
    PREFIX="$HOME/work/.conda/envs/$NAME"
fi
# The shell does not expand a "~" in quotes.
if [[ "$PREFIX" == "~" || "$PREFIX" == "~/"* ]]; then
    PREFIX="$HOME${PREFIX#"~"}"
fi
# conda deletes the full folder when it removes an environment. Stop if the folder has other files.
if [[ -d "$PREFIX" ]]; then
    PREFIX="$(cd "$PREFIX" && pwd -P)"
    case "$(cd "$ROOT" && pwd -P)/" in
        "${PREFIX%/}/"*)
            echo "error: --prefix $PREFIX contains this repository." >&2
            echo "Use a folder for the environment only, for example $PREFIX/.conda/envs/$NAME." >&2
            exit 1
            ;;
    esac
    if [[ ! -d "$PREFIX/conda-meta" && -n "$(ls -A "$PREFIX")" ]]; then
        echo "error: --prefix $PREFIX has files in it, but it is not a conda environment." >&2
        echo "Use a new or empty folder, for example $PREFIX/.conda/envs/$NAME." >&2
        exit 1
    fi
fi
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
if [[ "$RECREATE" == 1 && -d "$ENV_PATH" ]]; then
    step "Removing the environment $ENV_PATH (--recreate)"
    "$CONDA" env remove -y "${ENV_ARGS[@]}"
fi
if [[ -x "$ENV_PYTHON" ]]; then
    EXISTING_VERSION="$("$ENV_PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    if ! is_supported_python "$EXISTING_VERSION"; then
        RERUN_ARGS=""
        if [[ "$NAME" != "llmlab" ]]; then RERUN_ARGS+=" --name $NAME"; fi
        if [[ -n "$PREFIX" ]]; then RERUN_ARGS+=" --prefix $PREFIX"; fi
        echo "error: the environment $ENV_PATH has Python $EXISTING_VERSION." >&2
        echo "The notebooks need Python $SUPPORTED_PYTHONS: fasttext-wheel has no wheel for $EXISTING_VERSION." >&2
        echo "To remove this environment and create it again with Python $PYTHON_VERSION, run:" >&2
        echo "  scripts/setup_conda_kernel.sh --recreate$RERUN_ARGS" >&2
        exit 1
    fi
    step "The environment $ENV_PATH exists (Python $EXISTING_VERSION). Its packages are updated"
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
# The kernel runs with the same isolation as this script: no packages from ~/.local.
"$ENV_PYTHON" - "$NAME" "$KERNEL_PREFIX" << 'EOF'
import json
import sys
from pathlib import Path

from jupyter_client.kernelspec import KernelSpecManager

name, prefix = sys.argv[1], sys.argv[2]
if prefix:
    kernel_dir = Path(prefix) / "share" / "jupyter" / "kernels" / name
else:
    kernel_dir = Path(KernelSpecManager().user_kernel_dir) / name
path = kernel_dir / "kernel.json"
spec = json.loads(path.read_text())
spec.setdefault("env", {})["PYTHONNOUSERSITE"] = "1"
path.write_text(json.dumps(spec, indent=1))
print(f"kernel spec: {path}")
EOF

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
    if ! "$ENV_PYTHON" -m pip check; then
        echo "WARNING: pip check found the conflicts above in the environment." >&2
    fi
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
