#!/usr/bin/env bash
# Check the format and the lint of the code.
#
#   scripts/lint.sh          # check only. Exit 1 if there is a problem.
#   scripts/lint.sh --fix    # format the code, then apply the safe ruff fixes
#
# black formats llmlab/, scripts/ and the code cells of src/*.nb.
# ruff checks llmlab/, scripts/ and solutions/*.ipynb. The exercise notebooks
# are not checked, because their stubs leave names unused on purpose.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
BIN="$(dirname "$PY")"

if [[ "${1:-}" == "--fix" ]]; then
    "$BIN/black" -q llmlab scripts figures
    "$PY" scripts/format_sources.py
    "$PY" scripts/build_notebooks.py > /dev/null
    "$BIN/ruff" check --fix llmlab scripts figures
    exit 0
fi

"$BIN/black" --check -q llmlab scripts figures
"$PY" scripts/format_sources.py --check
"$BIN/ruff" check llmlab scripts figures solutions
