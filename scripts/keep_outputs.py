"""Build the notebooks again after a change of text only, and keep the outputs of solutions/.

The build writes solutions/NN_*.ipynb with no outputs. After a change of markdown
or hint cells only, it is not necessary to run the notebook again: the code and its
outputs are the same. This script builds the notebooks, then copies the outputs of
each code cell from the committed solution notebook (git HEAD) into the new one.
It matches the cells by their exact source, so new markdown cells do not matter.

The script stops with an error if a code cell has a source that the committed
notebook does not have. In that case the code changed: run the notebook
(scripts/run_all.sh NN, or scripts/k8s_test.py run cpu NN) instead.

Usage:
    python scripts/keep_outputs.py 06            # one notebook
    python scripts/keep_outputs.py 06 07 --ref HEAD~1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
SOL = ROOT / "solutions"


def committed_notebook(path: Path, ref: str):
    """The notebook at path as it is in the git commit ref."""
    relative = path.relative_to(ROOT).as_posix()
    result = subprocess.run(
        ["git", "show", f"{ref}:{relative}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f"{relative} is not in {ref}: run the notebook instead")
    return nbformat.reads(result.stdout, as_version=4)


def copy_outputs(path: Path, ref: str) -> int:
    """Copy the outputs into the new notebook at path. Returns the number of code cells."""
    old = committed_notebook(path, ref)
    new = nbformat.read(path, as_version=4)
    # The same source can occur more than once: use the old cells in their order.
    old_cells = defaultdict(deque)
    for cell in old.cells:
        if cell.cell_type == "code":
            old_cells[cell.source].append(cell)
    changed = []
    count = 0
    for cell in new.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        matches = old_cells.get(cell.source)
        if not matches:
            changed.append(cell.source.splitlines()[0][:80] if cell.source else "")
            continue
        old_cell = matches.popleft()
        cell.outputs = old_cell.get("outputs", [])
        cell.execution_count = old_cell.get("execution_count")
    if changed:
        lines = "\n".join(f"    {first_line}" for first_line in changed)
        sys.exit(
            f"{path.name}: {len(changed)} code cells are new or changed. "
            f"Run the notebook instead. The first line of each:\n{lines}"
        )
    new.metadata = old.metadata  # the run adds the language_info of the kernel
    nbformat.write(new, path)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebooks", nargs="+", help="two-digit prefixes")
    parser.add_argument("--ref", default="HEAD", help="the commit of the old outputs")
    args = parser.parse_args()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_notebooks.py"), *args.notebooks],
        check=True,
    )
    for prefix in args.notebooks:
        for path in sorted(SOL.glob(f"{prefix}_*.ipynb")):
            count = copy_outputs(path, args.ref)
            print(f"kept the outputs of {count} code cells in {path.name}")


if __name__ == "__main__":
    main()
