"""Build the solution and exercise notebooks from the sources in src/.

Source format (src/NN_name.nb)
------------------------------
A file is a list of cells. A line that starts with ``%%`` starts a new cell:

    %% md          a markdown cell
    %% code        a code cell
    %% code gpu    a code cell that needs a GPU or Trainium (skipped on CPU)
    %% code linux  a code cell that needs Linux on CPU (Triton interpreter, NKI
                   simulator). Skipped on macOS. Runs in scripts/docker_test.sh.
    %% hint        a hint for the exercise cell before it (one hint per cell)

A markdown cell can show a figure with ``![alt](figures/NN/name.png)``. The
build embeds the PNG as a cell attachment. figures/fig_NN.py makes the PNGs.

The build puts PATH_CELL at the top of the first code cell. It adds the
repository root to sys.path, so ``import llmlab`` works without an install.

Inside a code cell, an exercise region looks like this:

    # >>> EXERCISE 3: short title
    # TODO: an instruction for the learner
    # ---
    the solution code
    # <<<

The solution notebook keeps the solution code and drops the TODO lines.
The exercise notebook keeps the TODO lines and replaces the solution code
with ``raise NotImplementedError(...)``. Both versions get one markdown cell
after the exercise cell, with the hints. The exercise version also gets a
"Show solution" dropdown with the full solution cell.

Usage:
    python scripts/build_notebooks.py            # build all
    python scripts/build_notebooks.py 00 02      # build some
"""

from __future__ import annotations

import ast
import base64
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
SRC, SOL, EXE = ROOT / "src", ROOT / "solutions", ROOT / "notebooks"

# The first code cell of each notebook. It makes `import llmlab` work without
# `pip install -e .`, from any kernel: Jupyter starts the kernel in the folder of
# the notebook (notebooks/ or solutions/), and llmlab/ is in the folder above it.
# PYTHONPATH carries the path to the processes that the notebooks start.
PATH_CELL = """\
# Make the llmlab package of this repository importable (no `pip install` needed).
import os
import sys
from pathlib import Path

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "llmlab").is_dir())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(REPO_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
)"""

GPU_BANNER = "# 🖥️ Needs GPU / Trainium — not tested on CPU\n"
LINUX_BANNER = "# 🐧 Needs Linux — on macOS, run scripts/docker_test.sh\n"
START = re.compile(r"^(\s*)# >>> EXERCISE ([^\s:]+):?\s*(.*)$")
SEP = re.compile(r"^\s*# ---\s*$")
END = re.compile(r"^\s*# <<<\s*$")


@dataclass
class Cell:
    kind: str  # md, code, hint
    tags: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip("\n")


def parse(path: Path) -> list[Cell]:
    cells: list[Cell] = []
    for line in path.read_text().splitlines():
        if line.startswith("%%"):
            kind, *tags = line[2:].split()
            if kind not in ("md", "code", "hint"):
                raise ValueError(f"{path.name}: unknown cell kind {kind!r}")
            cells.append(Cell(kind, tags))
        elif cells:
            cells[-1].lines.append(line)
        elif line.strip():
            raise ValueError(f"{path.name}: text before the first %% marker")
    return cells


def split_exercise(code: str) -> tuple[str, str, list[str]]:
    """Return (solution_code, exercise_code, exercise_ids)."""
    sol, exe, ids = [], [], []
    state = None  # None, "todo", "solution"
    indent = title = ex_id = ""
    for n, line in enumerate(code.splitlines(), 1):
        m = START.match(line)
        if m:
            if state is not None:
                raise ValueError(f"line {n}: nested exercise region")
            indent, ex_id, title = m.groups()
            ids.append(ex_id)
            state = "todo"
            continue
        if state == "todo" and SEP.match(line):
            state = "solution"
            continue
        if state is not None and END.match(line):
            if state == "todo":
                raise ValueError(f"line {n}: exercise {ex_id} has no '# ---' line")
            msg = f"Exercise {ex_id}" + (f": {title}" if title else "")
            exe.append(f"{indent}raise NotImplementedError({msg!r})")
            state = None
            continue
        if state == "todo":
            exe.append(line)
        elif state == "solution":
            sol.append(line)
        else:
            sol.append(line)
            exe.append(line)
    if state is not None:
        raise ValueError(f"exercise {ex_id} is not closed with '# <<<'")
    return "\n".join(sol), "\n".join(exe), ids


FIGURE = re.compile(r"!\[([^\]]*)\]\((figures/[^)\s]+\.png)\)")


def embed_figures(text: str, source_path: Path) -> tuple[str, dict]:
    """Replace each ![alt](figures/NN/name.png) with a cell attachment.

    The PNG files are made by figures/fig_NN.py. An attachment keeps the image
    inside the notebook, so the notebook shows it in each viewer, with no
    extra file and no code cell.
    """
    attachments = {}

    def to_attachment(match: re.Match) -> str:
        alt, relative = match.groups()
        image = ROOT / relative
        if not image.exists():
            raise FileNotFoundError(
                f"{source_path.name}: {relative} does not exist. "
                f"Run: python figures/fig_{source_path.stem[:2]}.py"
            )
        name = image.name
        attachments[name] = {"image/png": base64.b64encode(image.read_bytes()).decode()}
        return f"![{alt}](attachment:{name})"

    return FIGURE.sub(to_attachment, text), attachments


def hint_cell(hints: list[str], solution: str | None) -> str:
    parts = [
        f"<details><summary>💡 Hint {i}</summary>\n\n{h}\n\n</details>"
        for i, h in enumerate(hints, 1)
    ]
    if solution is not None:
        parts.append(
            "<details><summary>🔑 Show solution (try first!)</summary>\n\n"
            f"```python\n{solution}\n```\n\n</details>"
        )
    return "\n\n".join(parts)


def build(path: Path) -> None:
    cells = parse(path)
    sol_nb, exe_nb = nbformat.v4.new_notebook(), nbformat.v4.new_notebook()
    meta = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    sol_nb.metadata = dict(meta)
    exe_nb.metadata = dict(meta)

    first_code_cell = True
    i = 0
    while i < len(cells):
        c = cells[i]
        if c.kind == "hint":
            raise ValueError(
                f"{path.name}: a hint cell must follow a code cell with an exercise"
            )
        if c.kind == "md":
            source, attachments = embed_figures(c.text, path)
            for nb in (sol_nb, exe_nb):
                cell = nbformat.v4.new_markdown_cell(source)
                if attachments:
                    cell.attachments = attachments
                nb.cells.append(cell)
            i += 1
            continue

        sol_code, exe_code, ids = split_exercise(c.text)
        if first_code_cell:
            if c.tags or ids:
                raise ValueError(
                    f"{path.name}: the first code cell must be a plain setup cell"
                )
            sol_code = exe_code = PATH_CELL + "\n\n" + sol_code
            first_code_cell = False
        if "gpu" in c.tags:
            sol_code, exe_code = GPU_BANNER + sol_code, GPU_BANNER + exe_code
        elif "linux" in c.tags:
            sol_code, exe_code = LINUX_BANNER + sol_code, LINUX_BANNER + exe_code
        md = {"tags": list(c.tags)} if c.tags else {}
        if ids:
            md.setdefault("tags", []).append("exercise")
            ast.parse(exe_code)  # the stub version must still be valid Python
        ast.parse(sol_code) if "gpu" not in c.tags else None
        sol_nb.cells.append(nbformat.v4.new_code_cell(sol_code, metadata=dict(md)))
        exe_nb.cells.append(nbformat.v4.new_code_cell(exe_code, metadata=dict(md)))
        i += 1

        hints = []
        while i < len(cells) and cells[i].kind == "hint":
            hints.append(cells[i].text)
            i += 1
        if hints and not ids:
            raise ValueError(f"{path.name}: hints after a code cell with no exercise")
        if ids:
            if hints:
                sol_nb.cells.append(
                    nbformat.v4.new_markdown_cell(hint_cell(hints, None))
                )
            exe_nb.cells.append(
                nbformat.v4.new_markdown_cell(hint_cell(hints, sol_code))
            )

    # Stable cell ids, so that a rebuild does not change every cell in git.
    for nb in (sol_nb, exe_nb):
        for n, cell in enumerate(nb.cells):
            cell.id = f"{path.stem[:2]}-{n:03d}"
    SOL.mkdir(exist_ok=True)
    EXE.mkdir(exist_ok=True)
    name = path.stem + ".ipynb"
    nbformat.validate(sol_nb)
    nbformat.validate(exe_nb)
    nbformat.write(sol_nb, SOL / name)
    nbformat.write(exe_nb, EXE / name)
    n_ex = sum("exercise" in c.metadata.get("tags", []) for c in exe_nb.cells)
    print(f"built {name}: {len(exe_nb.cells)} cells, {n_ex} exercise cells")


def main(args: list[str]) -> None:
    sources = sorted(SRC.glob("*.nb"))
    if args:
        sources = [s for s in sources if any(s.name.startswith(a) for a in args)]
    if not sources:
        sys.exit("no sources matched")
    for s in sources:
        build(s)


if __name__ == "__main__":
    main(sys.argv[1:])
