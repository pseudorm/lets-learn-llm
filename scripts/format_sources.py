"""Format the code cells of the notebook sources in src/ with black.

The script changes only the code cells. It does not change the markdown cells
or the hint cells. The exercise markers (``# >>> EXERCISE``, ``# ---``,
``# <<<``) are comments, so black keeps them on their lines.

Black runs in Jupyter mode, so it accepts IPython lines such as ``!lm_eval ...``.

Usage:
    python scripts/format_sources.py            # format all sources
    python scripts/format_sources.py 01 23      # format some sources
    python scripts/format_sources.py --check    # do not write; exit 1 if a cell needs formatting
"""

from __future__ import annotations

import sys
from pathlib import Path

import black

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
MODE = black.Mode(is_ipynb=True)


def format_code(code: str, where: str) -> str:
    """Return the code formatted by black. Return it unchanged if black cannot parse it."""
    if not code.strip():
        return code
    try:
        return black.format_cell(code, fast=False, mode=MODE)
    except black.NothingChanged:
        return code
    except Exception as error:  # black raises several error types for bad syntax
        print(
            f"  {where}: black cannot format this cell ({type(error).__name__}: {error})"
        )
        return code


def format_source(path: Path) -> tuple[str, int]:
    """Return the formatted text of one source file and the number of changed cells."""
    output_lines: list[str] = []
    cell_header: str | None = None
    cell_lines: list[str] = []
    changed_cells = 0

    def flush() -> None:
        nonlocal changed_cells
        if cell_header is None:
            return
        output_lines.append(cell_header)
        kind = cell_header[2:].split()[0]
        if kind != "code":
            output_lines.extend(cell_lines)
            return
        original = "\n".join(cell_lines).strip("\n")
        formatted = format_code(original, f"{path.name}, cell at '{cell_header}'")
        if formatted != original:
            changed_cells += 1
        output_lines.extend(formatted.split("\n"))
        output_lines.append("")  # one blank line between cells

    for line in path.read_text().splitlines():
        if line.startswith("%%"):
            flush()
            cell_header, cell_lines = line, []
        else:
            cell_lines.append(line)
    flush()
    return "\n".join(output_lines).rstrip("\n") + "\n", changed_cells


def main(args: list[str]) -> None:
    check_only = "--check" in args
    names = [a for a in args if not a.startswith("--")]
    sources = sorted(SRC.glob("*.nb"))
    if names:
        sources = [s for s in sources if any(s.name.startswith(n) for n in names)]
    if not sources:
        sys.exit("no sources matched")

    files_to_change = 0
    for source in sources:
        new_text, changed_cells = format_source(source)
        if new_text == source.read_text():
            continue
        files_to_change += 1
        if check_only:
            print(f"would format {source.name}: {changed_cells} code cells")
        else:
            source.write_text(new_text)
            print(f"formatted {source.name}: {changed_cells} code cells")
    if check_only and files_to_change:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
