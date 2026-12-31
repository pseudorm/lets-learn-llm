"""Small drawing helpers for the explanatory figures of the notebooks.

The figures are static PNG files in figures/NN/. Each notebook has a script
figures/fig_NN.py that draws them. The build (scripts/build_notebooks.py)
embeds each PNG in its markdown cell, so the notebooks need no extra code.

The helpers draw what the notebooks talk about most: matrices as grids of
cells, with their shape, and the operations between them.

    fig, ax = canvas(10, 4)
    matrix(ax, (0, 0), 3, 4, label="Q", shape="(T, d_k)", color=QUERY)
    times(ax, (4.5, 1.5))
    ...
    save(fig, "06", "gqa_sharing")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent

# One color for each role. The same role has the same color in every figure.
QUERY = "#4C72B0"  # blue: queries
KEY = "#DD8452"  # orange: keys
VALUE = "#55A868"  # green: values
OUTPUT = "#8172B3"  # purple: outputs and results
WEIGHT = "#937860"  # brown: weight matrices
MASKED = "#D9D9D9"  # gray: blocked or unused entries
HIGHLIGHT = "#C44E52"  # red: the thing to look at
TEXT = "#222222"
HEAD_COLORS = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
]


def canvas(width: float, height: float):
    """A figure with one axis in data units: 1 unit is one cell of a matrix."""
    fig, ax = plt.subplots(figsize=(width * 0.55, height * 0.55), dpi=150)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def matrix(
    ax,
    xy,
    rows: int,
    cols: int,
    *,
    color=QUERY,
    label: str | None = None,
    shape: str | None = None,
    values=None,
    cell_colors=None,
    alpha: float = 0.85,
    fontsize: float = 9,
    label_side: str = "top",
):
    """Draw a rows x cols grid with its lower-left corner at xy.

    values: optional 2-D list of strings or numbers to write in the cells.
    cell_colors: optional 2-D list of colors (overrides color for each cell).
    Returns the box (x, y, width, height) for arrows.
    """
    x0, y0 = xy
    for r in range(rows):
        for c in range(cols):
            cell_color = cell_colors[r][c] if cell_colors is not None else color
            ax.add_patch(
                Rectangle(
                    (x0 + c, y0 + rows - 1 - r),
                    1,
                    1,
                    facecolor=cell_color,
                    edgecolor="white",
                    linewidth=1.2,
                    alpha=alpha,
                )
            )
            if values is not None:
                text = values[r][c]
                if isinstance(text, float):
                    text = f"{text:.2f}"
                ax.text(
                    x0 + c + 0.5,
                    y0 + rows - 1 - r + 0.5,
                    str(text),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color="white" if cell_color not in (MASKED, "white") else TEXT,
                )
    if label is not None:
        if label_side == "top":
            ax.text(
                x0 + cols / 2,
                y0 + rows + 0.35,
                label,
                ha="center",
                va="bottom",
                fontsize=11,
                color=TEXT,
                weight="bold",
            )
        else:
            ax.text(
                x0 - 0.3,
                y0 + rows / 2,
                label,
                ha="right",
                va="center",
                fontsize=11,
                color=TEXT,
                weight="bold",
            )
    if shape is not None:
        ax.text(
            x0 + cols / 2,
            y0 - 0.3,
            shape,
            ha="center",
            va="top",
            fontsize=8.5,
            color="#555555",
        )
    return (x0, y0, cols, rows)


def text(
    ax,
    xy,
    string: str,
    *,
    size: float = 10,
    color=TEXT,
    ha="center",
    va="center",
    weight="normal",
    **kwargs,
):
    ax.text(
        xy[0],
        xy[1],
        string,
        ha=ha,
        va=va,
        fontsize=size,
        color=color,
        weight=weight,
        **kwargs,
    )


def symbol(ax, xy, string: str, size: float = 16):
    """An operator between matrices: '@', '×', '+', '=', '⊙'."""
    ax.text(xy[0], xy[1], string, ha="center", va="center", fontsize=size, color=TEXT)


def arrow(
    ax,
    start,
    end,
    *,
    color=TEXT,
    style="-|>",
    width: float = 1.3,
    curve: float = 0.0,
    label: str | None = None,
    label_offset=(0, 0.25),
):
    """An arrow from start to end. curve bends it (0 is straight)."""
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=12,
        color=color,
        linewidth=width,
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(patch)
    if label is not None:
        mid = (
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
        )
        ax.text(
            mid[0], mid[1], label, ha="center", va="bottom", fontsize=8.5, color=color
        )


def box(
    ax,
    xy,
    width,
    height,
    label: str = "",
    *,
    color="#EEEEEE",
    edge="#888888",
    size: float = 10,
    weight="normal",
    text_color=TEXT,
):
    """A rounded box with a label, for blocks of a data flow."""
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=color,
            edgecolor=edge,
            linewidth=1.2,
        )
    )
    if label:
        ax.text(
            xy[0] + width / 2,
            xy[1] + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=size,
            color=text_color,
            weight=weight,
        )


def brace(
    ax, x0, x1, y, label: str, *, below: bool = True, color=TEXT, size: float = 9
):
    """A horizontal bracket from x0 to x1 at height y, with a label."""
    tick = -0.2 if below else 0.2
    ax.plot([x0, x0, x1, x1], [y, y + tick, y + tick, y], color=color, linewidth=1)
    ax.text(
        (x0 + x1) / 2,
        y + tick * 2.2,
        label,
        ha="center",
        va="top" if below else "bottom",
        fontsize=size,
        color=color,
    )


def title(ax, string: str, *, y=None, size: float = 12):
    ylim = ax.get_ylim()
    ax.text(
        sum(ax.get_xlim()) / 2,
        ylim[1] - 0.2 if y is None else y,
        string,
        ha="center",
        va="top",
        fontsize=size,
        weight="bold",
        color=TEXT,
    )


def save(fig, notebook: str, name: str) -> Path:
    """Save the figure as figures/<notebook>/<name>.png and close it."""
    out_dir = ROOT / notebook
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    return path
