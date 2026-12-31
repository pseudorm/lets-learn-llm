"""Figures of notebook 00 (the math primer). Run: .venv/bin/python figures/fig_00.py

Every number in a figure is computed here, or copied from the outputs of
solutions/00_math_primer.ipynb (a comment says so where that is the case).
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from draw import (
    HEAD_COLORS,
    HIGHLIGHT,
    KEY,
    MASKED,
    OUTPUT,
    QUERY,
    TEXT,
    VALUE,
    arrow,
    box,
    canvas,
    matrix,
    save,
    symbol,
    text,
)

NB = "00"
GRAY = "#555555"
GOOD = "#2E7D32"


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def fmt(v):
    """A short label for a cell: integers without a decimal point."""
    return f"{v:g}" if float(v).is_integer() else f"{v:.2f}"


def grid(values):
    return [[fmt(v) for v in row] for row in np.atleast_2d(values)]


# --------------------------------------------------------------------- 1. matmul
def matmul_rows_cols():
    """C = A @ B: entry (i, k) is row i of A times column k of B. Then the batched version."""
    A = np.array([[1, 2, 0], [0, 1, 3]])
    B = np.array([[1, 0], [2, 1], [0, 4]])
    C = A @ B
    assert C.tolist() == [[5, 2], [2, 13]]
    fig, ax = canvas(27, 8.4)
    text(
        ax,
        (13.5, 8.1),
        "A matrix product: entry (i, k) of C is row i of A times column k of B",
        size=11.5,
        weight="bold",
    )
    row_colors = [[MASKED] * 3, [QUERY] * 3]
    matrix(
        ax,
        (0.5, 3.0),
        2,
        3,
        values=grid(A),
        cell_colors=row_colors,
        label="A",
        shape="(n, k) = (2, 3)",
    )
    symbol(ax, (4.3, 4.0), "@")
    col_colors = [[MASKED, KEY] for _ in range(3)]
    matrix(
        ax,
        (5.2, 2.5),
        3,
        2,
        values=grid(B),
        cell_colors=col_colors,
        label="B",
        shape="(k, m) = (3, 2)",
    )
    symbol(ax, (8.0, 4.0), "=")
    out_colors = [[MASKED, MASKED], [MASKED, OUTPUT]]
    matrix(
        ax,
        (8.8, 3.0),
        2,
        2,
        values=grid(C),
        cell_colors=out_colors,
        label="C",
        shape="(n, m) = (2, 2)",
    )
    text(
        ax,
        (5.5, 1.0),
        "C[1, 1] = 0·0 + 1·1 + 3·4 = 13",
        size=10,
        color=OUTPUT,
        weight="bold",
    )
    text(
        ax,
        (5.5, 0.3),
        "the k = 3 pairs meet and are summed away: k must be equal in A and B",
        size=8.5,
        color=GRAY,
    )
    # batched version on the right
    ax.plot([12.6, 12.6], [0.2, 7.4], color="#CCCCCC", linewidth=1)
    text(
        ax,
        (19.8, 7.0),
        "with batch dimensions: (b, n, k) @ (b, k, m) → (b, n, m)",
        size=10,
    )
    for layer in range(3):
        dx, dy = layer * 0.45, layer * 0.45
        alpha = 0.35 + 0.25 * layer
        matrix(ax, (13.6 + dx, 2.6 + dy), 2, 3, color=QUERY, alpha=alpha)
        matrix(ax, (18.4 + dx, 2.1 + dy), 3, 2, color=KEY, alpha=alpha)
        matrix(ax, (22.9 + dx, 2.6 + dy), 2, 2, color=OUTPUT, alpha=alpha)
    symbol(ax, (17.6, 3.8), "@")
    symbol(ax, (22.1, 3.8), "=")
    text(ax, (15.6, 1.6), "(b, n, k)", size=8.5, color=GRAY)
    text(ax, (19.9, 1.6), "(b, k, m)", size=8.5, color=GRAY)
    text(ax, (24.4, 1.6), "(b, n, m)", size=8.5, color=GRAY)
    text(
        ax,
        (19.8, 0.6),
        "layer b of the result uses only layer b of each input;\n"
        "the batch dimensions are paired (and broadcast), never summed",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "matmul_rows_cols")


# --------------------------------------------------------------------- 2. linear layout
def linear_layout():
    """y = x W, and the same layer stored as nn.Linear.weight = Wᵀ."""
    x = np.array([[1, 2, 3]])
    W = np.array([[1, 0], [0, 1], [1, -1]])
    y = x @ W
    assert y.tolist() == [[4, -1]]
    fig, ax = canvas(25, 7.2)
    text(
        ax,
        (12.5, 6.95),
        "One linear layer, two ways to store it: each output is x · (one column of W)"
        " = x · (one row of weight)",
        size=10.5,
        weight="bold",
    )
    two = [HEAD_COLORS[0], HEAD_COLORS[3]]
    # math
    text(ax, (5.5, 5.8), "the math:  y = x W", size=10.5)
    matrix(ax, (0.3, 3.2), 1, 3, values=grid(x), color=TEXT, alpha=0.6)
    text(ax, (1.8, 2.75), "x (1, d_in)", size=8.5, color=GRAY)
    symbol(ax, (4.0, 3.7), "@")
    matrix(
        ax,
        (4.7, 2.2),
        3,
        2,
        values=grid(W),
        cell_colors=[two for _ in range(3)],
    )
    text(ax, (5.7, 1.75), "W (d_in, d_out)", size=8.5, color=GRAY)
    symbol(ax, (7.4, 3.7), "=")
    matrix(ax, (8.1, 3.2), 1, 2, values=grid(y), cell_colors=[two])
    text(ax, (9.1, 2.75), "y (1, d_out)", size=8.5, color=GRAY)
    text(ax, (5.5, 0.9), "column j of W holds the weights of output j", size=9)
    ax.plot([11.6, 11.6], [0.3, 6.2], color="#CCCCCC", linewidth=1)
    # pytorch
    text(ax, (18.3, 5.8), "PyTorch:  y = x @ weight.T", size=10.5)
    matrix(
        ax,
        (12.6, 3.2),
        2,
        3,
        values=grid(W.T),
        cell_colors=[[two[0]] * 3, [two[1]] * 3],
    )
    text(ax, (14.1, 2.75), "weight (d_out, d_in)", size=8.5, color=GRAY)
    text(ax, (16.0, 4.7), "row 0", size=8.5, color=two[0], ha="left")
    text(ax, (16.0, 3.7), "row 1", size=8.5, color=two[1], ha="left")
    text(
        ax,
        (17.3, 4.7),
        "y₀ = (1, 2, 3) · (1, 0, 1)   = 4",
        size=9.5,
        color=two[0],
        ha="left",
    )
    text(
        ax,
        (17.3, 3.7),
        "y₁ = (1, 2, 3) · (0, 1, −1) = −1",
        size=9.5,
        color=two[1],
        ha="left",
    )
    text(
        ax,
        (18.3, 0.9),
        "row j of weight holds the weights of output j: the same numbers, transposed",
        size=9,
    )
    save(fig, NB, "linear_layout")


# --------------------------------------------------------------------- 3. cosine example
def cosine_example():
    """Normalize each row, then one product gives every cosine."""
    A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    B = np.array([[2.0, 0.0], [0.0, 3.0]])
    eps = 1e-8
    A_unit = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), eps)
    B_unit = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), eps)
    S = A_unit @ B_unit.T
    fig = plt.figure(figsize=(13, 4.4), dpi=150)
    grid_spec = fig.add_gridspec(1, 2, width_ratios=[1, 1.9], wspace=0.05)
    ax = fig.add_subplot(grid_spec[0])
    ax.set_aspect("equal")
    circle = plt.Circle((0, 0), 1, fill=False, color="#BBBBBB", linestyle="--")
    ax.add_patch(circle)
    for vec, unit, name, color in [
        (B[0], B_unit[0], "B[0]", KEY),
        (B[1], B_unit[1], "B[1]", KEY),
        (A[0], A_unit[0], "A[0]", QUERY),
        (A[1], A_unit[1], "A[1]", QUERY),
    ]:
        ax.annotate(
            "",
            xy=vec,
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=color, alpha=0.3, lw=1.5),
        )
        ax.annotate(
            "", xy=unit, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=color)
        )
        offset = {"A[0]": (0.05, -0.28), "A[1]": (0.08, 0.05)}.get(name, (0.08, 0.05))
        ax.text(vec[0] + offset[0], vec[1] + offset[1], name, color=color, fontsize=9)
    ax.plot(0, 0, "o", color=HIGHLIGHT, markersize=5)
    ax.text(-0.15, -0.35, "A[2] = (0, 0)", color=HIGHLIGHT, fontsize=8.5, ha="right")
    ax.text(0.62, 0.22, "45°", fontsize=9, color=TEXT)
    ax.set_xlim(-1.4, 2.6)
    ax.set_ylim(-1.15, 3.3)
    ax.axhline(0, color="#DDDDDD", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#DDDDDD", linewidth=0.8, zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "pale: the rows; dark: the rows scaled to length 1\n(the dashed unit circle)",
        fontsize=9.5,
    )
    ax2 = fig.add_subplot(grid_spec[1])
    ax2.set_xlim(0, 17)
    ax2.set_ylim(0, 7)
    ax2.set_aspect("equal")
    ax2.axis("off")
    matrix(
        ax2,
        (0.3, 2.0),
        3,
        2,
        values=grid(A_unit),
        color=QUERY,
        label="A_unit",
        shape="(n, d) = (3, 2)",
    )
    symbol(ax2, (3.3, 3.5), "@")
    matrix(
        ax2,
        (4.2, 2.5),
        2,
        2,
        values=grid(B_unit.T),
        color=KEY,
        label="B_unitᵀ",
        shape="(d, m) = (2, 2)",
    )
    symbol(ax2, (7.2, 3.5), "=")
    cells = [[OUTPUT, OUTPUT], [OUTPUT, OUTPUT], [HIGHLIGHT, HIGHLIGHT]]
    matrix(
        ax2,
        (8.0, 2.0),
        3,
        2,
        values=grid(S),
        cell_colors=cells,
        label="S",
        shape="(n, m) = (3, 2)",
    )
    notes = [
        "same direction as B[0], 90° from B[1]",
        "45° from each: cos 45° = 0.707",
        "length 0: divided by eps, so 0 (not NaN)",
    ]
    for r, note in enumerate(notes):
        color = HIGHLIGHT if r == 2 else TEXT
        text(ax2, (10.4, 4.5 - r), note, size=8.5, ha="left", color=color)
    text(
        ax2,
        (8.5, 0.6),
        "B[0] = (2, 0) is twice as long as A[0] = (1, 0), but the cosine is still 1:"
        " length is gone",
        size=8.5,
        color=GRAY,
    )
    fig.suptitle(
        "Cosine similarity: scale each row to length 1, and then one product gives all"
        " n·m cosines",
        fontsize=11,
        weight="bold",
        y=1.06,
    )
    save(fig, NB, "cosine_example")


# --------------------------------------------------------------------- 4. concentration
def cosine_concentration():
    """Histograms of cos(x, y) for random x, y: the spread shrinks as 1/sqrt(d)."""
    rng = np.random.default_rng(0)
    dims = [4, 64, 4096]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.0), dpi=150, sharey=False)
    for ax, d in zip(axes, dims):
        x = rng.standard_normal((4000, d))
        y = rng.standard_normal((4000, d))
        cos = (x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)
        ax.hist(cos, bins=np.linspace(-1, 1, 81), color=QUERY, alpha=0.85)
        s = 1 / math.sqrt(d)
        ax.axvline(-s, color=HIGHLIGHT, linestyle="--", linewidth=1)
        ax.axvline(s, color=HIGHLIGHT, linestyle="--", linewidth=1)
        ax.set_title(
            f"d = {d}: std {cos.std():.3f}, 1/√d = {s:.3f}",
            fontsize=10,
        )
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_yticks([])
        ax.set_xlabel("cos(x, y)", fontsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "4000 pairs of random vectors in each panel: the red lines at ±1/√d hold the"
        " bulk, and in 4096-D almost every pair is near 90°",
        fontsize=10,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "cosine_concentration")


# --------------------------------------------------------------------- 5. broadcasting
def shape_row(ax, x_right, y, dims, color, label):
    """Draw a shape as boxes, right-aligned at x_right."""
    for i, dim in enumerate(reversed(dims)):
        x = x_right - (i + 1) * 1.3
        box(ax, (x, y), 1.1, 0.7, str(dim), color=color, edge="white", size=9.5)
    text(ax, (x_right - len(dims) * 1.3 - 0.3, y + 0.35), label, size=9, ha="right")


def broadcasting():
    fig, ax = canvas(27, 13.5)
    text(
        ax,
        (13.5, 13.2),
        "Broadcasting: line up the shapes from the right, then stretch every size-1"
        " dimension",
        size=11.5,
        weight="bold",
    )
    # top: worked example
    text(ax, (0.3, 11.9), "a (2, 1) + b (3,)", size=10.5, ha="left", weight="bold")
    matrix(ax, (0.6, 8.6), 2, 1, values=[["10"], ["20"]], color=QUERY, label="a")
    text(ax, (1.1, 8.1), "(2, 1)", size=8.5, color=GRAY)
    matrix(ax, (2.8, 9.1), 1, 3, values=[["1", "2", "3"]], color=KEY, label="b")
    text(ax, (4.3, 8.1), "(3,) → (1, 3)", size=8.5, color=GRAY)
    arrow(ax, (6.6, 9.6), (8.0, 9.6))
    # stretched a
    cells_a = [[QUERY, QUERY, QUERY], [QUERY, QUERY, QUERY]]
    matrix(ax, (8.4, 8.6), 2, 3, values=[["10"] * 3, ["20"] * 3], cell_colors=cells_a)
    for r in range(2):
        for c in (1, 2):
            ax.add_patch(
                plt.Rectangle(
                    (8.4 + c, 8.6 + r), 1, 1, facecolor="white", alpha=0.45, lw=0
                )
            )
    text(ax, (9.9, 8.1), "a stretched along dim 1", size=8.5, color=GRAY)
    symbol(ax, (12.0, 9.6), "+")
    matrix(
        ax,
        (12.7, 8.6),
        2,
        3,
        values=[["1", "2", "3"]] * 2,
        color=KEY,
    )
    ax.add_patch(plt.Rectangle((12.7, 8.6), 3, 1, facecolor="white", alpha=0.45, lw=0))
    text(ax, (14.2, 8.1), "b stretched along dim 0", size=8.5, color=GRAY)
    symbol(ax, (16.3, 9.6), "=")
    matrix(
        ax,
        (17.0, 8.6),
        2,
        3,
        values=[["11", "12", "13"], ["21", "22", "23"]],
        color=OUTPUT,
        label="a + b",
    )
    text(ax, (18.5, 8.1), "(2, 3)", size=8.5, color=GRAY)
    text(
        ax,
        (20.6, 10.0),
        "entry [t, s] = a[t, 0] + b[s]:\na table of all pairs",
        size=9,
        ha="left",
    )
    text(
        ax,
        (20.6, 8.9),
        "pale cells are not stored:\nPyTorch re-reads the same\nnumbers (stride 0)",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    ax.plot([0.3, 26.7], [7.2, 7.2], color="#DDDDDD", linewidth=1)
    # bottom: three alignments
    cases = [
        ((8, 1, 5), (3, 1), (8, 3, 5), "✓  1 stretches to 3, then 1 stretches to 5"),
        ((3, 4), (3,), None, "✗  from the right, 4 and 3 differ, and neither is 1"),
        ((5, 3), (3,), (5, 3), "✓  (3,) counts as (1, 3): a bias for each column"),
    ]
    for idx, (sa, sb, sr, note) in enumerate(cases):
        x_right = 6.5 + idx * 9.0
        y = 5.6
        shape_row(ax, x_right, y, sa, "#C9D6EA", "a")
        shape_row(ax, x_right, y - 1.0, sb, "#F3D3BF", "b")
        if sr is not None:
            shape_row(ax, x_right, y - 2.3, sr, "#D4CDE6", "=")
            color = GOOD
        else:
            ax.plot(
                [x_right - 1.3, x_right - 0.2],
                [y + 0.75, y + 0.75],
                color=HIGHLIGHT,
                linewidth=2,
            )
            text(ax, (x_right - 1.95, y - 1.95), "error", size=10, color=HIGHLIGHT)
            color = HIGHLIGHT
        text(ax, (x_right - 2.0, y - 3.3), note, size=8.5, color=color)
    ax.set_ylim(1.7, 13.5)
    save(fig, NB, "broadcasting")


# --------------------------------------------------------------------- 6. keepdim
def keepdim():
    """Dividing each row by its own norm needs (n, 1), not (n,)."""
    A = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    norms = np.linalg.norm(A, axis=1)
    fig, ax = canvas(26, 6.6)
    text(
        ax,
        (13, 6.35),
        "Why keepdim=True: one norm for each row must be a column (n, 1), not a vector"
        " (n,)",
        size=11,
        weight="bold",
    )
    matrix(ax, (0.4, 2.2), 2, 3, values=grid(A), color=QUERY, label="A")
    text(ax, (1.9, 1.7), "(n, d) = (2, 3)", size=8.5, color=GRAY)
    symbol(ax, (4.2, 3.2), "/")
    matrix(ax, (5.0, 2.2), 2, 1, values=grid(norms[:, None]), color=GOOD, label="norm")
    text(ax, (5.5, 1.7), "(2, 1)", size=8.5, color=GRAY)
    symbol(ax, (7.0, 3.2), "=")
    matrix(
        ax,
        (7.8, 2.2),
        2,
        3,
        values=grid(A / norms[:, None]),
        color=OUTPUT,
        label="rows of length 1",
    )
    text(ax, (9.3, 1.7), "(2, 3) ✓", size=8.5, color=GOOD)
    text(
        ax,
        (6.0, 0.7),
        "keepdim=True: the 1 stretches along d, so row i is divided by norm i",
        size=9,
        color=GOOD,
    )
    ax.plot([12.6, 12.6], [0.3, 5.6], color="#CCCCCC", linewidth=1)
    matrix(ax, (13.6, 2.2), 2, 3, values=grid(A), color=QUERY, label="A")
    text(ax, (15.1, 1.7), "(2, 3)", size=8.5, color=GRAY)
    symbol(ax, (17.4, 3.2), "/")
    matrix(
        ax, (18.2, 2.7), 1, 2, values=grid(norms[None]), color=HIGHLIGHT, label="norm"
    )
    text(ax, (19.2, 1.7), "(2,) → (1, 2)", size=8.5, color=GRAY)
    text(
        ax,
        (23.4, 3.2),
        "the last sizes are 3 and 2:\nan error. With n = d it is\nworse: no error, and each\n"
        "COLUMN j is divided by\nnorm j, silently wrong",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (19.2, 0.7),
        "without keepdim: (n,) lines up against d, the wrong dimension",
        size=9,
        color=HIGHLIGHT,
    )
    save(fig, NB, "keepdim")


# --------------------------------------------------------------------- 7. einsum small
def einsum_small():
    """The same two inputs give a scalar, a table, or a row sum: only the output letters differ."""
    fig, ax = canvas(28, 7.4)
    text(
        ax,
        (14, 7.15),
        "einsum: a letter missing after -> is summed; a letter kept after -> is an"
        " index of the result",
        size=11,
        weight="bold",
    )
    xv = [["1", "2"]]
    yv = [["3", "4"]]
    # dot
    text(ax, (3.0, 5.8), '"i,i->"   (dot product)', size=10, weight="bold")
    matrix(ax, (0.3, 3.6), 1, 2, values=xv, color=QUERY)
    text(ax, (1.3, 3.1), "x  (i)", size=8.5, color=GRAY)
    symbol(ax, (2.9, 4.1), "·", 18)
    matrix(ax, (3.5, 3.6), 1, 2, values=yv, color=KEY)
    text(ax, (4.5, 3.1), "y  (i)", size=8.5, color=GRAY)
    symbol(ax, (6.0, 4.1), "=")
    matrix(ax, (6.5, 3.6), 1, 1, values=[["11"]], color=OUTPUT)
    text(
        ax,
        (3.5, 2.0),
        "i is in both inputs and not in the\noutput: multiply and sum",
        size=8.5,
    )
    text(ax, (3.5, 1.0), "1·3 + 2·4 = 11, shape ()", size=9, color=OUTPUT)
    ax.plot([8.6, 8.6], [0.5, 6.3], color="#DDDDDD", linewidth=1)
    # outer
    text(ax, (13.6, 5.8), '"i,j->ij"   (outer product)', size=10, weight="bold")
    matrix(ax, (9.3, 1.9), 2, 1, values=[["1"], ["2"]], color=QUERY)
    text(ax, (9.8, 1.4), "x (i)", size=8.5, color=GRAY)
    matrix(ax, (11.0, 4.0), 1, 2, values=yv, color=KEY)
    text(ax, (13.2, 4.5), "y (j)", size=8.5, color=GRAY, ha="left")
    matrix(ax, (11.0, 1.9), 2, 2, values=[["3", "4"], ["6", "8"]], color=OUTPUT)
    text(ax, (12.0, 1.4), "(i, j) = (2, 2)", size=8.5, color=GRAY)
    text(
        ax,
        (16.2, 3.9),
        "i and j are each in one\ninput, and both are kept:\nevery pair gets its\nown entry, "
        "x[i]·y[j]",
        size=8.5,
        ha="left",
    )
    ax.plot([19.6, 19.6], [0.5, 6.3], color="#DDDDDD", linewidth=1)
    # row sum
    text(ax, (23.8, 5.8), '"ij->j"   (sum of the rows)', size=10, weight="bold")
    matrix(ax, (20.4, 2.9), 2, 2, values=[["1", "2"], ["3", "4"]], color=QUERY)
    text(ax, (21.4, 2.4), "A (i, j)", size=8.5, color=GRAY)
    arrow(ax, (22.7, 3.9), (24.0, 3.9))
    matrix(ax, (24.3, 3.4), 1, 2, values=[["4", "6"]], color=OUTPUT)
    text(ax, (25.3, 2.9), "(j,)", size=8.5, color=GRAY)
    text(
        ax,
        (23.8, 1.5),
        "i is in one input and not kept:\nsum along i (down each column)",
        size=8.5,
    )
    save(fig, NB, "einsum_small")


# --------------------------------------------------------------------- 8. attention scores
def attention_scores_einsum():
    """bhtd,bhsd->bhts for one (b, h): q rows meet k rows, matched by the letter d."""
    fig, ax = canvas(26, 11.0)
    text(
        ax,
        (13, 10.75),
        "Exercise 2b for one (b, h): every query row meets every key row, and d is"
        " summed away",
        size=11,
        weight="bold",
    )
    # the string with colored letters, one token per slot
    tokens = [
        ("b", GRAY),
        ("h", GRAY),
        ("t", QUERY),
        ("d", HIGHLIGHT),
        (",", TEXT),
        ("b", GRAY),
        ("h", GRAY),
        ("s", KEY),
        ("d", HIGHLIGHT),
        ("->", TEXT),
        ("b", GRAY),
        ("h", GRAY),
        ("t", QUERY),
        ("s", KEY),
    ]
    for i, (string, color) in enumerate(tokens):
        ax.text(
            7.0 + i * 0.85,
            9.3,
            string,
            fontsize=15,
            family="monospace",
            color=color,
            ha="center",
            va="center",
            weight="bold",
        )
    legend = [
        ("b, h: in both inputs and kept → batch: paired, not summed", GRAY),
        ("t: only in q, kept → one row of scores per query", QUERY),
        ("s: only in k, kept → one column per key", KEY),
        ("d: in both inputs, NOT kept → multiply and sum (the dot product)", HIGHLIGHT),
    ]
    for i, (string, color) in enumerate(legend):
        text(ax, (0.4, 8.0 - i * 0.6), string, size=9, color=color, ha="left")
    # grids
    matrix(
        ax,
        (0.5, 0.9),
        3,
        4,
        values=[[f"q{t}" for _ in range(4)] for t in range(3)],
        color=QUERY,
        fontsize=7.5,
    )
    text(ax, (2.5, 0.45), "q[b, h]: (T, d) = (3, 4)", size=8.5, color=GRAY)
    text(ax, (0.2, 2.4), "t", size=10, color=QUERY, ha="right")
    text(ax, (2.5, 4.25), "d", size=10, color=HIGHLIGHT)
    matrix(
        ax,
        (6.0, 0.4),
        4,
        4,
        values=[[f"k{s}" for _ in range(4)] for s in range(4)],
        color=KEY,
        fontsize=7.5,
    )
    text(
        ax,
        (8.0, -0.05),
        "k[b, h]: (S, d) = (4, 4), stored as rows",
        size=8.5,
        color=GRAY,
    )
    text(ax, (5.7, 2.4), "s", size=10, color=KEY, ha="right")
    text(ax, (8.0, 4.75), "d", size=10, color=HIGHLIGHT)
    symbol(ax, (11.4, 2.4), "→")
    cells = [[OUTPUT] * 4 for _ in range(3)]
    cells[1][2] = HIGHLIGHT
    matrix(
        ax,
        (12.4, 0.9),
        3,
        4,
        values=[[f"q{t}·k{s}" for s in range(4)] for t in range(3)],
        cell_colors=cells,
        fontsize=7,
    )
    text(ax, (14.4, 0.45), "scores[b, h]: (T, S) = (3, 4)", size=8.5, color=GRAY)
    text(
        ax,
        (17.2, 3.0),
        "scores[b, h, 1, 2] = Σ_d q[b, h, 1, d] · k[b, h, 2, d]",
        size=9,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (17.2, 1.9),
        "einsum matches dimensions by LETTER,\nnot by position, so k needs no\n"
        "transpose: with @ you would write\nq @ k.transpose(-2, -1)",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "attention_scores_einsum")


# --------------------------------------------------------------------- 9. softmax steps
def bar_panel(ax, values, labels, color, title_string, ylim=None, fmt_string="{:.3f}"):
    bars = ax.bar(range(len(values)), values, color=color, alpha=0.85)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + (ylim[1] if ylim else max(values)) * 0.02,
            fmt_string.format(v),
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_xticks(range(len(values)), labels, fontsize=8.5)
    ax.set_title(title_string, fontsize=9.5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.spines[["top", "right"]].set_visible(False)


def softmax_steps():
    z = np.array([2.0, 1.0, 0.0])
    e = np.exp(z)
    p = e / e.sum()
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), dpi=150)
    labels = ["token 0", "token 1", "token 2"]
    bar_panel(
        axes[0],
        z,
        labels,
        TEXT,
        "logits z = (2, 1, 0)\nany real numbers",
        (0, 2.6),
        "{:g}",
    )
    bar_panel(
        axes[1], e, labels, KEY, f"exp(z): all positive\nsum = {e.sum():.3f}", (0, 8.8)
    )
    bar_panel(
        axes[2],
        p,
        labels,
        OUTPUT,
        "divide by the sum\nsum = 1: a distribution",
        (0, 0.8),
    )
    for left, right in [(0, 1), (1, 2)]:
        fig.text(
            0.345 + 0.325 * left,
            0.45,
            "→",
            fontsize=20,
            ha="center",
            va="center",
            color=TEXT,
        )
        del right
    fig.suptitle(
        f"Softmax in two steps. A gap of 1 in the logits is a factor of e in the"
        f" probabilities: {p[0]:.3f} / {p[1]:.3f} = {p[0] / p[1]:.3f}",
        fontsize=10,
        y=1.05,
    )
    fig.tight_layout(w_pad=3)
    save(fig, NB, "softmax_steps")


# --------------------------------------------------------------------- 10. stable softmax
def stable_softmax():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), dpi=150)
    ax = axes[0]
    xs = np.linspace(0, 100, 400)
    float32_max = float(np.finfo(np.float32).max)
    limit = math.log(float32_max)
    finite = xs <= limit
    ax.semilogy(xs[finite], np.exp(xs[finite]), color=KEY)  # beyond the limit: inf
    ax.axhline(float32_max, color=HIGHLIGHT, linestyle="--", linewidth=1)
    ax.axvline(limit, color=HIGHLIGHT, linestyle=":", linewidth=1)
    ax.fill_betweenx([1, 1e45], limit, 100, color=HIGHLIGHT, alpha=0.08)
    ax.text(2, float32_max * 6, "largest float32 ≈ 3.4e38", fontsize=8, color=HIGHLIGHT)
    ax.text(
        limit + 1, 1e3, f"x > {limit:.1f}:\nexp(x) = inf", fontsize=8.5, color=HIGHLIGHT
    )
    ax.set_ylim(1, 1e45)
    ax.set_xlabel("x")
    ax.set_title("exp(x) in float32 overflows early", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    # shifted
    z = np.array([1000.0, 1001.0, 1002.0])
    shifted = z - z.max()
    e = np.exp(shifted)
    p = e / e.sum()
    labels = ["1000", "1001", "1002"]
    x = np.arange(3)
    axes[1].bar(x - 0.2, e, width=0.4, color=KEY, alpha=0.85, label="exp(z − c)")
    axes[1].bar(x + 0.2, p, width=0.4, color=OUTPUT, alpha=0.85, label="softmax")
    for i in range(3):
        axes[1].text(x[i] - 0.2, e[i] + 0.02, f"{e[i]:.3f}", ha="center", fontsize=7.5)
        axes[1].text(x[i] + 0.2, p[i] + 0.02, f"{p[i]:.3f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(
        x, [f"{lab}\nz − c = {s:g}" for lab, s in zip(labels, shifted)], fontsize=8
    )
    axes[1].set_ylim(0, 1.2)
    axes[1].legend(fontsize=8, frameon=False, loc="upper left")
    axes[1].set_title(
        f"z = (1000, 1001, 1002): subtract c = 1002\nsum = {e.sum():.3f},"
        f" LSE = 1002 + log {e.sum():.3f} = {1002 + math.log(e.sum()):.3f}",
        fontsize=9.5,
    )
    axes[1].spines[["top", "right"]].set_visible(False)
    # masked
    zm = np.array([3.0, -np.inf, 1.0])
    pm = softmax(zm)
    bars = axes[2].bar(range(3), pm, color=[OUTPUT, MASKED, OUTPUT], alpha=0.9)
    for bar, v in zip(bars, pm):
        axes[2].text(bar.get_x() + 0.4, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)
    axes[2].set_xticks(range(3), ["3", "−inf\n(masked)", "1"], fontsize=8.5)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title(
        "z = (3, −inf, 1): c = 3, and e^(−inf) = 0,\nso the masked entry gets exactly 0",
        fontsize=9.5,
    )
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "The fix: subtract the largest logit c first. Every exponent is then ≤ 0, so"
        " every exp is in [0, 1]",
        fontsize=10.5,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "stable_softmax")


# --------------------------------------------------------------------- 11. LSE as smooth max
def lse_smooth_max():
    x = np.linspace(-6, 6, 400)
    lse = np.logaddexp(x, 0.0)
    hard = np.maximum(x, 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), dpi=150)
    ax = axes[0]
    ax.fill_between(x, hard, hard + math.log(2), color=OUTPUT, alpha=0.12)
    ax.plot(x, hard, color=TEXT, linewidth=1.2, label="max(x, 0)")
    ax.plot(x, lse, color=OUTPUT, linewidth=2, label="LSE(x, 0) = log(eˣ + e⁰)")
    ax.plot(
        x,
        hard + math.log(2),
        color=TEXT,
        linestyle="--",
        linewidth=0.8,
        label="max + log 2",
    )
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("x  (the other logit is 0, so V = 2)")
    ax.set_title("LSE is a smooth max: m ≤ LSE ≤ m + log V", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    ax.plot(
        x,
        (x > 0).astype(float),
        color=TEXT,
        linewidth=1.2,
        label="slope of max: 0 or 1",
    )
    ax.plot(
        x,
        1 / (1 + np.exp(-x)),
        color=OUTPUT,
        linewidth=2,
        label="slope of LSE = softmax(x, 0)₀",
    )
    ax.set_ylim(-0.08, 1.15)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_xlabel("x")
    ax.set_title(
        "its slope is softmax: never flat, so a gradient always flows", fontsize=9.5
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "lse_smooth_max")


# --------------------------------------------------------------------- 12. temperature
def temperature_curves():
    z = np.array([2.0, 1.0, 0.0])
    taus = np.logspace(-1.3, 2, 300)
    probs = np.array([softmax(z / tau) for tau in taus])
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    colors = [QUERY, KEY, VALUE]
    for i in range(3):
        ax.semilogx(
            taus,
            probs[:, i],
            color=colors[i],
            linewidth=2,
            label=f"token {i} (z = {z[i]:g})",
        )
    ax.axhline(1 / 3, color=GRAY, linestyle=":", linewidth=1)
    ax.text(70, 0.36, "1/3", fontsize=8.5, color=GRAY)
    for tau in [0.5, 1, 2, 10]:
        p = softmax(z / tau)
        ax.axvline(tau, color="#DDDDDD", linewidth=0.8, zorder=0)
        ax.text(tau, 1.04, f"τ = {tau:g}\n{p[0]:.3f}", ha="center", fontsize=7.5)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("temperature τ (log scale)")
    ax.set_ylabel("softmax(z / τ)")
    ax.legend(fontsize=8, frameon=False, loc="center right")
    ax.set_title(
        "z = (2, 1, 0): small τ → one-hot on the argmax, large τ → uniform; the order"
        " never changes",
        fontsize=9.5,
        pad=26,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "temperature_curves")


# --------------------------------------------------------------------- 13. surprise and KL
def surprise_kl():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4), dpi=150, width_ratios=[1.1, 1])
    ax = axes[0]
    q = np.linspace(0.005, 1, 400)
    ax.plot(q, -np.log(q), color=HIGHLIGHT, linewidth=2)
    for qi in [1.0, 0.5, 0.25, 0.1]:
        ax.plot(qi, -math.log(qi), "o", color=HIGHLIGHT)
        surprise = abs(-math.log(qi))  # abs: print 0.000, not -0.000
        ha = "right" if qi == 1.0 else "left"
        dx = -0.02 if qi == 1.0 else 0.02
        ax.text(
            qi + dx,
            surprise + (0.45 if qi == 1.0 else 0.15),
            f"q = {qi:g}: {surprise:.3f}",
            fontsize=8,
            ha=ha,
        )
    ax.set_xlabel("probability q of the outcome that happened")
    ax.set_ylabel("surprise −log q (nats)")
    ax.set_ylim(0, 5.5)
    ax.set_title("sure → 0; each halving of q adds log 2 = 0.693", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    p = np.array([0.5, 0.5, 0.0])
    qv = np.array([0.4, 0.4, 0.2])
    H = -sum(pi * math.log(pi) for pi in p if pi > 0)
    CE = -sum(pi * math.log(qi) for pi, qi in zip(p, qv) if pi > 0)
    KL = CE - H
    ax.bar([0], [H], color=QUERY, alpha=0.85, width=0.55)
    ax.bar([1], [H], color=QUERY, alpha=0.85, width=0.55)
    ax.bar([1], [KL], bottom=[H], color=HIGHLIGHT, alpha=0.85, width=0.55)
    ax.text(
        0, H / 2, f"H(p)\n{H:.3f}", ha="center", va="center", color="white", fontsize=9
    )
    ax.text(
        1, H / 2, f"H(p)\n{H:.3f}", ha="center", va="center", color="white", fontsize=9
    )
    ax.text(
        1,
        H + KL / 2,
        f"KL = {KL:.3f}",
        ha="center",
        va="center",
        color="white",
        fontsize=9,
    )
    ax.text(1, CE + 0.03, f"H(p, q) = {CE:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(
        [0, 1], ["a model equal to p\n(the best possible)", "the model q"], fontsize=8.5
    )
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("average surprise (nats)")
    ax.set_title(
        "p = (0.5, 0.5, 0), q = (0.4, 0.4, 0.2):\nq wastes 0.2 on an outcome that never happens",
        fontsize=9.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=3)
    save(fig, NB, "surprise_kl")
    return H, CE, KL


# --------------------------------------------------------------------- 14. cross-entropy gather
def cross_entropy_gather():
    logits = np.array([[1.0, 2.0, 0.5], [0.0, 0.0, 3.0], [2.0, -1.0, 0.0]])
    targets = [1, 2, 0]
    lse = np.log(np.exp(logits).sum(1))
    picked = logits[np.arange(3), targets]
    losses = lse - picked
    fig, ax = canvas(25, 8.4)
    text(
        ax,
        (12.5, 8.15),
        "Cross-entropy from logits: per row, LSE of the row minus the logit of the true"
        " token; then the mean",
        size=10.5,
        weight="bold",
    )
    cells = [[MASKED] * 3 for _ in range(3)]
    for r, t in enumerate(targets):
        cells[r][t] = HIGHLIGHT
    matrix(ax, (1.5, 2.6), 3, 3, values=grid(logits), cell_colors=cells, label="logits")
    text(ax, (3.0, 2.1), "(N, V) = (3, 3)", size=8.5, color=GRAY)
    for r, t in enumerate(targets):
        text(ax, (1.1, 5.1 - r), f"y = {t}", size=8.5, color=HIGHLIGHT, ha="right")
    text(ax, (0.2, 6.3), "targets", size=8.5, color=HIGHLIGHT, ha="left")
    columns = [
        (6.2, "LSE of row", lse, OUTPUT),
        (9.4, "z_y (gather)", picked, HIGHLIGHT),
        (12.6, "loss = LSE − z_y", losses, QUERY),
    ]
    for x, name, values, color in columns:
        matrix(
            ax,
            (x, 2.6),
            3,
            1,
            values=[[f"{v:.3f}"] for v in values],
            color=color,
            fontsize=8,
        )
        text(ax, (x + 0.5, 6.1), name, size=8.5)
        text(ax, (x + 0.5, 2.1), "(N,)", size=8.5, color=GRAY)
    symbol(ax, (8.3, 4.1), "−")
    symbol(ax, (11.5, 4.1), "=")
    arrow(ax, (13.9, 4.1), (15.6, 4.1))
    box(ax, (15.8, 3.5), 2.8, 1.2, f"mean\n{losses.mean():.3f}", color="#D4CDE6")
    text(
        ax,
        (20.2, 5.4),
        "row 0 is the check-cell example:\n" "softmax(z)₁ = 0.629, −log 0.629 = 0.464",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (20.2, 3.6),
        "row 1 is confident and right:\nsmall loss",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (12.5, 0.9),
        "No full softmax: each row needs only one LSE and one gathered logit. The other"
        " V − 1 probabilities are never formed.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "cross_entropy_gather")
    return lse, losses


# --------------------------------------------------------------------- 15. MLE
def mle_frequencies():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.4), dpi=150)
    ax = axes[0]
    q0 = np.linspace(0.05, 0.98, 300)
    loss = -(3 * np.log(q0) + np.log(1 - q0)) / 4
    ax.plot(q0, loss, color=QUERY, linewidth=2)
    for value in [0.5, 0.75, 0.9]:
        loss_value = -(3 * math.log(value) + math.log(1 - value)) / 4
        ax.plot(value, loss_value, "o", color=HIGHLIGHT if value == 0.75 else QUERY)
        ax.text(
            value, loss_value + 0.08, f"{loss_value:.3f}", ha="center", fontsize=8.5
        )
    entropy = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    ax.axhline(entropy, color=HIGHLIGHT, linestyle=":", linewidth=1)
    ax.text(
        0.08,
        entropy - 0.12,
        f"entropy of (0.75, 0.25) = {entropy:.3f}",
        fontsize=8,
        color=HIGHLIGHT,
    )
    ax.set_ylim(0.3, 1.6)
    ax.set_xlabel("q₀, the model's probability of heads")
    ax.set_ylabel("mean loss (nats)")
    ax.set_title("4 flips (H, H, H, T): the loss is lowest at q₀ = 3/4", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    # From the output of the 🔬 cell "gradient descent on the cross-entropy finds the
    # frequencies" in solutions/00_math_primer.ipynb.
    p_true = [0.5, 0.25, 0.15, 0.07, 0.03]
    frequencies = [0.5, 0.267, 0.1285, 0.0675, 0.037]
    learned = [0.5, 0.267, 0.1285, 0.0675, 0.037]
    x = np.arange(5)
    ax.bar(x - 0.27, p_true, width=0.27, color=MASKED, label="hidden p_true")
    ax.bar(x, frequencies, width=0.27, color=KEY, label="sample frequencies (2000)")
    ax.bar(x + 0.27, learned, width=0.27, color=OUTPUT, label="learned softmax")
    ax.annotate(
        "0.25 vs 0.267",
        xy=(1.0, 0.27),
        xytext=(2.0, 0.33),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=TEXT),
    )
    ax.set_xticks(x, [f"outcome {i}" for i in range(5)], fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(
        "the learned model copies the samples, not p_true\n(numbers from the test cell below)",
        fontsize=9.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=3)
    save(fig, NB, "mle_frequencies")


# --------------------------------------------------------------------- 16. simple autograd graph
def node(ax, xy, name, data, grad=None, color="#EEEEEE", width=2.4):
    box(ax, (xy[0] - width / 2, xy[1] - 0.55), width, 1.1, "", color=color)
    text(ax, (xy[0], xy[1] + 0.2), name, size=9.5, weight="bold")
    text(ax, (xy[0], xy[1] - 0.22), f"data {data}", size=8)
    if grad is not None:
        text(
            ax,
            (xy[0], xy[1] - 0.82),
            f"grad {grad}",
            size=8.5,
            color=HIGHLIGHT,
            weight="bold",
        )


def autograd_simple():
    fig, ax = canvas(22, 9.0)
    text(
        ax,
        (11, 8.75),
        "L = a·b + a with a = 2, b = 3: values flow right (black), gradients flow back"
        " left (red)",
        size=11,
        weight="bold",
    )
    a, b, c, L = (2.0, 6.0), (2.0, 2.6), (10.0, 4.3), (17.5, 5.6)
    node(ax, a, "a", 2, 4, color="#C9D6EA")
    node(ax, b, "b", 3, 2, color="#C9D6EA")
    node(ax, c, "c = a * b", 6, 1)
    node(ax, L, "L = c + a", 8, 1, color="#D4CDE6")
    arrow(ax, (3.3, 5.9), (8.7, 4.5))
    arrow(ax, (3.3, 2.8), (8.7, 4.1))
    arrow(ax, (11.3, 4.5), (16.2, 5.5))
    arrow(ax, (3.3, 6.3), (16.2, 5.9), curve=-0.15)
    # backward labels
    text(
        ax,
        (9.5, 7.6),
        "+ sends 1 · L.grad = 1 to a",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(ax, (14.0, 4.2), "+ sends 1 · L.grad = 1 to c", size=8.5, color=HIGHLIGHT)
    text(ax, (5.9, 5.7), "* sends b · c.grad = 3", size=8.5, color=HIGHLIGHT)
    text(ax, (5.9, 2.85), "* sends a · c.grad = 2", size=8.5, color=HIGHLIGHT)
    text(
        ax,
        (11, 1.2),
        "a is used twice, so a.grad = 1 (via +) + 3 (via *) = 4 = b + 1.   "
        "With = instead of +=, the second write erases the first.",
        size=9,
    )
    text(
        ax,
        (11, 0.4),
        "Order: L first, then c (only after c.grad is complete), then the leaves a and b.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "autograd_simple")


# --------------------------------------------------------------------- 17. check-cell graph
def check_cell_values():
    """Values and gradients of each node of the graph in the check cell of Exercise 5."""
    import torch

    a = torch.tensor(-2.0, requires_grad=True)
    b = torch.tensor(3.0, requires_grad=True)
    nodes = {}

    def keep(name, tensor):
        tensor.retain_grad()
        nodes[name] = tensor
        return tensor

    ab = keep("a*b", a * b)
    a2 = keep("a**2", a**2)
    c = keep("c", ab + a2)
    cb = keep("c/b", c / b)
    th = keep("tanh", cb.tanh())
    aa = keep("a*a", a * a)
    ex = keep("exp", aa.exp())
    lg = keep("log", ex.log())
    rl = keep("relu", b.relu())
    half = keep("relu/2", rl / 2)
    d = keep("d", th + lg - half)
    d.backward()
    out = {k: (v.item(), v.grad.item()) for k, v in nodes.items()}
    out["a"] = (a.item(), a.grad.item())
    out["b"] = (b.item(), b.grad.item())
    return out


def autograd_check_graph():
    vals = check_cell_values()
    assert abs(vals["a"][1] - (-4.2201)) < 1e-3 and abs(vals["b"][1] - (-0.7935)) < 1e-3
    fig, ax = canvas(30, 13.0)
    text(
        ax,
        (15, 12.75),
        "The graph of the check cell, d = tanh(c/b) + log(exp(a·a)) − relu(b)/2"
        " with c = a·b + a²   (a = −2, b = 3)",
        size=11,
        weight="bold",
    )

    def show(xy, name, key, color="#EEEEEE", width=2.6):
        data, grad = vals[key]
        node(
            ax,
            xy,
            name,
            f"{data:.3f}".rstrip("0").rstrip("."),
            f"{grad:.4f}",
            color,
            width,
        )

    pos = {
        "b": (2.0, 11.0),
        "a": (2.0, 5.6),
        "a*b": (7.5, 9.4),
        "c": (13.0, 9.4),
        "c/b": (18.5, 9.4),
        "tanh": (23.5, 9.4),
        "a**2": (7.5, 7.2),
        "relu": (7.5, 5.0),
        "relu/2": (13.0, 5.0),
        "a*a": (7.5, 2.8),
        "exp": (13.0, 2.8),
        "log": (18.5, 2.8),
        "d": (28.0, 5.6),
    }
    show(pos["a"], "a", "a", "#C9D6EA")
    show(pos["b"], "b", "b", "#C9D6EA")
    show(pos["a*b"], "a * b", "a*b")
    show(pos["a**2"], "a ** 2", "a**2")
    show(pos["a*a"], "a * a", "a*a")
    show(pos["relu"], "b.relu()", "relu")
    show(pos["c"], "c = +", "c")
    show(pos["exp"], ".exp()", "exp")
    show(pos["relu/2"], "/ 2", "relu/2")
    show(pos["c/b"], "c / b", "c/b")
    show(pos["log"], ".log()", "log")
    show(pos["tanh"], ".tanh()", "tanh")
    show(pos["d"], "d", "d", "#D4CDE6")
    half_width = 1.3
    edges = [
        ("a", "a*b", HIGHLIGHT, None, None),
        ("a", "a**2", HIGHLIGHT, None, None),
        ("a", "a*a", HIGHLIGHT, None, None),
        ("b", "a*b", QUERY, None, None),
        ("b", "relu", QUERY, None, None),
        # over the top of row 1, into the top of c / b
        ("b", "c/b", QUERY, (3.3, 11.2), (18.5, 9.95)),
        ("a*b", "c", TEXT, None, None),
        ("a**2", "c", TEXT, None, None),
        ("a*a", "exp", TEXT, None, None),
        ("relu", "relu/2", TEXT, None, None),
        ("c", "c/b", TEXT, None, None),
        ("exp", "log", TEXT, None, None),
        ("c/b", "tanh", TEXT, None, None),
        ("tanh", "d", TEXT, None, None),
        ("log", "d", TEXT, None, None),
        ("relu/2", "d", TEXT, None, None),
    ]
    for start, end, color, start_xy, end_xy in edges:
        (x0, y0), (x1, y1) = pos[start], pos[end]
        ax.add_patch(
            plt.matplotlib.patches.FancyArrowPatch(
                start_xy or (x0 + half_width, y0),
                end_xy or (x1 - half_width, y1),
                arrowstyle="-|>",
                mutation_scale=10,
                color=color,
                linewidth=1.1,
                alpha=0.8,
                connectionstyle="arc3,rad=-0.08" if start_xy else "arc3,rad=0.0",
            )
        )
    text(
        ax,
        (15, 0.55),
        "Each red number is ∂d/∂(node). a has 4 uses (a·b, a², and a·a counts a twice), so"
        " a.grad = 0.6604 − 0.8805 − 4 = −4.2201.\nb has 3 uses: −0.4403 + 0.1468 − 0.5"
        " = −0.7935. Both match torch.autograd. (In Value, / and − are built from *, **,"
        " and +, so they add a few more nodes.)",
        size=8.5,
        color=TEXT,
    )
    save(fig, NB, "autograd_check_graph")
    return vals


# --------------------------------------------------------------------- 18. CE gradient
def ce_gradient():
    z = np.array([1.0, 2.0, 0.5])
    p = softmax(z)
    onehot = np.array([0.0, 1.0, 0.0])
    g = p - onehot
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), dpi=150, sharey=True)
    labels = ["token 0", "token 1 (true)", "token 2"]
    for ax, values, name, color in [
        (axes[0], p, "softmax(z), z = (1, 2, 0.5)", OUTPUT),
        (axes[1], onehot, "onehot(y), y = 1", HIGHLIGHT),
        (axes[2], g, "gradient = softmax − onehot", QUERY),
    ]:
        bars = ax.bar(range(3), values, color=color, alpha=0.85)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + 0.4,
                v + 0.03 if v >= 0 else v - 0.03,
                f"{v:+.4f}" if ax is axes[2] else f"{v:.4f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8.5,
            )
        ax.axhline(0, color="#888", linewidth=0.8)
        ax.set_xticks(range(3), labels, fontsize=8)
        ax.set_title(name, fontsize=9.5)
        ax.set_ylim(-0.55, 1.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].text(
        1,
        0.75,
        "a descent step moves the logits\nagainst this: the true token up by\n"
        "1 − q_y, the others down by q_i",
        ha="center",
        fontsize=8,
    )
    fig.suptitle(
        "The gradient of the cross-entropy on the logits (the numbers that the check cell"
        " prints); they sum to 0",
        fontsize=10,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "ce_gradient")


# --------------------------------------------------------------------- 19. finite differences
def finite_difference_error():
    # From the output of the 🔬 cell "a finite-difference gradient check" in
    # solutions/00_math_primer.ipynb.
    hs = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-9]
    errors = [6.15e-03, 6.21e-05, 6.21e-07, 6.21e-09, 2.58e-10, 1.57e-08]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    ax.loglog(hs, errors, "o-", color=QUERY)
    h_line = np.array([1e-1, 1e-4])
    # a guide line of slope 2, drawn 5x above the points so that both stay visible
    ax.loglog(h_line, 5 * 6.15e-3 * (h_line / 1e-1) ** 2, "--", color=GRAY, linewidth=1)
    ax.text(4e-3, 3e-4, "slope 2: error ∝ h²", fontsize=8.5, color=GRAY)
    ax.annotate(
        "rounding wins: f(x+h) and f(x−h) agree\nin almost every digit, and the\n"
        "difference keeps only the noise",
        xy=(1e-9, 1.57e-8),
        xytext=(2e-8, 2e-4),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color=HIGHLIGHT),
        color=HIGHLIGHT,
    )
    ax.invert_xaxis()
    ax.set_xlabel("step h (smaller to the right)")
    ax.set_ylabel("|finite difference − autograd|")
    ax.set_title("The error of the central difference: best near h = 1e-6", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "finite_difference_error")


# --------------------------------------------------------------------- 20. forward vs reverse
def forward_reverse():
    fig = plt.figure(figsize=(13, 3.6), dpi=150)
    grid_spec = fig.add_gridspec(1, 2, width_ratios=[1.9, 1], wspace=0.25)
    ax = fig.add_subplot(grid_spec[0])
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.axis("off")
    n = 10
    text(
        ax,
        (10, 6.7),
        "The Jacobian of a loss is ONE row of n entries (m = 1)",
        size=10,
        weight="bold",
    )
    for row, (name, colors) in enumerate(
        [
            ("forward mode", [QUERY if j < 3 else MASKED for j in range(n)]),
            ("reverse mode", [OUTPUT] * n),
        ]
    ):
        y = 4.0 - row * 2.6
        matrix(
            ax,
            (4.5, y),
            1,
            n,
            cell_colors=[colors],
            values=[[f"w{j}" for j in range(n)]],
            fontsize=7.5,
        )
        text(ax, (4.1, y + 0.5), name, size=9.5, ha="right", weight="bold")
    text(
        ax,
        (10.0, 3.4),
        "pass 1 → entry 0, pass 2 → entry 1, …: n passes for the row",
        size=8.5,
        color=QUERY,
    )
    for j in range(3):
        text(ax, (5.0 + j, 5.35), f"#{j + 1}", size=7.5, color=QUERY)
    text(
        ax,
        (10.0, 0.8),
        "one backward pass → the whole row at once",
        size=8.5,
        color=OUTPUT,
    )
    ax2 = fig.add_subplot(grid_spec[1])
    # From the output of the 🔬 cell "forward mode costs n passes, reverse mode costs
    # one" in solutions/00_math_primer.ipynb (one run; the ratio changes between runs).
    times = [0.77, 136.7]
    bars = ax2.bar(
        ["reverse\n1 pass", "forward\n300 passes"],
        times,
        color=[OUTPUT, QUERY],
        alpha=0.85,
    )
    for bar, v in zip(bars, times):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.15,
            f"{v:g} ms",
            ha="center",
            fontsize=9,
        )
    ax2.set_yscale("log")
    ax2.set_ylim(0.3, 600)
    ax2.set_ylabel("time (ms, log scale)")
    ax2.set_title("measured below, n = 300 (one run)", fontsize=9.5)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, NB, "forward_reverse")


if __name__ == "__main__":
    matmul_rows_cols()
    linear_layout()
    cosine_example()
    cosine_concentration()
    broadcasting()
    keepdim()
    einsum_small()
    attention_scores_einsum()
    softmax_steps()
    stable_softmax()
    lse_smooth_max()
    temperature_curves()
    print("H, H(p,q), KL:", surprise_kl())
    print("LSE and losses:", cross_entropy_gather())
    mle_frequencies()
    autograd_simple()
    autograd_check_graph()
    ce_gradient()
    finite_difference_error()
    forward_reverse()
    print("saved the figures of notebook 00")
