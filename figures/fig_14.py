"""Figures of notebook 14 (TPU and AMD). Run: .venv/bin/python figures/fig_14.py"""

from __future__ import annotations

import itertools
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
    WEIGHT,
    arrow,
    box,
    canvas,
    matrix,
    save,
    text,
)

NB = "14"
GOOD = "#2E7D32"


# --------------------------------------------------------------------- 1. the TPU core
def tpu_core():
    """HBM -> DMA -> VMEM -> the three compute units of one TensorCore."""
    fig, ax = canvas(24, 10.8)
    text(
        ax,
        (12, 10.6),
        "One TPU TensorCore: the program moves blocks from HBM to VMEM, then computes on them",
        size=11.5,
        weight="bold",
    )
    box(ax, (0.3, 3.6), 4.2, 2.6, "HBM\n16 – 192 GiB\nper chip", color="#F2E6D9")
    arrow(ax, (4.6, 4.9), (7.4, 4.9), label="DMA (blocks)", width=2)
    arrow(ax, (7.4, 4.3), (4.6, 4.3), label="", width=1.2, color="#777")
    box(
        ax,
        (7.5, 3.6),
        4.6,
        2.6,
        "VMEM\non-chip SRAM\ntens of MiB",
        color="#DCE6F2",
        weight="bold",
    )
    units = [
        ("MXU\nsystolic array\n128² or 256²\nmatmul, f32 accumulate", "#E8E0F0", 7.0),
        (
            "VPU\nvector unit\n(8 sublanes, 128 lanes)\nsoftmax, norms, adds",
            "#E2F0D9",
            3.7,
        ),
        ("scalar unit\ncontrol, addresses,\nthe loop over the grid", "#EEEEEE", 0.4),
    ]
    for label, color, y in units:
        box(ax, (15.0, y), 6.4, 2.6, label, color=color, size=9)
        arrow(ax, (12.2, 4.9), (14.9, y + 1.3))
    text(
        ax,
        (2.4, 2.9),
        "large, slow",
        size=9,
        color="#555",
    )
    text(
        ax,
        (9.8, 2.9),
        "small, fast, NO cache:\nthe program decides what is here",
        size=9,
        color="#555",
    )
    save(fig, NB, "tpu_core")


# --------------------------------------------------------------------- 2. one cycle as array shifts
def systolic_shift():
    """Exercise 1: one cycle = shift the inputs right, shift the sums down, add x*W."""
    fig, ax = canvas(30, 11.5)
    text(
        ax,
        (15, 11.2),
        "One clock cycle of a 3 × 3 array, as whole-array shifts (Exercise 1)",
        size=12,
        weight="bold",
    )
    x_reg = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]
    # top row: the inputs
    text(
        ax,
        (0.2, 9.6),
        "inputs move RIGHT",
        size=10,
        ha="left",
        color=QUERY,
        weight="bold",
    )
    matrix(ax, (1.0, 5.6), 3, 3, color=QUERY, values=x_reg, label="x_reg (cycle t−1)")
    matrix(
        ax,
        (6.5, 5.6),
        3,
        1,
        color=HIGHLIGHT,
        values=[["1"], ["2"], ["3"]],
        label="x_left",
    )
    arrow(ax, (8.0, 7.1), (10.2, 7.1))
    new_x = [["1", "a", "b"], ["2", "d", "e"], ["3", "g", "h"]]
    colors = [[HIGHLIGHT, QUERY, QUERY] for _ in range(3)]
    matrix(
        ax, (10.5, 5.6), 3, 3, values=new_x, cell_colors=colors, label="x_new (cycle t)"
    )
    text(ax, (12.0, 5.0), "column c, f, i falls off the edge", size=8.5, color="#555")
    # bottom: the partial sums
    text(
        ax,
        (0.2, 4.0),
        "partial sums move DOWN",
        size=10,
        ha="left",
        color=OUTPUT,
        weight="bold",
    )
    p_reg = [["p", "q", "r"], ["s", "u", "v"], ["w", "y", "z"]]
    matrix(ax, (1.0, 0.0), 3, 3, color=OUTPUT, values=p_reg, label="p_reg (cycle t−1)")
    arrow(ax, (4.3, 1.5), (6.2, 1.5))
    above = [["0", "0", "0"], ["p", "q", "r"], ["s", "u", "v"]]
    colors = [[MASKED] * 3, [OUTPUT] * 3, [OUTPUT] * 3]
    matrix(ax, (6.5, 0.0), 3, 3, values=above, cell_colors=colors, label="p_above")
    text(ax, (8.0, -0.6), "row w, y, z leaves at the bottom", size=8.5, color="#555")
    text(ax, (10.3, 1.5), "+", size=18)
    matrix(ax, (11.0, 0.0), 3, 3, color=QUERY, values=new_x, label="x_new")
    text(ax, (14.5, 1.5), "⊙", size=18)
    matrix(
        ax,
        (15.2, 0.0),
        3,
        3,
        color=WEIGHT,
        values=[[f"W{r}{c}" for c in range(3)] for r in range(3)],
        label="W (stays)",
        fontsize=8,
    )
    text(ax, (18.7, 1.5), "=", size=18)
    p_new = [
        ["1·W00", "a·W01", "b·W02"],
        ["p+2·W10", "q+d·W11", "r+e·W12"],
        ["s+3·W20", "u+g·W21", "v+h·W22"],
    ]
    # wider cells for the result
    for r in range(3):
        for c in range(3):
            ax.add_patch(
                plt.Rectangle(
                    (19.4 + c * 2.2, 2 - r),
                    2.2,
                    1,
                    facecolor=OUTPUT,
                    edgecolor="white",
                    alpha=0.85,
                )
            )
            text(
                ax,
                (19.4 + c * 2.2 + 1.1, 2.5 - r),
                p_new[r][c],
                size=7.5,
                color="white",
            )
    text(ax, (22.7, 3.35), "p_new", size=11, weight="bold", va="bottom")
    text(
        ax,
        (25.5, 7.4),
        "PE (i, j) each cycle:\n1. take x from the left\n2. take p from above\n"
        "3. pass p + x·W[i, j] down\n\nall 9 PEs at once\n→ no loop over PEs",
        size=9.5,
        ha="left",
        va="center",
    )
    save(fig, NB, "systolic_shift")


# --------------------------------------------------------------------- 3. the diagonal wavefront
def systolic_wavefront():
    """Which input row m is in each PE at cycle t: m = t - i - j (M = 3 rows, n = 3)."""
    M, n = 3, 3
    cycles = range(0, M + 2 * n - 2)  # 7 cycles
    fig, axes = plt.subplots(1, len(cycles), figsize=(15, 2.7), dpi=150)
    row_colors = [QUERY, KEY, VALUE]
    for ax, t in zip(axes, cycles):
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        ax.set_aspect("equal")
        ax.axis("off")
        for i in range(n):
            for j in range(n):
                m = t - i - j
                busy = 0 <= m < M
                color = row_colors[m] if busy else MASKED
                ax.add_patch(
                    plt.Rectangle(
                        (j, n - 1 - i),
                        1,
                        1,
                        facecolor=color,
                        edgecolor="white",
                        lw=1.5,
                        alpha=0.85,
                    )
                )
                if busy:
                    ax.text(
                        j + 0.5,
                        n - 0.5 - i,
                        f"x{m}{i}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                    )
        ax.set_title(f"t = {t}", fontsize=10)
        busy_count = sum(0 <= t - i - j < M for i in range(n) for j in range(n))
        ax.text(
            n / 2,
            -0.35,
            f"{busy_count} of 9 busy",
            ha="center",
            va="top",
            fontsize=8.5,
            color="#555",
        )
    fig.suptitle(
        "The diagonal wavefront: input row m is in PE (i, j) at cycle t = m + i + j "
        "(M = 3 rows, n = 3, gray = idle)",
        fontsize=11,
        y=1.04,
    )
    fig.text(
        0.5,
        0.0,
        "x_mi is the value X[m, i]; colors: row m = 0 (blue), 1 (orange), 2 (green). "
        "Fill at t = 0–2, drain at t = 4–6.",
        ha="center",
        fontsize=9,
        color="#444",
    )
    save(fig, NB, "systolic_wavefront")


# --------------------------------------------------------------------- 4. utilization
def systolic_utilization():
    """U = M / (M + 2n - 2) for n = 128 and 256, with the points that the notebook prints."""
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    Ms = np.logspace(0, 4.2, 200)
    for n, color in [(128, QUERY), (256, KEY)]:
        ax.plot(Ms, Ms / (Ms + 2 * n - 2), color=color, lw=2, label=f"n = {n}")
        for M in [8, 64, 256, 1024, 8192]:  # the table of the 🔬 cell
            u = M / (M + 2 * n - 2)
            ax.plot(M, u, "o", color=color)
            ax.annotate(
                f"{u:.1%}",
                (M, u),
                textcoords="offset points",
                xytext=(6, -12) if n == 256 else (-34, 6),
                fontsize=7.5,
                color=color,
            )
    ax.axvspan(1, 64, color=MASKED, alpha=0.4)
    ax.text(8, 0.9, "decode with a\nsmall batch", ha="center", fontsize=9, color="#555")
    ax.set_xscale("log")
    ax.set_xlabel("M (input rows streamed through the same weights)")
    ax.set_ylabel("fraction of busy PEs")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right")
    ax.set_title(
        "The array fills and drains in 2n − 2 cycles: it is busy only when M ≫ 2n",
        fontsize=11,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "systolic_utilization")


# --------------------------------------------------------------------- 5. padding to the MXU
def mxu_padding():
    """A 600 x 600 weight matrix cut into n x n tiles: the waste in the last tiles."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), dpi=150)
    # numbers: tiles = ceil(600/n)^2, useful = 600^2 / (tiles * n^2), time = tiles * (n/256)^2
    for ax, n in zip(axes, [128, 256, 512]):
        k = math.ceil(600 / n)
        side = k * n
        ax.set_xlim(-10, max(1024, side) + 10)
        ax.set_ylim(-10, max(1024, side) + 10)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(
            plt.Rectangle((0, 0), side, side, facecolor=MASKED, edgecolor="none")
        )
        ax.add_patch(
            plt.Rectangle((0, side - 600), 600, 600, facecolor=WEIGHT, alpha=0.8)
        )
        for t in range(k + 1):
            ax.plot([t * n, t * n], [0, side], color="white", lw=1.5)
            ax.plot([0, side], [t * n, t * n], color="white", lw=1.5)
        tiles = k * k
        useful = 600**2 / (tiles * n * n)
        time = tiles * (n / 256) ** 2
        ax.set_title(f"MXU {n} × {n}: {tiles} tiles", fontsize=11)
        ax.text(
            side / 2,
            -40,
            f"useful {useful:.1%}   time {time:.2f} units",
            ha="center",
            va="top",
            fontsize=10,
            color=HIGHLIGHT if n == 512 else TEXT,
        )
    fig.suptitle(
        "A 600 × 600 weight matrix (brown) padded to whole tiles (gray = wasted multiply-adds)",
        fontsize=11.5,
    )
    fig.text(
        0.5,
        0.0,
        "time unit = one 256 × 256 tile; an n × n tile costs (n/256)² units. "
        "The TPU paper measured 18 µs (256²) and 32 µs (512²): ratio 1.78 = 16/9.",
        ha="center",
        fontsize=9,
        color="#444",
    )
    save(fig, NB, "mxu_padding")


# --------------------------------------------------------------------- 6. buckets
def bucketing():
    """The 40 request lengths of the notebook, and the bucket that each is padded to."""
    rng = np.random.default_rng(0)  # the same draw as the 🔬 cell of Section 3
    lengths = np.sort(rng.integers(5, 120, size=40))
    buckets = (16, 32, 64, 128)
    padded = [min(b for b in buckets if b >= length) for length in lengths]
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(13, 4), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]}
    )
    xs = np.arange(len(lengths))
    ax.bar(xs, padded, color=MASKED, label="padding (masked)")
    ax.bar(xs, lengths, color=QUERY, label="real rows")
    for b in buckets:
        ax.axhline(b, color=HIGHLIGHT, lw=0.8, ls="--", zorder=0)
        ax.text(40.3, b + 1.5, f"bucket {b}", va="bottom", fontsize=8, color=HIGHLIGHT)
    ax.set_xlim(-1, 46)
    ax.set_xlabel("the 40 requests, sorted by length")
    ax.set_ylabel("rows")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("34 different lengths → 4 padded shapes", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    real, total = lengths.sum(), sum(padded)
    ax.text(
        20,
        141,
        f"padding adds {total - real} rows to {real} real rows ({(total - real) / real:.0%})",
        ha="center",
        fontsize=8.5,
        color="#555",
    )
    ax.set_ylim(0, 150)
    # measured: solutions/14_tpu_amd.ipynb, cells of Section 3 and Exercise 2
    names = ["exact lengths", "buckets"]
    traces = [34, 4]
    seconds = [5.73, 0.56]
    bars = ax2.bar(names, seconds, color=[HIGHLIGHT, GOOD], alpha=0.85)
    for bar, t, s in zip(bars, traces, seconds):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            s + 0.1,
            f"{t} traces\n{s:.2f} s",
            ha="center",
            fontsize=9,
        )
    ax2.set_ylim(0, 7)
    ax2.set_ylabel("total time for 40 calls (s)")
    ax2.set_title("measured in the notebook (CPU)", fontsize=10.5)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Shape buckets: pay for some padded rows, compile only once per bucket",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "bucketing")
    return total - real, real


# --------------------------------------------------------------------- 7. BlockSpecs of the matmul
def _blocked(ax, xy, rows, cols, highlight, color, label, shape, names):
    cells = [
        [color if (r, c) == highlight else MASKED for c in range(cols)]
        for r in range(rows)
    ]
    vals = [[names(r, c) for c in range(cols)] for r in range(rows)]
    matrix(
        ax,
        xy,
        rows,
        cols,
        cell_colors=cells,
        values=vals,
        label=label,
        shape=shape,
        fontsize=9,
    )


def matmul_blockspecs():
    """Program (i, j, k) = (1, 2, k): which block of A, B, C each index_map picks."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.4), dpi=150)
    for ax, k in zip(axes, [0, 1]):
        ax.set_xlim(0, 13.5)
        ax.set_ylim(-1.6, 4.6)
        ax.set_aspect("equal")
        ax.axis("off")
        _blocked(
            ax,
            (0, 0.5),
            2,
            2,
            (1, k),
            KEY,
            "A",
            "(M, K) = 2 × 2 blocks",
            lambda r, c: f"A{r}{c}",
        )
        text(ax, (2.7, 1.5), "@", size=15)
        _blocked(
            ax,
            (3.4, 0.5),
            2,
            3,
            (k, 2),
            VALUE,
            "B",
            "(K, N) = 2 × 3 blocks",
            lambda r, c: f"B{r}{c}",
        )
        text(ax, (7.1, 1.5), "→", size=15)
        cells = [
            [OUTPUT if (r, c) == (1, 2) else MASKED for c in range(3)] for r in range(2)
        ]
        vals = [[f"C{r}{c}" for c in range(3)] for r in range(2)]
        matrix(
            ax,
            (7.8, 0.5),
            2,
            3,
            cell_colors=cells,
            values=vals,
            label="C (+ accumulator)",
            shape="(M, N) = 2 × 3 blocks",
            fontsize=9,
        )
        text(
            ax, (6.75, 4.35), f"program (i, j, k) = (1, 2, {k})", size=11, weight="bold"
        )
        step = (
            "k = 0: zero acc, acc += A10·B02"
            if k == 0
            else "k = 1 (last): acc += A11·B12, write C12"
        )
        text(ax, (11.5, 2.0), step.replace(", ", ",\n"), size=8.5, ha="left")
        text(
            ax,
            (6.75, -1.35),
            f"a_map → (i, k) = (1, {k})   b_map → (k, j) = ({k}, 2)   "
            "o_map → (i, j) = (1, 2)",
            size=8.5,
            color="#444",
        )
    fig.suptitle(
        "Grid (M/bm, N/bn, K/bk) = (2, 3, 2): each index_map returns a BLOCK index, "
        "and Pallas multiplies it by the block shape",
        fontsize=11,
    )
    save(fig, NB, "matmul_blockspecs")


def rmsnorm_blockspecs():
    """Exercise 3a: program i gets rows i*block_rows ..., and every program gets the same w."""
    fig, ax = canvas(22, 10.6)
    text(
        ax,
        (11, 10.4),
        "RMSNorm with grid = (num_rows // block_rows,) = (4,)",
        size=11.5,
        weight="bold",
    )
    colors = [[HEAD_COLORS[r // 2]] * 8 for r in range(8)]
    matrix(ax, (1, 0.5), 8, 8, cell_colors=colors, label="x  (num_rows, d)", alpha=0.75)
    for p in range(4):
        text(
            ax,
            (0.6, 7.5 - 2 * p),
            f"program {p}",
            size=8.5,
            ha="right",
            color=HEAD_COLORS[p],
        )
    text(
        ax,
        (5, -0.1),
        "row_block: BlockSpec((block_rows, d), lambda i: (i, 0))",
        size=8.5,
        color="#444",
    )
    matrix(ax, (12, 6.5), 1, 8, color=WEIGHT, label="w  (1, d)")
    text(
        ax,
        (16, 6.0),
        "weight_block: lambda i: (0, 0)\nthe SAME block for all 4 programs\n"
        "→ the pipeline copies it once",
        size=8.5,
        va="top",
    )
    text(
        ax,
        (12, 3.0),
        "each program has FULL rows, so the mean of a row\n"
        "needs nothing from the other programs.\n\n"
        "inside the kernel:  x_ref[...] is (block_rows, d)\n"
        "mean(x², axis=-1, keepdims=True) is (block_rows, 1)",
        size=9,
        ha="left",
        va="center",
    )
    save(fig, NB, "rmsnorm_blockspecs")


# --------------------------------------------------------------------- 8. the pipeline and the grid order
def _walk(grid, index_map):
    return [tuple(index_map(*s)) for s in itertools.product(*[range(g) for g in grid])]


def pipeline_copies():
    """Exercise 4: walk grid (2, 2, 2) in order; a copy happens only when the block index changes."""
    grid = (2, 2, 2)
    steps = list(itertools.product(*[range(g) for g in grid]))
    maps = [
        ("A  (i, k)", lambda i, j, k: (i, k), KEY),
        ("B  (k, j)", lambda i, j, k: (k, j), VALUE),
        ("C  (i, j)", lambda i, j, k: (i, j), OUTPUT),
    ]
    fig, ax = canvas(26, 7.5)
    text(
        ax,
        (13, 7.3),
        "Grid (2, 2, 2) in lexicographic order: filled cell = the pipeline copies a block",
        size=11.5,
        weight="bold",
    )
    for s, step in enumerate(steps):
        text(ax, (5.5 + s * 2.4, 5.6), str(step).replace(" ", ""), size=8.5)
    text(ax, (4.4, 5.6), "step (i, j, k)", size=9, ha="right")
    counts = []
    for r, (name, fn, color) in enumerate(maps):
        y = 4.0 - r * 1.4
        text(ax, (4.4, y + 0.5), name, size=10, ha="right", color=color, weight="bold")
        last = None
        n = 0
        for s, step in enumerate(steps):
            idx = fn(*step)
            copy = idx != last
            n += copy
            last = idx
            ax.add_patch(
                plt.Rectangle(
                    (4.5 + s * 2.4, y),
                    2.0,
                    1.0,
                    facecolor=color if copy else "white",
                    edgecolor=color,
                    lw=1.2,
                    alpha=0.85,
                )
            )
            text(
                ax,
                (5.5 + s * 2.4, y + 0.5),
                str(idx).replace(" ", ""),
                size=8.5,
                color="white" if copy else color,
            )
        counts.append(n)
        text(ax, (24.0, y + 0.5), f"{n} copies", size=9.5, ha="left", color=color)
    text(
        ax,
        (13, 0.0),
        "k is the inner loop, so A and B change at EVERY step, while C changes only when j "
        "changes:\nA is read N/bn = 2 times, B is read M/bm = 2 times, C is written once.",
        size=9,
        color="#444",
    )
    save(fig, NB, "pipeline_copies")
    return counts


def grid_order_revisit():
    """The output block index over the grid steps: (i, j, k) keeps each block's visits together."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 3.6), dpi=150)
    cases = [
        ("grid (i, j, k): reduction LAST", (2, 2, 2), lambda i, j, k: (i, j)),
        (
            "grid (k, i, j): reduction FIRST (bad_kernel)",
            (2, 2, 2),
            lambda k, i, j: (i, j),
        ),
    ]
    block_color = {
        (0, 0): HEAD_COLORS[0],
        (0, 1): HEAD_COLORS[1],
        (1, 0): HEAD_COLORS[2],
        (1, 1): HEAD_COLORS[4],
    }
    for ax, (name, grid, fn) in zip(axes, cases):
        seq = _walk(grid, fn)
        ax.set_xlim(-3.2, len(seq))
        ax.set_ylim(0, 1.6)
        ax.axis("off")
        seen = set()
        last = None
        for s, idx in enumerate(seq):
            revisit = idx in seen and idx != last
            ax.add_patch(
                plt.Rectangle(
                    (s + 0.05, 0.2),
                    0.9,
                    0.9,
                    facecolor=block_color[idx],
                    alpha=0.85,
                    edgecolor=HIGHLIGHT if revisit else "white",
                    lw=3 if revisit else 1,
                )
            )
            ax.text(
                s + 0.5,
                0.65,
                f"C{idx[0]}{idx[1]}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
            if revisit:
                ax.text(
                    s + 0.5,
                    1.15,
                    "revisit!",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=HIGHLIGHT,
                )
            seen.add(idx)
            last = idx
        ax.text(-0.2, 0.65, name, ha="right", va="center", fontsize=9.5)
    fig.suptitle(
        "Output block written at each grid step. A revisited block starts from a NEW buffer on a TPU:"
        " its first partial sum is lost",
        fontsize=10.5,
    )
    fig.tight_layout()
    save(fig, NB, "grid_order_revisit")


# --------------------------------------------------------------------- 9. (8, 128) tiling
def vpu_tiling():
    """The last two block dimensions must be multiples of (8, 128), or the full array."""
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), dpi=150)
    # results: solutions/14_tpu_amd.ipynb, the 🔬 cell "the TPU lowering checks the block shape"
    cases = [
        ((8, 128), True),
        ((16, 256), True),
        ((64, 512), True),
        ((8, 100), False),
        ((8, 64), False),
    ]
    for ax, ((r, c), ok) in zip(axes, cases):
        ax.set_xlim(-5, 517)
        ax.set_ylim(-14, 70)
        ax.invert_yaxis()
        ax.axis("off")
        ax.add_patch(
            plt.Rectangle((0, 0), 512, 64, facecolor="white", edgecolor="#999")
        )
        # the (8, 128) VPU tiles
        for x in range(0, 513, 128):
            ax.plot([x, x], [0, 64], color="#BBB", lw=0.6)
        for y in range(0, 65, 8):
            ax.plot([0, 512], [y, y], color="#BBB", lw=0.6)
        color = GOOD if ok else HIGHLIGHT
        ax.add_patch(
            plt.Rectangle(
                (0, 0), c, r, facecolor=color, alpha=0.6, edgecolor=color, lw=1.5
            )
        )
        ax.set_title(f"block {(r, c)}", fontsize=10)
        ax.text(
            256,
            70,
            "lowers ✓" if ok else "rejected ✗",
            ha="center",
            va="bottom" if False else "top",
            fontsize=10,
            color=color,
            weight="bold",
        )
    fig.suptitle(
        "Array (64, 512) with the (8 sublanes × 128 lanes) grid of the VPU: a block must cover whole "
        "tiles",
        fontsize=11,
        y=1.02,
    )
    save(fig, NB, "vpu_tiling")


# --------------------------------------------------------------------- 10. intensity vs block
def block_intensity():
    """FLOP/byte of a 4096^3 bf16 matmul vs the block size, against the ridge of each TPU."""
    M = N = K = 4096
    blocks = [128, 256, 512, 1024, 2048]
    intensity = []
    for b in blocks:  # the closed form of the deep dive, the same as matmul_traffic
        traffic = 2 * (M * K * (N // b) + K * N * (M // b) + M * N)
        intensity.append(2 * M * N * K / traffic)
    ridge = {
        "v5p": 459e12 / 2765e9,
        "v5e": 197e12 / 819e9,
        "TPU7x": 2307e12 / 7380e9,
        "v6e": 918e12 / 1638e9,
    }
    fig, ax = plt.subplots(figsize=(8.5, 4), dpi=150)
    labels = [str(b) for b in blocks]
    bars = ax.bar(labels, intensity, color=[QUERY] * 4 + [MASKED], alpha=0.85)
    for bar, v in zip(bars, intensity):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 10,
            f"{v:.0f}",
            ha="center",
            fontsize=9,
        )
    for chip, v in ridge.items():
        ax.axhline(v, color=HIGHLIGHT, lw=0.9, ls="--")
        ax.text(
            4.45,
            v,
            f" {chip} ridge {v:.0f}",
            va="center",
            fontsize=8,
            color=HIGHLIGHT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
    ax.set_xlim(-0.6, 5.4)
    ax.set_xlabel("square output block b = bm = bn")
    ax.set_ylabel("FLOP per HBM byte")
    ax.set_title(
        "Intensity ≈ b / 2 for bf16: only a larger OUTPUT block raises it", fontsize=11
    )
    ax.text(
        4,
        intensity[-1] / 2,
        "computed only:\n36 MiB of VMEM\nper step\n(bk = 256)",
        ha="center",
        fontsize=7.5,
        color="#555",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "block_intensity")
    return [round(v) for v in intensity]


# --------------------------------------------------------------------- 11. sharding
def mesh_specs():
    """The 2 x 4 mesh, and how each PartitionSpec cuts x, w1, w2 of the Megatron layout."""
    fig, ax = canvas(30, 11)
    text(
        ax,
        (15, 10.8),
        "Mesh ('data': 2, 'model': 4) and the Megatron PartitionSpecs",
        size=12,
        weight="bold",
    )
    # mesh
    for r in range(2):
        for c in range(4):
            box(
                ax,
                (0.5 + c * 1.6, 6.0 - r * 1.6),
                1.3,
                1.3,
                f"{r * 4 + c}",
                color=HEAD_COLORS[c],
                text_color="white",
                edge="white",
                size=10,
                weight="bold",
            )
    text(ax, (3.6, 8.2), "model axis →", size=9)
    text(ax, (0.0, 5.8), "data\naxis\n↓", size=9, ha="right")
    text(ax, (3.6, 4.0), "device ids", size=9, color="#555")
    # x: rows split over data
    x0 = 9.0
    for r in range(2):
        ax.add_patch(
            plt.Rectangle(
                (x0, 5.0 + (1 - r) * 2.0),
                2.0,
                2.0,
                facecolor=QUERY,
                alpha=0.5 + 0.35 * r,
                edgecolor="white",
                lw=2,
            )
        )
        text(ax, (x0 + 1.0, 6.0 + (1 - r) * 2.0), f"data {r}", size=8.5, color="white")
    text(ax, (x0 + 1.0, 9.5), 'x  P("data", None)', size=10, weight="bold")
    text(
        ax,
        (x0 + 1.0, 4.6),
        "(16, 64) → (8, 64)\nper data row",
        size=8.5,
        color="#555",
        va="top",
    )
    # w1: columns over model
    x1 = 13.5
    for c in range(4):
        ax.add_patch(
            plt.Rectangle(
                (x1 + c * 1.5, 5.0),
                1.5,
                4.0,
                facecolor=HEAD_COLORS[c],
                alpha=0.85,
                edgecolor="white",
                lw=2,
            )
        )
        text(ax, (x1 + c * 1.5 + 0.75, 7.0), f"m{c}", size=8.5, color="white")
    text(ax, (x1 + 3.0, 9.5), 'w1  P(None, "model")', size=10, weight="bold")
    text(
        ax,
        (x1 + 3.0, 4.6),
        "(64, 256) → (64, 64)\nsplit by COLUMNS",
        size=8.5,
        color="#555",
        va="top",
    )
    # w2: rows over model
    x2 = 21.5
    for r in range(4):
        ax.add_patch(
            plt.Rectangle(
                (x2, 8.0 - r * 1.0),
                4.0,
                1.0,
                facecolor=HEAD_COLORS[r],
                alpha=0.85,
                edgecolor="white",
                lw=2,
            )
        )
        text(ax, (x2 + 2.0, 8.5 - r * 1.0), f"m{r}", size=8.5, color="white")
    text(ax, (x2 + 2.0, 9.5), 'w2  P("model", None)', size=10, weight="bold")
    text(
        ax,
        (x2 + 2.0, 4.6),
        "(256, 64) → (64, 64)\nsplit by ROWS",
        size=8.5,
        color="#555",
        va="top",
    )
    text(
        ax,
        (15, 2.6),
        "Device 6 (data 1, model 2) holds: rows 8–15 of x, columns 128–191 of w1, "
        "rows 128–191 of w2.\nThe same hidden units 128–191 on both sides: no data moves between the two "
        "matmuls.",
        size=9.5,
    )
    save(fig, NB, "mesh_specs")


def megatron_flow():
    """One data row of the mesh: 4 devices compute partial outputs, psum adds them."""
    fig, ax = canvas(30, 10)
    text(
        ax,
        (15, 9.8),
        "Megatron MLP on the 4 devices of one data row (shapes are per device)",
        size=12,
        weight="bold",
    )
    for c in range(4):
        y = 7.2 - c * 2.0
        col = HEAD_COLORS[c]
        box(ax, (0.3, y), 3.2, 1.3, "x_blk (8, 64)", color="#DCE6F2", size=8.5)
        text(ax, (4.0, y + 0.65), "@", size=12)
        box(
            ax,
            (4.5, y),
            3.6,
            1.3,
            f"w1_blk m{c} (64, 64)",
            color=col,
            text_color="white",
            size=8.5,
        )
        arrow(ax, (8.2, y + 0.65), (9.4, y + 0.65))
        box(
            ax,
            (9.5, y),
            4.4,
            1.3,
            f"gelu → hidden units\n{64 * c}–{64 * c + 63}  (8, 64)",
            color=col,
            text_color="white",
            size=8,
        )
        text(ax, (14.4, y + 0.65), "@", size=12)
        box(
            ax,
            (14.9, y),
            3.6,
            1.3,
            f"w2_blk m{c} (64, 64)",
            color=col,
            text_color="white",
            size=8.5,
        )
        arrow(ax, (18.6, y + 0.65), (19.7, y + 0.65))
        box(
            ax,
            (19.8, y),
            3.4,
            1.3,
            f"partial_out {c}\n(8, 64)",
            color=OUTPUT,
            text_color="white",
            size=8.5,
        )
        arrow(ax, (23.3, y + 0.65), (25.0, 4.85), color="#555")
    box(
        ax,
        (25.0, 3.9),
        4.6,
        1.9,
        "psum over 'model'\n= all-reduce\n8·64·4 B = 2 KiB",
        color="#FBE5D6",
        size=9,
        weight="bold",
    )
    text(
        ax,
        (11.7, 0.1),
        "no communication here: GELU acts on each unit alone",
        size=9,
        color=GOOD,
    )
    text(
        ax,
        (21.5, 0.1),
        "one term each of Σ over 256 hidden units",
        size=9,
        color="#555",
    )
    save(fig, NB, "megatron_flow")


def layout_costs():
    """The four layouts of the 🔬 cell: weights per device and collective bytes per device."""
    # numbers: solutions/14_tpu_amd.ipynb, the 🔬 cell "the Megatron layout moves the least data"
    names = [
        "Megatron\n(column, row)",
        "replicate\nweights",
        "both by\ncolumns",
        "row, then\ncolumn",
    ]
    weights = [32, 128, 32, 32]
    comm = [2, 0, 8, 8]
    comm_kind = ["all-reduce", "none", "all-gather", "all-reduce"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    colors = [GOOD, MASKED, KEY, KEY]
    for ax, values, ylabel, title in [
        (axes[0], weights, "KiB per device", "weights stored on each device"),
        (axes[1], comm, "KiB per device", "collective result on each device"),
    ]:
        bars = ax.bar(names, values, color=colors, alpha=0.85)
        for i, (bar, v) in enumerate(zip(bars, values)):
            label = f"{v} KiB" if ax is axes[0] else f"{v} KiB\n{comm_kind[i]}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(values) * 0.03,
                label,
                ha="center",
                fontsize=8.5,
            )
        ax.set_ylim(0, max(values) * 1.35)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Same output, four layouts: Megatron stores 1/4 of the weights AND moves the least data",
        fontsize=11.5,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "layout_costs")


# --------------------------------------------------------------------- 12. AMD
def wave_vs_warp():
    """A warp of 32 and a wavefront of 64, and what a branch does to each."""
    fig, ax = canvas(32, 8)
    text(
        ax,
        (16, 7.8),
        "One instruction runs on all lanes together: a warp of 32 (NVIDIA), a wavefront of 64 "
        "(AMD CDNA)",
        size=11.5,
        weight="bold",
    )
    lane = 0.45
    for row, (name, n) in enumerate(
        [("NVIDIA warp: 32 lanes", 32), ("AMD wavefront: 64 lanes", 64)]
    ):
        y = 5.6 - row * 2.2
        text(ax, (0.2, y + 0.9), name, size=9.5, ha="left", weight="bold")
        for k in range(n):
            ax.add_patch(
                plt.Rectangle(
                    (0.2 + k * lane, y), lane * 0.9, 0.6, facecolor=QUERY, alpha=0.85
                )
            )
    # divergence
    y = 0.6
    text(
        ax,
        (0.2, y + 1.3),
        "if (lane % 3 == 0) A else B  on a wavefront: BOTH paths run, each with "
        "the other lanes switched off",
        size=9.5,
        ha="left",
        color=HIGHLIGHT,
    )
    for k in range(64):
        on_a = k % 3 == 0
        ax.add_patch(
            plt.Rectangle(
                (0.2 + k * lane, y + 0.4),
                lane * 0.9,
                0.45,
                facecolor=KEY if on_a else MASKED,
                alpha=0.9,
            )
        )
        ax.add_patch(
            plt.Rectangle(
                (0.2 + k * lane, y - 0.15),
                lane * 0.9,
                0.45,
                facecolor=VALUE if not on_a else MASKED,
                alpha=0.9,
            )
        )
    text(ax, (29.4, y + 0.62), "pass 1: A", size=8.5, ha="left", color=KEY)
    text(ax, (29.4, y + 0.07), "pass 2: B", size=8.5, ha="left", color=VALUE)
    text(
        ax,
        (15.0, 5.9),
        "code that assumes 32 lanes (shuffles, 32-bit masks) is wrong on CDNA",
        size=8.5,
        ha="left",
        color="#555",
    )
    save(fig, NB, "wave_vs_warp")


def amd_occupancy():
    """Exercise 6: the VGPR limit on one SIMD, and the LDS limit on one CU."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=150)
    # left: 512 VGPRs per lane on one SIMD, filled with waves of a 170-VGPR kernel (rounded to 176)
    ax = axes[0]
    ax.set_xlim(0, 540)
    ax.set_ylim(-1.6, 3.4)
    ax.axis("off")
    rows = [
        ("40 VGPRs → 48", 48, 8),
        ("170 VGPRs → 176", 176, 2),
        ("508 VGPRs → 512", 512, 1),
    ]
    for r, (label, size, waves) in enumerate(rows):
        y = 2.2 - r * 1.2
        ax.add_patch(
            plt.Rectangle((0, y), 512, 0.8, facecolor="white", edgecolor="#888")
        )
        fit = min(8, 512 // size)
        for w in range(fit):
            ax.add_patch(
                plt.Rectangle(
                    (w * size, y),
                    size,
                    0.8,
                    facecolor=HEAD_COLORS[w % 8],
                    alpha=0.8,
                    edgecolor="white",
                    lw=1.5,
                )
            )
        ax.text(-6, y + 0.4, label, ha="right", va="center", fontsize=9)
        ax.text(
            518,
            y + 0.4,
            f"{waves} wave{'s' if waves > 1 else ''}",
            va="center",
            fontsize=9,
            weight="bold",
        )
        assert waves == fit
    ax.text(
        256,
        -1.0,
        "512 VGPRs per lane on one SIMD (CDNA 3, granule 16); at most 8 waves",
        ha="center",
        fontsize=8.5,
        color="#555",
    )
    ax.set_title(
        "VGPR limit: waves per SIMD = min(8, ⌊512 / rounded VGPRs⌋)", fontsize=10.5
    )
    # right: LDS limit for 64 KiB workgroups
    ax = axes[1]
    ax.set_xlim(0, 175)
    ax.set_ylim(-1.6, 3.4)
    ax.axis("off")
    for r, (name, lds, wg_kib) in enumerate(
        [("MI300X LDS 64 KiB", 64, 64), ("MI355X LDS 160 KiB", 160, 64)]
    ):
        y = 1.8 - r * 1.6
        ax.add_patch(
            plt.Rectangle((0, y), lds, 0.9, facecolor="white", edgecolor="#888")
        )
        fit = lds // wg_kib
        for w in range(fit):
            ax.add_patch(
                plt.Rectangle(
                    (w * wg_kib, y),
                    wg_kib,
                    0.9,
                    facecolor=OUTPUT,
                    alpha=0.8,
                    edgecolor="white",
                    lw=2,
                )
            )
            ax.text(
                w * wg_kib + wg_kib / 2,
                y + 0.45,
                "workgroup\n64 KiB",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white",
            )
        ax.text(
            0,
            y + 1.05,
            f"{name}: {fit} workgroup{'s' if fit > 1 else ''} per CU "
            f"→ {fit * 4 / 4:.0f} wave{'s' if fit > 1 else ''} per SIMD",
            fontsize=9,
        )
    ax.text(
        85,
        -1.0,
        "with num_warps = 4, one workgroup puts 1 wave on each of the 4 SIMDs",
        ha="center",
        fontsize=8.5,
        color="#555",
    )
    ax.set_title("LDS limit: workgroups per CU = ⌊LDS per CU / L⌋", fontsize=10.5)
    fig.suptitle(
        "Occupancy = the smaller of the two limits, in waves per SIMD",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "amd_occupancy")


def tile_occupancy():
    """The measured trade: tile size vs occupancy, from the 🐧 cell."""
    # numbers: solutions/14_tpu_amd.ipynb, the 🔬 cell "a large tile costs occupancy"
    rows = [
        ("MI300X 128², 2 st.", 166, 16384, 2.0),
        ("MI300X 256², 2 st.", 508, 32768, 1.0),
        ("MI300X 128², 3 st.", 166, 16384, 2.0),
        ("MI355X 128², 2 st.", 223, 65536, 2.0),
        ("MI355X 256², 2 st.", 512, 131072, 1.0),
        ("MI355X 128², 3 st.", 218, 98304, 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), dpi=150, sharey=True)
    names = [r[0] for r in rows]
    y = np.arange(len(rows))[::-1]
    colors = [QUERY] * 3 + [KEY] * 3
    for ax, idx, title, fmt in [
        (axes[0], 1, "VGPRs per wave (of 512)", "{:.0f}"),
        (axes[1], 2, "LDS per workgroup (KiB)", "{:.0f}"),
        (axes[2], 3, "occupancy (waves / SIMD)", "{:.0f}"),
    ]:
        vals = [r[idx] / 1024 if idx == 2 else r[idx] for r in rows]
        ax.barh(y, vals, color=colors, alpha=0.85)
        for yy, v in zip(y, vals):
            ax.text(v, yy, " " + fmt.format(v), va="center", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, max(max(vals) * 1.25, 185 if idx == 2 else 0))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, names, fontsize=8.5)
    axes[1].axvline(64, color=QUERY, ls="--", lw=0.8)
    axes[1].axvline(160, color=KEY, ls="--", lw=0.8)
    axes[1].text(
        66, 4.6, "MI300X LDS\n64 KiB", va="center", color=QUERY, fontsize=7.5, ha="left"
    )
    axes[1].text(
        158,
        4.6,
        "MI355X LDS\n160 KiB",
        va="center",
        color=KEY,
        fontsize=7.5,
        ha="right",
    )
    fig.suptitle(
        "Compiled for AMD (Linux cell): the large tile fills the registers, the 3rd stage fills the "
        "MI355X LDS, and occupancy drops to 1",
        fontsize=11,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "tile_occupancy")


if __name__ == "__main__":
    tpu_core()
    systolic_shift()
    systolic_wavefront()
    systolic_utilization()
    mxu_padding()
    print("bucketing: padding rows, real rows =", bucketing())
    matmul_blockspecs()
    rmsnorm_blockspecs()
    print("pipeline copies (A, B, C):", pipeline_copies())
    grid_order_revisit()
    vpu_tiling()
    print("intensity:", block_intensity())
    mesh_specs()
    megatron_flow()
    layout_costs()
    wave_vs_warp()
    amd_occupancy()
    tile_occupancy()
    print("saved the figures of notebook 14")
