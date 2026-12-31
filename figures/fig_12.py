"""Figures of notebook 12 (GPU kernels). Run: .venv/bin/python figures/fig_12.py

The numbers of the measured plots come from the outputs of solutions/12_gpu_kernels.ipynb.
The other numbers are computed here, with the same code as the notebook (llmlab.kernels_triton).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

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
    symbol,
    text,
)
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llmlab.kernels_triton as kt  # noqa: E402

NB = "12"
GRAY = "#555555"
GOOD = "#2E7D32"
DRAM = "#B0B7C3"


def cell(ax, x, y, color, label="", *, w=1.0, h=1.0, size=8, alpha=0.85, tc="white"):
    ax.add_patch(
        Rectangle(
            (x, y), w, h, facecolor=color, edgecolor="white", linewidth=1, alpha=alpha
        )
    )
    if label != "":
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=size,
            color=tc,
        )


# --------------------------------------------------------------------- 1. hierarchy
def thread_hierarchy():
    """Software (grid, block, warp, thread) next to hardware (SM, SMEM, L2, DRAM)."""
    fig, ax = canvas(26, 11.5)
    text(ax, (13, 11.2), "What you launch, and where it runs", size=12, weight="bold")
    # software side
    text(ax, (5.5, 10.2), "software: one kernel launch", size=10, weight="bold")
    box(ax, (0.2, 0.6), 10.6, 9.0, color="#F4F4F4")
    text(ax, (0.5, 9.25), "grid  (gridDim = 3 blocks)", size=9, ha="left")
    for b in range(3):
        y0 = 6.4 - b * 2.85
        box(ax, (0.6, y0), 9.8, 2.5, color="#E3EAF5", edge=QUERY)
        text(
            ax,
            (0.8, y0 + 2.2),
            f"block {b}  (blockIdx = {b}, 128 threads)",
            size=8.5,
            ha="left",
        )
        for w in range(4):
            x0 = 0.8 + w * 2.4
            for t in range(32):
                cell(
                    ax,
                    x0 + t * 0.07,
                    y0 + 0.75,
                    HEAD_COLORS[w],
                    w=0.07,
                    h=0.9,
                    alpha=0.9,
                )
            text(ax, (x0 + 1.12, y0 + 0.4), f"warp {w}: 32 lanes", size=7, color=GRAY)
    # hardware side
    text(ax, (19.5, 10.2), "hardware: NVIDIA L40", size=10, weight="bold")
    for s in range(3):
        x0 = 13.0 + s * 4.5
        box(ax, (x0, 4.6), 4.0, 5.0, color="#EDE7F6", edge=OUTPUT)
        text(
            ax,
            (x0 + 2.0, 9.25),
            f"SM {s}" if s < 2 else "… SM 141",
            size=9,
            weight="bold",
        )
        box(
            ax,
            (x0 + 0.25, 7.5),
            3.5,
            1.2,
            "registers\n64K × 32 bit",
            color="white",
            size=7.5,
        )
        box(
            ax,
            (x0 + 0.25, 6.1),
            3.5,
            1.2,
            "shared memory\n100 KB",
            color="white",
            size=7.5,
        )
        box(
            ax,
            (x0 + 0.25, 4.8),
            3.5,
            1.1,
            "Tensor Cores,\nFP32 units",
            color="white",
            size=7.5,
        )
    box(
        ax,
        (13.0, 2.9),
        13.0,
        1.2,
        "L2 cache, shared by all SMs (96 MB on AD102)",
        color="#FFF3E0",
        size=8.5,
    )
    box(
        ax,
        (13.0, 0.6),
        13.0,
        1.7,
        "DRAM (global memory): 48 GB GDDR6, 864 GB/s",
        color=DRAM,
        size=9,
    )
    for s in range(3):
        arrow(
            ax, (14.5 + s * 4.5, 4.55), (14.5 + s * 4.5, 4.15), style="<|-|>", width=1
        )
    arrow(ax, (19.5, 2.85), (19.5, 2.35), style="<|-|>", width=1)
    # mapping arrows
    arrow(ax, (10.4, 8.0), (13.0, 8.0), color=HIGHLIGHT)
    text(ax, (11.7, 8.9), "a block runs\non ONE SM", size=8, color=HIGHLIGHT)
    arrow(ax, (10.4, 5.2), (17.5, 5.2), color=HIGHLIGHT, curve=0.25)
    text(ax, (11.75, 4.0), "blocks spread\nover the SMs", size=8, color=HIGHLIGHT)
    text(
        ax,
        (5.5, 0.05),
        "each colored strip = one warp: 32 threads that issue one instruction together",
        size=8,
        color=GRAY,
    )
    save(fig, NB, "thread_hierarchy")


# --------------------------------------------------------------------- 2. global index
def global_index():
    """n = 10, 4 threads per block: CUDA thread indices and the Triton tile + mask."""
    n, block = 10, 4
    grid = kt_blocks(n, block)
    fig, ax = canvas(20, 9.6)
    text(
        ax,
        (10, 9.3),
        f"n = {n} elements, blockDim = BLOCK = {block}: grid = ceil(10 / 4) = {grid}",
        size=11,
        weight="bold",
    )
    text(
        ax,
        (0, 8.2),
        "CUDA: you write ONE thread.  i = blockIdx · blockDim + threadIdx",
        size=9.5,
        ha="left",
        color=QUERY,
        weight="bold",
    )
    for b in range(grid):
        for t in range(block):
            i = b * block + t
            x = 0.5 + b * 6.3 + t * 1.4
            color = HEAD_COLORS[b] if i < n else MASKED
            cell(
                ax,
                x,
                6.0,
                color,
                f"t={t}",
                w=1.3,
                h=0.9,
                size=8,
                tc="white" if i < n else TEXT,
            )
            text(ax, (x + 0.65, 5.65), f"i={b}·4+{t}", size=7, color=GRAY)
            text(
                ax,
                (x + 0.65, 5.2),
                f"= {i}",
                size=8,
                color=TEXT if i < n else HIGHLIGHT,
            )
        text(ax, (0.5 + b * 6.3 + 2.75, 7.3), f"block {b}", size=9)
    text(ax, (17.6, 4.7), "i ≥ n: `if (i < n)` skips them", size=8, color=HIGHLIGHT)
    text(
        ax,
        (0, 3.7),
        "Triton: you write ONE program.  offs = pid · BLOCK + arange(0, BLOCK)",
        size=9.5,
        ha="left",
        color=VALUE,
        weight="bold",
    )
    for b in range(grid):
        x0 = 0.5 + b * 6.3
        offs = [b * block + t for t in range(block)]
        mask = ["T" if o < n else "F" for o in offs]
        matrix(
            ax,
            (x0 + 1.4, 1.5),
            1,
            block,
            values=[offs],
            fontsize=8,
            cell_colors=[[HEAD_COLORS[b] if o < n else MASKED for o in offs]],
        )
        matrix(
            ax,
            (x0 + 1.4, 0.2),
            1,
            block,
            values=[mask],
            fontsize=8,
            cell_colors=[["#9CCC9C" if m == "T" else MASKED for m in mask]],
        )
        text(ax, (x0 + 1.2, 2.0), "offs", size=8, ha="right")
        text(ax, (x0 + 1.2, 0.7), "mask", size=8, ha="right")
        text(ax, (x0 + 3.4, 2.9), f"program pid = {b}", size=9)
    save(fig, NB, "global_index")


def kt_blocks(n, block):
    return (n + block - 1) // block


# --------------------------------------------------------------------- 3. coalescing
def coalescing():
    """32 lanes, float32 element lane*stride, and the 32-byte sectors they touch."""
    strides = [1, 2, 8]
    fig, axes = plt.subplots(len(strides), 1, figsize=(14, 6.6), dpi=150)
    slot = 0.1  # one float32 = 0.1 units; one sector = 8 floats = 0.8 units
    for ax, stride in zip(axes, strides):
        sectors, eff = kt.warp_sectors(stride)
        n_sectors = 32
        ax.set_xlim(-2.2, n_sectors * 0.8 + 0.2)
        ax.set_ylim(-0.6, 2.4)
        ax.axis("off")
        for lane in range(32):
            ax.add_patch(
                Rectangle((lane * 0.8, 1.6), 0.75, 0.55, color=QUERY, alpha=0.85)
            )
            if lane % 8 == 0 or lane == 31:
                ax.text(
                    lane * 0.8 + 0.37,
                    1.87,
                    str(lane),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                )
        touched = {lane * stride // 8 for lane in range(32)}
        for s in range(n_sectors):
            ax.add_patch(
                Rectangle(
                    (s * 0.8, 0.0),
                    0.8,
                    0.55,
                    facecolor="#FFF3E0" if s in touched else "white",
                    edgecolor=GRAY if s in touched else "#DDDDDD",
                    linewidth=0.8,
                )
            )
        for lane in range(32):
            e = lane * stride
            x = e * slot
            ax.add_patch(Rectangle((x, 0.0), slot * 0.8, 0.55, color=KEY))
            ax.plot(
                [lane * 0.8 + 0.37, x + slot / 2],
                [1.6, 0.55],
                color=QUERY,
                lw=0.4,
                alpha=0.6,
            )
        for sct in range(n_sectors):
            ax.add_patch(
                Rectangle(
                    (sct * 0.8, 0.0),
                    0.8,
                    0.55,
                    fill=False,
                    edgecolor=GRAY if sct in touched else "#DDDDDD",
                    linewidth=0.9,
                )
            )
        ax.text(-0.3, 1.87, "lanes", ha="right", va="center", fontsize=8)
        ax.text(-0.3, 0.27, "32-B sectors", ha="right", va="center", fontsize=8)
        ax.text(
            0,
            -0.35,
            f"stride {stride}: lane j reads x[{stride}·j] → {sectors} sectors of 32 B "
            f"moved, {eff:.1%} of the moved bytes are used",
            fontsize=9,
            va="top",
            color=GOOD if stride == 1 else HIGHLIGHT,
        )
    fig.suptitle(
        "One warp loads 32 floats. The memory system moves whole 32-byte sectors (8 floats).",
        fontsize=11,
        weight="bold",
        y=0.99,
    )
    fig.tight_layout()
    save(fig, NB, "coalescing")


# --------------------------------------------------------------------- 4. strided bandwidth
def strided_bandwidth():
    # From the output of the 🔬 cell of Section 1 (solutions/12_gpu_kernels.ipynb).
    strides = [1, 2, 4, 8, 16, 32, 64]
    ms = [4.57, 4.73, 4.89, 4.51, 5.21, 3.99, 2.09]
    gbs = [29.36, 14.18, 6.87, 3.72, 1.61, 1.05, 1.00]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    a1.plot(strides, ms, "o-", color=KEY)
    a1.set_xscale("log", base=2)
    a1.set_ylim(0, 6)
    a1.axvline(32, color=GRAY, ls=":")
    a1.text(
        30, 0.5, "32 floats =\none 128-byte line", ha="right", fontsize=8, color=GRAY
    )
    a1.set_xlabel("stride")
    a1.set_ylabel("time (ms)")
    a1.set_title("Time to sum x[::stride] of 128 MB: flat until one line", fontsize=10)
    a2.loglog(strides, gbs, "o-", color=KEY, label="measured useful bandwidth")
    a2.loglog(
        strides[:6],
        [gbs[0] / s for s in strides[:6]],
        "--",
        color=GRAY,
        label="29.4 GB/s ÷ stride",
    )
    model = [kt.warp_sectors(s)[1] for s in strides]
    ax3 = a2.twinx()
    ax3.plot(
        strides,
        [m * 100 for m in model],
        "s:",
        color=QUERY,
        label="GPU warp model efficiency",
    )
    ax3.set_ylabel("GPU model: % of moved bytes used", color=QUERY)
    ax3.set_yscale("log")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("stride")
    a2.set_ylabel("useful GB/s (CPU)")
    a2.set_title("Useful bandwidth falls as 1 / stride", fontsize=10)
    lines = a2.get_legend_handles_labels()
    l3 = ax3.get_legend_handles_labels()
    a2.legend(lines[0] + l3[0], lines[1] + l3[1], fontsize=8, loc="lower left")
    for a in (a1,):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "strided_bandwidth")


# --------------------------------------------------------------------- 5. occupancy
def occupancy():
    configs = [
        ("vector add\n256 thr, 32 regs", 256, 32, 0),
        ("softmax row\n128 thr, 64 regs", 128, 64, 0),
        ("matmul tile\n128 thr, 128 regs, 32 KB", 128, 128, 32 * 1024),
        ("matmul tile\n256 thr, 128 regs, 64 KB", 256, 128, 64 * 1024),
        ("big tile\n128 thr, 255 regs, 96 KB", 128, 255, 96 * 1024),
    ]
    colors = {"warps": VALUE, "registers": KEY, "shared memory": OUTPUT}
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    for i, (_name, t, r, s) in enumerate(configs):
        res = kt.occupancy_sm89(t, r, s)
        warps = res["blocks_per_sm"] * math.ceil(t / 32)
        ax.barh(i, warps, color=colors[res["limited_by"]], alpha=0.85)
        ax.text(
            warps + 0.5,
            i,
            f"{res['blocks_per_sm']} block{'s' if res['blocks_per_sm'] > 1 else ''} = {warps} warps "
            f"({res['occupancy']:.0%}), limited by {res['limited_by']}",
            va="center",
            fontsize=8.5,
        )
    ax.axvline(48, color=GRAY, ls=":")
    ax.text(48, 4.6, "48 warps max", ha="right", fontsize=8, color=GRAY)
    ax.set_yticks(range(len(configs)), [c[0] for c in configs], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 80)
    ax.set_xlabel("resident warps on one sm_89 SM")
    ax.set_title(
        "Big tiles use many registers and much shared memory, so few warps fit",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "occupancy")


# --------------------------------------------------------------------- 6. softmax fusion
def softmax_fusion():
    fig, ax = canvas(26, 9)
    text(
        ax,
        (13, 8.8),
        "Softmax of an (M, N) matrix: every eager kernel goes to DRAM and back",
        size=11,
        weight="bold",
    )
    ops = [
        ("amax", "MN", "M"),
        ("sub", "MN+M", "MN"),
        ("exp", "MN", "MN"),
        ("sum", "MN", "M"),
        ("div", "MN+M", "MN"),
    ]
    box(ax, (0.3, 6.2), 16.2, 1.0, "DRAM", color=DRAM, size=9)
    for k, (name, r, w) in enumerate(ops):
        x = 0.5 + k * 3.25
        box(ax, (x, 3.6), 2.6, 1.0, name, color="#E3EAF5", edge=QUERY, size=9)
        arrow(ax, (x + 0.7, 6.2), (x + 0.7, 4.6), color=QUERY)
        arrow(ax, (x + 1.9, 4.6), (x + 1.9, 6.2), color=HIGHLIGHT)
        text(ax, (x + 0.6, 5.4), r, size=7.5, color=QUERY, ha="right")
        text(ax, (x + 2.0, 5.4), w, size=7.5, color=HIGHLIGHT, ha="left")
    text(
        ax,
        (8.4, 3.0),
        "five kernels: reads 5MN + 2M, writes 3MN + 2M  =  8MN + 4M",
        size=9,
        color=HIGHLIGHT,
    )
    box(ax, (0.3, 0.3), 16.2, 1.8, "", color="#F4F4F4")
    box(
        ax,
        (5.9, 0.55),
        5.0,
        1.3,
        "fused: load row, max, exp,\nsum, divide in registers, store",
        color="#E8F5E9",
        edge=GOOD,
        size=8,
    )
    text(ax, (3.0, 1.2), "one kernel:\nreads MN, writes MN", size=8.5, color=GOOD)
    text(ax, (13.7, 1.2), "= 2MN elements", size=9, color=GOOD)
    # bar chart, numbers from the 🔬 cell of Section 3 (M = 4096, N = 1024)
    M, N = 4096, 1024
    naive, fused = 8 * M * N + 4 * M, 2 * M * N
    x0, base, scale = 18.5, 0.6, 6.0 / naive
    for k, (lab, val, col) in enumerate(
        [("5 eager ops", naive, HIGHLIGHT), ("fused", fused, GOOD)]
    ):
        ax.add_patch(
            Rectangle((x0 + k * 3.5, base), 2.2, val * scale, color=col, alpha=0.8)
        )
        text(
            ax,
            (x0 + 1.1 + k * 3.5, base + val * scale + 0.3),
            f"{val / 1e6:.2f} M",
            size=8.5,
        )
        text(ax, (x0 + 1.1 + k * 3.5, base - 0.3), lab, size=8.5)
    text(ax, (21.2, 8.0), "M = 4096, N = 1024: elements moved", size=8.5)
    text(ax, (21.2, 7.5), f"ratio {naive / fused:.2f}", size=9, weight="bold")
    save(fig, NB, "softmax_fusion")


# --------------------------------------------------------------------- 7. online softmax trace
def online_softmax_trace():
    x = np.array([1.0, 3.0, 2.0, 5.0, 0.0, 4.0])
    B = 2
    m, ell = -math.inf, 0.0
    rows = []
    for j in range(0, len(x), B):
        blk = x[j : j + B]
        m_new = max(m, blk.max())
        factor = math.exp(m - m_new) if m > -math.inf else 0.0
        new_terms = np.exp(blk - m_new).sum()
        ell = ell * factor + new_terms
        rows.append((j // B, blk, m, m_new, factor, new_terms, ell))
        m = m_new
    exact = np.exp(x - x.max()).sum()
    assert abs(ell - exact) < 1e-12
    fig, ax = canvas(24, 11)
    text(
        ax,
        (12, 10.8),
        "Online softmax on one row, blocks of B = 2: one pass gives m and ℓ",
        size=11,
        weight="bold",
    )
    for k in range(3):
        matrix(
            ax,
            (1.5 + k * 3, 8.2),
            1,
            2,
            values=[[f"{v:g}" for v in x[2 * k : 2 * k + 2]]],
            color=HEAD_COLORS[k],
            fontsize=10,
        )
        text(ax, (2.5 + k * 3, 9.6), f"block {k}", size=9)
    text(ax, (1.2, 8.7), "x", size=11, ha="right", weight="bold")
    headers = [
        "block",
        "m old",
        "m new",
        "rescale e^(m old − m new)",
        "new terms Σ e^(x − m new)",
        "ℓ = ℓ·rescale + new",
    ]
    xs = [1.0, 3.2, 5.4, 9.2, 15.0, 20.6]
    for h, xx in zip(headers, xs):
        text(ax, (xx, 6.8), h, size=8.5, weight="bold")
    prev_ell = 0.0
    for r, (j, blk, mo, mn, f, nt, el) in enumerate(rows):
        y = 5.8 - r * 1.3
        color = HIGHLIGHT if mo > -math.inf and mn > mo else TEXT
        vals = [
            str(j),
            "−∞" if mo == -math.inf else f"{mo:g}",
            f"{mn:g}",
            "0 (nothing yet)" if mo == -math.inf else f"e^({mo:g}−{mn:g}) = {f:.4f}",
            " + ".join(f"e^{v - mn:g}" for v in blk) + f" = {nt:.4f}",
            f"{prev_ell:.4f}·{f:.4f} + {nt:.4f} = {el:.4f}",
        ]
        for v, xx in zip(vals, xs):
            text(ax, (xx, y), v, size=8.5, color=color if v == vals[3] else TEXT)
        prev_ell = el
    text(
        ax,
        (12, 1.4),
        f"check: Σ e^(x − max x) over the whole row = {exact:.4f}  ✓   "
        f"(m = {x.max():g}, LSE = m + log ℓ = {x.max() + math.log(exact):.4f})",
        size=9,
        color=GOOD,
    )
    text(
        ax,
        (12, 0.5),
        "Red: the max grew, so the old sum, written relative to the old max, "
        "shrinks by the rescale factor.",
        size=8.5,
        color=HIGHLIGHT,
    )
    save(fig, NB, "online_softmax_trace")
    return rows


# --------------------------------------------------------------------- 8. tiled matmul
def tiled_matmul():
    fig, ax = canvas(26, 11)
    text(
        ax,
        (13, 10.8),
        "Program (pid_m = 1, pid_n = 2) computes ONE (BM, BN) tile of C, "
        "stepping through K",
        size=11,
        weight="bold",
    )
    tm, tk, tn = 4, 3, 4
    kcol = [KEY, "#E9A23B", "#C9732B"]

    def colors(r, c, kind):
        if kind == "A":
            return kcol[c] if r == 1 else MASKED
        if kind == "B":
            return kcol[r] if c == 2 else MASKED
        return OUTPUT if (r, c) == (1, 2) else MASKED

    s = 1.2

    def grid(x0, y0, R, C, kind, labels):
        for r in range(R):
            for c in range(C):
                cell(
                    ax,
                    x0 + c * s,
                    y0 + (R - 1 - r) * s,
                    colors(r, c, kind),
                    labels(r, c),
                    w=s,
                    h=s,
                    size=8,
                    tc="white" if colors(r, c, kind) != MASKED else GRAY,
                )

    grid(0.5, 2.0, tm, tk, "A", lambda r, c: f"k={c}" if r == 1 else "")
    text(ax, (0.5 + tk * s / 2, 7.4), "A  (M, K)", size=10, weight="bold")
    text(ax, (0.5 + tk * s / 2, 1.6), "each tile (BM, BK)", size=8, color=GRAY)
    symbol(ax, (5.3, 4.4), "@")
    grid(6.2, 2.6, tk, tn, "B", lambda r, c: f"k={r}" if c == 2 else "")
    text(ax, (6.2 + tn * s / 2, 7.0), "B  (K, N)", size=10, weight="bold")
    text(ax, (6.2 + tn * s / 2, 2.2), "each tile (BK, BN)", size=8, color=GRAY)
    symbol(ax, (12.0, 4.4), "=")
    grid(
        12.8,
        2.0,
        tm,
        tn,
        "C",
        lambda r, c: f"({r},{c})" if (r, c) == (1, 2) else f"{r},{c}",
    )
    text(ax, (12.8 + tn * s / 2, 7.4), "C  (M, N)", size=10, weight="bold")
    text(
        ax,
        (12.8 + tn * s / 2, 1.6),
        "num_pid_m × num_pid_n = 4 × 4 programs",
        size=8,
        color=GRAY,
    )
    lines = [
        "acc = zeros(BM, BN)   (float32, registers)",
        "k = 0:  acc += A[1, k=0] @ B[k=0, 2]",
        "k = 1:  acc += A[1, k=1] @ B[k=1, 2]",
        "k = 2:  acc += A[1, k=2] @ B[k=2, 2]",
        "store acc → C[1, 2]",
    ]
    for i, ln in enumerate(lines):
        col = kcol[i - 1] if 1 <= i <= 3 else (OUTPUT if i == 4 else TEXT)
        text(
            ax,
            (19.0, 7.0 - i * 1.0),
            ln,
            size=9,
            ha="left",
            color=col,
            family="monospace",
        )
    text(
        ax,
        (19.0, 1.7),
        "per K step: load (BM + BN)·BK elements,\ndo 2·BM·BN·BK FLOPs",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    save(fig, NB, "tiled_matmul")


# --------------------------------------------------------------------- 9. tile intensity
def tile_intensity():
    tiles = [(16, 16), (32, 32), (64, 64), (128, 128), (128, 256), (256, 256)]
    vals = [kt.tile_intensity(a, b, 32) for a, b in tiles]
    ridge = 181.05e12 / 864e9
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    bars = ax.bar(range(len(tiles)), vals, color=WEIGHT, alpha=0.85)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}", ha="center", fontsize=8.5
        )
    ax.axhline(ridge, color=HIGHLIGHT, ls="--")
    ax.text(
        -0.4,
        ridge + 4,
        f"L40 ridge point (BF16): {ridge:.0f} FLOP/byte",
        color=HIGHLIGHT,
        fontsize=9,
    )
    ax.set_xticks(range(len(tiles)), [f"{a}×{b}" for a, b in tiles])
    ax.set_xlabel("output tile BM × BN (fp16 inputs)")
    ax.set_ylabel("FLOP per byte from DRAM")
    ax.set_ylim(0, 240)
    ax.set_title(
        "Intensity = BM·BN / (BM + BN): even 256×256 stays below the ridge", fontsize=10
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "tile_intensity")


# --------------------------------------------------------------------- 10. grouped order
def grouped_order():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), dpi=150)
    for ax, g in zip(axes, [1, 3]):
        ax.set_xlim(-1.8, 9.2)
        ax.set_ylim(-1.6, 11.2)
        ax.set_aspect("equal")
        ax.axis("off")
        first = [kt.grouped_pid(p, 9, 9, g) for p in range(9)]
        ids = {kt.grouped_pid(p, 9, 9, g): p for p in range(81)}
        rows_used = {r for r, _ in first}
        cols_used = {c for _, c in first}
        for r in range(9):
            for c in range(9):
                hot = (r, c) in first
                cell(
                    ax,
                    c,
                    8 - r,
                    OUTPUT if hot else "#EEEEEE",
                    str(ids[(r, c)]),
                    size=7,
                    tc="white" if hot else GRAY,
                    alpha=0.9,
                )
            cell(
                ax, -1.5, 8 - r, KEY if r in rows_used else "#F6F6F6", w=1.0, alpha=0.9
            )
        for c in range(9):
            cell(ax, c, 9.3, VALUE if c in cols_used else "#F6F6F6", alpha=0.9)
        ax.text(-1.0, 9.8, "A", ha="center", fontsize=10, weight="bold", color=KEY)
        ax.text(
            4.5,
            10.6,
            "B: one strip per tile column (9 K tiles each)",
            ha="center",
            fontsize=8.5,
            color=VALUE,
        )
        a_t, b_t = len(rows_used) * 9, len(cols_used) * 9
        total = kt.tiles_loaded(9, 9, 9, 9, group_m=g)
        assert total == a_t + b_t
        name = "row-major (GROUP_M = 1)" if g == 1 else "grouped (GROUP_M = 3)"
        ax.set_title(name, fontsize=11, weight="bold")
        ax.text(
            4.5,
            -0.5,
            f"first 9 programs (purple) read {len(rows_used)} row strip(s) of A = {a_t} tiles\n"
            f"+ {len(cols_used)} column strips of B = {b_t} tiles  →  {total} tiles",
            ha="center",
            va="top",
            fontsize=9,
            color=HIGHLIGHT if g == 1 else GOOD,
        )
    fig.suptitle(
        "9 × 9 output tiles, K = 9 tiles: the launch order decides how many input tiles a "
        "wave needs",
        fontsize=11,
        y=0.98,
    )
    fig.tight_layout()
    save(fig, NB, "grouped_order")


def l2_misses():
    # From the output of the 🔬 cell after Exercise 5a (solutions/12_gpu_kernels.ipynb).
    groups = [1, 2, 4, 8, 16]
    misses = [17408, 17408, 10240, 8192, 10240]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    bars = ax.bar(
        [str(g) for g in groups],
        misses,
        color=[HIGHLIGHT, HIGHLIGHT, KEY, GOOD, KEY],
        alpha=0.85,
    )
    for b, v in zip(bars, misses):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 300,
            f"{v:,}\n({v / 65536:.1%})",
            ha="center",
            fontsize=8,
        )
    ax.set_ylim(0, 21000)
    ax.set_xlabel("GROUP_M")
    ax.set_ylabel("tiles read from DRAM")
    ax.set_title(
        "L2 model: 65,536 tile reads, waves of 64 programs, LRU cache of 256 tiles\n"
        "GROUP_M = 8 makes each wave an 8 × 8 square of output tiles",
        fontsize=9.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "l2_misses")


# --------------------------------------------------------------------- 11. pointer tile
def pointer_tile():
    fig, ax = canvas(27, 8.4)
    text(
        ax,
        (13.5, 8.2),
        "A pointer tile: offs_m[:, None] · stride_m + offs_k[None, :] · stride_k",
        size=11,
        weight="bold",
    )
    # contiguous A (4, 3): strides (3, 1)
    a = [[r * 3 + c for c in range(3)] for r in range(4)]
    matrix(ax, (1.0, 1.5), 4, 3, values=a, color=KEY, fontsize=9)
    text(ax, (2.5, 6.6), "a: (4, 3), contiguous", size=9, weight="bold")
    text(ax, (2.5, 6.0), "strides (3, 1)", size=8.5, color=GRAY)
    text(ax, (2.5, 1.0), "address = 3·m + 1·k", size=8.5)
    # a.T of a (3, 4) tensor: strides (1, 4)
    at = [[r * 1 + c * 4 for c in range(3)] for r in range(4)]
    matrix(ax, (8.0, 1.5), 4, 3, values=at, color=QUERY, fontsize=9)
    text(ax, (9.5, 6.6), "b.T where b is (3, 4)", size=9, weight="bold")
    text(ax, (9.5, 6.0), "same shape (4, 3), strides (1, 4)", size=8.5, color=GRAY)
    text(ax, (9.5, 1.0), "address = 1·m + 4·k", size=8.5)
    text(
        ax,
        (6.0, 0.3),
        "Same shape, different addresses: use the strides, never the shape.",
        size=8.5,
        color=HIGHLIGHT,
    )
    # edge mask: M = 5, BM = 4, tile pid_m = 1 covers rows 4..7
    text(ax, (21.5, 6.6), "edge tile: M = 5, BM = 4, pid_m = 1", size=9, weight="bold")
    text(
        ax,
        (21.5, 6.0),
        "offs_m = 4, 5, 6, 7;  K = 5, BK = 4, step k = 4",
        size=8.5,
        color=GRAY,
    )
    vals, cols = [], []
    for r in range(4):
        row, crow = [], []
        for c in range(4):
            ok = (4 + r) < 5 and (4 + c) < 5
            row.append("load" if ok else "0")
            crow.append(VALUE if ok else MASKED)
        vals.append(row)
        cols.append(crow)
    matrix(ax, (19.5, 1.5), 4, 4, values=vals, cell_colors=cols, fontsize=8)
    for r in range(4):
        text(ax, (19.2, 1.5 + 3.5 - r), f"m={4 + r}", size=7.5, ha="right")
    for c in range(4):
        text(ax, (20.0 + c, 5.75), f"k={4 + c}", size=7.5)
    text(ax, (21.5, 1.0), "mask (m < M) & (k < K); other = 0.0", size=8.5)
    text(ax, (21.5, 0.4), "a 0 adds nothing to the dot product", size=8.5, color=GOOD)
    save(fig, NB, "pointer_tile")


# --------------------------------------------------------------------- 12. rmsnorm + rope
def rmsnorm_rope_halves():
    fig = plt.figure(figsize=(14, 4.6), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1])
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 8.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(
        8.5,
        8.2,
        "One row (D = 8) as two tiles of HALF = 4: pair i is (x1[i], x2[i])",
        ha="center",
        va="top",
        fontsize=10.5,
        weight="bold",
    )
    for i in range(4):
        cell(ax, 1 + i, 5.3, HEAD_COLORS[i], f"x{i}", size=9)
        cell(ax, 6 + i, 5.3, HEAD_COLORS[i], f"x{i + 4}", size=9, alpha=0.55, tc=TEXT)
        cell(ax, 1 + i, 3.4, WEIGHT, f"c{i}", size=9, alpha=0.6)
        cell(ax, 6 + i, 3.4, WEIGHT, f"c{i}", size=9, alpha=0.3, tc=TEXT)
        ax.annotate(
            "",
            (6.5 + i, 6.35),
            (1.5 + i, 6.35),
            arrowprops=dict(
                arrowstyle="<->",
                color=HEAD_COLORS[i],
                connectionstyle="arc3,rad=-0.35",
                lw=1,
            ),
        )
    ax.text(3, 4.95, "tile x1 = row[0:4]", ha="center", fontsize=8.5)
    ax.text(8, 4.95, "tile x2 = row[4:8]", ha="center", fontsize=8.5)
    ax.text(
        5.5,
        3.0,
        "cos[p]: the second half repeats the first, so load only c0…c3",
        ha="center",
        fontsize=8.5,
        color=WEIGHT,
    )
    ax.text(
        0.5,
        2.0,
        "1. inv_rms = 1 / sqrt((Σx1² + Σx2²) / D + ε)    ← both halves",
        fontsize=9,
        family="monospace",
    )
    ax.text(
        0.5,
        1.2,
        "2. y1 = x1·inv_rms·w1,   y2 = x2·inv_rms·w2",
        fontsize=9,
        family="monospace",
    )
    ax.text(
        0.5,
        0.4,
        "3. out1 = y1·c − y2·s,   out2 = y2·c + y1·s",
        fontsize=9,
        family="monospace",
    )
    ax.text(
        11.5,
        6.0,
        "RoPE pairs\nelement i with\nelement i + D/2",
        fontsize=8.5,
        color=GRAY,
        va="center",
    )
    ax2 = fig.add_subplot(gs[1])
    # From the output of the 🔬 cell of Section 5 (R = 4096, D = 128).
    vals = [46.2, 8.0]
    bars = ax2.bar(
        ["13 eager ops", "fused kernel"], vals, color=[HIGHLIGHT, GOOD], alpha=0.85
    )
    for b, v in zip(bars, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2, v + 1, f"{v} MiB", ha="center", fontsize=9
        )
    ax2.set_ylim(0, 55)
    ax2.set_ylabel("traffic (MiB)")
    ax2.set_title("R = 4096 rows, D = 128\nratio 5.7", fontsize=9.5)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "rmsnorm_rope_halves")


# --------------------------------------------------------------------- 13. flash tiling
def flash_tiling():
    T = 6
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), dpi=150)
    for ax in axes:
        ax.set_xlim(-2.2, T + 0.4)
        ax.set_ylim(-1.8, T + 2.2)
        ax.set_aspect("equal")
        ax.axis("off")
    a = axes[0]
    for r in range(T):
        for c in range(T):
            cell(a, c, T - 1 - r, HIGHLIGHT, alpha=0.55)
    a.set_title(
        "standard attention: all of S and P (N × N) go to HBM",
        fontsize=10,
        weight="bold",
    )
    a.text(
        T / 2,
        -0.6,
        "write S, read S, write P, read P:\n4N² elements of traffic",
        ha="center",
        va="top",
        fontsize=9,
        color=HIGHLIGHT,
    )
    b = axes[1]
    i = 3
    for r in range(T):
        cell(
            b,
            -1.6,
            T - 1 - r,
            QUERY if r == i else "#EEEEEE",
            f"Q{r}",
            w=1.2,
            size=8,
            tc="white" if r == i else GRAY,
        )
        for c in range(T):
            if c > r:
                color, lab = "white", ""
            elif r == i:
                color, lab = KEY, f"S_3^({c})"
            else:
                color, lab = "#E8E8E8", ""
            cell(b, c, T - 1 - r, color, lab, size=8, alpha=0.9)
            if c > r:
                b.add_patch(
                    Rectangle(
                        (c, T - 1 - r), 1, 1, fill=False, edgecolor="#DDDDDD", lw=0.6
                    )
                )
    for c in range(T):
        cell(
            b,
            c,
            T + 0.3,
            KEY if c <= i else "#EEEEEE",
            f"K{c}",
            size=8,
            tc="white" if c <= i else GRAY,
        )
    b.annotate(
        "",
        (i + 0.95, T - 1 - i + 0.12),
        (0.05, T - 1 - i + 0.12),
        arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.2),
    )
    b.text(
        4.8, 4.2, "skipped:\nabove the\ndiagonal", fontsize=8, color=GRAY, ha="center"
    )
    b.set_title(
        "FlashAttention (causal): program i = 3 walks its row",
        fontsize=10,
        weight="bold",
    )
    b.text(
        T / 2 - 0.8,
        -0.6,
        "only one (Br, Bc) tile of S exists at a time, on the chip.\n"
        "Each program reads Q_i once and K_j, V_j for j ≤ i.",
        ha="center",
        va="top",
        fontsize=9,
        color=GOOD,
    )
    fig.suptitle(
        f"The score matrix S = QKᵀ/√d cut into T_r × T_c = {T} × {T} tiles of (B_r, B_c)",
        fontsize=11,
        y=0.98,
    )
    fig.tight_layout()
    save(fig, NB, "flash_tiling")


# --------------------------------------------------------------------- 14. flash step
def flash_step():
    Br, Bc, d = 4, 3, 2
    fig, ax = canvas(30, 13.5)
    text(
        ax,
        (15, 13.3),
        f"One inner step for query block i and key block j  (B_r = {Br}, B_c = {Bc}, d = {d})",
        size=11,
        weight="bold",
    )
    matrix(ax, (0.5, 7.6), Br, d, color=QUERY, label="Q_i", shape="(B_r, d)")
    symbol(ax, (3.3, 9.6), "@")
    matrix(ax, (4.2, 8.6), d, Bc, color=KEY, label="K_jᵀ", shape="(d, B_c)")
    symbol(ax, (8.0, 9.6), "=")
    matrix(
        ax,
        (8.8, 7.6),
        Br,
        Bc,
        color=HIGHLIGHT,
        label="S = Q_i K_jᵀ/√d",
        shape="(B_r, B_c), on chip",
    )
    arrow(ax, (12.1, 9.6), (14.2, 9.6), label="rowmax", label_offset=(0, 0.15))
    matrix(ax, (14.5, 7.6), Br, 1, color=GRAY, label="m_new", shape="(B_r,)")
    text(ax, (17.6, 11.2), "m_new = max(m, rowmax S)", size=8.5, ha="left")
    text(
        ax, (17.6, 10.5), "α = e^(m − m_new)  ≤ 1", size=8.5, ha="left", color=HIGHLIGHT
    )
    text(ax, (17.6, 9.8), "P̃ = e^(S − m_new)", size=8.5, ha="left")
    text(ax, (17.6, 9.1), "ℓ = α·ℓ + rowsum P̃", size=8.5, ha="left")
    # second row: O update
    matrix(ax, (0.5, 0.6), Br, d, color=OUTPUT, label="Õ_i (old)", shape="(B_r, d)")
    symbol(ax, (3.4, 2.6), "⊙α +")
    matrix(
        ax,
        (4.6, 0.6),
        Br,
        Bc,
        color=HIGHLIGHT,
        label="P̃",
        shape="(B_r, B_c)",
        alpha=0.6,
    )
    symbol(ax, (8.4, 2.6), "@")
    matrix(ax, (9.2, 1.1), Bc, d, color=VALUE, label="V_j", shape="(B_c, d)")
    symbol(ax, (12.2, 2.6), "=")
    matrix(ax, (13.0, 0.6), Br, d, color=OUTPUT, label="Õ_i (new)", shape="(B_r, d)")
    text(
        ax,
        (16.2, 3.6),
        "α scales each ROW of Õ: one factor per query",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (16.2, 2.8),
        "ℓ and Õ use the same α, so Õ / ℓ stays correct",
        size=8.5,
        ha="left",
        color=GOOD,
    )
    text(
        ax,
        (16.2, 2.0),
        "after the last j:  O_i = Õ_i / ℓ  (divide once)",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (16.2, 1.2),
        "nothing of size N × N is ever made",
        size=8.5,
        ha="left",
        color=GOOD,
    )
    save(fig, NB, "flash_step")


# --------------------------------------------------------------------- 15. flash trace
def flash_trace():
    s = np.array([1.0, 2.0, 4.0, 0.0])
    v = np.array([10.0, 20.0, 30.0, 40.0])
    m, ell, o = -math.inf, 0.0, 0.0
    steps = []
    for j in range(2):
        sj, vj = s[2 * j : 2 * j + 2], v[2 * j : 2 * j + 2]
        m_new = max(m, sj.max())
        a = math.exp(m - m_new) if m > -math.inf else 0.0
        p = np.exp(sj - m_new)
        ell = a * ell + p.sum()
        o = a * o + (p * vj).sum()
        steps.append((j, m, m_new, a, p, ell, o))
        m = m_new
    w = np.exp(s - s.max())
    exact = (w / w.sum() * v).sum()
    assert abs(o / ell - exact) < 1e-12
    fig, ax = canvas(26, 8.6)
    text(
        ax,
        (13, 8.4),
        "FlashAttention by hand: one query, 4 keys in 2 blocks, d = 1",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (2.0, 6.0),
        1,
        4,
        values=[[f"{x:g}" for x in s]],
        color=HIGHLIGHT,
        fontsize=10,
    )
    matrix(
        ax, (2.0, 4.8), 1, 4, values=[[f"{x:g}" for x in v]], color=VALUE, fontsize=10
    )
    text(ax, (1.7, 6.5), "scores s", size=9, ha="right")
    text(ax, (1.7, 5.3), "values v", size=9, ha="right")
    text(ax, (3.0, 7.35), "block 0", size=8.5)
    text(ax, (5.0, 7.35), "block 1", size=8.5)
    ax.plot([4, 4], [4.7, 7.1], color=TEXT, lw=1.5)
    x0 = 8.0
    for k, (j, mo, mn, a, p, el, oo) in enumerate(steps):
        y = 6.9 - k * 2.6
        text(
            ax,
            (x0, y),
            f"block {j}:  m = {'−∞' if mo == -math.inf else f'{mo:g}'} → {mn:g},   "
            f"α = {a:.4f},   P̃ = ({p[0]:.4f}, {p[1]:.4f})",
            size=9,
            ha="left",
        )
        text(ax, (x0, y - 0.7), f"ℓ = α·ℓ + ΣP̃ = {el:.4f}", size=9, ha="left")
        text(
            ax,
            (x0, y - 1.4),
            f"õ = α·õ + P̃·v = {oo:.4f}",
            size=9,
            ha="left",
            color=HIGHLIGHT if k == 1 else TEXT,
        )
    text(
        ax,
        (x0, 1.4),
        f"end:  o = õ / ℓ = {o:.4f} / {ell:.4f} = {o / ell:.4f}",
        size=10,
        ha="left",
        weight="bold",
    )
    text(
        ax,
        (x0, 0.6),
        f"exact softmax(s) · v = {exact:.4f}  ✓",
        size=10,
        ha="left",
        color=GOOD,
    )
    text(
        ax,
        (3.9, 3.6),
        "block 1 raises the max\nfrom 2 to 4: the old ℓ\nand õ shrink by e^(−2)",
        size=8.5,
        color=HIGHLIGHT,
    )
    save(fig, NB, "flash_trace")


# --------------------------------------------------------------------- 16. attention traffic
def attention_traffic():
    Ns = [1024, 4096, 16384, 65536]
    t = [kt.attention_hbm_elems(n, 64, 128) for n in Ns]
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    ax.loglog(
        Ns,
        [x["standard"] for x in t],
        "o-",
        color=HIGHLIGHT,
        label="standard: 4Nd + 4N²",
    )
    ax.loglog(
        Ns,
        [x["flash"] for x in t],
        "o-",
        color=KEY,
        label="flash, no L2: 2Nd + 2Nd·⌈N/B_r⌉",
    )
    ax.loglog(
        Ns, [x["flash_l2"] for x in t], "o-", color=GOOD, label="flash, K/V in L2: 4Nd"
    )
    for n, x in zip(Ns, t):
        ax.text(
            n,
            x["flash_l2"] / 2.6,
            f"×{x['standard'] / x['flash_l2']:.0f}",
            ha="center",
            fontsize=8,
            color=GOOD,
        )
        ax.text(
            n,
            x["flash"] * 1.7,
            f"×{x['standard'] / x['flash']:.1f}",
            ha="center",
            fontsize=8,
            color=KEY,
        )
    ax.set_xticks(Ns, [str(n) for n in Ns])
    ax.set_ylim(5e4, 1e11)
    ax.set_xlim(700, 95000)
    ax.set_xlabel("sequence length N")
    ax.set_ylabel("elements moved (one head, forward)")
    ax.set_title(
        "d = 64, B_r = 128: the two flash lines bound the real traffic", fontsize=10
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "attention_traffic")


# --------------------------------------------------------------------- 17. pipeline
def pipeline_schedule(n, lat, comp, stages, issue):
    """The same schedule as kt.pipeline_time, but returns the load and compute intervals."""
    load_start, compute_end, compute_start = [0.0] * n, [0.0] * n, [0.0] * n
    for j in range(n):
        slot_free = compute_end[j - stages] if j >= stages else 0.0
        producer_free = load_start[j - 1] + issue if j > 0 else 0.0
        load_start[j] = max(producer_free, slot_free)
        ready = load_start[j] + lat
        consumer_free = compute_end[j - 1] if j > 0 else 0.0
        compute_start[j] = max(ready, consumer_free)
        compute_end[j] = compute_start[j] + comp
    return load_start, compute_start, compute_end


def pipeline_timeline():
    n, lat, comp, issue = 16, 4.0, 1.0, 0.25
    choices = [1, 2, 5]
    fig, axes = plt.subplots(len(choices), 1, figsize=(13, 6.4), dpi=150, sharex=True)
    for ax, s in zip(axes, choices):
        ls, cs, ce = pipeline_schedule(n, lat, comp, s, issue)
        assert abs(ce[-1] - kt.pipeline_time(n, lat, comp, s, t_issue=issue)) < 1e-9
        for j in range(n):
            h = 1.0 / s
            ax.add_patch(
                Rectangle(
                    (ls[j], 1.1 + (j % s) * h),
                    lat,
                    h * 0.85,
                    facecolor=KEY,
                    alpha=0.85,
                    edgecolor="white",
                )
            )
            ax.add_patch(
                Rectangle(
                    (cs[j], 0.1),
                    comp,
                    0.7,
                    facecolor=OUTPUT,
                    alpha=0.85,
                    edgecolor="white",
                )
            )
            if s > 1 or j < 4:
                ax.text(
                    cs[j] + comp / 2,
                    0.45,
                    str(j),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                )
        ax.set_ylim(0, 2.2)
        ax.set_yticks(
            [0.45, 1.6],
            ["compute", f"loads\n({s} slot{'s' if s > 1 else ''})"],
            fontsize=8,
        )
        ax.set_title(
            f"num_stages = {s}: total {ce[-1]:.0f} units, Tensor Cores busy "
            f"{n * comp / ce[-1]:.0%}",
            fontsize=9.5,
            loc="left",
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlim(0, 82)
    axes[-1].set_xlabel(
        "time (load latency 4, compute 1 per tile, a new load every 0.25)"
    )
    fig.suptitle(
        "Pipelining: with more buffer slots, the next loads fly while the current tile computes",
        fontsize=11,
        y=0.99,
    )
    fig.tight_layout()
    save(fig, NB, "pipeline_timeline")


# --------------------------------------------------------------------- 18. lazy rescale
def lazy_rescale():
    # From the output of the 🔬 cell of Section 7 (solutions/12_gpu_kernels.ipynb).
    taus = ["0 (FA-2)", "1", "4", "8"]
    rescales = [12332, 2038, 0, 0]
    total = 61440
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    bars = ax.bar(
        taus,
        [r / total * 100 for r in rescales],
        color=[KEY, KEY, GOOD, GOOD],
        alpha=0.85,
    )
    for b, r in zip(bars, rescales):
        ax.text(
            b.get_x() + b.get_width() / 2,
            r / total * 100 + 0.6,
            f"{r:,} of {total:,}",
            ha="center",
            fontsize=8.5,
        )
    ax.set_ylim(0, 25)
    ax.set_xlabel("threshold τ")
    ax.set_ylabel("% of (row, key block) steps\nthat rescale")
    ax.set_title(
        "Lazy rescaling: same max error 3.6e-07 for every τ, far fewer rescales",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "lazy_rescale")


if __name__ == "__main__":
    thread_hierarchy()
    global_index()
    coalescing()
    strided_bandwidth()
    occupancy()
    softmax_fusion()
    online_softmax_trace()
    tiled_matmul()
    tile_intensity()
    grouped_order()
    l2_misses()
    pointer_tile()
    rmsnorm_rope_halves()
    flash_tiling()
    flash_step()
    flash_trace()
    attention_traffic()
    pipeline_timeline()
    lazy_rescale()
