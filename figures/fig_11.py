"""Figures of notebook 11 (accelerators). Run: .venv/bin/python figures/fig_11.py

Measured numbers are copied from the outputs of solutions/11_accelerators.ipynb (the
comment above each list says which cell). Device numbers come from llmlab.roofline.
Every other number is computed here, with the same code as the notebook.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from draw import (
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from llmlab import roofline as rl  # noqa: E402

NB = "11"
GREEN = "#2E7D32"
P_BF16, BW = rl.L40.peak_flops["bf16"], rl.L40.mem_bw
RIDGE = rl.L40.ridge("bf16")  # 209.5
CPU_RIDGE = (
    7.2  # the measured ridge of the CPU in the solution run (cell "ridge points")
)


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------- 1. hierarchy
def memory_hierarchy():
    """Capacity of each level of the L40 and of one Trainium2 chip, on a log scale."""
    l40 = [
        ("registers\n142 SMs × 256 KB", 142 * 256e3),
        ("L1 / shared memory\n142 SMs × 128 KB", 142 * 128e3),
        ("L2 cache\n96 MB", 96e6),
        ("main memory, GDDR6\n48 GB", 48e9),
    ]
    trn = [
        ("PSUM\n8 cores × 2 MiB", 8 * 2 * 2**20),
        ("SBUF (scratchpad)\n8 cores × 28 MiB", 8 * 28 * 2**20),
        ("main memory, HBM\n96 GiB", 96 * 2**30),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), dpi=150)
    for ax, levels, name, bw, colors in [
        (axes[0], l40, "NVIDIA L40", "864 GB/s", [OUTPUT, QUERY, KEY, WEIGHT]),
        (axes[1], trn, "AWS Trainium2 (one chip)", "2.9 TB/s", [OUTPUT, QUERY, WEIGHT]),
    ]:
        y = np.arange(len(levels))
        sizes = [s for _, s in levels]
        ax.barh(y, sizes, color=colors, alpha=0.85)
        ax.set_xscale("log")
        ax.set_xlim(1e6, 1e12)
        ax.set_yticks(y, [n for n, _ in levels], fontsize=8.5)
        ax.invert_yaxis()
        for yi, s in zip(y, sizes):
            label = f"{s / 1e9:.0f} GB" if s > 1e9 else f"{s / 1e6:.0f} MB"
            ax.text(s * 1.3, yi, label, va="center", fontsize=8.5)
        ax.set_xlabel("total capacity on the device (bytes, log scale)", fontsize=9)
        ax.set_title(f"{name}: main memory at β = {bw}", fontsize=10.5, weight="bold")
        _clean(ax)
    fig.suptitle(
        "Top: on the chip, next to the compute units. Bottom: main memory, "
        "hundreds of times larger, and the slow link",
        fontsize=11,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "memory_hierarchy")


# --------------------------------------------------------------------- 2. cache plot
def cache_bandwidth():
    """The measured read bandwidth of the CPU against the working set (solution cell 6)."""
    sizes_kib = [16, 64, 256, 1024, 4096, 16384, 65536, 262144]
    gbs = [303.2, 172.5, 169.5, 152.1, 147.0, 102.2, 31.8, 30.5]
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    x = [k * 1024 for k in sizes_kib]
    ax.axvspan(1e4, 128 * 1024, color=OUTPUT, alpha=0.10)
    ax.axvspan(128 * 1024, 16 * 2**20, color=QUERY, alpha=0.10)
    ax.axvspan(16 * 2**20, 4e8, color=WEIGHT, alpha=0.10)
    ax.semilogx(x, gbs, "o-", color=TEXT)
    for xi, g in zip(x, gbs):
        ax.text(xi, g + 12, f"{g:.0f}", ha="center", fontsize=8)
    ax.text(3e4, 15, "fits in L1\n(128 KiB)", fontsize=8.5, color=OUTPUT, ha="center")
    ax.text(1.5e6, 15, "fits in L2 (16 MiB)", fontsize=8.5, color=QUERY, ha="center")
    ax.text(1.0e8, 75, "from main\nmemory", fontsize=8.5, color=WEIGHT, ha="center")
    ax.set_xlim(1e4, 4e8)
    ax.set_ylim(0, 340)
    ax.set_xlabel(
        "working set (bytes): the size of the vector that the CPU reads again and again"
    )
    ax.set_ylabel("read bandwidth (GB/s)")
    ax.set_title(
        "The same 256 MiB of reads: 9.9× faster when the vector stays in the caches",
        fontsize=10,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "cache_bandwidth")


# --------------------------------------------------------------------- 3. overlap
def two_jobs_overlap():
    """Compute and memory run at the same time: t = max, worked for two L40 BF16 matmuls."""
    cases = [
        ("x (1, 4096) @ W (4096, 4096)\na matrix-vector product", 1),
        ("A (4096, 4096) @ B (4096, 4096)\na large square matmul", 4096),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 3.9), dpi=150)
    for ax, (name, M) in zip(axes, cases):
        flops, nbytes = rl.matmul_cost(M, 4096, 4096, 2)
        tc, tm = flops / P_BF16 * 1e6, nbytes / BW * 1e6
        ax.barh(1, tc, color=OUTPUT, alpha=0.85, height=0.6)
        ax.barh(0, tm, color=KEY, alpha=0.85, height=0.6)
        top = max(tc, tm)
        ax.text(
            tc + top * 0.01,
            1,
            f"F / P = {flops / 1e9:.2f} GFLOP / 181 TFLOP/s = {tc:.2f} µs",
            va="center",
            fontsize=8.5,
        )
        ax.text(
            tm + top * 0.01,
            0,
            f"Q / β = {nbytes / 1e6:.1f} MB / 864 GB/s = {tm:.1f} µs",
            va="center",
            fontsize=8.5,
        )
        ax.axvline(top, color=HIGHLIGHT, ls="--")
        slow = "memory" if tm > tc else "compute"
        ax.text(
            top,
            1.65,
            f"t_min = {top:.1f} µs ({slow}-bound)",
            color=HIGHLIGHT,
            ha="right",
            fontsize=9,
        )
        ax.set_yticks([1, 0], ["compute", "memory"])
        ax.set_xlim(0, top * 1.75)
        ax.set_ylim(-0.5, 1.9)
        ax.set_title(name, fontsize=9.5, loc="left")
        ax.set_xlabel("µs on the L40, BF16", fontsize=8.5)
        _clean(ax)
    fig.suptitle(
        "The two jobs run at the same time, so the slower one sets the time",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "two_jobs_overlap")


# --------------------------------------------------------------------- 4. matmul cost
def matmul_cost_grid():
    """A (2, 3) @ B (3, 4) = C (2, 4): count the FLOPs and the bytes by hand."""
    fig, ax = canvas(21, 7.2)
    text(
        ax,
        (10.5, 7.0),
        "Counting a matmul: M = 2, K = 3, N = 4",
        size=11.5,
        weight="bold",
    )
    hl = HIGHLIGHT
    a_colors = [[QUERY] * 3, [hl] * 3]
    matrix(
        ax,
        (0.5, 3.0),
        2,
        3,
        color=QUERY,
        cell_colors=a_colors,
        label="A",
        shape="(M, K) = (2, 3)",
    )
    symbol(ax, (4.3, 4.0), "@")
    b_colors = [[KEY, KEY, hl, KEY] for _ in range(3)]
    matrix(
        ax,
        (5.2, 2.5),
        3,
        4,
        color=KEY,
        cell_colors=b_colors,
        label="B",
        shape="(K, N) = (3, 4)",
    )
    symbol(ax, (10.0, 4.0), "=")
    c_colors = [[OUTPUT] * 4, [OUTPUT, OUTPUT, hl, OUTPUT]]
    matrix(
        ax,
        (10.9, 3.0),
        2,
        4,
        color=OUTPUT,
        cell_colors=c_colors,
        label="C",
        shape="(M, N) = (2, 4)",
    )
    text(
        ax,
        (15.6, 5.2),
        "one red element of C = a row of A · a column of B\n"
        "= K = 3 multiply-adds = 6 FLOPs",
        size=9,
        ha="left",
        color=hl,
    )
    text(
        ax,
        (15.6, 3.6),
        "FLOPs:  F = 2·M·N·K = 2·2·4·3 = 48\n(8 elements of C × 6 FLOPs)",
        size=9,
        ha="left",
    )
    text(
        ax,
        (15.6, 1.9),
        "bytes:  Q = b·(MK + KN + MN)\n= b·(6 + 12 + 8) = 26 b\n= 104 bytes in FP32",
        size=9,
        ha="left",
    )
    text(
        ax,
        (6.5, 0.9),
        "I = 48 / 104 ≈ 0.46 FLOP/byte: a tiny matmul is memory-bound. "
        "F grows like n³, Q like n², so a large one is not.",
        size=9,
        color=GREEN,
    )
    save(fig, NB, "matmul_cost_grid")


# --------------------------------------------------------------------- 5. roofline anatomy
def roofline_anatomy():
    """The L40 BF16 roofline, its two regions, and five ops placed by their intensity."""
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    i = np.logspace(-1, 4, 300)
    roof = np.minimum(P_BF16, i * BW)
    ax.loglog(i, roof / 1e12, color=TEXT, lw=2)
    ax.axvspan(0.1, RIDGE, color=KEY, alpha=0.10)
    ax.axvspan(RIDGE, 1e4, color=OUTPUT, alpha=0.10)
    ax.axvline(RIDGE, color="#777", ls=":")
    ax.text(
        RIDGE * 1.08, 0.13, f"ridge I* = P/β\n= {RIDGE:.0f} FLOP/byte", fontsize=8.5
    )
    ax.text(
        0.15,
        250,
        "memory-bound: the speed is I·β\n(slope 1: double I, double the speed)",
        fontsize=8.5,
        color=KEY,
    )
    ax.text(
        1200,
        250,
        "compute-bound:\nflat roof P = 181 TFLOP/s",
        fontsize=8.5,
        color=OUTPUT,
    )
    ops = [
        (
            "matrix-vector\n(1, 4096) @ (4096, 4096)",
            rl.intensity(*rl.matmul_cost(1, 4096, 4096, 2)),
        ),
        ("GELU", 10 / (2 * 2)),
        ("attention scores\nd_k = 64", 2 * 25.60),
        ("QKV linear\n16384 tokens", 2 * 366.81),
    ]
    offsets = [(8, -30), (-40, 10), (-34, 10), (6, -36)]
    for (name, intensity), off in zip(ops, offsets):
        y = min(P_BF16, intensity * BW) / 1e12
        ax.plot(intensity, y, "o", color=HIGHLIGHT)
        ax.annotate(
            f"{name}\nI = {intensity:.1f}",
            (intensity, y),
            textcoords="offset points",
            xytext=off,
            fontsize=7.5,
        )
    ax.set_xlim(0.1, 1e4)
    ax.set_ylim(0.08, 800)
    ax.set_xlabel("arithmetic intensity I = F / Q  (FLOP/byte, BF16)")
    ax.set_ylabel("attainable TFLOP/s = min(P, I·β)")
    ax.set_title(
        "The roofline of the L40 in BF16: where an op sits tells you what limits it",
        fontsize=10,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "roofline_anatomy")


# --------------------------------------------------------------------- 6. intensity growth
def intensity_growth():
    """I of a square matmul grows with n; I of a linear layer grows with the batch M only."""
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
    n = np.logspace(0, 4, 200)
    square = [rl.intensity(*rl.matmul_cost(v, v, v, 2)) for v in n]
    thin = [rl.intensity(*rl.matmul_cost(v, 4096, 4096, 2)) for v in n]
    ax.loglog(n, square, color=QUERY, lw=2, label="square: n × n @ n × n   (I = n/3)")
    ax.loglog(
        n,
        thin,
        color=WEIGHT,
        lw=2,
        label="linear layer: x (M, 4096) @ W (4096, 4096)   (I ≈ M)",
    )
    ax.axhline(RIDGE, color=HIGHLIGHT, ls="--")
    ax.text(
        1.2, RIDGE * 1.15, f"L40 BF16 ridge {RIDGE:.0f}", color=HIGHLIGHT, fontsize=8.5
    )
    ax.plot(234, rl.intensity(*rl.matmul_cost(234, 4096, 4096, 2)), "o", color=WEIGHT)
    ax.annotate(
        "M = 234: the critical batch\n(Exercise 3)",
        (234, RIDGE),
        xytext=(8, 260),
        textcoords="data",
        fontsize=8.5,
        arrowprops=dict(arrowstyle="-|>", color=WEIGHT),
    )
    ax.plot(629, RIDGE, "o", color=QUERY)
    ax.annotate(
        "n ≈ 630",
        (629, RIDGE),
        xytext=(1500, 60),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="-|>", color=QUERY),
    )
    ax.text(
        1200,
        12,
        "the linear layer flattens\nnear I = 2KN/(b(K+N)) = 2048",
        fontsize=8,
        color=WEIGHT,
    )
    ax.set_xlabel("n (square) or batch M (linear layer)")
    ax.set_ylabel("FLOP/byte, BF16")
    ax.set_ylim(0.3, 5000)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title(
        "Each value is reused n times (square) or M times (linear): reuse is intensity",
        fontsize=10,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "intensity_growth")


# --------------------------------------------------------------------- 7. weight reuse
def weight_reuse():
    """In x (M, K) @ W (K, N), W moves once for any M: the bytes hardly change when M grows."""
    fig, ax = canvas(24, 10)
    text(
        ax,
        (12, 9.7),
        "A linear layer: the weight moves once, however many tokens use it",
        size=11.5,
        weight="bold",
    )
    for col, M in enumerate([1, 4]):
        x0 = 0.5 + col * 12
        matrix(
            ax,
            (x0, 6.0 - M + 1),
            M,
            1,
            color=QUERY,
            label=f"x, M = {M}",
            shape="(M, K)",
        )
        symbol(ax, (x0 + 1.8, 4.5), "@")
        matrix(ax, (x0 + 2.6, 2.0), 5, 5, color=WEIGHT, label="W", shape="(K, N)")
        symbol(ax, (x0 + 8.3, 4.5), "=")
        matrix(
            ax, (x0 + 9.0, 6.0 - M + 1), M, 2, color=OUTPUT, label="y", shape="(M, N)"
        )
    for col, M in enumerate([1, 64]):
        flops, nbytes = rl.matmul_cost(M, 4096, 4096, 2)
        share = 4096 * 4096 / (M * 4096 + 4096 * 4096 + M * 4096)
        t = nbytes / BW * 1e6
        text(
            ax,
            (6 + col * 12, 0.6),
            f"real sizes K = N = 4096, M = {M}: W is {share:.2%} of the bytes\n"
            f"I = {flops / nbytes:.0f} FLOP/byte, L40 time {t:.1f} µs (memory-bound)",
            size=8.5,
            color=GREEN if col else TEXT,
        )
    text(
        ax,
        (18, 8.5),
        "4 tokens: 4× the FLOPs, almost the same bytes",
        size=9,
        color=GREEN,
    )
    save(fig, NB, "weight_reuse")


# --------------------------------------------------------------------- 8. same op, two chips
def same_op_two_chips():
    """The intensities of the six profiled ops, against the ridge of the CPU and of the L40."""
    # I fp32 from the profiler cell of the solution (cell 22); BF16 halves the bytes.
    ops = ["residual add", "softmax", "layer norm", "gelu", "attn scores", "qkv linear"]
    i32 = [0.08, 0.62, 1.00, 1.25, 25.60, 366.81]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), dpi=150, sharex=True)
    for ax, mult, ridge, name in [
        (axes[0], 1, CPU_RIDGE, "this CPU, FP32 (measured ridge 7.2)"),
        (axes[1], 2, RIDGE, "L40, BF16 (ridge 210)"),
    ]:
        vals = [v * mult for v in i32]
        ax.axvspan(0.03, ridge, color=KEY, alpha=0.12)
        ax.axvspan(ridge, 3000, color=OUTPUT, alpha=0.12)
        ax.axvline(ridge, color=TEXT, ls=":")
        for op, v in zip(ops, vals):
            color = HIGHLIGHT if op == "attn scores" else TEXT
            ax.plot(v, 0, "o", color=color, ms=7)
            level = {"softmax": 0, "layer norm": 1, "gelu": 2}.get(op, 0)
            ax.text(
                v,
                0.2 + 0.38 * level,
                f"{op}\n{v:.3g}",
                ha="center",
                fontsize=7.5,
                color=color,
            )
        ax.set_xscale("log")
        ax.set_xlim(0.03, 3000)
        ax.set_ylim(-0.5, 1.5)
        ax.set_yticks([])
        ax.text(0.035, -0.35, "memory-bound", color=KEY, fontsize=8.5)
        ax.text(2800, -0.35, "compute-bound", color=OUTPUT, fontsize=8.5, ha="right")
        ax.set_title(name, fontsize=9.5, loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[1].set_xlabel("arithmetic intensity (FLOP/byte)")
    fig.suptitle(
        "The attention scores cross the line: compute-bound on the CPU, memory-bound on the L40",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "same_op_two_chips")


# --------------------------------------------------------------------- 9. profile
def profile_fractions():
    """% of the peak FLOP/s and % of the peak bandwidth that each op reached (solution cell 22)."""
    ops = ["qkv linear", "attn scores", "softmax", "layer norm", "gelu", "residual add"]
    flop_pct = [57.1, 46.9, 2.1, 3.2, 4.7, 0.6]
    bw_pct = [1.1, 13.2, 24.2, 23.1, 26.8, 49.4]
    y = np.arange(len(ops))
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    ax.barh(y - 0.2, flop_pct, 0.38, color=OUTPUT, label="% of peak FLOP/s")
    ax.barh(y + 0.2, bw_pct, 0.38, color=KEY, label="% of peak GB/s")
    for yi, f, b in zip(y, flop_pct, bw_pct):
        ax.text(f + 0.8, yi - 0.2, f"{f:.1f}", va="center", fontsize=7.5)
        ax.text(b + 0.8, yi + 0.2, f"{b:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(y, ops)
    ax.invert_yaxis()
    ax.set_xlim(0, 70)
    ax.axhline(1.5, color="#999", lw=0.8)
    ax.text(68, 0.5, "predicted\ncompute-bound", ha="right", fontsize=8, color=OUTPUT)
    ax.text(68, 3.5, "predicted\nmemory-bound", ha="right", fontsize=8, color=KEY)
    ax.set_xlabel("% of the measured peak of this CPU")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(
        "Each op uses the resource that the roofline predicted, and not the other",
        fontsize=10,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "profile_fractions")


# --------------------------------------------------------------------- 10. decode batch
def decode_batch():
    """SmolLM2-135M, one decode step on the CPU (solution cell 32)."""
    batch = [1, 4, 16, 64]
    measured = [50.0, 58.8, 84.0, 177.2]
    roof = [22.0, 22.0, 24.4, 97.6]
    tokens = [20, 68, 191, 361]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    x = np.arange(4)
    axes[0].bar(x - 0.2, measured, 0.38, color=QUERY, label="measured")
    axes[0].bar(x + 0.2, roof, 0.38, color=MASKED, edgecolor="#777", label="roofline")
    for xi, m in zip(x, measured):
        axes[0].text(xi - 0.2, m + 3, f"{m:.0f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, [f"batch {b}" for b in batch])
    axes[0].set_ylabel("ms per decode step")
    axes[0].set_title("16× the tokens (batch 1 → 16): 1.7× the time", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[1].plot(batch, tokens, "o-", color=GREEN)
    for b, t in zip(batch, tokens):
        axes[1].text(b, t + 15, f"{t}", ha="center", fontsize=8)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(batch, [str(b) for b in batch])
    axes[1].set_xlabel("batch (sequences decoded together)")
    axes[1].set_ylabel("tokens/s")
    axes[1].set_ylim(0, 420)
    axes[1].set_title(
        "The weights are read once per step, for all sequences", fontsize=10
    )
    for ax in axes:
        _clean(ax)
    fig.tight_layout()
    save(fig, NB, "decode_batch")


# --------------------------------------------------------------------- 11. fusion
def fusion_traffic():
    """Eager runs one kernel per op with a round trip to memory; a fused kernel does one."""
    fig, ax = canvas(24, 10.5)
    text(
        ax,
        (12, 10.2),
        "y = ((x · 1.01 + 0.01) · 1.01): three ops, eager and fused",
        size=11.5,
        weight="bold",
    )
    for row, (name, y0) in enumerate(
        [("eager: 3 kernels", 5.6), ("fused: 1 kernel", 0.6)]
    ):
        text(
            ax,
            (0.2, y0 + 3.6),
            name,
            size=10,
            ha="left",
            weight="bold",
            color=HIGHLIGHT if row == 0 else GREEN,
        )
        box(
            ax,
            (2.0, y0),
            21.5,
            1.1,
            "main memory (DRAM)",
            color="#F3E9DF",
            edge=WEIGHT,
            size=9,
        )
        text(ax, (0.9, y0 + 2.6), "chip", size=9, color="#555")
        text(ax, (0.9, y0 + 0.55), "DRAM", size=9, color="#555")
    # eager
    tensors = ["x", "t1", "t2", "y"]
    ops = ["× 1.01", "+ 0.01", "× 1.01"]
    for k in range(3):
        x0 = 3.0 + k * 6.8
        box(
            ax,
            (x0, 8.0),
            3.4,
            1.0,
            ops[k],
            color=OUTPUT,
            edge=OUTPUT,
            size=9,
            text_color="white",
        )
        arrow(
            ax,
            (x0 + 0.5, 6.7),
            (x0 + 0.5, 8.0),
            color=KEY,
            label=f"read {tensors[k]}",
            label_offset=(-0.9, -0.1),
        )
        arrow(
            ax,
            (x0 + 2.9, 8.0),
            (x0 + 2.9, 6.7),
            color=VALUE,
            label=f"write {tensors[k + 1]}",
            label_offset=(1.0, -0.1),
        )
    text(
        ax,
        (12.7, 5.15),
        "6 n values move (2 per op): 2kn for k ops",
        size=9,
        color=HIGHLIGHT,
    )
    # fused
    box(
        ax,
        (5.5, 3.0),
        13.0,
        1.0,
        "× 1.01   →   + 0.01   →   × 1.01     (in registers)",
        color=OUTPUT,
        edge=OUTPUT,
        size=9,
        text_color="white",
    )
    arrow(
        ax, (6.0, 1.7), (6.0, 3.0), color=KEY, label="read x", label_offset=(-0.9, -0.1)
    )
    arrow(
        ax,
        (18.0, 3.0),
        (18.0, 1.7),
        color=VALUE,
        label="write y",
        label_offset=(0.9, -0.1),
    )
    text(
        ax,
        (12.7, 0.15),
        "2 n values move for any k: the same FLOPs, k times the intensity",
        size=9,
        color=GREEN,
    )
    save(fig, NB, "fusion_traffic")


# --------------------------------------------------------------------- 12. bit layouts
def float_bits():
    """Sign, exponent and mantissa bits of each format of Section 5."""
    formats = [
        ("FP32", 8, 23, "range 3.4e38, ε = 1.2e-7"),
        ("BF16", 8, 7, "same range as FP32, ε = 7.8e-3"),
        ("FP16", 5, 10, "max 65504, ε = 9.8e-4"),
        ("FP8 E5M2", 5, 2, "max 57344, ε = 0.25"),
        ("FP8 E4M3", 4, 3, "max 448, ε = 0.125"),
        ("FP4 E2M1", 2, 1, "max 6, ε = 0.5"),
    ]
    w = 0.5
    fig, ax = canvas(28, 9.5)
    text(
        ax,
        (14, 9.3),
        "Exponent bits buy range, mantissa bits buy precision",
        size=11.5,
        weight="bold",
    )
    for r, (name, e, m, note) in enumerate(formats):
        y = 7.6 - r * 1.3
        text(ax, (2.6, y + 0.25), name, size=9.5, ha="right", weight="bold")
        cells = ["S"] + ["E"] * e + ["M"] * m
        colors = {"S": HIGHLIGHT, "E": QUERY, "M": VALUE}
        for c, kind in enumerate(cells):
            ax.add_patch(
                plt.Rectangle(
                    (3.0 + c * w, y),
                    w,
                    0.55,
                    facecolor=colors[kind],
                    edgecolor="white",
                    alpha=0.85,
                )
            )
        end = 3.0 + len(cells) * w
        text(
            ax,
            (end + 0.3, y + 0.25),
            f"1 + {e} + {m} = {1 + e + m} bits   {note}",
            size=8.5,
            ha="left",
        )
    for k, (lab, col) in enumerate(
        [
            ("sign", HIGHLIGHT),
            ("exponent E (range)", QUERY),
            ("mantissa M (precision)", VALUE),
        ]
    ):
        ax.add_patch(plt.Rectangle((4 + k * 7, 0.2), 0.5, 0.4, color=col, alpha=0.85))
        text(ax, (4.7 + k * 7, 0.4), lab, size=9, ha="left")
    save(fig, NB, "float_bits")


# --------------------------------------------------------------------- 13. FP4 grid
def fp4_grid():
    """The 8 magnitudes of FP4 E2M1: the step doubles in each binade. Three worked roundings."""
    grid = sorted(set(rl.to_format(torch.linspace(0, 7, 701), "e2m1").tolist()))
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    ax.axhline(0, color="#999", lw=1)
    for v in grid:
        ax.plot(v, 0, "o", color=QUERY, ms=9)
        ax.text(v, 0.12, f"{v:g}", ha="center", fontsize=9)
    spans = [
        (0, 1, "subnormal\nstep 0.5"),
        (1, 2, "[1, 2)\nstep 0.5"),
        (2, 4, "[2, 4)\nstep 1"),
        (4, 6.6, "[4, 8)\nstep 2"),
    ]
    for a, b, lab in spans:
        ax.plot([a + 0.03, b - 0.03], [-0.28, -0.28], color=OUTPUT, lw=2)
        ax.text(
            (a + b) / 2, -0.33, lab, ha="center", va="top", fontsize=8, color=OUTPUT
        )
    examples = [(0.3, "0.3 → 0.5"), (2.6, "2.6 → 3"), (5.0, "5 → 4 (tie: even)")]
    for v, lab in examples:
        q = rl.to_format(torch.tensor([v]), "e2m1").item()
        ax.annotate(
            "",
            xy=(q, 0.05),
            xytext=(v, 0.55),
            arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT),
        )
        ax.plot(v, 0.55, "x", color=HIGHLIGHT)
        ax.text(v, 0.62, lab, ha="center", fontsize=8.5, color=HIGHLIGHT)
    ax.text(
        6.0, 0.3, "6 = max\n(saturate above)", ha="center", fontsize=8, color="#555"
    )
    ax.set_xlim(-0.3, 6.8)
    ax.set_ylim(-0.8, 0.85)
    ax.axis("off")
    ax.set_title(
        "FP4 E2M1: round x to a multiple of the step 2^(e−y) of its binade",
        fontsize=10.5,
    )
    fig.tight_layout()
    save(fig, NB, "fp4_grid")


# --------------------------------------------------------------------- 14. range vs precision
def range_precision():
    """FP16 underflow of small gradients, and the lost updates of BF16."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    ax = axes[0]
    grads = torch.tensor([1e-3, 1e-5, 1e-7, 1e-8, 1e-9])
    fp16 = grads.to(torch.float16).float()
    ax.axvspan(1e-10, 2.0**-24, color=HIGHLIGHT, alpha=0.12)
    ax.axvspan(2.0**-24, torch.finfo(torch.float16).tiny, color=KEY, alpha=0.12)
    ax.axvline(2.0**-24, color=HIGHLIGHT, ls=":")
    ax.text(1.5e-10, 1.35, "FP16 → 0\n(below 2⁻²⁴)", fontsize=8, color=HIGHLIGHT)
    ax.text(3e-7, 1.35, "FP16 subnormals:\nfew digits", fontsize=8, color=KEY)
    for g, h in zip(grads.tolist(), fp16.tolist()):
        ax.plot(g, 1, "o", color=TEXT)
        ax.plot(g, 0.4, "s", color=VALUE)
        ax.text(
            g * 1.6,
            0.4,
            f"{h:.2g}" if h else "0",
            ha="left",
            va="center",
            fontsize=8,
            color=HIGHLIGHT if h == 0 else TEXT,
        )
    ax.set_xscale("log")
    ax.set_xlim(1e-10, 1e-2)
    ax.set_ylim(0.1, 1.8)
    ax.set_yticks([1, 0.4], ["gradient", "as FP16"])
    ax.set_title(
        "Range: FP16 drops the smallest gradients (BF16 keeps all)", fontsize=10
    )
    ax.set_xlabel("magnitude")
    _clean(ax)
    ax = axes[1]
    for name, dtype, color in [
        ("fp32", torch.float32, TEXT),
        ("fp16", torch.float16, KEY),
        ("bf16", torch.bfloat16, QUERY),
    ]:
        w, u, path = (
            torch.tensor(1.0, dtype=dtype),
            torch.tensor(1e-3, dtype=dtype),
            [1.0],
        )
        for _ in range(1000):
            w = w + u
            path.append(w.item())
        ax.plot(path, color=color, label=f"{name}: ends at {path[-1]:.4f}")
    ax.set_xlabel("number of updates of +0.001")
    ax.set_ylabel("weight")
    ax.set_title("Precision: in BF16, 1 + 0.001 rounds back to 1", fontsize=10)
    ax.text(
        420,
        1.05,
        "BF16 step at 1 is 2⁻⁷ = 0.0078:\n0.001 < half a step",
        fontsize=8,
        color=QUERY,
    )
    ax.legend(fontsize=8)
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "range_precision")


# --------------------------------------------------------------------- 15. block scales
def block_scales():
    """One outlier: a tensor scale crushes all values; MX block scales crush only one block.

    Drawn with blocks of 8 values (the real MX block is 32) so that the numbers fit.
    """
    vals = torch.tensor(
        [
            [
                0.31,
                -0.72,
                1.05,
                0.12,
                -0.48,
                0.9,
                -1.3,
                0.6,
                0.4,
                -0.25,
                20.0,
                0.8,
                -0.66,
                0.15,
                1.1,
                -0.9,
            ]
        ]
    )
    per_tensor = rl.per_tensor_quantize(vals, "e2m1")
    mx = rl.mx_quantize(vals, "e2m1", block=8)
    fig, ax = canvas(22, 9.5)
    text(
        ax,
        (11, 9.3),
        "FP4 with one outlier (20.0): a tensor scale against a scale per block of 8",
        size=11,
        weight="bold",
    )
    rows = [
        ("original x", vals, QUERY),
        ("FP4, one scale\nfor the tensor", per_tensor, HIGHLIGHT),
        ("MXFP4, one scale\nfor each block", mx, VALUE),
    ]
    for r, (name, t, color) in enumerate(rows):
        y = 6.6 - r * 2.4
        values = [[f"{v + 0.0:.2g}" for v in t[0].tolist()]]  # + 0.0 prints -0 as 0
        cell_colors = [[MASKED if (v == 0 and r) else color for v in t[0].tolist()]]
        matrix(ax, (5.0, y), 1, 16, values=values, cell_colors=cell_colors, fontsize=7)
        text(ax, (4.6, y + 0.5), name, size=8.5, ha="right")
    ax.plot([13, 13], [1.6, 7.9], color=TEXT, lw=2)
    text(ax, (9, 8.2), "block 1: X = 2⁻² = 0.25", size=8.5, color=GREEN)
    text(ax, (17, 8.2), "block 2: X = 2⁴ / 4 = 4", size=8.5, color=GREEN)
    n_zero = int((per_tensor == 0).sum())
    text(
        ax,
        (11, 0.9),
        f"tensor scale 6/20: {n_zero} of 16 values become 0.   "
        "Block scales: block 1 is kept; only block 2 pays for the outlier.",
        size=9,
    )
    save(fig, NB, "block_scales")
    return per_tensor, mx


# --------------------------------------------------------------------- 16. scale rules
def scale_rules():
    """A block with amax 3.1: the FP4 grid that each scale rule gives (NVIDIA 2025, App. B.4)."""
    amax = 3.1
    fp4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    two_blocks = torch.zeros(1, 32)
    two_blocks[0, 0], two_blocks[0, 16] = (
        amax,
        10.0,
    )  # another block sets the tensor amax
    s_enc = 6 * 448 / 10.0
    nv_scale = (
        torch.tensor(amax / 6 * s_enc).to(torch.float8_e4m3fn).float().item() / s_enc
    )
    rules = [
        ("MX, OCP rule: X = 2¹/4 = 0.5", 0.5, HIGHLIGHT),
        ("MX, scale rounded up: X = 1", 1.0, KEY),
        (f"NVFP4 (tensor amax 10):\nscale = {nv_scale:.3f}", nv_scale, VALUE),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 4.6), dpi=150, sharex=True)
    for ax, (name, X, color) in zip(axes, rules):
        grid = fp4 * X
        ax.plot(grid, np.zeros_like(grid), "o", color=color, ms=8)
        q = float(fp4[np.argmin(abs(fp4 - amax / X))] * X)
        ax.axvline(amax, color=TEXT, ls=":")
        ax.plot(q, 0, "*", color=TEXT, ms=13)
        ax.text(
            6.25, 0, f"{name}\n3.1 → {q:.2f}", va="center", fontsize=8.5, color=color
        )
        ax.axvspan(0, amax, color="#EEE", zorder=0)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].text(amax - 0.05, 0.3, "block amax 3.1", fontsize=8, ha="right")
    axes[1].text(
        4.8, 0.22, "4 and 6 are never used", fontsize=8, color=KEY, ha="center"
    )
    axes[-1].set_xlabel("value (the gray band is where the values of the block live)")
    axes[-1].set_xlim(0, 6.2)
    fig.suptitle(
        "FP4 grid points X·{0, 0.5, 1, 1.5, 2, 3, 4, 6} for one block, under three scale rules",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "scale_rules")
    return nv_scale


# --------------------------------------------------------------------- 17. results
def quant_results():
    """Relative error (cell 67) and perplexity of SmolLM2-135M (cell 69) for each format."""
    names = [
        "bf16",
        "fp16",
        "fp8 e4m3",
        "fp8 e5m2",
        "MXFP8",
        "MXFP8 ceil",
        "fp4 tensor",
        "MXFP4",
        "MXFP4 ceil",
        "NVFP4",
    ]
    bits = [16, 16, 8, 8, 8.25, 8.25, 4, 4.25, 4.25, 4.5]
    err_g = [
        0.0017,
        0.0002,
        0.0265,
        0.0525,
        0.0292,
        0.0266,
        0.1301,
        0.1147,
        0.1156,
        0.0953,
    ]
    err_o = [
        0.0015,
        0.0002,
        0.0248,
        0.0492,
        0.0309,
        0.0287,
        0.9315,
        0.1083,
        0.1092,
        0.0892,
    ]
    ppl = [31.25, 31.25, 31.41, 34.07, 32.16, 31.84, 47054.41, 49.44, 48.71, 37.53]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=150)
    y = np.arange(len(names))
    labels = [f"{n} ({b:g} bits)" for n, b in zip(names, bits)]
    ax = axes[0]
    ax.barh(y - 0.2, err_g, 0.38, color=QUERY, label="Gaussian matrix")
    ax.barh(y + 0.2, err_o, 0.38, color=HIGHLIGHT, label="same, with one outlier 200")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 2)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("relative RMS error ‖x − x̂‖ / ‖x‖")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Quantization error of a 256 × 1024 matrix", fontsize=10)
    ax = axes[1]
    colors = [
        HIGHLIGHT if p > 1000 else (VALUE if b < 5 else QUERY)
        for p, b in zip(ppl, bits)
    ]
    ax.barh(y, ppl, color=colors)
    ax.set_xscale("log")
    ax.set_xlim(20, 2e5)
    ax.axvline(31.25, color=TEXT, ls=":")
    for yi, p in zip(y, ppl):
        ax.text(p * 1.08, yi, f"{p:.2f}", va="center", fontsize=8)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("perplexity (FP32: 31.25, dotted line)")
    ax.set_title("SmolLM2-135M with quantized linear weights", fontsize=10)
    for a in axes:
        _clean(a)
    fig.tight_layout()
    save(fig, NB, "quant_results")


if __name__ == "__main__":
    memory_hierarchy()
    cache_bandwidth()
    two_jobs_overlap()
    matmul_cost_grid()
    roofline_anatomy()
    intensity_growth()
    weight_reuse()
    same_op_two_chips()
    profile_fractions()
    decode_batch()
    fusion_traffic()
    float_bits()
    fp4_grid()
    range_precision()
    pt, mx = block_scales()
    print("per tensor:", pt.tolist(), "\nmx:", mx.tolist())
    print("nvfp4 scale:", scale_rules())
    quant_results()
    print("saved the figures of notebook 11")
