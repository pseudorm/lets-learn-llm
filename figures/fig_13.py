"""Figures of notebook 13 (Trainium and NKI). Run: .venv/bin/python figures/fig_13.py"""

from __future__ import annotations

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

NB = "13"
TENSOR, VECTOR, SCALAR, GPSIMD, DMA = QUERY, VALUE, KEY, WEIGHT, "#8C8C8C"
SBUF_C, PSUM_C, HBM_C = "#DCE6F2", "#E8E0F0", "#EEEEEE"


# --------------------------------------------------------------------- 1. the core
def neuroncore():
    """One NeuronCore-v3: HBM outside, DMA in and out, SBUF in the middle, four engines, PSUM."""
    fig, ax = canvas(26, 13)
    text(
        ax,
        (13, 12.7),
        "One NeuronCore-v3: every tile goes HBM → SBUF → engine → SBUF → HBM, moved by you",
        size=11.5,
        weight="bold",
    )
    box(ax, (0.3, 1.0), 3.2, 10.0, "", color=HBM_C)
    text(ax, (1.9, 10.3), "HBM", size=11, weight="bold")
    text(ax, (1.9, 9.5), "off chip", size=8, color="#555")
    text(ax, (1.9, 8.9), "96 GiB / chip", size=8, color="#555")
    text(ax, (1.9, 8.3), "≈362 GB/s", size=8, color="#555")
    text(ax, (1.9, 7.7), "per core", size=8, color="#555")
    # DMA
    box(ax, (4.6, 4.5), 2.6, 3.0, "16 DMA\nengines", color="#F2F2F2", edge=DMA, size=9)
    arrow(ax, (3.5, 6.6), (4.6, 6.6), color=DMA)
    arrow(ax, (4.6, 5.4), (3.5, 5.4), color=DMA)
    # SBUF
    box(ax, (8.3, 1.0), 3.6, 10.0, "", color=SBUF_C, edge=QUERY)
    text(ax, (10.1, 10.3), "SBUF", size=11, weight="bold")
    text(ax, (10.1, 9.5), "28 MiB", size=8, color="#555")
    text(ax, (10.1, 8.9), "128 partitions", size=8, color="#555")
    text(ax, (10.1, 8.3), "× 224 KiB", size=8, color="#555")
    text(ax, (10.1, 7.4), "no cache:\nsoftware decides\nwhat is here", size=8)
    for y in np.linspace(1.4, 6.2, 12):
        ax.plot([8.6, 11.6], [y, y], color=QUERY, alpha=0.35, linewidth=1)
    arrow(ax, (7.2, 6.6), (8.3, 6.6), color=DMA)
    arrow(ax, (8.3, 5.4), (7.2, 5.4), color=DMA)
    # engines
    engines = [
        (
            "Tensor Engine",
            "128×128 systolic array\nmatmul, transpose · 79 TFLOPS",
            TENSOR,
        ),
        (
            "Vector Engine",
            "reductions, tile ⊙ tile\n2-4 elements / partition / cycle",
            VECTOR,
        ),
        (
            "Scalar Engine",
            "op(x·scale + bias): exp, rsqrt\n1 element / partition / cycle",
            SCALAR,
        ),
        ("GpSimd", "8 general processors\nmasks, gathers", GPSIMD),
    ]
    for i, (name, job, color) in enumerate(engines):
        y = 9.0 - i * 2.45
        box(ax, (13.4, y), 6.0, 1.9, "", color="white", edge=color)
        text(ax, (16.4, y + 1.45), name, size=9.5, weight="bold", color=color)
        text(ax, (16.4, y + 0.6), job, size=7.5)
        arrow(ax, (11.9, y + 1.15), (13.4, y + 1.15), color=color)
        arrow(ax, (13.4, y + 0.6), (11.9, y + 0.6), color=color)
    # PSUM
    box(ax, (21.2, 8.4), 4.5, 2.6, "", color=PSUM_C, edge=OUTPUT)
    text(ax, (23.45, 10.4), "PSUM", size=11, weight="bold")
    text(ax, (23.45, 9.5), "2 MiB, 8 banks\nadds in float32", size=8)
    arrow(ax, (19.4, 10.2), (21.2, 10.2), color=TENSOR, label="matmul out")
    arrow(ax, (21.2, 8.8), (19.4, 7.2), color=OUTPUT, curve=-0.2)
    text(ax, (21.4, 7.3), "read back by\nVector / Scalar", size=7.5, ha="left")
    text(
        ax,
        (19.0, 0.6),
        "all four engines and the DMA queues run at the same time, each with its own instructions",
        size=9,
        color=HIGHLIGHT,
    )
    save(fig, NB, "neuroncore")


# --------------------------------------------------------------------- 2. partitions
def partition_axis():
    """A tile (P, F): lanes in parallel down the partitions, time along the free axis."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
    for ax in axes:
        ax.set_xlim(-2.6, 11)
        ax.set_ylim(-1.8, 9.4)
        ax.set_aspect("equal")
        ax.axis("off")
    rows, cols = 8, 8
    for panel, ax in enumerate(axes):
        for r in range(rows):
            for c in range(cols):
                ax.add_patch(
                    plt.Rectangle(
                        (c, rows - 1 - r),
                        1,
                        1,
                        facecolor=QUERY,
                        edgecolor="white",
                        alpha=0.25 + 0.6 * (panel == 0 and c == 3),
                    )
                )
            ax.text(-0.2, rows - 0.5 - r, f"p{r}", ha="right", va="center", fontsize=7)
        ax.text(
            -1.9,
            4,
            "partitions P ≤ 128\n(in parallel)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
        )
        ax.annotate(
            "", (8.0, -0.4), (0, -0.4), arrowprops=dict(arrowstyle="-|>", color=TEXT)
        )
        ax.text(
            4,
            -0.9,
            "free axis F (one element after the other)",
            ha="center",
            va="top",
            fontsize=8.5,
        )
    ax = axes[0]
    ax.set_title(
        "Cheap: work along the free axis stays in its lane",
        fontsize=10,
        color="#2E7D32",
    )
    ax.text(
        3.5,
        8.3,
        "cycle 4: column 3 of every\npartition, all at once",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    for r in range(rows):
        ax.annotate(
            "",
            (9.6, rows - 0.5 - r),
            (8.1, rows - 0.5 - r),
            arrowprops=dict(arrowstyle="-|>", color=VALUE, lw=1),
        )
    ax.text(
        10.0, 4, "Σ along F:\none sum\nper row", fontsize=8, va="center", color=VALUE
    )
    ax = axes[1]
    ax.set_title(
        "Expensive: moving data across partitions", fontsize=10, color=HIGHLIGHT
    )
    for r0, r1 in [(0, 5), (2, 7), (6, 1)]:
        ax.annotate(
            "",
            (8.6, rows - 0.5 - r1),
            (8.6, rows - 0.5 - r0),
            arrowprops=dict(
                arrowstyle="-|>",
                color=HIGHLIGHT,
                lw=1.3,
                connectionstyle="arc3,rad=-0.5",
            ),
        )
    ax.text(
        9.8,
        8.3,
        "a transpose, a sum\ndown a column:\nneeds the Tensor\nEngine (or GpSimd)",
        fontsize=7.5,
        va="top",
        color=HIGHLIGHT,
    )
    fig.tight_layout()
    save(fig, NB, "partition_axis")


# --------------------------------------------------------------------- 3. SBUF and PSUM
def sbuf_psum_banks():
    """PSUM: 8 banks per partition, one (128, 512) float32 accumulator per bank."""
    fig, ax = canvas(26, 11)
    text(
        ax,
        (13, 10.8),
        "PSUM = 128 partitions × 8 banks × 512 float32 (2 KiB): one matmul output fills one bank",
        size=11,
        weight="bold",
    )
    # SBUF strip, to scale against PSUM: 224 KiB vs 16 KiB
    unit = 23.0 / 224
    box(ax, (1.5, 7.0), 224 * unit, 1.8, "", color=SBUF_C, edge=QUERY)
    text(
        ax,
        (1.5 + 112 * unit, 7.9),
        "SBUF: 224 KiB per partition (28 MiB in all)",
        size=9,
    )
    box(ax, (1.5, 5.4), 16 * unit, 1.2, "", color=PSUM_C, edge=OUTPUT)
    text(
        ax,
        (1.5 + 16 * unit + 0.3, 6.0),
        "PSUM: 16 KiB per partition (2 MiB), to the same scale",
        size=9,
        ha="left",
    )
    text(ax, (0.9, 6.9), "per partition:", size=8, rotation=90)
    # PSUM enlarged: 8 banks
    bank_w = 2.9
    for b in range(8):
        x = 1.5 + b * bank_w
        used = b == 0
        ax.add_patch(
            plt.Rectangle(
                (x, 0.6),
                bank_w - 0.12,
                3.6,
                facecolor=OUTPUT if used else PSUM_C,
                edgecolor=OUTPUT,
                alpha=0.85 if used else 1,
            )
        )
        text(
            ax,
            (x + bank_w / 2, 3.7),
            f"bank {b}",
            size=8.5,
            color="white" if used else TEXT,
        )
        text(
            ax,
            (x + bank_w / 2, 2.6),
            "512 fp32\n= 2 KiB",
            size=7.5,
            color="white" if used else "#555",
        )
    text(
        ax,
        (1.5 + bank_w / 2, 1.3),
        "acc of one\nnc_matmul\n(128, 512)",
        size=7.5,
        color="white",
    )
    text(ax, (0.9, 2.4), "128 partitions", size=8, rotation=90)
    ax.annotate(
        "",
        (1.5 + 8 * bank_w, 4.6),
        (1.5, 4.6),
        arrowprops=dict(arrowstyle="<|-|>", color=OUTPUT),
    )
    text(
        ax,
        (1.5 + 4 * bank_w, 4.95),
        "PSUM enlarged: 8 banks side by side in every partition",
        size=8.5,
        color=OUTPUT,
    )
    save(fig, NB, "sbuf_psum")


# --------------------------------------------------------------------- 4. nc_matmul rule
def matmul_rule():
    """stationary[K, M], moving[K, N] -> dst[M, N]: K on the partitions of both inputs."""
    fig, ax = canvas(26, 9.5)
    text(
        ax,
        (13, 9.3),
        "nc_matmul(dst, stationary, moving): dst = stationaryᵀ @ moving, K on the partitions of both",
        size=11,
        weight="bold",
    )
    K, M, N = 4, 3, 6
    hi_m, hi_n = 1, 2
    st_colors = [
        [HIGHLIGHT if c == hi_m else WEIGHT for c in range(M)] for _ in range(K)
    ]
    mv_colors = [
        [HIGHLIGHT if c == hi_n else VALUE for c in range(N)] for _ in range(K)
    ]
    out_colors = [
        [HIGHLIGHT if (r, c) == (hi_m, hi_n) else OUTPUT for c in range(N)]
        for r in range(M)
    ]
    for r in range(K):
        text(ax, (0.7, 5.5 - r), f"p{r}", size=8, color="#555")
        text(ax, (6.3, 5.5 - r), f"p{r}", size=8, color="#555")
    matrix(
        ax,
        (1.3, 2.0),
        K,
        M,
        color=WEIGHT,
        cell_colors=st_colors,
        label="stationary",
        shape="[K, M]   K, M ≤ 128",
        values=[[f"s{r}{c}" for c in range(M)] for r in range(K)],
        fontsize=7.5,
    )
    matrix(
        ax,
        (6.9, 2.0),
        K,
        N,
        color=VALUE,
        cell_colors=mv_colors,
        label="moving",
        shape="[K, N]   K ≤ 128, N ≤ 512",
        values=[[f"v{r}{c}" for c in range(N)] for r in range(K)],
        fontsize=7.5,
    )
    arrow(ax, (13.3, 4.0), (15.6, 4.0), label="TensorE")
    for r in range(M):
        text(ax, (16.1, 5.0 - r), f"p{r}", size=8, color="#555")
    matrix(
        ax,
        (16.7, 2.5),
        M,
        N,
        color=OUTPUT,
        cell_colors=out_colors,
        label="dst in PSUM (fp32)",
        shape="[M, N]: M is now on the partitions",
        values=[["" for _ in range(N)] for _ in range(M)],
    )
    text(
        ax,
        (13, 0.6),
        "dst[1, 2] = s01·v02 + s11·v12 + s21·v22 + s31·v32: column 1 of stationary meets column 2 "
        "of moving,\npartition by partition. Both inputs must have the SAME K on their partitions.",
        size=8.5,
        color=HIGHLIGHT,
    )
    ax.set_ylim(-0.6, 9.5)
    save(fig, NB, "matmul_rule")


# --------------------------------------------------------------------- 5. systolic array
def systolic():
    """The stationary matrix sits in the array; moving columns stream through, one per cycle."""
    fig, ax = canvas(24, 11)
    text(
        ax,
        (12, 10.8),
        "Inside the Tensor Engine: the stationary tile stays, the moving tile streams through",
        size=11,
        weight="bold",
    )
    n = 4
    x0, y0 = 7.0, 2.0
    for r in range(n):
        for c in range(n):
            ax.add_patch(
                plt.Rectangle(
                    (x0 + c * 1.3, y0 + (n - 1 - r) * 1.3),
                    1.1,
                    1.1,
                    facecolor=WEIGHT,
                    alpha=0.8,
                    edgecolor="white",
                )
            )
            text(
                ax,
                (x0 + c * 1.3 + 0.55, y0 + (n - 1 - r) * 1.3 + 0.55),
                f"w{r}{c}",
                size=7.5,
                color="white",
            )
    text(
        ax,
        (x0 + 2.55, y0 - 0.6),
        "stationary [K, M] held in the cells (one load)",
        size=8.5,
    )
    text(ax, (0.3, y0 + 2.6), "K (partitions)", size=8.5, rotation=90)
    # moving columns entering from the left
    for t in range(3):
        x = 1.0 + t * 1.6
        for r in range(n):
            ax.add_patch(
                plt.Rectangle(
                    (x, y0 + (n - 1 - r) * 1.3),
                    1.1,
                    1.1,
                    facecolor=VALUE,
                    alpha=0.9 - 0.25 * t,
                    edgecolor="white",
                )
            )
            text(
                ax,
                (x + 0.55, y0 + (n - 1 - r) * 1.3 + 0.55),
                f"b{r}",
                size=7.5,
                color="white",
            )
        text(ax, (x + 0.55, y0 + 5.5), f"col {2 - t}", size=7.5)
    text(ax, (3.6, 8.4), "moving [K, N]: one column\nof K values per cycle", size=8.5)
    arrow(ax, (5.9, 4.6), (6.9, 4.6), color=VALUE)
    for c in range(n):
        x = x0 + c * 1.3 + 0.55
        arrow(ax, (x, y0 - 1.0), (x, y0 - 2.0), color=OUTPUT)
    text(
        ax,
        (x0 + 2.55, -0.7),
        "each cell multiplies, adds, and passes its partial sum down;\n"
        "the bottom gives one output column of M values → PSUM",
        size=8.5,
        color=OUTPUT,
    )
    text(ax, (19.5, 7.2), "N moving columns\n= N cycles", size=9, ha="center")
    text(
        ax,
        (19.5, 5.0),
        "a wide moving tile (512)\nkeeps the array busy;\nreloading the stationary\ntile costs time",
        size=8.5,
    )
    text(
        ax,
        (19.5, 2.4),
        "128 × 128 cells × 2 FLOP\n× 2.4 GHz = 78.6 TFLOPS",
        size=8.5,
        color=HIGHLIGHT,
    )
    ax.set_ylim(-2, 11)
    save(fig, NB, "systolic")


# --------------------------------------------------------------------- 6. tiled matmul
def tiled_matmul():
    """One output tile C[m, n]: the k loop adds K/128 products into one PSUM bank."""
    fig, ax = canvas(27, 12)
    text(
        ax,
        (13.5, 11.8),
        "Exercise 1: C[m, n] = Σₖ a_t[k, m]ᵀ @ B[k, n], with K = 384 (3 k-tiles) into ONE PSUM tile",
        size=11,
        weight="bold",
    )
    colors = [QUERY, KEY, VALUE]
    # a_t column block: K x TM -> 3 tiles stacked
    for k in range(3):
        ax.add_patch(
            plt.Rectangle((1.0, 7.0 - k * 2.0), 2.0, 1.9, color=colors[k], alpha=0.8)
        )
        text(
            ax,
            (2.0, 7.95 - k * 2.0),
            f"a_t[k={k}, m]\n(128, 128)",
            size=7.5,
            color="white",
        )
        ax.add_patch(
            plt.Rectangle((4.5, 7.0 - k * 2.0), 6.0, 1.9, color=colors[k], alpha=0.8)
        )
        text(
            ax,
            (7.5, 7.95 - k * 2.0),
            f"B[k={k}, n]   (128, 512)",
            size=8,
            color="white",
        )
    text(ax, (2.0, 9.4), "stationary", size=9, weight="bold")
    text(ax, (7.5, 9.4), "moving", size=9, weight="bold")
    text(
        ax, (0.5, 5.0), "K = 384 on the partitions, 128 at a time", size=8, rotation=90
    )
    # steps
    steps = [
        ("k = 0", "accumulate=False", "acc = P₀  (overwrites the NaN)"),
        ("k = 1", "accumulate=True", "acc = P₀ + P₁"),
        ("k = 2", "accumulate=True", "acc = P₀ + P₁ + P₂ = C[m, n]"),
    ]
    for k, (name, flag, result) in enumerate(steps):
        y = 7.0 - k * 2.0
        arrow(ax, (10.7, y + 0.95), (12.6, y + 0.95), color=colors[k])
        text(
            ax,
            (13.0, y + 1.3),
            f"{name}: nc_matmul(acc, …, {flag})",
            size=8.5,
            ha="left",
            color=colors[k],
        )
        text(ax, (13.0, y + 0.55), result, size=8.5, ha="left")
    ax.add_patch(
        plt.Rectangle((22.0, 3.2), 4.5, 4.5, facecolor=PSUM_C, edgecolor=OUTPUT, lw=1.5)
    )
    text(ax, (24.25, 5.6), "acc\nPSUM bank\n(128, 512) fp32", size=8.5)
    text(ax, (24.25, 2.6), "→ tensor_copy to SBUF\n→ store to HBM, once", size=8)
    text(
        ax,
        (13.0, 1.6),
        "Pₖ = a_t[k, m]ᵀ @ B[k, n], a (128, 512) partial product",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (13.5, 0.6),
        "With accumulate=True at k = 0 the first add reads NaN; with False at every k only the last product stays.",
        size=8.5,
        color=HIGHLIGHT,
    )
    save(fig, NB, "tiled_matmul")


# --------------------------------------------------------------------- 7. blocking
def blocked_reuse():
    """The blocked kernel: 4 stationary + 2 moving tiles feed 8 live PSUM accumulators."""
    fig, ax = canvas(24, 11.5)
    text(
        ax,
        (12, 11.3),
        "Blocking: per k step, load 4 + 2 tiles and do 8 matmuls (the naive kernel loads 2 for 1)",
        size=11,
        weight="bold",
    )
    for i in range(4):
        ax.add_patch(
            plt.Rectangle((1.0, 7.0 - i * 1.8), 1.6, 1.6, color=WEIGHT, alpha=0.85)
        )
        text(ax, (1.8, 7.8 - i * 1.8), f"a{i}", size=9, color="white")
    text(ax, (1.8, 9.2), "a_t tiles\n(128, 128)", size=8)
    for j in range(2):
        ax.add_patch(
            plt.Rectangle((4.0 + j * 7.0, 9.0), 6.6, 1.0, color=VALUE, alpha=0.85)
        )
        text(ax, (7.3 + j * 7.0, 9.5), f"b{j}  (128, 512)", size=9, color="white")
    for i in range(4):
        for j in range(2):
            x, y = 4.0 + j * 7.0, 7.0 - i * 1.8
            ax.add_patch(
                plt.Rectangle(
                    (x, y), 6.6, 1.6, facecolor=PSUM_C, edgecolor=OUTPUT, lw=1.2
                )
            )
            text(
                ax,
                (x + 3.3, y + 0.8),
                f"acc[{i}][{j}] += a{i}ᵀ @ b{j}   (bank {i * 2 + j})",
                size=8,
            )
    text(
        ax,
        (11.0, 0.9),
        "output block 512 × 1024 = 8 accumulators = all 8 PSUM banks",
        size=9,
        color=OUTPUT,
    )
    text(
        ax,
        (19.6, 6.5),
        "each loaded tile\nfeeds 2 or 4 matmuls,\nso each byte from HBM\ndoes more FLOPs",
        size=8.5,
        ha="left",
    )
    ax.set_xlim(0, 24)
    save(fig, NB, "blocked_reuse")


def matmul_traffic():
    """Measured in Section 3 (solution outputs): HBM MB and FLOP/B of the three kernels."""
    names = ["naive", "hoisted", "blocked"]
    hbm_mb = [176.2, 151.0, 58.7]
    intensity = [98, 114, 293]
    dma_us = [486, 417, 162]
    tensor_us = 232
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), dpi=150)
    ax = axes[0]
    bars = ax.bar(names, intensity, color=[MASKED, MASKED, OUTPUT])
    ax.axhline(218, color=HIGHLIGHT, ls="--")
    ax.text(
        -0.35,
        225,
        "ridge point 218",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    for b, v, mb in zip(bars, intensity, hbm_mb):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v / 2,
            f"{v} FLOP/B\n{mb} MB",
            ha="center",
            va="center",
            fontsize=8,
        )
    ax.set_ylabel("FLOP per HBM byte")
    ax.set_title("Arithmetic intensity (2048³ matmul, BF16)", fontsize=10)
    ax = axes[1]
    x = np.arange(3)
    ax.bar(x - 0.2, dma_us, 0.4, color=DMA, label="DMA time")
    ax.bar(x + 0.2, [tensor_us] * 3, 0.4, color=TENSOR, label="Tensor Engine time")
    for xi, v in zip(x, dma_us):
        ax.text(xi - 0.2, v + 8, f"{v}", ha="center", fontsize=8)
        ax.text(xi + 0.2, tensor_us + 8, f"{tensor_us}", ha="center", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("µs in the cost model")
    ax.set_title("The slower bar is the limit: DMA, DMA, then Tensor", fontsize=10)
    ax.legend(fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "matmul_traffic")


# --------------------------------------------------------------------- 8. transpose
def transpose_identity():
    """x (P=2, F=3) as the stationary input times I (2, 2) gives x.T (3, 2)."""
    x = np.array([[1, 2, 3], [4, 5, 6]])
    fig, ax = canvas(22, 7)
    text(
        ax,
        (11, 6.8),
        "Transpose = a matmul with the identity: nc_matmul(dst, stationary=x, moving=I)",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (1.0, 2.0),
        2,
        3,
        color=WEIGHT,
        values=x.tolist(),
        label="x (stationary)",
        shape="(P=2, F=3)",
    )
    symbol(ax, (5.3, 3.0), ",", 16)
    matrix(
        ax,
        (6.3, 2.0),
        2,
        2,
        color=VALUE,
        values=[[1, 0], [0, 1]],
        label="I (moving)",
        shape="(P, P) = (2, 2)",
    )
    arrow(ax, (9.2, 3.0), (11.8, 3.0), label="xᵀ @ I")
    matrix(
        ax,
        (12.6, 1.5),
        3,
        2,
        color=OUTPUT,
        values=x.T.tolist(),
        label="xᵀ in PSUM",
        shape="(F=3, P=2)",
    )
    text(
        ax,
        (15.4, 4.2),
        "the 3 values of each row of x\nwere on ONE partition;\nnow they are on 3",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (15.4, 2.0),
        "it costs P moving columns\nof Tensor Engine time,\nbut no useful FLOPs",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    save(fig, NB, "transpose_identity")


# --------------------------------------------------------------------- 9. RMSNorm
def rmsnorm_pipeline():
    """One RMSNorm tile: 128 tokens on the partitions, D on the free axis, 5 instructions."""
    fig, ax = canvas(28, 11)
    text(
        ax,
        (14, 10.8),
        "Fused RMSNorm on one tile: one row = one token = one partition, never mixed",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (0.6, 3.0),
        5,
        6,
        color=QUERY,
        alpha=0.6,
        label="x_tile",
        shape="(128 tokens, D)",
    )
    text(ax, (0.3, 5.5), "tokens", size=8, rotation=90, ha="right")
    steps = [
        ("activation(square,\nreduce_res=ss)", "ss (128, 1) = Σ x²", SCALAR, "Scalar"),
        ("tensor_scalar(×1/D, +ε)", "ss/D + ε", VECTOR, "Vector"),
        ("activation(rsqrt)", "rs (128, 1)", SCALAR, "Scalar"),
        ("tensor_scalar(× rs)", "x · rs (128, D)", VECTOR, "Vector"),
        ("tensor_tensor(× w)", "y (128, D)", VECTOR, "Vector"),
    ]
    for i, (instr, result, color, engine) in enumerate(steps):
        x = 7.5 + i * 4.1
        box(ax, (x, 5.6), 3.8, 2.0, "", color="white", edge=color)
        text(ax, (x + 1.9, 7.15), engine, size=8.5, weight="bold", color=color)
        text(ax, (x + 1.9, 6.3), instr, size=7)
        text(ax, (x + 1.9, 4.9), result, size=7.5)
        if i:
            arrow(ax, (x - 0.3, 6.6), (x, 6.6))
    arrow(ax, (6.8, 5.5), (7.5, 6.3))
    # w broadcast
    matrix(
        ax,
        (24.0, 1.0),
        3,
        3,
        color=WEIGHT,
        alpha=0.6,
        values=[["w₀", "w₁", "…"]] * 3,
        fontsize=7.5,
    )
    text(
        ax,
        (25.5, 0.6),
        "w, broadcast by DMA\nto all 128 partitions (once)",
        size=7.5,
        va="top",
    )
    arrow(ax, (24.4, 4.1), (24.4, 5.6), color=WEIGHT)
    text(
        ax,
        (14.0, 2.6),
        "HBM traffic: read x once, write y once. Every step is a free-axis op or a (128, 1) column\n"
        "broadcast along the free axis, so no step needs another partition.",
        size=8.5,
    )
    ax.set_ylim(-0.6, 11)
    save(fig, NB, "rmsnorm_pipeline")


def rmsnorm_fusion():
    """Measured in Section 5 (solution outputs): fused vs unfused RMSNorm, 4096 x 4096 BF16."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5), dpi=150)
    ax = axes[0]
    bars = ax.bar(
        ["minimum", "fused", "unfused"],
        [67.1, 68.2, 268.5],
        color=[MASKED, VALUE, HIGHLIGHT],
    )
    for b, v in zip(bars, [67.1, 68.2, 268.5]):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 4, f"{v} MB", ha="center", fontsize=8.5
        )
    ax.set_ylabel("HBM traffic (MB)")
    ax.set_title("Unfused: each of 5 steps goes through HBM", fontsize=10)
    ax = axes[1]
    engines = ["DMA", "Vector", "Scalar"]
    fused = [188, 137, 109]
    unfused = [741, 205, 109]
    x = np.arange(3)
    ax.bar(x - 0.2, fused, 0.4, color=VALUE, label="fused")
    ax.bar(x + 0.2, unfused, 0.4, color=HIGHLIGHT, label="unfused")
    for xi, f, u in zip(x, fused, unfused):
        ax.text(xi - 0.2, f + 10, str(f), ha="center", fontsize=8)
        ax.text(xi + 0.2, u + 10, str(u), ha="center", fontsize=8)
    ax.set_xticks(x, engines)
    ax.set_ylabel("µs in the cost model")
    ax.set_title("DMA is the limit in both; fused time = 0.25 × unfused", fontsize=10)
    ax.legend(fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "rmsnorm_fusion")


# --------------------------------------------------------------------- 10. attention layout
def attention_block():
    """One KV block of the fused attention kernel, with the shape and the engine of each step."""
    fig, ax = canvas(28, 13)
    text(
        ax,
        (14, 12.8),
        "One KV block (TQ = 128 queries, TKV = 512 keys): where each tile lives and which engine touches it",
        size=11,
        weight="bold",
    )
    box(ax, (0.5, 8.6), 3.4, 2.0, "q_t tile\n(d, 128)", color=SBUF_C, size=8.5)
    box(ax, (0.5, 5.6), 3.4, 2.0, "k_t tile\n(d, 512)", color=SBUF_C, size=8.5)
    text(ax, (2.2, 11.1), "d on the partitions", size=8)
    box(
        ax,
        (5.2, 7.1),
        3.4,
        2.0,
        "nc_matmul\nS = QKᵀ",
        color="white",
        edge=TENSOR,
        size=8.5,
    )
    arrow(ax, (3.9, 9.6), (5.2, 8.5), color=TENSOR)
    arrow(ax, (3.9, 6.6), (5.2, 7.7), color=TENSOR)
    box(ax, (9.9, 7.1), 3.4, 2.0, "S in PSUM\n(128, 512)", color=PSUM_C, size=8.5)
    arrow(ax, (8.6, 8.1), (9.9, 8.1))
    box(
        ax,
        (14.6, 7.1),
        3.6,
        2.0,
        "activation copy\n× 1/√d → SBUF",
        color="white",
        edge=SCALAR,
        size=8,
    )
    arrow(ax, (13.3, 8.1), (14.6, 8.1))
    box(
        ax,
        (19.5, 7.1),
        3.6,
        2.0,
        "tensor_reduce max\nm′ (128, 1)",
        color="white",
        edge=VECTOR,
        size=8,
    )
    arrow(ax, (18.2, 8.1), (19.5, 8.1))
    box(
        ax,
        (24.0, 7.1),
        3.6,
        2.0,
        "activation exp\nbias = −m′\n+ row sum ℓ",
        color="white",
        edge=SCALAR,
        size=8,
    )
    arrow(ax, (23.1, 8.1), (24.0, 8.1))
    text(
        ax,
        (14, 10.4),
        "queries on the partitions, keys on the free axis: max and sum over keys are free-axis ops",
        size=8.5,
        color="#2E7D32",
    )
    # second row: transposes + PV
    for c in range(4):
        ax.add_patch(
            plt.Rectangle((20.0 + c * 1.9, 3.4), 1.7, 1.7, color=OUTPUT, alpha=0.75)
        )
        text(ax, (20.85 + c * 1.9, 4.25), f"P{c}", size=8.5, color="white")
    text(ax, (23.7, 2.9), "P (128, 512): 4 chunks of 128 keys", size=8)
    arrow(ax, (25.8, 7.1), (24.5, 5.2))
    box(
        ax,
        (13.8, 3.3),
        4.6,
        2.0,
        "nc_transpose × 4\nPcᵀ (128 keys, 128)",
        color="white",
        edge=TENSOR,
        size=8,
    )
    arrow(ax, (20.0, 4.25), (18.4, 4.25))
    box(
        ax,
        (7.6, 3.3),
        4.6,
        2.0,
        "nc_matmul × 4, accumulate\nPV += Pc @ V[c] (stationary Pcᵀ)",
        color="white",
        edge=TENSOR,
        size=8,
    )
    arrow(ax, (13.8, 4.25), (12.2, 4.25))
    box(ax, (8.0, 0.4), 3.8, 1.6, "V rows (128, d)\nfrom HBM", color=HBM_C, size=8)
    arrow(ax, (9.9, 2.0), (9.9, 3.3), color=VALUE)
    box(
        ax,
        (0.6, 3.3),
        5.2,
        2.0,
        "Vector: acc = α·acc + PV\nin SBUF (128, d)",
        color="white",
        edge=VECTOR,
        size=8,
    )
    arrow(ax, (7.6, 4.25), (5.8, 4.25))
    text(
        ax,
        (17.0, 1.2),
        "keys must be on the partitions for PV,\nso P needs a transpose a GPU never does",
        size=8.5,
        color=HIGHLIGHT,
    )
    save(fig, NB, "attention_block")


# --------------------------------------------------------------------- 11. online softmax
def online_softmax_trace():
    """One query row, 6 keys in 2 blocks of 3: the running m, ell, O after each block."""
    s = np.array([1.0, 3.0, 0.0, 4.0, 2.0, 1.0])
    v = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])  # d = 1 for clarity
    m, ell, o = -1e30, 0.0, 0.0
    states = []
    for j in range(2):
        blk = s[3 * j : 3 * j + 3]
        new_m = max(m, blk.max())
        alpha = np.exp(m - new_m)
        p = np.exp(blk - new_m)
        ell = alpha * ell + p.sum()
        o = alpha * o + p @ v[3 * j : 3 * j + 3]
        states.append((new_m, alpha, p, ell, o))
        m = new_m
    exact = np.exp(s - s.max()) / np.exp(s - s.max()).sum() @ v
    assert np.isclose(o / ell, exact)
    fig, ax = canvas(26, 11)
    text(
        ax,
        (13, 10.8),
        "Online softmax on one query row: 6 keys in 2 blocks of 3, values v = 10…60 (d = 1)",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (1.0, 7.6),
        1,
        6,
        color=KEY,
        values=[[f"{x:g}" for x in s]],
        label="scores S",
        fontsize=9,
    )
    matrix(
        ax,
        (1.0, 5.2),
        1,
        6,
        color=VALUE,
        values=[[f"{x:g}" for x in v]],
        label="values V",
        fontsize=9,
    )
    ax.plot([4.0, 4.0], [4.9, 9.4], color=HIGHLIGHT, ls="--")
    text(ax, (2.5, 4.5), "block 0", size=8.5)
    text(ax, (5.5, 4.5), "block 1", size=8.5)
    lines = []
    for j, (mj, aj, pj, lj, oj) in enumerate(states):
        prev = "−∞" if j == 0 else f"{states[0][0]:g}"
        lines.append(
            f"block {j}:  m′ = max({prev}, {s[3 * j:3 * j + 3].max():g}) = {mj:g}    "
            f"α = e^(m − m′) = {aj:.3f}    P = e^(S − m′) = "
            + ", ".join(f"{x:.3f}" for x in pj)
        )
        lines.append(
            f"          l′ = α·l + ΣP = {lj:.3f}        O′ = α·O + P·V = {oj:.2f}"
        )
    for i, line in enumerate(lines):
        text(
            ax,
            (8.6, 8.6 - i * 1.05),
            line,
            size=8.5,
            ha="left",
            color=HIGHLIGHT if (i == 2) else TEXT,
            family="monospace",
        )
    text(
        ax,
        (8.6, 3.9),
        f"end:  O / l = {o:.2f} / {ell:.3f} = {o / ell:.3f}  =  softmax(S) · V over all 6 keys",
        size=9,
        ha="left",
        color=OUTPUT,
        weight="bold",
    )
    text(
        ax,
        (8.6, 2.6),
        "the max moved from 3 to 4 in block 1, so α = e^(3−4) = 0.368 shrinks the old l and O:\n"
        "they were computed with e^(S − 3) and must be restated as e^(S − 4)",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "online_softmax_trace")
    return o / ell


# --------------------------------------------------------------------- 12. attention numbers
def attention_traffic():
    """Measured in Section 6 (solution outputs): fused vs naive HBM traffic, and engine times."""
    seq = [512, 1024, 2048, 4096]
    fused = [1.31, 4.72, 17.83, 69.21]
    naive = [2.62, 9.44, 35.65, 138.41]
    buffer = [0.52, 2.10, 8.39, 33.55]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    ax = axes[0]
    ax.plot(seq, naive, "o-", color=HIGHLIGHT, label="naive: HBM traffic")
    ax.plot(seq, fused, "s-", color=VALUE, label="fused: HBM traffic")
    ax.plot(seq, buffer, "^--", color=MASKED, label="naive: S×S buffer in HBM")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("sequence length S")
    ax.set_ylabel("MB (BF16, d = 128)")
    ax.set_title("Fused: no S×S buffer, half the traffic (still ∝ S²)", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    engines = ["tensor", "vector", "scalar", "dma"]
    on_scalar = [49, 45, 55, 49]
    on_vector = [49, 62, 27, 49]
    x = np.arange(4)
    colors = [TENSOR, VECTOR, SCALAR, DMA]
    ax.bar(
        x - 0.2,
        on_scalar,
        0.4,
        color=colors,
        edgecolor="black",
        label="S copy on Scalar",
    )
    ax.bar(
        x + 0.2,
        on_vector,
        0.4,
        color=colors,
        alpha=0.45,
        hatch="//",
        edgecolor="black",
        label="S copy on Vector",
    )
    for xi, a, b in zip(x, on_scalar, on_vector):
        ax.text(xi - 0.2, a + 1, str(a), ha="center", fontsize=8)
        ax.text(xi + 0.2, b + 1, str(b), ha="center", fontsize=8)
    ax.axhline(27, color=HIGHLIGHT, ls=":", label="useful FLOPs at 79 TFLOPS: 27 µs")
    ax.set_xticks(x, engines)
    ax.set_ylabel("µs in the cost model")
    ax.set_title("S = 2048: the limit moves, Tensor is never it", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.set_ylim(0, 82)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "attention_traffic")


if __name__ == "__main__":
    neuroncore()
    partition_axis()
    sbuf_psum_banks()
    matmul_rule()
    systolic()
    tiled_matmul()
    blocked_reuse()
    matmul_traffic()
    transpose_identity()
    rmsnorm_pipeline()
    rmsnorm_fusion()
    attention_block()
    print("online softmax result:", online_softmax_trace())
    attention_traffic()
    print("saved the figures of notebook 13")
