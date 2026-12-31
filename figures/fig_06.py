"""Figures of notebook 06 (the modern block). Run: .venv/bin/python figures/fig_06.py"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from draw import (
    HEAD_COLORS,
    HIGHLIGHT,
    KEY,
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

NB = "06"


# --------------------------------------------------------------------- 1. GQA sharing
def gqa_sharing():
    """Query heads on top, key/value heads below, lines for who reads whom: MHA, GQA, MQA."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=150)
    setups = [
        ("MHA:  h_kv = h = 8", 8),
        ("GQA:  h_kv = 2, g = 4", 2),
        ("MQA:  h_kv = 1", 1),
    ]
    for ax, (name, n_kv) in zip(axes, setups):
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.6, 4.2)
        ax.axis("off")
        g = 8 // n_kv
        for j in range(8):
            group = j // g
            color = HEAD_COLORS[group] if n_kv > 1 else HEAD_COLORS[0]
            ax.add_patch(
                plt.Rectangle((j + 0.1, 2.6), 0.8, 0.8, color=QUERY, alpha=0.9)
            )
            ax.text(
                j + 0.5,
                3.0,
                f"Q{j}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
            kv_x = (group + 0.5) * 8 / n_kv
            ax.plot([j + 0.5, kv_x], [2.6, 1.1], color=color, linewidth=1.6, alpha=0.8)
        for i in range(n_kv):
            width = 8 / n_kv
            x = i * width + 0.1
            ax.add_patch(
                plt.Rectangle((x, 0.3), width - 0.2, 0.8, color=KEY, alpha=0.9)
            )
            ax.add_patch(
                plt.Rectangle((x, -0.55), width - 0.2, 0.8, color=VALUE, alpha=0.9)
            )
            ax.text(
                x + (width - 0.2) / 2,
                0.7,
                f"K{i}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
            ax.text(
                x + (width - 0.2) / 2,
                -0.15,
                f"V{i}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
        ax.text(4, 4.0, name, ha="center", va="top", fontsize=11, weight="bold")
        ax.text(
            4,
            -1.0,
            f"cache: {n_kv} K + {n_kv} V per token per layer",
            ha="center",
            va="top",
            fontsize=9,
            color="#444",
        )
        ax.text(-0.4, 3.0, "queries", ha="right", va="center", fontsize=8, color="#555")
        ax.text(-0.4, 0.3, "cached", ha="right", va="center", fontsize=8, color="#555")
    fig.tight_layout()
    save(fig, NB, "gqa_sharing")


# --------------------------------------------------------------------- 2. one key, many queries
def shared_key_different_questions():
    """Two query heads read the SAME keys but weight different parts, so they pick different tokens."""
    rng = np.random.default_rng(3)
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    # 4-dim keys: dims 0-1 encode "is a noun", dims 2-3 encode "is 1 back".
    keys = np.array(
        [
            [0.1, 0.0, 0.0, 0.1],
            [1.0, 0.9, 0.0, 0.0],
            [0.0, 0.1, 0.1, 0.0],
            [0.0, 0.0, 0.1, 0.1],
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 0.1, 1.0, 0.9],
        ]
    )
    del rng
    q_noun = np.array([3.0, 3.0, 0.0, 0.0])  # head A asks: where is a noun?
    q_prev = np.array([0.0, 0.0, 3.0, 3.0])  # head B asks: what came just before?
    fig = plt.figure(figsize=(12.5, 4.6), dpi=150)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.35)
    ax_keys = fig.add_subplot(grid[0])
    im = ax_keys.imshow(keys, cmap="Oranges", vmin=0, vmax=1.1, aspect="auto")
    ax_keys.set_yticks(range(6), tokens)
    ax_keys.set_xticks(range(4), ["dim 0", "dim 1", "dim 2", "dim 3"], fontsize=8)
    ax_keys.set_title("ONE shared key head K\n(one row per cached token)", fontsize=10)
    ax_keys.axvline(1.5, color="white", linewidth=3)
    ax_keys.text(0.5, 6.0, "noun part", ha="center", va="top", fontsize=8, color=KEY)
    ax_keys.text(
        2.5, 6.0, "position part", ha="center", va="top", fontsize=8, color=KEY
    )
    del im
    for idx, (name, q, color) in enumerate(
        [
            ("head A, query (3, 3, 0, 0):\n'where is a noun?'", q_noun, QUERY),
            (
                "head B, query (0, 0, 3, 3):\n'what came just before?'",
                q_prev,
                HIGHLIGHT,
            ),
        ]
    ):
        ax = fig.add_subplot(grid[idx + 1])
        scores = keys @ q / math.sqrt(4)
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        bars = ax.barh(range(6), weights, color=color, alpha=0.85)
        ax.set_yticks(range(6), tokens)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("attention weight", fontsize=9)
        ax.set_title(name, fontsize=10, color=color)
        for bar, w in zip(bars, weights):
            ax.text(
                w + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}",
                va="center",
                fontsize=8,
            )
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Same keys, different questions: each head reads the part of the key that its query points at",
        fontsize=11,
        y=1.02,
    )
    save(fig, NB, "shared_key_different_questions")
    return keys, q_noun, q_prev


# --------------------------------------------------------------------- 3. repeat_kv in memory
def repeat_kv_layout():
    """h_kv = 2 cached heads become h = 8 heads: what repeat_kv writes, and the wrong order of .repeat."""
    fig, ax = canvas(22, 7.6)
    text(
        ax,
        (11, 7.3),
        "repeat_kv: from the cache (h_kv = 2 heads) to what a normal kernel expects (h = 8 heads)",
        size=11,
        weight="bold",
    )
    # cache
    matrix(
        ax,
        (0.5, 3.0),
        1,
        2,
        values=[["K0", "K1"]],
        cell_colors=[[HEAD_COLORS[0], HEAD_COLORS[1]]],
        label="the cache",
    )
    text(ax, (1.5, 2.55), "(B, h_kv = 2, S, d_k)", size=8, color="#555")
    arrow(ax, (2.7, 3.6), (5.3, 5.1))
    arrow(ax, (2.7, 3.4), (5.3, 1.5), color=HIGHLIGHT)
    text(ax, (9.5, 3.75), "correct: expand + reshape (above)", size=9)
    text(ax, (9.5, 3.15), "wrong: .repeat(1, g, 1, 1) (below)", size=9, color=HIGHLIGHT)
    good = [[f"K{j // 4}" for j in range(8)]]
    good_colors = [[HEAD_COLORS[j // 4] for j in range(8)]]
    matrix(ax, (5.5, 4.6), 1, 8, values=good, cell_colors=good_colors)
    for j in range(8):
        text(ax, (6.0 + j, 5.95), f"Q{j}", size=8, color=QUERY)
    text(
        ax,
        (14.2, 5.1),
        "✓ Q0-Q3 read K0, Q4-Q7 read K1",
        size=9,
        ha="left",
        color="#2E7D32",
    )
    bad = [[f"K{j % 2}" for j in range(8)]]
    bad_colors = [[HEAD_COLORS[j % 2] for j in range(8)]]
    matrix(ax, (5.5, 1.0), 1, 8, values=bad, cell_colors=bad_colors)
    for j in range(8):
        text(ax, (6.0 + j, 2.35), f"Q{j}", size=8, color=QUERY)
    text(
        ax,
        (14.2, 1.5),
        "✗ Q1 reads K1, but it belongs to group 0",
        size=9,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (9.5, 0.2),
        "The copy has h = 8 heads again: the kernel reads 4 times more bytes than the cache holds.",
        size=9,
        color="#555",
    )
    save(fig, NB, "repeat_kv_layout")


# --------------------------------------------------------------------- 4. grouped matmul
def grouped_matmul():
    """repeat_kv does g small products with copies; the grouped kernel stacks the g queries and does one."""
    fig, ax = canvas(26, 12.5)
    text(
        ax,
        (13, 12.2),
        "One decode step of one group: g = 4 query heads share the key head K0 (S = 6 cached tokens)",
        size=11.5,
        weight="bold",
    )
    # top: with copies
    text(
        ax,
        (0.3, 10.9),
        "with repeat_kv: 4 separate products, and 4 copies of K0 in memory",
        size=10,
        ha="left",
        color=HIGHLIGHT,
    )
    for j in range(4):
        x = 0.4 + j * 6.5
        matrix(ax, (x, 8.6), 1, 1, color=QUERY, values=[[f"q{j}"]])
        symbol(ax, (x + 1.5, 9.1), "@", 13)
        matrix(
            ax,
            (x + 2.0, 8.6),
            1,
            3,
            color=KEY,
            values=[["K0ᵀ", "copy", f"#{j + 1}"]],
            fontsize=7.5,
            alpha=0.55 if j else 0.85,
        )
        text(ax, (x + 2.6, 8.15), "1 row × S scores", size=7.5, color="#555")
    # bottom: grouped
    text(
        ax,
        (0.3, 6.9),
        "grouped: stack the 4 queries as the rows of ONE matrix, and read K0 once",
        size=10,
        ha="left",
        color="#2E7D32",
    )
    matrix(
        ax,
        (0.6, 1.4),
        4,
        1,
        color=QUERY,
        values=[["q0"], ["q1"], ["q2"], ["q3"]],
        shape="(g·T, d_k)",
    )
    symbol(ax, (2.6, 3.4), "@", 16)
    matrix(
        ax,
        (3.4, 2.9),
        1,
        6,
        color=KEY,
        values=[["k₀", "k₁", "k₂", "k₃", "k₄", "k₅"]],
        label="K0ᵀ, read once",
        shape="(d_k, S)",
    )
    symbol(ax, (10.4, 3.4), "=", 16)
    scores = [[f"q{r}·k{c}" for c in range(6)] for r in range(4)]
    matrix(
        ax,
        (11.2, 1.4),
        4,
        6,
        color=OUTPUT,
        values=scores,
        fontsize=7,
        shape="(g·T, S): one row of scores per query",
    )
    text(
        ax,
        (17.9, 4.6),
        "the same FLOPs: 4 rows × S scores\nin both versions",
        size=9,
        ha="left",
    )
    text(
        ax,
        (17.9, 2.6),
        "bytes of keys read from memory:\n4 × (S·d_k)   →   1 × (S·d_k)",
        size=9,
        ha="left",
        color="#2E7D32",
    )
    save(fig, NB, "grouped_matmul")


# --------------------------------------------------------------------- 5. decode bytes vs flops
def decode_roofline():
    """Arithmetic intensity of a decode step against the L40S ridge."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    groups = [1, 2, 4, 8, 16, 32]
    intensity = [2 * g / 2 for g in groups]  # bf16: b = 2
    ax.bar([str(g) for g in groups], intensity, color=QUERY, alpha=0.85)
    ax.axhline(210, color=HIGHLIGHT, linestyle="--")
    ax.text(
        5.4,
        200,
        "L40S ridge, bf16: ~210 FLOP/byte\n(below it, the chip waits for memory)",
        ha="right",
        va="top",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    for i, value in enumerate(intensity):
        ax.text(i, value * 1.12, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 400)
    ax.set_xlabel("group size g = h / h_kv   (1 = MHA)")
    ax.set_ylabel("FLOP per byte read")
    ax.set_title(
        "A decode step does I = 2g/b FLOPs per byte: far below the ridge for each g",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "decode_intensity")


# --------------------------------------------------------------------- 6. RMSNorm vs LayerNorm
def rms_vs_layer():
    x = np.array([1.0, 2.0, 3.0, 6.0])
    layer = (x - x.mean()) / x.std()
    rms = x / np.sqrt((x**2).mean())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), dpi=150, sharey=True)
    for ax, values, name, color in [
        (axes[0], x, "input x = (1, 2, 3, 6)", TEXT),
        (
            axes[1],
            layer,
            "LayerNorm: subtract the mean 3,\nthen divide by σ = 1.87",
            WEIGHT,
        ),
        (axes[2], rms, "RMSNorm: only divide by\nRMS = 3.54 (no shift)", QUERY),
    ]:
        bars = ax.bar(range(4), values, color=color, alpha=0.8)
        ax.set_ylim(-1.9, 6.9)
        ax.axhline(0, color="#888", linewidth=0.8)
        ax.set_xticks(range(4), ["x₀", "x₁", "x₂", "x₃"])
        ax.set_title(name, fontsize=9.5)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + 0.4,
                v + 0.15 if v >= 0 else v - 0.2,
                f"{v:.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].text(
        1.5,
        5.2,
        "same shape as x, only smaller:\nthe direction does not change",
        ha="center",
        fontsize=8.5,
        color=QUERY,
    )
    axes[1].text(
        1.5,
        5.2,
        "the shift changes the direction:\nx₀ and x₁ become negative",
        ha="center",
        fontsize=8.5,
        color=WEIGHT,
    )
    fig.tight_layout()
    save(fig, NB, "rms_vs_layer")


# --------------------------------------------------------------------- 7. RoPE clocks
def rope_clock():
    """The same distance gives the same angle between q and k, wherever the pair sits."""
    theta = 0.5
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), dpi=150)
    cases = [(2, 1), (5, 4), (3, 1)]
    for ax, (m, n) in zip(axes, cases):
        circle = plt.Circle((0, 0), 1, fill=False, color="#BBBBBB")
        ax.add_patch(circle)
        for pos, color, name in [(m, QUERY, f"q at m={m}"), (n, KEY, f"k at n={n}")]:
            angle = pos * theta
            ax.annotate(
                "",
                xy=(math.cos(angle), math.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2),
            )
            ax.text(
                1.18 * math.cos(angle),
                1.18 * math.sin(angle),
                name,
                color=color,
                ha="center",
                va="center",
                fontsize=8.5,
            )
        a0, a1 = sorted([n * theta, m * theta])
        arc = np.linspace(a0, a1, 30)
        ax.plot(0.35 * np.cos(arc), 0.35 * np.sin(arc), color=HIGHLIGHT, linewidth=2.2)
        middle = (a0 + a1) / 2
        ax.text(
            0.55 * math.cos(middle),
            0.55 * math.sin(middle),
            f"{math.degrees(a1 - a0):.0f}°",
            color=HIGHLIGHT,
            ha="center",
            va="center",
            fontsize=9,
            weight="bold",
        )
        score = math.cos((m - n) * theta)
        ax.set_title(
            f"q at {math.degrees(m * theta):.0f}°, k at {math.degrees(n * theta):.0f}°\nm − n = {m - n}:  q·k = {score:.3f}",
            fontsize=9.5,
        )
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.4, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(
        "RoPE turns q by m·θ and k by n·θ (θ = 0.5 here). The score sees only the angle between them.",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "rope_clock")


def rope_frequencies():
    """Each pair turns at its own speed: cos(m θ_i) over positions for four pairs."""
    positions = np.arange(0, 120)
    fig, ax = plt.subplots(figsize=(9, 3.0), dpi=150)
    for i, color in zip(range(4), [QUERY, KEY, VALUE, OUTPUT]):
        theta_i = 10000 ** (-2 * i / 8)
        ax.plot(positions, np.cos(positions * theta_i) + 2.6 * (3 - i), color=color)
        ax.text(
            122,
            2.6 * (3 - i) + 0.4,
            f"pair {i}: θ = {theta_i:g}\none turn every {2 * math.pi / theta_i:,.0f} positions",
            va="center",
            fontsize=8.5,
            color=color,
        )
    ax.set_yticks([])
    ax.set_xlabel("position m")
    ax.set_title(
        "cos(m·θ_i) for d_k = 8: fast pairs separate near positions, slow pairs separate far ones",
        fontsize=10,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlim(0, 120)
    save(fig, NB, "rope_frequencies")


def rope_layout():
    """Which dimensions form a pair, in the two layouts, and what rotate_half does."""
    fig, ax = canvas(20, 7.2)
    text(
        ax,
        (10, 6.9),
        "Which dimensions turn together (d_k = 8)? The number in each cell is its pair i.",
        size=11,
        weight="bold",
    )
    adjacent = [[0, 0, 1, 1, 2, 2, 3, 3]]
    half = [[0, 1, 2, 3, 0, 1, 2, 3]]
    text(ax, (0.2, 5.4), "RoFormer", size=10, ha="left")
    matrix(
        ax,
        (4, 5.0),
        1,
        8,
        values=adjacent,
        cell_colors=[[HEAD_COLORS[i] for i in adjacent[0]]],
    )
    text(ax, (0.2, 3.5), "half-split\n(Llama, Qwen)", size=10, ha="left")
    matrix(
        ax, (4, 3.1), 1, 8, values=half, cell_colors=[[HEAD_COLORS[i] for i in half[0]]]
    )
    for d in range(8):
        text(ax, (4.5 + d, 6.3), f"dim {d}", size=7, color="#666")
    text(ax, (0.2, 1.4), "rotate_half(x)", size=10, ha="left")
    labels = [["−x₄", "−x₅", "−x₆", "−x₇", "x₀", "x₁", "x₂", "x₃"]]
    matrix(
        ax,
        (4, 1.0),
        1,
        8,
        values=labels,
        cell_colors=[[HEAD_COLORS[i] for i in half[0]]],
        fontsize=8,
    )
    arrow(ax, (10.0, 2.95), (6.0, 2.15), curve=0.25, color="#666")
    arrow(ax, (6.0, 2.95), (10.0, 2.15), curve=-0.25, color="#666")
    text(
        ax,
        (13.4, 1.5),
        "each dim meets its partner i + d_k/2:\nx·cos + rotate_half(x)·sin turns each pair",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "rope_layout")


# --------------------------------------------------------------------- 8. SwiGLU
def swiglu_gate():
    """The output of one hidden unit over two input directions: GELU (one direction) vs SwiGLU (product)."""
    a = np.linspace(-3, 3, 121)
    b = np.linspace(-3, 3, 121)
    A, Bv = np.meshgrid(a, b)
    silu = A / (1 + np.exp(-A))
    swiglu = silu * Bv
    gelu = 0.5 * A * (1 + np.tanh(math.sqrt(2 / math.pi) * (A + 0.044715 * A**3)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for ax, values, name in [
        (axes[0], gelu, "GELU unit: GELU(x·a)\nchanges along ONE direction only"),
        (
            axes[1],
            swiglu,
            "SwiGLU unit: SiLU(x·a) · (x·b)\nlike the product (x·a)(x·b) where the gate is open",
        ),
    ]:
        image = ax.contourf(A, Bv, values, levels=21, cmap="RdBu_r", vmin=-6, vmax=6)
        ax.set_xlabel("x·a  (the gate direction)")
        ax.set_ylabel("x·b  (the value direction)")
        ax.set_title(name, fontsize=9.5)
        ax.axvline(0, color="white", linewidth=0.8)
        ax.axhline(0, color="white", linewidth=0.8)
    axes[1].text(
        -2.8,
        2.7,
        "x·a < 0: gate closed,\noutput ≈ 0",
        color=TEXT,
        fontsize=8.5,
        va="top",
    )
    axes[1].text(
        0.25,
        -2.0,
        "x·a > 0: gate open,\noutput ≈ (x·a)(x·b)",
        color="white",
        fontsize=8.5,
        va="top",
    )
    fig.colorbar(image, ax=axes, shrink=0.8, label="unit output")
    save(fig, NB, "swiglu_gate")


# --------------------------------------------------------------------- 9. key bias
def key_bias_shift():
    scores = np.array([1.0, 2.0, 0.5])
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), dpi=150)
    for ax, values, name in [
        (axes[0], scores, "scores (1, 2, 0.5)"),
        (axes[1], scores + 3, "scores + c = (4, 5, 3.5)"),
    ]:
        weights = np.exp(values - values.max())
        weights /= weights.sum()
        ax.bar(["key 0", "key 1", "key 2"], weights, color=KEY, alpha=0.85)
        for i, (s, w) in enumerate(zip(values, weights)):
            ax.text(i, w + 0.02, f"w = {w:.3f}", ha="center", fontsize=8.5)
            ax.text(i, -0.12, f"s = {s:g}", ha="center", fontsize=8.5, color="#555")
        ax.set_ylim(-0.18, 0.8)
        ax.set_title(name, fontsize=10)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "A key bias without RoPE adds the same c to each score of a row: the softmax weights do not change",
        fontsize=10,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "key_bias_shift")


# --------------------------------------------------------------------- 10. QK-norm
def qk_norm_logits():
    """The measured largest logit (from the notebook's run) with and without QK-norm."""
    steps = [1, 50, 150]
    runs = {
        "lr 1e-2": ([0.1, 94.9, 174.0], [3.5, 5.5, 10.0]),
        "lr 3e-2": ([0.1, 626.3, 1834.3], [3.5, 6.8, 16.3]),
        "lr 1e-1": ([0.1, 1859.5, 29631.9], [3.5, 11.4, 11.5]),
    }
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    for (name, (without, with_norm)), color in zip(
        runs.items(), [QUERY, KEY, HIGHLIGHT]
    ):
        ax.plot(steps, without, "o--", color=color, label=f"{name}, no QK-norm")
        ax.plot(
            steps, with_norm, "s-", color=color, label=f"{name}, QK-norm", alpha=0.7
        )
    ax.axhline(4, color="#888", linestyle=":")
    ax.text(150, 4.6, "√d_k = 4", ha="right", fontsize=8.5, color="#555")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("largest |attention logit|")
    ax.set_title(
        "Measured in Section 5: without the norm the logits explode, with it they stay near √d_k",
        fontsize=9.5,
    )
    ax.legend(fontsize=7.5, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "qk_norm_logits")


# --------------------------------------------------------------------- 11. mHC
def mhc_flow():
    """Read, compute, mix, write: one mHC step around a sublayer F, for n = 4 streams."""
    fig, ax = canvas(27, 10.5)
    text(
        ax,
        (13.5, 10.2),
        "One mHC step around a sublayer F, with n = 4 streams of width d",
        size=12,
        weight="bold",
    )
    streams = [
        ["x₁", "", "", "", ""],
        ["x₂", "", "", "", ""],
        ["x₃", "", "", "", ""],
        ["x₄", "", "", "", ""],
    ]
    matrix(ax, (0.5, 2.5), 4, 5, color=VALUE, values=streams, label="X  (n, d)")
    # read and compute
    box(ax, (7.0, 7.0), 4.2, 1.3, "1. read: h = Hpre · X", color="#DCE6F2", size=9.5)
    arrow(ax, (5.6, 6.0), (7.0, 7.6))
    matrix(ax, (12.0, 7.15), 1, 5, color=QUERY, values=[["h", "", "", "", ""]])
    text(ax, (14.5, 6.75), "(d): ONE vector", size=8)
    arrow(ax, (17.1, 7.65), (18.3, 7.65))
    box(ax, (18.3, 7.0), 3.4, 1.3, "2. F(h)", color="#E8E0F0", weight="bold")
    text(ax, (20.0, 8.75), "F runs once, at width d", size=8)
    # mix
    box(ax, (7.0, 2.9), 4.2, 1.3, "3. mix: Hres · X", color="#FBE5D6", size=9.5)
    arrow(ax, (5.6, 3.6), (7.0, 3.5))
    matrix(ax, (12.0, 1.5), 4, 5, color=VALUE, alpha=0.55)
    text(ax, (14.5, 1.1), "(n, d): weighted means of the streams", size=8)
    # write
    symbol(ax, (18.0, 3.5), "+", 20)
    arrow(ax, (20.0, 7.0), (18.3, 4.1))
    text(
        ax,
        (20.6, 5.6),
        "4. write Hpost[i] · F(h)\n    into each stream i",
        size=8.5,
        ha="left",
    )
    matrix(
        ax,
        (19.0, 1.5),
        4,
        4,
        color=OUTPUT,
        values=[
            ["x₁′", "", "", ""],
            ["x₂′", "", "", ""],
            ["x₃′", "", "", ""],
            ["x₄′", "", "", ""],
        ],
    )
    text(ax, (21.0, 1.1), "X′ (n, d)", size=9, weight="bold")
    save(fig, NB, "mhc_flow")


def sinkhorn_trace():
    M = np.array([[4.0, 1.0], [1.0, 1.0]])
    states = [("start", M.copy())]
    for it in range(1, 5):
        M = M / M.sum(0, keepdims=True)
        M = M / M.sum(1, keepdims=True)
        states.append((f"after iteration {it}", M.copy()))
    fig, axes = plt.subplots(1, len(states), figsize=(13, 3.0), dpi=150)
    for ax, (name, state) in zip(axes, states):
        ax.imshow(state / state.max(), cmap="Oranges", vmin=0, vmax=1.2)
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{state[r, c]:.3f}" if name != "start" else f"{state[r, c]:g}",
                    ha="center",
                    va="center",
                    fontsize=10,
                )
        col = state.sum(0)
        ax.set_title(name, fontsize=9.5)
        ax.set_xticks(
            [0, 1], [f"Σ={col[0]:.3f}", f"Σ={col[1]:.3f}"], fontsize=8, color=HIGHLIGHT
        )
        ax.set_yticks([])
    fig.suptitle(
        "Sinkhorn-Knopp: normalize the columns, then the rows, again and again. Column sums (red) go to 1.",
        fontsize=10,
        y=1.05,
    )
    fig.tight_layout()
    save(fig, NB, "sinkhorn_trace")


def mhc_gain():
    """Gain of a product of L mixing matrices: the same random draws as the 🔬 cell of Section 7."""
    import torch

    torch.manual_seed(
        0
    )  # the same seed and the same order of draws as the notebook cell
    n, depth = 4, 60
    identity = torch.eye(n)
    near_identity_logits = -4 * (1 - identity)
    product_hc, product_mhc = identity.clone(), identity.clone()
    gain_hc, gain_mhc = [], []
    for _ in range(depth):
        H_hc = identity + 0.15 * torch.randn(n, n)
        product_hc = H_hc @ product_hc
        M = torch.exp(near_identity_logits + torch.randn(n, n))
        M = M / M.amax()
        for _ in range(20):
            M = M / M.sum(dim=-2, keepdim=True)
            M = M / M.sum(dim=-1, keepdim=True)
        product_mhc = M @ product_mhc
        gain_hc.append(product_hc.abs().sum(-1).max().item())
        gain_mhc.append(product_mhc.abs().sum(-1).max().item())
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    layers = range(1, depth + 1)
    ax.plot(
        layers, gain_hc, color=HIGHLIGHT, label="unconstrained: H_res = I + 0.15·noise"
    )
    ax.plot(layers, gain_mhc, color=VALUE, label="doubly stochastic H_res (mHC)")
    ax.set_yscale("log")
    ax.set_xlabel("number of layers L")
    ax.set_ylabel("largest row sum of the product")
    ax.set_title(
        "The identity path multiplies L mixing matrices. Unconstrained, the gain grows with depth.",
        fontsize=9.5,
    )
    ax.legend(fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "mhc_gain")
    return gain_hc[-1], gain_mhc[-1]


# --------------------------------------------------------------------- 12. ablation budget
def param_budget():
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=150)
    rows = [("GPT", 65536, 131072), ("ModernGPT", 49152, 147456)]
    for i, (_name, attn, mlp) in enumerate(rows):
        ax.barh(i, attn, color=QUERY, alpha=0.85)
        ax.barh(i, mlp, left=attn, color=VALUE, alpha=0.85)
        ax.text(
            attn / 2,
            i,
            f"attention {attn:,}",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
        )
        ax.text(
            attn + mlp / 2,
            i,
            f"MLP {mlp:,}",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
        )
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xticks([0, 49152, 65536, 196608], ["0", "49,152", "65,536", "196,608"])
    ax.axvline(49152, color=HIGHLIGHT, linestyle=":", linewidth=1)
    ax.axvline(65536, color=HIGHLIGHT, linestyle=":", linewidth=1)
    ax.set_title(
        "Parameters of one block (d = 128). GQA frees 16,384 in attention, and SwiGLU spends them.",
        fontsize=9.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "param_budget")


def block_overview():
    fig, ax = canvas(16, 15)
    text(
        ax,
        (8, 14.7),
        "One modern block (numbers: the section of this notebook)",
        size=11,
        weight="bold",
    )
    steps = [
        (12.6, "x  (B, T, d): the residual stream", "#FFFFFF"),
        (11.2, "RMSNorm (1)", "#DCE6F2"),
        (9.8, "q_proj, k_proj, v_proj   no bias (5)", "#EAD9C6"),
        (8.4, "QK-norm (5), then RoPE (2) on q and k", "#DCE6F2"),
        (7.0, "attention with GQA (4)", "#FBE5D6"),
        (5.6, "o_proj, then + residual", "#EAD9C6"),
        (4.2, "RMSNorm (1)", "#DCE6F2"),
        (2.8, "SwiGLU MLP (3), then + residual", "#DFF0D8"),
        (1.4, "x to the next block", "#FFFFFF"),
    ]
    for y, label, color in steps:
        box(ax, (2.5, y), 9.0, 1.0, label, color=color, size=9.5)
    for (y0, _, _), (y1, _, _) in zip(steps[:-1], steps[1:]):
        arrow(ax, (7.0, y0), (7.0, y1 + 1.0))
    ax.plot(
        [11.5, 13.3, 13.3, 11.5], [13.1, 13.1, 6.1, 6.1], color=HIGHLIGHT, linewidth=1.5
    )
    ax.plot(
        [11.5, 13.3, 13.3, 11.5], [5.6, 5.6, 3.3, 3.3], color=HIGHLIGHT, linewidth=1.5
    )
    text(
        ax,
        (13.6, 9.6),
        "residual\n(or n streams:\nmHC, 7)",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    save(fig, NB, "block_overview")


# --------------------------------------------------------------------- 13. measured GQA results
def gqa_quality_vs_cache():
    """Validation loss against cache size, from the outputs of the notebook (2 seeds each)."""
    # From solutions/06_modern_block.ipynb, the 🔬 cell "GQA costs little quality".
    results = {
        8: (1.855, 1.847),
        4: (1.845, 1.854),
        2: (1.845, 1.854),
        1: (1.866, 1.856),
    }
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    for n_kv, losses in results.items():
        cache = 2 * n_kv * 16
        ax.scatter([cache, cache], losses, color=QUERY, zorder=3)
        ax.plot([cache, cache], losses, color=QUERY, alpha=0.4)
        mean = sum(losses) / 2
        name = {8: "MHA", 1: "MQA"}.get(n_kv, "GQA")
        ax.text(
            cache,
            max(losses) + 0.003,
            f"{name}\nh_kv = {n_kv}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        ax.scatter([cache], [mean], marker="_", s=300, color=HIGHLIGHT, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256], ["32", "64", "128", "256"])
    ax.set_xlabel("cached numbers per token and layer (log scale)")
    ax.set_ylabel("validation loss")
    ax.set_ylim(1.835, 1.885)
    ax.set_title(
        "Measured: GQA matches MHA within seed noise; MQA (8x smaller cache) is ~0.01 worse",
        fontsize=9.5,
    )
    ax.text(
        256,
        1.838,
        "blue: the 2 seeds   red: their mean",
        ha="right",
        fontsize=8,
        color="#555",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "gqa_quality_vs_cache")


def gqa_conversion():
    """Validation loss right after conversion and after 20 steps, from the outputs of the notebook."""
    # From solutions/06_modern_block.ipynb, the 🔬 cell "a converted model learns much faster".
    rows = [
        ("mean-pooled heads", 2.814, 2.259, VALUE),
        ("first head of each group", 2.532, 2.176, QUERY),
        ("random new heads", 2.920, 2.502, KEY),
        (
            "a new GQA model",
            4.284,
            3.242,
            HIGHLIGHT,
        ),  # 4.284: its loss at init (same seed)
    ]
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    for name, before, after, color in rows:
        style = "--" if name == "a new GQA model" else "-"
        ax.plot([0, 20], [before, after], style, color=color, marker="o", label=name)
        nudge = {"mean-pooled heads": 0.07, "first head of each group": -0.07}.get(
            name, 0
        )
        ax.text(
            20.6, after + nudge, f"{after:.2f}", va="center", fontsize=8.5, color=color
        )
    ax.axhline(1.855, color="#555", linestyle=":")
    ax.text(
        0.3,
        1.88,
        "the MHA model before conversion: 1.855",
        fontsize=8.5,
        color="#555",
        va="bottom",
    )
    ax.set_xticks(
        [0, 20], ["right after\nconversion", "after 20 steps\n(5% of training)"]
    )
    ax.set_xlim(-1, 25)
    ax.set_ylabel("validation loss")
    ax.set_title(
        "Converting MHA to GQA (h_kv = 2) keeps most of what the model learned",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "gqa_conversion")


def softmax_saturation():
    """One row of 4 logits, scaled up: the softmax goes one-hot and its gradient vanishes."""
    base = np.array([1.0, 0.6, 0.2, -0.3])
    scales = [1, 4, 16, 100]
    fig, axes = plt.subplots(1, len(scales), figsize=(12, 2.9), dpi=150, sharey=True)
    for ax, scale in zip(axes, scales):
        logits = base * scale
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        jacobian = np.diag(weights) - np.outer(weights, weights)
        gradient_size = np.abs(jacobian).sum()
        ax.bar(range(4), weights, color=KEY, alpha=0.85)
        ax.set_ylim(0, 1.1)
        ax.set_xticks(range(4), [f"{v:g}" for v in logits], fontsize=8)
        ax.set_title(
            f"largest logit {logits.max():g}\ngradient size {gradient_size:.3f}",
            fontsize=9.5,
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("softmax weight")
    fig.suptitle(
        "Scale up one row of logits: the softmax becomes one-hot, and the gradient it passes back goes to 0",
        fontsize=10,
        y=1.06,
    )
    fig.tight_layout()
    save(fig, NB, "softmax_saturation")


if __name__ == "__main__":
    block_overview()
    gqa_sharing()
    shared_key_different_questions()
    repeat_kv_layout()
    grouped_matmul()
    decode_roofline()
    rms_vs_layer()
    rope_clock()
    rope_frequencies()
    rope_layout()
    swiglu_gate()
    key_bias_shift()
    qk_norm_logits()
    mhc_flow()
    sinkhorn_trace()
    print("mhc gains at L = 60:", mhc_gain())
    param_budget()
    gqa_quality_vs_cache()
    gqa_conversion()
    softmax_saturation()
    print("saved the figures of notebook 06")
