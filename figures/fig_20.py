"""Figures of notebook 20 (multi-GPU serving). Run: .venv/bin/python figures/fig_20.py

The measured numbers come from the outputs of solutions/20_multi_gpu_serving.ipynb.
The model numbers are computed here with llmlab.collectives, the same code the notebook uses.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llmlab.collectives as cl  # noqa: E402

NB = "20"
RANK_COLORS = [HEAD_COLORS[0], HEAD_COLORS[1], HEAD_COLORS[2], HEAD_COLORS[4]]
GREEN = "#2E7D32"


# --------------------------------------------------------------------- 1. the layouts
def layouts_overview():
    """Six ways to use 2 GPUs: what each GPU holds, and what crosses the link."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), dpi=150)
    panels = [
        ("Replicas", ["full model", "full model"], "only requests", "nothing", VALUE),
        (
            "Tensor parallel (TP)",
            ["left half of\nevery weight", "right half of\nevery weight"],
            "2 all-reduces\nper layer",
            "(T, d) twice per layer",
            HIGHLIGHT,
        ),
        (
            "Pipeline parallel (PP)",
            ["layers 0 … L/2-1", "layers L/2 … L-1"],
            "activations,\nonce",
            "(T, d) once per boundary",
            QUERY,
        ),
        (
            "Expert parallel (EP)",
            ["experts 0-3\n(+ attention)", "experts 4-7\n(+ attention)"],
            "token rows,\n2 all-to-alls",
            "≈ k(p-1)/p rows per token",
            KEY,
        ),
        (
            "Context parallel (CP)",
            ["tokens 0 … T/2-1", "tokens T/2 … T-1"],
            "K, V blocks\naround a ring",
            "(p-1) K/V blocks",
            OUTPUT,
        ),
        (
            "Disaggregated (P/D)",
            ["prefill worker", "decode worker"],
            "KV cache,\nonce per request",
            "P · b_kv bytes",
            WEIGHT,
        ),
    ]
    for ax, (name, holds, moves, size, color) in zip(axes.flat, panels):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        ax.text(5, 5.8, name, ha="center", va="top", fontsize=11.5, weight="bold")
        for g, (x, hold) in enumerate(zip([0.3, 6.2], holds)):
            box(ax, (x, 1.6), 3.5, 2.8, color="#F4F4F4")
            ax.text(x + 1.75, 4.05, f"GPU {g}", ha="center", fontsize=9, color="#666")
            ax.text(x + 1.75, 2.8, hold, ha="center", va="center", fontsize=9.5)
        arrow(ax, (3.9, 3.2), (6.1, 3.2), color=color, style="<|-|>", width=2)
        ax.text(5, 3.45, moves, ha="center", va="bottom", fontsize=8.5, color=color)
        ax.text(5, 0.9, size, ha="center", va="center", fontsize=9, color="#444")
    fig.suptitle(
        "Six ways to split the work over 2 GPUs: what each GPU holds, and what crosses the link",
        fontsize=12,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "layouts_overview")


# --------------------------------------------------------------------- 2. collectives
def _cell(ax, x, y, label, color, w=1.0, h=0.8, alpha=0.9, size=8.5):
    ax.add_patch(
        plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="white", alpha=alpha)
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size)


def collectives():
    """Input and output on 3 ranks for all-reduce, reduce-scatter, all-gather, and all-to-all."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), dpi=150)
    parts = ["a", "b", "c"]
    light = ["#C9D6EC", "#F4D1BC", "#C7E3CD"]  # rank 0, 1, 2 inputs
    for ax in axes:
        ax.set_xlim(-1.2, 8.2)
        ax.set_ylim(-0.6, 4.6)
        ax.axis("off")
        ax.text(1.5, 3.5, "input", ha="center", fontsize=9, color="#555")
        ax.text(6.5, 3.5, "output", ha="center", fontsize=9, color="#555")
        for r in range(3):
            ax.text(-1.1, 2.4 - r * 1.1, f"rank {r}", fontsize=9, va="center")
            arrow(ax, (3.2, 2.4 - r * 1.1), (4.8, 2.4 - r * 1.1), color="#999")

    def row_y(r):
        return 2.0 - r * 1.1

    # all-reduce
    ax = axes[0]
    for r in range(3):
        for c, part in enumerate(parts):
            _cell(ax, c, row_y(r), f"{part}{r}", light[r])
            _cell(ax, 5 + c, row_y(r), f"Σ{part}", OUTPUT, alpha=0.6)
    ax.text(3.5, 4.4, "all-reduce (sum)", ha="center", fontsize=11, weight="bold")
    # reduce-scatter
    ax = axes[1]
    for r in range(3):
        for c, part in enumerate(parts):
            _cell(ax, c, row_y(r), f"{part}{r}", light[r])
        _cell(ax, 5 + r, row_y(r), f"Σ{parts[r]}", OUTPUT, alpha=0.6)
    ax.text(3.5, 4.4, "reduce-scatter", ha="center", fontsize=11, weight="bold")
    # all-gather
    ax = axes[2]
    for r in range(3):
        _cell(ax, r, row_y(r), parts[r], light[r])
        for c, part in enumerate(parts):
            _cell(ax, 5 + c, row_y(r), part, light[c])
    ax.text(3.5, 4.4, "all-gather", ha="center", fontsize=11, weight="bold")
    # all-to-all
    ax = axes[3]
    for r in range(3):
        for q in range(3):
            _cell(ax, q, row_y(r), f"{r}→{q}", light[r], size=8)
            _cell(ax, 5 + q, row_y(r), f"{q}→{r}", light[q], size=8)
    ax.text(3.5, 4.4, "all-to-all", ha="center", fontsize=11, weight="bold")
    axes[0].text(3.5, -0.45, "every rank gets the full sum", ha="center", fontsize=8.5)
    axes[1].text(
        3.5, -0.45, "rank r gets only part r of the sum", ha="center", fontsize=8.5
    )
    axes[2].text(3.5, -0.45, "every rank gets every part", ha="center", fontsize=8.5)
    axes[3].text(
        3.5, -0.45, "block r→q goes from rank r to rank q", ha="center", fontsize=8.5
    )
    fig.suptitle(
        "The collectives of this notebook on 3 ranks (the color says which rank the data came from)",
        fontsize=12,
        weight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "collectives")


# --------------------------------------------------------------------- 3. ring all-reduce trace
def ring_trace(p=3):
    """Run the index rule of Exercise 1 on sets of contributions. Returns the states and sends."""
    chunks = [[{r} for _ in range(p)] for r in range(p)]  # chunks[rank][index]
    states, sends = [[[set(c) for c in row] for row in chunks]], []
    for step in range(p - 1):  # reduce-scatter
        moved = []
        new = [[set(c) for c in row] for row in chunks]
        for r in range(p):
            left = (r - 1) % p
            i_recv = (r - step - 1) % p
            assert (left - step) % p == i_recv  # the left neighbor sends this index
            new[r][i_recv] = chunks[r][i_recv] | chunks[left][i_recv]
            moved.append((r - step) % p)
        chunks = new
        states.append([[set(c) for c in row] for row in chunks])
        sends.append(("reduce-scatter", step, moved))
    for step in range(p - 1):  # all-gather
        moved = []
        new = [[set(c) for c in row] for row in chunks]
        for r in range(p):
            left = (r - 1) % p
            i_recv = (r - step) % p
            new[r][i_recv] = set(chunks[left][i_recv])
            moved.append((r - step + 1) % p)
        chunks = new
        states.append([[set(c) for c in row] for row in chunks])
        sends.append(("all-gather", step, moved))
    full = set(range(p))
    assert all(c == full for row in chunks for c in row)
    return states, sends


def ring_allreduce_steps():
    """p = 3: the chunks of each rank after each of the 2(p-1) = 4 steps."""
    p = 3
    states, sends = ring_trace(p)
    letters = "abc"
    titles = ["start: each rank has its own vector"] + [
        f"{phase} step {step}: rank r sends chunk {('(r-s)' if phase[0] == 'r' else '(r-s+1)')} % p"
        for phase, step, _ in sends
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.4), dpi=150)
    for k, (ax, state) in enumerate(zip(axes, states)):
        ax.set_xlim(-1.3, 3.9)
        ax.set_ylim(-1.3, 4.3)
        ax.axis("off")
        ax.set_title(
            titles[k].replace(": rank", ":\nrank"), fontsize=8.5, loc="left", pad=2
        )
        for r in range(p):
            y = 2.6 - r * 1.3
            ax.text(-1.2, y + 0.45, f"rank {r}", fontsize=9, va="center")
            for i in range(p):
                contributions = state[r][i]
                if len(contributions) == p:
                    label, color, alpha = f"Σ{letters[i]}", OUTPUT, 0.85
                else:
                    label = "+".join(f"{letters[i]}{q}" for q in sorted(contributions))
                    color, alpha = RANK_COLORS[min(contributions)], 0.25 + 0.3 * (
                        len(contributions) - 1
                    )
                changed = k > 0 and state[r][i] != states[k - 1][r][i]
                ax.add_patch(
                    plt.Rectangle(
                        (i * 1.2, y),
                        1.1,
                        0.9,
                        facecolor=color,
                        alpha=alpha,
                        edgecolor=HIGHLIGHT if changed else "white",
                        linewidth=2.2 if changed else 1,
                    )
                )
                ax.text(
                    i * 1.2 + 0.55,
                    y + 0.45,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if len(contributions) == p else TEXT,
                )
        if k > 0:
            moved = sends[k - 1][2]
            ax.text(
                1.75,
                -1.0,
                "sent: "
                + ", ".join(
                    f"r{r}→r{(r + 1) % p}: {letters[i]}" for r, i in enumerate(moved)
                ),
                ha="center",
                fontsize=8,
                color="#444",
            )
    fig.suptitle(
        "Ring all-reduce on p = 3 ranks (chunks a, b, c): each step, every rank passes ONE chunk "
        "to the right. Red border = changed in this step.",
        fontsize=11,
        weight="bold",
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "ring_allreduce_steps")


# --------------------------------------------------------------------- 4. alpha-beta fit
# From the output of the 🔬 alpha-beta cell of solutions/20_multi_gpu_serving.ipynb.
SIZES = [2**k for k in range(4, 25, 2)]
PINGPONG_US = [86, 94, 102, 92, 80, 86, 98, 151, 376, 1088, 3433]
ALPHA_PP, BW_PP = 88e-6, 4.46e9


def alpha_beta_fit():
    """The measured ping-pong, the fitted line, and its two regimes."""
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=150)
    n = np.array(SIZES, dtype=float)
    ax.loglog(
        n, np.array(PINGPONG_US) * 1e-6, "o", color=QUERY, label="ping-pong, measured"
    )
    grid = np.logspace(1, 7.5, 200)
    ax.loglog(
        grid, ALPHA_PP + grid / BW_PP, "-", color=QUERY, alpha=0.6, label="α + nβ (fit)"
    )
    ax.loglog(
        grid, np.full_like(grid, ALPHA_PP), ":", color=KEY, label="α alone = 88 µs"
    )
    ax.loglog(grid, grid / BW_PP, ":", color=VALUE, label="nβ alone (4.46 GB/s)")
    n_star = ALPHA_PP * BW_PP
    ax.axvline(n_star, color="#999", lw=0.8)
    ax.text(
        n_star * 1.15,
        2.2e-3,
        f"n* = α/β ≈ {n_star / 1024:.0f} KiB:\nhere both terms are equal",
        fontsize=8.5,
        color="#444",
    )
    ax.text(30, 1.4e-4, "latency-bound:\nsize barely matters", fontsize=9, color=KEY)
    ax.text(
        3e6,
        3.2e-5,
        "bandwidth-bound:\n4× bytes ≈ 4× time",
        fontsize=9,
        color=VALUE,
        ha="center",
    )
    ax.set_xlabel("message size n (bytes)")
    ax.set_ylabel("time of one message (s)")
    ax.set_ylim(2e-5, 1e-2)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(
        "One message costs α + nβ: a fixed fee, plus a price per byte (gloo, loopback, this laptop)",
        fontsize=10.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "alpha_beta_fit")
    return n_star


def ring_vs_tree():
    """Model time of ring and tree all-reduce on 8 ranks, for two links."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    sizes = np.array([2.0**k for k in range(4, 34)])
    cases = [
        ("NVLink 4: α = 5 µs, 450 GB/s", 5e-6, cl.LINKS["NVLink 4 (H100 SXM)"].bw),
        (
            "Ethernet 5 Gbps: α = 50 µs, 0.625 GB/s",
            50e-6,
            cl.LINKS["Ethernet 5 Gbps (g6e.2xlarge)"].bw,
        ),
    ]
    for ax, (name, alpha, bw) in zip(axes, cases):
        ring = [cl.ring_all_reduce_time(n, 8, alpha, 1 / bw) for n in sizes]
        tree = [cl.tree_all_reduce_time(n, 8, alpha, 1 / bw) for n in sizes]
        ax.loglog(sizes, ring, "-", color=QUERY, label="ring: 14α + 1.75 nβ")
        ax.loglog(sizes, tree, "-", color=KEY, label="tree: 6α + 6 nβ")
        cross = next(n for n, r, t in zip(sizes, ring, tree) if r < t)
        ax.axvline(cross, color="#999", lw=0.8, ls="--")
        ax.text(
            cross / 1.4,
            0.55,
            f"ring faster\nfrom {cross / 1024:.0f} KiB",
            fontsize=8.5,
            ha="right",
            transform=ax.get_xaxis_transform(),
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("message size n (bytes)")
        ax.legend(fontsize=8, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("all-reduce time, model (s)")
    fig.suptitle(
        "p = 8: the tree takes fewer steps (wins when α dominates), "
        "the ring sends fewer bytes (wins when nβ dominates)",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "ring_vs_tree")


# --------------------------------------------------------------------- 5. Megatron MLP
def megatron_mlp():
    """X @ [A0 | A1] -> GELU locally -> @ [B0 ; B1] -> partial Y on each rank -> all-reduce."""
    fig, ax = canvas(33, 14)
    text(
        ax,
        (16.5, 13.6),
        "Megatron MLP on p = 2 ranks (T = 3, d = 4, d_ff = 8): split A by columns, B_W by rows",
        size=11.5,
        weight="bold",
    )
    c0, c1 = RANK_COLORS[0], RANK_COLORS[1]
    for r, (y0, color) in enumerate([(8.0, c0), (2.0, c1)]):
        text(
            ax,
            (0.1, y0 + 3.5),
            f"rank {r}",
            size=10,
            ha="left",
            weight="bold",
            color=color,
        )
        matrix(ax, (0.3, y0), 3, 4, color="#999999", label="X", shape="(T, d)")
        symbol(ax, (5.0, y0 + 1.5), "@")
        matrix(
            ax,
            (5.8, y0 - 0.5),
            4,
            4,
            color=color,
            label=f"A_{r}",
            shape="(d, d_ff/p)",
        )
        arrow(
            ax, (10.2, y0 + 1.5), (11.6, y0 + 1.5), label="GELU", label_offset=(0, 0.1)
        )
        matrix(
            ax,
            (11.9, y0),
            3,
            4,
            color=color,
            alpha=0.55,
            label=f"H_{r}",
            shape="(T, d_ff/p)",
        )
        symbol(ax, (16.6, y0 + 1.5), "@")
        matrix(
            ax,
            (17.4, y0 - 0.5),
            4,
            4,
            color=color,
            label=f"B_W,{r}",
            shape="(d_ff/p, d)",
        )
        symbol(ax, (22.1, y0 + 1.5), "=")
        matrix(
            ax,
            (22.9, y0),
            3,
            4,
            color=color,
            alpha=0.35,
            label=f"Y_{r} (partial)",
            shape="(T, d)",
        )
    text(
        ax,
        (14.2, 0.25),
        "no communication up to here: each rank owns whole hidden units, so the GELU is local",
        size=9,
        color=GREEN,
    )
    arrow(ax, (27.1, 9.5), (28.6, 7.3), color=HIGHLIGHT)
    arrow(ax, (27.1, 3.5), (28.6, 5.7), color=HIGHLIGHT)
    matrix(ax, (28.4, 5.0), 3, 4, color=OUTPUT, label="", shape="")
    text(ax, (30.4, 8.6), "all-reduce\nY = Y_0 + Y_1", size=9, color=HIGHLIGHT)
    text(ax, (30.4, 4.2), "(T, d), on\nboth ranks", size=8.5, color="#555")
    save(fig, NB, "megatron_mlp")


def why_columns():
    """Row split needs a sum before the GELU; column split does not. With a numeric check."""
    gelu = lambda z: 0.5 * z * (1 + math.erf(z / math.sqrt(2)))  # noqa: E731
    a, b = -1.0, 2.0  # two partial sums X1A1 and X2A2 of one hidden unit
    whole, split = gelu(a + b), gelu(a) + gelu(b)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")
    ax = axes[0]
    ax.text(
        5,
        6.8,
        "✗ split A by ROWS (and X by columns)",
        ha="center",
        va="top",
        fontsize=11,
        weight="bold",
        color=HIGHLIGHT,
    )
    box(ax, (0.3, 4.2), 3.2, 1.2, "rank 0: X₁A₁", color="#C9D6EC")
    box(ax, (6.5, 4.2), 3.2, 1.2, "rank 1: X₂A₂", color="#F4D1BC")
    ax.text(
        5,
        4.8,
        "each is only a PART\nof every hidden unit",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    box(
        ax,
        (2.8, 2.4),
        4.4,
        1.0,
        "all-reduce:  XA = X₁A₁ + X₂A₂",
        color="#F6D5D6",
        edge=HIGHLIGHT,
        size=9,
    )
    arrow(ax, (1.9, 4.2), (3.5, 3.4))
    arrow(ax, (8.1, 4.2), (6.5, 3.4))
    box(ax, (3.3, 0.9), 3.4, 0.9, "GELU, then …", size=9)
    arrow(ax, (5, 2.4), (5, 1.8))
    ax.text(
        5,
        0.35,
        f"why: GELU({a:g} + {b:g}) = {whole:.3f}, but GELU({a:g}) + GELU({b:g}) = {split:.3f}",
        ha="center",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    ax = axes[1]
    ax.text(
        5,
        6.8,
        "✓ split A by COLUMNS",
        ha="center",
        va="top",
        fontsize=11,
        weight="bold",
        color=GREEN,
    )
    box(
        ax,
        (0.3, 4.2),
        3.2,
        1.2,
        "rank 0: XA₀\n(hidden units 0-3)",
        color="#C9D6EC",
        size=9,
    )
    box(
        ax,
        (6.5, 4.2),
        3.2,
        1.2,
        "rank 1: XA₁\n(hidden units 4-7)",
        color="#F4D1BC",
        size=9,
    )
    ax.text(
        5, 4.8, "each hidden unit\nis COMPLETE", ha="center", va="center", fontsize=8.5
    )
    box(ax, (0.3, 2.4), 3.2, 1.0, "GELU, local", size=9)
    box(ax, (6.5, 2.4), 3.2, 1.0, "GELU, local", size=9)
    arrow(ax, (1.9, 4.2), (1.9, 3.4))
    arrow(ax, (8.1, 4.2), (8.1, 3.4))
    box(
        ax,
        (2.3, 0.6),
        5.4,
        1.0,
        "@ B_W rows, then ONE all-reduce",
        color="#D5EBD9",
        edge=GREEN,
        size=9,
    )
    arrow(ax, (1.9, 2.4), (3.0, 1.6))
    arrow(ax, (8.1, 2.4), (7.0, 1.6))
    fig.suptitle(
        "A nonlinearity can't be applied to a partial sum, so the split must keep each hidden unit whole",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "why_columns")
    return whole, split


# --------------------------------------------------------------------- 6. TP attention split
def tp_attention_split():
    """qkv weight rows [Q h0..h3 | K h0..h3 | V h0..h3]: the right part for rank 0, and the trap."""
    fig, ax = canvas(27, 9.5)
    text(
        ax,
        (13.5, 9.2),
        "Splitting qkv.weight (3C, C) by heads: h = 4 heads, p = 2 ranks (one cell = d_k rows)",
        size=11.5,
        weight="bold",
    )
    labels = [f"{m}{h}" for m in "QKV" for h in range(4)]
    role = {"Q": QUERY, "K": KEY, "V": VALUE}

    def strip(x, y, keep, title_text, title_color):
        for i, lab in enumerate(labels):
            kept = keep(i)
            ax.add_patch(
                plt.Rectangle(
                    (x + i, y),
                    1,
                    1,
                    facecolor=role[lab[0]] if kept else MASKED,
                    alpha=0.9 if kept else 0.6,
                    edgecolor="white",
                )
            )
            ax.text(
                x + i + 0.5,
                y + 0.5,
                lab,
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if kept else "#777",
            )
        text(ax, (x, y + 1.5), title_text, size=9.5, ha="left", color=title_color)

    strip(
        0.5,
        6.4,
        lambda i: True,
        "the full weight, rows in order Q, K, V; head j = rows j·d_k … (j+1)·d_k - 1",
        TEXT,
    )
    strip(
        0.5,
        3.7,
        lambda i: i % 4 < 2,
        "✓ rank 0: split each of W_Q, W_K, W_V by its own rows → heads 0, 1 of Q, K, and V",
        GREEN,
    )
    strip(
        0.5,
        1.0,
        lambda i: i < 6,
        "✗ chunk the whole (3C, C) at once → all of Q, plus half of K, and no V",
        HIGHLIGHT,
    )
    # proj split
    text(ax, (16.5, 6.0), "proj.weight (C, C): split by COLUMNS", size=9.5, ha="left")
    for h in range(4):
        kept = h < 2
        ax.add_patch(
            plt.Rectangle(
                (17.0 + h * 1.2, 2.3),
                1.1,
                3.0,
                facecolor=OUTPUT if kept else MASKED,
                alpha=0.85 if kept else 0.6,
                edgecolor="white",
            )
        )
        text(
            ax,
            (17.55 + h * 1.2, 3.8),
            f"h{h}",
            size=8.5,
            color="white" if kept else "#777",
        )
    text(
        ax,
        (19.2, 1.8),
        "rank 0 keeps the columns that\nread its heads 0, 1: (C, C/p)",
        size=8.5,
        color="#444",
    )
    text(
        ax,
        (24.0, 3.8),
        "head outputs ×\nproj columns\n= partial Y\n→ all-reduce",
        size=8.5,
        color=HIGHLIGHT,
        ha="left",
    )
    save(fig, NB, "tp_attention_split")


# --------------------------------------------------------------------- 7. TP cost on links
# From the output of the 🔬 TP cell of solutions/20_multi_gpu_serving.ipynb (tok/s, ms).
TP_TABLE = {
    "Ethernet 5 Gbps": {
        "decode, batch 1": [(22.1, 90), (17.3, 58), (22.2, 90)],
        "decode, batch 64": [(27.5, 4659), (60.4, 1059), (28.3, 4659)],
        "prefill, 2048 tokens": [(172.3, 23766), (1407.1, 1455), (195.9, 23766)],
    },
    "EFA 100 Gbps": {
        "decode, batch 1": [(22.1, 90), (16.7, 60), (22.2, 90)],
        "decode, batch 64": [(27.5, 4659), (21.4, 2992), (27.6, 4659)],
        "prefill, 2048 tokens": [(172.3, 23766), (157.5, 13000), (173.6, 23766)],
    },
    "PCIe Gen4 x16": {
        "decode, batch 1": [(22.1, 90), (16.7, 60), (22.2, 90)],
        "decode, batch 64": [(27.5, 4659), (20.1, 3178), (27.5, 4659)],
        "prefill, 2048 tokens": [(172.3, 23766), (117.5, 17435), (172.9, 23766)],
    },
}


def tp_link_cost():
    """Throughput of TP=2 relative to 2 replicas, and batch-1 latency, per link (model output)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4), dpi=150)
    links = list(TP_TABLE)
    cases = ["decode, batch 64", "prefill, 2048 tokens"]
    width = 0.35
    ax = axes[0]
    for k, case in enumerate(cases):
        rel = [
            TP_TABLE[link][case][1][1] / TP_TABLE[link][case][0][1] for link in links
        ]
        bars = ax.bar(
            np.arange(3) + (k - 0.5) * width,
            rel,
            width,
            label=case,
            color=[QUERY, KEY][k],
        )
        for bar, value in zip(bars, rel):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.0%}",
                ha="center",
                fontsize=8,
            )
    ax.axhline(1, color="#999", ls=":")
    ax.text(
        2.45, 1.02, "2 replicas = PP=2 = 100%", fontsize=8, ha="right", color="#555"
    )
    ax.set_xticks(range(3), links, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("TP=2 throughput / 2 replicas")
    ax.set_title("Throughput: TP pays for its all-reduces", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    one = [TP_TABLE[link]["decode, batch 1"][0][0] for link in links]
    tp = [TP_TABLE[link]["decode, batch 1"][1][0] for link in links]
    b1 = ax.bar(
        np.arange(3) - width / 2, one, width, label="1 GPU (= replica)", color=VALUE
    )
    b2 = ax.bar(np.arange(3) + width / 2, tp, width, label="TP=2", color=HIGHLIGHT)
    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{bar.get_height():.1f}",
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(3), links, fontsize=9)
    ax.set_ylabel("latency of one decode step (ms)")
    ax.set_ylim(0, 27)
    ax.set_title("Latency at batch 1: TP wins even on Ethernet", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Roofline model, Qwen2.5-7B on 2 L40S: TP trades throughput for latency, and the link sets the price",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "tp_link_cost")


# --------------------------------------------------------------------- 8. pipeline schedule
def pipeline_dependencies():
    """Unequal stages [1, 3, 2], m = 5: the Gantt chart, and the two arrows into one cell."""
    stage_times, m = [1.0, 3.0, 2.0], 5
    makespan, start = cl.pipeline_forward(stage_times, m)
    assert abs(makespan - (sum(stage_times) + (m - 1) * max(stage_times))) < 1e-9
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=150)
    for j in range(m):
        for s, t in enumerate(stage_times):
            ax.barh(
                s, t, left=start[j][s], color=HEAD_COLORS[j], edgecolor="k", alpha=0.85
            )
            ax.text(
                start[j][s] + t / 2,
                s,
                f"mb {j}",
                ha="center",
                va="center",
                fontsize=8,
                color="white",
            )
    # the two dependencies of microbatch 2 on stage 2
    j, s = 2, 2
    ax.annotate(
        "",
        xy=(start[j][s], s - 0.15),
        xytext=(start[j][s - 1] + stage_times[s - 1], s - 1 + 0.3),
        arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT, lw=1.6),
    )
    ax.annotate(
        "",
        xy=(start[j][s], s + 0.3),
        xytext=(start[j - 1][s] + stage_times[s], s + 0.3),
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.6),
    )
    ax.text(
        start[j][s] + 0.1,
        2.65,
        f"start[2][2] = max(end[2][1] = {start[j][s - 1] + 3:.0f},  "
        f"end[1][2] = {start[j - 1][s] + 2:.0f}) = {start[j][s]:.0f}",
        fontsize=8.5,
        color=TEXT,
    )
    ax.set_yticks(
        range(3), [f"stage {s}  (t = {t:g})" for s, t in enumerate(stage_times)]
    )
    ax.invert_yaxis()
    ax.set_ylim(2.9, -0.6)
    ax.set_xlabel("time")
    ax.set_xlim(0, makespan + 0.5)
    ax.axvline(makespan, color="#999", ls=":")
    ax.text(
        makespan - 0.1,
        -0.45,
        f"makespan = Σt + (m-1)·max t = 6 + 4·3 = {makespan:g}",
        ha="right",
        fontsize=8.5,
    )
    ax.set_title(
        "A microbatch starts when its input is ready (red) AND the stage is free (green). "
        "The slow stage 1 sets the pace.",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "pipeline_dependencies")
    return makespan


def pp_decode_gantt():
    """PP = 4 decode: 1 batch in flight leaves 3 stages idle; 4 batches fill the pipeline."""
    p, comm, steps = 4, 0.05, 3
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.2), dpi=150, sharey=True)
    for ax, n_batches in zip(axes, [1, 4]):
        free, ready = [0.0] * p, [0.0] * n_batches
        for k in range(steps):
            for b in range(n_batches):  # the same loop as cl.pipeline_decode
                t = ready[b]
                for s in range(p):
                    begin = max(t, free[s])
                    t = begin + 1.0
                    free[s] = t
                    ax.barh(
                        s,
                        1.0,
                        left=begin,
                        color=HEAD_COLORS[b],
                        edgecolor="k",
                        alpha=0.35 + 0.2 * k,
                    )
                    ax.text(
                        begin + 0.5,
                        s,
                        f"b{b}·{k}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        clip_on=True,
                    )
                    if s < p - 1:
                        t += comm
                ready[b] = t
        _, util = cl.pipeline_decode([1.0] * p, n_batches, 50, comm)
        ax.set_title(
            f"{n_batches} batch(es) in flight: utilization {util:.1%} (50 steps)",
            fontsize=10,
        )
        ax.set_xlabel("time (stage times)")
        ax.set_xlim(0, 14.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(p), [f"stage {s}" for s in range(p)])
    axes[0].invert_yaxis()
    axes[0].annotate(
        "step 1 waits for\nthe token of step 0",
        xy=(4.15, 0),
        xytext=(8.45, 2.75),
        fontsize=8,
        arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT),
        color=HIGHLIGHT,
    )
    fig.suptitle(
        "Pipeline decoding, p = 4 (label b·k = batch b, decode step k)",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "pp_decode_gantt")


# --------------------------------------------------------------------- 9. EP all-to-all
# From the output of the EP cell of solutions/20_multi_gpu_serving.ipynb.
EP_TRAFFIC = [[33, 25, 36, 34], [31, 35, 27, 35], [27, 36, 36, 29], [30, 35, 37, 26]]


def ep_alltoall():
    """The measured traffic matrix, with the diagonal (rows that stay home) marked."""
    traffic = np.array(EP_TRAFFIC)
    fig = plt.figure(figsize=(12, 4.2), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], wspace=0.3)
    ax = fig.add_subplot(grid[0])
    ax.imshow(traffic, cmap="Oranges", vmin=0, vmax=45)
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                traffic[i, j],
                ha="center",
                va="center",
                fontsize=10,
                weight="bold" if i == j else "normal",
            )
            if i == j:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=GREEN, lw=2.5
                    )
                )
    ax.set_xticks(range(4), [f"to {j}" for j in range(4)])
    ax.set_yticks(range(4), [f"from {i}" for i in range(4)])
    off = 1 - np.trace(traffic) / traffic.sum()
    ax.set_title(
        f"token rows sent, traffic[src, dst]\n{off:.0%} leave their rank (green = stay)",
        fontsize=10,
    )
    ax2 = fig.add_subplot(grid[1])
    ax2.set_xlim(0, 11.2)
    ax2.set_ylim(0, 6)
    ax2.axis("off")
    steps = [
        ("router: k = 2\nexperts/token", "#EEEEEE"),
        ("dispatch\nall-to-all", "#F4D1BC"),
        ("local experts\nrun their rows", "#EEEEEE"),
        ("combine\nall-to-all", "#F4D1BC"),
        ("weighted sum\nper token", "#EEEEEE"),
    ]
    for i, (lab, color) in enumerate(steps):
        box(ax2, (0.1 + i * 2.25, 2.4), 2.0, 1.5, lab, color=color, size=8)
        if i < 4:
            arrow(ax2, (2.1 + i * 2.25, 3.15), (2.35 + i * 2.25, 3.15))
    ax2.text(
        5.6,
        1.6,
        "each token sends ≈ k·(p-1)/p = 2·3/4 = 1.5 rows of d values out, and gets 1.5 back",
        ha="center",
        fontsize=8.5,
    )
    ax2.text(
        5.6,
        5.0,
        "One MoE layer with expert parallelism on 4 ranks (64 tokens each)",
        ha="center",
        fontsize=10.5,
        weight="bold",
    )
    save(fig, NB, "ep_alltoall")
    return off


# --------------------------------------------------------------------- 10. ring attention
def ring_attention_steps():
    """p = 4: which K/V block rank i holds at step s, and what the causal mask does with it."""
    p = 4
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=150)
    ax = axes[0]
    ax.set_xlim(-1.4, p + 0.2)
    ax.set_ylim(-1.0, p + 1.2)
    ax.axis("off")
    for s in range(p):
        ax.text(s + 0.5, p + 0.3, f"step {s}", ha="center", fontsize=9)
        for i in range(p):
            j = (i - s) % p
            if j > i:
                color, note = MASKED, "skip"
            elif j == i:
                color, note = KEY, "mask"
            else:
                color, note = VALUE, "full"
            ax.add_patch(
                plt.Rectangle(
                    (s, p - 1 - i),
                    0.95,
                    0.95,
                    facecolor=color,
                    alpha=0.85,
                    edgecolor="white",
                )
            )
            ax.text(
                s + 0.47,
                p - 1 - i + 0.6,
                f"K{j}V{j}",
                ha="center",
                va="center",
                fontsize=8.5,
            )
            ax.text(
                s + 0.47,
                p - 1 - i + 0.25,
                note,
                ha="center",
                va="center",
                fontsize=7,
                color="#333",
            )
    for i in range(p):
        ax.text(
            -0.15,
            p - 1 - i + 0.47,
            f"rank {i} (Q{i})",
            ha="right",
            va="center",
            fontsize=9,
        )
    ax.text(
        p / 2,
        -0.6,
        "step s: rank i holds block j = (i - s) mod p",
        ha="center",
        fontsize=9,
    )
    ax.set_title("Causal ring attention: what each rank computes", fontsize=10)
    # right: the ring itself
    ax = axes[1]
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.3, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    angles = [math.pi / 2 - k * math.pi / 2 for k in range(p)]
    pos = [(1.5 * math.cos(a), 1.5 * math.sin(a)) for a in angles]
    for i, (x, y) in enumerate(pos):
        ax.add_patch(plt.Circle((x, y), 0.45, color=RANK_COLORS[i], alpha=0.85))
        ax.text(
            x, y, f"rank {i}\nQ{i}", ha="center", va="center", fontsize=8, color="white"
        )
        nx, ny = pos[(i + 1) % p]
        arrow(
            ax,
            (x + (nx - x) * 0.3, y + (ny - y) * 0.3),
            (x + (nx - x) * 0.7, y + (ny - y) * 0.7),
            color=KEY,
            width=1.8,
        )
    ax.text(
        0,
        0.15,
        "K, V blocks\nmove right",
        ha="center",
        va="center",
        fontsize=9,
        color=KEY,
    )
    ax.text(0, -0.55, "Q stays home", ha="center", va="center", fontsize=9, color=QUERY)
    ax.text(
        0,
        -2.2,
        "while block s is used, block s+1 is on the wire",
        ha="center",
        fontsize=8.5,
    )
    fig.suptitle(
        "Ring attention, p = 4: each rank sees every K/V block once, in a different order",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "ring_attention_steps")


def online_softmax_merge():
    """One query, two key blocks of 2 keys, scalar values: the running m, ell, O after each block."""
    blocks = [([1.0, 2.0], [10.0, 20.0]), ([3.0, 0.0], [30.0, 40.0])]
    m, ell, o = -math.inf, 0.0, 0.0
    rows = [("start", "-inf", "0", "0", "", "")]
    for k, (scores, values) in enumerate(blocks):
        new_m = max(m, max(scores))
        corr = math.exp(m - new_m) if m > -math.inf else 0.0
        w = [math.exp(sc - new_m) for sc in scores]
        ell = ell * corr + sum(w)
        o = o * corr + sum(wi * vi for wi, vi in zip(w, values))
        m = new_m
        rows.append(
            (
                f"block {k}: S = ({scores[0]:g}, {scores[1]:g}), V = ({values[0]:g}, {values[1]:g})",
                f"{m:g}",
                f"{ell:.3f}",
                f"{o:.2f}",
                f"{corr:.3f}",
                f"{o / ell:.2f}",
            )
        )
    all_s = blocks[0][0] + blocks[1][0]
    all_v = blocks[0][1] + blocks[1][1]
    e = np.exp(np.array(all_s) - max(all_s))
    exact = float((e / e.sum()) @ np.array(all_v))
    assert abs(exact - o / ell) < 1e-9
    fig, ax = plt.subplots(figsize=(11.5, 2.6), dpi=150)
    ax.axis("off")
    table = ax.table(
        cellText=[list(r) for r in rows],
        colLabels=[
            "after",
            "m",
            "ℓ",
            "O (not divided)",
            "correction e^(m-m')",
            "O / ℓ so far",
        ],
        loc="center",
        cellLoc="center",
        colWidths=[0.34, 0.08, 0.1, 0.14, 0.18, 0.13],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#EEEEEE")
        if r == 3 and c == 4:
            cell.set_facecolor("#F6D5D6")
        if r == 3 and c == 5:
            cell.set_facecolor("#D5EBD9")
    ax.set_title(
        f"Online softmax, one query: block 1 raises the max from 2 to 3, so the old ℓ and O shrink by e^-1. "
        f"Final {o / ell:.2f} = full softmax {exact:.2f}",
        fontsize=10,
    )
    save(fig, NB, "online_softmax_merge")
    return o / ell


def _work_table(layout):
    p = len(layout)
    work = np.zeros((p, p), dtype=int)  # work[s, i]
    for s in range(p):
        for i in range(p):
            j = (i - s) % p
            work[s, i] = sum(
                1 for qpos in layout[i] for kpos in layout[j] if kpos <= qpos
            )
    return work


def causal_balance():
    """T = 16, p = 4: (query, key) pairs per rank per step, contiguous vs striped."""
    T, p = 16, 4
    c = T // p
    contiguous = [list(range(i * c, (i + 1) * c)) for i in range(p)]
    striped = [list(range(i, T, p)) for i in range(p)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    ideal = T * (T + 1) / 2 / p
    for ax, (name, layout) in zip(
        axes, [("contiguous", contiguous), ("striped", striped)]
    ):
        work = _work_table(layout)
        assert work.max(axis=1).sum() == cl.causal_work(layout)
        ax.imshow(work, cmap="Purples", vmin=0, vmax=c * c)
        for s in range(p):
            for i in range(p):
                bold = work[s, i] == work[s].max()
                ax.text(
                    i,
                    s,
                    work[s, i],
                    ha="center",
                    va="center",
                    fontsize=10,
                    weight="bold" if bold else "normal",
                    color=HIGHLIGHT if bold else TEXT,
                )
        ax.set_xticks(
            range(p), [f"rank {i}\n{layout[i][:3]}…" for i in range(p)], fontsize=8
        )
        ax.set_yticks(range(p), [f"step {s}" for s in range(p)])
        total = work.max(axis=1).sum()
        ax.set_title(
            f"{name}: Σ of step maxima = {total} = {total / ideal:.2f} × ideal",
            fontsize=10,
        )
    fig.suptitle(
        "Causal (query, key) pairs per rank and step, T = 16. Each step waits for its slowest rank (red).",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "causal_balance")


# --------------------------------------------------------------------- 11. routing
# From the output of the routing cell of solutions/20_multi_gpu_serving.ipynb.
ROUTING = [
    ("round robin", 0.398, 1.00),
    ("least loaded", 0.398, 1.00),
    ("prefix only\n(λ = 0)", 0.399, 4.00),
    ("prefix - 1·load", 0.719, 1.41),
    ("prefix - 4·load", 0.712, 1.24),
]


def prefix_routing():
    """Cache hits against imbalance for the five routers."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    names = [r[0] for r in ROUTING]
    colors = ["#999999", "#999999", HIGHLIGHT, GREEN, GREEN]
    for ax, k, label, fmt in [
        (axes[0], 1, "prompt blocks found in a cache", "{:.0%}"),
        (axes[1], 2, "max / mean load (1 = balanced)", "{:.2f}"),
    ]:
        vals = [r[k] for r in ROUTING]
        bars = ax.bar(range(5), vals, color=colors, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v * 1.02,
                fmt.format(v),
                ha="center",
                fontsize=8.5,
            )
        ax.set_xticks(range(5), names, fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 0.85)
    axes[1].set_ylim(0, 4.6)
    fig.suptitle(
        "4000 requests, 40 shared prefixes, 4 replicas: the load term is what lets the cache term work",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "prefix_routing")


# --------------------------------------------------------------------- 12. disaggregation
def disagg_timeline():
    """Colocated: a prefill chunk stretches one decode step. Disaggregated: decode steps stay short."""
    eng = cl.Engine(llm=cl.QWEN25_7B)
    batch, ctx = 64, 1024 + 64
    t_dec = eng.step_time(batch, batch * ctx)
    t_mixed = eng.step_time(batch + 1024, batch * ctx)
    t_pre = eng.step_time(1024, 0)
    kv = 1024 * eng.llm.kv_per_token
    t_x5 = 1e-3 + kv / (5e9 / 8)  # link_alpha = 1 ms in cl.serve
    t_x100 = 1e-3 + kv / (100e9 / 8)
    ms = 1e3
    fig, ax = plt.subplots(figsize=(13, 3.8), dpi=150)
    # colocated
    t = 0.0
    for k in range(6):
        dur = t_mixed if k == 2 else t_dec
        color = HIGHLIGHT if k == 2 else VALUE
        ax.barh(3, dur * ms, 0.6, left=t * ms, color=color, edgecolor="k", alpha=0.8)
        ax.text(
            (t + dur / 2) * ms,
            3,
            f"{dur * ms:.0f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white",
        )
        t += dur
    ax.text(
        t * ms + 3,
        3,
        "← decode step + 1024-token prefill chunk (red)",
        va="center",
        fontsize=8.5,
    )
    # disaggregated
    ax.barh(2.0, t_pre * ms, 0.45, left=0, color=QUERY, edgecolor="k", alpha=0.8)
    ax.text(
        t_pre * ms / 2,
        2.0,
        f"prefill {t_pre * ms:.0f}",
        ha="center",
        va="center",
        fontsize=8,
        color="white",
    )
    ax.barh(
        1.45, t_x5 * ms, 0.4, left=t_pre * ms, color=WEIGHT, edgecolor="k", alpha=0.8
    )
    ax.text(
        (t_pre + t_x5 / 2) * ms,
        1.45,
        f"KV over 5 Gbps {t_x5 * ms:.0f}",
        ha="center",
        va="center",
        fontsize=7.5,
        color="white",
    )
    ax.barh(
        0.95, t_x100 * ms, 0.4, left=t_pre * ms, color=WEIGHT, edgecolor="k", alpha=0.5
    )
    ax.text(
        (t_pre + t_x100) * ms + 3,
        0.95,
        f"KV over 100 Gbps {t_x100 * ms:.1f}",
        va="center",
        fontsize=7.5,
    )
    t = 0.0
    for _ in range(9):
        ax.barh(0, t_dec * ms, 0.6, left=t * ms, color=VALUE, edgecolor="k", alpha=0.8)
        ax.text(
            (t + t_dec / 2) * ms,
            0,
            f"{t_dec * ms:.0f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white",
        )
        t += t_dec
    ax.set_yticks(
        [3, 2.0, 1.2, 0],
        ["colocated GPU", "prefill GPU", "KV transfer", "decode GPU"],
    )
    ax.set_xlabel("time (ms), Qwen2.5-7B on L40S, roofline step model of cl.Engine")
    ax.set_ylim(-0.6, 3.6)
    ax.set_title(
        f"Decode batch of {batch}: a colocated step that also holds a prefill takes {t_mixed * ms:.0f} ms, "
        f"so every decode token in it misses a 30 ms TPOT target",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "disagg_timeline")
    return t_dec, t_mixed, t_pre, t_x5, t_x100


# --------------------------------------------------------------------- 13. benchmark metrics
def metrics_timeline():
    """The check example of Exercise 8: TTFT, the gaps, TPOT, and the duration."""
    starts = [0.0, 1.0]
    tokens = [[0.5, 0.6, 0.7], [1.2, 1.5]]
    fig, ax = plt.subplots(figsize=(11, 3.2), dpi=150)
    for r, (st, times) in enumerate(zip(starts, tokens)):
        y = 1 - r
        ax.plot([st, times[-1]], [y, y], color="#BBBBBB", lw=1)
        ax.plot(st, y, "s", color=TEXT)
        ax.text(st, y + 0.18, "send", ha="center", fontsize=8)
        ax.plot(times, [y] * len(times), "o", color=QUERY)
        ax.annotate(
            "",
            xy=(times[0], y - 0.12),
            xytext=(st, y - 0.12),
            arrowprops=dict(arrowstyle="<->", color=KEY),
        )
        ax.text(
            (st + times[0]) / 2,
            y - 0.3,
            f"TTFT {times[0] - st:.1f}",
            ha="center",
            fontsize=8.5,
            color=KEY,
        )
        for a, b in zip(times[:-1], times[1:]):
            ax.text(
                (a + b) / 2,
                y + 0.12,
                f"{b - a:.1f}",
                ha="center",
                fontsize=8,
                color=VALUE,
            )
        tpot = (times[-1] - times[0]) / (len(times) - 1)
        ax.text(
            times[-1] + 0.05,
            y,
            f"TPOT = ({times[-1]:.1f} - {times[0]:.1f}) / {len(times) - 1} = {tpot:.1f}",
            va="center",
            fontsize=8.5,
        )
    ax.annotate(
        "",
        xy=(1.5, -0.75),
        xytext=(0, -0.75),
        arrowprops=dict(arrowstyle="<->", color=OUTPUT),
    )
    ax.text(
        0.75,
        -0.95,
        "duration 1.5 s (first send → last token): throughput = 2 / 1.5 = 1.33 requests/s",
        ha="center",
        fontsize=8.5,
        color=OUTPUT,
    )
    ax.text(
        2.55, 0.55, "ITL pools all gaps:\n[0.1, 0.1, 0.3]", fontsize=8.5, color=VALUE
    )
    ax.text(
        2.55,
        -0.35,
        "SLO TTFT ≤ 0.4, TPOT ≤ 0.2:\nreq 0 misses TTFT, req 1 misses TPOT\n→ goodput 0",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    ax.set_yticks([1, 0], ["request 0", "request 1"])
    ax.set_xlabel("time (s)")
    ax.set_xlim(-0.1, 3.6)
    ax.set_ylim(-1.15, 1.4)
    ax.set_title(
        "The check example of Exercise 8 (green numbers: the gaps between tokens)",
        fontsize=10,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "metrics_timeline")


# From the output of the rate-sweep cell of solutions/20_multi_gpu_serving.ipynb.
SWEEP = [
    (1, 0.102, 0.228, 26.2, 0.98),
    (2, 0.104, 0.269, 28.4, 1.94),
    (4, 0.110, 0.390, 34.6, 3.79),
    (6, 0.135, 0.608, 45.8, 5.56),
    (8, 0.253, 0.783, 67.1, 7.22),
    (10, 0.516, 1.515, 101.3, 8.55),
    (12, 1.564, 3.864, 113.7, 8.95),
    (14, 2.535, 6.567, 121.3, 9.17),
]


def rate_sweep_knee():
    """Served rate and TTFT against offered rate: the knee of the simulated colocated engine."""
    rate = [r[0] for r in SWEEP]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), dpi=150)
    axes[0].plot(rate, [r[4] for r in SWEEP], "o-", color=QUERY, label="served")
    axes[0].plot(rate, rate, ":", color="#999", label="offered")
    axes[0].set_ylabel("requests/s")
    axes[0].set_title("served rate stops following the offered rate", fontsize=9.5)
    axes[0].legend(fontsize=8)
    axes[1].semilogy(rate, [r[1] for r in SWEEP], "o-", color=KEY, label="p50")
    axes[1].semilogy(rate, [r[2] for r in SWEEP], "s-", color=HIGHLIGHT, label="p99")
    axes[1].axhline(1.0, color="#999", ls=":")
    axes[1].set_ylabel("TTFT (s)")
    axes[1].set_title("TTFT: flat, then the queue grows", fontsize=9.5)
    axes[1].legend(fontsize=8)
    axes[2].plot(rate, [r[3] for r in SWEEP], "o-", color=VALUE)
    axes[2].axhline(30, color="#999", ls=":")
    axes[2].text(1, 33, "30 ms", fontsize=8, color="#555")
    axes[2].set_ylabel("mean TPOT (ms)")
    axes[2].set_title("TPOT grows with the decode batch", fontsize=9.5)
    for ax in axes:
        ax.set_xlabel("offered rate (requests/s)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Simulated rate sweep, colocated Qwen2.5-7B on one L40S (output of the rate-sweep cell)",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "rate_sweep_knee")


if __name__ == "__main__":
    layouts_overview()
    collectives()
    ring_allreduce_steps()
    print("n* = alpha/beta (bytes):", alpha_beta_fit())
    ring_vs_tree()
    megatron_mlp()
    print("GELU whole vs split:", why_columns())
    tp_attention_split()
    tp_link_cost()
    print("pipeline makespan:", pipeline_dependencies())
    pp_decode_gantt()
    print("EP off-rank:", ep_alltoall())
    ring_attention_steps()
    print("online softmax result:", online_softmax_merge())
    causal_balance()
    prefix_routing()
    print("disagg (t_dec, t_mixed, t_pre, t_x5, t_x100):", disagg_timeline())
    metrics_timeline()
    rate_sweep_knee()
    print("saved the figures of notebook 20")
