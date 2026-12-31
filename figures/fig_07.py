"""Figures of notebook 07 (Mixture of Experts). Run: .venv/bin/python figures/fig_07.py

The numbers of the plots come from the outputs of solutions/07_moe.ipynb (the cell is
named next to each list). The small worked examples are computed here, with the same
rules as the code of the notebook.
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
    WEIGHT,
    arrow,
    box,
    canvas,
    matrix,
    save,
    text,
)
from matplotlib.patches import Rectangle

NB = "07"
EXPERT_COLORS = HEAD_COLORS  # expert e always has the color EXPERT_COLORS[e]
GRAY = "#555555"


def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def positions_slot_major(idx, n_experts):
    """The same rule as expert_positions (Exercise 3), written as the GShard loop."""
    idx = np.asarray(idx)
    n_tokens, k = idx.shape
    count = [0] * n_experts
    pos = np.zeros_like(idx)
    for slot in range(k):
        for token in range(n_tokens):
            pos[token, slot] = count[idx[token, slot]]
            count[idx[token, slot]] += 1
    return pos


def strip(ax, xy, width, label, color, size=8):
    """One wide row of a matrix (a token row of width d), with a label in it."""
    ax.add_patch(
        Rectangle(xy, width, 1, facecolor=color, edgecolor="white", lw=1.2, alpha=0.85)
    )
    text(ax, (xy[0] + width / 2, xy[1] + 0.5), label, size=size, color="white")


# ------------------------------------------------------------------ 1. the big picture
def moe_overview():
    """Dense FFN against MoE: 6 tokens, 8 experts, each token sends to its top-2."""
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 4.4), dpi=150, gridspec_kw={"width_ratios": [1, 1.9]}
    )
    rng = np.random.default_rng(4)
    n_tok, n_exp, k = 6, 8, 2
    logits = rng.normal(size=(n_tok, n_exp)) * 1.3
    scores = softmax(logits)
    idx = np.argsort(-scores, axis=1)[:, :k]

    ax = axes[0]
    ax.set_xlim(-0.5, 6)
    ax.set_ylim(-1.2, 6.5)
    ax.axis("off")
    ax.text(2.7, 6.3, "dense FFN", ha="center", va="top", fontsize=11, weight="bold")
    for t in range(n_tok):
        y = 5 - t
        ax.add_patch(Rectangle((0, y - 0.35), 1, 0.7, color=QUERY, alpha=0.9))
        ax.text(0.5, y, f"t{t}", ha="center", va="center", color="white", fontsize=9)
        ax.plot([1.0, 3.6], [y, 2.5], color=QUERY, alpha=0.5, linewidth=1.2)
    ax.add_patch(Rectangle((3.6, 0.5), 1.6, 4, color=WEIGHT, alpha=0.85))
    ax.text(4.4, 2.5, "one FFN\nwidth 128", ha="center", va="center", color="white")
    ax.text(
        2.7,
        -0.6,
        "every token uses every weight",
        ha="center",
        fontsize=9,
        color=GRAY,
    )

    ax = axes[1]
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(-1.2, 6.5)
    ax.axis("off")
    ax.text(
        6,
        6.3,
        "MoE: E = 8 experts of width 128, top-k with k = 2",
        ha="center",
        va="top",
        fontsize=11,
        weight="bold",
    )
    used = set(idx.reshape(-1).tolist())
    for e in range(n_exp):
        y = 5.2 - e * 0.72
        color = EXPERT_COLORS[e]
        ax.add_patch(
            Rectangle(
                (9.5, y - 0.3), 2.2, 0.6, color=color, alpha=0.9 if e in used else 0.3
            )
        )
        label = f"expert {e}" if e in used else f"expert {e} (idle)"
        ax.text(
            10.6,
            y,
            label,
            ha="center",
            va="center",
            color="white" if e in used else GRAY,
        )
    for t in range(n_tok):
        y = 5 - t
        ax.add_patch(Rectangle((0, y - 0.35), 1, 0.7, color=QUERY, alpha=0.9))
        ax.text(0.5, y, f"t{t}", ha="center", va="center", color="white", fontsize=9)
        for j in range(k):
            e = idx[t, j]
            ye = 5.2 - e * 0.72
            ax.plot(
                [1.0, 9.5],
                [y, ye],
                color=EXPERT_COLORS[e],
                linewidth=1.0 + 4 * scores[t, e],
                alpha=0.75,
            )
    for t in [0]:
        e0, e1 = idx[t]
        ax.text(
            1.2,
            5.55,
            f"t0: g = {scores[t, e0]:.2f} on expert {e0}, {scores[t, e1]:.2f} on expert {e1}",
            fontsize=8.5,
            color=GRAY,
        )
    ax.text(
        6,
        -0.6,
        "line width = gate g. Each token runs only 2 of the 8 experts; "
        "all 8 must stay in memory.",
        ha="center",
        fontsize=9,
        color=GRAY,
    )
    fig.tight_layout()
    save(fig, NB, "moe_overview")


def params_vs_flops():
    """Cell 4 of solutions/07_moe.ipynb: parameters and FLOPs per token of 4 layers."""
    names = [
        "dense\nd_e = 128",
        "MoE 8 x 128\nk = 1",
        "MoE 8 x 128\nk = 2",
        "dense\nd_e = 1024",
    ]
    params = [16_384, 131_584, 131_584, 131_072]
    flops = [32_768, 33_792, 66_560, 262_144]
    colors = [WEIGHT, OUTPUT, OUTPUT, WEIGHT]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), dpi=150)
    for ax, values, label in [
        (axes[0], params, "parameters in memory"),
        (axes[1], flops, "FLOPs per token"),
    ]:
        bars = ax.bar(range(4), values, color=colors, alpha=0.85)
        ax.set_xticks(range(4), names, fontsize=8.5)
        ax.set_title(label, fontsize=10.5)
        ax.set_yticks([])
        ax.set_ylim(0, max(values) * 1.18)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(values) * 0.02,
                f"{v:,d}",
                ha="center",
                fontsize=8.5,
            )
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "Measured: the MoE layer has the memory of the big dense FFN and the FLOPs of the small one",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "params_vs_flops")


# ------------------------------------------------------------------ 2. the router
def topk_gate_matrix():
    """logits (N, E) -> scores -> top-2 -> gates (N, k) and idx (N, k), then token 0 with a bias."""
    z = np.array(
        [
            [2.0, 1.0, 0.0, -1.0],
            [0.5, 2.0, 1.5, -0.5],
            [-1.0, 0.0, 0.8, 1.2],
            [1.0, -0.5, 1.1, 0.2],
        ]
    )
    s = softmax(z)
    k = 2
    idx = np.argsort(-s, axis=1, kind="stable")[:, :k]
    gates = np.take_along_axis(s, idx, axis=1)
    gn = gates / gates.sum(1, keepdims=True)
    fig, ax = canvas(31, 11.2)
    text(
        ax,
        (15.5, 11.0),
        "Top-2 routing of N = 4 tokens over E = 4 experts: "
        "the rank of s selects, the value of s weights",
        size=11.5,
        weight="bold",
    )
    y0 = 3.0
    matrix(ax, (1.2, y0), 4, 4, values=z.tolist(), color=WEIGHT, label="logits z")
    text(ax, (3.2, y0 - 0.4), "(N, E)", size=8.5, color=GRAY)
    for r in range(4):
        text(ax, (0.7, y0 + 3.5 - r), f"t{r}", size=8.5, color=GRAY)
    for c in range(4):
        text(ax, (1.7 + c, y0 + 4.25), f"e{c}", size=8, color=GRAY)
    arrow(ax, (5.4, y0 + 2), (7.0, y0 + 2), label="softmax")
    sel = [[HIGHLIGHT if c in idx[r] else MASKED for c in range(4)] for r in range(4)]
    matrix(
        ax,
        (7.2, y0),
        4,
        4,
        values=[[f"{v:.2f}" for v in row] for row in s],
        cell_colors=sel,
        label="scores s (top-2 in red)",
        fontsize=8.5,
    )
    for c in range(4):
        text(ax, (7.7 + c, y0 + 4.25), f"e{c}", size=8, color=GRAY)
    text(ax, (9.2, y0 - 0.4), "(N, E), rows sum to 1", size=8.5, color=GRAY)
    # gates and idx
    arrow(
        ax, (11.4, y0 + 3.0), (13.4, y0 + 4.6), label="values", label_offset=(-1.0, 0)
    )
    arrow(
        ax,
        (11.4, y0 + 1.0),
        (13.4, y0 - 0.6),
        label="indices",
        label_offset=(-1.0, -0.6),
    )
    matrix(
        ax,
        (13.6, y0 + 2.6),
        4,
        2,
        values=[[f"{v:.2f}" for v in row] for row in gates],
        color=OUTPUT,
        label="gates g",
        fontsize=8.5,
    )
    text(ax, (14.6, y0 + 2.2), "(N, k)", size=8.5, color=GRAY)
    matrix(
        ax,
        (13.6, y0 - 3.0 + 0.4),
        4,
        2,
        values=idx.tolist(),
        cell_colors=[[EXPERT_COLORS[e] for e in row] for row in idx],
        fontsize=9,
    )
    text(ax, (14.6, y0 - 3.0), "idx (N, k)", size=8.5, color=GRAY)
    text(ax, (14.1, y0 + 1.75), "slot 0", size=7.5, color=GRAY)
    text(ax, (15.1, y0 + 1.75), "slot 1", size=7.5, color=GRAY)
    arrow(ax, (15.9, y0 + 4.6), (18.4, y0 + 4.6), label="normalize=True")
    matrix(
        ax,
        (18.6, y0 + 2.6),
        4,
        2,
        values=[[f"{v:.2f}" for v in row] for row in gn],
        color=OUTPUT,
        alpha=0.6,
        label="g / Σg",
        fontsize=8.5,
    )
    text(ax, (19.6, y0 + 2.2), "rows sum to 1", size=8.5, color=GRAY)
    # bias panel: token 0 only
    b = np.array([0.0, 0.0, 0.2, 0.0])
    s0 = s[0]
    sb = s0 + b
    idx_b = np.sort(np.argsort(-sb, kind="stable")[:k])
    x_b = 23.8
    ax.plot([22.4, 22.4], [0.0, 8.6], color=MASKED, linewidth=1)
    text(ax, (x_b + 2, 8.4), "token 0, with a bias", size=10, weight="bold")
    text(ax, (x_b + 2, 7.8), "b = (0, 0, 0.2, 0)", size=8.5, color=GRAY)
    rows = [
        ("s", s0, [HIGHLIGHT if c in idx[0] else MASKED for c in range(4)]),
        ("s + b", sb, [HIGHLIGHT if c in idx_b else MASKED for c in range(4)]),
    ]
    for r, (name, vals, cols) in enumerate(rows):
        yy = 6.0 - 1.6 * r
        matrix(
            ax,
            (x_b, yy),
            1,
            4,
            values=[[f"{v:.2f}" for v in vals]],
            cell_colors=[cols],
            fontsize=8.5,
        )
        text(ax, (x_b - 0.2, yy + 0.5), name, size=9, ha="right")
    for c in range(4):
        text(ax, (x_b + 0.5 + c, 7.25), f"e{c}", size=8, color=GRAY)
    text(ax, (x_b + 2, 3.7), f"selected: e{idx_b[0]} and e{idx_b[1]}", size=9)
    text(
        ax,
        (x_b + 2, 3.1),
        f"gates: {s0[idx_b[0]]:.2f} and {s0[idx_b[1]]:.2f}",
        size=9,
        color=HIGHLIGHT,
    )
    text(
        ax, (x_b + 2, 2.55), "(read from s, not from s + b)", size=8.5, color=HIGHLIGHT
    )
    save(fig, NB, "topk_gate_matrix")
    return s, idx, gates, gn


def combine_scatter():
    """Exercise 2: each expert gathers its rows, runs once, and index_add_ adds them back."""
    idx = np.array([[0, 2], [1, 0], [2, 1], [0, 1]])
    fig, ax = canvas(27, 12.0)
    text(
        ax,
        (13.5, 11.8),
        "moe_combine, N = 4 tokens, k = 2, E = 3: "
        "gather the rows of each expert, run it once, add the rows back",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (1.0, 6.0),
        4,
        2,
        values=idx.tolist(),
        cell_colors=[[EXPERT_COLORS[e] for e in row] for row in idx],
        label="idx (N, k)",
    )
    text(ax, (1.5, 5.6), "slot 0", size=8, color=GRAY)
    text(ax, (2.5, 5.6), "slot 1", size=8, color=GRAY)
    for t in range(4):
        text(ax, (0.55, 9.5 - t), f"t{t}", size=8.5, color=GRAY)
    matrix(
        ax,
        (1.0, 0.8),
        4,
        2,
        color=QUERY,
        values=[[f"x{t}", ""] for t in range(4)],
    )
    text(ax, (2.0, 0.4), "x (N, d)", size=8.5, color=GRAY)
    total = 0
    tops = [10.2, 6.4, 2.6]
    y_rows = {t: 6.0 + (3 - t) for t in range(4)}  # bottom of row t of y
    for e in range(3):
        token_ids, slot_ids = np.nonzero(idx == e)
        n = len(token_ids)
        total += n
        top = tops[e]
        color = EXPERT_COLORS[e]
        pairs = ", ".join(f"({t}, {s})" for t, s in zip(token_ids, slot_ids))
        text(
            ax,
            (5.0, top + 0.3),
            f"expert {e}: idx == {e} at (token, slot) = {pairs}",
            size=8.5,
            ha="left",
            color=color,
        )
        bottom = top - n
        matrix(
            ax,
            (5.0, bottom),
            n,
            2,
            color=QUERY,
            values=[[f"x{t}", ""] for t in token_ids],
            alpha=0.7,
        )
        mid = bottom + n / 2
        arrow(ax, (7.2, mid), (8.6, mid))
        box(
            ax, (8.6, mid - 0.45), 2.0, 0.9, f"FFN_{e}", color=color, text_color="white"
        )
        arrow(ax, (10.7, mid), (12.1, mid))
        for r, (t, slot) in enumerate(zip(token_ids, slot_ids)):
            strip(ax, (12.2, top - r - 1), 3.0, f"g{t}{slot} · FFN_{e}(x{t})", color)
        text(ax, (13.7, bottom - 0.3), f"({n}, d)", size=8, color=GRAY)
        for r, t in enumerate(token_ids):
            ax.annotate(
                "",
                xy=(20.0, y_rows[t] + 0.5),
                xytext=(15.3, top - r - 0.5),
                arrowprops=dict(arrowstyle="-|>", color=color, alpha=0.7, lw=1.1),
            )
    matrix(
        ax,
        (20.1, 6.0),
        4,
        2,
        color=OUTPUT,
        values=[[f"y{t}", ""] for t in range(4)],
        label="y (N, d)",
    )
    text(
        ax,
        (22.5, 8.0),
        "index_add_ adds each\nrow into y[token].\nEvery token gets\n"
        "k = 2 adds, so an\nassignment y[...] = ...\nwould lose one.",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (13.5, -0.2),
        f"the experts process {total} rows = kN, against E·N = 12 "
        "rows for the brute force (gtj = gates[t, j])",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "combine_scatter")


# ------------------------------------------------------------------ 3. capacity
def capacity_buffer():
    """N = 8, k = 1, E = 4, CF = 1.0: C = 2 buffer rows per expert, with drops and padding."""
    idx = np.array([[1], [0], [1], [2], [0], [1], [0], [1]])
    E, N, k, cf = 4, 8, 1, 1.0
    C = math.ceil(k * N / E * cf)
    pos = positions_slot_major(idx, E)[:, 0]
    fig, ax = canvas(17, 7.2)
    text(
        ax,
        (8.5, 7.0),
        f"Capacity: N = {N} tokens, k = 1, E = {E}, CF = 1.0, so C = ⌈kN/E · CF⌉ = {C} rows per expert",
        size=11,
        weight="bold",
    )
    for t in range(N):
        e = idx[t, 0]
        ax.add_patch(
            Rectangle((0.6 + t * 1.1, 5.2), 0.9, 0.8, color=EXPERT_COLORS[e], alpha=0.9)
        )
        text(ax, (1.05 + t * 1.1, 5.6), f"t{t}", size=8.5, color="white")
        text(ax, (1.05 + t * 1.1, 4.9), f"→e{e}", size=7.5, color=GRAY)
    text(ax, (0.4, 5.6), "tokens", size=8.5, ha="right", color=GRAY)
    x_buf = 4.0
    for e in range(E):
        y = 3.4 - e * 0.95
        text(ax, (x_buf - 0.3, y + 0.4), f"expert {e}", size=9, ha="right")
        rows = [t for t in range(N) if idx[t, 0] == e]
        for c in range(max(C, len(rows))):
            inside = c < C
            if c < len(rows):
                t = rows[c]
                color = EXPERT_COLORS[e] if inside else "white"
                ax.add_patch(
                    Rectangle(
                        (x_buf + c * 1.2, y),
                        1.1,
                        0.8,
                        facecolor=color,
                        edgecolor=HIGHLIGHT if not inside else "white",
                        linewidth=1.5,
                        linestyle="-" if inside else "--",
                        alpha=0.9,
                    )
                )
                text(
                    ax,
                    (x_buf + c * 1.2 + 0.55, y + 0.4),
                    f"t{t}",
                    size=8.5,
                    color="white" if inside else HIGHLIGHT,
                )
            else:
                ax.add_patch(
                    Rectangle(
                        (x_buf + c * 1.2, y),
                        1.1,
                        0.8,
                        facecolor=MASKED,
                        hatch="///",
                        edgecolor="white",
                    )
                )
        if len(rows) > C:
            text(
                ax,
                (x_buf + 4 * 1.2 + 0.5, y + 0.4),
                f"{len(rows) - C} dropped",
                size=8.5,
                ha="left",
                color=HIGHLIGHT,
            )
        elif len(rows) < C:
            text(
                ax,
                (x_buf + 4 * 1.2 + 0.5, y + 0.4),
                f"{C - len(rows)} padded",
                size=8.5,
                ha="left",
                color=GRAY,
            )
    ax.plot([x_buf + C * 1.2 - 0.05] * 2, [-0.3, 4.4], color=TEXT, linewidth=1.5)
    text(ax, (x_buf + C * 1.2, 4.6), f"C = {C}", size=9, weight="bold")
    text(ax, (x_buf + 1.15, -0.6), "buffer (C, d)", size=8.5, color=GRAY)
    n_dropped = int((pos >= C).sum())
    n_pad = sum(max(0, C - int((idx == e).sum())) for e in range(E))
    text(
        ax,
        (11.4, 2.2),
        f"8 buffer rows in total:\n{8 - n_pad} hold a token,\n{n_pad} are padding (wasted compute),\n"
        f"{n_dropped} tokens are dropped\n(the residual still carries them)",
        size=9,
        ha="left",
    )
    save(fig, NB, "capacity_buffer")
    return pos, C


def positions_cumsum():
    """Exercise 3 on the check case: slot-major order, one-hot, cumulative sum, positions."""
    idx = np.array([[0, 1], [0, 2], [0, 1], [3, 0]])
    N, k = idx.shape
    E = 4
    C = math.ceil(k * N / E * 1.0)
    slot_major = idx.T.reshape(-1)
    onehot = np.eye(E, dtype=int)[slot_major]
    running = onehot.cumsum(0)
    pos_flat = running[np.arange(len(slot_major)), slot_major] - 1
    pos = pos_flat.reshape(k, N).T
    assert (pos == positions_slot_major(idx, E)).all()
    fig, ax = canvas(30, 11.6)
    text(
        ax,
        (15, 11.4),
        "expert_positions on idx = [[0,1],[0,2],[0,1],[3,0]]: a running count per expert, in slot-major order",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (0.8, 5.0),
        4,
        2,
        values=idx.tolist(),
        cell_colors=[[EXPERT_COLORS[e] for e in row] for row in idx],
        label="idx (N, k)",
    )
    for t in range(N):
        text(ax, (0.4, 8.5 - t), f"t{t}", size=8.5, color=GRAY)
    arrow(ax, (3.1, 7.0), (4.6, 7.0), label="idx.T")
    text(ax, (3.85, 6.3), "flatten", size=8.5)
    order_labels = [f"({t},{j})" for j in range(k) for t in range(N)]
    x0 = 6.6
    y_top = 9.0
    for r in range(len(slot_major)):
        text(
            ax,
            (x0 - 0.3, y_top - r + 0.5),
            order_labels[r],
            size=8,
            ha="right",
            color=GRAY,
        )
    text(ax, (x0 - 1.1, y_top + 1.4), "(token, slot)", size=8, color=GRAY)
    matrix(
        ax,
        (x0, y_top - 7),
        8,
        1,
        values=[[e] for e in slot_major],
        cell_colors=[[EXPERT_COLORS[e]] for e in slot_major],
        label="expert",
    )
    text(ax, (x0 + 0.5, y_top - 7.6), "(kN,)", size=8, color=GRAY)
    oh_colors = [
        [EXPERT_COLORS[c] if onehot[r, c] else MASKED for c in range(E)]
        for r in range(8)
    ]
    matrix(
        ax,
        (x0 + 2, y_top - 7),
        8,
        4,
        values=onehot.tolist(),
        cell_colors=oh_colors,
        label="one-hot",
    )
    text(ax, (x0 + 4, y_top - 7.6), "(kN, E)", size=8, color=GRAY)
    arrow(ax, (x0 + 6.2, y_top - 3), (x0 + 7.6, y_top - 3), label="cumsum")
    text(ax, (x0 + 6.9, y_top - 3.7), "down", size=8.5)
    run_colors = [
        [EXPERT_COLORS[c] if c == slot_major[r] else MASKED for c in range(E)]
        for r in range(8)
    ]
    matrix(
        ax,
        (x0 + 8, y_top - 7),
        8,
        4,
        values=running.tolist(),
        cell_colors=run_colors,
        label="running count",
    )
    text(ax, (x0 + 10, y_top - 7.6), "own expert in color", size=8, color=GRAY)
    arrow(ax, (x0 + 12.2, y_top - 3), (x0 + 13.6, y_top - 3), label="gather")
    text(ax, (x0 + 12.9, y_top - 3.7), "− 1", size=8.5)
    keep_flat = pos_flat < C
    matrix(
        ax,
        (x0 + 14, y_top - 7),
        8,
        1,
        values=[[p] for p in pos_flat],
        cell_colors=[[OUTPUT if kf else HIGHLIGHT] for kf in keep_flat],
        label="pos",
    )
    for r in range(8):
        text(
            ax,
            (x0 + 15.3, y_top - r + 0.5),
            "keep" if keep_flat[r] else "drop",
            size=8,
            ha="left",
            color=OUTPUT if keep_flat[r] else HIGHLIGHT,
        )
    ax.plot(
        [x0 - 2.2, x0 + 16.5],
        [y_top - 3, y_top - 3],
        color=GRAY,
        linestyle=":",
        linewidth=1,
    )
    text(ax, (x0 + 16.9, y_top - 1.0), "slot 0", size=8, ha="left", color=GRAY)
    text(ax, (x0 + 16.9, y_top - 5.0), "slot 1", size=8, ha="left", color=GRAY)
    arrow(ax, (x0 + 18.2, y_top - 3), (x0 + 19.6, y_top - 3), label="(k, N).T")
    matrix(
        ax,
        (x0 + 20, 5.0),
        4,
        2,
        values=pos.tolist(),
        cell_colors=[[OUTPUT if p < C else HIGHLIGHT for p in row] for row in pos],
        label="pos (N, k)",
    )
    text(
        ax,
        (x0 + 21, 4.3),
        f"C = {C} at CF 1.0:\nred = pos ≥ C",
        size=8.5,
        color=GRAY,
        va="top",
    )
    save(fig, NB, "positions_cumsum")
    return pos


def predicted_drop(N, E, cf):
    """The normal approximation of the notebook (the same code as its cell)."""
    mu = N / E
    sigma = math.sqrt(N / E * (1 - 1 / E))
    a = (math.ceil(N / E * cf) - mu) / sigma
    pdf = math.exp(-a * a / 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + math.erf(a / math.sqrt(2)))
    return sigma * (pdf - a * (1 - cdf)) / mu


def drop_rate():
    """Left: the load of one expert, in units of the mean. Right: measured and predicted drops."""
    E = 8
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    ax = axes[0]
    xs = np.linspace(0.4, 1.6, 600)
    for N, color in [(256, KEY), (4096, QUERY)]:
        rel_sigma = math.sqrt((E - 1) / N)  # sigma / mu
        density = np.exp(-0.5 * ((xs - 1) / rel_sigma) ** 2)
        ax.plot(xs, density, color=color, label=f"N = {N}: σ/μ = {rel_sigma:.3f}")
        ax.fill_between(xs, density, where=xs > 1.25, color=color, alpha=0.35)
    for cf, style in [(1.0, ":"), (1.25, "--")]:
        ax.axvline(cf, color=TEXT, linestyle=style, linewidth=1)
        ax.text(cf + 0.01, 1.05, f"C at CF {cf}", fontsize=8, rotation=0, ha="left")
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("load of one expert / mean load N/E")
    ax.set_title("random top-1 routing, E = 8: the spread shrinks as 1/√N", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.spines[["top", "right", "left"]].set_visible(False)

    ax = axes[1]
    # measured: cell 18 of solutions/07_moe.ipynb
    measured = {256: [6.67, 0.43, 0.00, 0.00], 4096: [1.61, 0.00, 0.00, 0.00]}
    cfs = [1.0, 1.25, 1.5, 2.0]
    grid = np.linspace(1.0, 2.0, 101)
    for N, color in [(256, KEY), (4096, QUERY)]:
        ax.plot(
            grid, [100 * predicted_drop(N, E, c) for c in grid], color=color, alpha=0.6
        )
        ax.plot(cfs, measured[N], "o", color=color, label=f"N = {N}, measured")
        ax.text(
            1.02,
            measured[N][0],
            f"{measured[N][0]:.2f}%",
            fontsize=8,
            va="bottom",
            color=color,
        )
    ax.set_xlabel("capacity factor CF")
    ax.set_ylabel("dropped assignments (%)")
    ax.set_title(
        "dots: measured (50 batches); lines: normal approximation", fontsize=10
    )
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "drop_rate")


def skewed_capacity():
    """Cell 18: the load of the skewed router, cut at C for three capacity factors."""
    load = [90, 139, 212, 310, 486, 674, 916, 1269]  # cell 18 of solutions/07_moe.ipynb
    N, E = 4096, 8
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    caps = {
        1.0: math.ceil(N / E * 1.0),
        1.25: math.ceil(N / E * 1.25),
        2.0: math.ceil(N / E * 2.0),
    }
    C1 = caps[1.0]
    kept = [min(v, C1) for v in load]
    over = [max(0, v - C1) for v in load]
    ax.bar(range(E), kept, color=[EXPERT_COLORS[e] for e in range(E)], alpha=0.85)
    for e in range(E):
        if over[e]:
            ax.bar(
                e,
                over[e],
                bottom=kept[e],
                color="white",
                edgecolor=HIGHLIGHT,
                hatch="///",
            )
    pad = [C1 - v if v < C1 else 0 for v in load]
    ax.bar(range(E), pad, bottom=load, color=MASKED, alpha=0.6)
    for cf, cap in caps.items():
        dropped = sum(max(0, v - cap) for v in load) / N
        ax.axhline(cap, color=TEXT, linestyle=":" if cf != 1.0 else "-", linewidth=1)
        ax.text(
            -0.6,
            cap + 15,
            f"C at CF {cf} = {cap}: drops {dropped:.1%}",
            fontsize=8.5,
            ha="left",
        )
    for e, v in enumerate(load):
        ax.text(e, v + 15 if v > C1 else v - 50, str(v), ha="center", fontsize=8)
    ax.set_xticks(range(E), [f"e{e}" for e in range(E)])
    ax.set_ylabel("assignments")
    ax.set_ylim(0, 1400)
    ax.set_title(
        "A skewed router at CF 1.0: hatched = dropped, gray = padded rows of idle experts",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "skewed_capacity")


# ------------------------------------------------------------------ 4. balance losses
def balance_loss_example():
    """E = 4, k = 1, N = 4: f, P, f·P, and the gradient E·f_i that pushes P_i down."""
    E = 4
    f = np.array([0.5, 0.25, 0.25, 0.0])
    P = np.array([0.4, 0.3, 0.2, 0.1])
    loss = E * (f * P).sum()
    grad = E * f
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3), dpi=150)
    labels = [f"e{i}" for i in range(E)]
    panels = [
        (axes[0], f, "f_i: share of assignments\n(hard count, no gradient)", KEY),
        (axes[1], P, "P_i: mean router probability\n(has a gradient)", QUERY),
        (
            axes[2],
            grad,
            f"∂L_bal/∂P_i = E·f_i\n(L_bal = {loss:.2f}; 1.00 if uniform)",
            HIGHLIGHT,
        ),
    ]
    for ax, values, name, color in panels:
        bars = ax.bar(labels, values, color=color, alpha=0.85)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02 * max(values) + 0.01,
                f"{v:.2f}",
                ha="center",
                fontsize=8.5,
            )
        ax.set_title(name, fontsize=9.5)
        ax.set_yticks([])
        ax.set_ylim(0, max(values) * 1.25)
        ax.spines[["top", "right", "left"]].set_visible(False)
    for ax in axes[:2]:
        ax.axhline(1 / E, color=GRAY, linestyle=":", linewidth=1)
        ax.text(3.45, 1 / E + 0.01, "1/E", fontsize=8, color=GRAY, ha="right")
    fig.suptitle(
        "Two tokens on e0, one each on e1 and e2, none on e3: the gradient pushes hardest on the busiest expert",
        fontsize=10,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "balance_loss_example")
    return loss


def zloss_bf16():
    """Left: the bfloat16 grid near 128. Right: measured gate error and z-loss against logit scale."""
    import torch

    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 3.5), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]}
    )
    ax = axes[0]
    for row, (lo, hi, name) in enumerate(
        [(1.0, 1.06, "near 1"), (126.0, 131.0, "near 128")]
    ):
        y = 1 - row
        grid = (
            torch.arange(lo, hi, 0.0005 if lo < 2 else 0.05)
            .bfloat16()
            .unique()
            .float()
            .numpy()
        )
        grid = grid[(grid >= lo) & (grid <= hi)]
        span = hi - lo
        xs = (grid - lo) / span
        ax.plot([0, 1], [y, y], color=GRAY, linewidth=1)
        ax.plot(xs, [y] * len(xs), "|", color=QUERY, markersize=14)
        ax.text(-0.02, y, name, ha="right", va="center", fontsize=9)
        for g in grid[:: 2 if lo < 2 else 1]:
            ax.text(
                (g - lo) / span,
                y - 0.22,
                f"{g:g}",
                ha="center",
                fontsize=7.5,
                color=GRAY,
            )
        if lo > 100:
            x = (128.5 - lo) / span
            ax.plot([x], [y], "o", color=HIGHLIGHT)
            ax.annotate(
                "128.5 rounds to 128\n(error 0.5, a factor e^0.5 = 1.65)",
                xy=(x, y),
                xytext=(x + 0.08, y + 0.3),
                fontsize=8,
                color=HIGHLIGHT,
                arrowprops=dict(arrowstyle="-", color=HIGHLIGHT),
            )
        else:
            gap = grid[1] - grid[0]
            ax.text(0.55, y + 0.18, f"gap {gap:.4f}", fontsize=8, color=QUERY)
    ax.text(
        0.55,
        -0.55,
        "gap 1.0 between 128 and 256 (0.5 just below 128)",
        fontsize=8,
        color=QUERY,
        ha="center",
    )
    ax.set_xlim(-0.25, 1.05)
    ax.set_ylim(-0.75, 1.6)
    ax.axis("off")
    ax.set_title(
        "bfloat16 numbers (ticks): 8 significant bits, so the gap grows with the number",
        fontsize=9.5,
    )

    ax = axes[1]
    # cell 24 of solutions/07_moe.ipynb
    scale = [1, 4, 16, 64, 256]
    gate_error = [0.0030, 0.0108, 0.0390, 0.1055, 0.2325]
    z_loss = [6.3, 41.1, 613.9, 9787.1, 156563.8]
    ax.plot(scale, gate_error, "o-", color=HIGHLIGHT, label="max gate error in bf16")
    ax.set_xscale("log", base=4)
    ax.set_xticks(scale, [str(v) for v in scale])
    ax.set_xlabel("logit scale (random router logits × scale)")
    ax.set_ylabel("max gate error", color=HIGHLIGHT)
    ax2 = ax.twinx()
    ax2.plot(scale, z_loss, "s--", color=WEIGHT, label="z-loss")
    ax2.set_yscale("log")
    ax2.set_ylabel("router z-loss", color=WEIGHT)
    ax.set_title(
        "measured: the gate error and the z-loss grow together with the logit size",
        fontsize=9.5,
    )
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "zloss_bf16")


def load_after_training():
    """Cell 26: the load of the 8 experts of layer 0 after 300 steps, for the 4 versions."""
    loads = {  # cell 26 of solutions/07_moe.ipynb (last validation batch, layer 0)
        "no balancing\nMaxVio 2.42": [127, 111, 6, 73, 249, 1507, 190, 1833],
        "balance loss\nMaxVio 0.40": [437, 617, 518, 518, 767, 391, 409, 439],
        "balance loss + z-loss\nMaxVio 0.44": [664, 604, 551, 455, 602, 411, 416, 393],
        "bias (loss-free)\nMaxVio 0.24": [485, 510, 521, 404, 546, 493, 637, 500],
    }
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), dpi=150, sharey=True)
    for ax, (name, load) in zip(axes, loads.items()):
        ax.bar(range(8), load, color=[EXPERT_COLORS[e] for e in range(8)], alpha=0.85)
        ax.axhline(sum(load) / 8, color=TEXT, linestyle=":", linewidth=1)
        ax.set_title(name, fontsize=9.5)
        ax.set_xticks(range(8), [f"e{e}" for e in range(8)], fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("assignments (of 4096)")
    axes[0].text(7.4, 4096 / 8 + 40, "mean 512", fontsize=7.5, ha="right")
    fig.suptitle(
        "Measured after 300 steps: without balancing two experts take 82% of the tokens",
        fontsize=10.5,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "load_after_training")
    return (1507 + 1833) / 4096


# ------------------------------------------------------------------ 5. loss-free balancing
def two_balancers():
    """Where each method acts: the balance loss in the gradient, the bias before top-k."""
    fig, ax = canvas(30, 10.0)
    text(ax, (15, 9.8), "Two ways to balance the same router", size=12, weight="bold")

    def chain(x0, with_bias):
        names = (
            ["x", "router W", "s", "+ b", "top-k"]
            if with_bias
            else ["x", "router W", "s", "top-k"]
        )
        colors = {
            "x": "#DCE6F2",
            "router W": "#EADFD3",
            "s": "#DCE6F2",
            "+ b": "#FFF2CC",
            "top-k": "#EEEEEE",
        }
        width = 2.2
        gap = 0.75
        xs = {}
        x = x0
        for name in names:
            box(
                ax,
                (x, 6.0),
                width,
                1.0,
                name,
                color=colors[name],
                edge=KEY if name == "+ b" else "#888888",
            )
            xs[name] = x
            x += width + gap
        for left, right in zip(names, names[1:]):
            arrow(ax, (xs[left] + width, 6.5), (xs[right], 6.5))
        box(
            ax,
            (xs["s"], 3.4),
            xs["top-k"] + width - xs["s"],
            1.0,
            "gates g = s at idx (no b)",
            color="#E8E0F0",
            size=9,
        )
        arrow(ax, (xs["s"] + 1.1, 6.0), (xs["s"] + 1.1, 4.4))
        arrow(
            ax,
            (xs["top-k"] + 1.1, 6.0),
            (xs["top-k"] + 1.1, 4.4),
            label="idx",
            label_offset=(0.5, -0.1),
        )
        return xs

    xs_left = chain(0.3, False)
    text(ax, (6.3, 8.9), "balance loss (Section 4)", size=10.5, weight="bold")
    box(
        ax,
        (0.3, 0.6),
        6.4,
        1.2,
        "loss = CE + α · E Σ f_i P_i",
        color="#FBE5D6",
        size=9.5,
    )
    arrow(ax, (3.5, 1.8), (xs_left["router W"] + 1.1, 6.0), color=HIGHLIGHT, curve=-0.2)
    text(
        ax,
        (1.6, 4.0),
        "gradient of α·L_bal\nflows into W,\nmixed with CE",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (9.6, 1.2),
        "balance comes from a change\nof the router weights",
        size=8.5,
        color=GRAY,
    )

    ax.plot([14.2, 14.2], [0.3, 9.2], color=MASKED, linewidth=1)
    xs_right = chain(15.0, True)
    text(ax, (22.0, 8.9), "bias, loss-free (Section 5)", size=10.5, weight="bold")
    box(ax, (15.0, 0.6), 6.4, 1.2, "loss = CE only", color="#E2EFDA", size=9.5)
    text(
        ax,
        (25.2, 1.2),
        "no gradient reaches b;\nW learns only from CE",
        size=8.5,
        color=GRAY,
    )
    # the feedback loop above the chain: count the load of top-k, update b
    x_topk = xs_right["top-k"] + 1.1
    x_bias = xs_right["+ b"] + 1.1
    arrow(ax, (x_topk, 7.05), (x_bias, 7.05), color=KEY, curve=0.6)
    text(
        ax,
        (x_topk + 1.3, 7.75),
        "after each step:\nb += γ·sign(c̄ − c)",
        size=8.5,
        color=KEY,
        ha="left",
    )
    save(fig, NB, "two_balancers")


def bias_price_trace():
    """4 tokens, 2 experts, k = 1, γ = 0.1: the bias moves the tokens with the weakest preference."""
    s = np.array([[0.75, 0.25], [0.62, 0.38], [0.56, 0.44], [0.85, 0.15]])
    gamma = 0.1
    b = np.zeros(2)
    states = []
    for _ in range(3):
        sel = (s + b).argmax(1)
        load = np.bincount(sel, minlength=2)
        states.append((b.copy(), sel, load))
        b = b + gamma * np.sign(load.mean() - load)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), dpi=150, sharey=True)
    for step, (ax, (bias, sel, load)) in enumerate(zip(axes, states)):
        sb = s + bias
        for t in range(4):
            for e in range(2):
                chosen = sel[t] == e
                ax.barh(
                    t + (0.2 if e == 0 else -0.2),
                    sb[t, e],
                    height=0.38,
                    color=EXPERT_COLORS[e],
                    alpha=0.9 if chosen else 0.25,
                )
                ax.text(
                    sb[t, e] + 0.01,
                    t + (0.2 if e == 0 else -0.2),
                    f"{sb[t, e]:.2f}",
                    va="center",
                    fontsize=7.5,
                )
        maxvio = load.max() / load.mean() - 1
        ax.set_title(
            f"step {step}: b = ({bias[0]:+.1f}, {bias[1]:+.1f})\nload ({load[0]}, {load[1]}), MaxVio {maxvio:.1f}",
            fontsize=9.5,
        )
        ax.set_xlim(0, 1.25)
        ax.set_xlabel("s + b (solid = selected)", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(4), [f"token {t}" for t in range(4)])
    axes[0].invert_yaxis()
    axes[0].legend(
        [
            Rectangle((0, 0), 1, 1, color=EXPERT_COLORS[0]),
            Rectangle((0, 0), 1, 1, color=EXPERT_COLORS[1]),
        ],
        ["expert 0", "expert 1"],
        fontsize=8,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        framealpha=1.0,
    )
    fig.suptitle(
        "The bias as a price: busy expert 0 gets more expensive, and the closest calls (token 2, then token 1) move first",
        fontsize=10,
        y=1.05,
    )
    fig.tight_layout()
    save(fig, NB, "bias_price_trace")
    return states


def bias_balancing_trace():
    """Cell 32: the load of the 8 experts during 300 bias updates of a frozen, skewed router."""
    loads = {  # cell 32 of solutions/07_moe.ipynb
        0: [144, 273, 422, 659, 1010, 1389, 1889, 2406],
        50: [306, 553, 835, 1022, 1020, 1024, 1435, 1997],
        100: [604, 970, 1024, 1015, 1015, 1020, 1028, 1516],
        150: [1011, 1015, 1018, 1027, 1023, 1023, 1029, 1046],
        300: [1030, 1011, 1012, 1037, 1032, 1019, 1027, 1024],
    }
    maxvio = {0: 1.350, 50: 0.950, 100: 0.480, 150: 0.021, 300: 0.013}
    final_bias = [0.149, 0.135, 0.119, 0.089, 0.046, 0.0, -0.068, -0.153]
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 3.5), dpi=150, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    ax = axes[0]
    cmap = plt.get_cmap("Blues")
    for i, (step, load) in enumerate(loads.items()):
        ax.plot(
            range(8),
            load,
            "o-",
            color=cmap(0.35 + 0.65 * i / 4),
            label=f"step {step}: MaxVio {maxvio[step]:.3f}",
        )
    ax.axhline(1024, color=TEXT, linestyle=":", linewidth=1)
    ax.text(0, 1080, "mean 1024", fontsize=8)
    ax.set_xticks(range(8), [f"e{e}" for e in range(8)])
    ax.set_ylabel("assignments (N·k = 8192)")
    ax.set_title("load of each expert; the router weights never change", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    ax.bar(
        range(8),
        final_bias,
        color=[HIGHLIGHT if v < 0 else VALUE for v in final_bias],
        alpha=0.85,
    )
    ax.axhline(0, color=TEXT, linewidth=0.8)
    ax.set_xticks(range(8), [f"e{e}" for e in range(8)])
    ax.set_title(
        "the final bias b: popular experts pay, rare ones get a bonus", fontsize=10
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "bias_balancing_trace")


# ------------------------------------------------------------------ 6. fine-grained and shared
def fine_grained():
    """The same 32 hidden units as 4 experts x 8 (top-1), as 8 experts x 4 (top-2), and with a shared one."""
    fig, ax = canvas(26, 8.4)
    text(
        ax,
        (13, 8.2),
        "The same 32 hidden units, cut finer: 8 active units in every version",
        size=12,
        weight="bold",
    )
    versions = [
        ("coarse: 4 experts × 8 units, top-1", 4, 8, [1], 0, math.comb(4, 1)),
        ("fine (m = 2): 8 experts × 4 units, top-2", 8, 4, [1, 6], 0, math.comb(8, 2)),
        ("1 shared + 7 routed × 4 units, top-1", 8, 4, [0, 6], 1, math.comb(7, 1)),
    ]
    for r, (name, n_exp, width, active, n_shared, combos) in enumerate(versions):
        y = 6.2 - r * 2.5
        text(ax, (0.3, y + 1.25), name, size=9.5, ha="left", weight="bold")
        x = 0.3
        for e in range(n_exp):
            shared = e < n_shared
            on = e in active
            color = WEIGHT if shared else (EXPERT_COLORS[e % 8] if on else MASKED)
            for u in range(width):
                ax.add_patch(
                    Rectangle(
                        (x + u * 0.5, y),
                        0.48,
                        0.8,
                        color=color,
                        alpha=0.9 if on else 0.6,
                    )
                )
            if shared:
                text(ax, (x + width * 0.25, y - 0.3), "shared", size=7.5, color=WEIGHT)
            x += width * 0.5 + 0.35
        text(
            ax,
            (19.4, y + 0.4),
            f"choices per token: C({n_exp - n_shared}, {len(active) - n_shared}) = {combos}",
            size=9,
            ha="left",
        )
    text(
        ax,
        (13, -0.2),
        "colored = active for one token. Total units and active units are the same in all three rows.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "fine_grained")


def memorization_result():
    """Cell 36: final loss on 4096 random pairs, 2 seeds, same expert and active parameters."""
    names = [
        "coarse\n16 x 64, top-1",
        "fine\n64 x 16, top-4",
        "1 shared +\n63 x 16, top-3",
    ]
    losses = [
        (0.084, 0.073),
        (0.043, 0.042),
        (0.040, 0.041),
    ]  # cell 36 of solutions/07_moe.ipynb
    routers = [512, 2048, 2016]
    fig, ax = plt.subplots(figsize=(7.5, 3.3), dpi=150)
    for i, pair in enumerate(losses):
        for j, v in enumerate(pair):
            ax.bar(
                i + (j - 0.5) * 0.35,
                v,
                width=0.33,
                color=[WEIGHT, OUTPUT, VALUE][i],
                alpha=0.6 + 0.3 * j,
            )
            ax.text(
                i + (j - 0.5) * 0.35, v + 0.002, f"{v:.3f}", ha="center", fontsize=8
            )
    ax.set_xticks(
        range(3),
        [f"{n}\nrouter: {r:,d} weights" for n, r in zip(names, routers)],
        fontsize=8,
    )
    ax.set_ylim(0, 0.1)
    ax.set_ylabel("final training loss")
    ax.set_title(
        "Measured: 65,536 expert and 4,096 active params each; seed 0 and seed 1",
        fontsize=9.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "memorization_result")


# ------------------------------------------------------------------ 7. MoE against dense
def moe_vs_dense():
    """Cell 38: validation loss of the 3 GPTs at steps 375, 750, 1125, 1500."""
    steps = [375, 750, 1125, 1500]
    curves = {  # cell 38 of solutions/07_moe.ipynb
        "dense-small (70,016 total = active)": (
            [2.293, 2.010, 1.922, 1.877],
            WEIGHT,
            "o-",
        ),
        "MoE 8 x 128, top-1 (300,416 total, 71,040 active)": (
            [2.331, 2.048, 1.906, 1.848],
            OUTPUT,
            "s-",
        ),
        "dense-large (299,392 total = active)": (
            [2.193, 1.968, 1.855, 1.801],
            QUERY,
            "^-",
        ),
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 3.5), dpi=150, gridspec_kw={"width_ratios": [1.4, 1]}
    )
    ax = axes[0]
    for name, (vals, color, style) in curves.items():
        ax.plot(steps, vals, style, color=color, label=name)
    ax.set_xticks(steps)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss")
    ax.legend(fontsize=7.5)
    ax.set_title("one seed: MoE starts worst and passes dense-small", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    rows = [
        ("", "FLOPs / token", "params in memory"),
        ("dense-small", "small", "small"),
        ("MoE", "small", "large"),
        ("dense-large", "large", "large"),
    ]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            ax.text(
                0.2 + c * 3.4,
                5.2 - r * 1.0,
                cell,
                fontsize=9,
                weight="bold" if r == 0 or c == 0 else "normal",
            )
    ax.add_patch(
        Rectangle((3.3, 2.75), 2.9, 1.9, fill=False, edgecolor=OUTPUT, linestyle="--")
    )
    ax.add_patch(
        Rectangle((6.7, 1.75), 3.2, 1.9, fill=False, edgecolor=QUERY, linestyle="--")
    )
    ax.text(4.75, 2.4, "equal", ha="center", fontsize=8.5, color=OUTPUT)
    ax.text(8.3, 1.4, "equal", ha="center", fontsize=8.5, color=QUERY)
    ax.set_title("each comparison holds a different cost fixed", fontsize=10)
    fig.tight_layout()
    save(fig, NB, "moe_vs_dense")


# ------------------------------------------------------------------ 8. expert parallelism
def ep_steps():
    """W = 4 ranks, 2 experts each: what each rank holds, and the five steps of one layer."""
    fig, ax = canvas(28, 9.4)
    text(
        ax,
        (14, 9.2),
        "Expert parallelism: E = 8 experts on W = 4 ranks (as in the check of Exercise 6)",
        size=11.5,
        weight="bold",
    )
    n_tokens = [20, 13, 7, 30]
    steps = [
        ("1. route", "local", "#DCE6F2"),
        ("2. dispatch", "all-to-all", "#FBE5D6"),
        ("3. experts", "local", "#E2EFDA"),
        ("4. combine", "all-to-all", "#FBE5D6"),
        ("5. Σ gate·out", "local", "#DCE6F2"),
    ]
    text(ax, (1.4, 7.6), "holds", size=9, weight="bold")
    for c, (name, kind, _) in enumerate(steps):
        text(ax, (9.6 + c * 3.7, 7.6), name, size=9, weight="bold")
        text(
            ax,
            (9.6 + c * 3.7, 7.1),
            kind,
            size=8,
            color=HIGHLIGHT if kind == "all-to-all" else GRAY,
        )
    for r in range(4):
        y = 5.6 - r * 1.45
        text(ax, (0.2, y + 0.45), f"rank {r}", size=9.5, ha="left", weight="bold")
        ax.add_patch(Rectangle((2.0, y), 1.6, 0.9, color=QUERY, alpha=0.85))
        text(ax, (2.8, y + 0.45), f"x ({n_tokens[r]}, d)", size=7.5, color="white")
        for j in range(2):
            e = 2 * r + j
            ax.add_patch(
                Rectangle(
                    (3.8 + j * 0.9, y), 0.8, 0.9, color=EXPERT_COLORS[e], alpha=0.9
                )
            )
            text(ax, (4.2 + j * 0.9, y + 0.45), f"e{e}", size=8, color="white")
        ax.add_patch(Rectangle((5.7, y), 1.3, 0.9, color=WEIGHT, alpha=0.5))
        text(ax, (6.35, y + 0.45), "router", size=7.5)
        for c, (_, _, color) in enumerate(steps):
            box(ax, (8.0 + c * 3.7, y + 0.05), 3.2, 0.8, color=color)
        text(ax, (9.6, y + 0.45), "top-k of own tokens", size=7.5)
        text(ax, (17.0, y + 0.45), f"run e{2 * r}, e{2 * r + 1}", size=7.5)
        text(ax, (24.4, y + 0.45), "own tokens", size=7.5)
    for c in (1, 3):  # every rank sends to every rank: draw all W x W lines
        x_left = 8.0 + c * 3.7 + 0.25
        x_right = x_left + 2.7
        for src in range(4):
            for dst in range(4):
                y_src = 5.6 - src * 1.45 + 0.45
                y_dst = 5.6 - dst * 1.45 + 0.45
                ax.plot(
                    [x_left, x_right],
                    [y_src, y_dst],
                    color=OUTPUT if src == dst else HIGHLIGHT,
                    alpha=0.8 if src == dst else 0.45,
                    linewidth=1.0,
                )
    text(
        ax,
        (14, 0.25),
        "attention, router, and shared experts are copied on every rank; the routed experts are split",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "ep_steps")


def dispatch_plan_fig():
    """Exercise 6a on the check case: the destination rank, a stable sort, and send_counts."""
    expert_idx = np.array([5, 0, 3, 1, 4, 2, 0, 7])
    epr, W = 2, 4
    dest = expert_idx // epr
    order = np.argsort(dest, kind="stable")
    counts = np.bincount(dest, minlength=W)
    fig, ax = canvas(22, 9.2)
    text(
        ax,
        (11, 9.0),
        "dispatch_plan: group the assignments by destination rank, with a STABLE sort",
        size=11.5,
        weight="bold",
    )
    x0 = 5.5
    rows = [
        ("assignment a", list(range(8)), [MASKED] * 8),
        ("expert_idx[a]", expert_idx.tolist(), [EXPERT_COLORS[e] for e in expert_idx]),
        ("dest = expert // 2", dest.tolist(), [HEAD_COLORS[d] for d in dest]),
    ]
    for r, (name, vals, colors) in enumerate(rows):
        y = 7.2 - r * 1.1
        matrix(ax, (x0, y), 1, 8, values=[vals], cell_colors=[colors])
        text(ax, (x0 - 0.3, y + 0.5), name, size=9, ha="right")
    text(
        ax,
        (x0 + 8.6, 4.5),
        "sort by dest,\nties keep their\noriginal order",
        size=8.5,
        ha="left",
    )
    arrow(ax, (x0 + 4, 4.9), (x0 + 4, 3.9))
    rows2 = [
        ("order", order.tolist(), [MASKED] * 8),
        (
            "expert_idx[order]",
            expert_idx[order].tolist(),
            [EXPERT_COLORS[e] for e in expert_idx[order]],
        ),
        ("dest", dest[order].tolist(), [HEAD_COLORS[d] for d in dest[order]]),
    ]
    for r, (name, vals, colors) in enumerate(rows2):
        y = 2.8 - r * 1.1
        matrix(ax, (x0, y), 1, 8, values=[vals], cell_colors=[colors])
        text(ax, (x0 - 0.3, y + 0.5), name, size=9, ha="right")
    start = 0
    for rank, c in enumerate(counts):
        color = HEAD_COLORS[rank]
        ax.plot(
            [x0 + start + 0.08, x0 + start + c - 0.08], [0.15, 0.15], color=color, lw=3
        )
        label = f"rank {rank}: {c}" if c > 1 else f"r{rank}: {c}"
        text(ax, (x0 + start + c / 2, -0.25), label, size=8, color=color)
        start += c
    text(
        ax,
        (x0 + 8.6, 1.3),
        f"send_counts = {counts.tolist()}\nthe caller cuts with\nsplit(send_counts)",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "dispatch_plan")
    return order, counts


def all_to_all_transpose():
    """Exercise 6b and the traffic of the check: the all-to-all is a transpose of the W x W table."""
    traffic = np.array(
        [[6, 13, 12, 9], [1, 10, 10, 5], [3, 3, 5, 3], [16, 12, 16, 16]]
    )  # cell 44
    W = 4
    fig, ax = canvas(26, 9.2)
    text(
        ax,
        (13, 9.0),
        "The all-to-all moves piece send[src][dst] to recv[dst][src]: a transpose",
        size=11.5,
        weight="bold",
    )
    send_vals = [[f"{s}→{d}\n{traffic[s, d]}" for d in range(W)] for s in range(W)]
    recv_vals = [[f"{s}→{d}\n{traffic[s, d]}" for s in range(W)] for d in range(W)]
    send_colors = [
        [OUTPUT if s == d else HEAD_COLORS[s] for d in range(W)] for s in range(W)
    ]
    recv_colors = [
        [OUTPUT if s == d else HEAD_COLORS[s] for s in range(W)] for d in range(W)
    ]

    def big_matrix(x0, y0, vals, colors, row_name, col_name, title_text):
        for r in range(W):
            for c in range(W):
                ax.add_patch(
                    Rectangle(
                        (x0 + c * 1.6, y0 + (W - 1 - r) * 1.3),
                        1.55,
                        1.25,
                        color=colors[r][c],
                        alpha=0.85,
                    )
                )
                text(
                    ax,
                    (x0 + c * 1.6 + 0.78, y0 + (W - 1 - r) * 1.3 + 0.62),
                    vals[r][c],
                    size=8,
                    color="white",
                )
            text(
                ax,
                (x0 - 0.2, y0 + (W - 1 - r) * 1.3 + 0.62),
                f"{row_name} {r}",
                size=8.5,
                ha="right",
            )
        for c in range(W):
            text(
                ax,
                (x0 + c * 1.6 + 0.78, y0 + W * 1.3 + 0.25),
                f"{col_name} {c}",
                size=8.5,
            )
        text(ax, (x0 + W * 0.8, y0 + W * 1.3 + 1.0), title_text, size=10, weight="bold")

    big_matrix(
        2.5, 1.5, send_vals, send_colors, "rank", "to", "send: row = src, column = dst"
    )
    arrow(ax, (9.4, 4.1), (12.6, 4.1), width=2)
    text(ax, (11.0, 4.6), "all-to-all", size=9.5, weight="bold")
    big_matrix(
        15.0,
        1.5,
        recv_vals,
        recv_colors,
        "rank",
        "from",
        "recv: row = dst, column = src",
    )
    rows_total = int(traffic.sum())
    local = int(np.trace(traffic))
    text(
        ax,
        (13, 0.4),
        f"label s→d with its row count from the check. Purple diagonal: {local} of {rows_total} rows stay on their rank; "
        f"{rows_total - local} ({(rows_total - local) / rows_total:.0%}) cross the network.",
        size=8.5,
        color=GRAY,
    )
    text(
        ax,
        (21.8, 3.3),
        "row sums of recv\n= work in step 3:\n"
        + "\n".join(f"rank {d}: {int(traffic[:, d].sum())}" for d in range(W)),
        size=8,
        ha="left",
        va="center",
    )
    save(fig, NB, "all_to_all_transpose")
    return traffic


if __name__ == "__main__":
    moe_overview()
    params_vs_flops()
    s, idx, gates, gn = topk_gate_matrix()
    print("top-2 gates:\n", np.round(gates, 3), "\nnormalized:\n", np.round(gn, 3))
    combine_scatter()
    print("capacity example positions, C:", capacity_buffer())
    print("positions of the check case:\n", positions_cumsum())
    drop_rate()
    skewed_capacity()
    print("balance example L_bal =", balance_loss_example())
    zloss_bf16()
    print("share of the two busiest experts:", load_after_training())
    two_balancers()
    for b, sel, load in bias_price_trace():
        print("bias", b, "selected", sel, "load", load)
    bias_balancing_trace()
    fine_grained()
    memorization_result()
    moe_vs_dense()
    ep_steps()
    print("dispatch order, counts:", dispatch_plan_fig())
    all_to_all_transpose()
    print("saved the figures of notebook 07")
