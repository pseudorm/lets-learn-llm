"""Figures of notebook 01 (the Transformer). Run: .venv/bin/python figures/fig_01.py

Numbers that come from a run of the notebook are copied from the outputs of
solutions/01_transformer.ipynb; each such function says which cell. All other
numbers are computed here.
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
    symbol,
    text,
)

NB = "01"
GOOD = "#2E7D32"  # green text for "correct"
TOKEN_COLORS = {"a": "#4C9F9F", "b": "#B07AA1", "c": "#C9A227"}  # tokens a, b, c


def softmax(z, axis=-1):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def fmt(v, digits=2):
    if v == -np.inf:
        return "−∞"
    return f"{v:.{digits}f}"


# --------------------------------------------------------------------- 1. the big picture
def model_overview():
    """The data flow of the full model, with the shape after each step."""
    fig, ax = canvas(30, 7.4)
    text(
        ax,
        (15, 7.1),
        "The whole model: every block takes (B, T, d) and gives back (B, T, d)",
        size=12,
        weight="bold",
    )
    stages = [
        ("idx", "(B, T)", "#EEEEEE"),
        ("embedding\n(lookup)", None, "#EEEEEE"),
        ("+ positional\nencoding", None, "#EEEEEE"),
        ("block 1", None, "#E8E0F0"),
        ("block L", None, "#E8E0F0"),
        ("LayerNorm\n+ linear d → V", None, "#EEEEEE"),
        ("logits", "(B, T, V)", "#EEEEEE"),
    ]
    xs = [0.3, 4.3, 8.6, 13.2, 17.6, 21.9, 26.6]
    widths = [2.8, 3.2, 3.2, 3.0, 3.0, 3.6, 3.1]
    y, h = 3.4, 1.8
    for (name, _, color), x, w in zip(stages, xs, widths):
        box(ax, (x, y), w, h, name, color=color, size=9.5)
    shapes = ["(B, T)", "(B, T, d)", "(B, T, d)", "(B, T, d)", "(B, T, d)", ""]
    for i in range(len(xs) - 1):
        x0 = xs[i] + widths[i]
        x1 = xs[i + 1]
        if i == 3:
            text(ax, ((x0 + x1) / 2, y + h / 2), "…", size=16)
            continue
        arrow(ax, (x0 + 0.05, y + h / 2), (x1 - 0.05, y + h / 2))
        if shapes[i]:
            text(ax, ((x0 + x1) / 2, y - 0.45), shapes[i], size=8, color="#555")
    text(ax, (27.1 + 1.0, y - 0.45), "(B, T, V)", size=8, color="#555")
    text(ax, (1.7, y - 0.45), "token IDs", size=8, color="#555")
    # inside a block
    box(ax, (12.6, 0.2), 8.6, 2.2, "", color="white", edge="#B0A0C8")
    text(
        ax,
        (16.9, 1.75),
        "inside a block: two sublayers, each adds to x",
        size=8.5,
        color=OUTPUT,
    )
    text(
        ax,
        (16.9, 1.05),
        "attention: mixes information between positions",
        size=8.5,
    )
    text(ax, (16.9, 0.55), "FFN: processes each position alone", size=8.5)
    ax.plot([14.7, 13.6], [3.4, 2.4], color="#B0A0C8", lw=1)
    ax.plot([19.1, 20.4], [3.4, 2.4], color="#B0A0C8", lw=1)
    text(
        ax,
        (15, 6.2),
        "B = batch size, T = tokens per sequence, d = model width, V = vocabulary size",
        size=9,
        color="#555",
    )
    save(fig, NB, "model_overview")


# --------------------------------------------------------------------- 2. PE table, d = 4
def pe_table_d4():
    """The angle table (max_len, d/2) and how its sin and cos fill the even and odd columns."""
    fig, ax = canvas(25, 9.2)
    text(
        ax,
        (12.5, 8.9),
        "d = 4: one angle per pair, then sin into the even column, cos into the odd column",
        size=11.5,
        weight="bold",
    )
    pos = np.arange(4)
    omegas = [1.0, 10000 ** (-2 / 4)]  # 1 and 0.01
    angles = [[f"{p * w:g}" for w in omegas] for p in pos]
    matrix(
        ax,
        (2.0, 1.6),
        4,
        2,
        values=angles,
        cell_colors=[[QUERY, KEY]] * 4,
        shape="(max_len, d/2)",
    )
    text(ax, (3.0, 7.0), "angles = pos · ω_i", size=11, weight="bold")
    for p in pos:
        text(ax, (1.4, 5.1 - p), f"pos {p}", size=8.5, ha="right")
    text(ax, (3.0, 6.3), "ω₀ = 1", size=8, color=QUERY)
    text(ax, (3.0, 5.85), "ω₁ = 0.01", size=8, color=KEY)
    arrow(ax, (4.5, 3.6), (8.3, 3.6), label="sin, cos", label_offset=(0, 0.15))
    values = []
    for p in pos:
        row = []
        for w in omegas:
            row += [f"{math.sin(p * w):.3f}", f"{math.cos(p * w):.3f}"]
        values.append(row)
    cols = [QUERY, QUERY, KEY, KEY]
    # draw pe with two-unit-wide cells so that 3 decimals fit
    for r in range(4):
        for c in range(4):
            ax.add_patch(
                plt.Rectangle(
                    (8.8 + 2 * c, 1.6 + 3 - r),
                    2,
                    1,
                    facecolor=cols[c],
                    alpha=0.85 if c % 2 == 0 else 0.6,
                    edgecolor="white",
                    linewidth=1.2,
                )
            )
            text(
                ax,
                (8.8 + 2 * c + 1, 1.6 + 3 - r + 0.5),
                values[r][c],
                size=9,
                color="white",
            )
    heads = ["col 0 = sin", "col 1 = cos", "col 2 = sin", "col 3 = cos"]
    for c, name in enumerate(heads):
        text(ax, (9.8 + 2 * c, 5.95), name, size=8, color=cols[c])
    text(ax, (12.8, 6.7), "pe", size=11, weight="bold")
    text(ax, (10.8, 7.35), "pair 0 (fast)", size=9, color=QUERY)
    text(ax, (14.8, 7.35), "pair 1 (slow)", size=9, color=KEY)
    text(
        ax, (12.8, 1.2), "(max_len, d): even = pe[:, 0::2], odd = pe[:, 1::2]", size=8.5
    )
    text(
        ax,
        (17.5, 4.3),
        "pair 0 changes a lot\nfrom row to row:\nit separates neighbours",
        size=8.5,
        ha="left",
        color=QUERY,
    )
    text(
        ax,
        (17.5, 2.3),
        "pair 1 hardly moves:\nit separates positions\nhundreds apart",
        size=8.5,
        ha="left",
        color=KEY,
    )
    save(fig, NB, "pe_table_d4")


# --------------------------------------------------------------------- 3. PE rotation
def pe_rotation():
    """Pair 0 as a point on a circle; a shift of k = 2 is the same turn from every start."""
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.6), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    ax = axes[0]
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#BBBBBB"))
    ax.axhline(0, color="#DDDDDD", lw=0.8)
    ax.axvline(0, color="#DDDDDD", lw=0.8)
    for p in range(6):
        x, y = math.sin(p), math.cos(p)
        ax.plot(x, y, "o", color=QUERY, ms=7)
        off = 1.2
        ax.text(off * x, off * y, f"pos {p}", ha="center", va="center", fontsize=8.5)
    for start, color in [(0, HIGHLIGHT), (1, OUTPUT), (3, WEIGHT)]:
        a = np.linspace(start, start + 2, 30)
        r = 0.45 + 0.17 * [0, 1, 3].index(start)
        mid = start + 1
        ax.text(
            (r - 0.13) * math.sin(mid),
            (r - 0.13) * math.cos(mid),
            f"{start}→{start + 2}",
            color=color,
            fontsize=8,
            ha="center",
            va="center",
            weight="bold",
        )
        ax.plot(r * np.sin(a), r * np.cos(a), color=color, lw=2)
        ax.annotate(
            "",
            xy=(r * math.sin(start + 2), r * math.cos(start + 2)),
            xytext=(r * math.sin(start + 1.9), r * math.cos(start + 1.9)),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2),
        )
    ax.text(1.55, 1.3, "x = sin, y = cos", fontsize=8, color="#666", ha="right")
    ax.set_title(
        "pair 0 (ω = 1): a shift of k = 2 is the SAME 2-radian turn\n"
        "from pos 0, from pos 1, from pos 3, ...",
        fontsize=9.5,
    )
    ax.set_xlim(-1.5, 1.6)
    ax.set_ylim(-1.4, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")

    # right: the worked example as matrices
    ax = axes[1]
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7)
    ax.axis("off")
    c2, s2 = math.cos(2), math.sin(2)
    p1 = (math.sin(1), math.cos(1))
    p3 = (p1[0] * c2 + p1[1] * s2, -p1[0] * s2 + p1[1] * c2)
    matrix(
        ax,
        (0.3, 3.0),
        1,
        2,
        values=[[f"{p1[0]:.3f}", f"{p1[1]:.3f}"]],
        color=QUERY,
        label="p₀(1)",
        shape="(sin 1, cos 1)",
        fontsize=8,
    )
    symbol(ax, (2.9, 3.5), "@")
    matrix(
        ax,
        (3.5, 2.5),
        2,
        2,
        values=[[f"{c2:.3f}", f"{-s2:.3f}"], [f"{s2:.3f}", f"{c2:.3f}"]],
        color=WEIGHT,
        label="R₂,₀",
        shape="k = 2, b = 2 rad",
        fontsize=8,
    )
    symbol(ax, (6.2, 3.5), "=")
    matrix(
        ax,
        (6.8, 3.0),
        1,
        2,
        values=[[f"{p3[0]:.3f}", f"{p3[1]:.3f}"]],
        color=OUTPUT,
        label="p₀(3)",
        shape="(sin 3, cos 3)",
        fontsize=8,
    )
    ax.text(
        0.3,
        1.0,
        "R contains only k and ω_i, never pos. So the same R also takes\n"
        "pos 0 → 2, pos 2 → 4, pos 100 → 102. Stacking one R per pair\n"
        "on a diagonal gives PE(pos + k) = PE(pos) · R_k for the whole vector.",
        fontsize=8.5,
        va="center",
    )
    ax.text(
        0.3,
        6.3,
        "the worked example, with the values of the d = 4 table",
        fontsize=9.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "pe_rotation")


# --------------------------------------------------------------------- 4. dot vs distance
def pe_similarity():
    """PE(pos)·PE(pos+k) = sum_i cos(k w_i) for d = 64, with the measured means."""
    d = 64
    w = 10000 ** (-np.arange(0, d, 2) / d)
    k = np.arange(0, 200)
    curve = np.cos(k[:, None] * w[None, :]).sum(1)
    # measured means, from the 🔬 cell after Exercise 1b (cell 14 of the solution)
    measured = {1: 30.917, 4: 23.934, 16: 19.373, 64: 13.906}
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=150)
    ax.plot(k, curve, color=QUERY, label="formula Σᵢ cos(k·ωᵢ)")
    ax.plot(
        list(measured),
        list(measured.values()),
        "o",
        color=HIGHLIGHT,
        label="measured mean over all pos (spread < 1e-4)",
    )
    for kk, v in measured.items():
        ax.text(kk + 4, v - 2.2, f"{v:.1f}", fontsize=8, color=HIGHLIGHT, weight="bold")
    ax.axhline(d / 2, color="#999", ls=":", lw=1)
    ax.set_ylim(5, 35)
    ax.text(199, d / 2 + 0.6, "k = 0: ‖PE‖² = d/2 = 32", ha="right", fontsize=8)
    ax.set_xlabel("distance k")
    ax.set_ylabel("PE(pos) · PE(pos + k)")
    ax.set_title(
        "d = 64: the similarity of two positions depends only on how far apart they are",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "pe_similarity")


# --------------------------------------------------------------------- 5. probes
def probe_accuracy():
    """Measured accuracy of the linear probes (cell 16 of the solution)."""
    widths = ["d = 16", "d = 64", "d = 256"]
    token = [100.0, 100.0, 100.0]
    position = [32.6, 84.0, 98.5]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7, 3.0), dpi=150)
    b1 = ax.bar(x - 0.2, token, 0.38, color=VALUE, label="read the token (65 classes)")
    b2 = ax.bar(
        x + 0.2, position, 0.38, color=KEY, label="read the position (64 classes)"
    )
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                fontsize=8,
            )
    ax.axhline(1.6, color="#888", ls=":", lw=1)
    ax.text(2.45, 3.5, "chance ≈ 1.6%", fontsize=8, ha="right", color="#555")
    ax.set_xticks(x, widths)
    ax.set_ylim(0, 128)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(
        "x = E[token] + PE[pos]: a linear probe reads both parts once d is large",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "probe_accuracy")


# --------------------------------------------------------------------- 6. Q @ K^T
def qk_scores():
    """The example of the notebook: Q @ K^T / sqrt(2), then softmax of each row."""
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    K = Q.copy()
    A = Q @ K.T / math.sqrt(2)
    W = softmax(A)
    fig, ax = canvas(27, 9.5)
    text(
        ax,
        (13.5, 9.2),
        "Scores: row t of Q meets column s of Kᵀ.  Weights: a softmax along each row.",
        size=11.5,
        weight="bold",
    )
    y0 = 2.5
    q_colors = [[QUERY] * 2 for _ in range(3)]
    q_colors[0] = [HIGHLIGHT] * 2
    matrix(
        ax,
        (0.8, y0),
        3,
        2,
        values=[[f"{v:g}" for v in r] for r in Q],
        cell_colors=q_colors,
        label="Q",
        shape="(T, d_k) = (3, 2)",
    )
    for t in range(3):
        text(ax, (0.5, y0 + 2.5 - t), f"q{t}", size=8, ha="right", color=QUERY)
    symbol(ax, (3.6, y0 + 1.5), "@")
    kt_colors = [[KEY] * 3 for _ in range(2)]
    for r in range(2):
        kt_colors[r][2] = HIGHLIGHT
    matrix(
        ax,
        (4.4, y0 + 0.5),
        2,
        3,
        values=[[f"{v:g}" for v in K[:, r]] for r in range(2)],
        cell_colors=kt_colors,
        shape="(d_k, S) = (2, 3)",
    )
    text(ax, (5.9, y0 + 3.6), "Kᵀ", size=11, weight="bold")
    for s in range(3):
        text(ax, (4.9 + s, y0 + 2.85), f"k{s}", size=8, color=KEY)
    symbol(ax, (8.3, y0 + 1.5), "/ √2  =", 13)
    a_colors = [[OUTPUT] * 3 for _ in range(3)]
    a_colors[0][2] = HIGHLIGHT
    matrix(
        ax,
        (9.6, y0),
        3,
        3,
        values=[[f"{v:.2f}" for v in r] for r in A],
        cell_colors=a_colors,
        label="A = QKᵀ/√d_k",
        shape="(T, S): one score per pair",
    )
    text(ax, (11.1, y0 - 1.0), "row = query t, column = key s", size=8, color="#555")
    arrow(ax, (13.0, y0 + 1.5), (16.0, y0 + 1.5), label="softmax\nalong each row")
    w_colors = [[OUTPUT] * 3 for _ in range(3)]
    matrix(
        ax,
        (16.4, y0),
        3,
        3,
        values=[[f"{v:.2f}" for v in r] for r in W],
        cell_colors=w_colors,
        label="W",
        shape="(T, S)",
    )
    for t in range(3):
        text(ax, (19.9, y0 + 2.5 - t), "→ sums to 1", size=8, ha="left", color="#555")
    text(
        ax,
        (0.3, 7.6),
        "q0 · k2 = 1·1 + 0·1 = 1,  and 1 / √2 = 0.71  (the red row meets the red column)",
        size=9.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (0.3, 0.4),
        "Row 0 of the scores is (0.71, 0, 0.71): e^0.71 = 2.03 twice and e^0 = 1, "
        "sum 5.06, so W[0] = (0.40, 0.20, 0.40).",
        size=9,
        ha="left",
    )
    save(fig, NB, "qk_scores")


# --------------------------------------------------------------------- 7. causal mask
def causal_mask():
    """A 4 x 4 example: scores, the causal mask, the masked scores, the weights."""
    scores = np.array(
        [[2.0, 1.0, 0.0, 1.0], [0.0, 1.0, 3.0, 2.0], [1.0, 0.0, 2.0, 3.0], [1, 2, 0, 1]]
    )
    mask = np.tril(np.ones((4, 4)))
    masked = np.where(mask == 1, scores, -np.inf)
    W = softmax(masked)
    fig, ax = canvas(28, 9.3)
    text(
        ax,
        (14, 9.0),
        "The causal mask: query t may use only keys s ≤ t. Block BEFORE the softmax.",
        size=11.5,
        weight="bold",
    )
    y0 = 3.0

    def colors(fn):
        return [[fn(r, c) for c in range(4)] for r in range(4)]

    matrix(
        ax,
        (0.8, y0),
        4,
        4,
        values=[[f"{v:g}" for v in r] for r in scores],
        color=OUTPUT,
        label="scores A",
        shape="(T, S) = (4, 4); column s = key s",
    )
    for t in range(4):
        text(ax, (0.55, y0 + 3.5 - t), f"t={t}", size=8, ha="right")
    text(ax, (5.6, y0 + 2), "with", size=9, color="#555")
    matrix(
        ax,
        (6.4, y0),
        4,
        4,
        values=[["1" if mask[r, c] else "0" for c in range(4)] for r in range(4)],
        cell_colors=colors(lambda r, c: GOOD if mask[r, c] else MASKED),
        label="mask M = tril(ones)",
        shape="1 = allowed, 0 = blocked",
    )
    arrow(ax, (10.6, y0 + 2), (12.2, y0 + 2))
    matrix(
        ax,
        (12.4, y0),
        4,
        4,
        values=[[fmt(v, 0) if v != -np.inf else "−∞" for v in r] for r in masked],
        cell_colors=colors(lambda r, c: OUTPUT if mask[r, c] else MASKED),
        label="masked_fill(M == 0, −∞)",
        shape="the future becomes −∞",
    )
    arrow(ax, (16.6, y0 + 2), (18.4, y0 + 2), label="softmax\nper row")
    matrix(
        ax,
        (18.6, y0),
        4,
        4,
        values=[[f"{v:.2f}" for v in r] for r in W],
        cell_colors=colors(lambda r, c: OUTPUT if mask[r, c] else MASKED),
        label="weights W",
        shape="e^−∞ = 0: exact zeros",
        fontsize=8,
    )
    row2_after = softmax(scores[2]) * mask[2]
    text(
        ax,
        (23.2, y0 + 3.4),
        "each row sums to 1\nover the allowed keys",
        size=8.5,
        ha="left",
        color=GOOD,
    )
    text(
        ax,
        (23.2, y0 + 1.2),
        "row 2: e¹, e⁰, e² = 2.72, 1, 7.39\n/ 11.11 → 0.24, 0.09, 0.67",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (0.3, 0.7),
        "✗ Mask AFTER the softmax instead: row 2 = softmax(1, 0, 2, 3) = "
        f"({', '.join(f'{v:.3f}' for v in softmax(scores[2]))}), "
        f"then zero the last entry → ({', '.join(f'{v:.3f}' for v in row2_after)}), "
        f"which sums to only {row2_after.sum():.3f}.",
        size=8.8,
        ha="left",
        color=HIGHLIGHT,
    )
    save(fig, NB, "causal_mask")
    return W


# --------------------------------------------------------------------- 8. W @ V
def weights_at_v():
    """W @ V: each output row is a weighted mean of the value rows."""
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
    W = softmax(Q @ Q.T / math.sqrt(2))
    out = W @ V
    fig, ax = canvas(25, 8.6)
    text(
        ax,
        (12.5, 8.3),
        "W @ V: output row t is a mix of the value rows, with the weights of row t",
        size=11.5,
        weight="bold",
    )
    y0 = 2.6
    w_colors = [[OUTPUT] * 3 for _ in range(3)]
    w_colors[0] = [HIGHLIGHT] * 3
    matrix(
        ax,
        (0.8, y0),
        3,
        3,
        values=[[f"{v:.2f}" for v in r] for r in W],
        cell_colors=w_colors,
        label="W",
        shape="(T, S)",
    )
    symbol(ax, (4.6, y0 + 1.5), "@")
    matrix(
        ax,
        (5.5, y0),
        3,
        2,
        values=[[f"{v:g}" for v in r] for r in V],
        color=VALUE,
        label="V",
        shape="(S, d_v)",
    )
    for s in range(3):
        text(ax, (7.7, y0 + 2.5 - s), f"v{s}", size=8, ha="left", color=VALUE)
    symbol(ax, (9.2, y0 + 1.5), "=")
    o_colors = [[OUTPUT] * 2 for _ in range(3)]
    o_colors[0] = [HIGHLIGHT] * 2
    matrix(
        ax,
        (10.0, y0),
        3,
        2,
        values=[[f"{v:.2f}" for v in r] for r in out],
        cell_colors=o_colors,
        label="output",
        shape="(T, d_v)",
    )
    text(
        ax,
        (13.0, y0 + 2.9),
        "row 0 (red):",
        size=9.5,
        ha="left",
        color=HIGHLIGHT,
        weight="bold",
    )
    text(
        ax,
        (13.0, y0 + 2.0),
        "0.40 · (10, 0) + 0.20 · (0, 10) + 0.40 · (5, 5)",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (13.0, y0 + 1.2),
        "= (4.01 + 2.01,  1.98 + 2.01) = (6.02, 3.98)",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (13.0, y0 + 0.1),
        "q0 matched k0 and k2, so v0 and v2\nmake up most of its output",
        size=9,
        ha="left",
        color="#555",
    )
    text(
        ax,
        (0.3, 0.6),
        "The weights are ≥ 0 and sum to 1, so each output entry stays between the "
        "smallest and the largest entry of its V column.",
        size=9,
        ha="left",
        color="#555",
    )
    save(fig, NB, "weights_at_v")


# --------------------------------------------------------------------- 9. sqrt(d_k)
def scale_saturation():
    """softmax(1, 0, -1) against softmax(8, 0, -8), and the diagonal p(1 - p) of the Jacobian."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), dpi=150, sharey=True)
    for ax, z, name in [
        (axes[0], np.array([1.0, 0.0, -1.0]), "scores (1, 0, −1): std ≈ 1"),
        (
            axes[1],
            np.array([8.0, 0.0, -8.0]),
            "the same scores × 8 (= √64): no scale at d_k = 64",
        ),
    ]:
        p = softmax(z)
        g = p * (1 - p)
        x = np.arange(3)
        ax.bar(x - 0.19, p, 0.36, color=OUTPUT, label="weight p")
        ax.bar(x + 0.19, g, 0.36, color=HIGHLIGHT, label="p(1 − p): gradient size")
        for i in range(3):
            ax.text(i - 0.19, p[i] + 0.02, f"{p[i]:.4f}", ha="center", fontsize=7.5)
            ax.text(i + 0.19, g[i] + 0.02, f"{g[i]:.4f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, ["key 0", "key 1", "key 2"])
        ax.set_title(name, fontsize=9.5)
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Large scores make the softmax one-hot, and then almost no gradient flows back",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "scale_saturation")


# --------------------------------------------------------------------- 10. additive vs dot
def additive_cost():
    """The tensors of the two score functions, and the measured times (cell 28)."""
    fig = plt.figure(figsize=(12.5, 3.9), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.6, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.2, 7.6, "dot product: ONE matmul", fontsize=10, weight="bold", color=GOOD)
    matrix(ax, (0.3, 4.6), 2, 1, color=QUERY, label=None, shape="Q (T, d)")
    symbol(ax, (2.0, 5.6), "@", 13)
    matrix(ax, (2.7, 5.1), 1, 2, color=KEY, shape="Kᵀ (d, S)")
    symbol(ax, (5.4, 5.6), "=", 13)
    matrix(ax, (6.1, 4.6), 2, 2, color=OUTPUT, shape="(T, S)")
    ax.text(
        0.2,
        2.9,
        "additive: tanh(q_t W1 + k_s W2) · v for EVERY pair (t, s)",
        fontsize=10,
        weight="bold",
        color=HIGHLIGHT,
    )
    # a (T, S, d) block drawn as a stack of slices
    for i in range(5):
        ax.add_patch(
            plt.Rectangle(
                (0.6 + 0.35 * i, 0.3 + 0.2 * i),
                2,
                2,
                facecolor=HIGHLIGHT,
                alpha=0.35,
                edgecolor="white",
            )
        )
    ax.text(2.3, -0.15, "(B, T, S, d) in memory", fontsize=8.5, ha="center")
    ax.text(
        4.6,
        1.6,
        "one d-vector per pair, made with element-wise\nwork that the matmul units "
        "cannot do. At T = 256,\nB = 8, d = 64 that is 128 MiB of float32.",
        fontsize=8.5,
        va="center",
    )
    ax2 = fig.add_subplot(grid[1])
    # times in ms, from the 🔬 cell "the speed and the memory of the two scores" (cell 28)
    T = ["T = 64", "T = 128", "T = 256"]
    dot = [0.06, 0.15, 0.47]
    add = [3.91, 36.37, 102.54]
    x = np.arange(3)
    ax2.bar(x - 0.2, dot, 0.38, color=GOOD, label="dot product")
    ax2.bar(x + 0.2, add, 0.38, color=HIGHLIGHT, label="additive")
    for i in range(3):
        ax2.text(i - 0.2, dot[i] * 1.3, f"{dot[i]:g}", ha="center", fontsize=7.5)
        ax2.text(i + 0.2, add[i] * 1.3, f"{add[i]:g}", ha="center", fontsize=7.5)
    ax2.set_yscale("log")
    ax2.set_ylim(0.02, 600)
    ax2.set_xticks(x, T)
    ax2.set_ylabel("ms (log scale)")
    ax2.set_title("measured in the notebook (one CPU: 70-250× slower)", fontsize=9)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, NB, "additive_cost")


# --------------------------------------------------------------------- 11. one vs two heads
def heads_average():
    """One head must average two neighbours; two heads take one each. Measured accuracies."""
    fig = plt.figure(figsize=(13, 4.0), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], wspace=0.15)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 8.4)
    ax.set_aspect("equal")
    ax.axis("off")
    keys = ["t−2", "t−1", "t", "t+1", "t+2"]

    def row(y, weights, color, label):
        cells = [[color if w else MASKED for w in weights]]
        vals = [[f"{w:g}" if w else "·" for w in weights]]
        matrix(ax, (2.6, y), 1, 5, values=vals, cell_colors=cells, fontsize=9)
        ax.text(2.4, y + 0.5, label, ha="right", va="center", fontsize=9)

    ax.text(
        0.1,
        7.9,
        "the task: target[t] = (x[t−1] + x[t+1]) mod 10",
        fontsize=10,
        weight="bold",
    )
    for i, k in enumerate(keys):
        ax.text(3.1 + i, 7.05, k, ha="center", fontsize=8, color=KEY)
    row(5.9, [0, 0.5, 0, 0.5, 0], OUTPUT, "one head")
    arrow(ax, (7.8, 6.4), (9.3, 6.4))
    ax.text(
        9.5,
        6.4,
        "0.5·v₍ₜ₋₁₎ + 0.5·v₍ₜ₊₁₎: one blended vector,\nthe next layer must pull the two apart",
        fontsize=8.5,
        va="center",
        color=HIGHLIGHT,
    )
    row(3.6, [0, 1, 0, 0, 0], HEAD_COLORS[0], "head 0")
    row(2.4, [0, 0, 0, 1, 0], HEAD_COLORS[1], "head 1")
    arrow(ax, (7.8, 4.1), (9.3, 3.5))
    arrow(ax, (7.8, 2.9), (9.3, 3.3))
    ax.text(
        9.5,
        3.4,
        "concat: [ v₍ₜ₋₁₎ | v₍ₜ₊₁₎ ]\neach value keeps its own columns",
        fontsize=8.5,
        va="center",
        color=GOOD,
    )
    ax.text(
        0.1,
        0.9,
        "Same parameters (13,418) in both models: 2 heads of width 16 instead of 1 of width 32.",
        fontsize=8.5,
        color="#555",
    )
    ax2 = fig.add_subplot(grid[1])
    # test accuracy per seed, from the 🔬 cell "one head must average" (cell 34)
    one = [90.6, 100.0, 90.0, 90.9, 91.3]
    two = [100.0, 100.0, 99.6, 99.8, 99.9]
    for x, accs, color in [(0, one, OUTPUT), (1, two, GOOD)]:
        jitter = np.linspace(-0.12, 0.12, 5)
        ax2.plot(x + jitter, accs, "o", color=color, ms=7)
    ax2.set_xticks([0, 1], ["1 head", "2 heads"])
    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(85, 102)
    ax2.set_ylabel("test accuracy (%)")
    ax2.set_title("measured: 5 seeds each, 600 steps", fontsize=9.5)
    ax2.text(0.15, 95.5, "4 of 5 seeds\nstop near 90%", fontsize=8.5, color=OUTPUT)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, NB, "heads_average")


# --------------------------------------------------------------------- 12. split_heads
def _token_cells(names):
    return [[TOKEN_COLORS[n[0]] for n in r] for r in names]


def split_heads_layout():
    """(B, T, d) -> view -> (B, T, h, d_k) -> transpose -> (B, h, T, d_k), and the wrong view."""
    tokens = "abc"
    x = [[f"{t}{c}" for c in range(4)] for t in tokens]
    fig, ax = canvas(30, 14.5)
    text(
        ax,
        (15, 14.2),
        "split_heads with B = 1, T = 3 tokens (a, b, c), d = 4, h = 2, so d_k = 2",
        size=12,
        weight="bold",
    )
    # memory strip
    flat = [[v for r in x for v in r]]
    text(ax, (0.2, 12.6), "memory (never changes):", size=9, ha="left", color="#555")
    matrix(
        ax, (7.0, 12.1), 1, 12, values=flat, cell_colors=_token_cells(flat), fontsize=8
    )
    # stage 1
    y = 6.6
    matrix(
        ax,
        (1.0, y),
        3,
        4,
        values=x,
        cell_colors=_token_cells(x),
        shape="(B, T, d) = (1, 3, 4)",
    )
    ax.plot([3.0, 3.0], [y, y + 3], color="white", lw=4)
    text(ax, (2.0, y + 3.3), "head 0", size=8, color=HEAD_COLORS[0])
    text(ax, (4.0, y + 3.3), "head 1", size=8, color=HEAD_COLORS[1])
    text(ax, (3.0, y + 4.1), "W_q(x)", size=11, weight="bold")
    for i, t in enumerate(tokens):
        text(ax, (0.7, y + 2.5 - i), t, size=9, ha="right")
    arrow(ax, (5.3, y + 1.5), (7.5, y + 1.5), label="view(B, T, h, d_k)")
    text(ax, (6.4, y + 0.9), "no data moves", size=7.5, color="#555")
    # stage 2: each row cut into two pieces
    for i in range(len(tokens)):
        for j in range(2):
            piece = [x[i][2 * j : 2 * j + 2]]
            matrix(
                ax,
                (8.0 + j * 2.5, y + 2 - i),
                1,
                2,
                values=piece,
                cell_colors=_token_cells(piece),
            )
    text(ax, (9.0, y + 3.4), "head 0", size=8, color=HEAD_COLORS[0])
    text(ax, (11.5, y + 3.4), "head 1", size=8, color=HEAD_COLORS[1])
    text(
        ax,
        (10.25, y - 0.3),
        "(1, 3, 2, 2): (B, T, h, d_k)",
        size=8.5,
        color="#555",
        va="top",
    )
    arrow(ax, (13.2, y + 1.5), (15.6, y + 1.5), label="transpose(1, 2)")
    text(ax, (14.4, y + 0.9), "head before token", size=7.5, color="#555")
    # stage 3: two (T, d_k) matrices
    for j in range(2):
        block = [r[2 * j : 2 * j + 2] for r in x]
        matrix(
            ax,
            (16.2 + j * 3.3, y),
            3,
            2,
            values=block,
            cell_colors=_token_cells(block),
            label=f"Q[0, {j}]",
        )
    text(
        ax,
        (19.0, y - 0.3),
        "(1, 2, 3, 2): (B, h, T, d_k)",
        size=8.5,
        color="#555",
        va="top",
    )
    text(
        ax,
        (22.6, y + 1.5),
        "✓ head j is a (T, d_k) matrix:\nall 3 tokens, only its own\ncolumns. Attention runs\n"
        "on (B, h) as batch dims.",
        size=8.5,
        ha="left",
        color=GOOD,
    )
    # wrong
    y2 = 1.0
    text(
        ax,
        (0.2, y2 + 3.9),
        "✗ the trap: x.view(B, h, T, d_k) in one step. Same shape, wrong contents:",
        size=10,
        ha="left",
        color=HIGHLIGHT,
    )
    flat_names = flat[0]
    wrong = [
        [flat_names[0:2], flat_names[2:4], flat_names[4:6]],
        [flat_names[6:8], flat_names[8:10], flat_names[10:12]],
    ]
    for j in range(2):
        matrix(
            ax,
            (16.2 + j * 3.3, y2),
            3,
            2,
            values=wrong[j],
            cell_colors=_token_cells(wrong[j]),
            label=f'"head {j}"',
        )
    text(
        ax,
        (0.2, y2 + 2.0),
        'view only cuts the memory strip in order. Its "head 0" gets two rows\n'
        "of token a and one of b, and no row of c. Attention then compares\n"
        "pieces of tokens. No error is raised; only a value check finds it.",
        size=9,
        ha="left",
    )
    save(fig, NB, "split_heads_layout")


def merge_heads():
    """After attention: transpose back, then reshape. Reshape first, and the tokens mix."""
    tokens = "abc"
    heads = [[[f"{t}{2 * j + c}" for c in range(2)] for t in tokens] for j in range(2)]
    fig, ax = canvas(28, 9.6)
    text(
        ax,
        (14, 9.3),
        "Merging the heads: undo split_heads in the reverse order",
        size=12,
        weight="bold",
    )
    y = 3.4
    for j in range(2):
        matrix(
            ax,
            (0.6 + j * 2.8, y),
            3,
            2,
            values=heads[j],
            cell_colors=_token_cells(heads[j]),
            label=f"head {j}",
        )
    text(ax, (3.0, y - 0.3), "(B, h, T, d_k)", size=8.5, color="#555", va="top")
    # correct path
    arrow(ax, (6.3, y + 2.4), (9.6, y + 4.2), color=GOOD)
    text(
        ax,
        (7.2, y + 4.3),
        "transpose(1, 2),\nthen reshape(B, T, d)",
        size=8.5,
        color=GOOD,
    )
    good = [[f"{t}{c}" for c in range(4)] for t in tokens]
    matrix(
        ax,
        (10.0, y + 2.4),
        3,
        4,
        values=good,
        cell_colors=_token_cells(good),
        fontsize=8,
    )
    text(
        ax,
        (14.5, y + 3.9),
        "✓ each row is one token again:\n[a0 a1 | a2 a3] = head 0 next to head 1",
        size=8.5,
        ha="left",
        color=GOOD,
    )
    # wrong path
    arrow(ax, (6.3, y + 0.6), (9.6, y - 1.2), color=HIGHLIGHT)
    text(
        ax, (7.0, y - 1.4), "reshape(B, T, d)\nstraight away", size=8.5, color=HIGHLIGHT
    )
    flat = [v for j in range(2) for r in heads[j] for v in r]
    bad = [flat[0:4], flat[4:8], flat[8:12]]
    matrix(
        ax, (10.0, y - 2.6), 3, 4, values=bad, cell_colors=_token_cells(bad), fontsize=8
    )
    text(
        ax,
        (14.5, y - 1.1),
        "✗ row 0 = [a0 a1 b0 b1]: half of token a, half of token b.\n"
        "The shape is right, so W_o runs; the check against\nnn.MultiheadAttention fails.",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    save(fig, NB, "merge_heads")


# --------------------------------------------------------------------- 13. MHA flow
def mha_flow():
    """The forward pass of MultiHeadAttention with the shape after each step."""
    fig, ax = canvas(30, 9.2)
    text(
        ax,
        (15, 8.9),
        "Multi-head attention: project once, split, attend for all heads in one call, merge",
        size=11.5,
        weight="bold",
    )
    box(ax, (0.3, 3.4), 2.4, 1.4, "x", size=11, weight="bold")
    text(ax, (1.5, 3.0), "(B, T, d)", size=8, color="#555")
    names = [("W_q", QUERY, "Q"), ("W_k", KEY, "K"), ("W_v", VALUE, "V")]
    for i, (w, color, role) in enumerate(names):
        y = 6.3 - i * 2.2
        arrow(ax, (2.7, 4.1), (4.0, y + 0.5))
        box(ax, (4.0, y), 2.2, 1.0, w, color=color, text_color="white", edge=color)
        arrow(ax, (6.2, y + 0.5), (7.6, y + 0.5))
        text(ax, (6.9, y + 0.95), "(B,T,d)", size=7, color="#555")
        box(ax, (7.6, y), 3.4, 1.0, "split_heads", size=9)
        arrow(ax, (11.0, y + 0.5), (12.4, y + 0.5))
        text(
            ax,
            (13.9, y + 0.5),
            f"{role}: (B, h, T, d_k)",
            size=8.5,
            ha="center",
            color=color,
        )
        arrow(ax, (15.4, y + 0.5), (16.6, 4.1))
    box(ax, (16.6, 3.1), 4.0, 2.0, "attention\n(one call)", color="#E8E0F0", size=10)
    text(ax, (18.6, 2.65), "weights (B, h, T, T)", size=8, color=OUTPUT)
    arrow(ax, (20.6, 4.1), (21.6, 4.1))
    box(ax, (21.6, 3.4), 2.9, 1.4, "transpose\n+ reshape", size=8.5)
    text(ax, (23.05, 3.0), "(B,h,T,d_k) → (B,T,d)", size=7.5, color="#555")
    arrow(ax, (24.5, 4.1), (25.4, 4.1))
    box(ax, (25.4, 3.4), 1.8, 1.4, "W_o", color=WEIGHT, text_color="white", edge=WEIGHT)
    arrow(ax, (27.2, 4.1), (28.3, 4.1))
    text(ax, (29.0, 4.1), "out\n(B, T, d)", size=8.5)
    text(
        ax,
        (15, 0.6),
        "Head j is columns j·d_k … (j+1)·d_k − 1 of each projection, so one d → d layer "
        "makes all heads at once.",
        size=9,
        color="#555",
    )
    save(fig, NB, "mha_flow")


# --------------------------------------------------------------------- 14. residual stream
def residual_stream():
    """Three positions, each with its own stream; sublayers read a normalized copy and add an edit."""
    fig, ax = canvas(30, 11.5)
    text(
        ax,
        (15, 11.2),
        "The residual stream: one vector per position runs straight through; sublayers add edits",
        size=11.5,
        weight="bold",
    )
    ys = [7.8, 5.6, 3.4]
    labels = ["position t−1", "position t", "position t+1"]
    for y, name in zip(ys, labels):
        ax.annotate(
            "",
            xy=(28.5, y),
            xytext=(3.2, y),
            arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=2.4),
        )
        text(ax, (0.2, y), name, size=9, ha="left")
        text(ax, (29.3, y), "x⁽¹⁾", size=10)
    text(
        ax,
        (3.3, 2.6),
        "x⁽⁰⁾ = embedding + PE (one vector per position)",
        size=8.5,
        ha="left",
        color="#555",
    )
    # attention box spans all positions
    box(ax, (7.0, 8.9), 6.0, 1.3, "LN₁ → multi-head attention", color="#E8E0F0", size=9)
    for y in ys:
        ax.plot(5.5, y, "o", color=TEXT, ms=4)
        arrow(ax, (5.5, y), (7.6, 8.9), color="#8A7FB8", width=0.9)
        ax.plot(14.5, y, "o", color="white", mec=TEXT, ms=14)
        text(ax, (14.5, y), "+", size=12)
        arrow(ax, (12.6, 8.9), (14.4, y + 0.25), color=OUTPUT, width=1.1)
    text(
        ax,
        (10.0, 10.55),
        "reads every position: the only place where positions exchange information",
        size=8.5,
        color=OUTPUT,
    )
    # FFN per position
    for y in ys:
        box(ax, (17.5, y - 1.05), 5.6, 0.8, "LN₂ → FFN (this position only)", size=8)
        arrow(ax, (16.3, y), (17.5, y - 0.65), color="#888", width=0.9)
        ax.plot(16.3, y, "o", color=TEXT, ms=4)
        ax.plot(24.5, y, "o", color="white", mec=TEXT, ms=14)
        text(ax, (24.5, y), "+", size=12)
        arrow(ax, (23.1, y - 0.65), (24.4, y - 0.2), color=VALUE, width=1.1)
    text(
        ax,
        (15, 1.3),
        "After L blocks:   x⁽ᴸ⁾ = x⁽⁰⁾ + Σ (attention edit + FFN edit).   "
        "The embedding is still a term of the sum;",
        size=9.5,
    )
    text(
        ax,
        (15, 0.55),
        "if every sublayer outputs 0, a block returns its input unchanged "
        "(the check of Exercise 4 tests this).",
        size=9.5,
    )
    save(fig, NB, "residual_stream")


# --------------------------------------------------------------------- 15. pre vs post norm
def pre_post_norm():
    """Where the LayerNorm sits, and whether the straight path is a clean identity."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=150)
    for ax in axes:
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 7)
        ax.set_aspect("equal")
        ax.axis("off")
    # post-norm
    ax = axes[0]
    ax.text(
        7,
        6.7,
        "post-norm (§3.1):  x ← LN(x + sublayer(x))",
        ha="center",
        fontsize=10.5,
        weight="bold",
    )
    ax.annotate(
        "",
        xy=(8.0, 4.0),
        xytext=(0.5, 4.0),
        arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT, lw=2.5),
    )
    ax.plot(8.4, 4.0, "o", color="white", mec=TEXT, ms=16)
    ax.text(8.4, 4.0, "+", ha="center", va="center", fontsize=12)
    box(ax, (9.6, 3.5), 1.8, 1.0, "LN", color="#FBE5D6", edge=HIGHLIGHT, weight="bold")
    arrow(ax, (8.8, 4.0), (9.6, 4.0), color=HIGHLIGHT, width=2.5)
    arrow(ax, (11.4, 4.0), (13.4, 4.0), color=HIGHLIGHT, width=2.5)
    ax.plot([2.0, 2.0], [4.0, 2.2], color=TEXT, lw=1.3)
    box(ax, (3.4, 1.7), 3.2, 1.0, "sublayer", color="#E8E0F0")
    arrow(ax, (2.0, 2.2), (3.4, 2.2))
    ax.plot([6.6, 8.4], [2.2, 2.2], color=TEXT, lw=1.3)
    arrow(ax, (8.4, 2.2), (8.4, 3.65))
    ax.text(
        7,
        0.6,
        "the straight path (red) goes THROUGH a LayerNorm in every\n"
        "sublayer: 2L of them between the loss and the first block",
        ha="center",
        fontsize=8.8,
        color=HIGHLIGHT,
    )
    # pre-norm
    ax = axes[1]
    ax.text(
        7,
        6.7,
        "pre-norm (GPT-2, here):  x ← x + sublayer(LN(x))",
        ha="center",
        fontsize=10.5,
        weight="bold",
    )
    ax.annotate(
        "",
        xy=(13.4, 4.0),
        xytext=(0.5, 4.0),
        arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=2.5),
    )
    ax.plot(10.4, 4.0, "o", color="white", mec=TEXT, ms=16)
    ax.text(10.4, 4.0, "+", ha="center", va="center", fontsize=12)
    ax.plot([2.0, 2.0], [4.0, 2.2], color=TEXT, lw=1.3)
    box(ax, (2.8, 1.7), 1.6, 1.0, "LN", color="#FBE5D6", weight="bold")
    arrow(ax, (2.0, 2.2), (2.8, 2.2))
    arrow(ax, (4.4, 2.2), (5.4, 2.2))
    box(ax, (5.4, 1.7), 3.2, 1.0, "sublayer", color="#E8E0F0")
    ax.plot([8.6, 10.4], [2.2, 2.2], color=TEXT, lw=1.3)
    arrow(ax, (10.4, 2.2), (10.4, 3.65))
    ax.text(
        7,
        0.6,
        "the straight path (green) is a pure identity up to the final LN_f:\n"
        "the gradient reaches every block unchanged",
        ha="center",
        fontsize=8.8,
        color=GOOD,
    )
    fig.tight_layout()
    save(fig, NB, "pre_post_norm")


# --------------------------------------------------------------------- 16. gradient measurements
def gradient_measurements():
    """Three measurements of Section 5 (cells 42, 44, 46 of the solution)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), dpi=150)
    # cell 42: gradient norm of the first and last block, L = 32
    ax = axes[0]
    names = ["first block", "last block", "embedding"]
    with_res = [2.88e-1, 1.88e-1, 2.41e-2]
    no_res = [2.00e-1, 1.30e0, 3.35e-3]
    x = np.arange(3)
    ax.bar(x - 0.2, with_res, 0.38, color=GOOD, label="with residuals")
    ax.bar(x + 0.2, no_res, 0.38, color=HIGHLIGHT, label="no residuals")
    for i in range(3):
        ax.text(
            i - 0.2, with_res[i] * 1.25, f"{with_res[i]:.2g}", ha="center", fontsize=7.5
        )
        ax.text(
            i + 0.2, no_res[i] * 1.25, f"{no_res[i]:.2g}", ha="center", fontsize=7.5
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 8)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel("gradient norm at init")
    ax.set_title(
        "L = 32 blocks: without residuals the\nfirst block gets 6.5× less than the last",
        fontsize=9,
    )
    ax.legend(fontsize=7.5, loc="upper left")
    # cell 44: mean over 5 seeds, 24 blocks
    ax = axes[1]
    blocks = [0, 12, 23]
    pre = [0.205, 0.180, 0.154]
    post = [0.265, 0.327, 0.326]
    ax.plot(blocks, pre, "o-", color=GOOD, label="pre-norm")
    ax.plot(blocks, post, "s-", color=HIGHLIGHT, label="post-norm")
    for b, p, q in zip(blocks, pre, post):
        ax.text(b, p - 0.017, f"{p:.3f}", ha="center", fontsize=7.5, color=GOOD)
        ax.text(b, q + 0.008, f"{q:.3f}", ha="center", fontsize=7.5, color=HIGHLIGHT)
    ax.set_xticks(blocks)
    ax.set_xlabel("block index ℓ (24 blocks)")
    ax.set_ylim(0.12, 0.37)
    ax.set_title(
        "post-norm: larger gradients toward\nthe output, as Xiong et al. predict",
        fontsize=9,
    )
    ax.legend(fontsize=7.5, loc="center right")
    # cell 46: mean loss of the last 20 steps, lr = 1e-2
    ax = axes[2]
    runs = ["pre-norm\nno warmup", "post-norm\nno warmup", "post-norm\n100-step warmup"]
    loss = [2.238, 3.314, 2.179]
    bars = ax.bar(range(3), loss, color=[GOOD, HIGHLIGHT, OUTPUT], alpha=0.85)
    for bar, v in zip(bars, loss):
        ax.text(
            bar.get_x() + 0.4,
            v - 0.25,
            f"{v:.3f}",
            ha="center",
            fontsize=8,
            color="white",
        )
    ax.axhline(3.309, color="#666", ls="--", lw=1)
    ax.text(
        -0.4,
        3.42,
        "char-frequency entropy 3.309",
        fontsize=7.5,
        ha="left",
        color="#444",
    )
    ax.set_xticks(range(3), runs, fontsize=8)
    ax.set_ylim(0, 4.1)
    ax.set_ylabel("loss, last 20 steps (nats)")
    ax.set_title(
        "lr = 1e-2, 200 steps: post-norm without\nwarmup never gets past the frequencies",
        fontsize=9,
    )
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "gradient_measurements")


# --------------------------------------------------------------------- 17. FFN as memory
def ffn_memory():
    """FFN(x) = f(x W1) W2: columns of W1 are keys, rows of W2 are values."""
    fig, ax = canvas(28, 9.4)
    text(
        ax,
        (14, 9.1),
        "The FFN as a key-value memory: match x against d_ff fixed keys, add up their values",
        size=11.5,
        weight="bold",
    )
    y = 2.4
    matrix(ax, (0.5, y + 2), 1, 3, color=QUERY, label="x", shape="(1, d)")
    symbol(ax, (4.3, y + 2.5), "@")
    cols = [[KEY if c != 2 else HIGHLIGHT for c in range(5)] for _ in range(3)]
    matrix(
        ax,
        (5.0, y + 1),
        3,
        5,
        values=[[f"k{c}" if r == 1 else "" for c in range(5)] for r in range(3)],
        cell_colors=cols,
        label="W₁: column j = key k_j",
        shape="(d, d_ff)",
    )
    arrow(ax, (10.4, y + 2.5), (12.4, y + 2.5), label="f = GELU")
    acts = [["0", "0.1", "2.3", "0", "0.4"]]
    matrix(
        ax,
        (12.6, y + 2),
        1,
        5,
        values=acts,
        cell_colors=[[OUTPUT if c != 2 else HIGHLIGHT for c in range(5)]],
        label="f(x · k_j): how well x matches",
        shape="(1, d_ff)",
    )
    symbol(ax, (18.3, y + 2.5), "@")
    rows = [[VALUE if r != 2 else HIGHLIGHT for _ in range(3)] for r in range(5)]
    matrix(
        ax,
        (19.0, y),
        5,
        3,
        values=[[f"v{r}" if c == 1 else "" for c in range(3)] for r in range(5)],
        cell_colors=rows,
        label="W₂: row j = value v_j",
        shape="(d_ff, d)",
    )
    text(
        ax,
        (22.6, y + 2.5),
        "= Σⱼ f(x·k_j) v_j",
        size=10,
        ha="left",
    )
    text(
        ax,
        (22.6, y + 1.6),
        "key 2 matches best,\nso v2 dominates",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (14, 0.9),
        "Like attention, but the keys and values are learned weights, the same for every "
        "sequence; f is a GELU, not a softmax,",
        size=8.8,
        color="#555",
    )
    text(
        ax,
        (14, 0.3),
        "so the match weights need not sum to 1; and the FFN never looks at other positions. "
        "(The activations are made up.)",
        size=8.8,
        color="#555",
    )
    save(fig, NB, "ffn_memory")


def ffn_hit_rate():
    """Measured hit rate of the key-value test, per layer (cell 78 of the solution)."""
    layers = ["layer 0", "layer 1", "layer 2"]
    own = [31.1, 37.1, 34.8]
    rand = [15.0, 15.2, 14.3]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7, 2.9), dpi=150)
    b1 = ax.bar(x - 0.2, own, 0.38, color=VALUE, label="the unit's own value")
    b2 = ax.bar(x + 0.2, rand, 0.38, color=MASKED, label="the value of a random unit")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{bar.get_height():.1f}%",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(x, layers)
    ax.set_ylim(0, 48)
    ax.set_ylabel("next char in top 5 (%)")
    ax.set_title(
        "A key's best 50 contexts: is the next character among its value's top 5?",
        fontsize=9.5,
    )
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "ffn_hit_rate")


# --------------------------------------------------------------------- 18. teacher forcing
def teacher_forcing():
    """'hello': T = 4 training examples in one causal pass, and what the cheating model sees."""
    text_in = "hell"
    target = "ello"
    fig, ax = canvas(28, 9.0)
    text(
        ax,
        (14, 8.7),
        'Teacher forcing: one pass over "hell" is 4 training examples, one per row',
        size=11.5,
        weight="bold",
    )

    def grid(x0, causal):
        cells, vals = [], []
        for t in range(4):
            row_c, row_v = [], []
            for s in range(4):
                visible = s <= t or not causal
                cheat = (not causal) and s == t + 1
                row_v.append(text_in[s] if visible else "·")
                row_c.append(HIGHLIGHT if cheat else (QUERY if visible else MASKED))
            cells.append(row_c)
            vals.append(row_v)
        matrix(ax, (x0, 2.0), 4, 4, values=vals, cell_colors=cells, fontsize=10)
        for s in range(4):
            text(ax, (x0 + 0.5 + s, 6.35), f"s={s}", size=7.5, color="#555")
        for t in range(4):
            matrix(
                ax,
                (x0 + 5.0, 5.0 - t),
                1,
                1,
                values=[[target[t]]],
                color=VALUE,
                fontsize=10,
            )
            arrow(ax, (x0 + 4.1, 5.5 - t), (x0 + 4.9, 5.5 - t), width=0.9)
        text(ax, (x0 + 5.5, 6.35), "target", size=8, color=VALUE)

    for t in range(4):
        text(ax, (0.9, 5.5 - t), f"t = {t}", size=8.5, ha="right")
    grid(1.2, causal=True)
    text(
        ax,
        (4.3, 7.3),
        "causal mask (what training uses)",
        size=10,
        color=GOOD,
        weight="bold",
    )
    text(
        ax,
        (4.3, 1.2),
        "row t sees x₀ … xₜ and predicts x₍ₜ₊₁₎:\nexactly what generation will ask",
        size=8.5,
        color=GOOD,
    )
    grid(15.6, causal=False)
    text(
        ax,
        (18.7, 7.3),
        "no mask (the cheating model)",
        size=10,
        color=HIGHLIGHT,
        weight="bold",
    )
    text(
        ax,
        (18.7, 1.2),
        "red: the answer is in the input. The loss falls to\n0.074 nats by copying, and "
        "generation fails",
        size=8.5,
        color=HIGHLIGHT,
    )
    save(fig, NB, "teacher_forcing")


# --------------------------------------------------------------------- 19. reverse task
def reverse_attention():
    """The ideal anti-diagonal for T = 8, and the measured anti-diagonal weight (cell 62)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.9), dpi=150, gridspec_kw={"width_ratios": [1, 1.3]}
    )
    ideal = np.fliplr(np.eye(8))
    ax = axes[0]
    ax.imshow(ideal, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xlabel("input position (key)")
    ax.set_ylabel("output position (query)")
    ax.set_title(
        "the pattern that solves reversal:\nquery t takes key 7 − t", fontsize=9.5
    )
    ax = axes[1]
    # mean weight on the anti-diagonal, per layer and head, from cell 62 of the solution
    measured = [[0.18, 0.18, 0.19, 0.15], [0.94, 0.97, 0.97, 0.93]]
    x = np.arange(4)
    ax.bar(x - 0.2, measured[0], 0.38, color=MASKED, label="layer 0")
    ax.bar(x + 0.2, measured[1], 0.38, color=OUTPUT, label="layer 1 (last)")
    for i in range(4):
        ax.text(
            i - 0.2,
            measured[0][i] + 0.02,
            f"{measured[0][i]:.2f}",
            ha="center",
            fontsize=7.5,
        )
        ax.text(
            i + 0.2,
            measured[1][i] + 0.02,
            f"{measured[1][i]:.2f}",
            ha="center",
            fontsize=7.5,
        )
    ax.axhline(1 / 8, color="#888", ls=":", lw=1)
    ax.text(
        -0.6, 0.135, "uniform: 1/8", fontsize=7.5, ha="left", color="#555", va="bottom"
    )
    ax.set_xticks(x, [f"head {i}" for i in range(4)])
    ax.set_xlim(-0.65, 3.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("mean weight on the anti-diagonal")
    ax.set_title("measured in the trained model: layer 1 does the fetch", fontsize=9.5)
    ax.legend(fontsize=8, loc="center left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "reverse_attention")


# --------------------------------------------------------------------- 20. temperature
def temperature():
    """softmax(z / tau) for z = (2, 1, 0) and three temperatures."""
    z = np.array([2.0, 1.0, 0.0])
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), dpi=150, sharey=True)
    for ax, tau, note in zip(
        axes, [0.5, 1.0, 2.0], ["sharper", "the model's own distribution", "flatter"]
    ):
        p = softmax(z / tau)
        bars = ax.bar(["char 0", "char 1", "char 2"], p, color=OUTPUT, alpha=0.85)
        for bar, v in zip(bars, p):
            ax.text(bar.get_x() + 0.4, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_title(f"τ = {tau:g}: {note}", fontsize=9.5)
        ax.set_ylim(0, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "softmax(z / τ) for the logits z = (2, 1, 0): the order never changes, only the gaps",
        fontsize=10,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "temperature")


if __name__ == "__main__":
    model_overview()
    pe_table_d4()
    pe_rotation()
    pe_similarity()
    probe_accuracy()
    qk_scores()
    causal_mask()
    weights_at_v()
    scale_saturation()
    additive_cost()
    heads_average()
    split_heads_layout()
    merge_heads()
    mha_flow()
    residual_stream()
    pre_post_norm()
    gradient_measurements()
    ffn_memory()
    ffn_hit_rate()
    teacher_forcing()
    reverse_attention()
    temperature()
    print("done")
