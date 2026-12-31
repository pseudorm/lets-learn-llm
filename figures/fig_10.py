"""Figures of notebook 10 (beyond next-token prediction). Run: .venv/bin/python figures/fig_10.py

The numbers of the measured plots come from the outputs of solutions/10_beyond_ntp.ipynb.
The paper numbers come from the tables that the notebook cites. The masks are computed
here with the same code as the notebook (llmlab.objectives).
"""

from __future__ import annotations

import math
import sys
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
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
    brace,
    canvas,
    save,
    text,
)
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llmlab import objectives  # noqa: E402

NB = "10"
GRAY = "#555555"
GOOD = "#2E7D32"
EMB = "#2A9D8F"  # teal: token embeddings and JEPA embeddings
NOISY = "#E9C46A"  # yellow: the noisy copy x_t


def cell(ax, x, y, color, label="", *, w=1.0, h=1.0, size=8, alpha=0.85, tc="white"):
    """One cell of a strip, with an optional label."""
    ax.add_patch(
        Rectangle(
            (x, y), w, h, facecolor=color, edgecolor="white", linewidth=1, alpha=alpha
        )
    )
    if label:
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=size,
            color=tc,
        )


def show(c):
    """A character as it is drawn in a cell."""
    return {" ": "␣", "\n": "⏎"}.get(c, c)


def strip(ax, x, y, chars, colors, *, size=9, tc=None, w=1.0):
    for i, (c, color) in enumerate(zip(chars, colors)):
        dark = color not in (MASKED, "white", NOISY)
        cell(
            ax,
            x + i * w,
            y,
            color,
            c,
            w=w,
            size=size,
            tc=(tc or ("white" if dark else TEXT)),
        )


# ============================================================ 1. the five objectives
def objectives_overview():
    """The same 6 characters, and what each objective sees and predicts."""
    s = list("speak.")
    fig, ax = canvas(40, 25)
    text(
        ax,
        (20, 24.6),
        "Same text, five objectives: what the model sees (left) and what it must predict (right)",
        size=12,
        weight="bold",
    )
    text(ax, (11.5, 23.2), "the input", size=9.5, color=GRAY)
    text(ax, (21.5, 23.2), "the targets", size=9.5, color=GRAY)
    text(ax, (28.2, 23.2), "attention and loss", size=9.5, color=GRAY, ha="left")
    rows_y = [20.5, 16.5, 12.5, 8.5, 4.0]

    def row_title(y, name, sub):
        text(ax, (0.2, y + 0.75), name, size=10.5, ha="left", weight="bold")
        text(ax, (0.2, y - 0.1), sub, size=7.5, ha="left", color=GRAY)

    # AR
    y = rows_y[0]
    row_title(y, "next-token (AR)", "notebooks 01-09")
    strip(ax, 8.5, y, s[:5], [QUERY] * 5)
    strip(ax, 18.5, y, ["", *s[1:]], ["white", *[VALUE] * 5])
    text(
        ax,
        (28.2, y + 0.5),
        "causal · cross-entropy at every position",
        size=8.5,
        ha="left",
    )
    # MTP
    y = rows_y[1]
    row_title(y, "MTP (DeepSeek-V3)", "plus a depth-1 module")
    strip(ax, 8.5, y, s[:5], [QUERY] * 5)
    strip(ax, 18.5, y + 0.6, ["", *s[1:]], ["white", *[VALUE] * 5], size=8)
    strip(ax, 18.5, y - 0.6, ["", "", *s[2:]], ["white", "white", *[KEY] * 4], size=8)
    text(ax, (18.3, y + 1.1), "main", size=7, ha="right", color=VALUE)
    text(ax, (18.3, y - 0.1), "depth 1", size=7, ha="right", color=KEY)
    text(
        ax,
        (28.2, y + 0.5),
        "causal · main loss + λ × (loss one token further)",
        size=8.5,
        ha="left",
    )
    # MDLM
    y = rows_y[2]
    row_title(y, "masked diffusion", "MDLM, LLaDA")
    xt = ["s", "_", "e", "_", "_", "."]
    strip(ax, 8.5, y, xt, [QUERY if c != "_" else MASKED for c in xt])
    tg = ["", "p", "", "a", "k", ""]
    strip(ax, 18.5, y, tg, ["white" if c == "" else VALUE for c in tg])
    text(
        ax,
        (28.2, y + 0.5),
        "full (both directions) · CE on masked cells, × 1/t",
        size=8.5,
        ha="left",
    )
    # BD3
    y = rows_y[3]
    row_title(y, "block diffusion", "BD3-LM, L' = 2")
    strip(ax, 8.5, y, ["s", "p", "e", "_"], [QUERY, QUERY, QUERY, MASKED])
    cell(ax, 12.5, y, "white", "", w=2)
    text(ax, (13.5, y + 0.5), "later", size=7.5, color=GRAY)
    for bx in (10.5, 12.5):
        ax.plot([bx, bx], [y - 0.2, y + 1.2], color=TEXT, lw=1.2)
    tg = ["", "", "", "a", "", ""]
    strip(ax, 18.5, y, tg, ["white" if c == "" else VALUE for c in tg])
    text(
        ax,
        (28.2, y + 0.5),
        "causal over blocks, full inside a block",
        size=8.5,
        ha="left",
    )
    text(ax, (28.2, y - 0.2), "· the diffusion loss of each block", size=8.5, ha="left")
    # JEPA
    y = rows_y[4]
    row_title(y, "LLM-JEPA", "plus a second, packed pass")
    strip(ax, 8.5, y + 0.7, s[:5], [QUERY] * 5, size=8)
    strip(ax, 18.5, y + 0.7, ["", *s[1:]], ["white", *[VALUE] * 5], size=8)
    strip(
        ax,
        8.5,
        y - 0.7,
        ["s", "p", "e", "^", "a", "k", "."],
        [QUERY] * 3 + [OUTPUT] + [KEY] * 3,
        size=8,
    )
    ax.plot([12.5, 12.5], [y - 0.9, y + 0.5], color=TEXT, lw=1.2)
    text(ax, (10.0, y - 1.25), "Text + [PRED]", size=7, color=GRAY)
    text(ax, (14.0, y - 1.25), "Code", size=7, color=GRAY)
    cell(ax, 18.5, y - 0.7, EMB, "Pred(Enc(Text)) ≈ Enc(Code)", w=8.5, size=7.5)
    text(ax, (28.2, y + 1.2), "causal · cross-entropy", size=8.5, ha="left")
    text(
        ax,
        (28.2, y - 0.2),
        "+ λ (1 − cos) between two embeddings",
        size=8.5,
        ha="left",
    )
    # legend
    for i, (color, label) in enumerate(
        [
            (QUERY, "visible token"),
            (MASKED, "MASK"),
            (VALUE, "next-token / masked target"),
            (KEY, "target two ahead"),
            (OUTPUT, "[PRED]"),
            (EMB, "an embedding"),
        ]
    ):
        x = 1 + i * 6.5
        cell(ax, x, 0.3, color, w=0.8, h=0.6)
        text(ax, (x + 1.1, 0.6), label, size=8, ha="left")
    save(fig, NB, "objectives_overview")


# ============================================================ 2. MTP index alignment
def mtp_alignment():
    """T = 6, D = 2: which state, which embedding, and which target each row of each depth uses."""
    T = 6
    fig, ax = canvas(36, 22)
    text(
        ax,
        (18, 21.6),
        "MTP with T = 6 and D = 2: row i of depth k joins h^(k-1)_i with Emb(t_(i+k)) "
        "and predicts t_(i+k+1)",
        size=11.5,
        weight="bold",
    )
    x0, step = 7.0, 4.0
    # the window
    text(ax, (0.2, 19.0), "window  tokens", size=9, ha="left", weight="bold")
    text(ax, (0.2, 18.4), "(B, T+1) = (B, 7)", size=7.5, ha="left", color=GRAY)
    for j in range(T + 1):
        cell(ax, x0 + j * step - 0.1, 18.4, QUERY, f"t{j}", w=1.4, h=0.9, size=9)
    # columns i
    for i in range(T):
        text(ax, (x0 + i * step + 0.6, 17.4), f"row i = {i}", size=8, color=GRAY)

    def band(y, k, n_rows, name, shape):
        text(ax, (0.2, y + 1.6), name, size=9.5, ha="left", weight="bold")
        text(ax, (0.2, y + 1.0), shape, size=7.5, ha="left", color=GRAY)
        for i in range(T):
            x = x0 + i * step
            live = i < n_rows
            if k == 0:
                cell(ax, x, y + 1.2, QUERY if live else MASKED, f"t{i}", w=1.2, h=0.8)
                cell(ax, x, y + 0.2, OUTPUT, f"h⁰_{i}", w=1.2, h=0.8)
                cell(ax, x, y - 0.8, VALUE, f"→ t{i + 1}", w=1.2, h=0.8, size=8)
                continue
            if live:
                cell(
                    ax,
                    x - 0.7,
                    y + 1.2,
                    OUTPUT,
                    f"h{'⁰¹'[k - 1]}_{i}",
                    w=1.2,
                    h=0.8,
                    size=8,
                )
                cell(ax, x + 0.6, y + 1.2, EMB, f"E(t{i + k})", w=1.4, h=0.8, size=7.5)
                cell(ax, x - 0.1, y + 0.2, OUTPUT, f"h{'¹²'[k - 1]}_{i}", w=1.2, h=0.8)
                cell(ax, x - 0.1, y - 0.8, KEY, f"→ t{i + k + 1}", w=1.2, h=0.8, size=8)
            else:
                cell(ax, x - 0.7, y + 1.2, MASKED, "", w=2.7, h=0.8, alpha=0.5)
                text(
                    ax, (x + 0.65, y + 1.6), f"target t{i + k + 1}", size=7, color=GRAY
                )
                text(ax, (x + 0.65, y + 0.9), "is outside", size=7, color=GRAY)
                text(ax, (x + 0.65, y + 0.45), "the window", size=7, color=GRAY)

    band(13.6, 0, T, "main model", "(B, T, d) = 6 rows")
    band(8.4, 1, T - 1, "depth 1", "(B, T-1, d) = 5 rows")
    band(3.2, 2, T - 2, "depth 2", "(B, T-2, d) = 4 rows")
    # one worked column, highlighted
    ax.add_patch(
        Rectangle(
            (x0 + step - 1.0, 2.1), 3.3, 9.9, fill=False, ec=HIGHLIGHT, lw=1.6, ls="--"
        )
    )
    text(
        ax,
        (x0 + step + 0.65, 1.5),
        "row 1: h⁰_1 sees t0, t1; depth 1 adds the TRUE t2\nand predicts t3; depth 2 adds t3 and predicts t4",
        size=8,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (x0 + 4.5 * step, 1.3),
        "E(t_(i+k)) = embed(tokens[:, k:T]);   h^(k-1) loses its last row: h[:, :T-k]",
        size=8.5,
        color=TEXT,
    )
    for i in range(T - 1):
        arrow(
            ax,
            (x0 + i * step + 0.6, 12.8),
            (x0 + i * step - 0.1, 10.4),
            color=OUTPUT,
            width=0.8,
        )
    for i in range(T - 2):
        arrow(
            ax,
            (x0 + i * step + 0.5, 7.6),
            (x0 + i * step - 0.1, 5.2),
            color=OUTPUT,
            width=0.8,
        )
    save(fig, NB, "mtp_alignment")


# ============================================================ 3. parallel heads vs sequential modules
def mtp_vs_parallel():
    fig, ax = canvas(36, 15)
    text(
        ax,
        (18, 14.6),
        "Gloeckle et al.: independent heads guess blindly;  DeepSeek-V3: each depth is told the true token",
        size=11.5,
        weight="bold",
    )
    # left: parallel
    text(
        ax, (8, 13.2), "parallel heads (Gloeckle et al., 2024)", size=10, weight="bold"
    )
    box(ax, (0.5, 5.5), 4.0, 1.6, "trunk → h_i", color="#E3E9F4", size=9.5)
    for n, y in enumerate([10.0, 6.5, 3.0], start=1):
        box(ax, (7.5, y - 0.6), 3.4, 1.4, f"head {n}", color="#EFE6DC", size=9)
        cell(
            ax,
            12.0,
            y - 0.5,
            VALUE if n == 1 else KEY,
            f"t_(i+{n})",
            w=2.4,
            h=1.2,
            size=9,
        )
        arrow(ax, (4.5, 6.3), (7.5, y + 0.1))
        arrow(ax, (10.9, y + 0.1), (12.0, y + 0.1))
    text(
        ax,
        (8, 1.2),
        "head 3 must guess t_(i+3) without knowing\nwhich t_(i+1), t_(i+2) come before it",
        size=8.5,
        color=HIGHLIGHT,
    )
    ax.plot([16.8, 16.8], [0.5, 13.5], color="#BBBBBB", lw=1)
    # right: sequential
    text(
        ax, (27, 13.2), "sequential modules (DeepSeek-V3 §2.2)", size=10, weight="bold"
    )
    box(ax, (17.8, 9.4), 3.6, 1.4, "trunk → h⁰_i", color="#E3E9F4", size=9)
    box(ax, (23.0, 9.4), 3.4, 1.4, "OutHead", color="#EFE6DC", size=9)
    cell(ax, 28.0, 9.5, VALUE, "t_(i+1)", w=2.4, h=1.2, size=9)
    arrow(ax, (21.4, 10.1), (23.0, 10.1))
    arrow(ax, (26.4, 10.1), (28.0, 10.1))
    for k, y in [(1, 6.0), (2, 2.6)]:
        cell(ax, 17.8, y + 0.2, EMB, f"Emb(true t_(i+{k}))", w=4.2, h=1.0, size=8)
        box(
            ax,
            (23.0, y - 0.1),
            3.4,
            1.6,
            f"M_{k}, TRM_{k}\n→ h^{k}_i",
            color="#ECE6F4",
            size=8.5,
        )
        box(ax, (27.2, y + 0.05), 1.9, 1.3, "Out", color="#EFE6DC", size=8)
        cell(ax, 29.6, y + 0.1, KEY, f"t_(i+{k + 1})", w=2.4, h=1.2, size=9)
        arrow(ax, (22.0, y + 0.7), (23.0, y + 0.7))
        arrow(ax, (26.4, y + 0.7), (27.2, y + 0.7))
        arrow(ax, (29.1, y + 0.7), (29.6, y + 0.7))
    arrow(
        ax,
        (20.0, 9.4),
        (24.0, 7.5),
        color=OUTPUT,
        label="h⁰_i",
        label_offset=(-0.9, -0.3),
    )
    arrow(
        ax,
        (24.7, 5.9),
        (24.7, 4.2),
        color=OUTPUT,
        label="h¹_i",
        label_offset=(0.8, -0.3),
    )
    text(
        ax,
        (27, 1.2),
        "Emb and OutHead are the trunk's own (shared).\nEach depth adds one block and M_k (d × 2d).",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "mtp_vs_parallel")


# ============================================================ 4. MTP as a draft model
def mtp_draft():
    # Numbers from the output of the cell "the MTP module is a good draft model".
    fig = plt.figure(figsize=(12, 3.8), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 0.6, 1.0])
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    text(
        ax,
        (12, 8.6),
        "Greedy self-speculation with the depth-1 module",
        size=11,
        weight="bold",
    )
    text(ax, (0.2, 6.6), "pass 1", size=9, ha="left", weight="bold")
    strip(ax, 2.5, 6.2, ["t0", "…", "t_i"], [QUERY] * 3)
    cell(ax, 6.5, 6.2, VALUE, "t_(i+1)", w=2.2, size=8)
    cell(ax, 9.2, 6.2, KEY, "draft t_(i+2)", w=3.2, size=8)
    text(ax, (13.0, 6.9), "main head writes t_(i+1);", size=8, ha="left")
    text(
        ax,
        (13.0, 6.3),
        "depth 1 guesses t_(i+2) from h_i + Emb(t_(i+1))",
        size=8,
        ha="left",
    )
    text(ax, (0.2, 3.6), "pass 2", size=9, ha="left", weight="bold")
    strip(ax, 2.5, 3.2, ["t0", "…", "t_i"], [QUERY] * 3)
    cell(ax, 6.5, 3.2, QUERY, "t_(i+1)", w=2.2, size=8)
    cell(ax, 9.2, 3.2, KEY, "draft t_(i+2)", w=3.2, size=8)
    text(
        ax,
        (13.0, 3.9),
        "main model at row i+1 picks its own t_(i+2):",
        size=8,
        ha="left",
    )
    text(
        ax,
        (13.0, 3.3),
        "same as the draft → accept, 2 tokens from 1 step",
        size=8,
        ha="left",
        color=GOOD,
    )
    text(
        ax,
        (13.0, 2.7),
        "different → reject the draft, keep the main choice",
        size=8,
        ha="left",
        color=HIGHLIGHT,
    )
    arrow(ax, (10.8, 6.2), (10.8, 4.2), color=KEY)
    text(
        ax,
        (12, 0.8),
        "the acceptance rate = how often the two choices agree",
        size=8.5,
        color=GRAY,
    )
    ax2 = fig.add_axes([0.66, 0.2, 0.32, 0.65])
    names = [
        "main model\ntop-1 of t_(i+1)",
        "depth 1\ntop-1 of t_(i+2)",
        "agreement\n(acceptance)",
    ]
    vals = [45.2, 48.3, 77.8]
    bars = ax2.bar(names, vals, color=[VALUE, KEY, OUTPUT], alpha=0.85)
    for b, v in zip(bars, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"{v:.1f}%",
            ha="center",
            fontsize=8.5,
        )
    ax2.axhspan(85, 90, color=GRAY, alpha=0.15)
    ax2.text(
        -0.4, 91.5, "DeepSeek-V3: 85-90% acceptance", fontsize=8, color=GRAY, ha="left"
    )
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("% of positions", fontsize=9)
    ax2.tick_params(labelsize=8)
    ax2.set_title("Measured on our 0.16M model (256 windows)", fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, NB, "mtp_draft")


# ============================================================ 5. the forward process
def masking_levels():
    s = list("hear me speak.")
    L = len(s)
    ids = torch.arange(L)[None]
    fig, ax = canvas(30, 12.5)
    text(
        ax,
        (15, 12.2),
        "The forward process: each character becomes MASK with probability t, independently",
        size=11.5,
        weight="bold",
    )
    generator = torch.Generator().manual_seed(4)
    counts = []
    for r, t in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        y = 9.6 - r * 2.2
        _, is_masked = objectives.mask_tokens(
            ids, torch.tensor([t]), -1, generator=generator
        )
        m = is_masked[0].tolist()
        counts.append(sum(m))
        chars = ["_" if mm else show(c) for c, mm in zip(s, m)]
        colors = [MASKED if mm else QUERY for mm in m]
        name = "x_0 (clean)" if t == 0 else f"x_t, t = {t:.2f}"
        text(ax, (5.8, y + 0.5), name, size=9.5, ha="right", weight="bold")
        strip(ax, 6.5, y, chars, colors, size=10)
        text(ax, (21.2, y + 0.5), f"|M| = {sum(m)} of {L} masked", size=9, ha="left")
    text(
        ax,
        (15, 0.4),
        "small t: few masks, each guessed with lots of context (easy).  t = 1: no context at all.\n"
        "The loss sums the NLL of the gray cells only, and multiplies by 1/t.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "masking_levels")
    return counts


# ============================================================ 6. a worked NELBO
def nelbo_worked():
    """One row, L = 8, t = 0.5, three masked positions with made-up model probabilities."""
    s = list("hear me.")
    masked = [1, 3, 5]
    p_true = {1: 0.50, 3: 0.25, 5: 0.10}
    t, L = 0.5, len(s)
    nll = {i: -math.log(p) for i, p in p_true.items()}
    total = sum(nll.values())
    fig, ax = canvas(30, 12)
    text(
        ax,
        (15, 11.6),
        "The NELBO of one row by hand: L = 8, t = 0.5, three positions masked",
        size=11.5,
        weight="bold",
    )
    x0 = 9.0
    rows = [
        ("x_0", [show(c) for c in s], [QUERY] * L),
        (
            "x_t",
            ["_" if i in masked else show(c) for i, c in enumerate(s)],
            [MASKED if i in masked else QUERY for i in range(L)],
        ),
        (
            "p_θ(x_0^i | x_t)",
            [f"{p_true[i]:.2f}" if i in masked else "" for i in range(L)],
            [VALUE if i in masked else "white" for i in range(L)],
        ),
        (
            "−log p",
            [f"{nll[i]:.2f}" if i in masked else "0" for i in range(L)],
            [KEY if i in masked else MASKED for i in range(L)],
        ),
    ]
    for r, (name, chars, colors) in enumerate(rows):
        y = 8.8 - r * 1.6
        text(ax, (x0 - 0.4, y + 0.5), name, size=9.5, ha="right", weight="bold")
        for i, (c, color) in enumerate(zip(chars, colors)):
            cell(
                ax,
                x0 + i * 1.4,
                y,
                color,
                c,
                w=1.4,
                size=8.5,
                tc="white" if color not in (MASKED, "white") else TEXT,
            )
    text(
        ax,
        (x0 + 4 * 1.4, 1.5 + 1.6),
        "unmasked positions add 0: they are copied, not predicted (SUBS)",
        size=8,
        color=GRAY,
    )
    lines = [
        f"sum over M:  {nll[1]:.2f} + {nll[3]:.2f} + {nll[5]:.2f} = {total:.2f} nats",
        f"× 1/t = × {1 / t:.0f}:  {total / t:.2f} nats  (one Monte Carlo sample of the NELBO)",
        f"÷ L = ÷ {L}:  {total / t / L:.2f} nats per token  (what my_mdlm_loss returns for this row)",
    ]
    for j, line in enumerate(lines):
        text(
            ax,
            (x0 - 2, 1.9 - j * 0.8),
            line,
            size=9,
            ha="left",
            color=OUTPUT if j == 1 else TEXT,
        )
    save(fig, NB, "nelbo_worked")
    return round(total, 3), round(total / t, 3), round(total / t / L, 4)


# ============================================================ 7. the 1/t weight
def nelbo_weight():
    L = 8
    t = np.linspace(1e-4, 1, 2000)
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12, 3.8), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]}
    )
    colors = [QUERY, KEY, VALUE, OUTPUT]
    for k, color in zip([1, 2, 4, 8], colors):
        f = comb(L, k) * t**k * (1 - t) ** (L - k) / t
        area = np.trapezoid(f, t)
        ax.plot(t, f, color=color, lw=1.8, label=f"k = {k}: area = {area:.3f} = 1/{k}")
        ax.fill_between(t, f, color=color, alpha=0.12)
    ax.set_xlabel("noise level t", fontsize=9)
    ax.set_ylabel("(1/t) · P(|M| = k | t)", fontsize=9)
    ax.set_title(
        "L = 8: integrate over t, and the 1/t weight turns 'k masked' into weight 1/k",
        fontsize=9.5,
    )
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_ylim(0, 8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    # measured: any-order AR vs NELBO (output of the 🔬 cell of Section 8)
    vals = [4.170, 4.186]
    bars = ax2.bar(
        ["any-order AR\n(4 orders × 32 passes)", "NELBO\n(64 values of t)"],
        vals,
        color=[OUTPUT, VALUE],
        alpha=0.85,
        width=0.55,
    )
    for b, v in zip(bars, vals):
        ax2.text(
            b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=9
        )
    ax2.set_ylim(0, 5)
    ax2.set_ylabel("bits per char (trained MDLM)", fontsize=9)
    ax2.set_title("Measured: two estimators, one number", fontsize=9.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=8)
    fig.tight_layout()
    save(fig, NB, "nelbo_weight")


# ============================================================ 8. one unmasking step
def unmask_step_example():
    xt = ["h", "_", "a", "_", " ", "_", "_", "."]
    masked = [i for i, c in enumerate(xt) if c == "_"]
    sampled = ["h", "e", "a", "r", " ", "m", "e", "."]
    p = {1: 0.62, 3: 0.48, 5: 0.21, 6: 0.55}
    n_reveal = 2
    top = sorted(masked, key=lambda i: -p[i])[:n_reveal]
    fig, ax = canvas(32, 14)
    text(
        ax,
        (16, 13.6),
        "One unmasking step, 'confidence' strategy, n_reveal = 2 (made-up probabilities)",
        size=11.5,
        weight="bold",
    )
    x0, w = 10.0, 1.6
    rows = [
        ("1. x_t", [show(c) for c in xt], [MASKED if c == "_" else QUERY for c in xt]),
        (
            "2. sample everywhere",
            [show(c) for c in sampled],
            [VALUE if i in masked else "#BBBBBB" for i in range(8)],
        ),
        (
            "3. score = p(sampled)",
            [f"{p[i]:.2f}" if i in masked else "−1" for i in range(8)],
            [KEY if i in masked else MASKED for i in range(8)],
        ),
        (
            "4. topk(2) → reveal",
            ["✓" if i in top else "" for i in range(8)],
            [HIGHLIGHT if i in top else "white" for i in range(8)],
        ),
        (
            "5. new x_t",
            [show(sampled[i]) if i in top else show(xt[i]) for i in range(8)],
            [
                HIGHLIGHT if i in top else (MASKED if xt[i] == "_" else QUERY)
                for i in range(8)
            ],
        ),
    ]
    for r, (name, chars, colors) in enumerate(rows):
        y = 10.8 - r * 2.0
        text(ax, (x0 - 0.4, y + 0.5), name, size=9.5, ha="right", weight="bold")
        for i, (c, color) in enumerate(zip(chars, colors)):
            dark = color not in (MASKED, "white")
            cell(ax, x0 + i * w, y, color, c, w=w, size=9, tc="white" if dark else TEXT)
    notes = [
        "4 masked positions",
        "gray: sampled, then thrown away (carry-over)",
        "unmasked cells get −1, so topk never picks them",
        "the two most confident guesses win",
        "'r' (0.48) and 'm' (0.21) go back to MASK",
    ]
    for r, note in enumerate(notes):
        text(
            ax,
            (x0 + 8 * w + 0.6, 11.3 - r * 2.0),
            note,
            size=8.5,
            ha="left",
            color=GRAY,
        )
    text(
        ax,
        (16, 0.4),
        "'random' strategy: step 3 uses torch.rand instead of p, so any 2 of the 4 masked cells can win",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "unmask_step")
    return top


# ============================================================ 9. why parallel sampling can conflict
def parallel_conflict():
    fig, ax = canvas(30, 11.5)
    text(
        ax,
        (15, 11.2),
        "Two masks revealed in one step are sampled independently, so they can disagree",
        size=11.5,
        weight="bold",
    )
    text(
        ax,
        (6.5, 9.4),
        "the data: '_ _' is 'of' or 'to', half each",
        size=9.5,
        weight="bold",
    )
    text(
        ax,
        (22.5, 9.4),
        "one step samples each cell from its own marginal",
        size=9.5,
        weight="bold",
    )

    def grid(x, y, vals, title_):
        rows_ = ["o", "t"]
        cols_ = ["f", "o"]
        for r in range(2):
            for c in range(2):
                v = vals[r][c]
                color = VALUE if (rows_[r] + cols_[c]) in ("of", "to") else HIGHLIGHT
                cell(
                    ax,
                    x + c * 2.4,
                    y + (1 - r) * 2.0,
                    color,
                    f"'{rows_[r]}{cols_[c]}'  {v:.2f}",
                    w=2.4,
                    h=2.0,
                    size=9,
                    alpha=0.25 + 0.7 * v / 0.5,
                )
            text(
                ax,
                (x - 0.4, y + (1 - r) * 2.0 + 1.0),
                f"1st = {rows_[r]}",
                size=8.5,
                ha="right",
            )
        for c in range(2):
            text(ax, (x + c * 2.4 + 1.2, y + 4.3), f"2nd = {cols_[c]}", size=8.5)
        text(ax, (x + 2.4, y - 0.6), title_, size=8.5, color=GRAY)

    joint = [[0.5, 0.0], [0.0, 0.5]]
    indep = [[0.25, 0.25], [0.25, 0.25]]
    grid(4.2, 3.2, joint, "true joint p(1st, 2nd)")
    grid(20.2, 3.2, indep, "p(1st) × p(2nd): 'oo' and 'tf' get 50%")
    text(
        ax,
        (15, 1.0),
        "Each marginal is right (o or t: 50/50; f or o: 50/50), but the product is not the joint.\n"
        "One token per step avoids this: the second cell is sampled AFTER it sees the first.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "parallel_conflict")


# ============================================================ 10. measured: steps vs quality
def sampling_measured():
    # From the output of the cell "fewer sampling steps give worse text" (judge bits/char).
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    series = [
        ("MDLM random", [32, 8, 2], [6.38, 6.57, 7.29], KEY, "o"),
        ("MDLM confidence", [32, 8, 2], [4.75, 5.68, 6.67], QUERY, "s"),
        ("BD3-LM confidence (L' = 8)", [32, 8], [3.79, 5.73], VALUE, "^"),
    ]
    for name, x, y, color, marker in series:
        ax.plot(x, y, marker=marker, color=color, lw=1.6, label=name)
        offset = (6, -12) if "BD3" in name else (6, 4)
        for xi, yi in zip(x, y):
            ax.annotate(
                f"{yi:.2f}",
                (xi, yi),
                textcoords="offset points",
                xytext=offset,
                fontsize=7.5,
                color=color,
            )
    ax.scatter(
        [32],
        [2.70],
        color=OUTPUT,
        zorder=3,
        s=40,
        label="AR, temperature 1 (judges itself)",
    )
    ax.annotate(
        "2.70",
        (32, 2.70),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=7.5,
        color=OUTPUT,
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 8, 32])
    ax.set_xticklabels(["2", "8", "32"])
    ax.set_xlim(1.6, 48)
    ax.set_xlabel("forward passes to write 32 characters", fontsize=9)
    ax.set_ylabel("judge bits per char (lower = more Shakespeare-like)", fontsize=8.5)
    ax.set_title(
        "Measured: fewer passes give worse text; confidence remasking is better at every budget",
        fontsize=9.5,
    )
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_ylim(2, 8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    save(fig, NB, "sampling_measured")


# ============================================================ 11. the gap test
def gap_fill():
    true = "ou, gentlemen!\n\nPETRUCHIO:\nAnd y"  # val[3], from the notebook output
    gs, ge = 13, 19
    fig = plt.figure(figsize=(14, 4.2), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 0.72, 1.0])
    ax.set_xlim(0, 44)
    ax.set_ylim(0, 12)
    ax.set_aspect("equal")
    ax.axis("off")
    text(
        ax,
        (22, 11.6),
        "The gap test: what each model sees of the window (gap = positions 13 to 18)",
        size=11,
        weight="bold",
    )
    x0, w = 10.0, 1.0
    for r, name in enumerate(
        ["AR, left context", "MDLM, left context", "MDLM, both sides"]
    ):
        y = 8.4 - r * 2.8
        text(ax, (x0 - 0.4, y + 0.5), name, size=9.5, ha="right", weight="bold")
        for i, c in enumerate(true):
            in_gap = gs <= i < ge
            if in_gap:
                color, label = HIGHLIGHT, "?"
            elif i < gs:
                color, label = QUERY, show(c)
            elif r == 0:
                color, label = "white", ""
            elif r == 1:
                color, label = MASKED, "_"
            else:
                color, label = QUERY, show(c)
            cell(
                ax,
                x0 + i * w,
                y,
                color,
                label,
                w=w,
                size=7.5,
                tc="white" if color in (QUERY, HIGHLIGHT) else TEXT,
            )
        if r == 0:
            text(ax, (x0 + 25.5, y + 0.5), "never read (causal)", size=8, color=GRAY)
    brace(ax, x0 + gs, x0 + ge, 2.4, "the gap: 6 characters", size=8.5, color=HIGHLIGHT)
    text(
        ax,
        (22, 0.6),
        "true text: 'ou, gentlemen!⏎⏎PETRUCHIO:⏎And y'  (validation window 3)",
        size=8.5,
        color=GRAY,
    )
    ax2 = fig.add_axes([0.76, 0.2, 0.22, 0.6])
    vals = [20.3, 10.5, 15.6]  # from the output of the gap cell
    bars = ax2.barh(
        ["AR, left", "MDLM, left", "MDLM, both"],
        vals,
        color=[OUTPUT, KEY, VALUE],
        alpha=0.85,
    )
    for b, v in zip(bars, vals):
        ax2.text(
            v + 0.5,
            b.get_y() + b.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            fontsize=8.5,
        )
    ax2.invert_yaxis()
    ax2.set_xlim(0, 27)
    ax2.set_xlabel("gap characters correct", fontsize=8.5)
    ax2.set_title("Measured (256 windows)", fontsize=9)
    ax2.tick_params(labelsize=8)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, NB, "gap_fill")


# ============================================================ 12. the BD3-LM mask
def bd3_mask():
    n, bs = 6, 2
    m = objectives.block_diffusion_mask(n, bs).numpy()
    fig, ax = canvas(22, 19)
    text(
        ax,
        (11, 18.7),
        "BD3-LM training mask for n = 6, L' = 2 (rows: queries, columns: keys)",
        size=11,
        weight="bold",
    )
    x0, y0 = 4.0, 3.0
    labels = [f"x{i}ₜ" for i in range(n)] + [f"x{i}" for i in range(n)]
    for q in range(2 * n):
        for k in range(2 * n):
            qc, kc = q >= n, k >= n
            if not m[q, k]:
                color = MASKED
            elif not qc and not kc:
                color = NOISY
            elif not qc and kc:
                color = KEY
            else:
                color = VALUE
            cell(
                ax,
                x0 + k,
                y0 + 2 * n - 1 - q,
                color,
                "1" if m[q, k] else "",
                size=7.5,
                tc=TEXT,
            )
        text(
            ax,
            (x0 - 0.3, y0 + 2 * n - 0.5 - q),
            labels[q],
            size=8,
            ha="right",
            color=QUERY,
        )
        text(
            ax,
            (x0 + q + 0.5, y0 - 0.4),
            labels[q],
            size=8,
            color=KEY,
            rotation=90,
            va="top",
        )
    # quadrant and block lines
    for v in range(0, 2 * n + 1, bs):
        lw = 2.0 if v in (0, n, 2 * n) else 0.6
        ax.plot([x0 + v, x0 + v], [y0, y0 + 2 * n], color=TEXT, lw=lw)
        ax.plot([x0, x0 + 2 * n], [y0 + v, y0 + v], color=TEXT, lw=lw)
    text(ax, (x0 + 3, y0 + 12.5), "keys: noisy x_t", size=9, weight="bold")
    text(ax, (x0 + 9, y0 + 12.5), "keys: clean x_0", size=9, weight="bold")
    notes = [
        (NOISY, "M_BD: noisy sees the noisy cells of its OWN block"),
        (KEY, "M_OBC: noisy sees clean blocks STRICTLY before it"),
        (VALUE, "M_BC: clean sees clean blocks up to and incl. its own"),
        (MASKED, "0: a clean token never sees a noisy one"),
    ]
    for j, (color, note) in enumerate(notes):
        y = 13.5 - j * 1.4
        cell(ax, 16.8, y, color, "", w=0.8, h=0.8)
        text(ax, (17.9, y + 0.4), note, size=8.5, ha="left")
    text(
        ax,
        (17.0, 7.0),
        "Example: row x2ₜ (block 1) reads\nx2ₜ, x3ₜ (its noisy block)\nand x0, x1 (clean block 0).",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    text(
        ax,
        (17.0, 4.6),
        "No row reads the clean block 2\nfrom the noisy half: the last\nclean block is context for nobody.",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    save(fig, NB, "bd3_mask")


# ============================================================ 13. loop vs vectorized
def bd3_loop_vs_vectorized():
    fig, ax = canvas(34, 14)
    text(
        ax,
        (17, 13.6),
        "Training on 4 blocks: a loop of 4 passes, or one pass over x_t ⊕ x_0",
        size=11.5,
        weight="bold",
    )
    text(
        ax,
        (7.5, 12.0),
        "loop: pass b = clean blocks < b, then noisy block b",
        size=9.5,
        weight="bold",
    )
    w = 1.6
    for b in range(4):
        y = 9.6 - b * 1.8
        text(ax, (0.3, y + 0.5), f"pass {b + 1}", size=9, ha="left")
        for j in range(b):
            cell(ax, 3.0 + j * w, y, VALUE, f"x⁰_{j + 1}", w=w, size=8)
        cell(ax, 3.0 + b * w, y, NOISY, f"xₜ_{b + 1}", w=w, size=8, tc=TEXT)
        text(
            ax,
            (3.2 + 4 * w + 0.6, y + 0.5),
            f"{b + 1} block{'s' if b else ''}",
            size=8.5,
            ha="left",
            color=GRAY,
        )
    text(
        ax,
        (7.5, 1.6),
        "1 + 2 + 3 + 4 = 10 blocks processed;\nthe clean blocks are recomputed again and again",
        size=8.5,
        color=HIGHLIGHT,
    )
    ax.plot([16.6, 16.6], [0.5, 12.5], color="#BBBBBB", lw=1)
    text(
        ax,
        (25.5, 12.0),
        "vectorized: one pass, the BD3-LM mask",
        size=9.5,
        weight="bold",
    )
    for j in range(4):
        cell(ax, 18.0 + j * w, 7.8, NOISY, f"xₜ_{j + 1}", w=w, size=8, tc=TEXT)
        cell(ax, 18.0 + (4 + j) * w, 7.8, VALUE, f"x⁰_{j + 1}", w=w, size=8)
    brace(ax, 18.0, 18.0 + 4 * w, 7.6, "loss read from here", size=8)
    brace(ax, 18.0 + 4 * w, 18.0 + 8 * w, 7.6, "context only", size=8)
    text(ax, (25.5, 5.4), "8 blocks processed, every block once", size=8.5, color=GOOD)
    text(
        ax,
        (25.5, 3.3),
        "notebook setting: L = 64, L' = 8 (8 blocks)\n"
        "loop: 8 + 16 + … + 64 = 288 tokens\n"
        "vectorized: 2 × 64 = 128 tokens",
        size=8.5,
    )
    text(
        ax,
        (25.5, 1.2),
        "measured: 215.4 ms (loop) vs 101.0 ms (vectorized)",
        size=8.5,
        color=OUTPUT,
        weight="bold",
    )
    save(fig, NB, "bd3_loop_vs_vectorized")
    return sum((b + 1) * 8 for b in range(8))


# ============================================================ 14. block size interpolates
def bd3_interpolation():
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12, 3.6), dpi=150, gridspec_kw={"width_ratios": [1.4, 1]}
    )
    # BD3-LM Table 3 (LM1B, 65B tokens): perplexity (diffusion values are upper bounds).
    names = ["L' = 4", "L' = 8", "L' = 16", "MDLM\n(L' = L)"]
    ppl = [28.23, 29.83, 30.60, 31.78]
    ax.plot(range(4), ppl, marker="o", color=VALUE, lw=1.8, label="BD3-LM / MDLM (≤)")
    for i, v in enumerate(ppl):
        ax.annotate(
            f"≤ {v:.2f}",
            (i, v),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )
    ax.axhline(22.83, color=OUTPUT, ls="--", lw=1.2)
    ax.text(3.2, 23.3, "AR: 22.83", fontsize=8.5, color=OUTPUT, ha="right")
    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(20, 34)
    ax.set_ylabel("perplexity (lower is better)", fontsize=9)
    ax.set_title(
        "Paper: BD3-LM Table 3, LM1B — smaller blocks, closer to AR", fontsize=9.5
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    # our measurement, Section 8 table
    ours = [("AR", 2.723, OUTPUT), ("BD3-LM L'=8", 3.692, VALUE), ("MDLM", 4.072, KEY)]
    bars = ax2.bar(
        [o[0] for o in ours],
        [o[1] for o in ours],
        color=[o[2] for o in ours],
        alpha=0.85,
        width=0.55,
    )
    for b, (_, v, _) in zip(bars, ours):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 0.08,
            f"{v:.3f}",
            ha="center",
            fontsize=8.5,
        )
    ax2.set_ylim(0, 5)
    ax2.set_ylabel("bits per char", fontsize=9)
    ax2.set_title("Ours (L = 32, 1500 steps): the same order", fontsize=9.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=8)
    fig.tight_layout()
    save(fig, NB, "bd3_interpolation")


# ============================================================ 15. the JEPA packed pass
def jepa_flow():
    n_text, n_code = 6, 3  # 5 text tokens + 1 [PRED], then 3 code tokens
    m = objectives.two_view_mask(n_text, n_code).numpy()
    seq = ["T0", "T1", "T2", "T3", "T4", "^", "C0", "C1", "C2"]
    pos = [0, 1, 2, 3, 4, 5, 0, 1, 2]
    fig, ax = canvas(34, 17)
    text(
        ax,
        (17, 16.6),
        "LLM-JEPA: both embeddings from one packed pass with a two-view mask",
        size=11.5,
        weight="bold",
    )
    x0, y_seq = 2.0, 13.2
    colors = [QUERY] * 5 + [OUTPUT] + [KEY] * 3
    for i, (c, color) in enumerate(zip(seq, colors)):
        cell(ax, x0 + i * 1.3, y_seq, color, c, w=1.3, size=8.5)
        text(
            ax,
            (x0 + i * 1.3 + 0.65, y_seq - 0.35),
            f"pos {pos[i]}",
            size=6.5,
            color=GRAY,
        )
    text(ax, (x0 + 3.9, y_seq + 1.5), "Text + [PRED]", size=9, color=QUERY)
    text(ax, (x0 + 9.75, y_seq + 1.5), "Code", size=9, color=KEY)
    # mask
    mx, my = 3.5, 1.3
    for q in range(9):
        for k in range(9):
            color = (QUERY if q < n_text else KEY) if m[q, k] else MASKED
            cell(ax, mx + k, my + 8 - q, color, "", alpha=0.8 if m[q, k] else 0.5)
        text(ax, (mx - 0.3, my + 8.5 - q), seq[q], size=7.5, ha="right")
        text(ax, (mx + q + 0.5, my - 0.35), seq[q], size=7.5)
    ax.plot([mx + 6, mx + 6], [my, my + 9], color=TEXT, lw=1.5)
    ax.plot([mx, mx + 9], [my + 3, my + 3], color=TEXT, lw=1.5)
    text(
        ax,
        (mx + 4.5, my + 9.6),
        "the mask: two causal triangles, gray = blocked",
        size=8.5,
        color=GRAY,
    )
    # embeddings
    ex = 17.5
    arrow(ax, (x0 + 5 * 1.3 + 0.65, y_seq - 0.7), (ex + 1.0, 6.5), color=OUTPUT)
    arrow(ax, (x0 + 8 * 1.3 + 0.65, y_seq - 0.7), (ex + 1.0, 10.5), color=KEY)
    cell(
        ax,
        ex + 1.0,
        10.0,
        EMB,
        "Enc(Code) = final-norm h at the last Code token",
        w=11.5,
        h=1.0,
        size=8.5,
    )
    cell(
        ax,
        ex + 1.0,
        6.0,
        EMB,
        "Pred(Enc(Text)) = final-norm h at [PRED]",
        w=11.5,
        h=1.0,
        size=8.5,
    )
    box(
        ax,
        (ex + 3.5, 2.8),
        6.5,
        1.6,
        "d = 1 − cos(pred, target)",
        color="#ECE6F4",
        size=9.5,
    )
    arrow(
        ax,
        (ex + 6.75, 6.0),
        (ex + 6.75, 4.4),
        color=EMB,
        label="pred",
        label_offset=(-0.9, -0.2),
    )
    arrow(
        ax,
        (ex + 12.5, 10.5),
        (ex + 10.0, 3.6),
        color=EMB,
        curve=-0.4,
        label="target",
        label_offset=(2.0, 0.0),
    )
    text(
        ax,
        (ex + 6.75, 1.4),
        "Text and Code never see each other, so the packed pass\n"
        "gives exactly the embeddings of two separate passes",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "jepa_flow")


# ============================================================ 16. JEPA collapse
def jepa_collapse():
    # From the output of the cell "does the JEPA term make Text predict Code?".
    fig = plt.figure(figsize=(12, 4.0), dpi=150)
    rng = np.random.default_rng(0)
    for j, (name, spread, cosv) in enumerate(
        [("AR", 81, 0.153), ("LLM-JEPA", 10, 0.985)]
    ):
        ax = fig.add_axes([0.01 + j * 0.24, 0.1, 0.22, 0.72])
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#BBBBBB"))
        center = math.radians(40)
        angles = center + np.radians(rng.uniform(-spread, spread, 14))
        for a in angles:
            ax.annotate(
                "",
                (math.cos(a), math.sin(a)),
                (0, 0),
                arrowprops=dict(arrowstyle="-|>", color=KEY, lw=1),
            )
        ax.set_title(
            f"{name}: Code embeddings\nmean cos between windows {cosv}", fontsize=9
        )
    fig.text(
        0.25,
        0.03,
        "sketch in 2-D: the real vectors have d = 64",
        fontsize=8,
        color=GRAY,
        ha="center",
    )
    ax2 = fig.add_axes([0.56, 0.18, 0.42, 0.62])
    metrics = [
        "JEPA loss\n1 − cos",
        "mean cos\nbetween windows",
        "retrieval top-1\n(chance 0.4%)",
    ]
    ar = [0.8731, 0.153, 0.012]
    jp = [0.0080, 0.985, 0.0]
    x = np.arange(3)
    b1 = ax2.bar(x - 0.18, ar, 0.36, color=OUTPUT, alpha=0.85, label="AR")
    b2 = ax2.bar(x + 0.18, jp, 0.36, color=EMB, alpha=0.85, label="LLM-JEPA")
    labels_ar = ["0.873", "0.153", "1.2%"]
    labels_jp = ["0.008", "0.985", "0.0%"]
    for bars, labs in [(b1, labels_ar), (b2, labels_jp)]:
        for b, lab in zip(bars, labs):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.02,
                lab,
                ha="center",
                fontsize=8,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8)
    ax2.set_ylim(0, 1.15)
    ax2.legend(fontsize=8, frameon=False, loc="upper left")
    ax2.set_title(
        "Measured: the loss goes to 0 because every window gets the same vector",
        fontsize=9,
    )
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=8)
    save(fig, NB, "jepa_collapse")


# ============================================================ 17. the comparison table
def bits_measured():
    # From the output of the comparison cell of Section 8 (bits/char, 95% CI, paired diff).
    names = ["AR", "MTP", "LLM-JEPA", "MDLM", "BD3-LM"]
    mean = [2.723, 2.710, 2.828, 4.072, 3.692]
    low = [2.673, 2.662, 2.774, 4.016, 3.631]
    high = [2.777, 2.762, 2.884, 4.132, 3.751]
    diff = [-0.013, 0.105, 1.349, 0.968]
    dlow = [-0.033, 0.084, 1.282, 0.908]
    dhigh = [0.007, 0.125, 1.412, 1.030]
    colors = [OUTPUT, KEY, EMB, VALUE, WEIGHT]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    yerr = [np.subtract(mean, low), np.subtract(high, mean)]
    bars = ax.bar(names, mean, color=colors, alpha=0.85, yerr=yerr, capsize=3)
    for b, v, n in zip(bars, mean, names):
        prefix = "≤ " if n in ("MDLM", "BD3-LM") else ""
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.12,
            f"{prefix}{v:.3f}",
            ha="center",
            fontsize=8,
        )
    ax.set_ylim(0, 4.8)
    ax.set_ylabel("bits per char (lower is better)", fontsize=9)
    ax.set_title("All five on one ruler (95% CI over 256 windows)", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    y = np.arange(4)
    ax2.errorbar(
        diff,
        y,
        xerr=[np.subtract(diff, dlow), np.subtract(dhigh, diff)],
        fmt="o",
        color=TEXT,
        capsize=3,
    )
    for yi, d, color in zip(y, diff, colors[1:]):
        ax2.scatter([d], [yi], color=color, s=50, zorder=3)
        ax2.annotate(
            f"{d:+.3f}",
            (d, yi),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax2.axvline(0, color=GRAY, lw=1, ls="--")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names[1:], fontsize=8.5)
    ax2.set_xscale("symlog", linthresh=0.2)
    ax2.set_xticks([-0.1, 0, 0.1, 0.2, 0.5, 1.0, 1.5])
    ax2.set_xticklabels(["-0.1", "0", "0.1", "0.2", "0.5", "1.0", "1.5"], fontsize=8)
    ax2.set_xlim(-0.12, 1.8)
    ax2.set_xlabel("paired difference to AR, bits/char (symlog axis)", fontsize=8.5)
    ax2.set_ylim(3.5, -0.6)
    ax2.set_title("MTP's interval contains 0; the others are above 0", fontsize=9.5)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "bits_measured")


if __name__ == "__main__":
    objectives_overview()
    mtp_alignment()
    mtp_vs_parallel()
    mtp_draft()
    print("masked counts:", masking_levels())
    print("NELBO worked example:", nelbo_worked())
    nelbo_weight()
    print("revealed positions:", unmask_step_example())
    parallel_conflict()
    sampling_measured()
    gap_fill()
    bd3_mask()
    print("loop tokens:", bd3_loop_vs_vectorized())
    bd3_interpolation()
    jepa_flow()
    jepa_collapse()
    bits_measured()
    print("saved the figures of notebook 10")
