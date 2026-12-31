"""Figures of notebook 24 (interpretability). Run: .venv/bin/python figures/fig_24.py

The measured numbers are copied from the outputs of solutions/24_interpretability.ipynb.
Each function says which cell they come from.
"""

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

NB = "24"
GOOD = "#2E7D32"


# --------------------------------------------------------------------- 1. R and the hooks
def residual_hooks():
    """The residual stream as a running sum, the index of R, and where the hooks go."""
    fig, ax = canvas(26, 10.5)
    text(
        ax,
        (13, 10.2),
        "The residual stream is a running sum. R[i] is the stream after i blocks.",
        size=11.5,
        weight="bold",
    )
    # the stream line
    y = 5.0
    ax.plot([1.0, 24.8], [y, y], color=QUERY, linewidth=4, alpha=0.35, zorder=0)
    box(ax, (0.2, y - 0.6), 2.2, 1.2, "embed", color="#EEEEEE", size=9.5)
    blocks = [(4.6, "block 0"), (9.6, "block 1"), (15.4, "block L-1")]
    for x, name in blocks:
        box(ax, (x, y - 1.7), 3.0, 3.4, "", color="#F6F6F6")
        text(ax, (x + 1.5, y + 1.35), name, size=9.5, weight="bold")
        box(
            ax,
            (x + 0.25, y + 0.05),
            2.5,
            0.8,
            "+ attn(norm x)",
            color="#FBE5D6",
            size=8,
        )
        box(
            ax, (x + 0.25, y - 1.05), 2.5, 0.8, "+ mlp(norm x)", color="#DFF0D8", size=8
        )
    text(ax, (14.2, y + 0.3), "· · ·", size=16)
    box(ax, (20.2, y - 0.6), 2.0, 1.2, "final\nnorm", color="#DCE6F2", size=8.5)
    box(ax, (23.0, y - 0.6), 2.4, 1.2, "lm_head\n(W_U)", color="#EAD9C6", size=8.5)
    # R labels
    r_marks = [(3.5, "R[0]"), (8.6, "R[1]"), (13.1, "R[2]"), (19.3, "R[L]")]
    for x, name in r_marks:
        ax.plot([x, x], [y - 0.25, y + 0.25], color=QUERY, linewidth=2)
        text(ax, (x, y - 2.5), name, size=10, color=QUERY, weight="bold")
    text(ax, (24.2, y - 2.5), "logits", size=10, color=OUTPUT, weight="bold")
    # hooks
    arrow(ax, (3.5, 8.3), (4.55, y + 0.9), color=HIGHLIGHT)
    text(
        ax,
        (2.6, 8.8),
        "pre-hook on block 0:\nsees its INPUT = R[0]",
        size=8.5,
        color=HIGHLIGHT,
    )
    for x, label in [(7.6, "forward hook on block 0:\nsees its OUTPUT = R[1]")]:
        arrow(ax, (x + 1.4, 8.3), (x + 0.1, y + 1.75), color=HIGHLIGHT)
        text(ax, (x + 2.2, 8.8), label, size=8.5, color=HIGHLIGHT)
    arrow(ax, (17.6, 8.3), (18.4, y + 1.75), color=HIGHLIGHT)
    text(
        ax,
        (17.5, 8.8),
        "forward hook on block L-1:\nOUTPUT = R[L]",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (13, 1.3),
        "R = stack of the L+1 vectors: shape (L+1, B, T, d).   "
        "HF hidden_states[L] is AFTER the final norm, so it is not R[L].",
        size=9,
        color="#444",
    )
    text(
        ax,
        (13, 0.4),
        "R[L] = R[0] + Σ attn outputs + Σ mlp outputs   (each block only adds)",
        size=9.5,
        color=TEXT,
    )
    save(fig, NB, "residual_hooks")


# --------------------------------------------------------------------- 2. direct logit attribution
def logit_attribution():
    """The 8 largest direct contributions to the logit of ' Paris', and the sum of the rest."""
    # From the output of the cell "the logits are a sum of the parts".
    names = [
        "attn 23",
        "mlp 28",
        "mlp 27",
        "mlp 29",
        "mlp 25",
        "mlp 23",
        "mlp 24",
        "mlp 20",
    ]
    values = [5.37, 2.36, 2.21, 2.08, 1.57, 1.46, 1.45, -1.09]
    total = 10.448
    rest = total - sum(values)  # the other 53 parts together
    names.append("other 53 parts")
    values.append(rest)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    starts = np.concatenate([[0], np.cumsum(values)[:-1]])
    colors = [KEY if n.startswith("attn") else VALUE for n in names[:-1]] + [MASKED]
    for i, (s, v, c) in enumerate(zip(starts, values, colors)):
        ax.bar(i, v, bottom=s, color=c, edgecolor="white")
        ax.text(
            i,
            s + v + (0.25 if v > 0 else -0.25),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v > 0 else "top",
            fontsize=8,
        )
    ax.bar(len(values), total, color=OUTPUT)
    ax.text(
        len(values), total + 0.25, f"{total:.2f}", ha="center", va="bottom", fontsize=8
    )
    ax.set_xticks(
        range(len(values) + 1),
        names + ["= logit"],
        rotation=30,
        ha="right",
        fontsize=8.5,
    )
    ax.set_ylabel("contribution to z(' Paris')")
    ax.set_ylim(0, 18.5)
    ax.set_title(
        "Direct logit attribution: the 61 parts add up to the model's logit 10.448",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "logit_attribution")
    return rest


# --------------------------------------------------------------------- 3. stream norms
def stream_norms():
    """The measured norm of the stream at position 0 and at the other positions."""
    # From the output of the cell "the stream grows, and the first token is special".
    index = [0, 3, 6, 9, 12, 18, 24, 30]
    first = [3, 673, 663, 543, 19764, 19688, 19678, 432]
    other = [3, 74, 90, 122, 137, 184, 368, 908]
    largest = [1, 778, 769, 673, 20359, 20278, 20266, 418]
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=150)
    ax.semilogy(index, first, "o-", color=HIGHLIGHT, label="norm at position 0")
    ax.semilogy(
        index,
        largest,
        "x:",
        color=HIGHLIGHT,
        alpha=0.7,
        label="largest |entry| at position 0",
    )
    ax.semilogy(index, other, "s-", color=QUERY, label="median norm at positions > 0")
    for i, f, o in zip(index, first, other):
        if i in (3, 12, 24):
            ax.annotate(
                f"× {f / o:.0f}",
                (i, (f * o) ** 0.5),
                fontsize=8.5,
                ha="left",
                xytext=(4, 0),
                textcoords="offset points",
                color="#444",
            )
            ax.plot([i, i], [o, f], color="#999", linewidth=0.8)
    ax.set_xlabel("index i of R (blocks passed)")
    ax.set_ylabel("norm")
    ax.set_title(
        "Position 0 becomes a huge vector with one giant entry, then the last block shrinks it",
        fontsize=9.5,
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "stream_norms")


# --------------------------------------------------------------------- 4. the logit lens as a shortcut
def logit_lens_shortcut():
    """The logit lens skips the remaining blocks; the tuned lens adds one affine map first."""
    fig, ax = canvas(26, 9.0)
    text(
        ax,
        (13, 8.7),
        "The logit lens reads R[i] as if blocks i ... L-1 added nothing",
        size=11.5,
        weight="bold",
    )
    y = 3.4
    ax.plot([0.5, 22.6], [y, y], color=QUERY, linewidth=4, alpha=0.35, zorder=0)
    box(ax, (1.0, y - 0.7), 3.0, 1.4, "blocks\n0 ... i-1", color="#F6F6F6", size=9)
    box(
        ax,
        (8.0, y - 0.7),
        5.0,
        1.4,
        "blocks i ... L-1\n(each adds F(h))",
        color="#F6F6F6",
        size=9,
    )
    box(ax, (16.0, y - 0.7), 2.4, 1.4, "final\nnorm", color="#DCE6F2", size=9)
    box(ax, (19.6, y - 0.7), 2.4, 1.4, "W_U", color="#EAD9C6", size=9)
    text(ax, (24.0, y), "logits", size=10, color=OUTPUT, weight="bold")
    for x, name in [(5.8, "R[i]"), (14.6, "R[L]")]:
        ax.plot([x, x], [y - 0.25, y + 0.25], color=QUERY, linewidth=2)
        text(ax, (x, y - 1.25), name, size=10, color=QUERY, weight="bold")
    # shortcut
    ax.annotate(
        "",
        xy=(16.0, y + 1.0),
        xytext=(5.8, y + 0.3),
        arrowprops=dict(
            arrowstyle="-|>", color=HIGHLIGHT, lw=1.8, connectionstyle="arc3,rad=-0.35"
        ),
    )
    text(ax, (10.5, 7.3), "logit lens: R[i] → norm → W_U", size=9.5, color=HIGHLIGHT)
    text(
        ax,
        (10.5, 6.6),
        "tuned lens: R[i] → A_i R[i] + b_i → norm → W_U",
        size=9.5,
        color=GOOD,
    )
    text(
        ax,
        (13, 1.0),
        "Exact only if Σ F(h) over the skipped blocks is ~0. In SmolLM2 it is not: "
        "the middle layers are > 10 nats away.",
        size=9,
        color="#444",
    )
    save(fig, NB, "logit_lens_shortcut")


# --------------------------------------------------------------------- 5. lens measurements
def lens_measured():
    """KL to the final prediction and top-1 agreement, logit lens vs tuned lens, and the rank of Paris."""
    # From the outputs of the logit-lens cells and the tuned-lens cell.
    idx = np.arange(0, 31, 3)
    kl = [97.29, 14.63, 15.51, 18.99, 19.14, 18.08, 18.96, 15.98, 11.36, 5.10, 0.00]
    agree = [3.9, 4.1, 3.7, 5.9, 7.9, 9.4, 10.5, 18.1, 28.2, 43.8, 100.0]
    tuned_idx = [6, 12, 18, 24]
    tuned_kl = [5.02, 4.31, 3.95, 2.63]
    tuned_agree = [23.2, 23.1, 27.6, 44.2]
    paris_rank = [3011, 9164, 6321, 4230, 6184, 4769, 4370, 5744, 179, 2, 0]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), dpi=150)
    ax = axes[0]
    ax.plot(idx, kl, "o-", color=HIGHLIGHT, label="logit lens")
    ax.plot(tuned_idx, tuned_kl, "s-", color=GOOD, label="tuned lens (40 steps)")
    ax.set_ylim(0, 25)
    ax.annotate(
        "97.3 at i = 0 (off the scale)",
        (3.6, 24.5),
        fontsize=8,
        color=HIGHLIGHT,
        va="top",
    )
    ax.set_xlabel("index i")
    ax.set_ylabel("KL(final || lens), nats")
    ax.set_title("Distance from the final prediction", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(idx, agree, "o-", color=HIGHLIGHT, label="logit lens")
    ax.plot(tuned_idx, tuned_agree, "s-", color=GOOD, label="tuned lens")
    ax.set_xlabel("index i")
    ax.set_ylabel("top-1 = final top-1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("How often the lens guesses the same token", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.semilogy(idx, np.array(paris_rank) + 1, "o-", color=QUERY)
    for i, r in zip(idx[-3:], paris_rank[-3:]):
        ax.annotate(
            f"rank {r}",
            (i, r + 1),
            fontsize=8,
            xytext=(-38, 6),
            textcoords="offset points",
        )
    ax.set_xlabel("index i")
    ax.set_ylabel("rank of ' Paris' + 1")
    ax.set_title("' Paris' after 'city of': late arrival", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Measured on SmolLM2: the plain lens is lost in the middle; one affine map per layer recovers much",
        fontsize=10.5,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "lens_measured")


# --------------------------------------------------------------------- 6. induction pattern
def induction_pattern():
    """The two scores on a 6x6 attention matrix with n = 3: which entries each one averages."""
    n, T = 3, 6
    tokens = ["A", "B", "C", "A", "B", "C"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=150)
    setups = [
        (
            "previous-token score:\nmean of A[t, t-1], t = 1 ... 5",
            [(t, t - 1) for t in range(1, T)],
            QUERY,
        ),
        (
            "induction score:\nmean of A[t, t-n+1], t = 3 ... 5",
            [(t, t - n + 1) for t in range(n, T)],
            HIGHLIGHT,
        ),
    ]
    for ax, (name, pairs, color) in zip(axes, setups):
        for t in range(T):
            for s in range(T):
                c = MASKED if s > t else "#F3F3F3"
                if (t, s) in pairs:
                    c = color
                ax.add_patch(
                    plt.Rectangle(
                        (s, T - 1 - t), 1, 1, facecolor=c, edgecolor="white", lw=1.5
                    )
                )
                if (t, s) in pairs:
                    ax.text(
                        s + 0.5,
                        T - 0.5 - t,
                        f"({t},{s})",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8,
                    )
        ax.set_xlim(0, T)
        ax.set_ylim(0, T)
        ax.set_aspect("equal")
        ax.set_xticks(
            np.arange(T) + 0.5,
            [f"{s}\n{tok}" for s, tok in enumerate(tokens)],
            fontsize=8.5,
        )
        ax.set_yticks(
            np.arange(T) + 0.5,
            [f"{tok}  {t}" for t, tok in reversed(list(enumerate(tokens)))],
            fontsize=8.5,
        )
        ax.set_xlabel("key position s (token)", fontsize=9)
        ax.set_ylabel("query position t (token)", fontsize=9)
        ax.set_title(name, fontsize=10, color=color)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[1].text(
        6.2,
        1.2,
        "query t = 3 is the 2nd 'A'.\nThe 1st 'A' is at 0,\nso the token to copy\nis at 0 + 1 = 1 ('B').",
        fontsize=8.5,
        va="center",
        ha="left",
    )
    fig.suptitle(
        "Each score gathers one entry per query row: no slice of a block, a diagonal of (t, s) pairs",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "induction_pattern")


# --------------------------------------------------------------------- 7. induction circuit
def induction_circuit():
    """The two-head circuit: a previous-token head writes 'my previous token was A', the induction head reads it."""
    fig, ax = canvas(24, 10.5)
    text(
        ax,
        (12, 10.2),
        "Two heads in two layers: the key at s is built from what an EARLIER head wrote there",
        size=11.5,
        weight="bold",
    )
    tokens = [("A", 2.0), ("B", 5.0), ("...", 9.5), ("A", 15.0), ("?", 19.0)]
    pos_names = ["s-1", "s", "", "t", "t+1"]
    for (tok, x), pname in zip(tokens, pos_names):
        if tok == "...":
            text(ax, (x, 1.3), "· · ·", size=14)
            continue
        box(ax, (x - 0.8, 0.6), 1.6, 1.4, tok, color="#FFFFFF", size=12, weight="bold")
        text(ax, (x, 0.2), pname, size=8.5, color="#555")
        ax.plot([x, x], [2.0, 8.6], color=QUERY, alpha=0.25, linewidth=3, zorder=0)
    # layer 1: previous-token head at s reads s-1
    text(ax, (0.2, 3.9), "layer 1", size=9, ha="left", color="#555")
    box(ax, (3.6, 3.3), 2.8, 1.2, "'prev = A'", color=KEY, size=9, text_color="white")
    arrow(ax, (2.2, 2.1), (3.7, 3.6), color=KEY, curve=-0.2)
    text(
        ax,
        (8.9, 3.9),
        "1. previous-token head at s\n   copies token s-1 into stream s",
        size=8.5,
        ha="left",
        color=KEY,
    )
    # layer 2: induction head
    text(ax, (0.2, 7.0), "layer 2", size=9, ha="left", color="#555")
    box(
        ax,
        (3.6, 6.4),
        2.8,
        1.2,
        "key: 'prev = A'",
        color=KEY,
        size=8.5,
        text_color="white",
    )
    box(
        ax,
        (13.6, 6.4),
        2.8,
        1.2,
        "query: 'I am A'",
        color=QUERY,
        size=8.5,
        text_color="white",
    )
    arrow(ax, (5.0, 4.5), (5.0, 6.4), color=KEY)
    arrow(
        ax,
        (13.6, 7.0),
        (6.4, 7.0),
        color=HIGHLIGHT,
        label="2. match: attend to s",
        label_offset=(0, 0.15),
    )
    box(
        ax,
        (3.6, 8.2),
        2.8,
        0.9,
        "value: 'B'",
        color=VALUE,
        size=8.5,
        text_color="white",
    )
    arrow(
        ax,
        (6.4, 8.65),
        (18.2, 8.65),
        color=VALUE,
        label="3. copy B to position t",
        label_offset=(0, 0.1),
    )
    box(
        ax, (17.8, 8.2), 2.6, 0.9, "predict B", color=OUTPUT, size=9, text_color="white"
    )
    text(
        ax,
        (10, 5.3),
        "K-composition: the key reads the output\nof an earlier head. One layer has no\nearlier head, so it cannot do this.",
        size=8.5,
        color="#444",
    )
    save(fig, NB, "induction_circuit")


# --------------------------------------------------------------------- 8. induction ablation and toy
def induction_results():
    """Remove the top-k induction heads vs k random heads; and the per-head scores of the toy models."""
    # From the output of the ablation cell and the toy-training cell.
    ks = [0, 1, 3, 5, 10]
    top = [0.82, 1.76, 3.27, 9.49, 10.90]
    rand = [0.82, 1.01, 0.80, 0.83, 1.08]
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 3.8), dpi=150, gridspec_kw={"width_ratios": [1, 1.2]}
    )
    ax = axes[0]
    ax.plot(ks, top, "o-", color=HIGHLIGHT, label="remove the top-k induction heads")
    ax.plot(ks, rand, "s-", color="#888", label="remove k random heads")
    ax.axhline(10.80, ls="--", color="#999")
    ax.set_ylim(0, 12.2)
    ax.text(
        10,
        11.0,
        "uniform guess ln 49,152 = 10.80",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555",
    )
    ax.set_xlabel("k (heads removed, out of 270)")
    ax.set_ylabel("loss on the 2nd copy (nats)")
    ax.set_title("SmolLM2: 5 heads carry almost all of the copying", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    ax = axes[1]
    groups = [
        ("1 block:\nblock 0", [0.1, 0.11, 0.11, 0.11], [0.05, 0.05, 0.05, 0.06]),
        ("2 blocks:\nblock 0", [0.03, 0.04, 0.01, 0.01], [0.1, 0.08, 0.52, 0.48]),
        ("2 blocks:\nblock 1", [0.85, 0.81, 0.83, 0.84], [0.05, 0.05, 0.04, 0.05]),
    ]
    width = 0.38
    for g, (name, ind, prev) in enumerate(groups):
        xs = g * 5 + np.arange(4)
        ax.bar(
            xs - width / 2,
            prev,
            width,
            color=QUERY,
            label="previous-token score" if g == 0 else None,
        )
        ax.bar(
            xs + width / 2,
            ind,
            width,
            color=HIGHLIGHT,
            label="induction score" if g == 0 else None,
        )
        ax.text(g * 5 + 1.5, -0.2, name, ha="center", va="top", fontsize=8.5)
    ax.set_xticks([])
    ax.set_ylim(0, 1)
    ax.set_ylabel("score per head (4 heads)")
    ax.set_title("Toy models: copy loss 2.99 (1 block) vs 0.40 (2 blocks)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "induction_results")


# --------------------------------------------------------------------- 9. probe accuracies
def probe_accuracy():
    """Held-out-adjective accuracy, control task, and mean difference, per index."""
    # From the output of the cell "a probe can learn the task by itself".
    idx = list(range(0, 21, 2))
    held = [50.0, 89.5, 92.5, 94.5, 92.5, 100.0, 100.0, 97.0, 93.5, 95.5, 94.5]
    control = [52.5, 76.9, 52.5, 53.8, 80.6, 91.3, 81.9, 66.9, 65.0, 61.3, 68.1]
    meandiff = [50.0, 70.0, 72.0, 72.0, 73.5, 83.5, 96.5, 96.0, 94.5, 97.0, 97.5]
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    ax.plot(
        idx, held, "o-", color=GOOD, label="probe, held-out adjectives (real labels)"
    )
    ax.plot(
        idx,
        control,
        "s--",
        color=HIGHLIGHT,
        label="probe, control task (random label per adjective)",
    )
    ax.plot(idx, meandiff, "^-", color=OUTPUT, label="mean difference, no training")
    ax.axhline(50, color="#999", ls=":")
    ax.text(0.3, 46.5, "chance", ha="left", fontsize=8, color="#555")
    ax.set_xlabel("index i of R")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(40, 103)
    ax.set_title(
        "A probe can score 91% on labels that mean nothing: test on words it never saw",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="lower right", framealpha=1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "probe_accuracy")


# --------------------------------------------------------------------- 10. activation patching
def patching_grid():
    """Clean run, corrupt run, and one cell of R copied from the first into the second."""
    fig, ax = canvas(27, 9.5)
    text(
        ax,
        (13.5, 9.2),
        "Denoising: run the corrupt prompt, but put back ONE clean vector R[i][:, pos]",
        size=11.5,
        weight="bold",
    )
    clean = ["The", " E", "iffel", " Tower", " is", " in", " the", " city", " of"]
    corrupt = ["The", " Col", "osse", "um", " is", " in", " the", " city", " of"]
    rows = 5  # drawn indices of R
    r_names = ["R[0]", "R[1]", "...", "R[i]", "..."]
    for k, (x0, toks, color, name) in enumerate(
        [
            (1.2, clean, VALUE, "clean run → ' Paris'"),
            (15.0, corrupt, KEY, "corrupt run → ' Rome'"),
        ]
    ):
        cells = [[color] * 9 for _ in range(rows)]
        if k == 1:
            cells[3][2] = VALUE
        matrix(ax, (x0, 2.0), rows, 9, cell_colors=cells, alpha=0.6 if k == 0 else 0.5)
        text(ax, (x0 + 4.5, 7.8), name, size=10.5, weight="bold", color=color)
        for j, tok in enumerate(toks):
            text(
                ax,
                (x0 + j + 0.5, 1.55),
                repr(tok)[1:-1],
                size=7,
                rotation=60,
                ha="right",
                va="top",
            )
        for r, rn in enumerate(r_names):
            text(
                ax,
                (x0 - 0.15, 2.0 + rows - 0.5 - r),
                rn,
                size=7.5,
                ha="right",
                color="#555",
            )
        text(
            ax,
            (x0 + 4.5, 7.25),
            "rows: index i of R   ·   columns: position",
            size=8,
            color="#555",
        )
    # copy arrow from clean (row 3, col 2) to corrupt (row 3, col 2)
    src = (1.2 + 2.5, 2.0 + rows - 0.5 - 3)
    dst = (15.0 + 2.5, 2.0 + rows - 0.5 - 3)
    ax.add_patch(
        plt.Rectangle(
            (1.2 + 2, 2.0 + rows - 1 - 3), 1, 1, fill=False, ec=HIGHLIGHT, lw=2
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (15.0 + 2, 2.0 + rows - 1 - 3), 1, 1, fill=False, ec=HIGHLIGHT, lw=2
        )
    )
    ax.annotate(
        "",
        xy=dst,
        xytext=src,
        arrowprops=dict(
            arrowstyle="-|>", color=HIGHLIGHT, lw=1.8, connectionstyle="arc3,rad=-0.3"
        ),
    )
    text(ax, (10.6, 6.0), "copy R_clean[i][:, 2]", size=9.5, color=HIGHLIGHT)
    text(
        ax,
        (13.5, 0.0),
        "The blocks after i see the patched vector.  "
        "Restored = (LD_patched − LD_corrupt) / (LD_clean − LD_corrupt):  1 = Paris is back, 0 = no effect",
        size=8.5,
        color="#444",
    )
    save(fig, NB, "patching_grid")


def patching_measured():
    """The measured restored fraction, every third index x position."""
    # From the output of the patching cell ("restored fraction, every third index").
    table = [
        [0.00, 0.26, 0.57, 0.17, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.04, 0.70, 0.16, 0.01, -0.01, -0.00, -0.00, 0.00],
        [0.00, 0.01, 0.71, 0.15, -0.01, 0.01, -0.00, 0.01, -0.00],
        [0.00, 0.01, 0.74, 0.15, -0.01, 0.02, -0.00, 0.02, -0.01],
        [0.00, -0.01, 0.86, 0.07, 0.01, 0.03, -0.00, 0.02, -0.02],
        [0.00, -0.01, 0.89, 0.08, 0.00, 0.03, 0.00, 0.02, -0.02],
        [0.00, -0.01, 0.90, 0.08, 0.00, 0.03, 0.00, 0.02, -0.00],
        [0.00, -0.01, 0.92, 0.09, 0.00, 0.01, -0.00, 0.01, 0.04],
        [0.00, -0.00, 0.00, -0.00, 0.00, 0.13, 0.01, 0.00, 0.91],
        [0.00, -0.00, 0.01, 0.00, 0.00, 0.13, 0.01, 0.00, 0.87],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00],
    ]
    data = np.array(table).T  # (positions, indices)
    labels = ["The", "E/Col", "iffel/osse", "Tower/um", "is", "in", "the", "city", "of"]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    im = ax.imshow(data, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    for p in range(data.shape[0]):
        for i in range(data.shape[1]):
            v = data[p, i]
            if abs(v) >= 0.05:
                ax.text(
                    i,
                    p,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if abs(v) > 0.6 else TEXT,
                )
    ax.set_xticks(range(11), [str(i) for i in range(0, 31, 3)])
    ax.set_yticks(range(9), labels, fontsize=8.5)
    ax.set_xlabel("index i of R (blocks passed)")
    ax.axvline(7.5, color=HIGHLIGHT, ls="--", lw=1.2)
    ax.text(
        7.55,
        -0.7,
        "between i = 21 and 24: the city moves to 'of'",
        fontsize=8.5,
        color=HIGHLIGHT,
        ha="center",
        va="bottom",
    )
    fig.colorbar(im, ax=ax, label="restored fraction")
    ax.set_title("Measured: where the patch restores ' Paris'", fontsize=10, pad=18)
    fig.tight_layout()
    save(fig, NB, "patching_measured")


# --------------------------------------------------------------------- 11. TopK ReLU worked example
def topk_relu_example():
    """topk, relu, scatter on a (2, 8) example with k = 3."""
    pre = np.array(
        [
            [0.8, -0.3, 2.1, 0.1, -1.5, 1.2, 0.4, -0.2],
            [-0.5, 0.3, -0.1, -2.0, 0.6, -0.8, -0.4, -1.0],
        ]
    )
    k = 3
    idx = np.argsort(-pre, axis=1)[:, :k]
    vals = np.take_along_axis(pre, idx, 1)
    kept = np.maximum(vals, 0)
    z = np.zeros_like(pre)
    np.put_along_axis(z, idx, kept, 1)
    fig, ax = canvas(31, 7.6)
    ax.set_ylim(-1.6, 7.6)
    text(
        ax,
        (15.5, 7.3),
        "ReLU(TopK(pre)) with k = 3: select, ReLU the kept values, scatter them back into zeros",
        size=11.5,
        weight="bold",
    )
    pre_colors = [
        [QUERY if j in idx[r] else MASKED for j in range(8)] for r in range(2)
    ]
    matrix(
        ax,
        (0.5, 3.0),
        2,
        8,
        values=[[f"{v:g}" for v in row] for row in pre],
        cell_colors=pre_colors,
        label="pre",
        shape="(N, n) = (2, 8)",
        fontsize=8,
    )
    arrow(ax, (8.8, 4.0), (10.4, 4.0), label="topk", label_offset=(0, 0.2))
    matrix(
        ax,
        (10.6, 3.0),
        2,
        3,
        values=[[f"{v:g}" for v in row] for row in vals],
        color=QUERY,
        label="values",
        shape="(N, k)",
        fontsize=8,
    )
    matrix(
        ax,
        (10.6, -0.4),
        2,
        3,
        values=[[int(v) for v in row] for row in idx],
        color=WEIGHT,
        shape="indices (N, k)",
        fontsize=8,
    )
    arrow(ax, (13.8, 4.0), (15.4, 4.0), label="relu", label_offset=(0, 0.2))
    kept_colors = [[QUERY if v > 0 else MASKED for v in row] for row in kept]
    matrix(
        ax,
        (15.6, 3.0),
        2,
        3,
        values=[[f"{v:g}" for v in row] for row in kept],
        cell_colors=kept_colors,
        label="kept",
        shape="(N, k)",
        fontsize=8,
    )
    arrow(ax, (18.8, 4.0), (21.4, 4.0), label="scatter", label_offset=(0, 0.2))
    arrow(
        ax,
        (13.8, 0.6),
        (21.4, 3.2),
        color=WEIGHT,
        label="into these columns",
        label_offset=(1.0, -0.9),
    )
    z_colors = [[OUTPUT if v > 0 else "white" for v in row] for row in z]
    matrix(
        ax,
        (21.6, 3.0),
        2,
        8,
        values=[[f"{v:g}" for v in row] for row in z],
        cell_colors=z_colors,
        label="z",
        shape="(N, n): ≤ k nonzero per row",
        fontsize=8,
    )
    for r in range(2):
        for j in range(8):
            ax.add_patch(
                plt.Rectangle(
                    (21.6 + j, 3.0 + 1 - r), 1, 1, fill=False, ec="#CCC", lw=0.6
                )
            )
    text(
        ax,
        (25.6, 1.6),
        "row 2: only 2 kept values are > 0,\nso this row has 2 active latents",
        size=8,
        color="#444",
    )
    save(fig, NB, "topk_relu_example")
    return z


# --------------------------------------------------------------------- 12. SAE data flow
def sae_flow():
    """x (d) → encoder (d, n) → TopK → z (n, sparse) → decoder (n, d) → x̂ (d)."""
    fig, ax = canvas(30, 9.5)
    text(
        ax,
        (15, 9.2),
        "A TopK SAE: a 4× wider, sparse code z, read back with one decoder row per feature",
        size=11.5,
        weight="bold",
    )
    y = 4.0
    matrix(ax, (0.5, y), 1, 3, color=QUERY, label="x − b_pre", shape="(d) = 576")
    symbol(ax, (4.2, y + 0.5), "@", 14)
    matrix(
        ax, (5.0, y - 1.0), 3, 6, color=WEIGHT, alpha=0.6, label="W_enc", shape="(d, n)"
    )
    arrow(
        ax,
        (11.3, y + 0.5),
        (12.4, y + 0.5),
        label="TopK, k = 32",
        label_offset=(0, 0.5),
    )
    active = {1, 4, 9}
    zc = [[OUTPUT if j in active else "white" for j in range(12)]]
    matrix(
        ax,
        (12.6, y),
        1,
        12,
        cell_colors=zc,
        label="z: 32 of 2,304 nonzero",
        shape="(n) = 2,304 = 4d",
    )
    for j in range(12):
        ax.add_patch(plt.Rectangle((12.6 + j, y), 1, 1, fill=False, ec="#CCC", lw=0.6))
    symbol(ax, (25.3, y + 0.5), "@", 14)
    matrix(
        ax,
        (26.0, y - 2.5),
        6,
        3,
        color=WEIGHT,
        alpha=0.6,
        label="W_dec",
        shape="(n, d)",
    )
    text(
        ax,
        (15, 1.6),
        "x̂ = z W_dec + b_pre  =  b_pre + Σ over the 32 active j of  z_j · (row j of W_dec)",
        size=10,
        color=TEXT,
    )
    text(
        ax,
        (15, 0.7),
        "row j of W_dec is the direction of feature j (norm 1); z_j says how much of it is present",
        size=9,
        color="#444",
    )
    save(fig, NB, "sae_flow")


# --------------------------------------------------------------------- 13. TopK vs L1
def sae_frontier():
    """The measured frontier, and the L1 shrinkage z* = c - lambda/2 of the deep dive."""
    # From the output of the cell "TopK gives a better trade-off than an L1 penalty".
    points = [
        ("TopK k = 32", 32.0, 0.233),
        ("TopK k = 16", 16.0, 0.264),
        ("ReLU λ = 2", 45.0, 0.350),
        ("ReLU λ = 4", 10.9, 0.633),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    ax = axes[0]
    for name, l0, nmse in points:
        is_topk = "TopK" in name
        ax.scatter(
            l0,
            nmse,
            s=60,
            marker="o" if is_topk else "s",
            color=GOOD if is_topk else HIGHLIGHT,
        )
        ax.annotate(
            name, (l0, nmse), xytext=(6, 4), textcoords="offset points", fontsize=8.5
        )
    ax.set_xscale("log")
    ax.set_xticks([10, 16, 32, 45], ["10", "16", "32", "45"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(8, 70)
    ax.set_ylim(0.15, 0.7)
    ax.set_xlabel("L0 (active latents per token)")
    ax.set_ylabel("normalized MSE (lower is better)")
    ax.set_title("Measured: TopK is lower AND further left", fontsize=10)
    ax = axes[1]
    c = np.linspace(0, 4, 200)
    ax.plot(c, c, color=GOOD, label="TopK (no penalty): z* = c")
    for lam, color in [(1.0, KEY), (2.0, HIGHLIGHT)]:
        ax.plot(
            c,
            np.maximum(c - lam / 2, 0),
            color=color,
            label=f"L1, λ = {lam:g}: z* = max(c − λ/2, 0)",
        )
    ax.set_xlabel("true activation c of the feature")
    ax.set_ylabel("fitted latent z*")
    ax.set_title("Why L1 shrinks: every active latent is too small by λ/2", fontsize=10)
    ax.legend(fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "sae_frontier")


# --------------------------------------------------------------------- 14. steering hook
def steering_hook():
    """What the steering hook adds: prefill (T positions, skip t = 0) and a decode step (1 position)."""
    fig, ax = canvas(26, 9.0)
    text(
        ax,
        (13, 8.7),
        "The steering hook adds c·v to the output of one block, at every position it should steer",
        size=11.5,
        weight="bold",
    )
    T, d = 6, 6
    cells = [[MASKED] * d] + [[OUTPUT] * d for _ in range(T - 1)]
    matrix(
        ax,
        (1.5, 1.2),
        T,
        d,
        cell_colors=cells,
        label="prefill: output of block ℓ",
        shape="(B, T, d), T = 6",
    )
    for t in range(T):
        text(ax, (1.2, 1.2 + T - 0.5 - t), f"t = {t}", size=8, ha="right", color="#555")
    text(
        ax,
        (8.0, 6.7),
        "t = 0: unchanged\n(the huge first-token vector)",
        size=8.5,
        ha="left",
        color="#555",
    )
    text(ax, (8.0, 3.7), "t ≥ start = 1:\n x_t + c·v", size=9, ha="left", color=OUTPUT)
    matrix(
        ax,
        (16.0, 4.0),
        1,
        d,
        color=OUTPUT,
        label="decode step with a KV cache",
        shape="(B, 1, d)",
    )
    text(ax, (15.7, 4.5), "t = 0", size=8, ha="right", color="#555")
    text(
        ax,
        (19.0, 2.3),
        "only ONE new position, at index 0 of the tensor:\nadd c·v to it, or no generated token is steered",
        size=8.5,
        color="#444",
    )
    matrix(ax, (16.0, 6.6), 1, d, color=VALUE, label=None)
    text(ax, (22.6, 7.1), "v = mean(+) − mean(−)", size=8.5, ha="left", color=VALUE)
    save(fig, NB, "steering_hook")


# --------------------------------------------------------------------- 15. steering results
def steering_results():
    """Hit rate vs side effect (KL) for the wedding vector; and the sentiment score vs c."""
    # From the outputs of the two steering cells.
    rows = [
        (4, 2, 1.27, 0, 1.42),
        (4, 4, 2.54, 17, 3.92),
        (12, 2, 0.38, 58, 0.70),
        (12, 4, 0.77, 42, 2.59),
        (20, 2, 0.31, 33, 0.59),
        (20, 4, 0.62, 17, 2.26),
    ]
    cs = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    score = [-1.19, -1.43, -0.87, 0.98, 2.56, 2.80, 2.50]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), dpi=150)
    ax = axes[0]
    colors = {4: KEY, 12: GOOD, 20: QUERY}
    for block in (4, 12, 20):
        pts = [r for r in rows if r[0] == block]
        ax.plot(
            [p[4] for p in pts],
            [p[3] for p in pts],
            "-",
            color=colors[block],
            alpha=0.5,
        )
        for b, c, rel, hit, kl in pts:
            ax.scatter(
                kl, hit, color=colors[block], s=50, marker="o" if c == 2 else "^"
            )
            ax.annotate(
                f"block {b}, c = {c}\n|cv|/|x| = {rel:.2f}",
                (kl, hit),
                xytext=(6, -4),
                textcoords="offset points",
                fontsize=7.5,
            )
    ax.scatter(0, 0, color="#888", s=50)
    ax.annotate(
        "no steering", (0, 0), xytext=(6, 2), textcoords="offset points", fontsize=7.5
    )
    ax.set_xlim(-0.2, 5.2)
    ax.set_ylim(-5, 70)
    ax.set_xlabel("side effect: KL on WikiText (nats)")
    ax.set_ylabel("wedding hit rate (%), 12 prompts")
    ax.set_title("Wedding vector: block 12, c = 2 is the sweet spot", fontsize=10)
    ax = axes[1]
    ax.plot(cs, score, "o-", color=OUTPUT)
    ax.axvline(0, color="#999", ls=":")
    ax.set_xlabel("c (fraction of the median stream norm)")
    ax.set_ylabel("log P(pos) − log P(neg)")
    ax.set_title(
        "Sentiment direction at block 12: monotone only for |c| ≤ 0.5", fontsize=10
    )
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "steering_results")


if __name__ == "__main__":
    residual_hooks()
    print("sum of the other 53 parts:", round(logit_attribution(), 3))
    stream_norms()
    logit_lens_shortcut()
    lens_measured()
    induction_pattern()
    induction_circuit()
    induction_results()
    probe_accuracy()
    patching_grid()
    patching_measured()
    print("topk example z:\n", topk_relu_example())
    sae_flow()
    sae_frontier()
    steering_hook()
    steering_results()
    print("saved the figures of notebook 24")
