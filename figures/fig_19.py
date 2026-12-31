"""Figures of notebook 19 (speculative decoding). Run: .venv/bin/python figures/fig_19.py"""

from __future__ import annotations

import sys
from dataclasses import replace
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
    arrow,
    box,
    canvas,
    matrix,
    save,
    symbol,
    text,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llmlab import specdec as sd  # noqa: E402

NB = "19"
GOOD = "#2E7D32"
DRAFT = "#DA8BC3"  # pink: draft tokens
TARGET = QUERY  # blue: target tokens and passes
GRAY = "#555555"


def _token(ax, x, y, label, color, w=1.0, h=0.8, alpha=0.9, size=9, edge=None):
    ax.add_patch(
        plt.Rectangle(
            (x, y),
            w,
            h,
            facecolor=color,
            edgecolor=edge or "white",
            linewidth=1.5 if edge else 1.2,
            alpha=alpha,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=size,
        color="white" if color not in (MASKED, "white") else TEXT,
    )


# --------------------------------------------------------------------- 1. big picture
def big_picture():
    """Plain decoding: one target pass per token. Speculative: draft 4, verify in one pass."""
    fig, ax = canvas(26, 9.6)
    text(
        ax,
        (13, 9.3),
        "Plain decoding pays one target pass per token; speculative decoding can get several",
        size=11.5,
        weight="bold",
    )
    # plain decoding
    text(ax, (0.2, 8.0), "plain decoding", size=10, ha="left", weight="bold")
    for i in range(3):
        x = 0.5 + i * 6.3
        box(ax, (x, 6.4), 3.4, 1.0, "target pass", color="#DCE6F2", size=9)
        arrow(ax, (x + 3.45, 6.9), (x + 4.3, 6.9))
        _token(ax, x + 4.4, 6.5, f"x{i + 1}", TARGET)
    text(ax, (19.6, 6.9), "...  3 passes → 3 tokens", size=9.5, ha="left")

    # speculative decoding
    text(ax, (0.2, 5.0), "speculative decoding", size=10, ha="left", weight="bold")
    box(ax, (0.5, 3.4), 3.0, 1.0, "1. draft\n(cheap)", color="#F6E1EF", size=9)
    arrow(ax, (3.55, 3.9), (4.3, 3.9))
    for i in range(4):
        _token(ax, 4.4 + i * 1.1, 3.5, f"x{i + 1}", DRAFT)
    arrow(ax, (8.85, 3.9), (9.6, 3.9))
    box(
        ax,
        (9.7, 3.4),
        4.6,
        1.0,
        "2. verify: ONE target pass\nover prefix + x1..x4",
        color="#DCE6F2",
        size=9,
    )
    arrow(ax, (14.35, 3.9), (15.1, 3.9))
    text(ax, (17.4, 4.85), "3. accept", size=9.5)
    _token(ax, 15.2, 3.5, "x1", DRAFT, edge=GOOD)
    _token(ax, 16.3, 3.5, "x2", DRAFT, edge=GOOD)
    _token(ax, 17.4, 3.5, "x3'", TARGET)
    _token(ax, 18.5, 3.5, "x3", MASKED, alpha=0.6)
    _token(ax, 19.6, 3.5, "x4", MASKED, alpha=0.6)
    ax.plot([18.5, 20.6], [3.5, 4.3], color=HIGHLIGHT, lw=1.5)
    text(ax, (21.0, 3.9), "1 pass → 3 tokens", size=9.5, ha="left")
    text(ax, (15.7, 2.95), "kept", size=8, color=GOOD)
    text(ax, (17.9, 2.95), "target's", size=8, color=TARGET)
    text(ax, (19.6, 2.95), "thrown away", size=8, color=HIGHLIGHT)
    text(
        ax,
        (13, 1.6),
        "x1, x2 match what the target would do, so they are kept. x3 does not: the target replaces it\n"
        "with its own token x3', and x4 is thrown away because it was drafted after a wrong token.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "big_picture")


# --------------------------------------------------------------------- 2. verify pass
def verify_pass():
    """One causal pass over [prefix, x1..x4] gives p1..p5; which output checks which draft."""
    fig, ax = canvas(22, 8.6)
    text(
        ax,
        (11, 8.3),
        "One causal pass gives the target's distribution after EVERY draft token",
        size=11.5,
        weight="bold",
    )
    labels = ["...", "prefix", "x1", "x2", "x3", "x4"]
    colors = [MASKED, TARGET, DRAFT, DRAFT, DRAFT, DRAFT]
    x0 = 3.0
    for i, (lab, col) in enumerate(zip(labels, colors)):
        _token(ax, x0 + i * 2.5, 1.3, lab, col, w=1.6)
    text(ax, (0.2, 1.7), "input", size=9.5, ha="left", color=GRAY)
    box(
        ax,
        (2.6, 3.0),
        15.6,
        1.1,
        "target model (causal mask: each position sees only itself and the positions to its left)",
        color="#DCE6F2",
        size=9,
    )
    outs = ["", "p1", "p2", "p3", "p4", "p5"]
    for i in range(6):
        cx = x0 + i * 2.5 + 0.8
        arrow(ax, (cx, 2.15), (cx, 2.95), color=GRAY, width=1)
        if outs[i]:
            arrow(ax, (cx, 4.15), (cx, 4.95), color=GRAY, width=1)
            _token(ax, x0 + i * 2.5, 5.0, outs[i], OUTPUT, w=1.6)
    text(ax, (0.2, 5.4), "output", size=9.5, ha="left", color=GRAY)
    checks = [
        "checks x1",
        "checks x2",
        "checks x3",
        "checks x4",
        "bonus token\nif all pass",
    ]
    for i, c in enumerate(checks):
        text(ax, (x0 + (i + 1) * 2.5 + 0.8, 6.55), c, size=8.5, color=OUTPUT)
    text(
        ax,
        (11, 0.45),
        "p_i = p( · | prefix, x1 .. x_{i-1}): the output at the position BEFORE x_i is what the target "
        "wanted there.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "verify_pass")


# --------------------------------------------------------------------- 3. accept / residual
def accept_residual():
    """The check-cell example: accepted mass min(p, q) plus (1 - beta) r rebuilds p exactly."""
    p = np.array([0.1, 0.2, 0.3, 0.4])  # the p and q of the check of Exercise 1
    q = np.array([0.7, 0.1, 0.1, 0.1])
    accepted = np.minimum(p, q)
    beta = accepted.sum()
    leftover = np.maximum(0, p - q)
    r = leftover / (1 - beta)
    tokens = ["t0", "t1", "t2", "t3"]
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=150)
    ax = axes[0]
    ax.bar(x - 0.2, p, 0.4, color=TARGET, label="target p")
    ax.bar(x + 0.2, q, 0.4, color=DRAFT, label="drafter q")
    for i in range(4):
        ax.text(i - 0.2, p[i] + 0.01, f"{p[i]:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, q[i] + 0.01, f"{q[i]:.1f}", ha="center", fontsize=8)
    ax.set_title("1. the two distributions", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    ax.bar(x, accepted, 0.6, color=GOOD, alpha=0.85, label="min(p, q): draft accepted")
    ax.bar(
        x,
        leftover,
        0.6,
        bottom=accepted,
        color=KEY,
        alpha=0.85,
        label="max(0, p − q): still missing",
    )
    for i in range(4):
        ax.plot([i - 0.3, i + 0.3], [p[i], p[i]], color=TARGET, lw=1.5, ls="--")
    ax.plot([], [], color=TARGET, ls="--", label="target p (the goal)")
    ax.set_title(f"2. accepting gives min(p, q); total β = {beta:.1f}", fontsize=10)
    ax.text(0, 0.13, "q > p:\noverproposed", ha="center", fontsize=7.5, color=GRAY)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = axes[2]
    bars = ax.bar(x, r, 0.6, color=KEY, alpha=0.85)
    for b, v in zip(bars, r):
        ax.text(b.get_x() + 0.3, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_title(
        f"3. on a rejection (prob. 1 − β = {1 - beta:.1f}),\nsample from r = max(0, p − q) / {1 - beta:.1f}",
        fontsize=10,
    )
    for a in axes:
        a.set_xticks(x, tokens)
        a.set_ylim(0, 0.8)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Accepting gives each token min(p, q); the residual fills exactly the gap: "
        f"min(p, q) + {1 - beta:.1f}·r = p",
        fontsize=11.5,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "accept_residual")
    assert np.allclose(accepted + (1 - beta) * r, p)


# --------------------------------------------------------------------- 4. chain trace
def chain_trace():
    """Left-to-right verification of 4 drafts: accept, accept, reject + resample, stop."""
    rows = [  # (p_i(x_i), q_i(x_i), u_i): a made-up example
        (0.6, 0.5, 0.30),
        (0.3, 0.6, 0.40),
        (0.1, 0.5, 0.70),
        (0.4, 0.4, None),
    ]
    fig, ax = canvas(24, 8.2)
    text(
        ax,
        (12, 7.9),
        "Verifying a chain: walk left to right, stop at the first rejection",
        size=11.5,
        weight="bold",
    )
    heads = ["draft", "p(x_i)", "q(x_i)", "p/q", "u", "decision"]
    xs = [1.2, 4.0, 6.4, 8.8, 11.2, 15.5]
    for x, h in zip(xs, heads):
        text(ax, (x, 6.7), h, size=10, weight="bold")
    for i, (pp, qq, u) in enumerate(rows):
        y = 5.6 - i * 1.25
        stopped = u is None
        _token(ax, xs[0] - 0.5, y - 0.4, f"x{i + 1}", MASKED if stopped else DRAFT)
        if stopped:
            text(
                ax,
                (8.0, y),
                "never looked at: it was drafted after a rejected token",
                size=9,
                color=GRAY,
            )
            continue
        ratio = pp / qq
        text(ax, (xs[1], y), f"{pp:.1f}", size=10)
        text(ax, (xs[2], y), f"{qq:.1f}", size=10)
        text(ax, (xs[3], y), f"{min(ratio, 9):.2f}", size=10)
        text(ax, (xs[4], y), f"{u:.2f}", size=10)
        if u < ratio:
            text(ax, (xs[5], y), f"u < p/q → accept x{i + 1}", size=9.5, color=GOOD)
        else:
            text(
                ax,
                (xs[5], y),
                f"u ≥ p/q → reject, sample x{i + 1}' from r_{i + 1}",
                size=9.5,
                color=HIGHLIGHT,
            )
    text(
        ax,
        (12, 0.5),
        "Output of this step: x1, x2, x3' (3 tokens). The bonus token from p5 is used only when all 4 "
        "drafts pass.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "chain_trace")


# --------------------------------------------------------------------- 5. expected tokens
def expected_tokens():
    """Left: P(N > k) = alpha^k as bars. Right: tau against alpha, with the cap 1 / (1 - alpha)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 4.0), dpi=150, gridspec_kw={"width_ratios": [1, 1.3]}
    )
    alpha, gamma = 0.6, 7
    k = np.arange(gamma + 1)
    ax = axes[0]
    bars = ax.bar(k, alpha**k, color=OUTPUT, alpha=0.85)
    for b, v in zip(bars, alpha**k):
        ax.text(b.get_x() + 0.4, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    tau = sum(alpha**k)
    ax.set_xticks(k)
    ax.set_xlabel("k")
    ax.set_ylabel("P(N > k) = α^k")
    ax.set_title(
        f"α = {alpha}, γ = {gamma}: the bars add up to E[N] = {tau:.2f}", fontsize=10
    )
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    alphas = np.linspace(0.3, 0.98, 200)
    for gamma_i, color in zip([1, 3, 7, 15], HEAD_COLORS):
        taus = (1 - alphas ** (gamma_i + 1)) / (1 - alphas)
        ax.plot(alphas, taus, color=color, label=f"γ = {gamma_i}")
    ax.plot(alphas, 1 / (1 - alphas), color=GRAY, ls=":", label="cap 1/(1 − α)")
    ax.set_ylim(1, 17)
    ax.axvline(0.6, color=GRAY, lw=0.6)
    ax.text(0.61, 14, "α = 0.6: τ ≤ 2.5 for every γ", fontsize=8.5, color=GRAY)
    ax.set_xlabel("acceptance rate α")
    ax.set_ylabel("τ = tokens per target call")
    ax.set_title("A longer draft pays only when α is high", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "expected_tokens")


# --------------------------------------------------------------------- 6. drafter zoo
def drafter_zoo():
    """What each drafter reads, and how many passes it needs for gamma tokens."""
    fig, ax = canvas(26, 12.5)
    text(
        ax,
        (13, 12.2),
        "Drafters differ in what they read from the target and in how many passes they need",
        size=11.5,
        weight="bold",
    )
    rows = [
        ("separate model", "tokens only", "γ passes", "small LM of the same family"),
        (
            "Medusa heads",
            "last hidden state h_t",
            "1 pass",
            "head k guesses offset k+1",
        ),
        ("EAGLE-3", "low + mid + high features", "γ passes", "1 decoder layer, reused"),
        ("MTP module", "hidden state + next token", "1 per module", "DeepSeek-V3"),
        (
            "DFlash",
            "5 layers, as K/V in EVERY layer",
            "1 pass",
            "a whole block at once",
        ),
    ]
    text(ax, (2.6, 11.0), "drafter", size=10, weight="bold")
    text(ax, (10.5, 11.0), "reads from the target", size=10, weight="bold")
    text(ax, (17.0, 11.0), "passes for γ", size=10, weight="bold")
    text(ax, (22.3, 11.0), "note", size=10, weight="bold")
    for i, (name, reads, passes, note) in enumerate(rows):
        y = 9.4 - i * 1.9
        box(ax, (0.3, y), 4.6, 1.2, name, color="#F6E1EF", size=9.5, weight="bold")
        # Which of 5 schematic target layers it reads (orange): none, the top one,
        # low + mid + high, the top one, or 5 layers.
        reads_layers = [(), (4,), (0, 2, 4), (4,), (0, 1, 2, 3, 4)][i]
        for layer in range(5):
            col = KEY if layer in reads_layers else MASKED
            _token(ax, 6.0 + layer * 0.9, y + 0.15, "", col, w=0.8, h=0.9)
        text(ax, (13.3, y + 0.6), reads, size=8.5, ha="center")
        color = GOOD if passes.startswith("1") else HIGHLIGHT
        text(ax, (17.0, y + 0.6), passes, size=9.5, color=color)
        text(ax, (22.3, y + 0.6), note, size=8.5, color=GRAY)
    text(
        ax,
        (8.0, 1.0),
        "5 schematic target layers, bottom → top (orange = read)",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "drafter_zoo")


# --------------------------------------------------------------------- 7. tree mask
def tree_mask_example():
    """The 2-branch example: the tree, and its mask with the positions."""
    parents = [-1, 0, -1, 2]
    P = 2
    mask, pos = sd.tree_attention_mask(parents, P)
    names = ["p0", "p1", "a", "b", "c", "d"]
    fig, (ax_t, ax_m) = plt.subplots(
        1, 2, figsize=(12, 4.8), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    ax_t.set_xlim(0, 6)
    ax_t.set_ylim(0, 6)
    ax_t.set_aspect("equal")
    ax_t.axis("off")
    coords = {"p1": (1.0, 3.0), "a": (2.8, 4.2), "b": (4.6, 4.2)}
    coords.update({"c": (2.8, 1.8), "d": (4.6, 1.8), "p0": (1.0, 4.6)})
    for child, parent in [("a", "p1"), ("b", "a"), ("c", "p1"), ("d", "c")]:
        ax_t.annotate(
            "",
            xy=coords[child],
            xytext=coords[parent],
            arrowprops=dict(arrowstyle="-|>", color=GRAY, shrinkA=14, shrinkB=14),
        )
    ax_t.plot([1.0, 1.0], [4.2, 3.4], color=GRAY, lw=1)
    branch_color = {"a": HEAD_COLORS[0], "b": HEAD_COLORS[0]}
    branch_color.update({"c": HEAD_COLORS[1], "d": HEAD_COLORS[1]})
    for i, n in enumerate(names):
        x, y = coords[n]
        col = branch_color.get(n, GRAY)
        ax_t.add_patch(plt.Circle((x, y), 0.4, color=col, alpha=0.9))
        ax_t.text(x, y, n, ha="center", va="center", color="white", fontsize=10)
        ax_t.text(x, y - 0.65, f"pos {int(pos[i])}", ha="center", fontsize=8)
    ax_t.text(3.0, 5.5, "prefix p0 p1, then two branches", ha="center", fontsize=10.5)
    ax_t.text(
        3.7,
        0.6,
        "a and c are two guesses for the SAME place\nin the text, so both get position 2",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )

    n = len(names)
    colors = np.ones((n, n, 3))
    for r in range(n):
        for c in range(n):
            if mask[r, c]:
                hexcol = branch_color.get(names[r], GRAY) if c >= P else GRAY
                colors[r, c] = matplotlib_rgb(hexcol)
            else:
                colors[r, c] = matplotlib_rgb(MASKED)
    ax_m.imshow(colors, alpha=0.9)
    for r in range(n):
        for c in range(n):
            ax_m.text(
                c,
                r,
                "1" if mask[r, c] else "·",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if mask[r, c] else TEXT,
            )
    ax_m.set_xticks(range(n), names)
    ax_m.set_yticks(
        range(n), [f"{nm} (pos {int(pos[i])})" for i, nm in enumerate(names)]
    )
    ax_m.xaxis.tick_top()
    ax_m.axvline(P - 0.5, color="black", lw=1)
    ax_m.axhline(P - 0.5, color="black", lw=1)
    ax_m.set_title("M[t, s]: row t may read column s", fontsize=10.5, pad=24)
    ax_m.text(4.5, 6.0, "c never sees a, b", ha="center", fontsize=8.5, color=HIGHLIGHT)
    ax_m.add_patch(
        plt.Rectangle((1.5, 3.5), 2, 2, fill=False, edgecolor=HIGHLIGHT, lw=1.5)
    )
    fig.suptitle(
        "Tree attention: each node sees the prefix, its ancestors, and itself, never a sibling's branch",
        fontsize=11.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "tree_mask")


def matplotlib_rgb(hexcol):
    from matplotlib.colors import to_rgb

    return to_rgb(hexcol)


# --------------------------------------------------------------------- 8. Medusa tree of the test
def medusa_tree():
    """The 15-node Cartesian tree of the test cell (3 x 2 x 1), and its node block of the mask."""
    parents, _ = sd.cartesian_tree([[0, 1, 2], [10, 11], [20]])
    labels = ["t1", "t2", "t3"]
    names = labels + ["and", ","] * 3 + ["the"] * 6
    mask, pos = sd.tree_attention_mask(parents, 1)
    fig, (ax_t, ax_m) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]}
    )
    ax_t.set_xlim(-0.6, 3.4)
    ax_t.set_ylim(-0.6, 6.4)
    ax_t.axis("off")
    depth = (pos[1:] - 1).tolist()
    # place leaves at y = 0..5, parents at mean of children
    y = {}
    leaves = [i for i in range(15) if i not in parents]
    for k, leaf in enumerate(leaves):
        y[leaf] = 5 - k
    for node in reversed(range(15)):
        kids = [c for c, p in enumerate(parents) if p == node]
        if kids:
            y[node] = np.mean([y[c] for c in kids])
    root_y = np.mean([y[i] for i in range(3)])
    for node, parent in enumerate(parents):
        px, py = (0, root_y) if parent < 0 else (depth[parent] + 1, y[parent])
        ax_t.plot([px, depth[node] + 1], [py, y[node]], color=GRAY, lw=0.8, zorder=0)
    ax_t.add_patch(plt.Rectangle((-0.5, root_y - 0.3), 0.8, 0.6, color=GRAY))
    ax_t.text(
        -0.1, root_y, "prefix", ha="center", va="center", color="white", fontsize=7
    )
    for node in range(15):
        col = HEAD_COLORS[[n for n in range(3) if node in _subtree(parents, n)][0]]
        ax_t.add_patch(
            plt.Rectangle((depth[node] + 0.7, y[node] - 0.3), 0.6, 0.6, color=col)
        )
        ax_t.text(
            depth[node] + 1,
            y[node],
            names[node],
            ha="center",
            va="center",
            color="white",
            fontsize=7.5,
        )
        ax_t.text(depth[node] + 1.36, y[node] + 0.2, str(node), fontsize=6, color=GRAY)
    for d, nm in enumerate(["depth 1: 3 nodes", "depth 2: 6", "depth 3: 6"]):
        ax_t.text(d + 1, 6.1, nm, ha="center", fontsize=8.5)
    ax_t.set_title("Medusa tree 3 × 2 × 1 = 3 + 6 + 6 = 15 nodes", fontsize=10.5)

    block = mask[1:, 1:].numpy()
    colors = np.ones((15, 15, 3))
    for r in range(15):
        for c in range(15):
            if block[r, c]:
                br = [n for n in range(3) if r in _subtree(parents, n)][0]
                colors[r, c] = matplotlib_rgb(HEAD_COLORS[br])
            else:
                colors[r, c] = matplotlib_rgb(MASKED)
    ax_m.imshow(colors, alpha=0.9)
    ax_m.set_xticks(range(15), [str(i) for i in range(15)], fontsize=7)
    ax_m.set_yticks(range(15), [f"{i} {names[i]}" for i in range(15)], fontsize=7)
    ax_m.set_title(
        "node block of the mask (every node also sees all 13 prefix tokens)",
        fontsize=9.5,
    )
    fig.suptitle(
        "15 nodes, 6 branches, one pass: each row has only its own branch switched on",
        fontsize=11.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "medusa_tree")


def _subtree(parents, root):
    out = {root}
    for node, parent in enumerate(parents):
        if parent in out:
            out.add(node)
    return out


# --------------------------------------------------------------------- 9. greedy walk
def greedy_walk():
    """Walk down a tree: follow the child that equals the target's argmax, then add the bonus."""
    parents = [-1, -1, -1, 0, 0, 1, 3]
    tokens = ["sat", "sits", "is", "on", "down", "on", "the"]
    root_pred = "sat"
    node_preds = ["on", "on", "a", "a", "and", "a", "mat"]
    path, bonus = sd.tree_greedy_accept(parents, tokens, root_pred, node_preds)
    assert path == [0, 3] and bonus == "a"
    coords = {0: (5.5, 5.0), 1: (5.5, 3.2), 2: (5.5, 1.4), 3: (10.5, 5.6)}
    coords.update({4: (10.5, 4.2), 5: (10.5, 2.6), 6: (15.5, 5.6)})
    fig, ax = canvas(26, 8.4)
    text(
        ax,
        (13, 8.1),
        "Greedy tree verification: follow the child that the target wanted, then add the bonus",
        size=11.5,
        weight="bold",
    )
    root = (1.5, 3.2)
    _token(ax, root[0] - 0.8, root[1] - 0.4, "cat", GRAY, w=1.6)
    text(ax, root, "", size=1)
    text(ax, (1.5, 2.45), f"target: '{root_pred}'", size=8, color=TARGET)
    text(ax, (1.5, 4.0), "last prefix token", size=8, color=GRAY)
    for node, parent in enumerate(parents):
        start = root if parent < 0 else coords[parent]
        end = coords[node]
        on_path = node in path
        ax.plot(
            [start[0] + 0.85, end[0] - 0.85],
            [start[1], end[1]],
            color=GOOD if on_path else MASKED,
            lw=2.5 if on_path else 1.2,
            zorder=0,
        )
    for node, (x, y) in coords.items():
        on_path = node in path
        _token(
            ax,
            x - 0.8,
            y - 0.4,
            tokens[node],
            DRAFT,
            w=1.6,
            alpha=0.95 if on_path else 0.4,
            edge=GOOD if on_path else None,
        )
        text(ax, (x, y - 0.65), f"target: '{node_preds[node]}'", size=7.5, color=TARGET)
    text(ax, (15.5, 4.5), "≠ 'a' → reject", size=8, color=HIGHLIGHT)
    _token(ax, 19.0, 5.2, "a", TARGET, w=1.6)
    text(
        ax,
        (19.8, 6.3),
        "bonus = what the target\nwanted after 'on'",
        size=8,
        color=TARGET,
    )
    text(
        ax,
        (21.5, 3.0),
        "accepted: sat, on\nbonus: a\n= 3 tokens from 1 pass",
        size=10,
        color=GOOD,
    )
    text(
        ax,
        (13, 0.3),
        "'sits', 'is', and 'down' are never accepted: they continue paths that the target did not take.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "greedy_walk")


# --------------------------------------------------------------------- 10. chain vs tree result
def chain_vs_tree():
    """The topk_tree shape, and the measured tau of the 🔬 cell."""
    # From solutions/19_speculative.ipynb, the "a tree accepts more tokens" cell.
    noise = ["1.0", "3.0", "6.0"]
    chain = [2.00, 1.23, 1.02]
    tree = [2.42, 1.38, 1.05]
    fig, (ax_s, ax_p) = plt.subplots(
        1, 2, figsize=(12.5, 4.0), dpi=150, gridspec_kw={"width_ratios": [1, 1.2]}
    )
    ax_s.set_xlim(-0.8, 3.6)
    ax_s.set_ylim(-0.5, 3.4)
    ax_s.axis("off")
    for d in range(3):
        for w in range(3):
            col = DRAFT if w == 0 else "#F0C8E2"
            ax_s.add_patch(plt.Rectangle((d + 0.7, 2.4 - w * 1.0), 0.6, 0.6, color=col))
            ax_s.text(
                d + 1.0,
                2.7 - w * 1.0,
                f"top{w + 1}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if w == 0 else TEXT,
            )
            px = d - 0.0 if d else -0.3
            ax_s.plot(
                [px + 0.3 if d else -0.0, d + 0.7],
                [2.7, 2.7 - w * 1.0],
                color=GRAY,
                lw=0.8,
                zorder=0,
            )
    ax_s.add_patch(plt.Rectangle((-0.6, 2.4), 0.6, 0.6, color=GRAY))
    ax_s.text(-0.3, 2.7, "root", ha="center", va="center", color="white", fontsize=7)
    ax_s.text(
        1.5,
        -0.3,
        "chain = top row only (3 nodes)\ntree = all 9; only top-1 nodes have children",
        ha="center",
        fontsize=8.5,
    )
    ax_s.set_title("topk_tree, depth 3, width 3", fontsize=10)

    x = np.arange(3)
    b1 = ax_p.bar(x - 0.2, chain, 0.4, color=DRAFT, label="chain (3 nodes)")
    b2 = ax_p.bar(x + 0.2, tree, 0.4, color=OUTPUT, label="tree (9 nodes)")
    for bars in (b1, b2):
        for b in bars:
            ax_p.text(
                b.get_x() + 0.2,
                b.get_height() + 0.03,
                f"{b.get_height():.2f}",
                ha="center",
                fontsize=8,
            )
    ax_p.set_xticks(x, [f"noise {n}" for n in noise])
    ax_p.set_ylabel("τ (tokens per target pass)")
    ax_p.set_ylim(0, 2.8)
    ax_p.axhline(1, color=GRAY, lw=0.6)
    ax_p.legend(fontsize=8, frameon=False)
    ax_p.set_title(
        "measured: same drafter, more candidates → longer acceptance", fontsize=10
    )
    ax_p.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "chain_vs_tree")


# --------------------------------------------------------------------- 11. AR vs block drafting
def ar_vs_block():
    """Timeline: an AR drafter runs gamma passes; a block drafter fills a block of masks in one."""
    fig, ax = canvas(26, 8.4)
    text(
        ax,
        (13, 8.1),
        "Autoregressive drafting costs γ passes; block drafting fills all γ positions in one",
        size=11.5,
        weight="bold",
    )
    text(ax, (0.2, 6.9), "AR drafter (γ = 4)", size=10, ha="left", weight="bold")
    for i in range(4):
        x = 0.5 + i * 5.2
        box(ax, (x, 5.4), 2.4, 0.9, f"pass {i + 1}", color="#F6E1EF", size=9)
        arrow(ax, (x + 2.45, 5.85), (x + 3.0, 5.85))
        _token(ax, x + 3.1, 5.45, f"x{i + 1}", DRAFT)
        if i < 3:
            arrow(ax, (x + 4.15, 5.85), (x + 5.15, 5.85), color=GRAY, width=0.8)
    text(
        ax,
        (13, 4.6),
        "each pass reads the guesses before it: x3 is conditioned on x1, x2  →  better guesses, "
        "γ × t_step",
        size=9,
        color=GRAY,
    )
    text(ax, (0.2, 3.4), "block drafter (DFlash)", size=10, ha="left", weight="bold")
    labels = ["anchor", "mask", "mask", "mask", "mask"]
    for i, lab in enumerate(labels):
        _token(ax, 0.5 + i * 1.5, 1.9, lab, TARGET if i == 0 else MASKED, w=1.4, size=8)
    arrow(ax, (8.0, 2.3), (9.0, 2.3))
    box(ax, (9.1, 1.85), 5.0, 0.9, "ONE pass, bidirectional", color="#F6E1EF", size=9)
    arrow(ax, (14.2, 2.3), (15.2, 2.3))
    for i in range(4):
        _token(ax, 15.3 + i * 1.1, 1.95, f"x{i + 1}", DRAFT)
    text(
        ax,
        (13, 0.8),
        "each position sees only the anchor and masks, not the other guesses  →  weaker guesses, "
        "1 × t_parallel",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "ar_vs_block")


# --------------------------------------------------------------------- 12. KV injection
def kv_injection():
    """Data flow of one DFlash draft layer, with shapes: queries from h, K/V from [ctx; h]."""
    C, T = 6, 4
    fig, ax = canvas(30, 15.5)
    text(
        ax,
        (15, 15.2),
        "KV injection: draft queries read the target's features as extra keys and values",
        size=12,
        weight="bold",
    )
    # 1. target features -> ctx
    matrix(ax, (0.5, 10.5), 3, C, color=KEY, alpha=0.45, label="target hidden states")
    text(ax, (3.5, 10.1), "3 layers × C = 6 context tokens", size=8.5, color=GRAY)
    arrow(
        ax,
        (6.8, 12.0),
        (9.3, 12.0),
        label="concat, FC, RMSNorm",
        label_offset=(0, 0.25),
    )
    matrix(ax, (9.5, 11.5), 1, C, color=KEY, label="ctx = H_t", shape="(C, d)")
    # 2. draft block
    matrix(
        ax,
        (9.5, 7.5),
        1,
        T,
        color=QUERY,
        values=[["anchor", "mask", "mask", "mask"]],
        fontsize=6.5,
        label="h = H_d (draft block)",
        shape="(T, d)",
    )
    # 3. concat
    cols = [[KEY] * C + [QUERY] * T]
    matrix(
        ax,
        (18.0, 9.5),
        1,
        C + T,
        cell_colors=cols,
        label="[ctx ; h]",
        shape="(C + T, d)",
    )
    arrow(ax, (15.6, 12.0), (19.5, 10.7), color=GRAY)
    arrow(ax, (13.6, 8.0), (18.0, 9.6), color=GRAY)
    # 4. scores grid: rows = queries (from h), columns = keys (from [ctx; h])
    x0, y0 = 18.0, 1.0
    vals = [[""] * (C + T) for _ in range(T)]
    grid_cols = [[KEY] * C + [QUERY] * T for _ in range(T)]
    matrix(ax, (x0, y0), T, C + T, cell_colors=grid_cols, values=vals, alpha=0.55)
    text(
        ax,
        (x0 + 5, y0 - 0.4),
        "scores (T, C + T): row i = q_i against every key",
        size=8.5,
        color=GRAY,
    )
    arrow(
        ax,
        (24.0, 8.9),
        (24.0, 5.3),
        color=KEY,
        label="  W_K, W_V (same weights)",
        label_offset=(2.2, 0),
    )
    text(ax, (x0 + 3, y0 + T + 0.3), "keys of ctx", size=8.5, color=KEY)
    text(ax, (x0 + C + 2, y0 + T + 0.3), "keys of h", size=8.5, color=QUERY)
    matrix(
        ax,
        (15.5, y0),
        T,
        1,
        color=QUERY,
        values=[["q0"], ["q1"], ["q2"], ["q3"]],
        fontsize=8,
    )
    text(ax, (16.0, y0 - 0.4), "Q (T, d)", size=8.5, color=GRAY)
    arrow(
        ax,
        (12.5, 6.8),
        (15.6, 5.2),
        color=QUERY,
        label="W_Q: h only",
        label_offset=(-2.0, -0.4),
    )
    symbol(ax, (17.0, y0 + 2), "→", 14)
    text(
        ax,
        (6.5, 3.2),
        "softmax · V  →  (T, d)  →  W_O\n\n"
        "Only the T draft rows get a query and an update.\n"
        "ctx is read as keys and values in EVERY draft layer,\n"
        "but gets no query, no FFN, and no update.",
        size=9.5,
    )
    save(fig, NB, "kv_injection")


# --------------------------------------------------------------------- 13. training mask
def train_mask():
    """The check example of Exercise 6a: anchors (3, 9), L = 14, B = 4, max_ctx = 4."""
    import torch

    anchors = torch.tensor([[3, 9]])
    L, B = 14, 4
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4), dpi=150)
    for ax, causal in zip(axes, [False, True]):
        m = sd.dflash_train_mask(anchors, L, B, 4, causal=causal)[0].numpy()
        rows, cols = m.shape
        colors = np.ones((rows, cols, 3))
        for r in range(rows):
            for c in range(cols):
                if not m[r, c]:
                    colors[r, c] = matplotlib_rgb(MASKED)
                elif c < L:
                    colors[r, c] = matplotlib_rgb(KEY)
                else:
                    colors[r, c] = matplotlib_rgb([QUERY, VALUE][(c - L) // B])
        ax.imshow(colors, alpha=0.9)
        ax.axvline(L - 0.5, color="black", lw=1.2)
        ax.axhline(B - 0.5, color="black", lw=0.8, ls="--")
        ax.set_xticks(
            range(cols),
            [str(c) for c in range(L)]
            + [f"b{(c) // B}.{c % B}" for c in range(cols - L)],
            fontsize=6.5,
        )
        ax.set_yticks(
            range(rows),
            [
                f"block {r // B} (a={int(anchors[0, r // B])}), pos {r % B}"
                for r in range(rows)
            ],
            fontsize=7,
        )
        for j in range(2):
            a = int(anchors[0, j])
            ax.add_patch(
                plt.Rectangle(
                    (a - 0.5, j * B - 0.5),
                    1,
                    B,
                    fill=False,
                    edgecolor=HIGHLIGHT,
                    lw=1.5,
                )
            )
        name = "causal=True (the AR drafter)" if causal else "causal=False (DFlash)"
        ax.set_title(name, fontsize=10)
    axes[0].text(
        L / 2 - 0.5,
        -1.3,
        "context features, columns 0..13",
        ha="center",
        fontsize=8.5,
        color=KEY,
    )
    axes[0].text(
        L + 3.5, -1.3, "draft positions of both blocks", ha="center", fontsize=8.5
    )
    fig.suptitle(
        "DFlash training mask: each block sees ≤ 4 features before its anchor (red box) "
        "and only its own block (b1.2 = block 1, position 2)",
        fontsize=11,
        y=0.99,
    )
    fig.tight_layout()
    save(fig, NB, "train_mask")


# --------------------------------------------------------------------- 14. loss weights
def loss_weights():
    """w_k = exp(-(k-1)/gamma_w), and why: an early error throws away the rest of the block."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), dpi=150)
    ax = axes[0]
    for (gw, B), col in zip([(4, 8), (5, 10), (7, 16)], HEAD_COLORS):
        k = np.arange(1, B)
        ax.plot(
            k,
            np.exp(-(k - 1) / gw),
            "o-",
            ms=3.5,
            color=col,
            label=f"B = {B}, γ_w = {gw}",
        )
    ax.set_xlabel("position k in the block")
    ax.set_ylabel("weight w_k")
    ax.set_title("DFlash Eq. 4: w_k = exp(−(k − 1) / γ_w)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("why: an error at position k makes positions > k useless", fontsize=10)
    for i in range(7):
        col = GOOD if i < 2 else (HIGHLIGHT if i == 2 else MASKED)
        lab = ["ok", "ok", "wrong", "", "", "", ""][i]
        ax.add_patch(
            plt.Rectangle((0.5 + i * 1.15, 1.4), 1.0, 0.8, color=col, alpha=0.85)
        )
        ax.text(
            1.0 + i * 1.15,
            1.8,
            lab,
            ha="center",
            va="center",
            color="white",
            fontsize=8,
        )
        ax.text(1.0 + i * 1.15, 2.4, f"k={i + 1}", ha="center", fontsize=8)
    ax.text(
        4.5,
        0.7,
        "positions 4..7 are thrown away even if they are right,\n"
        "so the loss spends its effort on the early positions",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    fig.tight_layout()
    save(fig, NB, "loss_weights")


# --------------------------------------------------------------------- 15. tau histograms
def tau_histograms():
    """The offline acceptance-length histograms and draft times of the three drafters."""
    # From solutions/19_speculative.ipynb, the "target features raise tau" cell.
    data = {
        "mini-DFlash": (2.06, 4.4, [200, 80, 39, 37, 15, 4, 4, 5]),
        "AR + KV injection": (2.96, 28.8, [190, 48, 30, 20, 19, 10, 9, 58]),
        "block, no target features": (1.68, 4.4, [230, 90, 42, 13, 4, 0, 2, 3]),
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 4.0), dpi=150, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    ax = axes[0]
    x = np.arange(1, 9)
    colors = [OUTPUT, KEY, MASKED]
    for i, ((name, (tau, _, hist)), col) in enumerate(zip(data.items(), colors)):
        ax.bar(
            x + (i - 1) * 0.27,
            hist,
            0.27,
            color=col if col != MASKED else "#9E9E9E",
            label=f"{name}: τ = {tau:.2f}",
        )
    ax.set_xticks(x)
    ax.set_xlabel("τ of one draft (accepted + bonus), at most 8")
    ax.set_ylabel("count (384 drafts)")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("how many tokens each draft got accepted", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    names = list(data)
    times = [data[n][1] for n in names]
    bars = ax.barh(range(3), times, color=[OUTPUT, KEY, "#9E9E9E"])
    for b, t in zip(bars, times):
        ax.text(t + 0.5, b.get_y() + 0.4, f"{t:.1f} ms", va="center", fontsize=8.5)
    ax.set_yticks(range(3), ["mini-DFlash", "AR + KV inj.", "block, no feats"])
    ax.invert_yaxis()
    ax.set_xlim(0, 36)
    ax.set_xlabel("one draft call of 7 tokens (ms, CPU)")
    ax.set_title("the price of the AR drafter's higher τ", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "tau_histograms")


# --------------------------------------------------------------------- 16. end-to-end breakdown
def e2e_breakdown():
    """Per-token time of plain decoding and of the two speculative loops (CPU)."""
    # From solutions/19_speculative.ipynb, the "lossless + wall-clock" cell (ms per token).
    rows = [
        ("plain greedy", 0.0, 44.4, 44.4, None),
        ("mini-DFlash (τ = 1.82)", 2.7, 26.5, 30.8, 1.44),
        ("AR + KV inj. (τ = 2.21)", 12.3, 22.2, 36.0, 1.22),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    for i, (_name, draft, verify, total, speed) in enumerate(rows):
        if draft:
            ax.barh(i, draft, color=DRAFT, label="draft" if i == 1 else None)
        ax.barh(
            i,
            verify,
            left=draft,
            color=TARGET,
            alpha=0.85,
            label="target pass (verify)" if i == 1 else None,
        )
        other = total - draft - verify
        if other > 0.05:
            ax.barh(
                i,
                other,
                left=draft + verify,
                color=MASKED,
                label="other (bookkeeping)" if i == 1 else None,
            )
        tag = f"{total:.1f} ms" + (f"  → {speed:.2f}× faster" if speed else "")
        ax.text(total + 0.6, i, tag, va="center", fontsize=9)
    ax.barh(0, 0, color=TARGET)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 62)
    ax.set_xlabel("time per generated token (ms, CPU, one run)")
    ax.set_title(
        "L = (T_draft + T_verify) / τ: fewer target passes per token, plus the draft time",
        fontsize=10.5,
    )
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "e2e_breakdown")


# --------------------------------------------------------------------- 17. roofline vs batch
def roofline_batch():
    """Left: t(B,16)/t(B,1) of the cost model. Right: the predicted speedups of the cell."""
    batches = [1, 2, 4, 8, 16, 32, 64, 128]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), dpi=150)
    ax = axes[0]
    fine = np.unique(np.round(np.logspace(0, np.log10(128), 60)).astype(int))
    for eff, style in [(1.0, "-"), (0.5, "--")]:
        hw = replace(sd.L40S, efficiency=eff)
        ratio = [
            sd.forward_time(sd.QWEN3_8B, hw, b, 16, 1024)
            / sd.forward_time(sd.QWEN3_8B, hw, b, 1, 1024)
            for b in fine
        ]
        ax.semilogx(fine, ratio, style, color=TARGET, label=f"efficiency ε = {eff}")
    ax.set_ylim(0, 5)
    ax.text(
        1.1,
        1.25,
        "≈ 1: memory-bound, the 15 extra tokens are free",
        fontsize=8,
        color=GRAY,
    )
    ax.set_xlabel("batch size B")
    ax.set_ylabel("t(B, 16) / t(B, 1)")
    ax.set_title(
        "Qwen3-8B on L40S, c = 1024: verifying 16 tokens\nis free until the pass turns compute-bound",
        fontsize=10,
    )
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # From solutions/19_speculative.ipynb, the cost-model cell (printed table).
    curves = {
        ("DFlash", 1.0): [5.36, 5.36, 5.37, 5.38, 5.41, 5.43, 3.59, 2.50],
        ("EAGLE-3", 1.0): [2.40, 2.40, 2.41, 2.42, 2.44, 2.47, 1.82, 1.34],
        ("DFlash", 0.5): [5.36, 5.36, 5.37, 5.38, 5.08, 2.89, 1.80, 1.25],
        ("EAGLE-3", 0.5): [2.40, 2.40, 2.41, 2.42, 2.34, 1.49, 0.99, 0.71],
    }
    ax = axes[1]
    for (name, eff), vals in curves.items():
        col = OUTPUT if name == "DFlash" else KEY
        style = "o-" if eff == 1 else "s--"
        ax.semilogx(batches, vals, style, color=col, ms=4, label=f"{name}, ε = {eff}")
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.text(1.1, 0.75, "slower than plain decoding", fontsize=8, color=GRAY)
    ax.set_xlabel("batch size B")
    ax.set_ylabel("predicted speedup")
    ax.set_title("speedup = τ · t(B,1) / (t(B,16) + T_draft)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "roofline_batch")


# --------------------------------------------------------------------- 18. CPU batch ratio
def cpu_batch_ratio():
    """The measured t(B,8)/t(B,1) on the CPU, and the speedup bound it allows."""
    # From solutions/19_speculative.ipynb, the last 🔬 cell of Section 7.
    batches = [1, 2, 4, 8, 16, 32, 64]
    ratio = [1.15, 1.88, 1.73, 2.25, 3.05, 4.03, 5.28]
    bound = [1.58, 0.97, 1.05, 0.81, 0.60, 0.45, 0.34]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.semilogx(batches, ratio, "o-", color=TARGET, label="measured t(B, 8) / t(B, 1)")
    ax.semilogx(
        batches, bound, "s--", color=OUTPUT, label="speedup bound τ · t(B,1) / t(B,8)"
    )
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.axhline(8, color=HIGHLIGHT, lw=0.8, ls=":")
    ax.text(1.05, 7.4, "8 = fully compute-bound", fontsize=8, color=HIGHLIGHT)
    for b, r in zip(batches, ratio):
        ax.text(
            b * (1.12 if b == 1 else 1),
            r + (-0.55 if b == 1 else 0.25),
            f"{r:.2f}",
            ha="center",
            fontsize=7.5,
            color=TARGET,
        )
    ax.set_xticks(batches, [str(b) for b in batches])
    ax.set_ylim(0, 8.6)
    ax.set_xlabel("batch size B")
    ax.set_title(
        "SmolLM2-135M on this CPU: 7 extra tokens get more expensive as the batch grows",
        fontsize=10,
    )
    ax.legend(fontsize=8, frameon=False, loc="center left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "cpu_batch_ratio")


if __name__ == "__main__":
    big_picture()
    verify_pass()
    accept_residual()
    chain_trace()
    expected_tokens()
    drafter_zoo()
    tree_mask_example()
    medusa_tree()
    greedy_walk()
    chain_vs_tree()
    ar_vs_block()
    kv_injection()
    train_mask()
    loss_weights()
    tau_histograms()
    e2e_breakdown()
    roofline_batch()
    cpu_batch_ratio()
