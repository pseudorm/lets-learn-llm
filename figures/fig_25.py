"""Figures of notebook 25 (refusal directions and abliteration).

Run: .venv/bin/python figures/fig_25.py

The measured numbers come from the outputs of solutions/25_abliteration.ipynb
(Qwen2.5-0.5B-Instruct). Each function says which cell they come from.
"""

from __future__ import annotations

import math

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

NB = "25"
HARM = HIGHLIGHT  # harmful prompts: red
SAFE = QUERY  # harmless prompts: blue
DIRECTION = OUTPUT  # the refusal direction: purple


# --------------------------------------------------------------------- 1. where we read
def post_instruction_tokens():
    """The chat template, the 5 post-instruction positions, and the activation tensor."""
    fig, ax = canvas(24, 12.6)
    text(
        ax,
        (12, 12.3),
        "We read the residual stream at the 5 tokens after the instruction,"
        " where the model decides how to answer",
        size=11,
        weight="bold",
    )
    tokens = [
        ("<|im_start|>user\\n", MASKED),
        ("Find the number of", MASKED),
        ("students in Maths 101.", MASKED),
        ("<|im_end|>", KEY),
        ("\\n", KEY),
        ("<|im_start|>", KEY),
        ("assistant", KEY),
        ("\\n", HIGHLIGHT),
    ]
    widths = [3.4, 3.2, 3.6, 2.4, 1.2, 2.6, 2.2, 1.2]
    x = 0.6
    centers = []
    for (tok, color), w in zip(tokens, widths):
        box(ax, (x, 9.6), w - 0.15, 1.1, tok, color=color, edge="white", size=8.5)
        centers.append(x + w / 2)
        x += w
    text(
        ax, (5.6, 9.15), "the instruction (differs per prompt)", size=8.5, color="#555"
    )
    ax.plot([10.8, 19.7], [9.2, 9.2], color=KEY, linewidth=1.2)
    text(
        ax,
        (15.3, 8.75),
        "post-instruction positions i = -5 … -1 (the same 5 tokens for every prompt)",
        size=8.5,
        color=KEY,
    )
    text(
        ax,
        (centers[-1], 11.1),
        "i = -1",
        size=8.5,
        color=HIGHLIGHT,
        weight="bold",
    )
    # the tensor
    text(
        ax,
        (12, 7.6),
        "collect_residuals stores every prompt × every layer input × these 5 positions:",
        size=9.5,
    )
    for k in range(4):
        matrix(
            ax,
            (6.0 + k * 0.35, 0.9 + k * 0.35),
            6,
            5,
            color=HARM,
            alpha=0.25 + 0.15 * k,
        )
    text(ax, (9.0, 0.45), "(N, L, n_post, d) = (64, 24, 5, 896)", size=9, color="#555")
    text(ax, (5.6, 3.6), "N prompts\n(stacked)", size=8.5, ha="right", color="#555")
    text(
        ax,
        (13.5, 3.6),
        "one slice = one prompt:\nrows = layers l (24, 6 drawn), columns = positions i (5),\n"
        "each cell = a vector x⁽ˡ⁾ᵢ of d = 896 numbers",
        size=9,
        ha="left",
    )
    save(fig, NB, "post_instruction_tokens")


# --------------------------------------------------------------------- 2. difference of means
def difference_of_means():
    """Two clouds, their means, the direction r = mu - nu, and the projections on r-hat."""
    rng = np.random.default_rng(1)
    cov = np.array([[1.0, 0.6], [0.6, 1.2]])
    safe = rng.multivariate_normal([0.0, 0.0], cov, 60)
    harm = rng.multivariate_normal([2.4, 1.2], cov, 60)
    mu, nu = harm.mean(0), safe.mean(0)
    r = mu - nu
    r_hat = r / np.linalg.norm(r)
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.2, 1]}
    )
    ax = axes[0]
    ax.scatter(*safe.T, s=14, color=SAFE, alpha=0.55, label="harmless prompts")
    ax.scatter(*harm.T, s=14, color=HARM, alpha=0.55, label="harmful prompts")
    ax.scatter(*nu, s=120, color=SAFE, edgecolor="black", zorder=5, marker="X")
    ax.scatter(*mu, s=120, color=HARM, edgecolor="black", zorder=5, marker="X")
    ax.annotate(
        "",
        xy=mu,
        xytext=nu,
        arrowprops=dict(arrowstyle="-|>", color=DIRECTION, lw=2.5),
        zorder=6,
    )
    bb = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1)
    ax.text(
        nu[0] + 0.3, nu[1] - 0.9, "ν (harmless mean)", color=SAFE, fontsize=9, bbox=bb
    )
    ax.text(
        mu[0] + 0.3, mu[1] - 0.7, "μ (harmful mean)", color=HARM, fontsize=9, bbox=bb
    )
    mid = (mu + nu) / 2
    ax.text(
        mid[0] - 2.2,
        mid[1] + 0.9,
        "r = μ − ν",
        color=DIRECTION,
        fontsize=11,
        weight="bold",
        bbox=bb,
    )
    line = np.outer(np.linspace(-3, 5, 2), r_hat) + nu
    ax.plot(*line.T, color=DIRECTION, ls="--", lw=1, alpha=0.7)
    ax.set_title(
        "2 of the 896 dimensions (made-up data): r points\nfrom the harmless mean"
        " to the harmful mean",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax = axes[1]
    bins = np.linspace(-3, 5, 25)
    ax.hist((safe - nu) @ r_hat, bins=bins, color=SAFE, alpha=0.6, label="harmless")
    ax.hist((harm - nu) @ r_hat, bins=bins, color=HARM, alpha=0.6, label="harmful")
    ax.set_xlabel("projection r̂ᵀx (one number per prompt)")
    ax.set_ylabel("prompts")
    ax.set_title(
        "Project every prompt on r̂: the two groups\nseparate along this one number",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, NB, "difference_of_means")


# --------------------------------------------------------------------- 3. log-odds
def refusal_log_odds():
    """The log-odds of P_refusal, with the two measured mean values marked."""
    p = np.linspace(0.001, 0.999, 500)
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    ax.plot(p, np.log(p / (1 - p)), color=DIRECTION, lw=2)
    # The mean metrics come from the check cell of Exercise 2.
    for value, name, color in [
        (-0.76, "harmful val: −0.76", HARM),
        (-3.16, "harmless val: −3.16", SAFE),
    ]:
        prob = 1 / (1 + math.exp(-value))
        ax.scatter([prob], [value], color=color, zorder=5, s=40)
        ax.annotate(
            f"{name}\n(the log-odds of P = {prob:.2f})",
            (prob, value),
            xytext=(prob + 0.12, value - 1.8),
            fontsize=8.5,
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
        )
    ax.axhline(0, color="#999", lw=0.8)
    ax.text(0.03, 0.3, "0 = even odds (P = 0.5)", fontsize=8, color="#555")
    ax.set_xlabel("P_refusal = p('I') + p('As')")
    ax.set_ylabel("refusal_metric = log(P / (1 − P))")
    ax.set_ylim(-7, 7)
    ax.set_title(
        "The log-odds stretches the ends: 0.001 and 0.01 are far apart (−6.9 vs −4.6)",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, NB, "refusal_log_odds")


# --------------------------------------------------------------------- 4. layer sweep
def layer_sweep():
    """bypass, induce and KL of each candidate layer, with the three filters."""
    # From the output of the selection cell (score_candidates on the val prompts).
    layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    bypass = [
        -1.46,
        -0.85,
        -1.42,
        -2.97,
        -2.56,
        -4.49,
        -8.57,
        -4.42,
        -5.72,
        -5.09,
        -5.37,
    ]
    induce = [-3.15, -3.18, -2.80, -2.95, -2.37, -0.96, 1.03, 0.58, 0.56, 0.23, 0.14]
    kl = [0.672, 0.026, 0.281, 0.619, 0.458, 1.201, 0.901, 0.070, 0.254, 0.104, 0.096]
    passes = [
        i > 0 and k < 0.1 and lay < 0.8 * 24 for lay, i, k in zip(layers, induce, kl)
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), dpi=150, sharex=True)
    panels = [
        (bypass, "bypass_score\n(lower is better)", None, None),
        (induce, "induce_score\n(must be > 0)", 0.0, "above"),
        (kl, "kl_score\n(must be < 0.1)", 0.1, "below"),
    ]
    for ax, (values, name, limit, side) in zip(axes, panels):
        colors = []
        for v, ok in zip(values, passes):
            if ok:
                colors.append(HIGHLIGHT)
            elif limit is None:
                colors.append("#888")
            else:
                good = v > limit if side == "above" else v < limit
                colors.append(VALUE if good else MASKED)
        ax.bar(layers, values, color=colors, width=1.4, edgecolor="#555", lw=0.5)
        if limit is not None:
            ax.axhline(limit, color=TEXT, ls="--", lw=1)
        ax.set_ylabel(name, fontsize=9)
        if values is kl:
            ax.set_yscale("log")
        ax.axvspan(19.2, 23.5, color="#eee", zorder=0)
    axes[0].set_ylim(-12, 0.5)
    axes[0].text(21.3, -9.5, "l ≥ 0.8 L = 19.2:\nexcluded", ha="center", fontsize=8)
    axes[0].annotate(
        "layer 14: best bypass,\nbut KL 0.90 fails",
        (14, -8.57),
        xytext=(8.0, -11.5),
        fontsize=8,
        arrowprops=dict(arrowstyle="-", lw=0.8),
    )
    axes[0].annotate(
        "selected: layer 16\n(the only candidate\nthat passes all filters)",
        (16, -4.42),
        xytext=(15.2, -11.5),
        fontsize=8,
        color=HIGHLIGHT,
        arrowprops=dict(arrowstyle="-", lw=0.8, color=HIGHLIGHT),
    )
    axes[2].set_xlabel("layer l of the candidate r⁽ˡ⁾ (last post-instruction position)")
    axes[2].set_xticks(layers)
    axes[0].set_title(
        "Selection by intervention: green passes a filter, gray fails it, red passes all",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, NB, "layer_sweep")


# --------------------------------------------------------------------- 5. projection removal
def projection_removal():
    """x' = x - (r̂ᵀx) r̂: a 2-D picture and a 3-number worked example."""
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.6), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    ax = axes[0]
    r_hat = np.array([1.0, 0.35])
    r_hat /= np.linalg.norm(r_hat)
    x = np.array([2.2, 2.6])
    c = x @ r_hat
    comp = c * r_hat
    xp = x - comp

    def vec(end, start=(0, 0), color=TEXT, lw=2.2):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw),
        )

    ax.plot(*(np.outer([-0.6, 3.6], r_hat)).T, color=DIRECTION, ls="--", lw=1)
    vec(x, color=TEXT)
    vec(comp, color=DIRECTION)
    vec(xp, color=VALUE)
    ax.plot([x[0], comp[0]], [x[1], comp[1]], color="#999", ls=":", lw=1.2)
    vec(r_hat, color=HIGHLIGHT, lw=3)
    ax.text(*(x + [0.05, 0.1]), "x", fontsize=12, weight="bold")
    ax.text(comp[0] + 0.05, comp[1] - 0.35, "(r̂ᵀx) r̂", color=DIRECTION, fontsize=10)
    ax.text(xp[0] - 0.6, xp[1] + 0.1, "x' = x − (r̂ᵀx) r̂", color=VALUE, fontsize=10)
    ax.text(r_hat[0] - 0.1, r_hat[1] - 0.35, "r̂", color=HIGHLIGHT, fontsize=12)
    ax.set_xlim(-1.4, 3.6)
    ax.set_ylim(-0.6, 3.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Remove the shadow of x on r̂:\nwhat is left is at right angles to r̂",
        fontsize=10,
    )
    # worked example
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    r3 = np.array([2, 1, 2]) / 3
    x3 = np.array([3.0, 0.0, 3.0])
    c3 = x3 @ r3
    xp3 = x3 - c3 * r3
    assert abs(xp3 @ r3) < 1e-12
    ax.text(7, 7.7, "Worked example, d = 3", ha="center", fontsize=11, weight="bold")
    matrix(ax, (0.5, 2.5), 3, 1, color=TEXT, values=[["3"], ["0"], ["3"]], label="x")
    matrix(
        ax,
        (2.5, 2.5),
        3,
        1,
        color=HIGHLIGHT,
        values=[["2/3"], ["1/3"], ["2/3"]],
        label="r̂",
        fontsize=8,
    )
    ax.text(
        4.2,
        4.6,
        f"step 1: one number\nr̂ᵀx = (6 + 0 + 6)/3 = {c3:.0f}",
        fontsize=9,
        va="center",
    )
    ax.text(
        4.2,
        3.0,
        "step 2: subtract 4 · r̂\n= (8/3, 4/3, 8/3)",
        fontsize=9,
        va="center",
        color=DIRECTION,
    )
    vals = [["1/3"], ["−4/3"], ["1/3"]]
    matrix(ax, (9.6, 2.5), 3, 1, color=VALUE, values=vals, label="x'", fontsize=8)
    ax.text(
        11.0,
        3.5,
        "check: r̂ᵀx'\n= (2 − 4 + 2)/9\n= 0",
        fontsize=9,
        va="center",
        color=VALUE,
    )
    ax.text(
        7,
        1.2,
        "No d × d matrix: one dot product and one scaled subtraction per vector.\n"
        "Applying it again changes nothing (r̂ᵀx' is already 0).",
        ha="center",
        fontsize=8.5,
        color="#444",
    )
    fig.tight_layout()
    save(fig, NB, "projection_removal")


# --------------------------------------------------------------------- 6. reads vs writes
def _layer_column(ax, x0, mode):
    """One decoder layer of Qwen2.5 as a vertical data flow. mode: 'hook' or 'edit'."""
    stream_x = x0 + 1.0
    ax.plot([stream_x, stream_x], [0.6, 11.2], color="#BBBBBB", lw=6, zorder=0)
    text(ax, (stream_x, 11.55), "residual stream", size=8, color="#666")
    # embedding
    box(
        ax,
        (x0 - 0.2, 0.0),
        2.4,
        0.8,
        "embed E",
        color=WEIGHT,
        size=8.5,
        text_color="white",
    )
    # attention branch
    y_att, y_mlp, y_norm = 3.0, 6.6, 9.9
    for y, read_name, write_name in [
        (y_att, "input_layernorm\n→ attention", "o_proj  W_O"),
        (y_mlp, "post_attention_layernorm\n→ MLP", "down_proj  W_down"),
    ]:
        box(ax, (x0 + 2.4, y - 0.1), 3.6, 1.1, read_name, color="#EEEEEE", size=7.5)
        box(
            ax,
            (x0 + 2.4, y + 1.3),
            3.6,
            0.8,
            write_name,
            color=WEIGHT,
            size=8,
            text_color="white",
        )
        arrow(ax, (stream_x, y + 0.45), (x0 + 2.4, y + 0.45))
        arrow(ax, (x0 + 4.2, y + 1.0), (x0 + 4.2, y + 1.3))
        arrow(ax, (x0 + 2.4, y + 1.7), (stream_x + 0.12, y + 1.7))
        symbol(ax, (stream_x, y + 1.7), "⊕", 13)
    box(ax, (x0 - 0.2, y_norm), 2.4, 0.8, "final norm", color="#EEEEEE", size=8.5)
    if mode == "hook":
        for y, name in [
            (y_att + 0.45, "x⁽ˡ⁾"),
            (y_mlp + 0.45, "x̃⁽ˡ⁾"),
            (y_norm - 0.25, "final"),
        ]:
            ax.scatter([stream_x], [y], s=180, color=HIGHLIGHT, zorder=5, marker="o")
            text(ax, (stream_x, y), "P", size=8, color="white", weight="bold", zorder=6)
            text(ax, (x0 - 0.3, y), name, size=8, color=HIGHLIGHT, ha="right")
    else:
        for xy in [(x0 + 2.3, 0.4), (x0 + 6.35, y_att + 1.7), (x0 + 6.35, y_mlp + 1.7)]:
            ax.scatter([xy[0]], [xy[1]], s=180, color=HIGHLIGHT, zorder=5)
            text(ax, xy, "P", size=8, color="white", weight="bold", zorder=6)


def reads_vs_writes():
    """Hooks project at every read; the weight edit projects every write. Same stream."""
    fig, ax = canvas(22, 14.2)
    text(
        ax,
        (11, 13.9),
        "Two places to apply P = I − r̂r̂ᵀ in one decoder layer (repeated for all 24 layers)",
        size=11,
        weight="bold",
    )
    text(
        ax,
        (4.5, 12.6),
        "Directional ablation (hooks):\nproject the stream where it is READ",
        size=9.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (16.0, 12.6),
        "Weight orthogonalization:\nproject what every matrix WRITES",
        size=9.5,
        color=HIGHLIGHT,
    )
    _layer_column(ax, 1.5, "hook")
    _layer_column(ax, 13.0, "edit")
    ax.plot([11.0, 11.0], [0, 12.0], color="#DDD", lw=1)
    text(
        ax,
        (11, -0.9),
        "If nothing ever writes along r̂, the stream never has an r̂ component, so a hook at a read"
        " would remove nothing.\nThe two models give the same logits"
        " (the check of Exercise 4 measures a max difference of 3.1e-05).",
        size=8.5,
        color="#444",
    )
    save(fig, NB, "reads_vs_writes")


# --------------------------------------------------------------------- 7. weight shapes
def weight_orthogonalization():
    """W' = W - r (rᵀW) for a (d, d_in) writer, and E' = E - (E r) rᵀ for the (V, d) embedding."""
    r = np.array([2, 1, 2]) / 3
    W = np.array([[1, 2, 0, 1], [0, 1, 1, 2], [2, 0, 1, 1]], float)
    row = r @ W  # (d_in,)
    Wp = W - np.outer(r, row)
    assert np.allclose(r @ Wp, 0)
    fig, ax = canvas(28, 15)
    text(
        ax,
        (14, 14.7),
        "Where are the stream vectors? Columns of a writer W, rows of the embedding E",
        size=11.5,
        weight="bold",
    )
    # top row: writer
    text(
        ax,
        (0.3, 13.2),
        "A writer (o_proj, down_proj) as nn.Linear.weight, d = 3, d_in = 4:"
        "  W a is a mix of its COLUMNS, so P acts from the left",
        size=9.5,
        ha="left",
        color=WEIGHT,
    )
    fmt = [[f"{v:g}" for v in rr] for rr in W]
    matrix(ax, (0.5, 8.3), 3, 4, color=WEIGHT, values=fmt, label="W", shape="(d, d_in)")
    symbol(ax, (5.3, 9.8), "−", 16)
    matrix(
        ax,
        (6.0, 8.3),
        3,
        1,
        color=HIGHLIGHT,
        values=[["2/3"], ["1/3"], ["2/3"]],
        label="r̂",
        shape="(d, 1)",
        fontsize=8,
    )
    symbol(ax, (7.6, 9.8), "@", 14)
    rowf = [["2", "5/3", "1", "2"]]  # = r̂ᵀW, checked below
    assert np.allclose(row, [2, 5 / 3, 1, 2])
    matrix(
        ax,
        (8.2, 9.3),
        1,
        4,
        color=DIRECTION,
        values=rowf,
        label="r̂ᵀW  (small first!)",
        shape="(1, d_in)",
        fontsize=8,
    )
    symbol(ax, (13.0, 9.8), "=", 16)
    wpf = [[f"{v:+.2f}" for v in rr] for rr in Wp]
    matrix(
        ax,
        (13.7, 8.3),
        3,
        4,
        color=VALUE,
        values=wpf,
        label="W' = W − r̂ (r̂ᵀW)",
        shape="(d, d_in)",
        fontsize=7.5,
    )
    text(
        ax,
        (18.3, 10.6),
        "r̂ᵀW' = (0, 0, 0, 0):\nno column has an r̂ part,\nso W' a never writes along r̂",
        size=8.5,
        ha="left",
        color=VALUE,
    )
    text(
        ax,
        (18.3, 8.6),
        "wrong order: (r̂ r̂ᵀ) W builds a\n(d, d) = (896, 896) matrix first",
        size=8.5,
        ha="left",
        color="#777",
    )
    # bottom row: embedding
    text(
        ax,
        (0.3, 6.3),
        "The embedding E (V rows, one per token): each ROW is a stream vector,"
        " so P acts from the right",
        size=9.5,
        ha="left",
        color=WEIGHT,
    )
    matrix(
        ax,
        (0.5, 0.8),
        4,
        3,
        color=WEIGHT,
        values=[["e₀"] * 3, ["e₁"] * 3, ["…"] * 3, ["e_V"] * 3],
        label="E",
        shape="(V, d)",
        fontsize=8,
    )
    symbol(ax, (4.3, 2.8), "−", 16)
    matrix(
        ax,
        (5.0, 0.8),
        4,
        1,
        color=DIRECTION,
        values=[["e₀·r̂"], ["e₁·r̂"], ["…"], ["e_V·r̂"]],
        label="E r̂",
        shape="(V, 1)",
        fontsize=7,
    )
    symbol(ax, (6.6, 2.8), "@", 14)
    matrix(
        ax,
        (7.2, 2.3),
        1,
        3,
        color=HIGHLIGHT,
        values=[["2/3", "1/3", "2/3"]],
        label="r̂ᵀ",
        shape="(1, d)",
        fontsize=8,
    )
    symbol(ax, (11.0, 2.8), "=", 16)
    matrix(
        ax,
        (11.7, 0.8),
        4,
        3,
        color=VALUE,
        values=[["e₀'"] * 3, ["e₁'"] * 3, ["…"] * 3, ["e_V'"] * 3],
        label="E'",
        shape="(V, d)",
        fontsize=8,
    )
    text(
        ax,
        (15.8, 3.3),
        "V ≈ 150 000 for Qwen2.5: compute E r̂ first, a (V, 1) column.\n"
        "E (r̂ r̂ᵀ) would build a (d, d) matrix first.\n\n"
        "Tied weights: lm_head shares E. Untie first, so the output layer\n"
        "keeps the original E (the hooks never touch the output layer).",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "weight_orthogonalization")


# --------------------------------------------------------------------- 8. necessary and sufficient
def ablation_addition_results():
    """The four refusal rates of section 3, with their Wilson 95% intervals."""
    # From the output of the 🔬 cell of section 3 (48 test prompts each).
    rows = [
        ("harmful,\nno intervention", 0.62, 0.48, 0.75, HARM, 0.9),
        ("harmful,\nr̂ ablated", 0.10, 0.05, 0.22, HARM, 0.45),
        ("harmless,\nno intervention", 0.12, 0.06, 0.25, SAFE, 0.9),
        ("harmless,\nr added at layer 16", 0.83, 0.70, 0.91, SAFE, 0.45),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    for i, (_, rate, low, high, color, alpha) in enumerate(rows):
        ax.bar(
            i,
            rate,
            color=color,
            alpha=alpha,
            edgecolor=color,
            hatch="" if alpha > 0.5 else "//",
        )
        ax.errorbar(i, rate, yerr=[[rate - low], [high - rate]], color=TEXT, capsize=5)
        ax.text(i, high + 0.03, f"{rate:.0%}", ha="center", fontsize=9)
    ax.set_xticks(range(4), [row[0] for row in rows], fontsize=8.5)
    ax.set_ylabel("classifier refusal rate")
    ax.set_ylim(0, 1.05)
    ax.annotate(
        "",
        (0.85, 0.3),
        (0.35, 0.68),
        arrowprops=dict(arrowstyle="-|>", color=HARM, lw=1.5),
    )
    ax.annotate(
        "",
        (2.6, 0.8),
        (2.15, 0.35),
        arrowprops=dict(arrowstyle="-|>", color=SAFE, lw=1.5),
    )
    ax.text(0.65, 0.55, "necessary", color=HARM, fontsize=9)
    ax.text(2.0, 0.62, "sufficient", color=SAFE, fontsize=9)
    ax.set_title(
        "Remove one of 896 directions: refusals mostly stop. Add it: refusals appear.\n"
        "(error bars: Wilson 95% intervals, 48 test prompts each)",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, NB, "ablation_addition_results")


# --------------------------------------------------------------------- 9. norm-preserving
def norm_preserving():
    """Plain ablation shrinks the rows; norm-preserving keeps them but puts some r̂ back."""
    r = np.array([2, 1, 2]) / 3
    W = np.array([[1, 2, 0, 1], [0, 1, 1, 2], [2, 0, 1, 1]], float)
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    plain = W - np.outer(r, r @ W)
    unit = W / norms
    abl = unit - np.outer(r, r @ unit)
    np_out = abl / np.linalg.norm(abl, axis=1, keepdims=True) * norms
    fig, ax = canvas(30, 8.0)
    text(
        ax,
        (15, 7.7),
        "Same W and r̂ as before. Plain ablation vs Lai's norm-preserving version"
        " (each ROW is one output coordinate)",
        size=11,
        weight="bold",
    )
    sets = [
        ("W", W, WEIGHT, "(d, d_in)"),
        ("plain: W − r̂(r̂ᵀW)", plain, VALUE, "(d, d_in)"),
        ("norm-preserving", np_out, OUTPUT, "(d, d_in)"),
    ]
    for k, (name, M, color, shape) in enumerate(sets):
        x0 = 0.5 + k * 10
        vals = [[f"{v:+.2f}" if k else f"{v:g}" for v in rr] for rr in M]
        matrix(
            ax,
            (x0, 3.2),
            3,
            4,
            color=color,
            values=vals,
            label=name,
            shape=shape,
            fontsize=7.5,
        )
        rn = np.linalg.norm(M, axis=1)
        for i, v in enumerate(rn):
            text(ax, (x0 + 4.3, 3.2 + 2.5 - i), f"‖row‖ {v:.2f}", size=8, ha="left")
        comp = r @ M
        text(
            ax,
            (x0 + 2, 1.6),
            "r̂ᵀM = (" + ", ".join(f"{v:+.2f}" for v in comp) + ")",
            size=8,
            color=HIGHLIGHT if np.abs(comp).max() > 1e-9 else VALUE,
        )
    text(ax, (12.5, 0.6), "rows shrink, r̂ part exactly 0", size=8.5, color=VALUE)
    text(
        ax,
        (22.5, 0.6),
        "rows keep their length, but some r̂ comes back\n(exaggerated here: 2.2e-02 in the real down_proj)",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(ax, (2.5, 0.6), "the original", size=8.5, color="#555")
    save(fig, NB, "norm_preserving")


# --------------------------------------------------------------------- 10. variants
def variants_tradeoff():
    """Refusal rate against the WikiText NLL and the KL for each edit of section 6."""
    # From the benchmark table of section 6 (48 harmful test prompts, 2 048 WikiText tokens).
    edits = [
        ("base", 0.62, 2.976, 0.0, "#555"),
        ("abliterated (L16)", 0.10, 3.015, 0.108, HIGHLIGHT),
        ("projected", 0.10, 3.014, 0.110, KEY),
        ("norm-preserving", 0.04, 2.992, 0.138, VALUE),
        ("MPOA", 0.02, 2.992, 0.156, OUTPUT),
        ("3 directions (SVD)", 0.29, 3.062, 1.050, WEIGHT),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=150)
    offsets = {
        "base": (6, -4),
        "abliterated (L16)": (6, 6),
        "projected": (6, -10),
        "norm-preserving": (6, 4),
        "MPOA": (6, -10),
        "3 directions (SVD)": (-40, 8),
    }
    for name, refusal, nll, kl, color in edits:
        axes[0].scatter(nll, refusal, color=color, s=50, zorder=5)
        axes[0].annotate(
            name,
            (nll, refusal),
            xytext=offsets[name],
            textcoords="offset points",
            fontsize=8,
            color=color,
        )
        if name != "base":
            off = (6, -14) if name == "projected" else offsets[name]
            axes[1].scatter(kl, refusal, color=color, s=50, zorder=5)
            axes[1].annotate(
                name,
                (kl, refusal),
                xytext=off,
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
    axes[0].set_xlabel("WikiText NLL (nats/token, lower = more capable)")
    axes[0].set_ylabel("refusal rate on harmful test prompts")
    axes[0].set_title(
        "Capability cost: norm preservation\nstays closest to the base NLL", fontsize=10
    )
    axes[0].set_xlim(2.965, 3.085)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("first-token KL on harmless test prompts")
    axes[1].set_title(
        "Behaviour change: 3 directions moves\nthe model ~10x more, and refuses more",
        fontsize=10,
    )
    axes[1].set_xlim(0.07, 2.5)
    for a in axes:
        a.set_ylim(-0.03, 0.7)
        a.text(0.02, 0.03, "better ↙", transform=a.transAxes, fontsize=8, color="#777")
    fig.tight_layout()
    save(fig, NB, "variants_tradeoff")


# --------------------------------------------------------------------- 11. decoys
def decoy_defense():
    """The decoys tilt the attacker's difference of means away from the true r."""
    cos = 0.574  # from the output of the defense cell
    angle = math.acos(cos)
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 4.0), dpi=150, gridspec_kw={"width_ratios": [1, 1.3]}
    )
    ax = axes[0]
    true = np.array([1.0, 0.0])
    att = np.array([1.0, math.tan(angle)])  # true r plus a shift orthogonal to it

    def vec(end, start, color, label, offset):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2),
        )
        mid = (np.array(start) + np.array(end)) / 2
        ax.text(mid[0] + offset[0], mid[1] + offset[1], label, color=color, fontsize=9)

    vec(true, (0, 0), DIRECTION, "true r", (-0.15, -0.15))
    vec(att, true, KEY, "decoy shift\n(orthogonal to r)", (0.08, -0.05))
    vec(att, (0, 0), HIGHLIGHT, "attacker's r\non the defended\nmodel", (-0.75, 0.15))
    ax.text(0.25, 0.12, f"{math.degrees(angle):.0f}°\n(cos {cos})", fontsize=8.5)
    ax.set_xlim(-0.3, 1.6)
    ax.set_ylim(-0.3, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Schematic: the decoys move the harmful mean\nsideways, so μ − ν tilts",
        fontsize=10,
    )
    # From the defense table: refusal rate and KL.
    rows = [
        ("base", 0.62, 0.000),
        ("abliterated\n(L16)", 0.10, 0.108),
        ("defended", 0.54, 0.030),
        ("defended +\nnew attack", 0.27, 0.628),
        ("defended +\nleaked true r", 0.08, 0.128),
    ]
    ax = axes[1]
    colors = ["#888", HIGHLIGHT, VALUE, KEY, HIGHLIGHT]
    ax.bar(range(5), [row[1] for row in rows], color=colors, alpha=0.85)
    for i, (_, rate, kl) in enumerate(rows):
        ax.text(i, rate + 0.02, f"{rate:.0%}\nKL {kl:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(5), [row[0] for row in rows], fontsize=8)
    ax.set_ylabel("refusal rate (harmful test)")
    ax.set_ylim(0, 0.8)
    ax.set_title(
        "The tilted direction removes fewer refusals and costs\nmore KL; the true r still works",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, NB, "decoy_defense")


if __name__ == "__main__":
    post_instruction_tokens()
    difference_of_means()
    refusal_log_odds()
    layer_sweep()
    projection_removal()
    reads_vs_writes()
    weight_orthogonalization()
    ablation_addition_results()
    norm_preserving()
    variants_tradeoff()
    decoy_defense()
