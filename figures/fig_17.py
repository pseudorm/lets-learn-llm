"""Figures of notebook 17 (sampling and quantization). Run: .venv/bin/python figures/fig_17.py"""

from __future__ import annotations

import itertools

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

NB = "17"
KEPT = QUERY
GRAY = "#BBBBBB"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------- 1. the sampler pipeline
def sampler_pipeline():
    """The order of the sampler steps in vLLM, each one a change of the (V,) logits."""
    fig, ax = canvas(26, 5.2)
    steps = [
        ("logits z\n(V,)", "#EEEEEE"),
        ("logit bias,\npenalties\n(Section 2)", "#F3E3D3"),
        ("temperature\nz / τ", "#F3E3D3"),
        ("min-p", "#DCE6F2"),
        ("top-k,\ntop-p", "#DCE6F2"),
        ("softmax,\nrandom draw", "#E4DDF0"),
        ("one token", "#EEEEEE"),
    ]
    x = 0.3
    width, gap = 3.0, 0.75
    for i, (label, color) in enumerate(steps):
        box(ax, (x, 1.3), width, 2.2, label, color=color, size=9.5)
        if i < len(steps) - 1:
            arrow(ax, (x + width, 2.4), (x + width + gap, 2.4))
        x += width + gap
    text(
        ax,
        (13, 4.6),
        "The sampler of vLLM: every step is a (V,) → (V,) change of the logits",
        size=11.5,
        weight="bold",
    )
    text(ax, (9.8, 0.75), "change the size of the logits", size=8.5, color=KEY)
    text(ax, (17.3, 0.75), "set removed logits to −∞", size=8.5, color=QUERY)
    text(
        ax,
        (13, 0.2),
        "τ = 0 skips the draw: greedy takes the argmax",
        size=8.5,
        color="#555555",
    )
    save(fig, NB, "sampler_pipeline")


# ------------------------------------------------------------- 2. the three filters
PEAKED = [0.62, 0.12, 0.07, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01]
FLAT = [0.16, 0.14, 0.13, 0.12, 0.11, 0.10, 0.08, 0.07, 0.05, 0.04]


def _keep(probs, name):
    p = np.array(probs)
    if name == "top-k":
        return np.arange(len(p)) < 3
    if name == "top-p":
        before = np.cumsum(p) - p
        return before < 0.9 - 1e-12
    return p >= 0.1 * p.max()


def three_filters():
    """One peaked and one flat distribution, and which tokens each filter keeps."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), dpi=150, sharey="row")
    names = [
        ("top-k", "top-k, k = 3"),
        ("top-p", "top-p, p_top = 0.9"),
        ("min-p", "min-p, p_base = 0.1"),
    ]
    for row, (probs, row_name) in enumerate(
        [(PEAKED, "confident"), (FLAT, "uncertain")]
    ):
        p = np.array(probs)
        for col, (key, label) in enumerate(names):
            ax = axes[row, col]
            keep = _keep(p, key)
            ax.bar(
                range(10),
                p,
                color=[KEPT if k else MASKED for k in keep],
                edgecolor="white",
            )
            if key == "min-p":
                ax.axhline(0.1 * p.max(), color=HIGHLIGHT, linestyle="--", linewidth=1)
            if key == "top-p":
                kept_mass = p[keep].sum()
                ax.text(
                    9.4,
                    p.max() * 0.92,
                    f"kept mass {kept_mass:.2f}",
                    ha="right",
                    fontsize=8,
                    color=TEXT,
                )
            extra = (
                f"\nred line: 0.1 · p(1) = {0.1 * p.max():.3f}"
                if key == "min-p"
                else ""
            )
            ax.set_title(f"{label}: keeps {keep.sum()} of 10{extra}", fontsize=9.5)
            ax.set_xticks(range(10), [f"({i + 1})" for i in range(10)], fontsize=7)
            _clean(ax)
        axes[row, 0].set_ylabel(f"{row_name}\nprobability p")
    fig.suptitle(
        "The same three filters on a confident and an uncertain distribution "
        "(blue: kept, gray: set to −∞)",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "three_filters")


def top_p_steps():
    """The top-p mask: sort, mass before each token, compare, then scatter back."""
    probs = np.array([0.05, 0.40, 0.10, 0.30, 0.15])
    order = np.argsort(-probs, kind="stable")
    sorted_p = probs[order]
    before = np.cumsum(sorted_p) - sorted_p
    remove_sorted = before >= 0.8
    remove = np.zeros(5, dtype=bool)
    remove[order] = remove_sorted
    fig, ax = canvas(21, 12.5)
    rows = [
        (
            10.0,
            "probs, token order",
            [f"{v:.2f}" for v in probs],
            [KEPT] * 5,
            "token id",
        ),
        (8.0, "sorted_ids", [str(i) for i in order], [WEIGHT] * 5, None),
        (6.4, "sorted_probs", [f"{v:.2f}" for v in sorted_p], [KEPT] * 5, None),
        (4.8, "mass_before", [f"{v:.2f}" for v in before], [OUTPUT] * 5, None),
        (
            3.2,
            "remove_sorted\n(mass_before ≥ 0.8)",
            ["T" if r else "F" for r in remove_sorted],
            [HIGHLIGHT if r else VALUE for r in remove_sorted],
            None,
        ),
        (
            0.8,
            "remove, token order\n(after scatter)",
            ["T" if r else "F" for r in remove],
            [HIGHLIGHT if r else VALUE for r in remove],
            "token id",
        ),
    ]
    for y, label, values, colors, ids in rows:
        matrix(ax, (6.5, y), 1, 5, values=[values], cell_colors=[colors], fontsize=9.5)
        text(ax, (6.2, y + 0.5), label, ha="right", size=9)
        if ids:
            for i in range(5):
                dy = 1.25 if y > 5 else -0.3
                text(ax, (7.0 + i, y + dy), str(i), size=8, color="#555555")
    text(ax, (12.0, 5.3), "= cumsum − itself", ha="left", size=8.5, color=OUTPUT)
    text(
        ax,
        (12.0, 3.7),
        "the token that crosses 0.8 (0.15)\nstays: 0.70 before it",
        ha="left",
        size=8.5,
        color=TEXT,
    )
    text(
        ax,
        (12.0, 1.3),
        "scatter(-1, sorted_ids, remove_sorted):\n"
        "remove_sorted[j] goes to position sorted_ids[j]",
        ha="left",
        size=8.5,
    )
    for j in range(5):
        arrow(ax, (7.0 + j, 3.15), (7.0 + order[j], 1.85), color=GRAY, width=0.9)
    text(
        ax,
        (10.5, 12.2),
        "top-p with p_top = 0.8 on 5 tokens: keep 1, 3, 4 (mass 0.85)",
        size=11.5,
        weight="bold",
    )
    save(fig, NB, "top_p_steps")


def filters_vs_temperature():
    """The 🔬 measurement of Section 1, as plots."""
    # From solutions/17_sampling_quant.ipynb, the 🔬 cell of Section 1 (1022 positions).
    taus = [1.0, 1.5, 2.0]
    kept_uncertain = {
        "top-k 40": [40.0, 40.0, 40.0],
        "top-p 0.9": [568.7, 6123.0, 16216.6],
        "min-p 0.1": [12.6, 40.1, 106.0],
    }
    kept_confident = {
        "top-k 40": [40.0, 40.0, 40.0],
        "top-p 0.9": [24.5, 3148.0, 14373.6],
        "min-p 0.1": [1.5, 2.5, 4.7],
    }
    p_junk = {
        "none": [0.137, 0.505, 0.783],
        "top-k 40": [0.003, 0.027, 0.067],
        "top-p 0.9": [0.078, 0.457, 0.759],
        "min-p 0.1": [0.000, 0.006, 0.035],
    }
    colors = {
        "none": "#8C8C8C",
        "top-k 40": KEY,
        "top-p 0.9": QUERY,
        "min-p 0.1": VALUE,
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)
    for ax, data, name in [
        (axes[0], kept_confident, "confident positions (p(1) > 0.5)"),
        (axes[1], kept_uncertain, "uncertain positions"),
    ]:
        for key, values in data.items():
            ax.plot(taus, values, marker="o", color=colors[key], label=key)
        ax.set_yscale("log")
        ax.set_ylim(1, 49152)
        ax.axhline(49152, color="#8C8C8C", linestyle=":", linewidth=1)
        ax.text(
            1.0,
            30000,
            "V = 49,152 (no filter)",
            fontsize=7.5,
            color="#555555",
            va="top",
        )
        ax.set_xticks(taus)
        ax.set_xlabel("temperature τ")
        ax.set_ylabel("tokens kept (mean, log scale)")
        ax.set_title(name, fontsize=10)
        _clean(ax)
    axes[0].legend(fontsize=8, loc="center right")
    for key, values in p_junk.items():
        axes[2].plot(taus, values, marker="o", color=colors[key], label=key)
    axes[2].set_xticks(taus)
    axes[2].set_xlabel("temperature τ")
    axes[2].set_ylabel("P(draw a token with p < 0.001 at τ = 1)")
    axes[2].set_title("P(junk)", fontsize=10)
    axes[2].legend(fontsize=8)
    _clean(axes[2])
    fig.suptitle(
        "Measured on SmolLM2: top-p explodes with τ, min-p shrinks where the "
        "model is sure",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "filters_vs_temperature")


# ------------------------------------------------------------- 3. penalties
def penalties_toy():
    """Five tokens, and what each penalty does to their logits."""
    z = np.array([2.0, -1.0, 1.5, 0.5, -0.5])
    in_prompt = np.array([1, 1, 0, 0, 0], bool)
    counts = np.array([0, 1, 2, 0, 0])
    r = 1.5
    seen = in_prompt | (counts > 0)
    rep = np.where(seen, np.where(z > 0, z / r, z * r), z)
    naive = np.where(seen, z / r, z)
    freq = z - 0.5 * counts
    pres = z - 0.5 * (counts > 0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), dpi=150, sharey=True)
    labels = ["t0\nprompt", "t1\nprompt +\noutput ×1", "t2\noutput ×2", "t3", "t4"]
    x = np.arange(5)
    for ax, new, name in [
        (axes[0], rep, "repetition r = 1.5"),
        (axes[1], freq, "frequency α_f = 0.5"),
        (axes[2], pres, "presence α_p = 0.5"),
    ]:
        ax.bar(x - 0.2, z, 0.4, color=GRAY, label="before")
        ax.bar(x + 0.2, new, 0.4, color=HIGHLIGHT, label="after")
        for i in range(5):
            if abs(new[i] - z[i]) > 1e-9:
                y = max(new[i], z[i]) if new[i] > 0 else min(new[i], z[i])
                ax.text(
                    i + 0.2,
                    y + (0.12 if y > 0 else -0.12),
                    f"{new[i]:.2f}",
                    ha="center",
                    va="bottom" if y > 0 else "top",
                    fontsize=8,
                )
        ax.axhline(0, color=TEXT, linewidth=0.8)
        ax.set_xticks(x, labels, fontsize=7.5)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(-2.3, 2.6)
        _clean(ax)
    axes[0].scatter([1.2], [naive[1]], marker="x", color=TEXT, zorder=5, s=40)
    axes[0].annotate(
        "z / r would give −0.67:\nthe logit goes UP",
        (1.2, naive[1]),
        (2.2, -1.9),
        fontsize=7.5,
        arrowprops=dict(arrowstyle="->", lw=0.8),
    )
    axes[0].set_ylabel("logit z")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Repetition scales seen logits (prompt and output); frequency and presence "
        "subtract (output only)",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "penalties_toy")


def penalty_tradeoff():
    """Measured: penalties break the greedy loop, and they also raise the perplexity of real text."""
    # From solutions/17_sampling_quant.ipynb, the two 🔬 cells of Section 2.
    distinct = {
        "greedy": 0.20,
        "repetition 1.3": 1.00,
        "frequency 0.5": 1.00,
        "presence 1.0": 1.00,
        "τ 1, min-p 0.1": 0.97,
    }
    real_ppl = {
        "none": 18.39,
        "repetition 1.1": 22.44,
        "repetition 1.3": 52.42,
        "presence 0.5": 19.29,
        "presence 1.5": 23.31,
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    names = list(distinct)
    axes[0].barh(
        names, list(distinct.values()), color=[HIGHLIGHT] + [VALUE] * 3 + [QUERY]
    )
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.1)
    axes[0].set_xlabel("distinct 4-grams in 120 generated tokens")
    axes[0].set_title("the greedy loop goes away", fontsize=10)
    names = list(real_ppl)
    values = list(real_ppl.values())
    axes[1].barh(names, values, color=[GRAY] + [HIGHLIGHT] * 4)
    axes[1].invert_yaxis()
    for i, v in enumerate(values):
        axes[1].text(
            v + 0.6, i, f"{v:.2f}  (×{v / values[0]:.2f})", va="center", fontsize=8
        )
    axes[1].set_xlim(0, 66)
    axes[1].set_xlabel("perplexity of real WikiText-2 text with the penalty")
    axes[1].set_title("but real text repeats tokens too", fontsize=10)
    for ax in axes:
        _clean(ax)
    fig.suptitle(
        "Measured on SmolLM2: a penalty is a change of the model distribution",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "penalty_tradeoff")


# ------------------------------------------------------------- 4. constrained decoding
def dfa_mask():
    """The DFA of ' (Yes|No)\\.' and the mask of one state."""
    fig, ax = canvas(26, 9)
    pos = {
        0: (1.5, 5),
        1: (5, 5),
        2: (8.5, 7),
        3: (12, 7),
        4: (15.5, 5),
        5: (10, 3),
        6: (19, 5),
    }
    edges = [
        (0, 1, "' '"),
        (1, 2, "Y"),
        (2, 3, "e"),
        (3, 4, "s"),
        (1, 5, "N"),
        (5, 4, "o"),
        (4, 6, "'.'"),
    ]
    for a, b, label in edges:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        dx, dy = x1 - x0, y1 - y0
        n = (dx**2 + dy**2) ** 0.5
        arrow(
            ax,
            (x0 + 0.65 * dx / n, y0 + 0.65 * dy / n),
            (x1 - 0.65 * dx / n, y1 - 0.65 * dy / n),
            color="#555555",
        )
        text(
            ax,
            ((x0 + x1) / 2 - 0.35 * dy / n, (y0 + y1) / 2 + 0.35 * dx / n),
            label,
            size=9.5,
            color=TEXT,
        )
    for state, (x, y) in pos.items():
        color = HIGHLIGHT if state == 1 else ("#DCE6F2" if state != 6 else "#D5EBD9")
        ax.add_patch(plt.Circle((x, y), 0.6, facecolor=color, edgecolor="#555555"))
        if state == 6:
            ax.add_patch(plt.Circle((x, y), 0.48, fill=False, edgecolor="#555555"))
        text(ax, (x, y), f"q{state}", size=9.5, color="white" if state == 1 else TEXT)
    text(ax, (1.5, 3.9), "start", size=8.5, color="#555555")
    text(ax, (19, 3.9), "accept", size=8.5, color="#555555")
    text(
        ax,
        (10, 8.6),
        "The DFA of the pattern ' (Yes|No)\\.'  and the mask of state q1 "
        "(after the text ' ')",
        size=11.5,
        weight="bold",
    )
    tokens = [
        ("'Yes'", "q4", True),
        ("'No.'", "q6", True),
        ("'Y'", "q2", True),
        ("'Yeah'", "no state at 'a'", False),
        ("'yes'", "no state at 'y'", False),
        ("' Yes'", "no state at ' '", False),
        ("EOS", "q1 not accepting", False),
    ]
    x0 = 21.0
    text(ax, (x0, 7.6), "token text → walk(q1, text)", ha="left", size=9, weight="bold")
    for i, (tok, result, ok) in enumerate(tokens):
        y = 6.8 - 0.85 * i
        text(
            ax,
            (x0, y),
            "✓" if ok else "✗",
            ha="left",
            size=11,
            color=VALUE if ok else HIGHLIGHT,
        )
        text(
            ax,
            (x0 + 0.8, y),
            f"{tok:7s} → {result}",
            ha="left",
            size=8.5,
            family="monospace",
        )
    text(
        ax,
        (10, 1.2),
        "A token is allowed if ALL its characters have transitions. "
        "Precompute one mask per state, then each step is a lookup.",
        size=9,
        color="#555555",
    )
    save(fig, NB, "dfa_mask")


def mask_bias():
    """Measured: masked decoding against the conditioned distribution."""
    # From solutions/17_sampling_quant.ipynb, the 🔬 cell "the mask changes the probabilities".
    cases = [
        (
            "' (Paris|Lyon|Nice)\\.'",
            ["Paris.", "Lyon.", "Nice."],
            [0.999, 0.001, 0.001],
            [0.979, 0.013, 0.008],
        ),
        ("' (Yes|No)\\.'", ["Yes.", "No."], [0.609, 0.391], [0.605, 0.395]),
        (
            "' (Yes|No), it is\\.'",
            ["Yes, it is.", "No, it is."],
            [0.997, 0.003],
            [0.605, 0.395],
        ),
        (
            "' (7|seven|42)\\.'",
            ["7.", "seven.", "42."],
            [0.733, 0.140, 0.128],
            [0.384, 0.007, 0.609],
        ),
    ]
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(14, 3.6),
        dpi=150,
        sharey=True,
        gridspec_kw=dict(width_ratios=[3, 2, 2, 3]),
    )
    for ax, (pattern, names, cond, masked) in zip(axes, cases):
        x = np.arange(len(names))
        ax.bar(x - 0.2, cond, 0.4, color=VALUE, label="conditioned (the ideal)")
        ax.bar(x + 0.2, masked, 0.4, color=HIGHLIGHT, label="masked decoding")
        ax.set_xticks(x, names, fontsize=8)
        ax.set_title(pattern, fontsize=9, family="monospace")
        ax.set_ylim(0, 1.08)
        _clean(ax)
    axes[0].set_ylabel("probability of the string")
    axes[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(
        "Measured: the mask agrees with the ideal when the choice is at the first "
        "token, and not when a later token decides",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "mask_bias")


# ------------------------------------------------------------- 5. integer grids
W_ROW = np.array([-0.31, 0.08, 0.52, 0.17, -0.12, 0.95, 0.40, 0.23])


def _quant(w, bits, symmetric):
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = np.abs(w).max() / qmax
        q = np.clip(np.round(w / scale), -qmax, qmax)
        return q * scale, scale, 0, np.arange(-qmax, qmax + 1) * scale
    qmax = 2**bits - 1
    low, high = min(w.min(), 0), max(w.max(), 0)
    scale = (high - low) / qmax
    zero = np.round(-low / scale)
    q = np.clip(np.round(w / scale) + zero, 0, qmax)
    return (q - zero) * scale, scale, zero, (np.arange(qmax + 1) - zero) * scale


def quant_grids():
    """One row of 8 weights on the 3-bit absmax grid and on the 3-bit zero-point grid."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.4), dpi=150, sharex=True)
    for ax, symmetric, name in [
        (axes[0], True, "absmax (symmetric), z = 0"),
        (axes[1], False, "zero-point (asymmetric)"),
    ]:
        wq, scale, zero, grid = _quant(W_ROW, 3, symmetric)
        error = np.abs(wq - W_ROW).mean()
        for g in grid:
            used = np.any(np.isclose(wq, g))
            ax.axvline(
                g,
                color=OUTPUT if used else MASKED,
                linewidth=2 if used else 1.5,
                ymin=0.15,
                ymax=0.85,
            )
        ax.scatter(W_ROW, np.full(8, 0.65), color=WEIGHT, zorder=3, label="w")
        ax.scatter(
            wq,
            np.full(8, 0.35),
            color=OUTPUT,
            marker="s",
            zorder=3,
            label="(q − z) · Δ",
        )
        for w, v in zip(W_ROW, wq):
            ax.annotate(
                "",
                (v, 0.38),
                (w, 0.62),
                arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8),
            )
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        unused = sum(not np.any(np.isclose(wq, g)) for g in grid)
        z_text = f", z = {zero:.0f}" if not symmetric else ""
        ax.set_title(
            f"{name}: {len(grid)} levels, Δ = {scale:.3f}{z_text}, "
            f"{unused} unused level{'s' if unused != 1 else ''}, mean |error| {error:.3f}",
            fontsize=9.5,
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].legend(fontsize=8, loc="upper left", ncol=2)
    axes[1].set_xlabel("weight value")
    fig.suptitle(
        "3 bits for the row [−0.31, 0.08, 0.52, 0.17, −0.12, 0.95, 0.40, 0.23]: "
        "absmax wastes the negative half",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "quant_grids")


def scale_granularity():
    """Who shares a scale: per tensor, per channel (row), per group."""
    rng = np.random.default_rng(3)
    W = np.round(rng.normal(0, 0.1, (4, 8)), 2)
    W[1, 5] = 1.20  # one large weight
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), dpi=150)
    setups = [
        ("per tensor: 1 scale", lambda r, c: 0),
        ("per channel: 1 scale per output row", lambda r, c: r),
        ("groups of g = 4 inputs", lambda r, c: r * 2 + c // 4),
    ]
    for ax, (name, group_of) in zip(axes, setups):
        ax.set_xlim(0, 11.5)
        ax.set_ylim(-0.6, 4.4)
        ax.set_aspect("equal")
        ax.axis("off")
        groups = {}
        for r in range(4):
            for c in range(8):
                groups.setdefault(group_of(r, c), []).append((r, c))
        steps = {
            g: max(abs(W[r, c]) for r, c in cells) / 7 for g, cells in groups.items()
        }
        for g, cells in groups.items():
            for r, c in cells:
                color = HEAD_COLORS[g % 8] if len(groups) > 1 else QUERY
                ax.add_patch(
                    plt.Rectangle(
                        (c, 3 - r), 1, 1, facecolor=color, edgecolor="white", alpha=0.75
                    )
                )
                big = abs(W[r, c]) > 1
                ax.text(
                    c + 0.5,
                    3.5 - r,
                    f"{W[r, c]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=HIGHLIGHT if big else "white",
                    weight="bold" if big else "normal",
                )
        if len(groups) == 1:
            ax.text(8.2, 2, f"Δ = {steps[0]:.3f}\nfor all", fontsize=8, va="center")
        elif len(groups) == 4:
            for r in range(4):
                ax.text(8.2, 3.5 - r, f"Δ = {steps[r]:.3f}", fontsize=8, va="center")
        else:
            for r in range(4):
                ax.text(
                    8.2,
                    3.5 - r,
                    f"{steps[2 * r]:.3f} | {steps[2 * r + 1]:.3f}",
                    fontsize=8,
                    va="center",
                )
        ax.text(
            4,
            -0.3,
            "W (4, 8): rows = outputs, columns = inputs",
            ha="center",
            fontsize=7.5,
            color="#555555",
            va="top",
        )
        ax.set_title(name, fontsize=10)
    fig.suptitle(
        "INT4 absmax (Δ = max|w| / 7): the 1.20 weight sets the step of every weight "
        "that shares its scale",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "scale_granularity")


def weight_results():
    """Measured: perplexity of every weight format of the notebook."""
    # From solutions/17_sampling_quant.ipynb: the 🔬 cells of Sections 4, 5, 6, and 7.
    rows = [
        ("FP32", 32.00, 24.49, "#555555"),
        ("INT8 per tensor", 8.00, 25.49, KEY),
        ("INT8 per channel", 8.03, 24.64, KEY),
        ("FP8 E4M3 per channel", 8.03, 24.97, VALUE),
        ("INT4 g32, zero-pt", 4.62, 29.64, KEY),
        ("NVFP4 (block 16)", 4.50, 30.13, VALUE),
        ("INT4, E4M3 scale per 16", 4.50, 30.44, VALUE),
        ("AWQ INT4 g128", 4.16, 31.69, OUTPUT),
        ("GPTQ INT4 g128", 4.16, 31.99, OUTPUT),
        ("INT4 g128, zero-pt", 4.16, 33.94, KEY),
        ("INT4 g128, absmax", 4.12, 39.39, KEY),
        ("INT4 per channel, zero-pt", 4.03, 42.72, KEY),
        ("INT4 per channel, absmax", 4.03, 56.69, KEY),
        ("AWQ INT3 g128", 3.15, 71.76, OUTPUT),
        ("GPTQ INT3 g128", 3.15, 89.90, OUTPUT),
        ("INT3 g128, zero-pt", 3.15, 193.06, KEY),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    names = [f"{name}  ({bits:.2f} b)" for name, bits, _, _ in rows]
    ax.barh(names, [r[2] for r in rows], color=[r[3] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(20, 320)
    ax.axvline(24.49, color="#555555", linestyle=":", linewidth=1)
    for i, (_, _, ppl, _) in enumerate(rows):
        ax.text(ppl * 1.03, i, f"{ppl:.2f}", va="center", fontsize=7.5)
    ax.set_xlabel("WikiText-2 perplexity (log scale; FP32 = 24.49)")
    ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (KEY, OUTPUT, VALUE)]
    ax.legend(
        handles,
        ["round to nearest (RTN)", "GPTQ / AWQ (same storage)", "float grids"],
        fontsize=8,
        loc="upper right",
    )
    ax.set_title(
        "Measured on SmolLM2-135M: the weight formats of this notebook "
        "(bits per weight in brackets)",
        fontsize=10.5,
        weight="bold",
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "weight_results")


# ------------------------------------------------------------- 6. GPTQ
def gptq_two_weights():
    """Two weights with correlated inputs: RTN against round-then-compensate."""
    H = np.array([[1.0, 0.9], [0.9, 1.0]])
    w = np.array([0.45, 1.40])
    err = lambda q: float((q - w) @ H @ (q - w))
    rtn = np.round(w)
    q1 = np.round(w[0])
    w2_moved = w[1] - H[0, 1] / H[1, 1] * (q1 - w[0])
    gptq = np.array([q1, np.round(w2_moved)])
    grid = [np.array(p, float) for p in itertools.product(range(-1, 3), range(0, 4))]
    best = min(grid, key=err)
    fig, ax = plt.subplots(figsize=(6.6, 5.6), dpi=150)
    xs, ys = np.meshgrid(np.linspace(-0.8, 2.0, 200), np.linspace(-0.2, 3.0, 200))
    d = np.stack([xs - w[0], ys - w[1]], -1)
    E = np.einsum("...i,ij,...j->...", d, H, d)
    ax.contour(
        xs, ys, E, levels=[0.05, 0.2, 0.5, 1.0, 2.0], colors="#AAAAAA", linewidths=0.8
    )
    for p in grid:
        ax.scatter(*p, color=MASKED, s=30, zorder=2)
    ax.scatter(*w, color=WEIGHT, s=60, zorder=4)
    ax.text(w[0] + 0.07, w[1] - 0.05, "w = (0.45, 1.40)", fontsize=8.5, va="top")
    ax.scatter(*rtn, color=HIGHLIGHT, s=70, zorder=4)
    ax.text(
        rtn[0] - 0.08,
        rtn[1] - 0.12,
        f"RTN (0, 1)\nerror {err(rtn):.3f}",
        fontsize=8.5,
        ha="right",
        va="top",
        color=HIGHLIGHT,
    )
    ax.annotate("", (q1, w2_moved), w, arrowprops=dict(arrowstyle="->", color=OUTPUT))
    ax.scatter(q1, w2_moved, color=OUTPUT, s=25, zorder=4)
    ax.text(
        q1 - 0.06,
        w2_moved,
        f"1. round w1 to 0,\nmove w2 to {w2_moved:.3f}",
        fontsize=8,
        ha="right",
        va="center",
        color=OUTPUT,
    )
    ax.annotate(
        "", gptq, (q1, w2_moved), arrowprops=dict(arrowstyle="->", color=OUTPUT)
    )
    ax.scatter(*gptq, color=OUTPUT, s=70, zorder=4)
    ax.text(
        gptq[0] - 0.08,
        gptq[1] + 0.1,
        f"2. round w2: (0, 2)\nerror {err(gptq):.3f}",
        fontsize=8.5,
        ha="right",
        va="bottom",
        color=OUTPUT,
    )
    ax.scatter(*best, facecolor="none", edgecolor=VALUE, s=160, linewidth=1.5, zorder=4)
    ax.text(
        best[0] + 0.1,
        best[1] - 0.1,
        f"best grid point (1, 1)\nerror {err(best):.3f}",
        fontsize=8,
        color=VALUE,
        va="top",
    )
    ax.set_xlabel("w1")
    ax.set_ylabel("w2")
    ax.set_aspect("equal")
    ax.set_title(
        "Output error δᵀHδ with correlated inputs, H = [[1, 0.9], [0.9, 1]]\n"
        "gray: equal-error ellipses, dots: the integer grid",
        fontsize=9.5,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "gptq_two_weights")
    return err(rtn), err(gptq), err(best), w2_moved


def gptq_column_step():
    """One step of the GPTQ column loop with real numbers (grid: integers)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 4)) @ rng.normal(size=(4, 4))
    H = 2 * X.T @ X / len(X)
    U = np.linalg.cholesky(np.linalg.inv(H)).T  # upper, H^-1 = U^T U
    W = np.round(rng.normal(0, 1.2, (3, 4)), 1)
    q = np.round(W[:, 0])
    e = (W[:, 0] - q) / U[0, 0]
    W_new = W.copy()
    W_new[:, 0:] -= np.outer(e, U[0, 0:])
    assert np.allclose(W_new[:, 0], q)
    fig, ax = canvas(31, 8.4)
    fmt = lambda a: [[f"{v:.2f}" for v in row] for row in a]
    cc = [[HIGHLIGHT] + [WEIGHT] * 3 for _ in range(3)]
    matrix(
        ax,
        (0.5, 2.5),
        3,
        4,
        values=fmt(W),
        cell_colors=cc,
        label="W (before)",
        shape="(d_out, d_in) = (3, 4)",
        fontsize=8,
    )
    symbol(ax, (5.3, 4.0), "−")
    matrix(
        ax,
        (6.2, 2.5),
        3,
        1,
        values=[[f"{v:.2f}"] for v in e],
        color=HIGHLIGHT,
        label="e",
        shape="(d_out,)",
        fontsize=8,
    )
    symbol(ax, (7.9, 4.0), "⊗")
    matrix(
        ax,
        (8.7, 3.5),
        1,
        4,
        values=fmt(U[0:1]),
        color=OUTPUT,
        label="U[0, 0:]",
        shape="(d_in − j,)",
        fontsize=8,
    )
    symbol(ax, (13.5, 4.0), "=")
    cc_new = [[VALUE] + [WEIGHT] * 3 for _ in range(3)]
    matrix(
        ax,
        (14.3, 2.5),
        3,
        4,
        values=fmt(W_new),
        cell_colors=cc_new,
        label="W (after step j = 0)",
        shape="column 0 = q, columns 1-3 compensate",
        fontsize=8,
    )
    text(ax, (19.3, 5.4), "the recipe for column j:", ha="left", size=9, weight="bold")
    text(
        ax,
        (19.3, 4.6),
        "1.  q = round(W[:, j])   (here: to integers)",
        ha="left",
        size=8.5,
    )
    text(ax, (19.3, 3.8), "2.  e = (W[:, j] − q) / U[j, j]", ha="left", size=8.5)
    text(ax, (19.3, 3.0), "3.  W[:, j:] −= outer(e, U[j, j:])", ha="left", size=8.5)
    text(
        ax,
        (19.3, 2.0),
        "column 0: ("
        + ", ".join(f"{v:.1f}" for v in W[:, 0])
        + ") → ("
        + ", ".join(f"{v:.0f}" for v in q)
        + ")",
        ha="left",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (19.3, 1.2),
        "all 3 rows in one outer product: same H, same U",
        ha="left",
        size=8.5,
        color="#555555",
    )
    text(
        ax,
        (15.5, 7.8),
        "One GPTQ step: round column 0, then push its error into the "
        "columns that are not rounded yet",
        size=11.5,
        weight="bold",
    )
    save(fig, NB, "gptq_column_step")


# ------------------------------------------------------------- 7. AWQ
def awq_scaling():
    """The grid that a salient weight sees, before and after the AWQ scale."""
    delta = 1.0 / 3  # 3-bit absmax grid (levels -3 ... 3) of a group with max |w| = 1.0
    w = 0.13
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 3.6), dpi=150, sharex=True)
    for ax, s in zip(axes, [1, 2]):
        step = delta / s  # the step that w sees after the division by s
        grid = np.arange(-3, 4) * delta / s
        for g in grid:
            ax.axvline(g, color=OUTPUT, linewidth=1.2, ymin=0.2, ymax=0.8, alpha=0.6)
        nearest = grid[np.argmin(np.abs(grid - w))]
        ax.scatter([w], [0.6], color=HIGHLIGHT, zorder=3, s=40)
        ax.scatter([nearest], [0.3], color=OUTPUT, marker="s", zorder=3, s=30)
        ax.annotate(
            "",
            (nearest, 0.33),
            (w, 0.57),
            arrowprops=dict(arrowstyle="->", color=HIGHLIGHT, lw=1),
        )
        name = (
            f"s = 1 (RTN): step {step:.3f}, w = {w} rounds to {nearest:.3f}, "
            f"error {abs(nearest - w):.3f}"
            if s == 1
            else f"s = 2: w·s = {w * s:.2f} is rounded on the same grid, then ÷ 2: "
            f"step {step:.3f}, w → {nearest:.3f}, error {abs(nearest - w):.3f}"
        )
        ax.set_title(name, fontsize=9)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[1].set_xlabel(
        "the grid that the salient weight sees (group max |w| = 1, 3 bits)"
    )
    fig.suptitle(
        "AWQ: scale a salient input channel up before rounding and down after; "
        "its step shrinks by 1/s",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "awq_scaling")


def awq_salient():
    """Measured: 1 % of the channels in FP32, selected three ways."""
    # From solutions/17_sampling_quant.ipynb, the first 🔬 cell of Section 6.
    rows = [
        ("FP32", 24.49, "#555555"),
        ("1 % by activation |x|", 55.75, VALUE),
        ("1 % by weight |w|", 179.79, KEY),
        ("1 % at random", 182.00, GRAY),
        ("none (RTN INT3 g128)", 193.06, HIGHLIGHT),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 2.8), dpi=150)
    ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows])
    ax.invert_yaxis()
    for i, (_, v, _) in enumerate(rows):
        ax.text(v + 2, i, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 220)
    ax.set_xlabel("perplexity, INT3 g128 with the selected input channels kept in FP32")
    ax.set_title(
        "Measured: the important channels are the ones with large activations",
        fontsize=10.5,
        weight="bold",
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "awq_salient")


# ------------------------------------------------------------- 8. float grids
def fp4_grid():
    """The E2M1 grid of NVFP4 next to the uniform INT4 grid, both with max 6."""
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    e2m1 = np.concatenate([-e2m1[:0:-1], e2m1])
    int4 = np.arange(-7, 8) * 6 / 7
    fig, ax = plt.subplots(figsize=(10.5, 2.6), dpi=150)
    ax.scatter(e2m1, np.full(len(e2m1), 1), color=VALUE, s=40, label="E2M1 (FP4)")
    ax.scatter(
        int4, np.full(len(int4), 0), color=KEY, s=40, label="INT4 −7…7, scaled to 6"
    )
    for v in e2m1:
        ax.text(v, 1.25, f"{v:g}", ha="center", fontsize=7.5)
    ax.set_ylim(-0.6, 1.7)
    ax.set_yticks([0, 1], [f"INT4 ({len(int4)} values)", f"FP4 ({len(e2m1)} values)"])
    ax.set_xlabel("value (before the block scale)")
    ax.set_title(
        "FP4 spends its levels near 0 and has big steps at the edges; INT4 has equal "
        "steps",
        fontsize=10.5,
        weight="bold",
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "fp4_grid")


# ------------------------------------------------------------- 9. activations
def outlier_scale():
    """An illustrative token with one outlier dimension, quantized to INT8 per token."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.14, 16)
    x[11] = 20.0
    step = np.abs(x).max() / 127
    xq = np.round(x / step) * step
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 3.6), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.5])
    )
    axes[0].bar(
        range(16), x, color=[HIGHLIGHT if i == 11 else QUERY for i in range(16)]
    )
    axes[0].set_title("one token x (16 dims shown): dim 11 = 20.0", fontsize=10)
    axes[0].set_xlabel("hidden dimension")
    normal = [i for i in range(16) if i != 11]
    idx = np.arange(len(normal))
    axes[1].bar(idx - 0.2, x[normal], 0.4, color=QUERY, label="x")
    axes[1].bar(idx + 0.2, xq[normal], 0.4, color=OUTPUT, label="INT8 per token")
    for k in range(-3, 4):
        axes[1].axhline(k * step, color=GRAY, linewidth=0.7, linestyle=":")
    axes[1].set_xticks(idx, [str(i) for i in normal], fontsize=7.5)
    axes[1].set_title(
        f"the other 15 dims: step = 20 / 127 = {step:.3f}, "
        f"so they get only {len(set(np.round(xq[normal] / step)))} levels",
        fontsize=10,
    )
    axes[1].set_xlabel("hidden dimension (dotted lines: the INT8 levels)")
    axes[1].legend(fontsize=8)
    for ax in axes:
        _clean(ax)
    fig.suptitle(
        "Illustration: one outlier sets the INT8 scale of its token, and the normal "
        "values lose their precision",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "outlier_scale")


def llm_int8_split():
    """X W^T as a sum over input dims: outlier columns in float, the rest in INT8."""
    fig, ax = canvas(31, 8.6)
    out = 2
    cx = [[HIGHLIGHT if c == out else QUERY for c in range(6)] for _ in range(4)]
    cw = [[HIGHLIGHT if c == out else WEIGHT for c in range(6)] for _ in range(3)]
    matrix(ax, (0.5, 2.5), 4, 6, cell_colors=cx, label="X", shape="(n, d_in) = (4, 6)")
    symbol(ax, (7.3, 4.5), "@")
    matrix(
        ax,
        (8.2, 3.0),
        3,
        6,
        cell_colors=cw,
        label="W  (the product uses Wᵀ)",
        shape="(d_out, d_in) = (3, 6)",
    )
    symbol(ax, (15.0, 4.5), "=")
    matrix(ax, (16.0, 2.5), 4, 1, color=HIGHLIGHT, label="X[:, out]", shape="(4, 1)")
    symbol(ax, (17.6, 4.5), "@")
    matrix(ax, (18.2, 4.0), 1, 3, color=HIGHLIGHT, label="W[:, out]ᵀ", shape="(1, 3)")
    text(ax, (18.9, 1.2), "float", size=9.5, color=HIGHLIGHT, weight="bold")
    symbol(ax, (22.0, 4.5), "+")
    matrix(
        ax,
        (22.8, 2.5),
        4,
        2,
        color=QUERY,
        label="X[:, reg]",
        shape="(4, 5), 2 of 5 cols drawn",
    )

    symbol(ax, (25.6, 4.5), "@")
    matrix(
        ax,
        (26.3, 4.0),
        2,
        3,
        color=WEIGHT,
        label="W[:, reg]ᵀ",
        shape="(5, 3), 2 of 5 rows drawn",
    )
    text(ax, (25.4, 1.2), "INT8 (vector-wise)", size=9.5, color=QUERY, weight="bold")
    text(
        ax,
        (15.5, 8.2),
        "LLM.int8(): split the SUM over input dims; the outlier column "
        "of X and the same column of W go to float",
        size=11,
        weight="bold",
    )
    text(
        ax,
        (4.0, 1.2),
        "column 2 has a value ≥ 6 in some token",
        size=8.5,
        color=HIGHLIGHT,
    )
    save(fig, NB, "llm_int8_split")


def smoothquant():
    """SmoothQuant scales with alpha = 0.5 on a toy layer of 4 input channels."""
    max_x = np.array([1.0, 1.2, 30.0, 0.8])
    max_w = np.array([0.5, 0.4, 0.6, 0.5])
    s = max_x**0.5 / max_w**0.5
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), dpi=150, sharey=True)
    x = np.arange(4)
    for ax, (a, b, name) in zip(
        axes, [(max_x, max_w, "before"), (max_x / s, max_w * s, "after: X / s, W · s")]
    ):
        ax.bar(x - 0.2, a, 0.4, color=QUERY, label="max |X_j| (activations)")
        ax.bar(x + 0.2, b, 0.4, color=WEIGHT, label="max |W_j| (weights)")
        for i in range(4):
            ax.text(i - 0.2, a[i] * 1.1, f"{a[i]:.2g}", ha="center", fontsize=7.5)
            ax.text(i + 0.2, b[i] * 1.1, f"{b[i]:.2g}", ha="center", fontsize=7.5)
        ax.set_yscale("log")
        ax.set_ylim(0.2, 60)
        ax.set_xticks(
            x,
            [
                f"channel {i}\ns = {s[i]:.2f}" if name != "before" else f"channel {i}"
                for i in range(4)
            ],
            fontsize=8,
        )
        ax.set_title(name, fontsize=10)
        _clean(ax)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "SmoothQuant, α = 0.5: s_j = √(max|X_j| / max|W_j|) moves the outlier from "
        "the activations into the weights",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "smoothquant")


# ------------------------------------------------------------- 10. KV cache
def kv_axes():
    """Per-token against per-channel scales on keys with one outlier channel."""
    rng = np.random.default_rng(0)
    K = np.round(rng.normal(0, 1, (8, 6)), 1)
    K[:, 4] = np.round(K[:, 4] * 3 + 12, 0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
    for ax, axis in zip(axes, ["token", "channel"]):
        ax.set_xlim(-0.2, 9.5)
        ax.set_ylim(-1.2, 8.6)
        ax.set_aspect("equal")
        ax.axis("off")
        for t in range(8):
            for c in range(6):
                color = HEAD_COLORS[t] if axis == "token" else HEAD_COLORS[c]
                light = axis == "channel" and t >= 4
                ax.add_patch(
                    plt.Rectangle(
                        (c, 7 - t),
                        1,
                        1,
                        facecolor=color,
                        edgecolor="white",
                        alpha=0.45 if light else 0.8,
                    )
                )
                ax.text(
                    c + 0.5,
                    7.5 - t,
                    f"{K[t, c]:g}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                    weight="bold" if c == 4 else "normal",
                )
        ax.text(
            3,
            -0.4,
            "K of one head: (T, d_k) = (8, 6); channel 4 is large",
            ha="center",
            va="top",
            fontsize=8,
            color="#555555",
        )
        if axis == "token":
            ax.set_title(
                "per token: one scale per ROW (over d_k channels)\n"
                "channel 4 sets every row's step",
                fontsize=9.5,
            )
            for t in range(8):
                rng_t = K[t].max() - min(K[t].min(), 0)
                ax.text(
                    6.3, 7.5 - t, f"Δ = {rng_t / 15:.2f}", fontsize=7.5, va="center"
                )
        else:
            ax.set_title(
                "per channel: one scale per COLUMN over G = 4 tokens\n"
                "channel 4 gets its own step",
                fontsize=9.5,
            )
            for g in range(2):
                ax.plot(
                    [6.15, 6.3, 6.3, 6.15],
                    [
                        8 - 4 * g - 0.05,
                        8 - 4 * g - 0.05,
                        4 - 4 * g + 0.05,
                        4 - 4 * g + 0.05,
                    ],
                    color=TEXT,
                    linewidth=0.8,
                )
                ax.text(
                    6.5, 6 - 4 * g, f"group {g}\n(6 scales)", fontsize=7.5, va="center"
                )
    fig.suptitle(
        "KIVI: keys per channel (left is the wrong axis for keys), values per token",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "kv_axes")


def kv_results():
    """Measured: perplexity with only K or only V quantized, on each axis."""
    # From solutions/17_sampling_quant.ipynb, the 🔬 cell of Section 9 (FP32: 20.84).
    data = {
        "INT4": [22.47, 21.06, 21.02, 21.09],
        "INT2": [632.28, 35.29, 25.25, 30.01],
    }
    names = ["K per token", "K per channel", "V per token", "V per channel"]
    colors = [KEY, KEY, VALUE, VALUE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), dpi=150)
    for ax, (bits, values) in zip(axes, data.items()):
        bars = ax.bar(names, values, color=colors)
        for bar, hatch in zip(bars, ["//", "", "", "//"]):
            bar.set_hatch(hatch)
        for i, v in enumerate(values):
            y = v * 1.04 if bits == "INT2" else v + 0.04
            ax.text(i, y, f"{v:.2f}", ha="center", fontsize=8)
        ax.axhline(20.84, color="#555555", linestyle=":", linewidth=1)
        if bits == "INT2":
            ax.set_yscale("log")
            ax.set_ylim(15, 1200)
        else:
            ax.set_ylim(20, 23)
        ax.set_title(f"{bits}: only one of K or V quantized", fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        _clean(ax)
    axes[0].set_ylabel("perplexity (FP32 20.84, dotted)")
    axes[1].set_ylabel("perplexity (log scale)")
    fig.suptitle(
        "Measured on SmolLM2: keys need per-channel scales; values prefer per-token "
        "(hatched: the worse axis)",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "kv_results")


if __name__ == "__main__":
    sampler_pipeline()
    three_filters()
    top_p_steps()
    filters_vs_temperature()
    penalties_toy()
    penalty_tradeoff()
    dfa_mask()
    mask_bias()
    quant_grids()
    scale_granularity()
    weight_results()
    print("gptq_two_weights (rtn, gptq, best, w2):", gptq_two_weights())
    gptq_column_step()
    awq_scaling()
    awq_salient()
    fp4_grid()
    outlier_scale()
    llm_int8_split()
    smoothquant()
    kv_axes()
    kv_results()
