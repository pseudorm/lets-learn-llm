"""Figures of notebook 23 (GRPO). Run: .venv/bin/python figures/fig_23.py"""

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

NB = "23"
GOOD = "#2E7D32"  # correct outputs, positive advantages
BAD = HIGHLIGHT  # wrong outputs, negative advantages


def adv_color(value: float) -> str:
    if abs(value) < 1e-9:
        return MASKED
    return GOOD if value > 0 else BAD


# --------------------------------------------------------------------- 1. one GRPO step
def grpo_step_flow():
    """The data flow of one GRPO step, with the shapes of every tensor."""
    fig, ax = canvas(27, 9.6)
    text(
        ax,
        (13.5, 9.3),
        "One GRPO step (Exercise 5): sample once, score with a rule, then do μ updates "
        "on the same samples",
        size=11.5,
        weight="bold",
    )
    y = 5.6
    blocks = [
        (0.2, "B questions\n(a, b)", "#EEEEEE"),
        (4.2, "sample G outputs\neach with π_old", "#DCE6F2"),
        (8.6, "rule reward\nr ∈ {0, 1}", "#E2F0E3"),
        (12.8, "group advantage\n(Exercise 1)", "#E2F0E3"),
        (17.2, "log π_old, log π_ref\n(no gradient)", "#F6E3D6"),
        (21.8, "μ updates on the\nGRPO loss", "#E7E3F2"),
    ]
    shapes = [
        "B",
        "ids (N, P+L)\nmask (N, L)",
        "r: (N,)",
        "Â: (N,)",
        "(N, L) each",
        "θ changes",
    ]
    width = 3.6
    for (x, label, color), shape in zip(blocks, shapes):
        box(ax, (x, y), width, 1.8, label, color=color, size=9)
        text(ax, (x + width / 2, y - 0.6), shape, size=8.5, color="#555", va="top")
    for (x0, _, _), (x1, _, _) in zip(blocks, blocks[1:]):
        arrow(ax, (x0 + width + 0.05, y + 0.9), (x1 - 0.05, y + 0.9))
    text(ax, (6.0, 8.2), "N = B·G rows; row j belongs to question j // G", size=9)
    # the loss, below
    box(ax, (6.0, 0.5), 15.5, 2.6, "", color="#F7F7F7")
    text(
        ax,
        (13.75, 2.55),
        "inside each update:  log π_θ (N, L)  →  ratio ρ = exp(log π_θ − log π_old)",
        size=9.5,
    )
    text(
        ax,
        (13.75, 1.75),
        "→  s = min(ρÂ, clip(ρ)Â)  (Ex. 2)   +   β·k3(log π_θ, log π_ref)  (Ex. 3)",
        size=9.5,
    )
    text(
        ax,
        (13.75, 0.95),
        "→  one scalar with the mask  (Ex. 4)  →  backward, clip norm, step",
        size=9.5,
    )
    arrow(ax, (23.6, y - 1.3), (21.6, 2.6), curve=-0.2)
    text(
        ax,
        (24.6, 3.6),
        "repeat μ times,\nsame samples,\nsame π_old",
        size=8.5,
        color=OUTPUT,
    )
    save(fig, NB, "grpo_step_flow")


# --------------------------------------------------------------------- 2. group advantages
def group_advantages_grid():
    """rewards (B*G,) -> view(B, G) -> per-row mean and std -> advantages. Check-cell numbers."""
    rewards = np.array([1.0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0])
    G = 4
    groups = rewards.reshape(-1, G)
    mean = groups.mean(1, keepdims=True)
    std = groups.std(1, ddof=1, keepdims=True)
    adv = (groups - mean) / (std + 1e-4)
    fig, ax = canvas(27, 8.4)
    text(
        ax,
        (13.5, 8.15),
        "Each question is its own baseline: reshape to one row per question, "
        "then center (and scale) each row",
        size=11.5,
        weight="bold",
    )
    # flat rewards
    matrix(
        ax,
        (0.3, 5.3),
        1,
        12,
        values=[[f"{r:.0f}" for r in rewards]],
        cell_colors=[[GOOD if r else MASKED for r in rewards]],
        label="rewards, shape (B·G,) = (12,)",
        shape="the G = 4 outputs of one question sit next to each other",
    )
    arrow(ax, (3.0, 4.45), (3.0, 3.5))
    text(ax, (3.3, 3.95), ".view(-1, G)  →  (B, G) = (3, 4)", size=9, ha="left")
    matrix(
        ax,
        (1.0, 0.4),
        3,
        4,
        values=[[f"{r:.0f}" for r in row] for row in groups],
        cell_colors=[[GOOD if r else MASKED for r in row] for row in groups],
    )
    for i in range(3):
        yy = 2.9 - i
        text(ax, (5.6, yy), f"{mean[i, 0]:.2f}", size=9)
        text(ax, (7.3, yy), f"{std[i, 0]:.3f}", size=9)
    text(ax, (5.6, 3.5), "mean", size=9, weight="bold")
    text(ax, (7.3, 3.5), "std", size=9, weight="bold")
    text(ax, (6.45, 0.05), "(B, 1) each, keepdim=True", size=8.5, color="#555")
    symbol(ax, (9.2, 1.9), "→", 18)
    matrix(
        ax,
        (10.2, 0.4),
        3,
        4,
        values=[[f"{a:+.2f}" for a in row] for row in adv],
        cell_colors=[[adv_color(a) for a in row] for row in adv],
        label="Â = (r − mean) / (std + eps)",
        shape="then .reshape(-1) back to (12,)",
        fontsize=8.5,
    )
    notes = [
        "question 0: 2 of 4 correct → ±0.87",
        "question 1: all wrong → std 0, Â = 0 (no gradient)",
        "question 2: 1 of 4 correct → the rare success gets +1.50",
        "every row sums to 0: good outputs are pushed up,",
        "bad ones down, by the same total amount",
    ]
    for i, note in enumerate(notes):
        text(ax, (15.2, 3.0 - i * 0.62), note, size=9, ha="left")
    save(fig, NB, "group_advantages")
    return adv


# --------------------------------------------------------------------- 3. baseline noise
def baseline_noise():
    """The measured gradient noise and mean direction of the three advantage choices."""
    # numbers: solutions/23_grpo.ipynb, the output of the 🔬 cell of Section 2
    names = ["r", "r + 1", "r − group mean"]
    cosine = [1.000, 0.966, 0.999]
    noise = [2.72, 56.16, 2.07]
    colors = [QUERY, BAD, GOOD]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), dpi=150)
    bars = axes[0].bar(names, noise, color=colors)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("noise  E|g − mean|²  (log)")
    axes[0].set_title("noise of one gradient estimate", fontsize=10)
    for bar, value in zip(bars, noise):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.15,
            f"{value:.2f}",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(1, 150)
    bars = axes[1].bar(names, cosine, color=colors)
    axes[1].set_ylim(0.9, 1.01)
    axes[1].set_ylabel("cos(mean gradient, mean for r)")
    axes[1].set_title("direction of the mean gradient", fontsize=10)
    for bar, value in zip(bars, cosine):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.002,
            f"{value:.3f}",
            ha="center",
            fontsize=9,
        )
    fig.suptitle(
        "A shift of the reward keeps the mean direction but adds ~20× noise; the group mean removes it",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "baseline_noise")


# --------------------------------------------------------------------- 4. the std weight
def std_weight():
    """The advantage of a correct and a wrong output, with and without the std, for G = 16."""
    G = 16
    c = np.arange(1, G)
    p = c / G
    std = np.sqrt(c * (G - c) / (G * (G - 1)))  # sample std of c ones and G - c zeros
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), dpi=150)
    axes[0].plot(c, 1 - p, "o-", color=GOOD, label="correct output")
    axes[0].plot(c, -p, "o-", color=BAD, label="wrong output")
    axes[0].set_title("Dr. GRPO: centered only,  Â = r − mean", fontsize=10)
    axes[1].plot(c, (1 - p) / std, "o-", color=GOOD, label="correct output")
    axes[1].plot(c, -p / std, "o-", color=BAD, label="wrong output")
    axes[1].set_title("GRPO: divided by std(r)", fontsize=10)
    for ax in axes:
        ax.axhline(0, color="#888", linewidth=0.8)
        ax.set_xlabel(f"number of correct outputs c in a group of G = {G}")
        ax.set_ylabel("advantage Â")
        ax.legend(fontsize=8)
    axes[1].annotate(
        f"c = 1: the one success\ngets Â = {(1 - p[0]) / std[0]:.2f}",
        (1, (1 - p[0]) / std[0]),
        (4, 3.0),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->"),
    )
    fig.suptitle(
        "The std division gives a large weight to questions that are nearly always wrong "
        "(or nearly always right)",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "std_weight")
    return (1 - p[0]) / std[0]


# --------------------------------------------------------------------- 5. the clipped surrogate
def clipped_surrogate_plot():
    """s(ρ) for Â = +1 and Â = −1, with the zero-gradient zones and the check-cell points."""
    eps = 0.2
    rho = np.linspace(0.4, 1.7, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    for ax, A in zip(axes, [1.0, -1.0]):
        unclipped = rho * A
        clipped = np.clip(rho, 1 - eps, 1 + eps) * A
        s = np.minimum(unclipped, clipped)
        ax.plot(rho, unclipped, "--", color="#999", label="ρ·Â (unclipped)")
        ax.plot(rho, s, color=OUTPUT, linewidth=2.5, label="s = min(ρÂ, clip(ρ)Â)")
        if A > 0:
            ax.axvspan(1 + eps, 1.7, color=MASKED, alpha=0.6)
            ax.text(
                1.45,
                0.75,
                "gradient 0:\nalready pushed up\nenough this round",
                ha="center",
                fontsize=8.5,
            )
            ax.text(
                0.7,
                1.4,
                "ρ < 1: the update went\nthe wrong way → full\ngradient corrects it",
                ha="center",
                fontsize=8.5,
            )
        else:
            ax.axvspan(0.4, 1 - eps, color=MASKED, alpha=0.6)
            ax.text(
                0.6,
                -1.35,
                "gradient 0:\nalready pushed down\nenough this round",
                ha="center",
                fontsize=8.5,
            )
            ax.text(
                1.4,
                -0.72,
                "ρ > 1: the update went\nthe wrong way → full\ngradient corrects it",
                ha="center",
                fontsize=8.5,
            )
        # the four ratios of the check cell of Exercise 2
        pts = np.array([1.1, 1.3, 0.7, 0.9])
        vals = np.minimum(pts * A, np.clip(pts, 1 - eps, 1 + eps) * A)
        ax.plot(
            pts,
            vals,
            "o",
            color=KEY,
            zorder=5,
            label="check cell: ρ = 1.1, 1.3, 0.7, 0.9",
        )
        for x, v in zip(pts, vals):
            ax.text(
                x,
                v + (0.1 if A > 0 else -0.1),
                f"{v:+.1f}",
                ha="center",
                va="bottom" if A > 0 else "top",
                fontsize=8,
                color=KEY,
            )
        ax.axvline(1, color="#bbb", linewidth=0.8)
        ax.set_xlabel("ratio ρ = π_θ / π_old")
        ax.set_ylabel("surrogate s")
        ax.set_title(f"Â = {A:+.0f}  (ε = 0.2)", fontsize=10)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.suptitle(
        "The min is pessimistic: it stops the gain once ρ leaves [1−ε, 1+ε] in the good "
        "direction, never in the bad one",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "clipped_surrogate")


# --------------------------------------------------------------------- 6. clip-higher
def clip_higher():
    """The largest increase of a token probability in one clipped update (Section 3 output)."""
    p = np.logspace(-3, np.log10(0.95), 200)
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
    for eps, color in [(0.2, QUERY), (0.28, KEY)]:
        gain = np.minimum(1, p * (1 + eps)) - p
        ax.plot(p, gain, color=color, label=f"ε_high = {eps}")
    # the points that the 🔬 cell of Section 3 prints
    for p0 in [0.001, 0.01, 0.1, 0.5, 0.9]:
        ax.plot(p0, min(1, p0 * 1.2) - p0, "o", color=QUERY, ms=4)
        ax.plot(p0, min(1, p0 * 1.28) - p0, "o", color=KEY, ms=4)
    ax.annotate(
        "π_old = 0.01: at most +0.002",
        (0.01, 0.002),
        (0.0012, 0.05),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.annotate(
        "π_old = 0.9: up to +0.1\n(then the cap 1.0 binds)",
        (0.9, 0.1),
        (0.08, 0.17),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.set_xscale("log")
    ax.set_xlabel("π_old of the token (log)")
    ax.set_ylabel("largest increase of π in one update")
    ax.set_title(
        "The upper clip is relative, so rare tokens can hardly grow",
        fontsize=10.5,
        weight="bold",
    )
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, NB, "clip_higher")


# --------------------------------------------------------------------- 7. KL estimators
def kl_estimators():
    """k1, k2, k3 as functions of x = log(π_ref/π), and the measured mean and std (Section 4)."""
    x = np.linspace(-2.5, 2.0, 300)
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.6), dpi=150, gridspec_kw=dict(width_ratios=[1.3, 1])
    )
    ax = axes[0]
    ax.plot(x, -x, color=QUERY, label="k1 = −log r")
    ax.plot(x, 0.5 * x**2, color=VALUE, label="k2 = ½ (log r)²")
    ax.plot(
        x, np.exp(x) - x - 1, color=KEY, linewidth=2.5, label="k3 = (r − 1) − log r"
    )
    ax.plot(x, np.exp(x) - 1, ":", color="#888", label="r − 1 (mean 0 under π)")
    ax.axhline(0, color="#999", linewidth=0.8)
    ax.axvline(0, color="#ccc", linewidth=0.8)
    ax.fill_between(x, -x, 0, where=x > 0, color=QUERY, alpha=0.12)
    ax.text(1.05, -0.45, "k1 < 0 here", fontsize=8.5, color=QUERY)
    ax.set_ylim(-2.2, 4)
    ax.set_xlabel("log r = log π_ref(x) − log π_θ(x)  of the sampled token")
    ax.set_ylabel("value of one sample")
    ax.set_title(
        "k3 = k1 + (r − 1): it adds a zero-mean term\nthat cancels most of k1's swing",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    # measured, from solutions/23_grpo.ipynb (the 🔬 cell of Section 4)
    ax = axes[1]
    names = ["k1", "k2", "k3"]
    means = [0.6288, 0.8107, 0.6282]
    stds = [1.1072, 0.4298, 0.2001]
    colors = [QUERY, VALUE, KEY]
    pos = np.arange(3)
    ax.bar(pos, means, color=colors, alpha=0.85)
    ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor=TEXT, capsize=6)
    ax.axhline(
        0.6275, color=HIGHLIGHT, linestyle="--", label="true KL(π ‖ ref) = 0.6275"
    )
    for i in range(3):
        ax.text(
            pos[i],
            0.12,
            f"mean {means[i]:.3f}\nstd {stds[i]:.3f}",
            fontsize=8,
            ha="center",
            color="white",
        )
    ax.set_xticks(pos, names)
    ax.set_ylabel("mean of 100,000 samples ± std of one")
    ax.set_title("measured (6 tokens, random π and π_ref)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(-0.6, 2.2)
    fig.tight_layout()
    save(fig, NB, "kl_estimators")


# --------------------------------------------------------------------- 8. aggregation weights
def aggregation_weights():
    """The weight each token gets in the three modes, on the hand example of Section 5."""
    A = 0.5 / math.sqrt(0.5)
    loss = [[-1.1 * A, -1.2 * A], [0.8 * A, 0.0]]  # per-token loss -s
    mask = [[1, 1], [1, 0]]
    G, L_max = 2, 2
    modes = {
        "seq (GRPO)": [[1 / (G * 2), 1 / (G * 2)], [1 / (G * 1), 0]],
        "token (DAPO)": [[1 / 3, 1 / 3], [1 / 3, 0]],
        "constant (Dr. GRPO)": [[1 / (G * L_max)] * 2, [1 / (G * L_max), 0]],
    }
    fig, ax = canvas(27, 8.6)
    text(
        ax,
        (13.5, 8.35),
        "Same per-token losses, three divisors: each mode gives each token a different weight",
        size=11.5,
        weight="bold",
    )
    cells = [[KEY if m else MASKED for m in row] for row in mask]
    matrix(
        ax,
        (0.6, 3.2),
        2,
        2,
        values=[
            [f"{v:+.3f}" if m else "pad" for v, m in zip(r, mr)]
            for r, mr in zip(loss, mask)
        ],
        cell_colors=cells,
        label="per-token loss −s",
        shape="(N, L) = (2, 2)",
        fontsize=8,
    )
    text(ax, (0.4, 4.7), "o₁", size=9, ha="right")
    text(ax, (0.4, 3.7), "o₂", size=9, ha="right")
    text(
        ax,
        (1.6, 2.1),
        "o₁ correct, 2 tokens\no₂ wrong, 1 token",
        size=8.5,
        color="#555",
    )
    results = {}
    for index, (name, weights) in enumerate(modes.items()):
        x = 5.8 + index * 7.2
        frac = [
            [f"{w:.3f}" if mask[r][c] else "0" for c, w in enumerate(row)]
            for r, row in enumerate(weights)
        ]
        colors = [
            [OUTPUT if mask[r][c] else MASKED for c in range(2)] for r in range(2)
        ]
        matrix(
            ax,
            (x, 3.2),
            2,
            2,
            values=frac,
            cell_colors=colors,
            label=name,
            fontsize=8.5,
        )
        total = sum(weights[r][c] * loss[r][c] for r in range(2) for c in range(2))
        results[name] = total
        wrong_share = weights[1][0] / sum(
            weights[r][c] for r in range(2) for c in range(2) if mask[r][c]
        )
        text(ax, (x + 1, 2.4), f"loss = {total:+.4f}", size=9.5, weight="bold")
        text(
            ax,
            (x + 1, 1.65),
            f"the 1-token wrong output\ngets {wrong_share:.0%} of the weight",
            size=8.5,
            color="#555",
        )
        text(
            ax,
            (x + 3.3, 4.2),
            {0: "1 / (G·|o_i|)", 1: "1 / Σ|o_i|", 2: "1 / (G·L_max)"}[index],
            size=9,
            ha="left",
            color=OUTPUT,
        )
    text(
        ax,
        (13.5, 0.4),
        "seq: a token of a short output counts more.  token and constant: every real token "
        "counts the same (constant does not depend on the batch).",
        size=9,
    )
    save(fig, NB, "aggregation_weights")
    return results


# --------------------------------------------------------------------- 9. length bias
def length_bias():
    """Why seq mode lengthens wrong outputs, and the measured drift (Section 7 output)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 3.5), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.1])
    )
    ax = axes[0]
    lengths = np.arange(1, 21)
    ax.plot(
        lengths,
        1 / lengths,
        "o-",
        color=OUTPUT,
        ms=3,
        label="seq: weight of one token = 1/|o_i|",
    )
    ax.axhline(1 / 8, color=KEY, label="constant: the same weight for all")
    ax.set_xlabel("output length |o_i|")
    ax.set_ylabel("weight of each token")
    ax.text(
        9,
        0.55,
        "wrong output (Â < 0):\nmore tokens → each token\nis punished less",
        fontsize=8.5,
        color=BAD,
    )
    ax.set_title("in seq mode a long output dilutes its advantage", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.42))
    # measured, from solutions/23_grpo.ipynb (the 🔬 cell "the division by |o_i|")
    ax = axes[1]
    modes = ["seq", "token", "constant"]
    wrong = [-0.0392, -0.0001, 0.0000]
    correct = [0.0398, 0.0000, -0.0000]
    pos = np.arange(3)
    ax.bar(pos - 0.18, wrong, 0.36, color=BAD, label="stop logit of wrong outputs")
    ax.bar(pos + 0.18, correct, 0.36, color=GOOD, label="stop logit of correct outputs")
    ax.axhline(0, color="#888", linewidth=0.8)
    ax.set_xticks(pos, modes)
    ax.set_ylabel("expected step on the stop logit")
    ax.text(
        -0.18,
        -0.0392 - 0.004,
        "−0.039\nwrong: longer",
        ha="center",
        va="top",
        fontsize=8,
    )
    ax.text(
        0.18,
        0.0398 + 0.002,
        "+0.040\ncorrect: shorter",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    ax.text(1.5, 0.012, "0 within the error", ha="center", fontsize=8.5)
    ax.set_ylim(-0.062, 0.065)
    ax.set_title("measured: reward does not depend on length", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle(
        "The length bias of the per-output mean, and its fix",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "length_bias")


# --------------------------------------------------------------------- 10. useless groups
def useless_groups():
    """P(all G rewards equal) as a function of p, and the measured fraction (Section 7 output)."""
    p = np.linspace(0, 1, 400)
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.4), dpi=150, gridspec_kw=dict(width_ratios=[1.2, 1])
    )
    ax = axes[0]
    for G, color in [(4, MASKED), (16, QUERY), (64, OUTPUT)]:
        ax.plot(
            p, p**G + (1 - p) ** G, color=color if G != 4 else "#999", label=f"G = {G}"
        )
    ax.set_xlabel("success rate p of one question")
    ax.set_ylabel("P(all G rewards equal)")
    ax.set_title("p^G + (1 − p)^G: a zero-advantage group", fontsize=10)
    ax.text(0.03, 0.55, "too hard:\nall wrong", fontsize=8.5)
    ax.text(0.8, 0.55, "too easy:\nall correct", fontsize=8.5)
    ax.legend(fontsize=8, loc="upper center")
    # measured, from solutions/23_grpo.ipynb (the 🔬 cell "groups with zero advantage")
    ax = axes[1]
    names = ["weak SFT\n(150 steps)", "SFT\n(200 steps)", "after GRPO"]
    rates = [4.4, 14.1, 28.0]
    useless = [54.9, 21.1, 7.8]
    bars = ax.bar(names, useless, color=[BAD, KEY, GOOD])
    for bar, u, r in zip(bars, useless, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            u + 1.5,
            f"{u}%\n(mean p {r}%)",
            ha="center",
            fontsize=8.5,
        )
    ax.set_ylim(0, 72)
    ax.set_ylabel("useless groups, G = 16 (%)")
    ax.set_title("measured on 200 test questions", fontsize=10)
    fig.suptitle(
        "A question gives no gradient when its whole group agrees",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "useless_groups")


# --------------------------------------------------------------------- 11. pass@k
def pass_at_k_draw():
    """n = 10 samples, c = 3 correct, k = 4: the probability that k draws are all wrong."""
    n, c, k = 10, 3, 4
    all_wrong = math.comb(n - c, k) / math.comb(n, k)
    product = math.prod(1 - k / i for i in range(n - c + 1, n + 1))
    assert abs(all_wrong - product) < 1e-12
    fig = plt.figure(figsize=(12, 3.6), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    samples = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    matrix(
        ax,
        (0.5, 3.6),
        1,
        n,
        values=[["✓" if s else "✗" for s in samples]],
        cell_colors=[[GOOD if s else MASKED for s in samples]],
        label=f"n = {n} samples of one problem, c = {c} correct",
    )
    text(
        ax,
        (0.5, 2.8),
        f"pick k = {k} of them at random, without replacement:",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (0.5, 2.0),
        f"P(all {k} wrong) = C({n - c},{k}) / C({n},{k}) = {math.comb(n - c, k)} / {math.comb(n, k)} = {all_wrong:.4f}",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (0.5, 1.25),
        "product form: (1 − 4/8)(1 − 4/9)(1 − 4/10) = 0.5 · 0.556 · 0.6 = "
        f"{product:.4f}",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (0.5, 0.45),
        f"pass@{k} = 1 − {all_wrong:.4f} = {1 - all_wrong:.4f}",
        size=10,
        ha="left",
        weight="bold",
        color=OUTPUT,
    )
    # bias of the plug-in estimate, n = 16, p = 0.15 (the check cell of Exercise 7)
    ax = fig.add_subplot(grid[1])
    n2, p = 16, 0.15
    pmf = [math.comb(n2, i) * p**i * (1 - p) ** (n2 - i) for i in range(n2 + 1)]
    ks = np.arange(1, n2 + 1)
    true = 1 - (1 - p) ** ks
    plug = [sum(pr * (1 - (1 - i / n2) ** kk) for i, pr in enumerate(pmf)) for kk in ks]
    ax.plot(ks, true, "o-", color=GOOD, ms=3, label="true = E[unbiased estimator]")
    ax.plot(ks, plug, "s-", color=BAD, ms=3, label="E[plug-in 1 − (1 − c/n)^k]")
    ax.set_xlabel("k")
    ax.set_ylabel("pass@k")
    ax.set_title(f"n = {n2}, p = {p}: the plug-in is too low", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, NB, "pass_at_k")
    return all_wrong, plug[3], plug[7]


# --------------------------------------------------------------------- 12. test-time gaps
def test_time_gaps():
    """The GRPO − SFT gap of pass@k and maj@k as k grows (Section 8 output)."""
    # numbers: solutions/23_grpo.ipynb, the table of the 🔬 cell of Section 8
    ks = [1, 2, 4, 8, 16, 32, 64]
    pass_sft = [14.1, 25.6, 43.0, 63.8, 81.5, 92.0, 96.5]
    pass_grpo = [28.0, 46.2, 67.1, 84.0, 93.4, 97.5, 99.0]
    maj_sft = [10.5, 10.5, 17.0, 20.0, 19.0, 24.5, 25.0]
    maj_grpo = [31.5, 32.0, 39.5, 44.0, 48.0, 47.5, 51.5]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), dpi=150)
    ax = axes[0]
    ax.plot(ks, pass_sft, "o-", color=QUERY, label="pass@k, SFT")
    ax.plot(ks, pass_grpo, "o-", color=OUTPUT, label="pass@k, GRPO")
    ax.plot(ks, maj_sft, "s--", color=QUERY, label="maj@k, SFT")
    ax.plot(ks, maj_grpo, "s--", color=OUTPUT, label="maj@k, GRPO")
    ax.set_ylabel("solved (%)")
    ax.set_title("the four curves", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(
        ks,
        np.subtract(pass_grpo, pass_sft),
        "o-",
        color=WEIGHT,
        label="pass@k gap (coverage)",
    )
    ax.plot(
        ks,
        np.subtract(maj_grpo, maj_sft),
        "s-",
        color=HIGHLIGHT,
        label="maj@k gap (voting)",
    )
    ax.set_ylabel("GRPO − SFT (points)")
    ax.set_title("the gain of RL, by k", fontsize=10)
    ax.set_ylim(0, 32)
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("k (samples per problem)")
    fig.suptitle(
        "RL makes the right answer more frequent (maj@k gap stays) but adds few new ones "
        "(pass@k gap closes)",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "test_time_gaps")


# --------------------------------------------------------------------- 13. R1 recipe
def r1_recipe():
    """The training stages of DeepSeek-R1-Zero and DeepSeek-R1 (DeepSeek-R1 §2, §3)."""
    fig, ax = canvas(28, 8.2)
    text(
        ax,
        (14, 7.95),
        "DeepSeek-R1: RL alone works (R1-Zero), the product adds SFT around it",
        size=11.5,
        weight="bold",
    )
    base = "#EEEEEE"
    rl_c = "#E7E3F2"
    sft_c = "#DCE6F2"
    box(ax, (0.2, 5.0), 4.2, 1.6, "DeepSeek-V3-Base", color=base, size=9)
    box(
        ax,
        (6.0, 5.0),
        6.0,
        1.6,
        "GRPO, rule rewards\n(accuracy + format)",
        color=rl_c,
        size=9,
    )
    box(ax, (13.6, 5.0), 4.2, 1.6, "R1-Zero", color="#F6E3D6", size=9, weight="bold")
    arrow(ax, (4.45, 5.8), (5.95, 5.8))
    arrow(ax, (12.05, 5.8), (13.55, 5.8))
    text(
        ax,
        (18.3, 5.8),
        "AIME pass@1: 15.6% → 77.9%,\nbut poor readability, language mixing",
        size=8.5,
        ha="left",
    )
    steps = [
        ("1. cold-start SFT\n(thousands of\nreadable CoTs)", sft_c),
        ("2. RL: rule rewards\n+ language\nconsistency", rl_c),
        ("3. rejection sampling:\n~600k reasoning\n+ ~200k other → SFT", sft_c),
        ("4. RL: rules +\nreward models,\nτ = 0.7", rl_c),
    ]
    box(ax, (0.2, 1.4), 4.2, 1.8, "DeepSeek-V3-Base", color=base, size=9)
    x = 5.6
    prev = 4.45
    for label, color in steps:
        arrow(ax, (prev, 2.3), (x - 0.05, 2.3))
        box(ax, (x, 1.2), 4.6, 2.2, label, color=color, size=8.5)
        prev = x + 4.65
        x += 5.4
    arrow(ax, (prev, 2.3), (prev + 1.0, 2.3))
    text(ax, (prev + 1.1, 2.3), "R1", size=10, ha="left", weight="bold")
    arrow(ax, (18.4, 1.15), (18.4, 0.35), color=WEIGHT)
    text(
        ax,
        (18.9, 0.5),
        "the 800k samples also distill smaller Qwen2.5 / Llama models (SFT only)",
        size=8.5,
        ha="left",
        color=WEIGHT,
    )
    text(ax, (0.2, 7.0), "R1-Zero (§2)", size=10, ha="left", weight="bold")
    text(ax, (0.2, 3.8), "R1 (§3, Figure 2)", size=10, ha="left", weight="bold")
    save(fig, NB, "r1_recipe")


if __name__ == "__main__":
    grpo_step_flow()
    print("advantages:", group_advantages_grid().round(3).tolist())
    baseline_noise()
    print("std weight, c = 1 of 16:", round(std_weight(), 3))
    clipped_surrogate_plot()
    clip_higher()
    kl_estimators()
    print("aggregation:", {k: round(v, 4) for k, v in aggregation_weights().items()})
    length_bias()
    useless_groups()
    print("pass@k:", [round(v, 4) for v in pass_at_k_draw()])
    test_time_gaps()
    r1_recipe()
    print("saved the figures of notebook 23")
