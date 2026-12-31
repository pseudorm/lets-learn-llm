"""Figures of notebook 22 (preference alignment). Run: .venv/bin/python figures/fig_22.py

The bandit of the notebook (Exercise 3 check cell) is recomputed here:
pi_ref = softmax([1, 0.5, 0.2, 0, -0.5, -1]), r = [0, 1, -0.5, 2, 0.5, -1], beta = 0.5.
Measured numbers are copied from solutions/22_preference_alignment.ipynb; each
function says which cell they come from.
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
    text,
)

NB = "22"

REF = np.exp([1.0, 0.5, 0.2, 0.0, -0.5, -1.0])
REF = REF / REF.sum()
R = np.array([0.0, 1.0, -0.5, 2.0, 0.5, -1.0])
BETA = 0.5
ANSWERS = [f"y{i}" for i in range(6)]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_sigmoid(z):
    return -np.logaddexp(0, -z)


def optimal_policy(ref, r, beta):
    logits = np.log(ref) + r / beta
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def kl(p, q):
    mask = p > 0
    return float((p[mask] * (np.log(p[mask]) - np.log(q[mask]))).sum())


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------- 1. pipeline
def pipeline():
    """RLHF with PPO (3 stages, 4 models in training) next to DPO (2 models, fixed data)."""
    fig, ax = canvas(26, 11)
    text(
        ax,
        (13, 10.7),
        "RLHF trains a reward model and then runs RL; DPO trains the policy on the comparisons",
        size=11,
        weight="bold",
    )
    text(ax, (0.3, 9.4), "RLHF (InstructGPT)", size=10.5, ha="left", weight="bold")
    stages = [
        (0.3, "1. SFT\ndemonstrations → π_SFT", "#EEEEEE"),
        (6.9, "2. reward model\ncomparisons → r_φ\n(BT loss, Section 2)", "#FBE5D6"),
        (13.5, "3. RL with PPO\nmax E[r_φ] − β·KL\n(Sections 3 and 6)", "#DCE6F2"),
    ]
    for x, label, color in stages:
        box(ax, (x, 6.2), 5.6, 2.5, label, color=color, size=9)
    arrow(ax, (5.95, 7.45), (6.85, 7.45))
    arrow(ax, (12.55, 7.45), (13.45, 7.45))
    arrow(ax, (19.15, 7.45), (20.1, 7.45))
    box(ax, (20.1, 6.7), 2.4, 1.5, "π_θ", color="#E8E0F0", weight="bold")
    text(
        ax,
        (16.3, 5.6),
        "in memory during stage 3: policy, reference,\nreward model, value model;"
        " samples new answers",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(ax, (0.3, 4.0), "DPO (Section 4)", size=10.5, ha="left", weight="bold")
    box(
        ax,
        (0.3, 0.8),
        5.6,
        2.5,
        "1. SFT\ndemonstrations → π_SFT",
        color="#EEEEEE",
        size=9,
    )
    box(
        ax,
        (6.9, 0.8),
        12.2,
        2.5,
        "2. DPO: the BT loss with the implicit reward β·log(π_θ / π_ref)\n"
        "on the same comparisons, as supervised learning",
        color="#E2F0D9",
        size=9,
    )
    arrow(ax, (5.95, 2.05), (6.85, 2.05))
    arrow(ax, (19.15, 2.05), (20.1, 2.05))
    box(ax, (20.1, 1.3), 2.4, 1.5, "π_θ", color="#E8E0F0", weight="bold")
    text(
        ax,
        (13.0, 0.25),
        "in memory: policy and reference (or only its precomputed log-probs); no sampling",
        size=8.5,
        color=VALUE,
    )
    save(fig, NB, "pipeline")


# --------------------------------------------------------------------- 2. Bradley-Terry
def bt_loss():
    """p(win) = σ(Δr), and the loss −log σ(Δr) with its gradient."""
    z = np.linspace(-6, 6, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    ax = axes[0]
    ax.plot(z, sigmoid(z), color=QUERY, lw=2)
    for dz in [-2, 0, 1, 3]:
        p = sigmoid(dz)
        ax.plot([dz], [p], "o", color=QUERY)
        ax.annotate(
            f"Δr = {dz}: {p:.2f}",
            (dz, p),
            xytext=(8, -14 if dz > 0 else 8),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.set_xlabel("reward difference Δr = r(y₁) − r(y₂)")
    ax.set_ylabel("p(y₁ ≻ y₂)")
    ax.set_title(
        "Bradley-Terry: only the difference of the scores matters", fontsize=10
    )
    clean(ax)

    ax = axes[1]
    ax.plot(z, -log_sigmoid(z), color=HIGHLIGHT, lw=2, label="loss −log σ(Δr)")
    ax.plot(z, sigmoid(-z), color=WEIGHT, lw=2, ls="--", label="|gradient| = σ(−Δr)")
    ax.axhline(np.log(2), color="#888", ls=":")
    ax.annotate(
        "log 2 = 0.693 at Δr = 0",
        (0, np.log(2)),
        xytext=(-5.8, 1.6),
        fontsize=8.5,
        color="#555",
        arrowprops=dict(arrowstyle="-", color="#888", lw=0.8),
    )
    ax.text(
        -3.2,
        5.3,
        "wrong order: the loss grows\nlike −Δr, the gradient is ≈ 1",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    ax.text(
        1.6,
        1.6,
        "right order: loss and\ngradient fade to 0",
        fontsize=8.5,
        color=WEIGHT,
    )
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("Δr = r_w − r_l")
    ax.set_title(
        "The BT loss is logistic regression with the label 'w wins'", fontsize=10
    )
    ax.legend(fontsize=8.5, loc="upper right")
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "bt_loss")


# --------------------------------------------------------------------- 3. reward-model accuracy
def rm_accuracy():
    """Test pair accuracy with 95% CI. From the outputs of the reward-head cells in Section 2."""
    rows = [
        ("longer answer", 46.2, 38.1, 54.4, MASKED),
        ("higher sum log p", 45.0, 37.5, 53.1, MASKED),
        ("higher mean log p", 53.8, 46.2, 61.9, MASKED),
        ("reward head (trained)", 61.9, 54.4, 69.4, KEY),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    for i, (_name, acc, low, high, color) in enumerate(rows):
        ax.barh(i, acc, color=color, alpha=0.9)
        ax.plot([low, high], [i, i], color=TEXT, lw=1.5)
        ax.plot([low, high], [i, i], "|", color=TEXT, ms=10)
        ax.text(
            high + 1,
            i,
            f"{acc:.1f}%  ({low:.1f} – {high:.1f})",
            va="center",
            fontsize=8.5,
        )
    ax.axvline(50, color=HIGHLIGHT, ls="--")
    ax.text(50.5, 3.55, "chance", color=HIGHLIGHT, fontsize=8.5)
    ax.axvline(94.2, color=KEY, ls=":")
    ax.text(
        93.5,
        1.5,
        "reward head on its\n240 train pairs:\n94.2%",
        color=KEY,
        fontsize=8.5,
        ha="right",
    )
    ax.set_yticks(range(4), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("test pair accuracy, 160 pairs (bar: mean, line: 95% CI)")
    ax.set_title(
        "Only the trained head is clearly above chance, and it is far below its train accuracy",
        fontsize=9.5,
    )
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "rm_accuracy")


# --------------------------------------------------------------------- 4. π* as a tilt
def optimal_tilt():
    """Worked example of DPO Eq. 4 on the bandit, β = 0.5."""
    weights = REF * np.exp(R / BETA)
    Z = weights.sum()
    pi_star = weights / Z
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), dpi=150)
    panels = [
        (REF, "π_ref(y)", QUERY, "{:.3f}"),
        (weights, f"π_ref(y) · e^(r/β)   (sum Z = {Z:.2f})", KEY, "{:.2f}"),
        (pi_star, "π*(y) = π_ref · e^(r/β) / Z", OUTPUT, "{:.3f}"),
    ]
    for ax, (values, name, color, fmt) in zip(axes, panels):
        bars = ax.bar(range(6), values, color=color, alpha=0.85)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + 0.4,
                v,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(
            range(6), [f"{a}\nr={r:g}" for a, r in zip(ANSWERS, R)], fontsize=8
        )
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, values.max() * 1.18)
        clean(ax)
    axes[1].text(
        -0.4,
        weights.max() * 0.75,
        "y3 (r = 2): × e⁴ = ×54.6\ny5 (r = −1): × e⁻² = ×0.14",
        fontsize=8.5,
        ha="left",
        color=KEY,
    )
    fig.suptitle(
        "π* is π_ref re-weighted by e^(r/β) and normalized: y3 goes from 13% to 76% (β = 0.5)",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "optimal_tilt")
    return Z, pi_star


# --------------------------------------------------------------------- 5. β sweep
def beta_sweep():
    """π* for each β of the 🔬 table, and the reward-KL frontier."""
    betas_table = [10.0, 2.0, 1.0, 0.5, 0.2, 0.05]
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 3.8), dpi=150, gridspec_kw=dict(width_ratios=[1.1, 1])
    )
    ax = axes[0]
    grid = np.array([optimal_policy(REF, R, b) for b in betas_table])
    ax.imshow(grid, cmap="Purples", vmin=0, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(6):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if grid[i, j] > 0.5 else TEXT,
            )
    ax.set_xticks(
        range(6), [f"{a} (r={r:g})" for a, r in zip(ANSWERS, R)], fontsize=7.5
    )
    ax.set_yticks(range(len(betas_table)), [f"β = {b:g}" for b in betas_table])
    ax.set_title("π* for each β (rows): mass flows to y3 as β falls", fontsize=10)

    ax = axes[1]
    dense = np.geomspace(20, 0.02, 200)
    kls = [kl(optimal_policy(REF, R, b), REF) for b in dense]
    rewards = [(optimal_policy(REF, R, b) * R).sum() for b in dense]
    ax.plot(kls, rewards, color=OUTPUT, lw=2)
    for b in betas_table:
        p = optimal_policy(REF, R, b)
        ax.plot(kl(p, REF), (p * R).sum(), "o", color=OUTPUT)
        offset = {0.2: (-30, -14), 0.05: (4, -14)}.get(b, (6, -12))
        ax.annotate(
            f"β={b:g}",
            (kl(p, REF), (p * R).sum()),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(2.0, color="#888", ls=":")
    ax.text(0.05, 2.04, "best single answer r = 2", fontsize=8, color="#555")
    ax.set_xlabel("KL(π* ‖ π_ref)")
    ax.set_ylabel("E[r] under π*")
    ax.set_title("The frontier: more reward costs more KL", fontsize=10)
    ax.set_ylim(0.3, 2.2)
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "beta_sweep")


# --------------------------------------------------------------------- 6. the implicit reward
def implicit_reward():
    """β log(π*/π_ref) equals r minus the same constant β log Z for every answer."""
    Z = (REF * np.exp(R / BETA)).sum()
    pi_star = optimal_policy(REF, R, BETA)
    implicit = BETA * np.log(pi_star / REF)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    x = np.arange(6)
    ax.bar(x - 0.2, R, 0.4, color=KEY, label="true reward r(y)")
    ax.bar(
        x + 0.2, implicit, 0.4, color=OUTPUT, label="implicit reward β·log(π*/π_ref)"
    )
    for i in range(6):
        ax.annotate(
            "",
            xy=(i, implicit[i]),
            xytext=(i, R[i]),
            arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT, lw=1),
        )
        ax.text(
            i + 0.2,
            implicit[i] - 0.08,
            f"{implicit[i]:.2f}",
            ha="center",
            va="top",
            fontsize=7.5,
        )
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(x, ANSWERS)
    ax.set_ylim(-2.6, 3.4)
    ax.text(
        2.5,
        3.3,
        f"every red arrow is −β·log Z = −{BETA * np.log(Z):.3f}\n"
        f"example: r̂(y3) − r̂(y1) = {implicit[3]:.3f} − ({implicit[1]:.3f})"
        f" = {implicit[3] - implicit[1]:.3f} = r(y3) − r(y1)\n"
        "a BT model sees only differences: Z cancels",
        fontsize=8.5,
        ha="center",
        va="top",
        color=HIGHLIGHT,
    )
    ax.legend(fontsize=8.5, loc="lower left")
    ax.set_title(
        "DPO Eq. 5 on the bandit (β = 0.5): the log-ratio IS the reward, shifted by a constant",
        fontsize=10,
    )
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "implicit_reward")
    return implicit


# --------------------------------------------------------------------- 7. the DPO weight
def dpo_weight():
    """The weight σ(−u) of the DPO gradient, and the training traces of the 🔬 cell of Section 4."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    ax = axes[0]
    u = np.linspace(-4, 4, 300)
    ax.plot(u, sigmoid(-u), color=VALUE, lw=2, label="DPO: weight σ(−u)")
    ax.plot(
        u, np.ones_like(u), color=HIGHLIGHT, lw=2, ls="--", label="no weight: always 1"
    )
    ax.set_xlabel("u = r̂(y_w) − r̂(y_l), the current implicit margin")
    ax.set_ylabel("size of the push on this pair")
    ax.text(
        1.3,
        0.35,
        "pair already in order:\nDPO stops pushing",
        fontsize=8.5,
        color=VALUE,
    )
    ax.text(-3.9, 0.6, "pair in the wrong order:\nfull push", fontsize=8.5, color=VALUE)
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title("The weight turns off the update on solved pairs", fontsize=10)
    clean(ax)

    # From the output of the 🔬 cell "DPO finds π*, and the version without the weight degenerates"
    ax = axes[1]
    steps = [100, 300, 1000, 3000]
    dpo_kl_star = [0.71631, 0.23083, 0.01207, 0.00004]
    now_kl_star = [0.24463, 0.07131, 0.24481]
    dpo_max = [0.330, 0.467, 0.697, 0.759]
    now_max = [0.459, 0.766, 0.994]
    ax.plot(steps, dpo_max, "o-", color=VALUE, label="DPO")
    ax.plot(steps[:3], now_max, "s--", color=HIGHLIGHT, label="no weight")
    ax.axhline(0.762, color=OUTPUT, ls=":")
    ax.text(
        3200,
        0.775,
        "π*(y3) = 0.762",
        fontsize=8.5,
        color=OUTPUT,
        ha="right",
        va="bottom",
    )
    for s, v, k in zip(steps, dpo_max, dpo_kl_star):
        ax.annotate(
            f"{k:g}",
            (s, v),
            xytext=(4, -13),
            textcoords="offset points",
            fontsize=7.5,
            color=VALUE,
        )
    for s, v, k in zip(steps[:3], now_max, now_kl_star):
        ax.annotate(
            f"{k:g}",
            (s, v),
            xytext=(-12, 8),
            textcoords="offset points",
            fontsize=7.5,
            color=HIGHLIGHT,
        )
    ax.text(110, 1.02, "numbers at the points: KL(π ‖ π*)", fontsize=8, color="#555")
    ax.set_xscale("log")
    ax.set_ylim(0.2, 1.08)
    ax.set_xlabel("gradient step")
    ax.set_ylabel("largest probability of π")
    ax.set_title(
        "Measured: DPO settles on π*, the unweighted loss collapses", fontsize=10
    )
    ax.legend(fontsize=8.5, loc="lower right")
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "dpo_weight")


# --------------------------------------------------------------------- 8. sequence_logps
def sequence_logps_shift():
    """Which logits score which token, and which positions the mask keeps. T = 8."""
    fig, ax = canvas(23, 10.5)
    text(
        ax,
        (11.5, 10.2),
        "sequence_logps: the logits at t score the token at t + 1, so shift the targets AND the mask",
        size=11,
        weight="bold",
    )
    tokens = ["P", "P", "P", "C", "C", "C", "C", "pad"]
    mask = [0, 0, 0, 1, 1, 1, 1, 0]
    x0 = 6
    for t in range(8):
        text(ax, (x0 + t + 0.5, 9.3), f"t={t}", size=8, color="#666")
    text(ax, (0.2, 8.5), "input_ids  (T)", size=9, ha="left")
    matrix(
        ax,
        (x0, 8.0),
        1,
        8,
        values=[tokens],
        cell_colors=[
            [
                (
                    QUERY
                    if m == 0 and tok != "pad"
                    else (MASKED if tok == "pad" else VALUE)
                )
                for tok, m in zip(tokens, mask)
            ]
        ],
    )
    text(ax, (0.2, 7.0), "completion_mask", size=9, ha="left")
    matrix(
        ax,
        (x0, 6.5),
        1,
        8,
        values=[mask],
        cell_colors=[[VALUE if m else MASKED for m in mask]],
    )

    # shifted rows
    text(ax, (0.2, 4.7), "logits[:, :-1]  (T−1, V)", size=9, ha="left")
    matrix(ax, (x0, 4.2), 1, 7, values=[[f"ℓ{t}" for t in range(7)]], color=WEIGHT)
    text(ax, (0.2, 3.4), "targets = ids[:, 1:]", size=9, ha="left")
    matrix(
        ax,
        (x0, 2.9),
        1,
        7,
        values=[tokens[1:]],
        cell_colors=[
            [
                (
                    QUERY
                    if m == 0 and tok != "pad"
                    else (MASKED if tok == "pad" else VALUE)
                )
                for tok, m in zip(tokens[1:], mask[1:])
            ]
        ],
    )
    text(
        ax, (0.2, 2.1), "mask[:, 1:]  ✓", size=9, ha="left", color=VALUE, weight="bold"
    )
    matrix(
        ax,
        (x0, 1.6),
        1,
        7,
        values=[mask[1:]],
        cell_colors=[[VALUE if m else MASKED for m in mask[1:]]],
    )
    text(
        ax,
        (0.2, 0.8),
        "mask[:, :-1]  ✗",
        size=9,
        ha="left",
        color=HIGHLIGHT,
        weight="bold",
    )
    matrix(
        ax,
        (x0, 0.3),
        1,
        7,
        values=[mask[:-1]],
        cell_colors=[[HIGHLIGHT if m else MASKED for m in mask[:-1]]],
    )
    for t in range(7):
        arrow(ax, (x0 + t + 0.5, 4.2), (x0 + t + 0.5, 3.9), color="#999", width=0.8)
    arrow(ax, (x0 + 8.6, 8.5), (x0 + 7.6, 3.4), curve=-0.3, color=QUERY)
    text(
        ax,
        (x0 + 9.9, 6.3),
        "drop the first token:\neach id moves 1 left",
        size=8.5,
        ha="left",
        color=QUERY,
    )
    text(
        ax,
        (15.0, 4.6),
        "log_softmax(ℓt), then gather the\nlog-prob of the target below it",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (15.0, 2.3),
        "✓ keeps ℓ2 … ℓ5: the 4 predictions\n   of the 4 completion tokens",
        size=8.5,
        ha="left",
        color=VALUE,
    )
    text(
        ax,
        (15.0, 0.75),
        "✗ keeps ℓ3 … ℓ6: misses the first C,\n   and scores the pad after the last C",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(ax, (20.5, 8.5), "P prompt   C completion", size=8.5, color="#555")
    save(fig, NB, "sequence_logps_shift")


# --------------------------------------------------------------------- 9. length bias
def length_bias():
    """A worked example: the sum of token log-probs punishes length, the mean does not."""
    short = [-1.0, -1.0, -1.0]
    long = [-0.6] * 8
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), dpi=150, sharey=True)
    for ax, values, name, color in [
        (axes[0], short, "answer A: 3 tokens, each log p = −1.0", KEY),
        (axes[1], long, "answer B: 8 tokens, each log p = −0.6", QUERY),
    ]:
        ax.bar(range(len(values)), values, color=color, alpha=0.85)
        ax.set_xlim(-0.6, 7.6)
        ax.set_ylim(-1.3, 0.2)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_xlabel("completion token")
        ax.set_title(name, fontsize=10)
        s, m = sum(values), sum(values) / len(values)
        ax.text(
            7.4,
            -1.15,
            f"sum = {s:.1f}    mean = {m:.1f}",
            ha="right",
            fontsize=9.5,
            weight="bold",
            color=color,
        )
        clean(ax)
    axes[0].set_ylabel("log p of the token")
    fig.suptitle(
        "B is more confident at every token, but the sum prefers A (−3.0 > −4.8); the mean prefers B",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "length_bias")


# --------------------------------------------------------------------- 10. SimPO and KTO
def simpo_kto():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    ax = axes[0]
    d = np.linspace(-2, 3, 300)
    beta = 2.0
    for gamma, color, style in [(0.0, "#888", "--"), (1.0, QUERY, "-")]:
        ax.plot(
            d,
            -log_sigmoid(beta * d - gamma),
            color=color,
            ls=style,
            lw=2,
            label=f"γ = {gamma:g}",
        )
    tie = -log_sigmoid(-1.0)
    ax.plot([0], [tie], "o", color=QUERY)
    ax.annotate(
        f"tie, γ = 1: {tie:.3f}",
        (0, tie),
        xytext=(10, 6),
        textcoords="offset points",
        fontsize=8.5,
        color=QUERY,
    )
    ax.plot([0], [np.log(2)], "o", color="#888")
    ax.annotate(
        "tie, γ = 0: log 2",
        (0, np.log(2)),
        xytext=(-95, -16),
        textcoords="offset points",
        fontsize=8.5,
        color="#555",
    )
    ax.set_xlabel("ℓ̄_w − ℓ̄_l  (difference of mean log-probs per token)")
    ax.set_ylabel("SimPO loss")
    ax.set_title(
        "SimPO (β = 2): γ shifts the curve, so a tie is not enough", fontsize=10
    )
    ax.legend(fontsize=8.5)
    clean(ax)

    ax = axes[1]
    x = np.linspace(-40, 40, 400)  # r_theta - z0
    b = 0.1
    ax.plot(
        x, sigmoid(b * x), color=VALUE, lw=2, label="desirable: v = λ_D σ(β(r_θ − z₀))"
    )
    ax.plot(
        x,
        sigmoid(-b * x),
        color=HIGHLIGHT,
        lw=2,
        label="undesirable: v = λ_U σ(β(z₀ − r_θ))",
    )
    ax.axvline(0, color="#888", ls=":")
    ax.text(1, 0.03, "r_θ = z₀: v = 0.5,\nloss λ − v = 0.5", fontsize=8.5, color="#555")
    ax.set_xlabel("r_θ − z₀  = log(π_θ/π_ref) of the answer, minus the reference point")
    ax.set_ylabel("value v (loss = λ_y − v)")
    ax.set_title(
        "KTO (β = 0.1, λ = 1): each answer alone is judged against z₀", fontsize=10
    )
    ax.legend(fontsize=8, loc="center right")
    ax.set_ylim(-0.02, 1.12)
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "simpo_kto")


# --------------------------------------------------------------------- 11. offline methods
def offline_methods():
    """From the output of the 🔬 cell 'DPO and KTO both move far beyond SFT', with the frontier."""
    results = {
        "π_ref": (0.000, 0.393, "#888"),
        "SFT": (0.099, 0.740, WEIGHT),
        "KTO": (0.988, 1.519, KEY),
        "π*": (1.155, 1.702, OUTPUT),
        "DPO": (1.314, 1.773, VALUE),
    }
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    dense = np.geomspace(50, 0.02, 300)
    ax.plot(
        [kl(optimal_policy(REF, R, b), REF) for b in dense],
        [(optimal_policy(REF, R, b) * R).sum() for b in dense],
        color="#BBBBBB",
        lw=2,
        label="frontier of π* (all β)",
    )
    for name, (k, rew, color) in results.items():
        ax.plot(k, rew, "o", color=color, ms=9)
        ax.annotate(
            f"{name}  ({k:.2f}, {rew:.2f})",
            (k, rew),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
        )
    ax.set_xlabel("KL(π ‖ π_ref)")
    ax.set_ylabel("E[true r]")
    ax.set_xlim(-0.05, 2.2)
    ax.set_title(
        "Same 1558 comparisons, β = 0.5: SFT barely moves, DPO and KTO land near π*",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, loc="lower right")
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "offline_methods")


# --------------------------------------------------------------------- 12. per-token rewards
def kl_shaped_layout():
    """The check example of Exercise 6a: mask, cumsum, argmax, and where the score goes."""
    mask = np.array(
        [[0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 0, 0]]
    )
    count = mask.cumsum(-1)
    last = count.argmax(-1)
    score = [2.0, -1.0, 0.5]
    fig, ax = canvas(27, 7.4)
    text(
        ax,
        (13.5, 7.1),
        "Exercise 6a, the check example: find the last completion token of each row with no loop",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (0.5, 1.5),
        3,
        7,
        values=mask.tolist(),
        cell_colors=[[VALUE if v else MASKED for v in row] for row in mask],
        label="mask (B, T)",
        shape="(3, 7)",
    )
    arrow(ax, (7.8, 3.0), (9.2, 3.0), label="cumsum", label_offset=(0, 0.3))
    colors = [
        [
            HIGHLIGHT if c == last[r] else (QUERY if count[r, c] else MASKED)
            for c in range(7)
        ]
        for r in range(3)
    ]
    matrix(
        ax,
        (9.5, 1.5),
        3,
        7,
        values=count.tolist(),
        cell_colors=colors,
        label="running count",
        shape="argmax = first max = last 1",
    )
    for r in range(3):
        text(ax, (17.0, 1.5 + 2 - r + 0.5), f"→ {last[r]}", size=9, color=HIGHLIGHT)
    rew = [["" if not mask[r, c] else "−βΔ" for c in range(7)] for r in range(3)]
    for r in range(3):
        rew[r][last[r]] = f"−βΔ{score[r]:+g}"
        for c in range(7):
            if not mask[r, c]:
                rew[r][c] = "0"
    rc = [
        [
            HIGHLIGHT if c == last[r] else (OUTPUT if mask[r, c] else MASKED)
            for c in range(7)
        ]
        for r in range(3)
    ]
    matrix(
        ax,
        (18.5, 1.5),
        3,
        7,
        values=rew,
        cell_colors=rc,
        label="rewards (B, T)",
        fontsize=6.5,
        shape="score added at [rows, last]",
    )
    text(
        ax,
        (13.5, 0.15),
        "−βΔ = −β (log π − log π_ref) of that token;   each row sums to score − β·log(π/π_ref)",
        size=8.5,
        color="#555",
    )
    save(fig, NB, "kl_shaped_layout")


# --------------------------------------------------------------------- 13. PPO clip
def ppo_clip():
    eps = 0.2
    rho = np.linspace(0.3, 2.0, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7), dpi=150, sharey=False)
    for ax, A, color in [(axes[0], 1.0, VALUE), (axes[1], -1.0, HIGHLIGHT)]:
        surrogate = np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
        ax.plot(rho, rho * A, color="#BBBBBB", ls="--", label="unclipped ρ·A")
        ax.plot(rho, surrogate, color=color, lw=2.5, label="L_CLIP = min(ρA, clip(ρ)A)")
        ax.axvspan(1 - eps, 1 + eps, color="#F2F2F2")
        ax.axvline(1, color="#888", lw=0.8)
        flat = (1 + eps, 2.0) if A > 0 else (0.3, 1 - eps)
        ax.axvspan(*flat, color=color, alpha=0.08)
        # check-cell ratios: e^0.5 = 1.65 with A = 1, e^-0.5 = 0.61 with A = -1
        point = np.exp(0.5) if A > 0 else np.exp(-0.5)
        val = min(point * A, np.clip(point, 1 - eps, 1 + eps) * A)
        ax.plot(point, val, "o", color=color, ms=8)
        ax.annotate(
            f"ρ = {point:.2f}: flat, gradient 0",
            (point, val),
            xytext=(-20, 14 if A > 0 else -20),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
        )
        ax.set_xlabel("ratio ρ = π_θ / π_old")
        ax.set_title(
            f"A = {A:+g}: "
            + (
                "raising the token stops paying at ρ > 1.2"
                if A > 0
                else "lowering the token stops paying at ρ < 0.8"
            ),
            fontsize=10,
        )
        ax.legend(fontsize=8.5, loc="upper left" if A > 0 else "upper right")
        clean(ax)
    axes[0].set_ylabel("surrogate (PPO maximizes it)")
    fig.suptitle(
        "The PPO clip with ε = 0.2: gray band = trust region, tinted band = no gradient",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "ppo_clip")


# --------------------------------------------------------------------- 14. likelihood displacement
def likelihood_displacement():
    """From the output of the 🔬 cell of Section 7 (mean change of log p after DPO)."""
    groups = ["train (32 pairs)", "test (160 pairs)"]
    chosen = [0.47, -5.74]
    rejected = [-17.49, -10.86]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    x = np.arange(2)
    b1 = ax.bar(x - 0.2, chosen, 0.4, color=VALUE, label="chosen y_w")
    b2 = ax.bar(x + 0.2, rejected, 0.4, color=HIGHLIGHT, label="rejected y_l")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + 0.2,
                v + (0.4 if v >= 0 else -0.4),
                f"{v:+.2f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9,
            )
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(x, groups)
    ax.set_ylim(-21, 3)
    ax.set_ylabel("mean change of log π(y|x)")
    ax.text(
        1.45,
        -15.5,
        "the margin grows, but on test pairs\nlog p(chosen) fell in 82% of the pairs",
        fontsize=8.5,
        ha="right",
    )
    ax.set_title(
        "After DPO, both log-probabilities fall; the rejected one falls more",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, loc="lower center")
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "likelihood_displacement")


if __name__ == "__main__":
    pipeline()
    bt_loss()
    rm_accuracy()
    Z, pi_star = optimal_tilt()
    print("Z =", round(Z, 4), "pi* =", np.round(pi_star, 3))
    beta_sweep()
    print("implicit rewards:", np.round(implicit_reward(), 4))
    dpo_weight()
    sequence_logps_shift()
    length_bias()
    simpo_kto()
    offline_methods()
    kl_shaped_layout()
    ppo_clip()
    likelihood_displacement()
