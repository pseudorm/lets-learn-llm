"""Figures of notebook 03 (train a small GPT). Run: .venv/bin/python figures/fig_03.py

The measured numbers come from the outputs of solutions/03_train_gpt.ipynb. Each
function says which cell. The other numbers are computed here.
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

NB = "03"
GRAY = "#555555"
NS_COEFFS = (3.4445, -4.7750, 2.0315)
CUBIC_COEFFS = (1.5, -0.5, 0.0)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------- 1. the batch layout
def batch_layout():
    """A shard of 20 tokens cut into (B, T) = (2, 4) batches: x, y, the overlap, the tail."""
    B, T = 2, 4
    fig, ax = canvas(23, 12.2)
    text(
        ax,
        (11.5, 11.9),
        "One shard of 20 tokens, B = 2, T = 4: each batch reads B·T + 1 = 9 tokens, "
        "then pos moves by B·T = 8",
        size=10.5,
        weight="bold",
    )
    batch_colors = [QUERY, VALUE]
    colors = []
    for i in range(20):
        if i < 8:
            colors.append(batch_colors[0])
        elif i == 8:
            colors.append(HIGHLIGHT)
        elif i <= 16:
            colors.append(batch_colors[1])
        else:
            colors.append(MASKED)
    x0 = 1.5
    matrix(ax, (x0, 9.3), 1, 20, values=[list(range(20))], cell_colors=[colors])
    text(ax, (x0 - 0.3, 9.8), "shard", ha="right", size=9, color=GRAY)
    # windows
    ax.plot([x0, x0 + 9], [9.1, 9.1], color=batch_colors[0], lw=2.5)
    text(ax, (x0 + 4.5, 8.75), "batch 1 reads tokens 0..8", size=8.5)
    ax.plot([x0 + 8, x0 + 17], [10.5, 10.5], color=batch_colors[1], lw=2.5)
    text(ax, (x0 + 12.5, 10.85), "batch 2 reads tokens 8..16", size=8.5)
    text(ax, (x0 + 18.5, 8.75), "tail: never a target", size=8.5, color=GRAY)
    # grids
    for k, (start, ox) in enumerate([(0, 1.0), (8, 12.5)]):
        xs = [[start + r * T + c for c in range(T)] for r in range(B)]
        ys = [[v + 1 for v in row] for row in xs]
        cx = [[HIGHLIGHT if v == 8 else batch_colors[k] for v in row] for row in xs]
        cy = [[HIGHLIGHT if v == 8 else batch_colors[k] for v in row] for row in ys]
        matrix(
            ax, (ox, 4.2), B, T, values=xs, cell_colors=cx, label="x", shape="(B, T)"
        )
        matrix(
            ax,
            (ox + 5.5, 4.2),
            B,
            T,
            values=ys,
            cell_colors=cy,
            label="y",
            shape="(B, T)",
        )
        text(
            ax,
            (ox + 4.75, 7.6),
            f"batch {k + 1}:  pos = {start}  →  {start + 8}",
            size=9.5,
            weight="bold",
        )
        text(ax, (ox + 4.75, 5.2), "+1", size=10, color=GRAY)
    text(
        ax,
        (11.5, 2.4),
        "Red token 8: the last target of batch 1 is the first input of batch 2, "
        "so no token is lost between batches.",
        size=9,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (11.5, 1.6),
        "Row 1 continues row 0 (y[0, 3] = 4 = x[1, 0]): the rows are consecutive "
        "pieces of one stream.",
        size=9,
    )
    text(
        ax,
        (11.5, 0.8),
        "Batch 3 would need tokens 16..24, but the shard ends at 19: the loader "
        "moves to the next shard.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "batch_layout")


# --------------------------------------------------------------------- 2. sequential vs random
def token_coverage():
    """How often each token is a target in one epoch. Numbers: the 🔬 cell of Section 1."""
    # sequential: 99.4% once, the largest count is 1. random: 63.1% at least once,
    # 26.3% more than once. Thus never = 36.9%, exactly once = 63.1 - 26.3 = 36.8%.
    seq = [0.6, 99.4, 0.0]
    rnd = [100 - 63.1, 63.1 - 26.3, 26.3]
    # Poisson with the mean lam = 372 batches * 16 * 64 / 383,241 tokens = 0.994
    lam = 372 * 16 * 64 / 383241
    poisson = [
        100 * math.exp(-lam),
        100 * lam * math.exp(-lam),
        100 * (1 - math.exp(-lam) * (1 + lam)),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    labels = ["never a target", "a target once", "a target 2+ times"]
    colors = [MASKED, VALUE, HIGHLIGHT]
    for row, (_name, vals) in enumerate(
        [("sequential loader", seq), ("random windows", rnd)]
    ):
        left = 0
        for v, c, lab in zip(vals, colors, labels):
            ax.barh(row, v, left=left, color=c, label=lab if row == 0 else None)
            if v > 4:
                ax.text(
                    left + v / 2,
                    row,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if c != MASKED else TEXT,
                    fontsize=9,
                )
            left += v
    ax.set_yticks([0, 1], ["sequential loader", "random windows"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the training tokens, after the same 372 batches")
    ax.legend(
        ncol=3,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        frameon=False,
    )
    ax.set_title(
        "Same number of batches: the sequential loader uses each token once, "
        "random windows waste a third",
        fontsize=9.5,
    )
    ax.text(
        0.5,
        -0.48,
        f"Theory for random windows (Poisson, mean {lam:.3f} uses per token): "
        f"{poisson[0]:.1f}%, {poisson[1]:.1f}%, "
        f"{poisson[2]:.1f}%",
        ha="center",
        va="top",
        fontsize=7.5,
        color=GRAY,
        transform=ax.transAxes,
    )
    clean(ax)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.88, bottom=0.36)
    save(fig, NB, "token_coverage")
    return poisson


# --------------------------------------------------------------------- 3. Adam vs SGD
def adam_vs_sgd():
    """Left: step size against gradient scale. Right: Adam steps for a steady and a noisy gradient."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    scales = np.logspace(-2, 2, 50)
    ax1.loglog(scales, scales, color=WEIGHT, lw=2, label="SGD: step = η·g")
    ax1.loglog(scales, np.ones_like(scales), color=QUERY, lw=2, label="Adam: step ≈ η")
    for g, name in ((0.04, "b"), (4.0, "a")):
        ax1.plot([g], [g], "o", color=WEIGHT)
        ax1.plot([g], [1], "o", color=QUERY)
        ax1.annotate(
            f"weight {name}, g = {g}",
            (g, g),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=8,
        )
    ax1.set_xlabel("size of the gradient of one weight")
    ax1.set_ylabel("size of its step / η")
    ax1.set_title("SGD steps scale with the gradient; Adam's don't", fontsize=10)
    ax1.legend(fontsize=8, loc="upper left")
    clean(ax1)

    rng = np.random.default_rng(0)
    beta1, beta2, steps = 0.9, 0.999, 200
    for name, mean, std, color in (
        ("steady gradient (mean 1, std 0.3)", 1.0, 0.3, VALUE),
        ("noisy gradient (mean 0, std 1)", 0.0, 1.0, HIGHLIGHT),
    ):
        m = v = 0.0
        out = []
        for t in range(1, steps + 1):
            g = mean + std * rng.standard_normal()
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            out.append((m / (1 - beta1**t)) / math.sqrt(v / (1 - beta2**t)))
        ax2.plot(range(1, steps + 1), out, color=color, lw=1.4, label=name)
    ax2.axhline(0, color="#999", lw=0.8)
    ax2.set_xlabel("step t")
    ax2.set_ylabel("Adam step / η  =  m̂ / √v̂")
    ax2.set_title(
        "A gradient that keeps its sign moves ~η per step;\n"
        "one that flips sign moves much less",
        fontsize=10,
    )
    ax2.set_ylim(-1.15, 1.6)
    ax2.legend(fontsize=8, loc="upper center", ncol=2)
    clean(ax2)
    fig.tight_layout()
    save(fig, NB, "adam_vs_sgd")


# --------------------------------------------------------------------- 4. bias correction
def bias_correction():
    """The step / η for a constant gradient, with and without the bias correction."""
    beta1, beta2 = 0.9, 0.999
    t = np.arange(1, 3001)
    m = 1 - beta1**t  # m_t for g = 1
    v = 1 - beta2**t  # v_t for g = 1
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.loglog(
        t,
        np.ones_like(t, dtype=float),
        color=VALUE,
        lw=2.2,
        label="both corrected: m̂/√v̂ = 1",
    )
    ax.loglog(t, m / np.sqrt(v), color=KEY, lw=2, label="no correction: m/√v")
    ax.loglog(
        t,
        1 / np.sqrt(v),
        color=HIGHLIGHT,
        lw=2,
        ls="--",
        label="only m corrected: m̂/√v",
    )
    ax.annotate(
        "3.16 at t = 1",
        (1, 0.1 / math.sqrt(0.001)),
        xytext=(4, -14),
        textcoords="offset points",
        fontsize=8,
        color=KEY,
    )
    ax.annotate(
        "31.6 at t = 1",
        (1, 1 / math.sqrt(0.001)),
        xytext=(4, -16),
        textcoords="offset points",
        fontsize=8,
        color=HIGHLIGHT,
    )
    ax.set_xlabel("step t")
    ax.set_ylabel("step / η   (gradient g = 1 at each step)")
    ax.set_title(
        "β1 = 0.9, β2 = 0.999: without the correction the first steps are too large, "
        "for ~1,000s of steps",
        fontsize=9.5,
    )
    ax.legend(fontsize=8)
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "bias_correction")


# --------------------------------------------------------------------- 5. L2 vs decoupled
def decay_l2_vs_adamw():
    """Left: where the decay enters. Right: the measured weights (🔬 cell of Section 2)."""
    fig = plt.figure(figsize=(12.5, 3.9), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.15)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7)
    ax.axis("off")
    for y, name, decay_inside in ((4.4, "Adam + L2", True), (0.9, "AdamW", False)):
        text(ax, (0.1, y + 1.95), name, ha="left", size=10.5, weight="bold")
        box(ax, (0.2, y + 0.5), 1.4, 0.9, "g", color="#DCE6F2")
        if decay_inside:
            box(ax, (2.3, y + 0.5), 2.3, 0.9, "g + λθ", color="#F6D7D7")
            arrow(ax, (1.6, y + 0.95), (2.3, y + 0.95))
            box(ax, (5.4, y + 0.5), 3.6, 0.9, "÷ √v̂  (Adam)", color="#E8E2F3")
            arrow(ax, (4.6, y + 0.95), (5.4, y + 0.95))
            arrow(ax, (9.0, y + 0.95), (9.7, y + 0.95))
            text(
                ax,
                (9.8, y + 0.95),
                "decay ÷ √v̂ too:\nbig-gradient\nweights barely decay",
                ha="left",
                size=8.5,
                color=HIGHLIGHT,
            )
        else:
            box(ax, (5.4, y + 0.5), 3.6, 0.9, "÷ √v̂  (Adam)", color="#E8E2F3")
            arrow(ax, (1.6, y + 0.95), (5.4, y + 0.95))
            box(ax, (2.3, y - 0.65), 3.3, 0.8, "θ ← θ·(1 − ηλ)", color="#DDEEDD")
            arrow(ax, (9.0, y + 0.95), (9.7, y + 0.95))
            text(
                ax,
                (9.8, y + 0.95),
                "decay skips Adam:\nall weights shrink\nat the same rate",
                ha="left",
                size=8.5,
                color=VALUE,
            )
    ax2 = fig.add_subplot(grid[1])
    scales = ["0.01", "0.1", "1", "10"]
    decoupled = [0.605, 0.605, 0.621, 0.592]
    l2 = [0.000, 0.008, 0.620, 0.934]
    xs = np.arange(4)
    ax2.bar(xs - 0.2, decoupled, 0.38, color=VALUE, label="AdamW (decoupled)")
    ax2.bar(xs + 0.2, l2, 0.38, color=HIGHLIGHT, label="Adam + L2")
    ax2.axhline(0.606, color=GRAY, ls=":", lw=1)
    ax2.text(-0.45, 0.66, "pure decay 0.606", fontsize=7.5, color=GRAY)
    ax2.axhline(1.0, color="#bbb", lw=0.8)
    ax2.text(3.6, 1.02, "start: 1.0", ha="right", fontsize=7.5, color=GRAY)
    for x, a, b in zip(xs, decoupled, l2):
        ax2.text(x - 0.2, a + 0.02, f"{a:.3f}", ha="center", fontsize=6.5)
        ax2.text(x + 0.2, b + 0.02, f"{b:.3f}", ha="center", fontsize=6.5)
    ax2.set_xticks(xs, scales)
    ax2.set_xlabel("gradient scale of the group")
    ax2.set_ylabel("mean weight after 500 steps")
    ax2.set_ylim(0, 1.12)
    ax2.set_title("Measured: L2 decay depends on the gradient scale", fontsize=10)
    ax2.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    clean(ax2)
    save(fig, NB, "decay_l2_vs_adamw")


# --------------------------------------------------------------------- 6. LR schedules
def cosine_lr(step, max_lr, warmup, total, min_lr=0.0):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * p))


def wsd_lr(step, max_lr, warmup, total, decay_frac=0.2, min_lr=0.0, shape="linear"):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    d = total - round(decay_frac * total)
    if step < d:
        return max_lr
    if step >= total:
        return min_lr
    p = (step - d) / max(1, total - d)
    rem = 1 - p if shape == "linear" else 1 - math.sqrt(p)
    return min_lr + (max_lr - min_lr) * rem


def lr_schedules():
    """Both schedules for W = 10, S = 100, min 0.1, f_d = 0.2, with the worked-example points."""
    W, S, lo = 10, 100, 0.1
    steps = np.arange(0, S + 1)
    cos = [cosine_lr(s, 1, W, S, lo) for s in steps]
    lin = [wsd_lr(s, 1, W, S, 0.2, lo) for s in steps]
    sq = [wsd_lr(s, 1, W, S, 0.2, lo, "sqrt") for s in steps]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    ax.axvspan(0, W - 0.5, color="#EEEEEE")
    ax.axvspan(80, S, color="#F6E8E0")
    ax.plot(steps, cos, color=QUERY, lw=2, label="warmup + cosine")
    ax.plot(steps, lin, color=KEY, lw=2, label="WSD, linear decay")
    ax.plot(steps, sq, color=KEY, lw=2, ls="--", label="WSD, 1 − √p decay")
    for s in (0, 4, 9, 55, 80, 90):
        ax.plot([s], [cosine_lr(s, 1, W, S, lo)], "o", color=QUERY, ms=4)
        ax.plot([s], [wsd_lr(s, 1, W, S, 0.2, lo)], "o", color=KEY, ms=4)
    ax.plot([90], [wsd_lr(90, 1, W, S, 0.2, lo, "sqrt")], "o", color=KEY, ms=4)
    notes = [
        (55, cosine_lr(55, 1, W, S, lo), "cosine at 55: 0.55", (6, 4)),
        (
            80,
            cosine_lr(80, 1, W, S, lo),
            "s = D = 80: cosine 0.205,\nWSD still 1.0",
            (-118, -6),
        ),
        (90, wsd_lr(90, 1, W, S, 0.2, lo), "WSD linear 0.55", (6, 0)),
        (90, wsd_lr(90, 1, W, S, 0.2, lo, "sqrt"), "WSD sqrt 0.364", (6, -4)),
    ]
    for s, y, label, off in notes:
        ax.annotate(label, (s, y), xytext=off, textcoords="offset points", fontsize=7.5)
    ax.text(W / 2, 0.03, "warmup\nW = 10", ha="center", fontsize=8, color=GRAY)
    ax.text(
        90,
        1.04,
        "decay: the last f_d·S = 20 steps",
        ha="center",
        fontsize=8,
        color=GRAY,
    )
    ax.set_xlabel("step s")
    ax.set_ylabel("η / η_max")
    ax.set_ylim(0, 1.12)
    ax.set_xlim(0, S)
    ax.set_title(
        "Cosine starts to fall as soon as warmup ends; WSD holds the peak and drops at the end",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.12, 0.05))
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "lr_schedules")


def schedule_runs():
    """The schedules of the 150-step runs and their final losses (🔬 cell of Section 3)."""
    S, W = 150, 20
    steps = np.arange(S)
    runs = [
        (
            "constant (after warmup)",
            [1.0 if s >= W else (s + 1) / W for s in steps],
            5.187,
            GRAY,
        ),
        ("warmup + cosine", [cosine_lr(s, 1, W, S, 0.1) for s in steps], 4.982, QUERY),
        (
            "WSD, linear decay (20%)",
            [wsd_lr(s, 1, W, S, 0.2, 0.1) for s in steps],
            5.070,
            KEY,
        ),
    ]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 3.3), dpi=150, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    for name, lr, _, color in runs:
        ax1.plot(steps, lr, color=color, lw=2, label=name)
    ax1.set_xlabel("step")
    ax1.set_ylabel("η / η_max")
    ax1.set_title("The three schedules of the 150-step runs", fontsize=10)
    ax1.legend(fontsize=8, loc="lower center")
    ax1.text(118, 0.62, "WSD decays\nonly here →", ha="right", fontsize=7.5, color=KEY)
    clean(ax1)
    names = [r[0].split(" (")[0] for r in runs]
    losses = [r[2] for r in runs]
    bars = ax2.barh(range(3), losses, color=[r[3] for r in runs])
    for bar, loss in zip(bars, losses):
        ax2.text(
            loss + 0.005, bar.get_y() + 0.4, f"{loss:.3f}", va="center", fontsize=8.5
        )
    ax2.set_yticks(range(3), names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(4.9, 5.25)
    ax2.set_xlabel("final validation loss (measured)")
    ax2.set_title("Any decay helps; the longer one wins here", fontsize=10)
    clean(ax2)
    fig.tight_layout()
    save(fig, NB, "schedule_runs")


def loss_spike():
    """Max loss in steps 1-40 for warmup x clip (🔬 cell of Section 3)."""
    labels = [
        "no warmup\nno clip",
        "no warmup\nclip at 1",
        "warmup 30\nno clip",
        "warmup 30\nclip at 1",
    ]
    values = [12.38, 7.59, 10.24, 6.94]
    colors = [HIGHLIGHT, KEY, KEY, VALUE]
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    bars = ax.bar(range(4), values, color=colors, width=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + 0.3, v + 0.15, f"{v:.2f}", ha="center", fontsize=9)
    ax.axhline(math.log(1024), color=GRAY, ls=":")
    ax.text(
        3.3,
        12.6,
        "dotted line: ln V = 6.93,\nthe loss of a uniform guess",
        ha="right",
        va="top",
        fontsize=8,
        color=GRAY,
    )
    ax.set_xticks(range(4), labels, fontsize=8.5)
    ax.set_ylabel("largest loss, steps 1–40")
    ax.set_ylim(0, 14)
    ax.set_title(
        "η = 3·10⁻²: clipping cuts the spike most; only both guards remove it",
        fontsize=10,
    )
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "loss_spike")


# --------------------------------------------------------------------- 7. clipping
def global_clip():
    """Two one-number tensors, g = (3, 4), c = 1: global clip vs per-tensor clip."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#AAAAAA", lw=1)
    ax.text(0.75, -0.95, "‖g‖ = c = 1", fontsize=8, color=GRAY)

    def vec(x, y, color, label, offset):
        ax.annotate(
            "", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2)
        )
        ax.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6),
        )

    vec(3, 4, QUERY, "g = (3, 4), ‖g‖ = 5", (8, -14))
    vec(0.6, 0.8, VALUE, "global clip ×0.2:\n(0.6, 0.8), same direction", (-95, 70))
    vec(
        1,
        1,
        HIGHLIGHT,
        "per-tensor clip ×1/3, ×1/4:\n(1, 1), a new direction",
        (30, -30),
    )
    ax.plot([0, 3.6], [0, 4.8], color=QUERY, lw=0.6, ls=":")
    ax.set_xlim(-1.2, 4.6)
    ax.set_ylim(-1.2, 4.8)
    ax.set_aspect("equal")
    ax.set_xlabel("gradient of tensor 1 (a matrix)")
    ax.set_ylabel("gradient of tensor 2 (a bias)")
    ax.set_title("Clipping must shrink the whole vector, not each part", fontsize=10)
    ax.axhline(0, color="#ddd", lw=0.8, zorder=0)
    ax.axvline(0, color="#ddd", lw=0.8, zorder=0)
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "global_clip")


# --------------------------------------------------------------------- 8. accumulation
def grad_accumulation():
    """A (16, T) batch cut into 4 micro-batches; each backward adds (∇L_i)/4 to .grad."""
    fig, ax = canvas(22, 10.4)
    text(
        ax,
        (11, 10.1),
        "Gradient accumulation, k = 4: one optimizer step from 4 small "
        "forward/backward passes",
        size=10.5,
        weight="bold",
    )
    rows = 16
    for r in range(rows):
        color = HEAD_COLORS[r // 4]
        ax.add_patch(
            plt.Rectangle(
                (0.6, 1.0 + (rows - 1 - r) * 0.5),
                4,
                0.5,
                facecolor=color,
                edgecolor="white",
                alpha=0.85,
            )
        )
    text(ax, (2.6, 9.4), "batch x", size=10, weight="bold")
    text(ax, (2.6, 0.7), "(B = 16, T)", size=8.5, color=GRAY)
    for i in range(4):
        y = 1.0 + (3 - i) * 2.0 + 1.0
        arrow(ax, (4.8, y), (6.3, y), color=HEAD_COLORS[i])
        box(
            ax,
            (6.4, y - 0.45),
            3.6,
            0.9,
            f"x.chunk(4)[{i}]  (4, T)",
            color="#F4F4F4",
            size=8.5,
        )
        arrow(ax, (10.0, y), (10.6, y))
        box(
            ax,
            (10.7, y - 0.45),
            3.3,
            0.9,
            f"forward → L{i + 1}",
            color="#E8E2F3",
            size=8.5,
        )
        arrow(ax, (14.0, y), (14.6, y))
        box(
            ax,
            (14.7, y - 0.45),
            3.4,
            0.9,
            f"(L{i + 1} / 4).backward()",
            color="#F6D7D7",
            size=8.5,
        )
        arrow(ax, (18.1, y), (19.2, 5.0), color=GRAY, width=1.0)
    box(ax, (19.2, 4.1), 2.6, 1.8, ".grad\n= Σ ∇L_i / 4\n= ∇L", color="#DDEEDD", size=9)
    text(ax, (20.5, 3.5), "then one\noptimizer step", size=8.5, color=GRAY, va="top")
    text(
        ax,
        (11, -0.2),
        "Only one micro-batch's activations are in memory at a time "
        "(1/4 of the memory); the 4 passes run one after another.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "grad_accumulation")


def accum_bug():
    """max |w - w_A| after 10 steps (🔬 cell of Section 5). nan = diverged."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    data = {"SGD": (6.0e-8, None), "AdamW": (1.4e-5, 7.4e-4)}
    xs = np.arange(2)
    for i, (_name, (ok, bug)) in enumerate(data.items()):
        ax.bar(
            i - 0.18,
            ok,
            0.34,
            color=VALUE,
            label="B: accumulated, ÷k" if i == 0 else None,
        )
        ax.text(i - 0.18, ok * 1.4, f"{ok:.1e}", ha="center", fontsize=8.5)
        if bug is None:
            ax.bar(
                i + 0.18,
                1.0,
                0.34,
                color=HIGHLIGHT,
                hatch="//",
                alpha=0.6,
                label="C: no ÷k" if i == 0 else None,
            )
            ax.text(
                i + 0.18,
                1.4,
                "nan\n(diverged)",
                ha="center",
                fontsize=8.5,
                color=HIGHLIGHT,
            )
        else:
            ax.bar(i + 0.18, bug, 0.34, color=HIGHLIGHT)
            ax.text(i + 0.18, bug * 1.4, f"{bug:.1e}", ha="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 20)
    ax.set_xticks(xs, ["SGD, lr 0.5", "AdamW, lr 1e-3"])
    ax.set_ylabel("max |w − w_A| after 10 steps")
    ax.set_title(
        "A gradient 4× too large blows up SGD, but AdamW barely notices", fontsize=10
    )
    ax.legend(fontsize=8, loc="upper left")
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "accum_bug")


# --------------------------------------------------------------------- 9. init and tying
def residual_init():
    """Left: the residual stream as a sum of 2L branches. Right: measured std (🔬 Section 6)."""
    fig = plt.figure(figsize=(12.5, 3.8), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.2)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.plot([0.5, 13.3], [3, 3], color=TEXT, lw=2)
    ax.annotate("", (13.6, 3), (13.2, 3), arrowprops=dict(arrowstyle="-|>", color=TEXT))
    text(ax, (0.4, 3.45), "x(0)", ha="left", size=9)
    text(ax, (13.6, 3.45), "x(L)", ha="right", size=9)
    labels = ["attn", "MLP", "attn", "MLP", "…", "MLP"]
    for i, lab in enumerate(labels):
        x = 1.8 + i * 2.0
        if lab == "…":
            text(ax, (x, 3.35), "· · ·", size=12)
            continue
        ax.add_patch(
            plt.Circle((x, 3), 0.25, facecolor="white", edgecolor=TEXT, zorder=3)
        )
        text(ax, (x, 3), "+", size=10)
        box(ax, (x - 0.65, 0.9), 1.3, 1.0, f"{lab}\n→ proj", color="#F1E9E1", size=8)
        arrow(ax, (x, 1.9), (x, 2.72))
        text(ax, (x, 0.55), f"f{i + 1 if i < 4 else '2L'}", size=8, color=GRAY)
    text(
        ax,
        (7, 5.4),
        "Var x(L) = Var x(0) + Σ Var f_j   (2L branches)",
        size=9.5,
        weight="bold",
    )
    text(
        ax,
        (7, 4.7),
        "plain σ: the sum grows ∝ 2L.   σ/√(2L) on proj: each f_j ÷ 2L, "
        "so the sum is fixed",
        size=8.5,
        color=GRAY,
    )
    ax2 = fig.add_subplot(grid[1])
    L = np.array([4, 16, 64])
    scaled = [0.0488, 0.0484, 0.0491]
    plain = [0.1188, 0.2486, 0.5204]
    ax2.loglog(L, plain, "o-", color=HIGHLIGHT, label="plain σ = 0.02")
    ax2.loglog(L, scaled, "o-", color=VALUE, label="scaled σ = 0.02/√(2L)")
    ax2.loglog(L, plain[0] * np.sqrt(L / 4), ":", color=GRAY, label="∝ √L")
    for x, a, b in zip(L, plain, scaled):
        ax2.text(x, a * 1.15, f"{a:.3f}", ha="center", fontsize=7.5)
        ax2.text(x, b * 0.75, f"{b:.3f}", ha="center", fontsize=7.5)
    ax2.set_xticks(L, ["4", "16", "64"])
    ax2.minorticks_off()
    ax2.set_xlabel("blocks L")
    ax2.set_ylabel("std of x(L) at init (measured)")
    ax2.set_ylim(0.03, 0.9)
    ax2.legend(fontsize=7.5, loc="upper left")
    clean(ax2)
    save(fig, NB, "residual_init")


def weight_tying():
    """One matrix W_E (V, d) used twice: a row lookup at the input, h W_Eᵀ at the output."""
    V, d = 6, 3
    W = np.array(
        [
            [0.2, -0.1, 0.4],
            [0.5, 0.3, -0.2],
            [-0.3, 0.6, 0.1],
            [0.1, 0.1, 0.1],
            [-0.4, -0.2, 0.3],
            [0.3, 0.5, -0.1],
        ]
    )
    h = np.array([0.4, 0.8, 0.0])
    z = h @ W.T
    fig, ax = canvas(26, 9.5)
    text(
        ax,
        (13, 9.2),
        "Weight tying: the same W_E reads a token in, and scores every " "token out",
        size=10.5,
        weight="bold",
    )
    cell = [[WEIGHT] * d for _ in range(V)]
    cell[2] = [HIGHLIGHT] * d
    matrix(
        ax,
        (1.5, 1.6),
        V,
        d,
        values=W.tolist(),
        cell_colors=cell,
        label="W_E",
        shape="(V, d) = (6, 3)",
        fontsize=8,
    )
    for i in range(V):
        text(
            ax,
            (1.2, 1.6 + V - 1 - i + 0.5),
            f"id {i}",
            ha="right",
            size=7.5,
            color=GRAY,
        )
    text(ax, (3, 0.4), "input: token id 2 → row 2", size=8.5, color=HIGHLIGHT)
    arrow(ax, (4.8, 5.0), (7.2, 5.0), label="… blocks …", color=GRAY)
    matrix(
        ax,
        (7.5, 4.5),
        1,
        d,
        values=[h.tolist()],
        color=QUERY,
        label="h",
        shape="(d,)",
        fontsize=8,
    )
    symbol(ax, (11.4, 5.0), "@")
    WT = W.T.tolist()
    matrix(
        ax,
        (12.4, 3.5),
        d,
        V,
        values=WT,
        color=WEIGHT,
        label="W_Eᵀ",
        shape="(d, V)",
        fontsize=8,
    )
    symbol(ax, (19.3, 5.0), "=")
    zc = [[HIGHLIGHT if j == int(np.argmax(z)) else OUTPUT for j in range(V)]]
    matrix(
        ax,
        (20, 4.5),
        1,
        V,
        values=[[f"{v:.2f}" for v in z]],
        cell_colors=zc,
        label="z (logits)",
        shape="(V,)",
        fontsize=7.5,
    )
    text(
        ax,
        (17.5, 1.9),
        "z_j = h · (row j of W_E): a token scores high when its own input "
        "vector points along h",
        size=8.5,
    )
    text(
        ax,
        (17.5, 1.1),
        f"Here row 5 matches h best (z_5 = {z[5]:.2f}). One Parameter, "
        "two uses: its gradient is the sum of both.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "weight_tying")
    return z


# --------------------------------------------------------------------- 10. float formats
def float_formats():
    """Bit layouts of float32, bfloat16, float16, and the grid of bfloat16 numbers near 1."""
    fig = plt.figure(figsize=(12, 5.6), dpi=150)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.12)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(-6, 33)
    ax.set_ylim(-0.7, 3.8)
    ax.axis("off")
    formats = [("float32", 8, 23), ("bfloat16", 8, 7), ("float16", 5, 10)]
    for row, (name, e, m) in enumerate(formats):
        y = 2.6 - row * 1.2
        ax.text(
            -0.5, y + 0.4, name, ha="right", va="center", fontsize=10, weight="bold"
        )
        colors = [HIGHLIGHT] + [QUERY] * e + [VALUE] * m
        for i, c in enumerate(colors):
            ax.add_patch(plt.Rectangle((i, y), 0.95, 0.8, facecolor=c, alpha=0.85))
        ax.text(
            len(colors) + 0.4,
            y + 0.4,
            f"{1 + e + m} bits: 1 + {e} + {m}",
            va="center",
            fontsize=8.5,
            color=GRAY,
        )
    ax.text(0.5, 3.6, "sign", ha="center", fontsize=8.5, color=HIGHLIGHT)
    ax.text(4.5, 3.6, "exponent: the range", ha="center", fontsize=8.5, color=QUERY)
    ax.text(16, 3.6, "mantissa: the precision", ha="center", fontsize=8.5, color=VALUE)
    ax.text(
        16,
        -0.45,
        "bfloat16 = float32 with the last 16 mantissa bits cut off;  "
        "float16 trades 3 exponent bits for 3 mantissa bits",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    ax2 = fig.add_subplot(grid[1])
    bf = 1 + np.arange(0, 5) / 128
    f16 = 1 + np.arange(0, 33) / 1024
    ax2.plot(f16, np.zeros_like(f16) - 0.25, "|", color=KEY, ms=8)
    ax2.plot(bf, np.zeros_like(bf) + 0.25, "|", color=QUERY, ms=16, mew=2)
    ax2.text(
        1.0335,
        0.25,
        "bfloat16: step 1/128 = 0.0078",
        va="center",
        fontsize=8.5,
        color=QUERY,
    )
    ax2.text(
        1.0335,
        -0.25,
        "float16: step 1/1024 = 0.00098",
        va="center",
        fontsize=8.5,
        color=KEY,
    )
    ax2.plot([1.001], [0.25], "v", color=HIGHLIGHT, ms=8)
    ax2.annotate(
        "1 + 0.001 rounds back to 1.0 in bfloat16:\nthe update is lost",
        (1.001, 0.32),
        xytext=(1.006, 0.75),
        fontsize=8.5,
        color=HIGHLIGHT,
        arrowprops=dict(arrowstyle="-", color=HIGHLIGHT, lw=0.8),
    )
    ax2.set_xlim(0.998, 1.045)
    ax2.set_ylim(-0.6, 1.2)
    ax2.set_yticks([])
    ax2.set_xlabel("the numbers each format can store just above 1.0")
    ax2.spines[["top", "right", "left"]].set_visible(False)
    save(fig, NB, "float_formats")


def autocast_flow():
    """Which dtype each part has in one forward pass under bf16 autocast (🔬 cell, Section 7)."""
    fig, ax = canvas(25, 8.4)
    text(
        ax,
        (12.5, 8.1),
        "Under autocast: matmuls run in bfloat16, everything that needs "
        "precision stays float32",
        size=10.5,
        weight="bold",
    )
    f32, b16 = "#DCE6F2", "#F6D7D7"
    y = 4.2
    items = [
        (0.3, "Embedding", f32),
        (3.6, "LayerNorm", f32),
        (6.9, "Linear (qkv)", b16),
        (10.2, "attention", b16),
        (13.5, "Linear (proj)", b16),
    ]
    for x, name, c in items:
        box(ax, (x, y), 2.7, 1.0, name, color=c, size=8.5)
    for x in (3.0, 6.3, 9.6, 12.9):
        arrow(ax, (x, y + 0.5), (x + 0.6, y + 0.5))
    ax.add_patch(plt.Circle((17.6, y + 0.5), 0.35, facecolor="white", edgecolor=TEXT))
    text(ax, (17.6, y + 0.5), "+", size=11)
    arrow(ax, (16.2, y + 0.5), (17.25, y + 0.5))
    ax.annotate(
        "",
        (17.6, y + 0.85),
        (1.6, y + 1.0),
        arrowprops=dict(arrowstyle="-|>", color=GRAY, connectionstyle="arc3,rad=-0.25"),
    )
    text(ax, (9.5, 6.2), "residual stream x (float32)", size=8.5, color=GRAY)
    arrow(ax, (17.95, y + 0.5), (19.0, y + 0.5))
    box(ax, (19.1, y), 2.4, 1.0, "Block out", color=f32, size=8.5)
    arrow(ax, (21.5, y + 0.5), (22.1, y + 0.5))
    box(ax, (22.2, y), 2.5, 1.0, "… loss", color=f32, size=8.5)
    text(ax, (17.6, 3.6), "bf16 + fp32 → fp32", size=8, color=GRAY)
    # weights
    box(ax, (6.9, 1.4), 2.7, 1.0, "W (float32)", color=f32, size=8.5)
    arrow(ax, (8.25, 2.4), (8.25, 4.2), label="", color=GRAY)
    text(ax, (8.5, 3.3), "cast → bf16 copy", ha="left", size=8, color=GRAY)
    text(
        ax,
        (10.0, 1.9),
        "the master weights and the optimizer (m, v, the update) stay " "float32",
        ha="left",
        size=8.5,
    )
    box(ax, (0.3, 0.2), 0.8, 0.6, "", color=f32)
    text(ax, (1.3, 0.5), "float32", ha="left", size=8.5)
    box(ax, (3.6, 0.2), 0.8, 0.6, "", color=b16)
    text(ax, (4.6, 0.5), "bfloat16", ha="left", size=8.5)
    text(
        ax,
        (14.5, 0.5),
        "measured: loss 6.94465 (float32) vs 6.94467 (autocast)",
        ha="left",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "autocast_flow")


# --------------------------------------------------------------------- 11. Muon
def orthogonalize_picture():
    """A 2x2 G stretches the unit circle into a thin ellipse; O = U Vᵀ only rotates it."""

    def rot(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    U, Vt = rot(math.radians(30)), rot(math.radians(-50)).T
    G = U @ np.diag([3.0, 0.1]) @ Vt
    O = U @ Vt  # noqa: E741
    t = np.linspace(0, 2 * np.pi, 300)
    circle = np.stack([np.cos(t), np.sin(t)])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), dpi=150)
    panels = [
        (np.eye(2), "unit circle (all directions)", GRAY, None),
        (
            G,
            "G = U·diag(3, 0.1)·Vᵀ\nstep ×3 along u1, ×0.1 along u2",
            HIGHLIGHT,
            [3.0, 0.1],
        ),
        (O, "O = U·Vᵀ (Muon)\nevery direction gets the same step", VALUE, [1.0, 1.0]),
    ]
    for ax, (M, name, color, s) in zip(axes, panels):
        pts = M @ circle
        ax.plot(pts[0], pts[1], color=color, lw=2)
        ax.fill(pts[0], pts[1], color=color, alpha=0.12)
        if s is not None:
            for i in range(2):
                u = U[:, i] * s[i]
                ax.annotate(
                    "",
                    (u[0], u[1]),
                    (0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.2),
                )
                if s[i] >= 1:
                    ax.text(
                        u[0] * 1.08 + 0.15,
                        u[1] * 1.08 + 0.15,
                        f"{s[i]:g}·u{i + 1}",
                        fontsize=8.5,
                    )
                else:
                    ax.annotate(
                        f"{s[i]:g}·u{i + 1} (too short to see)",
                        (u[0], u[1]),
                        xytext=(-2.9, 1.2),
                        fontsize=8.5,
                        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7),
                    )
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=9.5)
        ax.axhline(0, color="#e5e5e5", lw=0.8, zorder=0)
        ax.axvline(0, color="#e5e5e5", lw=0.8, zorder=0)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Orthogonalization keeps the directions U and V, and sets every "
        "singular value to 1",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "orthogonalize_picture")


def ns_polynomial():
    """Left: φ(s) for the quintic and the cubic. Right: 5 steps on s = (0.999, 0.033)."""

    def phi(s, c):
        a, b, cc = c
        return a * s + b * s**3 + cc * s**5

    s = np.linspace(0, 1.25, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=150)
    ax1.plot(
        s,
        phi(s, NS_COEFFS),
        color=QUERY,
        lw=2,
        label="quintic (3.4445, −4.7750, 2.0315)",
    )
    ax1.plot(s, phi(s, CUBIC_COEFFS), color=KEY, lw=2, label="cubic (1.5, −0.5, 0)")
    ax1.plot(s, s, color="#999", lw=0.8, ls=":", label="no change (φ(s) = s)")
    ax1.axhspan(0.7, 1.3, color=VALUE, alpha=0.1)
    ax1.text(
        1.28,
        1.32,
        "target band [0.7, 1.3]",
        ha="right",
        va="top",
        fontsize=7.5,
        color=VALUE,
    )
    ax1.plot([0, 0.12], [0, 0.12 * 3.4445], color=QUERY, lw=0.8, ls="--")
    ax1.text(0.135, 0.42, "slope a = 3.44 at 0", fontsize=7.5, color=QUERY)
    ax1.set_xlabel("singular value s before one step")
    ax1.set_ylabel("φ(s) after one step")
    ax1.set_ylim(0, 1.5)
    ax1.set_title("One step maps each singular value through φ", fontsize=10)
    ax1.legend(fontsize=7.5, loc="lower right")
    clean(ax1)
    start = np.array([3.0, 0.1]) / math.sqrt(9.01)
    for coeffs, color, name in (
        (NS_COEFFS, QUERY, "quintic"),
        (CUBIC_COEFFS, KEY, "cubic"),
    ):
        traj = [start]
        for _ in range(5):
            traj.append(phi(traj[-1], coeffs))
        traj = np.array(traj)
        ax2.plot(range(6), traj[:, 0], "o-", color=color, ms=4, label=f"{name}: s1")
        ax2.plot(range(6), traj[:, 1], "s--", color=color, ms=4, label=f"{name}: s2")
        ax2.text(
            5.1,
            traj[-1, 1],
            f"{traj[-1, 1]:.3f}",
            va="center",
            fontsize=7.5,
            color=color,
        )
    ax2.axhline(1, color="#999", lw=0.8, ls=":")
    ax2.set_xlabel("Newton–Schulz step")
    ax2.set_ylabel("singular value")
    ax2.set_xlim(-0.2, 5.7)
    ax2.set_title("G = diag(3, 0.1): s2 reaches ~1 in 3 quintic steps", fontsize=10)
    ax2.legend(fontsize=7.5, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.45))
    clean(ax2)
    fig.tight_layout()
    save(fig, NB, "ns_polynomial")


def muon_flow():
    """The data flow of one Muon step for one (A, B) matrix."""
    fig, ax = canvas(26, 6.2)
    text(
        ax,
        (13, 5.9),
        "One Muon step for one hidden matrix W of shape (A, B)",
        size=10.5,
        weight="bold",
    )
    y = 3.0
    steps = [
        (0.2, 3.2, "G_t  (A, B)", "#DCE6F2", "the gradient"),
        (4.2, 4.4, "M_t = μM + (1−μ)G_t", "#F1E9E1", "momentum buffer"),
        (9.4, 4.4, "U_t = (1−μ)G_t + μM_t", "#F1E9E1", "Nesterov"),
        (14.6, 4.2, "O_t = NS5(U_t)", "#E8E2F3", "5 Newton–Schulz steps"),
        (
            19.6,
            6.0,
            "W ← W(1−ηλ) − η·0.2√max(A,B)·O_t",
            "#DDEEDD",
            "decay, then the step",
        ),
    ]
    for i, (x, w, label, c, note) in enumerate(steps):
        box(ax, (x, y), w, 1.1, label, color=c, size=8.5)
        text(ax, (x + w / 2, y - 0.45), note, size=8, color=GRAY)
        if i:
            px = steps[i - 1][0] + steps[i - 1][1]
            arrow(ax, (px, y + 0.55), (x, y + 0.55))
    text(
        ax,
        (13, 1.3),
        "Every tensor in the chain has the shape (A, B). Only NS5 is new: "
        "the rest is momentum SGD with decoupled decay.",
        size=8.5,
    )
    text(
        ax,
        (13, 0.6),
        "The factor 0.2√max(A,B) makes the RMS of the step 0.2·η for any "
        "shape, close to AdamW's.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "muon_flow")


def stable_rank_measured():
    """Stable rank of the momentum buffers before and after Newton-Schulz (🔬 after Ex. 7)."""
    names = [
        "blocks.1.attn.qkv\n(384, 128)",
        "blocks.1.mlp.fc\n(512, 128)",
        "blocks.2.attn.proj\n(128, 128)",
    ]
    before = [1.6, 5.2, 1.4]
    after = [72.1, 75.0, 63.2]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    xs = np.arange(3)
    ax.bar(xs - 0.2, before, 0.38, color=HIGHLIGHT, label="momentum buffer")
    ax.bar(xs + 0.2, after, 0.38, color=VALUE, label="after Newton–Schulz")
    for x, a, b in zip(xs, before, after):
        ax.text(x - 0.2, a + 2, f"{a}", ha="center", fontsize=8.5)
        ax.text(x + 0.2, b + 2, f"{b}", ha="center", fontsize=8.5)
    ax.axhline(128, color=GRAY, ls=":")
    ax.text(2.6, 130, "max = min(A, B) = 128", ha="right", fontsize=8, color=GRAY)
    ax.set_xticks(xs, names, fontsize=8.5)
    ax.set_ylabel("stable rank Σ s² / s1²")
    ax.set_ylim(0, 145)
    ax.set_title(
        "Measured on the GPT after 60 Muon steps: a few directions dominate, "
        "until Newton–Schulz spreads them",
        fontsize=9.5,
    )
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.9))
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "stable_rank_measured")


def muon_sweep():
    """Final validation loss against the matrix lr (🔬 Muon vs AdamW cell)."""
    adam_lr, adam_loss = [1e-4, 3e-4, 1e-3], [5.007, 4.982, 5.127]
    muon_lr, muon_loss = [3e-3, 1e-2, 3e-2], [4.849, 4.813, 4.856]
    adam_seeds, muon_seeds = [4.982, 4.971, 5.000], [4.813, 4.795, 4.815]
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=150)
    ax.semilogx(adam_lr, adam_loss, "o-", color=KEY, lw=2, label="AdamW")
    ax.semilogx(muon_lr, muon_loss, "o-", color=QUERY, lw=2, label="Muon")
    ax.plot([3e-4] * 3, adam_seeds, "_", color=KEY, ms=14, mew=2)
    ax.plot([1e-2] * 3, muon_seeds, "_", color=QUERY, ms=14, mew=2)
    for lr, loss in zip(adam_lr + muon_lr, adam_loss + muon_loss):
        best = lr in (3e-4, 1e-2)
        ax.annotate(
            f"{loss:.3f}",
            (lr, loss),
            xytext=(12, 2) if best else (0, 7),
            textcoords="offset points",
            ha="left" if best else "center",
            fontsize=8,
        )
    ax.text(3e-4, 4.93, "3 seeds:\nmean 4.984", ha="center", fontsize=7.5, color=KEY)
    ax.text(1e-2, 4.76, "3 seeds: mean 4.808", ha="center", fontsize=7.5, color=QUERY)
    ax.set_xlabel("peak learning rate of the hidden matrices")
    ax.set_ylabel("final validation loss")
    ax.set_ylim(4.72, 5.17)
    ax.set_title(
        "Each optimizer at its own best lr: Muon is lower, and flatter over a ×10 range",
        fontsize=9.5,
    )
    ax.legend(fontsize=8, loc="upper left")
    clean(ax)
    fig.tight_layout()
    save(fig, NB, "muon_sweep")


# --------------------------------------------------------------------- 12. checkpoints
def checkpoint_resume():
    """Left: runs A, B, C of the Exercise 8 check. Right: the 🔬 cell without each part."""
    fig = plt.figure(figsize=(12.5, 3.8), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.35)
    ax = fig.add_subplot(grid[0])
    ax.set_xlim(-2.6, 31)
    ax.set_ylim(-0.6, 7)
    ax.axis("off")
    for y, name, segs in (
        (5.6, "run A", [(0, 30, QUERY)]),
        (3.6, "run B", [(0, 15, QUERY)]),
        (1.0, "run C", [(15, 30, VALUE)]),
    ):
        text(ax, (-0.5, y), name, ha="right", size=9.5, weight="bold")
        for a, b, c in segs:
            ax.add_patch(plt.Rectangle((a, y - 0.3), b - a, 0.6, color=c, alpha=0.8))
    text(ax, (30.3, 5.6), "w_A", ha="left", size=9)
    text(ax, (30.3, 1.0), "w_C", ha="left", size=9)
    for s in (0, 15, 30):
        text(ax, (s, 6.55), f"step {s}", size=8, color=GRAY)
    box(ax, (16.0, 3.1), 3.5, 1.0, "save", color="#F6E8E0", size=9)
    arrow(ax, (15.0, 3.6), (16.0, 3.6))
    arrow(ax, (17.75, 3.1), (16.2, 1.35))
    text(
        ax,
        (20.0, 3.6),
        "weights, m, v, t, buffers,\nstep, (shard, pos, epoch), RNG",
        ha="left",
        size=7.5,
        color=GRAY,
    )
    text(
        ax,
        (6.5, 1.0),
        "new model (seed 7),\ndisturbed RNG, then load",
        size=7.5,
        color=GRAY,
    )
    text(
        ax,
        (14, -0.35),
        "the check: w_C must equal w_A in every bit",
        size=8.5,
        color=HIGHLIGHT,
    )
    ax2 = fig.add_subplot(grid[1])
    names = [
        "full checkpoint",
        "without optimizer state",
        "without loader position",
        "without RNG state",
    ]
    vals = [0.0, 7.17e-2, 6.78e-2, 4.19e-2]
    bars = ax2.barh(range(4), vals, color=[VALUE, HIGHLIGHT, HIGHLIGHT, HIGHLIGHT])
    for bar, v in zip(bars, vals):
        ax2.text(
            v + 0.002,
            bar.get_y() + 0.4,
            "exactly 0" if v == 0 else f"{v:.2e}",
            va="center",
            fontsize=8,
        )
    ax2.set_yticks(range(4), names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.092)
    ax2.set_xlabel("max |w − w_A| after the resume (measured)")
    ax2.set_title("Leave out any part: a different run", fontsize=10)
    clean(ax2)
    save(fig, NB, "checkpoint_resume")


def perplexity_bpb():
    """Loss, perplexity, and bits per byte of the three models (🔬 cell of Section 9)."""
    names = ["uniform over 1,024", "unigram (train counts)", "trained GPT (Muon)"]
    loss = [6.931, 5.997, 4.285]
    ppl = [1024.0, 402.2, 72.6]
    bpb = [4.094, 3.542, 2.531]
    colors = [MASKED, KEY, QUERY]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.0), dpi=150)
    for ax, vals, label, fmt in (
        (axes[0], loss, "loss (nats per token)", "{:.3f}"),
        (axes[1], ppl, "perplexity = e^loss", "{:.1f}"),
        (axes[2], bpb, "bits per byte", "{:.3f}"),
    ):
        bars = ax.barh(range(3), vals, color=colors)
        for bar, v in zip(bars, vals):
            ax.text(
                v, bar.get_y() + 0.4, " " + fmt.format(v), va="center", fontsize=8.5
            )
        ax.set_yticks(range(3), names if ax is axes[0] else [""] * 3, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.3)
        ax.set_title(label, fontsize=10)
        clean(ax)
    fig.suptitle(
        "Three views of the same total NLL on the validation split",
        fontsize=10.5,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "perplexity_bpb")


if __name__ == "__main__":
    batch_layout()
    print("Poisson prediction (never, once, 2+):", token_coverage())
    adam_vs_sgd()
    bias_correction()
    decay_l2_vs_adamw()
    lr_schedules()
    schedule_runs()
    loss_spike()
    global_clip()
    grad_accumulation()
    accum_bug()
    residual_init()
    print("weight tying logits:", weight_tying())
    float_formats()
    autocast_flow()
    orthogonalize_picture()
    ns_polynomial()
    muon_flow()
    stable_rank_measured()
    muon_sweep()
    checkpoint_resume()
    perplexity_bpb()
    print("saved the figures of notebook 03")
