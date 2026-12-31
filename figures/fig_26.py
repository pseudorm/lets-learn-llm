"""Figures of notebook 26 (the capstone). Run: .venv/bin/python figures/fig_26.py

Measured numbers come from the outputs of solutions/26_capstone.ipynb (the cell is named
in a comment at each place). Everything else is computed here.
"""

from __future__ import annotations

import random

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

NB = "26"

# The NanoConfig of the notebook (printed by the model cell).
V, D, L, H, H_KV, D_K, D_FF = 515, 128, 4, 2, 1, 64, 384


def flops_parts(T):
    """Forward FLOPs of one token, split as in the notebook's 🔬 cell."""
    block = D * D_K * (2 * H + 2 * H_KV) + 3 * D * D_FF
    return {
        "linear layers in the blocks": L * 2 * block,
        "lm_head (d x V)": 2 * D * V,
        "attention (QKᵀ and AV)": L * H * 4 * T * D_K,
    }


def train_flops(T):
    p = flops_parts(T)
    v = list(p.values())
    return 3 * v[0] + 3 * v[1] + 3.5 * v[2]


# --------------------------------------------------------------------- 1. the pipeline
def pipeline():
    """The stages, what each one changes, and its result (from the model card output)."""
    fig, ax = canvas(26, 9.2)
    stages = [
        ("Tokenizer", "BPE, 256 merges", "515 tokens\n2.04 bytes/token", "#EEEEEE"),
        (
            "Pretrain",
            "next token on\nShakespeare",
            "val 3.150 nats\n2.264 bits/byte",
            "#DCE6F2",
        ),
        ("SFT", "chat demos\n+ 25% text", "90.4% greedy\nval 3.353", "#DFF0DA"),
        ("GRPO", "reward from\na checker", "94.4% greedy\nval 3.360", "#F9E3D3"),
        ("Quantize", "INT8 per row\nweights", "94.4%\nΔloss -0.0001", "#E9DCCB"),
        (
            "Serve",
            "continuous\nbatching, HTTP",
            "endpoint 94.4%\n500/500 agree",
            "#E6E1F2",
        ),
    ]
    text(
        ax,
        (13, 8.9),
        "One model, six stages: each stage changes the weights or the code path, so each is measured",
        size=11,
        weight="bold",
    )
    w, gap = 3.6, 0.75
    for i, (name, what, result, color) in enumerate(stages):
        x = 0.3 + i * (w + gap)
        box(ax, (x, 5.0), w, 2.4, "", color=color)
        text(ax, (x + w / 2, 6.85), name, size=11, weight="bold")
        text(ax, (x + w / 2, 5.75), what, size=8.5)
        box(ax, (x, 1.6), w, 2.0, "", color="white")
        text(ax, (x + w / 2, 2.6), result, size=8.5, color=OUTPUT)
        arrow(ax, (x + w / 2, 5.0), (x + w / 2, 3.65), color="#888888")
        if i < len(stages) - 1:
            arrow(ax, (x + w + 0.05, 6.2), (x + w + gap - 0.05, 6.2))
    text(ax, (0.3, 4.3), "measured:", size=8.5, color="#555", ha="left")
    text(
        ax,
        (13, 0.8),
        "Evaluate after every stage: base model (bits/byte, word order 95%), SFT and GRPO "
        "(500 test sums), the INT8 model, and the endpoint.",
        size=9,
        color="#444",
    )
    save(fig, NB, "pipeline")


# --------------------------------------------------------------------- 2. the weight matrices of one token
def block_matmuls():
    """The 7 linear layers of a block drawn to scale (d_in x d_out), with their FLOPs per token."""
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=150)
    layers = [
        ("wq", D, H * D_K, QUERY),
        ("wk", D, H_KV * D_K, KEY),
        ("wv", D, H_KV * D_K, VALUE),
        ("wo", H * D_K, D, OUTPUT),
        ("w_gate", D, D_FF, WEIGHT),
        ("w_up", D, D_FF, WEIGHT),
        ("w_down", D_FF, D, WEIGHT),
    ]
    x = 0
    total = 0
    for name, n_in, n_out, color in layers:
        # draw n_out wide, n_in tall (one token is a row vector of length n_in)
        ax.add_patch(plt.Rectangle((x, 0), n_out, n_in, color=color, alpha=0.75))
        flops = 2 * n_in * n_out
        total += flops
        ax.text(x + n_out / 2, n_in + 12, name, ha="center", fontsize=10, weight="bold")
        ax.text(
            x + n_out / 2,
            -18,
            f"{n_in}×{n_out}",
            ha="center",
            va="top",
            fontsize=8.5,
            color="#444",
        )
        ax.text(
            x + n_out / 2,
            -48,
            f"{flops / 1e3:.1f} k",
            ha="center",
            va="top",
            fontsize=8.5,
            color=HIGHLIGHT,
        )
        x += n_out + 40
    ax.text(-30, -18, "d_in × d_out", ha="right", va="top", fontsize=8.5, color="#444")
    ax.text(
        -30, -48, "FLOPs/token", ha="right", va="top", fontsize=8.5, color=HIGHLIGHT
    )
    ax.set_xlim(-200, x)
    ax.set_ylim(-80, 430)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"One block, one token: 2·d_in·d_out FLOPs per matrix (area = cost). "
        f"Sum = {total / 1e3:.1f} k per block; GQA makes wk and wv half the size of wq",
        fontsize=10.5,
    )
    save(fig, NB, "block_matmuls")
    return total


# --------------------------------------------------------------------- 3. FLOP budget of one token
def flop_budget():
    """Left: the training FLOPs of one token at T = 128, and two 6N estimates. Right: share vs T."""
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12.5, 4.0), dpi=150, gridspec_kw={"width_ratios": [1.2, 1]}
    )
    parts = flops_parts(128)
    factors = [3, 3, 3.5]
    colors = [WEIGHT, KEY, QUERY]
    left = 0
    total = train_flops(128)
    for (name, f), k, c in zip(parts.items(), factors, colors):
        val = k * f / 1e6
        ax.barh(0, val, left=left, color=c, alpha=0.85, height=0.5)
        ax.text(
            left + val / 2,
            0,
            f"{val:.3f}\n{k * f / total:.1%}",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
        )
        ax.barh(0, 0, color=c, label=name)  # legend entry
        left += val
    # 6N estimates: N from the model cell output
    for y, n, label in [
        (-0.75, 787_584, "6N, non-embedding N"),
        (-1.35, 853_504, "6N, all N"),
    ]:
        val = 6 * n / 1e6
        ax.barh(y, val, color="#BBBBBB", height=0.4)
        ax.text(
            val + 0.05,
            y,
            f"{label}: {val:.3f}  ({val * 1e6 / total:.0%})",
            va="center",
            fontsize=8.5,
        )
    ax.axvline(total / 1e6, color=HIGHLIGHT, linestyle="--", linewidth=1)
    ax.text(
        total / 1e6 + 0.1,
        -0.35,
        f"exact: {total / 1e6:.3f}",
        color=HIGHLIGHT,
        ha="left",
        fontsize=9,
    )
    ax.legend(
        fontsize=8, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.02)
    )
    ax.set_xlim(0, 8.2)
    ax.set_ylim(-1.7, 1.15)
    ax.set_yticks([])
    ax.set_xlabel("training MFLOPs per token (T = 128)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("6N misses the attention and the lm_head", fontsize=10.5)

    Ts = np.arange(8, 1025, 8)
    for d, c, lab in [
        (128, QUERY, "this model, d = 128"),
        (4096, KEY, "d = 4096 (same shape ratios)"),
    ]:
        scale = d / 128
        share = []
        for T in Ts:
            # the blocks scale with d^2, the lm_head with d (V fixed), attention with d
            lin = 3 * (
                L * 2 * (D * D_K * 6 + 3 * D * D_FF) * scale**2 + 2 * D * V * scale
            )
            att = 3.5 * L * H * 4 * T * D_K * scale
            share.append(att / (lin + att))
        ax2.plot(Ts, np.array(share) * 100, color=c, label=lab)
    ax2.axvline(128, color="#999", linestyle=":")
    ax2.plot([128], [15.2], "o", color=HIGHLIGHT)
    ax2.annotate("T = 128: 15.2%", (128, 15.2), (250, 8), fontsize=9, color=HIGHLIGHT)
    ax2.set_xlabel("sequence length T")
    ax2.set_ylabel("attention share of training FLOPs (%)")
    ax2.set_title("The attention share grows with T/d", fontsize=10.5)
    ax2.legend(fontsize=8.5, frameon=False)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "flop_budget")


# --------------------------------------------------------------------- 4. compute per stage
def stage_compute():
    """FLOPs and wall time of each stage (the model card output)."""
    stages = ["Pretrain", "Evaluate base", "SFT", "GRPO", "Quantize", "Serve + eval"]
    flops = [7.41e12, 4.35e11, 6.43e12, 1.03e13, 8.30e11, 1.27e10]
    seconds = [76.1, 8.1, 78.8, 106.8, 5.4, 1.8]
    colors = ["#4C72B0", "#8C8C8C", "#55A868", "#DD8452", "#937860", "#8172B3"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    y = np.arange(len(stages))[::-1]
    total = sum(flops)
    ax.barh(y, np.array(flops) / 1e12, color=colors)
    for yi, f in zip(y, flops):
        ax.text(
            f / 1e12 + 0.15,
            yi,
            f"{f:.2e}  ({f / total:.0%})",
            va="center",
            fontsize=8.5,
        )
    ax.set_yticks(y, stages)
    ax.set_xlim(0, 14)
    ax.set_xlabel("counted FLOPs (×10¹²)")
    ax.set_title("SFT + GRPO use more FLOPs than pretraining here", fontsize=10.5)
    ax2.barh(y, seconds, color=colors)
    for yi, s in zip(y, seconds):
        ax2.text(s + 1.5, yi, f"{s:.1f} s", va="center", fontsize=8.5)
    ax2.set_yticks(y, stages)
    ax2.set_xlim(0, 130)
    ax2.set_xlabel("wall time on the CPU (s)")
    ax2.set_title("Wall time is not proportional to FLOPs", fontsize=10.5)
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "stage_compute")


# --------------------------------------------------------------------- 5. SFT row and loss mask
def sft_mask():
    """The row 47+85 with T = 16: x, the shifted targets y, and where the loss is on."""
    row = [
        "<|user|>",
        "What",
        " is",
        " ",
        "4",
        "7",
        "+",
        "8",
        "5",
        "?",
        "<|end|>",
        "<|assistant|>",
        "1",
        "3",
        "2",
        "<|end|>",
        "pad",
    ]  # tokens from the SFT cell output
    P, R, T = 12, 4, 16
    fig, ax = canvas(38, 9.2)
    cw = 2.0

    def cells(y, tokens, colors, label):
        text(ax, (2.6, y + 0.5), label, size=10, ha="right", weight="bold")
        for i, (tk, c) in enumerate(zip(tokens, colors)):
            ax.add_patch(
                plt.Rectangle((3 + i * cw, y), cw - 0.1, 1, color=c, alpha=0.85)
            )
            show = "‹" + tk[2:-2] + "›" if tk.startswith("<|") else tk.replace(" ", "␣")
            text(
                ax,
                (3 + i * cw + cw / 2 - 0.05, y + 0.5),
                show,
                size=6.5 if len(show) > 5 else 8,
                color="white" if c not in (MASKED, "white") else TEXT,
            )

    row_colors = [QUERY] * P + [VALUE] * R + [MASKED]
    cells(7.0, row, row_colors, "row (T+1)")
    for i in range(T + 1):
        text(ax, (3 + i * cw + cw / 2, 8.35), str(i), size=7, color="#666")
    cells(4.6, row[:-1], row_colors[:-1], "x = row[:-1]")
    y_tokens = row[1:]
    in_loss = [P - 1 <= t < P - 1 + R for t in range(T)]
    y_colors = [VALUE if m else MASKED for m in in_loss]
    y_shown = [tk if m else "-100" for tk, m in zip(y_tokens, in_loss)]
    cells(2.2, y_shown, y_colors, "y = row[1:]")
    for t in range(T):
        text(
            ax,
            (3 + t * cw + cw / 2, 1.75),
            "1" if in_loss[t] else "0",
            size=8,
            color=HIGHLIGHT if in_loss[t] else "#888",
        )
    text(ax, (2.6, 1.75), "mask m_t", size=9, ha="right", color=HIGHLIGHT)
    # arrows: x_t -> y_t for the 4 answer targets
    for t in range(P - 1, P - 1 + R):
        arrow(
            ax,
            (3 + t * cw + cw / 2, 4.6),
            (3 + t * cw + cw / 2, 3.25),
            color=HIGHLIGHT,
            width=1.0,
        )
    text(
        ax,
        (3 + (P - 1) * cw - 0.3, 3.9),
        "position 11 = ‹assistant› predicts '1'",
        size=8.5,
        color=HIGHLIGHT,
        ha="right",
    )
    text(
        ax,
        (18, 0.6),
        "The loss is on y[11:15] = '1', '3', '2', ‹end›: the R = 4 answer tokens, shifted one place "
        "left of where they sit in the row",
        size=9,
    )
    text(
        ax,
        (18, 9.0),
        "Exercise 2: one SFT row, P = 12, R = 4, T = 16",
        size=11,
        weight="bold",
    )
    save(fig, NB, "sft_mask")


# --------------------------------------------------------------------- 6. SFT forgetting
def sft_forgetting():
    """Accuracy and Shakespeare loss of the three models (the SFT 🔬 cell output)."""
    names = ["pretrained", "SFT: chat only", "SFT: chat + 25% text"]
    acc = [0.0, 8.0, 90.4]
    val = [3.150, 16.859, 3.353]
    colors = ["#8C8C8C", HIGHLIGHT, VALUE]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.4), dpi=150)
    ax.bar(names, acc, color=colors)
    for i, a in enumerate(acc):
        ax.text(i, a + 2, f"{a:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("test accuracy, greedy (%)")
    ax.set_title("Arithmetic: what SFT is for", fontsize=10.5)
    ax2.bar(names, val, color=colors)
    for i, v in enumerate(val):
        ax2.text(i, v + 0.3, f"{v:.3f}", ha="center", fontsize=9)
    ax2.axhline(6.244, color="#555", linestyle="--", linewidth=1)
    ax2.text(2.45, 6.5, "uniform over V: 6.244", ha="right", fontsize=8.5, color="#555")
    ax2.set_ylim(0, 19)
    ax2.set_ylabel("val loss on Shakespeare (nats/token)")
    ax2.set_title("Language: what narrow SFT destroys", fontsize=10.5)
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    save(fig, NB, "sft_forgetting")


# --------------------------------------------------------------------- 7. group advantages
def group_advantage():
    """Two groups of G = 8 rewards and their advantages (torch.std is the unbiased std)."""
    groups = [
        ("a mixed group: 6 of 8 correct", np.array([1, 1, 0, 1, 1, 1, 0, 1], float)),
        ("an all-correct group: nothing to learn", np.ones(8)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), dpi=150, sharey=True)
    results = []
    for ax, (name, r) in zip(axes, groups):
        mean, std = r.mean(), r.std(ddof=1)
        adv = (r - mean) / (std + 1e-4)
        results.append(adv)
        colors = [VALUE if a > 0 else (HIGHLIGHT if a < 0 else MASKED) for a in adv]
        bars = ax.bar(range(1, 9), adv, color=colors)
        for b, a, ri in zip(bars, adv, r):
            ax.text(
                b.get_x() + 0.4,
                a + (0.08 if a >= 0 else -0.08),
                f"{a:+.2f}",
                ha="center",
                va="bottom" if a >= 0 else "top",
                fontsize=8.5,
            )
            ax.text(
                b.get_x() + 0.4,
                -2.25,
                f"r={ri:.0f}",
                ha="center",
                fontsize=8.5,
                color="#555",
            )
        ax.axhline(0, color=TEXT, linewidth=0.8)
        ax.set_title(f"{name}\nmean {mean:.2f}, std {std:.3f}", fontsize=10)
        ax.set_xticks(range(1, 9), [f"o{i}" for i in range(1, 9)])
        ax.set_ylim(-2.4, 1.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("advantage Â_i")
    fig.suptitle(
        "GRPO grades each completion against its own group: rare mistakes get a large negative push",
        fontsize=11,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "group_advantage")
    return results[0]


# --------------------------------------------------------------------- 8. clip and KL
def clip_and_kl():
    """The clipped surrogate per token as a function of rho, and the k3 KL estimator."""
    rho = np.linspace(0.4, 1.8, 400)
    eps = 0.2
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), dpi=150)
    for ax, A, color in [(axes[0], 1.0, VALUE), (axes[1], -1.0, HIGHLIGHT)]:
        surrogate = np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)
        ax.plot(rho, rho * A, color="#BBBBBB", linestyle="--", label="ρ·Â (no clip)")
        ax.plot(rho, surrogate, color=color, linewidth=2, label="min(ρÂ, clip(ρ)Â)")
        ax.axvspan(1 - eps, 1 + eps, color="#EEEEEE")
        ax.axvline(1, color="#999", linewidth=0.8)
        flat = (rho > 1 + eps) if A > 0 else (rho < 1 - eps)
        ax.fill_between(
            rho, surrogate.min() - 0.1, surrogate, where=flat, color=color, alpha=0.12
        )
        ax.text(
            1.55 if A > 0 else 0.6,
            (1.3 if A > 0 else -0.72),
            "flat: gradient 0",
            ha="center",
            fontsize=8.5,
            color=color,
        )
        ax.set_title(f"Â = {A:+.0f}: objective of one token", fontsize=10)
        ax.set_xlabel("ρ = π_θ / π_old")
        ax.legend(
            fontsize=8, frameon=False, loc="upper left" if A > 0 else "upper right"
        )
        ax.spines[["top", "right"]].set_visible(False)
    x = np.linspace(-2, 2, 400)  # log(pi_ref / pi_theta)
    axes[2].plot(x, np.exp(x) - x - 1, color=OUTPUT, linewidth=2)
    axes[2].set_xlabel("log(π_ref / π_θ) for the sampled token")
    axes[2].set_title("KL estimator (Eq. 4): e^x - x - 1 ≥ 0", fontsize=10)
    axes[2].axvline(0, color="#999", linewidth=0.8)
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "The clip stops a token's push once ρ leaves [0.8, 1.2] in the helpful direction; "
        "the KL pulls toward the reference",
        fontsize=10.5,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "clip_and_kl")


# --------------------------------------------------------------------- 9. warmup KL
def warmup_kl():
    """KL after each of 5 GRPO steps (the warmup 🔬 cell output)."""
    no_warm = [258.821, 75.674, 1.313, 0.351, 0.352]
    warm = [0.008, 0.04, 0.037, 0.027, 0.038]
    fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=150)
    steps = range(1, 6)
    ax.semilogy(
        steps, no_warm, "o-", color=HIGHLIGHT, label="no warmup (lr 5e-4 at step 1)"
    )
    ax.semilogy(steps, warm, "o-", color=VALUE, label="linear warmup over 10 steps")
    for s, a, b in zip(steps, no_warm, warm):
        ax.text(s, a * 1.6, f"{a:g}", ha="center", fontsize=8, color=HIGHLIGHT)
        ax.text(s, b / 3.2, f"{b:g}", ha="center", fontsize=8, color=VALUE)
    ax.set_ylim(1e-3, 1e5)
    ax.set_xticks(list(steps))
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("mean KL to the reference (log)")
    ax.set_title("One full-size Adam step throws the policy far away", fontsize=10.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "warmup_kl")


# --------------------------------------------------------------------- 10. group quantization
def group_quant():
    """One row of 8 weights with an outlier, INT4: one scale for the row vs one per group of 4."""
    w = np.array([0.12, -0.31, 0.05, 0.22, 2.10, -0.18, 0.09, -0.27])
    qmax = 7

    def quant(x):
        s = np.abs(x).max() / qmax
        q = np.clip(np.round(x / s), -qmax, qmax)
        return s, q, q * s

    s_row, q_row, d_row = quant(w)
    parts = [quant(w[:4]), quant(w[4:])]
    q_grp = np.concatenate([p[1] for p in parts])
    d_grp = np.concatenate([p[2] for p in parts])
    fig, ax = canvas(26, 13.2)
    text(
        ax,
        (13, 13.0),
        "INT4 (q_max = 7) of one row with one outlier",
        size=11,
        weight="bold",
    )

    def fmt(a, nd=2):
        return [[f"{v:.{nd}f}" if nd else f"{v:.0f}" for v in a]]

    def colored(a, base):
        return [[MASKED if v == 0 else base for v in a]]

    x0 = 6
    for y, lab, vals, col in [(10.6, "w", fmt(w), WEIGHT)]:
        text(ax, (x0 - 0.4, y + 0.5), lab, size=10, ha="right", weight="bold")
        matrix(ax, (x0, y), 1, 8, values=vals, color=col, fontsize=8)
        ax.add_patch(
            plt.Rectangle(
                (x0 + 4, y), 1, 1, fill=False, edgecolor=HIGHLIGHT, linewidth=2
            )
        )
    # per row
    y = 7.4
    text(
        ax,
        (x0 - 0.4, y + 2.0),
        f"per row: s = 2.10 / 7 = {s_row:.3f}",
        size=9,
        ha="left",
        color=QUERY,
    )
    text(ax, (x0 - 0.4, y + 0.5), "levels", size=9, ha="right")
    matrix(
        ax,
        (x0, y),
        1,
        8,
        values=fmt(q_row, 0),
        cell_colors=colored(q_row, QUERY),
        fontsize=8,
    )
    text(ax, (x0 - 0.4, y - 0.7), "Q(w)", size=9, ha="right")
    matrix(
        ax,
        (x0, y - 1.2),
        1,
        8,
        values=fmt(d_row),
        cell_colors=colored(q_row, QUERY),
        fontsize=8,
    )
    err_row = np.linalg.norm(w - d_row) / np.linalg.norm(w)
    text(
        ax,
        (x0 + 8.4, y - 0.2),
        f"error {err_row:.1%}\n{int((q_row == 0).sum())} of 8 → 0",
        size=9,
        ha="left",
        color=QUERY,
    )
    # groups
    y = 2.6
    text(
        ax,
        (x0 - 0.4, y + 2.0),
        f"groups of 4: s₁ = 0.31 / 7 = {parts[0][0]:.4f},  s₂ = 2.10 / 7 = {parts[1][0]:.3f}",
        size=9,
        ha="left",
        color=VALUE,
    )
    text(ax, (x0 - 0.4, y + 0.5), "levels", size=9, ha="right")
    matrix(
        ax,
        (x0, y),
        1,
        8,
        values=fmt(q_grp, 0),
        cell_colors=colored(q_grp, VALUE),
        fontsize=8,
    )
    text(ax, (x0 - 0.4, y - 0.7), "Q(w)", size=9, ha="right")
    matrix(
        ax,
        (x0, y - 1.2),
        1,
        8,
        values=fmt(d_grp),
        cell_colors=colored(q_grp, VALUE),
        fontsize=8,
    )
    ax.plot([x0 + 4, x0 + 4], [y - 1.4, y + 1.2], color=TEXT, linewidth=2)
    err_grp = np.linalg.norm(w - d_grp) / np.linalg.norm(w)
    text(
        ax,
        (x0 + 8.4, y - 0.2),
        f"error {err_grp:.1%}\n{int((q_grp == 0).sum())} of 8 → 0",
        size=9,
        ha="left",
        color=VALUE,
    )
    # number lines on the right
    ax2 = fig.add_axes([0.67, 0.12, 0.3, 0.62])
    for yy, s, col, lab in [
        (1, s_row, QUERY, "row scale"),
        (0, parts[0][0], VALUE, "group 1 scale"),
    ]:
        lv = np.arange(-qmax, qmax + 1) * s
        lv = lv[np.abs(lv) <= 0.45]
        ax2.plot(lv, [yy] * len(lv), "|", color=col, markersize=16, mew=2)
        ax2.text(
            -0.45, yy + 0.3, f"{lab}: levels {s:.3f} apart", fontsize=8.5, color=col
        )
    ax2.plot(w[:4], [0.5] * 4, "o", color=WEIGHT)
    ax2.text(0.0, 0.62, "w₀…w₃", fontsize=8.5, color=WEIGHT, ha="center")
    ax2.set_xlim(-0.47, 0.47)
    ax2.set_ylim(-0.5, 1.6)
    ax2.set_yticks([])
    ax2.set_xlabel("value (zoom on |w| < 0.45)")
    ax2.spines[["top", "right", "left"]].set_visible(False)
    save(fig, NB, "group_quant")
    return s_row, q_row, d_row, parts, d_grp, err_row, err_grp


# --------------------------------------------------------------------- 11. quantization trade-off
def quant_tradeoff():
    """Bytes vs quality for each format (the quantization cell output)."""
    names = ["float32", "INT8 row", "INT4 row", "INT4 g32", "INT3 g32", "INT2 g32"]
    share = [100.0, 25.4, 13.0, 14.2, 11.1, 7.9]
    loss = [3.3598, 3.3597, 3.3753, 3.3726, 3.3739, 3.7555]
    acc = [94.4, 94.4, 78.4, 80.4, 49.2, 5.4]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    cols = ["#8C8C8C", VALUE, KEY, QUERY, WEIGHT, HIGHLIGHT]
    for a, ys, lab in [
        (ax, loss, "val loss (nats/token)"),
        (ax2, acc, "test accuracy (%)"),
    ]:
        a.scatter(share, ys, c=cols, s=50, zorder=3)
        offsets = (
            [(6, 6), (6, 6), (-8, 14), (6, -14), (-30, 14), (6, 6)]
            if a is ax
            else [(6, 6), (6, 6), (-58, -4), (8, -2), (6, 6), (6, 6)]
        )
        for n, x, y, off in zip(names, share, ys, offsets):
            a.annotate(n, (x, y), off, textcoords="offset points", fontsize=8.5)
        a.set_xscale("log")
        a.set_xticks([8, 13, 25, 50, 100], ["8%", "13%", "25%", "50%", "100%"])
        a.set_xlabel("block weight bytes vs float32")
        a.set_ylabel(lab)
        a.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(3.33, 3.80)
    ax2.set_ylim(0, 105)
    ax2.errorbar(share, acc, yerr=4, fmt="none", ecolor="#BBBBBB", zorder=1)
    ax.set_title("Loss on 32,768 tokens: a precise ruler", fontsize=10.5)
    ax2.set_title("Accuracy on 500 sums (bars: about ±4 points)", fontsize=10.5)
    fig.suptitle(
        "INT8 is free; INT4 costs a little loss and many sums; INT2 breaks the model",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "quant_tradeoff")


# --------------------------------------------------------------------- 12. continuous batching
def simulate(lengths, n_slots, continuous):
    """The Engine's step loop without a model: returns (n_forward, log of {slot: (rid, kind)})."""
    waiting, running, out, free, slot = (
        list(range(len(lengths))),
        [],
        {},
        list(range(n_slots)),
        {},
    )
    n_fwd, log = 0, []
    while waiting or running:
        for r in [r for r in running if out[r] >= lengths[r]]:
            running.remove(r)
            free.append(slot[r])
        admitted = []
        if continuous or not running:
            while waiting and free:
                r = waiting.pop(0)
                slot[r] = free.pop(0)
                running.append(r)
                admitted.append(r)
                out[r] = 0
        for r in admitted:
            n_fwd += 1
            out[r] += 1
        decoding = [r for r in running if r not in admitted and out[r] < lengths[r]]
        if decoding:
            n_fwd += 1
            for r in decoding:
                out[r] += 1
        log.append(
            {slot[r]: (r, "P" if r in admitted else "D") for r in admitted + decoding}
        )
    return n_fwd, log


def continuous_batching():
    """Slots over steps, static vs continuous, for 10 requests of mixed lengths and 4 slots."""
    lengths = [8, 2, 3, 2, 6, 2, 3, 2, 7, 2]
    n_slots = 4
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.2), dpi=150, sharex=True)
    for ax, cont in zip(axes, [False, True]):
        n_fwd, log = simulate(lengths, n_slots, cont)
        for step, slots in enumerate(log):
            for s in range(n_slots):
                if s in slots:
                    rid, kind = slots[s]
                    ax.add_patch(
                        plt.Rectangle(
                            (step, s),
                            0.95,
                            0.9,
                            color=HEAD_COLORS[rid % 8],
                            alpha=1.0 if kind == "P" else 0.55,
                        )
                    )
                    ax.text(
                        step + 0.47,
                        s + 0.45,
                        f"R{rid}" if kind == "P" else "",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white",
                        weight="bold",
                    )
                else:
                    ax.add_patch(
                        plt.Rectangle((step, s), 0.95, 0.9, color=MASKED, alpha=0.6)
                    )
        ax.set_ylim(-0.1, n_slots)
        ax.set_yticks(
            [s + 0.45 for s in range(n_slots)], [f"slot {s}" for s in range(n_slots)]
        )
        name = "continuous" if cont else "static"
        busy = sum(1 for slots in log if slots)
        ax.set_title(
            f"{name}: {busy} busy steps, {n_fwd} forward passes (10 prefills + {n_fwd - 10} decodes)",
            fontsize=10.5,
            loc="left",
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[1].set_xlim(0, 21)
    axes[1].set_xlabel(
        "engine step (dark = prefill of a new request, light = decode, gray = idle slot)"
    )
    fig.suptitle(
        f"10 requests, 4 slots, lengths {lengths}: static waits for the longest; "
        "continuous refills a slot at once",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "continuous_batching")
    return simulate(lengths, n_slots, False)[0], simulate(lengths, n_slots, True)[0]


def batching_bench():
    """The benchmark cell output: forward passes and tokens/s, 64 requests, 8 slots."""
    # check that the simulation gives the notebook's counts
    mixed = [random.Random(i).choice([2, 4, 8, 60]) for i in range(64)]
    assert simulate([16] * 64, 8, False)[0] == simulate([16] * 64, 8, True)[0] == 184
    assert simulate(mixed, 8, False)[0] == 536 and simulate(mixed, 8, True)[0] == 229
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.2), dpi=150)
    labels = ["all 16 tokens", "2, 4, 8 or 60"]
    x = np.arange(2)
    for a, st, co, lab in [
        (ax, [184, 536], [184, 229], "forward passes"),
        (ax2, [2106, 972], [2141, 1903], "tokens/s"),
    ]:
        b1 = a.bar(x - 0.2, st, 0.4, color=KEY, label="static")
        b2 = a.bar(x + 0.2, co, 0.4, color=QUERY, label="continuous")
        for b in list(b1) + list(b2):
            a.text(
                b.get_x() + 0.2,
                b.get_height() * 1.01,
                f"{b.get_height():.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        a.set_xticks(x, labels)
        a.set_ylabel(lab)
        a.set_ylim(0, max(st + co) * 1.18)
        a.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle(
        "Same tokens, less waiting: the gain appears only when lengths differ",
        fontsize=10.5,
    )
    fig.tight_layout()
    save(fig, NB, "batching_bench")


# --------------------------------------------------------------------- 13. rope pairing for export
def rope_pairs():
    """Which dimensions RoPE turns together: interleaved (Meta) vs rotate_half (Hugging Face)."""
    fig, ax = canvas(22, 7.6)
    dk = 8
    text(
        ax,
        (11, 7.4),
        "Two ways to pair the d_k = 8 dimensions of one head for RoPE",
        size=11,
        weight="bold",
    )
    for row, (name, pairs, y) in enumerate(
        [
            (
                "Meta (interleaved): (0,1) (2,3) (4,5) (6,7)",
                [(0, 1), (2, 3), (4, 5), (6, 7)],
                4.0,
            ),
            (
                "Hugging Face rotate_half: (0,4) (1,5) (2,6) (3,7)",
                [(0, 4), (1, 5), (2, 6), (3, 7)],
                0.8,
            ),
        ]
    ):
        colors = [None] * dk
        for k, (i, j) in enumerate(pairs):
            colors[i] = colors[j] = HEAD_COLORS[k]
        matrix(
            ax,
            (6, y),
            1,
            dk,
            values=[[str(i) for i in range(dk)]],
            cell_colors=[colors],
        )
        text(ax, (6 + dk / 2, y + (1.6 if row == 0 else 2.3)), name, size=9.5)
        for k, (i, j) in enumerate(pairs):
            ax.annotate(
                "",
                (6 + j + 0.5, y + 1.0),
                (6 + i + 0.5, y + 1.0),
                arrowprops=dict(
                    arrowstyle="-",
                    color=HEAD_COLORS[k],
                    lw=1.4,
                    connectionstyle=f"arc3,rad={-0.5 if row == 0 else -0.3}",
                ),
            )
    text(ax, (5.6, 4.5), "frequency k = pair k", size=8.5, ha="right", color="#555")
    text(
        ax,
        (15.5, 3.0),
        "Same math, other order of the rows\nof W_Q and W_K. Converting Meta\n"
        "weights needs a permute; NanoLlama\nuses rotate_half, so it needs none.",
        size=9,
        ha="left",
    )
    save(fig, NB, "rope_pairs")


if __name__ == "__main__":
    pipeline()
    print("block linear FLOPs per token:", block_matmuls())
    flop_budget()
    stage_compute()
    sft_mask()
    sft_forgetting()
    print("advantages of the mixed group:", group_advantage().round(3))
    clip_and_kl()
    warmup_kl()
    print("group quant:", group_quant())
    quant_tradeoff()
    print("toy batching passes (static, continuous):", continuous_batching())
    batching_bench()
    rope_pairs()
    print("saved the figures of notebook 26")
