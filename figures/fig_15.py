"""Figures of notebook 15 (scaling laws and distributed training).

Run from the repository root: .venv/bin/python figures/fig_15.py

Measured numbers are copied from the outputs of solutions/15_scaling_distributed.ipynb
(each place says which cell). The other numbers are computed here.
"""

from __future__ import annotations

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

NB = "15"
GRAY = "#555555"
GOOD = "#2E7D32"
RANK_COLORS = HEAD_COLORS[:4]

# Chinchilla parameters (llmlab/distributed.py: EPOCH = Besiroglu et al., Eq. 3).
EPOCH = dict(A=482.01, B=2085.43, E=1.8172, alpha=0.3478, beta=0.3658)


def chinchilla_loss(N, D, p):
    return p["E"] + p["A"] / N ** p["alpha"] + p["B"] / D ** p["beta"]


def compute_optimal(C, p):
    """Hoffmann et al., Eq. 4 (the same code as llmlab.distributed.compute_optimal)."""
    s = p["alpha"] + p["beta"]
    G = (p["alpha"] * p["A"] / (p["beta"] * p["B"])) ** (1 / s)
    return G * (C / 6) ** (p["beta"] / s), (C / 6) ** (p["alpha"] / s) / G


# --------------------------------------------------------------------- 1. matmul FLOPs
def matmul_flops():
    """One forward product and the two backward products of a linear layer, with shapes."""
    fig, ax = canvas(28, 17)
    rows = [
        ("forward", "X", "(T, k)", QUERY, "W", "(k, n)", WEIGHT, "Y", "(T, n)", OUTPUT),
        (
            "backward 1",
            "dY",
            "(T, n)",
            OUTPUT,
            "Wᵀ",
            "(n, k)",
            WEIGHT,
            "dX",
            "(T, k)",
            QUERY,
        ),
        (
            "backward 2",
            "Xᵀ",
            "(k, T)",
            QUERY,
            "dY",
            "(T, n)",
            OUTPUT,
            "dW",
            "(k, n)",
            WEIGHT,
        ),
    ]
    dims = {"T": 3, "k": 2, "n": 4}
    y = 11.6
    for name, a, sa, ca, b, sb, cb, c, sc, cc in rows:
        ra, ka = (dims[s] for s in sa.strip("()").split(", "))
        rb, kb = (dims[s] for s in sb.strip("()").split(", "))
        rc, kc = (dims[s] for s in sc.strip("()").split(", "))
        text(ax, (0.2, y + 1.2), name, size=10, ha="left", weight="bold")
        matrix(ax, (3.5, y), ra, ka, color=ca, label=a, shape=sa, label_side="left")
        symbol(ax, (3.5 + ka + 0.9, y + 1.2), "@")
        matrix(ax, (3.5 + ka + 1.8, y), rb, kb, color=cb, label=None, shape=sb)
        text(
            ax,
            (3.5 + ka + 1.8 + kb / 2, y + rb + 0.35),
            b,
            size=11,
            weight="bold",
            va="bottom",
        )
        x_eq = 3.5 + ka + 1.8 + kb + 0.9
        symbol(ax, (x_eq, y + 1.2), "=")
        matrix(ax, (x_eq + 0.9, y), rc, kc, color=cc, shape=sc)
        text(
            ax,
            (x_eq + 0.9 + kc / 2, y + rc + 0.35),
            c,
            size=11,
            weight="bold",
            va="bottom",
        )
        text(
            ax,
            (19.0, y + 1.2),
            "T · k · n multiply-adds  =  2Tkn FLOPs",
            size=9.5,
            ha="left",
            color=GRAY,
        )
        y -= 5.6
    text(
        ax,
        (14, 16.7),
        "Each weight costs 2 FLOPs per token forward, and 4 more backward: 6N per token",
        size=11.5,
        weight="bold",
    )
    save(fig, NB, "matmul_flops")


# --------------------------------------------------------------------- 2. FLOPs breakdown
def flops_breakdown():
    """Where the forward FLOPs per token go, for the three models of the 🔬 cell."""
    V = 50304
    models = [(64, 2), (768, 12), (2048, 24)]
    names, blocks, attn, out = [], [], [], []
    for d, L in models:
        T = d
        b, a, o = 24 * L * d * d, 4 * L * T * d, 2 * d * V
        total = b + a + o
        names.append(f"d = {d}, L = {L}\nN = {12 * L * d * d:,}")
        blocks.append(b / total)
        attn.append(a / total)
        out.append(o / total)
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=150)
    yy = np.arange(3)[::-1]
    ax.barh(yy, blocks, color=WEIGHT, label="block weights 24Ld² (the 6N part)")
    ax.barh(yy, attn, left=blocks, color=QUERY, label="attention scores 4LTd")
    left2 = np.array(blocks) + np.array(attn)
    ax.barh(yy, out, left=left2, color=HIGHLIGHT, label="output layer 2dV")
    for y_, b, a, o in zip(yy, blocks, attn, out):
        if b > 0.05:
            ax.text(b / 2, y_, f"{b:.0%}", ha="center", va="center", color="white")
        if a > 0.05:
            ax.text(b + a / 2, y_, f"{a:.0%}", ha="center", va="center", color="white")
        ax.text(b + a + o / 2, y_, f"{o:.0%}", ha="center", va="center", color="white")
    ax.set_yticks(yy, names, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the forward FLOPs per token  (V = 50,304, T = d)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=8.5)
    ax.set_title(
        "6N counts only the brown part: it is most of the work only for large models",
        fontsize=11,
        weight="bold",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "flops_breakdown")


# --------------------------------------------------------------------- 3. sweep and held-out fit
def sweep_fit():
    """The 16 sweep points and the prediction of the held-out width."""
    # Cell "train_sweep" of the solution notebook.
    D = np.array([131072, 262144, 524288, 1048576])
    losses = {
        16: [2.948, 2.632, 2.505, 2.374],
        32: [2.656, 2.510, 2.409, 2.207],
        64: [2.531, 2.430, 2.192, 1.993],
        128: [2.477, 2.237, 2.031, 1.852],
    }
    params = {16: 6144, 32: 24576, 64: 98304, 128: 393216}
    # Cell "fit without the largest model".
    predicted = [2.400, 2.219, 2.061, 1.923]
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
    for i, (w, ls) in enumerate(losses.items()):
        held = w == 128
        ax.plot(
            D,
            ls,
            "o-" if not held else "s",
            color=HEAD_COLORS[i],
            ms=6,
            label=f"width {w}, N = {params[w]:,}" + ("  (held out)" if held else ""),
        )
    ax.plot(D, predicted, "x--", color=HEAD_COLORS[3], ms=9, mew=2, label="prediction")
    for d_, m_, p_ in zip(D, losses[128], predicted):
        ax.plot([d_, d_], [m_, p_], color=HIGHLIGHT, lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(D, ["131k", "262k", "524k", "1.05M"])
    ax.set_xlabel("training tokens D")
    ax.set_ylabel("validation loss (nats)")
    ax.legend(fontsize=8.5)
    ax.set_title(
        "Fit on 3 widths, predict the 4th: mean error 0.049 nats",
        fontsize=11,
        weight="bold",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "sweep_fit")


# --------------------------------------------------------------------- 4. the three terms
def loss_terms():
    """L = E + A/N^alpha + B/D^beta for the Chinchilla fit, with one model of 70B."""
    p = EPOCH
    D = np.geomspace(1e9, 1e14, 200)
    N = 70e9
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
    model_term = p["A"] / N ** p["alpha"]
    data_term = p["B"] / D ** p["beta"]
    ax.stackplot(
        D,
        np.full_like(D, p["E"]),
        np.full_like(D, model_term),
        data_term,
        colors=[MASKED, QUERY, KEY],
        alpha=0.85,
        labels=[
            f"E = {p['E']:.2f}: the entropy of text",
            f"A/N^α = {model_term:.2f}: the model is finite",
            "B/D^β: the training is finite",
        ],
    )
    ax.axvline(1.4e12, color=TEXT, ls=":", lw=1)
    total = chinchilla_loss(N, 1.4e12, p)
    ax.text(1.6e12, 1.2, f"Chinchilla: 1.4T tokens\nL = {total:.2f}", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_ylim(0, 3.6)
    ax.set_xlabel("training tokens D")
    ax.set_ylabel("predicted loss (nats)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title(
        "N = 70B with the Besiroglu et al. fit: more data only shrinks the orange term",
        fontsize=10.5,
        weight="bold",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "loss_terms")


# --------------------------------------------------------------------- 5. isoFLOP curves
def isoflop():
    """At a fixed C = 6ND, a larger N means a smaller D: the loss has a minimum."""
    p = EPOCH
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    N = np.geomspace(1e8, 3e12, 300)
    budgets = [1e21, 1e22, 1e23, 5.76e23, 1e24]
    opts = []
    for i, C in enumerate(budgets):
        D = C / (6 * N)
        ax.plot(N, chinchilla_loss(N, D, p), color=HEAD_COLORS[i], label=f"C = {C:.2g}")
        n_opt, d_opt = compute_optimal(C, p)
        opts.append((n_opt, chinchilla_loss(n_opt, d_opt, p)))
        ax.plot(n_opt, opts[-1][1], "o", color=HEAD_COLORS[i])
    n_g, d_g = compute_optimal(5.76e23, p)
    ax.annotate(
        f"Gopher budget: N_opt = {n_g / 1e9:.0f}B,\n{d_g / n_g:.0f} tokens per parameter",
        xy=(n_g, chinchilla_loss(n_g, d_g, p)),
        xytext=(1.5e11, 2.3),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color=TEXT),
    )
    ax.plot(*zip(*opts), "k--", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(1.85, 3.0)
    ax.set_xlabel("parameters N  (D = C / 6N)")
    ax.set_ylabel("predicted loss")
    ax.legend(fontsize=8, title="FLOPs", title_fontsize=8)
    ax.set_title(
        "Each budget: too small a model wastes data, too large a model starves",
        fontsize=10.5,
        weight="bold",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "isoflop")


# --------------------------------------------------------------------- 6. refit comparison
def chinchilla_refit():
    """Tokens per parameter and RMS error of the four parameter sets (cell of the refit)."""
    names = [
        "our fit",
        "Besiroglu\net al.",
        "Hoffmann\nEq. 10 (rounded)",
        "Hoffmann\nTeX",
    ]
    tok = [18, 18, 93, 59]
    rms = [0.0218, 0.0218, 0.0526, 0.0303]
    n_opt = [73, 72, 32, 40]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), dpi=150)
    colors = [OUTPUT, OUTPUT, HIGHLIGHT, KEY]
    axes[0].bar(names, rms, color=colors)
    axes[0].set_title("RMS error on the 240 points", fontsize=10)
    for i, v in enumerate(rms):
        axes[0].text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].bar(names, tok, color=colors)
    axes[1].set_title("tokens per parameter at 5.76e23 FLOPs", fontsize=10)
    for i, (v, n) in enumerate(zip(tok, n_opt)):
        axes[1].text(i, v, f"{v}  ({n}B)", ha="center", va="bottom", fontsize=8.5)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(
        "Small changes of the fitted numbers move the answer by 5x",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "chinchilla_refit")


# --------------------------------------------------------------------- 7. repeated data
def repeated_data():
    """D'/D as a function of the epochs, and the measured loss changes."""
    r_star = 15.387756  # llmlab.distributed.R_STAR_D
    epochs = np.geomspace(1, 200, 200)
    R = epochs - 1
    worth = (1 + r_star * (1 - np.exp(-R / r_star))) / epochs
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=150)
    ax = axes[0]
    ax.plot(epochs, worth, color=OUTPUT)
    for e in (4, 16, 64):
        w = (1 + r_star * (1 - np.exp(-(e - 1) / r_star))) / e
        ax.plot(e, w, "o", color=HIGHLIGHT)
        ax.text(e * 1.12, w + 0.02, f"{e} epochs: {w:.0%}", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("epochs (1 + R)")
    ax.set_ylabel("D' / D: worth of a seen token")
    ax.set_title("Muennighoff et al., R* = 15.4", fontsize=10)
    ax = axes[1]
    # The cell of repeat_experiment: measured val - 1 epoch, and the prediction.
    labels = ["4", "16", "64"]
    measured = [0.029, 0.062, 0.228]
    predicted = [0.017, 0.102, 0.375]
    x = np.arange(3)
    ax.bar(x - 0.2, measured, 0.4, color=OUTPUT, label="measured")
    ax.bar(x + 0.2, predicted, 0.4, color=MASKED, edgecolor=GRAY, label="predicted")
    for i in range(3):
        ax.text(
            i - 0.2,
            measured[i],
            f"+{measured[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        ax.text(
            i + 0.2,
            predicted[i],
            f"+{predicted[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x, [f"{e} epochs" for e in labels])
    ax.set_ylabel("validation loss − 1-epoch loss")
    ax.legend(fontsize=8.5)
    ax.set_title("our width-64 model, same D ≈ 10⁶ tokens", fontsize=10)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle(
        "A repeated token is worth less each time, and almost nothing after ~16 epochs",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "repeated_data")


# --------------------------------------------------------------------- 8. muP coordinate check
def mup_results():
    """Coordinate check and best learning rate per width (cells of Exercise 3 and the lr sweep)."""
    widths = [64, 256, 1024, 4096]
    sp = [0.109, 0.625, 26.578, 1147.154]
    mup = [0.036, 0.026, 0.024, 0.022]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), dpi=150)
    ax = axes[0]
    ax.plot(widths, sp, "o-", color=HIGHLIGHT, label="SP")
    ax.plot(widths, mup, "o-", color=OUTPUT, label="μP")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(widths, [str(w) for w in widths])
    ax.set_xlabel("width n")
    ax.set_ylabel("mean |change of the logits|")
    ax.set_title("after ONE Adam step at lr = 2⁻⁶", fontsize=10)
    ax.legend()
    ax = axes[1]
    w3 = [64, 256, 1024]
    best_sp = [-6.3, -7.6, -8.1]
    best_mup = [-5.7, -6.0, -5.5]
    ax.plot(w3, best_sp, "o-", color=HIGHLIGHT, label="SP: shift −1.9 octaves")
    ax.plot(w3, best_mup, "o-", color=OUTPUT, label="μP: shift +0.2 octaves")
    ax.set_xscale("log", base=2)
    ax.set_xticks(w3, [str(w) for w in w3])
    ax.set_xlabel("width n")
    ax.set_ylabel("best log₂(learning rate)")
    ax.set_title("best learning rate after 300 steps", fontsize=10)
    ax.legend(fontsize=8.5)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle(
        "In SP a wider model moves more per step, so its best lr falls. μP removes the drift",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "mup_results")


# --------------------------------------------------------------------- 9. DDP
def ddp_allreduce():
    """4 ranks, 4 batch shards, 4 gradients, one all-reduce, the same mean on each rank."""
    fig, ax = canvas(24, 11)
    grads = [[0.8, -0.4], [0.2, 0.0], [-0.2, 0.4], [0.4, 0.8]]
    mean = [sum(g[i] for g in grads) / 4 for i in range(2)]
    for r in range(4):
        x = 1 + r * 6
        c = RANK_COLORS[r]
        box(
            ax,
            (x, 8.2),
            4.6,
            1.3,
            f"rank {r}: full model copy",
            color="#F3F3F3",
            edge=c,
            size=8.5,
        )
        matrix(
            ax, (x + 0.8, 5.8), 2, 3, color=c, shape=f"rows {8 * r}-{8 * r + 7} of X"
        )
        text(ax, (x + 2.3, 7.95), "its 8 of 32 rows", size=8, color=GRAY)
        matrix(
            ax,
            (x + 1.3, 3.0),
            1,
            2,
            color=c,
            values=[[f"{v:+.1f}" for v in grads[r]]],
            fontsize=8,
        )
        text(ax, (x + 2.3, 4.35), f"local grad g{r}", size=8.5, color=c)
        arrow(ax, (x + 2.3, 5.05), (x + 2.3, 4.75), color=GRAY)
        matrix(
            ax,
            (x + 1.3, 0.3),
            1,
            2,
            color=OUTPUT,
            values=[[f"{v:+.2f}" for v in mean]],
            fontsize=8,
        )
        arrow(ax, (x + 2.3, 2.6), (x + 2.3, 1.45), color=OUTPUT)
    ax.plot([1, 23], [2.1, 2.1], color=OUTPUT, lw=6, alpha=0.25)
    text(ax, (12.3, 2.1), "all-reduce (sum), / 4", size=9, color=OUTPUT, weight="bold")
    text(
        ax,
        (12, 10.6),
        "DDP: different data on each rank, the same averaged gradient everywhere",
        size=11.5,
        weight="bold",
    )
    save(fig, NB, "ddp_allreduce")


# --------------------------------------------------------------------- 10. ring all-reduce
def ring_allreduce():
    """Reduce-scatter then all-gather on 4 ranks: each rank owns one chunk of the sum."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), dpi=150)
    titles = [
        "start: each rank has its own\nfull gradient (4 chunks)",
        "after reduce-scatter: rank r holds\nthe SUM of chunk r only",
        "after all-gather: every rank\nholds every summed chunk",
    ]
    for k, ax in enumerate(axes):
        ax.set_xlim(-0.6, 4.4)
        ax.set_ylim(-0.8, 4.4)
        ax.axis("off")
        ax.set_title(titles[k], fontsize=9.5)
        for r in range(4):
            y = 3 - r
            ax.text(-0.15, y + 0.4, f"rank {r}", ha="right", va="center", fontsize=8.5)
            for c in range(4):
                if k == 0:
                    col, lab, a = RANK_COLORS[r], f"g{r}[{c}]", 0.55
                elif k == 1:
                    show = c == r
                    col, lab, a = (
                        (OUTPUT, f"Σ[{c}]", 0.9) if show else (MASKED, "", 0.6)
                    )
                else:
                    col, lab, a = OUTPUT, f"Σ[{c}]", 0.9
                ax.add_patch(plt.Rectangle((c, y), 0.95, 0.8, color=col, alpha=a))
                ax.text(
                    c + 0.47,
                    y + 0.4,
                    lab,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if col != MASKED else TEXT,
                )
        ax.text(
            2,
            -0.5,
            ["", "sends (W−1)/W · Ψ per rank", "sends (W−1)/W · Ψ per rank"][k],
            ha="center",
            fontsize=8.5,
            color=GRAY,
        )
    fig.suptitle(
        "All-reduce = reduce-scatter + all-gather: about 2Ψ values sent per rank",
        fontsize=11,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "ring_allreduce")


# --------------------------------------------------------------------- 11. ZeRO memory
def zero_memory():
    """Bytes per parameter per rank for the four stages at W = 64, and 7.5B parameters."""
    W = 64
    stages = ["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3"]
    params = [2, 2, 2, 2 / W]
    grads = [2, 2, 2 / W, 2 / W]
    opt = [12, 12 / W, 12 / W, 12 / W]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=150)
    x = np.arange(4)
    ax.bar(x, params, color=QUERY, label="BF16 parameters (2)")
    ax.bar(x, grads, bottom=params, color=KEY, label="BF16 gradients (2)")
    b2 = np.array(params) + np.array(grads)
    ax.bar(x, opt, bottom=b2, color=VALUE, label="FP32 params + Adam m, v (12)")
    gb = [120.0, 31.4, 16.6, 1.9]  # the cell "Model states per GPU" of the notebook
    tot = b2 + np.array(opt)
    for i in range(4):
        ax.text(
            i,
            tot[i] + 0.3,
            f"{tot[i]:.2f} B/param\n{gb[i]} GB for 7.5B",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.axhline(48 / 7.5, color=HIGHLIGHT, ls=":", lw=1)
    ax.text(
        3.45,
        48 / 7.5 + 0.3,
        "48 GB L40S / 7.5B",
        color=HIGHLIGHT,
        fontsize=8,
        ha="right",
    )
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 20)
    ax.set_ylabel("bytes per parameter per rank")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.set_title(
        "ZeRO with W = 64: shard the green, then the orange, then the blue",
        fontsize=11,
        weight="bold",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "zero_memory")


# --------------------------------------------------------------------- 12. ZeRO-1 step
def zero1_step():
    """The flat gradient, the reduce-scatter, Adam on one slice, the all-gather."""
    fig, ax = canvas(26, 13.6)
    n, W = 1476, 4  # the MLP of the notebook: 1476 parameters, 4 ranks
    S = -(-n // W)
    rows_y = [10.2, 6.9, 3.6, 0.6]
    labels = [
        f"1. each rank: its flat gradient, {n} values = W · S with S = {S} (no padding here)",
        "2. reduce_scatter_tensor: rank r gets the summed slice r (then / W)",
        f"3. Adam on the slice: state for {S} values, not {n}",
        "4. all_gather_into_tensor: every rank gets all updated slices",
    ]
    for y, lab in zip(rows_y, labels):
        text(ax, (0.3, y + 1.75), lab, size=9.5, ha="left", weight="bold")
    text(
        ax,
        (13, 12.9),
        "ZeRO-1 on W = 4 ranks: the same Adam step, but each rank keeps 1/4 of the state",
        size=11.5,
        weight="bold",
    )
    for r in range(W):
        x0 = 0.5 + r * 6.4
        # row 1: full gradient per rank, 4 slices
        for c in range(W):
            ax.add_patch(
                plt.Rectangle(
                    (x0 + c * 1.4, rows_y[0]),
                    1.35,
                    1.0,
                    color=RANK_COLORS[r],
                    alpha=0.45,
                )
            )
        text(
            ax,
            (x0 + 2.8, rows_y[0] - 0.35),
            f"rank {r}: g{r}, {S * W} values",
            size=8,
            color=GRAY,
        )
        # row 2: only own slice
        for c in range(W):
            col = OUTPUT if c == r else MASKED
            ax.add_patch(
                plt.Rectangle(
                    (x0 + c * 1.4, rows_y[1]),
                    1.35,
                    1.0,
                    color=col,
                    alpha=0.9 if c == r else 0.4,
                )
            )
        text(ax, (x0 + r * 1.4 + 0.67, rows_y[1] + 0.5), "Σ/W", size=7.5, color="white")
        text(
            ax,
            (x0 + 2.8, rows_y[1] - 0.35),
            f"values {r * S}–{(r + 1) * S - 1}",
            size=8,
            color=GRAY,
        )
        # row 3: Adam
        ax.add_patch(plt.Rectangle((x0 + r * 1.4, rows_y[2]), 1.35, 1.0, color=VALUE))
        text(
            ax, (x0 + r * 1.4 + 0.67, rows_y[2] + 0.5), "m, v", size=7.5, color="white"
        )
        # row 4: all params
        for c in range(W):
            ax.add_patch(
                plt.Rectangle(
                    (x0 + c * 1.4, rows_y[3]), 1.35, 1.0, color=QUERY, alpha=0.9
                )
            )
        text(
            ax,
            (x0 + 2.8, rows_y[3] - 0.35),
            "the same new parameters",
            size=8,
            color=GRAY,
        )
    save(fig, NB, "zero1_step")


# --------------------------------------------------------------------- 13. Megatron MLP
def tp_mlp_split():
    """X @ [A1 A2] -> GELU -> [Z1 Z2] @ [B1; B2] -> partial sums -> all-reduce."""
    fig, ax = canvas(30, 11)
    c1, c2 = RANK_COLORS[0], RANK_COLORS[1]
    # X
    matrix(ax, (0.5, 4), 3, 2, color=QUERY, label="X", shape="(T, d)")
    symbol(ax, (3.4, 5.5), "@")
    cols = [[c1] * 2 + [c2] * 2 for _ in range(2)]
    matrix(
        ax, (4.3, 4.5), 2, 4, cell_colors=cols, label="A = [A₁ | A₂]", shape="(d, h)"
    )
    text(ax, (5.3, 3.6), "A₁ (d, h/2)", size=8, color=c1)
    text(ax, (7.3, 3.6), "A₂", size=8, color=c2)
    symbol(ax, (9.4, 5.5), "→")
    text(ax, (9.4, 6.4), "GELU", size=8.5, color=GRAY)
    zc = [[c1] * 2 + [c2] * 2 for _ in range(3)]
    matrix(ax, (10.3, 4), 3, 4, cell_colors=zc, label="Z = [Z₁ | Z₂]", shape="(T, h)")
    symbol(ax, (15.1, 5.5), "@")
    bc = [[c1] * 2, [c1] * 2, [c2] * 2, [c2] * 2]
    matrix(ax, (16, 3.5), 4, 2, cell_colors=bc, label="B = [B₁ ; B₂]", shape="(h, d)")
    text(ax, (18.8, 6.5), "B₁", size=8, color=c1, ha="left")
    text(ax, (18.8, 4.5), "B₂", size=8, color=c2, ha="left")
    symbol(ax, (20.2, 5.5), "=")
    matrix(ax, (21, 4), 3, 2, color=c1, label="Z₁B₁", shape="rank 0")
    symbol(ax, (23.6, 5.5), "+")
    matrix(ax, (24.2, 4), 3, 2, color=c2, label="Z₂B₂", shape="rank 1")
    symbol(ax, (26.8, 5.5), "=")
    matrix(ax, (27.4, 4), 3, 2, color=OUTPUT, label="Y", shape="(T, d)")
    text(ax, (24.6, 2.4), "g: all-reduce", size=9, color=HIGHLIGHT, weight="bold")
    text(
        ax,
        (8.5, 1.6),
        "columns of A: no communication,\nGELU acts element by element",
        size=8.5,
        color=GRAY,
    )
    text(
        ax,
        (17, 1.6),
        "rows of B: each rank makes\na partial sum of the full Y",
        size=8.5,
        color=GRAY,
    )
    text(
        ax,
        (15, 10.4),
        "Megatron MLP with t = 2: rank 0 owns the blue pieces, rank 1 the orange",
        size=11.5,
        weight="bold",
    )
    text(
        ax,
        (15, 9.4),
        "in PyTorch: w1 = nn.Linear(d, h).weight is (h, d), so 'columns of A' = "
        "w1.chunk(t, dim=0); 'rows of B' = w2.chunk(t, dim=1)",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "tp_mlp_split")


# --------------------------------------------------------------------- 14. f and g
def f_g_operators():
    """Forward and backward of the f and g operators around the split MLP."""
    fig, ax = canvas(26, 10)
    for k, (yy, title, f_lab, g_lab, col) in enumerate(
        [
            (6.0, "forward", "f = identity", "g = all-reduce", QUERY),
            (1.0, "backward", "f = all-reduce", "g = identity", HIGHLIGHT),
        ]
    ):
        text(ax, (0.2, yy + 1.2), title, size=10, weight="bold", ha="left")
        box(ax, (2.8, yy + 0.6), 2.4, 1.2, "X" if k == 0 else "dL/dX", color="#F3F3F3")
        box(
            ax,
            (6.5, yy + 0.6),
            3.0,
            1.2,
            f_lab,
            color="#FDE8E8" if k else "#EEEEEE",
            size=8.5,
        )
        for r, (dy, c) in enumerate([(1.5, RANK_COLORS[0]), (-0.3, RANK_COLORS[1])]):
            box(
                ax,
                (11, yy + dy),
                5.6,
                1.0,
                f"rank {r}: GELU(X A{r + 1}) B{r + 1}",
                color=c,
                text_color="white",
                size=8.5,
            )
        box(
            ax,
            (18, yy + 0.6),
            3.0,
            1.2,
            g_lab,
            color="#FDE8E8" if not k else "#EEEEEE",
            size=8.5,
        )
        box(ax, (22.3, yy + 0.6), 2.4, 1.2, "Y" if k == 0 else "dL/dY", color="#F3F3F3")
        pts = [(5.2, 6.5), (9.5, 11), (16.6, 18), (21, 22.3)]
        for a, b in pts:
            if k == 0:
                arrow(ax, (a, yy + 1.2), (b, yy + 1.2), color=col)
            else:
                arrow(ax, (b, yy + 1.2), (a, yy + 1.2), color=col)
    text(
        ax,
        (13, 9.6),
        "f and g are mirror images: each sums over ranks in one direction only",
        size=11.5,
        weight="bold",
    )
    text(
        ax,
        (13, 0.2),
        "backward: each rank knows only the part of dL/dX that flows through its "
        "own columns, so f must add the parts",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "f_g_operators")


# --------------------------------------------------------------------- 15. sequence parallel
def sequence_parallel():
    """Which activation rows each rank holds in TP and in TP + SP."""
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.3), dpi=150, gridspec_kw=dict(width_ratios=[2.2, 1])
    )
    ax = axes[0]
    ax.set_xlim(0, 22)
    ax.set_ylim(-1.2, 6.5)
    ax.axis("off")
    regions = [
        (0.5, "x, LayerNorm", "(T/t, d) shard", True),
        (6.5, "all-gather", "", None),
        (9.5, "MLP (TP)", "(T, h/t)", False),
        (15.5, "reduce-scatter", "", None),
        (18.5, "+ x", "(T/t, d) shard", True),
    ]
    for x0, name, shp, sharded in regions:
        if sharded is None:
            ax.text(
                x0 + 1.4,
                3,
                name,
                ha="center",
                va="center",
                fontsize=8.5,
                color=HIGHLIGHT,
                weight="bold",
                rotation=90,
            )
            continue
        for r in range(4):
            for c in range(3 if sharded else 4):
                if sharded:
                    ax.add_patch(
                        plt.Rectangle(
                            (x0 + c, 4.5 - r * 1.1),
                            0.95,
                            1.0,
                            color=RANK_COLORS[r],
                            alpha=0.85,
                        )
                    )
                else:
                    ax.add_patch(
                        plt.Rectangle(
                            (x0 + c * 1.1, 4.5 - r * 1.1),
                            1.0,
                            1.0,
                            color=RANK_COLORS[c],
                            alpha=0.85,
                        )
                    )
        ax.text(x0 + 1.6, 6.0, name, ha="center", fontsize=9.5, weight="bold")
        ax.text(x0 + 1.6, -0.9, shp, ha="center", fontsize=8.5, color=GRAY)
    ax.set_title(
        "TP + SP on t = 4 ranks: color = the rank that holds the cell\n"
        "(sharded by rows of T outside the MLP, by columns of h inside)",
        fontsize=9.5,
    )
    ax2 = axes[1]
    # The 🔬 cell of sequence parallelism: saved (T, d)-sized activations on rank 0.
    ax2.bar(
        ["TP only", "TP + SP"], [8192, 2048], color=[MASKED, OUTPUT], edgecolor=GRAY
    )
    for i, v in enumerate([8192, 2048]):
        ax2.text(i, v, f"{v:,} B", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("saved (T, d) activations, rank 0")
    ax2.set_title("measured: 4x fewer bytes", fontsize=10)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "sequence_parallel")


# --------------------------------------------------------------------- 16. pipeline timelines
def gpipe(p, m, s):
    return [("F", i) for i in range(m)] + [("B", i) for i in reversed(range(m))]


def one_f_one_b(p, m, s):
    warm = min(p - s - 1, m)
    ops = [("F", i) for i in range(warm)]
    f, b = warm, 0
    while f < m:
        ops += [("F", f), ("B", b)]
        f, b = f + 1, b + 1
    return ops + [("B", i) for i in range(b, m)]


def simulate(schedule_fn, p, m, tf=1.0, tb=2.0):
    """The same event simulation as llmlab.distributed.simulate_pipeline, with start times."""
    schedules = [schedule_fn(p, m, s) for s in range(p)]
    finish, clock, nxt, events = {}, [0.0] * p, [0] * p, []
    flight, peak = [0] * p, [0] * p
    while any(nxt[s] < len(schedules[s]) for s in range(p)):
        for s in range(p):
            if nxt[s] >= len(schedules[s]):
                continue
            op, i = schedules[s][nxt[s]]
            needs = [("F", s - 1, i)] if op == "F" and s > 0 else []
            if op == "B":
                needs = [("F", s, i)] + ([("B", s + 1, i)] if s < p - 1 else [])
            if not all(n_ in finish for n_ in needs):
                continue
            start = max([clock[s]] + [finish[n_] for n_ in needs])
            clock[s] = start + (tf if op == "F" else tb)
            finish[(op, s, i)] = clock[s]
            events.append((s, op, i, start, clock[s] - start))
            flight[s] += 1 if op == "F" else -1
            peak[s] = max(peak[s], flight[s])
            nxt[s] += 1
    return events, max(clock), peak


def pipeline_timeline():
    p, m = 4, 8
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.4), dpi=150, sharex=True)
    for ax, (name, fn) in zip(axes, [("GPipe", gpipe), ("1F1B", one_f_one_b)]):
        events, total, peak = simulate(fn, p, m)
        for s, op, i, start, dur in events:
            col = QUERY if op == "F" else VALUE
            ax.add_patch(
                plt.Rectangle(
                    (start, p - 1 - s + 0.1),
                    dur,
                    0.8,
                    color=col,
                    alpha=0.55 + 0.45 * (i % 2),
                    ec="white",
                )
            )
            ax.text(
                start + dur / 2,
                p - 1 - s + 0.5,
                f"{op}{i}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white",
            )
        ax.set_xlim(0, 34)
        ax.set_ylim(0, p)
        ax.set_yticks(
            [p - 1 - s + 0.5 for s in range(p)],
            [f"stage {s}  (peak {peak[s]})" for s in range(p)],
            fontsize=8.5,
        )
        bubble = (total - m * 3) / (m * 3)
        ax.set_title(
            f"{name}: time {total:.0f}, bubble {bubble:.3f} = (p−1)/m, "
            f"microbatches in flight per stage {peak}",
            fontsize=10,
        )
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[1].set_xlabel("time (t_f = 1, t_b = 2), p = 4, m = 8")
    fig.suptitle(
        "Same bubble (white gaps), but 1F1B frees each microbatch much sooner",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "pipeline_timeline")


def pipeline_bubble():
    """Bubble (p-1)/m from the simulation (p = 4) against m."""
    p = 4
    ms = [1, 2, 4, 8, 16, 32]
    sims = []
    for m in ms:
        _, total, _ = simulate(one_f_one_b, p, m)
        sims.append((total - 3 * m) / (3 * m))
    fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=150)
    mm = np.geomspace(1, 32, 100)
    ax.plot(mm, (p - 1) / mm, color=GRAY, label="(p − 1)/m")
    ax.plot(ms, sims, "o", color=OUTPUT, label="simulated 1F1B, p = 4")
    ax.plot(
        ms,
        [(p - 1) / (2 * m) for m in ms],
        "--",
        color=KEY,
        label="interleaved, v = 2 (formula)",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms, [str(m) for m in ms])
    ax.set_xlabel("microbatches m")
    ax.set_ylabel("bubble / ideal time")
    ax.legend(fontsize=8.5)
    ax.set_title(
        "More microbatches hide the fill and the drain", fontsize=10.5, weight="bold"
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "pipeline_bubble")


# --------------------------------------------------------------------- 17. ring attention
def ring_attention():
    """Left: which K/V block each rank holds at each step. Right: the causal block mask."""
    P = 4
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)
    ax = axes[0]
    ax.set_xlim(-1.4, P)
    ax.set_ylim(-0.9, P + 0.4)
    ax.axis("off")
    for step in range(P):
        ax.text(step + 0.5, P + 0.15, f"step {step}", ha="center", fontsize=9)
        for rank in range(P):
            owner = (rank - step) % P
            used = owner <= rank
            col = RANK_COLORS[owner] if used else MASKED
            ax.add_patch(
                plt.Rectangle(
                    (step + 0.05, P - 1 - rank + 0.05),
                    0.9,
                    0.9,
                    color=col,
                    alpha=0.9 if used else 0.6,
                )
            )
            ax.text(
                step + 0.5,
                P - 1 - rank + 0.5,
                f"KV{owner}" + ("" if used else "\nskip"),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if used else TEXT,
            )
    for rank in range(P):
        ax.text(
            -0.15,
            P - 1 - rank + 0.5,
            f"rank {rank}\nholds Q{rank}",
            ha="right",
            va="center",
            fontsize=8.5,
            color=RANK_COLORS[rank],
        )
    ax.text(
        P / 2,
        -0.55,
        "after each step, every rank sends its KV block to rank + 1",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    ax.set_title("the blocks travel around the ring", fontsize=10)
    ax = axes[1]
    T = 16
    mask = np.zeros((T, T, 3)) + 1
    for i in range(T):
        for j in range(T):
            if j <= i:
                c = matplotlib_rgb(RANK_COLORS[j // 4])
                mask[i, j] = c if (i // 4 != j // 4 or j <= i) else (1, 1, 1)
            else:
                mask[i, j] = matplotlib_rgb(MASKED)
    ax.imshow(mask)
    for b in range(1, P):
        ax.axhline(b * 4 - 0.5, color="white", lw=2)
        ax.axvline(b * 4 - 0.5, color="white", lw=2)
    ax.set_xticks([1.5 + 4 * b for b in range(P)], [f"KV{b}" for b in range(P)])
    ax.set_yticks([1.5 + 4 * b for b in range(P)], [f"Q{b}" for b in range(P)])
    ax.set_title(
        "causal scores, T = 16, P = 4: rank r computes\nrow r; gray blocks are skipped",
        fontsize=10,
    )
    fig.suptitle(
        "Ring attention: no rank ever holds more than T/P keys and values",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "ring_attention")


def matplotlib_rgb(color):
    from matplotlib.colors import to_rgb

    return to_rgb(color)


# --------------------------------------------------------------------- 18. checkpointing
def checkpoint_memory():
    """Plain vs checkpointed saved activations (the 🔬 cell of section 9)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.4), dpi=150, gridspec_kw=dict(width_ratios=[1.6, 1])
    )
    ax = axes[0]
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 5)
    ax.axis("off")
    for y, name, keep_all in [(3.0, "plain", True), (0.6, "checkpointed", False)]:
        ax.text(0, y + 0.45, name, fontsize=9.5, weight="bold", va="center")
        for L in range(8):
            x = 3 + L * 1.7
            ax.add_patch(plt.Rectangle((x, y), 0.35, 0.9, color=OUTPUT))
            ax.add_patch(
                plt.Rectangle(
                    (x + 0.4, y),
                    1.1,
                    0.9,
                    color=KEY if keep_all else MASKED,
                    alpha=0.85 if keep_all else 0.5,
                )
            )
    ax.text(
        10,
        4.4,
        "purple: block input (0.5 MiB)   orange: activations inside the block",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    ax.text(
        10,
        0.15,
        "gray = freed after the forward, recomputed in the backward",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    ax2 = axes[1]
    ax2.bar(["plain", "checkpointed"], [65.5, 5.3], color=[KEY, OUTPUT])
    for i, v in enumerate([65.5, 5.3]):
        ax2.text(i, v, f"{v} MiB", ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("saved for backward (MiB)")
    ax2.set_title("measured: 12.4x less, same gradients", fontsize=10)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.suptitle(
        "Activation checkpointing on the 8-layer GPT (d = T = 128, B = 8)",
        fontsize=11.5,
        weight="bold",
    )
    fig.tight_layout()
    save(fig, NB, "checkpoint_memory")


# --------------------------------------------------------------------- 19. offload break-even
def offload_breakeven():
    psi = 13e9
    t_pcie = 2 * psi * 2 / 32e9
    flops = 0.4 * 362e12
    tokens = np.geomspace(256, 131072, 200)
    t_comp = 6 * psi * tokens / flops
    be = t_pcie * flops / (6 * psi)
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.plot(tokens, t_comp, color=QUERY, label="compute 6Ψ·tokens at 40% of 362 TFLOPS")
    ax.axhline(
        t_pcie, color=HIGHLIGHT, label=f"PCIe: 4Ψ bytes at 32 GB/s = {t_pcie:.2f} s"
    )
    ax.axvline(be, color=GRAY, ls=":")
    ax.text(be * 1.15, 0.3, f"break-even\n{be:,.0f} tokens", fontsize=8.5)
    ax.fill_between(
        tokens, t_comp, t_pcie, where=t_comp < t_pcie, color=HIGHLIGHT, alpha=0.12
    )
    ax.text(600, 3, "PCIe-bound:\nthe GPU waits", fontsize=8.5, color=HIGHLIGHT)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("tokens per step")
    ax.set_ylabel("seconds per step")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(
        "ZeRO-Offload, 13B on one L40S: big steps hide the copies",
        fontsize=10.5,
        weight="bold",
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "offload_breakeven")


if __name__ == "__main__":
    matmul_flops()
    flops_breakdown()
    sweep_fit()
    loss_terms()
    isoflop()
    chinchilla_refit()
    repeated_data()
    mup_results()
    ddp_allreduce()
    ring_allreduce()
    zero_memory()
    zero1_step()
    tp_mlp_split()
    f_g_operators()
    sequence_parallel()
    pipeline_timeline()
    pipeline_bubble()
    ring_attention()
    checkpoint_memory()
    offload_breakeven()
