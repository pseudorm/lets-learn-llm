"""Figures of notebook 08 (long-context attention). Run: .venv/bin/python figures/fig_08.py

The numbers of the measured plots come from the outputs of solutions/08_long_context.ipynb.
The other numbers are computed here, with the same code as the notebook (llmlab).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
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
    brace,
    canvas,
    matrix,
    save,
    symbol,
    text,
)
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llmlab.attention_variants as av  # noqa: E402

NB = "08"
GRAY = "#555555"
GOOD = "#2E7D32"
LATENT = "#2A9D8F"  # teal: the cached MLA latent and the shared V4 entries
ROPE = "#E9C46A"  # yellow: the RoPE part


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


# ============================================================ 1. the cache strategies
def cache_strategies():
    """One strip of T = 32 cached tokens per method: what is stored, and what the last query reads."""
    T = 32
    fig, ax = canvas(44, 21)
    text(
        ax,
        (22, 20.6),
        "What each method stores for T = 32 tokens, and what the newest query reads (dark)",
        size=12,
        weight="bold",
    )
    rows = [
        ("MHA / GQA", "a key AND a value per KV head, every token", "full"),
        ("MLA", "one small latent per token", "mla"),
        ("window + sinks", "only the sinks and the last n_win tokens", "swa"),
        ("DSA", "MLA latent + a tiny indexer key per token", "dsa"),
        ("CSA  (m = 4)", "window + one entry per 4 tokens", "csa"),
        ("HCA  (m' = 8)", "window + one entry per 8 tokens", "hca"),
    ]
    x0 = 9.5
    dsa_pick = {2, 9, 17, 20, 26}
    csa_pick = {1, 4}
    for r, (name, note, kind) in enumerate(rows):
        y = 17.2 - r * 3.0
        text(ax, (0.3, y + 0.75), name, size=10, ha="left", weight="bold")
        text(ax, (0.3, y - 0.05), note, size=7.5, ha="left", color=GRAY)
        for s in range(T):
            x = x0 + s
            read = False
            if kind == "full":
                cell(ax, x, y, KEY, h=0.75, alpha=0.9)
                cell(ax, x, y + 0.75, VALUE, h=0.75, alpha=0.9)
                continue
            if kind in ("mla", "dsa"):
                read = kind == "mla" or s in dsa_pick or s == T - 1
                cell(ax, x, y, LATENT, h=0.8, alpha=0.95 if read else 0.3)
                if kind == "dsa":
                    cell(ax, x, y + 0.8, WEIGHT, h=0.25, alpha=0.6)
                continue
            in_window = s >= T - 6
            if kind == "swa":
                if in_window or s == 0:
                    cell(ax, x, y, LATENT, h=0.8, alpha=0.95)
                else:
                    cell(ax, x, y, MASKED, h=0.8, alpha=0.5)
                continue
            # csa / hca: compressed entries drawn above the token strip
            if in_window:
                cell(ax, x, y, LATENT, h=0.8, alpha=0.95)
            else:
                cell(ax, x, y, MASKED, h=0.8, alpha=0.5)
        if kind in ("csa", "hca"):
            m = 4 if kind == "csa" else 8
            block_mask = av.compressed_causal_mask(T, m)[T - 1]  # the last query
            for i in range(T // m):
                visible = bool(block_mask[i])
                chosen = kind == "hca" or i in csa_pick
                color = OUTPUT if visible else MASKED
                cell(
                    ax,
                    x0 + i * m + 0.08,
                    y + 0.95,
                    color,
                    w=m - 0.16,
                    h=0.8,
                    alpha=0.95 if (visible and chosen) else 0.3,
                    label="" if not visible else ("read" if chosen else ""),
                    size=7,
                )
        # the query
        text(ax, (x0 + T + 0.6, y + 0.5), "◀ query", size=8.5, ha="left", color=QUERY)
    # read counts
    counts = [
        "reads 32",
        "reads 32",
        "reads 1 + 6",
        "reads 6 (+ scores 32)",
        "reads 6 + 2",
        "reads 6 + 4",
    ]
    for r, c in enumerate(counts):
        text(ax, (x0 + T + 0.6, 17.2 - r * 3.0 - 0.35), c, size=7.5, ha="left")
    # legend
    ly = 0.25
    for i, (color, label) in enumerate(
        [
            (KEY, "key"),
            (VALUE, "value"),
            (LATENT, "one shared entry (key = value)"),
            (WEIGHT, "indexer key"),
            (OUTPUT, "compressed entry"),
            (MASKED, "not stored / not visible"),
        ]
    ):
        x = 1 + i * 7.2
        cell(ax, x, ly, color, w=0.8, h=0.6)
        text(ax, (x + 1.1, ly + 0.3), label, size=8, ha="left")
    save(fig, NB, "cache_strategies")


# ============================================================ 2. RoPE: turns and ramp
def rope_turns():
    """Turns r_i = L / lambda_i of each pair inside L = 4096 (d = 64), with the YaRN zones."""
    d, L, base = 64, 4096, 10000.0
    i = np.arange(d // 2)
    theta = base ** (-2 * i / d)
    turns = L * theta / (2 * math.pi)

    def correction_dim(r):
        return d * math.log(L / (r * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(correction_dim(32.0)), 0)  # 10
    high = min(math.ceil(correction_dim(1.0)), d - 1)  # 23
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    colors = [VALUE if r > 32 else (HIGHLIGHT if r < 1 else KEY) for r in turns]
    ax.bar(i, turns, color=colors, alpha=0.85)
    ax.set_yscale("log")
    ax.axhline(32, color=GRAY, ls="--", lw=1)
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.text(31.6, 38, "β = 32 turns", ha="right", fontsize=8.5, color=GRAY)
    ax.text(31.6, 1.2, "α = 1 turn", ha="right", fontsize=8.5, color=GRAY)
    ax.axvspan(low - 0.5, high + 0.5, color=KEY, alpha=0.08)
    ax.text(
        (low + high) / 2,
        3000,
        f"YaRN ramp: low = {low} … high = {high}",
        ha="center",
        fontsize=8.5,
        color=KEY,
    )
    ax.text(
        4.5,
        2500,
        "fast pairs: have seen\nevery angle many times",
        ha="center",
        fontsize=8.5,
        color=VALUE,
    )
    ax.text(
        27.5,
        1500,
        "slow pairs: less than one\nturn inside L. Positions\nbeyond L give NEW angles",
        ha="center",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    ax.set_ylim(0.03, 10000)
    ax.set_xlabel("pair index i  (fast → slow)")
    ax.set_ylabel("turns inside L = 4096")
    ax.set_title(
        "How often each pair goes round the circle during training (d = 64, b = 10⁴)",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "rope_turns")
    return low, high, int((turns < 1).sum())


def rope_freq_change():
    """theta_i' / theta_i per pair for PI, NTK-aware and YaRN (d = 64, L = 4096, s = 8)."""
    d, L, s = 64, 4096, 8.0
    base_freq, _ = av.rope_inv_freq(d)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=150, sharey=True)
    notes = {
        "pi": "PI: every pair is slowed by s.\nThe fast pairs lose their resolution.",
        "ntk": "NTK-aware: a new base b' = b·s^(d/(d−2)).\nPair 0 is kept, the last pair ÷ s.",
        "yarn": "YaRN: keep the fast pairs, ÷ s the slow\npairs, a linear ramp in between.",
    }
    for ax, method in zip(axes, ["pi", "ntk", "yarn"]):
        new_freq, factor = av.rope_inv_freq(d, 10000.0, method, s, original_len=L)
        ratio = (new_freq / base_freq).numpy()
        colors = [
            VALUE if r > 0.999 else (HIGHLIGHT if r < 1 / s + 1e-4 else KEY)
            for r in ratio
        ]
        ax.bar(range(d // 2), ratio, color=colors, alpha=0.85)
        ax.set_yscale("log")
        ax.set_ylim(0.08, 1.6)
        ax.axhline(1, color=GRAY, lw=0.8)
        ax.axhline(1 / s, color=GRAY, ls=":", lw=1)
        ax.set_title(notes[method], fontsize=9)
        ax.set_xlabel("pair index i (fast → slow)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        if method == "yarn":
            ax.text(
                31,
                1.2,
                f"+ cos, sin × {factor:.3f}",
                ha="right",
                fontsize=8.5,
                color=HIGHLIGHT,
            )
    axes[0].set_yticks([1 / s, 0.25, 0.5, 1], ["1/8", "1/4", "1/2", "1 (kept)"])
    axes[0].set_ylabel("θ'ᵢ / θᵢ")
    fig.suptitle(
        "Which pairs each method slows down (d = 64, L = 4096, s = 8). "
        "Green = kept, red = ÷ s, orange = in between",
        fontsize=10.5,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "rope_freq_change")


def rope_angle_range():
    """For one fast and one slow pair: the angle range seen in training, and at L' = sL."""
    d, L, s = 64, 4096, 8
    base_freq, _ = av.rope_inv_freq(d)
    pairs = {"fast pair i = 0": 0, "slow pair i = 31": 31}
    methods = ["none", "pi", "yarn"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), dpi=150)
    for row, (pname, i) in enumerate(pairs.items()):
        for col, method in enumerate(methods):
            ax = axes[row, col]
            freq, _ = av.rope_inv_freq(d, 10000.0, method, float(s), original_len=L)
            theta_train = float(base_freq[i])
            theta_new = float(freq[i])
            ax.set_xlim(-1.35, 1.35)
            ax.set_ylim(-1.45, 1.35)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#BBBBBB"))
            seen = theta_train * (L - 1)
            reached = theta_new * (s * L - 1)
            if seen < 2 * math.pi:
                a = np.linspace(0, seen, 100)
                ax.plot(np.cos(a), np.sin(a), color=VALUE, lw=7, alpha=0.6)
            else:
                a = np.linspace(0, 2 * math.pi, 100)
                ax.plot(np.cos(a), np.sin(a), color=VALUE, lw=7, alpha=0.6)
            if reached > seen + 1e-6 and seen < 2 * math.pi:
                a = np.linspace(seen, min(reached, 2 * math.pi), 100)
                ax.plot(
                    0.82 * np.cos(a), 0.82 * np.sin(a), color=HIGHLIGHT, lw=5, alpha=0.8
                )
            # the angle between two neighbouring positions
            step = theta_new
            ax.annotate(
                "",
                xy=(math.cos(step), math.sin(step)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=QUERY, lw=1.6),
            )
            ax.annotate(
                "",
                xy=(1, 0),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=KEY, lw=1.6),
            )
            if i == 0:
                caption = f"neighbours differ by {math.degrees(step):.1f}°" + (
                    "" if method == "none" else "  (trained: 57.3°)"
                )
            else:
                caption = (
                    f"angle at L' = sL: {math.degrees(reached):.0f}°\n"
                    f"seen in training: 0 … {math.degrees(seen):.0f}°"
                )
            ax.text(0, -1.25, caption, ha="center", va="top", fontsize=8.5)
            if row == 0:
                ax.set_title(
                    {"none": "no scaling", "pi": "PI", "yarn": "YaRN"}[method],
                    fontsize=11,
                    weight="bold",
                )
        axes[row, 0].text(
            -1.6, 0, pname, rotation=90, ha="center", va="center", fontsize=10
        )
    fig.suptitle(
        "Green: the angles a pair took in training (0 … L). Red: new angles at positions L … sL.\n"
        "Blue vs orange arrow: the angle between two neighbouring positions.",
        fontsize=10,
        y=0.99,
    )
    fig.tight_layout()
    save(fig, NB, "rope_angle_range")


def rope_loss_result():
    """The measured losses of the 🔬 cell of Section 2."""
    # From solutions/08_long_context.ipynb, Section 2 🔬 cell (reference loss 2.005 at T = 64).
    results = {
        "none": (2.006, 2.163),
        "pi": (3.090, 3.165),
        "ntk": (2.027, 2.137),
        "yarn": (2.065, 2.092),
    }
    fig, ax = plt.subplots(figsize=(8, 3.3), dpi=150)
    x = np.arange(len(results))
    inside = [v[0] for v in results.values()]
    beyond = [v[1] for v in results.values()]
    b1 = ax.bar(
        x - 0.2, inside, 0.4, color=QUERY, alpha=0.85, label="positions 0-63 (seen)"
    )
    b2 = ax.bar(
        x + 0.2, beyond, 0.4, color=KEY, alpha=0.85, label="positions 64-255 (new)"
    )
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{bar.get_height():.3f}",
                ha="center",
                fontsize=8,
            )
    ax.axhline(2.005, color=GRAY, ls=":", lw=1)
    ax.text(
        -0.45,
        3.3,
        "dotted line: loss at T = 64, 2.005",
        ha="left",
        va="top",
        fontsize=8,
        color=GRAY,
    )
    ax.set_xticks(x, list(results))
    ax.set_ylim(1.8, 3.35)
    ax.set_ylabel("validation loss")
    ax.set_title(
        "Measured: a model trained at L = 64, run at 256 positions with no fine-tuning",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "rope_loss_result")


# ============================================================ 3. window and sinks
def window_sink_masks():
    """The (T, T) masks of a pure window and a window with one sink, T = 8, n_win = 3."""
    fig, ax = canvas(25, 11.5)
    text(
        ax,
        (12.5, 11.2),
        "mask[t, s] for T = 8, n_win = 3: rows are queries t, columns are keys s",
        size=11,
        weight="bold",
    )
    for k, (n_sink, name) in enumerate([(0, "pure window"), (1, "window + 1 sink")]):
        mask = av.window_sink_mask(8, 3, n_sink).int().tolist()
        x0 = 2.0 + k * 12.5
        colors = []
        for t in range(8):
            row = []
            for s in range(8):
                if mask[t][s] and s < n_sink and t - s >= 3:
                    row.append(HIGHLIGHT)
                elif mask[t][s]:
                    row.append(KEY)
                else:
                    row.append(MASKED)
            colors.append(row)
        matrix(
            ax,
            (x0, 1.2),
            8,
            8,
            values=mask,
            cell_colors=colors,
            label=name,
        )
        for t in range(8):
            text(
                ax,
                (x0 - 0.4, 1.2 + 7.5 - t),
                f"t={t}",
                size=7.5,
                ha="right",
                color=QUERY,
            )
        for s in range(8):
            text(ax, (x0 + s + 0.5, 0.85), f"{s}", size=7.5, color=KEY)
    text(
        ax,
        (12.5, 0.2),
        "keys s →      red: the sink, kept after it left the window. "
        "Each row reads at most n_win + n_sink keys.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "window_sink_masks")


def sink_measured():
    """SmolLM2-135M: perplexity per mask, and the weight on token 0 per layer."""
    # From solutions/08_long_context.ipynb, Section 3 🔬 cell.
    ppl = [
        ("full", 29.4),
        ("win 64\n0 sinks", 297.9),
        ("win 64\n1 sink", 42.2),
        ("win 64\n4 sinks", 38.8),
        ("win 128\n0 sinks", 169.2),
        ("win 128\n4 sinks", 33.9),
    ]
    weight0 = [
        0.0, 0.0, 0.0, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.04, 0.0, 0.0, 0.4, 0.41,
        0.49, 0.36, 0.3, 0.51, 0.6, 0.37, 0.54, 0.43, 0.45, 0.67, 0.62, 0.55, 0.57,
        0.35, 0.48, 0.39,
    ]  # fmt: skip
    uniform = 0.0054
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 3.6), dpi=150, gridspec_kw={"width_ratios": [1, 1.3]}
    )
    colors = [VALUE, HIGHLIGHT, KEY, KEY, HIGHLIGHT, KEY]
    bars = ax1.bar(range(len(ppl)), [p for _, p in ppl], color=colors, alpha=0.85)
    for bar, (_, p) in zip(bars, ppl):
        ax1.text(bar.get_x() + 0.4, p * 1.08, f"{p:.1f}", ha="center", fontsize=8.5)
    ax1.set_yscale("log")
    ax1.set_ylim(15, 600)
    ax1.set_xticks(range(len(ppl)), [n for n, _ in ppl], fontsize=8)
    ax1.set_ylabel("perplexity, positions 256-1023")
    ax1.set_title(
        "Only the mask changes. One sink recovers most of the loss", fontsize=9.5
    )
    ax1.spines[["top", "right"]].set_visible(False)
    ax2.bar(range(30), weight0, color=QUERY, alpha=0.85)
    ax2.axhline(uniform, color=HIGHLIGHT, ls="--", lw=1)
    ax2.text(
        0,
        0.6,
        f"red dashed line (near 0):\na uniform softmax, {uniform}",
        fontsize=8.5,
        color=HIGHLIGHT,
        va="bottom",
    )
    ax2.set_xlabel("layer")
    ax2.set_ylabel("mean weight on token 0")
    ax2.set_title(
        "From layer 12 on, 30-67% of each row goes to token 0 (queries 128-255)",
        fontsize=9.5,
    )
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "sink_measured")


# ============================================================ 4. GQA
def gqa_interleave():
    """n_h = 8, n_g = 2: repeat_interleave gives kv0 kv0 kv0 kv0 kv1 ...; repeat gives kv0 kv1 kv0 ..."""
    fig, ax = canvas(23, 7.2)
    text(
        ax,
        (11.5, 6.9),
        "GQA with n_h = 8 query heads and n_g = 2 KV heads: query head j reads KV head ⌊j / 4⌋",
        size=11,
        weight="bold",
    )
    matrix(
        ax,
        (0.5, 2.6),
        1,
        2,
        values=[["kv0", "kv1"]],
        cell_colors=[[HEAD_COLORS[0], HEAD_COLORS[1]]],
        label="cache",
        shape="(B, n_g, S, d_h)",
    )
    arrow(ax, (2.7, 3.3), (5.3, 4.6))
    arrow(ax, (2.7, 3.0), (5.3, 1.6), color=HIGHLIGHT)
    for _row, (y, fn, order, ok) in enumerate(
        [
            (4.2, "repeat_interleave(4, dim=1)", [j // 4 for j in range(8)], True),
            (1.2, "repeat(1, 4, 1, 1)", [j % 2 for j in range(8)], False),
        ]
    ):
        matrix(
            ax,
            (5.5, y),
            1,
            8,
            values=[[f"kv{o}" for o in order]],
            cell_colors=[[HEAD_COLORS[o] for o in order]],
        )
        for j in range(8):
            text(ax, (6.0 + j, y + 1.3), f"q{j}", size=8, color=QUERY)
        text(
            ax,
            (14.0, y + 0.5),
            ("✓ " if ok else "✗ ") + fn,
            size=9,
            ha="left",
            color=GOOD if ok else HIGHLIGHT,
        )
    text(
        ax,
        (17.5, 3.3),
        "(B, n_h, S, d_h): one copy per\nquery head, then plain attention",
        size=8.5,
        color=GRAY,
        ha="left",
    )
    save(fig, NB, "gqa_interleave")


# ============================================================ 5. MLA
# The sizes of the check of Exercise 4: d = 64, h = 4, d_h = 16, d_c = 32, d_r = 8.
def mla_training_flow():
    """MLA as in training (av.mla_naive): every cached latent is up-projected to all keys and values."""
    fig, ax = canvas(34, 15.5)
    text(
        ax,
        (17, 15.2),
        "MLA, training form: cache a small latent, then rebuild every key and value from it",
        size=12,
        weight="bold",
    )
    text(
        ax,
        (17, 14.4),
        "sizes of the check of Exercise 4: d = 64, h = 4 heads, d_h = 16, d_c = 32, d_h^R = 8",
        size=9,
        color=GRAY,
    )
    # token
    box(ax, (0.3, 6.3), 3.4, 1.4, "h_s  (d)", color="#F2F2F2", size=10)
    # down projections
    box(ax, (5.0, 9.0), 4.2, 1.4, "W^DKV  (d, d_c)", color="#EAD9C6", size=9)
    box(ax, (5.0, 3.4), 4.2, 1.4, "W^KR  (d, d_h^R)", color="#EAD9C6", size=9)
    arrow(ax, (3.7, 7.3), (5.0, 9.6))
    arrow(ax, (3.7, 6.7), (5.0, 4.1))
    # cached
    cell(ax, 10.3, 9.2, LATENT, "c^KV_s  (d_c = 32)", w=5.0, h=1.0, size=8.5)
    cell(ax, 10.3, 3.6, ROPE, "RoPE → k^R_s (8)", w=5.0, h=1.0, size=8.5, tc=TEXT)
    ax.add_patch(
        Rectangle((9.9, 2.9), 5.8, 8.2, fill=False, ls="--", ec=HIGHLIGHT, lw=1.5)
    )
    text(
        ax,
        (12.8, 11.5),
        "the KV cache: 40 numbers",
        size=9,
        color=HIGHLIGHT,
        weight="bold",
    )
    # up projections per head
    for hd in range(4):
        y = 12.0 - hd * 1.35
        arrow(ax, (15.3, 9.7), (18.0, y + 0.45), width=0.9)
        cell(ax, 18.0, y, KEY, f"c · W^UK_{hd} → k^C_{hd} (16)", w=5.6, h=0.9, size=7.5)
    for hd in range(4):
        y = 6.2 - hd * 1.35
        arrow(ax, (15.3, 9.5), (18.0, y + 0.45), width=0.9)
        cell(ax, 18.0, y, VALUE, f"c · W^UV_{hd} → v_{hd} (16)", w=5.6, h=0.9, size=7.5)
    text(
        ax,
        (26.0, 10.6),
        "4 content keys + 4 values\n= 128 numbers per token,\nrebuilt for EVERY cached\n"
        "token at EVERY step",
        size=9,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (26.0, 4.0),
        "head i uses the key\n[k^C_{s,i} ; k^R_s]  (16 + 8)\nand the value v_{s,i}\n(the values get no RoPE)",
        size=9,
        ha="left",
    )
    ax.plot([15.3, 16.6, 16.6, 25.6], [4.1, 4.1, 0.9, 0.9], color=WEIGHT, lw=0.9)
    arrow(ax, (25.6, 0.9), (26.6, 2.9), width=0.9, color=WEIGHT)
    text(
        ax,
        (20.6, 0.45),
        "k^R_s: ONE RoPE key, shared by all heads",
        size=8.5,
        color=WEIGHT,
    )
    save(fig, NB, "mla_training_flow")


def mla_regroup():
    """The worked example: (q W) C^T = q (W C^T), with small integer matrices."""
    q = np.array([[1, 2]])  # (1, d_h = 2)
    W = np.array([[1, 0, 2], [0, 1, -1]])  # W_uk[i]: (d_h = 2, d_c = 3), k = c @ W.T
    C = np.array([[1, 0, 1], [0, 2, 0], [1, 1, 0], [2, 0, -1]])  # (S = 4, d_c = 3)
    K = C @ W.T  # (S, d_h): the keys of the training form
    q_tilde = q @ W  # (1, d_c): the absorbed query
    scores_a = q @ K.T
    scores_b = q_tilde @ C.T
    assert np.array_equal(scores_a, scores_b)
    fig, ax = canvas(38, 18)
    text(
        ax,
        (19, 17.7),
        "Same product, different brackets: q (C Wᵀ)ᵀ = (q W) Cᵀ, with W = W_uk[i] of one head",
        size=12.5,
        weight="bold",
    )
    # --- row A: training form
    yA = 10.2
    text(
        ax,
        (0.3, 15.6),
        "training form: first build the S keys (S·d_c·d_h multiply-adds), then score them (S·d_h)",
        size=10,
        ha="left",
        color=HIGHLIGHT,
    )
    matrix(
        ax,
        (0.5, yA + 1.5),
        1,
        2,
        color=QUERY,
        values=q.tolist(),
        label="q^C",
        shape="(1, d_h)",
    )
    symbol(ax, (3.3, yA + 2.0), "·", 20)
    text(ax, (4.2, yA + 2.0), "(", size=34)
    matrix(
        ax,
        (4.8, yA),
        4,
        3,
        color=LATENT,
        values=C.tolist(),
        label="C",
        shape="(S, d_c)",
    )
    symbol(ax, (8.5, yA + 2.0), "@", 14)
    matrix(
        ax,
        (9.2, yA + 0.5),
        3,
        2,
        color=WEIGHT,
        values=W.T.tolist(),
        label="W_uk[i]ᵀ",
        shape="(d_c, d_h)",
    )
    text(ax, (11.8, yA + 2.0), ")ᵀ", size=34)
    symbol(ax, (13.4, yA + 2.0), "=", 16)
    text(ax, (14.3, yA + 2.0), "q^C ·", size=11)
    matrix(
        ax,
        (15.8, yA),
        4,
        2,
        color=KEY,
        values=K.tolist(),
        label="keys K",
        shape="(S, d_h)",
    )
    text(ax, (18.2, yA + 2.0), "ᵀ", size=16)
    symbol(ax, (19.4, yA + 2.0), "=", 16)
    matrix(
        ax,
        (20.3, yA + 1.5),
        1,
        4,
        color=OUTPUT,
        values=scores_a.tolist(),
        label="scores",
        shape="(1, S)",
    )
    # --- row B: absorbed form
    yB = 2.0
    text(
        ax,
        (0.3, 7.6),
        "absorbed form: move q into the latent space once (d_h·d_c), then score the cached latents (S·d_c)",
        size=10,
        ha="left",
        color=GOOD,
    )
    text(ax, (0.5, yB + 2.0), "(", size=34)
    matrix(
        ax,
        (1.1, yB + 1.5),
        1,
        2,
        color=QUERY,
        values=q.tolist(),
        label="q^C",
        shape="(1, d_h)",
    )
    symbol(ax, (3.7, yB + 2.0), "@", 14)
    matrix(
        ax,
        (4.4, yB + 1.0),
        2,
        3,
        color=WEIGHT,
        values=W.tolist(),
        label="W_uk[i]",
        shape="(d_h, d_c)",
    )
    text(ax, (7.8, yB + 2.0), ")", size=34)
    symbol(ax, (8.9, yB + 2.0), "=", 16)
    matrix(
        ax,
        (9.8, yB + 1.5),
        1,
        3,
        color=QUERY,
        values=q_tilde.tolist(),
        label="q̃",
        shape="(1, d_c)",
    )
    symbol(ax, (13.4, yB + 2.0), "·", 20)
    matrix(
        ax,
        (14.3, yB),
        4,
        3,
        color=LATENT,
        values=C.tolist(),
        label="C (the cache)",
        shape="(S, d_c)",
    )
    text(ax, (17.6, yB + 2.0), "ᵀ", size=16)
    symbol(ax, (19.4, yB + 2.0), "=", 16)
    matrix(
        ax,
        (20.3, yB + 1.5),
        1,
        4,
        color=OUTPUT,
        values=scores_b.tolist(),
        label="scores",
        shape="(1, S)",
    )
    # notes
    text(
        ax,
        (25.6, 12.6),
        "the same 4 scores, because\nmatrix products are associative:\n"
        "q (C Wᵀ)ᵀ = q W Cᵀ = (q W) Cᵀ\n\n"
        "the paper writes W^UK_i = W_uk[i]ᵀ,\nso q̃ = q^C W^UK_iᵀ",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (25.6, 4.3),
        "the value side works the same way:\n"
        "Σ_s a_s (c_s W^UV_i) = (Σ_s a_s c_s) W^UV_i\n"
        "attend over the latents, then\n"
        "up-project ONE vector per head",
        size=9.5,
        ha="left",
    )
    save(fig, NB, "mla_regroup")
    return scores_a


def mla_absorbed_flow():
    """MLA as in inference (Exercise 4): what each tensor is, with its shape."""
    fig, ax = canvas(40, 17)
    text(
        ax,
        (20, 16.7),
        "MLA, absorbed form (Exercise 4): the attention reads only the cache (c_kv, k_rope)",
        size=12,
        weight="bold",
    )
    # inputs
    box(ax, (0.3, 12.2), 6.2, 1.5, "q_c  (B, h, T, d_h)", color="#DCE6F2", size=9)
    box(ax, (0.3, 9.4), 6.2, 1.5, "W_uk  (h, d_h, d_c)", color="#EAD9C6", size=9)
    box(ax, (0.3, 6.4), 6.2, 1.5, "q_r  (B, h, T, d_r)", color="#DCE6F2", size=9)
    # step 1
    box(
        ax,
        (8.0, 10.8),
        7.4,
        1.6,
        "einsum over d_h:\nq_latent (B, h, T, d_c)",
        color="#DCE6F2",
        size=8.5,
    )
    arrow(ax, (6.5, 12.9), (8.0, 11.9))
    arrow(ax, (6.5, 10.1), (8.0, 11.3))
    # cache
    box(
        ax,
        (8.0, 2.4),
        7.4,
        1.6,
        "c_kv[:, None]  (B, 1, S, d_c)",
        color="#CFEAE6",
        size=8.5,
    )
    box(
        ax,
        (8.0, 0.3),
        7.4,
        1.6,
        "k_rope[:, None]  (B, 1, S, d_r)",
        color="#F7EBC6",
        size=8.5,
    )
    text(ax, (11.7, 4.5), "the cache: one entry for ALL heads", size=8.5, color=LATENT)
    # scores
    box(
        ax,
        (17.0, 10.8),
        7.0,
        1.6,
        "content: q_latent @ c_kvᵀ\n(B, h, T, S)",
        color="#E8E0F0",
        size=8.5,
    )
    box(
        ax,
        (17.0, 6.3),
        7.0,
        1.6,
        "RoPE: q_r @ k_ropeᵀ\n(B, h, T, S)",
        color="#E8E0F0",
        size=8.5,
    )
    arrow(ax, (15.4, 11.6), (17.0, 11.6))
    arrow(ax, (15.4, 3.4), (17.0, 11.0), curve=-0.15)
    arrow(ax, (6.5, 7.1), (17.0, 7.1))
    arrow(ax, (15.4, 1.1), (17.0, 6.6), curve=-0.15)
    box(
        ax,
        (25.6, 8.6),
        6.2,
        1.6,
        "(sum) · scale, mask,\nsoftmax over s",
        color="#FBE5D6",
        size=8.5,
    )
    arrow(ax, (24.0, 11.6), (25.6, 9.8))
    arrow(ax, (24.0, 7.1), (25.6, 9.0))
    # weighted sum of latents
    box(
        ax,
        (25.6, 4.2),
        6.2,
        1.6,
        "weights @ c_kv\nout_latent (B, h, T, d_c)",
        color="#CFEAE6",
        size=8.5,
    )
    arrow(ax, (28.7, 8.6), (28.7, 5.8))
    arrow(ax, (15.4, 2.9), (25.6, 4.6), curve=0.1, color=LATENT)
    box(
        ax,
        (33.2, 4.2),
        6.5,
        1.6,
        "einsum with W_uv\n(B, h, T, d_h)",
        color="#DFF0D8",
        size=8.5,
    )
    arrow(ax, (31.8, 5.0), (33.2, 5.0))
    box(
        ax,
        (33.2, 0.8),
        6.5,
        1.6,
        "merge heads, w_o\n(B, T, d)",
        color="#F2F2F2",
        size=8.5,
    )
    arrow(ax, (36.4, 4.2), (36.4, 2.4))
    text(
        ax,
        (33.0, 12.6),
        "no tensor of shape\n(B, h, S, d_h) is ever made:\nevery S-sized tensor has\n"
        "width d_c, d_r, or 1",
        size=9,
        ha="left",
        color=GOOD,
    )
    save(fig, NB, "mla_absorbed_flow")


def mla_rope_problem():
    """Why RoPE on the content key breaks absorption, and the decoupled fix."""
    fig, ax = canvas(36, 13.5)
    text(
        ax,
        (18, 13.2),
        "RoPE puts a matrix that depends on s between q and W^UK, so q̃ can't be made once",
        size=12,
        weight="bold",
    )
    y = 8.5
    text(
        ax,
        (0.3, 11.4),
        "plain RoPE on the content key:",
        size=10,
        ha="left",
        color=HIGHLIGHT,
    )
    items = [
        ("q^C_t", QUERY, 2.2),
        ("R_{t−s}", HIGHLIGHT, 2.6),
        ("W^UKᵀ", WEIGHT, 2.4),
        ("c_sᵀ", LATENT, 2.0),
    ]
    x = 0.5
    for k, (lab, color, w) in enumerate(items):
        cell(ax, x, y, color, lab, w=w, h=1.4, size=10)
        x += w
        if k < len(items) - 1:
            symbol(ax, (x + 0.45, y + 0.7), "·", 18)
            x += 0.9
    brace(
        ax,
        0.5,
        6.2,
        y - 0.2,
        "would be q̃, but it changes with every key s",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (17.0, y + 0.7),
        "R_{t−s} = R_t R_sᵀ turns by the distance t − s.\n"
        "For S cached keys you would need S different q̃,\n"
        "which costs as much as building the S keys.",
        size=9,
        ha="left",
    )
    y2 = 2.6
    text(
        ax,
        (0.3, 5.6),
        "decoupled RoPE (DeepSeek-V2): give the position to a small separate part",
        size=10,
        ha="left",
        color=GOOD,
    )
    cell(ax, 0.5, y2, QUERY, "q^C_t", w=2.2, h=1.4, size=10)
    cell(ax, 2.7, y2, ROPE, "q^R_t", w=1.6, h=1.4, size=10, tc=TEXT)
    symbol(ax, (5.0, y2 + 0.7), "·", 18)
    cell(ax, 5.7, y2, KEY, "c_s W^UK", w=3.2, h=1.4, size=10)
    cell(ax, 8.9, y2, ROPE, "k^R_s", w=1.6, h=1.4, size=10, tc=TEXT)
    symbol(ax, (11.2, y2 + 0.7), "=", 16)
    text(
        ax,
        (12.0, y2 + 0.7),
        "q^C · k^C   +   q^R · k^R",
        size=11,
        ha="left",
    )
    text(
        ax,
        (12.0, y2 - 0.6),
        "no RoPE here: absorb     only d_h^R = 8 numbers,\n"
        "W^UK as before               one key for all heads",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    text(
        ax,
        (27.5, y2 + 0.4),
        "measured in Section 5:\nwithout RoPE |error| = 1.1e-06\n"
        "with RoPE    |error| = 7.5\n(a typical score: 0.86)",
        size=9,
        ha="left",
    )
    save(fig, NB, "mla_rope_problem")


def mla_measured():
    """Cache size and decode time of the naive and absorbed forms (outputs of Section 5)."""
    # From solutions/08_long_context.ipynb: check of Exercise 4 and the 🔬 cell of Section 5.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.0), dpi=150)
    ax1.barh(["MHA, same heads", "MLA"], [128, 40], color=[KEY, LATENT], alpha=0.85)
    ax1.barh(["MLA"], [8], left=[32], color=ROPE)
    for yv, v, lab in [
        (0, 128, "2 × 4 heads × 16 = 128"),
        (1, 40, "32 latent + 8 RoPE"),
    ]:
        ax1.text(v + 2, yv, lab, va="center", fontsize=8.5)
    ax1.set_xlim(0, 175)
    ax1.set_xlabel("cached numbers per token and layer")
    ax1.set_title("The cache of the Exercise 4 check", fontsize=9.5)
    ax1.spines[["top", "right"]].set_visible(False)
    ax2.barh(["naive", "absorbed"], [3.44, 0.52], color=[HIGHLIGHT, GOOD], alpha=0.85)
    for yv, v in [(0, 3.44), (1, 0.52)]:
        ax2.text(v + 0.05, yv, f"{v:.2f} ms", va="center", fontsize=8.5)
    ax2.set_xlim(0, 4.2)
    ax2.set_xlabel("ms per decoding step (S = 4096, CPU)")
    ax2.set_title("One decode step (the ratio depends on the machine)", fontsize=9.5)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "mla_measured")


# ============================================================ 6. DSA
def dsa_indexer_flow():
    """The shapes of the lightning indexer and the top-k selection (Exercise 5)."""
    fig, ax = canvas(40, 10)
    text(
        ax,
        (20, 9.7),
        "The lightning indexer (Exercise 5): many cheap ReLU heads score every earlier token",
        size=12,
        weight="bold",
    )
    box(ax, (0.3, 6.0), 6.0, 1.5, "q_idx  (B, T, H_I, d_I)", color="#DCE6F2", size=8.5)
    box(ax, (0.3, 2.2), 6.0, 1.5, "k_idx  (B, S, d_I)", color="#F4DCC9", size=8.5)
    text(
        ax,
        (3.3, 1.5),
        "ONE indexer key per token,\nshared by all H_I heads",
        size=8,
        color=GRAY,
    )
    box(
        ax,
        (8.0, 4.0),
        6.6,
        1.7,
        "einsum over d_I:\ndots (B, T, H_I, S)",
        color="#E8E0F0",
        size=8.5,
    )
    arrow(ax, (6.3, 6.7), (8.0, 5.2))
    arrow(ax, (6.3, 3.0), (8.0, 4.5))
    box(ax, (16.2, 4.0), 4.4, 1.7, "ReLU", color="#E8E0F0", size=9)
    arrow(ax, (14.6, 4.85), (16.2, 4.85))
    box(
        ax,
        (16.2, 7.0),
        4.4,
        1.5,
        "w_idx[..., None]\n(B, T, H_I, 1)",
        color="#EAD9C6",
        size=8,
    )
    box(
        ax,
        (22.2, 4.0),
        6.4,
        1.7,
        "× w, sum over j\nI (B, T, S)",
        color="#E8E0F0",
        size=8.5,
    )
    arrow(ax, (20.6, 4.85), (22.2, 4.85))
    arrow(ax, (20.6, 7.6), (22.6, 5.7))
    box(
        ax,
        (30.2, 4.0),
        6.4,
        1.7,
        "top-k of the allowed\n→ bool mask (B, T, S)",
        color="#FBE5D6",
        size=8.5,
    )
    arrow(ax, (28.6, 4.85), (30.2, 4.85))
    text(
        ax,
        (33.4, 2.6),
        "the main attention reads only\nthe k selected latents",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (17.4, 0.6),
        "why ReLU, not softmax: no exp and no sum over s, so it runs in FP8. "
        "w lets each token weight the heads.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "dsa_indexer_flow")


def dsa_topk_example():
    """The index scores of the Exercise 5 check (batch 0) and the top-3 selection."""
    torch.manual_seed(0)  # the same draws as the check cell of Exercise 5
    B, T, H_I, d_I = 2, 9, 3, 5
    q_idx = torch.randn(B, T, H_I, d_I)
    w_idx = torch.randn(B, T, H_I)
    k_idx = torch.randn(B, T, d_I)
    scores = av.lightning_index_scores(q_idx, w_idx, k_idx)[0]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    selected = av.topk_select(scores[None], 3, causal[None])[0]
    values = [
        [f"{scores[t, s]:.1f}" if causal[t, s] else "" for s in range(T)]
        for t in range(T)
    ]
    colors = [
        [
            HIGHLIGHT if selected[t, s] else (KEY if causal[t, s] else MASKED)
            for s in range(T)
        ]
        for t in range(T)
    ]
    fig, ax = canvas(22, 12.5)
    text(
        ax,
        (11, 12.2),
        "Index scores I[t, s] of the Exercise 5 check (batch 0), top-k with k = 3",
        size=11,
        weight="bold",
    )
    matrix(ax, (2.0, 1.4), 9, 9, values=values, cell_colors=colors, fontsize=7.5)
    for t in range(T):
        n = int(selected[t].sum())
        text(ax, (1.6, 1.4 + 8.5 - t), f"t={t}", size=7.5, ha="right", color=QUERY)
        text(ax, (11.4, 1.4 + 8.5 - t), f"{n} selected", size=7.5, ha="left")
    for s in range(T):
        text(ax, (2.5 + s, 1.0), f"{s}", size=7.5, color=KEY)
    text(ax, (6.5, 0.4), "key s", size=8.5, color=KEY)
    text(
        ax,
        (14.2, 7.0),
        "red: the 3 highest allowed\nscores of each row\n\n"
        "gray: the future (not allowed).\nIt gets −∞ before topk, so\nit never wins\n\n"
        "rows 0 and 1 have fewer than\n3 allowed keys: they select\nall of them, and no more",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "dsa_topk_example")
    return selected.sum(-1).tolist()


# ============================================================ 7. CSA and HCA
def compression_who_reads():
    """Which tokens feed which compressed entry: CSA (overlapped, m = 4) and HCA (m' = 8)."""
    n = 16
    fig, ax = canvas(40, 15.5)
    text(
        ax,
        (20, 15.2),
        "Which tokens feed each compressed entry (n = 16 tokens). Row = entry, column = token",
        size=12,
        weight="bold",
    )
    x0 = 7.5
    for _panel, (name, m, overlap, y0) in enumerate(
        [
            ("CSA, m = 4, overlapped", 4, True, 7.6),
            ("HCA, m' = 8, no overlap", 8, False, 1.6),
        ]
    ):
        n_entries = n // m
        values, colors = [], []
        for i in range(n_entries):
            vrow, crow = [], []
            for s in range(n):
                if s // m == i:
                    vrow.append("a")
                    crow.append(HEAD_COLORS[i])
                elif overlap and s // m == i - 1:
                    vrow.append("b")
                    crow.append(HEAD_COLORS[i - 1])
                else:
                    vrow.append("")
                    crow.append("#F4F4F4")
            values.append(vrow)
            colors.append(crow)
        matrix(ax, (x0, y0), n_entries, n, values=values, cell_colors=colors)
        text(ax, (0.3, y0 + n_entries + 0.9), name, size=10.5, ha="left", weight="bold")
        for i in range(n_entries):
            text(
                ax,
                (x0 - 0.3, y0 + n_entries - 0.5 - i),
                f"entry {i}",
                size=8.5,
                ha="right",
            )
        for s in range(n):
            text(ax, (x0 + s + 0.5, y0 - 0.35), f"{s}", size=7.5, color=GRAY)
    text(
        ax,
        (x0 + n + 0.8, 11.6),
        "a: series a of block i (tokens 4i … 4i+3)\n"
        "b: series b of block i − 1 (tokens 4i−4 … 4i−1)\n\n"
        "each entry mixes 2m = 8 tokens, and each\n"
        "token feeds 2 entries (once as a, once as b),\n"
        "but there are still only n/m = 4 entries\n\n"
        "entry 0 has no block −1: its b part is\n"
        "padding with Z = −∞ (weight 0)",
        size=8.5,
        ha="left",
        va="center",
    )
    text(
        ax,
        (x0 + n + 0.8, 2.6),
        "one series, no overlap: entry i is\n"
        "block i only. V4 uses m' = 128, so\n"
        "1M tokens become 8192 entries",
        size=8.5,
        ha="left",
        va="center",
    )
    text(ax, (x0 + n / 2, 0.6), "token", size=8.5, color=GRAY)
    save(fig, NB, "compression_who_reads")


def per_channel_softmax():
    """A worked HCA block: m = 4 tokens, c = 3 channels. Each channel picks its own token."""
    C = np.array(
        [[0.5, 2.0, -1.0], [3.0, 0.0, 0.0], [-1.0, 1.0, 4.0], [1.0, -2.0, 1.0]]
    )
    Z = np.array([[0.0, 3.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    S = np.exp(Z - Z.max(0, keepdims=True))
    S /= S.sum(0, keepdims=True)
    entry = (S * C).sum(0)
    mean = C.mean(0)
    fig, ax = canvas(34, 9.5)
    text(
        ax,
        (17, 9.2),
        "One block of m = 4 tokens, c = 3 channels: a softmax per COLUMN, then a weighted sum",
        size=11.5,
        weight="bold",
    )
    matrix(
        ax,
        (1.0, 2.5),
        4,
        3,
        color=WEIGHT,
        values=Z.tolist(),
        label="Z + B",
        shape="(m, c)",
    )
    arrow(ax, (4.3, 4.5), (6.2, 4.5), label="softmax\nover rows", label_offset=(0, 0.2))
    colors = [
        [HIGHLIGHT if S[r, c] > 0.5 else WEIGHT for c in range(3)] for r in range(4)
    ]
    matrix(
        ax,
        (6.5, 2.5),
        4,
        3,
        values=[[f"{v:.2f}" for v in row] for row in S],
        cell_colors=colors,
        label="S  (columns sum to 1)",
        shape="(m, c)",
        fontsize=8,
    )
    symbol(ax, (10.6, 4.5), "⊙", 16)
    matrix(
        ax,
        (11.4, 2.5),
        4,
        3,
        color=LATENT,
        values=C.tolist(),
        label="C",
        shape="(m, c)",
    )
    for r in range(4):
        text(ax, (15.0, 2.5 + 3.5 - r), f"token {r}", size=8, ha="left", color=GRAY)
    arrow(ax, (17.3, 4.5), (19.3, 4.5), label="sum over\nrows", label_offset=(0, 0.2))
    matrix(
        ax,
        (19.6, 4.0),
        1,
        3,
        color=OUTPUT,
        values=[[f"{v:.2f}" for v in entry]],
        label="entry",
        shape="(c,)",
        fontsize=8,
    )
    text(
        ax,
        (23.6, 6.4),
        "channel 0 takes token 1,\nchannel 1 takes token 0,\nchannel 2 takes token 2:\n"
        "each channel keeps the token\nthat matters for it",
        size=9,
        ha="left",
    )
    text(
        ax,
        (23.6, 2.4),
        "a plain mean would give\n" + "(" + ", ".join(f"{v:.2f}" for v in mean) + ")\n"
        "and blur all four tokens",
        size=9,
        ha="left",
        color=HIGHLIGHT,
    )
    save(fig, NB, "per_channel_softmax")
    return S, entry


def csa_tensor_layout():
    """Exercise 6: the (n_blocks, m) layout, the shift by one block, and the cat along dim 2."""
    m, n_blocks = 4, 4
    fig, ax = canvas(40, 15)
    text(
        ax,
        (20, 14.7),
        "Exercise 6, CSA: shift series b by one block, then stack it under series a (one batch row, one channel)",
        size=11.5,
        weight="bold",
    )

    # series a blocks: columns = blocks, rows = rows inside block
    def blocks(x0, y0, label, fill, series, shift=False):
        vals, colors = [], []
        for r in range(m):
            vrow, crow = [], []
            for i in range(n_blocks):
                src = i - 1 if shift else i
                if src < 0:
                    vrow.append(fill)
                    crow.append(MASKED)
                else:
                    vrow.append(f"{series}{src * m + r}")
                    crow.append(HEAD_COLORS[src])
            vals.append(vrow)
            colors.append(crow)
        matrix(
            ax,
            (x0, y0),
            m,
            n_blocks,
            values=vals,
            cell_colors=colors,
            label=label,
            fontsize=8,
        )
        for i in range(n_blocks):
            text(ax, (x0 + i + 0.5, y0 - 0.35), f"{i}", size=7.5, color=GRAY)

    blocks(1.0, 8.0, "Ca: block i in column i", "", "a")
    text(ax, (3.0, 7.2), "dim 1: block i →", size=8, color=GRAY)
    text(ax, (0.6, 10.0), "dim 2:\nrow in\nblock", size=7.5, ha="right", color=GRAY)
    blocks(1.0, 1.5, "Cb blocks", "", "b")
    arrow(
        ax,
        (5.6, 3.5),
        (9.0, 3.5),
        label="pad in front,\ndrop the last",
        label_offset=(0, 0.25),
    )
    blocks(9.5, 1.5, "Cb_prev", "0", "b", shift=True)
    text(ax, (11.5, 6.75), "block i holds b of block i − 1", size=8, color=GRAY)
    text(ax, (11.5, 0.6), "padding: C = 0, Z = −∞", size=8, color=GRAY)
    # cat
    arrow(ax, (5.6, 10.0), (20.5, 9.6))
    arrow(ax, (14.0, 4.0), (20.5, 6.5))
    text(ax, (17.0, 10.5), "torch.cat(dim=2)", size=9)
    vals, colors = [], []
    for r in range(2 * m):
        vrow, crow = [], []
        for i in range(n_blocks):
            if r < m:
                vrow.append(f"a{i * m + r}")
                crow.append(HEAD_COLORS[i])
            elif i == 0:
                vrow.append("0")
                crow.append(MASKED)
            else:
                vrow.append(f"b{(i - 1) * m + r - m}")
                crow.append(HEAD_COLORS[i - 1])
        vals.append(vrow)
        colors.append(crow)
    matrix(
        ax,
        (21.0, 4.5),
        2 * m,
        n_blocks,
        values=vals,
        cell_colors=colors,
        label="C_both",
        shape="(batch, n_blocks, 2m, c)",
        fontsize=8,
    )
    arrow(ax, (25.4, 8.5), (28.8, 8.5))
    text(ax, (27.1, 7.4), "softmax(Z_both, dim=2)\n⊙ C_both, sum dim 2", size=8)
    matrix(
        ax,
        (29.2, 8.0),
        1,
        n_blocks,
        color=OUTPUT,
        values=[[f"e{i}" for i in range(n_blocks)]],
        label="entries",
        shape="(batch, n_blocks, c)",
    )
    text(
        ax,
        (29.0, 4.2),
        "column i of C_both holds the 2m = 8\ntokens of entry i: tokens 4i … 4i+3\n"
        "of series a, and 4i−4 … 4i−1 of\nseries b. HCA is the same without\nthe lower half.",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "csa_tensor_layout")


def csa_hca_reads():
    """What one query reads in CSA and HCA: the window, plus the finished compressed blocks."""
    T, t = 32, 29
    n_win = 8
    fig, ax = canvas(42, 13)
    text(
        ax,
        (21, 12.7),
        f"What query t = {t} reads (T = 32, n_win = {n_win}): its own block is only reachable through the window",
        size=11.5,
        weight="bold",
    )
    for row, (name, m, pick) in enumerate(
        [("CSA, m = 4, top-k = 2", 4, {1, 5}), ("HCA, m' = 8", 8, None)]
    ):
        y = 7.5 - row * 5.6
        text(ax, (0.3, y + 3.2), name, size=10, ha="left", weight="bold")
        x0 = 1.5
        mask = av.compressed_causal_mask(T, m)[t]
        for i in range(T // m):
            visible = bool(mask[i])
            chosen = visible and (pick is None or i in pick)
            color = OUTPUT if visible else MASKED
            label = "read" if chosen else ("hidden" if not visible else "not picked")
            cell(
                ax,
                x0 + i * m + 0.08,
                y + 1.4,
                color,
                label,
                w=m - 0.16,
                h=0.9,
                alpha=0.95 if chosen else 0.35,
                size=7,
                tc="white" if chosen else TEXT,
            )
        for s in range(T):
            win = t - n_win < s <= t
            future = s > t
            color = LATENT if win else (MASKED if not future else "#F4F4F4")
            cell(ax, x0 + s, y, color, "", h=0.9, alpha=0.95 if win else 0.5)
        ax.add_patch(Rectangle((x0 + t, y - 0.05), 1, 1.0, fill=False, ec=QUERY, lw=2))
        text(ax, (x0 + t + 0.5, y - 0.45), "t", size=8, color=QUERY)
        n_read = n_win + (len(pick) if pick else int(mask.sum()))
        text(
            ax,
            (x0 + T + 0.6, y + 1.2),
            f"reads {n_win} + {n_read - n_win}",
            size=9,
            ha="left",
        )
        own = t // m
        brace(
            ax,
            x0 + own * m,
            x0 + own * m + m,
            y + 2.45,
            "block of t: not finished",
            below=False,
            color=HIGHLIGHT,
            size=8,
        )
    text(
        ax,
        (21, 0.3),
        "teal: the window of the last n_win tokens (uncompressed).   purple: compressed entries. "
        "A block is visible once it ends at or before t.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "csa_hca_reads")


# ============================================================ 8. cost model
def kv_bytes_breakdown():
    """Bytes per token of ONE layer at T = 1M, split into parts (computed with av)."""
    from dataclasses import replace

    T = 2**20
    gqa = av.kv_bytes_per_token("gqa", replace(av.GQA8_BASELINE, n_layers=1), T)
    v32 = av.DEEPSEEK_V32
    v32_entry = (v32.kv_rank) * v32.bytes_kv + v32.rope_dim * v32.bytes_rope
    v32_index = v32.index_dim * v32.bytes_index
    p = av.DEEPSEEK_V4_PRO
    e = (p.head_dim - p.rope_dim) * p.bytes_kv + p.rope_dim * p.bytes_rope  # 576
    window = p.window * e / T
    csa_entry = e / p.csa_ratio
    csa_index = p.index_dim * p.bytes_index / p.csa_ratio
    hca_entry = e / p.hca_ratio
    rows = [
        ("BF16 GQA8", [("8 keys + 8 values × 128 × 2 B", gqa, KEY)]),
        (
            "V3.2 (MLA + DSA)",
            [
                ("latent 512 FP8 + RoPE 64 BF16", v32_entry, LATENT),
                ("indexer key 128 FP8", v32_index, WEIGHT),
            ],
        ),
        (
            "V4-Pro CSA layer",
            [
                ("entry 576 B / 4", csa_entry, OUTPUT),
                ("FP4 index key 64 B / 4", csa_index, WEIGHT),
                ("window", window, LATENT),
            ],
        ),
        (
            "V4-Pro HCA layer",
            [("entry 576 B / 128", hca_entry, OUTPUT), ("window", window, LATENT)],
        ),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    for i, (_name, parts) in enumerate(rows):
        left = 0.0
        for _label, value, color in parts:
            ax.barh(i, value, left=left, color=color, alpha=0.85)
            left += value
        total = sum(v for _, v, _ in parts)
        detail = " + ".join(f"{lab}" for lab, _, _ in parts if lab != "window")
        ax.text(total * 1.15, i, f"{total:.2f} B   ({detail})", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1, 2e5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("KV bytes per token of context, ONE layer, T = 2²⁰ (log scale)")
    ax.set_title(
        "Where the bytes go. The window adds only 128 × 576 / 2²⁰ = 0.07 B per token at 1M",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "kv_bytes_breakdown")
    return (
        gqa,
        v32_entry + v32_index,
        csa_entry + csa_index + window,
        hca_entry + window,
    )


def model_cache_measured():
    """The table of the 🔬 cell of Section 8: GB per sequence at 1M tokens."""
    # From solutions/08_long_context.ipynb, Section 8, first 🔬 cell.
    rows = [
        ("GQA8 baseline (BF16)", 261.99, "100%"),
        ("SmolLM2-135M (BF16)", 24.16, "9.2%"),
        ("DeepSeek-V3.2", 49.12, "18.8%"),
        ("DeepSeek-V4-Pro", 5.18, "2.0%"),
        ("DeepSeek-V4-Flash", 3.62, "1.4%"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.0), dpi=150)
    colors = [KEY, KEY, LATENT, OUTPUT, OUTPUT]
    ax.barh(range(5), [r[1] for r in rows], color=colors, alpha=0.85)
    for i, (_, gb, share) in enumerate(rows):
        ax.text(gb + 3, i, f"{gb:.2f} GB  ({share} of GQA8)", va="center", fontsize=8.5)
    ax.set_yticks(range(5), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 330)
    ax.set_xlabel("KV cache of ONE sequence of 2²⁰ tokens, all layers (GB)")
    ax.set_title(
        "Measured with the cost model: V4-Pro needs about 2% of BF16 GQA8", fontsize=10
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "model_cache_measured")


def csa_hca_tradeoff():
    """The second 🔬 cell of Section 8: bytes and FLOPs of all-CSA, all-HCA and the mix."""
    # From solutions/08_long_context.ipynb, Section 8, second 🔬 cell.
    variants = [
        ("all CSA", 9764, 280.4),
        ("all HCA", 279, 133.0),
        ("V4-Pro mix", 4944, 205.5),
    ]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 3.5), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]}
    )
    for (name, b, f), color in zip(variants, [KEY, LATENT, OUTPUT]):
        ax1.scatter(b, f, s=80, color=color, zorder=3)
        ax1.text(b * 1.12, f, name, va="center", fontsize=9)
    ax1.set_xscale("log")
    ax1.set_xlim(150, 40000)
    ax1.set_ylim(100, 310)
    ax1.set_xlabel("KV bytes per token, 61 layers, T = 1M")
    ax1.set_ylabel("attention GFLOP per token")
    ax1.set_title("All-HCA is cheaper in BOTH costs", fontsize=9.5)
    ax1.spines[["top", "right"]].set_visible(False)
    parts = [("CSA layer", 0.30, 4.29), ("HCA layer", 2.18, 0.0)]
    for i, (_name, core, idx) in enumerate(parts):
        ax2.barh(
            i, core, color=QUERY, alpha=0.85, label="core attention" if i == 0 else None
        )
        ax2.barh(
            i,
            idx,
            left=core,
            color=WEIGHT,
            alpha=0.85,
            label="indexer" if i == 0 else None,
        )
    ax2.text(
        4.65,
        0,
        "0.30 + 4.29 GFLOP\nreads 128 + 1024 entries",
        va="center",
        fontsize=8.5,
    )
    ax2.text(2.3, 1, "2.18 GFLOP\nreads 128 + 8192 entries", va="center", fontsize=8.5)
    ax2.set_yticks([0, 1], [p[0] for p in parts])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 7.5)
    ax2.set_xlabel("GFLOP per token, one layer, T = 1M")
    ax2.set_title("In CSA, the indexer over 262144 keys dominates", fontsize=9.5)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "csa_hca_tradeoff")


# ============================================================ 9. needle
def needle_task():
    """One needle sequence: pairs at random positions, a query at the end."""
    fig, ax = canvas(40, 8.0)
    text(
        ax,
        (20, 7.7),
        "The needle task (T = 64 positions, here 32 shown): find the value of the asked key",
        size=11.5,
        weight="bold",
    )
    T = 32
    pairs = {
        3: ("k17", "v5"),
        9: ("k42", "v2"),
        14: ("k8", "v11"),
        22: ("k91", "v7"),
        27: ("k5", "v0"),
    }
    for s in range(T):
        x = 1 + s * 1.15
        if s in pairs:
            key, val = pairs[s]
            hl = s == 9
            cell(ax, x, 2.6, HIGHLIGHT if hl else KEY, key, w=1.1, h=1.0, size=6.5)
            cell(ax, x, 1.6, HIGHLIGHT if hl else VALUE, val, w=1.1, h=1.0, size=6.5)
        elif s == T - 1:
            cell(ax, x, 2.6, QUERY, "k42", w=1.1, h=1.0, size=6.5)
            cell(ax, x, 1.6, QUERY, "?", w=1.1, h=1.0, size=8)
        else:
            cell(ax, x, 2.6, MASKED, "", w=1.1, h=1.0)
            cell(ax, x, 1.6, MASKED, "", w=1.1, h=1.0)
    text(ax, (0.8, 3.1), "key", size=8, ha="right")
    text(ax, (0.8, 2.1), "value", size=8, ha="right")
    arrow(
        ax,
        (1 + (T - 1) * 1.15 + 0.5, 3.7),
        (1 + 9 * 1.15 + 0.5, 3.7),
        curve=0.12,
        color=QUERY,
    )
    text(
        ax,
        (24, 6.6),
        "the last query must find k42 and output its value v2 (one of 16 classes)",
        size=9,
        color=QUERY,
    )
    text(
        ax,
        (20, 0.8),
        "gray: filler. With 16 pairs in 64 positions, a block of 4 tokens often holds more than one pair.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "needle_task")


def needle_results():
    """The table of Section 9 as a grouped bar chart."""
    # From solutions/08_long_context.ipynb, Section 9 🔬 cell. nan = not defined.
    results = {
        "dense": (1.000, 1.000, 1.000, None, None, 64),
        "swa": (0.271, 0.242, 1.000, 0.040, None, 16),
        "dsa": (1.000, 1.000, 1.000, None, 1.000, 16),
        "csa": (1.000, 0.617, 0.804, 0.597, 0.705, 12),
        "hca": (1.000, 0.502, 0.549, 0.497, None, 16),
    }
    labels = ["acc, 1 pair", "acc, 16 pairs", "near (in window)", "far", "recall"]
    colors = [VALUE, QUERY, LATENT, KEY, HIGHLIGHT]
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=150)
    x = np.arange(len(results))
    width = 0.16
    for k, (lab, color) in enumerate(zip(labels, colors)):
        vals = [r[k] for r in results.values()]
        xs = [xi + (k - 2) * width for xi, v in zip(x, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.bar(xs, ys, width, color=color, alpha=0.85, label=lab)
    ax.axhline(1 / 16, color=GRAY, ls=":", lw=1)
    ax.text(4.55, 0.075, "chance 0.062", fontsize=8, color=GRAY, ha="right")
    ax.set_xticks(
        x, [f"{name}\nreads {r[5]}" for name, r in results.items()], fontsize=9
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("fraction of test queries")
    ax.text(
        -0.45,
        1.06,
        "missing bar: not defined (no window, or no indexer)",
        fontsize=8,
        color=GRAY,
    )
    ax.set_title(
        "Measured: sparse selection (DSA) keeps everything; compression loses detail when needles are dense",
        fontsize=10,
    )
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "needle_results")


if __name__ == "__main__":
    cache_strategies()
    print("rope ramp low, high, pairs < 1 turn:", rope_turns())
    rope_freq_change()
    rope_angle_range()
    rope_loss_result()
    window_sink_masks()
    sink_measured()
    gqa_interleave()
    mla_training_flow()
    print("regroup scores:", mla_regroup())
    mla_absorbed_flow()
    mla_rope_problem()
    mla_measured()
    dsa_indexer_flow()
    print("selected per row:", dsa_topk_example())
    compression_who_reads()
    print("per-channel softmax:", per_channel_softmax())
    csa_tensor_layout()
    csa_hca_reads()
    print("bytes per layer:", kv_bytes_breakdown())
    model_cache_measured()
    csa_hca_tradeoff()
    needle_task()
    needle_results()
    print("saved the figures of notebook 08")
