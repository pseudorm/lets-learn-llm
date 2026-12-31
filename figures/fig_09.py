"""Figures of notebook 09 (beyond softmax). Run: .venv/bin/python figures/fig_09.py"""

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

NB = "09"
GRAY = "#555555"
GREEN = "#2E7D32"

# The decays of the worked SSD example (Sections 3 and 4): T = 8, N = P = 1, B = C = x = 1.
A_EXAMPLE = np.array([0.9, 0.5, 1.0, 0.5, 0.8, 1.0, 0.5, 0.5])


def decay_mask(a):
    """L[t, s] = a[s+1] * ... * a[t] for s <= t, else 0 (an empty product is 1)."""
    T = len(a)
    L = np.zeros((T, T))
    for t in range(T):
        for s in range(t + 1):
            L[t, s] = np.prod(a[s + 1 : t + 1])
    return L


def fmt(value):
    """Short labels for cell values: 1, 0.5, 0.25."""
    return f"{value:.3g}"


# --------------------------------------------------------------------- 1. the decode step
def decode_step():
    """One decode step: softmax reads a cache that grows; a fixed state is read and written."""
    fig, ax = canvas(25, 10.4)
    text(
        ax,
        (12.5, 10.1),
        "One generation step for token t: softmax reads t+1 cached rows, a fixed state reads one matrix",
        size=11,
        weight="bold",
    )
    # left: the KV cache
    text(ax, (5.6, 9.0), "softmax attention", size=10.5, weight="bold", color=KEY)
    matrix(ax, (4.1, 7.6), 1, 3, color=QUERY, values=[["q_t", "", ""]])
    text(ax, (3.7, 8.1), "the new query", size=8.5, ha="right", color=GRAY)
    arrow(ax, (5.6, 7.55), (5.6, 6.65))
    text(ax, (6.0, 7.1), "scored against every row", size=8, ha="left", color=GRAY)
    rows = 5
    colors = [[KEY] * 3 for _ in range(rows - 1)] + [[HIGHLIGHT] * 3]
    matrix(ax, (4.1, 1.6), rows, 3, cell_colors=colors)
    for r in range(rows):
        label = "k_t (new)" if r == rows - 1 else f"k_{r}"
        text(ax, (7.4, 1.6 + rows - 0.5 - r), label, size=8, ha="left", color=GRAY)
    text(ax, (3.7, 5.0), "K cache", size=9.5, ha="right", weight="bold")
    text(ax, (3.7, 4.4), "(t+1, d_k)", size=8.5, ha="right", color=GRAY)
    text(ax, (3.7, 3.8), "V cache: alike", size=8.5, ha="right", color=GRAY)
    text(ax, (5.6, 1.15), "one row more per step", size=8.5, color=GRAY)
    text(
        ax,
        (5.6, 0.4),
        "work and memory of the step grow with t",
        size=9.5,
        color=HIGHLIGHT,
    )
    ax.plot([11.6, 11.6], [0.2, 9.4], color="#BBBBBB", linewidth=1)
    # right: the state
    text(ax, (18.3, 9.0), "a fixed-size state", size=10.5, weight="bold", color=OUTPUT)
    matrix(ax, (13.4, 5.4), 1, 3, color=KEY, values=[["k_t", "", ""]])
    matrix(ax, (13.4, 4.0), 1, 3, color=VALUE, values=[["v_t", "", ""]])
    text(ax, (14.9, 3.5), "1. write k_tᵀ v_t", size=8.5, color=GRAY)
    arrow(ax, (16.6, 5.0), (19.0, 5.0))
    matrix(
        ax,
        (19.3, 3.5),
        3,
        3,
        color=OUTPUT,
        label="Sₜ = Sₜ₋₁ + kₜᵀvₜ",
        shape="(d_k, d_v), for every t",
    )
    matrix(ax, (13.4, 7.2), 1, 3, color=QUERY, values=[["q_t", "", ""]])
    text(ax, (14.9, 6.7), "2. read q_t S_t", size=8.5, color=GRAY)
    arrow(ax, (16.6, 7.7), (19.2, 6.0), curve=-0.2)
    text(
        ax,
        (18.3, 0.4),
        "work and memory of the step stay the same",
        size=9.5,
        color=GREEN,
    )
    save(fig, NB, "decode_step")


def decode_timing():
    """The measured time of one decode step, from the solution notebook."""
    # From solutions/09_beyond_softmax.ipynb, the 🔬 cell "the work for one new token is constant".
    T = [1024, 4096, 16384, 32768]
    softmax_us = [95, 242, 1905, 4100]
    linear_us = [29, 30, 30, 30]
    cache_mb = [2.0, 8.0, 32.0, 64.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.3), dpi=150)
    ax1.plot(T, softmax_us, "o-", color=KEY, label="softmax step")
    ax1.plot(T, linear_us, "o-", color=OUTPUT, label="linear step")
    for t, s in zip(T, softmax_us):
        ax1.text(t, s * 1.25, f"{s}", ha="center", fontsize=8, color=KEY)
    ax1.text(T[-1], linear_us[-1] * 1.35, "30", ha="center", fontsize=8, color=OUTPUT)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylim(15, 9000)
    ax1.set_xlabel("context length T (log scale)")
    ax1.set_ylabel("time of one step (µs, log)")
    ax1.set_title("time of one step", fontsize=10)
    ax1.legend(fontsize=8.5, loc="upper left")
    ax2.plot(T, cache_mb, "o-", color=KEY, label="KV cache")
    ax2.plot(T, [0.0625] * 4, "o-", color=OUTPUT, label="state (64 KB)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("context length T (log scale)")
    ax2.set_ylabel("memory (MB, log)")
    ax2.set_title("memory of one sequence, 4 heads of size 64", fontsize=10)
    ax2.legend(fontsize=8.5, loc="upper left")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Measured on a CPU: the softmax step grows with T, the linear step does not",
        fontsize=10.5,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "decode_timing")


# --------------------------------------------------------------------- 2. two bracketings
def two_bracketings():
    """(Φ_Q Φ_Kᵀ) V makes a T x T matrix; Φ_Q (Φ_Kᵀ V) makes a d_k x d_v state."""
    T, dk, dv = 6, 2, 2
    fig, ax = canvas(27, 19.5)
    ax.set_ylim(-2.0, 19.5)
    text(
        ax,
        (13.5, 19.2),
        "The same product with the brackets in two places (T = 6, d_k = d_v = 2)",
        size=11.5,
        weight="bold",
    )
    # top: parallel form
    text(
        ax,
        (0.3, 18.1),
        "parallel form:  ( φ(Q) φ(K)ᵀ ) V   — first the scores, then the values",
        size=10,
        ha="left",
        color=KEY,
    )
    y0 = 10.6
    matrix(ax, (0.5, y0), T, dk, color=QUERY, label="φ(Q)", shape="(T, d_k)")
    symbol(ax, (3.3, y0 + 3), "@")
    matrix(ax, (4.1, y0 + 2), dk, T, color=KEY, label="φ(K)ᵀ", shape="(d_k, T)")
    symbol(ax, (10.9, y0 + 3), "=")
    causal = [[OUTPUT if s <= t else MASKED for s in range(T)] for t in range(T)]
    matrix(
        ax,
        (11.7, y0),
        T,
        T,
        cell_colors=causal,
        label="scores ⊙ M",
        shape="(T, T): grows as T²",
    )
    symbol(ax, (18.5, y0 + 3), "@")
    matrix(ax, (19.3, y0), T, dv, color=VALUE, label="V", shape="(T, d_v)")
    symbol(ax, (22.1, y0 + 3), "=")
    matrix(ax, (22.9, y0), T, dv, color=OUTPUT, label="O", shape="(T, d_v)")
    text(
        ax,
        (14.7, y0 - 1.0),
        "gray: the causal mask M sets these to 0",
        size=8.5,
        color=GRAY,
    )
    ax.plot([0.2, 26.8], [8.9, 8.9], color="#CCCCCC", linewidth=1)
    # bottom: recurrent form
    text(
        ax,
        (0.3, 8.2),
        "recurrent form:  φ(Q) ( φ(K)ᵀ V )   — first the state, then the queries",
        size=10,
        ha="left",
        color=OUTPUT,
    )
    y1 = 0.6
    text(ax, (5.2, 7.3), "step 1: the state", size=9.5, weight="bold")
    matrix(ax, (0.5, y1 + 2), dk, T, color=KEY, shape="φ(K)ᵀ (d_k, T)")
    symbol(ax, (7.2, y1 + 3), "@")
    matrix(ax, (7.8, y1), T, dv, color=VALUE, shape="V (T, d_v)")
    symbol(ax, (10.6, y1 + 3), "=")
    matrix(ax, (11.3, y1 + 2), dk, dv, color=OUTPUT, label="S", shape="(d_k, d_v)")
    ax.plot([14.2, 14.2], [0.4, 7.6], color="#DDDDDD", linewidth=1)
    text(ax, (18.6, 7.3), "step 2: every query reads S", size=9.5, weight="bold")
    matrix(ax, (15.0, y1), T, dk, color=QUERY, shape="φ(Q) (T, d_k)")
    symbol(ax, (17.8, y1 + 3), "@")
    matrix(ax, (18.5, y1 + 2), dk, dv, color=OUTPUT, label="S", shape="(d_k, d_v)")
    symbol(ax, (21.4, y1 + 3), "=")
    matrix(ax, (22.2, y1), T, dv, color=OUTPUT, label="O", shape="(T, d_v)")
    text(
        ax,
        (13.5, -0.9),
        "No T x T matrix anywhere: S has d_k x d_v numbers, whatever T is. With the causal mask, "
        "query t may only",
        size=9,
        color=GREEN,
    )
    text(
        ax,
        (13.5, -1.6),
        "use the keys up to t, so keep a running sum S_t = S_{t-1} + φ(k_t)ᵀ v_t and read it with "
        "φ(q_t) at each step.",
        size=9,
        color=GREEN,
    )
    save(fig, NB, "two_bracketings")


def state_trace():
    """The worked example of Section 2: the state after each write, and the read at t = 2."""
    phi_k = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    v = np.array([[2, 0], [0, 4], [2, 2]], dtype=float)
    fig, ax = canvas(25, 8.2)
    text(
        ax,
        (12.5, 7.9),
        "Three writes into the state, then one read with φ(q₂) = (1, 0)",
        size=11.5,
        weight="bold",
    )
    S = np.zeros((2, 2))
    z = np.zeros(2)
    for t in range(3):
        x = 0.6 + t * 5.6
        S = S + np.outer(phi_k[t], v[t])
        z = z + phi_k[t]
        text(
            ax,
            (x + 2.0, 6.6),
            f"t = {t}: φ(k) = ({phi_k[t][0]:g}, {phi_k[t][1]:g}),  v = ({v[t][0]:g}, {v[t][1]:g})",
            size=8.5,
        )
        matrix(
            ax,
            (x + 1.0, 3.0),
            2,
            2,
            color=OUTPUT,
            values=[[fmt(S[i, j]) for j in range(2)] for i in range(2)],
            label=f"S{'₀₁₂'[t]}",
            shape="(d_k, d_v)",
        )
        text(
            ax,
            (x + 2.0, 1.6),
            f"z{'₀₁₂'[t]} = ({z[0]:g}, {z[1]:g})",
            size=9,
            color=GRAY,
        )
        if t < 2:
            arrow(ax, (x + 3.4, 4.0), (x + 6.2, 4.0), label="+ φ(k)ᵀv")
    # the read
    xr = 17.8
    matrix(ax, (xr, 4.0), 1, 2, color=QUERY, values=[["1", "0"]], label="φ(q₂)")
    symbol(ax, (xr + 2.6, 4.5), "@", 13)
    cells = [[HIGHLIGHT, HIGHLIGHT], [OUTPUT, OUTPUT]]
    matrix(
        ax,
        (xr + 3.2, 3.5),
        2,
        2,
        cell_colors=cells,
        values=[["4", "2"], ["2", "6"]],
        label="S₂",
    )
    text(ax, (xr + 3.6, 2.6), "picks row 0 = (4, 2)", size=8.5, color=HIGHLIGHT)
    text(ax, (xr + 3.2, 1.6), "divide by φ(q₂)·z₂ = 2", size=9, color=GRAY)
    text(ax, (xr + 3.2, 0.8), "o₂ = (2, 1)", size=10, weight="bold", color=OUTPUT)
    save(fig, NB, "state_trace")


# --------------------------------------------------------------------- 3. capacity
def crosstalk_capacity():
    """Left: crosstalk of two non-orthogonal keys. Right: the measured error against sqrt((n-1)/d_k)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.0), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    k1 = np.array([1.0, 0.0])
    k2 = np.array([0.6, 0.8])
    S = 3 * k1 + 1 * k2  # d_v = 1, so S is a 2-vector
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.3, 4.2)
    ax1.set_ylim(-0.4, 1.6)
    for vec, name, color in [(k1, "k₁ = (1, 0)", KEY), (k2, "k₂ = (0.6, 0.8)", KEY)]:
        ax1.annotate(
            "",
            vec,
            (0, 0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8),
        )
        ax1.text(vec[0] + 0.05, vec[1] + 0.08, name, fontsize=8.5, color=color)
    ax1.annotate("", S, (0, 0), arrowprops=dict(arrowstyle="-|>", color=OUTPUT, lw=2.2))
    ax1.text(S[0] - 0.2, S[1] + 0.12, "S = 3·k₁ + 1·k₂ = (3.6, 0.8)", fontsize=8.5)
    ax1.text(
        0.1,
        -0.3,
        "read k₁·S = 3.6: the true 3, plus (k₁·k₂)·1 = 0.6 of crosstalk",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    ax1.set_title("write 2 pairs, read v₁ back (d_k = 2, d_v = 1)", fontsize=10)
    ax1.axis("off")
    # From solutions/09_beyond_softmax.ipynb, the 🔬 cell "a fixed-size state has a limited capacity".
    n = [4, 8, 16, 32, 64, 128]
    measured = [0.300, 0.462, 0.682, 0.992, 1.420, 2.018]
    grid = np.linspace(2, 128, 200)
    ax2.plot(grid, np.sqrt((grid - 1) / 32), color=GRAY, label="predicted √((n−1)/d_k)")
    ax2.plot(n, measured, "o", color=OUTPUT, label="linear state, measured")
    ax2.plot(n, [0] * 6, "s-", color=KEY, label="softmax, measured (0.000)")
    ax2.axvline(32, color=TEXT, linestyle=":", linewidth=1)
    ax2.text(33.5, 1.9, "n = d_k = 32:\nthe error is ~100%", fontsize=8.5)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(n, [str(v) for v in n])
    ax2.set_xlabel("pairs n written into one 32 x 32 state")
    ax2.set_ylabel("relative read error")
    ax2.set_title("random unit keys, d_k = d_v = 32, 256 trials", fontsize=10)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "A sum of outer products leaks: each read picks up a bit of every other value",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "crosstalk_capacity")


# --------------------------------------------------------------------- 4. SSD
def ssd_recurrence():
    """One step of the SSD recurrence, with the shapes."""
    fig, ax = canvas(28, 8.4)
    text(
        ax,
        (14, 8.1),
        "One step of SSD: shrink the whole old state by a_t, write one outer product, then read",
        size=11.5,
        weight="bold",
    )
    matrix(ax, (0.5, 3.0), 3, 3, color=OUTPUT, alpha=0.55, label="hₜ₋₁", shape="(N, P)")
    symbol(ax, (4.4, 4.5), "× a_t", 13)
    symbol(ax, (6.0, 4.5), "+", 16)
    matrix(ax, (6.8, 3.0), 3, 1, color=KEY, label="B_tᵀ", shape="(N, 1)")
    symbol(ax, (8.4, 4.5), "@", 13)
    matrix(ax, (9.0, 4.0), 1, 3, color=VALUE, label="x_t", shape="(1, P)")
    symbol(ax, (12.8, 4.5), "=", 16)
    matrix(ax, (13.6, 3.0), 3, 3, color=OUTPUT, label="h_t", shape="(N, P)")
    ax.plot([17.4, 17.4], [2.0, 7.0], color="#DDDDDD", linewidth=1)
    text(ax, (18.2, 6.6), "then read:", size=9.5, color=GRAY, ha="left")
    matrix(ax, (18.0, 4.0), 1, 3, color=QUERY, shape="C_t (1, N)")
    symbol(ax, (21.6, 4.5), "@", 13)
    matrix(ax, (22.2, 3.0), 3, 3, color=OUTPUT, label="h_t", shape="(N, P)")
    symbol(ax, (25.8, 4.5), "=", 16)
    matrix(ax, (26.4, 4.0), 1, 1, color=OUTPUT, values=[["y_t"]], shape="(1, P)")
    text(
        ax,
        (14, 0.9),
        "Same roles as Section 2:  B is the key,  x is the value,  C is the query.  "
        "With a_t = 1 it IS linear attention (no normalizer).",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "ssd_recurrence")


def decay_mask_example():
    """The decay mask L of the T = 4 example as a grid of values, next to the scan."""
    a = A_EXAMPLE[:4]
    L = decay_mask(a)
    fig, ax = canvas(21, 8.6)
    text(
        ax,
        (10.5, 8.3),
        "The decay mask L for a = (0.9, 0.5, 1, 0.5): L[t, s] = aₛ₊₁ ··· aₜ",
        size=11.5,
        weight="bold",
    )
    values = [[fmt(L[t, s]) if s <= t else "0" for s in range(4)] for t in range(4)]
    colors = [[OUTPUT if s <= t else MASKED for s in range(4)] for t in range(4)]
    colors[3][0] = HIGHLIGHT
    matrix(ax, (1.6, 1.8), 4, 4, values=values, cell_colors=colors, fontsize=10)
    for s in range(4):
        text(ax, (2.1 + s, 6.15), f"s={s}", size=8.5, color=GRAY)
    for t in range(4):
        text(ax, (1.2, 5.3 - t), f"t={t}", size=8.5, color=GRAY, ha="right")
    text(ax, (3.6, 1.2), "row sums: 1, 1.5, 2.5, 2.25", size=9)
    text(
        ax,
        (3.6, 0.5),
        "red: L[3, 0] = a₁·a₂·a₃ = 0.5·1·0.5 = 0.25 (no a₀)",
        size=8.5,
        color=HIGHLIGHT,
    )
    # the scan
    xs = 9.5
    text(
        ax, (xs, 6.2), "the scan, with B = C = x = 1 (N = P = 1):", size=9.5, ha="left"
    )
    h = 0.0
    for t in range(4):
        new = a[t] * h + 1
        text(
            ax,
            (xs, 5.3 - t),
            f"t = {t}:   h = {a[t]:g} · {fmt(h)} + 1 = {fmt(new)}",
            size=9.5,
            ha="left",
            family="monospace",
        )
        h = new
    text(
        ax,
        (xs, 1.2),
        "y_t = h_t = the sum of row t of L: the two forms agree.",
        size=9.5,
        ha="left",
        color=GREEN,
    )
    text(
        ax,
        (xs, 0.5),
        "a₂ = 1 copies row 1 into row 2; a small a_t would cut the past off.",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    save(fig, NB, "decay_mask_example")


def segsum_cumsum():
    """segsum[t, s] = c_t - c_s, with c = cumsum(x), on x = (5, 1, 2, 3)."""
    x = np.array([5, 1, 2, 3])
    c = np.cumsum(x)
    fig, ax = canvas(22, 8.2)
    text(
        ax,
        (11, 7.9),
        "One cumsum gives every segment sum: segsum[t, s] = cₜ − cₛ = xₛ₊₁ + … + xₜ",
        size=11,
        weight="bold",
    )
    matrix(ax, (0.6, 4.8), 1, 4, color=WEIGHT, values=[[str(v) for v in x]], label="x")
    matrix(ax, (0.6, 2.2), 1, 4, color=WEIGHT, values=[[str(v) for v in c]])
    arrow(ax, (2.6, 4.75), (2.6, 3.25))
    text(ax, (2.8, 4.0), "c = cumsum(x)", size=9.5, ha="left", weight="bold")
    matrix(
        ax, (5.6, 2.2), 4, 1, color=WEIGHT, values=[[str(v)] for v in c], label="c_t"
    )
    symbol(ax, (7.2, 4.2), "−", 16)
    matrix(
        ax, (7.8, 6.2 - 1), 1, 4, color=WEIGHT, values=[[str(v) for v in c]], label=None
    )
    text(ax, (9.8, 6.55), "c_s", size=10, weight="bold")
    symbol(ax, (12.4, 4.2), "=", 16)
    vals = [[str(c[t] - c[s]) if s <= t else "−∞" for s in range(4)] for t in range(4)]
    cols = [[WEIGHT if s <= t else MASKED for s in range(4)] for t in range(4)]
    cols[3][1] = HIGHLIGHT
    matrix(
        ax,
        (13.2, 2.2),
        4,
        4,
        values=vals,
        cell_colors=cols,
        label="segsum(x)",
        shape="(T, T)",
    )
    text(
        ax,
        (17.6, 4.8),
        "red: [3, 1] = 11 − 6 = 5",
        size=9,
        ha="left",
        color=HIGHLIGHT,
    )
    text(ax, (17.6, 4.1), "       = x₂ + x₃", size=9, ha="left", color=HIGHLIGHT)
    text(ax, (17.6, 3.0), "above the diagonal: −∞,", size=9, ha="left", color=GRAY)
    text(ax, (17.6, 2.4), "so exp(−∞) = 0 in L", size=9, ha="left", color=GRAY)
    text(
        ax,
        (11, 0.8),
        "A column of c minus a row of c is a broadcast: (T, 1) − (1, T) → (T, T). No loop.",
        size=9.5,
        color=GRAY,
    )
    save(fig, NB, "segsum_cumsum")


def decay_mask_heatmaps():
    """L for 24 tokens in the three cases of the notebook's plot cell, with a row profile."""
    T = 24
    cases = {
        "a = 1 (linear attention)": np.ones(T),
        "a = 0.8 (constant decay)": np.full(T, 0.8),
        "a = 0.9, reset at t = 12": np.where(np.arange(T) == 12, 1e-3, 0.9),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.0), dpi=150, height_ratios=[1.6, 1])
    for col, (name, a) in enumerate(cases.items()):
        L = decay_mask(a)
        ax = axes[0, col]
        ax.imshow(L, cmap="viridis", vmin=0, vmax=1)
        ax.axhline(20, color="white", linestyle="--", linewidth=1)
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("source position s", fontsize=8.5)
        ax.set_ylabel("output position t", fontsize=8.5)
        ax_row = axes[1, col]
        ax_row.bar(range(T), L[20], color=OUTPUT, alpha=0.85)
        ax_row.set_ylim(0, 1.05)
        ax_row.set_xlabel("source position s", fontsize=8.5)
        ax_row.set_ylabel("weight in y₂₀", fontsize=8.5)
        ax_row.spines[["top", "right"]].set_visible(False)
    axes[1, 2].text(1, 0.5, "before the reset:\nalmost 0", fontsize=8.5)
    fig.suptitle(
        "The decay mask L decides how much each old input counts (top), shown for row t = 20 (bottom)",
        fontsize=10.5,
    )
    fig.tight_layout()
    save(fig, NB, "decay_mask_heatmaps")


# --------------------------------------------------------------------- 5. the chunked algorithm
def chunk_blocks():
    """M = L ⊙ CBᵀ cut into Q x Q blocks: diagonal blocks (step 1) and low-rank blocks."""
    T, Q = 8, 2
    L = decay_mask(A_EXAMPLE)
    fig, ax = canvas(24, 11.4)
    text(
        ax,
        (12, 11.1),
        "Cut the T x T matrix into Q x Q blocks (T = 8, Q = 2): two kinds of block",
        size=11.5,
        weight="bold",
    )
    colors, values = [], []
    for t in range(T):
        row_c, row_v = [], []
        for s in range(T):
            if s > t:
                row_c.append(MASKED)
                row_v.append("")
            elif t // Q == s // Q:
                row_c.append(OUTPUT)
                row_v.append(fmt(L[t, s]))
            else:
                row_c.append(KEY)
                row_v.append(fmt(L[t, s]))
        colors.append(row_c)
        values.append(row_v)
    matrix(ax, (1.4, 1.4), T, T, cell_colors=colors, values=values, fontsize=8)
    for k in range(1, 4):
        ax.plot([1.4 + 2 * k] * 2, [1.4, 9.4], color=TEXT, linewidth=1.6)
        ax.plot([1.4, 9.4], [1.4 + 2 * k] * 2, color=TEXT, linewidth=1.6)
    ax.add_patch(
        plt.Rectangle((1.4, 1.4), 8, 8, fill=False, edgecolor=TEXT, linewidth=1.6)
    )
    for c in range(4):
        text(ax, (2.4 + 2 * c, 9.8), f"chunk {c}", size=8.5, color=GRAY)
        text(ax, (1.1, 8.4 - 2 * c), f"chunk {c}", size=8.5, color=GRAY, ha="right")
    text(
        ax,
        (5.4, 0.7),
        "values: L of the example, a = (0.9, 0.5, 1, 0.5, 0.8, 1, 0.5, 0.5)",
        size=8,
        color=GRAY,
    )
    x = 11.0
    box(ax, (x, 7.2), 0.8, 0.8, color=OUTPUT, edge=OUTPUT)
    text(
        ax,
        (x + 1.2, 7.9),
        "diagonal block: a small SSD problem of Q tokens.",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (x + 1.2, 7.25),
        "Step 1 solves it with the quadratic form.",
        size=9.5,
        ha="left",
        color=GRAY,
    )
    box(ax, (x, 4.6), 0.8, 0.8, color=KEY, edge=KEY)
    text(
        ax,
        (x + 1.2, 5.3),
        "off-diagonal block: rank ≤ N, because every entry",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (x + 1.2, 4.65),
        "factors as (decay to t)·(between)·(decay from s).",
        size=9.5,
        ha="left",
        color=GRAY,
    )
    text(
        ax,
        (x + 1.2, 4.0),
        "Never built: steps 2, 3, 4 pass a state instead.",
        size=9.5,
        ha="left",
        color=GRAY,
    )
    text(ax, (x, 2.6), "Block (2, 0), for example:", size=9.5, ha="left")
    text(
        ax,
        (x, 1.9),
        "L[4,0] = a₁ · (a₂a₃) · a₄ = 0.5 · 0.5 · 0.8 = 0.2",
        size=9.5,
        ha="left",
        family="monospace",
    )
    text(
        ax,
        (x, 1.25),
        "        from s    chunk 1    into t",
        size=9.5,
        ha="left",
        family="monospace",
        color=GRAY,
    )
    save(fig, NB, "chunk_blocks")


def chunk_state_passing():
    """Steps 2-4 on the T = 8 example: end states, the short scan, and the read of the start state."""
    a = A_EXAMPLE
    Q, n = 2, 4
    ends = [a[c * Q + 1] * 1 + 1 for c in range(n)]  # step 2, x = B = 1
    decays = [a[c * Q] * a[c * Q + 1] for c in range(n)]
    starts, h = [], 0.0
    for c in range(n):
        starts.append(h)
        h = decays[c] * h + ends[c]
    fig, ax = canvas(28, 11.9)
    text(
        ax,
        (14, 11.6),
        "Steps 2 to 4: only one small state travels from chunk to chunk (the T = 8, Q = 2 example)",
        size=11,
        weight="bold",
    )
    for c in range(n):
        x = 1.0 + c * 6.2
        box(
            ax,
            (x, 6.6),
            3.6,
            1.6,
            f"chunk {c}\nt = {2 * c}, {2 * c + 1}",
            color="#EEF2F8",
        )
        box(
            ax,
            (x + 1.3, 3.8),
            2.5,
            1.2,
            f"state{'₀₁₂₃'[c]} = {fmt(ends[c])}",
            color="#F6E3D6",
            edge=KEY,
            size=9,
        )
        arrow(ax, (x + 2.55, 6.6), (x + 2.55, 5.0), color=KEY)
        box(
            ax,
            (x, 0.8),
            3.2,
            1.2,
            f"start = {fmt(starts[c])}",
            color="#E7E3F2",
            edge=OUTPUT,
            size=9,
        )
        arrow(ax, (x + 0.6, 2.0), (x + 0.6, 6.6), color=HIGHLIGHT)
        nxt = 1.0 + (c + 1) * 6.2 if c < n - 1 else 25.6
        arrow(ax, (x + 3.2, 1.4), (nxt, 1.4), color=OUTPUT, label=f"× {fmt(decays[c])}")
        arrow(ax, (x + 3.8, 4.2), (nxt + 0.3, 2.05), color=KEY, curve=0.15)
    text(ax, (25.7, 1.4), f"h_T = {fmt(h)}", size=9.5, ha="left", color=OUTPUT)
    legend = [
        ("step 2 (orange): each chunk alone, from state 0, gives its end state", KEY),
        (
            "step 3 (purple): start of the next chunk = (decay of this chunk) × start + end state",
            OUTPUT,
        ),
        (
            "step 4 (red): each chunk adds C_r × (its start state, decayed to r) to its outputs",
            HIGHLIGHT,
        ),
    ]
    for i, (line, color) in enumerate(legend):
        text(ax, (1.0, 10.0 - i * 0.55), line, size=8.5, ha="left", color=color)
    text(
        ax,
        (13, 0.0),
        "chunk 1 in step 4: y₂ += a₂·1.5 = 1.5 → 2.5,   y₃ += a₂a₃·1.5 = 0.75 → 2.25   (the same as the scan)",
        size=9,
    )
    save(fig, NB, "chunk_state_passing")
    return ends, starts, h


def chunk_timing():
    """The measured times of the three SSD forms, from the solution notebook."""
    # From solutions/09_beyond_softmax.ipynb, the 🔬 cell "the chunked form is the fastest".
    T = [256, 1024, 4096]
    scan = [7.0, 28.2, 112.3]
    quadratic = [1.1, 25.5, 759.0]
    chunked = [0.6, 1.6, 6.1]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.plot(T, scan, "o-", color=GRAY, label="scan (Python loop over T)")
    ax.plot(T, quadratic, "o-", color=KEY, label="quadratic (T x T matrix)")
    ax.plot(T, chunked, "o-", color=OUTPUT, label="chunked, Q = 64")
    for series, color, dy in [
        (scan, GRAY, 1.5),
        (quadratic, KEY, 0.62),
        (chunked, OUTPUT, 0.7),
    ]:
        for i, (t, v) in enumerate(zip(T, series)):
            lift = 1.9 if (color == KEY and i == 0) else dy
            ax.text(t * 1.1, v * lift, f"{v:g}", fontsize=8, color=color, va="center")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(T, [str(t) for t in T])
    ax.set_xlim(200, 6000)
    ax.set_ylim(0.3, 1500)
    ax.set_xlabel("sequence length T (log scale)")
    ax.set_ylabel("time (ms, log)")
    ax.set_title(
        "Measured: 4x the tokens costs 23x and 30x for the quadratic form, 2.7x and 3.8x chunked",
        fontsize=9.5,
    )
    ax.legend(fontsize=8.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "chunk_timing")


def associative_scan_tree():
    """The Hillis-Steele scan on T = 8: what each position holds after each round."""
    T = 8
    fig, ax = canvas(22, 9.2)
    text(
        ax,
        (11, 8.9),
        "Hillis-Steele scan, T = 8: each round, position t combines with t − 2ʲ (all positions at once)",
        size=11,
        weight="bold",
    )
    spans = [(t, t) for t in range(T)]
    for r in range(4):
        y = 7.0 - r * 2.0
        label = "start" if r == 0 else f"round {r - 1} (+{2 ** (r - 1)})"
        text(ax, (2.6, y + 0.4), label, size=9, ha="right", color=GRAY)
        for t in range(T):
            lo, hi = spans[t]
            name = f"[{lo}]" if lo == hi else f"[{lo}..{hi}]"
            done = lo == 0
            box(
                ax,
                (3.0 + t * 2.3, y),
                1.9,
                0.8,
                name,
                color="#E7E3F2" if done else "#EEEEEE",
                edge=OUTPUT if done else "#888888",
                size=8.5,
            )
        if r < 3:
            shift = 2**r
            new = []
            for t in range(T):
                if t - shift >= 0:
                    new.append((spans[t - shift][0], spans[t][1]))
                    arrow(
                        ax,
                        (3.95 + (t - shift) * 2.3, y),
                        (3.95 + t * 2.3, y - 1.2),
                        color=HEAD_COLORS[r],
                        width=0.9,
                    )
                else:
                    new.append(spans[t])
            spans = new
    text(
        ax,
        (11, 0.2),
        "purple: the prefix [0..t] is complete, so its b part is h_t.   3 = log₂ 8 rounds, "
        "but about T log T compositions in total.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "associative_scan_tree")


# --------------------------------------------------------------------- 6. the delta rule
def delta_write():
    """The worked example: the sum and the delta rule on the same three writes (d_k = 2, d_v = 1)."""
    ka, kb = np.array([1.0, 0.0]), np.array([0.6, 0.8])
    writes = [(ka, 3.0, "k_a"), (ka, 5.0, "k_a"), (kb, 1.0, "k_b")]
    fig, ax = canvas(27, 10.6)
    text(
        ax,
        (13.5, 10.3),
        "The sum adds, the delta rule replaces: three writes into a state with d_k = 2, d_v = 1",
        size=11.5,
        weight="bold",
    )
    text(ax, (2.0, 7.3), "the sum", size=10, weight="bold", color=KEY, ha="right")
    text(ax, (2.0, 3.6), "delta rule", size=10, weight="bold", color=OUTPUT, ha="right")
    text(ax, (2.0, 3.0), "(β = 1)", size=9, color=GRAY, ha="right")
    S_sum, S_delta = np.zeros(2), np.zeros(2)
    for i, (k, v, name) in enumerate(writes):
        x = 3.0 + i * 5.4
        text(ax, (x + 1.6, 9.2), f"write {i + 1}: {name}, v = {v:g}", size=9.5)
        S_sum = S_sum + k * v
        v_old = k @ S_delta
        correction = v - v_old
        S_delta = S_delta + k * correction
        matrix(
            ax, (x + 0.6, 6.8), 1, 2, color=KEY, values=[[fmt(S_sum[0]), fmt(S_sum[1])]]
        )
        text(ax, (x + 1.6, 6.3), "S + kᵀv", size=8.5, color=GRAY)
        matrix(
            ax,
            (x + 0.6, 3.1),
            1,
            2,
            color=OUTPUT,
            values=[[fmt(S_delta[0]), fmt(S_delta[1])]],
        )
        text(
            ax, (x + 1.6, 5.0), f"read v_old = k·S = {fmt(v_old)}", size=8.5, color=GRAY
        )
        text(
            ax,
            (x + 1.6, 4.45),
            f"write kᵀ({fmt(v)} − {fmt(v_old)})",
            size=8.5,
            color=GRAY,
        )
        text(ax, (x + 1.6, 2.6), "S", size=8.5, color=GRAY)
    xr = 19.6
    text(ax, (xr + 3.4, 9.2), "read back (true: k_a → 5, k_b → 1)", size=9.5)
    text(
        ax,
        (xr + 0.4, 7.3),
        "k_a: 8.6 (3 + 5 + 0.6)   k_b: 5.8",
        size=9.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (xr + 0.4, 3.6),
        "k_a: 3.8   k_b: 1.0 (exact)",
        size=9.5,
        ha="left",
        color=OUTPUT,
    )
    text(
        ax,
        (13.5, 1.2),
        "Write 2 replaces 3 by 5 instead of adding. Write 3 makes k_b exact, but it also moves k_a "
        "(5 → 3.8),",
        size=9,
    )
    text(
        ax,
        (13.5, 0.55),
        "because k_a · k_b = 0.6 ≠ 0: a write changes every key that is not orthogonal to its own.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "delta_write")


def delta_geometry():
    """d_v = 1, so S is a vector and the read is k·S: the delta rule sets the projection on k to v."""
    kb = np.array([0.6, 0.8])  # k_a = (1, 0) is the x axis
    S_before = np.array([5.0, 0.0])
    S_after = np.array([3.8, -1.6])
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.set_aspect("equal")
    for vec, name, color in [
        (S_before, "S before = (5, 0)", KEY),
        (S_after, "S after = (3.8, −1.6)", OUTPUT),
    ]:
        ax.annotate(
            "", vec, (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2)
        )
        ax.text(
            vec[0] + 0.1,
            vec[1] + (0.2 if vec[1] >= 0 else -0.35),
            name,
            fontsize=9,
            color=color,
        )
    ax.annotate(
        "", 2 * kb, (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.4)
    )
    ax.text(2 * kb[0] - 0.9, 2 * kb[1] + 0.1, "direction of k_b", fontsize=9)
    ax.annotate(
        "",
        S_after,
        S_before,
        arrowprops=dict(arrowstyle="-|>", color=HIGHLIGHT, lw=1.6, linestyle="--"),
    )
    ax.text(
        4.5,
        -1.1,
        "the write: −2 · k_b\n(along k_b only)",
        fontsize=8.5,
        color=HIGHLIGHT,
    )
    # the projections on k_b
    for vec, value, color in [(S_before, 3.0, KEY), (S_after, 1.0, OUTPUT)]:
        foot = value * kb
        ax.plot([vec[0], foot[0]], [vec[1], foot[1]], ":", color=color)
        ax.plot(*foot, "o", color=color, markersize=4)
        ax.text(
            foot[0] + 0.15,
            foot[1] - 0.05,
            f"k_b·S = {value:g}",
            fontsize=8,
            color=color,
        )
    ax.axhline(0, color="#CCCCCC", linewidth=0.8)
    ax.axvline(0, color="#CCCCCC", linewidth=0.8)
    ax.set_xlim(-0.5, 6.2)
    ax.set_ylim(-2.2, 3.0)
    ax.set_title(
        "The delta rule moves S along k_b until k_b·S equals the new value 1",
        fontsize=10,
    )
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    save(fig, NB, "delta_geometry")


def gated_delta_step():
    """One step of Gated DeltaNet: decay, read, write the error, read the output, with shapes."""
    fig, ax = canvas(27, 6.4)
    text(
        ax,
        (13.5, 6.1),
        "One step of the gated delta rule for position t (the 'equivalent form')",
        size=11.5,
        weight="bold",
    )
    steps = [
        ("Sₜ₋₁", "(d_k, d_v)", "#E7E3F2"),
        ("1. decay\nS′ = αₜ Sₜ₋₁", "(d_k, d_v)", "#EEEEEE"),
        ("2. read\nv_old = kₜ S′", "(d_v,)", "#DDE6F2"),
        ("3. write the error\nSₜ = S′ + βₜ kₜᵀ(vₜ − v_old)", "(d_k, d_v)", "#F6E3D6"),
        ("4. output\noₜ = qₜ Sₜ", "(d_v,)", "#DDE6F2"),
    ]
    widths = [2.6, 4.0, 4.0, 7.0, 4.0]
    x = 0.4
    for i, ((label, shape, color), w) in enumerate(zip(steps, widths)):
        box(ax, (x, 2.4), w, 2.0, label, color=color, size=9)
        text(ax, (x + w / 2, 1.9), shape, size=8.5, color=GRAY)
        if i < len(steps) - 1:
            arrow(ax, (x + w + 0.05, 3.4), (x + w + 0.95, 3.4))
        x += w + 1.0
    text(
        ax,
        (13.5, 0.8),
        "The order matters: the read in step 2 must see the state that step 3 changes, "
        "and oₜ includes position t.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "gated_delta_step")


def delta_error():
    """The measured read errors of the 8 new values, from the solution notebook."""
    # From solutions/09_beyond_softmax.ipynb, the 🔬 cell "the delta rule removes the crosstalk".
    n_old = [0, 32, 64, 128]
    rows = {
        "linear (sum)": ([0.464, 1.116, 1.506, 2.058], KEY),
        "delta rule": ([0.305, 0.362, 0.375, 0.389], OUTPUT),
        "gated, α = 0.9": ([0.429, 0.431, 0.426, 0.432], VALUE),
    }
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=150)
    for name, (errors, color) in rows.items():
        ax.plot(n_old, errors, "o-", color=color, label=name)
        nudge = {"delta rule": -0.06, "gated, α = 0.9": 0.06}.get(name, 0)
        ax.text(
            132,
            errors[-1] + nudge,
            f"{errors[-1]:.3f}",
            va="center",
            fontsize=8.5,
            color=color,
        )
    grid = np.linspace(0, 128, 100)
    ax.plot(
        grid,
        np.sqrt((grid + 8 - 1) / 32),
        ":",
        color=GRAY,
        label="√((n−1)/d_k), n = old + 8",
    )
    ax.set_xticks(n_old)
    ax.set_xlim(-5, 150)
    ax.set_xlabel("old pairs written before the 8 new ones")
    ax.set_ylabel("relative error of the 8 new values")
    ax.set_title(
        "Measured: old pairs flood the sum, but barely touch the delta rule (d_k = 32)",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "delta_error")


# --------------------------------------------------------------------- 7. the UT transform
def ut_dependency():
    """Inside a chunk, write r needs writes 0..r-1: a lower-triangular system A Δ = R."""
    K = np.array([[1, 0], [0.6, 0.8], [0, 1.0]])
    v = np.array([3, 1, 2.0])
    A = np.eye(3) + np.tril(K @ K.T, -1)
    U = np.linalg.solve(A, v)
    fig, ax = canvas(26, 10.6)
    text(
        ax,
        (13, 10.3),
        "The chain inside a chunk is a lower-triangular system: solve it once, for all rows",
        size=11.5,
        weight="bold",
    )
    # left: the chain
    text(
        ax,
        (0.4, 8.9),
        "the RNN, one token after the other (S₀ = 0, β = 1):",
        size=9.5,
        ha="left",
    )
    lines = [
        "δ₀ = v₀ − k₀·S₀                          = 3",
        "δ₁ = v₁ − k₁·(S₀ + k₀ᵀδ₀)                = 1 − 0.6·3 = −0.8",
        "δ₂ = v₂ − k₂·(S₀ + k₀ᵀδ₀ + k₁ᵀδ₁)        = 2 − (0·3 + 0.8·(−0.8)) = 2.64",
    ]
    for i, line in enumerate(lines):
        text(ax, (0.6, 8.0 - i * 0.75), line, size=8.8, ha="left", family="monospace")
    text(
        ax,
        (0.6, 5.5),
        "row r needs rows i < r, weighted by k_r · k_i",
        size=9,
        ha="left",
        color=GRAY,
    )
    # right/bottom: the matrix form
    y = 0.9
    vals = [[fmt(A[i, j]) if j <= i else "0" for j in range(3)] for i in range(3)]
    cols = [
        [MASKED if j > i else (WEIGHT if j < i else OUTPUT) for j in range(3)]
        for i in range(3)
    ]
    matrix(
        ax,
        (1.4, y),
        3,
        3,
        values=vals,
        cell_colors=cols,
        label="A",
        shape="I + strictLower(diag(β) K Kᵀ)",
    )
    symbol(ax, (5.2, y + 1.5), "@", 14)
    matrix(ax, (5.9, y), 3, 1, color=OUTPUT, values=[["δ₀"], ["δ₁"], ["δ₂"]], label="Δ")
    symbol(ax, (7.6, y + 1.5), "=", 14)
    matrix(
        ax, (8.3, y), 3, 1, color=VALUE, values=[["3"], ["1"], ["2"]], label="diag(β)V"
    )
    text(ax, (11.0, y + 2.6), "forward substitution:", size=9.5, ha="left")
    text(
        ax,
        (11.0, y + 1.9),
        f"Δ = ({fmt(U[0])}, {fmt(U[1])}, {fmt(U[2])})",
        size=9.5,
        ha="left",
        color=OUTPUT,
    )
    text(
        ax,
        (11.0, y + 1.2),
        "the same numbers as the chain",
        size=9,
        ha="left",
        color=GREEN,
    )
    # right top: why it's useful
    x = 16.5
    text(ax, (x, 8.9), "Why this helps:", size=9.5, ha="left", weight="bold")
    notes = [
        "A, W = A⁻¹diag(β)K and U = A⁻¹diag(β)V",
        "use only the keys, values and β of the chunk,",
        "not the state S₀. So all chunks solve their",
        "systems at once, as big batched products.",
        "",
        "Only Δ = U − W S₀ waits for the previous",
        "chunk: one (Q, d_k) @ (d_k, d_v) product.",
    ]
    for i, line in enumerate(notes):
        text(
            ax,
            (x, 8.2 - i * 0.62),
            line,
            size=9,
            ha="left",
            color=TEXT if i < 4 else OUTPUT,
        )
    text(
        ax,
        (x, 2.6),
        "brown: A[r, i] = β_r (k_r · k_i), how much",
        size=9,
        ha="left",
        color=WEIGHT,
    )
    text(
        ax,
        (x, 2.0),
        "the write of i changes what r reads",
        size=9,
        ha="left",
        color=WEIGHT,
    )
    save(fig, NB, "ut_dependency")
    return U


# --------------------------------------------------------------------- 8. hybrids
def hybrid_layout():
    """The 24 layers of Qwen3.5-0.8B, and what each kind of layer keeps in its cache."""
    fig, ax = canvas(28, 6.2)
    text(
        ax,
        (14, 5.9),
        "Qwen3.5-0.8B: 24 layers, layer i is full attention when (i + 1) % 4 == 0",
        size=11.5,
        weight="bold",
    )
    for i in range(24):
        full = (i + 1) % 4 == 0
        color = KEY if full else OUTPUT
        box(
            ax,
            (0.4 + i * 1.15, 2.8),
            0.95,
            1.6,
            "A" if full else "L",
            color=color,
            edge=color,
            text_color="white",
            size=10,
            weight="bold",
        )
        text(ax, (0.87 + i * 1.15, 2.4), str(i), size=7.5, color=GRAY)
    text(
        ax,
        (0.4, 1.4),
        "L = Gated DeltaNet: keeps one fixed state, the same size for every T (18 layers)",
        size=9.5,
        ha="left",
        color=OUTPUT,
    )
    text(
        ax,
        (0.4, 0.7),
        "A = softmax attention: keeps a key and a value for every token, grows with T (6 layers)",
        size=9.5,
        ha="left",
        color=KEY,
    )
    save(fig, NB, "hybrid_layout")


def hybrid_cache():
    """The cache formula of Exercise 6b for the three layouts, with the break-even length."""
    # The config of Qwen3.5-0.8B (printed in the notebook): kv heads 2, head_dim 256,
    # 16 linear heads of 128 x 128, conv kernel 4. bf16 K/V and conv, fp32 state.
    attn_per_token = 2 * 2 * 256 * 2  # bytes for each token, one attention layer
    state = 16 * 128 * 128 * 4
    conv = (2 * 16 * 128 + 16 * 128) * 4 * 2
    linear_layer = state + conv
    MB = 2**20
    T = np.logspace(8, 18.2, 200, base=2)
    full = 24 * attn_per_token * T / MB
    hybrid = (18 * linear_layer + 6 * attn_per_token * T) / MB
    pure = np.full_like(T, 24 * linear_layer / MB)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.7), dpi=150)
    ax1.plot(T, full, color=KEY, label="all full attention")
    ax1.plot(T, hybrid, color=HIGHLIGHT, label="3:1 hybrid (real)")
    ax1.plot(T, pure, color=OUTPUT, label="all Gated DeltaNet")
    # From solutions/09_beyond_softmax.ipynb, the 🔬 cell "the hybrid keeps about a quarter".
    for t, values in [
        (1024, (48.0, 30.8, 25.1)),
        (32768, (1536.0, 402.8, 25.1)),
        (262144, (12288.0, 3090.8, 25.1)),
    ]:
        for v, color in zip(values, (KEY, HIGHLIGHT, OUTPUT)):
            ax1.plot(t, v, "o", color=color, markersize=4)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("sequence length T (log scale)")
    ax1.set_ylabel("cache of one sequence (MB, log)")
    ax1.set_title("dots: the values that the notebook prints", fontsize=9.5)
    ax1.legend(fontsize=8.5)
    ratio = hybrid / full
    ax2.plot(T, ratio, color=HIGHLIGHT)
    ax2.axhline(0.25, color=GRAY, linestyle=":")
    ax2.text(2**8.2, 0.27, "6 / 24 = 0.25", fontsize=8.5, color=GRAY)
    for t, r in [(1024, 0.643), (32768, 0.262), (262144, 0.252)]:
        ax2.plot(t, r, "o", color=HIGHLIGHT, markersize=4)
        ax2.text(t, r + 0.07, f"{r}", ha="center", fontsize=8.5)
    breakeven = linear_layer / attn_per_token
    ax2.axvline(breakeven, color=TEXT, linestyle="--", linewidth=0.8)
    ax2.text(
        breakeven * 1.15,
        1.6,
        f"T ≈ {breakeven:.0f}: one state = one\nattention layer's KV",
        fontsize=8,
    )
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0, 2.1)
    ax2.set_xlabel("sequence length T (log scale)")
    ax2.set_ylabel("hybrid / all attention")
    ax2.set_title("the ratio falls to 1/4 as the KV cache dominates", fontsize=9.5)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Cache of Qwen3.5-0.8B (bf16 K/V, fp32 state), from the formula of Exercise 6b",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "hybrid_cache")
    return linear_layer, attn_per_token, breakeven


def mqar_task():
    """One MQAR sequence: the pairs, then the queries; the target at each query is the value."""
    seq = [("k", "17"), ("v", "5"), ("k", "42"), ("v", "9"), ("k", "3"), ("v", "21")]
    queries = [("q", "42"), ("a", "9"), ("q", "17"), ("a", "5")]
    fig, ax = canvas(22, 5.0)
    text(
        ax,
        (11, 4.7),
        "Multi-query associative recall (n = 3 pairs here): look up each key again",
        size=11,
        weight="bold",
    )
    colors = {"k": KEY, "v": VALUE, "q": QUERY, "a": OUTPUT}
    x = 0.5
    for i, (kind, tok) in enumerate(seq + queries):
        if i == len(seq):
            x += 1.0
        box(
            ax,
            (x, 2.0),
            1.5,
            1.2,
            tok,
            color=colors[kind],
            edge=colors[kind],
            text_color="white",
            size=10,
            weight="bold",
        )
        text(
            ax,
            (x + 0.75, 1.6),
            {"k": "key", "v": "value", "q": "query", "a": "predict"}[kind],
            size=7.5,
            color=GRAY,
        )
        x += 1.75
    arrow(ax, (16.6, 3.3), (4.4, 3.3), color=HIGHLIGHT, curve=0.25)
    text(
        ax,
        (10.4, 4.15),
        "the answer 9 sits next to key 42, 10 tokens earlier",
        size=8.5,
        color=HIGHLIGHT,
    )
    text(
        ax,
        (11, 0.6),
        "Softmax can look back at the pair. A fixed state must have stored it, among all the other pairs.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "mqar_task")


if __name__ == "__main__":
    decode_step()
    decode_timing()
    two_bracketings()
    state_trace()
    crosstalk_capacity()
    ssd_recurrence()
    decay_mask_example()
    segsum_cumsum()
    decay_mask_heatmaps()
    chunk_blocks()
    print("chunk states, starts, final:", chunk_state_passing())
    chunk_timing()
    associative_scan_tree()
    delta_write()
    delta_geometry()
    gated_delta_step()
    delta_error()
    print("UT example Δ:", ut_dependency())
    hybrid_layout()
    print(
        "linear layer bytes, attention bytes per token, break-even T:", hybrid_cache()
    )
    mqar_task()
    print("saved the figures of notebook 09")
