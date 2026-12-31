"""Figures of notebook 18 (memory footprint, offloading, KV tiering).

Run: .venv/bin/python figures/fig_18.py

The budgets, policies, and bounds are computed here with llmlab/offload.py, the
same module that the notebook uses. The measured numbers come from the outputs of
solutions/18_memory_offload.ipynb (the cell is named next to each list).
"""

from __future__ import annotations

import sys
from pathlib import Path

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
    save,
    text,
)
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llmlab.offload as of  # noqa: E402

NB = "18"
GRAY = "#555555"
GPU_COLOR = QUERY  # blue: the GPU tier
CPU_COLOR = KEY  # orange: the CPU tier
LOAD_COLOR = KEY  # a copy over the link
COMP_COLOR = QUERY  # compute


def _layer_weights(m):
    """N_layers: all weights except the embedding and the untied LM head."""
    num_matrices = 1 if m.tie_embeddings else 2
    return of.param_count(m) - num_matrices * m.vocab * m.d_model


# --------------------------------------------------------------- 1. the memory budget
def memory_budget():
    """Stacked bars of the 48 GB of an L40S, with the KV pool cut into 32k requests."""
    setups = [
        ("Llama-2-7B, BF16", of.LLAMA2_7B, 2, 2),
        ("Qwen3-8B, BF16", of.QWEN3_8B, 2, 2),
        ("Qwen3-8B, FP8 KV", of.QWEN3_8B, 2, 1),
        ("Qwen3-32B, BF16", of.QWEN3_32B, 2, 2),
        ("Qwen3-32B, 8-bit W, FP8 KV", of.QWEN3_32B, 1, 1),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.9), dpi=150)
    usable = 0.92 * 48
    for row, (_name, m, wb, kb) in enumerate(setups):
        y = len(setups) - 1 - row
        b = of.memory_budget(m, weight_bytes=wb, kv_bytes=kb)
        parts = [
            ("weights", b["weights"] / 1e9, WEIGHT),
            ("activations", b["activations"] / 1e9, HIGHLIGHT),
            ("CUDA graphs", b["cuda_graphs"] / 1e9, OUTPUT),
        ]
        x = 0.0
        for _label, size, color in parts:
            ax.barh(y, size, left=x, color=color, height=0.6, alpha=0.85)
            x += size
        ax.text(
            min(b["weights"] / 1e9, 70) / 2,
            y,
            f"{b['weights'] / 1e9:.1f}",
            ha="center",
            va="center",
            color="white",
            fontsize=8,
        )
        n = of.max_concurrent_requests(b, 32768)
        if b["kv_pool"] > 0:
            pool = b["kv_pool"] / 1e9
            ax.barh(y, pool, left=x, color=VALUE, height=0.6, alpha=0.85)
            per_request = b["kv_per_token"] * 32768 / 1e9
            for k in range(1, n + 1):
                ax.plot(
                    [x + k * per_request] * 2,
                    [y - 0.3, y + 0.3],
                    color="white",
                    linewidth=1.5,
                )
            note = f"{n} × {per_request:.2f} GB"
            ax.text(
                68.5,
                y,
                f"→ {n} request" + ("s" if n > 1 else ""),
                va="center",
                fontsize=9,
                weight="bold",
            )
            ax.text(
                x + pool / 2,
                y + 0.42,
                note,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=GRAY,
            )
        else:
            ax.text(
                68.5,
                y,
                "does not fit",
                va="center",
                fontsize=9,
                weight="bold",
                color=HIGHLIGHT,
            )
    ax.axvline(usable, color=TEXT, linestyle="--", linewidth=1)
    ax.axvline(48, color=TEXT, linewidth=1)
    ax.text(usable - 0.3, 4.75, "u · M_gpu = 44.2 GB", ha="right", fontsize=8)
    ax.set_yticks(range(len(setups)), [s[0] for s in reversed(setups)], fontsize=8.5)
    ax.set_xlim(0, 80)
    ax.set_ylim(-0.6, 5.0)
    ax.text(48.3, 4.75, "48 GB", ha="left", fontsize=8)
    ax.set_xlabel("GB of the L40S (bars past 48 GB do not fit)")
    handles = [
        Rectangle((0, 0), 1, 1, color=c, alpha=0.85)
        for c in [WEIGHT, HIGHLIGHT, OUTPUT, VALUE]
    ]
    ax.legend(
        handles,
        [
            "weights",
            "activations",
            "CUDA graphs",
            "KV pool (white ticks: one 32k request)",
        ],
        fontsize=7.5,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        ncol=4,
        frameon=False,
    )
    ax.set_title(
        "The KV pool is what is left, and it decides how many 32k requests run at once",
        fontsize=10,
        pad=24,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "memory_budget")


def kv_per_token():
    """One token's cache in one layer: MHA keeps 32 heads, GQA keeps 8."""
    fig, ax = canvas(22, 8.6)
    text(
        ax,
        (11, 8.3),
        "The cache of ONE token in ONE layer: a key and a value for each KV head",
        size=11,
        weight="bold",
    )
    rows = [
        ("Llama-2-7B (MHA)", of.LLAMA2_7B, 32, 6.0),
        ("Qwen3-8B (GQA)", of.QWEN3_8B, 8, 2.4),
    ]
    cell = 0.5
    for name, m, n_kv, y in rows:
        text(ax, (0.2, y + 0.55), name, ha="left", size=9.5, weight="bold")
        for j in range(n_kv):
            for r, color in [(0, KEY), (1, VALUE)]:
                ax.add_patch(
                    Rectangle(
                        (4.6 + j * cell, y + 0.6 - r * 0.65),
                        cell,
                        0.6,
                        facecolor=color,
                        edgecolor="white",
                        alpha=0.85,
                    )
                )
        text(ax, (4.4, y + 0.9), "K", ha="right", size=9, color=KEY, weight="bold")
        text(ax, (4.4, y + 0.25), "V", ha="right", size=9, color=VALUE, weight="bold")
        x_end = 4.6 + n_kv * cell
        ax.plot([4.6, 4.6, x_end, x_end], [y - 0.25, y - 0.4, y - 0.4, y - 0.25], "k-")
        text(
            ax,
            ((4.6 + x_end) / 2, y - 0.75),
            f"h_kv = {n_kv} heads, each d_h = 128 numbers",
            size=8,
            color=GRAY,
        )
        beta = of.kv_bytes_per_token(m)
        text(
            ax,
            (21.8, y + 1.55),
            f"β_kv = 2 · {m.n_layers} · {n_kv} · 128 · 2 B = {beta:,.0f} B",
            ha="right",
            size=9,
            weight="bold",
        )
    text(
        ax,
        (11, 0.6),
        "Per layer the MHA cache is 4x larger (32 heads vs 8). Per token it is 3.6x, "
        "because Qwen3-8B has 36 layers and Llama-2-7B has 32.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "kv_per_token")


def requests_by_format():
    """Concurrent 32k requests on one L40S (the show_budget cell of Section 1)."""
    formats = ["W 2 B, KV 2 B", "W 2 B, KV 1 B", "W 1 B, KV 1 B", "W 0.5 B, KV 1 B"]
    counts = {  # from the output of the show_budget cell
        "Llama-2-7B": [1, 3, 4, 4],
        "Qwen3-8B": [5, 10, 14, 16],
        "Qwen3-32B": [0, 0, 2, 5],
    }
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    x = np.arange(len(formats))
    for k, ((name, values), color) in enumerate(
        zip(counts.items(), [WEIGHT, QUERY, OUTPUT])
    ):
        bars = ax.bar(x + (k - 1) * 0.26, values, 0.26, color=color, label=name)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.25,
                "✗" if v == 0 else str(v),
                ha="center",
                fontsize=8,
                color=HIGHLIGHT if v == 0 else TEXT,
            )
    ax.set_xticks(x, formats, fontsize=8.5)
    ax.set_ylabel("concurrent 32k requests")
    ax.set_title(
        "Halving the KV bytes doubles the requests; halving the weights adds fewer",
        fontsize=10,
    )
    ax.legend(fontsize=8, frameon=False)
    ax.set_ylim(0, 18.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "requests_by_format")


# --------------------------------------------------------------- 2. weight offloading
def link_bandwidth():
    """The links, and the batch-1 bound of Qwen3-32B when all its layers cross them."""
    n_bytes = _layer_weights(of.QWEN3_32B) * 2
    links = [
        ("GDDR6 of the L40S (no copy)", 864e9),
        ("NVLink-C2C (GH200)", 450e9),
        ("PCIe Gen4 x16, data sheet", 32e9),
        ("PCIe, measured on g6e.2xlarge", 13.5e9),  # the 🖥️ cell of Section 2
        ("network, g6e.2xlarge burst", 2.5e9),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 3.0), dpi=150)
    for k, (name, bw) in enumerate(links):
        y = len(links) - 1 - k
        color = HIGHLIGHT if "PCIe" in name else QUERY
        ax.barh(y, bw / 1e9, color=color, alpha=0.8, height=0.6)
        ax.text(
            bw / 1e9 * 1.15,
            y,
            f"{bw / 1e9:g} GB/s  →  ≤ {bw / n_bytes:.2f} tokens/s",
            va="center",
            fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.set_xlim(1, 2e4)
    ax.set_yticks(range(len(links)), [n for n, _ in reversed(links)], fontsize=8.5)
    ax.set_xlabel("bandwidth in one direction (GB/s, log scale)")
    ax.set_title(
        f"Qwen3-32B at batch 1 streams all {n_bytes / 1e9:.1f} GB of layers per token:"
        " the link sets the speed",
        fontsize=9.5,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "link_bandwidth")


def _timeline(ax, t_load, t_comp, n_layers, title_text):
    """Serial loop on one row, streamed loop on two rows (copy and compute)."""
    y_serial, y_copy, y_comp = 3.2, 1.6, 0.6
    t = 0.0
    for _ in range(n_layers):
        ax.broken_barh([(t, t_load)], (y_serial, 0.7), color=LOAD_COLOR, alpha=0.85)
        ax.broken_barh(
            [(t + t_load, t_comp)], (y_serial, 0.7), color=COMP_COLOR, alpha=0.85
        )
        t += t_load + t_comp
    serial_end = t
    # Streamed, as in the code of Exercise 2: compute i starts when load i is done
    # and compute i-1 is done. Load i+1 is submitted at that same moment.
    load_start, comp_end = 0.0, 0.0
    for i in range(n_layers):
        load_end = load_start + t_load
        ax.broken_barh(
            [(load_start, t_load)], (y_copy, 0.7), color=LOAD_COLOR, alpha=0.85
        )
        ax.text(
            load_start + t_load / 2,
            y_copy + 0.35,
            f"b{i % 2}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white",
        )
        comp_start = max(load_end, comp_end)
        ax.broken_barh(
            [(comp_start, t_comp)], (y_comp, 0.7), color=COMP_COLOR, alpha=0.85
        )
        comp_end = comp_start + t_comp
        load_start = comp_start  # the next load is submitted before compute i
    stream_end = comp_end
    assert abs(stream_end - of.streaming_time(n_layers, t_load, t_comp)) < 1e-9
    assert abs(serial_end - of.streaming_time(n_layers, t_load, t_comp, False)) < 1e-9
    ax.set_yticks(
        [y_serial + 0.35, y_copy + 0.35, y_comp + 0.35],
        ["serial", "streamed: copy", "streamed: compute"],
        fontsize=8,
    )
    ax.axvline(serial_end, color=GRAY, linestyle=":", linewidth=1)
    ax.axvline(stream_end, color=HIGHLIGHT, linestyle=":", linewidth=1)
    ax.text(serial_end, 4.15, f"{serial_end:.0f} ms", ha="center", fontsize=8)
    ax.text(
        stream_end, 2.5, f"{stream_end:.0f} ms", ha="left", fontsize=8, color=HIGHLIGHT
    )
    ax.set_ylim(0.3, 4.6)
    ax.set_xlim(0, serial_end * 1.08)
    ax.set_xlabel("ms")
    ax.set_title(title_text, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    return serial_end, stream_end


def streaming_timeline():
    """Gantt charts of 8 layers, with the measured t_load and t_comp of Section 2."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.0), dpi=150)
    # t_load, t_comp from the 🔬 cell after Exercise 2 (batch 64 and batch 256)
    s1 = _timeline(
        axes[0],
        4.1,
        2.9,
        8,
        "batch 64: t_load 4.1 ms > t_comp 2.9 ms (the link is busy)",
    )
    s2 = _timeline(
        axes[1],
        4.1,
        8.7,
        8,
        "batch 256: t_comp 8.7 ms > t_load 4.1 ms (the compute is busy)",
    )
    handles = [Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in [KEY, QUERY]]
    axes[0].legend(
        handles,
        ["copy of one layer (b0/b1: the GPU buffer it fills)", "compute of one layer"],
        fontsize=7.5,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.42),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout()
    save(fig, NB, "streaming_timeline")
    return s1, s2


def streaming_speedup():
    """Model speed-up serial/streamed against t_comp/t_load, with the measured points."""
    r = np.logspace(-1.3, 1.3, 300)
    n_layers = 8
    model = [
        of.streaming_time(n_layers, 1, x, False) / of.streaming_time(n_layers, 1, x)
        for x in r
    ]
    limit = (1 + r) / np.maximum(1, r)
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.plot(r, model, color=QUERY, label="model, L = 8")
    ax.plot(
        r, limit, "--", color=GRAY, label="limit for many layers: (1 + r) / max(1, r)"
    )
    # measured in the 🔬 cell after Exercise 2: (t_load, t_comp, speed-up)
    measured = [
        (4.1, 2.9, 1.55, "B 64"),
        (4.1, 8.7, 1.31, "B 256"),
        (4.1, 37.2, 1.11, "B 1024"),
    ]
    for t_load, t_comp, speedup, label in measured:
        ax.plot(t_comp / t_load, speedup, "o", color=HIGHLIGHT)
        ax.annotate(
            label,
            (t_comp / t_load, speedup),
            textcoords="offset points",
            xytext=(4, -14),
            fontsize=8,
            color=HIGHLIGHT,
        )
    ax.axvline(1, color=GRAY, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel("r = t_comp / t_load")
    ax.set_ylabel("serial time / streamed time")
    ax.set_ylim(0.9, 2.1)
    ax.set_title(
        "Streaming helps most when copy and compute take the same time", fontsize=10
    )
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "streaming_speedup")


def flexgen_schedule():
    """The order of the (batch, layer) squares: row by row, column by column, zig-zag."""
    n_batches, n_layers = 4, 4
    orders = {
        "row by row (HF generate)": [
            (b, layer) for b in range(n_batches) for layer in range(n_layers)
        ],
        "column by column": [
            (b, layer) for layer in range(n_layers) for b in range(n_batches)
        ],
        "zig-zag block of 2 batches": [
            (b, layer)
            for block in range(2)
            for layer in range(n_layers)
            for b in range(2 * block, 2 * block + 2)
        ],
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), dpi=150)
    for ax, (name, order) in zip(axes, orders.items()):
        loads = 1 + sum(
            1 for prev, cur in zip(order, order[1:]) if prev[1] != cur[1]
        )  # a new layer must cross the link each time the layer changes
        ax.set_xlim(-0.9, n_layers + 0.1)
        ax.set_ylim(-1.2, n_batches + 0.9)
        ax.axis("off")
        ax.set_aspect("equal")
        for step, (b, layer) in enumerate(order):
            y = n_batches - 1 - b
            ax.add_patch(
                Rectangle(
                    (layer + 0.05, y + 0.05),
                    0.9,
                    0.9,
                    facecolor=QUERY,
                    alpha=0.25 + 0.6 * step / len(order),
                    edgecolor="white",
                )
            )
            ax.text(
                layer + 0.5,
                y + 0.5,
                str(step + 1),
                ha="center",
                va="center",
                fontsize=8,
            )
        for layer in range(n_layers):
            ax.text(
                layer + 0.5,
                n_batches + 0.2,
                f"layer {layer}",
                ha="center",
                fontsize=7.5,
            )
        for b in range(n_batches):
            ax.text(
                -0.1,
                n_batches - 0.5 - b,
                f"batch {b + 1}",
                ha="right",
                va="center",
                fontsize=7.5,
            )
        ax.text(
            n_layers / 2,
            n_batches + 0.75,
            name,
            ha="center",
            fontsize=10,
            weight="bold",
        )
        ax.text(
            n_layers / 2,
            -0.45,
            f"{loads} layer loads over the link",
            ha="center",
            fontsize=9,
            color=HIGHLIGHT,
            weight="bold",
        )
        kept = {
            "row by row (HF generate)": "keeps the KV of 1 batch",
            "column by column": "must keep the KV of all 4 batches",
            "zig-zag block of 2 batches": "keeps the KV of 2 batches",
        }[name]
        ax.text(n_layers / 2, -0.95, kept, ha="center", fontsize=8, color=GRAY)
    fig.suptitle(
        "One decode step of 4 batches: the numbers give the order of the squares",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "flexgen_schedule")


def flexgen_memory():
    """GPU memory of the policies that the notebook's search finds (Qwen3-32B)."""
    m = of.QWEN3_32B
    # (batch, w_gpu, context, tokens/s) from the output of the search_policy cell
    policies = [
        ("batch 1, w_g 0.60\ncontext 2048", 1, 0.60, 2048, 1.03),
        ("batch 64, w_g 0.10\ncontext 2048", 64, 0.10, 2048, 29.2),
        ("batch 256, w_g 0.10\ncontext 512", 256, 0.10, 512, 116.7),
        ("batch 16, w_g 0.10\ncontext 8192", 16, 0.10, 8192, 7.3),
    ]
    all_w = of.param_count(m) * 2
    fig, ax = plt.subplots(figsize=(8.5, 3.4), dpi=150)
    for k, (_name, batch, w_gpu, ctx, tps) in enumerate(policies):
        resident = w_gpu * all_w / 1e9
        buffers = 2 * (1 - w_gpu) * all_w / m.n_layers / 1e9
        kv = batch * ctx * of.kv_bytes_per_token(m) / 1e9
        total = of.gpu_bytes_needed(m, of.OffloadPolicy(batch, w_gpu), ctx) / 1e9
        assert abs(resident + buffers + kv - total) < 1e-6
        left = 0.0
        for size, color in [(resident, WEIGHT), (buffers, OUTPUT), (kv, VALUE)]:
            ax.barh(k, size, left=left, color=color, height=0.6, alpha=0.85)
            left += size
        ax.text(45, k, f"{tps:g} tokens/s", va="center", fontsize=9, weight="bold")
    ax.axvline(43.2, color=TEXT, linestyle="--", linewidth=1)
    ax.text(43.0, -0.45, "usable 43.2 GB", ha="right", fontsize=8)
    ax.set_yticks(range(len(policies)), [p[0] for p in policies], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 54)
    ax.set_xlabel("GB on the GPU")
    handles = [
        Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in [WEIGHT, OUTPUT, VALUE]
    ]
    ax.legend(
        handles,
        [
            "resident weights (w_g of 65.5 GB)",
            "2 streaming buffers",
            "KV cache of the batch",
        ],
        fontsize=7.5,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        frameon=False,
    )
    ax.set_title(
        "The optimizer gives the GPU to the KV cache of a big batch, not to the weights",
        fontsize=10,
        pad=20,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "flexgen_memory")


# --------------------------------------------------------------- 3. KV tiering
def kv_tiers():
    """The tiers, their sizes, their links, and how many Qwen3-8B tokens each holds."""
    beta = of.kv_bytes_per_token(of.QWEN3_8B)
    pool = of.memory_budget(of.QWEN3_8B)["kv_pool"]
    fig, ax = canvas(26, 7.4)
    text(
        ax,
        (13, 7.1),
        "Each tier is larger and slower than the one before it",
        size=11.5,
        weight="bold",
    )
    tiers = [
        (
            "GPU KV pool",
            f"{pool / 1e9:.1f} GB of 48 GB",
            f"{pool / beta / 1e3:.0f}k tokens",
            0.3,
            4.2,
            "#DCE6F2",
        ),
        (
            "CPU DRAM",
            "64 GiB, pinned",
            f"{64 * 2**30 / beta / 1e3:.0f}k tokens",
            6.6,
            5.0,
            "#FBE5D6",
        ),
        ("local NVMe", "TBs, files", "millions of tokens", 13.7, 5.2, "#E2F0D9"),
        (
            "remote store",
            "LMCache, Mooncake, S3",
            "shared by many pods",
            20.0,
            5.7,
            "#E8E0F0",
        ),
    ]
    for name, size, tokens, x, w, color in tiers:
        box(ax, (x, 2.2), w, 3.0, "", color=color)
        text(ax, (x + w / 2, 4.55), name, size=10, weight="bold")
        text(ax, (x + w / 2, 3.7), size, size=8.5)
        text(ax, (x + w / 2, 2.9), tokens, size=8.5, color=GRAY)
    links = [
        ("PCIe 32 GB/s", 4.5, 6.6),
        ("~7 GB/s", 11.6, 13.7),
        ("~2.5 GB/s net", 18.9, 20.0),
    ]
    for label, x0, x1 in links:
        arrow(ax, (x0, 3.7), (x1, 3.7), color=HIGHLIGHT)
        text(ax, ((x0 + x1) / 2, 5.6), label, size=8, color=HIGHLIGHT)
    text(
        ax,
        (13, 1.2),
        f"Token counts for Qwen3-8B in BF16: β_kv = {beta:,.0f} B per token.",
        size=8.5,
        color=GRAY,
    )
    text(
        ax,
        (13, 0.4),
        "A hit in a slower tier is a copy back, not a prefill. Whether it pays depends on the link.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "kv_tiers")


def tiered_lookup():
    """The lookup walks the chained hashes: GPU hits, then CPU hits, then the first miss."""
    fig, ax = canvas(24, 8.4)
    text(
        ax,
        (12, 8.1),
        "A lookup of 8 blocks: it continues in the CPU tier and stops at the first miss",
        size=11,
        weight="bold",
    )
    where = ["gpu", "gpu", "gpu", "cpu", "cpu", "cpu", "miss", "cpu"]
    colors = {"gpu": GPU_COLOR, "cpu": CPU_COLOR, "miss": MASKED}
    action = {
        "gpu": "use as is",
        "cpu": "new GPU block\n+ copy back",
        "miss": "compute",
    }
    for j, tier in enumerate(where):
        x = 0.8 + j * 2.9
        unreachable = j == 7
        ax.add_patch(
            Rectangle(
                (x, 4.2),
                2.1,
                1.5,
                facecolor=colors[tier],
                alpha=0.35 if unreachable else 0.85,
                edgecolor="white",
            )
        )
        text(
            ax,
            (x + 1.05, 4.95),
            f"h{j}",
            size=11,
            color="white" if tier != "miss" and not unreachable else TEXT,
            weight="bold",
        )
        text(ax, (x + 1.05, 6.15), f"tokens {16 * j}–{16 * j + 15}", size=7, color=GRAY)
        if j:
            arrow(ax, (x - 0.8, 4.95), (x, 4.95), color=GRAY, width=1)
        label = (
            action[tier]
            if not unreachable
            else "compute\n(in the CPU tier,\nbut unreachable)"
        )
        text(
            ax,
            (x + 1.05, 3.3),
            label,
            size=7.5,
            va="top",
            color=HIGHLIGHT if unreachable else TEXT,
        )
    ax.plot([0.8, 9.5], [7.0, 7.0], color=GPU_COLOR, linewidth=3)
    text(
        ax, (5.15, 7.35), "GPU hit: 3 blocks", size=8.5, color=GPU_COLOR, weight="bold"
    )
    ax.plot([9.5, 18.2], [7.0, 7.0], color=CPU_COLOR, linewidth=3)
    text(
        ax,
        (13.85, 7.35),
        "CPU hits: 3 blocks, one copy",
        size=8.5,
        color=CPU_COLOR,
        weight="bold",
    )
    text(
        ax,
        (12, 0.9),
        "h_j = sha256(h_(j−1), tokens of block j): h7 names 'block 7 after exactly h0…h6'.\n"
        "Without h6 the model has no keys for tokens 96–111, so h7 can't be used.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "tiered_lookup")


def tier_step_timeline():
    """One engine step: where the loads and the stores start, and where the engine waits."""
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=150)
    lanes = {"scheduler": 2.0, "copy stream": 1.0, "compute": 0.0}
    items = [
        ("scheduler", 0.0, 1.4, "lookup\n(Ex. 5)", "#BBBBBB"),
        ("scheduler", 1.4, 1.4, "allocate\n(evicts, Ex. 4)", "#BBBBBB"),
        ("copy stream", 1.4, 1.6, "load CPU→GPU", LOAD_COLOR),
        ("copy stream", 3.0, 2.6, "store GPU→CPU", "#C9773F"),
        ("compute", 3.2, 4.4, "forward pass", COMP_COLOR),
        ("compute", 7.8, 1.2, "KV write", VALUE),
    ]
    for lane, start, width, label, color in items:
        y = lanes[lane]
        ax.broken_barh([(start, width)], (y - 0.32, 0.64), color=color, alpha=0.9)
        ax.text(
            start + width / 2,
            y,
            label,
            ha="center",
            va="center",
            fontsize=7.5,
            color="white" if color != "#BBBBBB" else TEXT,
        )
    waits = [
        (3.1, "wait_for_transfers(req)\nthe load must be done"),
        (7.6, "wait_for_stores()\nthe old content is out"),
    ]
    for x, label in waits:
        ax.plot([x, x], [-0.5, 2.5], color=HIGHLIGHT, linestyle="--", linewidth=1.2)
        ax.text(x, 2.6, label, ha="center", va="bottom", fontsize=7.5, color=HIGHLIGHT)
    ax.set_yticks(list(lanes.values()), list(lanes.keys()), fontsize=8.5)
    ax.set_xticks([])
    ax.set_xlabel("time in one step (schematic)")
    ax.set_xlim(-0.2, 9.4)
    ax.set_ylim(-0.6, 3.5)
    ax.set_title(
        "The store overlaps with the forward pass; only the KV write has to wait for it",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "tier_step_timeline")


def ttft_measured():
    """Measured TTFT with and without the CPU tier, and the resume of a preempted request."""
    # From the TTFT cell of Section 3: (label, mean TTFT ms, copy of the prefix ms)
    runs = [
        ("no CPU tier", 1046.3, 0.0),
        ("slow link, FP32 tier", 3823.9, 3138.8),
        ("slow link, BF16 tier", 1986.4, 1569.4),
        ("fast link, FP32 tier", 447.9, 261.6),
        ("fast link, BF16 tier", 295.6, 130.8),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.3), dpi=150, gridspec_kw={"width_ratios": [2.3, 1]}
    )
    ax = axes[0]
    for k, (_name, ttft, copy) in enumerate(runs):
        ax.barh(k, copy, color=LOAD_COLOR, height=0.6, alpha=0.85)
        ax.barh(k, ttft - copy, left=copy, color=COMP_COLOR, height=0.6, alpha=0.85)
        ax.text(
            ttft + 40,
            k,
            f"{ttft:.0f} ms ({ttft / 1046.3:.2f}×)",
            va="center",
            fontsize=8,
        )
    ax.axvline(1046.3, color=GRAY, linestyle=":", linewidth=1)
    ax.set_yticks(range(len(runs)), [r[0] for r in runs], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 4800)
    ax.set_xlabel("mean TTFT of rounds 2 and 3 (ms)")
    ax.set_title("Section 3: a CPU hit only pays on a fast link", fontsize=9.5)
    handles = [
        Rectangle((0, 0), 1, 1, color=c, alpha=0.85) for c in [LOAD_COLOR, COMP_COLOR]
    ]
    ax.legend(
        handles,
        ["copy of the 512-token prefix (simulated link)", "prefill and the rest"],
        fontsize=7.5,
        loc="lower right",
        frameon=False,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    # From the preemption cell of Section 5
    resume = [
        ("recompute only\n481 computed", 777.9),
        ("recompute + CPU tier\n480 loaded, 1 computed", 71.2),
    ]
    ax.bar(
        [0, 1],
        [v for _, v in resume],
        color=[COMP_COLOR, LOAD_COLOR],
        alpha=0.85,
        width=0.55,
    )
    for k, (_, v) in enumerate(resume):
        ax.text(k, v + 15, f"{v:.0f} ms", ha="center", fontsize=8.5)
    ax.set_xticks([0, 1], [n for n, _ in resume], fontsize=7.5)
    ax.set_ylim(0, 900)
    ax.set_ylabel("resume time (ms)")
    ax.set_title("Section 5: resume after preemption", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "ttft_measured")


def eviction_tree():
    """The tree of the check of Exercise 6: LRU evicts the root, tree-LRU a leaf."""
    nodes = {"a": (2.0, 3.0), "b": (0.9, 1.7), "c": (0.9, 0.4), "d": (3.1, 1.7)}
    edges = [("a", "b"), ("b", "c"), ("a", "d")]
    age = {"a": 1, "b": 2, "c": 3, "d": 4}  # insert order: a is the least recently used
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    cases = [
        ("LRU evicts a (the oldest)", "a", {"b", "c", "d"}),
        ("tree-aware LRU evicts c (the oldest leaf)", "c", set()),
    ]
    for ax, (name, victim, dead) in zip(axes, cases):
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(-0.9, 4.0)
        ax.axis("off")
        for p, c in edges:
            ax.plot(*zip(nodes[p], nodes[c]), color=GRAY, linewidth=1.2, zorder=0)
        for n, (x, y) in nodes.items():
            if n == victim:
                color, ec = "white", HIGHLIGHT
            elif n in dead:
                color, ec = MASKED, GRAY
            else:
                color, ec = CPU_COLOR, CPU_COLOR
            ax.add_patch(
                plt.Circle((x, y), 0.38, facecolor=color, edgecolor=ec, linewidth=2)
            )
            ax.text(x, y, n, ha="center", va="center", fontsize=11, weight="bold")
            ax.text(x + 0.48, y + 0.25, f"age {age[n]}", fontsize=7, color=GRAY)
            if n == victim:
                ax.text(
                    x - 0.5,
                    y,
                    "evicted",
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=HIGHLIGHT,
                    weight="bold",
                )
        ax.text(2.0, 3.85, name, ha="center", fontsize=10, weight="bold")
        summary = (
            "b, c, d stay in the tier but no lookup can reach them:\n3 blocks of space, 0 hits"
            if dead
            else "a, b, d are still reachable;\nthe prefix a→b keeps giving hits"
        )
        ax.text(
            2.0,
            -0.55,
            summary,
            ha="center",
            va="center",
            fontsize=8.5,
            color=HIGHLIGHT if dead else TEXT,
        )
    fig.tight_layout()
    save(fig, NB, "eviction_tree")


def eviction_results():
    """Total hit rate and reachable CPU blocks (the policy cell of Section 3)."""
    sizes = [128, 256, 512]
    data = {  # (free order, policy): (total hit %, reachable %), from the cell output
        ("tail first", "lru"): ([42.8, 54.6, 69.3], [100.0, 100.0, 100.0]),
        ("tail first", "tree"): ([42.8, 54.6, 69.3], [100.0, 100.0, 100.0]),
        ("head first", "lru"): ([40.0, 53.0, 68.4], [100.0, 93.8, 98.4]),
        ("head first", "tree"): ([41.7, 54.0, 69.0], [100.0, 100.0, 100.0]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), dpi=150)
    styles = {
        ("tail first", "lru"): ("o-", QUERY),
        ("tail first", "tree"): ("s:", OUTPUT),
        ("head first", "lru"): ("o-", HIGHLIGHT),
        ("head first", "tree"): ("s--", VALUE),
    }
    for key, (hits, reach) in data.items():
        fmt, color = styles[key]
        label = f"GPU frees {key[0]}, {key[1]}"
        axes[0].plot(sizes, hits, fmt, color=color, label=label, markersize=5)
        axes[1].plot(sizes, reach, fmt, color=color, label=label, markersize=5)
    axes[0].set_ylabel("total hit rate (%)")
    axes[1].set_ylabel("reachable CPU blocks (%)")
    axes[0].set_title("hits: equal with tail first, tree wins head first", fontsize=9.5)
    axes[1].set_title("only LRU with head-first frees wastes blocks", fontsize=9.5)
    axes[1].set_ylim(92, 101)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlabel("CPU blocks")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    save(fig, NB, "eviction_results")


# --------------------------------------------------------------- 4. load or compute
def break_even():
    """Load time / recompute time for each KV format and tier (the cell of Section 4)."""
    formats = ["MHA BF16", "GQA-8 BF16", "GQA-8 FP8", "MLA BF16", "MLA FP8"]
    ratios = {  # from the output of the break-even cell
        "PCIe Gen4 32 GB/s": [0.20, 0.05, 0.03, 0.01, 0.01],
        "NVMe 7 GB/s": [0.94, 0.23, 0.12, 0.07, 0.03],
        "network 2.5 GB/s": [2.62, 0.65, 0.33, 0.18, 0.09],
    }
    # The PCIe values of the MLA formats print as 0.01 after rounding: recompute them.
    beta = [589824, 147456, 73728, 41472, 20736]
    t_recompute = of.prefill_flops_per_token(of.QWEN3_8B, 8192) / (0.5 * 362e12)
    exact = {
        name: [b / bw / t_recompute for b in beta]
        for name, bw in zip(ratios, [32e9, 7e9, 2.5e9])
    }
    for name in ratios:
        assert np.allclose(np.round(exact[name], 2), ratios[name])
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
    x = np.arange(len(formats))
    for k, (name, values) in enumerate(exact.items()):
        bars = ax.bar(
            x + (k - 1) * 0.27, values, 0.27, label=name, color=[QUERY, KEY, OUTPUT][k]
        )
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v * 1.12,
                f"{v:.2f}",
                ha="center",
                fontsize=6.5,
            )
    ax.axhline(1, color=HIGHLIGHT, linewidth=1.2)
    ax.text(1.5, 1.12, "load = recompute", ha="center", fontsize=8, color=HIGHLIGHT)
    ax.text(-0.5, 3.2, "recompute wins ↑", fontsize=8, color=GRAY)
    ax.text(-0.5, 0.0045, "load wins ↓", fontsize=8, color=GRAY)
    ax.set_yscale("log")
    ax.set_ylim(0.003, 6)
    ax.set_xticks(x, formats, fontsize=8.5)
    ax.set_ylabel("t_load / t_compute per token")
    ax.set_title(
        "Qwen3-8B shape, context 8192, L40S at 50% MFU: compression lets slow tiers win",
        fontsize=9.5,
    )
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "break_even")


if __name__ == "__main__":
    memory_budget()
    kv_per_token()
    requests_by_format()
    link_bandwidth()
    print("streaming model (serial, streamed) ms:", streaming_timeline())
    streaming_speedup()
    flexgen_schedule()
    flexgen_memory()
    kv_tiers()
    tiered_lookup()
    tier_step_timeline()
    ttft_measured()
    eviction_tree()
    eviction_results()
    break_even()
    print("saved the figures of notebook 18")
