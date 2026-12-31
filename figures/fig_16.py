"""Figures of notebook 16 (mini-vLLM). Run: .venv/bin/python figures/fig_16.py

Some figures run the scheduler of llmlab.minivllm on the tiny random model. With
ignore_eos=True the schedule depends only on the prompt and output lengths, so
these runs make the same steps as the cells of the notebook (the step counts are
checked against solutions/16_mini_vllm.ipynb).
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from draw import (
    HEAD_COLORS,
    HIGHLIGHT,
    KEY,
    MASKED,
    OUTPUT,
    QUERY,
    TEXT,
    WEIGHT,
    arrow,
    box,
    canvas,
    matrix,
    save,
    text,
)
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import llmlab.minivllm as mv  # noqa: E402

NB = "16"
REQ = [HEAD_COLORS[0], HEAD_COLORS[1], HEAD_COLORS[2], HEAD_COLORS[4]]
GOOD = "#2E7D32"


def cell(ax, x, y, color, label="", *, w=1.0, h=1.0, size=8, alpha=0.85, tc=None):
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor=color, edgecolor="white", lw=1.0, alpha=alpha)
    )
    if label != "":
        if tc is None:
            tc = TEXT if color in (MASKED, "white", "#F2F2F2") else "white"
        ax.text(x + w / 2, y + h / 2, str(label), ha="center", va="center",
                fontsize=size, color=tc)  # fmt: skip


# --------------------------------------------------------------------- 1. engine overview
def engine_overview():
    fig, ax = canvas(26, 9.5)
    text(ax, (13, 9.2), "One engine step: schedule → execute → update",
         size=12, weight="bold")  # fmt: skip
    box(ax, (0.2, 5.6), 3.6, 1.6, "requests\n(waiting)", color="#FFFFFF", size=9.5)
    box(ax, (5.0, 5.2), 5.6, 2.4, "Scheduler", color="#FBE5D6", size=11,
        weight="bold")  # fmt: skip
    box(ax, (12.4, 5.2), 6.0, 2.4, "ModelRunner", color="#DCE6F2", size=11,
        weight="bold")  # fmt: skip
    box(ax, (20.2, 5.2), 3.6, 2.4, "Sampler", color="#E4DFF0", size=11,
        weight="bold")  # fmt: skip
    box(ax, (24.4, 5.6), 1.5, 1.6, "tokens", color="#FFFFFF", size=8.5)
    box(ax, (5.0, 0.6), 13.4, 2.0, "", color="#DFF0D8")
    text(ax, (11.7, 2.05), "KVCacheManager (bookkeeping only, never a tensor)",
         size=10, weight="bold")  # fmt: skip
    text(ax, (11.7, 1.2), "blocks of b = 16 tokens · ref counts · prefix cache by "
         "chained hashes", size=8.5)  # fmt: skip
    arrow(ax, (3.8, 6.4), (5.0, 6.4))
    arrow(ax, (10.6, 6.4), (12.4, 6.4), label="plan", label_offset=(0, 0.15))
    arrow(ax, (18.4, 6.4), (20.2, 6.4), label="logits", label_offset=(0, 0.15))
    arrow(ax, (23.8, 6.4), (24.4, 6.4))
    arrow(ax, (7.8, 5.2), (7.8, 2.6), style="<|-|>", color=GOOD)
    text(ax, (8.0, 3.9), "which blocks?\nprefix hit?", size=8, ha="left", color=GOOD)
    arrow(ax, (15.4, 2.6), (15.4, 5.2), color=GOOD)
    text(ax, (15.6, 3.9), "block tables", size=8, ha="left", color=GOOD)
    notes = [
        (7.8, "token budget per step\ndecodes first, then\nprefill chunks"),
        (15.4, "flatten the batch:\nslot_mapping, block tables,\npaged attention"),
        (22.0, "greedy, top-k, top-p\none seed per request"),
    ]
    for x, note in notes:
        text(ax, (x, 8.4), note, size=8, color="#444")
    arrow(ax, (22.0, 5.2), (22.0, 4.2), color="#666", width=1.0)
    text(ax, (22.0, 3.7), "update: append the token,\nfree finished requests",
         size=8, color="#444")  # fmt: skip
    save(fig, NB, "engine_overview")


# --------------------------------------------------------------------- 2. batching is cheap
def decode_batching():
    # From solutions/16_mini_vllm.ipynb, the cell of Section 1 (decode_step_seconds).
    n = [1, 4, 16, 64]
    ms = [55.6, 60.3, 81.4, 165.7]
    tok_s = [18, 66, 197, 386]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), dpi=150)
    ax = axes[0]
    ax.plot(n, ms, "o-", color=QUERY, label="measured")
    ax.plot(n, [ms[0] * k for k in n], "--", color="#AAAAAA",
            label="n separate 1-request steps")  # fmt: skip
    for x, y in zip(n, ms):
        ax.annotate(f"{y:.0f} ms", (x, y), textcoords="offset points", xytext=(6, -12),
                    fontsize=8)  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 400)
    ax.set_xticks(n, [str(k) for k in n])
    ax.set_xlabel("decode requests in one step")
    ax.set_ylabel("time of one step (ms)")
    ax.set_title("64 requests cost 3 times one request, not 64 times", fontsize=10)
    ax.set_xlim(0.8, 90)
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    bars = ax.bar([str(k) for k in n], tok_s, color=OUTPUT, alpha=0.85)
    for bar, v in zip(bars, tok_s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 8, str(v), ha="center",
                fontsize=8)  # fmt: skip
    ax.set_xlabel("decode requests in one step")
    ax.set_ylabel("tokens / s")
    ax.set_title("so throughput grows about 21 times", fontsize=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A decode step reads all the weights once, however many requests "
                 "share it (SmolLM2-135M, CPU)", fontsize=10.5, y=1.03)  # fmt: skip
    fig.tight_layout()
    save(fig, NB, "decode_batching")


# --------------------------------------------------------------------- 3. static vs continuous
def batching_load():
    """The load of the 🔬 cell of Section 7: 24 prompt lengths and output lengths.

    The prompt lengths are the token counts of random_text(...) with the SmolLM2
    tokenizer (computed once in data/16_scratch). The output lengths are the
    same random.Random(0) draws as in the notebook.
    """
    prompt_lens = [35, 31, 24, 18, 24, 29, 25, 14, 9, 10, 29, 31,
                   29, 20, 19, 36, 13, 16, 42, 23, 41, 25, 19, 42]  # fmt: skip
    out_lens = [16, 4, 64, 16, 8, 8, 64, 16, 64, 4, 4, 4,
                64, 8, 16, 64, 64, 64, 8, 4, 4, 8, 16, 16]  # fmt: skip
    return prompt_lens, out_lens


def run_lifetimes(static):
    prompt_lens, out_lens = batching_load()
    engine = mv.EngineCore(
        mv.make_tiny_model(),
        mv.EngineConfig(num_blocks=128, max_num_batched_tokens=256, max_num_seqs=8,
                        static_batching=static),  # fmt: skip
    )
    reqs = [
        engine.add_request([5] * p, mv.SamplingParams(max_tokens=o, ignore_eos=True))
        for p, o in zip(prompt_lens, out_lens)
    ]
    first, last = {}, {}
    step = 0
    while engine.has_unfinished_requests():
        engine.step()
        for r in reqs:
            if r.num_computed_tokens > 0 and r.request_id not in first:
                first[r.request_id] = step
            if len(r.output_token_ids) == r.sampling_params.max_tokens:
                last.setdefault(r.request_id, step)
        step += 1
    return reqs, first, last, step


def batching_gantt():
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), dpi=150, sharex=True)
    for ax, static, name in [(axes[0], True, "static batching"),
                             (axes[1], False, "continuous batching")]:  # fmt: skip
        reqs, first, last, num_steps = run_lifetimes(static)
        # Checked against solutions/16_mini_vllm.ipynb: 192 and 88 steps.
        assert num_steps == (192 if static else 88), num_steps
        for i, r in enumerate(reqs):
            s, e = first[r.request_id], last[r.request_id]
            out = r.sampling_params.max_tokens
            color = HIGHLIGHT if out == 64 else QUERY
            ax.barh(i, e - s + 1, left=s, height=0.75, color=color, alpha=0.8)
        ax.set_ylim(23.8, -0.8)
        ax.set_yticks([0, 8, 16, 23], ["req 0", "req 8", "req 16", "req 23"])
        ax.set_title(f"{name}: {num_steps} steps", fontsize=10.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(150, 4, "a group waits for its\nlongest request (red: 64\n"
                 "output tokens)", fontsize=8.5, color=HIGHLIGHT)  # fmt: skip
    axes[1].text(100, 6, "a finished request leaves at once,\nand the next waiting "
                 "request takes\nits place in the next step", fontsize=8.5)  # fmt: skip
    axes[1].set_xlabel("engine step")
    fig.suptitle("The same 24 requests, at most 8 running: when each request runs",
                 fontsize=11, y=0.99)  # fmt: skip
    fig.tight_layout()
    save(fig, NB, "batching_gantt")


# --------------------------------------------------------------------- 4. fragmentation layout
def fragmentation_layout():
    lengths = [27, 9, 19]  # tokens of 3 requests (illustration)
    max_len, b, w = 40, 8, 0.36
    fig, ax = canvas(44, 11)
    text(ax, (22, 10.7), "The same 3 requests (27, 9, and 19 tokens) in a cache of 120 "
         "slots", size=12, weight="bold")  # fmt: skip
    text(ax, (0, 9.4), f"contiguous: reserve max_len = {max_len} slots for each "
         "request, in case it grows that long", size=10, ha="left")  # fmt: skip
    for r, n in enumerate(lengths):
        for s in range(max_len):
            color = REQ[r] if s < n else MASKED
            cell(ax, (r * max_len + s) * w, 7.6, color, w=w, h=1.2)
        text(ax, ((r + 0.5) * max_len * w, 7.1),
             f"request {r}: {n} used, {max_len - n} empty", size=8.5,
             color=REQ[r])  # fmt: skip
    text(ax, (0, 5.6), f"paged, b = {b}: each request takes one block at a time, "
         "from anywhere in the pool", size=10, ha="left")  # fmt: skip
    # the order in which the requests grow and take blocks
    order = [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (2, 2), (0, 3), (1, 1)]
    for k, (r, j) in enumerate(order):
        x0 = k * b * w
        used = min(b, lengths[r] - j * b)
        for s in range(b):
            cell(ax, x0 + s * w, 3.8, REQ[r] if s < used else MASKED, w=w, h=1.2)
        text(ax, (x0 + b * w / 2, 3.3), f"r{r}·{j}", size=7.5, color=REQ[r])
        ax.plot([x0, x0], [3.7, 5.1], color=TEXT, lw=0.8)
    for s in range(len(order) * b, 3 * max_len):
        cell(ax, s * w, 3.8, "#F2F2F2", w=w, h=1.2)
    text(ax, ((len(order) * b + 3 * max_len) / 2 * w, 3.3),
         "48 free slots: room for more requests", size=8.5, color=GOOD)  # fmt: skip
    text(ax, (22, 1.9), "Contiguous: 55 of 120 slots hold a token, and nothing is free. "
         "Paged: 55 of 72 taken slots hold a token.", size=9.5)  # fmt: skip
    text(
        ax,
        (22, 0.9),
        "Paging wastes only the empty end of each request's LAST "
        "block: at most b − 1 slots per request.",
        size=9.5,
        color=GOOD,
    )
    assert sum(lengths) == 55 and len(order) * b == 72
    for r, n in enumerate(lengths):
        assert sum(1 for rr, _ in order if rr == r) == math.ceil(n / b)
    save(fig, NB, "fragmentation_layout")


def fragmentation_measured():
    # From solutions/16_mini_vllm.ipynb, the 🔬 cell of Section 2 (500 random requests).
    names = ["contiguous\n2048", "paged\nb = 1", "paged\nb = 16", "paged\nb = 64",
             "paged\nb = 256"]  # fmt: skip
    used = [22.4, 100.0, 98.4, 93.3, 78.0]
    fit = [32, 142, 140, 133, 111]
    colors = [HIGHLIGHT, QUERY, GOOD, QUERY, QUERY]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), dpi=150)
    for ax, values, label, fmt in [
        (axes[0], used, "slots that hold a token (%)", "{:.1f}%"),
        (axes[1], fit, "requests that fit in 64k slots", "{}"),
    ]:
        bars = ax.bar(names, values, color=colors, alpha=0.85)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02, fmt.format(v),
                    ha="center", fontsize=8)  # fmt: skip
        ax.set_ylabel(label, fontsize=9)
        ax.set_ylim(0, max(values) * 1.15)
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Measured on 500 random requests: blocks of 16 keep 98% of the memory "
                 "useful, so 4 times more requests fit", fontsize=10.5,
                 y=1.03)  # fmt: skip
    fig.tight_layout()
    save(fig, NB, "fragmentation_measured")


# --------------------------------------------------------------------- 5. block table and slots
def block_table():
    b, M = 16, 10
    cw = 0.5  # width of one slot
    fig, ax = canvas(32, 14.5)
    text(ax, (16, 14.2), "The block table turns a position p into a slot: "
         "block_table[p // b] · b + p % b", size=12, weight="bold")  # fmt: skip
    x0, top = 18.0, 11.6
    text(ax, (x0 + b * cw / 2, top + 1.3), "physical cache: M = 10 blocks × b = 16",
         size=9.5, weight="bold")  # fmt: skip
    owners = {7: (0, 16), 2: (0, 2), 3: (1, 16), 9: (1, 5)}
    for blk in range(M):
        y = top - blk * 1.15
        text(ax, (x0 - 0.3, y + 0.45), f"block {blk}", size=8, ha="right")
        text(ax, (x0 + b * cw + 0.3, y + 0.45), f"slots {blk * b}–{blk * b + 15}",
             size=7.5, ha="left", color="#666")  # fmt: skip
        for s in range(b):
            color = MASKED
            if blk in owners:
                r, n = owners[blk]
                color = REQ[r] if s < n else "#F2F2F2"
            cell(ax, x0 + s * cw, y, color, w=cw, h=0.9)
    lx = 2.4
    for r, (name, tbl, n, y) in enumerate([("request A", [7, 2], 18, 11.4),
                                           ("request B", [3, 9], 21, 7.2)]):  # fmt: skip
        text(ax, (0.1, y + 1.4), f"{name}: {n} tokens, block table {tbl}", size=9.5,
             ha="left", color=REQ[r], weight="bold")  # fmt: skip
        for j in range(2):
            yy = y - j * 1.3
            text(ax, (0.1, yy + 0.45), f"logical {j}", size=7.5, ha="left")
            for s in range(b):
                p = j * b + s
                cell(ax, lx + s * cw, yy, REQ[r] if p < n else "#F2F2F2", w=cw, h=0.9)
            arrow(ax, (lx + b * cw + 0.2, yy + 0.45),
                  (x0 - 2.3, top - tbl[j] * 1.15 + 0.45), color=REQ[r],
                  width=1.1)  # fmt: skip
    rows = [(0, 7, 0, 112), (1, 7, 1, 113), (15, 7, 15, 127), (16, 2, 0, 32),
            (17, 2, 1, 33)]  # fmt: skip
    text(ax, (0.1, 3.6), "Worked example (the check of Exercise 1), request A:",
         size=8.5, ha="left")  # fmt: skip
    lines = "\n".join(f"p = {p:2d}: block_table[{p // b}] = {blk}, offset {off:2d}"
                      f" → slot {slot}" for p, blk, off, slot in rows)  # fmt: skip
    ax.text(0.1, 3.1, lines, ha="left", va="top", fontsize=8, family="monospace")
    text(
        ax,
        (16, 0.0),
        "Two requests never share a slot, because they own different "
        "blocks. A request needs a new block only every 16 tokens.",
        size=9,
    )
    save(fig, NB, "block_table")
    for p, blk, off, slot in rows:  # check the numbers of the figure
        assert [7, 2][p // b] == blk and p % b == off
        assert mv.slot_mapping_for([7, 2], [p], b) == [slot]


# --------------------------------------------------------------------- 6. paged gather
def ex2_example():
    """The requests of the check of Exercise 2 (block size 4, 40 blocks)."""
    bs = 4
    ctx, new = [3, 0, 9], [1, 5, 4]
    seq = [c + n for c, n in zip(ctx, new)]
    nblk = [math.ceil(s / bs) for s in seq]
    free = random.Random(1).sample(range(40), sum(nblk))
    tables = []
    for n in nblk:
        tables.append(free[:n])
        free = free[n:]
    return bs, ctx, new, seq, tables


def paged_gather():
    bs, ctx, new, seq, tables = ex2_example()
    mb = max(len(t) for t in tables)
    padded = [t + [0] * (mb - len(t)) for t in tables]
    fig, ax = canvas(31, 8.6)
    text(ax, (15.5, 8.3), "Step 1 of Exercise 2: k_cache[block_tables] fetches each "
         "request's blocks in order", size=11.5, weight="bold")  # fmt: skip
    vals = [[str(v) for v in row] for row in padded]
    colors = [[REQ[r] if j < len(tables[r]) else MASKED for j in range(mb)]
              for r in range(3)]  # fmt: skip
    matrix(ax, (0.8, 3.5), 3, mb, values=vals, cell_colors=colors,
           label="block_tables", shape="(R = 3, max_blocks = 4)")  # fmt: skip
    for r in range(3):
        text(ax, (0.6, 6.0 - r), f"r{r}", size=8, ha="right")
    text(ax, (2.8, 2.4), "gray: padding,\npoints to block 0", size=7.5,
         color="#666")  # fmt: skip
    arrow(ax, (5.3, 5.0), (7.3, 5.0), label="index, then\n.flatten(1, 2)",
          label_offset=(0, 0.2))  # fmt: skip
    S = mb * bs
    x0 = 8.0
    for r in range(3):
        y = 6.0 - r * 1.6
        text(ax, (x0 - 0.2, y + 0.5), f"r{r}", size=8, ha="right")
        for j in range(S):
            blk = padded[r][j // bs]
            in_cache = j < seq[r]
            color = REQ[r] if in_cache else MASKED
            if j // bs >= len(tables[r]):
                color = MASKED
            elif not in_cache:
                color = "#F2F2F2"
            cell(ax, x0 + j * 1.3, y, color, str(j), w=1.3, h=1.0, size=7.5)
            if j % bs == 0:
                text(ax, (x0 + (j + 2) * 1.3, y + 1.25), f"block {blk}", size=7,
                     color="#555")  # fmt: skip
                ax.plot([x0 + j * 1.3] * 2, [y - 0.1, y + 1.1], color=TEXT, lw=1)
        text(ax, (x0 + S * 1.3 + 0.3, y + 0.5), f"seq_len {seq[r]}", size=8,
             ha="left")  # fmt: skip
    text(ax, (x0 + S * 1.3 / 2, 1.3), "k: (R, S = max_blocks · b = 16, h_kv, d). "
         "The number in a cell is the position j: key j IS position j.",
         size=9)  # fmt: skip
    text(ax, (x0 + S * 1.3 / 2, 0.5), "Light cells: inside a block of the request, "
         "but not written yet. Gray: padding from block 0 (another request's keys).",
         size=8.5, color="#555")  # fmt: skip
    save(fig, NB, "paged_gather")


# --------------------------------------------------------------------- 7. ragged mask
def ragged_mask():
    bs, ctx, new, seq, tables = ex2_example()
    S, Lq = 16, 5
    qsl = [0, 1, 6, 10]
    fig, ax = canvas(40, 13)
    text(ax, (20, 12.7), "Steps 2 and 3: pad the flat queries to (R, max_query_len), "
         "then mask with  j ≤ p  and  j < seq_len", size=11.5,
         weight="bold")  # fmt: skip
    # flat batch
    text(ax, (0.2, 11.1), "flat q (N = 10)", size=9, ha="left")
    flat_pos = [p for c, s in zip(ctx, seq) for p in range(c, s)]
    for t in range(10):
        r = next(i for i in range(3) if qsl[i] <= t < qsl[i + 1])
        cell(ax, 5.0 + t * 1.1, 10.6, REQ[r], f"p{flat_pos[t]}", w=1.1, h=1.0,
             size=7.5)  # fmt: skip
    text(ax, (17.0, 11.1), "query_start_loc = [0, 1, 6, 10]", size=8.5, ha="left")
    for r in range(3):
        x0 = 0.8 + r * 13.2
        y0 = 2.4
        span = (
            f"positions {ctx[r]}–{seq[r] - 1}" if new[r] > 1 else f"position {ctx[r]}"
        )
        text(ax, (x0 + 6, 9.4), f"request {r}: {span}, seq_len {seq[r]}", size=9,
             color=REQ[r], weight="bold")  # fmt: skip
        cw = 0.72
        for i in range(Lq):
            real = i < new[r]
            p = ctx[r] + i if real else 0
            y = y0 + (Lq - 1 - i) * 1.25
            text(ax, (x0 + 0.9, y + 0.5), f"p={p}" if real else "pad", size=7.5,
                 ha="right", color=TEXT if real else "#999")  # fmt: skip
            for j in range(S):
                ok = j <= p and j < seq[r]
                color = (REQ[r] if real else "#BBBBBB") if ok else "#F2F2F2"
                cell(ax, x0 + 1.1 + j * cw, y, color, w=cw, h=1.0)
        for j in range(0, S, 4):
            text(ax, (x0 + 1.1 + (j + 0.5) * cw, y0 - 0.4), str(j), size=7,
                 color="#666")  # fmt: skip
        text(ax, (x0 + 1.1 + S * cw / 2, y0 - 1.1), "key position j", size=8,
             color="#666")  # fmt: skip
    text(ax, (20, 0.4), "Colored: the query may read the key. A padded row gets "
         "position 0, so it reads key 0 only (never an empty row, which would give "
         "NaN). It is dropped at the end.", size=8.5)  # fmt: skip
    save(fig, NB, "ragged_mask")


# --------------------------------------------------------------------- 8. flat batch (Ex 6)
def flat_batch():
    # From solutions/16_mini_vllm.ipynb, the printed step of the check of Exercise 6.
    positions = [3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    slots = [3, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
    owner = [0] + [1] * 11
    fig, ax = canvas(30, 10.5)
    text(ax, (15, 10.2), "Exercise 6: one step as ONE flat row of 12 tokens, no padding",
         size=12, weight="bold")  # fmt: skip
    x0, w = 6.0, 1.7
    rows = [("flat index t", list(range(12)), None),
            ("positions", positions, "own request"),
            ("slot_mapping", slots, "block_table[p // 16] · 16 + p % 16")]  # fmt: skip
    for k, (name, vals, _note) in enumerate(rows):
        y = 7.0 - k * 1.5
        text(ax, (x0 - 0.3, y + 0.5), name, size=9, ha="right")
        for t, v in enumerate(vals):
            color = REQ[owner[t]] if k > 0 else "#F2F2F2"
            cell(ax, x0 + t * w, y, color, v, w=w, h=1.0, size=8.5)
    text(ax, (x0 + 0.5 * w, 8.6), "request 0\ndecode", size=8.5, color=REQ[0])
    text(ax, (x0 + 6.5 * w, 8.6), "request 1: first 11 tokens of a 20-token prompt "
         "(a chunk)", size=8.5, color=REQ[1])  # fmt: skip
    # query_start_loc ticks
    for t, lab in [(0, "0"), (1, "1"), (12, "12")]:
        xx = x0 + t * w
        ax.plot([xx, xx], [3.4, 8.2], color=HIGHLIGHT, lw=1.2, ls="--")
        text(ax, (xx, 3.0), lab, size=9, color=HIGHLIGHT)
    text(ax, (x0 - 0.3, 3.0), "query_start_loc", size=9, ha="right", color=HIGHLIGHT)
    text(ax, (x0 + 0.5 * w, 1.8), "logits_indices = [0]\nsamples: p = 3 is its "
         "last token", size=8.5, color=GOOD)  # fmt: skip
    text(ax, (x0 + 9 * w, 1.8), "index 11 does NOT sample: positions 11–19 are not "
         "computed yet,\nso its logits predict a prompt token we already know",
         size=8.5, color="#555")  # fmt: skip
    text(ax, (15, 0.3), "block_tables = [[0], [1]]   seq_lens = [4, 11]   "
         "(tokens in the cache after this step)", size=9)  # fmt: skip
    save(fig, NB, "flat_batch")


# --------------------------------------------------------------------- 9. hash chain
def hash_chain():
    fig, ax = canvas(30, 11)
    text(ax, (15, 10.7), "Chained block hashes: H_j = sha256(H_{j−1}, tokens of block j, "
         "extra)", size=12, weight="bold")  # fmt: skip
    labels_a = ["system 0–15", "system 16–31", "question A", "A…"]
    labels_b = ["system 0–15", "system 16–31", "question B", "B…"]
    for row, (name, labels, y, color) in enumerate(
        [("request A", labels_a, 7.3, REQ[0]), ("request B", labels_b, 3.6, REQ[1])]
    ):
        text(ax, (0.2, y + 0.6), name, size=10, ha="left", color=color,
             weight="bold")  # fmt: skip
        for j, lab in enumerate(labels):
            x = 4.0 + j * 6.0
            full = j < 3
            fc = color if j >= 2 else "#7A7A7A"
            box(ax, (x, y), 4.6, 1.2, lab, color=fc if full else "#F2F2F2",
                edge=fc, size=8.5, text_color="white" if full else TEXT)  # fmt: skip
            if full:
                hcol = GOOD if j < 2 else HIGHLIGHT
                same = j < 2
                hname = f"H{j}" + ("" if same else (" (A)" if row == 0 else " (B)"))
                box(ax, (x + 0.8, y - 1.6), 3.0, 0.9, hname, color="#FFFFFF",
                    edge=hcol, size=9, text_color=hcol)  # fmt: skip
                arrow(ax, (x + 2.3, y), (x + 2.3, y - 0.7), width=1.0)
                if j > 0:
                    arrow(ax, (x - 2.2, y - 1.15), (x + 0.8, y - 1.15), color=hcol,
                          width=1.0)  # fmt: skip
            else:
                text(ax, (x + 2.3, y - 1.15), "partial: no hash", size=8,
                     color="#777")  # fmt: skip
        text(ax, (2.3, y - 1.15), "H₋₁ →", size=8.5, color="#555")
    text(ax, (15, 1.0), "Green: equal in A and B, so B reuses A's two blocks. Red: one "
         "new token changes the hash, and the chain carries that change to every "
         "later block.", size=9)  # fmt: skip
    text(ax, (15, 0.2), "The same 16 tokens after a different prefix get a different "
         "hash, which is right: their keys depend on everything before them.",
         size=9, color="#555")  # fmt: skip
    save(fig, NB, "hash_chain")


# --------------------------------------------------------------------- 10. longest prefix
def prefix_hit():
    fig, ax = canvas(30, 9.5)
    text(ax, (15, 9.2), "Exercise 4: walk the hashes in order and stop at the first miss",
         size=12, weight="bold")  # fmt: skip
    status = ["hit", "hit", "miss", "not looked up", "not looked up"]
    for j, st in enumerate(status):
        x = 2.5 + j * 4.2
        color = GOOD if st == "hit" else (HIGHLIGHT if st == "miss" else MASKED)
        box(ax, (x, 6.2), 3.4, 1.1, f"H{j}", color="#FFFFFF", edge=color, size=10,
            text_color=color)  # fmt: skip
        text(ax, (x + 1.7, 5.7), st, size=9, color=color)
    text(ax, (0.2, 6.75), "request", size=9, ha="left")
    text(ax, (11.0, 4.6), "After a miss, no later hash can match: H3 includes H2, "
         "which is not in the map. So the loop stops.", size=8.5)  # fmt: skip
    text(ax, (11.0, 3.9), "→ 2 cached blocks, 32 cached tokens", size=9, color=GOOD)
    # cap example
    text(ax, (0.2, 2.6), "The cap: keep ≥ 1 token to compute.   32-token prompt = "
         "2 full blocks, both cached:", size=9, ha="left")  # fmt: skip
    for s in range(32):
        color = GOOD if s < 16 else (QUERY if s < 31 else HIGHLIGHT)
        cell(ax, 0.5 + s * 0.8, 0.9, color, w=0.8, h=0.9)
    text(ax, (0.5 + 8 * 0.8, 0.45), "reused: (32 − 1) // 16 = 1 block", size=8.5,
         color=GOOD)  # fmt: skip
    text(ax, (0.5 + 24 * 0.8, 0.45), "computed again: 16 tokens", size=8.5,
         color=QUERY)  # fmt: skip
    text(ax, (27.6, 1.35), "← the last token:\nits logits give\nthe 1st output",
         size=8, ha="left", color=HIGHLIGHT)  # fmt: skip
    save(fig, NB, "prefix_hit")


# --------------------------------------------------------------------- 11. block lifecycle
def block_lifecycle():
    """Run the real KVCacheManager (6 blocks of 4 tokens) and draw its free queue."""
    kv = mv.KVCacheManager(num_blocks=6, block_size=4)
    snapshots = []

    def snap(label):
        pool = kv.block_pool
        queue = [blk.block_id for blk in pool.free_block_queue.values()]
        info = {blk.block_id: (blk.ref_cnt, blk.block_hash is not None)
                for blk in pool.blocks}  # fmt: skip
        snapshots.append((label, queue, info))

    shared = [11, 12, 13, 14, 15, 16, 17, 18]
    a = mv.Request("A", shared + [1, 2], block_size=4)  # 10 tokens: 3 blocks, 2 full
    b = mv.Request("B", shared + [3, 4, 5], block_size=4)  # 11 tokens
    snap("start: all 6 blocks free")
    kv.allocate_slots(a, a.num_tokens)
    snap("A allocates 3 blocks; its 2 full blocks get a hash")
    hit, n = kv.get_computed_blocks(b)
    kv.allocate_slots(b, b.num_tokens - n, hit)
    snap(f"B hits {len(hit)} cached blocks (ref 2 now) and allocates 1 more")
    kv.free(a)
    snap("A finishes: B still uses blocks 0 and 1, so only block 2 is freed")
    kv.free(b)
    snap("B finishes: its blocks go to the back, tail first (3, 1, 0)")
    c = mv.Request("C", [90] * 20, block_size=4)  # 3 blocks of new content
    kv.allocate_slots(c, c.num_tokens)
    snap("C takes 5 blocks from the front: the old prefix of block 1 is evicted")

    H = 3.6 + 1.7 * len(snapshots)
    fig, ax = canvas(38, H)
    text(ax, (19, H - 0.3), "The life of a block (the real KVCacheManager: 6 blocks of "
         "4 tokens)", size=12, weight="bold")  # fmt: skip
    text(ax, (19.6, H - 1.5), "free queue (front first: evicted first)", size=9,
         color="#555")  # fmt: skip
    text(ax, (33.0, H - 1.5), "in use (ref = requests using it)", size=9,
         color=QUERY)  # fmt: skip
    for k, (label, queue, info) in enumerate(snapshots):
        y = H - 2.9 - k * 1.7
        text(ax, (0.2, y + 0.45), label, size=8.5, ha="left")
        for i, bid in enumerate(queue):
            hashed = info[bid][1]
            cell(ax, 14.0 + i * 1.9, y, GOOD if hashed else "#BBBBBB",
                 f"{bid}" + ("#" if hashed else ""), w=1.8, h=0.9, size=9)  # fmt: skip
        used = sorted(bid for bid in info if bid not in queue)
        for i, bid in enumerate(used):
            ref, hashed = info[bid]
            cell(ax, 26.8 + i * 2.2, y, QUERY, f"{bid}{'#' if hashed else ''} r{ref}",
                 w=2.1, h=0.9, size=8)  # fmt: skip
    ax.plot([26.2, 26.2], [1.5, H - 1.2], color="#999", lw=0.8, ls=":")
    text(ax, (19, 0.9), "#: the block has a hash, so a new request with the same "
         "prefix can reuse it. A FREE block keeps its hash until it is reused.",
         size=8.5)  # fmt: skip
    text(ax, (19, 0.2), "Gray: free with no hash. 'r2': two running requests share "
         "the block.", size=8.5, color="#555")  # fmt: skip
    save(fig, NB, "block_lifecycle")
    return snapshots


# --------------------------------------------------------------------- 12. prefix cache measured
def prefix_cache_measured():
    # From solutions/16_mini_vllm.ipynb, the 🔬 cell "a shared system prompt is computed once".
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), dpi=150)
    names = ["no prefix cache", "prefix cache"]
    for ax, vals, label, fmt in [
        (
            axes[0],
            [1057, 161],
            "prompt tokens computed\n(7 requests, 1057 in all)",
            "{}",
        ),
        (axes[1], [2935, 716], "time for 7 requests (ms)", "{} ms"),
    ]:
        bars = ax.barh(names, vals, color=[HIGHLIGHT, GOOD], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2,
                    fmt.format(v), va="center", fontsize=8.5)  # fmt: skip
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_xlabel(label, fontsize=9)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Each request computes only its question and the partial last block: "
        "6.6× fewer tokens, 4.1× less time",
        fontsize=10,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "prefix_cache_measured")


# --------------------------------------------------------------------- 13. token budget
def scheduler_budget():
    fig, axes = plt.subplots(2, 1, figsize=(11, 3.8), dpi=150)
    cases = [
        (axes[0], 1024, [("4 decodes", 4, QUERY), ("prefill: all 700 prompt tokens",
                                                   700, KEY)]),
        (axes[1], 128, [("4 decodes", 4, QUERY), ("chunk: 124 tokens", 124, KEY)]),
    ]  # fmt: skip
    for ax, budget, parts in cases:
        left = 0
        for name, n, color in parts:
            ax.barh(0, n, left=left, color=color, alpha=0.85, height=0.6)
            if n > 50:
                ax.text(left + n / 2, 0, name, ha="center", va="center",
                        fontsize=8.5, color="white")  # fmt: skip
            else:
                ax.annotate(name, (left + n / 2, 0.3), xytext=(left + 30, 0.55),
                            fontsize=8, color=QUERY, va="bottom",
                            arrowprops=dict(arrowstyle="-", color=QUERY))  # fmt: skip
            left += n
        ax.barh(0, budget - left, left=left, color=MASKED, height=0.6, alpha=0.6)
        ax.axvline(budget, color=HIGHLIGHT, lw=1.5)
        ax.text(budget + 8, 0, f"budget {budget}", va="center", fontsize=8.5,
                color=HIGHLIGHT)  # fmt: skip
        ax.set_xlim(0, 1150)
        ax.set_ylim(-0.4, 0.95)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_title("The step after the 700-token prompt arrives. The running "
                      "decodes take the budget first; the prompt gets what is left",
                      fontsize=10)  # fmt: skip
    axes[1].set_xlabel("tokens in the step")
    fig.tight_layout()
    save(fig, NB, "scheduler_budget")


# --------------------------------------------------------------------- 14. chunked timeline
def chunk_steps(budget):
    engine = mv.EngineCore(
        mv.make_tiny_model(),
        mv.EngineConfig(num_blocks=128, max_num_batched_tokens=budget),
    )
    # The token counts of the notebook: 4 short prompts of 8 tokens, a 700-token prompt.
    for _ in range(4):
        engine.add_request([5] * 8, mv.SamplingParams(max_tokens=30, ignore_eos=True))
    for _ in range(5):
        engine.step()
    engine.add_request([7] * 700, mv.SamplingParams(max_tokens=4, ignore_eos=True))
    while engine.has_unfinished_requests():
        engine.step()
    return [(s.num_prefill_tokens, s.num_decode_tokens) for s in engine.stats]


def chunked_timeline():
    fig = plt.figure(figsize=(12, 4.6), dpi=150)
    grid = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], hspace=0.55, wspace=0.3)
    for row, (budget, name) in enumerate([(1024, "no chunks, budget 1024"),
                                          (128, "chunks, budget 128")]):  # fmt: skip
        ax = fig.add_subplot(grid[row, 0])
        steps = chunk_steps(budget)[:16]
        xs = range(len(steps))
        pre = [p for p, _ in steps]
        dec = [d for _, d in steps]
        ax.bar(xs, dec, color=QUERY, label="decode tokens")
        ax.bar(xs, pre, bottom=dec, color=KEY, label="prefill tokens")
        ax.set_yscale("log")
        ax.set_ylim(1, 3000)
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_ylabel("tokens (log)", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        if row == 0:
            ax.legend(fontsize=8, loc="upper right", ncols=2)
            ax.annotate("one 704-token step: every decode waits for it", (5.4, 700),
                        xytext=(6.5, 150), fontsize=8,
                        arrowprops=dict(arrowstyle="->"))  # fmt: skip
        else:
            ax.annotate("5 chunks of 124 + one of 80,\neach next to the 4 decodes",
                        (10.4, 84), xytext=(11, 250), fontsize=8,
                        arrowprops=dict(arrowstyle="->"))  # fmt: skip
            ax.set_xlabel("engine step (step 0: the 4 short prefills)")
    # Measured: solutions/16_mini_vllm.ipynb, the 🔬 cell of Section 5.
    ax = fig.add_subplot(grid[:, 1])
    labels = ["max ITL", "median ITL", "TTFT long"]
    no_chunk, chunk = [2447, 70, 2446], [653, 72, 2639]
    xs = range(3)
    ax.bar([x - 0.2 for x in xs], no_chunk, 0.4, color=HIGHLIGHT, label="budget 1024")
    ax.bar([x + 0.2 for x in xs], chunk, 0.4, color=GOOD, label="budget 128")
    for x, a, b in zip(xs, no_chunk, chunk):
        ax.text(x - 0.2, a + 40, str(a), ha="center", fontsize=7.5)
        ax.text(x + 0.2, b + 40, str(b), ha="center", fontsize=7.5)
    ax.set_xticks(list(xs), labels, fontsize=8.5)
    ax.set_ylabel("ms (measured, CPU)", fontsize=8.5)
    ax.set_title("the largest gap shrinks 3.7×,\nthe long prompt's TTFT grows 8%",
                 fontsize=9.5)  # fmt: skip
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Chunked prefill: a long prompt shares many steps instead of "
                 "freezing one", fontsize=11, y=1.0)  # fmt: skip
    save(fig, NB, "chunked_timeline")


# --------------------------------------------------------------------- 15. processes
def process_architecture():
    fig, ax = canvas(30, 11.5)
    text(ax, (15, 11.2), "vllm serve with one GPU: two processes, connected by ZMQ "
         "sockets", size=12, weight="bold")  # fmt: skip
    box(ax, (0.2, 4.9), 3.0, 1.4, "client", color="#FFFFFF", size=10)
    box(ax, (4.6, 1.4), 9.6, 8.8, "", color="#F4F7FB", edge=QUERY)
    text(ax, (9.4, 9.7), "API server process", size=10.5, weight="bold", color=QUERY)
    api = ["OpenAIServingCompletion\n.create_completion",
           "InputProcessor: tokenize", "AsyncLLM.generate →\nAsyncMPClient",
           "OutputProcessor:\ndetokenize, stop strings"]  # fmt: skip
    for i, lab in enumerate(api):
        box(ax, (5.2, 7.7 - i * 1.95), 8.4, 1.5, lab, color="#DCE6F2", size=8.5)
    box(ax, (17.2, 1.4), 12.6, 8.8, "", color="#FBF5F0", edge=KEY)
    text(ax, (23.5, 9.7), "engine core process", size=10.5, weight="bold", color=KEY)
    core = [("input thread: socket → input_queue", 7.7),
            ("main thread: run_busy_loop()\nschedule → execute → update", 5.75),
            ("output thread: output_queue → socket", 3.8)]  # fmt: skip
    for lab, y in core:
        box(ax, (17.8, y), 7.4, 1.5, lab, color="#FBE5D6", size=8.5)
    box(ax, (25.8, 4.6), 3.6, 3.3, "Worker →\nGPUModelRunner\n→ GPU",
        color="#EAD9C6", size=8.5)  # fmt: skip
    arrow(ax, (25.2, 6.5), (25.8, 6.5), color=WEIGHT)
    text(ax, (23.5, 2.4), "1 engine core per data-parallel rank;\nthe 'uni' executor "
         "runs the worker in this process", size=7.5, color="#555")  # fmt: skip
    arrow(ax, (3.2, 5.9), (5.2, 8.4))
    text(ax, (3.0, 7.6), "HTTP POST", size=8)
    arrow(ax, (5.2, 2.6), (3.2, 5.1))
    text(ax, (3.0, 3.3), "stream", size=8)
    arrow(ax, (13.6, 4.85), (17.8, 8.4), color=KEY)
    text(ax, (15.5, 8.7), "ADD request\n(msgpack)", size=8, color=KEY)
    arrow(ax, (17.8, 4.5), (13.6, 2.4), color=KEY)
    text(ax, (15.7, 2.3), "Engine\nCoreOutputs", size=8, color=KEY)
    text(ax, (15, 0.6), "Python work (HTTP, tokenize, detokenize) runs in its own "
         "process, so it never delays the busy loop that keeps the GPU busy.",
         size=9)  # fmt: skip
    save(fig, NB, "process_architecture")


if __name__ == "__main__":
    engine_overview()
    decode_batching()
    batching_gantt()
    fragmentation_layout()
    fragmentation_measured()
    block_table()
    paged_gather()
    ragged_mask()
    flat_batch()
    hash_chain()
    prefix_hit()
    for label, queue, _ in block_lifecycle():
        print(f"{label:70s} free queue {queue}")
    prefix_cache_measured()
    scheduler_budget()
    chunked_timeline()
    process_architecture()
    print("saved the figures of notebook 16")
