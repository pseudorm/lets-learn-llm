"""Figures of notebook 21 (SFT and LoRA). Run: .venv/bin/python figures/fig_21.py"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llmlab import lora as ref  # noqa: E402

NB = "21"
GREEN = "#2E7D32"
GRAY = "#555555"

# The tokens of the example conversation of the notebook, rendered with the
# SmolLM2-Instruct template and tokenized part by part (header, body, newline), as in
# Exercise 2a. From itok.encode(part, add_special_tokens=False).
SYSTEM_TOKENS = 21  # 3 header + 17 body + 1 newline
CONVERSATION = [
    # (token text, id, role, part)
    ("<|im_start|>", 1, "user", "header"),
    ("user", 4093, "user", "header"),
    ("\\n", 198, "user", "header"),
    ("What", 1780, "user", "body"),
    (" is", 314, "user", "body"),
    (" ", 216, "user", "body"),
    ("2", 34, "user", "body"),
    (" +", 1232, "user", "body"),
    (" ", 216, "user", "body"),
    ("2", 34, "user", "body"),
    ("?", 47, "user", "body"),
    ("<|im_end|>", 2, "user", "body"),
    ("\\n", 198, "user", "newline"),
    ("<|im_start|>", 1, "assistant", "header"),
    ("ass", 520, "assistant", "header"),
    ("istant", 9531, "assistant", "header"),
    ("\\n", 198, "assistant", "header"),
    ("4", 36, "assistant", "body"),
    ("<|im_end|>", 2, "assistant", "body"),
    ("\\n", 198, "assistant", "newline"),
]
ROLE_COLORS = {"system": "#8C8C8C", "user": QUERY, "assistant": VALUE}


# --------------------------------------------------------------------- 1. chat template
def chat_template():
    """Messages -> ChatML text -> one token sequence, with the special tokens marked."""
    fig, ax = canvas(26, 9.6)
    text(
        ax,
        (13, 9.3),
        "A chat template turns a list of messages into ONE token sequence",
        size=12,
        weight="bold",
    )
    # left: the messages
    messages = [
        ("system", "(added: the default system message)"),
        ("user", '"What is 2 + 2?"'),
        ("assistant", '"4"'),
    ]
    text(ax, (3.2, 8.2), "the messages (a list of dicts)", size=9.5, color=GRAY)
    for i, (role, content) in enumerate(messages):
        y = 6.6 - i * 1.5
        box(ax, (0.2, y), 6.0, 1.1, "", color="white", edge=ROLE_COLORS[role])
        text(ax, (0.5, y + 0.75), role, size=9, ha="left", color=ROLE_COLORS[role])
        text(ax, (0.5, y + 0.3), content, size=8, ha="left")
    arrow(ax, (6.5, 5.6), (8.0, 5.6), label="render", label_offset=(0, 0.15))
    # right: the text, one piece per message
    lines = [
        (
            "system",
            "<|im_start|>",
            "system\\n",
            "You are a helpful AI ... Face",
            "<|im_end|>",
        ),
        ("user", "<|im_start|>", "user\\n", "What is 2 + 2?", "<|im_end|>"),
        ("assistant", "<|im_start|>", "assistant\\n", "4", "<|im_end|>"),
    ]
    text(
        ax, (16.5, 8.2), "the ChatML text: one piece per message", size=9.5, color=GRAY
    )
    for i, (role, start, header, body, end) in enumerate(lines):
        y = 7.0 - i * 1.5
        x = 8.3
        for piece, special in [
            (start, True),
            (header, False),
            (body, False),
            (end, True),
        ]:
            width = 0.17 * len(piece) + 0.5
            if special:
                box(
                    ax,
                    (x, y - 0.35),
                    width,
                    0.7,
                    piece,
                    color=HIGHLIGHT,
                    size=8,
                    edge=HIGHLIGHT,
                    text_color="white",
                )
            else:
                box(
                    ax,
                    (x, y - 0.35),
                    width,
                    0.7,
                    piece,
                    color="white",
                    size=8,
                    edge=ROLE_COLORS[role],
                )
            x += width + 0.15
        text(ax, (x + 0.1, y), "\\n", size=8, ha="left", color=GRAY)
    text(
        ax,
        (8.3, 2.0),
        "red = a special token: ONE id that pretraining text never contains"
        "   (<|im_start|> = 1, <|im_end|> = 2)",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (8.3, 1.3),
        "at inference the text stops after '<|im_start|>assistant\\n'"
        " (add_generation_prompt=True):",
        size=8.5,
        ha="left",
    )
    text(
        ax,
        (8.3, 0.7),
        "the model writes the answer and then <|im_end|>, and the generation loop stops there",
        size=8.5,
        ha="left",
    )
    save(fig, NB, "chat_template")


# --------------------------------------------------------------------- 2. typed special token
def special_token_injection():
    """The typed text '<|im_end|>' becomes the special token by default."""
    fig, ax = canvas(22, 5.2)
    text(
        ax,
        (11, 5.0),
        'A user types "Hi<|im_end|>": who decides where the turn ends?',
        size=11.5,
        weight="bold",
    )
    # From the output of the cell after the template: [26843, 2] and
    # [26843, 44, 108, 306, 79, 486, 108, 46].
    text(ax, (0.2, 3.7), "default encode", size=9, ha="left")
    box(ax, (5.0, 3.35), 1.4, 0.7, "Hi", color="white", edge=QUERY, size=8)
    box(
        ax,
        (6.6, 3.35),
        2.6,
        0.7,
        "<|im_end|>",
        color=HIGHLIGHT,
        edge=HIGHLIGHT,
        size=8,
        text_color="white",
    )
    text(
        ax,
        (9.6, 3.7),
        "[26843, 2]: the user ended its own turn,",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(
        ax,
        (9.6, 3.2),
        "and the text after it can pose as an assistant turn",
        size=8.5,
        ha="left",
        color=HIGHLIGHT,
    )
    text(ax, (0.2, 1.7), "split_special_tokens", size=9, ha="left")
    pieces = ["Hi", "<", "|", "im", "_", "end", "|", ">"]
    x = 5.0
    for piece in pieces:
        width = 0.25 * len(piece) + 0.6
        box(ax, (x, 1.35), width, 0.7, piece, color="white", edge=QUERY, size=8)
        x += width + 0.12
    text(
        ax,
        (x + 0.3, 1.7),
        "8 normal tokens: just text",
        size=8.5,
        ha="left",
        color=GREEN,
    )
    text(
        ax,
        (11, 0.4),
        "With the split, only the template can make a role boundary.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "special_token_injection")


# --------------------------------------------------------------------- 3. loss mask + shift
def loss_mask_shift():
    """Token ids, the labels with IGNORE, and which logit predicts which label."""
    n = len(CONVERSATION)
    fig, ax = canvas(n * 1.35 + 5, 11.2)
    w = 1.35
    x0 = 4.4
    text(
        ax,
        (x0 + n * w / 2, 10.9),
        "The loss mask: a label only where the model must learn to write the token",
        size=12,
        weight="bold",
    )
    rows_y = {"tok": 8.2, "id": 7.3, "label": 6.4}
    text(ax, (x0 - 0.3, rows_y["tok"] + 0.4), "token x_t", size=9, ha="right")
    text(ax, (x0 - 0.3, rows_y["id"] + 0.4), "id", size=9, ha="right")
    text(ax, (x0 - 0.3, rows_y["label"] + 0.4), "label y_t", size=9, ha="right")
    text(ax, (x0 - 0.3, 9.6), "position t", size=8, ha="right", color=GRAY)
    text(
        ax,
        (x0 - 0.3, 5.0),
        f"(the system turn, positions 0 to {SYSTEM_TOKENS - 1},"
        "\nis before this: all labels -100)",
        size=7.5,
        ha="right",
        color=GRAY,
    )
    for i, (tok_text, tok_id, role, part) in enumerate(CONVERSATION):
        t = SYSTEM_TOKENS + i
        x = x0 + i * w
        trained = role == "assistant" and part == "body"
        special = tok_text.startswith("<|")
        face = HIGHLIGHT if special else ROLE_COLORS[role]
        ax.add_patch(
            plt.Rectangle((x, rows_y["tok"]), w - 0.08, 0.8, color=face, alpha=0.85)
        )
        label = tok_text.replace("<|im_start|>", "<s>").replace("<|im_end|>", "<e>")
        label = label.replace(" ", "␣")
        text(ax, (x + w / 2, rows_y["tok"] + 0.4), label, size=7.5, color="white")
        text(ax, (x + w / 2, rows_y["id"] + 0.4), str(tok_id), size=7.5)
        ax.add_patch(
            plt.Rectangle(
                (x, rows_y["label"]),
                w - 0.08,
                0.8,
                color=VALUE if trained else MASKED,
                alpha=0.85,
            )
        )
        text(
            ax,
            (x + w / 2, rows_y["label"] + 0.4),
            str(tok_id) if trained else "-100",
            size=7.5,
            color="white" if trained else GRAY,
        )
        text(ax, (x + w / 2, 9.6), str(t), size=7, color=GRAY)
    # part braces
    spans = [
        (0, 2, "header"),
        (3, 11, "body"),
        (12, 12, "\\n"),
        (13, 16, "header"),
        (17, 18, "body"),
        (19, 19, "\\n"),
    ]
    for a, b, name in spans:
        xa, xb = x0 + a * w, x0 + (b + 1) * w - 0.08
        ax.plot([xa, xa, xb, xb], [6.25, 6.1, 6.1, 6.25], color=GRAY, linewidth=0.8)
        text(ax, ((xa + xb) / 2, 5.95), name, size=7.5, color=GRAY, va="top")
    text(ax, (x0 + 6 * w, 10.2), "user turn", size=9, color=QUERY, weight="bold")
    text(
        ax, (x0 + 16.5 * w, 10.2), "assistant turn", size=9, color=VALUE, weight="bold"
    )
    # the shift
    text(ax, (x0 - 0.3, 3.9), "logits[t]", size=9, ha="right")
    text(ax, (x0 - 0.3, 3.4), "predicts", size=8, ha="right", color=GRAY)
    text(ax, (x0 - 0.3, 2.9), "labels[t + 1]", size=9, ha="right")
    for i in range(n - 1):
        x = x0 + i * w
        trained_next = (
            CONVERSATION[i + 1][2] == "assistant" and CONVERSATION[i + 1][3] == "body"
        )
        color = OUTPUT if trained_next else MASKED
        ax.add_patch(plt.Rectangle((x, 3.6), w - 0.08, 0.6, color=color, alpha=0.85))
        arrow(
            ax,
            (x + w / 2, 3.6),
            (x + w * 1.5, 2.95),
            color=HIGHLIGHT if trained_next else "#BBBBBB",
            width=1.6 if trained_next else 0.7,
        )
    for i in range(n):
        x = x0 + i * w
        trained = CONVERSATION[i][2] == "assistant" and CONVERSATION[i][3] == "body"
        ax.add_patch(
            plt.Rectangle(
                (x, 2.3), w - 0.08, 0.6, color=VALUE if trained else MASKED, alpha=0.85
            )
        )
    text(
        ax,
        (x0, 1.4),
        "Only 2 predictions enter the loss here: the '\\n' after the header predicts '4',"
        " and '4' predicts <|im_end|>.",
        size=9,
        ha="left",
    )
    text(
        ax,
        (x0, 0.7),
        "Training on <|im_end|> is how the model learns to stop."
        "  The last logit predicts nothing, so it is dropped (logits[:, :-1]).",
        size=9,
        ha="left",
    )
    text(
        ax,
        (x0, 0.0),
        "<s> = <|im_start|>,  <e> = <|im_end|>  (red: special tokens),  ␣ = a space",
        size=8,
        ha="left",
        color=GRAY,
    )
    save(fig, NB, "loss_mask_shift")


# --------------------------------------------------------------------- 4. prompt vs answer loss
def prompt_share_of_loss():
    """Tokens and summed NLL of the prompt and the answer, from the 🔬 cell of Section 2."""
    # From the solution outputs of the 🔬 cell: (mean NLL in nats, number of tokens).
    parts = {"assistant tokens": (2.04, 1624), "prompt tokens": (4.15, 1818)}
    tokens = {k: v[1] for k, v in parts.items()}
    total_nll = {k: v[0] * v[1] for k, v in parts.items()}
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), dpi=150)
    colors = [VALUE, QUERY]
    for ax, data, name in [
        (axes[0], tokens, "number of tokens"),
        (axes[1], total_nll, "summed loss (nats) = tokens × mean NLL"),
    ]:
        total = sum(data.values())
        left = 0
        for (label, value), color in zip(data.items(), colors):
            ax.barh(0, value, left=left, color=color, alpha=0.85)
            ax.text(
                left + value / 2,
                0,
                f"{label}\n{value:,.0f} ({value / total:.0%})",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
            left += value
        ax.set_xlim(0, total)
        ax.set_yticks([])
        ax.set_title(name, fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "24 first exchanges, base model: the prompt is half the tokens, "
        "but 70% of an unmasked loss",
        fontsize=11,
        y=1.04,
    )
    fig.tight_layout()
    save(fig, NB, "prompt_share_of_loss")


# --------------------------------------------------------------------- 5. n-gram coverage
def ngram_coverage_trace():
    """The 10-word example of the check of Exercise 3, with n = 8."""
    test_words = list("abcdefghij")
    train_words = ["x", *"abcdefgh", "y"]
    n = 8
    train_ngrams = {
        tuple(train_words[i : i + n]) for i in range(len(train_words) - n + 1)
    }
    covered = [False] * len(test_words)
    matches = []
    for start in range(len(test_words) - n + 1):
        hit = tuple(test_words[start : start + n]) in train_ngrams
        matches.append(hit)
        if hit:
            covered[start : start + n] = [True] * n
    coverage = sum(covered) / len(test_words)
    assert (
        abs(
            coverage
            - ref.ngram_coverage(" ".join(test_words), " ".join(train_words), n)
        )
        < 1e-9
    )
    fig, ax = canvas(17, 9.0)
    text(
        ax,
        (8.5, 8.8),
        "8-gram coverage: mark every test word inside a shared 8-gram",
        size=11.5,
        weight="bold",
    )
    text(ax, (3.3, 7.4), "train text", size=9, ha="right")
    matrix(ax, (3.6, 7.0), 1, 10, values=[train_words], color=WEIGHT)
    text(ax, (14.2, 7.5), "set of its 8-grams:", size=8, ha="left", color=GRAY)
    text(ax, (14.2, 7.05), "3 tuples", size=8, ha="left", color=GRAY)
    for k, hit in enumerate(matches):
        y = 5.6 - k * 0.9
        text(ax, (3.3, y + 0.35), f"test 8-gram at {k}", size=8.5, ha="right")
        cells = [[MASKED] * 10]
        for j in range(k, k + n):
            cells[0][j] = VALUE if hit else HIGHLIGHT
        matrix(
            ax,
            (3.6, y),
            1,
            10,
            values=[test_words],
            cell_colors=cells,
            alpha=0.8,
            fontsize=8,
        )
        text(
            ax,
            (14.2, y + 0.45),
            "in the set ✓" if hit else "not in the set ✗",
            size=8.5,
            ha="left",
            color=GREEN if hit else HIGHLIGHT,
        )
    y = 2.0
    text(ax, (3.3, y + 0.5), "flags", size=9, ha="right", weight="bold")
    matrix(
        ax,
        (3.6, y),
        1,
        10,
        values=[["1" if c else "0" for c in covered]],
        cell_colors=[[VALUE if c else MASKED for c in covered]],
    )
    text(
        ax,
        (14.2, y + 0.5),
        f"coverage = {sum(covered)}/10 = {coverage:.1f}",
        size=9.5,
        ha="left",
        weight="bold",
    )
    text(
        ax,
        (8.6, 0.9),
        "A word in two matching 8-grams is flagged once, so it counts once."
        "  Coverage > 0.5 = contaminated (Tülu 3).",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "ngram_coverage_trace")


# --------------------------------------------------------------------- 6. training memory
def memory_budget():
    """Bytes for weights vs gradients + optimizer: full, LoRA, QLoRA (ref.memory_gb)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), dpi=150)
    for ax, (name, n_params) in zip(axes, [("Llama 7B", 7e9), ("Llama 65B", 65e9)]):
        methods = ["full", "lora", "qlora"]
        weights = [ref.memory_gb(n_params, m)["weights"] for m in methods]
        rest = [ref.memory_gb(n_params, m)["grads+optimizer"] for m in methods]
        ax.barh(
            methods, weights, color=WEIGHT, alpha=0.85, label="frozen/stored weights"
        )
        ax.barh(
            methods,
            rest,
            left=weights,
            color=KEY,
            alpha=0.85,
            label="gradients + Adam state + fp32 copy",
        )
        for i, (a, b) in enumerate(zip(weights, rest)):
            ax.text(a + b, i, f"  {a + b:,.1f} GB", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, (weights[0] + rest[0]) * 1.3)
        ax.axvline(
            48, color=HIGHLIGHT, linestyle="--", linewidth=1, label="one 48 GB GPU"
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("GB, no activations")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "LoRA removes the optimizer cost; QLoRA also shrinks the weights to 4 bits",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "memory_budget")


# --------------------------------------------------------------------- 7. LoRA shapes
def lora_shapes():
    """W0 (d_out, d_in) next to B (d_out, r) @ A (r, d_in): the same shape, far fewer numbers."""
    d_out, d_in, r = 6, 8, 2
    fig, ax = canvas(34, 11)
    text(
        ax,
        (17, 10.8),
        "LoRA: keep W0 frozen, and learn the update as a product of two thin "
        "matrices",
        size=12,
        weight="bold",
    )
    text(
        ax,
        (17, 10.0),
        f"(drawn with d_out = {d_out}, d_in = {d_in}, r = {r})",
        size=9,
        color=GRAY,
    )
    y = 2.0
    matrix(
        ax,
        (0.5, y),
        d_out,
        d_in,
        color=WEIGHT,
        label="W0 (frozen)",
        shape="(d_out, d_in)",
        alpha=0.45,
    )
    symbol(ax, (9.5, y + 3), "+")
    matrix(
        ax,
        (10.5, y),
        d_out,
        d_in,
        color=OUTPUT,
        label="ΔW = s·B A",
        shape="(d_out, d_in), rank ≤ r",
        alpha=0.5,
    )
    symbol(ax, (19.5, y + 3), "=")
    text(ax, (20.5, y + 3), "s ·", size=13)
    matrix(ax, (21.4, y), d_out, r, color=VALUE, label="B", shape="(d_out, r)")
    symbol(ax, (24.0, y + 3), "@")
    matrix(
        ax, (24.6, y + d_out - r), r, d_in, color=QUERY, label="A", shape="(r, d_in)"
    )
    text(ax, (30.0, y + 1.4), "B starts at 0", size=9, color=VALUE)
    text(ax, (30.0, y + 0.8), "A starts random", size=9, color=QUERY)
    text(ax, (30.0, y + 0.2), "s = α / r", size=9)
    text(
        ax,
        (17, 0.4),
        "Trainable numbers: r·(d_in + d_out) instead of d_in·d_out."
        "   SmolLM2 q_proj (576 × 576), r = 8:  8·(576 + 576) = 9,216  instead of  331,776.",
        size=9.5,
    )
    save(fig, NB, "lora_shapes")


# --------------------------------------------------------------------- 8. LoRA forward order
def lora_flow():
    """The forward pass with shapes: x goes through W0 and through the r-wide bottleneck."""
    fig, ax = canvas(26, 8.4)
    text(
        ax,
        (13, 8.2),
        "The LoRA forward pass: a side path through an r-wide bottleneck",
        size=12,
        weight="bold",
    )
    box(ax, (0.3, 3.3), 3.0, 1.4, "x\n(..., d_in)", color="#E8EEF7", edge=QUERY, size=9)
    box(
        ax,
        (7.0, 5.6),
        5.0,
        1.4,
        "base(x) = x W0ᵀ + b\n(..., d_out)",
        color="#EFE9E3",
        edge=WEIGHT,
        size=9,
    )
    box(
        ax,
        (5.0, 1.0),
        4.2,
        1.4,
        "x @ Aᵀ\n(..., r)",
        color="#E8EEF7",
        edge=QUERY,
        size=9,
    )
    box(
        ax,
        (11.0, 1.0),
        4.2,
        1.4,
        "… @ Bᵀ\n(..., d_out)",
        color="#E6F2E9",
        edge=VALUE,
        size=9,
    )
    box(ax, (16.6, 1.0), 2.4, 1.4, "× s", color="white", edge=TEXT, size=10)
    box(ax, (20.0, 3.3), 1.4, 1.4, "+", color="white", edge=TEXT, size=14)
    box(
        ax,
        (23.0, 3.3),
        2.8,
        1.4,
        "h\n(..., d_out)",
        color="#EEEAF6",
        edge=OUTPUT,
        size=9,
    )
    arrow(ax, (3.3, 4.3), (7.0, 6.2))
    arrow(ax, (3.3, 3.7), (5.0, 1.8))
    arrow(ax, (9.2, 1.7), (11.0, 1.7))
    arrow(ax, (15.2, 1.7), (16.6, 1.7))
    arrow(ax, (19.0, 1.9), (20.3, 3.3))
    arrow(ax, (12.0, 6.3), (20.3, 4.7))
    arrow(ax, (21.4, 4.0), (23.0, 4.0))
    text(ax, (10.1, 2.9), "only r numbers per token", size=8.5, color=HIGHLIGHT)
    text(ax, (16.0, 6.6), "frozen: no gradient for W0", size=8.5, color=WEIGHT)
    text(
        ax,
        (13, 0.2),
        "Extra work per token ≈ r·(d_in + d_out) multiply-adds. Forming B A first would build a "
        "full (d_out, d_in) matrix every call.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "lora_flow")


# --------------------------------------------------------------------- 9. merge
def lora_merge():
    """W0 + s·B A with small numbers: after the merge one matmul gives the same h."""
    W0 = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])
    B = np.array([[1.0], [2.0]])
    A = np.array([[0.5, -1.0, 0.0]])
    s = 2.0
    delta = s * B @ A
    merged = W0 + delta
    x = np.array([1.0, 2.0, 1.0])
    h_two_paths = W0 @ x + s * B @ (A @ x)
    h_merged = merged @ x
    assert np.allclose(h_two_paths, h_merged)

    def fmt(v):
        return "(" + ", ".join(f"{a:g}" for a in v) + ")"

    fig, ax = canvas(27, 8.2)
    text(
        ax,
        (13.5, 8.0),
        "Merge: add s·B A into W0 once, then the layer is a plain nn.Linear",
        size=12,
        weight="bold",
    )
    y = 3.4
    matrix(
        ax, (0.5, y), 2, 3, values=W0.tolist(), color=WEIGHT, label="W0", shape="(2, 3)"
    )
    symbol(ax, (4.3, y + 1), "+")
    text(ax, (5.3, y + 1), "s ·", size=12)
    matrix(
        ax, (6.2, y), 2, 1, values=B.tolist(), color=VALUE, label="B", shape="(2, 1)"
    )
    matrix(
        ax,
        (7.6, y + 1),
        1,
        3,
        values=A.tolist(),
        color=QUERY,
        label="A",
        shape="(1, 3)",
    )
    symbol(ax, (11.4, y + 1), "=")
    matrix(ax, (12.2, y), 2, 3, values=W0.tolist(), color=WEIGHT, shape="W0")
    symbol(ax, (15.7, y + 1), "+")
    matrix(
        ax,
        (16.4, y),
        2,
        3,
        values=delta.tolist(),
        color=OUTPUT,
        label="ΔW (s = 2)",
        shape="(2, 3)",
    )
    symbol(ax, (20.1, y + 1), "=")
    matrix(
        ax,
        (20.8, y),
        2,
        3,
        values=merged.tolist(),
        color=OUTPUT,
        label="W merged",
        shape="(2, 3)",
    )
    text(
        ax,
        (0.5, 1.6),
        f"x = (1, 2, 1):  two paths  W0 x + s·B(A x) = {fmt(h_two_paths)}"
        f"   merged  W x = {fmt(h_merged)}  — the same h.",
        size=9.5,
        ha="left",
    )
    text(
        ax,
        (0.5, 0.8),
        "Unmerge subtracts the same ΔW and gives W0 back (to float rounding),"
        " so one base can carry many adapters.",
        size=9.5,
        ha="left",
        color=GRAY,
    )
    save(fig, NB, "lora_merge")


# --------------------------------------------------------------------- 10. init experiment
def _toy_train(init, steps=150):
    """The toy_train of the 🔬 cell of Section 4, with ref.LoRALinear (the same init order)."""
    torch.manual_seed(0)
    linear = nn.Linear(32, 32)
    rank4_change = 0.3 * torch.randn(32, 4) @ torch.randn(4, 32) / 2
    target_weight = linear.weight.detach() + rank4_change
    layer = ref.LoRALinear(linear, r=4, alpha=4)
    with torch.no_grad():
        if init == "A=0, B=0":
            layer.A.zero_()
        if init == "both random":
            layer.B.normal_(std=0.1)
    optimizer = torch.optim.Adam([layer.A, layer.B], lr=1e-2)
    inputs = torch.randn(256, 32)
    targets = inputs @ target_weight.T + linear.bias.detach()
    losses = []
    for _ in range(steps):
        loss = F.mse_loss(layer(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def lora_init():
    """Toy losses for the three inits, and the step-0 perplexity of the real model."""
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.2), dpi=150, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    ax = axes[0]
    styles = {
        "A random, B=0": (VALUE, "-"),
        "A=0, B=0": (HIGHLIGHT, "--"),
        "both random": (KEY, ":"),
    }
    for init, (color, line) in styles.items():
        losses = _toy_train(init)
        print(f"  {init}: {losses[0]:.4f} -> {losses[-1]:.5f}")
        ax.plot(losses, color=color, linestyle=line, linewidth=1.8, label=init)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE loss (log)")
    ax.set_title("toy layer: A = B = 0 stays flat forever", fontsize=10)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    # From the solution outputs of the same cell: answer perplexity at step 0.
    names = ["no LoRA", "A random,\nB = 0", "both\nrandom"]
    values = [8.23, 8.23, 20.28]
    bars = ax.bar(names, values, color=[WEIGHT, VALUE, KEY], alpha=0.85)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.4,
            f"{v:.2f}",
            ha="center",
            fontsize=9,
        )
    ax.set_ylim(0, 24)
    ax.set_ylabel("answer perplexity")
    ax.set_title("SmolLM2-135M at step 0 (r = 16)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "B = 0 starts exactly at the pretrained model; a random B starts from "
        "damage",
        fontsize=11,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "lora_init")


# --------------------------------------------------------------------- 11. spectrum of ΔW
def _weights(repo):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(repo, "model.safetensors", local_files_only=True)
    return load_file(path)


def delta_energy():
    """Energy of the real SFT update in its top 8 / 32 singular values, against noise."""
    # From the solution outputs of the 🔬 cell "the real SFT update of SmolLM2 is low-rank".
    layers = [
        ("layer 0 q_proj\n(576, 576)", (0.64, 0.89), (0.05, 0.19)),
        ("layer 15 v_proj\n(192, 576)", (0.22, 0.49), (0.09, 0.33)),
        ("layer 15 down_proj\n(576, 1536)", (0.07, 0.21), (0.03, 0.13)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), dpi=150, sharey=True)
    for ax, (name, real, rand) in zip(axes, layers):
        x = np.arange(2)
        bars_real = ax.bar(
            x - 0.2,
            real,
            0.38,
            color=OUTPUT,
            alpha=0.85,
            label="real ΔW (instruct − base)",
        )
        bars_rand = ax.bar(
            x + 0.2, rand, 0.38, color=MASKED, label="random, same shape"
        )
        for bar in [*bars_real, *bars_rand]:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.02,
                f"{v:.2f}",
                ha="center",
                fontsize=8,
            )
        ax.set_xticks(x, ["top 8", "top 32"])
        ax.set_ylim(0, 1.05)
        ax.set_title(name, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("fraction of ‖ΔW‖²")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(
        "The real SFT update is more concentrated than noise, but not in a tiny rank",
        fontsize=11,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "delta_energy")


def rank_k_perplexity():
    """Answer perplexity of base + the best rank-k part of ΔW (solution outputs, Section 4)."""
    labels = ["base", "rank 8", "rank 32", "rank 128", "full ΔW", "instruct"]
    values = [8.23, 6.68, 5.20, 4.10, 3.58, 2.92]
    progress = [None, 0.29, 0.57, 0.78, 0.88, None]
    fig, ax = plt.subplots(figsize=(8.5, 3.0), dpi=150)
    colors = [WEIGHT, OUTPUT, OUTPUT, OUTPUT, OUTPUT, VALUE]
    bars = ax.bar(labels, values, color=colors, alpha=0.85)
    for bar, v, p in zip(bars, values, progress):
        note = f"{v:.2f}" if p is None else f"{v:.2f}\n{p:.0%} of the way"
        ax.text(
            bar.get_x() + bar.get_width() / 2, v + 0.2, note, ha="center", fontsize=8
        )
    ax.set_ylim(0, 10.5)
    ax.set_ylabel("answer perplexity\n(32 held-out examples)")
    ax.set_title(
        "base + best rank-k part of ΔW in the 7 linear layers of each block",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, NB, "rank_k_perplexity")


# --------------------------------------------------------------------- 12. NF4 vs INT4 levels
def nf4_levels():
    """A real weight block histogram after absmax scaling, with the NF4 and INT4 levels."""
    base = _weights("HuggingFaceTB/SmolLM2-135M")
    W = base["model.layers.10.mlp.up_proj.weight"].float()
    blocks = W.reshape(-1, 64)
    normalized = (blocks / blocks.abs().amax(1, keepdim=True)).flatten().numpy()
    nf4 = ref.nf4_levels().numpy()
    int4 = np.arange(-7, 8) / 7
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), dpi=150, sharex=True)
    for ax, levels, name, color in [
        (axes[0], int4, "INT4: 15 equally spaced levels", KEY),
        (axes[1], nf4, "NF4: 16 levels at normal quantiles (one exact 0)", QUERY),
    ]:
        ax.hist(normalized, bins=161, color=MASKED, density=True)
        for value in levels:
            ax.axvline(value, color=color, linewidth=1.1)
        # the share of weights that each level gets (the nearest level)
        nearest = np.abs(normalized[:, None] - levels[None, :]).argmin(1)
        share = np.bincount(nearest, minlength=len(levels)) / len(normalized)
        busiest = share.max()
        ax.set_title(
            f"{name}   —   the busiest level gets {busiest:.0%} of the weights",
            fontsize=9.5,
            color=color,
        )
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        print(f"  {name}: busiest {busiest:.3f}, under 1%: {np.sum(share < 0.01)}")
    axes[1].set_xlabel(
        "weight / absmax of its block of 64   "
        "(SmolLM2-135M, layer 10 up_proj, all 13,824 blocks)"
    )
    fig.suptitle(
        "Weights crowd near 0: NF4 puts its levels where the weights are",
        fontsize=11,
        y=1.0,
    )
    fig.tight_layout()
    save(fig, NB, "nf4_levels")


# --------------------------------------------------------------------- 13. blockwise trace
def nf4_block_trace():
    """One block, drawn with 8 values: absmax -> divide -> nearest level -> code -> back."""
    w = np.array([0.012, -0.031, 0.004, 0.058, -0.007, 0.019, -0.044, 0.000])
    absmax = np.abs(w).max()
    normalized = w / absmax
    levels = ref.nf4_levels().numpy()
    codes = np.abs(normalized[:, None] - levels[None, :]).argmin(1)
    back = levels[codes] * absmax
    fig, ax = canvas(22, 11.4)
    text(
        ax,
        (11, 11.2),
        "Blockwise NF4 on one block (drawn with 8 weights; the real block " "has 64)",
        size=11.5,
        weight="bold",
    )
    rows = [
        ("w (bf16)", [f"{v:.3f}" for v in w], WEIGHT),
        ("w / absmax", [f"{v:.2f}" for v in normalized], WEIGHT),
        ("code (4 bits)", [str(c) for c in codes], HIGHLIGHT),
        ("level q[code]", [f"{levels[c]:.2f}" for c in codes], QUERY),
        ("q · absmax", [f"{v:.3f}" for v in back], OUTPUT),
    ]
    notes = [
        f"absmax = max |w| = {absmax:.3f}  (stored once per block)",
        "every value is now in [-1, 1]; the largest is exactly ±1",
        "index of the nearest of the 16 NF4 levels",
        "dequantize: look the code up in the 16-value table ...",
        "... and scale back. 0 stays exactly 0, and the absmax is exact",
    ]
    for i, ((name, values, color), note) in enumerate(zip(rows, notes)):
        y = 9.0 - i * 1.9
        text(ax, (3.6, y + 0.5), name, size=9, ha="right")
        matrix(ax, (3.9, y), 1, 8, values=[values], color=color, fontsize=7.5)
        text(ax, (12.3, y + 0.5), note, size=8.5, ha="left", color=GRAY)
        if i:
            arrow(ax, (7.9, y + 1.85), (7.9, y + 1.05), color="#999")
    save(fig, NB, "nf4_block_trace")
    return codes


# --------------------------------------------------------------------- 14. double quantization
def double_quant_bits():
    """Where the bits of one weight go: 4.5 bits, then 4.127 with double quantization."""
    fig, ax = canvas(34, 9.0)
    text(
        ax,
        (17, 8.8),
        "Double quantization: the constants also get quantized",
        size=12,
        weight="bold",
    )
    # row 1: plain
    text(ax, (0.2, 7.1), "plain blockwise NF4", size=9.5, ha="left", weight="bold")
    ax.add_patch(plt.Rectangle((0.3, 5.7), 14.4, 0.8, color=QUERY, alpha=0.8))
    text(ax, (7.5, 6.1), "64 codes × 4 bits", size=8.5, color="white")
    ax.add_patch(plt.Rectangle((15.0, 5.7), 3.4, 0.8, color=HIGHLIGHT, alpha=0.8))
    text(ax, (16.7, 6.1), "absmax fp32", size=8.5, color="white")
    text(ax, (24.6, 6.1), "4 + 32/64 = 4.5 bits per weight", size=9.5, ha="left")
    # row 2: double quantization
    text(ax, (0.2, 4.6), "+ double quantization", size=9.5, ha="left", weight="bold")
    ax.add_patch(plt.Rectangle((0.3, 3.2), 14.4, 0.8, color=QUERY, alpha=0.8))
    text(ax, (7.5, 3.6), "64 codes × 4 bits", size=8.5, color="white")
    ax.add_patch(plt.Rectangle((15.0, 3.2), 1.0, 0.8, color=KEY, alpha=0.9))
    text(ax, (15.5, 3.6), "c2", size=8.5, color="white")
    text(
        ax,
        (16.3, 3.6),
        "8 bits (+ 1 fp32 c1 per 256 blocks)",
        size=8,
        ha="left",
        color=KEY,
    )
    text(ax, (24.6, 3.6), "4 + 8/64 + 32/(64·256) = 4.127", size=9.5, ha="left")
    text(
        ax,
        (0.3, 2.1),
        "c2 of 256 blocks (16,384 weights): subtract their mean (they are all > 0), scale "
        "the group so its |max| = 448,",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    text(
        ax,
        (0.3, 1.5),
        "store each in 8 bits, and keep ONE fp32 scale c1 for the whole group.",
        size=8.5,
        ha="left",
        color=GRAY,
    )
    text(
        ax,
        (0.3, 0.6),
        "Saving: 0.373 bits per weight  →  0.373 · 65e9 / 8 ≈ 3 GB on a 65B model "
        "(QLoRA §3).   SmolLM2 linear layers: 212 MB bf16 → 55 MB.",
        size=9,
        ha="left",
    )
    save(fig, NB, "double_quant_bits")


# --------------------------------------------------------------------- 15. QLoRA forward
def qlora_flow():
    """QLoRA Eq. 5: dequantize for one matmul, plus the 16-bit LoRA path; where gradients go."""
    fig, ax = canvas(26, 8.6)
    text(
        ax,
        (13, 8.4),
        "QLoRA: Y = X · doubleDequant(c1, c2, W_NF4) + X L1 L2",
        size=12,
        weight="bold",
    )
    box(
        ax,
        (0.3, 5.4),
        5.2,
        1.6,
        "stored: NF4 codes\n+ c2 (8 bit) + c1 (fp32)",
        color="#F6E3E3",
        edge=HIGHLIGHT,
        size=8.5,
    )
    box(
        ax,
        (7.4, 5.4),
        4.6,
        1.6,
        "dequantize\n→ W in bf16 (temporary)",
        color="#EFE9E3",
        edge=WEIGHT,
        size=8.5,
    )
    box(ax, (14.2, 5.4), 3.4, 1.6, "X @ W", color="#EFE9E3", edge=WEIGHT, size=9)
    box(ax, (0.3, 2.6), 3.0, 1.4, "X (bf16)", color="#E8EEF7", edge=QUERY, size=9)
    box(
        ax,
        (9.4, 1.0),
        5.2,
        1.4,
        "X @ L1 @ L2 (bf16)\ntrainable",
        color="#E6F2E9",
        edge=VALUE,
        size=8.5,
    )
    box(ax, (19.6, 3.3), 1.4, 1.4, "+", color="white", edge=TEXT, size=14)
    box(ax, (22.6, 3.3), 2.6, 1.4, "Y", color="#EEEAF6", edge=OUTPUT, size=10)
    arrow(ax, (5.5, 6.2), (7.4, 6.2))
    arrow(ax, (12.0, 6.2), (14.2, 6.2))
    arrow(ax, (3.3, 3.5), (14.4, 5.4))
    arrow(ax, (3.3, 3.0), (9.4, 1.8))
    arrow(ax, (17.6, 6.0), (19.9, 4.7))
    arrow(ax, (14.6, 1.7), (19.9, 3.3))
    arrow(ax, (21.0, 4.0), (22.6, 4.0))
    text(ax, (2.9, 7.4), "no gradient (buffers)", size=8.5, color=HIGHLIGHT)
    text(ax, (9.7, 7.4), "freed after the matmul", size=8.5, color=WEIGHT)
    text(
        ax,
        (12.0, 2.9),
        "gradient flows to L1, L2, and through W to X",
        size=8.5,
        color=VALUE,
    )
    text(
        ax,
        (13, 0.2),
        "Memory holds 4-bit weights; compute still happens in 16 bits.",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "qlora_flow")


# --------------------------------------------------------------------- 16. SFT result
def sft_format_result():
    """P(<|im_end|>) at the end of the answer and the content perplexity (solution outputs)."""
    # From the solution outputs of the 🔬 cell of Section 6.
    names = ["base", "base + LoRA SFT\n(40 steps)", "instruct"]
    p_end = [0.0001, 0.0130, 0.7025]
    content = [6.63, 5.01, 2.93]
    colors = [WEIGHT, OUTPUT, VALUE]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), dpi=150)
    bars = axes[0].bar(names, p_end, color=colors, alpha=0.85)
    axes[0].set_yscale("log")
    axes[0].set_ylim(5e-5, 3)
    for bar, v in zip(bars, p_end):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.4,
            f"{v:.4f}",
            ha="center",
            fontsize=9,
        )
    axes[0].set_title("mean P(<|im_end|>) at the true end (log)", fontsize=10)
    bars = axes[1].bar(names, content, color=colors, alpha=0.85)
    for bar, v in zip(bars, content):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.15,
            f"{v:.2f}",
            ha="center",
            fontsize=9,
        )
    axes[1].set_ylim(0, 7.8)
    axes[1].set_title("content perplexity (answer minus its last token)", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle(
        "40 LoRA steps: the stop token gets 100× more likely, but stays far from "
        "the instruct model",
        fontsize=11,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "sft_format_result")


if __name__ == "__main__":
    chat_template()
    special_token_injection()
    loss_mask_shift()
    prompt_share_of_loss()
    ngram_coverage_trace()
    memory_budget()
    lora_shapes()
    lora_flow()
    lora_merge()
    lora_init()
    delta_energy()
    rank_k_perplexity()
    nf4_levels()
    nf4_block_trace()
    double_quant_bits()
    qlora_flow()
    sft_format_result()
