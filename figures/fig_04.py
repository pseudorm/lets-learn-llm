"""Figures of notebook 04 (evaluate an LLM). Run: .venv/bin/python figures/fig_04.py

The measured numbers come from the outputs of solutions/04_evaluate.ipynb (the
committed run, commit 1953616). Each function says which cell it copies.
"""

from __future__ import annotations

import itertools
import math
import re
from statistics import NormalDist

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

NB = "04"
GOOD = "#2E7D32"
GRAY = "#555555"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------- 1. task families
def task_families():
    """The three families of benchmarks: what goes in, what the model does, what is scored."""
    fig, ax = canvas(27, 10.5)
    text(
        ax,
        (13.5, 10.1),
        "Three ways to turn a model into a score",
        size=12,
        weight="bold",
    )
    rows = [
        (
            "log-likelihood\nmultiple choice",
            "prompt + each fixed\nanswer, as text",
            "one forward pass:\nlog p of each answer",
            "argmax == gold?",
            "HellaSwag, ARC, MMLU",
            QUERY,
        ),
        (
            "generative with\nextraction",
            "prompt (often with\nsolved examples)",
            "generate free text\nuntil a stop string",
            "regex finds the answer,\nexact match after cleanup",
            "GSM8K, MATH, AIME",
            KEY,
        ),
        (
            "generative with\nexecution",
            "function signature\nand docstring",
            "sample n bodies\nof code",
            "run the unit tests\n(in a sandbox): pass@k",
            "HumanEval, LiveCodeBench",
            VALUE,
        ),
    ]
    for r, (name, given, model, score, examples, color) in enumerate(rows):
        y = 6.9 - r * 3.1
        box(ax, (0.2, y), 4.6, 2.2, name, color=color, edge=color, size=9.5)
        ax.patches[-1].set_alpha(0.25)
        for c, (label, x) in enumerate([(given, 5.8), (model, 11.2), (score, 16.6)]):
            box(ax, (x, y), 4.6, 2.2, label, size=8.8)
            if c < 2:
                arrow(ax, (x + 4.65, y + 1.1), (x + 5.35, y + 1.1))
        text(ax, (21.6, y + 1.1), examples, size=8.8, ha="left", color=GRAY)
    for x, head in [
        (8.1, "what the model gets"),
        (13.5, "what the model does"),
        (18.9, "what is scored"),
    ]:
        text(ax, (x, 9.4), head, size=9.5, weight="bold", color=GRAY)
    text(
        ax,
        (13.5, 0.25),
        "Each box is a choice that the benchmark's name does not tell you."
        " Each choice moves the score.",
        size=9,
        color=HIGHLIGHT,
    )
    save(fig, NB, "task_families")


# --------------------------------------------------------------------- 2. windows of Exercise 1
def nll_windows():
    """T = 12 tokens, W = 4: windows of W + 1 tokens that overlap by one, so each target is predicted once."""
    T, W = 12, 4
    fig, ax = canvas(19, 11.2)
    text(
        ax,
        (9.5, 10.9),
        f"total_nll with T = {T} tokens and a window W = {W}",
        size=11.5,
        weight="bold",
    )
    matrix(
        ax,
        (3, 8.6),
        1,
        T,
        color=MASKED,
        values=[[f"x{i}" for i in range(T)]],
        fontsize=8,
    )
    text(ax, (2.7, 9.1), "ids", size=9, ha="right", weight="bold")
    starts = list(range(0, T - 1, W))
    for w, start in enumerate(starts):
        chunk = list(range(start, min(start + W + 1, T)))
        inputs, targets = chunk[:-1], chunk[1:]
        y = 6.4 - w * 2.35
        text(
            ax,
            (2.7, y + 1.15),
            f"window {w}\nstart = {start}",
            size=8.5,
            ha="right",
        )
        matrix(
            ax,
            (3 + inputs[0], y + 0.8),
            1,
            len(inputs),
            color=QUERY,
            values=[[f"x{i}" for i in inputs]],
            fontsize=8,
        )
        matrix(
            ax,
            (3 + targets[0], y - 0.2),
            1,
            len(targets),
            color=OUTPUT,
            values=[[f"x{i}" for i in targets]],
            fontsize=8,
        )
        text(
            ax,
            (3 + chunk[-1] + 1.3, y + 0.8),
            f"{len(inputs)} inputs → {len(targets)} targets",
            size=8.5,
            ha="left",
            color=GRAY,
        )
        if w > 0:
            ax.add_patch(
                plt.Rectangle(
                    (3 + start, y + 0.8),
                    1,
                    1,
                    fill=False,
                    edgecolor=HIGHLIGHT,
                    linewidth=2,
                )
            )
    text(ax, (3.0, 0.15), "■", size=11, color=QUERY, ha="left")
    text(ax, (3.6, 0.15), "input to logits_fn", size=8.5, ha="left")
    text(ax, (7.6, 0.15), "■", size=11, color=OUTPUT, ha="left")
    text(ax, (8.2, 0.15), "target (one prediction each)", size=8.5, ha="left")
    text(ax, (13.4, 0.15), "□", size=12, color=HIGHLIGHT, ha="left")
    text(ax, (14.0, 0.15), "last target, reused as input", size=8.5, ha="left")
    save(fig, NB, "nll_windows")


# --------------------------------------------------------------------- 3. tokenizer split
def tokenizer_split():
    """The same 41 characters: 41 predictions for the char GPT, 12 for SmolLM2."""
    sentence = "To be, or not to be, that is the question"
    # The SmolLM2 tokens, from smol_tok(sentence).input_ids (Ġ = a space).
    smol = [
        "To",
        " be",
        ",",
        " or",
        " not",
        " to",
        " be",
        ",",
        " that",
        " is",
        " the",
        " question",
    ]
    assert "".join(smol) == sentence
    n = len(sentence)
    fig, ax = canvas(n + 5, 6.6)
    text(
        ax,
        ((n + 5) / 2, 6.4),
        "Same text, same information, different number of predictions",
        size=11.5,
        weight="bold",
    )
    x0 = 4.5
    text(ax, (x0 - 0.4, 5.0), "char GPT\n41 tokens", size=9, ha="right")
    for i, ch in enumerate(sentence):
        ax.add_patch(
            plt.Rectangle(
                (x0 + i, 4.5), 1, 1, facecolor=QUERY, edgecolor="white", alpha=0.85
            )
        )
        text(ax, (x0 + i + 0.5, 5.0), "␣" if ch == " " else ch, size=8, color="white")
    text(ax, (x0 - 0.4, 2.4), "SmolLM2\n12 tokens", size=9, ha="right")
    pos = 0
    for j, tok in enumerate(smol):
        ax.add_patch(
            plt.Rectangle(
                (x0 + pos, 1.9),
                len(tok),
                1,
                facecolor=KEY if j % 2 == 0 else WEIGHT,
                edgecolor="white",
                alpha=0.85,
            )
        )
        text(
            ax,
            (x0 + pos + len(tok) / 2, 2.4),
            tok.replace(" ", "␣"),
            size=8,
            color="white",
        )
        pos += len(tok)
    text(
        ax,
        (x0 + n / 2, 0.6),
        "Perplexity averages the NLL over the boxes of one row. Bits-per-byte averages "
        "it over the 41 bytes, which both rows share.",
        size=8.8,
        color=GRAY,
    )
    save(fig, NB, "tokenizer_split")


# --------------------------------------------------------------------- 4. PPL vs BPB, measured
def ppl_vs_bpb():
    """The measured table of Section 1: PPL says the GPT wins, BPB says SmolLM2 wins."""
    # From solutions/04_evaluate.ipynb, the 🔬 cell of Section 1 (3998 bytes of text).
    names = ["char GPT\n(300 steps)", "SmolLM2-135M"]
    tokens = [3998, 1205]
    ppl = [11.42, 18.61]
    bpb = [3.514, 1.271]
    n_bytes = 3998
    for t, p, b in zip(tokens, ppl, bpb):  # BPB = tokens/bytes * log2(PPL)
        assert abs(t / n_bytes * math.log2(p) - b) < 2e-3
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), dpi=150)
    colors = [QUERY, KEY]
    panels = [
        (axes[0], tokens, "predicted tokens", "{:.0f}", "number of predictions"),
        (axes[1], ppl, "perplexity per token\n(lower looks better)", "{:.2f}", ""),
        (axes[2], bpb, "bits per byte\n(lower is better)", "{:.3f}", ""),
    ]
    for ax, values, name, fmt, ylabel in panels:
        bars = ax.bar(names, values, color=colors, alpha=0.85, width=0.6)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v * 1.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, max(values) * 1.25)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis="x", labelsize=8.5)
        _clean(ax)
    axes[1].text(
        0.5,
        0.93,
        "the GPT 'wins'",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=9,
        color=HIGHLIGHT,
    )
    axes[2].text(
        0.5,
        0.93,
        "SmolLM2 wins by 2.8x",
        transform=axes[2].transAxes,
        ha="center",
        fontsize=9,
        color=GOOD,
    )
    fig.suptitle(
        "BPB = (tokens / bytes) · log₂ PPL:   1.00 · log₂ 11.42 = 3.51   and   "
        "0.30 · log₂ 18.61 = 1.27",
        fontsize=10,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "ppl_vs_bpb")


# --------------------------------------------------------------------- 5. four scoring rules
def scoring_rules():
    """The item of the Exercise 2 check: each rule picks a different choice."""
    lls = [-4.0, -9.0, -12.0, -6.0]
    n_tok = [1, 3, 6, 2]
    n_chr = [3, 20, 22, 6]
    unc = [-1.0, -8.5, -12.5, -7.0]
    scores = {
        "none\nℓ": lls,
        "token\nℓ / tokens": [a / b for a, b in zip(lls, n_tok)],
        "char\nℓ / chars": [a / b for a, b in zip(lls, n_chr)],
        "pmi\nℓ − ℓ_uncond": [a - b for a, b in zip(lls, unc)],
    }
    winners = [int(np.argmax(v)) for v in scores.values()]
    assert winners == [0, 2, 1, 3]
    fig, ax = canvas(23, 8.6)
    text(
        ax,
        (11.5, 8.35),
        "One item, four rules, four different answers (the item of the Exercise 2 check)",
        size=11,
        weight="bold",
    )
    columns = [
        ("ℓ", [f"{v:g}" for v in lls]),
        ("tokens", [str(v) for v in n_tok]),
        ("chars", [str(v) for v in n_chr]),
        ("ℓ_uncond", [f"{v:g}" for v in unc]),
    ]
    for c, (head, values) in enumerate(columns):
        x = 2.4 + c * 1.55
        matrix(
            ax, (x, 1.5), 4, 1, color=MASKED, values=[[v] for v in values], fontsize=9
        )
        text(ax, (x + 0.5, 5.85), head, size=8.5, weight="bold")
    text(ax, (5.2, 6.9), "what the model measured", size=9.5, color=GRAY)
    for r in range(4):
        text(ax, (2.1, 5.0 - r), f"choice {r}", size=9, ha="right")
    x = 9.6
    for c, (name, values) in enumerate(scores.items()):
        cells = [[f"{v:.2f}".rstrip("0").rstrip(".")] for v in values]
        colors = [[HIGHLIGHT if r == winners[c] else QUERY] for r in range(4)]
        matrix(
            ax, (x + c * 3.3, 1.5), 4, 1, cell_colors=colors, values=cells, fontsize=9
        )
        text(ax, (x + c * 3.3 + 0.5, 6.15), name, size=8.5, weight="bold")
        text(
            ax,
            (x + c * 3.3 + 0.5, 1.0),
            f"picks {winners[c]}",
            size=9,
            color=HIGHLIGHT,
        )
    text(
        ax,
        (15.0, 6.9),
        "the score of each rule (red = the argmax)",
        size=9.5,
        color=GRAY,
    )
    text(
        ax,
        (11.5, 0.2),
        "'none' favours the short choice 0; 'token' and 'char' forgive long choices; "
        "'pmi' rewards the choice the question helps most.",
        size=8.8,
        color=GRAY,
    )
    save(fig, NB, "scoring_rules")


# --------------------------------------------------------------------- 6. HellaSwag, measured
def hellaswag_rules():
    """Accuracy under each rule, with one standard error, for the two models."""
    # From solutions/04_evaluate.ipynb, the 🔬 cell of Section 2.1 (150 items).
    norms = ["none", "token", "char", "pmi"]
    acc = {
        "SmolLM2-135M": [0.407, 0.427, 0.487, 0.413],
        "char GPT": [0.207, 0.213, 0.240, 0.227],
    }
    n = 150
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    x = np.arange(4)
    for i, (name, values) in enumerate(acc.items()):
        se = [math.sqrt(p * (1 - p) / n) for p in values]
        ax.bar(
            x + (i - 0.5) * 0.38,
            values,
            0.36,
            yerr=se,
            capsize=3,
            color=[QUERY, MASKED][i],
            edgecolor=[QUERY, "#999999"][i],
            label=name,
            alpha=0.9,
        )
        for xi, v in zip(x, values):
            ax.text(
                xi + (i - 0.5) * 0.38,
                v + 0.055,
                f"{v:.1%}",
                ha="center",
                fontsize=7.5,
            )
    ax.axhline(0.25, color=GRAY, linestyle="--", linewidth=1)
    ax.text(3.75, 0.255, "chance 25%", ha="right", va="bottom", fontsize=8, color=GRAY)
    ax.set_xticks(x, norms)
    ax.set_xlabel("scoring rule (the same log-likelihoods in each column)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 0.62)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title(
        "HellaSwag, 150 items: the rule moves SmolLM2 by 8 points; the bars are ± 1 SE (≈ 4 points)",
        fontsize=9.5,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "hellaswag_rules")


# --------------------------------------------------------------------- 7. cloze vs MCF
def cloze_vs_mcf():
    """Cloze: m forward passes, sum log p over the answer tokens. MCF: one pass, compare m letter logits."""
    fig, ax = canvas(30, 13)
    text(
        ax,
        (15, 12.75),
        "The same question in two forms",
        size=12,
        weight="bold",
    )
    # left: cloze
    text(
        ax,
        (7, 11.7),
        "cloze form (CF): one sequence per choice",
        size=10,
        color=QUERY,
        weight="bold",
    )
    choices = ["oxygen", "carbon dioxide", "nitrogen", "helium"]
    for i, choice in enumerate(choices):
        y = 9.6 - i * 2.0
        box(
            ax,
            (0.2, y),
            6.2,
            1.2,
            "Question: Which gas …?\\nAnswer:".replace("\\n", "\n"),
            size=7.5,
        )
        box(
            ax,
            (6.6, y),
            4.2,
            1.2,
            " " + choice,
            color=QUERY if i == 1 else "#C9D5EA",
            edge=QUERY,
            size=8.5,
            text_color="white" if i == 1 else TEXT,
        )
        text(ax, (11.2, y + 0.6), f"ℓ{i} = Σ log p", size=8.5, ha="left")
    text(
        ax,
        (7, 0.9),
        "4 sequences; the model never sees the other choices.\n"
        "Score: largest ℓ (with a rule: none, token, char, pmi).",
        size=8.5,
        color=GRAY,
    )
    ax.plot([15.4, 15.4], [0.4, 12.0], color="#CCCCCC", linewidth=1)
    # right: MCF
    text(
        ax,
        (22.8, 11.7),
        "lettered form (MCF): one sequence for all choices",
        size=10,
        color=KEY,
        weight="bold",
    )
    lines = (
        ["Question: Which gas …?"]
        + [f"{lab}. {c}" for lab, c in zip("ABCD", choices)]
        + ["Answer:"]
    )
    for i, line in enumerate(lines):
        text(ax, (16.2, 10.6 - i * 0.75), line, size=8.5, ha="left", family="monospace")
    ax.add_patch(plt.Rectangle((16.0, 5.85), 6.4, 5.3, fill=False, edgecolor="#888888"))
    arrow(ax, (19.0, 5.7), (19.0, 4.6), label="", color=TEXT)
    text(ax, (19.4, 5.1), "logits at the LAST position, (V,)", size=8.5, ha="left")
    rng = np.random.default_rng(4)
    vec = rng.uniform(0.15, 0.6, 22)
    for j in range(22):
        ax.add_patch(
            plt.Rectangle((16.2 + j * 0.6, 3.4), 0.6, 1.0, color=MASKED, alpha=0.9)
        )
    letter_pos = {" A": 5, " B": 9, " C": 14, " D": 18}
    heights = {" A": 0.45, " B": 0.95, " C": 0.3, " D": 0.25}
    for lab, j in letter_pos.items():
        ax.add_patch(
            plt.Rectangle(
                (16.2 + j * 0.6, 3.4),
                0.6,
                1.0,
                color=HIGHLIGHT if lab == " B" else KEY,
                alpha=0.9,
            )
        )
        text(ax, (16.5 + j * 0.6, 3.05), f"'{lab.strip()}'", size=7.5)
        ax.add_patch(
            plt.Rectangle(
                (16.2 + j * 0.6, 1.6),
                0.6,
                heights[lab] * 1.0,
                color=HIGHLIGHT if lab == " B" else KEY,
            )
        )
    del vec
    text(ax, (16.2, 2.1), "compare only\nthe 4 letters:\n→ B wins", size=8, ha="left")
    text(
        ax,
        (22.8, 0.9),
        "1 forward pass. The model must read the list\n"
        "and map its answer to a letter: a separate skill.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "cloze_vs_mcf")


# --------------------------------------------------------------------- 8. ARC forms, measured
def arc_forms():
    """Measured: cloze says the two models are equal, MCF says they are far apart."""
    # From solutions/04_evaluate.ipynb, the 🔬 cell of Section 2.2 (100 ARC-Easy items).
    forms = ["cloze (none)", "cloze (char)", "MCF"]
    acc = {
        "SmolLM2-135M (base)": [0.58, 0.51, 0.21],
        "Qwen2.5-0.5B-Instruct": [0.58, 0.61, 0.70],
    }
    fig, ax = plt.subplots(figsize=(7.5, 3.3), dpi=150)
    x = np.arange(3)
    for i, (name, values) in enumerate(acc.items()):
        se = [math.sqrt(p * (1 - p) / 100) for p in values]
        ax.bar(
            x + (i - 0.5) * 0.38,
            values,
            0.36,
            yerr=se,
            capsize=3,
            color=[QUERY, KEY][i],
            label=name,
            alpha=0.88,
        )
        for xi, v in zip(x, values):
            ax.text(
                xi + (i - 0.5) * 0.38, v + 0.065, f"{v:.0%}", ha="center", fontsize=8.5
            )
    ax.axhline(0.25, color=GRAY, linestyle="--", linewidth=1, label="chance 25%")
    ax.set_xticks(x, forms)
    ax.set_ylim(0, 0.9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title(
        "ARC-Easy, 100 items: a tie in cloze form, a 49-point gap in MCF (bars: ± 1 SE)",
        fontsize=9.5,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "arc_forms")


# --------------------------------------------------------------------- 9. answer extraction
STRICT = r"#### (\-?[0-9\.\,]+)"
FLEX = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"
IGNORE = [",", "\\$", "(?s).*#### ", "\\.$"]  # llmlab.eval_tasks.GSM8K_IGNORE


def _normalize(s):
    for pattern in IGNORE:
        s = re.sub(pattern, "", s)
    return s.lower()


def extraction():
    """What each regex captures in four answers of the same value 18."""
    gold = "18"  # gsm_test[0]["target"] in the notebook
    answers = [
        "#### 18",
        "The answer is 18.",
        "The answer is $18.00",
        "18 eggs, so #### 18",
    ]
    fs = 10.5
    cw = 0.602 * fs / 72  # the width of one monospace character, in inches
    n_chars = 22
    width = 3.2 + n_chars * cw + 2 * 3.0
    fig = plt.figure(figsize=(width, 3.7), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(-0.3, 3.4)
    ax.axis("off")
    x_text = 0.25
    ax.text(
        width / 2,
        3.2,
        "Four ways to write the correct answer 18, and what each rule keeps",
        ha="center",
        va="top",
        fontsize=11,
        weight="bold",
    )
    col_strict = x_text + n_chars * cw + 0.4
    col_flex = col_strict + 3.0
    for x, head, color in [
        (col_strict, "strict: first '#### n' (underline)", QUERY),
        (col_flex, "flexible: last number (shaded)", KEY),
    ]:
        ax.text(
            x + 1.3, 2.65, head, ha="center", fontsize=9.5, color=color, weight="bold"
        )
    for r, answer in enumerate(answers):
        y = 2.1 - r * 0.55
        strict = [m for m in re.finditer(STRICT, answer)]
        flex = [m for m in re.finditer(FLEX, answer)]
        if flex:  # the flexible capture: an orange background
            last = flex[-1]
            a, b = last.span(1 if last.group(1) else 2)
            ax.add_patch(
                plt.Rectangle(
                    (x_text + a * cw, y - 0.15),
                    (b - a) * cw,
                    0.3,
                    color=KEY,
                    alpha=0.35,
                )
            )
        if strict:  # the strict capture: a blue underline
            a, b = strict[0].span(1)
            ax.plot(
                [x_text + a * cw, x_text + b * cw],
                [y - 0.2, y - 0.2],
                color=QUERY,
                linewidth=3,
            )
        shown = answer.replace("$", "\\$")
        ax.text(x_text, y, shown, family="monospace", fontsize=fs, va="center")
        for x, found in [
            (col_strict, strict[0].group(1).strip() if strict else None),
            (col_flex, None),
        ]:
            if x == col_flex and flex:
                last = flex[-1]
                found = (last.group(1) or last.group(2)).strip()
            if found is None:
                label, ok = "no match", False
            else:
                ok = _normalize(found) == gold
                label = f"'{found}' → '{_normalize(found)}'".replace("$", "\\$")
            ax.text(
                x + 1.3,
                y,
                ("✓ " if ok else "✗ ") + label,
                ha="center",
                va="center",
                fontsize=9,
                color=GOOD if ok else HIGHLIGHT,
            )
    ax.text(
        width / 2,
        -0.12,
        "The cleanup removes ',' '\\$' and a final '.', but not '.00': so '\\$18.00' fails both rules.",
        ha="center",
        fontsize=8.8,
        color=GRAY,
    )
    save(fig, NB, "extraction")


# --------------------------------------------------------------------- 10. pass@k subsets
def pass_at_k_subsets():
    """n = 5 samples, c = 2 correct, k = 2: count the pairs that contain no correct sample."""
    samples = [True, True, False, False, False]
    n, c, k = 5, 2, 2
    pairs = list(itertools.combinations(range(n), k))
    all_fail = [p for p in pairs if not any(samples[i] for i in p)]
    assert (
        len(pairs) == math.comb(n, k) == 10
        and len(all_fail) == math.comb(n - c, k) == 3
    )
    fig, ax = canvas(27, 9.4)
    text(
        ax,
        (13.5, 9.15),
        "n = 5 samples, c = 2 pass. pass@2 = the chance that a random pair has at least one pass",
        size=11,
        weight="bold",
    )
    text(ax, (0.3, 7.3), "the 5 samples:", size=9.5, ha="left")
    for i, ok in enumerate(samples):
        color = GOOD if ok else HIGHLIGHT
        box(
            ax,
            (4.0 + i * 1.3, 6.8),
            1.1,
            1.0,
            f"s{i}\n{'✓' if ok else '✗'}",
            color=color,
            edge=color,
            size=8.5,
            text_color="white",
        )
    for j, pair in enumerate(pairs):
        x = 0.4 + (j % 5) * 5.3
        y = 3.7 if j < 5 else 1.6
        fail = pair in all_fail
        for t, i in enumerate(pair):
            color = GOOD if samples[i] else HIGHLIGHT
            box(
                ax,
                (x + t * 1.25, y),
                1.1,
                1.0,
                f"s{i}",
                color=color,
                edge=color,
                size=8.5,
                text_color="white",
            )
        text(
            ax,
            (x + 3.3, y + 0.5),
            "all fail" if fail else "passes",
            size=8.5,
            ha="left",
            color=HIGHLIGHT if fail else GOOD,
            weight="bold" if fail else "normal",
        )
    text(
        ax,
        (11.0, 7.3),
        f"C(5, 2) = {len(pairs)} pairs, C(3, 2) = {len(all_fail)} of them all fail  →  "
        f"pass@2 = 1 − 3/10 = {1 - len(all_fail) / len(pairs):.2f}",
        size=10,
        ha="left",
        color=OUTPUT,
    )
    plug = 1 - (1 - c / n) ** k
    text(
        ax,
        (13.5, 0.45),
        f"product form: (1 − 2/4)(1 − 2/5) = 0.5 · 0.6 = 0.30, the same 3/10.     "
        f"plug-in: 1 − (1 − 2/5)² = {plug:.2f}, too low",
        size=9,
        color=GRAY,
    )
    save(fig, NB, "pass_at_k_subsets")


# --------------------------------------------------------------------- 11. pass@k bias, measured
def pass_at_k_bias():
    """The simulation of Section 2.4: true, unbiased and plug-in pass@k for n = 10, p = 0.15."""
    # From solutions/04_evaluate.ipynb, the 🔬 cell "the plug-in estimate underestimates".
    ks = [1, 2, 5, 10]
    true = [0.1500, 0.2775, 0.5563, 0.8031]
    unbiased = [0.1496, 0.2768, 0.5554, 0.8027]
    plugin = [0.1496, 0.2641, 0.4815, 0.6477]
    for k, t in zip(ks, true):
        assert abs(1 - 0.85**k - t) < 1e-4
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    kk = np.linspace(1, 10, 100)
    ax.plot(kk, 1 - 0.85**kk, color=GRAY, linewidth=1, label="true 1 − (1 − p)^k")
    ax.plot(
        ks, unbiased, "o", color=GOOD, markersize=8, label="unbiased (mean of 200,000)"
    )
    ax.plot(
        ks, plugin, "s", color=HIGHLIGHT, markersize=7, label="plug-in 1 − (1 − c/n)^k"
    )
    for k, u, p in zip(ks, unbiased, plugin):
        if u - p > 0.01:
            ax.annotate(
                "",
                (k, p),
                (k, u),
                arrowprops=dict(arrowstyle="-", color=HIGHLIGHT, linestyle=":"),
            )
            ax.text(
                k + 0.15,
                (u + p) / 2,
                f"−{u - p:.3f}",
                fontsize=8,
                color=HIGHLIGHT,
                va="center",
            )
    ax.set_xticks(ks)
    ax.set_xlabel("k   (n = 10 samples per problem, p = 0.15)")
    ax.set_ylabel("mean estimate of pass@k")
    ax.set_title(
        "The plug-in estimate falls further below the truth as k approaches n",
        fontsize=10,
    )
    ax.legend(fontsize=8.5, loc="upper left")
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "pass_at_k_bias")


# --------------------------------------------------------------------- 12. sandbox
def sandbox():
    """What run_sandboxed puts between model code and your machine."""
    fig, ax = canvas(26, 11)
    text(
        ax,
        (13, 10.75),
        "et.run_sandboxed(program, timeout): the walls around model code",
        size=11.5,
        weight="bold",
    )
    box(
        ax,
        (0.3, 4.3),
        5.0,
        2.4,
        "notebook kernel\n(your process)",
        color="#E8EEF7",
        edge=QUERY,
        size=9.5,
    )
    arrow(ax, (5.4, 6.0), (8.3, 6.0), label="program text", color=TEXT)
    arrow(ax, (8.3, 4.9), (5.4, 4.9), label="", color=GOOD)
    text(ax, (6.85, 4.35), "passed: True / False", size=8.5, color=GOOD)
    # nested walls
    box(ax, (8.4, 1.2), 10.4, 8.6, "", color="#FBEDEE", edge=HIGHLIGHT)
    text(
        ax,
        (13.6, 9.35),
        "sandbox-exec (macOS) or unshare --net (Linux)",
        size=8.8,
        color=HIGHLIGHT,
    )
    box(ax, (9.2, 2.0), 8.8, 6.6, "", color="#F4F4F4", edge="#888888")
    text(
        ax,
        (13.6, 8.15),
        "new empty folder in data/04_sandbox/, deleted after",
        size=8.8,
        color=GRAY,
    )
    box(
        ax,
        (10.6, 3.2),
        6.0,
        3.6,
        "child process\npython -I\nprompt + completion\n+ tests + check()",
        color="white",
        edge=TEXT,
        size=9,
    )
    text(
        ax,
        (13.6, 2.5),
        "rlimits: no new processes, no big files, no core files",
        size=8.2,
        color=GRAY,
    )
    blocked = [
        (8.0, "network", "✗ denied"),
        (5.6, "files in your home folder", "✗ no reads, no writes outside"),
        (3.2, "running forever", "✗ killed at the timeout"),
    ]
    for y, name, how in blocked:
        start = {8.0: (16.7, 6.3), 5.6: (16.7, 5.0), 3.2: (16.7, 3.7)}[y]
        arrow(ax, start, (21.0, y), color=HIGHLIGHT, style="-|>")
        text(ax, (21.2, y + 0.25), name, size=9, ha="left", weight="bold")
        text(ax, (21.2, y - 0.4), how, size=8.5, ha="left", color=HIGHLIGHT)
    text(
        ax,
        (13, 0.45),
        "Good enough for HumanEval samples on a laptop. Not a security boundary for hostile code (use gVisor).",
        size=8.8,
        color=GRAY,
    )
    save(fig, NB, "sandbox")


# --------------------------------------------------------------------- 13. token boundary
def token_boundary():
    """The HumanEval prompt ends with a lone newline token that the model rarely saw."""
    # Tokens from smol_tok: the notebook prints the last 3 tokens of the prompt.
    rows = [
        (
            "in training code",
            ['Ġ"""', "ĊĠĠĠ", "Ġreturn", "Ġx"],
            [None, GOOD, GOOD, GOOD],
            "newline + indent is ONE token",
        ),
        (
            "prompt as it is",
            ["ĊĠĠĠ", 'Ġ"""', "Ċ", "?"],
            [None, None, HIGHLIGHT, MASKED],
            "a lone 'Ċ': rare, the model writes nothing",
        ),
        (
            "final newline removed",
            ["ĊĠĠĠ", 'Ġ"""', "ĊĠĠĠ", "Ġreturn"],
            [None, None, GOOD, GOOD],
            "the model can write the usual token itself",
        ),
    ]
    fig, ax = canvas(26, 9.0)
    text(
        ax,
        (13, 8.75),
        "One invisible token decides if the model writes code (Ċ = newline, Ġ = space)",
        size=11,
        weight="bold",
    )
    for r, (name, toks, colors, note) in enumerate(rows):
        y = 6.3 - r * 2.4
        text(ax, (5.4, y + 0.5), name, size=9.5, ha="right", weight="bold")
        x = 6.0
        for t, (tok, color) in enumerate(zip(toks, colors)):
            generated = (
                (r == 0 and t >= 1) or (r == 2 and t >= 2) or (r == 1 and t == 3)
            )
            fill = color if color else QUERY
            box(
                ax,
                (x, y),
                2.3,
                1.0,
                tok,
                color=fill,
                edge=fill,
                size=9,
                text_color="white" if fill != MASKED else TEXT,
            )
            if generated and r > 0:
                ax.patches[-1].set_linestyle("--")
            x += 2.5
        if r > 0:
            text(
                ax,
                (6.0 + 2.5 * (3 if r == 1 else 2) - 0.1, y + 1.35),
                "model's first token →",
                size=7.5,
                ha="right",
                color=GRAY,
            )
        text(
            ax,
            (16.3, y + 0.5),
            note,
            size=9,
            ha="left",
            color=HIGHLIGHT if r == 1 else GOOD,
        )
    text(
        ax,
        (13, 0.3),
        "Measured on 30 problems: 30 empty completions and 0/30 pass as it is; 0 empty and 2/30 pass when stripped.",
        size=8.8,
        color=GRAY,
    )
    save(fig, NB, "token_boundary")


# --------------------------------------------------------------------- 14. paired 2x2 table
def paired_table():
    """McNemar's view of char vs none on HellaSwag: only the 58 disagreements carry the difference."""
    # From the 🔬 cell of Section 4: char 48.7% = 73/150, none 40.7% = 61/150, 58 disagree.
    n, right_a, right_b, disagree = 150, 73, 61, 58
    only_a = (disagree + right_a - right_b) // 2
    only_b = disagree - only_a
    both = right_a - only_a
    neither = n - both - only_a - only_b
    assert (both, only_a, only_b, neither) == (38, 35, 23, 54)
    fig, ax = canvas(22, 9.4)
    text(
        ax,
        (11, 9.15),
        "Where the 8-point difference lives: char vs none on 150 HellaSwag items",
        size=11,
        weight="bold",
    )
    cells = [[str(both), str(only_b)], [str(only_a), str(neither)]]
    colors = [[MASKED, HIGHLIGHT], [GOOD, MASKED]]
    ax.add_patch(plt.Rectangle((4.5, 1.6), 6, 6, fill=False, edgecolor="white"))
    for r in range(2):
        for c in range(2):
            ax.add_patch(
                plt.Rectangle(
                    (4.5 + c * 3, 4.6 - r * 3),
                    3,
                    3,
                    color=colors[r][c],
                    alpha=0.85,
                    ec="white",
                    lw=2,
                )
            )
            text(
                ax,
                (6.0 + c * 3, 6.1 - r * 3),
                cells[r][c],
                size=16,
                color="white" if colors[r][c] != MASKED else TEXT,
                weight="bold",
            )
    text(ax, (6.0, 8.05), "none ✓", size=9.5)
    text(ax, (9.0, 8.05), "none ✗", size=9.5)
    text(ax, (4.2, 6.1), "char ✓", size=9.5, ha="right")
    text(ax, (4.2, 3.1), "char ✗", size=9.5, ha="right")
    text(
        ax,
        (6.0, 1.15),
        "both right / both wrong:\nadd nothing to the difference",
        size=8.3,
        color=GRAY,
    )
    lines = [
        ("difference = (35 − 23) / 150 = +8.0%", TEXT),
        ("", TEXT),
        ("only 35 + 23 = 58 questions carry information", TEXT),
        ("McNemar z = (35 − 23) / √58 = 1.58", OUTPUT),
        ("paired z (the notebook) = 1.58", OUTPUT),
        ("unpaired z, which ignores the table = 1.39", HIGHLIGHT),
        ("", TEXT),
        ("both are below 1.96: not significant", TEXT),
    ]
    for i, (line, color) in enumerate(lines):
        text(ax, (12.0, 7.4 - i * 0.75), line, size=9.5, ha="left", color=color)
    save(fig, NB, "paired_table")
    return only_a, only_b


# --------------------------------------------------------------------- 15. sample size
def sample_size():
    """n = (z_a/2 + z_b)² ω² / δ², for the measured ω² of char vs none, paired and unpaired."""
    z2 = (NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)) ** 2
    # ω² from the 🔬 cell of Section 4 (char vs none): the d_i are +1 (35), −1 (23), 0 (92).
    d = np.array([1] * 35 + [-1] * 23 + [0] * 92)
    omega_paired = d.var(ddof=1)
    a = np.array([1] * 73 + [0] * 77)
    b = np.array([1] * 61 + [0] * 89)
    omega_unpaired = a.var(ddof=1) + b.var(ddof=1)
    assert math.ceil(z2 * omega_paired / 1e-4) == 30047
    assert math.ceil(z2 * omega_unpaired / 1e-4) == 38806
    omega_close = (
        0.10  # an illustration: two checkpoints that disagree on 10% of questions
    )
    delta = np.linspace(0.005, 0.10, 300)
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    for omega, name, color in [
        (omega_unpaired, f"unpaired, ω² = {omega_unpaired:.3f}", HIGHLIGHT),
        (
            omega_paired,
            f"paired, char vs none (disagree on 39%), ω² = {omega_paired:.3f}",
            QUERY,
        ),
        (
            omega_close,
            "paired, two close checkpoints (disagree on ~10%), ω² ≈ 0.10",
            GOOD,
        ),
    ]:
        ax.plot(delta * 100, z2 * omega / delta**2, color=color, label=name)
    ax.set_yscale("log")
    for n_items, label in [(150, "150 items (this notebook)"), (1000, "1,000 items")]:
        ax.axhline(n_items, color=GRAY, linestyle=":", linewidth=1)
        ax.text(9.9, n_items * 1.1, label, ha="right", fontsize=8, color=GRAY)
    ax.plot([1], [30047], "o", color=QUERY)
    ax.text(1.25, 30047, "30,047 for 1 point", fontsize=8, va="center", color=QUERY)
    ax.plot([1], [38806], "o", color=HIGHLIGHT)
    ax.text(1.25, 46000, "38,806", fontsize=8, va="bottom", color=HIGHLIGHT)
    ax.set_xlabel("δ, the difference to detect (accuracy points)")
    ax.set_ylabel("questions needed (log)")
    ax.set_xlim(0.5, 10)
    ax.set_ylim(30, 3e5)
    ax.set_title(
        "80% power at α = 0.05: halve δ and you need 4x the questions", fontsize=10
    )
    ax.legend(fontsize=7.8, loc="upper right")
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "sample_size")


# --------------------------------------------------------------------- 16. FineWeb criteria
def benchmark_criteria():
    """A sketch of the three FineWeb criteria: a useful task against a useless one (not data)."""
    steps = np.array([0, 50, 150, 300, 500])
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.0), dpi=150, sharey=True)
    titles = [
        "1. low variance between seeds",
        "2. rises (nearly) monotonically",
        "3. above chance",
    ]
    for ax, name in zip(axes, titles):
        ax.axhline(0.25, color=GRAY, linestyle="--", linewidth=1)
        ax.set_title(name, fontsize=9.5)
        ax.set_xticks([])
        _clean(ax)
    good = 0.25 + 0.33 * (1 - np.exp(-steps / 150))
    for _seed in range(3):
        axes[0].plot(
            steps, good + rng.normal(0, 0.012, 5), "o-", color=GOOD, markersize=3
        )
        axes[0].plot(
            steps,
            0.25 + 0.15 * rng.random(5),
            "o-",
            color=HIGHLIGHT,
            markersize=3,
            alpha=0.7,
        )
    axes[1].plot(steps, good, "o-", color=GOOD, markersize=3, label="useful")
    axes[1].plot(
        steps,
        [0.25, 0.42, 0.30, 0.38, 0.31],
        "o-",
        color=HIGHLIGHT,
        markersize=3,
        label="useless",
    )
    axes[2].plot(steps, good, "o-", color=GOOD, markersize=3)
    axes[2].plot(
        steps,
        0.25 + 0.012 * np.array([0, 1, -1, 1, 0]),
        "o-",
        color=HIGHLIGHT,
        markersize=3,
    )
    axes[2].text(500, 0.27, "chance", ha="right", fontsize=8, color=GRAY)
    axes[0].set_ylabel("score")
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xlabel("training step →", fontsize=8.5)
        ax.set_ylim(0.18, 0.66)
    fig.suptitle(
        "A sketch of the FineWeb criteria (not data): green passes, red fails",
        fontsize=10,
        y=1.03,
    )
    fig.tight_layout()
    save(fig, NB, "benchmark_criteria")


# --------------------------------------------------------------------- 17. one setting at a time, measured
def settings_variants():
    """Each change of setting as a paired difference with a 95% interval."""
    # From solutions/04_evaluate.ipynb, the 🔬 cell "one setting at a time" (100 ARC items).
    rows = [
        ("normalization: char", 0.51, -0.07, 0.054, -1.30),
        ("template: 'Q: ... A:'", 0.61, 0.03, 0.030, 1.00),
        ("template: no 'Answer:' cue", 0.58, 0.00, 0.038, 0.00),
        ("3-shot instead of 0-shot", 0.65, 0.07, 0.033, 2.15),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=150)
    for i, (_name, acc, diff, se, z) in enumerate(rows):
        color = GOOD if abs(z) > 1.96 else QUERY
        ax.errorbar(
            diff * 100, i, xerr=1.96 * se * 100, fmt="o", color=color, capsize=4
        )
        ax.text(
            15.5,
            i,
            f"acc {acc:.0%}   z = {z:+.2f}",
            va="center",
            fontsize=8.5,
            color=color,
        )
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-19, 15)
    ax.set_xlabel(
        "paired difference to the lm-eval default (58%), in points, with a 95% interval"
    )
    ax.set_title(
        "Only the 3-shot change has an interval that excludes 0 (green)", fontsize=10
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "settings_variants")


# --------------------------------------------------------------------- 18. n-gram overlap
def ngram_overlap():
    """The test/train pair that the notebook prints, with the shared 8-grams and 13-grams."""
    # From solutions/04_evaluate.ipynb, the 🔬 cell after Exercise 8.
    test_q = (
        "A plane travels 1200 miles in 3 hours. At the same rate, how many additional "
        "hours would it take to travel an additional 2000 miles?"
    )
    train_q = (
        "A train travels 270 miles in 3 hours. At the same rate, how many additional "
        "hours would it take to travel an additional 180 miles?"
    )

    def words(s):
        return re.findall(r"[a-z0-9]+", s.lower())

    def covered(a, b, n):
        """The indices of the words of a that are in an n-gram that b also has."""
        grams_b = {tuple(words(b)[i : i + n]) for i in range(len(words(b)) - n + 1)}
        wa = words(a)
        hit = set()
        for i in range(len(wa) - n + 1):
            if tuple(wa[i : i + n]) in grams_b:
                hit.update(range(i, i + n))
        return wa, hit

    wa, hit13 = covered(test_q, train_q, 13)
    _, hit8 = covered(test_q, train_q, 8)
    wb, hit13b = covered(train_q, test_q, 13)
    n_test_13 = len(wa) - 12
    shared_13 = sum(
        1 for i in range(n_test_13) if all(j in hit13 for j in range(i, i + 13))
    )
    fig, ax = plt.subplots(figsize=(13.5, 3.4), dpi=150)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    ax.text(
        6.75,
        3.3,
        "A GSM8K test question and its train twin: the words in a shared 13-gram are orange",
        ha="center",
        va="top",
        fontsize=11,
        weight="bold",
    )
    for row, (name, ws, hit) in enumerate([("TEST", wa, hit13), ("TRAIN", wb, hit13b)]):
        y = 2.45 - row * 1.05
        ax.text(0.05, y, name, fontsize=9.5, weight="bold", va="center")
        x = 0.85
        for i, w in enumerate(ws):
            width = 0.072 * len(w) + 0.17
            if x + width > 13.45:
                x, y = 0.85, y - 0.38
            color = KEY if i in hit else "white"
            ax.add_patch(
                plt.Rectangle((x, y - 0.14), width - 0.04, 0.28, color=color, alpha=0.6)
            )
            ax.text(
                x + (width - 0.04) / 2, y, w, ha="center", va="center", fontsize=8.5
            )
            x += width
    ax.text(
        6.75,
        0.12,
        f"{shared_13} of the {n_test_13} 13-grams of the test question are in the train question "
        f"({shared_13 / n_test_13:.0%}). Only the vehicle and the numbers differ.",
        ha="center",
        fontsize=9,
        color=GRAY,
    )
    del hit8
    save(fig, NB, "ngram_overlap")
    return shared_13, n_test_13


# --------------------------------------------------------------------- 19. chat template, measured
def chat_template():
    """MCF accuracy and the share of 'A' answers with three templates."""
    # From solutions/04_evaluate.ipynb, the cell of Section 6.2 (50 ARC items, Qwen2.5-0.5B-Instruct).
    names = [
        "no template\n(plain text)",
        "Qwen's own\nchat template",
        "Llama-2 template\n(wrong)",
    ]
    acc = [0.72, 0.74, 0.24]
    share_a = [0.18, 0.16, 0.76]
    fig, ax = plt.subplots(figsize=(7.5, 3.3), dpi=150)
    x = np.arange(3)
    ax.bar(x - 0.19, acc, 0.36, color=QUERY, label="MCF accuracy", alpha=0.88)
    ax.bar(x + 0.19, share_a, 0.36, color=KEY, label="share of answers 'A'", alpha=0.88)
    for xi, a, s in zip(x, acc, share_a):
        ax.text(xi - 0.19, a + 0.02, f"{a:.0%}", ha="center", fontsize=8.5)
        ax.text(xi + 0.19, s + 0.02, f"{s:.0%}", ha="center", fontsize=8.5)
    ax.axhline(0.25, color=GRAY, linestyle="--", linewidth=1)
    ax.text(2.55, 0.27, "chance / even share", ha="right", fontsize=8, color=GRAY)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8.5, loc="upper center", ncol=2)
    ax.set_title(
        "Same weights, three prompt formats: the wrong template collapses to 'A'",
        fontsize=10,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "chat_template")


# --------------------------------------------------------------------- 20. judge bias, measured
def judge_bias():
    """The four measurements of the small judge, against what an ideal judge would get."""
    # From solutions/04_evaluate.ipynb, the cell of Section 6.3 (50 pairs x 2 orders).
    rows = [
        ("agreement with the labels", 0.58, 1.00, 0.50),
        ("picks the answer shown first", 0.90, 0.50, 0.50),
        ("same verdict in both orders", 0.20, 1.00, None),
        ("picks the longer answer", 0.60, None, None),
    ]
    fig, ax = plt.subplots(figsize=(8, 2.9), dpi=150)
    for i, (_name, value, ideal, rand) in enumerate(rows):
        ax.barh(i, value, color=QUERY, alpha=0.85, height=0.55)
        ax.text(value + 0.015, i, f"{value:.0%}", va="center", fontsize=9)
        if ideal is not None:
            ax.plot([ideal, ideal], [i - 0.35, i + 0.35], color=GOOD, linewidth=2.5)
        if rand is not None:
            ax.plot(
                [rand, rand],
                [i - 0.35, i + 0.35],
                color=GRAY,
                linewidth=1.5,
                linestyle=":",
            )
    ax.set_yticks(range(4), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.plot([], [], color=GOOD, linewidth=2.5, label="an ideal judge")
    ax.plot([], [], color=GRAY, linewidth=1.5, linestyle=":", label="a coin flip")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Qwen2.5-0.5B as a judge: mostly a position bias", fontsize=10)
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "judge_bias")


if __name__ == "__main__":
    task_families()
    nll_windows()
    tokenizer_split()
    ppl_vs_bpb()
    scoring_rules()
    hellaswag_rules()
    cloze_vs_mcf()
    arc_forms()
    extraction()
    pass_at_k_subsets()
    pass_at_k_bias()
    sandbox()
    token_boundary()
    print("McNemar cells (only char, only none):", paired_table())
    sample_size()
    benchmark_criteria()
    settings_variants()
    print("shared 13-grams:", ngram_overlap())
    chat_template()
    judge_bias()
    print("saved the figures of notebook 04")
