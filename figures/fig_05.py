"""Figures of notebook 05 (pretraining data). Run: .venv/bin/python figures/fig_05.py

The measured numbers come from the outputs of solutions/05_pretraining_data.ipynb.
Each function says which cell. The toy examples are computed here.
"""

from __future__ import annotations

import itertools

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

NB = "05"
GOOD = VALUE  # green: a page with label 1
BAD = HIGHLIGHT  # red: a page with label 0
GRAY = "#666666"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------- 1. the funnel
def pipeline_funnel():
    """The documents left after each stage (outputs of the language-ID and four_datasets cells)."""
    stages = [
        ("WET file 0 of CC-MAIN-2026-51", 22399, None, "the input"),
        ("English, p ≥ 0.65 (lid.176)", 8078, 50, "Section 1"),
        ('"raw": minus 50 labeled, 60 held-out', 7968, 49.1, "pool"),
        ('"filtered": Gopher + FineWeb rules', 1237, 11.2, "Section 3"),
        ('"dedup": exact + MinHash', 1228, 11.2, "Section 4"),
        ('"classified": top 50% by DCLM score', 614, 6.0, "Section 5"),
    ]
    colors = [MASKED, QUERY, QUERY, KEY, VALUE, OUTPUT]
    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=150)
    top = 22399
    for i, ((name, n, mb, section), color) in enumerate(zip(stages, colors)):
        y = len(stages) - 1 - i
        width = n / top
        ax.barh(y, width, left=(1 - width) / 2, height=0.72, color=color, alpha=0.85)
        mb_text = f",  {mb:g} MB" if mb is not None else ""
        share = f"  ({n / 7968:.0%} of raw)" if i >= 3 else ""
        ax.text(
            1.03,
            y,
            f"{n:,} docs{mb_text}{share}".replace(",", " ", 1 if n > 999 else 0),
            va="center",
            fontsize=9,
        )
        ax.text(-0.03, y, name, va="center", ha="right", fontsize=9)
        ax.text(1.62, y, section, va="center", ha="left", fontsize=8, color=GRAY)
    ax.set_xlim(-0.05, 1.75)
    ax.set_ylim(-0.6, len(stages) - 0.4)
    ax.axis("off")
    ax.set_title(
        "The funnel: each stage keeps a part of what the stage before it kept "
        "(bar width = documents)",
        fontsize=10.5,
    )
    save(fig, NB, "pipeline_funnel")


# --------------------------------------------------------------------- 2. WARC and WET
def warc_wet_layout():
    """A WARC file is a chain of gzip members; a range request cuts it at a member edge or inside one."""
    fig, ax = canvas(22, 9.6)
    text(
        ax,
        (11, 9.3),
        "WARC file i and WET file i hold the same pages; a 40 MiB prefix of the WARC is still usable",
        size=10.5,
        weight="bold",
    )
    members = [
        ("request  (page 7)", MASKED),
        ("response, id 7: headers + <html>…", KEY),
        ("metadata (page 7)", MASKED),
        ("request  (page 8)", MASKED),
        ("response, id 8: headers + <html>…", KEY),
        ("metadata (page 8)", MASKED),
        ("response, id 9: head… (cut)", "#F3C9A8"),
    ]
    text(ax, (4.3, 8.4), "WARC file i (974 MB)", size=10, weight="bold")
    for i, (name, color) in enumerate(members):
        y = 7.3 - i * 0.95
        box(ax, (0.3, y), 8, 0.8, name, color=color, size=8.5)
        text(ax, (8.6, y + 0.4), "gzip", size=7, color=GRAY, ha="left")
    ax.plot([0, 9.4], [1.45, 1.45], color=HIGHLIGHT, linestyle="--", linewidth=1.3)
    text(
        ax,
        (4.7, 0.9),
        "40 MiB range request ends here: iter_warc_html\nstops at the broken member, "
        "all members before it are whole",
        size=8,
        color=HIGHLIGHT,
    )
    text(ax, (17.3, 8.4), "WET file i (68 MB)", size=10, weight="bold")
    for i, page in enumerate([7, 8]):
        y = 5.9 - i * 2.4
        box(
            ax,
            (13.3, y),
            8,
            1.9,
            f"conversion record\nWARC-Refers-To: id {page}\n"
            "text: menu + prose + footer",
            color="#DCE6F2",
            size=8.5,
        )
    arrow(ax, (9.4, 6.75), (13.2, 6.85), color=QUERY, label="CC extracts text")
    arrow(ax, (9.4, 3.9), (13.2, 4.45), color=QUERY)
    text(
        ax,
        (17.3, 1.9),
        'the code joins the two on the id:\npage["id"] == doc["id"]',
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "warc_wet_layout")


# --------------------------------------------------------------------- 3. extractors
def extractor_blocks():
    """Which block of a toy page each extractor keeps (checked with the three dp functions)."""
    blocks = [
        ("<nav> Home Shop Contact </nav>", "menu (tag says so)", False, False),
        (
            '<div class="menu"><li>Sale</li><li>Cart</li>',
            "menu (no special tag)",
            True,
            False,
        ),
        ("<h1>About our shop</h1>", "title", True, True),
        ("<p>Our shop opened in 1990 in a small town…", "prose", True, True),
        ("<p>In 2005 we moved to a larger building…", "prose", True, True),
        ("<footer> © 2026 Bob's Tools | Privacy", "footer (tag)", False, False),
    ]
    fig, ax = canvas(22, 8.6)
    text(
        ax,
        (11, 8.35),
        "A tag-based extractor trusts the tag names; a main-content extractor judges each block",
        size=10.5,
        weight="bold",
    )
    text(ax, (4.6, 7.4), "the HTML blocks", size=9.5, weight="bold")
    text(ax, (14.6, 7.4), "simple (lxml)", size=9.5, weight="bold")
    text(ax, (19.4, 7.4), "trafilatura /\nresiliparse", size=9.5, weight="bold")
    for i, (html, kind, simple, main) in enumerate(blocks):
        y = 6.2 - i * 1.0
        is_prose = kind in ("prose", "title")
        box(
            ax,
            (0.2, y),
            9.0,
            0.8,
            html,
            color="#E8F1E8" if is_prose else "#F6E3E3",
            size=8,
        )
        text(ax, (10.9, y + 0.4), kind, size=8, color=GRAY)
        for x, keep in [(14.6, simple), (19.4, main)]:
            mark, color = ("kept", GOOD) if keep else ("dropped", BAD)
            if not keep and not is_prose and x == 14.6:
                mark = "dropped (tag)"
            text(ax, (x, y + 0.4), mark, size=9, color=color, weight="bold")
    text(
        ax,
        (11, 0.25),
        "The <div> menu has no boilerplate tag, so the simple extractor keeps 'Sale' and 'Cart'. "
        "Many real sites build their menus this way.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "extractor_blocks")


def extractor_results():
    """The table of the 🔬 cell of Section 2 as bars."""
    names = ["WET", "trafilatura", "resiliparse", "simple (lxml)"]
    mean_chars = [8229, 5333, 6705, 8203]
    short = [0.66, 0.37, 0.45, 0.64]
    seconds = [None, 0.94, 0.05, 0.07]
    colors = [MASKED, QUERY, KEY, WEIGHT]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), dpi=150)
    panels = [
        (mean_chars, "mean characters per page", "{:.0f}"),
        (short, "fraction of lines < 30 chars", "{:.2f}"),
        ([s or 0 for s in seconds], "time for 50 pages (s)", "{:.2f}"),
    ]
    for ax, (values, label, fmt) in zip(axes, panels):
        bars = ax.bar(names, values, color=colors, alpha=0.9)
        for bar, value, sec in zip(bars, values, seconds):
            shown = (
                "-" if (label.startswith("time") and sec is None) else fmt.format(value)
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                shown,
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(label, fontsize=9.5)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        ax.set_ylim(0, max(values) * 1.18)
        _clean(ax)
    fig.suptitle(
        "Measured on the 50 labeled pages: trafilatura cuts the most menu lines, "
        "resiliparse is ~19x faster",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "extractor_results")


# --------------------------------------------------------------------- 4. the two rates
def confusion_rates():
    """FineWeb rules on the trafilatura text: 5 of 20 good pages dropped, 15 of 30 bad pages dropped."""
    fig, ax = canvas(20, 8)
    text(
        ax,
        (10, 7.75),
        "Each rate reads ONE row: the FP rate is about good pages, the catch rate about bad pages",
        size=10.5,
        weight="bold",
    )
    text(ax, (7.5, 6.6), "the rule says", size=9.5, weight="bold")
    text(ax, (6.0, 5.9), "drop", size=9.5)
    text(ax, (9.0, 5.9), "keep", size=9.5)
    cells = [[5, 15], [15, 15]]
    colors = [[BAD, MASKED], [GOOD, MASKED]]
    for r, row_name in enumerate(["good (y = 1)", "bad (y = 0)"]):
        y = 4.2 - r * 1.8
        text(ax, (4.3, y + 0.8), row_name, size=9.5, ha="right")
        for c in range(2):
            ax.add_patch(
                plt.Rectangle(
                    (4.6 + c * 3, y),
                    2.8,
                    1.6,
                    color=colors[r][c],
                    alpha=0.8 if c == 0 else 0.6,
                )
            )
            text(
                ax,
                (6.0 + c * 3, y + 0.8),
                str(cells[r][c]),
                size=14,
                color="white" if c == 0 else TEXT,
                weight="bold",
            )
    text(ax, (0.4, 3.3), "your label", size=9.5, weight="bold", rotation=90)
    text(
        ax,
        (11.3, 5.0),
        "false positive rate = 5 / 20 = 25%\n(good pages that the rule throws away)",
        size=9.5,
        ha="left",
        color=BAD,
    )
    text(
        ax,
        (11.3, 3.2),
        "catch rate = 15 / 30 = 50%\n(bad pages that the rule throws away)",
        size=9.5,
        ha="left",
        color=GOOD,
    )
    text(
        ax,
        (10, 0.6),
        "FineWeb's 3 rules on the trafilatura text of the 50 labeled pages (test cell of Section 3). "
        "A rule that drops everything scores 100% on both.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "confusion_rates")


# --------------------------------------------------------------------- 5. FineWeb rules trace
def fineweb_rules_trace():
    """The three statistics of a 6-line shop page against the thresholds (dp.fineweb_filter agrees)."""
    lines = [
        "Home",
        "Shop",
        "About us",
        "Our store opened in 1990 in a small town.",
        "We sell tools and paint.",
        "Home",
    ]
    punct = [line.rstrip().endswith((".", "!", "?", '"', "'")) for line in lines]
    seen, dup = set(), []
    for line in lines:
        dup.append(line in seen)
        seen.add(line)
    short = [len(line) < 30 for line in lines]
    total = sum(len(line) for line in lines)
    stats = [
        ("rule 1: lines that end\nin punctuation", sum(punct) / len(lines), 0.12, "≤"),
        (
            "rule 2: characters in\nrepeated lines",
            sum(len(x) for x, d in zip(lines, dup) if d) / total,
            0.10,
            "≥",
        ),
        (
            "rule 3: lines shorter\nthan 30 characters",
            sum(short) / len(lines),
            0.67,
            "≥",
        ),
    ]
    fig = plt.figure(figsize=(14, 4.0), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.45)
    ax = fig.add_subplot(grid[0])
    ax.axis("off")
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0, 7.8)
    headers = ["line", "chars", "ends in\npunct.", "copy of\nearlier", "< 30\nchars"]
    xs = [0.1, 6.0, 7.3, 8.6, 9.8]
    for x, h in zip(xs, headers):
        ax.text(
            x,
            7.1,
            h,
            fontsize=8.5,
            weight="bold",
            ha="left" if x < 1 else "center",
            va="center",
        )
    for i, line in enumerate(lines):
        y = 6.2 - i * 1.0
        ax.text(0.1, y, f'"{line}"', fontsize=8.5, va="center")
        ax.text(6.0, y, str(len(line)), fontsize=8.5, ha="center", va="center")
        for x, flag in zip(xs[2:], [punct[i], dup[i], short[i]]):
            ax.text(
                x,
                y,
                "✓" if flag else "·",
                fontsize=10,
                ha="center",
                va="center",
                color=TEXT if flag else "#AAAAAA",
            )
    ax.set_title("a shop page with 6 non-empty lines", fontsize=10)
    ax2 = fig.add_subplot(grid[1])
    for i, (_name, value, tau, sign) in enumerate(stats):
        fires = value <= tau if sign == "≤" else value >= tau
        ax2.barh(i, value, color=BAD if fires else GOOD, alpha=0.85, height=0.45)
        ax2.plot([tau, tau], [i - 0.42, i + 0.3], color=TEXT, linewidth=2)
        ax2.text(
            tau + 0.01,
            i - 0.4,
            f"threshold: fires if {sign} {tau}",
            fontsize=7.5,
            ha="left",
            va="bottom",
        )
        verdict = "FIRES" if fires else "passes"
        ax2.text(
            max(value, tau) + 0.03,
            i + 0.05,
            f"{value:.2f}  {verdict}",
            fontsize=8.5,
            va="center",
            color=BAD if fires else GOOD,
            weight="bold",
        )
    ax2.set_yticks(range(3), [s[0] for s in stats], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("fraction", fontsize=9)
    _clean(ax2)
    ax2.set_title("the three FineWeb statistics", fontsize=10)
    fig.suptitle(
        'Two prose lines do not save the page: rule 3 fires, so fineweb_rules returns "fineweb_short_lines"',
        fontsize=10.5,
        y=1.03,
    )
    save(fig, NB, "fineweb_rules_trace")
    return stats


# --------------------------------------------------------------------- 6. rule rates
def rule_rates():
    """FP rate vs catch rate of each rule set, on WET and on trafilatura text (🔬 cell of Section 3)."""
    rules = {
        "Gopher quality": ((0.05, 0.23), (0.05, 0.40)),
        "Gopher repetition": ((0.35, 0.37), (0.10, 0.17)),
        "C4 (all rules)": ((0.15, 0.53), (0.35, 0.70)),
        "C4 bad words only": ((0.15, 0.13), (0.15, 0.13)),
        "FineWeb (3 rules)": ((0.40, 0.70), (0.25, 0.50)),
    }
    fig, ax = plt.subplots(figsize=(7.8, 5.2), dpi=150)
    ax.plot([0, 1], [0, 1], color="#BBBBBB", linestyle="--", linewidth=1)
    ax.text(
        0.47,
        0.42,
        "random rule: drops good and bad alike",
        fontsize=7.5,
        color=GRAY,
        rotation=33,
        ha="center",
    )
    offsets = {
        "Gopher quality": (0.012, 0.0),
        "Gopher repetition": (0.012, -0.03),
        "C4 (all rules)": (0.012, 0.015),
        "C4 bad words only": (0.012, -0.03),
        "FineWeb (3 rules)": (0.012, -0.035),
    }
    for (name, (wet, traf)), color in zip(rules.items(), HEAD_COLORS):
        ax.scatter(
            *wet, color=color, marker="o", s=45, facecolors="white", linewidths=1.6
        )
        ax.scatter(*traf, color=color, marker="o", s=45)
        if wet != traf:
            ax.annotate(
                "",
                traf,
                wet,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, alpha=0.8),
            )
        dx, dy = offsets[name]
        ax.text(traf[0] + dx, traf[1] + dy, name, fontsize=8.5, color=color)
    ax.scatter([], [], color=TEXT, facecolors="white", label="on WET text")
    ax.scatter([], [], color=TEXT, label="on trafilatura text")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("false positive rate: good pages removed (want low)", fontsize=9)
    ax.set_ylabel("catch rate: bad pages removed (want high)", fontsize=9)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 0.8)
    ax.text(0.01, 0.77, "better ↖", fontsize=9, color=GOOD, weight="bold")
    _clean(ax)
    ax.set_title(
        "Each rule set on 20 good + 30 bad pages; arrows: WET → trafilatura\n"
        "(one good page = 5 points on the x axis)",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, NB, "rule_rates")


# --------------------------------------------------------------------- 7. shingles
def shingles_jaccard():
    """3-word shingles of two sentences that differ in one word: J = 4 / 6."""
    a = ["the", "shop", "sells", "red", "shoes", "for", "men"]
    b = ["the", "shop", "sells", "red", "shoes", "for", "women"]
    sa = [" ".join(a[i : i + 3]) for i in range(len(a) - 2)]
    sb = [" ".join(b[i : i + 3]) for i in range(len(b) - 2)]
    common = [s for s in sa if s in sb]
    only_a = [s for s in sa if s not in sb]
    only_b = [s for s in sb if s not in sa]
    jac = len(common) / len(set(sa) | set(sb))
    fig, ax = canvas(20, 8.2)
    text(
        ax,
        (10, 7.95),
        f"Shingles: one changed word changes only the shingles that contain it  (J = 4/6 = {jac:.2f})",
        size=10.5,
        weight="bold",
    )
    text(ax, (10, 7.1), "A = " + " ".join(a), size=9.5, color=QUERY)
    text(ax, (10, 6.55), "B = " + " ".join(b), size=9.5, color=KEY)
    from matplotlib.patches import Ellipse

    ax.add_patch(Ellipse((7.6, 3.2), 9.4, 5.4, color=QUERY, alpha=0.18))
    ax.add_patch(Ellipse((12.4, 3.2), 9.4, 5.4, color=KEY, alpha=0.18))
    text(ax, (3.6, 5.7), "S_A", size=11, color=QUERY, weight="bold")
    text(ax, (16.4, 5.7), "S_B", size=11, color=KEY, weight="bold")
    for i, s in enumerate(common):
        text(ax, (10, 4.6 - i * 0.8), f'"{s}"', size=8.5)
    text(ax, (4.6, 3.2), f'"{only_a[0]}"', size=8.5, color=QUERY)
    text(ax, (15.4, 3.2), f'"{only_b[0]}"', size=8.5, color=KEY)
    text(
        ax,
        (10, 0.1),
        "intersection: 4 shingles    union: 6 shingles    "
        "FineWeb uses 5-word shingles, so one word touches at most 5",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "shingles_jaccard")
    return jac


# --------------------------------------------------------------------- 8. MinHash table
def minhash_table():
    """The (k, m) table h_j(x) for p = 7, and the row minima over S_A and over S_B."""
    p = 7
    a = np.array([1, 2, 3])
    c = np.array([0, 1, 0])
    xs = np.array([1, 2, 3, 4])
    in_a = [True, True, True, False]
    in_b = [False, True, True, True]
    table = (a[:, None] * xs[None, :] + c[:, None]) % p  # (k, m)
    sig_a = [int(table[j][np.array(in_a)].min()) for j in range(3)]
    sig_b = [int(table[j][np.array(in_b)].min()) for j in range(3)]
    fig, ax = canvas(24, 9.4)
    text(
        ax,
        (12, 9.15),
        "MinHash: build the table h_j(x) for every hash j and shingle x, then take the minimum of each row",
        size=10.5,
        weight="bold",
    )
    # header: the shingles and their membership
    for i, (x, ia, ib) in enumerate(zip(xs, in_a, in_b)):
        who = "A B" if ia and ib else ("A" if ia else "B")
        color = OUTPUT if ia and ib else (QUERY if ia else KEY)
        text(ax, (7.5 + i, 7.75), f"x={x}", size=8.5)
        text(ax, (7.5 + i, 7.2), who, size=8.5, color=color, weight="bold")
    for j in range(3):
        y = 5.6 - j * 1.4
        text(
            ax,
            (6.7, y + 0.5),
            f"h_{j}(x) = ({a[j]}x + {c[j]}) mod 7",
            size=8.5,
            ha="right",
        )
        union_min = int(np.argmin(table[j]))
        cell_colors = [[HIGHLIGHT if i == union_min else MASKED for i in range(4)]]
        matrix(
            ax,
            (7.0, y),
            1,
            4,
            values=[[int(v) for v in table[j]]],
            cell_colors=cell_colors,
            alpha=0.9,
        )
        for col, sig, color in [(12.4, sig_a, QUERY), (14.6, sig_b, KEY)]:
            matrix(ax, (col, y), 1, 1, values=[[sig[j]]], color=color)
        equal = sig_a[j] == sig_b[j]
        winner = xs[union_min]
        where = "in both" if in_a[union_min] and in_b[union_min] else "only in A"
        text(
            ax,
            (17.0, y + 0.5),
            f"{'equal' if equal else 'differ'}: smallest h of the union is x={winner} ({where})",
            size=8.5,
            ha="left",
            color=GOOD if equal else BAD,
        )
    text(ax, (9.0, 2.45), "table: shape (k, m) = (3, 4)", size=8, color=GRAY)
    text(ax, (12.9, 7.2), "min over\nS_A", size=8.5, color=QUERY)
    text(ax, (15.1, 7.2), "min over\nS_B", size=8.5, color=KEY)
    text(
        ax,
        (12, 1.2),
        f"sig(A) = {tuple(sig_a)}   sig(B) = {tuple(sig_b)}   →  equal in 2 of 3  →  "
        "estimate 0.67    (true J = |{2,3}| / |{1,2,3,4}| = 0.5)",
        size=9.5,
    )
    text(
        ax,
        (12, 0.35),
        "red = the shingle with the smallest hash in the union. The minima agree exactly "
        "when that shingle is in both sets.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "minhash_table")
    return table, sig_a, sig_b


# --------------------------------------------------------------------- 9. signature matrix
def signature_matrix():
    """The (n, k) signature matrix cut into b bands of r columns (FineWeb: k = 112 = 14 x 8)."""
    fig, ax = canvas(26, 8.4)
    text(
        ax,
        (13, 8.15),
        "All signatures stacked: sigs has shape (n, k), and band t is the columns t·r … (t+1)·r − 1",
        size=10.5,
        weight="bold",
    )
    rng = np.random.default_rng(4)
    n, b, r = 5, 4, 4
    sigs = rng.integers(10, 99, (n, b * r))
    sigs[1, 4:8] = sigs[3, 4:8]  # docs 1 and 3 agree on band 1
    colors = [[HEAD_COLORS[col // r] for col in range(b * r)] for _ in range(n)]
    matrix(
        ax,
        (3.5, 1.9),
        n,
        b * r,
        values=sigs.tolist(),
        cell_colors=colors,
        alpha=0.55,
        fontsize=7.5,
    )
    for row in range(n):
        text(ax, (3.1, 1.9 + n - 1 - row + 0.5), f"doc {row}", size=8.5, ha="right")
    for t in range(b):
        text(
            ax,
            (3.5 + t * r + r / 2, 7.25),
            f"band {t}: cols {t * r}–{t * r + r - 1}",
            size=8.5,
            color=HEAD_COLORS[t],
            weight="bold",
        )
    for row in (1, 3):
        ax.add_patch(
            plt.Rectangle(
                (3.5 + 4, 1.9 + n - 1 - row),
                4,
                1,
                fill=False,
                edgecolor=HIGHLIGHT,
                linewidth=2.2,
            )
        )
    text(
        ax,
        (13, 1.1),
        "shape (n, b·r) = (5, 16) here, b = 4 bands of r = 4.   Docs 1 and 3 agree on all of band 1 "
        "(red), so they become a candidate pair.",
        size=8.5,
    )
    text(
        ax,
        (13, 0.4),
        "FineWeb: k = 112 values per document, b = 14 bands of r = 8.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "signature_matrix")


# --------------------------------------------------------------------- 10. LSH buckets
def _lsh_pairs(sigs, b, r):
    pairs, buckets_by_band = set(), []
    for band in range(b):
        buckets = {}
        for doc, row in enumerate(sigs[:, band * r : (band + 1) * r]):
            buckets.setdefault(tuple(int(v) for v in row), []).append(doc)
        buckets_by_band.append(buckets)
        for docs in buckets.values():
            pairs.update(itertools.combinations(docs, 2))
    return pairs, buckets_by_band


def lsh_buckets():
    """The 4 signatures of the check of Exercise 3, b = 2 bands of r = 2, and the buckets."""
    sigs = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4], [5, 5, 5, 5]])
    pairs, buckets_by_band = _lsh_pairs(sigs, 2, 2)
    assert pairs == {(0, 1), (0, 2)}
    fig, ax = canvas(24, 10)
    text(
        ax,
        (12, 9.75),
        "LSH: one dict per band, keyed by the r values. Documents in the same bucket form pairs.",
        size=10.5,
        weight="bold",
    )
    colors = [[HEAD_COLORS[col // 2] for col in range(4)] for _ in range(4)]
    matrix(ax, (2.0, 3.6), 4, 4, values=sigs.tolist(), cell_colors=colors, alpha=0.6)
    for row in range(4):
        text(ax, (1.7, 3.6 + 3 - row + 0.5), f"doc {row}", size=8.5, ha="right")
    text(ax, (3.0, 7.9), "band 0", size=9, color=HEAD_COLORS[0], weight="bold")
    text(ax, (5.0, 7.9), "band 1", size=9, color=HEAD_COLORS[1], weight="bold")
    text(ax, (4.0, 3.0), "sigs: (n, b·r) = (4, 4)", size=8.5, color=GRAY)
    for band, x0 in [(0, 9.0), (1, 16.5)]:
        text(
            ax,
            (x0 + 3, 8.4),
            f"buckets of band {band}",
            size=9.5,
            color=HEAD_COLORS[band],
            weight="bold",
        )
        for i, (key, docs) in enumerate(buckets_by_band[band].items()):
            y = 6.9 - i * 1.7
            many = len(docs) > 1
            box(
                ax,
                (x0, y),
                6,
                1.0,
                f"key {key}:  docs {docs}",
                color="#FBE3E3" if many else "#F2F2F2",
                edge=HIGHLIGHT if many else "#AAAAAA",
                size=9,
            )
            if many:
                text(
                    ax,
                    (x0 + 3, y - 0.3),
                    f"→ pair {tuple(docs)}",
                    size=8.5,
                    color=HIGHLIGHT,
                    weight="bold",
                )
    text(
        ax,
        (12, 1.6),
        "candidate pairs = {(0, 1), (0, 2)}.  The key (5, 5) appears in both bands, "
        "but each band is its own dict.",
        size=9.5,
    )
    text(
        ax,
        (12, 0.8),
        "No pair is ever compared directly: one pass per band, O(n·b). Pair (1, 2) is never looked at.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "lsh_buckets")


# --------------------------------------------------------------------- 11. clusters
def union_find_clusters():
    """Candidate pairs (0,3), (3,5), (2,4) on 6 documents give 3 clusters: 3 documents removed."""
    pairs = [(0, 3), (3, 5), (2, 4)]
    parent = list(range(6))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(6)]
    fig, ax = canvas(20, 6.6)
    text(
        ax,
        (10, 6.35),
        "Union-find joins candidate pairs into clusters, and each cluster keeps its first document",
        size=10.5,
        weight="bold",
    )
    pos = {
        0: (2, 3.5),
        3: (5, 3.5),
        5: (8, 3.5),
        2: (11.5, 3.5),
        4: (14.5, 3.5),
        1: (17.5, 3.5),
    }
    root_color = {0: QUERY, 2: KEY, 1: VALUE}
    for i, j in pairs:
        ax.plot(*zip(pos[i], pos[j]), color=GRAY, linewidth=2, zorder=1)
    arrow(ax, (2.2, 4.1), (7.8, 4.1), color=HIGHLIGHT, style="-", curve=-0.35)
    text(
        ax,
        (5, 5.45),
        "(0, 5) was never a candidate,\nbut 0 and 5 share a cluster",
        size=7.5,
        color=HIGHLIGHT,
    )
    for doc, (x, y) in pos.items():
        color = root_color[roots[doc]]
        kept = roots[doc] == doc
        ax.add_patch(plt.Circle((x, y), 0.55, color="white", zorder=2))
        ax.add_patch(
            plt.Circle((x, y), 0.55, color=color, alpha=0.9 if kept else 0.35, zorder=2)
        )
        text(
            ax,
            (x, y),
            str(doc),
            size=11,
            color="white" if kept else TEXT,
            weight="bold",
            zorder=3,
        )
        text(
            ax,
            (x, y - 0.95),
            "kept" if kept else "removed",
            size=8,
            color=TEXT if kept else GRAY,
        )
    text(ax, (5, 1.6), "cluster {0, 3, 5}, root 0", size=9, color=QUERY)
    text(ax, (13, 1.6), "cluster {2, 4}, root 2", size=9, color=KEY)
    text(ax, (17.5, 1.6), "{1}, root 1", size=9, color=VALUE)
    text(
        ax,
        (10, 0.5),
        f"roots = {roots}:  6 documents, {len(set(roots))} clusters  →  MinHash removes "
        f"6 − {len(set(roots))} = {6 - len(set(roots))}",
        size=9,
    )
    save(fig, NB, "union_find_clusters")
    return roots


# --------------------------------------------------------------------- 12. S-curve
def s_curve(s, b, r):
    return 1 - (1 - np.asarray(s, dtype=float) ** r) ** b


def s_curve_steps():
    """How 1 - (1 - s^r)^b builds the S, for b = 14, r = 8: one band, then 14 chances."""
    s = np.linspace(0, 1, 301)
    b, r = 14, 8
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    ax.plot(s, s**r, color=KEY, linewidth=2, label="s^8: one band matches (strict)")
    ax.plot(
        s,
        s_curve(s, b, r),
        color=QUERY,
        linewidth=2.5,
        label="1 − (1 − s^8)^14: at least one of 14 bands",
    )
    ax.plot(
        s,
        s,
        color="#BBBBBB",
        linestyle="--",
        linewidth=1,
        label="s: one single row matches",
    )
    for sv in (0.5, 0.7, 0.8):
        p = float(s_curve(sv, b, r))
        ax.scatter([sv], [p], color=QUERY, zorder=3, s=25)
        ax.text(
            sv + 0.015 if sv == 0.8 else sv - 0.012,
            p - 0.06 if sv == 0.8 else p + 0.045,
            f"s={sv}: {p:.3f}",
            fontsize=8,
            ha="left" if sv == 0.8 else "right",
            color=QUERY,
        )
        ax.scatter([sv], [sv**r], color=KEY, zorder=3, s=18)
        ax.text(sv + 0.012, sv**r - 0.055, f"{sv**r:.4f}", fontsize=7.5, color=KEY)
    star = (1 / b) ** (1 / r)
    ax.axvline(star, color=GRAY, linestyle=":", linewidth=1)
    ax.text(
        star - 0.01,
        0.97,
        f"s* = (1/14)^(1/8) = {star:.2f}",
        fontsize=8,
        ha="right",
        color=GRAY,
    )
    ax.set_xlabel("Jaccard similarity s of a pair", fontsize=9)
    ax.set_ylabel("probability", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    _clean(ax)
    ax.set_title(
        "The power s^r pushes the curve right (all 8 rows must agree); "
        "the 14 bands pull it back up",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, NB, "s_curve_steps")


def s_curve_family():
    """S-curves for several (b, r) with k = 112, and the cost of Exercise 4b for each divisor r."""
    s = np.linspace(0, 1, 301)
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(12.5, 4.2), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]}
    )
    settings = [(112, 1), (28, 4), (14, 8), (8, 14), (4, 28)]
    for (b, r), color in zip(settings, HEAD_COLORS):
        star = (1 / b) ** (1 / r)
        lw = 2.8 if (b, r) == (14, 8) else 1.6
        ax.plot(
            s,
            s_curve(s, b, r),
            color=color,
            linewidth=lw,
            label=f"b={b}, r={r}   s*≈{star:.2f}",
        )
    ax.plot(
        s,
        s_curve(s, 450, 20),
        "k--",
        linewidth=1.2,
        label="RefinedWeb b=450, r=20 (k=9000)",
    )
    ax.axvspan(0, 0.5, color=BAD, alpha=0.05)
    ax.axvspan(0.9, 1, color=GOOD, alpha=0.07)
    ax.text(0.25, 0.5, "want ~0 here\n(not copies)", ha="center", fontsize=8, color=BAD)
    ax.text(0.95, 0.35, "want ~1\n(copies)", ha="center", fontsize=8, color=GOOD)
    ax.set_xlabel("Jaccard similarity s", fontsize=9)
    ax.set_ylabel("P(candidate pair)", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("k = 112 hashes, split in different ways", fontsize=10)
    _clean(ax)
    # Exercise 4b: the cost for every r that divides 112, between s_lo = 0.5 and s_hi = 0.9.
    rs = [r for r in range(1, 113) if 112 % r == 0]
    false_c = [float(s_curve(0.5, 112 // r, r)) for r in rs]
    missed = [1 - float(s_curve(0.9, 112 // r, r)) for r in rs]
    xs = np.arange(len(rs))
    ax2.bar(xs, false_c, color=BAD, alpha=0.8, label="false candidate at s = 0.5")
    ax2.bar(
        xs,
        missed,
        bottom=false_c,
        color=OUTPUT,
        alpha=0.8,
        label="missed copy at s = 0.9",
    )
    best = int(np.argmin(np.add(false_c, missed)))
    ax2.text(
        xs[best],
        false_c[best] + missed[best] + 0.04,
        "best",
        ha="center",
        fontsize=8.5,
        color=TEXT,
        weight="bold",
    )
    ax2.set_xticks(xs, [f"{112 // r}×{r}" for r in rs], fontsize=7.5, rotation=45)
    ax2.set_xlabel("b × r", fontsize=9)
    ax2.set_ylabel("cost", fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.legend(fontsize=7.5, loc="upper center")
    ax2.set_title(
        "Exercise 4b: cost of each (b, r), s_lo = 0.5, s_hi = 0.9", fontsize=10
    )
    _clean(ax2)
    fig.tight_layout()
    save(fig, NB, "s_curve_family")
    return rs[best], [round(f + m, 3) for f, m in zip(false_c, missed)]


# --------------------------------------------------------------------- 13. dedup scope
def dedup_scope():
    """Global dedup from the newest crawl to the oldest leaves mostly spam in the old crawls."""
    fig, ax = canvas(22, 8.2)
    text(
        ax,
        (11, 7.95),
        "Global dedup walks from the newest crawl back; a page survives only in the newest crawl that has it",
        size=10.5,
        weight="bold",
    )
    crawls = ["crawl 2013 (oldest)", "crawl 2018", "crawl 2023 (newest, seen first)"]
    pages = [
        ("good page wiki-x", GOOD, [1, 1, 1]),
        ("good page news-y", GOOD, [1, 1, 0]),
        ("spam page spam-1", BAD, [1, 0, 0]),
        ("spam page spam-2", BAD, [0, 1, 0]),
    ]
    for c, name in enumerate(crawls):
        text(ax, (8.0 + c * 4.6, 6.9), name, size=9, weight="bold")
    for p, (name, color, present) in enumerate(pages):
        y = 5.7 - p * 1.1
        text(ax, (4.8, y + 0.4), name, size=9, ha="right", color=color)
        newest = max(i for i, v in enumerate(present) if v)
        for c, v in enumerate(present):
            x = 6.3 + c * 4.6
            if not v:
                text(ax, (x + 1.7, y + 0.4), "-", size=10, color="#BBBBBB")
                continue
            kept = c == newest
            box(
                ax,
                (x, y),
                3.4,
                0.8,
                "kept" if kept else "removed (seen later)",
                color=color if kept else "#F2F2F2",
                edge=color,
                size=8.5,
                text_color="white" if kept else GRAY,
            )
    ax.add_patch(
        plt.Rectangle(
            (6.0, 1.3),
            4.0,
            5.45,
            fill=False,
            edgecolor=OUTPUT,
            linewidth=1.5,
            linestyle="--",
        )
    )
    text(
        ax,
        (11, 0.75),
        "What global dedup leaves of crawl 2013: spam-1 only.   What per-crawl dedup leaves: "
        "wiki-x, news-y, spam-1.",
        size=9,
        color=OUTPUT,
    )
    text(
        ax,
        (11, 0.15),
        "Good pages live for years and are crawled again; spam is new each month, so it is unique "
        "and survives.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "dedup_scope")


# --------------------------------------------------------------------- 14. perplexity
def perplexity_result():
    """Mean NLL of good/bad/spam, and the CCNet thirds (🔬 cell of the perplexity section)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.5), dpi=150)
    names = ["good pages", "bad pages", "repeated spam"]
    vals = [3.09, 3.26, 0.38]
    bars = ax.bar(names, vals, color=[GOOD, BAD, WEIGHT], alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.05,
            f"{v:.2f}",
            ha="center",
            fontsize=9,
        )
    ax.set_ylabel("mean NLL (nats / token)", fontsize=9)
    ax.set_ylim(0, 3.8)
    ax.set_title("SmolLM2-135M: spam that repeats is the 'best' text", fontsize=10)
    _clean(ax)
    thirds = ["head\n(lowest NLL)", "middle", "tail\n(highest NLL)"]
    good_share = [0.29, 0.56, 0.35]
    counts = [17, 16, 17]
    bars = ax2.bar(thirds, good_share, color=QUERY, alpha=0.8)
    for bar, v, n in zip(bars, good_share, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.0%} of {n}",
            ha="center",
            fontsize=9,
        )
    ax2.axhline(0.40, color=GRAY, linestyle="--", linewidth=1)
    ax2.text(
        0.5,
        0.41,
        "all 50 pages: 40% good",
        fontsize=8,
        color=GRAY,
        ha="center",
        va="bottom",
    )
    ax2.set_ylabel("fraction of good pages", fontsize=9)
    ax2.set_ylim(0, 0.7)
    ax2.set_title(
        "CCNet split into thirds: the head is not the best third", fontsize=10
    )
    _clean(ax2)
    fig.tight_layout()
    save(fig, NB, "perplexity_result")


# --------------------------------------------------------------------- 15. AUC
def auc_pairs():
    """AUC = the fraction of (good, bad) pairs in the right order: 5 of 6 in this example."""
    good = {"g1": 0.9, "g2": 0.4}
    bad = {"b1": 0.6, "b2": 0.3, "b3": 0.2}
    fig = plt.figure(figsize=(11, 3.4), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.3)
    ax = fig.add_subplot(grid[0])
    for name, v in good.items():
        ax.scatter(v, 1, color=GOOD, s=120, zorder=3)
        ax.text(v, 1.18, f"{name}\n{v}", ha="center", fontsize=8.5, color=GOOD)
    for name, v in bad.items():
        ax.scatter(v, 0, color=BAD, s=120, zorder=3)
        ax.text(v, -0.42, f"{name}\n{v}", ha="center", fontsize=8.5, color=BAD)
    ax.set_yticks([0, 1], ["bad", "good"])
    ax.set_ylim(-0.7, 1.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("score", fontsize=9)
    _clean(ax)
    ax.set_title("5 pages on the score axis", fontsize=10)
    ax2 = fig.add_subplot(grid[1])
    ok = np.array([[gv > bv for bv in bad.values()] for gv in good.values()])
    ax2.imshow(ok, cmap="RdYlGn", vmin=-0.3, vmax=1.3)
    for i in range(2):
        for j in range(3):
            ax2.text(
                j, i, "✓" if ok[i, j] else "✗", ha="center", va="center", fontsize=14
            )
    ax2.set_xticks(range(3), list(bad))
    ax2.set_yticks(range(2), list(good))
    ax2.set_title(
        f"every (good, bad) pair: AUC = {ok.sum()}/6 = {ok.mean():.2f}", fontsize=10
    )
    fig.suptitle(
        "AUC: the chance that a random good page scores above a random bad page (0.5 = coin flip)",
        fontsize=10.5,
        y=1.03,
    )
    save(fig, NB, "auc_pairs")
    return ok.mean()


def classifier_auc():
    """The AUC of every score on the 50 labels (outputs of Exercises 5, 6 and the ensemble cell)."""
    names = [
        "-perplexity\n(SmolLM2-135M)",
        "edu student\n(TF-IDF ridge)",
        "max(DCLM, edu)\nbuckets",
        "DCLM fastText",
    ]
    vals = [0.54, 0.70, 0.75, 0.79]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    bars = ax.barh(names, vals, color=[WEIGHT, KEY, OUTPUT, QUERY], alpha=0.85)
    for bar, v in zip(bars, vals):
        ax.text(
            v + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}",
            va="center",
            fontsize=9,
        )
    ax.axvline(0.5, color=GRAY, linestyle="--", linewidth=1)
    ax.text(0.505, 3.45, "random", fontsize=8, color=GRAY)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUC against the 50 hand labels", fontsize=9)
    ax.set_title(
        "No score saw a labeled web page, yet the classifiers rank them well",
        fontsize=10,
    )
    _clean(ax)
    fig.tight_layout()
    save(fig, NB, "classifier_auc")


# --------------------------------------------------------------------- 16. fastText
def fasttext_flow():
    """DCLM classifier: two piles of text, a bag of words and bigrams, one linear layer."""
    fig, ax = canvas(24, 7.4)
    text(
        ax,
        (12, 7.15),
        "DCLM: 'quality' means 'looks like the positive pile'. fastText sees which words occur, not their order",
        size=10.5,
        weight="bold",
    )
    box(
        ax,
        (0.2, 4.6),
        6.2,
        1.2,
        "positives 'hq': OpenHermes\n+ ELI5 answers (2 000)",
        color="#DCE6F2",
        size=8.5,
    )
    box(
        ax,
        (0.2, 2.8),
        6.2,
        1.2,
        "negatives: random English\nweb pages (2 000)",
        color="#F6E3E3",
        size=8.5,
    )
    box(
        ax,
        (8.2, 3.6),
        3.6,
        1.4,
        "train fastText\n(wordNgrams=2)",
        color="#EEEEEE",
        size=8.5,
    )
    arrow(ax, (6.5, 5.2), (8.1, 4.5))
    arrow(ax, (6.5, 3.4), (8.1, 4.1))
    box(
        ax,
        (13.6, 3.6),
        4.2,
        1.4,
        "P(hq | page)\nfor every web page",
        color="#E6E0F2",
        size=8.5,
    )
    arrow(ax, (11.9, 4.3), (13.5, 4.3))
    box(
        ax,
        (19.6, 3.6),
        4.2,
        1.4,
        "keep the top 10% (DCLM)\nor top 50% (Section 8)",
        color="#E6E0F2",
        size=8.5,
    )
    arrow(ax, (17.9, 4.3), (19.5, 4.3))
    text(
        ax,
        (12, 1.85),
        '"why do colors combine"  →  {why, do, colors, combine, why do, do colors, colors combine}',
        size=9,
    )
    text(
        ax,
        (12, 1.15),
        "→  mean of 7 learned vectors  →  linear layer  →  softmax  →  P(hq)",
        size=9,
    )
    text(
        ax,
        (12, 0.3),
        "The positive pile defines the target; a different pile gives a different idea of quality.",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "fasttext_flow")


# --------------------------------------------------------------------- 17. teacher and student
def annotator_result():
    """Digit probabilities -> expected score, and the measured tiny-annotator means (Exercise 6 check)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150)
    p = np.array([0.1, 0.2, 0.4, 0.2, 0.1, 0.0])
    ax.bar(range(6), p, color=QUERY, alpha=0.85)
    for k, v in enumerate(p):
        ax.text(k, v + 0.01, f"{v:.1f}", ha="center", fontsize=8.5)
    score = float((np.arange(6) * p).sum())
    ax.axvline(score, color=HIGHLIGHT, linewidth=2)
    ax.text(score + 0.55, 0.45, f"Σ k·p(k) = {score:.1f}", color=HIGHLIGHT, fontsize=9)
    ax.set_xlabel('digit k after "Educational score: "', fontsize=9)
    ax.set_ylabel("p(k), renormalized over 0…5", fontsize=9)
    ax.set_ylim(0, 0.5)
    ax.set_title("one forward pass → a smooth score (an example)", fontsize=10)
    _clean(ax)
    teacher = np.arange(5)
    tiny = [2.57, 2.54, 2.66, 2.66, 2.71]  # output of the Exercise 6 check
    ax2.plot(
        teacher,
        teacher,
        color="#BBBBBB",
        linestyle="--",
        label="a perfect copy of the 70B labels",
    )
    ax2.plot(
        teacher, tiny, "o-", color=HIGHLIGHT, label="SmolLM2-360M, mean of 6 pages"
    )
    for t, v in zip(teacher, tiny):
        ax2.text(t, v + 0.22, f"{v:.2f}", ha="center", fontsize=8, color=HIGHLIGHT)
    ax2.set_xlabel("Llama-3-70B score of the page", fontsize=9)
    ax2.set_ylabel("tiny annotator score", fontsize=9)
    ax2.set_xticks(teacher)
    ax2.set_ylim(-0.2, 4.5)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_title(
        "measured: the 360M model gives every page ~2.6 (Spearman 0.21)", fontsize=10
    )
    _clean(ax2)
    fig.tight_layout()
    save(fig, NB, "annotator_result")


def teacher_student():
    """FineWeb-Edu: a slow teacher labels a sample, a fast student copies it on everything."""
    fig, ax = canvas(24, 5.6)
    text(
        ax,
        (12, 5.35),
        "FineWeb-Edu: an expensive teacher labels a sample once; a cheap student copies it at web scale",
        size=10.5,
        weight="bold",
    )
    box(ax, (0.2, 2.4), 3.6, 1.4, "460 000\nweb pages", color="#F2F2F2", size=9)
    box(
        ax,
        (5.2, 2.4),
        5.0,
        1.4,
        "Llama-3-70B-Instruct\n+ additive prompt",
        color="#F6E3E3",
        size=9,
    )
    box(
        ax,
        (11.8, 2.4),
        5.0,
        1.4,
        "student: embeddings\n+ regression head",
        color="#DCE6F2",
        size=9,
    )
    box(
        ax,
        (18.4, 2.4),
        5.4,
        1.4,
        "score all of FineWeb\n(billions of pages)",
        color="#E6E0F2",
        size=9,
    )
    arrow(ax, (3.9, 3.1), (5.1, 3.1))
    arrow(ax, (10.3, 3.1), (11.7, 3.1))
    text(ax, (11.0, 4.3), "labels 0…5", size=8.5)
    arrow(ax, (16.9, 3.1), (18.3, 3.1))
    text(ax, (7.7, 1.8), "slow, reads well", size=8.5, color=BAD)
    text(ax, (14.3, 1.8), "fast, never reads the prompt", size=8.5, color=QUERY)
    text(
        ax,
        (12, 0.55),
        "This notebook: can a 360M model be the teacher (no: Spearman 0.21)? "
        "Can a TF-IDF student copy the 70B teacher (yes: 0.64)?",
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "teacher_student")


# --------------------------------------------------------------------- 18. ensemble
def ensemble_buckets():
    """Toy rank buckets and the max, then the measured recall/precision (ensemble cell)."""
    fig = plt.figure(figsize=(13, 3.9), dpi=150)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.3)
    ax = fig.add_subplot(grid[0])
    docs = ["a", "b", "c", "d", "e"]
    dclm = np.array([0.95, 0.80, 0.40, 0.10, 0.30])
    edu = np.array([1.1, 2.9, 2.5, 1.5, 0.2])

    def buckets(x):
        return np.argsort(np.argsort(x)) * 5 // len(x)

    bd, be = buckets(dclm), buckets(edu)
    bm = np.maximum(bd, be)
    table = np.stack([bd, be, bm], axis=1)
    colors = np.where(table >= 3, 1.0, 0.25)
    ax.imshow(colors, cmap="Purples", vmin=0, vmax=1.3, aspect="auto")
    for i in range(5):
        raw = [f"{dclm[i]:.2f}", f"{edu[i]:.1f}", ""]
        for j in range(3):
            label = f"{table[i, j]}" + (f"  ({raw[j]})" if raw[j] else "")
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color="white" if table[i, j] >= 3 else TEXT,
            )
    ax.set_xticks(
        range(3), ["DCLM bucket\n(raw score)", "edu bucket\n(raw score)", "max"]
    )
    ax.set_yticks(range(5), [f"doc {d}" for d in docs])
    kept = (table >= 3).sum(axis=0)
    ax.set_title(
        f"5 buckets, keep bucket ≥ 3 (dark): DCLM keeps {kept[0]}, edu {kept[1]}, max {kept[2]}",
        fontsize=9.5,
    )
    ax2 = fig.add_subplot(grid[1])
    names = ["DCLM", "edu student", "-perplexity", "max(DCLM, edu)"]
    recall = [0.35, 0.40, 0.20, 0.60]
    precision = [0.58, 0.67, 0.33, 0.60]
    kept_n = [12, 12, 12, 20]
    x = np.arange(4)
    ax2.bar(x - 0.2, recall, 0.4, color=GOOD, alpha=0.85, label="recall of good pages")
    ax2.bar(x + 0.2, precision, 0.4, color=QUERY, alpha=0.85, label="precision")
    for xi, r, p, n in zip(x, recall, precision, kept_n):
        ax2.text(xi - 0.2, r + 0.015, f"{r:.0%}", ha="center", fontsize=7.5)
        ax2.text(xi + 0.2, p + 0.015, f"{p:.0%}", ha="center", fontsize=7.5)
        ax2.text(xi, -0.11, f"keeps {n}", ha="center", fontsize=7.5, color=GRAY)
    ax2.set_xticks(x, names, fontsize=8)
    ax2.set_ylim(0, 0.85)
    ax2.legend(fontsize=7.5, loc="upper left")
    ax2.set_title("measured on 50 pages, buckets of 20, keep ≥ 15", fontsize=9.5)
    _clean(ax2)
    fig.suptitle(
        "Rank buckets put different scores on one scale; the max keeps a page if ANY classifier likes it",
        fontsize=10.5,
        y=1.02,
    )
    save(fig, NB, "ensemble_buckets")
    return bd, be, bm


# --------------------------------------------------------------------- 19. n-gram index
def ngram_index():
    """Build the 13-gram index once from the test sets; then each web page costs ~m dict lookups."""
    fig, ax = canvas(24, 8)
    text(
        ax,
        (12, 7.75),
        "Decontamination: index the test sets once; a web page then needs one lookup per n-gram",
        size=10.5,
        weight="bold",
    )
    text(ax, (4.5, 6.8), "build once (7a)", size=9.5, weight="bold")
    for i, task in enumerate(["gsm8k item", "arc_easy item", "hellaswag item"]):
        y = 5.6 - i * 1.2
        box(ax, (0.3, y), 3.6, 0.9, task, color="#F2F2F2", size=8.5)
        arrow(ax, (4.0, y + 0.45), (7.4, 4.3), color=GRAY)
    text(ax, (5.6, 2.4), "its 13-grams", size=8, color=GRAY)
    box(
        ax,
        (7.5, 2.6),
        6.0,
        3.4,
        "index (dict)\n\n13-gram → set of tasks\n\n187 763 keys from\n5 319 test items",
        color="#E6E0F2",
        size=9,
    )
    text(ax, (19.0, 6.8), "use for each web page (7b)", size=9.5, weight="bold")
    grams = [("g1", "{}"), ("g2", "{'gsm8k'}"), ("g3", "{}"), ("…", "")]
    for i, (g, out) in enumerate(grams):
        y = 5.6 - i * 1.0
        text(ax, (15.3, y), g, size=9)
        if out:
            arrow(ax, (14.9, y), (13.6, 4.3), color=GRAY, style="<|-")
            text(
                ax,
                (16.3, y),
                f"index.get({g}, set()) = {out}",
                size=8.5,
                ha="left",
                color=HIGHLIGHT if "gsm" in out else TEXT,
            )
    text(
        ax,
        (19.5, 1.6),
        "union of the sets = {'gsm8k'}",
        size=9.5,
        color=HIGHLIGHT,
        weight="bold",
    )
    text(
        ax,
        (12, 0.35),
        '"The cat, sat on the MAT." → the cat sat on the mat → (the cat sat), (cat sat on), (sat on the), (on the mat)  [n = 3]',
        size=8.5,
        color=GRAY,
    )
    save(fig, NB, "ngram_index")


# --------------------------------------------------------------------- 20. mixtures
def mixture_weights():
    """Uniform, DoReMi and RegMix weights, and the trade-off of an all-web mixture (toy model)."""
    domains = ["web", "wiki", "code", "books"]
    E = np.array([2.0, 1.7, 0.8, 2.3])
    A = np.array([3.0, 3.0, 4.0, 2.0])
    T = np.array(
        [
            [1, 0.5, 0.05, 0.5],
            [0.5, 1, 0.05, 0.4],
            [0.1, 0.05, 1, 0.05],
            [0.4, 0.3, 0.02, 1],
        ]
    )

    def loss(w, n=4e4):
        return E + A * (T @ (np.asarray(w) * n) + 1.0) ** -0.3

    uniform = np.full(4, 0.25)
    doremi = [0.328, 0.295, 0.263, 0.114]  # output of the mixture cell
    regmix = [0.901, 0.027, 0.058, 0.014]  # output of the mixture cell
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    x = np.arange(4)
    for i, (name, w, color) in enumerate(
        [
            ("uniform", uniform, MASKED),
            ("DoReMi", doremi, QUERY),
            ("RegMix (web loss)", regmix, KEY),
        ]
    ):
        ax.bar(x + (i - 1) * 0.27, w, 0.27, color=color, label=name, alpha=0.9)
    ax.set_xticks(x, domains)
    ax.set_ylabel("weight α", fontsize=9)
    ax.legend(fontsize=8)
    ax.set_title("the weights each method picks (measured in the toy)", fontsize=10)
    _clean(ax)
    lu, lw = loss(uniform), loss([1, 0, 0, 0])
    ax2.bar(x - 0.2, lu - E, 0.4, color=MASKED, label="uniform")
    ax2.bar(x + 0.2, lw - E, 0.4, color=HIGHLIGHT, alpha=0.8, label="all web")
    for xi, a_, b_ in zip(x, lu, lw):
        ax2.text(xi - 0.2, a_ - E[xi] + 0.005, f"{a_:.3f}", ha="center", fontsize=7)
        ax2.text(xi + 0.2, b_ - E[xi] + 0.005, f"{b_:.3f}", ha="center", fontsize=7)
    ax2.set_xticks(x, domains)
    ax2.set_ylabel("loss − entropy E_i", fontsize=9)
    ax2.legend(fontsize=8)
    ax2.set_title(
        "a mixture is a trade: all-web helps web, hurts code (labels: loss)",
        fontsize=10,
    )
    _clean(ax2)
    fig.tight_layout()
    save(fig, NB, "mixture_weights")
    return lu, lw


# --------------------------------------------------------------------- 21. ablation
def ablation_paired():
    """The paired differences to raw of every seed (check of Exercise 8)."""
    diffs = {
        "filtered": ([-0.067, -0.101, 0.015], [0.017, -0.040, -0.011]),
        "dedup": ([-0.108, -0.097, 0.011], [0.010, -0.048, -0.019]),
        "classified": ([-0.076, -0.086, 0.009], [0.042, -0.041, 0.050]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), dpi=150, sharey=True)
    for col, (ax, title) in enumerate(zip(axes, ["Wikipedia", "held-out raw web"])):
        for i, (_name, values) in enumerate(diffs.items()):
            for seed, v in enumerate(values[col]):
                ax.scatter(
                    i + (seed - 1) * 0.12, v, color=HEAD_COLORS[seed], s=40, zorder=3
                )
            ax.plot(
                [i - 0.25, i + 0.25],
                [np.mean(values[col])] * 2,
                color=TEXT,
                linewidth=1.5,
            )
        ax.axhline(0, color=GRAY, linewidth=1)
        ax.set_xticks(range(3), list(diffs))
        ax.set_title(f"{title}: bpb minus raw, same seed", fontsize=10)
        _clean(ax)
    axes[0].set_ylabel("Δ bits per byte (below 0 = better than raw)", fontsize=9)
    for seed in range(3):
        axes[1].scatter([], [], color=HEAD_COLORS[seed], label=f"seed {seed}")
    axes[1].plot([], [], color=TEXT, label="mean")
    axes[1].legend(fontsize=8, loc="lower right", ncol=2)
    fig.suptitle(
        "Measured: on Wikipedia two seeds gain ~0.07–0.11 bits and seed 2 gains nothing; on raw web, no gain",
        fontsize=10.5,
        y=1.02,
    )
    fig.tight_layout()
    save(fig, NB, "ablation_paired")


if __name__ == "__main__":
    pipeline_funnel()
    warc_wet_layout()
    extractor_blocks()
    extractor_results()
    confusion_rates()
    print(
        "FineWeb stats:",
        [(s[0].split(":")[0], round(s[1], 3)) for s in fineweb_rules_trace()],
    )
    rule_rates()
    print("J toy:", shingles_jaccard())
    print("minhash toy:", minhash_table())
    signature_matrix()
    lsh_buckets()
    print("roots:", union_find_clusters())
    s_curve_steps()
    print("best r, costs:", s_curve_family())
    dedup_scope()
    perplexity_result()
    print("AUC toy:", auc_pairs())
    classifier_auc()
    fasttext_flow()
    teacher_student()
    annotator_result()
    print("ensemble toy:", ensemble_buckets())
    ngram_index()
    print("mixture losses:", mixture_weights())
    ablation_paired()
