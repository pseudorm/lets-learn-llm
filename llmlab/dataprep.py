"""Reference code of notebook 05 (Pretraining data: from Common Crawl to a quality dataset).

The functions follow the papers that the notebook cites:

* FineWeb (Penedo et al., 2024): WARC extraction, the 0.65 fastText English
  threshold, the three FineWeb rules, MinHash with 112 hashes in 14 bands of 8.
* Gopher / MassiveText (Rae et al., 2021, Appendix A, Table A1): quality and
  repetition rules.
* C4 (Raffel et al., 2020, Section 2.2): line and page rules.
* GPT-3 (Brown et al., 2020, Appendix C): 13-gram decontamination.
* FineWeb-Edu (Penedo et al., 2024, Appendix F.1): the annotation prompt.
* Nemotron-CC (Su et al., 2024, Section 2.2): 20 score buckets, max ensemble.
* DoReMi (Xie et al., 2023, Algorithm 1) and RegMix (Liu et al., 2024).

All downloads go to ``data/`` (see ``llmlab.env``). The downloaded files are
untrusted data: the code only parses them and never executes them.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import re
import shutil
import string
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from .env import set_cache_dirs

CC_BASE = "https://data.commoncrawl.org/"
CRAWL = "CC-MAIN-2026-51"  # December 2026. https://index.commoncrawl.org/collinfo.json lists all crawls.
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"


# --------------------------------------------------------------------------- downloads
def _data_dir(sub: str) -> Path:
    directory = set_cache_dirs() / sub
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _fetch(url: str, path: Path, n_bytes: int | None = None) -> Path:
    """Download url to path once. With n_bytes, use an HTTP range request for the first bytes."""
    if path.exists():
        return path
    request = urllib.request.Request(url, headers={"User-Agent": "llmlab-notebooks"})
    if n_bytes:
        request.add_header("Range", f"bytes=0-{n_bytes - 1}")
    partial_path = path.with_suffix(path.suffix + ".part")
    with (
        urllib.request.urlopen(request, timeout=120) as response,
        open(partial_path, "wb") as file,
    ):
        shutil.copyfileobj(response, file)
    partial_path.rename(path)
    return path


def download_cc_sample(crawl: str = CRAWL, index: int = 0, warc_mib: int = 40):
    """Download one WET file (about 65 MB) and the first warc_mib MiB of the matching WARC file.

    WET file i and WARC file i of a crawl hold the same pages, so the two can be compared.
    Returns (wet_path, warc_path, wet_url, warc_url).
    """
    cache_dir = _data_dir("cc")
    file_names = {}
    for kind in ("wet", "warc"):
        list_path = _fetch(
            f"{CC_BASE}crawl-data/{crawl}/{kind}.paths.gz",
            cache_dir / f"{kind}.paths.gz",
        )
        all_names = gzip.decompress(list_path.read_bytes()).decode().split()
        file_names[kind] = all_names[index]
    wet_url = CC_BASE + file_names["wet"]
    warc_url = CC_BASE + file_names["warc"]
    wet_path = _fetch(wet_url, cache_dir / f"wet_{index:05d}.warc.wet.gz")
    # A WARC file is a series of gzip members (one per record), so the first bytes are a valid prefix.
    warc_path = _fetch(
        warc_url,
        cache_dir / f"warc_{index:05d}_head.warc.gz",
        n_bytes=warc_mib * 2**20,
    )
    return wet_path, warc_path, wet_url, warc_url


def iter_wet(path):
    """Yield one dict per WET 'conversion' record: id, url, text, cc_lang."""
    from warcio.archiveiterator import ArchiveIterator

    with open(path, "rb") as file:
        for record in ArchiveIterator(file):
            if record.rec_type != "conversion":
                continue
            headers = record.rec_headers
            # WARC-Refers-To is the id of the WARC record that the text comes from.
            record_id = headers.get_header("WARC-Refers-To") or headers.get_header(
                "WARC-Record-ID"
            )
            yield {
                "id": record_id,
                "url": headers.get_header("WARC-Target-URI"),
                "text": record.content_stream().read().decode("utf-8", "replace"),
                "cc_lang": headers.get_header("WARC-Identified-Content-Language"),
            }


def iter_warc_html(path):
    """Yield one dict per HTML 'response' record: id, url, html (str).

    The file can be a prefix that ends in the middle of a record (a range request).
    The iterator stops at the first broken record.
    """
    from resiliparse.parse.encoding import bytes_to_str, detect_encoding
    from warcio.archiveiterator import ArchiveIterator

    with open(path, "rb") as file:
        records = ArchiveIterator(file)
        while True:
            try:
                record = next(records)
            except StopIteration:
                return
            except Exception:  # truncated gzip member at the end of the prefix
                return
            if record.rec_type != "response" or record.http_headers is None:
                continue
            content_type = record.http_headers.get_header("Content-Type") or ""
            if "html" not in content_type:
                continue
            try:
                body = record.content_stream().read()
            except Exception:
                return
            yield {
                "id": record.rec_headers.get_header("WARC-Record-ID"),
                "url": record.rec_headers.get_header("WARC-Target-URI"),
                "html": bytes_to_str(body, detect_encoding(body)),
            }


def fetch_hf_rows(
    dataset: str, config: str, split: str, n: int, name: str, offset: int = 0
) -> list[dict]:
    """The first n rows of a Hugging Face dataset, through the datasets-server rows API.

    This downloads only the rows (100 per request), not the full dataset files.
    The rows cache in data/05_pretraining/<name>.jsonl.
    """
    path = _data_dir("05_pretraining") / f"{name}.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) >= n:
            return rows[:n]
    rows = []
    for page_start in range(offset, offset + n, 100):
        query = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": page_start,
                "length": min(100, offset + n - page_start),
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{query}"
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    rows += [item["row"] for item in json.load(response)["rows"]]
                break
            except Exception:  # HTTP 429 (rate limit) or a timeout: wait and retry
                if attempt == 5:
                    raise
                time.sleep(5 * 2**attempt)
        time.sleep(0.5)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return rows[:n]


# --------------------------------------------------------------------------- language ID
def load_lid():
    """fastText lid.176 (Joulin et al., 2016), 176 languages, 917 kB compressed model."""
    import fasttext

    fasttext.FastText.eprint = lambda *args, **kwargs: None  # silence the load warning
    model_path = _fetch(LID_URL, _data_dir("cc") / "lid.176.ftz")
    return fasttext.load_model(str(model_path))


def lang_id(model, texts, max_chars: int = 2000):
    """(language codes, probabilities) of the top label. Uses the first max_chars characters."""
    # fastText predicts one line, so the newlines become spaces.
    inputs = [text[:max_chars].replace("\n", " ") for text in texts]
    top_labels, top_probs = model.predict(inputs, k=1)
    languages = [labels[0].removeprefix("__label__") for labels in top_labels]
    probabilities = np.array([probs[0] for probs in top_probs])
    return languages, probabilities


# --------------------------------------------------------------------------- extraction
DROP_TAGS = {
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "button",
    "select",
    "template",
}
BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "td",
    "th",
    "tr",
    "br",
    "article",
    "section",
    "main",
    "blockquote",
    "pre",
    "dd",
    "dt",
    "table",
    "ul",
    "ol",
}


def html_to_text_simple(html: str) -> str:
    """A small rule-based extractor: drop non-content tags, put a newline after block tags."""
    import lxml.html

    try:
        root = lxml.html.fromstring(html)
    except Exception:
        return ""
    for element in list(root.iter()):
        # Comments and processing instructions have a tag that is not a str.
        if isinstance(element.tag, str) and element.tag.lower() in DROP_TAGS:
            element.drop_tree()
    parts = []

    def walk(element):
        tag = element.tag.lower() if isinstance(element.tag, str) else ""
        if element.text and tag not in ("head", "title"):
            parts.append(element.text)
        for child in element:
            walk(child)
            if child.tail:
                parts.append(child.tail)
        if tag in BLOCK_TAGS:
            parts.append("\n")

    walk(root)
    lines = [" ".join(line.split()) for line in "".join(parts).split("\n")]
    return "\n".join(line for line in lines if line)


def extract_trafilatura(html: str) -> str:
    import trafilatura

    return trafilatura.extract(html, include_comments=False) or ""


def extract_resiliparse(html: str) -> str:
    from resiliparse.extract.html2text import extract_plain_text

    return extract_plain_text(html, main_content=True)


# --------------------------------------------------------------------------- heuristic filters
TERMINAL_PUNCT = (".", "!", "?", '"', "'", "”", "’")
STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}


def words(text: str) -> list[str]:
    return text.split()


def gopher_quality(text: str):
    """The Gopher quality rules (Rae et al., 2021, Appendix A). Returns the failed rule or None."""
    word_list = words(text)
    n_words = len(word_list)
    if not 50 <= n_words <= 100_000:
        return "gopher_word_count"
    mean_word_length = sum(len(word) for word in word_list) / n_words
    if not 3 <= mean_word_length <= 10:
        return "gopher_mean_word_length"
    n_ellipses = text.count("...") + text.count("…")
    if text.count("#") / n_words > 0.1 or n_ellipses / n_words > 0.1:
        return "gopher_symbol_ratio"
    lines = [line for line in text.split("\n") if line.strip()]
    if lines:
        bullets = ("•", "-", "*", "·", "‣", "◦")
        n_bullet_lines = sum(line.lstrip().startswith(bullets) for line in lines)
        if n_bullet_lines / len(lines) > 0.9:
            return "gopher_bullet_lines"
        n_ellipsis_lines = sum(line.rstrip().endswith(("...", "…")) for line in lines)
        if n_ellipsis_lines / len(lines) > 0.3:
            return "gopher_ellipsis_lines"
    n_alpha_words = sum(any(char.isalpha() for char in word) for word in word_list)
    if n_alpha_words / n_words < 0.8:
        return "gopher_alpha_words"
    if len(STOP_WORDS & {word.lower() for word in word_list}) < 2:
        return "gopher_stop_words"
    return None


def _dup_fraction(items: list[str]):
    """(fraction of items that repeat an earlier item, fraction of characters in those items)."""
    seen = set()
    n_dup = 0
    dup_chars = 0
    for item in items:
        if item in seen:
            n_dup += 1
            dup_chars += len(item)
        seen.add(item)
    total_chars = sum(len(item) for item in items) or 1
    return n_dup / max(1, len(items)), dup_chars / total_chars


def top_ngram_char_fraction(w: list[str], n: int) -> float:
    """Characters in the most frequent word n-gram (counted once per occurrence) / all word characters."""
    if len(w) < n:
        return 0.0
    gram_counts = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
    top_gram, count = gram_counts.most_common(1)[0]
    if count <= 1:
        return 0.0
    gram_chars = sum(len(word) for word in top_gram)
    all_chars = sum(len(word) for word in w)
    return gram_chars * count / max(1, all_chars)


def dup_ngram_char_fraction(w: list[str], n: int) -> float:
    """Characters covered by n-grams that occur more than once, each word counted once."""
    if len(w) < n:
        return 0.0
    covered = np.zeros(
        len(w), dtype=bool
    )  # True for each word inside a repeated n-gram
    first_start = {}  # n-gram -> the position of its first occurrence
    for start in range(len(w) - n + 1):
        gram = tuple(w[start : start + n])
        if gram in first_start:
            covered[start : start + n] = True
            first = first_start[gram]
            covered[first : first + n] = True
        else:
            first_start[gram] = start
    word_lengths = np.array([len(word) for word in w])
    return float(word_lengths[covered].sum() / max(1, word_lengths.sum()))


GOPHER_REP = {
    "dup_line": 0.30,
    "dup_para": 0.30,
    "dup_line_chars": 0.20,
    "dup_para_chars": 0.20,
    2: 0.20,
    3: 0.18,
    4: 0.16,
    5: 0.15,
    6: 0.14,
    7: 0.13,
    8: 0.12,
    9: 0.11,
    10: 0.10,
}


def gopher_repetition(text: str):
    """The Gopher repetition rules with the thresholds of Table A1. Returns the failed rule or None."""
    lines = [line for line in text.split("\n") if line.strip()]
    paragraphs = [para for para in re.split(r"\n{2,}", text) if para.strip()]
    dup_line_fraction, dup_line_chars = _dup_fraction(lines)
    dup_para_fraction, dup_para_chars = _dup_fraction(paragraphs)
    if dup_line_fraction > GOPHER_REP["dup_line"]:
        return "gopher_dup_line_fraction"
    if dup_para_fraction > GOPHER_REP["dup_para"]:
        return "gopher_dup_para_fraction"
    if dup_line_chars > GOPHER_REP["dup_line_chars"]:
        return "gopher_dup_line_chars"
    if dup_para_chars > GOPHER_REP["dup_para_chars"]:
        return "gopher_dup_para_chars"
    word_list = words(text.lower())
    for n in (2, 3, 4):
        if top_ngram_char_fraction(word_list, n) > GOPHER_REP[n]:
            return f"gopher_top_{n}gram"
    for n in range(5, 11):
        if dup_ngram_char_fraction(word_list, n) > GOPHER_REP[n]:
            return f"gopher_dup_{n}gram"
    return None


C4_POLICY = (
    "terms of use",
    "privacy policy",
    "cookie policy",
    "uses cookies",
    "use of cookies",
    "use cookies",
)


def c4_filter(text: str, bad_words: set[str] | None = None):
    """The C4 rules (Raffel et al., 2020, Section 2.2). Returns (kept_text, reason or None).

    Line rules: keep lines that end in terminal punctuation and have at least 5 words,
    drop lines with "javascript" or a policy phrase. Page rules: drop pages with
    "lorem ipsum", a curly bracket, a bad word, or fewer than 3 sentences after the line rules.
    The 3-sentence rule counts sentences with a simple split on . ! ?
    """
    lower_text = text.lower()
    if "lorem ipsum" in lower_text:
        return "", "c4_lorem_ipsum"
    if "{" in text:
        return "", "c4_curly_bracket"
    page_words = re.findall(r"[a-z']+", lower_text)
    if bad_words and any(word in bad_words for word in page_words):
        return "", "c4_bad_words"
    kept_lines = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        lower_line = line.lower()
        if not line.endswith(TERMINAL_PUNCT) or len(line.split()) < 5:
            continue
        if "javascript" in lower_line or any(
            phrase in lower_line for phrase in C4_POLICY
        ):
            continue
        kept_lines.append(line)
    kept_text = "\n".join(kept_lines)
    sentences = [part for part in re.split(r"[.!?]+", kept_text) if part.strip()]
    if len(sentences) < 3:
        return kept_text, "c4_too_few_sentences"
    return kept_text, None


def fineweb_filter(text: str):
    """The three FineWeb rules (Penedo et al., 2024, Section 3.6). Returns the failed rule or None."""
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return "fineweb_empty"
    n_punct_lines = sum(line.rstrip().endswith(TERMINAL_PUNCT) for line in lines)
    if n_punct_lines / len(lines) <= 0.12:
        return "fineweb_line_punct"
    seen = set()
    dup_chars = 0
    for line in lines:
        if line in seen:
            dup_chars += len(line)
        seen.add(line)
    if dup_chars / sum(len(line) for line in lines) >= 0.1:
        return "fineweb_dup_line_chars"
    n_short_lines = sum(len(line) < 30 for line in lines)
    if n_short_lines / len(lines) >= 0.67:
        return "fineweb_short_lines"
    return None


# --------------------------------------------------------------------------- deduplication
def normalize(text: str) -> str:
    """Lowercase, remove punctuation, collapse white space."""
    no_punct = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(no_punct.split())


def exact_hash(text: str) -> str:
    return hashlib.sha1(normalize(text).encode()).hexdigest()


# A Mersenne prime. a * x < 2^62 fits in uint64, so numpy needs no tricks.
PRIME = (1 << 31) - 1


def shingle_hashes(text: str, n: int = 5) -> np.ndarray:
    """Hashes (mod PRIME) of the set of word n-grams ("shingles") of the normalized text."""
    import xxhash

    word_list = normalize(text).split()
    if len(word_list) < n:  # pad a short text, so that it has one shingle
        word_list = word_list + [""] * (n - len(word_list))
    shingles = {" ".join(word_list[i : i + n]) for i in range(len(word_list) - n + 1)}
    hashes = [xxhash.xxh64_intdigest(shingle.encode()) % PRIME for shingle in shingles]
    return np.array(hashes, dtype=np.uint64)


def minhash_params(k: int, seed: int = 0):
    """k random hash functions h_j(x) = (a_j x + c_j) mod PRIME. Returns (a, c)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=k, dtype=np.uint64)  # a_j > 0
    c = rng.integers(0, PRIME, size=k, dtype=np.uint64)
    return a, c


def minhash_signature(h: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """k MinHash values of one shingle set: sig[j] = min over x in h of (a_j x + b_j) mod PRIME.

    h: (m,) shingle hashes. a, b: (k,) hash parameters. Returns (k,).
    """
    all_hashes = (a[:, None] * h[None, :] + b[:, None]) % np.uint64(PRIME)  # (k, m)
    return all_hashes.min(axis=1)


def lsh_candidate_pairs(sigs: np.ndarray, b: int, r: int) -> set[tuple[int, int]]:
    """Pairs (i, j), i < j, whose signatures agree on all r rows of at least one of b bands."""
    pairs = set()
    for band in range(b):
        band_rows = sigs[:, band * r : (band + 1) * r]  # (n, r)
        buckets: dict[bytes, list[int]] = {}
        for doc, row in enumerate(band_rows):
            buckets.setdefault(row.tobytes(), []).append(doc)
        for docs in buckets.values():
            pairs.update(itertools.combinations(docs, 2))
    return pairs


def s_curve(s, b: int, r: int):
    """Probability that two documents with Jaccard similarity s share at least one band."""
    return 1 - (1 - np.asarray(s, dtype=float) ** r) ** b


def clusters_from_pairs(n: int, pairs) -> list[int]:
    """Union-find. Returns the cluster root of each of n items."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            # The smaller index becomes the root, so the root is the first document.
            parent[max(root_i, root_j)] = min(root_i, root_j)
    return [find(i) for i in range(n)]


# --------------------------------------------------------------------------- hygiene
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*[a-zA-Z]{2,}\b")
IPV4_RE = re.compile(
    r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b"
)


def _is_public_ip(ip: str) -> bool:
    import ipaddress

    try:
        return ipaddress.ip_address(ip).is_global
    except ValueError:
        return False


def redact_pii(text: str):
    """Replace e-mail addresses and public IPv4 addresses (the two PII types that FineWeb anonymizes)."""
    n_email = len(EMAIL_RE.findall(text))
    text = EMAIL_RE.sub("email@example.com", text)
    n_ip = 0

    def replace_public_ip(match):
        nonlocal n_ip
        if _is_public_ip(match.group(0)):
            n_ip += 1
            return "0.0.0.0"
        return match.group(0)

    return IPV4_RE.sub(replace_public_ip, text), n_email, n_ip


BAD_WORDS_URL = (
    "https://raw.githubusercontent.com/LDNOOBW/"
    "List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/en"
)


def load_bad_words() -> set[str]:
    """The LDNOOBW English list that C4 used. Only single-word entries are returned."""
    path = _fetch(BAD_WORDS_URL, _data_dir("05_pretraining") / "ldnoobw_en.txt")
    entries = [entry.strip().lower() for entry in path.read_text().splitlines()]
    return {entry for entry in entries if entry and " " not in entry}


def gpt3_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Word n-grams with the GPT-3 rule: lowercase, split on white space, remove punctuation."""
    punctuation = string.punctuation + "“”‘’"
    stripped = [token.strip(punctuation) for token in text.lower().split()]
    grams = [token for token in stripped if token]  # a token of only punctuation goes
    return {tuple(grams[i : i + n]) for i in range(len(grams) - n + 1)}


def benchmark_texts(n_per_task: int = 2000) -> dict[str, list[str]]:
    """Test texts of three benchmarks that notebook 04 uses (from the Hugging Face cache)."""
    from datasets import load_dataset

    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    hellaswag = load_dataset("Rowan/hellaswag", split="validation")
    gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    arc_texts = [
        row["question"] + " " + " ".join(row["choices"]["text"]) for row in arc
    ]
    hellaswag_texts = [
        row["ctx"] + " " + row["endings"][int(row["label"])] for row in hellaswag
    ]
    gsm8k_texts = [row["question"] + " " + row["answer"] for row in gsm8k]
    return {
        "arc_easy": arc_texts[:n_per_task],
        "hellaswag": hellaswag_texts[:n_per_task],
        "gsm8k": gsm8k_texts[:n_per_task],
    }


# --------------------------------------------------------------------------- model-based filters
def doc_nll(
    model, tok, texts, max_tokens: int = 128, batch_size: int = 8, device="cpu"
):
    """Mean NLL per token (nats) of the first max_tokens tokens of each text. Returns a numpy array."""
    import torch
    import torch.nn.functional as F

    mean_nlls = []
    for start in range(0, len(texts), batch_size):
        batch = tok(
            texts[start : start + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_tokens,
        ).to(device)
        with torch.no_grad():
            logits = model(**batch).logits[:, :-1].float()  # predicts tokens 1..T-1
        targets = batch.input_ids[:, 1:]
        mask = batch.attention_mask[:, 1:].float()  # 0 on the padding
        token_nll = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        n_tokens = mask.sum(1).clamp_min(1)
        mean_nlls += ((token_nll * mask).sum(1) / n_tokens).tolist()
    return np.array(mean_nlls)


EDU_PROMPT = """Below is an extract from a web page. Evaluate whether the page has a high educational value and could be useful in an educational setting for teaching from primary school to grade school levels using the additive 5-point scoring system described below. Points are accumulated based on the satisfaction of each criterion:

- Add 1 point if the extract provides some basic information relevant to educational topics, even if it includes some irrelevant or non-academic content like advertisements and promotional material.
- Add another point if the extract addresses certain elements pertinent to education but does not align closely with educational standards. It might mix educational content with non-educational material, offering a superficial overview of potentially useful topics, or presenting information in a disorganized manner and incoherent writing style.
- Award a third point if the extract is appropriate for educational use and introduces key concepts relevant to school curricula. It is coherent though it may not be comprehensive or could include some extraneous information. It may resemble an introductory section of a textbook or a basic tutorial that is suitable for learning but has notable limitations like treating concepts that are too complex for grade school students.
- Grant a fourth point if the extract highly relevant and beneficial for educational purposes for a level not higher than grade school, exhibiting a clear and consistent writing style. It could be similar to a chapter from a textbook or a tutorial, offering substantial educational content, including exercises and solutions, with minimal irrelevant information, and the concepts aren't too advanced for grade school students. The content is coherent, focused, and valuable for structured learning.
- Bestow a fifth point if the extract is outstanding in its educational value, perfectly suited for teaching either at primary school or grade school. It follows detailed reasoning, the writing style is easy to follow and offers profound and thorough insights into the subject matter, devoid of any non-educational or complex content.

The extract: <EXAMPLE>.

After examining the extract:
- Briefly justify your total score, up to 100 words.
- Conclude with the score using the format: "Educational score: <total points>\""""


def edu_prompt(text: str, max_chars: int = 1500) -> str:
    """The FineWeb-Edu annotation prompt (Penedo et al., 2024, Appendix F.1) for one extract."""
    return EDU_PROMPT.replace("<EXAMPLE>", text[:max_chars])


def fasttext_line(text: str, label: str) -> str:
    """One training line for fastText supervised mode: '__label__x normalized words'."""
    return f"__label__{label} " + " ".join(normalize(text).split()[:400])


def train_fasttext(
    pos: list[str], neg: list[str], path_stem: str, epoch: int = 5, seed: int = 0
):
    """A DCLM-style binary fastText classifier (word unigrams and bigrams). Returns the model."""
    import random

    import fasttext

    rng = random.Random(seed)
    lines = [fasttext_line(t, "hq") for t in pos] + [
        fasttext_line(t, "cc") for t in neg
    ]
    rng.shuffle(lines)
    path = _data_dir("05_pretraining") / f"{path_stem}.train.txt"
    path.write_text("\n".join(lines) + "\n")
    return fasttext.train_supervised(
        str(path),
        wordNgrams=2,
        epoch=epoch,
        lr=0.5,
        dim=64,
        minCount=2,
        thread=1,
        seed=seed,
        verbose=0,
    )


def fasttext_score(model, texts) -> np.ndarray:
    """P(hq) for each text.

    This calls the C++ predict directly. The Python ``model.predict`` of fasttext-wheel 0.9.2
    with NumPy 2 on Linux returns the top probability for every label, which is wrong.
    """
    scores = []
    for text in texts:
        line = " ".join(normalize(text).split()[:400]).replace("\n", " ") + "\n"
        predictions = model.f.predict(line, 2, 0.0, "strict")  # (prob, label) pairs
        prob_by_label = {label: prob for prob, label in predictions}
        scores.append(prob_by_label.get("__label__hq", 0.0))
    return np.clip(np.array(scores, dtype=np.float64), 0.0, 1.0)


def score_buckets(scores, n_buckets: int = 20) -> np.ndarray:
    """Rank-based integer buckets 0..n_buckets-1 with about the same number of documents each."""
    ranks = np.argsort(np.argsort(scores))  # 0 for the lowest score
    return (ranks * n_buckets // len(scores)).astype(int)


# --------------------------------------------------------------------------- tiny training runs
def byte_stream(texts, n_bytes: int, sep: bytes = b"\n\n") -> np.ndarray:
    """Concatenate UTF-8 documents until n_bytes. Repeats the list if it is too short."""
    if not texts:
        raise ValueError("no documents")
    chunks = []
    total = 0
    doc_index = 0
    while total < n_bytes:
        chunk = texts[doc_index % len(texts)].encode("utf-8") + sep
        chunks.append(chunk)
        total += len(chunk)
        doc_index += 1
    stream = b"".join(chunks)[:n_bytes]
    return np.frombuffer(stream, dtype=np.uint8).copy()


def train_byte_lm(
    data: np.ndarray,
    steps: int,
    seed: int = 0,
    block: int = 64,
    batch: int = 24,
    n_layer: int = 2,
    n_embd: int = 64,
    n_head: int = 4,
    lr: float = 4e-3,
    device="cpu",
):
    """Train a tiny byte-level llmlab.gpt.GPT on a uint8 array. Returns the model."""
    import torch

    from .gpt import GPT, GPTConfig

    torch.manual_seed(seed)
    batch_generator = torch.Generator().manual_seed(seed)
    model = GPT(
        GPTConfig(
            vocab_size=256,
            block_size=block,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    byte_ids = torch.from_numpy(data.astype(np.int64))
    for _ in range(steps):
        starts = torch.randint(
            len(byte_ids) - block - 1, (batch,), generator=batch_generator
        )
        x = torch.stack([byte_ids[i : i + block] for i in starts]).to(device)
        y = torch.stack([byte_ids[i + 1 : i + 1 + block] for i in starts]).to(device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    return model.eval()


def eval_bpb(
    model,
    texts,
    block: int = 64,
    device="cpu",
    max_bytes: int = 2000,
    batch_size: int = 256,
):
    """Bits per byte of a byte-level model on each text (first max_bytes bytes). Uses llmlab.eval.

    Each text is cut into windows of block + 1 bytes. Inside a window, the model predicts each
    byte from the bytes before it in the same window. All windows run in batches.
    """
    import torch
    import torch.nn.functional as F

    from .eval import bits_per_byte

    windows = []  # each window: block + 1 byte ids, padded with -1
    window_text = []  # the index of the text that each window comes from
    for text_index, text in enumerate(texts):
        text_bytes = text.encode("utf-8")[:max_bytes]
        byte_ids = np.frombuffer(text_bytes, dtype=np.uint8).astype(np.int64)
        for start in range(0, max(1, len(byte_ids) - 1), block):
            window = byte_ids[start : start + block + 1]
            if len(window) >= 2:  # a window needs one input and one target
                padding = (0, block + 1 - len(window))
                windows.append(np.pad(window, padding, constant_values=-1))
                window_text.append(text_index)
    all_windows = torch.from_numpy(np.stack(windows))  # (n_windows, block + 1)
    window_text = np.array(window_text)
    total_nll = np.zeros(len(texts))
    n_targets = np.zeros(len(texts))
    with torch.no_grad():
        for start in range(0, len(all_windows), batch_size):
            chunk = all_windows[start : start + batch_size]
            chunk_text = window_text[start : start + batch_size]
            # Padding (-1) becomes byte 0 for the model, and the mask removes its loss.
            x = chunk[:, :-1].clamp_min(0).to(device)
            y = chunk[:, 1:].to(device)
            logits, _ = model(x)
            byte_nll = F.cross_entropy(
                logits.transpose(1, 2), y.clamp_min(0), reduction="none"
            )
            mask = (y >= 0).float()
            # np.add.at adds correctly when one text has several windows in the chunk.
            np.add.at(total_nll, chunk_text, (byte_nll * mask).sum(1).cpu().numpy())
            np.add.at(n_targets, chunk_text, mask.sum(1).cpu().numpy())
    return np.array(
        [
            bits_per_byte(nll, max(1, int(count)))
            for nll, count in zip(total_nll, n_targets)
        ]
    )


# --------------------------------------------------------------------------- data mixtures
def doremi_weights(
    excess_loss_fn, k: int, steps: int, eta: float = 1.0, c: float = 1e-3
):
    """DoReMi Step 2 (Xie et al., 2023, Algorithm 1) on a simulated proxy model.

    excess_loss_fn(alpha_history) returns the per-domain excess loss (proxy minus
    reference, clipped at 0) after the proxy trained with the weights so far.
    Returns the average of the domain weights over all steps (the DoReMi output).
    """
    uniform = np.full(k, 1.0 / k)
    alpha = uniform.copy()
    history = []
    for _ in range(steps):
        excess = np.maximum(excess_loss_fn(history + [alpha]), 0.0)
        # Exponentiated-gradient step: domains with a large excess loss get more weight.
        unnormalized = alpha * np.exp(eta * excess)
        alpha = (1 - c) * unnormalized / unnormalized.sum() + c * uniform
        history.append(alpha)
    return np.mean(history, axis=0)


# --------------------------------------------------------------------------- the hand-labeled sample
# 50 English pages from WARC file 0 of CC-MAIN-2026-51 that also have a WET record.
# 1 = "I want this text in a pretraining set" (coherent prose with content),
# 0 = navigation, spam, product stubs, error pages, lists of links. The labels are one
# person's judgment (the author of notebook 05). They are a small, noisy reference.
LABELS = {
    "http://taylorbros-inc.com/recommendation12/?kg=13930": 1,
    "http://grandprix2.de/gp2forum/ucp.php?mode=register&sid=47e29129811b99a7edbbf1354c69c4c9": 0,
    "http://www.bookdragonslair.com/2014/05/happy-monday.html?showComment=1399314405790": 1,
    "http://www.upto88.com/tag/kenny-fucking-loggins": 1,
    "http://blog.sheenacphoto.com/2011/10/shaun-ramsay-class-of-2012.html": 1,
    "http://clutternutter.com/": 0,
    "http://www.mkhma.co.za/2026/09/09/a-beginner-s-guide-to-mobile-gaming-at-mr-luck-casino-uk-in-2026/": 0,
    "http://designindia.net/desciplines/rural-folks": 0,
    "http://www-s.ks.uiuc.edu/Development/MDTools/": 1,
    "http://www.ronturner.dance/USA-010618/": 0,
    "http://cacoabliss.com/index-14.html": 0,
    "http://www.italian--charms.com/": 0,
    "http://mashalot.co.nz/?SA": 0,
    "http://banxessbprod.tru.ca/current/academic-supports/writing-centre/meet-the-tutors.html": 0,
    "http://danielschristian.com/learning-ecosystems/2011/08/08/create-khan-academy-style-video-tutorials-with-screenchomp-agarwal/": 1,
    "http://www.dienodigital.com/about": 1,
    "http://www.concordspiders.com/component/allvideoshare/video/cereal-cabarrus-concord-2005?Itemid=355": 0,
    "http://classictw.com/viewtopic.php?f=7&t=17447&view=unread": 1,
    "http://ojb.nz/owen2/Podcasts/PodcastsPage.php?info=189714829939&code=254": 0,
    "http://deltaboats.ru/en/tovar/mercury-90-elpto-en/": 0,
    "http://www.partnersanddavid.com/finds/2015/8/23/client-work": 0,
    "http://www.craigdavisonart.com/photo_8535426.html": 0,
    "http://caitsplate.com/veggie-loaded-beef-sliders/print/31855/": 1,
    "http://www.printdivine.com/Content/Corrugated_Boxes.aspx?c=10": 0,
    "http://fredfred.net/skriker/wp-content/plugins/iimage-gallery.php/195/2/2/": 0,
    "http://modperl2book.org/mp1/html/2-2-1-Obtaining-and-Unpacking-the-Source-Code.html": 1,
    "http://www.thebarninzionsville.com/blog/tag/local+barn+wThe+Barn+in+Zionsville": 1,
    "http://www.teachergenealogist007.com/2010/04/cox-32900-32901.html": 0,
    "http://centrepointphromphong.com/?p=online+kamagra+mumbai": 0,
    "http://www.releasewire.com/multimedia/photos/ehealth-magazine-15172.htm": 0,
    "http://www.sandiegojobs.com/provide-jobs-in-san-diego-ca-us": 0,
    "http://www.cacianalyst.org/publications/field-reports/item/12853-azerbaijan-prepares-for-shah-deniz-2.html": 1,
    "http://brahmakumarisgk2.com/testimonial/": 1,
    "http://medlib.mef.hr/view/creators/Plawski=3AAndrzej=3A=3A.html": 0,
    "http://blandcountyhistoryarchives.org/carlwolfe.html": 1,
    "http://www.philia.ca/page/3.html": 0,
    "http://funwithcomposers.com/dec-yr1-component-thumb-03/": 0,
    "http://repositorio.ufrr.br:8080/jspui/simple-search?query=&sort_by=score&order=desc&rpp=10&filter_field_1=dateIssued&filter_type_1=equals&filter_value_1=%5B2010+TO+2020%5D&filter_field_2=dateIssued&filter_type_2=equals&filter_value_2=2013&filter_field_3=subject&filter_type_3=equals&filter_value_3=Adolescentes&filter_field_4=subject&filter_type_4=equals&filter_value_4=Composi%C3%A7%C3%A3o+corporal&filter_field_5=cnpq&filter_type_5=equals&filter_value_5=CIENCIAS+DA+SAUDE&filter_field_6=type&filter_type_6=equals&filter_value_6=Disserta%C3%A7%C3%A3o&filter_field_7=access&filter_type_7=equals&filter_value_7=Acesso+Aberto&filter_field_8=subject&filter_type_8=equals&filter_value_8=Body+composition&etal=0&filtername=contributor&filterquery=Reyes+Junior%2C+Edgar&filtertype=equals": 0,
    "http://gnuenterprise.org/the-best-free-alternatives-for-the-office-suite/": 1,
    "http://www.netdistrict.net/solutions/communications/": 0,
    "http://forgottenroadz.com/mssleeve.html": 0,
    "http://www.readingwithkids.org/free-online-books/": 1,
    "http://shop.xn--80atep5f.xn--90ais/index.php?dispatch=products.view&product_id=9308": 0,
    "http://www.pilates.ky/reformertowerchair-classes": 1,
    "http://jqfilmtelevisioninc.com/special-effects/image-format-post/": 0,
    "http://empirepress.com/itemdetail.cfm?ProductID=1236&CategoryID=23&SubCategoryID=146": 0,
    "http://www.ronntorossian.com/launch-pr-guide": 1,
    "http://www.threeceemedia.com/journal/tag/Atlantic+Yards": 1,
    "http://kobiz.or.kr/eng/films/index/peopleView.jsp?peopleCd=20182340": 1,
    "http://www.algen.com/images/book/download-britannica-illustrated-science-library-human-body-ii-2008.php": 0,
}


def download_wet(crawl: str = CRAWL, index: int = 0) -> Path:
    """Download WET file number index of a crawl (about 65 MB each)."""
    cache_dir = _data_dir("cc")
    list_path = _fetch(
        f"{CC_BASE}crawl-data/{crawl}/wet.paths.gz", cache_dir / "wet.paths.gz"
    )
    file_name = gzip.decompress(list_path.read_bytes()).decode().split()[index]
    return _fetch(CC_BASE + file_name, cache_dir / f"wet_{index:05d}.warc.wet.gz")


def edu_score_llm(model, tok, text: str, max_chars: int = 800) -> float:
    """FineWeb-Edu style annotation with a small chat model, in one forward pass.

    The prompt is the FineWeb-Edu prompt. The answer is forced to start with
    "Educational score: ", and the function returns the expected score
    sum_k k * p(k) over the digits 0..5 at the next position.
    """
    import torch

    messages = [{"role": "user", "content": edu_prompt(text, max_chars)}]
    chat = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = chat + "Educational score: "
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    digit_ids = [tok.convert_tokens_to_ids(str(score)) for score in range(6)]
    with torch.no_grad():
        digit_logits = model(ids).logits[0, -1, digit_ids].float()
    probs = torch.softmax(digit_logits, -1)  # renormalized over the six digits only
    return float((probs * torch.arange(6, dtype=probs.dtype)).sum())


REPHRASE_WIKI = (
    "For the following paragraph give me a diverse paraphrase of the same in high quality "
    "English language as in sentences on Wikipedia. Begin your answer on a separate line with "
    '"Here is a paraphrased version:".\nText: [DOCUMENT SEGMENT]'
)


def rephrase(model, tok, segment: str, max_new_tokens: int = 120) -> str:
    """Nemotron-CC Prompt 5 (Wikipedia-style rephrasing, from Maini et al., 2024) with greedy decoding."""
    import torch

    content = REPHRASE_WIKI.replace("[DOCUMENT SEGMENT]", segment)
    messages = [{"role": "user", "content": content}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    prompt_length = inputs["input_ids"].shape[1]
    return tok.decode(output_ids[0, prompt_length:], skip_special_tokens=True)


def url_blocked(url: str, domains: set[str], words: set[str]) -> bool:
    """A RefinedWeb/FineWeb-style URL filter: block a listed domain, or a listed word in the URL."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    labels = host.split(".")
    # "a.b.example.com" is blocked if "a.b.example.com", "b.example.com", ... is listed.
    suffixes = [".".join(labels[i:]) for i in range(len(labels))]
    if any(suffix in domains for suffix in suffixes):
        return True
    url_tokens = set(re.split(r"[^a-z0-9]+", url.lower()))
    return bool(url_tokens & words)


def dedup_minhash(texts, b: int = 14, r: int = 8, n: int = 5, seed: int = 0):
    """Exact dedup, then MinHash + LSH dedup. Keeps the first document of each cluster.

    Returns (kept_indices, candidate_pairs, roots).
    """
    seen_hashes = set()
    first_copies = []  # the index of the first copy of each exact duplicate group
    for i, text in enumerate(texts):
        text_hash = exact_hash(text)
        if text_hash not in seen_hashes:
            seen_hashes.add(text_hash)
            first_copies.append(i)
    a, c = minhash_params(b * r, seed)
    sigs = np.stack(
        [minhash_signature(shingle_hashes(texts[i], n), a, c) for i in first_copies]
    )
    pairs = lsh_candidate_pairs(sigs, b, r)
    roots = clusters_from_pairs(len(first_copies), pairs)
    # A document is the root of its cluster if it is the first document of the cluster.
    kept = [first_copies[j] for j in range(len(first_copies)) if roots[j] == j]
    return kept, pairs, roots


def four_datasets(texts, score_fn, keep: float = 0.5):
    """The four datasets of the "check the data" experiment. Each one is a subset of the one before.

    raw: all texts. filtered: passes Gopher quality, Gopher repetition, and FineWeb rules.
    dedup: filtered after exact and MinHash dedup. classified: the top `keep` fraction of dedup
    by score_fn (a function from a list of texts to an array of scores).
    """
    filtered = [
        t
        for t in texts
        if not (gopher_quality(t) or gopher_repetition(t) or fineweb_filter(t))
    ]
    kept, _, _ = dedup_minhash(filtered)
    dedup = [filtered[i] for i in kept]
    scores = np.asarray(score_fn(dedup))
    n_keep = max(1, int(keep * len(dedup)))
    best_first = np.argsort(-scores)
    classified = [dedup[i] for i in best_first[:n_keep]]
    return {
        "raw": list(texts),
        "filtered": filtered,
        "dedup": dedup,
        "classified": classified,
    }


def latest_crawls(n: int = 3) -> list[str]:
    """The ids of the newest Common Crawl crawls (from index.commoncrawl.org/collinfo.json, cached)."""
    path = _fetch(
        "https://index.commoncrawl.org/collinfo.json", _data_dir("cc") / "collinfo.json"
    )
    return [crawl["id"] for crawl in json.loads(path.read_text())[:n]]
