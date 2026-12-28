"""Reference byte-level BPE tokenizer from notebook 02 (tokenization).

Later notebooks import this module, so you can start them without notebook 02.

Conventions
-----------
* A token id is an int. The 256 single bytes get the ids in ``byte_to_id``.
  For a tokenizer that you train yourself, ``byte_to_id[b] == b``.
* ``merges`` maps a pair of ids ``(a, b)`` to the id of the merged token.
  The merged id is also the priority of the merge: a lower id merges first.
  This is the rule of GPT-2 and tiktoken ("rank" = id).
* ``vocab`` maps each id to its bytes.

Example::

    from llmlab.tokenizer import BPETokenizer
    tok = BPETokenizer(pattern="gpt4", special_tokens=["<|endoftext|>"])
    tok.train(text, vocab_size=1024)
    ids = tok.encode("Hello world<|endoftext|>", allowed_special="all")
    assert tok.decode(ids) == "Hello world<|endoftext|>"

    gpt2 = BPETokenizer.from_tiktoken("gpt2")   # same ids as tiktoken
"""
from __future__ import annotations

import heapq
import json
from collections import Counter
from pathlib import Path

import regex

# The exact patterns that tiktoken uses for "gpt2" and "cl100k_base" (GPT-4).
GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
)
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)
PATTERNS = {"gpt2": GPT2_SPLIT_PATTERN, "gpt4": GPT4_SPLIT_PATTERN, "cl100k": GPT4_SPLIT_PATTERN}


def get_pair_counts(ids, counts=None, freq=1):
    """Add freq to counts[(a, b)] for each adjacent pair in ids. Returns counts."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + freq
    return counts


def merge(ids, pair, new_id):
    """Replace each non-overlapping occurrence of pair (left to right) with new_id."""
    out, i, n = [], 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_merges(chunks, n_merges, byte_to_id=None, first_id=256, verbose=False):
    """Learn n_merges BPE merges from a Counter {chunk_bytes: frequency}.

    Incremental algorithm: the pair counts are updated only for the chunks that
    contain the merged pair, and a heap gives the most frequent pair.
    Ties go to the smallest pair (a, b), the same rule as
    ``min(counts, key=lambda p: (-counts[p], p))``.
    """
    byte_to_id = list(range(256)) if byte_to_id is None else byte_to_id
    words = [[byte_to_id[b] for b in w] for w in chunks]
    freqs = list(chunks.values())
    counts: dict = {}
    where: dict = {}
    for w, (ids, f) in enumerate(zip(words, freqs)):
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + f
            where.setdefault(pair, set()).add(w)
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)
    merges = {}
    for k in range(n_merges):
        best = None
        while heap:
            negc, p = heapq.heappop(heap)
            if counts.get(p, 0) == -negc and negc < 0:
                best = p
                break
        if best is None:
            break                                  # no pair left: every chunk is one token
        new_id = first_id + k
        merges[best] = new_id
        changed = set()
        for w in list(where.pop(best, ())):
            old = words[w]
            new = merge(old, best, new_id)
            if len(new) == len(old):
                continue
            f = freqs[w]
            for pair in zip(old, old[1:]):
                counts[pair] -= f
                changed.add(pair)
            for pair in zip(new, new[1:]):
                counts[pair] = counts.get(pair, 0) + f
                where.setdefault(pair, set()).add(w)
                changed.add(pair)
            words[w] = new
        counts.pop(best, None)
        for pair in changed:
            c = counts.get(pair, 0)
            if c > 0:
                heapq.heappush(heap, (-c, pair))
            elif pair in counts:
                del counts[pair]
        if verbose and (k + 1) % max(1, n_merges // 10) == 0:
            print(f"merge {k + 1}/{n_merges}: {best} -> {new_id} ({-negc} occurrences)")
    return merges


def load_tiktoken_ranks(name="gpt2"):
    """Return (mergeable_ranks, special_tokens, pattern) of a tiktoken encoding.

    Call llmlab.env.setup() first, so that tiktoken uses data/tiktoken as cache.
    """
    import tiktoken

    enc = tiktoken.get_encoding(name)
    return dict(enc._mergeable_ranks), dict(enc._special_tokens), enc._pat_str


def _parent_pair(token, ranks, max_rank):
    """Run BPE on token with only the merges of rank < max_rank. Returns the parts."""
    parts = [bytes([b]) for b in token]
    while True:
        best, best_rank = None, None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < max_rank and (best_rank is None or r < best_rank):
                best, best_rank = i, r
        if best is None:
            return parts
        parts[best:best + 2] = [parts[best] + parts[best + 1]]


def merges_from_ranks(ranks):
    """Convert tiktoken ranks {token_bytes: rank} to (byte_to_id, merges).

    tiktoken stores only the tokens and their ranks, not the merge pairs.
    The token of rank r is the result of one merge. To find its two parents,
    run BPE on its bytes with only the merges of rank < r: it stops at
    exactly two parts.
    """
    byte_to_id = [ranks[bytes([b])] for b in range(256)]
    merges = {}
    for tok, r in ranks.items():
        if len(tok) == 1:
            continue
        left, right = _parent_pair(tok, ranks, r)
        merges[(ranks[left], ranks[right])] = r
    return byte_to_id, merges


class BPETokenizer:
    """Byte-level BPE with regex pre-tokenization and special tokens."""

    def __init__(self, pattern="gpt4", special_tokens=None):
        self.pattern = PATTERNS.get(pattern, pattern) if pattern else None
        self._regex = regex.compile(self.pattern) if self.pattern else None
        self.byte_to_id = list(range(256))
        self.merges: dict = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self._special_names = list(special_tokens or [])
        self.special_tokens: dict = {}
        self._assign_special()
        self._cache: dict = {}

    # ----- vocabulary -----------------------------------------------------
    def _assign_special(self, ids=None):
        start = max(self.vocab) + 1
        self.special_tokens = ids or {s: start + i for i, s in enumerate(self._special_names)}
        self.inverse_special = {v: k for k, v in self.special_tokens.items()}
        self._special_regex = (
            regex.compile("(" + "|".join(regex.escape(s) for s in self.special_tokens) + ")")
            if self.special_tokens else None
        )

    def _rebuild_vocab(self):
        self.vocab = {self.byte_to_id[b]: bytes([b]) for b in range(256)}
        pending = sorted(self.merges.items(), key=lambda kv: kv[1])
        while pending:
            # A tokenizer that you train has each part before its merge, so one pass is enough.
            # Merges from tiktoken ranks can list a split whose part has a higher id: retry those.
            later = []
            for (a, b), new in pending:
                if new in self.vocab:
                    continue
                if a in self.vocab and b in self.vocab:
                    self.vocab[new] = self.vocab[a] + self.vocab[b]
                else:
                    later.append(((a, b), new))
            if len(later) == len(pending):
                raise ValueError("merges refer to ids that no merge produces")
            pending = later
        self._cache = {}

    @property
    def n_vocab(self):
        return max(max(self.vocab), max(self.special_tokens.values(), default=-1)) + 1

    # ----- training ---------------------------------------------------------
    def split(self, text):
        """Pre-tokenize: the list of chunks. BPE never merges across two chunks."""
        return self._regex.findall(text) if self._regex else [text]

    def train(self, text, vocab_size, verbose=False):
        """Learn vocab_size - 256 merges. Special tokens get the ids after them."""
        assert vocab_size >= 256
        chunks = Counter(c.encode("utf-8") for c in self.split(text))
        self.byte_to_id = list(range(256))
        self.merges = train_merges(chunks, vocab_size - 256, verbose=verbose)
        self._rebuild_vocab()
        self._assign_special()
        return self

    def truncated(self, vocab_size):
        """A copy that keeps only the first vocab_size - 256 merges (trained tokenizers)."""
        t = BPETokenizer(self.pattern, self._special_names)
        t.merges = {p: i for p, i in self.merges.items() if i < vocab_size}
        t._rebuild_vocab()
        t._assign_special()
        return t

    # ----- encoding ---------------------------------------------------------
    def _encode_chunk(self, chunk: bytes):
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = [self.byte_to_id[b] for b in chunk]
        merges, inf = self.merges, float("inf")
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, inf))
            if pair not in merges:
                break
            ids = merge(ids, pair, merges[pair])
        if len(self._cache) < 100_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text):
        """Encode text. Special-token strings are treated as plain text."""
        out = []
        for chunk in self.split(text):
            out.extend(self._encode_chunk(chunk.encode("utf-8")))
        return out

    def encode(self, text, allowed_special=frozenset(), disallowed_special="all"):
        """Encode text with the same special-token rules as tiktoken.

        allowed_special: a set of special strings, or "all". These become one id.
        disallowed_special: a set, or "all" (every special token that is not
        allowed). If text contains a disallowed special string, raise ValueError.
        Other special strings are encoded as plain text.
        """
        names = set(self.special_tokens)
        allowed = names if allowed_special == "all" else set(allowed_special)
        disallowed = (names - allowed) if disallowed_special == "all" else set(disallowed_special)
        for s in disallowed:
            if s in text:
                raise ValueError(f"text contains the disallowed special token {s!r}")
        if not allowed:
            return self.encode_ordinary(text)
        pat = regex.compile("(" + "|".join(regex.escape(s) for s in sorted(allowed, key=len, reverse=True)) + ")")
        out = []
        for i, part in enumerate(pat.split(text)):
            if i % 2 == 1:
                out.append(self.special_tokens[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    # ----- decoding ---------------------------------------------------------
    def decode_bytes(self, ids):
        return b"".join(
            self.inverse_special[i].encode("utf-8") if i in self.inverse_special else self.vocab[i]
            for i in ids
        )

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ----- save and load ----------------------------------------------------
    def save(self, path):
        data = {
            "pattern": self.pattern,
            "byte_to_id": self.byte_to_id,
            "merges": [[a, b, i] for (a, b), i in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        t = cls(data["pattern"], list(data["special_tokens"]))
        t.byte_to_id = data["byte_to_id"]
        t.merges = {(a, b): i for a, b, i in data["merges"]}
        t._rebuild_vocab()
        t._assign_special(data["special_tokens"])
        return t

    @classmethod
    def from_tiktoken(cls, name="gpt2"):
        """Load the ranks of a tiktoken encoding. encode() then gives the same ids."""
        ranks, special, pattern = load_tiktoken_ranks(name)
        t = cls(pattern, list(special))
        t.byte_to_id, t.merges = merges_from_ranks(ranks)
        t.vocab = {r: b for b, r in ranks.items()}
        t._cache = {}
        t._assign_special(special)
        return t

    def __repr__(self):
        return (f"BPETokenizer(n_vocab={self.n_vocab}, merges={len(self.merges)}, "
                f"special={list(self.special_tokens)})")
