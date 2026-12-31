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
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
PATTERNS = {
    "gpt2": GPT2_SPLIT_PATTERN,
    "gpt4": GPT4_SPLIT_PATTERN,
    "cl100k": GPT4_SPLIT_PATTERN,
}


def get_pair_counts(ids, counts=None, freq=1):
    """Add freq to counts[(a, b)] for each adjacent pair in ids. Returns counts."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + freq
    return counts


def merge(ids, pair, new_id):
    """Replace each non-overlapping occurrence of pair (left to right) with new_id."""
    first, second = pair
    merged = []
    position = 0
    last = len(ids) - 1
    while position <= last:
        if position < last and ids[position] == first and ids[position + 1] == second:
            merged.append(new_id)
            position += 2  # both ids of the pair are used
        else:
            merged.append(ids[position])
            position += 1
    return merged


def train_merges(chunks, n_merges, byte_to_id=None, first_id=256, verbose=False):
    """Learn n_merges BPE merges from a Counter {chunk_bytes: frequency}.

    Incremental algorithm: the pair counts are updated only for the chunks that
    contain the merged pair, and a heap gives the most frequent pair.
    Ties go to the smallest pair (a, b), the same rule as
    ``min(counts, key=lambda p: (-counts[p], p))``.
    """
    if byte_to_id is None:
        byte_to_id = list(range(256))
    # chunk_ids[c] is the current list of ids of chunk number c.
    chunk_ids = [[byte_to_id[byte] for byte in chunk] for chunk in chunks]
    frequencies = list(chunks.values())
    counts: dict = {}  # {pair: weighted count}
    chunks_with_pair: dict = {}  # {pair: set of chunk numbers that may contain it}
    for chunk_index, (ids, frequency) in enumerate(zip(chunk_ids, frequencies)):
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + frequency
            chunks_with_pair.setdefault(pair, set()).add(chunk_index)

    # heapq is a min-heap, so store -count: the top is the most frequent pair, and
    # for equal counts the smallest pair (the tie rule).
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)
    merges = {}
    for step in range(n_merges):
        best = None
        while heap:
            negative_count, pair = heapq.heappop(heap)
            is_current = counts.get(pair, 0) == -negative_count
            if is_current and negative_count < 0:
                best = pair
                break
            # Lazy deletion: an old entry for this pair, so skip it.
        if best is None:
            break  # no pair left: every chunk is one token
        new_id = first_id + step
        merges[best] = new_id

        changed_pairs = set()
        for chunk_index in list(chunks_with_pair.pop(best, ())):
            old_ids = chunk_ids[chunk_index]
            new_ids = merge(old_ids, best, new_id)
            if len(new_ids) == len(old_ids):
                continue  # the pair is no longer in this chunk
            frequency = frequencies[chunk_index]
            for pair in zip(old_ids, old_ids[1:]):
                counts[pair] -= frequency
                changed_pairs.add(pair)
            for pair in zip(new_ids, new_ids[1:]):
                counts[pair] = counts.get(pair, 0) + frequency
                chunks_with_pair.setdefault(pair, set()).add(chunk_index)
                changed_pairs.add(pair)
            chunk_ids[chunk_index] = new_ids
        counts.pop(best, None)

        # Push the new counts. The old heap entries of these pairs become stale.
        for pair in changed_pairs:
            count = counts.get(pair, 0)
            if count > 0:
                heapq.heappush(heap, (-count, pair))
            elif pair in counts:
                del counts[pair]
        if verbose and (step + 1) % max(1, n_merges // 10) == 0:
            print(
                f"merge {step + 1}/{n_merges}: {best} -> {new_id} "
                f"({-negative_count} occurrences)"
            )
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
    parts = [bytes([byte]) for byte in token]
    while True:
        best_index = None
        best_rank = max_rank  # only merges with a rank below max_rank can apply
        for index in range(len(parts) - 1):
            rank = ranks.get(parts[index] + parts[index + 1])
            if rank is not None and rank < best_rank:
                best_index = index
                best_rank = rank
        if best_index is None:
            return parts
        merged_part = parts[best_index] + parts[best_index + 1]
        parts[best_index : best_index + 2] = [merged_part]


def merges_from_ranks(ranks):
    """Convert tiktoken ranks {token_bytes: rank} to (byte_to_id, merges).

    tiktoken stores only the tokens and their ranks, not the merge pairs.
    The token of rank r is the result of one merge. To find its two parents,
    run BPE on its bytes with only the merges of rank < r: it stops at
    exactly two parts.
    """
    byte_to_id = [ranks[bytes([b])] for b in range(256)]
    merges = {}
    for token, rank in ranks.items():
        if len(token) == 1:
            continue
        left, right = _parent_pair(token, ranks, rank)
        merges[(ranks[left], ranks[right])] = rank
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
        if ids:
            self.special_tokens = ids
        else:
            first_free_id = max(self.vocab) + 1
            self.special_tokens = {
                name: first_free_id + offset
                for offset, name in enumerate(self._special_names)
            }
        self.inverse_special = {
            token_id: name for name, token_id in self.special_tokens.items()
        }
        if self.special_tokens:
            alternatives = "|".join(regex.escape(name) for name in self.special_tokens)
            self._special_regex = regex.compile("(" + alternatives + ")")
        else:
            self._special_regex = None

    def _rebuild_vocab(self):
        self.vocab = {self.byte_to_id[b]: bytes([b]) for b in range(256)}
        pending = sorted(self.merges.items(), key=lambda item: item[1])
        while pending:
            # A tokenizer that you train has each part before its merge, so one pass is enough.
            # Merges from tiktoken ranks can list a split whose part has a higher id: retry those.
            later = []
            for (left, right), new_id in pending:
                if new_id in self.vocab:
                    continue
                if left in self.vocab and right in self.vocab:
                    self.vocab[new_id] = self.vocab[left] + self.vocab[right]
                else:
                    later.append(((left, right), new_id))
            if len(later) == len(pending):
                raise ValueError("merges refer to ids that no merge produces")
            pending = later
        self._cache = {}

    @property
    def n_vocab(self):
        largest_id = max(self.vocab)
        largest_special = max(self.special_tokens.values(), default=-1)
        return max(largest_id, largest_special) + 1

    # ----- training ---------------------------------------------------------
    def split(self, text):
        """Pre-tokenize: the list of chunks. BPE never merges across two chunks."""
        return self._regex.findall(text) if self._regex else [text]

    def train(self, text, vocab_size, verbose=False):
        """Learn vocab_size - 256 merges. Special tokens get the ids after them."""
        assert vocab_size >= 256
        chunks = Counter(chunk.encode("utf-8") for chunk in self.split(text))
        self.byte_to_id = list(range(256))
        self.merges = train_merges(chunks, vocab_size - 256, verbose=verbose)
        self._rebuild_vocab()
        self._assign_special()
        return self

    def truncated(self, vocab_size):
        """A copy that keeps only the first vocab_size - 256 merges (trained tokenizers)."""
        copy = BPETokenizer(self.pattern, self._special_names)
        copy.merges = {
            pair: new_id for pair, new_id in self.merges.items() if new_id < vocab_size
        }
        copy._rebuild_vocab()
        copy._assign_special()
        return copy

    # ----- encoding ---------------------------------------------------------
    def _encode_chunk(self, chunk: bytes):
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = [self.byte_to_id[byte] for byte in chunk]
        merges = self.merges
        no_merge = float("inf")  # the rank of a pair that is not in merges
        while len(ids) >= 2:
            lowest_pair = min(
                zip(ids, ids[1:]), key=lambda pair: merges.get(pair, no_merge)
            )
            if lowest_pair not in merges:
                break  # no adjacent pair can merge
            ids = merge(ids, lowest_pair, merges[lowest_pair])
        if len(self._cache) < 100_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text):
        """Encode text. Special-token strings are treated as plain text."""
        ids = []
        for chunk in self.split(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text, allowed_special=frozenset(), disallowed_special="all"):
        """Encode text with the same special-token rules as tiktoken.

        allowed_special: a set of special strings, or "all". These become one id.
        disallowed_special: a set, or "all" (every special token that is not
        allowed). If text contains a disallowed special string, raise ValueError.
        Other special strings are encoded as plain text.
        """
        names = set(self.special_tokens)
        allowed = names if allowed_special == "all" else set(allowed_special)
        disallowed = (
            (names - allowed)
            if disallowed_special == "all"
            else set(disallowed_special)
        )
        for name in disallowed:
            if name in text:
                raise ValueError(f"text contains the disallowed special token {name!r}")
        if not allowed:
            return self.encode_ordinary(text)
        # Longest first, so that a special string wins over its own prefix.
        longest_first = sorted(allowed, key=len, reverse=True)
        alternatives = "|".join(regex.escape(name) for name in longest_first)
        split_pattern = regex.compile("(" + alternatives + ")")
        ids = []
        # With a group in the pattern, split() puts the separators at the odd indexes.
        for index, part in enumerate(split_pattern.split(text)):
            is_special = index % 2 == 1
            if is_special:
                ids.append(self.special_tokens[part])
            elif part:
                ids.extend(self.encode_ordinary(part))
        return ids

    # ----- decoding ---------------------------------------------------------
    def _token_bytes(self, token_id):
        if token_id in self.inverse_special:
            return self.inverse_special[token_id].encode("utf-8")
        return self.vocab[token_id]

    def decode_bytes(self, ids):
        return b"".join(self._token_bytes(token_id) for token_id in ids)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ----- save and load ----------------------------------------------------
    def save(self, path):
        data = {
            "pattern": self.pattern,
            "byte_to_id": self.byte_to_id,
            "merges": [
                [left, right, new_id] for (left, right), new_id in self.merges.items()
            ],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        tokenizer = cls(data["pattern"], list(data["special_tokens"]))
        tokenizer.byte_to_id = data["byte_to_id"]
        tokenizer.merges = {
            (left, right): new_id for left, right, new_id in data["merges"]
        }
        tokenizer._rebuild_vocab()
        tokenizer._assign_special(data["special_tokens"])
        return tokenizer

    @classmethod
    def from_tiktoken(cls, name="gpt2"):
        """Load the ranks of a tiktoken encoding. encode() then gives the same ids."""
        ranks, special, pattern = load_tiktoken_ranks(name)
        tokenizer = cls(pattern, list(special))
        tokenizer.byte_to_id, tokenizer.merges = merges_from_ranks(ranks)
        tokenizer.vocab = {rank: token for token, rank in ranks.items()}
        tokenizer._cache = {}
        tokenizer._assign_special(special)
        return tokenizer

    def __repr__(self):
        return (
            f"BPETokenizer(n_vocab={self.n_vocab}, merges={len(self.merges)}, "
            f"special={list(self.special_tokens)})"
        )
