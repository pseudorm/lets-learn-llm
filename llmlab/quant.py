"""Sampling, constrained decoding, and quantization (notebook 17).

Part 1, sampling. The logits processors follow the definitions of vLLM
(``vllm/model_executor/layers/utils.py::apply_penalties`` and
``vllm/_custom_ops.py::apply_repetition_penalties_torch``) and the order of the
vLLM v1 sampler: penalties, then temperature, then min-p, then top-k and top-p.

Part 2, structured output. A small regular-expression compiler (Thompson NFA,
then a DFA by subset construction) and a token mask for each DFA state, as in
Outlines (Willard and Louf, 2023).

Part 3, quantization. Round-to-nearest INT8/INT4 (absmax and zero-point,
per tensor, per channel, group-wise), GPTQ (Frantar et al., 2023, Algorithm 1),
AWQ (Lin et al., 2024, Eq. 4-5), LLM.int8() (Dettmers et al., 2022, Eq. 8),
emulated FP8 and NVFP4, and KV cache quantization (KIVI, Liu et al., 2024).

All quantizers here are "fake quantizers": they return the dequantized values in
float32, so that a normal PyTorch model can use them. Notebook 18 uses
``kv_bytes_per_token`` and ``fake_quant_kv``.

``round_to_float`` duplicates ``llmlab.roofline.round_to_float`` of notebook 11,
so that this module does not depend on it.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

NEG_INF = -float("inf")

# =============================================================================
# Part 1: sampling
# =============================================================================


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest logits of each row, set the others to -inf. k <= 0 keeps all."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    kth = logits.topk(k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, NEG_INF)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of tokens whose probability sums to at least p (nucleus sampling)."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_ids = logits.sort(dim=-1, descending=True)
    sorted_probs = sorted_logits.softmax(-1)
    # Remove a token if the tokens before it already reach p. The first token has 0
    # before it, so at least one token stays.
    mass_before = sorted_probs.cumsum(-1) - sorted_probs
    remove_sorted = mass_before >= p
    # Undo the sort: put remove_sorted[j] at position sorted_ids[j].
    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_ids, remove_sorted)
    return logits.masked_fill(remove, NEG_INF)


def min_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the tokens with probability >= p * (largest probability) (Nguyen et al., 2025, Eq. 1-2)."""
    if p <= 0.0:
        return logits
    probs = logits.softmax(-1)
    threshold = p * probs.amax(-1, keepdim=True)
    return logits.masked_fill(probs < threshold, NEG_INF)


def token_counts(ids, vocab_size: int) -> torch.Tensor:
    """The number of times that each token id occurs in ids. Returns (vocab_size,) long."""
    ids = torch.as_tensor(list(ids), dtype=torch.long)
    return torch.bincount(ids, minlength=vocab_size)[:vocab_size]


def apply_penalties(
    logits: torch.Tensor,
    prompt_ids,
    output_ids,
    presence: float = 0.0,
    frequency: float = 0.0,
    repetition: float = 1.0,
) -> torch.Tensor:
    """The three penalties of vLLM for one row of logits (V,). Returns a new tensor.

    repetition (CTRL, Keskar et al. 2019): for each token in the prompt OR the output,
    a positive logit is divided by the penalty and a negative logit is multiplied by it.
    frequency and presence (OpenAI API): count only the OUTPUT tokens.
    logit -= frequency * count(token) + presence * (count(token) > 0).
    """
    V = logits.size(-1)
    out_counts = token_counts(output_ids, V).to(logits.device)
    in_output = out_counts > 0
    in_prompt = token_counts(prompt_ids, V).to(logits.device) > 0
    seen = in_prompt | in_output
    # The penalty is `repetition` for the seen tokens and 1 (no change) for the others.
    penalty = torch.where(
        seen, torch.full_like(logits, repetition), torch.ones_like(logits)
    )
    # Divide a positive logit and multiply a negative one, so that both go down.
    logits = logits * torch.where(logits > 0, 1.0 / penalty, penalty)
    logits = logits - frequency * out_counts.to(logits.dtype)
    return logits - presence * in_output.to(logits.dtype)


@dataclass
class SamplingParams:
    """The parameters of vLLM's SamplingParams that this module implements. temperature 0 is greedy."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None


def process_logits(
    logits: torch.Tensor, sp: SamplingParams, prompt_ids=(), output_ids=()
) -> torch.Tensor:
    """One row of raw logits (V,) to the logits that the sampler draws from, in the vLLM order."""
    logits = logits.float()
    if sp.presence_penalty or sp.frequency_penalty or sp.repetition_penalty != 1.0:
        logits = apply_penalties(
            logits,
            prompt_ids,
            output_ids,
            sp.presence_penalty,
            sp.frequency_penalty,
            sp.repetition_penalty,
        )
    if sp.temperature == 0:
        return logits
    logits = logits / sp.temperature
    logits = min_p_filter(logits, sp.min_p)
    logits = top_k_filter(logits, sp.top_k)
    return top_p_filter(logits, sp.top_p)


def sample_token(logits: torch.Tensor, sp: SamplingParams, generator=None) -> int:
    """Draw one token from processed logits (V,). temperature 0 gives the argmax."""
    if sp.temperature == 0:
        return int(logits.argmax())
    return int(torch.multinomial(logits.softmax(-1).cpu(), 1, generator=generator))


@torch.no_grad()
def generate(
    model,
    prompt_ids,
    sp: SamplingParams | None = None,
    max_new_tokens: int = 50,
    eos_id: int | None = None,
    constraint=None,
) -> list[int]:
    """Generate with a Hugging Face causal LM, its KV cache, and process_logits.

    constraint: an object with ``mask(state) -> bool (V,)``, ``advance(state, token) -> state``,
    ``start`` and ``is_done(state)`` (for example RegexConstraint). The mask is applied to the
    logits after the penalties and before temperature, top-k, and top-p.
    """
    from transformers import DynamicCache

    sp = sp or SamplingParams()
    generator = None
    if sp.seed is not None:
        generator = torch.Generator().manual_seed(sp.seed)
    device = next(model.parameters()).device
    prompt_ids = list(prompt_ids)
    cache = DynamicCache()
    input_ids = torch.tensor([prompt_ids], device=device)
    out_ids: list[int] = []
    state = constraint.start if constraint is not None else None
    for _ in range(max_new_tokens):
        output = model(input_ids=input_ids, cache=cache, use_cache=True)
        logits = output.logits[0, -1].float()
        if constraint is None:
            logits = process_logits(logits, sp, prompt_ids, out_ids)
        else:
            logits = _constrained_logits(
                logits, sp, prompt_ids, out_ids, constraint, state
            )
        token = sample_token(logits, sp, generator)
        if eos_id is not None and token == eos_id:
            break
        out_ids.append(token)
        if constraint is not None:
            state = constraint.advance(state, token)
            if constraint.is_done(state):
                break
        input_ids = torch.tensor([[token]], device=device)
    return out_ids


def _constrained_logits(logits, sp, prompt_ids, out_ids, constraint, state):
    """The vLLM order with a constraint: penalties, then the mask, then the rest."""
    penalties_only = SamplingParams(
        temperature=0,
        presence_penalty=sp.presence_penalty,
        frequency_penalty=sp.frequency_penalty,
        repetition_penalty=sp.repetition_penalty,
    )
    logits = process_logits(logits, penalties_only, prompt_ids, out_ids)
    vocab_size = logits.size(-1)
    mask = constraint.mask(state)[:vocab_size].to(logits.device)
    logits = logits.masked_fill(~mask, NEG_INF)
    if sp.temperature == 0:
        return logits
    filters_only = SamplingParams(
        temperature=sp.temperature, top_k=sp.top_k, top_p=sp.top_p, min_p=sp.min_p
    )
    return process_logits(logits, filters_only)


@torch.no_grad()
def constrained_distributions(model, prompt_ids, constraint, prune: float = 1e-6):
    """The exact distribution over complete strings of two samplers with a constraint.

    "masked": at each step, mask the logits and renormalize (what constrained decoders do).
    "true": the model distribution conditioned on the output being in the language,
    p(s) / sum of p(s') over the language. Both sum over all tokenizations of each string.
    The language must be finite and prefix-free (constraint.is_done marks the end).
    Paths with masked probability < prune are dropped. Returns (dict string -> (true, masked),
    the masked mass found, the number of forward rows).
    """
    device = next(model.parameters()).device
    # Each path: (tokens, DFA state, log p of the model, log p of the masked decoder).
    frontier = [([], constraint.start, 0.0, 0.0)]
    finished: dict[tuple, tuple] = {}
    rows = 0
    while frontier:
        batch = [list(prompt_ids) + path[0] for path in frontier]
        input_ids = torch.tensor(batch, device=device)
        logprobs = model(input_ids=input_ids).logits[:, -1].float().log_softmax(-1)
        rows += len(frontier)
        next_frontier = []
        for path, token_logprobs in zip(frontier, logprobs):
            tokens, state, logp_model, logp_masked = path
            mask = constraint.mask(state)[: token_logprobs.numel()].to(device)
            masked_logprobs = token_logprobs.masked_fill(~mask, NEG_INF).log_softmax(-1)
            for token in mask.nonzero().flatten().tolist():
                new_logp_masked = logp_masked + masked_logprobs[token].item()
                if math.exp(new_logp_masked) < prune:
                    continue
                new_state = constraint.advance(state, token)
                new_path = (
                    tokens + [token],
                    new_state,
                    logp_model + token_logprobs[token].item(),
                    new_logp_masked,
                )
                if constraint.is_done(new_state):
                    finished[tuple(new_path[0])] = new_path
                else:
                    next_frontier.append(new_path)
        frontier = next_frontier
    # Sum over all tokenizations of each string: [p model, p masked].
    by_string: dict[str, list] = {}
    for tokens, _, logp_model, logp_masked in finished.values():
        text = "".join(constraint.token_strs[token] for token in tokens)
        totals = by_string.setdefault(text, [0.0, 0.0])
        totals[0] += math.exp(logp_model)
        totals[1] += math.exp(logp_masked)
    language_mass = sum(p_model for p_model, _ in by_string.values())
    masked_found = sum(p_masked for _, p_masked in by_string.values())
    distributions = {
        text: (p_model / language_mass, p_masked)
        for text, (p_model, p_masked) in by_string.items()
    }
    return distributions, masked_found, rows


def distinct_ngrams(ids, n: int = 4) -> float:
    """The share of distinct n-grams in a token list (1.0 = no repeated n-gram)."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


# =============================================================================
# Part 2: structured output with a regular expression
# =============================================================================

ALPHABET = [chr(code) for code in range(32, 127)] + ["\n", "\t"]
_DIGITS = set("0123456789")
_WORD = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_SPACE = set(" \t\n")
_ESCAPES = {"d": _DIGITS, "w": _WORD, "s": _SPACE, "n": {"\n"}, "t": {"\t"}}


class _Parser:
    """A recursive-descent parser for a small regex dialect.

    Supported: literals, escapes (\\. \\{ \\d \\w \\s ...), [...] and [^...] classes, ., (...),
    |, ?, *, +, {m}, {m,n}. The result is a tree of tuples:
    ("set", chars), ("cat", [nodes]), ("alt", [nodes]), ("rep", node, lo, hi), ("eps",).
    hi = None means no upper limit.
    """

    def __init__(self, pattern: str):
        self.pattern = pattern
        self.pos = 0

    def peek(self):
        if self.pos < len(self.pattern):
            return self.pattern[self.pos]
        return None

    def take(self):
        char = self.pattern[self.pos]
        self.pos += 1
        return char

    def parse(self):
        node = self.alt()
        if self.pos != len(self.pattern):
            raise ValueError(f"unexpected {self.pattern[self.pos]!r} at {self.pos}")
        return node

    def alt(self):
        branches = [self.cat()]
        while self.peek() == "|":
            self.take()
            branches.append(self.cat())
        return branches[0] if len(branches) == 1 else ("alt", branches)

    def cat(self):
        items = []
        while self.peek() not in (None, "|", ")"):
            items.append(self.repeat())
        return ("cat", items) if items else ("eps",)

    def repeat(self):
        node = self.atom()
        while self.peek() in ("?", "*", "+", "{"):
            char = self.take()
            if char == "?":
                node = ("rep", node, 0, 1)
            elif char == "*":
                node = ("rep", node, 0, None)
            elif char == "+":
                node = ("rep", node, 1, None)
            else:
                node = ("rep", node, *self.braces())
        return node

    def braces(self):
        """Read the body of {m}, {m,} or {m,n} (the "{" is already taken). Returns (lo, hi)."""
        close = self.pattern.index("}", self.pos)
        body = self.pattern[self.pos : close]
        self.pos = close + 1
        lo_text, comma, hi_text = body.partition(",")
        lo = int(lo_text)
        if not comma:
            return lo, lo  # {m}
        if not hi_text:
            return lo, None  # {m,}
        return lo, int(hi_text)  # {m,n}

    def escape(self):
        char = self.take()
        return _ESCAPES.get(char, {char})

    def char_class(self):
        """Read [...] or [^...] (the "[" is already taken). Returns the set of characters."""
        negated = self.peek() == "^"
        if negated:
            self.take()
        chars: set[str] = set()
        while self.peek() != "]":
            first = self.take()
            members = self.escape() if first == "\\" else {first}
            is_range = (
                self.peek() == "-"
                and self.pattern[self.pos + 1] != "]"
                and len(members) == 1
            )
            if is_range:
                self.take()  # the "-"
                last = self.take()
                members = {chr(code) for code in range(ord(first), ord(last) + 1)}
            chars |= members
        self.take()  # the "]"
        return set(ALPHABET) - chars if negated else chars

    def atom(self):
        char = self.take()
        if char == "(":
            node = self.alt()
            if self.take() != ")":
                raise ValueError("missing )")
            return node
        if char == "[":
            return ("set", frozenset(self.char_class()))
        if char == "\\":
            return ("set", frozenset(self.escape()))
        if char == ".":
            return ("set", frozenset(set(ALPHABET) - {"\n"}))
        return ("set", frozenset({char}))


class _NFA:
    """Thompson construction: edges[state] is a list of (charset or None for epsilon, target)."""

    def __init__(self):
        self.edges: list[list] = []

    def new(self) -> int:
        self.edges.append([])
        return len(self.edges) - 1

    def link(self, source: int, target: int) -> None:
        """Add an epsilon edge."""
        self.edges[source].append((None, target))

    def build(self, node) -> tuple[int, int]:
        """Build the NFA of node. Returns (entry state, exit state)."""
        kind = node[0]
        if kind == "eps":
            state = self.new()
            return state, state
        if kind == "set":
            entry, exit_ = self.new(), self.new()
            self.edges[entry].append((node[1], exit_))
            return entry, exit_
        if kind == "cat":
            entry, exit_ = self.build(node[1][0])
            for child in node[1][1:]:
                child_entry, child_exit = self.build(child)
                self.link(exit_, child_entry)
                exit_ = child_exit
            return entry, exit_
        if kind == "alt":
            entry, exit_ = self.new(), self.new()
            for child in node[1]:
                child_entry, child_exit = self.build(child)
                self.link(entry, child_entry)
                self.link(child_exit, exit_)
            return entry, exit_
        if kind == "rep":
            return self.build_repeat(*node[1:])
        raise ValueError(kind)

    def build_repeat(self, child, lo: int, hi: int | None) -> tuple[int, int]:
        """child{lo,hi}: lo required copies, then a loop (hi None) or hi - lo optional copies."""
        entry = current = self.new()
        for _ in range(lo):
            child_entry, child_exit = self.build(child)
            self.link(current, child_entry)
            current = child_exit
        if hi is None:
            child_entry, child_exit = self.build(child)
            end = self.new()
            for source in (current, child_exit):
                self.link(source, child_entry)
                self.link(source, end)
            return entry, end
        end = self.new()
        for _ in range(hi - lo):
            child_entry, child_exit = self.build(child)
            self.link(current, child_entry)
            self.link(current, end)
            current = child_exit
        self.link(current, end)
        return entry, end


@dataclass
class DFA:
    """A deterministic automaton over characters. trans[state] maps a character to the next state."""

    trans: list[dict]
    accept: set
    start: int = 0

    def walk(self, state: int, text: str) -> int | None:
        """The state after reading text, or None if the text leaves the language."""
        for char in text:
            state = self.trans[state].get(char)
            if state is None:
                return None
        return state

    def fullmatch(self, text: str) -> bool:
        end_state = self.walk(self.start, text)
        return end_state is not None and end_state in self.accept


def _epsilon_closure(nfa: _NFA, states) -> frozenset:
    """All NFA states that the epsilon edges reach from states."""
    stack = list(states)
    reached = set(states)
    while stack:
        state = stack.pop()
        for charset, target in nfa.edges[state]:
            if charset is None and target not in reached:
                reached.add(target)
                stack.append(target)
    return frozenset(reached)


def _live_states(trans: list[dict], accept: set) -> set:
    """The DFA states that can reach an accepting state."""
    live = set(accept)
    changed = True
    while changed:
        changed = False
        for state, edges in enumerate(trans):
            if state not in live and any(t in live for t in edges.values()):
                live.add(state)
                changed = True
    return live


def compile_regex(pattern: str) -> DFA:
    """Compile a regex of the small dialect of _Parser into a DFA with no dead states."""
    nfa = _NFA()
    nfa_start, nfa_accept = nfa.build(_Parser(pattern).parse())
    # Subset construction: each DFA state is a set of NFA states.
    start = _epsilon_closure(nfa, {nfa_start})
    dfa_id = {start: 0}
    trans: list[dict] = [{}]
    todo = [start]
    while todo:
        subset = todo.pop()
        for char in ALPHABET:
            targets = {
                target
                for state in subset
                for charset, target in nfa.edges[state]
                if charset is not None and char in charset
            }
            if not targets:
                continue
            next_subset = _epsilon_closure(nfa, targets)
            if next_subset not in dfa_id:
                dfa_id[next_subset] = len(trans)
                trans.append({})
                todo.append(next_subset)
            trans[dfa_id[subset]][char] = dfa_id[next_subset]
    accept = {i for subset, i in dfa_id.items() if nfa_accept in subset}
    # Remove the states that cannot reach an accepting state: the model must never enter them.
    live = _live_states(trans, accept)
    trans = [{c: t for c, t in edges.items() if t in live} for edges in trans]
    return DFA(trans, accept, 0)


def token_strings(tok) -> list[str]:
    """The text of each token id. Special tokens and tokens that are not whole UTF-8 characters get ''."""
    special = set(tok.all_special_ids)
    texts = []
    for token_id in range(len(tok)):
        text = "" if token_id in special else tok.decode([token_id])
        texts.append("" if "�" in text else text)  # a part of a UTF-8 character
    return texts


def allowed_tokens(
    dfa: DFA, state: int, token_strs: list[str], eos_id: int | None = None
) -> torch.Tensor:
    """Reference token mask: True for each token whose text keeps the DFA alive from state."""
    mask = torch.zeros(len(token_strs), dtype=torch.bool)
    for token_id, text in enumerate(token_strs):
        if text and dfa.walk(state, text) is not None:
            mask[token_id] = True
    if eos_id is not None and state in dfa.accept:
        mask[eos_id] = True
    return mask


class RegexConstraint:
    """A regex constraint for ``generate``. It caches one mask for each DFA state (an Outlines-style index).

    mask_fn(dfa, state, token_strs, eos_id) computes a mask. It defaults to allowed_tokens.
    """

    def __init__(
        self, pattern: str, tok, token_strs: list[str] | None = None, mask_fn=None
    ):
        self.dfa = compile_regex(pattern)
        self.token_strs = token_strs if token_strs is not None else token_strings(tok)
        self.eos_id = tok.eos_token_id
        self.mask_fn = mask_fn or allowed_tokens
        self.cache: dict[int, torch.Tensor] = {}
        self.start = self.dfa.start

    def mask(self, state: int) -> torch.Tensor:
        if state not in self.cache:
            self.cache[state] = self.mask_fn(
                self.dfa, state, self.token_strs, self.eos_id
            )
        return self.cache[state]

    def advance(self, state: int, token: int) -> int:
        return self.dfa.walk(state, self.token_strs[token])

    def is_done(self, state: int) -> bool:
        """True when the text is complete and no character can follow."""
        return state in self.dfa.accept and not self.dfa.trans[state]


# =============================================================================
# Part 3: integer quantization (round to nearest)
# =============================================================================


def quantize(
    w: torch.Tensor,
    bits: int = 8,
    group_size: int | None = None,
    symmetric: bool = True,
):
    """Quantize w along its last dim. Returns (q, scale, zero) with w ~ (q - zero) * scale.

    group_size None: one scale for each row (per output channel of a weight, per token of
    an activation). Else the last dim is cut into groups of group_size values.
    symmetric (absmax): scale = amax / (2^(b-1) - 1), zero = 0, q in [-(2^(b-1)-1), 2^(b-1)-1].
    asymmetric (zero-point): scale = (max - min) / (2^b - 1), zero = round(-min / scale), q in [0, 2^b - 1].
    """
    shape = w.shape
    g = shape[-1] if group_size is None else group_size
    groups = w.float().reshape(-1, g)  # (n_groups, g)
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        amax = groups.abs().amax(-1, keepdim=True)  # (n_groups, 1)
        scale = (amax / qmax).clamp(min=1e-12)  # an all-zero group must not give 0 / 0
        zero = torch.zeros_like(scale)
        q = torch.clamp(torch.round(groups / scale), -qmax, qmax)
    else:
        qmax = 2**bits - 1
        low = groups.amin(-1, keepdim=True).clamp(max=0)  # so that 0 is on the grid
        high = groups.amax(-1, keepdim=True).clamp(min=0)
        scale = ((high - low) / qmax).clamp(min=1e-12)
        zero = torch.round(-low / scale)
        q = torch.clamp(torch.round(groups / scale) + zero, 0, qmax)
    return q.reshape(shape), scale, zero


def dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    group_size: int | None = None,
):
    """(q - zero) * scale, group by group. The inverse of quantize (float32 result)."""
    shape = q.shape
    g = shape[-1] if group_size is None else group_size
    return ((q.float().reshape(-1, g) - zero) * scale).reshape(shape)


def fake_quant(
    w: torch.Tensor,
    bits: int = 8,
    group_size: int | None = None,
    symmetric: bool = True,
):
    """quantize then dequantize (float32 result)."""
    q, scale, zero = quantize(w, bits, group_size, symmetric)
    return dequantize(q, scale, zero, group_size)


def fake_quant_tensor(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric absmax with ONE scale for the whole tensor."""
    return fake_quant(w.reshape(1, -1), bits).reshape(w.shape)


def bits_per_weight(
    bits: int,
    group_size: int | None,
    in_features: int,
    symmetric: bool = True,
    scale_bits: int = 16,
) -> float:
    """Storage cost: the code, plus one scale (and one zero-point if asymmetric) for each group."""
    g = in_features if group_size is None else group_size
    return bits + (scale_bits + (0 if symmetric else bits)) / g


# =============================================================================
# GPTQ
# =============================================================================


def gptq_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    group_size: int | None = 128,
    symmetric: bool = False,
    blocksize: int = 128,
    percdamp: float = 0.01,
) -> torch.Tensor:
    """GPTQ for one linear layer (Frantar et al., 2023, Algorithm 1). Returns the dequantized weight.

    W: (d_row, d_col) = (out, in). H: (d_col, d_col), proportional to X X^T of the inputs.
    The grid of each group is computed from the current (already updated) weights when the
    group starts. The reference code (IST-DASLab/gptq, gptq.py) does the same when the
    group starts at a block boundary.
    """
    dtype = torch.float64 if W.dtype == torch.float64 else torch.float32
    W = W.clone().to(dtype)
    H = H.clone().to(dtype)
    d_row, d_col = W.shape
    # An input that is always 0 has H_jj = 0. Its weight has no effect, so set it to 0.
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(d_col, device=H.device)
    H_inv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    U = torch.linalg.cholesky(H_inv, upper=True)  # H^-1 = U^T U
    W_quant = torch.zeros_like(W)
    g = d_col if group_size is None else group_size
    scale = zero = None
    for block_start in range(0, d_col, blocksize):
        block_end = min(block_start + blocksize, d_col)
        W_block = W[:, block_start:block_end].clone()
        U_block = U[block_start:block_end, block_start:block_end]
        errors = torch.zeros_like(W_block)  # the scaled error e of each column
        for i in range(block_end - block_start):
            column = block_start + i
            if column % g == 0:
                # A new group: compute the grid from the weights as they are now.
                current = torch.cat([W_block[:, i:], W[:, block_end:]], 1)
                _, scale, zero = quantize(current[:, :g], bits, None, symmetric)
            w = W_block[:, i]
            q = quant_column(w, scale, zero, bits, symmetric)
            W_quant[:, column] = q
            error = (w - q) / U_block[i, i]
            W_block[:, i:] -= error[:, None] @ U_block[i, i:][None, :]
            errors[:, i] = error
        # Lazy batch update: apply the errors of the block to the later columns at once.
        W[:, block_end:] -= errors @ U[block_start:block_end, block_end:]
    return W_quant


def quant_column(w, scale, zero, bits, symmetric):
    """Quantize one column w (d_row,) with a fixed grid: scale, zero are (d_row, 1)."""
    scale, zero = scale[:, 0], zero[:, 0]
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    qmax = 2**bits - 1
    q = torch.clamp(torch.round(w / scale) + zero, 0, qmax)
    return (q - zero) * scale


def layer_output_error(W: torch.Tensor, Wq: torch.Tensor, X: torch.Tensor) -> float:
    """The GPTQ objective ||W X - Wq X||^2 / ||W X||^2. X: (n_tokens, d_col)."""
    ref = X @ W.T
    return ((X @ Wq.T - ref).pow(2).sum() / ref.pow(2).sum()).item()


# =============================================================================
# AWQ
# =============================================================================


def awq_search(Ws: list[torch.Tensor], X: torch.Tensor, quant_fn, n_grid: int = 20):
    """AWQ scale search for linears that share the input X (Lin et al., 2024, Eq. 4-5).

    s = mean|x|^alpha for alpha in {0, 1/n_grid, ..., (n_grid-1)/n_grid}, normalized as in
    llm-awq (divided by sqrt(max(s) * min(s))). The loss is the MSE of the concatenated outputs.
    Returns (best scales (d_col,), best alpha, list of losses).
    """
    x_mean = X.abs().mean(0)  # (d_in,)
    W = torch.cat(Ws, 0).float()  # all outputs that read X: (sum of d_out, d_in)
    reference = X @ W.T
    best_loss = float("inf")
    best_scales = None
    best_alpha = 0.0
    losses = []
    for step in range(n_grid):
        alpha = step / n_grid
        scales = x_mean.pow(alpha).clamp(min=1e-4)
        scales = scales / (scales.max() * scales.min()).sqrt()
        W_quant = quant_fn(W * scales) / scales
        loss = (X @ W_quant.T - reference).pow(2).mean().item()
        losses.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_scales = scales
            best_alpha = alpha
    return best_scales, best_alpha, losses


def awq_apply(W: torch.Tensor, s: torch.Tensor, quant_fn) -> torch.Tensor:
    """Q(W diag(s)) diag(s)^-1. In a real kernel diag(s)^-1 goes into the op before the layer."""
    return quant_fn(W.float() * s) / s


# =============================================================================
# Activations, outliers, and LLM.int8()
# =============================================================================


def fake_quant_act(x: torch.Tensor, bits: int = 8, mode: str = "token") -> torch.Tensor:
    """Symmetric absmax for activations (..., d): mode "token" (one scale per row) or "tensor"."""
    if mode == "tensor":
        return fake_quant_tensor(x, bits)
    return fake_quant(x, bits)


def int8_matmul(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Vector-wise INT8 matmul X W^T: one scale per row of X and one per row of W (out channel).

    The int8 products are summed exactly, then scaled back (Dettmers et al., 2022, Section 3.1).
    A GPU sums in int32. Here float64 is exact too (127^2 * d < 2^53) and much faster on CPU.
    """
    X_int, X_scale, _ = quantize(X, 8)  # X_scale: (n, 1), one for each token
    W_int, W_scale, _ = quantize(W, 8)  # W_scale: (d_out, 1), one for each output
    integer_sum = X_int.double() @ W_int.double().T  # exact
    return (integer_sum * X_scale.double() * W_scale.double().T).float()


def outlier_dims(X: torch.Tensor, threshold: float = 6.0) -> torch.Tensor:
    """The feature dims (columns of X) with at least one value of magnitude >= threshold."""
    return (X.abs() >= threshold).any(0).nonzero().flatten()


def llm_int8_matmul(
    X: torch.Tensor, W: torch.Tensor, threshold: float = 6.0
) -> torch.Tensor:
    """LLM.int8(): the outlier columns of X (and those input columns of W) in float, the rest in INT8."""
    outliers = outlier_dims(X, threshold)
    regular = torch.ones(X.shape[1], dtype=torch.bool, device=X.device)
    regular[outliers] = False
    float_part = X[:, outliers] @ W[:, outliers].T
    int8_part = int8_matmul(X[:, regular], W[:, regular])
    return float_part + int8_part


# =============================================================================
# Floating-point formats (emulated)
# =============================================================================

FP_FORMATS = {"e4m3": (4, 3, 448.0), "e5m2": (5, 2, 57344.0), "e2m1": (2, 1, 6.0)}


def round_to_float(
    x: torch.Tensor, exp_bits: int, man_bits: int, max_value: float
) -> torch.Tensor:
    """Round to the nearest value of a small float format (ties to even, subnormals kept, saturate)."""
    x = x.float()
    min_exponent = 2 - 2 ** (exp_bits - 1)
    _, exponent = torch.frexp(x)  # x = mantissa * 2^exponent, mantissa in [0.5, 1)
    # Below the smallest normal exponent, the step stays fixed: the subnormals.
    exponent = (exponent - 1).clamp(min=min_exponent)
    step = torch.ldexp(torch.ones_like(x), exponent - man_bits)
    return (torch.round(x / step) * step).clamp(-max_value, max_value)


def fake_quant_fp(
    x: torch.Tensor, fmt: str = "e4m3", group_size: int | None = None
) -> torch.Tensor:
    """FP8/FP4 with one float32 scale for each row (or group): amax maps to the largest value."""
    shape = x.shape
    g = shape[-1] if group_size is None else group_size
    groups = x.float().reshape(-1, g)
    exp_bits, man_bits, max_value = FP_FORMATS[fmt]
    amax = groups.abs().amax(-1, keepdim=True)
    scale = (amax / max_value).clamp(min=1e-12)
    rounded = round_to_float(groups / scale, exp_bits, man_bits, max_value)
    return (rounded * scale).reshape(shape)


def fake_quant_nvfp4(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """NVFP4: E2M1 values, one E4M3 scale per 16 values, one FP32 scale per tensor.

    The scales follow NVIDIA 2025, "Pretraining LLMs with NVFP4", Appendix B.
    """
    return _fake_quant_e4m3_blocks(
        x, block, 6.0, lambda values: round_to_float(values, 2, 1, 6.0)
    )


def fake_quant_int4_e4m3(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """The same storage as NVFP4 (4-bit codes, E4M3 block scales, FP32 tensor scale), but a uniform INT4 grid."""
    return _fake_quant_e4m3_blocks(
        x, block, 7.0, lambda values: torch.clamp(torch.round(values), -7, 7)
    )


def _fake_quant_e4m3_blocks(x: torch.Tensor, block: int, grid_max: float, round_fn):
    """Two-level scales: one FP32 scale for the tensor, one E4M3 scale for each block.

    grid_max is the largest value of the 4-bit grid, and round_fn rounds to that grid.
    """
    shape = x.shape
    blocks = x.float().reshape(-1, block)
    amax = blocks.abs().max()
    if amax == 0:
        return torch.zeros(shape)
    # The tensor scale maps amax to grid_max * 448, the largest E4M3 value.
    tensor_scale = grid_max * 448.0 / amax
    block_amax = blocks.abs().amax(-1, keepdim=True)
    block_scale = (block_amax / grid_max * tensor_scale).to(torch.float8_e4m3fn).float()
    scale = block_scale / tensor_scale
    # A block scale can round to 0 in E4M3. Such a block becomes 0.
    nonzero = scale > 0
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
    codes = round_fn(blocks / safe_scale)
    return torch.where(nonzero, codes * scale, torch.zeros_like(codes)).reshape(shape)


# =============================================================================
# KV cache quantization
# =============================================================================


def fake_quant_kv(
    x: torch.Tensor, bits: int, axis: str = "token", group_size: int = 32
) -> torch.Tensor:
    """Asymmetric fake quantization of a key or value tensor (B, H, T, D).

    axis "token": one scale for each token of each head (over the D channels).
    axis "channel": one scale for each channel, over groups of group_size tokens (KIVI keys).
    A last partial group of tokens is quantized with its own, smaller group.
    """
    if axis == "token":
        return fake_quant(x, bits, None, symmetric=False)
    T = x.shape[2]
    out = torch.empty_like(x, dtype=torch.float32)
    for start in range(0, T, group_size):
        tokens = slice(start, start + group_size)
        # Put the tokens last, so that each row is one channel over the group of tokens.
        channels = x[:, :, tokens].transpose(-1, -2)  # (B, H, D, g)
        quantized = fake_quant(channels, bits, None, symmetric=False)
        out[:, :, tokens] = quantized.transpose(-1, -2)
    return out


def kv_bytes_per_token(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bits: float = 16,
    group_size: int | None = None,
    scale_bytes: int = 2,
) -> float:
    """Bytes of K and V for one token: 2 * layers * kv_heads * head_dim * bits / 8, plus scales.

    With group_size, each group of group_size values stores one scale and one zero-point.
    """
    n_values = 2 * n_layers * n_kv_heads * head_dim
    scale_cost = 0.0
    if group_size is not None:
        scale_cost = n_values / group_size * 2 * scale_bytes
    return n_values * bits / 8 + scale_cost


# Each value is None or a function (B, H, T, D) -> (B, H, T, D).
KV_QUANT = {"k": None, "v": None}


def _kvquant_attention(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if KV_QUANT["k"] is not None:
        key = KV_QUANT["k"](key).to(key.dtype)
    if KV_QUANT["v"] is not None:
        value = KV_QUANT["v"](value).to(value.dtype)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


@contextmanager
def kv_quantized(model, k_fn=None, v_fn=None):
    """Run a Hugging Face model with fake-quantized keys and values in each attention layer.

    The keys are quantized after RoPE, as they are stored in the cache.
    """
    from transformers import AttentionInterface

    AttentionInterface.register("llmlab_kvquant", _kvquant_attention)
    old_implementation = model.config._attn_implementation
    KV_QUANT["k"] = k_fn
    KV_QUANT["v"] = v_fn
    model.set_attn_implementation("llmlab_kvquant")
    try:
        yield model
    finally:
        model.set_attn_implementation(old_implementation)
        KV_QUANT["k"] = None
        KV_QUANT["v"] = None


# =============================================================================
# Model-level helpers for SmolLM2 (Llama architecture in transformers)
# =============================================================================


def linear_layers(model, skip=("lm_head",)):
    """(name, module) for each nn.Linear of the model, without the names in skip."""
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and not any(part in name for part in skip)
    ]


@contextmanager
def restore_weights(model):
    """Keep a copy of the state dict, and load it again at the end of the block."""
    saved = {key: value.clone() for key, value in model.state_dict().items()}
    try:
        yield model
    finally:
        model.load_state_dict(saved)


@torch.no_grad()
def quantize_weights_(model, fn) -> int:
    """Replace each linear weight W (not lm_head) by fn(W) in place. Returns the number of weights."""
    n_weights = 0
    for _, module in linear_layers(model):
        module.weight.copy_(fn(module.weight.data).to(module.weight.dtype))
        n_weights += module.weight.numel()
    return n_weights


@contextmanager
def act_quantized(model, fn):
    """Apply fn to the input of each linear (not lm_head): weight-and-activation (W8A8-style) emulation."""

    def quantize_input(module, args):
        return (fn(args[0]).to(args[0].dtype),)

    hooks = [
        module.register_forward_pre_hook(quantize_input)
        for _, module in linear_layers(model)
    ]
    try:
        yield model
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def linears_replaced(model, matmul):
    """Compute each linear (not lm_head) as matmul(X, W) on the 2-D input. For LLM.int8() emulation."""

    def replace_output(module, args, out):
        x = args[0]
        rows = x.reshape(-1, x.shape[-1]).float()  # (n_tokens, d_in)
        result = matmul(rows, module.weight.float())
        return result.reshape(out.shape).to(out.dtype)

    hooks = [
        module.register_forward_hook(replace_output)
        for _, module in linear_layers(model)
    ]
    try:
        yield model
    finally:
        for hook in hooks:
            hook.remove()


def wikitext_ids(
    tok, split: str = "test", n_tokens: int = 4096, offset: int = 0
) -> list[int]:
    """Token ids of WikiText-2 (raw), the standard perplexity text of the GPTQ and AWQ papers."""
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    n_lines = 3000 if split == "test" else 6000
    text = "\n\n".join(dataset["text"][:n_lines])
    ids = tok(text).input_ids
    return ids[offset : offset + n_tokens]


@torch.no_grad()
def window_nll(model, ids: list[int], window: int = 512) -> list[float]:
    """The summed NLL (nats) of each window of `window` tokens (no overlap). Each window predicts window-1 tokens."""
    device = next(model.parameters()).device
    n_used = len(ids) // window * window
    windows = torch.tensor(ids[:n_used], device=device).view(-1, window)
    nlls = []
    for batch in windows.split(4):
        logits = model(input_ids=batch).logits[:, :-1].float()
        targets = batch[:, 1:]
        token_nll = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        nlls += token_nll.sum(-1).tolist()
    return nlls


def perplexity(model, ids: list[int], window: int = 512) -> float:
    """Perplexity on ids in windows of `window` tokens, with llmlab.eval.perplexity."""
    from .eval import perplexity as perplexity_from_nll

    nlls = window_nll(model, ids, window)
    return perplexity_from_nll(sum(nlls), len(nlls) * (window - 1))


class _StopForward(Exception):
    """Raised by a hook to stop the forward pass at the first decoder layer."""


def _decoder_inputs(model, input_ids):
    """Run the model up to its first decoder layer. Return (hidden states, the kwargs of each layer)."""
    captured = {}

    def capture(module, args, kwargs):
        captured["hidden"] = args[0] if args else kwargs["hidden_states"]
        captured["kwargs"] = {
            key: value
            for key, value in kwargs.items()
            if key in ("attention_mask", "position_embeddings", "position_ids")
        }
        raise _StopForward

    handle = model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        model(input_ids=input_ids, use_cache=False)
    except _StopForward:
        pass
    finally:
        handle.remove()
    return captured["hidden"], captured["kwargs"]


def _run_layer(layer, hidden, layer_kwargs):
    out = layer(hidden, **layer_kwargs)
    return out[0] if isinstance(out, tuple) else out


def _calibration_batch(model, calib_ids: list[int], seq_len: int) -> torch.Tensor:
    """calib_ids cut into rows of seq_len tokens: (n_sequences, seq_len)."""
    n_used = len(calib_ids) // seq_len * seq_len
    device = next(model.parameters()).device
    return torch.tensor(calib_ids[:n_used]).view(-1, seq_len).to(device)


def _inputs_2d(args) -> torch.Tensor:
    """The first input of a linear as (n_tokens, d_in) in float32."""
    x = args[0]
    return x.reshape(-1, x.shape[-1]).float()


def _layer_hessians(layer, hidden, layer_kwargs, linears):
    """H = 2 X^T X / n_tokens of each linear in linears, from one forward pass of layer."""
    hessians = {
        name: torch.zeros(
            module.in_features, module.in_features, device=module.weight.device
        )
        for name, module in linears
    }
    n_tokens = dict.fromkeys(hessians, 0)

    def make_hook(name):
        def accumulate(module, args):
            x = _inputs_2d(args)
            hessians[name] += 2 * x.T @ x
            n_tokens[name] += x.shape[0]

        return accumulate

    handles = [
        module.register_forward_pre_hook(make_hook(name)) for name, module in linears
    ]
    _run_layer(layer, hidden, layer_kwargs)
    for handle in handles:
        handle.remove()
    return {name: hessians[name] / n_tokens[name] for name in hessians}


@torch.no_grad()
def gptq_model_(
    model,
    calib_ids: list[int],
    bits: int = 4,
    group_size: int | None = 128,
    seq_len: int = 256,
    quantize_fn=gptq_quantize,
    symmetric: bool = False,
) -> None:
    """Quantize all decoder linears with GPTQ, one decoder layer after the other (in place).

    The inputs of layer l come from the quantized layers 0 ... l-1, as in the GPTQ code.
    """
    batch = _calibration_batch(model, calib_ids, seq_len)
    hidden, layer_kwargs = _decoder_inputs(model, batch)
    for layer in model.model.layers:
        linears = [
            (name, module)
            for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear)
        ]
        hessians = _layer_hessians(layer, hidden, layer_kwargs, linears)
        for name, module in linears:
            W_quant = quantize_fn(
                module.weight.data, hessians[name], bits, group_size, symmetric
            )
            module.weight.copy_(W_quant)
        # The next layer sees the output of this layer after quantization.
        hidden = _run_layer(layer, hidden, layer_kwargs)


AWQ_GROUPS = [
    ("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
    ("self_attn.o_proj", ["self_attn.o_proj"]),
    ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"]),
    ("mlp.down_proj", ["mlp.down_proj"]),
]


def _group_inputs(layer, hidden, layer_kwargs, modules):
    """Run layer once. Return (its output, the input of the first linear of each AWQ group)."""
    inputs = {}

    def make_hook(name):
        def store(module, args):
            inputs[name] = _inputs_2d(args)

        return store

    handles = [
        modules[names[0]].register_forward_pre_hook(make_hook(names[0]))
        for _, names in AWQ_GROUPS
    ]
    output = _run_layer(layer, hidden, layer_kwargs)
    for handle in handles:
        handle.remove()
    return output, inputs


@torch.no_grad()
def awq_model_(
    model,
    calib_ids: list[int],
    quant_fn,
    seq_len: int = 256,
    n_grid: int = 20,
    max_tokens: int = 512,
    search=awq_search,
) -> list[float]:
    """AWQ for all decoder linears (in place). Returns the best alpha of each group.

    The groups share one scale, as in llm-awq for Llama: q/k/v (after input_layernorm),
    o_proj (only if v_proj has as many outputs as o_proj has inputs, else RTN),
    gate/up (after post_attention_layernorm), and down_proj (after up_proj). The inputs come from
    the full-precision model. The loss is measured at the output of the linears, not of the block.
    """
    batch = _calibration_batch(model, calib_ids, seq_len)
    hidden, layer_kwargs = _decoder_inputs(model, batch)
    alphas = []
    for layer in model.model.layers:
        modules = dict(layer.named_modules())
        next_hidden, inputs = _group_inputs(layer, hidden, layer_kwargs, modules)
        for previous_op, names in AWQ_GROUPS:
            first = modules[names[0]]
            if (
                previous_op == "self_attn.o_proj"
                and modules["self_attn.v_proj"].out_features != first.in_features
            ):
                # llm-awq scales o_proj only if 1/s can go into v_proj. With GQA it cannot: use RTN.
                first.weight.copy_(quant_fn(first.weight.data))
                continue
            X = inputs[names[0]]
            generator = torch.Generator().manual_seed(0)
            sample = torch.randperm(X.shape[0], generator=generator)[:max_tokens]
            weights = [modules[name].weight.data for name in names]
            scales, alpha, _ = search(weights, X[sample], quant_fn, n_grid)
            alphas.append(alpha)
            for name in names:
                module = modules[name]
                module.weight.copy_(awq_apply(module.weight.data, scales, quant_fn))
        hidden = next_hidden
    return alphas


@torch.no_grad()
def linear_inputs(
    model, ids: list[int], seq_len: int = 512, names=None, absmean: bool = False
):
    """The input (n_tokens, d) of each linear (not lm_head) for ids, from one forward pass.

    names: keep only the linears whose name ends with one of these strings.
    absmean: keep only mean |x| per input channel (d,), which needs much less memory.
    """
    batch = _calibration_batch(model, ids, seq_len)
    store = {}

    def make_hook(name):
        def keep(module, args):
            x = _inputs_2d(args)
            store[name] = x.abs().mean(0) if absmean else x

        return keep

    handles = [
        module.register_forward_pre_hook(make_hook(name))
        for name, module in linear_layers(model)
        if names is None or name.endswith(tuple(names))
    ]
    model(input_ids=batch, use_cache=False)
    for handle in handles:
        handle.remove()
    return store
