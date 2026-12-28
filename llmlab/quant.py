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
    sorted_logits, idx = logits.sort(dim=-1, descending=True)
    probs = sorted_logits.softmax(-1)
    remove_sorted = probs.cumsum(-1) - probs >= p          # the tokens before it already reach p
    remove = torch.zeros_like(remove_sorted).scatter(-1, idx, remove_sorted)
    return logits.masked_fill(remove, NEG_INF)


def min_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the tokens with probability >= p * (largest probability) (Nguyen et al., 2025, Eq. 1-2)."""
    if p <= 0.0:
        return logits
    probs = logits.softmax(-1)
    return logits.masked_fill(probs < p * probs.amax(-1, keepdim=True), NEG_INF)


def token_counts(ids, vocab_size: int) -> torch.Tensor:
    """The number of times that each token id occurs in ids. Returns (vocab_size,) long."""
    ids = torch.as_tensor(list(ids), dtype=torch.long)
    return torch.bincount(ids, minlength=vocab_size)[:vocab_size]


def apply_penalties(logits: torch.Tensor, prompt_ids, output_ids, presence: float = 0.0,
                    frequency: float = 0.0, repetition: float = 1.0) -> torch.Tensor:
    """The three penalties of vLLM for one row of logits (V,). Returns a new tensor.

    repetition (CTRL, Keskar et al. 2019): for each token in the prompt OR the output,
    a positive logit is divided by the penalty and a negative logit is multiplied by it.
    frequency and presence (OpenAI API): count only the OUTPUT tokens.
    logit -= frequency * count(token) + presence * (count(token) > 0).
    """
    V = logits.size(-1)
    out_counts = token_counts(output_ids, V).to(logits.device)
    seen = (token_counts(prompt_ids, V).to(logits.device) > 0) | (out_counts > 0)
    pen = torch.where(seen, torch.full_like(logits, repetition), torch.ones_like(logits))
    logits = logits * torch.where(logits > 0, 1.0 / pen, pen)
    return logits - frequency * out_counts.to(logits.dtype) - presence * (out_counts > 0).to(logits.dtype)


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


def process_logits(logits: torch.Tensor, sp: SamplingParams, prompt_ids=(), output_ids=()) -> torch.Tensor:
    """One row of raw logits (V,) to the logits that the sampler draws from, in the vLLM order."""
    logits = logits.float()
    if sp.presence_penalty or sp.frequency_penalty or sp.repetition_penalty != 1.0:
        logits = apply_penalties(logits, prompt_ids, output_ids, sp.presence_penalty,
                                 sp.frequency_penalty, sp.repetition_penalty)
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
def generate(model, prompt_ids, sp: SamplingParams | None = None, max_new_tokens: int = 50,
             eos_id: int | None = None, constraint=None) -> list[int]:
    """Generate with a Hugging Face causal LM, its KV cache, and process_logits.

    constraint: an object with ``mask(state) -> bool (V,)``, ``advance(state, token) -> state``,
    ``start`` and ``is_done(state)`` (for example RegexConstraint). The mask is applied to the
    logits after the penalties and before temperature, top-k, and top-p.
    """
    from transformers import DynamicCache

    sp = sp or SamplingParams()
    gen = torch.Generator().manual_seed(sp.seed) if sp.seed is not None else None
    dev = next(model.parameters()).device
    prompt_ids = list(prompt_ids)
    cache = DynamicCache()
    x = torch.tensor([prompt_ids], device=dev)
    out_ids: list[int] = []
    state = constraint.start if constraint is not None else None
    for _ in range(max_new_tokens):
        logits = model(input_ids=x, cache=cache, use_cache=True).logits[0, -1].float()
        V = logits.size(-1)
        if constraint is not None:
            sp_pen = SamplingParams(temperature=0, presence_penalty=sp.presence_penalty,
                                    frequency_penalty=sp.frequency_penalty,
                                    repetition_penalty=sp.repetition_penalty)
            logits = process_logits(logits, sp_pen, prompt_ids, out_ids)
            mask = constraint.mask(state)[:V].to(logits.device)
            logits = logits.masked_fill(~mask, NEG_INF)
            sp_rest = SamplingParams(temperature=sp.temperature, top_k=sp.top_k, top_p=sp.top_p, min_p=sp.min_p)
            logits = process_logits(logits, sp_rest) if sp.temperature else logits
        else:
            logits = process_logits(logits, sp, prompt_ids, out_ids)
        t = sample_token(logits, sp, gen)
        if eos_id is not None and t == eos_id:
            break
        out_ids.append(t)
        if constraint is not None:
            state = constraint.advance(state, t)
            if constraint.is_done(state):
                break
        x = torch.tensor([[t]], device=dev)
    return out_ids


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
    dev = next(model.parameters()).device
    frontier = [([], constraint.start, 0.0, 0.0)]       # (tokens, state, log p raw, log p masked)
    done: dict[tuple, list] = {}
    rows = 0
    while frontier:
        x = torch.tensor([list(prompt_ids) + f[0] for f in frontier], device=dev)
        logp = model(input_ids=x).logits[:, -1].float().log_softmax(-1)
        rows += len(frontier)
        nxt = []
        for f, lp in zip(frontier, logp):
            toks, state, raw, msk = f
            mask = constraint.mask(state)[: lp.numel()].to(dev)
            lpm = lp.masked_fill(~mask, NEG_INF).log_softmax(-1)
            for t in mask.nonzero().flatten().tolist():
                m2 = msk + lpm[t].item()
                if math.exp(m2) < prune:
                    continue
                s2 = constraint.advance(state, t)
                item = (toks + [t], s2, raw + lp[t].item(), m2)
                if constraint.is_done(s2):
                    done[tuple(item[0])] = item
                else:
                    nxt.append(item)
        frontier = nxt
    by_string: dict[str, list] = {}
    for toks, _, raw, msk in done.values():
        s = "".join(constraint.token_strs[t] for t in toks)
        acc = by_string.setdefault(s, [0.0, 0.0])
        acc[0] += math.exp(raw)
        acc[1] += math.exp(msk)
    z = sum(v[0] for v in by_string.values())
    found = sum(v[1] for v in by_string.values())
    return {s: (v[0] / z, v[1]) for s, v in by_string.items()}, found, rows


def distinct_ngrams(ids, n: int = 4) -> float:
    """The share of distinct n-grams in a token list (1.0 = no repeated n-gram)."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


# =============================================================================
# Part 2: structured output with a regular expression
# =============================================================================

ALPHABET = [chr(c) for c in range(32, 127)] + ["\n", "\t"]
_DIGITS = set("0123456789")
_WORD = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_SPACE = set(" \t\n")


class _Parser:
    """A recursive-descent parser for a small regex dialect.

    Supported: literals, escapes (\\. \\{ \\d \\w \\s ...), [...] and [^...] classes, ., (...),
    |, ?, *, +, {m}, {m,n}. The result is a tree of tuples:
    ("set", chars), ("cat", [nodes]), ("alt", [nodes]), ("rep", node, lo, hi), ("eps",).
    hi = None means no upper limit.
    """

    def __init__(self, pattern: str):
        self.p, self.i = pattern, 0

    def peek(self):
        return self.p[self.i] if self.i < len(self.p) else None

    def take(self):
        c = self.p[self.i]
        self.i += 1
        return c

    def parse(self):
        node = self.alt()
        if self.i != len(self.p):
            raise ValueError(f"unexpected {self.p[self.i]!r} at {self.i}")
        return node

    def alt(self):
        items = [self.cat()]
        while self.peek() == "|":
            self.take()
            items.append(self.cat())
        return items[0] if len(items) == 1 else ("alt", items)

    def cat(self):
        items = []
        while self.peek() not in (None, "|", ")"):
            items.append(self.repeat())
        return ("cat", items) if items else ("eps",)

    def repeat(self):
        node = self.atom()
        while self.peek() in ("?", "*", "+", "{"):
            c = self.take()
            if c == "?":
                node = ("rep", node, 0, 1)
            elif c == "*":
                node = ("rep", node, 0, None)
            elif c == "+":
                node = ("rep", node, 1, None)
            else:
                j = self.p.index("}", self.i)
                body, self.i = self.p[self.i:j], j + 1
                lo, _, hi = body.partition(",")
                node = ("rep", node, int(lo), int(hi) if hi else (int(lo) if "," not in body else None))
        return node

    def escape(self):
        c = self.take()
        return {"d": _DIGITS, "w": _WORD, "s": _SPACE, "n": {"\n"}, "t": {"\t"}}.get(c, {c})

    def atom(self):
        c = self.take()
        if c == "(":
            node = self.alt()
            if self.take() != ")":
                raise ValueError("missing )")
            return node
        if c == "[":
            neg = self.peek() == "^"
            if neg:
                self.take()
            chars: set[str] = set()
            while self.peek() != "]":
                a = self.take()
                s = self.escape() if a == "\\" else {a}
                if self.peek() == "-" and self.p[self.i + 1] != "]" and len(s) == 1:
                    self.take()
                    b = self.take()
                    s = {chr(k) for k in range(ord(a), ord(b) + 1)}
                chars |= s
            self.take()
            return ("set", frozenset(set(ALPHABET) - chars if neg else chars))
        if c == "\\":
            return ("set", frozenset(self.escape()))
        if c == ".":
            return ("set", frozenset(set(ALPHABET) - {"\n"}))
        return ("set", frozenset({c}))


class _NFA:
    """Thompson construction: edges[s] is a list of (charset or None for epsilon, target)."""

    def __init__(self):
        self.edges: list[list] = []

    def new(self) -> int:
        self.edges.append([])
        return len(self.edges) - 1

    def build(self, node) -> tuple[int, int]:
        kind = node[0]
        if kind == "eps":
            s = self.new()
            return s, s
        if kind == "set":
            s, t = self.new(), self.new()
            self.edges[s].append((node[1], t))
            return s, t
        if kind == "cat":
            s, t = self.build(node[1][0])
            for child in node[1][1:]:
                s2, t2 = self.build(child)
                self.edges[t].append((None, s2))
                t = t2
            return s, t
        if kind == "alt":
            s, t = self.new(), self.new()
            for child in node[1]:
                s2, t2 = self.build(child)
                self.edges[s].append((None, s2))
                self.edges[t2].append((None, t))
            return s, t
        if kind == "rep":
            _, child, lo, hi = node
            s = t = self.new()
            for _ in range(lo):                                   # lo required copies
                s2, t2 = self.build(child)
                self.edges[t].append((None, s2))
                t = t2
            if hi is None:                                        # then a loop: child*
                s2, t2 = self.build(child)
                end = self.new()
                self.edges[t] += [(None, s2), (None, end)]
                self.edges[t2] += [(None, s2), (None, end)]
                return s, end
            end = self.new()
            for _ in range(hi - lo):                              # hi - lo optional copies
                s2, t2 = self.build(child)
                self.edges[t] += [(None, s2), (None, end)]
                t = t2
            self.edges[t].append((None, end))
            return s, end
        raise ValueError(kind)


@dataclass
class DFA:
    """A deterministic automaton over characters. trans[state] maps a character to the next state."""
    trans: list[dict]
    accept: set
    start: int = 0

    def walk(self, state: int, text: str) -> int | None:
        """The state after reading text, or None if the text leaves the language."""
        for c in text:
            state = self.trans[state].get(c)
            if state is None:
                return None
        return state

    def fullmatch(self, text: str) -> bool:
        s = self.walk(self.start, text)
        return s is not None and s in self.accept


def compile_regex(pattern: str) -> DFA:
    """Compile a regex of the small dialect of _Parser into a DFA with no dead states."""
    nfa = _NFA()
    s0, t0 = nfa.build(_Parser(pattern).parse())

    def closure(states):
        stack, seen = list(states), set(states)
        while stack:
            s = stack.pop()
            for cs, t in nfa.edges[s]:
                if cs is None and t not in seen:
                    seen.add(t)
                    stack.append(t)
        return frozenset(seen)

    start = closure({s0})
    ids, trans, todo = {start: 0}, [{}], [start]
    while todo:
        S = todo.pop()
        for c in ALPHABET:
            nxt = {t for s in S for cs, t in nfa.edges[s] if cs is not None and c in cs}
            if not nxt:
                continue
            T = closure(nxt)
            if T not in ids:
                ids[T] = len(trans)
                trans.append({})
                todo.append(T)
            trans[ids[S]][c] = ids[T]
    accept = {i for S, i in ids.items() if t0 in S}
    # Remove the states that cannot reach an accepting state: the model must never enter them.
    live, changed = set(accept), True
    while changed:
        changed = False
        for i, tr in enumerate(trans):
            if i not in live and any(t in live for t in tr.values()):
                live.add(i)
                changed = True
    trans = [{c: t for c, t in tr.items() if t in live} for tr in trans]
    return DFA(trans, accept, 0)


def token_strings(tok) -> list[str]:
    """The text of each token id. Special tokens and tokens that are not whole UTF-8 characters get ''."""
    special = set(tok.all_special_ids)
    out = []
    for i in range(len(tok)):
        s = "" if i in special else tok.decode([i])
        out.append("" if "�" in s else s)
    return out


def allowed_tokens(dfa: DFA, state: int, token_strs: list[str], eos_id: int | None = None) -> torch.Tensor:
    """Reference token mask: True for each token whose text keeps the DFA alive from state."""
    mask = torch.zeros(len(token_strs), dtype=torch.bool)
    for i, s in enumerate(token_strs):
        if s and dfa.walk(state, s) is not None:
            mask[i] = True
    if eos_id is not None and state in dfa.accept:
        mask[eos_id] = True
    return mask


class RegexConstraint:
    """A regex constraint for ``generate``. It caches one mask for each DFA state (an Outlines-style index).

    mask_fn(dfa, state, token_strs, eos_id) computes a mask. It defaults to allowed_tokens.
    """

    def __init__(self, pattern: str, tok, token_strs: list[str] | None = None, mask_fn=None):
        self.dfa = compile_regex(pattern)
        self.token_strs = token_strs if token_strs is not None else token_strings(tok)
        self.eos_id = tok.eos_token_id
        self.mask_fn = mask_fn or allowed_tokens
        self.cache: dict[int, torch.Tensor] = {}
        self.start = self.dfa.start

    def mask(self, state: int) -> torch.Tensor:
        if state not in self.cache:
            self.cache[state] = self.mask_fn(self.dfa, state, self.token_strs, self.eos_id)
        return self.cache[state]

    def advance(self, state: int, token: int) -> int:
        return self.dfa.walk(state, self.token_strs[token])

    def is_done(self, state: int) -> bool:
        """True when the text is complete and no character can follow."""
        return state in self.dfa.accept and not self.dfa.trans[state]


# =============================================================================
# Part 3: integer quantization (round to nearest)
# =============================================================================


def quantize(w: torch.Tensor, bits: int = 8, group_size: int | None = None, symmetric: bool = True):
    """Quantize w along its last dim. Returns (q, scale, zero) with w ~ (q - zero) * scale.

    group_size None: one scale for each row (per output channel of a weight, per token of
    an activation). Else the last dim is cut into groups of group_size values.
    symmetric (absmax): scale = amax / (2^(b-1) - 1), zero = 0, q in [-(2^(b-1)-1), 2^(b-1)-1].
    asymmetric (zero-point): scale = (max - min) / (2^b - 1), zero = round(-min / scale), q in [0, 2^b - 1].
    """
    shape = w.shape
    g = shape[-1] if group_size is None else group_size
    x = w.float().reshape(-1, g)
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = (x.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-12)
        zero = torch.zeros_like(scale)
        q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    else:
        qmax = 2 ** bits - 1
        lo = x.amin(-1, keepdim=True).clamp(max=0)
        hi = x.amax(-1, keepdim=True).clamp(min=0)
        scale = ((hi - lo) / qmax).clamp(min=1e-12)
        zero = torch.round(-lo / scale)
        q = torch.clamp(torch.round(x / scale) + zero, 0, qmax)
    return q.reshape(shape), scale, zero


def dequantize(q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, group_size: int | None = None):
    shape = q.shape
    g = shape[-1] if group_size is None else group_size
    return ((q.float().reshape(-1, g) - zero) * scale).reshape(shape)


def fake_quant(w: torch.Tensor, bits: int = 8, group_size: int | None = None, symmetric: bool = True):
    """quantize then dequantize (float32 result)."""
    q, s, z = quantize(w, bits, group_size, symmetric)
    return dequantize(q, s, z, group_size)


def fake_quant_tensor(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric absmax with ONE scale for the whole tensor."""
    return fake_quant(w.reshape(1, -1), bits).reshape(w.shape)


def bits_per_weight(bits: int, group_size: int | None, in_features: int, symmetric: bool = True,
                    scale_bits: int = 16) -> float:
    """Storage cost: the code, plus one scale (and one zero-point if asymmetric) for each group."""
    g = in_features if group_size is None else group_size
    return bits + (scale_bits + (0 if symmetric else bits)) / g


# =============================================================================
# GPTQ
# =============================================================================


def gptq_quantize(W: torch.Tensor, H: torch.Tensor, bits: int = 4, group_size: int | None = 128,
                  symmetric: bool = False, blocksize: int = 128, percdamp: float = 0.01) -> torch.Tensor:
    """GPTQ for one linear layer (Frantar et al., 2023, Algorithm 1). Returns the dequantized weight.

    W: (d_row, d_col) = (out, in). H: (d_col, d_col), proportional to X X^T of the inputs.
    The grid of each group is computed from the current (already updated) weights when the
    group starts. The reference code (IST-DASLab/gptq, gptq.py) does the same when the
    group starts at a block boundary.
    """
    dt = torch.float64 if W.dtype == torch.float64 else torch.float32
    W, H = W.clone().to(dt), H.clone().to(dt)
    d_row, d_col = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(d_col, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    g = d_col if group_size is None else group_size
    scale = zero = None
    for i1 in range(0, d_col, blocksize):
        i2 = min(i1 + blocksize, d_col)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % g == 0:                                      # a new group: grid from the weights now
                _, scale, zero = quantize(torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :g], bits, None, symmetric)
            w, d = W1[:, i], Hinv1[i, i]
            q = quant_column(w, scale, zero, bits, symmetric)
            Q[:, col] = q
            err = (w - q) / d
            W1[:, i:] -= err[:, None] @ Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def quant_column(w, scale, zero, bits, symmetric):
    """Quantize one column w (d_row,) with a fixed grid: scale, zero are (d_row, 1)."""
    s, z = scale[:, 0], zero[:, 0]
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        return torch.clamp(torch.round(w / s), -qmax, qmax) * s
    qmax = 2 ** bits - 1
    return (torch.clamp(torch.round(w / s) + z, 0, qmax) - z) * s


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
    x_mean = X.abs().mean(0)
    W = torch.cat(Ws, 0).float()
    ref = X @ W.T
    best, best_s, best_a, losses = float("inf"), None, 0.0, []
    for n in range(n_grid):
        a = n / n_grid
        s = x_mean.pow(a).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        Wq = quant_fn(W * s) / s
        loss = (X @ Wq.T - ref).pow(2).mean().item()
        losses.append(loss)
        if loss < best:
            best, best_s, best_a = loss, s, a
    return best_s, best_a, losses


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
    qx, sx, _ = quantize(X, 8)
    qw, sw, _ = quantize(W, 8)
    acc = qx.double() @ qw.double().T                         # exact integer sum
    return (acc * sx.double() * sw.double().T).float()


def outlier_dims(X: torch.Tensor, threshold: float = 6.0) -> torch.Tensor:
    """The feature dims (columns of X) with at least one value of magnitude >= threshold."""
    return (X.abs() >= threshold).any(0).nonzero().flatten()


def llm_int8_matmul(X: torch.Tensor, W: torch.Tensor, threshold: float = 6.0) -> torch.Tensor:
    """LLM.int8(): the outlier columns of X (and those input columns of W) in float, the rest in INT8."""
    o = outlier_dims(X, threshold)
    keep = torch.ones(X.shape[1], dtype=torch.bool, device=X.device)
    keep[o] = False
    return X[:, o] @ W[:, o].T + int8_matmul(X[:, keep], W[:, keep])


# =============================================================================
# Floating-point formats (emulated)
# =============================================================================

FP_FORMATS = {"e4m3": (4, 3, 448.0), "e5m2": (5, 2, 57344.0), "e2m1": (2, 1, 6.0)}


def round_to_float(x: torch.Tensor, exp_bits: int, man_bits: int, max_value: float) -> torch.Tensor:
    """Round to the nearest value of a small float format (ties to even, subnormals kept, saturate)."""
    x = x.float()
    emin = 2 - 2 ** (exp_bits - 1)
    _, e = torch.frexp(x)
    e = (e - 1).clamp(min=emin)
    step = torch.ldexp(torch.ones_like(x), e - man_bits)
    return (torch.round(x / step) * step).clamp(-max_value, max_value)


def fake_quant_fp(x: torch.Tensor, fmt: str = "e4m3", group_size: int | None = None) -> torch.Tensor:
    """FP8/FP4 with one float32 scale for each row (or group): amax maps to the largest value."""
    shape = x.shape
    g = shape[-1] if group_size is None else group_size
    v = x.float().reshape(-1, g)
    e, m, mx = FP_FORMATS[fmt]
    s = (v.abs().amax(-1, keepdim=True) / mx).clamp(min=1e-12)
    return (round_to_float(v / s, e, m, mx) * s).reshape(shape)


def fake_quant_nvfp4(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """NVFP4: E2M1 values, one E4M3 scale per 16 values, one FP32 scale per tensor.

    The scales follow NVIDIA 2025, "Pretraining LLMs with NVFP4", Appendix B.
    """
    shape = x.shape
    v = x.float().reshape(-1, block)
    amax = v.abs().max()
    if amax == 0:
        return torch.zeros(shape)
    s_enc = 6.0 * 448.0 / amax
    s_b = (v.abs().amax(-1, keepdim=True) / 6.0 * s_enc).to(torch.float8_e4m3fn).float()
    scale = s_b / s_enc
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = round_to_float(v / safe, 2, 1, 6.0)
    return torch.where(scale > 0, q * scale, torch.zeros_like(q)).reshape(shape)


def fake_quant_int4_e4m3(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """The same storage as NVFP4 (4-bit codes, E4M3 block scales, FP32 tensor scale), but a uniform INT4 grid."""
    shape = x.shape
    v = x.float().reshape(-1, block)
    amax = v.abs().max()
    if amax == 0:
        return torch.zeros(shape)
    s_enc = 7.0 * 448.0 / amax
    s_b = (v.abs().amax(-1, keepdim=True) / 7.0 * s_enc).to(torch.float8_e4m3fn).float()
    scale = s_b / s_enc
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(v / safe), -7, 7)
    return torch.where(scale > 0, q * scale, torch.zeros_like(q)).reshape(shape)


# =============================================================================
# KV cache quantization
# =============================================================================


def fake_quant_kv(x: torch.Tensor, bits: int, axis: str = "token", group_size: int = 32) -> torch.Tensor:
    """Asymmetric fake quantization of a key or value tensor (B, H, T, D).

    axis "token": one scale for each token of each head (over the D channels).
    axis "channel": one scale for each channel, over groups of group_size tokens (KIVI keys).
    A last partial group of tokens is quantized with its own, smaller group.
    """
    if axis == "token":
        return fake_quant(x, bits, None, symmetric=False)
    B, H, T, D = x.shape
    out = torch.empty_like(x, dtype=torch.float32)
    for t0 in range(0, T, group_size):
        blk = x[:, :, t0:t0 + group_size].transpose(-1, -2)            # (B, H, D, g)
        out[:, :, t0:t0 + group_size] = fake_quant(blk, bits, None, symmetric=False).transpose(-1, -2)
    return out


def kv_bytes_per_token(n_layers: int, n_kv_heads: int, head_dim: int, bits: float = 16,
                       group_size: int | None = None, scale_bytes: int = 2) -> float:
    """Bytes of K and V for one token: 2 * layers * kv_heads * head_dim * bits / 8, plus scales.

    With group_size, each group of group_size values stores one scale and one zero-point.
    """
    n = 2 * n_layers * n_kv_heads * head_dim
    extra = 0.0 if group_size is None else n / group_size * 2 * scale_bytes
    return n * bits / 8 + extra


KV_QUANT = {"k": None, "v": None}      # each None or a function (B, H, T, D) -> (B, H, T, D)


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
    old = model.config._attn_implementation
    KV_QUANT["k"], KV_QUANT["v"] = k_fn, v_fn
    model.set_attn_implementation("llmlab_kvquant")
    try:
        yield model
    finally:
        model.set_attn_implementation(old)
        KV_QUANT["k"] = KV_QUANT["v"] = None


# =============================================================================
# Model-level helpers for SmolLM2 (Llama architecture in transformers)
# =============================================================================


def linear_layers(model, skip=("lm_head",)):
    """(name, module) for each nn.Linear of the model, without the names in skip."""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and not any(s in n for s in skip)]


@contextmanager
def restore_weights(model):
    """Keep a copy of the state dict, and load it again at the end of the block."""
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    try:
        yield model
    finally:
        model.load_state_dict(saved)


@torch.no_grad()
def quantize_weights_(model, fn) -> int:
    """Replace each linear weight W (not lm_head) by fn(W) in place. Returns the number of weights."""
    n = 0
    for _, m in linear_layers(model):
        m.weight.copy_(fn(m.weight.data).to(m.weight.dtype))
        n += m.weight.numel()
    return n


@contextmanager
def act_quantized(model, fn):
    """Apply fn to the input of each linear (not lm_head): weight-and-activation (W8A8-style) emulation."""
    hooks = [m.register_forward_pre_hook(lambda mod, args: (fn(args[0]).to(args[0].dtype),))
             for _, m in linear_layers(model)]
    try:
        yield model
    finally:
        for h in hooks:
            h.remove()


@contextmanager
def linears_replaced(model, matmul):
    """Compute each linear (not lm_head) as matmul(X, W) on the 2-D input. For LLM.int8() emulation."""
    def fwd(mod, args, out):
        x = args[0]
        return matmul(x.reshape(-1, x.shape[-1]).float(), mod.weight.float()).reshape(out.shape).to(out.dtype)

    hooks = [m.register_forward_hook(fwd) for _, m in linear_layers(model)]
    try:
        yield model
    finally:
        for h in hooks:
            h.remove()


def wikitext_ids(tok, split: str = "test", n_tokens: int = 4096, offset: int = 0) -> list[int]:
    """Token ids of WikiText-2 (raw), the standard perplexity text of the GPTQ and AWQ papers."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"][:3000] if split == "test" else ds["text"][:6000])
    ids = tok(text).input_ids
    return ids[offset:offset + n_tokens]


@torch.no_grad()
def window_nll(model, ids: list[int], window: int = 512) -> list[float]:
    """The summed NLL (nats) of each window of `window` tokens (no overlap). Each window predicts window-1 tokens."""
    dev = next(model.parameters()).device
    n = len(ids) // window * window
    x = torch.tensor(ids[:n], device=dev).view(-1, window)
    out = []
    for row in x.split(4):
        logits = model(input_ids=row).logits[:, :-1].float()
        nll = F.cross_entropy(logits.transpose(1, 2), row[:, 1:], reduction="none").sum(-1)
        out += nll.tolist()
    return out


def perplexity(model, ids: list[int], window: int = 512) -> float:
    """Perplexity on ids in windows of `window` tokens, with llmlab.eval.perplexity."""
    from .eval import perplexity as ppl

    nll = window_nll(model, ids, window)
    return ppl(sum(nll), len(nll) * (window - 1))


def _decoder_inputs(model, x):
    """Run the model up to its first decoder layer. Return (hidden states, the kwargs of each layer)."""
    store = {}

    def pre(mod, args, kwargs):
        store["h"] = args[0] if args else kwargs["hidden_states"]
        store["kw"] = {k: v for k, v in kwargs.items()
                       if k in ("attention_mask", "position_embeddings", "position_ids")}
        raise _Stop

    h = model.model.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        model(input_ids=x, use_cache=False)
    except _Stop:
        pass
    finally:
        h.remove()
    return store["h"], store["kw"]


class _Stop(Exception):
    pass


def _run_layer(layer, h, kw):
    out = layer(h, **kw)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def gptq_model_(model, calib_ids: list[int], bits: int = 4, group_size: int | None = 128,
                seq_len: int = 256, quantize_fn=gptq_quantize, symmetric: bool = False) -> None:
    """Quantize all decoder linears with GPTQ, one decoder layer after the other (in place).

    The inputs of layer l come from the quantized layers 0 ... l-1, as in the GPTQ code.
    """
    n = len(calib_ids) // seq_len * seq_len
    x = torch.tensor(calib_ids[:n]).view(-1, seq_len).to(next(model.parameters()).device)
    h, kw = _decoder_inputs(model, x)
    for layer in model.model.layers:
        lins = [(n_, m) for n_, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
        Hs = {n_: torch.zeros(m.in_features, m.in_features, device=m.weight.device) for n_, m in lins}
        counts = dict.fromkeys(Hs, 0)

        def hook(name):
            def f(mod, args):
                a = args[0].reshape(-1, args[0].shape[-1]).float()
                Hs[name] += 2 * a.T @ a
                counts[name] += a.shape[0]
            return f

        hooks = [m.register_forward_pre_hook(hook(n_)) for n_, m in lins]
        _run_layer(layer, h, kw)
        for hk in hooks:
            hk.remove()
        for n_, m in lins:
            m.weight.copy_(quantize_fn(m.weight.data, Hs[n_] / counts[n_], bits, group_size, symmetric))
        h = _run_layer(layer, h, kw)


AWQ_GROUPS = [("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
              ("self_attn.o_proj", ["self_attn.o_proj"]),
              ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"]),
              ("mlp.down_proj", ["mlp.down_proj"])]


@torch.no_grad()
def awq_model_(model, calib_ids: list[int], quant_fn, seq_len: int = 256, n_grid: int = 20,
               max_tokens: int = 512, search=awq_search) -> list[float]:
    """AWQ for all decoder linears (in place). Returns the best alpha of each group.

    The groups share one scale, as in llm-awq for Llama: q/k/v (after input_layernorm),
    o_proj (only if v_proj has as many outputs as o_proj has inputs, else RTN),
    gate/up (after post_attention_layernorm), and down_proj (after up_proj). The inputs come from
    the full-precision model. The loss is measured at the output of the linears, not of the block.
    """
    n = len(calib_ids) // seq_len * seq_len
    x = torch.tensor(calib_ids[:n]).view(-1, seq_len).to(next(model.parameters()).device)
    h, kw = _decoder_inputs(model, x)
    alphas = []
    for layer in model.model.layers:
        mods = dict(layer.named_modules())
        inputs = {}

        def hook(name):
            def f(mod, args):
                inputs[name] = args[0].reshape(-1, args[0].shape[-1]).float()
            return f

        hooks = [mods[names[0]].register_forward_pre_hook(hook(names[0])) for _, names in AWQ_GROUPS]
        h_next = _run_layer(layer, h, kw)
        for hk in hooks:
            hk.remove()
        for prev, names in AWQ_GROUPS:
            if prev == "self_attn.o_proj" and mods["self_attn.v_proj"].out_features != mods[names[0]].in_features:
                # llm-awq scales o_proj only if 1/s can go into v_proj. With GQA it cannot: use RTN.
                mods[names[0]].weight.copy_(quant_fn(mods[names[0]].weight.data))
                continue
            X = inputs[names[0]]
            idx = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))[:max_tokens]
            s, a, _ = search([mods[nm].weight.data for nm in names], X[idx], quant_fn, n_grid)
            alphas.append(a)
            for nm in names:
                mods[nm].weight.copy_(awq_apply(mods[nm].weight.data, s, quant_fn))
        h = h_next
    return alphas


@torch.no_grad()
def linear_inputs(model, ids: list[int], seq_len: int = 512, names=None, absmean: bool = False):
    """The input (n_tokens, d) of each linear (not lm_head) for ids, from one forward pass.

    names: keep only the linears whose name ends with one of these strings.
    absmean: keep only mean |x| per input channel (d,), which needs much less memory.
    """
    n = len(ids) // seq_len * seq_len
    x = torch.tensor(ids[:n]).view(-1, seq_len).to(next(model.parameters()).device)
    store = {}

    def keep(name, a):
        a = a.reshape(-1, a.shape[-1]).float()
        store[name] = a.abs().mean(0) if absmean else a

    hooks = [m.register_forward_pre_hook(lambda mod, args, name=name: keep(name, args[0]))
             for name, m in linear_layers(model) if names is None or name.endswith(tuple(names))]
    model(input_ids=x, use_cache=False)
    for hk in hooks:
        hk.remove()
    return store
