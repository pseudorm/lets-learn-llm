"""Capstone (notebook 26): pretrain -> evaluate -> SFT -> GRPO -> quantize -> serve -> evaluate again.

This module holds the reference code of notebook 26. It is self-contained: it
imports only ``llmlab.tokenizer`` (and, for the export, ``transformers`` and
``tokenizers``). Other notebooks teach each stage in depth. This module keeps
the minimal version of each stage, so that the whole pipeline runs on a CPU in
a few minutes. Some parts duplicate code of other notebooks on purpose:

* ``NanoLlama``: a Llama-style decoder (RMSNorm, RoPE, SwiGLU, GQA, tied
  embeddings), the same design as notebook 06. Its RoPE uses the "rotate half"
  layout of Hugging Face ``LlamaForCausalLM``, so the export needs no
  permutation of the weights.
* FLOPs: ``flops_per_token`` counts the matrix multiplications of one token,
  the way ``torch.utils.flop_counter.FlopCounterMode`` counts them.
* SFT: ``ArithmeticChat`` makes chat-format addition problems, and
  ``build_sft_example`` masks the loss on the prompt (notebook 21).
* GRPO: ``sample_completions``, ``completion_logps``, ``grpo_loss`` and
  ``grpo_step`` (notebook 23, Shao et al. 2024, Eq. 3).
* Quantization: ``fake_quant_groupwise`` and ``quantize_model`` (notebook 17).
* Serving: ``Engine`` is a minimal continuous-batching loop with a KV cache
  (iteration-level scheduling, Yu et al. 2022). Notebook 16 builds the full
  mini-vLLM with paged attention.
* ``serve_http`` starts a small OpenAI-style ``/v1/completions`` server on
  127.0.0.1 only. ``eval_endpoint`` evaluates any such server, this one or
  ``vllm serve``.
* Export: ``to_hf_state_dict``, ``hf_config``, ``export_tokenizer`` and
  ``export_hf`` write a folder that ``transformers`` and ``vllm serve`` load.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIALS = ["<|user|>", "<|assistant|>", "<|end|>"]


# =============================================================================
# The model: a nano Llama
# =============================================================================
@dataclass
class NanoConfig:
    vocab_size: int = 515
    block_size: int = 128  # maximum context length
    n_layer: int = 4
    n_head: int = 2  # query heads
    # key/value heads (GQA: n_head / n_kv_head query heads share one K and V)
    n_kv_head: int = 1
    n_embd: int = 128  # d
    d_ff: int = 384  # SwiGLU hidden width, about 8/3 * d rounded up to a multiple of 64
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class RMSNorm(nn.Module):
    """x / rms(x) * weight, computed in float32 (the same as LlamaRMSNorm)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_tables(cfg: NanoConfig, device="cpu"):
    """cos and sin of shape (block_size, head_dim) in the "rotate half" layout of Hugging Face."""
    head_dim = cfg.head_dim
    even_dims = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (cfg.rope_theta ** (even_dims / head_dim))  # (head_dim / 2,)
    positions = torch.arange(cfg.block_size, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (block_size, head_dim / 2)
    # "rotate half": dimension i and dimension i + head_dim / 2 share one angle
    angles = torch.cat([angles, angles], dim=-1)  # (block_size, head_dim)
    return angles.cos().to(device), angles.sin().to(device)


def rotate_half(x):
    first_half, second_half = x.chunk(2, dim=-1)
    return torch.cat([-second_half, first_half], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.cfg = cfg
        head_dim = cfg.head_dim
        self.wq = nn.Linear(cfg.n_embd, cfg.n_head * head_dim, bias=False)
        self.wk = nn.Linear(cfg.n_embd, cfg.n_kv_head * head_dim, bias=False)
        self.wv = nn.Linear(cfg.n_embd, cfg.n_kv_head * head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * head_dim, cfg.n_embd, bias=False)

    def _split_heads(self, x, n_heads):
        """(B, T, n_heads * head_dim) -> (B, n_heads, T, head_dim)."""
        B, T, _ = x.shape
        return x.view(B, T, n_heads, self.cfg.head_dim).transpose(1, 2)

    def forward(self, x, cos, sin, kv=None):
        """x (B, T, d). cos, sin broadcast to (B, 1, T, head_dim).

        kv = None: full causal attention over x (training).
        kv = (k_cache, v_cache, slots, pos): write K and V of the new tokens into the cache rows
        ``slots`` at the positions ``pos`` (B, T), then attend over the cache with a mask.
        """
        cfg = self.cfg
        B, T, _ = x.shape
        q = self._split_heads(self.wq(x), cfg.n_head)  # (B, h, T, head_dim)
        k = self._split_heads(self.wk(x), cfg.n_kv_head)  # (B, h_kv, T, head_dim)
        v = self._split_heads(self.wv(x), cfg.n_kv_head)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if kv is None:
            mask = None
            causal = True
        else:
            k_cache, v_cache, slots, pos = kv  # caches: (S, h_kv, T_max, head_dim)
            # The index [slots, :, pos] selects (B, T) cache entries, so the new keys
            # must have the shape (B, T, h_kv, head_dim).
            k_cache[slots[:, None], :, pos] = k.transpose(1, 2).to(k_cache.dtype)
            v_cache[slots[:, None], :, pos] = v.transpose(1, 2).to(v_cache.dtype)
            k = k_cache[slots]  # (B, h_kv, T_max, head_dim)
            v = v_cache[slots]
            key_pos = torch.arange(k.size(2), device=x.device)
            # A query at position p sees the keys at positions 0 ... p of its own row.
            visible = key_pos[None, None, :] <= pos[:, :, None]  # (B, T, T_max)
            mask = visible[:, None]  # (B, 1, T, T_max): the same for all heads
            causal = False
        queries_per_kv = cfg.n_head // cfg.n_kv_head
        if queries_per_kv > 1:
            k = k.repeat_interleave(queries_per_kv, dim=1)
            v = v.repeat_interleave(queries_per_kv, dim=1)
        heads = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal
        )
        concat = heads.transpose(1, 2).reshape(B, T, cfg.n_head * cfg.head_dim)
        return self.wo(concat)


class SwiGLU(nn.Module):
    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.n_embd, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.n_embd, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, kv=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, kv)
        return x + self.mlp(self.mlp_norm(x))


class NanoLlama(nn.Module):
    """A Llama-style decoder. forward(idx, targets) returns (logits, loss), like llmlab.gpt.GPT."""

    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings
        cos, sin = rope_tables(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        # GPT-2 initialization: the two output projections of each block (wo, w_down)
        # add to the residual stream, so they get a smaller std.
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for name, param in self.named_parameters():
            if param.dim() != 2:
                continue  # the RMSNorm weights stay at 1
            if name.endswith(("wo.weight", "w_down.weight")):
                std = residual_std
            else:
                std = 0.02
            nn.init.normal_(param, mean=0.0, std=std)

    def num_params(self, non_embedding: bool = True) -> int:
        total = sum(param.numel() for param in self.parameters())
        if non_embedding:
            return total - self.tok_emb.weight.numel()
        return total

    def forward(self, idx, targets=None):
        B, T = idx.shape
        block_size = self.cfg.block_size
        assert block_size >= T, f"sequence length {T} > block_size {block_size}"
        cos = self.cos[:T][None, None]  # (1, 1, T, head_dim)
        sin = self.sin[:T][None, None]
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def forward_kv(self, idx, pos, slots, cache: KVCache):
        """Run new tokens idx (B, T) at positions pos (B, T) for the cache rows slots (B,). Returns logits."""
        cos = self.cos[pos][:, None]  # (B, 1, T, head_dim)
        sin = self.sin[pos][:, None]
        x = self.tok_emb(idx)
        for layer, block in enumerate(self.blocks):
            layer_cache = (cache.k[layer], cache.v[layer], slots, pos)
            x = block(x, cos, sin, layer_cache)
        return self.lm_head(self.norm(x))


@dataclass
class KVCache:
    k: list
    v: list

    @classmethod
    def empty(cls, cfg: NanoConfig, n_slots: int, dtype=torch.float32, device="cpu"):
        shape = (n_slots, cfg.n_kv_head, cfg.block_size, cfg.head_dim)

        def one_tensor_per_layer():
            return [
                torch.zeros(shape, dtype=dtype, device=device)
                for _ in range(cfg.n_layer)
            ]

        return cls(k=one_tensor_per_layer(), v=one_tensor_per_layer())

    def nbytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.k + self.v)


# =============================================================================
# FLOPs
# =============================================================================
def flops_per_token(cfg: NanoConfig, T: int, train: bool = False) -> float:
    """Mean matmul FLOPs for one token of a length-T sequence, as FlopCounterMode counts them.

    Forward: 2 FLOPs per weight of each linear layer (q, k, v, o, gate, up, down, lm_head), plus
    attention: Q K^T and A V, 2 * 2 * T * head_dim * n_head. FlopCounterMode counts SDPA without
    the causal saving. Backward: 2x the linear layers, 2.5x attention (5 matmuls instead of 2).
    """
    d, d_k = cfg.n_embd, cfg.head_dim
    q_width = cfg.n_head * d_k
    kv_width = cfg.n_kv_head * d_k
    linear_per_block = (
        2 * d * q_width  # wq
        + 2 * (2 * d * kv_width)  # wk, wv
        + 2 * q_width * d  # wo
        + 3 * (2 * d * cfg.d_ff)  # w_gate, w_up, w_down
    )
    lm_head = 2 * d * cfg.vocab_size
    linear = cfg.n_layer * linear_per_block + lm_head
    attention_per_head = 2 * (2 * T * d_k)  # Q K^T and A V
    attention = cfg.n_layer * cfg.n_head * attention_per_head
    if train:
        return 3 * linear + 3.5 * attention
    return linear + attention


def measured_flops(fn) -> int:
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()


# =============================================================================
# Pretraining data and evaluation helpers
# =============================================================================
def train_tokenizer(text: str, vocab_size: int = 512):
    from .tokenizer import BPETokenizer

    return BPETokenizer(pattern="gpt4", special_tokens=SPECIALS).train(text, vocab_size)


def get_batch(data: torch.Tensor, T: int, B: int, generator=None, device="cpu"):
    starts = torch.randint(len(data) - T - 1, (B,), generator=generator)
    x = torch.stack([data[start : start + T] for start in starts])
    y = torch.stack([data[start + 1 : start + 1 + T] for start in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def corpus_nll(
    model, data: torch.Tensor, T: int = 128, max_tokens: int = 32768, batch: int = 16
):
    """Total NLL (nats) and the number of scored tokens over non-overlapping windows of data."""
    model.eval()
    n_scored = min(len(data) - 1, max_tokens) // T * T  # whole windows only
    inputs = data[:n_scored].view(-1, T)
    targets = data[1 : n_scored + 1].view(-1, T)
    total = 0.0
    for first in range(0, inputs.size(0), batch):
        logits, _ = model(inputs[first : first + batch])
        total += F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets[first : first + batch].reshape(-1),
            reduction="sum",
        ).item()
    return total, n_scored


def train_lm(
    model,
    data: torch.Tensor,
    steps: int,
    B: int = 16,
    T: int = 128,
    lr: float = 3e-3,
    seed: int = 0,
    log_every: int = 100,
    val: torch.Tensor | None = None,
):
    """AdamW, warmup then cosine decay, gradient clipping. Returns the list of training losses."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    warmup = max(1, steps // 20)

    def lr_factor(step_index):
        """Linear warmup, then a cosine decay from 1 to 0.1."""
        if step_index < warmup:
            return (step_index + 1) / warmup
        progress = (step_index - warmup) / (steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    model.train()
    losses = []
    t_start = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(data, T, B, generator)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps):
            recent = losses[-log_every:]
            message = f"step {step:4d} | train loss {sum(recent) / len(recent):.3f}"
            if val is not None:
                val_nll, val_tokens = corpus_nll(model, val, T, max_tokens=8192)
                model.train()
                message += f" | val loss {val_nll / val_tokens:.3f}"
            print(message + f" | {time.time() - t_start:.0f} s")
    model.eval()
    return losses


def unigram_nll(train: torch.Tensor, data: torch.Tensor, vocab_size: int) -> float:
    """Total NLL (nats) of data under the add-one unigram distribution of train (no context)."""
    counts = torch.bincount(train, minlength=vocab_size).double() + 1
    logp = (counts / counts.sum()).log()
    return -logp[data].sum().item()


def word_order_task(
    val_text: str,
    n: int = 200,
    ctx_chars: int = 200,
    n_words: int = 8,
    n_choices: int = 4,
    seed: int = 0,
):
    """A small cloze task: which continuation has the true word order?

    Each item has a context of about ctx_chars characters, then the next n_words words. The choices
    are the true words and n_choices - 1 random orders of the same words, so all choices have the
    same characters and only the order differs. A model with no knowledge of the language scores
    near 1 / n_choices. Returns a list of dicts with "ctx", "choices" (strings) and "gold".
    """
    rng = random.Random(seed)
    items = []
    while len(items) < n:
        start = rng.randrange(ctx_chars, len(val_text) - 400)
        cut = val_text.find(" ", start)  # cut the text at a space
        words = val_text[cut : cut + 300].split(" ")[1 : n_words + 1]
        too_short = len(words) < n_words
        crosses_a_line = any("\n" in word or not word for word in words)
        has_repeats = len(set(words)) < n_words
        if too_short or crosses_a_line or has_repeats:
            continue  # keep only one line with n_words different words
        true_text = " " + " ".join(words)
        wrong_texts = set()
        while len(wrong_texts) < n_choices - 1:
            shuffled = words[:]
            rng.shuffle(shuffled)
            if shuffled != words:
                wrong_texts.add(" " + " ".join(shuffled))
        choices = sorted(wrong_texts)
        gold = rng.randrange(n_choices)
        choices.insert(gold, true_text)
        context = val_text[cut - ctx_chars : cut]
        items.append(dict(ctx=context, choices=choices, gold=gold))
    return items


# =============================================================================
# SFT data: addition in a chat format
# =============================================================================
class ArithmeticChat:
    """Chat-format addition with two-digit numbers: <|user|>What is a+b?<|end|><|assistant|>s<|end|>.

    With 10 <= a, b <= 99 the prompt always has the same number of tokens, so a batch of prompts
    needs no padding. ``split`` holds out test pairs, and the training pairs never contain them.
    """

    def __init__(
        self, tok, lo: int = 10, hi: int = 99, n_test: int = 200, seed: int = 0
    ):
        self.tok, self.lo, self.hi = tok, lo, hi
        self.end_id = tok.special_tokens["<|end|>"]
        pairs = [(a, b) for a in range(lo, hi + 1) for b in range(lo, hi + 1)]
        random.Random(seed).shuffle(pairs)
        self.test, self.train = pairs[:n_test], pairs[n_test:]
        lengths = {len(self.prompt_ids(a, b)) for a, b in pairs[:500]}
        assert len(lengths) == 1, f"prompts must have one length, got {lengths}"
        self.prompt_len = lengths.pop()

    @staticmethod
    def prompt(a: int, b: int) -> str:
        return f"<|user|>What is {a}+{b}?<|end|><|assistant|>"

    def prompt_ids(self, a: int, b: int) -> list[int]:
        return self.tok.encode(self.prompt(a, b), allowed_special="all")

    def answer_ids(self, a: int, b: int) -> list[int]:
        return self.tok.encode(str(a + b)) + [self.end_id]

    def parse(self, completion_ids) -> str:
        """The text of the completion before the first <|end|>, or "" if there is no <|end|>."""
        ids = list(completion_ids)
        if self.end_id not in ids:
            return ""
        return self.tok.decode(ids[: ids.index(self.end_id)]).strip()

    def reward(self, completion_ids, a: int, b: int) -> float:
        return 1.0 if self.parse(completion_ids) == str(a + b) else 0.0


def build_sft_example(prompt_ids, answer_ids, T: int, pad_id: int):
    """(x, y) of length T for next-token training. y is -100 on the prompt and on the padding."""
    row = list(prompt_ids) + list(answer_ids)
    assert len(row) <= T + 1
    row = row + [pad_id] * (T + 1 - len(row))
    x = torch.tensor(row[:-1])
    y = torch.tensor(row[1:])
    # y[t] = row[t + 1], so the first answer token (row position P) is the target y[P - 1].
    first_target = len(prompt_ids) - 1
    in_answer = torch.zeros(T, dtype=torch.bool)
    in_answer[first_target : first_target + len(answer_ids)] = True
    return x, torch.where(in_answer, y, torch.full_like(y, -100))


def train_sft(
    model,
    task: ArithmeticChat,
    steps: int,
    B: int = 64,
    lr: float = 2e-3,
    T: int = 16,
    seed: int = 0,
    log_every: int = 50,
    example_fn=build_sft_example,
    mix_data=None,
    mix_frac: float = 0.0,
):
    """SFT on the training pairs of task. mix_data: optional pretraining tokens to mix in (rows of length T)."""
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    # A linear decay from lr to 0.1 * lr.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step_index: 1.0 - 0.9 * step_index / steps
    )
    model.train()
    losses = []
    t_start = time.time()
    n_mix = int(B * mix_frac) if mix_data is not None else 0
    for step in range(1, steps + 1):
        chat_rows = []
        for _ in range(B - n_mix):
            a, b = rng.choice(task.train)
            row = example_fn(
                task.prompt_ids(a, b), task.answer_ids(a, b), T, task.end_id
            )
            chat_rows.append(row)
        x = torch.stack([row_x for row_x, _ in chat_rows])
        y = torch.stack([row_y for _, row_y in chat_rows])
        if n_mix:
            mix_x, mix_y = get_batch(mix_data, T, n_mix, generator)
            x = torch.cat([x, mix_x])
            y = torch.cat([y, mix_y])
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps):
            recent = losses[-log_every:]
            print(
                f"SFT step {step:4d} | loss on answer tokens {sum(recent) / len(recent):.3f}"
                f" | {time.time() - t_start:.0f} s"
            )
    model.eval()
    return losses


# =============================================================================
# Sampling, accuracy, GRPO
# =============================================================================
@torch.no_grad()
def sample_completions(
    model,
    prompts: torch.Tensor,
    max_new: int,
    stop_id: int,
    temperature: float = 1.0,
    generator=None,
):
    """Sample from prompts (N, P) without a KV cache. Returns (ids (N, P + max_new), mask (N, max_new)).

    mask is 1 for the completion tokens up to and including the first stop token. After the stop
    token, the row continues with stop tokens that the mask excludes.
    """
    ids = prompts
    done = torch.zeros(ids.size(0), dtype=torch.bool)
    mask = torch.zeros(ids.size(0), max_new)
    for t in range(max_new):
        logits, _ = model(ids)
        last_logits = logits[:, -1].float()  # (N, V)
        if temperature <= 0:
            next_ids = last_logits.argmax(-1, keepdim=True)
        else:
            probs = F.softmax(last_logits / temperature, -1)
            next_ids = torch.multinomial(probs, 1, generator=generator)  # (N, 1)
        # A finished row only repeats the stop token, and the mask excludes it.
        stop_ids = torch.full_like(next_ids, stop_id)
        next_ids = torch.where(done[:, None], stop_ids, next_ids)
        mask[:, t] = (~done).float()
        done = done | (next_ids[:, 0] == stop_id)
        ids = torch.cat([ids, next_ids], dim=1)
        if done.all():
            mask = mask[:, : t + 1]
            break
    return ids, mask


def accuracy(
    model,
    task: ArithmeticChat,
    pairs,
    temperature: float = 0.0,
    max_new: int = 5,
    seed: int = 0,
    per_item: bool = False,
):
    """Exact-match accuracy with one completion per problem (greedy when temperature = 0).

    per_item=True returns the list of 0/1 scores instead of the mean (for a confidence interval).
    """
    generator = torch.Generator().manual_seed(seed)
    prompts = torch.tensor([task.prompt_ids(a, b) for a, b in pairs])
    ids, _ = sample_completions(
        model, prompts, max_new, task.end_id, temperature, generator
    )
    completions = ids[:, task.prompt_len :].tolist()
    hits = [
        task.reward(completion, a, b) for completion, (a, b) in zip(completions, pairs)
    ]
    return hits if per_item else sum(hits) / len(pairs)


def completion_logps(model, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """log pi(o_t | q, o_<t) for each completion token. ids (N, P + L) -> (N, L)."""
    logits, _ = model(ids[:, :-1])
    # The logits at position t predict token t + 1, so the first completion token
    # (position P) is predicted at position P - 1.
    completion_logits = logits[:, prompt_len - 1 :].float()  # (N, L, V)
    log_probs = torch.log_softmax(completion_logits, -1)
    completion_ids = ids[:, prompt_len:, None]  # (N, L, 1)
    return log_probs.gather(-1, completion_ids).squeeze(-1)


def group_advantages(rewards: torch.Tensor, G: int, eps: float = 1e-4) -> torch.Tensor:
    """(r - mean of the group) / (std of the group + eps). rewards (N * G,) -> (N * G,)."""
    grouped = rewards.view(-1, G)  # one row per prompt
    centered = grouped - grouped.mean(1, keepdim=True)
    return (centered / (grouped.std(1, keepdim=True) + eps)).reshape(-1)


def grpo_loss(
    logp, old_logp, ref_logp, adv, mask, eps: float = 0.2, beta: float = 0.04
):
    """The negative GRPO objective of Shao et al. 2024, Eq. 3, with the k3 KL estimator of Eq. 4.

    logp, old_logp, ref_logp, mask: (N, L). adv: (N,). Mean over the tokens of each completion,
    then mean over completions. Returns (loss, mean KL per token).
    """
    ratio = torch.exp(logp - old_logp)  # (N, L)
    advantage = adv[:, None]  # (N, 1): one value for all tokens of a completion
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - eps, 1 + eps) * advantage
    surrogate = torch.minimum(unclipped, clipped)
    log_ratio_ref = ref_logp - logp
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1  # Eq. 4, >= 0
    per_token = (-surrogate + beta * kl) * mask
    tokens_per_row = mask.sum(-1).clamp(min=1)
    loss = (per_token.sum(-1) / tokens_per_row).mean()
    mean_kl = (kl * mask).sum() / mask.sum().clamp(min=1)
    return loss, mean_kl.item()


@dataclass
class GRPOConfig:
    steps: int = 20
    prompts_per_step: int = 16
    G: int = 8
    lr: float = 5e-4
    beta: float = 0.04
    eps: float = 0.2
    mu: int = 2  # gradient steps on each batch of rollouts
    temperature: float = 1.0
    max_new: int = 5
    warmup: int = 5  # steps of linear learning-rate warmup
    seed: int = 0


def grpo_train(
    policy,
    task: ArithmeticChat,
    cfg: GRPOConfig,
    loss_fn=grpo_loss,
    adv_fn=group_advantages,
    eval_pairs=None,
    log_every: int = 5,
):
    """GRPO on the training pairs of task. The reference model is a frozen copy of the start policy.

    Returns (history, fwd_tokens, train_tokens) for the FLOPs estimate. fwd_tokens counts the tokens
    of forward-only passes (sampling without a KV cache reruns the whole row for each new token, plus
    the old-policy and reference log-probabilities). train_tokens counts the tokens of the mu
    forward + backward passes of each step.
    """
    import copy

    reference = copy.deepcopy(policy).eval()
    for param in reference.parameters():
        param.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=0.0
    )
    # Linear warmup: the first Adam steps move every weight by about lr, which can
    # break a small model. The scheduler steps once per gradient step (mu per GRPO step).
    warmup_updates = cfg.warmup * cfg.mu
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: min(1.0, (update + 1) / warmup_updates)
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + 1)
    P = task.prompt_len
    history = []
    fwd_tokens = 0
    train_tokens = 0
    t_start = time.time()
    for step in range(1, cfg.steps + 1):
        questions = [rng.choice(task.train) for _ in range(cfg.prompts_per_step)]
        owners = [
            pair for pair in questions for _ in range(cfg.G)
        ]  # (a, b) of each row
        prompts = torch.tensor([task.prompt_ids(a, b) for a, b in owners])
        policy.eval()
        ids, mask = sample_completions(
            policy, prompts, cfg.max_new, task.end_id, cfg.temperature, generator
        )
        n_rows = ids.size(0)
        completion_len = ids.size(1) - P
        # No KV cache: the sampler reruns the whole row for each new token.
        fwd_tokens += n_rows * sum(P + t for t in range(completion_len))
        completions = ids[:, P:].tolist()
        rewards = torch.tensor(
            [
                task.reward(completion, a, b)
                for completion, (a, b) in zip(completions, owners)
            ]
        )
        adv = adv_fn(rewards, cfg.G)
        with torch.no_grad():
            old_logp = completion_logps(policy, ids, P)
            ref_logp = completion_logps(reference, ids, P)
        policy.train()
        for _ in range(cfg.mu):
            logp = completion_logps(policy, ids, P)
            loss, kl = loss_fn(logp, old_logp, ref_logp, adv, mask, cfg.eps, cfg.beta)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        tokens_per_pass = n_rows * (ids.size(1) - 1)
        fwd_tokens += 2 * tokens_per_pass  # old-policy and reference log-probs
        train_tokens += cfg.mu * tokens_per_pass
        # A group with equal rewards has advantage 0 for all its rows: no gradient.
        group_std = rewards.view(-1, cfg.G).std(1)
        record = dict(
            step=step,
            reward=rewards.mean().item(),
            kl=kl,
            zero_adv=(group_std == 0).float().mean().item(),
        )
        if eval_pairs is not None and (step % log_every == 0 or step == cfg.steps):
            policy.eval()
            record["eval"] = accuracy(policy, task, eval_pairs)
        history.append(record)
        if log_every and (step % log_every == 0 or step == 1 or step == cfg.steps):
            eval_text = ""
            if "eval" in record:
                eval_text = f" | test greedy {record['eval']:.1%}"
            print(
                f"GRPO step {step:3d} | mean reward {record['reward']:.3f} | "
                f"groups with zero advantage {record['zero_adv']:.0%} | KL {kl:.4f}"
                f"{eval_text} | {time.time() - t_start:.0f} s"
            )
    policy.eval()
    return history, fwd_tokens, train_tokens


# =============================================================================
# Quantization
# =============================================================================
def fake_quant_groupwise(
    w: torch.Tensor, bits: int, group_size: int | None = None
) -> torch.Tensor:
    """Symmetric absmax quantization along the last dim, in groups of group_size (None = whole row)."""
    group = w.shape[-1] if group_size is None else group_size
    groups = w.float().reshape(-1, group)  # (n_groups, group)
    qmax = 2 ** (bits - 1) - 1
    absmax = groups.abs().amax(-1, keepdim=True)  # (n_groups, 1)
    scale = (absmax / qmax).clamp(min=1e-12)  # an all-zero group gives 0 / 0 without it
    levels = torch.clamp(torch.round(groups / scale), -qmax, qmax)
    dequantized = levels * scale
    return dequantized.reshape(w.shape).to(w.dtype)


def quantize_model(
    model, bits: int, group_size: int | None, quant_fn=fake_quant_groupwise
):
    """A copy of model with each linear weight in the blocks fake-quantized. Embeddings stay in float."""
    import copy

    quantized = copy.deepcopy(model)
    with torch.no_grad():
        for block in quantized.blocks:
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    module.weight.copy_(quant_fn(module.weight, bits, group_size))
    return quantized


def weight_bytes(
    model, bits: int | None = None, group_size: int | None = None, scale_bytes: int = 2
) -> int:
    """Bytes of the weights: float32 everywhere, or bits per block weight plus one fp16 scale per group."""
    total = 0
    for name, param in model.named_parameters():
        is_block_matrix = name.startswith("blocks.") and param.dim() == 2
        if bits is not None and is_block_matrix:
            group = param.shape[-1] if group_size is None else group_size
            n_scales = param.numel() // group
            total += param.numel() * bits / 8 + n_scales * scale_bytes
        else:
            total += param.numel() * 4  # float32
    return int(total)


# =============================================================================
# Serving: a minimal continuous-batching engine
# =============================================================================
@dataclass
class Request:
    rid: int
    prompt: list
    max_new_tokens: int
    output: list = field(default_factory=list)
    slot: int | None = None
    t_arrive: float = 0.0
    t_first: float | None = None
    t_done: float | None = None

    @property
    def n_ctx(self) -> int:
        return len(self.prompt) + len(self.output)


class Engine:
    """Iteration-level scheduling with a slot-based KV cache. Greedy decoding.

    Each call to ``step`` (1) runs ``schedule`` to retire finished requests and admit waiting ones,
    (2) prefills each newly admitted request (one forward pass each), and (3) runs ONE batched
    decode forward pass for all the other running requests. With continuous=False the engine does
    static batching: it admits new requests only when all slots are free.
    """

    def __init__(
        self,
        model,
        n_slots: int = 8,
        stop_id: int | None = None,
        continuous: bool = True,
        schedule_fn=None,
    ):
        self.model = model.eval()
        self.n_slots = n_slots
        self.stop_id = stop_id
        self.continuous = continuous
        # The notebook passes the learner's version of the scheduler.
        self.schedule_fn = schedule_fn or Engine.schedule
        dtype = next(model.parameters()).dtype
        self.cache = KVCache.empty(model.cfg, n_slots, dtype=dtype)
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: dict[int, Request] = {}
        self.free_slots = list(range(n_slots))
        self.n_forward = 0  # forward passes of the model
        self.n_tokens = 0  # tokens that went through the model (prefill + decode)
        self._next_rid = 0

    def add_request(self, prompt, max_new_tokens: int) -> int:
        assert len(prompt) + max_new_tokens <= self.model.cfg.block_size
        request = Request(
            self._next_rid, list(prompt), max_new_tokens, t_arrive=time.perf_counter()
        )
        self._next_rid += 1
        self.waiting.append(request)
        return request.rid

    def is_done(self, request: Request) -> bool:
        if len(request.output) >= request.max_new_tokens:
            return True
        return bool(request.output) and request.output[-1] == self.stop_id

    def schedule(self) -> list[Request]:
        """Retire finished requests, then admit waiting requests into free slots. Returns the admitted ones."""
        done = [request for request in self.running if self.is_done(request)]
        for request in done:
            self.running.remove(request)
            self.free_slots.append(request.slot)
            request.t_done = time.perf_counter()
            self.finished[request.rid] = request
        admitted = []
        if self.continuous or not self.running:
            while self.waiting and self.free_slots:
                request = self.waiting.pop(0)
                request.slot = self.free_slots.pop(0)
                self.running.append(request)
                admitted.append(request)
        return admitted

    @torch.no_grad()
    def step(self):
        admitted = self.schedule_fn(self)
        for request in admitted:  # prefill: one forward pass per request
            ids = torch.tensor([request.prompt])
            pos = torch.arange(len(request.prompt))[None]
            slots = torch.tensor([request.slot])
            logits = self.model.forward_kv(ids, pos, slots, self.cache)
            self.n_forward += 1
            self.n_tokens += len(request.prompt)
            request.output.append(int(logits[0, -1].argmax()))
            request.t_first = time.perf_counter()
        decoding = [
            request
            for request in self.running
            if request not in admitted and not self.is_done(request)
        ]
        if decoding:  # decode: one forward pass for the whole batch
            ids = torch.tensor([[request.output[-1]] for request in decoding])
            pos = torch.tensor([[request.n_ctx - 1] for request in decoding])
            slots = torch.tensor([request.slot for request in decoding])
            logits = self.model.forward_kv(ids, pos, slots, self.cache)
            self.n_forward += 1
            self.n_tokens += len(decoding)
            next_ids = logits[:, -1].argmax(-1).tolist()
            for request, next_id in zip(decoding, next_ids):
                request.output.append(next_id)

    def run(self) -> dict:
        while self.waiting or self.running:
            self.step()
        return self.finished

    def generate(self, prompts, max_new_tokens) -> list[list[int]]:
        """Add the prompts, run until all are done, return the outputs in order (stop token removed)."""
        if isinstance(max_new_tokens, int):
            max_new_tokens = [max_new_tokens] * len(prompts)
        rids = [
            self.add_request(prompt, n_new)
            for prompt, n_new in zip(prompts, max_new_tokens)
        ]
        self.run()
        outputs = []
        for rid in rids:
            output = self.finished.pop(rid).output
            if output and output[-1] == self.stop_id:
                output = output[:-1]
            outputs.append(output)
        return outputs


@torch.no_grad()
def naive_greedy(
    model, prompt, max_new_tokens: int, stop_id: int | None = None
) -> list[int]:
    """Greedy decoding with no cache: rerun the whole sequence for each new token."""
    ids = torch.tensor([prompt])
    output = []
    for _ in range(max_new_tokens):
        logits, _ = model(ids)
        next_id = int(logits[0, -1].argmax())
        output.append(next_id)
        if next_id == stop_id:
            break
        ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
    return output


# =============================================================================
# A tiny OpenAI-style HTTP endpoint (loopback only) and its client
# =============================================================================
def serve_http(
    engine: Engine,
    tok,
    model_name: str = "nano",
    host: str = "127.0.0.1",
    port: int = 0,
):
    """Serve POST /v1/completions and GET /v1/models on host:port in a background thread.

    Only greedy decoding (temperature 0). The server binds to 127.0.0.1 by default and must not
    be exposed beyond the local machine: it has no authentication. Returns (server, base_url).
    Call server.shutdown() when you are done.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    assert host in (
        "127.0.0.1",
        "localhost",
        "::1",
    ), "this demo server has no authentication: bind to loopback only"
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send(
                    200,
                    {"object": "list", "data": [{"id": model_name, "object": "model"}]},
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/completions":
                return self._send(404, {"error": "not found"})
            n_bytes = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(n_bytes))
            prompts = request["prompt"]
            if not isinstance(prompts, list):
                prompts = [prompts]
            prompt_ids = [
                tok.encode(prompt, allowed_special="all") for prompt in prompts
            ]
            max_tokens = int(request.get("max_tokens", 16))
            with lock:  # one engine: one batch of requests at a time
                outputs = engine.generate(prompt_ids, max_tokens)
            choices = [
                {"index": index, "text": tok.decode(output), "finish_reason": "stop"}
                for index, output in enumerate(outputs)
            ]
            self._send(
                200,
                {"object": "text_completion", "model": model_name, "choices": choices},
            )

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}/v1"


def post_json(url: str, obj: dict, timeout: float = 120.0) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _answer_text(completion_text: str) -> str:
    """The text before the first <|end|>, without spaces at the ends."""
    return completion_text.split("<|end|>")[0].strip()


def eval_endpoint(
    base_url: str, model_name: str, pairs, batch: int = 50, max_tokens: int = 5
):
    """Exact-match addition accuracy of an OpenAI-style /v1/completions endpoint, greedy decoding.

    Works for serve_http and for vllm serve. Returns (accuracy, list of completion texts).
    """
    texts = []
    for first in range(0, len(pairs), batch):
        chunk = pairs[first : first + batch]
        response = post_json(
            f"{base_url}/completions",
            {
                "model": model_name,
                "prompt": [ArithmeticChat.prompt(a, b) for a, b in chunk],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
        )
        choices = sorted(response["choices"], key=lambda choice: choice["index"])
        texts += [choice["text"] for choice in choices]
    n_correct = sum(
        _answer_text(text) == str(a + b) for text, (a, b) in zip(texts, pairs)
    )
    return n_correct / len(pairs), texts


# =============================================================================
# Export to the Hugging Face format
# =============================================================================
HF_NAMES = {
    "tok_emb.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "attn.wq.weight": "self_attn.q_proj.weight",
    "attn.wk.weight": "self_attn.k_proj.weight",
    "attn.wv.weight": "self_attn.v_proj.weight",
    "attn.wo.weight": "self_attn.o_proj.weight",
    "mlp.w_gate.weight": "mlp.gate_proj.weight",
    "mlp.w_up.weight": "mlp.up_proj.weight",
    "mlp.w_down.weight": "mlp.down_proj.weight",
}


def to_hf_state_dict(model) -> dict:
    """Rename the weights to the LlamaForCausalLM names. lm_head is tied, so it is left out."""
    hf_state = {}
    for name, tensor in model.state_dict().items():
        if name == "lm_head.weight":
            continue  # tied: LlamaForCausalLM links it to the embedding again
        if name.startswith("blocks."):
            _, layer, rest = name.split(".", 2)
            hf_state[f"model.layers.{layer}.{HF_NAMES[rest]}"] = tensor
        else:
            hf_state[HF_NAMES[name]] = tensor
    return hf_state


def hf_config(cfg: NanoConfig, bos_id: int | None, eos_id: int):
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.n_embd,
        intermediate_size=cfg.d_ff,
        num_hidden_layers=cfg.n_layer,
        num_attention_heads=cfg.n_head,
        num_key_value_heads=cfg.n_kv_head,
        head_dim=cfg.head_dim,
        max_position_embeddings=cfg.block_size,
        rms_norm_eps=cfg.norm_eps,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=True,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
    )


def bytes_to_unicode() -> dict:
    """The GPT-2 map from each byte to a printable character (byte-level BPE in Hugging Face tokenizers)."""
    # Bytes that are already printable characters map to themselves.
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    code_points = byte_values[:]
    n_moved = 0
    for byte in range(256):
        if byte not in byte_values:
            # Other bytes (space, control bytes) move to unused code points from 256 up.
            byte_values.append(byte)
            code_points.append(256 + n_moved)
            n_moved += 1
    return dict(zip(byte_values, map(chr, code_points)))


CHAT_TEMPLATE = (
    "{% for m in messages %}{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|end|>"
    "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}<|end|>{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def export_tokenizer(tok):
    """A transformers PreTrainedTokenizerFast with the same ids as the llmlab BPETokenizer tok."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    byte_to_char = bytes_to_unicode()

    def token_string(token_id):
        """The Hugging Face string of one token: its bytes as printable characters."""
        return "".join(byte_to_char[byte] for byte in tok.vocab[token_id])

    assert tok.byte_to_id == list(
        range(256)
    ), "export expects a tokenizer that you trained (byte id == byte)"
    vocab = {token_string(token_id): token_id for token_id in sorted(tok.vocab)}
    merges_in_order = sorted(tok.merges.items(), key=lambda item: item[1])
    merges = [
        (token_string(left), token_string(right))
        for (left, right), _ in merges_in_order
    ]
    hf_tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    hf_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(tok.pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    hf_tokenizer.decoder = decoders.ByteLevel()
    special_names = sorted(tok.special_tokens, key=tok.special_tokens.get)
    hf_tokenizer.add_special_tokens(special_names)
    for special in special_names:
        assert (
            hf_tokenizer.token_to_id(special) == tok.special_tokens[special]
        ), "special token ids differ"
    fast = PreTrainedTokenizerFast(
        tokenizer_object=hf_tokenizer,
        eos_token="<|end|>",
        pad_token="<|end|>",
        clean_up_tokenization_spaces=False,
    )
    fast.chat_template = CHAT_TEMPLATE
    return fast


def export_hf(model, tok, path, sd_fn=to_hf_state_dict) -> Path:
    """Write config.json, model.safetensors, the tokenizer files and generation_config.json to path.

    sd_fn maps the model to a LlamaForCausalLM state dict (the notebook passes the learner's version).
    """
    from transformers import GenerationConfig, LlamaForCausalLM

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    eos_id = tok.special_tokens["<|end|>"]
    hf_model = LlamaForCausalLM(hf_config(model.cfg, None, eos_id))
    missing, unexpected = hf_model.load_state_dict(sd_fn(model), strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf_model.tie_weights()
    hf_model.generation_config = GenerationConfig(
        eos_token_id=eos_id, pad_token_id=eos_id, bos_token_id=None
    )
    hf_model.save_pretrained(path)
    export_tokenizer(tok).save_pretrained(path)
    # Write a tokenizer class name that transformers 4.x and 5.x both know.
    config_file = path / "tokenizer_config.json"
    tokenizer_config = json.loads(config_file.read_text())
    tokenizer_config["tokenizer_class"] = "PreTrainedTokenizerFast"
    config_file.write_text(json.dumps(tokenizer_config, indent=2))
    return path


# =============================================================================
# The model card
# =============================================================================
def model_card(rows: list[dict]) -> str:
    """A Markdown table with one row per stage: stage, result, wall time, FLOPs."""
    lines = ["| Stage | Result | Wall time | FLOPs (estimate) |", "|---|---|---|---|"]
    for row in rows:
        flops = row.get("flops")
        flops_text = f"{flops:.2e}" if flops else "—"
        seconds = row.get("seconds")
        seconds_text = "—" if seconds is None else f"{seconds:.1f} s"
        lines.append(
            f"| {row['stage']} | {row['result']} | {seconds_text} | {flops_text} |"
        )
    return "\n".join(lines)
