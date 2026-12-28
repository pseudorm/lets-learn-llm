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
from dataclasses import asdict, dataclass, field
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
    block_size: int = 128       # maximum context length
    n_layer: int = 4
    n_head: int = 2             # query heads
    n_kv_head: int = 1          # key/value heads (GQA: n_head / n_kv_head queries share one K and V)
    n_embd: int = 128           # d
    d_ff: int = 384             # SwiGLU hidden width, about 8/3 * d rounded up to a multiple of 64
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
    hd = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = torch.outer(torch.arange(cfg.block_size, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(device), emb.sin().to(device)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: NanoConfig):
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.wq = nn.Linear(cfg.n_embd, cfg.n_head * hd, bias=False)
        self.wk = nn.Linear(cfg.n_embd, cfg.n_kv_head * hd, bias=False)
        self.wv = nn.Linear(cfg.n_embd, cfg.n_kv_head * hd, bias=False)
        self.wo = nn.Linear(cfg.n_head * hd, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin, kv=None):
        """x (B, T, d). cos, sin broadcast to (B, 1, T, hd).

        kv = None: full causal attention over x (training).
        kv = (k_cache, v_cache, slots, pos): write K and V of the new tokens into the cache rows
        ``slots`` at the positions ``pos`` (B, T), then attend over the cache with a mask.
        """
        cfg = self.cfg
        B, T, _ = x.shape
        hd = cfg.head_dim
        q = self.wq(x).view(B, T, cfg.n_head, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, cfg.n_kv_head, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, cfg.n_kv_head, hd).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if kv is None:
            mask, causal = None, True
        else:
            k_cache, v_cache, slots, pos = kv                      # caches: (S, h_kv, T_max, hd)
            k_cache[slots[:, None], :, pos] = k.transpose(1, 2).to(k_cache.dtype)
            v_cache[slots[:, None], :, pos] = v.transpose(1, 2).to(v_cache.dtype)
            k, v = k_cache[slots], v_cache[slots]                  # (B, h_kv, T_max, hd)
            key_pos = torch.arange(k.size(2), device=x.device)
            mask = (key_pos[None, None, :] <= pos[:, :, None])[:, None]   # (B, 1, T, T_max)
            causal = False
        rep = cfg.n_head // cfg.n_kv_head
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.wo(y.transpose(1, 2).reshape(B, T, cfg.n_head * hd))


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
        self.lm_head.weight = self.tok_emb.weight                  # tied embeddings
        cos, sin = rope_tables(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * cfg.n_layer) if name.endswith(("wo.weight", "w_down.weight")) else 0.02
                nn.init.normal_(p, mean=0.0, std=std)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.tok_emb.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        cos, sin = self.cos[:T][None, None], self.sin[:T][None, None]
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def forward_kv(self, idx, pos, slots, cache: "KVCache"):
        """Run new tokens idx (B, T) at positions pos (B, T) for the cache rows slots (B,). Returns logits."""
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]   # (B, 1, T, hd)
        x = self.tok_emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, (cache.k[i], cache.v[i], slots, pos))
        return self.lm_head(self.norm(x))


@dataclass
class KVCache:
    k: list
    v: list

    @classmethod
    def empty(cls, cfg: NanoConfig, n_slots: int, dtype=torch.float32, device="cpu"):
        shape = (n_slots, cfg.n_kv_head, cfg.block_size, cfg.head_dim)
        return cls([torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.n_layer)],
                   [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.n_layer)])

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


# =============================================================================
# FLOPs
# =============================================================================
def flops_per_token(cfg: NanoConfig, T: int, train: bool = False) -> float:
    """Mean matmul FLOPs for one token of a length-T sequence, as FlopCounterMode counts them.

    Forward: 2 FLOPs per weight of each linear layer (q, k, v, o, gate, up, down, lm_head), plus
    attention: Q K^T and A V, 2 * 2 * T * head_dim * n_head. FlopCounterMode counts SDPA without
    the causal saving. Backward: 2x the linear layers, 2.5x attention (5 matmuls instead of 2).
    """
    d, hd, L = cfg.n_embd, cfg.head_dim, cfg.n_layer
    linear = L * (2 * d * cfg.n_head * hd + 2 * 2 * d * cfg.n_kv_head * hd + 2 * cfg.n_head * hd * d
                  + 3 * 2 * d * cfg.d_ff) + 2 * d * cfg.vocab_size
    attn = L * 2 * 2 * T * hd * cfg.n_head
    return linear * 3 + attn * 3.5 if train else linear + attn


def measured_flops(fn) -> int:
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


# =============================================================================
# Pretraining data and evaluation helpers
# =============================================================================
def train_tokenizer(text: str, vocab_size: int = 512):
    from .tokenizer import BPETokenizer

    return BPETokenizer(pattern="gpt4", special_tokens=SPECIALS).train(text, vocab_size)


def get_batch(data: torch.Tensor, T: int, B: int, generator=None, device="cpu"):
    ix = torch.randint(len(data) - T - 1, (B,), generator=generator)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + T] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def corpus_nll(model, data: torch.Tensor, T: int = 128, max_tokens: int = 32768, batch: int = 16):
    """Total NLL (nats) and the number of scored tokens over non-overlapping windows of data."""
    model.eval()
    n = min(len(data) - 1, max_tokens) // T * T
    x, y = data[:n].view(-1, T), data[1:n + 1].view(-1, T)
    total = 0.0
    for i in range(0, x.size(0), batch):
        logits, _ = model(x[i:i + batch])
        total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y[i:i + batch].reshape(-1),
                                 reduction="sum").item()
    return total, n


def train_lm(model, data: torch.Tensor, steps: int, B: int = 16, T: int = 128, lr: float = 3e-3,
             seed: int = 0, log_every: int = 100, val: torch.Tensor | None = None):
    """AdamW, warmup then cosine decay, gradient clipping. Returns the list of training losses."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    model.train()
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(data, T, B, g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps):
            msg = f"step {step:4d} | train loss {sum(losses[-log_every:]) / len(losses[-log_every:]):.3f}"
            if val is not None:
                nll, n = corpus_nll(model, val, T, max_tokens=8192)
                model.train()
                msg += f" | val loss {nll / n:.3f}"
            print(msg + f" | {time.time() - t0:.0f} s")
    model.eval()
    return losses


def unigram_nll(train: torch.Tensor, data: torch.Tensor, vocab_size: int) -> float:
    """Total NLL (nats) of data under the add-one unigram distribution of train (no context)."""
    counts = torch.bincount(train, minlength=vocab_size).double() + 1
    logp = (counts / counts.sum()).log()
    return -logp[data].sum().item()


def word_order_task(val_text: str, n: int = 200, ctx_chars: int = 200, n_words: int = 8,
                    n_choices: int = 4, seed: int = 0):
    """A small cloze task: which continuation has the true word order?

    Each item has a context of about ctx_chars characters, then the next n_words words. The choices
    are the true words and n_choices - 1 random orders of the same words, so all choices have the
    same characters and only the order differs. A model with no knowledge of the language scores
    near 1 / n_choices. Returns a list of dicts with "ctx", "choices" (strings) and "gold".
    """
    rng = random.Random(seed)
    items = []
    while len(items) < n:
        i = rng.randrange(ctx_chars, len(val_text) - 400)
        i = val_text.find(" ", i)
        words = val_text[i:i + 300].split(" ")[1:n_words + 1]
        if len(words) < n_words or any("\n" in w or not w for w in words) or len(set(words)) < n_words:
            continue                                     # one line, n_words different words
        true = " " + " ".join(words)
        wrong = set()
        while len(wrong) < n_choices - 1:
            w = words[:]
            rng.shuffle(w)
            if w != words:
                wrong.add(" " + " ".join(w))
        choices = sorted(wrong)
        gold = rng.randrange(n_choices)
        choices.insert(gold, true)
        items.append(dict(ctx=val_text[i - ctx_chars:i], choices=choices, gold=gold))
    return items


# =============================================================================
# SFT data: addition in a chat format
# =============================================================================
class ArithmeticChat:
    """Chat-format addition with two-digit numbers: <|user|>What is a+b?<|end|><|assistant|>s<|end|>.

    With 10 <= a, b <= 99 the prompt always has the same number of tokens, so a batch of prompts
    needs no padding. ``split`` holds out test pairs, and the training pairs never contain them.
    """

    def __init__(self, tok, lo: int = 10, hi: int = 99, n_test: int = 200, seed: int = 0):
        self.tok, self.lo, self.hi = tok, lo, hi
        self.end_id = tok.special_tokens["<|end|>"]
        pairs = [(a, b) for a in range(lo, hi + 1) for b in range(lo, hi + 1)]
        random.Random(seed).shuffle(pairs)
        self.test, self.train = pairs[:n_test], pairs[n_test:]
        lens = {len(self.prompt_ids(a, b)) for a, b in pairs[:500]}
        assert len(lens) == 1, f"prompts must have one length, got {lens}"
        self.prompt_len = lens.pop()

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
        return self.tok.decode(ids[:ids.index(self.end_id)]).strip()

    def reward(self, completion_ids, a: int, b: int) -> float:
        return 1.0 if self.parse(completion_ids) == str(a + b) else 0.0


def build_sft_example(prompt_ids, answer_ids, T: int, pad_id: int):
    """(x, y) of length T for next-token training. y is -100 on the prompt and on the padding."""
    row = list(prompt_ids) + list(answer_ids)
    assert len(row) <= T + 1
    row = row + [pad_id] * (T + 1 - len(row))
    x = torch.tensor(row[:-1])
    y = torch.tensor(row[1:])
    keep = torch.zeros(T, dtype=torch.bool)
    keep[len(prompt_ids) - 1:len(prompt_ids) - 1 + len(answer_ids)] = True
    return x, torch.where(keep, y, torch.full_like(y, -100))


def train_sft(model, task: ArithmeticChat, steps: int, B: int = 64, lr: float = 2e-3, T: int = 16,
              seed: int = 0, log_every: int = 50, example_fn=build_sft_example, mix_data=None, mix_frac: float = 0.0):
    """SFT on the training pairs of task. mix_data: optional pretraining tokens to mix in (rows of length T)."""
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - 0.9 * s / steps)
    model.train()
    losses, t0 = [], time.time()
    n_mix = int(B * mix_frac) if mix_data is not None else 0
    for step in range(1, steps + 1):
        rows = [example_fn(task.prompt_ids(a, b), task.answer_ids(a, b), T, task.end_id)
                for a, b in (rng.choice(task.train) for _ in range(B - n_mix))]
        x, y = torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows])
        if n_mix:
            xm, ym = get_batch(mix_data, T, n_mix, g)
            x, y = torch.cat([x, xm]), torch.cat([y, ym])
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps):
            print(f"SFT step {step:4d} | loss on answer tokens {sum(losses[-log_every:]) / len(losses[-log_every:]):.3f}"
                  f" | {time.time() - t0:.0f} s")
    model.eval()
    return losses


# =============================================================================
# Sampling, accuracy, GRPO
# =============================================================================
@torch.no_grad()
def sample_completions(model, prompts: torch.Tensor, max_new: int, stop_id: int, temperature: float = 1.0,
                       generator=None):
    """Sample from prompts (N, P) without a KV cache. Returns (ids (N, P + max_new), mask (N, max_new)).

    mask is 1 for the completion tokens up to and including the first stop token. After the stop
    token, the row continues with stop tokens that the mask excludes.
    """
    x = prompts
    done = torch.zeros(x.size(0), dtype=torch.bool)
    mask = torch.zeros(x.size(0), max_new)
    for t in range(max_new):
        logits, _ = model(x)
        logits = logits[:, -1].float()
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1, generator=generator)
        nxt = torch.where(done[:, None], torch.full_like(nxt, stop_id), nxt)
        mask[:, t] = (~done).float()
        done = done | (nxt[:, 0] == stop_id)
        x = torch.cat([x, nxt], dim=1)
        if done.all():
            mask = mask[:, :t + 1]
            break
    return x, mask


def accuracy(model, task: ArithmeticChat, pairs, temperature: float = 0.0, max_new: int = 5, seed: int = 0,
             per_item: bool = False):
    """Exact-match accuracy with one completion per problem (greedy when temperature = 0).

    per_item=True returns the list of 0/1 scores instead of the mean (for a confidence interval).
    """
    g = torch.Generator().manual_seed(seed)
    prompts = torch.tensor([task.prompt_ids(a, b) for a, b in pairs])
    ids, _ = sample_completions(model, prompts, max_new, task.end_id, temperature, g)
    comp = ids[:, task.prompt_len:].tolist()
    hits = [task.reward(c, a, b) for c, (a, b) in zip(comp, pairs)]
    return hits if per_item else sum(hits) / len(pairs)


def completion_logps(model, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """log pi(o_t | q, o_<t) for each completion token. ids (N, P + L) -> (N, L)."""
    logits, _ = model(ids[:, :-1])
    logits = logits[:, prompt_len - 1:].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[:, prompt_len:, None]).squeeze(-1)


def group_advantages(rewards: torch.Tensor, G: int, eps: float = 1e-4) -> torch.Tensor:
    """(r - mean of the group) / (std of the group + eps). rewards (N * G,) -> (N * G,)."""
    r = rewards.view(-1, G)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)).reshape(-1)


def grpo_loss(logp, old_logp, ref_logp, adv, mask, eps: float = 0.2, beta: float = 0.04):
    """The negative GRPO objective of Shao et al. 2024, Eq. 3, with the k3 KL estimator of Eq. 4.

    logp, old_logp, ref_logp, mask: (N, L). adv: (N,). Mean over the tokens of each completion,
    then mean over completions. Returns (loss, mean KL per token).
    """
    ratio = torch.exp(logp - old_logp)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, ratio.clamp(1 - eps, 1 + eps) * a)
    log_r = ref_logp - logp
    kl = torch.exp(log_r) - log_r - 1
    per_token = (-surr + beta * kl) * mask
    loss = (per_token.sum(-1) / mask.sum(-1).clamp(min=1)).mean()
    return loss, ((kl * mask).sum() / mask.sum().clamp(min=1)).item()


@dataclass
class GRPOConfig:
    steps: int = 20
    prompts_per_step: int = 16
    G: int = 8
    lr: float = 5e-4
    beta: float = 0.04
    eps: float = 0.2
    mu: int = 2                 # gradient steps on each batch of rollouts
    temperature: float = 1.0
    max_new: int = 5
    warmup: int = 5             # steps of linear learning-rate warmup
    seed: int = 0


def grpo_train(policy, task: ArithmeticChat, cfg: GRPOConfig, loss_fn=grpo_loss, adv_fn=group_advantages,
               eval_pairs=None, log_every: int = 5):
    """GRPO on the training pairs of task. The reference model is a frozen copy of the start policy.

    Returns (history, fwd_tokens, train_tokens) for the FLOPs estimate. fwd_tokens counts the tokens
    of forward-only passes (sampling without a KV cache reruns the whole row for each new token, plus
    the old-policy and reference log-probabilities). train_tokens counts the tokens of the mu
    forward + backward passes of each step.
    """
    import copy

    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=0.0)
    # Linear warmup: the first Adam steps move every weight by about lr, which can break a small model.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (cfg.warmup * cfg.mu)))
    g = torch.Generator().manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + 1)
    P = task.prompt_len
    history, fwd_tok, train_tok, t0 = [], 0, 0, time.time()
    for step in range(1, cfg.steps + 1):
        batch = [rng.choice(task.train) for _ in range(cfg.prompts_per_step)]
        prompts = torch.tensor([task.prompt_ids(a, b) for a, b in batch for _ in range(cfg.G)])
        policy.eval()
        ids, mask = sample_completions(policy, prompts, cfg.max_new, task.end_id, cfg.temperature, g)
        n, L = ids.size(0), ids.size(1) - P
        fwd_tok += n * sum(P + t for t in range(L))                 # no KV cache: each new token reruns the row
        owners = [p for p in batch for _ in range(cfg.G)]
        rewards = torch.tensor([task.reward(c, a, b) for c, (a, b) in zip(ids[:, P:].tolist(), owners)])
        adv = adv_fn(rewards, cfg.G)
        with torch.no_grad():
            old_logp = completion_logps(policy, ids, P)
            ref_logp = completion_logps(ref, ids, P)
        policy.train()
        for _ in range(cfg.mu):
            logp = completion_logps(policy, ids, P)
            loss, kl = loss_fn(logp, old_logp, ref_logp, adv, mask, cfg.eps, cfg.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
        fwd_tok += 2 * n * (ids.size(1) - 1)                         # old-policy and reference log-probs
        train_tok += cfg.mu * n * (ids.size(1) - 1)
        s = dict(step=step, reward=rewards.mean().item(), kl=kl,
                 zero_adv=(rewards.view(-1, cfg.G).std(1) == 0).float().mean().item())
        if eval_pairs is not None and (step % log_every == 0 or step == cfg.steps):
            policy.eval()
            s["eval"] = accuracy(policy, task, eval_pairs)
        history.append(s)
        if log_every and (step % log_every == 0 or step == 1 or step == cfg.steps):
            ev = f" | test greedy {s['eval']:.1%}" if "eval" in s else ""
            print(f"GRPO step {step:3d} | mean reward {s['reward']:.3f} | groups with zero advantage "
                  f"{s['zero_adv']:.0%} | KL {kl:.4f}{ev} | {time.time() - t0:.0f} s")
    policy.eval()
    return history, fwd_tok, train_tok


# =============================================================================
# Quantization
# =============================================================================
def fake_quant_groupwise(w: torch.Tensor, bits: int, group_size: int | None = None) -> torch.Tensor:
    """Symmetric absmax quantization along the last dim, in groups of group_size (None = whole row)."""
    g = w.shape[-1] if group_size is None else group_size
    x = w.float().reshape(-1, g)
    qmax = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-12)
    return (torch.clamp(torch.round(x / scale), -qmax, qmax) * scale).reshape(w.shape).to(w.dtype)


def quantize_model(model, bits: int, group_size: int | None, quant_fn=fake_quant_groupwise):
    """A copy of model with each linear weight in the blocks fake-quantized. Embeddings stay in float."""
    import copy

    q = copy.deepcopy(model)
    with torch.no_grad():
        for blk in q.blocks:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(quant_fn(m.weight, bits, group_size))
    return q


def weight_bytes(model, bits: int | None = None, group_size: int | None = None, scale_bytes: int = 2) -> int:
    """Bytes of the weights: float32 everywhere, or bits per block weight plus one fp16 scale per group."""
    total = 0
    for name, p in model.named_parameters():
        if bits is not None and name.startswith("blocks.") and p.dim() == 2:
            g = p.shape[-1] if group_size is None else group_size
            total += p.numel() * bits / 8 + p.numel() // g * scale_bytes
        else:
            total += p.numel() * 4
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

    def __init__(self, model, n_slots: int = 8, stop_id: int | None = None, continuous: bool = True,
                 schedule_fn=None):
        self.model, self.n_slots, self.stop_id, self.continuous = model.eval(), n_slots, stop_id, continuous
        self.schedule_fn = schedule_fn or Engine.schedule          # the notebook passes the learner's version
        dtype = next(model.parameters()).dtype
        self.cache = KVCache.empty(model.cfg, n_slots, dtype=dtype)
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: dict[int, Request] = {}
        self.free_slots = list(range(n_slots))
        self.n_forward = 0          # forward passes of the model
        self.n_tokens = 0           # tokens that went through the model (prefill + decode)
        self._next = 0

    def add_request(self, prompt, max_new_tokens: int) -> int:
        assert len(prompt) + max_new_tokens <= self.model.cfg.block_size
        r = Request(self._next, list(prompt), max_new_tokens, t_arrive=time.perf_counter())
        self._next += 1
        self.waiting.append(r)
        return r.rid

    def is_done(self, r: Request) -> bool:
        return len(r.output) >= r.max_new_tokens or (bool(r.output) and r.output[-1] == self.stop_id)

    def schedule(self) -> list[Request]:
        """Retire finished requests, then admit waiting requests into free slots. Returns the admitted ones."""
        for r in [r for r in self.running if self.is_done(r)]:
            self.running.remove(r)
            self.free_slots.append(r.slot)
            r.t_done = time.perf_counter()
            self.finished[r.rid] = r
        admitted = []
        if self.continuous or not self.running:
            while self.waiting and self.free_slots:
                r = self.waiting.pop(0)
                r.slot = self.free_slots.pop(0)
                self.running.append(r)
                admitted.append(r)
        return admitted

    @torch.no_grad()
    def step(self):
        admitted = self.schedule_fn(self)
        for r in admitted:                                           # prefill: one forward pass per request
            ids = torch.tensor([r.prompt])
            pos = torch.arange(len(r.prompt))[None]
            logits = self.model.forward_kv(ids, pos, torch.tensor([r.slot]), self.cache)
            self.n_forward += 1
            self.n_tokens += len(r.prompt)
            r.output.append(int(logits[0, -1].argmax()))
            r.t_first = time.perf_counter()
        dec = [r for r in self.running if r not in admitted and not self.is_done(r)]
        if dec:                                                      # decode: one forward pass for the batch
            ids = torch.tensor([[r.output[-1]] for r in dec])
            pos = torch.tensor([[r.n_ctx - 1] for r in dec])
            logits = self.model.forward_kv(ids, pos, torch.tensor([r.slot for r in dec]), self.cache)
            self.n_forward += 1
            self.n_tokens += len(dec)
            for r, nxt in zip(dec, logits[:, -1].argmax(-1).tolist()):
                r.output.append(nxt)

    def run(self) -> dict:
        while self.waiting or self.running:
            self.step()
        return self.finished

    def generate(self, prompts, max_new_tokens) -> list[list[int]]:
        """Add the prompts, run until all are done, return the outputs in order (stop token removed)."""
        if isinstance(max_new_tokens, int):
            max_new_tokens = [max_new_tokens] * len(prompts)
        rids = [self.add_request(p, m) for p, m in zip(prompts, max_new_tokens)]
        self.run()
        outs = []
        for rid in rids:
            o = self.finished.pop(rid).output
            outs.append(o[:-1] if o and o[-1] == self.stop_id else o)
        return outs


@torch.no_grad()
def naive_greedy(model, prompt, max_new_tokens: int, stop_id: int | None = None) -> list[int]:
    """Greedy decoding with no cache: rerun the whole sequence for each new token."""
    x = torch.tensor([prompt])
    out = []
    for _ in range(max_new_tokens):
        logits, _ = model(x)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        if nxt == stop_id:
            break
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    return out


# =============================================================================
# A tiny OpenAI-style HTTP endpoint (loopback only) and its client
# =============================================================================
def serve_http(engine: Engine, tok, model_name: str = "nano", host: str = "127.0.0.1", port: int = 0):
    """Serve POST /v1/completions and GET /v1/models on host:port in a background thread.

    Only greedy decoding (temperature 0). The server binds to 127.0.0.1 by default and must not
    be exposed beyond the local machine: it has no authentication. Returns (server, base_url).
    Call server.shutdown() when you are done.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    assert host in ("127.0.0.1", "localhost", "::1"), "this demo server has no authentication: bind to loopback only"
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/completions":
                return self._send(404, {"error": "not found"})
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            prompts = req["prompt"] if isinstance(req["prompt"], list) else [req["prompt"]]
            ids = [tok.encode(p, allowed_special="all") for p in prompts]
            with lock:
                outs = engine.generate(ids, int(req.get("max_tokens", 16)))
            choices = [{"index": i, "text": tok.decode(o), "finish_reason": "stop"} for i, o in enumerate(outs)]
            self._send(200, {"object": "text_completion", "model": model_name, "choices": choices})

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}/v1"


def post_json(url: str, obj: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def eval_endpoint(base_url: str, model_name: str, pairs, batch: int = 50, max_tokens: int = 5):
    """Exact-match addition accuracy of an OpenAI-style /v1/completions endpoint, greedy decoding.

    Works for serve_http and for vllm serve. Returns (accuracy, list of completion texts).
    """
    texts = []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        res = post_json(f"{base_url}/completions", {
            "model": model_name, "prompt": [ArithmeticChat.prompt(a, b) for a, b in chunk],
            "max_tokens": max_tokens, "temperature": 0.0})
        texts += [c["text"] for c in sorted(res["choices"], key=lambda c: c["index"])]
    acc = sum(t.split("<|end|>")[0].strip() == str(a + b) for t, (a, b) in zip(texts, pairs)) / len(pairs)
    return acc, texts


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
    out = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        if k.startswith("blocks."):
            _, i, rest = k.split(".", 2)
            out[f"model.layers.{i}.{HF_NAMES[rest]}"] = v
        else:
            out[HF_NAMES[k]] = v
    return out


def hf_config(cfg: NanoConfig, bos_id: int | None, eos_id: int):
    from transformers import LlamaConfig

    return LlamaConfig(vocab_size=cfg.vocab_size, hidden_size=cfg.n_embd, intermediate_size=cfg.d_ff,
                       num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_head,
                       num_key_value_heads=cfg.n_kv_head, head_dim=cfg.head_dim,
                       max_position_embeddings=cfg.block_size, rms_norm_eps=cfg.norm_eps,
                       rope_theta=cfg.rope_theta, tie_word_embeddings=True, hidden_act="silu",
                       attention_bias=False, mlp_bias=False, bos_token_id=bos_id, eos_token_id=eos_id,
                       pad_token_id=eos_id)


def bytes_to_unicode() -> dict:
    """The GPT-2 map from each byte to a printable character (byte-level BPE in Hugging Face tokenizers)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


CHAT_TEMPLATE = ("{% for m in messages %}{% if m['role'] == 'user' %}<|user|>{{ m['content'] }}<|end|>"
                 "{% elif m['role'] == 'assistant' %}<|assistant|>{{ m['content'] }}<|end|>{% endif %}{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def export_tokenizer(tok):
    """A transformers PreTrainedTokenizerFast with the same ids as the llmlab BPETokenizer tok."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    bu = bytes_to_unicode()

    def s(i):
        return "".join(bu[b] for b in tok.vocab[i])

    assert tok.byte_to_id == list(range(256)), "export expects a tokenizer that you trained (byte id == byte)"
    vocab = {s(i): i for i in sorted(tok.vocab)}
    merges = [(s(a), s(b)) for (a, b), _ in sorted(tok.merges.items(), key=lambda kv: kv[1])]
    t = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(tok.pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    names = sorted(tok.special_tokens, key=tok.special_tokens.get)
    t.add_special_tokens(names)
    for n in names:
        assert t.token_to_id(n) == tok.special_tokens[n], "special token ids differ"
    fast = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|end|>", pad_token="<|end|>",
                                   clean_up_tokenization_spaces=False)
    fast.chat_template = CHAT_TEMPLATE
    return fast


def export_hf(model, tok, path, sd_fn=to_hf_state_dict) -> Path:
    """Write config.json, model.safetensors, the tokenizer files and generation_config.json to path.

    sd_fn maps the model to a LlamaForCausalLM state dict (the notebook passes the learner's version).
    """
    from transformers import GenerationConfig, LlamaForCausalLM

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    eos = tok.special_tokens["<|end|>"]
    hf = LlamaForCausalLM(hf_config(model.cfg, None, eos))
    missing, unexpected = hf.load_state_dict(sd_fn(model), strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.tie_weights()
    hf.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=eos, bos_token_id=None)
    hf.save_pretrained(path)
    export_tokenizer(tok).save_pretrained(path)
    cfg_file = path / "tokenizer_config.json"                      # a class name that transformers 4.x and 5.x both know
    tc = json.loads(cfg_file.read_text())
    tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    cfg_file.write_text(json.dumps(tc, indent=2))
    return path


# =============================================================================
# The model card
# =============================================================================
def model_card(rows: list[dict]) -> str:
    """A Markdown table with one row per stage: stage, result, wall time, FLOPs."""
    lines = ["| Stage | Result | Wall time | FLOPs (estimate) |", "|---|---|---|---|"]
    for r in rows:
        fl = r.get("flops")
        fl = "—" if not fl else f"{fl:.2e}"
        t = r.get("seconds")
        t = "—" if t is None else f"{t:.1f} s"
        lines.append(f"| {r['stage']} | {r['result']} | {t} | {fl} |")
    return "\n".join(lines)
