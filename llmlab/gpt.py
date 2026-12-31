"""A small modern GPT that later notebooks build on.

This is the reference model of notebook 03 (Train a small GPT): pre-norm
blocks, learned positions, weight tying, GELU MLP, and PyTorch fused
attention. Notebook 06 replaces the parts with RMSNorm, RoPE, SwiGLU, and GQA.

The model has hooks for interpretability (notebook 24): each block stores its
input and output residual stream in ``block.last_in`` / ``block.last_out`` when
``model.cache_residuals = True``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128  # maximum context length T
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128  # d
    dropout: float = 0.0
    bias: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (
            t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            for t in (q, k, v)
        )
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)
        self.last_in = self.last_out = None

    def forward(self, x, cache: bool = False):
        if cache:
            self.last_in = x
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        if cache:
            self.last_out = x
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying
        self.cache_residuals = False
        self.apply(self._init_weights)
        for (
            name,
            p,
        ) in self.named_parameters():  # scaled init of the residual projections (GPT-2)
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.wpe.weight.numel() if non_embedding else n

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert (
            self.cfg.block_size >= T
        ), f"sequence length {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for blk in self.blocks:
            x = blk(x, cache=self.cache_residuals)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        self.train(was_training)
        return idx


class CharTokenizer:
    """Character-level tokenizer for Tiny Shakespeare (65 characters)."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device="cpu", generator=None
):
    """Random (x, y) windows from a 1-D token tensor. y is x shifted by one."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size=32, iters=20, device="cpu"):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    losses = [
        model(*get_batch(data, block_size, batch_size, device, g))[1].item()
        for _ in range(iters)
    ]
    model.train()
    return sum(losses) / len(losses)


def train_char_gpt(
    cfg: GPTConfig | None = None,
    steps: int = 600,
    batch_size: int = 32,
    lr: float = 3e-3,
    device="cpu",
    seed: int = 0,
    verbose: bool = True,
):
    """Train a small character GPT on Tiny Shakespeare. Returns (model, tokenizer, val_data).

    The default (about 0.8M parameters, 600 steps) runs in about a minute on a laptop CPU
    and reaches a validation loss of about 1.9 nats per character (35 s on an M-series CPU).
    """
    from .data import tiny_shakespeare

    torch.manual_seed(seed)
    text = tiny_shakespeare()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]
    cfg = cfg or GPTConfig(vocab_size=tok.vocab_size)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.1
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(train, cfg.block_size, batch_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if verbose and (step % max(1, steps // 4) == 0 or step == steps):
            print(
                f"step {step:5d} | train loss {loss.item():.3f} | val loss "
                f"{estimate_loss(model, val, cfg.block_size, device=device):.3f} | {time.time() - t0:.0f}s"
            )
    model.eval()
    return model, tok, val
