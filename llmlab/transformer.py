"""Reference Transformer from notebook 01 (pre-norm, sinusoidal positions).

Later notebooks import these classes, so that you can start them without
notebook 01. The code is the same as the solutions of notebook 01.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Adds PE[pos, 2i] = sin(pos * w_i), PE[pos, 2i+1] = cos(pos * w_i), w_i = 10000^(-2i/d)."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
        # w_i = 10000^(-2i/d), computed as exp(2i * (-log(10000) / d))
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )  # (d/2,)
        angles = position * div_term  # (max_len, d/2): the angle pos * w_i
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        # (1, max_len, d). A buffer moves with .to(device), but it is not trained.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # x: (B, T, d)
        return x + self.pe[:, : x.size(1)]


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q: (..., T, d_k), K: (..., S, d_k), V: (..., S, d_v). mask: 1 = allowed, 0 = blocked.

    Returns (output, weights) with shapes (..., T, d_v) and (..., T, S).
    """
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (..., T, S)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)  # normalize over the keys
    output = weights @ V  # (..., T, d_v)
    return output, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.last_attn = None  # the weights of the last forward pass, for the plots

    def split_heads(self, x):
        """(B, T, d) -> (B, h, T, d_k). Head j gets the columns j*d_k ... (j+1)*d_k - 1."""
        B, T, _ = x.shape
        per_head = x.view(B, T, self.num_heads, self.d_k)  # split d into (h, d_k)
        return per_head.transpose(1, 2)  # (B, h, T, d_k)

    def forward(self, x, mask=None):
        """x: (B, T, d). Returns (B, T, d). Keeps the weights (B, h, T, T) in self.last_attn."""
        B, T, d_model = x.shape
        Q = self.split_heads(self.W_q(x))  # (B, h, T, d_k)
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))
        heads, self.last_attn = scaled_dot_product_attention(Q, K, V, mask)
        concat = heads.transpose(1, 2).reshape(B, T, d_model)  # undo split_heads
        return self.W_o(concat)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm block: x + MHA(LN_1(x)), then x + FFN(LN_2(x))."""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """x: (B, T, d). Returns (B, T, d). mask goes to the attention sublayer."""
        attn_update = self.drop(self.attn(self.ln1(x), mask))
        x = x + attn_update
        ffn_update = self.ffn(self.ln2(x))
        return x + ffn_update


class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        max_len=256,
        dropout=0.1,
        causal=False,
    ):
        super().__init__()
        self.causal = causal
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        """idx: (B, T) integer tokens. Returns the logits (B, T, vocab_size)."""
        T = idx.size(1)
        x = self.pos(self.embed(idx))  # (B, T, d)
        mask = None
        if self.causal:
            mask = torch.tril(torch.ones(T, T, device=idx.device))  # M[t, s] = [s <= t]
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln_f(x))  # (B, T, vocab_size)


@torch.no_grad()
def generate(model, idx, max_new_tokens, block_size, temperature=1.0):
    """Sample max_new_tokens tokens after idx (shape (B, T)). Returns (B, T + max_new_tokens)."""
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        context = idx[:, -block_size:]  # at most block_size tokens
        logits = model(context)[:, -1, :]  # the last position only: (B, V)
        probs = F.softmax(logits / temperature, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
        idx = torch.cat([idx, next_id], dim=1)
    model.train(was_training)
    return idx
