"""Long-context attention variants from notebook 08.

The module has small, readable versions of:

* RoPE scaling for a longer context: PI, NTK-aware, and YaRN (``rope_inv_freq``).
* Sliding-window attention with attention sinks (``window_sink_mask``).
* GQA (``gqa_attention``) and MLA with matrix absorption (``MLA``).
* The DSA lightning indexer and top-k selection (DeepSeek-V3.2).
* The token-level compressor, CSA, and HCA of DeepSeek-V4 (``compress_kv``,
  ``SharedKVAttention``).
* A cost model: ``kv_bytes_per_token(variant, config)`` and
  ``attention_flops_per_token(variant, config, context_len)``. Notebook 18
  imports them for its memory budget.

The DeepSeek-V4 parts follow Section 2.3 of the DeepSeek-V4 report
(arXiv 2606.19348) and its reference code (``inference/model.py`` in the
``deepseek-ai/DeepSeek-V4-Pro`` repository). The simplifications are listed in
the docstring of ``SharedKVAttention``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. RoPE and RoPE scaling
# ---------------------------------------------------------------------------


def rope_inv_freq(
    dim,
    base=10000.0,
    method="none",
    scale=1.0,
    original_len=None,
    beta_fast=32.0,
    beta_slow=1.0,
):
    """Return (inv_freq, attention_factor) for RoPE on ``dim`` dimensions.

    method: "none", "pi" (Chen et al. 2023), "ntk" (NTK-aware, YaRN paper
    Eq. 19), or "yarn" (NTK-by-parts + attention scaling, YaRN paper Eq. 13-15).
    scale is s = L'/L. original_len is L, the training context (YaRN only).
    attention_factor multiplies cos and sin, so the logits scale by its square.
    """
    even_dims = torch.arange(0, dim, 2, dtype=torch.float64)  # 2i for each pair i
    inv_freq = base ** (-even_dims / dim)  # theta_i
    if method == "none" or scale <= 1:
        return inv_freq.float(), 1.0
    if method == "pi":
        return (inv_freq / scale).float(), 1.0
    if method == "ntk":
        new_base = base * scale ** (dim / (dim - 2))
        return (new_base ** (-even_dims / dim)).float(), 1.0
    if method == "yarn":

        def correction_dim(n_turns):
            """The pair index whose wavelength fits n_turns times into L."""
            log_ratio = math.log(original_len / (n_turns * 2 * math.pi))
            return dim * log_ratio / (2 * math.log(base))

        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
        pair_index = torch.arange(dim // 2, dtype=torch.float64)
        ramp = ((pair_index - low) / max(high - low, 1e-3)).clamp(0, 1)
        # ramp = 1: interpolate (slow pairs). ramp = 0: keep (fast pairs).
        interpolated = inv_freq / scale
        inv_freq = interpolated * ramp + inv_freq * (1 - ramp)
        return inv_freq.float(), 0.1 * math.log(scale) + 1.0
    raise ValueError(f"unknown method {method!r}")


def apply_rope(x, pos, inv_freq, attention_factor=1.0):
    """Rotate the pairs (2i, 2i+1) of the last dimension of x by pos * inv_freq[i].

    x: (..., T, dim). pos: (T,) positions. The pairs use the layout of notebook 01.
    """
    angles = pos.to(torch.float32)[:, None] * inv_freq[None, :].to(
        x.device
    )  # (T, dim/2)
    cos = angles.cos() * attention_factor
    sin = angles.sin() * attention_factor
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    # interleave again: (..., T, dim/2, 2) -> (..., T, dim)
    return torch.stack([rotated_even, rotated_odd], dim=-1).flatten(-2)


# ---------------------------------------------------------------------------
# 2. Masks, attention with a sink, GQA
# ---------------------------------------------------------------------------


def window_sink_mask(T, window, n_sink=0, device=None):
    """Bool (T, T) mask. True means that query t can read key s.

    Key s is allowed if s <= t and (t - s < window or s < n_sink).
    """
    t = torch.arange(T, device=device)[:, None]
    s = torch.arange(T, device=device)[None, :]
    return (s <= t) & ((t - s < window) | (s < n_sink))


def attention(q, k, v, mask=None, sink=None, scale=None):
    """Softmax attention with an optional learned sink logit per head.

    q: (B, h, T, d). k, v: (B, h or 1, S, d) (a key head count of 1 broadcasts).
    mask: bool, broadcastable to (B, h, T, S), True = allowed.
    sink: (h,) logits z'. exp(z') is added to the softmax denominator
    (DeepSeek-V4 Eq. 27), so the weights of a row can sum to less than 1.
    Returns (output (B, h, T, d_v), weights (B, h, T, S)).
    """
    if scale is None:
        scale = q.size(-1) ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    if sink is None:
        weights = torch.softmax(scores, dim=-1)
    else:
        # The sink is one extra "key" per head. Its weight goes nowhere, so it is
        # removed after the softmax.
        batch, n_heads, n_queries, _ = scores.shape
        sink_logits = sink.view(1, -1, 1, 1).expand(batch, n_heads, n_queries, 1)
        with_sink = torch.cat([scores, sink_logits.to(scores.dtype)], dim=-1)
        weights = torch.softmax(with_sink, dim=-1)[..., :-1]
    weights = torch.nan_to_num(weights)  # a row with no allowed key gives 0, not NaN
    return weights @ v, weights


def gqa_attention(q, k, v, mask=None):
    """Grouped-query attention. q: (B, h, T, d). k, v: (B, h_kv, S, d), h % h_kv == 0.

    Query head j uses key/value head j // (h / h_kv).
    """
    group_size = q.size(1) // k.size(1)  # query heads per key-value head
    k = k.repeat_interleave(group_size, dim=1)
    v = v.repeat_interleave(group_size, dim=1)
    output, _ = attention(q, k, v, mask)
    return output


class GQA(nn.Module):
    """MHA (n_kv_heads = n_heads), GQA, or MQA (n_kv_heads = 1)."""

    def __init__(self, d_model, n_heads, n_kv_heads, head_dim=None):
        super().__init__()
        self.h, self.hk = n_heads, n_kv_heads
        self.dh = head_dim or d_model // n_heads
        self.wq = nn.Linear(d_model, n_heads * self.dh, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.dh, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.dh, bias=False)
        self.wo = nn.Linear(n_heads * self.dh, d_model, bias=False)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.wk(x).view(B, T, self.hk, self.dh).transpose(1, 2)
        v = self.wv(x).view(B, T, self.hk, self.dh).transpose(1, 2)
        if mask is None:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        heads = gqa_attention(q, k, v, mask)  # (B, h, T, d_h)
        return self.wo(heads.transpose(1, 2).reshape(B, T, -1))

    def kv_entries(self, T):
        """Number of cached scalars for T tokens (keys and values)."""
        return 2 * self.hk * self.dh * T


# ---------------------------------------------------------------------------
# 3. MLA (DeepSeek-V2 Section 2.1)
# ---------------------------------------------------------------------------


class MLA(nn.Module):
    """Multi-head latent attention with decoupled RoPE (DeepSeek-V2 Eq. 9-19).

    The cache for each token is the latent c_kv (kv_rank) and one shared RoPE key
    k_rope (rope_dim). The query is not low-rank here (V2 also compresses it).
    """

    def __init__(
        self, d_model, n_heads, head_dim, kv_rank, rope_dim, rope_base=10000.0
    ):
        super().__init__()
        self.h, self.dh, self.r, self.dr = n_heads, head_dim, kv_rank, rope_dim
        self.w_dkv = nn.Linear(d_model, kv_rank, bias=False)  # W^DKV
        self.w_uk = nn.Linear(kv_rank, n_heads * head_dim, bias=False)  # W^UK
        self.w_uv = nn.Linear(kv_rank, n_heads * head_dim, bias=False)  # W^UV
        self.w_kr = nn.Linear(d_model, rope_dim, bias=False)  # W^KR (shared over heads)
        self.w_q = nn.Linear(d_model, n_heads * head_dim, bias=False)  # W^Q (content)
        self.w_qr = nn.Linear(d_model, n_heads * rope_dim, bias=False)  # W^QR
        self.w_o = nn.Linear(n_heads * head_dim, d_model, bias=False)  # W^O
        self.register_buffer(
            "inv_freq", rope_inv_freq(rope_dim, rope_base)[0], persistent=False
        )
        self.scale = (head_dim + rope_dim) ** -0.5

    def cache(self, x, pos):
        """x: (B, S, d). Returns (c_kv (B, S, r), k_rope (B, S, d_r)), the KV cache."""
        return self.w_dkv(x), apply_rope(self.w_kr(x), pos, self.inv_freq)

    def queries(self, x, pos):
        """Returns q_c (B, h, T, d_h) and q_r (B, h, T, d_r) with RoPE."""
        B, T, _ = x.shape
        q_c = self.w_q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        q_r = self.w_qr(x).view(B, T, self.h, self.dr).transpose(1, 2)
        return q_c, apply_rope(q_r, pos, self.inv_freq)


def mla_naive(m: MLA, x, pos, c_kv, k_rope, mask=None):
    """MLA as in training: up-project every cached latent to full keys and values."""
    B, T, _ = x.shape
    S = c_kv.size(1)
    q_c, q_r = m.queries(x, pos)
    k_c = m.w_uk(c_kv).view(B, S, m.h, m.dh).transpose(1, 2)
    v = m.w_uv(c_kv).view(B, S, m.h, m.dh).transpose(1, 2)
    k_r = k_rope[:, None].expand(B, m.h, S, m.dr)  # one RoPE key for all heads
    q = torch.cat([q_c, q_r], -1)
    k = torch.cat([k_c, k_r], -1)
    heads, _ = attention(q, k, v, mask, scale=m.scale)  # (B, h, T, d_h)
    return m.w_o(heads.transpose(1, 2).reshape(B, T, -1))


def mla_absorbed(m: MLA, x, pos, c_kv, k_rope, mask=None):
    """MLA as in inference: W^UK goes into the query, W^UV goes into the output.

    The attention reads only the cache (c_kv, k_rope). It never makes full keys.
    """
    B, T, _ = x.shape
    q_c, q_r = m.queries(x, pos)
    W_uk = m.w_uk.weight.view(m.h, m.dh, m.r)  # k_c[head] = c @ W_uk[head].T
    W_uv = m.w_uv.weight.view(m.h, m.dh, m.r)
    latents = c_kv[:, None]  # (B, 1, S, r): one entry for all heads
    rope_keys = k_rope[:, None]  # (B, 1, S, d_r)
    q_latent = torch.einsum("bhtd,hdr->bhtr", q_c, W_uk)  # (B, h, T, r)
    content_scores = q_latent @ latents.transpose(-2, -1)
    rope_scores = q_r @ rope_keys.transpose(-2, -1)
    scores = (content_scores + rope_scores) * m.scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    out_latent = torch.softmax(scores, -1) @ latents  # (B, h, T, r)
    heads = torch.einsum("bhtr,hdr->bhtd", out_latent, W_uv)  # (B, h, T, d_h)
    return m.w_o(heads.transpose(1, 2).reshape(B, T, -1))


# ---------------------------------------------------------------------------
# 4. DSA lightning indexer (DeepSeek-V3.2 Eq. 1-2) and the V4 compressor
# ---------------------------------------------------------------------------


def lightning_index_scores(q_idx, w_idx, k_idx):
    """I[t, s] = sum_j w[t, j] * ReLU(q[t, j] . k[s]).

    q_idx: (B, T, H_I, d_I). w_idx: (B, T, H_I). k_idx: (B, S, d_I). Returns (B, T, S).
    """
    dots = torch.einsum("bthd,bsd->bths", q_idx, k_idx)
    return (w_idx[..., None] * dots.relu()).sum(dim=2)


def topk_select(scores, k, allowed):
    """Bool mask of the top-k allowed entries in each row. scores, allowed: (B, T, S).

    A row with fewer than k allowed entries selects all of them.
    """
    masked_scores = scores.masked_fill(~allowed, float("-inf"))
    k = min(k, masked_scores.size(-1))
    top_indices = masked_scores.topk(k, dim=-1).indices
    selected = torch.zeros_like(allowed).scatter_(-1, top_indices, True)
    # A row with fewer than k allowed entries also picks some -inf entries. Drop them.
    return selected & allowed


def compress_kv(C, Z, B, m, Cb=None, Zb=None, Bb=None):
    """Token-level compressor of DeepSeek-V4 (Eq. 11-12 for CSA, Eq. 22-23 for HCA).

    C, Z: (batch, n, c) entries and compression weights. B: (m, c) positional bias.
    Without Cb (HCA): entry i = sum over block i of softmax_rows(Z + B) * C.
    With Cb, Zb, Bb (CSA, overlapped): entry i also uses the b-series of block i-1,
    and the softmax runs over all 2m rows. For i = 0, the b part is padded with
    Z = -inf and C = 0. Returns (batch, n // m, c). A partial last block is dropped.
    """
    n_blocks = C.size(1) // m
    C_a = _to_blocks(C, m, n_blocks)  # (batch, n_blocks, m, c)
    Z_a = _to_blocks(Z, m, n_blocks) + B
    if Cb is None:
        return _weighted_block_sum(Z_a, C_a)
    C_b_prev = _shift_one_block(_to_blocks(Cb, m, n_blocks), fill=0.0)
    Z_b_prev = _shift_one_block(_to_blocks(Zb, m, n_blocks) + Bb, fill=float("-inf"))
    Z_both = torch.cat([Z_a, Z_b_prev], dim=2)  # (batch, n_blocks, 2m, c)
    C_both = torch.cat([C_a, C_b_prev], dim=2)
    return _weighted_block_sum(Z_both, C_both)


def _to_blocks(x, m, n_blocks):
    """(batch, n, c) -> (batch, n_blocks, m, c). Drops a partial last block."""
    batch, _, c = x.shape
    return x[:, : n_blocks * m].view(batch, n_blocks, m, c)


def _shift_one_block(blocks, fill):
    """Block i of the result is block i - 1 of ``blocks``. Block 0 is ``fill``."""
    padding = torch.full_like(blocks[:, :1], fill)
    return torch.cat([padding, blocks[:, :-1]], dim=1)


def _weighted_block_sum(Z, C):
    """Softmax of Z over the rows of each block (dim 2), per channel, then sum of C."""
    return (torch.softmax(Z, dim=2) * C).sum(dim=2)


class Compressor(nn.Module):
    """Learned gated pooling of m tokens into one entry (Eq. 9-12 or 20-23), then RMSNorm."""

    def __init__(self, d_model, c, m, overlap):
        super().__init__()
        self.m, self.overlap, self.c = m, overlap, c
        n_series = 2 if overlap else 1  # CSA has the two series a and b
        self.wkv = nn.Linear(d_model, n_series * c, bias=False)  # the entries C
        self.wgate = nn.Linear(d_model, n_series * c, bias=False)  # the weights Z
        self.ape = nn.Parameter(torch.zeros(m, n_series * c))  # the biases B
        self.norm = nn.RMSNorm(c)

    def forward(self, x):
        C = self.wkv(x)
        Z = self.wgate(x)
        if not self.overlap:
            compressed = compress_kv(C, Z, self.ape, self.m)
        else:
            c = self.c  # the first c channels are series a, the last c are series b
            compressed = compress_kv(
                C[..., :c],
                Z[..., :c],
                self.ape[:, :c],
                self.m,
                Cb=C[..., c:],
                Zb=Z[..., c:],
                Bb=self.ape[:, c:],
            )
        return self.norm(compressed)


def compressed_causal_mask(T, m, device=None):
    """Bool (T, T // m): query t can read compressed block i if the block ends at or before t."""
    t = torch.arange(T, device=device)[:, None]
    block = torch.arange(T // m, device=device)[None, :]
    n_finished_blocks = (t + 1) // m  # blocks that end at or before t
    return block < n_finished_blocks


class SharedKVAttention(nn.Module):
    """Shared-KV multi-query attention with the long-context options of DeepSeek V3.2 and V4.

    One entry per token (or per compressed block) is both the key and the value of
    all query heads. This is the form that MLA takes after absorption (V3.2 uses DSA
    in this "MQA mode" of MLA), and the form of CSA and HCA in V4.

    mode:
      "dense"  every earlier token (MQA over shared entries).
      "swa"    only the last ``window`` tokens.
      "dsa"    a lightning indexer picks the top-k earlier tokens (V3.2).
      "csa"    compress m tokens (overlapped), indexer top-k over the blocks, plus the window (V4).
      "hca"    compress m' tokens (not overlapped), dense over the blocks, plus the window (V4).

    Simplifications compared with V4: no RoPE (the needle task of notebook 08 needs no
    positions), no low-rank query, no grouped output projection, no FP8/FP4 storage,
    and the indexer query comes from x, not from the shared query latent.
    The parts that are kept: Eq. 11-12 and 22-23 compression with learned positional
    biases, RMSNorm on queries and entries, the ReLU-weighted lightning indexer, top-k,
    the sliding-window branch, and the learned attention sink.
    """

    def __init__(
        self,
        d_model,
        n_heads,
        head_dim,
        mode="dense",
        window=16,
        ratio=4,
        topk=8,
        index_heads=4,
        index_dim=16,
        sink=True,
    ):
        super().__init__()
        self.mode, self.h, self.c = mode, n_heads, head_dim
        self.window, self.ratio, self.topk = window, ratio, topk
        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wkv = nn.Linear(d_model, head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(head_dim)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.sink = nn.Parameter(torch.zeros(n_heads)) if sink else None
        self.sparse = True  # False = dense warm-up of the indexer (V3.2 Section 2.1.1)
        self.index_loss = None
        if mode in ("csa", "hca"):
            self.compressor = Compressor(
                d_model, head_dim, ratio, overlap=(mode == "csa")
            )
        if mode in ("dsa", "csa"):
            self.iq = nn.Linear(d_model, index_heads * index_dim, bias=False)
            self.iw = nn.Linear(d_model, index_heads, bias=False)
            self.index_heads, self.index_dim = index_heads, index_dim
            if mode == "csa":
                self.icomp = Compressor(d_model, index_dim, ratio, overlap=True)
            else:
                self.ik = nn.Linear(d_model, index_dim, bias=False)

    def _index(self, x):
        """Index scores (B, T, S) over the candidate entries. The input is detached."""
        x = x.detach()  # the indexer learns only from its own KL loss
        B, T, _ = x.shape
        index_queries = self.iq(x).view(B, T, self.index_heads, self.index_dim)
        head_weights = self.iw(x) * (self.index_dim**-0.5 * self.index_heads**-0.5)
        # CSA: one index key per compressed block. DSA: one index key per token.
        index_keys = self.icomp(x) if self.mode == "csa" else self.ik(x)
        return lightning_index_scores(index_queries, head_weights, index_keys)

    def _select(self, x, allowed):
        """Index scores and the selection mask over the candidates in ``allowed``."""
        scores = self._index(x)
        # The dense warm-up (sparse = False) reads every allowed entry.
        selected = topk_select(scores, self.topk, allowed) if self.sparse else allowed
        return scores, selected

    def forward(self, x):
        B, T, _ = x.shape
        device = x.device
        q = self.wq(x).view(B, T, self.h, self.c).transpose(1, 2)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)  # per-head RMSNorm
        token_entries = self.kv_norm(self.wkv(x))  # (B, T, c)
        causal = torch.ones(T, T, dtype=torch.bool, device=device).tril()

        # Each part of the cache is a list of entries and a (B or 1, T, S_part) mask.
        entry_parts = [token_entries]
        mask_parts = []
        # The part that the indexer selects from: (start, end, scores, selected).
        indexed_part = None
        if self.mode == "dense":
            mask_parts.append(causal)
        elif self.mode in ("swa", "csa", "hca"):
            mask_parts.append(window_sink_mask(T, self.window, 0, device))
        elif self.mode == "dsa":
            scores, selected = self._select(x, causal.expand(B, T, T))
            mask_parts.append(selected)
            indexed_part = (0, T, scores, selected)
        if self.mode in ("csa", "hca"):
            blocks = self.compressor(x)  # (B, T // m, c)
            block_mask = compressed_causal_mask(T, self.ratio, device).expand(B, T, -1)
            if self.mode == "csa":
                scores, block_mask = self._select(x, block_mask)
                indexed_part = (T, T + blocks.size(1), scores, block_mask)
            entry_parts.append(blocks)
            mask_parts.append(block_mask)

        entries = torch.cat(entry_parts, dim=1)[:, None]  # (B, 1, S, c): all heads
        full_masks = [part.expand(B, T, -1) for part in mask_parts]
        mask = torch.cat(full_masks, dim=-1)[:, None]  # (B, 1, T, S)
        output, weights = attention(
            q, entries, entries, mask, self.sink, scale=self.c**-0.5
        )

        self.index_loss = None
        if indexed_part is not None and self.training:
            self.index_loss = _index_kl_loss(weights, *indexed_part)
        self.last_entries_read = mask.sum(-1).float().mean().item()  # per query
        self.entries_read_per_query = mask[:, 0].sum(-1).float().mean(0)  # (T,)
        # (B, T, S_part) or None
        self.last_selection = indexed_part[3] if indexed_part is not None else None
        return self.wo(output.transpose(1, 2).reshape(B, T, -1))


def _index_kl_loss(weights, start, end, scores, selected):
    """KL(target || indexer) on the selected entries (DeepSeek-V3.2 Eq. 3 and Eq. 4).

    weights: (B, h, T, S) attention of the main model. The target is its part
    [start, end), summed over the heads and L1-normalized. scores, selected:
    (B, T, end - start), the index scores and the selection mask.
    """
    target = weights[..., start:end].detach().sum(1)  # sum over heads: (B, T, S_part)
    target = target / target.sum(-1, keepdim=True).clamp_min(1e-9)
    log_index = torch.log_softmax(scores.masked_fill(~selected, float("-inf")), -1)
    log_target = torch.log(target.clamp_min(1e-9))
    kl_terms = (target * (log_target - log_index)).masked_fill(~selected, 0)
    return kl_terms.sum(-1).mean()


# ---------------------------------------------------------------------------
# 5. Cost model: KV bytes per token and attention FLOPs per token
# ---------------------------------------------------------------------------


@dataclass
class AttnConfig:
    """The attention shape of one model. Only the fields that a variant uses matter."""

    name: str = "custom"
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8  # MHA: n_heads. MQA: 1.
    head_dim: int = 128  # MHA/GQA head size. V4: the shared entry size c.
    kv_rank: int = 512  # MLA latent size d_c
    rope_dim: int = 64  # MLA decoupled RoPE key. V4: the RoPE part of c.
    index_heads: int = 64
    index_dim: int = 128
    topk: int = 2048
    window: int = 128
    csa_ratio: int = 4
    hca_ratio: int = 128
    bytes_kv: float = 2.0  # bytes per cached element (2 = BF16, 1 = FP8)
    bytes_rope: float | None = None  # bytes for the RoPE part if it differs (V4: BF16)
    bytes_index: float = 1.0  # bytes per indexer-key element (FP8 = 1, FP4 = 0.5)
    # for "hybrid": one of "csa", "hca", "swa" per layer
    layer_types: tuple = field(default_factory=tuple)


def _entry_bytes(cfg: AttnConfig, width: int, rope: int) -> float:
    """Bytes of one cached entry of ``width`` numbers, of which ``rope`` are RoPE."""
    rope_bytes = cfg.bytes_rope if cfg.bytes_rope is not None else cfg.bytes_kv
    return (width - rope) * cfg.bytes_kv + rope * rope_bytes


def kv_bytes_per_token(
    variant: str, cfg: AttnConfig, context_len: int | None = None
) -> float:
    """KV-cache bytes per token of context, summed over all layers.

    variant: "mha", "gqa", "mqa", "shared" (one entry of head_dim that is both key and
    value, as in absorbed MLA or V4), "mla", "dsa" (MLA + indexer keys, V3.2),
    "swa", "csa", "hca" (all layers of one kind), or "hybrid" (cfg.layer_types).
    For the window parts the cost per token depends on the context length. With
    context_len=None the function returns the limit for a very long context, where
    a fixed window costs 0 per token. Scales of quantized formats are not counted.
    """
    T = context_len

    def window_part():
        """The fixed window, shared out over the T tokens of the context."""
        if T is None:
            return 0.0
        return min(T, cfg.window) * _entry_bytes(cfg, cfg.head_dim, cfg.rope_dim) / T

    def per_layer(kind: str) -> float:
        if kind == "mha":
            return 2 * cfg.n_heads * cfg.head_dim * cfg.bytes_kv
        if kind == "gqa":
            return 2 * cfg.n_kv_heads * cfg.head_dim * cfg.bytes_kv
        if kind == "mqa":
            return 2 * cfg.head_dim * cfg.bytes_kv
        if kind == "shared":
            return _entry_bytes(cfg, cfg.head_dim, cfg.rope_dim)
        if kind == "mla":
            return _entry_bytes(cfg, cfg.kv_rank + cfg.rope_dim, cfg.rope_dim)
        if kind == "dsa":
            return (
                _entry_bytes(cfg, cfg.kv_rank + cfg.rope_dim, cfg.rope_dim)
                + cfg.index_dim * cfg.bytes_index
            )
        main_entry = _entry_bytes(cfg, cfg.head_dim, cfg.rope_dim)
        if kind == "swa":
            return window_part()
        if kind == "csa":
            index_key = cfg.index_dim * cfg.bytes_index
            return window_part() + (main_entry + index_key) / cfg.csa_ratio
        if kind == "hca":
            return window_part() + main_entry / cfg.hca_ratio
        raise ValueError(f"unknown variant {kind!r}")

    if variant == "hybrid":
        return sum(per_layer(kind) for kind in cfg.layer_types)
    return cfg.n_layers * per_layer(variant)


def attention_flops_per_token(variant: str, cfg: AttnConfig, context_len: int) -> float:
    """FLOPs of the attention core for ONE new token at a context of context_len tokens.

    Counts the score and value products (2 FLOPs per multiply-add) and the indexer
    scores. It does not count the projections (W_Q, W_O, ...), which do not grow
    with the context. MLA and DSA use the absorbed (MQA) form, as at inference.
    """
    T = context_len

    def per_layer(kind: str) -> float:
        n_heads = cfg.n_heads
        # One entry per read: a score of width key_dim and a value of width value_dim.
        mla_key_dim = cfg.kv_rank + cfg.rope_dim
        mla_value_dim = cfg.kv_rank
        if kind in ("mha", "gqa", "mqa", "shared"):
            return 2 * n_heads * T * 2 * cfg.head_dim
        if kind == "mla":
            return 2 * n_heads * T * (mla_key_dim + mla_value_dim)
        if kind == "dsa":
            n_read = min(T, cfg.topk)
            core = 2 * n_heads * n_read * (mla_key_dim + mla_value_dim)
            indexer = 2 * cfg.index_heads * cfg.index_dim * T
            return core + indexer
        n_window = min(T, cfg.window)
        entry_dim = cfg.head_dim
        if kind == "swa":
            return 2 * n_heads * n_window * 2 * entry_dim
        if kind == "csa":
            n_blocks = T // cfg.csa_ratio
            n_read = n_window + min(n_blocks, cfg.topk)
            core = 2 * n_heads * n_read * 2 * entry_dim
            indexer = 2 * cfg.index_heads * cfg.index_dim * n_blocks
            return core + indexer
        if kind == "hca":
            n_read = n_window + T // cfg.hca_ratio
            return 2 * n_heads * n_read * 2 * entry_dim
        raise ValueError(f"unknown variant {kind!r}")

    if variant == "hybrid":
        return sum(per_layer(kind) for kind in cfg.layer_types)
    return cfg.n_layers * per_layer(variant)


# Real configurations. Sources: the config.json files on the Hugging Face Hub
# (deepseek-ai/DeepSeek-V3.2-Exp, deepseek-ai/DeepSeek-V4-Pro, deepseek-ai/DeepSeek-V4-Flash,
# HuggingFaceTB/SmolLM2-135M) and the DeepSeek-V4 report, Sections 2.3.4 and 4.2.1.
# V3.2: the reference code stores the latent and the indexer keys in FP8 and the RoPE key in BF16.
# V4: FP8 for the non-RoPE part of each entry, BF16 for the 64 RoPE dimensions, FP4 indexer keys.
SMOLLM2_135M = AttnConfig(
    "SmolLM2-135M", n_layers=30, n_heads=9, n_kv_heads=3, head_dim=64, bytes_kv=2
)
DEEPSEEK_V32 = AttnConfig(
    "DeepSeek-V3.2",
    n_layers=61,
    n_heads=128,
    kv_rank=512,
    rope_dim=64,
    index_heads=64,
    index_dim=128,
    topk=2048,
    bytes_kv=1,
    bytes_rope=2,
    bytes_index=1,
)
# V4-Pro: 2 HCA layers, then CSA/HCA alternating, the last one CSA (61 layers).
_V4_PRO_TYPES = ("hca", "hca") + ("csa", "hca") * 29 + ("csa",)
# V4-Flash: 2 pure sliding-window layers, then CSA/HCA alternating (43 layers).
_V4_FLASH_TYPES = ("swa", "swa") + ("csa", "hca") * 20 + ("csa",)
DEEPSEEK_V4_PRO = AttnConfig(
    "DeepSeek-V4-Pro",
    n_layers=61,
    n_heads=128,
    head_dim=512,
    rope_dim=64,
    index_heads=64,
    index_dim=128,
    topk=1024,
    window=128,
    csa_ratio=4,
    hca_ratio=128,
    bytes_kv=1,
    bytes_rope=2,
    bytes_index=0.5,
    layer_types=_V4_PRO_TYPES,
)
DEEPSEEK_V4_FLASH = replace(
    DEEPSEEK_V4_PRO,
    name="DeepSeek-V4-Flash",
    n_layers=43,
    n_heads=64,
    topk=512,
    layer_types=_V4_FLASH_TYPES,
)
# The baseline of the V4 report, Section 2.3.4: "BF16 GQA8 with a head dimension of 128".
# The report does not give its layer count. 61 layers is our choice, to match V4-Pro.
GQA8_BASELINE = AttnConfig(
    "BF16 GQA8 (61 layers)",
    n_layers=61,
    n_heads=64,
    n_kv_heads=8,
    head_dim=128,
    bytes_kv=2,
)


# ---------------------------------------------------------------------------
# 6. A synthetic needle-in-a-haystack task (notebook 08, Section 9)
# ---------------------------------------------------------------------------
# A sequence has T positions. Some positions hold a pair (key token, value token).
# The other positions hold a filler. The last position holds one of the keys again,
# with a "?" marker. The model must output the value of that key.

NEEDLE_KEYS = 128  # key ids 1..127 (0 = filler)
NEEDLE_VALUES = 16  # values 0..15
_QUERY_MARK = NEEDLE_VALUES  # the "?" in the value stream of the last position
_NO_VALUE = NEEDLE_VALUES + 1  # the value stream of a filler position


def needle_batch(B, T, n_lo, n_hi, generator=None):
    """Returns (keys, vals, target, needle_pos). keys, vals: (B, T) long. target, needle_pos: (B,).

    Each row has n pairs, with n uniform in [n_lo, n_hi], at random positions 0..T-2,
    with distinct keys. vals uses NEEDLE_VALUES for "?" and NEEDLE_VALUES + 1 for "no value".
    """
    n_pairs = torch.randint(n_lo, n_hi + 1, (B, 1), generator=generator)
    # Each row draws n_hi candidate pairs. Only the first n_pairs are real.
    is_real = torch.arange(n_hi)[None] < n_pairs  # (B, n_hi)
    # A random permutation gives distinct positions and distinct keys.
    pair_pos = torch.rand(B, T - 1, generator=generator).argsort(-1)[:, :n_hi]
    random_keys = torch.rand(B, NEEDLE_KEYS - 1, generator=generator)
    pair_keys = random_keys.argsort(-1)[:, :n_hi] + 1  # 0 is the filler
    pair_vals = torch.randint(0, NEEDLE_VALUES, (B, n_hi), generator=generator)

    keys = torch.zeros(B, T, dtype=torch.long)
    vals = torch.full((B, T), _NO_VALUE)
    keys.scatter_(1, pair_pos, torch.where(is_real, pair_keys, 0))
    vals.scatter_(1, pair_pos, torch.where(is_real, pair_vals, _NO_VALUE))

    # The pair that the query asks for: one of the real pairs of the row.
    asked = (torch.rand(B, 1, generator=generator) * n_pairs).long()
    keys[:, -1] = pair_keys.gather(1, asked)[:, 0]
    vals[:, -1] = _QUERY_MARK
    target = pair_vals.gather(1, asked)[:, 0]
    needle_pos = pair_pos.gather(1, asked)[:, 0]
    return keys, vals, target, needle_pos


class NeedleNet(nn.Module):
    """Embeddings -> one pre-norm block (SharedKVAttention + MLP) -> a head on the last position."""

    def __init__(self, mode, d_model=64, n_heads=4, head_dim=32, **attn_kw):
        super().__init__()
        self.ek = nn.Embedding(NEEDLE_KEYS, d_model)
        self.ev = nn.Embedding(NEEDLE_VALUES + 2, d_model)
        self.attn = SharedKVAttention(d_model, n_heads, head_dim, mode=mode, **attn_kw)
        self.n1, self.n2 = nn.RMSNorm(d_model), nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )
        self.head = nn.Linear(d_model, NEEDLE_VALUES)

    def forward(self, keys, vals):
        x = self.ek(keys) + self.ev(vals)
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return self.head(x[:, -1])


def train_needle(
    mode,
    T=64,
    max_pairs=16,
    steps=800,
    batch_size=32,
    lr=3e-3,
    seed=0,
    dense_warmup=0.2,
    device="cpu",
    **attn_kw,
):
    """Train a NeedleNet. For "dsa" and "csa", the first dense_warmup of the steps uses
    dense attention, so the indexer can learn from the full attention (V3.2 Section 2.1.1).
    The indexer loss (KL to the attention of the main model) is added to the task loss.
    Its input is detached, so it trains only the indexer. Returns (net, seconds).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = NeedleNet(mode, **attn_kw).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=steps, pct_start=0.1
    )
    first_sparse_step = int(dense_warmup * steps)
    start_time = time.time()
    net.train()
    for step in range(steps):
        net.attn.sparse = step >= first_sparse_step
        keys, vals, target, _ = needle_batch(batch_size, T, 1, max_pairs, generator)
        logits = net(keys.to(device), vals.to(device))
        loss = F.cross_entropy(logits, target.to(device))
        if net.attn.index_loss is not None:
            loss = loss + net.attn.index_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    net.eval()
    net.attn.sparse = True
    return net, time.time() - start_time


@torch.no_grad()
def eval_needle(net, T=64, n_pairs=16, batch_size=512, seed=1):
    """Accuracy on a fixed test set, split by needle distance, and the indexer recall.

    near / far: the needle is inside / outside the sliding window of the layer.
    recall: the fraction of queries whose top-k selection holds the needle (dsa, csa only).
    """
    generator = torch.Generator().manual_seed(seed)
    device = next(net.parameters()).device
    batch = needle_batch(batch_size, T, n_pairs, n_pairs, generator)
    keys, vals, target, needle_pos = (tensor.to(device) for tensor in batch)
    correct = (net(keys, vals).argmax(-1) == target).float()
    attn = net.attn
    distance = (T - 1) - needle_pos
    if attn.mode in ("swa", "csa", "hca"):
        near = distance < attn.window
    else:
        near = torch.ones_like(correct, dtype=torch.bool)  # no window: all are near
    result = {
        "acc": correct.mean().item(),
        "acc_near": _mean_or_nan(correct[near]),
        "acc_far": _mean_or_nan(correct[~near]),
        "read": attn.entries_read_per_query[-1].item(),
        "recall": float("nan"),
    }
    if attn.last_selection is not None:
        selection = attn.last_selection[:, -1]  # (B, S_part) for the last query
        # DSA selects tokens. CSA selects blocks, so look for the block of the needle.
        needle_entry = needle_pos if attn.mode == "dsa" else needle_pos // attn.ratio
        n_entries = selection.size(-1)
        exists = needle_entry < n_entries  # a needle in the partial block has no entry
        safe_index = needle_entry.clamp_max(n_entries - 1)[:, None]
        found = selection.gather(1, safe_index)[:, 0] & exists
        result["recall"] = found.float().mean().item()
    return result


def _mean_or_nan(values):
    return values.mean().item() if values.numel() > 0 else float("nan")
