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
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. RoPE and RoPE scaling
# ---------------------------------------------------------------------------


def rope_inv_freq(dim, base=10000.0, method="none", scale=1.0, original_len=None,
                  beta_fast=32.0, beta_slow=1.0):
    """Return (inv_freq, attention_factor) for RoPE on ``dim`` dimensions.

    method: "none", "pi" (Chen et al. 2023), "ntk" (NTK-aware, YaRN paper
    Eq. 19), or "yarn" (NTK-by-parts + attention scaling, YaRN paper Eq. 13-15).
    scale is s = L'/L. original_len is L, the training context (YaRN only).
    attention_factor multiplies cos and sin, so the logits scale by its square.
    """
    i = torch.arange(0, dim, 2, dtype=torch.float64)
    inv = base ** (-i / dim)
    if method == "none" or scale <= 1:
        return inv.float(), 1.0
    if method == "pi":
        return (inv / scale).float(), 1.0
    if method == "ntk":
        new_base = base * scale ** (dim / (dim - 2))
        return (new_base ** (-i / dim)).float(), 1.0
    if method == "yarn":
        def correction_dim(n_rot):           # the pair index whose wavelength fits n_rot times in L
            return dim * math.log(original_len / (n_rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float64) - low) / max(high - low, 1e-3)).clamp(0, 1)
        inv = (inv / scale) * ramp + inv * (1 - ramp)    # ramp = 1: interpolate, ramp = 0: keep
        return inv.float(), 0.1 * math.log(scale) + 1.0
    raise ValueError(f"unknown method {method!r}")


def apply_rope(x, pos, inv_freq, attention_factor=1.0):
    """Rotate the pairs (2i, 2i+1) of the last dimension of x by pos * inv_freq[i].

    x: (..., T, dim). pos: (T,) positions. The pairs use the layout of notebook 01.
    """
    ang = pos.to(torch.float32)[:, None] * inv_freq[None, :].to(x.device)
    cos, sin = ang.cos() * attention_factor, ang.sin() * attention_factor
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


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
    scale = scale if scale is not None else q.size(-1) ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    if sink is None:
        w = torch.softmax(scores, dim=-1)
    else:
        z = sink.view(1, -1, 1, 1).expand(scores.size(0), scores.size(1), scores.size(2), 1)
        w = torch.softmax(torch.cat([scores, z.to(scores.dtype)], dim=-1), dim=-1)[..., :-1]
    w = torch.nan_to_num(w)            # a row with no allowed key gives 0, not NaN
    return w @ v, w


def gqa_attention(q, k, v, mask=None):
    """Grouped-query attention. q: (B, h, T, d). k, v: (B, h_kv, S, d), h % h_kv == 0.

    Query head j uses key/value head j // (h / h_kv).
    """
    g = q.size(1) // k.size(1)
    k = k.repeat_interleave(g, dim=1)
    v = v.repeat_interleave(g, dim=1)
    return attention(q, k, v, mask)[0]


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
        y = gqa_attention(q, k, v, mask)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))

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

    def __init__(self, d_model, n_heads, head_dim, kv_rank, rope_dim, rope_base=10000.0):
        super().__init__()
        self.h, self.dh, self.r, self.dr = n_heads, head_dim, kv_rank, rope_dim
        self.w_dkv = nn.Linear(d_model, kv_rank, bias=False)            # W^DKV
        self.w_uk = nn.Linear(kv_rank, n_heads * head_dim, bias=False)  # W^UK
        self.w_uv = nn.Linear(kv_rank, n_heads * head_dim, bias=False)  # W^UV
        self.w_kr = nn.Linear(d_model, rope_dim, bias=False)            # W^KR (shared over heads)
        self.w_q = nn.Linear(d_model, n_heads * head_dim, bias=False)   # W^Q (the "C" part)
        self.w_qr = nn.Linear(d_model, n_heads * rope_dim, bias=False)  # W^QR
        self.w_o = nn.Linear(n_heads * head_dim, d_model, bias=False)   # W^O
        self.register_buffer("inv_freq", rope_inv_freq(rope_dim, rope_base)[0], persistent=False)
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
    k_r = k_rope[:, None].expand(B, m.h, S, m.dr)
    q, k = torch.cat([q_c, q_r], -1), torch.cat([k_c, k_r], -1)
    o = attention(q, k, v, mask, scale=m.scale)[0]
    return m.w_o(o.transpose(1, 2).reshape(B, T, -1))


def mla_absorbed(m: MLA, x, pos, c_kv, k_rope, mask=None):
    """MLA as in inference: W^UK goes into the query, W^UV goes into the output.

    The attention reads only the cache (c_kv, k_rope). It never makes full keys.
    """
    B, T, _ = x.shape
    q_c, q_r = m.queries(x, pos)
    W_uk = m.w_uk.weight.view(m.h, m.dh, m.r)       # k_c[head] = c @ W_uk[head].T
    W_uv = m.w_uv.weight.view(m.h, m.dh, m.r)
    q_lat = torch.einsum("bhtd,hdr->bhtr", q_c, W_uk)  # (B, h, T, r)
    scores = (q_lat @ c_kv[:, None].transpose(-2, -1) + q_r @ k_rope[:, None].transpose(-2, -1)) * m.scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    o_lat = torch.softmax(scores, -1) @ c_kv[:, None]   # (B, h, T, r)
    o = torch.einsum("bhtr,hdr->bhtd", o_lat, W_uv)
    return m.w_o(o.transpose(1, 2).reshape(B, T, -1))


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
    s = scores.masked_fill(~allowed, float("-inf"))
    k = min(k, s.size(-1))
    idx = s.topk(k, dim=-1).indices
    sel = torch.zeros_like(allowed).scatter_(-1, idx, True)
    return sel & allowed


def compress_kv(C, Z, B, m, Cb=None, Zb=None, Bb=None):
    """Token-level compressor of DeepSeek-V4 (Eq. 11-12 for CSA, Eq. 22-23 for HCA).

    C, Z: (batch, n, c) entries and compression weights. B: (m, c) positional bias.
    Without Cb (HCA): entry i = sum over block i of softmax_rows(Z + B) * C.
    With Cb, Zb, Bb (CSA, overlapped): entry i also uses the b-series of block i-1,
    and the softmax runs over all 2m rows. For i = 0, the b part is padded with
    Z = -inf and C = 0. Returns (batch, n // m, c). A partial last block is dropped.
    """
    bsz, n, c = C.shape
    nb = n // m
    Ca = C[:, : nb * m].view(bsz, nb, m, c)
    Za = Z[:, : nb * m].view(bsz, nb, m, c) + B
    if Cb is None:
        return (torch.softmax(Za, dim=2) * Ca).sum(dim=2)
    Cb_ = Cb[:, : nb * m].view(bsz, nb, m, c)
    Zb_ = Zb[:, : nb * m].view(bsz, nb, m, c) + Bb
    Cb_prev = torch.cat([torch.zeros_like(Cb_[:, :1]), Cb_[:, :-1]], dim=1)
    Zb_prev = torch.cat([torch.full_like(Zb_[:, :1], float("-inf")), Zb_[:, :-1]], dim=1)
    Zall = torch.cat([Za, Zb_prev], dim=2)          # (batch, nb, 2m, c)
    Call = torch.cat([Ca, Cb_prev], dim=2)
    return (torch.softmax(Zall, dim=2) * Call).sum(dim=2)


class Compressor(nn.Module):
    """Learned gated pooling of m tokens into one entry (Eq. 9-12 or 20-23), then RMSNorm."""

    def __init__(self, d_model, c, m, overlap):
        super().__init__()
        self.m, self.overlap, self.c = m, overlap, c
        k = 2 if overlap else 1
        self.wkv = nn.Linear(d_model, k * c, bias=False)
        self.wgate = nn.Linear(d_model, k * c, bias=False)
        self.ape = nn.Parameter(torch.zeros(m, k * c))      # the positional biases B (B_a, B_b)
        self.norm = nn.RMSNorm(c)

    def forward(self, x):
        C, Z = self.wkv(x), self.wgate(x)
        if not self.overlap:
            out = compress_kv(C, Z, self.ape, self.m)
        else:
            c = self.c
            out = compress_kv(C[..., :c], Z[..., :c], self.ape[:, :c], self.m,
                              C[..., c:], Z[..., c:], self.ape[:, c:])
        return self.norm(out)


def compressed_causal_mask(T, m, device=None):
    """Bool (T, T // m): query t can read compressed block i if the block ends at or before t."""
    t = torch.arange(T, device=device)[:, None]
    i = torch.arange(T // m, device=device)[None, :]
    return i < (t + 1) // m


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

    def __init__(self, d_model, n_heads, head_dim, mode="dense", window=16, ratio=4, topk=8,
                 index_heads=4, index_dim=16, sink=True):
        super().__init__()
        self.mode, self.h, self.c = mode, n_heads, head_dim
        self.window, self.ratio, self.topk = window, ratio, topk
        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wkv = nn.Linear(d_model, head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(head_dim)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.sink = nn.Parameter(torch.zeros(n_heads)) if sink else None
        self.sparse = True            # False = dense warm-up of the indexer (V3.2 Section 2.1.1)
        self.index_loss = None
        if mode in ("csa", "hca"):
            self.compressor = Compressor(d_model, head_dim, ratio, overlap=(mode == "csa"))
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
        x = x.detach()
        B, T, _ = x.shape
        q = self.iq(x).view(B, T, self.index_heads, self.index_dim)
        w = self.iw(x) * (self.index_dim ** -0.5 * self.index_heads ** -0.5)
        k = self.icomp(x) if self.mode == "csa" else self.ik(x)
        return lightning_index_scores(q, w, k)

    def forward(self, x):
        B, T, _ = x.shape
        dev = x.device
        q = self.wq(x).view(B, T, self.h, self.c).transpose(1, 2)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)         # per-head RMSNorm
        kv = self.kv_norm(self.wkv(x))                                        # (B, T, c)
        causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        entries, masks, sel_part = [kv], [], None
        if self.mode == "dense":
            masks.append(causal)
        elif self.mode == "swa" or self.mode in ("csa", "hca"):
            masks.append(window_sink_mask(T, self.window, 0, dev))
        elif self.mode == "dsa":
            scores = self._index(x)
            sel = topk_select(scores, self.topk, causal.expand(B, T, T)) if self.sparse else causal.expand(B, T, T)
            masks.append(sel)
            sel_part = (0, T, scores, sel)
        if self.mode in ("csa", "hca"):
            comp = self.compressor(x)                                         # (B, T // m, c)
            cmask = compressed_causal_mask(T, self.ratio, dev).expand(B, T, -1)
            if self.mode == "csa":
                scores = self._index(x)
                sel = topk_select(scores, self.topk, cmask) if self.sparse else cmask
                sel_part = (T, T + comp.size(1), scores, sel)
                cmask = sel
            entries.append(comp)
            masks.append(cmask)
        E = torch.cat(entries, dim=1)                                         # (B, S, c)
        M = torch.cat([mk.expand(B, T, -1) for mk in masks], dim=-1)[:, None]  # (B, 1, T, S)
        o, w = attention(q, E[:, None], E[:, None], M, self.sink, scale=self.c ** -0.5)
        self.index_loss = None
        if sel_part is not None and self.training:
            a, b, scores, sel = sel_part
            p = w[..., a:b].detach().sum(1)                                   # sum over heads
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-9)
            logq = torch.log_softmax(scores.masked_fill(~sel, float("-inf")), -1)
            kl = (p * (torch.log(p.clamp_min(1e-9)) - logq)).masked_fill(~sel, 0).sum(-1)
            self.index_loss = kl.mean()                                       # V3.2 Eq. 3 and Eq. 4
        self.last_entries_read = M.sum(-1).float().mean().item()              # entries per query
        self.entries_read_per_query = M[:, 0].sum(-1).float().mean(0)         # (T,), mean over the batch
        self.last_selection = sel_part[3] if sel_part is not None else None   # (B, T, S_part) or None
        return self.wo(o.transpose(1, 2).reshape(B, T, -1))


# ---------------------------------------------------------------------------
# 5. Cost model: KV bytes per token and attention FLOPs per token
# ---------------------------------------------------------------------------


@dataclass
class AttnConfig:
    """The attention shape of one model. Only the fields that a variant uses matter."""

    name: str = "custom"
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 8            # MHA: n_heads. MQA: 1.
    head_dim: int = 128            # MHA/GQA head size. V4: the shared entry size c.
    kv_rank: int = 512             # MLA latent size d_c
    rope_dim: int = 64             # MLA decoupled RoPE key. V4: the RoPE part of c.
    index_heads: int = 64
    index_dim: int = 128
    topk: int = 2048
    window: int = 128
    csa_ratio: int = 4
    hca_ratio: int = 128
    bytes_kv: float = 2.0          # bytes per cached element (2 = BF16, 1 = FP8)
    bytes_rope: float | None = None  # bytes for the RoPE part if it differs (V4: BF16)
    bytes_index: float = 1.0       # bytes per indexer-key element (FP8 = 1, FP4 = 0.5)
    layer_types: tuple = field(default_factory=tuple)  # for "hybrid": one of csa/hca/swa per layer


def _entry_bytes(cfg: AttnConfig, width: int, rope: int) -> float:
    br = cfg.bytes_rope if cfg.bytes_rope is not None else cfg.bytes_kv
    return (width - rope) * cfg.bytes_kv + rope * br


def kv_bytes_per_token(variant: str, cfg: AttnConfig, context_len: int | None = None) -> float:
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
        return 0.0 if T is None else min(T, cfg.window) * _entry_bytes(cfg, cfg.head_dim, cfg.rope_dim) / T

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
            return _entry_bytes(cfg, cfg.kv_rank + cfg.rope_dim, cfg.rope_dim) + cfg.index_dim * cfg.bytes_index
        main = _entry_bytes(cfg, cfg.head_dim, cfg.rope_dim)
        if kind == "swa":
            return window_part()
        if kind == "csa":
            return window_part() + (main + cfg.index_dim * cfg.bytes_index) / cfg.csa_ratio
        if kind == "hca":
            return window_part() + main / cfg.hca_ratio
        raise ValueError(f"unknown variant {kind!r}")

    if variant == "hybrid":
        return sum(per_layer(k) for k in cfg.layer_types)
    return cfg.n_layers * per_layer(variant)


def attention_flops_per_token(variant: str, cfg: AttnConfig, context_len: int) -> float:
    """FLOPs of the attention core for ONE new token at a context of context_len tokens.

    Counts the score and value products (2 FLOPs per multiply-add) and the indexer
    scores. It does not count the projections (W_Q, W_O, ...), which do not grow
    with the context. MLA and DSA use the absorbed (MQA) form, as at inference.
    """
    T = context_len
    def per_layer(kind: str) -> float:
        h = cfg.n_heads
        if kind in ("mha", "gqa", "mqa", "shared"):
            return 2 * h * T * 2 * cfg.head_dim
        if kind == "mla":
            return 2 * h * T * ((cfg.kv_rank + cfg.rope_dim) + cfg.kv_rank)
        if kind == "dsa":
            read = min(T, cfg.topk)
            return 2 * h * read * ((cfg.kv_rank + cfg.rope_dim) + cfg.kv_rank) + 2 * cfg.index_heads * cfg.index_dim * T
        win = min(T, cfg.window)
        c = cfg.head_dim
        if kind == "swa":
            return 2 * h * win * 2 * c
        if kind == "csa":
            nb = T // cfg.csa_ratio
            return 2 * h * (win + min(nb, cfg.topk)) * 2 * c + 2 * cfg.index_heads * cfg.index_dim * nb
        if kind == "hca":
            return 2 * h * (win + T // cfg.hca_ratio) * 2 * c
        raise ValueError(f"unknown variant {kind!r}")

    if variant == "hybrid":
        return sum(per_layer(k) for k in cfg.layer_types)
    return cfg.n_layers * per_layer(variant)


# Real configurations. Sources: the config.json files on the Hugging Face Hub
# (deepseek-ai/DeepSeek-V3.2-Exp, deepseek-ai/DeepSeek-V4-Pro, deepseek-ai/DeepSeek-V4-Flash,
# HuggingFaceTB/SmolLM2-135M) and the DeepSeek-V4 report, Sections 2.3.4 and 4.2.1.
# V3.2: the reference code stores the latent and the indexer keys in FP8 and the RoPE key in BF16.
# V4: FP8 for the non-RoPE part of each entry, BF16 for the 64 RoPE dimensions, FP4 indexer keys.
SMOLLM2_135M = AttnConfig("SmolLM2-135M", n_layers=30, n_heads=9, n_kv_heads=3, head_dim=64, bytes_kv=2)
DEEPSEEK_V32 = AttnConfig("DeepSeek-V3.2", n_layers=61, n_heads=128, kv_rank=512, rope_dim=64,
                          index_heads=64, index_dim=128, topk=2048, bytes_kv=1, bytes_rope=2, bytes_index=1)
_V4_PRO_TYPES = tuple({128: "hca", 4: "csa", 0: "swa"}[r] for r in
                      [128, 128] + [4, 128] * 29 + [4])
_V4_FLASH_TYPES = tuple({128: "hca", 4: "csa", 0: "swa"}[r] for r in
                        [0, 0] + [4, 128] * 20 + [4])
DEEPSEEK_V4_PRO = AttnConfig("DeepSeek-V4-Pro", n_layers=61, n_heads=128, head_dim=512, rope_dim=64,
                             index_heads=64, index_dim=128, topk=1024, window=128, csa_ratio=4,
                             hca_ratio=128, bytes_kv=1, bytes_rope=2, bytes_index=0.5,
                             layer_types=_V4_PRO_TYPES)
DEEPSEEK_V4_FLASH = replace(DEEPSEEK_V4_PRO, name="DeepSeek-V4-Flash", n_layers=43, n_heads=64, topk=512,
                            layer_types=_V4_FLASH_TYPES)
# The baseline of the V4 report, Section 2.3.4: "BF16 GQA8 with a head dimension of 128".
# The report does not give its layer count. 61 layers is our choice, to match V4-Pro.
GQA8_BASELINE = AttnConfig("BF16 GQA8 (61 layers)", n_layers=61, n_heads=64, n_kv_heads=8, head_dim=128, bytes_kv=2)


# ---------------------------------------------------------------------------
# 6. A synthetic needle-in-a-haystack task (notebook 08, Section 9)
# ---------------------------------------------------------------------------
# A sequence has T positions. Some positions hold a pair (key token, value token).
# The other positions hold a filler. The last position holds one of the keys again,
# with a "?" marker. The model must output the value of that key.

NEEDLE_KEYS, NEEDLE_VALUES = 128, 16      # key ids 1..127 (0 = filler), values 0..15


def needle_batch(B, T, n_lo, n_hi, generator=None):
    """Returns (keys, vals, target, needle_pos). keys, vals: (B, T) long. target, needle_pos: (B,).

    Each row has n pairs, with n uniform in [n_lo, n_hi], at random positions 0..T-2,
    with distinct keys. vals uses NEEDLE_VALUES for "?" and NEEDLE_VALUES + 1 for "no value".
    """
    g = generator
    n = torch.randint(n_lo, n_hi + 1, (B, 1), generator=g)
    valid = torch.arange(n_hi)[None] < n
    pos = torch.rand(B, T - 1, generator=g).argsort(-1)[:, :n_hi]
    key = torch.rand(B, NEEDLE_KEYS - 1, generator=g).argsort(-1)[:, :n_hi] + 1
    val = torch.randint(0, NEEDLE_VALUES, (B, n_hi), generator=g)
    keys = torch.zeros(B, T, dtype=torch.long)
    vals = torch.full((B, T), NEEDLE_VALUES + 1)
    keys.scatter_(1, pos, torch.where(valid, key, 0))
    vals.scatter_(1, pos, torch.where(valid, val, NEEDLE_VALUES + 1))
    j = (torch.rand(B, 1, generator=g) * n).long()          # which pair the query asks for
    keys[:, -1] = key.gather(1, j)[:, 0]
    vals[:, -1] = NEEDLE_VALUES
    return keys, vals, val.gather(1, j)[:, 0], pos.gather(1, j)[:, 0]


class NeedleNet(nn.Module):
    """Embeddings -> one pre-norm block (SharedKVAttention + MLP) -> a head on the last position."""

    def __init__(self, mode, d_model=64, n_heads=4, head_dim=32, **attn_kw):
        super().__init__()
        self.ek = nn.Embedding(NEEDLE_KEYS, d_model)
        self.ev = nn.Embedding(NEEDLE_VALUES + 2, d_model)
        self.attn = SharedKVAttention(d_model, n_heads, head_dim, mode=mode, **attn_kw)
        self.n1, self.n2 = nn.RMSNorm(d_model), nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.head = nn.Linear(d_model, NEEDLE_VALUES)

    def forward(self, keys, vals):
        x = self.ek(keys) + self.ev(vals)
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return self.head(x[:, -1])


def train_needle(mode, T=64, max_pairs=16, steps=800, batch_size=32, lr=3e-3, seed=0,
                 dense_warmup=0.2, device="cpu", **attn_kw):
    """Train a NeedleNet. For "dsa" and "csa", the first dense_warmup of the steps uses
    dense attention, so the indexer can learn from the full attention (V3.2 Section 2.1.1).
    The indexer loss (KL to the attention of the main model) is added to the task loss.
    Its input is detached, so it trains only the indexer. Returns (net, seconds).
    """
    import time
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = NeedleNet(mode, **attn_kw).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    net.train()
    for s in range(steps):
        net.attn.sparse = s >= int(dense_warmup * steps)
        k, v, y, _ = (t.to(device) for t in needle_batch(batch_size, T, 1, max_pairs, g))
        loss = F.cross_entropy(net(k, v), y)
        if net.attn.index_loss is not None:
            loss = loss + net.attn.index_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    net.attn.sparse = True
    return net, time.time() - t0


@torch.no_grad()
def eval_needle(net, T=64, n_pairs=16, batch_size=512, seed=1):
    """Accuracy on a fixed test set, split by needle distance, and the indexer recall.

    near / far: the needle is inside / outside the sliding window of the layer.
    recall: the fraction of queries whose top-k selection holds the needle (dsa, csa only).
    """
    g = torch.Generator().manual_seed(seed)
    dev = next(net.parameters()).device
    k, v, y, pos = (t.to(dev) for t in needle_batch(batch_size, T, n_pairs, n_pairs, g))
    hit = (net(k, v).argmax(-1) == y).float()
    a = net.attn
    dist = (T - 1) - pos
    near = dist < a.window if a.mode in ("swa", "csa", "hca") else torch.ones_like(hit, dtype=torch.bool)
    out = {"acc": hit.mean().item(),
           "acc_near": hit[near].mean().item() if near.any() else float("nan"),
           "acc_far": hit[~near].mean().item() if (~near).any() else float("nan"),
           "read": a.entries_read_per_query[-1].item(), "recall": float("nan")}
    if a.last_selection is not None:
        sel = a.last_selection[:, -1]                               # (B, S_part) for the last query
        idx = pos if a.mode == "dsa" else pos // a.ratio
        ok = idx < sel.size(-1)
        out["recall"] = (sel.gather(1, idx.clamp_max(sel.size(-1) - 1)[:, None])[:, 0] & ok).float().mean().item()
    return out
