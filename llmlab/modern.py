"""The modern decoder block (notebook 06): RMSNorm, RoPE, SwiGLU, GQA, QK-norm, mHC.

``ModernGPT`` has the same forward signature as ``llmlab.gpt.GPT``:
``model(idx, targets=None) -> (logits, loss)``. It also takes an optional
``kv_cache`` (a ``KVCache``) for fast decoding. Notebooks 08, 16, 19, and 26
use this module.

The parameter names follow the Hugging Face Llama / Qwen3 code
(``q_proj``, ``gate_proj``, ...), so ``ModernGPT.from_hf`` can load the
weights of a Llama-style or Qwen3-style checkpoint (for example SmolLM2).

Optional manifold-constrained hyper-connections (mHC, Xie et al. 2025, used by
DeepSeek-V4) replace the residual connection when ``hc_streams > 1``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- parts
class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight. No mean subtraction, no bias (Zhang and Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6, weight: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if weight else None

    def forward(self, x):
        dtype = x.dtype
        x = x.float()  # a mean of squares in bfloat16 loses precision
        mean_square = x.pow(2).mean(-1, keepdim=True)  # (..., 1)
        normalized = x * torch.rsqrt(mean_square + self.eps)
        if self.weight is not None:
            normalized = self.weight.float() * normalized
        return normalized.to(dtype)


def rope_cache(head_dim: int, max_len: int, theta: float = 10000.0, device=None):
    """cos and sin tables of shape (max_len, head_dim) in the half-split layout of Llama.

    Pair i is the dimensions (i, i + head_dim/2). Its frequency is theta^(-2i/head_dim).
    """
    pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (theta ** (pair_index / head_dim))  # (head_dim/2,)
    positions = torch.arange(max_len, dtype=torch.float32, device=device)
    angles = positions[:, None] * inv_freq[None, :]  # (max_len, head_dim/2)
    angles_both_halves = torch.cat([angles, angles], dim=-1)  # (max_len, head_dim)
    return angles_both_halves.cos(), angles_both_halves.sin()


def rotate_half(x):
    """(x_1, x_2) -> (-x_2, x_1) on the two halves of the last dimension."""
    first_half, second_half = x.chunk(2, dim=-1)
    return torch.cat([-second_half, first_half], dim=-1)


def apply_rope(x, cos, sin):
    """Rotate each pair (x_i, x_{i+d/2}) of x (..., T, head_dim) by the angle of its position."""
    return x * cos + rotate_half(x) * sin


def repeat_kv(x, n_rep: int):
    """(B, h_kv, S, d) -> (B, h_kv * n_rep, S, d). Query head j uses key/value head j // n_rep."""
    if n_rep == 1:
        return x
    B, h_kv, S, d = x.shape
    copies = x[:, :, None].expand(B, h_kv, n_rep, S, d)  # n_rep views, no new memory
    return copies.reshape(B, h_kv * n_rep, S, d)


def grouped_query_attention(q, k, v):
    """GQA without copies of the keys and values (notebook 06, Exercise 4c).

    q: (B, h, T, d_k), k and v: (B, h_kv, S, d_k), with no mask. Query head j uses
    key/value head j // g. The g query heads of a group become g * T rows of one
    matrix product, so each key/value head is read once for all of them.
    """
    B, h, T, d_k = q.shape
    h_kv = k.size(1)
    group_size = h // h_kv
    rows = q.reshape(B, h_kv, group_size * T, d_k)  # the queries of one group as rows
    scores = rows @ k.transpose(-2, -1) / math.sqrt(d_k)  # (B, h_kv, g * T, S)
    heads = scores.softmax(dim=-1) @ v  # (B, h_kv, g * T, d_k)
    return heads.reshape(B, h, T, d_k)


def mean_pool_kv_heads(weight, n_head: int, n_kv_head: int):
    """Convert the K or V projection of MHA to GQA (Ainslie et al., 2023, §2.2).

    weight: (n_head * d_k, d), the rows of head j are j * d_k ... (j + 1) * d_k - 1.
    Returns (n_kv_head * d_k, d): each new head is the mean of the g heads of its group.
    """
    out_features, d = weight.shape
    d_k = out_features // n_head
    group_size = n_head // n_kv_head
    by_group = weight.reshape(n_kv_head, group_size, d_k, d)
    return by_group.mean(dim=1).reshape(n_kv_head * d_k, d)


def kv_cache_bytes(n_layer, n_kv_head, head_dim, seq_len, batch=1, bytes_per_elem=2):
    """Bytes of the K and V cache: 2 (K and V) x layers x kv heads x head_dim x tokens x batch x bytes."""
    return 2 * n_layer * n_kv_head * head_dim * seq_len * batch * bytes_per_elem


class KVCache:
    """A preallocated key/value cache for all layers. ``pos`` is the number of tokens stored."""

    def __init__(
        self,
        n_layer,
        batch,
        n_kv_head,
        max_len,
        head_dim,
        device=None,
        dtype=torch.float32,
    ):
        shape = (n_layer, batch, n_kv_head, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0
        self.max_len = max_len

    def update(self, layer: int, k, v):
        """Store the k, v (B, h_kv, T, d) of T new tokens. Returns all keys and values so far."""
        T = k.size(2)
        end = self.pos + T
        assert end <= self.max_len, "KV cache is full"
        self.k[layer, :, :, self.pos : end] = k
        self.v[layer, :, :, self.pos : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, T: int):
        """Call once per forward pass, after all layers stored their T new tokens."""
        self.pos += T

    def bytes_used(self) -> int:
        n_layer, batch, h_kv, _, head_dim = self.k.shape
        return 2 * n_layer * batch * h_kv * self.pos * head_dim * self.k.element_size()


class SwiGLU(nn.Module):
    """FFN_SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down (Shazeer, 2020, Eq. 6). No bias."""

    def __init__(self, d: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=bias)
        self.up_proj = nn.Linear(d, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d, bias=bias)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))  # (..., d_ff)
        up = self.up_proj(x)  # (..., d_ff)
        return self.down_proj(gate * up)


class GQAttention(nn.Module):
    """Causal grouped-query attention with RoPE, optional QK-norm, and an optional KV cache."""

    def __init__(
        self, d, n_head, n_kv_head, head_dim=None, qk_norm=False, bias=False, eps=1e-6
    ):
        super().__init__()
        assert n_head % n_kv_head == 0, "n_head must be a multiple of n_kv_head"
        self.n_head, self.n_kv_head = n_head, n_kv_head
        self.head_dim = head_dim or d // n_head
        self.q_proj = nn.Linear(d, n_head * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(d, n_kv_head * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d, n_kv_head * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(n_head * self.head_dim, d, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, eps) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps) if qk_norm else None
        self.track_logits = False  # set True to record the largest |attention logit|
        self.max_logit = None

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0):
        B, T, _ = x.shape
        d_k = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_head, d_k)
        k = self.k_proj(x).view(B, T, self.n_kv_head, d_k)
        v = self.v_proj(x).view(B, T, self.n_kv_head, d_k).transpose(1, 2)
        if self.q_norm is not None:  # Qwen3 order: norm, then RoPE
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)  # (B, h, T, d_k)
        k = k.transpose(1, 2)  # (B, h_kv, T, d_k)
        start = cache.pos if cache is not None else 0
        positions = slice(start, start + T)  # the RoPE rows of the new tokens
        q = apply_rope(q, cos[positions], sin[positions])
        k = apply_rope(k, cos[positions], sin[positions])
        if cache is not None:
            k, v = cache.update(layer, k, v)
        group_size = self.n_head // self.n_kv_head
        k = repeat_kv(k, group_size)  # (B, h, S, d_k)
        v = repeat_kv(v, group_size)
        S = k.size(2)
        if self.track_logits:
            with torch.no_grad():
                logits = q @ k.transpose(-2, -1) / math.sqrt(d_k)
                self.max_logit = logits.abs().max().item()
        if T == 1:  # one new token can see every cached key
            heads = F.scaled_dot_product_attention(q, k, v)
        elif start == 0:
            heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # T new tokens after `start` cached ones
            key_positions = torch.arange(S, device=x.device)
            query_positions = start + torch.arange(T, device=x.device)
            mask = key_positions[None, :] <= query_positions[:, None]  # (T, S)
            heads = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        concat = heads.transpose(1, 2).reshape(B, T, self.n_head * d_k)
        return self.o_proj(concat)


# ----------------------------------------------------------------------------- mHC
def sinkhorn_knopp(logits, iters: int = 20):
    """Project exp(logits) (..., n, n) toward a doubly stochastic matrix (mHC Eq. 9).

    M(0) = exp(logits). Each iteration normalizes the columns, then the rows. After the
    last step the rows sum to exactly 1 and the columns sum to almost 1.
    """
    # The shift multiplies M by a constant, and the normalization removes it.
    largest_logit = logits.amax(dim=(-2, -1), keepdim=True)
    M = torch.exp(logits - largest_logit)  # no overflow
    for _ in range(iters):
        M = M / M.sum(dim=-2, keepdim=True)  # columns sum to 1
        M = M / M.sum(dim=-1, keepdim=True)  # rows sum to 1
    return M


def mhc_update(x, h_pre, h_post, h_res, layer_fn):
    """One mHC residual step for an n-stream state x (..., n, d).

    layer input  = sum_j h_pre[j] x_j               (..., d)
    new stream i = sum_j h_res[i, j] x_j + h_post[i] * layer_fn(layer input)
    """
    h = torch.einsum("...n,...nd->...d", h_pre, x)  # (..., d)
    layer_output = layer_fn(h)  # (..., d)
    mixed_streams = torch.einsum("...ij,...jd->...id", h_res, x)  # (..., n, d)
    written_output = h_post[..., None] * layer_output[..., None, :]  # (..., n, d)
    return mixed_streams + written_output


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connection (Xie et al., 2025, Eqs. 7-9) around one sublayer.

    Initialization (a choice of this course, close to a Pre-Norm residual): H_res is
    close to I, H_pre is close to 1/n, and H_post is close to 1. The gating factors alpha
    start at 0.01, as in mHC Table 5.
    """

    def __init__(
        self,
        n: int,
        d: int,
        iters: int = 20,
        alpha_init: float = 0.01,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n, self.iters = n, iters
        self.norm = RMSNorm(n * d, eps, weight=False)
        self.phi = nn.Linear(n * d, 2 * n + n * n, bias=False)
        nn.init.normal_(self.phi.weight, std=0.02)
        self.alpha = nn.Parameter(torch.full((3,), alpha_init))
        self.b_pre = nn.Parameter(torch.full((n,), -math.log(n - 1)))  # sigmoid -> 1/n
        self.b_post = nn.Parameter(torch.zeros(n))  # 2 sigmoid(0) = 1
        self.b_res = nn.Parameter(-4.0 * (1 - torch.eye(n)))  # close to the identity

    def maps(self, x):
        """x: (..., n, d). Returns h_pre (..., n), h_post (..., n), h_res (..., n, n)."""
        n = self.n
        x_hat = self.norm(x.flatten(-2))  # RMSNorm(vec(X)), (..., n * d)
        projected = self.phi(x_hat)  # (..., 2n + n^2)
        pre_logits, post_logits, res_logits = projected.split([n, n, n * n], dim=-1)
        alpha_pre, alpha_post, alpha_res = self.alpha
        h_pre = torch.sigmoid(alpha_pre * pre_logits + self.b_pre)
        h_post = 2 * torch.sigmoid(alpha_post * post_logits + self.b_post)
        res_matrix = res_logits.unflatten(-1, (n, n))
        h_res = sinkhorn_knopp(alpha_res * res_matrix + self.b_res, self.iters)
        return h_pre, h_post, h_res

    def forward(self, x, layer_fn):
        h_pre, h_post, h_res = self.maps(x)
        self.last_h_res = h_res.detach()
        return mhc_update(x, h_pre, h_post, h_res, layer_fn)


# ----------------------------------------------------------------------------- model
@dataclass
class ModernConfig:
    vocab_size: int = 65
    block_size: int = 128  # maximum context length (size of the RoPE table)
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2  # GQA: n_kv_head = n_head is MHA, 1 is MQA
    n_embd: int = 128
    # SwiGLU width. 3 * d keeps the parameters of a GPT block (see notebook 06).
    d_ff: int = 384
    head_dim: int | None = None  # default n_embd // n_head
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    qk_norm: bool = False
    bias: bool = False
    tie_embeddings: bool = True
    hc_streams: int = 1  # > 1 turns on mHC with this expansion rate n
    hc_iters: int = 20
    # Switches for the ablation of notebook 06. The defaults are the modern block.
    norm: str = "rms"  # "rms" or "layer" (LayerNorm without bias, as llmlab.gpt)
    # "rope" or "learned" (absolute position embedding, as llmlab.gpt)
    pos: str = "rope"
    mlp: str = "swiglu"  # "swiglu" or "gelu" (two matrices, d_ff = 4 d in llmlab.gpt)


class GeluMLP(nn.Module):
    """The MLP of llmlab.gpt: GELU(x W_fc) W_proj."""

    def __init__(self, d: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.up_proj = nn.Linear(d, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d, bias=bias)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


def make_norm(cfg: ModernConfig, dim: int):
    if cfg.norm == "rms":
        return RMSNorm(dim, cfg.norm_eps)
    if cfg.norm == "layer":
        return nn.LayerNorm(dim, eps=cfg.norm_eps, bias=cfg.bias)
    raise ValueError(cfg.norm)


class ModernBlock(nn.Module):
    def __init__(self, cfg: ModernConfig):
        super().__init__()
        self.input_layernorm = make_norm(cfg, cfg.n_embd)
        self.self_attn = GQAttention(
            cfg.n_embd,
            cfg.n_head,
            cfg.n_kv_head,
            cfg.head_dim,
            cfg.qk_norm,
            cfg.bias,
            cfg.norm_eps,
        )
        self.post_attention_layernorm = make_norm(cfg, cfg.n_embd)
        self.mlp = (
            SwiGLU(cfg.n_embd, cfg.d_ff, cfg.bias)
            if cfg.mlp == "swiglu"
            else GeluMLP(cfg.n_embd, cfg.d_ff, cfg.bias)
        )
        self.hc = cfg.hc_streams
        if self.hc > 1:
            self.hc_attn = HyperConnection(
                self.hc, cfg.n_embd, cfg.hc_iters, eps=cfg.norm_eps
            )
            self.hc_mlp = HyperConnection(
                self.hc, cfg.n_embd, cfg.hc_iters, eps=cfg.norm_eps
            )

    def forward(self, x, cos, sin, cache=None, layer=0):
        def attention_sublayer(h):
            return self.self_attn(self.input_layernorm(h), cos, sin, cache, layer)

        def mlp_sublayer(h):
            return self.mlp(self.post_attention_layernorm(h))

        if self.hc == 1:  # the normal pre-norm residual
            x = x + attention_sublayer(x)
            return x + mlp_sublayer(x)
        x = self.hc_attn(x, attention_sublayer)
        return self.hc_mlp(x, mlp_sublayer)


class ModernGPT(nn.Module):
    """A Llama / Qwen3-style decoder. forward(idx, targets=None, kv_cache=None) -> (logits, loss)."""

    def __init__(self, cfg: ModernConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.head_dim or cfg.n_embd // cfg.n_head
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = (
            nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        )
        self.blocks = nn.ModuleList([ModernBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm = make_norm(cfg, cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight
        cos, sin = rope_cache(self.head_dim, cfg.block_size, cfg.rope_theta)
        if cfg.pos == "learned":  # cos = 1, sin = 0: RoPE becomes the identity
            cos, sin = torch.ones_like(cos), torch.zeros_like(sin)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, HyperConnection):
                continue
            is_weight_layer = isinstance(module, (nn.Linear, nn.Embedding))
            if is_weight_layer and not name.endswith("phi"):
                nn.init.normal_(module.weight, std=0.02)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
        # Scaled init of the residual projections (GPT-2).
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
        for name, parameter in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(parameter, std=residual_std)

    def num_params(self, non_embedding: bool = True) -> int:
        total = sum(parameter.numel() for parameter in self.parameters())
        # The same rule as llmlab.gpt.GPT.num_params: do not count the position table.
        if non_embedding and self.wpe is not None:
            total -= self.wpe.weight.numel()
        return total

    def new_cache(self, batch: int, max_len: int | None = None, dtype=None) -> KVCache:
        cfg = self.cfg
        return KVCache(
            cfg.n_layer,
            batch,
            cfg.n_kv_head,
            max_len or cfg.block_size,
            self.head_dim,
            device=self.wte.weight.device,
            dtype=dtype or self.wte.weight.dtype,
        )

    def forward(self, idx, targets=None, kv_cache: KVCache | None = None):
        B, T = idx.shape
        start = kv_cache.pos if kv_cache is not None else 0
        assert (
            start + T <= self.cfg.block_size
        ), f"position {start + T} > block_size {self.cfg.block_size}"
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(start, start + T, device=idx.device))
        n_streams = self.cfg.hc_streams
        if n_streams > 1:  # n copies of the embedding (HC §2.1)
            x = x[:, :, None].expand(B, T, n_streams, x.size(-1)).contiguous()
        for layer_index, block in enumerate(self.blocks):
            x = block(x, self.rope_cos, self.rope_sin, kv_cache, layer_index)
        if kv_cache is not None:
            kv_cache.advance(T)
        if n_streams > 1:
            x = x.sum(dim=2)  # HC §2.1: sum the streams before the final norm
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            flat_logits = logits.view(-1, logits.size(-1))  # (B * T, vocab_size)
            loss = F.cross_entropy(flat_logits, targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=True
    ):
        """Sample tokens. With use_cache, the prompt runs once (prefill), then one token per step."""
        was_training = self.training
        self.eval()
        block_size = self.cfg.block_size
        if use_cache:
            cache_len = min(block_size, idx.size(1) + max_new_tokens)
            cache = self.new_cache(idx.size(0), cache_len)
            logits, _ = self(idx, kv_cache=cache)  # prefill
        else:
            cache = None
            logits, _ = self(idx[:, -block_size:])
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                top_values, _ = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1))
                )
                kth_largest = top_values[:, [-1]]
                next_logits[next_logits < kth_largest] = -float("inf")
            if temperature > 0:
                probs = F.softmax(next_logits, -1)
                next_token = torch.multinomial(probs, 1)
            else:
                next_token = next_logits.argmax(-1, keepdim=True)
            idx = torch.cat([idx, next_token], dim=1)
            if use_cache:  # only the new token goes through the model
                logits, _ = self(next_token, kv_cache=cache)
            else:
                logits, _ = self(idx[:, -block_size:])
        self.train(was_training)
        return idx

    @classmethod
    def from_hf(cls, hf_model, block_size: int = 2048) -> ModernGPT:
        """Copy the weights of a Hugging Face LlamaForCausalLM or Qwen3ForCausalLM.

        Only plain RoPE (no rope scaling) and no attention bias are supported.
        """
        hf_config = hf_model.config
        # Newer transformers versions keep rope_theta in rope_parameters.
        rope_params = (
            getattr(hf_config, "rope_parameters", None)
            or getattr(hf_config, "rope_scaling", None)
            or {}
        )
        default_theta = getattr(hf_config, "rope_theta", 10000.0)
        theta = rope_params.get("rope_theta", default_theta)
        rope_type = rope_params.get("rope_type", rope_params.get("type", "default"))
        if rope_type != "default":
            raise NotImplementedError("rope scaling is not supported")
        if getattr(hf_config, "attention_bias", False):
            raise NotImplementedError("attention bias is not supported")
        first_attention = hf_model.model.layers[0].self_attn
        default_head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        cfg = ModernConfig(
            vocab_size=hf_config.vocab_size,
            block_size=block_size,
            n_layer=hf_config.num_hidden_layers,
            n_head=hf_config.num_attention_heads,
            n_kv_head=hf_config.num_key_value_heads,
            n_embd=hf_config.hidden_size,
            d_ff=hf_config.intermediate_size,
            head_dim=getattr(hf_config, "head_dim", None) or default_head_dim,
            rope_theta=float(theta),
            norm_eps=hf_config.rms_norm_eps,
            qk_norm=hasattr(first_attention, "q_norm"),
            tie_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
        )
        model = cls(cfg)
        state_dict = {
            _hf_to_modern_name(name): tensor
            for name, tensor in hf_model.state_dict().items()
        }
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if cfg.tie_embeddings:  # lm_head shares its weight with wte
            missing = [name for name in missing if name != "lm_head.weight"]
        unexpected = [name for name in unexpected if "rotary" not in name]
        if missing or unexpected:
            raise RuntimeError(
                f"weight mismatch: missing {missing}, unexpected {unexpected}"
            )
        return model.to(hf_model.device).eval()


def _hf_to_modern_name(name: str) -> str:
    """Map a parameter name of Hugging Face Llama / Qwen3 to the name in ModernGPT."""
    return (
        name.replace("model.embed_tokens.", "wte.")
        .replace("model.layers.", "blocks.")
        .replace("model.norm.", "norm.")
    )


# ----------------------------------------------------------------------------- training helper
def train_char_lm(
    model,
    steps=400,
    batch_size=32,
    lr=3e-3,
    seed=0,
    device="cpu",
    eval_every=None,
    verbose=True,
):
    """Train any (logits, loss) model on Tiny Shakespeare characters, with the recipe of llmlab.gpt.

    Returns a dict with the final validation loss, the history, and the time in seconds.
    The same seed gives the same batches for every model, so a comparison is paired.
    """
    from .data import tiny_shakespeare
    from .gpt import CharTokenizer, estimate_loss, get_batch

    text = tiny_shakespeare()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    block_size = model.cfg.block_size
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.1
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    generator = torch.Generator().manual_seed(seed)
    history, train_losses = [], []  # history: (step, val loss)
    eval_every = eval_every or max(1, steps // 4)
    start_time = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(
            train_data, block_size, batch_size, device, generator=generator
        )
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        train_losses.append(loss.item())
        if step % eval_every == 0 or step == steps:
            val_loss = estimate_loss(model, val_data, block_size, device=device)
            history.append((step, val_loss))
            if verbose:
                elapsed = time.time() - start_time
                print(
                    f"  step {step:4d} | train {loss.item():.3f} | "
                    f"val {val_loss:.3f} | {elapsed:.0f}s"
                )
    model.eval()
    return {
        "val": history[-1][1],
        "hist": history,
        "train": train_losses,
        "seconds": time.time() - start_time,
    }
