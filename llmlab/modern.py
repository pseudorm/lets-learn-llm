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
        x = x.float()
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = self.weight.float() * y
        return y.to(dtype)


def rope_cache(head_dim: int, max_len: int, theta: float = 10000.0, device=None):
    """cos and sin tables of shape (max_len, head_dim) in the half-split layout of Llama.

    Pair i is the dimensions (i, i + head_dim/2). Its frequency is theta^(-2i/head_dim).
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    freqs = torch.arange(max_len, dtype=torch.float32, device=device)[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """Rotate each pair (x_i, x_{i+d/2}) of x (..., T, head_dim) by the angle of its position."""
    return x * cos + rotate_half(x) * sin


def repeat_kv(x, n_rep: int):
    """(B, h_kv, S, d) -> (B, h_kv * n_rep, S, d). Query head j uses key/value head j // n_rep."""
    if n_rep == 1:
        return x
    B, h_kv, S, d = x.shape
    return x[:, :, None].expand(B, h_kv, n_rep, S, d).reshape(B, h_kv * n_rep, S, d)


def kv_cache_bytes(n_layer, n_kv_head, head_dim, seq_len, batch=1, bytes_per_elem=2):
    """Bytes of the K and V cache: 2 (K and V) x layers x kv heads x head_dim x tokens x batch x bytes."""
    return 2 * n_layer * n_kv_head * head_dim * seq_len * batch * bytes_per_elem


class KVCache:
    """A preallocated key/value cache for all layers. ``pos`` is the number of tokens stored."""

    def __init__(self, n_layer, batch, n_kv_head, max_len, head_dim, device=None, dtype=torch.float32):
        shape = (n_layer, batch, n_kv_head, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0
        self.max_len = max_len

    def update(self, layer: int, k, v):
        T = k.size(2)
        assert self.pos + T <= self.max_len, "KV cache is full"
        self.k[layer, :, :, self.pos:self.pos + T] = k
        self.v[layer, :, :, self.pos:self.pos + T] = v
        return self.k[layer, :, :, :self.pos + T], self.v[layer, :, :, :self.pos + T]

    def advance(self, T: int):
        self.pos += T

    def bytes_used(self) -> int:
        n_layer, B, h_kv, _, d = self.k.shape
        return 2 * n_layer * B * h_kv * self.pos * d * self.k.element_size()


class SwiGLU(nn.Module):
    """FFN_SwiGLU(x) = (SiLU(x W_gate) * (x W_up)) W_down (Shazeer, 2020, Eq. 6). No bias."""

    def __init__(self, d: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=bias)
        self.up_proj = nn.Linear(d, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GQAttention(nn.Module):
    """Causal grouped-query attention with RoPE, optional QK-norm, and an optional KV cache."""

    def __init__(self, d, n_head, n_kv_head, head_dim=None, qk_norm=False, bias=False, eps=1e-6):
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
        self.track_logits = False      # set True to record the largest |attention logit|
        self.max_logit = None

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0):
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_head, hd)
        k = self.k_proj(x).view(B, T, self.n_kv_head, hd)
        v = self.v_proj(x).view(B, T, self.n_kv_head, hd).transpose(1, 2)
        if self.q_norm is not None:                        # Qwen3 order: norm, then RoPE
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)        # (B, h, T, hd)
        start = cache.pos if cache is not None else 0
        q = apply_rope(q, cos[start:start + T], sin[start:start + T])
        k = apply_rope(k, cos[start:start + T], sin[start:start + T])
        if cache is not None:
            k, v = cache.update(layer, k, v)
        n_rep = self.n_head // self.n_kv_head
        k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
        S = k.size(2)
        if self.track_logits:
            with torch.no_grad():
                self.max_logit = (q @ k.transpose(-2, -1) / math.sqrt(hd)).abs().max().item()
        if T == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        elif start == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                               # T new tokens after `start` cached ones
            mask = torch.arange(S, device=x.device)[None, :] <= (start + torch.arange(T, device=x.device))[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.n_head * hd))


# ----------------------------------------------------------------------------- mHC
def sinkhorn_knopp(logits, iters: int = 20):
    """Project exp(logits) (..., n, n) toward a doubly stochastic matrix (mHC Eq. 9).

    M(0) = exp(logits). Each iteration normalizes the columns, then the rows. After the
    last step the rows sum to exactly 1 and the columns sum to almost 1.
    """
    M = torch.exp(logits - logits.amax(dim=(-2, -1), keepdim=True))   # same result, no overflow
    for _ in range(iters):
        M = M / M.sum(dim=-2, keepdim=True)
        M = M / M.sum(dim=-1, keepdim=True)
    return M


def mhc_update(x, h_pre, h_post, h_res, layer_fn):
    """One mHC residual step for an n-stream state x (..., n, d).

    layer input  = sum_j h_pre[j] x_j               (..., d)
    new stream i = sum_j h_res[i, j] x_j + h_post[i] * layer_fn(layer input)
    """
    h = torch.einsum("...n,...nd->...d", h_pre, x)
    out = layer_fn(h)
    return torch.einsum("...ij,...jd->...id", h_res, x) + h_post[..., None] * out[..., None, :]


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connection (Xie et al., 2025, Eqs. 7-9) around one sublayer.

    Initialization (a choice of this course, close to a Pre-Norm residual): H_res is
    close to I, H_pre is close to 1/n, and H_post is close to 1. The gating factors alpha
    start at 0.01, as in mHC Table 5.
    """

    def __init__(self, n: int, d: int, iters: int = 20, alpha_init: float = 0.01, eps: float = 1e-6):
        super().__init__()
        self.n, self.iters = n, iters
        self.norm = RMSNorm(n * d, eps, weight=False)
        self.phi = nn.Linear(n * d, 2 * n + n * n, bias=False)
        nn.init.normal_(self.phi.weight, std=0.02)
        self.alpha = nn.Parameter(torch.full((3,), alpha_init))
        self.b_pre = nn.Parameter(torch.full((n,), -math.log(n - 1)))         # sigmoid -> 1/n
        self.b_post = nn.Parameter(torch.zeros(n))                             # 2 sigmoid(0) = 1
        self.b_res = nn.Parameter(-4.0 * (1 - torch.eye(n)))                  # close to the identity

    def maps(self, x):
        n = self.n
        raw = self.phi(self.norm(x.flatten(-2)))
        r_pre, r_post, r_res = raw.split([n, n, n * n], dim=-1)
        h_pre = torch.sigmoid(self.alpha[0] * r_pre + self.b_pre)
        h_post = 2 * torch.sigmoid(self.alpha[1] * r_post + self.b_post)
        h_res = sinkhorn_knopp(self.alpha[2] * r_res.unflatten(-1, (n, n)) + self.b_res, self.iters)
        return h_pre, h_post, h_res

    def forward(self, x, layer_fn):
        h_pre, h_post, h_res = self.maps(x)
        self.last_h_res = h_res.detach()
        return mhc_update(x, h_pre, h_post, h_res, layer_fn)


# ----------------------------------------------------------------------------- model
@dataclass
class ModernConfig:
    vocab_size: int = 65
    block_size: int = 128          # maximum context length (size of the RoPE table)
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2             # GQA: n_kv_head = n_head is MHA, 1 is MQA
    n_embd: int = 128
    d_ff: int = 384                # SwiGLU width. 3 * d keeps the parameters of a GPT block (see notebook 06)
    head_dim: int | None = None    # default n_embd // n_head
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    qk_norm: bool = False
    bias: bool = False
    tie_embeddings: bool = True
    hc_streams: int = 1            # > 1 turns on mHC with this expansion rate n
    hc_iters: int = 20
    # Switches for the ablation of notebook 06. The defaults are the modern block.
    norm: str = "rms"              # "rms" or "layer" (LayerNorm without bias, as llmlab.gpt)
    pos: str = "rope"              # "rope" or "learned" (absolute position embedding, as llmlab.gpt)
    mlp: str = "swiglu"            # "swiglu" or "gelu" (two matrices, d_ff = 4 d in llmlab.gpt)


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
        self.self_attn = GQAttention(cfg.n_embd, cfg.n_head, cfg.n_kv_head, cfg.head_dim,
                                     cfg.qk_norm, cfg.bias, cfg.norm_eps)
        self.post_attention_layernorm = make_norm(cfg, cfg.n_embd)
        self.mlp = SwiGLU(cfg.n_embd, cfg.d_ff, cfg.bias) if cfg.mlp == "swiglu" else GeluMLP(cfg.n_embd, cfg.d_ff, cfg.bias)
        self.hc = cfg.hc_streams
        if self.hc > 1:
            self.hc_attn = HyperConnection(self.hc, cfg.n_embd, cfg.hc_iters, eps=cfg.norm_eps)
            self.hc_mlp = HyperConnection(self.hc, cfg.n_embd, cfg.hc_iters, eps=cfg.norm_eps)

    def forward(self, x, cos, sin, cache=None, layer=0):
        attn = lambda h: self.self_attn(self.input_layernorm(h), cos, sin, cache, layer)  # noqa: E731
        mlp = lambda h: self.mlp(self.post_attention_layernorm(h))                        # noqa: E731
        if self.hc == 1:
            x = x + attn(x)
            return x + mlp(x)
        x = self.hc_attn(x, attn)
        return self.hc_mlp(x, mlp)


class ModernGPT(nn.Module):
    """A Llama / Qwen3-style decoder. forward(idx, targets=None, kv_cache=None) -> (logits, loss)."""

    def __init__(self, cfg: ModernConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.head_dim or cfg.n_embd // cfg.n_head
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        self.blocks = nn.ModuleList([ModernBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm = make_norm(cfg, cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight
        cos, sin = rope_cache(self.head_dim, cfg.block_size, cfg.rope_theta)
        if cfg.pos == "learned":                      # cos = 1, sin = 0: RoPE becomes the identity
            cos, sin = torch.ones_like(cos), torch.zeros_like(sin)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, HyperConnection):
                continue
            if isinstance(m, (nn.Linear, nn.Embedding)) and not name.endswith("phi"):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for name, p in self.named_parameters():       # scaled init of the residual projections (GPT-2)
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * self.cfg.n_layer))

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.wpe is not None:     # same rule as llmlab.gpt.GPT.num_params
            n -= self.wpe.weight.numel()
        return n

    def new_cache(self, batch: int, max_len: int | None = None, dtype=None) -> KVCache:
        c = self.cfg
        return KVCache(c.n_layer, batch, c.n_kv_head, max_len or c.block_size, self.head_dim,
                       device=self.wte.weight.device, dtype=dtype or self.wte.weight.dtype)

    def forward(self, idx, targets=None, kv_cache: KVCache | None = None):
        B, T = idx.shape
        start = kv_cache.pos if kv_cache is not None else 0
        assert start + T <= self.cfg.block_size, f"position {start + T} > block_size {self.cfg.block_size}"
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(start, start + T, device=idx.device))
        if self.cfg.hc_streams > 1:                   # n copies of the embedding (HC §2.1)
            x = x[:, :, None].expand(B, T, self.cfg.hc_streams, x.size(-1)).contiguous()
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.rope_cos, self.rope_sin, kv_cache, i)
        if kv_cache is not None:
            kv_cache.advance(T)
        if self.cfg.hc_streams > 1:
            x = x.sum(dim=2)                           # HC §2.1: sum the streams before the final norm
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=True):
        """Sample tokens. With use_cache, the prompt runs once (prefill), then one token per step."""
        was_training = self.training
        self.eval()
        cache = self.new_cache(idx.size(0), min(self.cfg.block_size, idx.size(1) + max_new_tokens)) if use_cache else None
        logits, _ = self(idx, kv_cache=cache) if use_cache else self(idx[:, -self.cfg.block_size:])
        for _ in range(max_new_tokens):
            nxt = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(nxt, min(top_k, nxt.size(-1)))
                nxt[nxt < v[:, [-1]]] = -float("inf")
            tok = torch.multinomial(F.softmax(nxt, -1), 1) if temperature > 0 else nxt.argmax(-1, keepdim=True)
            idx = torch.cat([idx, tok], dim=1)
            if use_cache:
                logits, _ = self(tok, kv_cache=cache)
            else:
                logits, _ = self(idx[:, -self.cfg.block_size:])
        self.train(was_training)
        return idx

    @classmethod
    def from_hf(cls, hf_model, block_size: int = 2048) -> "ModernGPT":
        """Copy the weights of a Hugging Face LlamaForCausalLM or Qwen3ForCausalLM.

        Only plain RoPE (no rope scaling) and no attention bias are supported.
        """
        hc = hf_model.config
        rp = getattr(hc, "rope_parameters", None) or getattr(hc, "rope_scaling", None) or {}
        theta = rp.get("rope_theta", getattr(hc, "rope_theta", 10000.0))
        if rp.get("rope_type", rp.get("type", "default")) != "default":
            raise NotImplementedError("rope scaling is not supported")
        if getattr(hc, "attention_bias", False):
            raise NotImplementedError("attention bias is not supported")
        layer0 = hf_model.model.layers[0].self_attn
        cfg = ModernConfig(
            vocab_size=hc.vocab_size, block_size=block_size, n_layer=hc.num_hidden_layers,
            n_head=hc.num_attention_heads, n_kv_head=hc.num_key_value_heads, n_embd=hc.hidden_size,
            d_ff=hc.intermediate_size, head_dim=getattr(hc, "head_dim", None) or hc.hidden_size // hc.num_attention_heads,
            rope_theta=float(theta), norm_eps=hc.rms_norm_eps, qk_norm=hasattr(layer0, "q_norm"),
            tie_embeddings=bool(getattr(hc, "tie_word_embeddings", False)))
        model = cls(cfg)
        sd = {}
        for k, v in hf_model.state_dict().items():
            k = (k.replace("model.embed_tokens.", "wte.").replace("model.layers.", "blocks.")
                  .replace("model.norm.", "norm."))
            sd[k] = v
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not (cfg.tie_embeddings and m == "lm_head.weight")]
        if missing or [u for u in unexpected if "rotary" not in u]:
            raise RuntimeError(f"weight mismatch: missing {missing}, unexpected {unexpected}")
        return model.to(hf_model.device).eval()


# ----------------------------------------------------------------------------- training helper
def train_char_lm(model, steps=400, batch_size=32, lr=3e-3, seed=0, device="cpu", eval_every=None,
                  verbose=True):
    """Train any (logits, loss) model on Tiny Shakespeare characters, with the recipe of llmlab.gpt.

    Returns a dict with the final validation loss, the history, and the time in seconds.
    The same seed gives the same batches for every model, so a comparison is paired.
    """
    from .data import tiny_shakespeare
    from .gpt import CharTokenizer, estimate_loss, get_batch

    text = tiny_shakespeare()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]
    block = model.cfg.block_size
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    hist, train_losses = [], []
    eval_every = eval_every or max(1, steps // 4)
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(train, block, batch_size, device, generator=g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        train_losses.append(loss.item())
        if step % eval_every == 0 or step == steps:
            v = estimate_loss(model, val, block, device=device)
            hist.append((step, v))
            if verbose:
                print(f"  step {step:4d} | train {loss.item():.3f} | val {v:.3f} | {time.time() - t0:.0f}s")
    model.eval()
    return {"val": hist[-1][1], "hist": hist, "train": train_losses, "seconds": time.time() - t0}
