"""A Llama-style decoder that runs on a FLAT batch with a PAGED KV cache.

vLLM: ``vllm/model_executor/models/llama.py`` (the model) and
``vllm/v1/attention/backends/flash_attn.py`` (the attention backend).

The model has no batch dimension. The model runner gives it all the tokens of
all scheduled requests in one row of ``N`` tokens (the "flat batch"), their
positions, and an ``AttentionMetadata`` that says which tokens belong to which
request and where their keys and values go in the cache.

``MiniLlama.from_hf`` copies the weights of a Hugging Face ``LlamaForCausalLM``
(for example ``HuggingFaceTB/SmolLM2-135M``). Then the logits are the same as
the logits of ``transformers``, up to float rounding.

``paged_attention`` is plain PyTorch: it gathers the blocks of each request
with its block table, then calls ``F.scaled_dot_product_attention`` with a
mask. A real backend (FlashAttention, FlashInfer) reads the blocks inside the
kernel and never builds the gathered copy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = True


@dataclass
class AttentionMetadata:
    """What attention needs to know about the flat batch (vLLM: ``FlashAttentionMetadata``).

    R is the number of requests in the step, N the number of tokens.
    """

    slot_mapping: torch.Tensor     # (N,)   cache slot of each new token: block_id * block_size + offset
    block_tables: torch.Tensor     # (R, max_blocks) block ids of each request, padded with 0
    seq_lens: torch.Tensor         # (R,)   tokens in the cache after this step (context + new tokens)
    query_start_loc: torch.Tensor  # (R+1,) request r owns the flat tokens query_start_loc[r] ... [r+1]-1
    max_query_len: int


def write_to_kv_cache(k, v, k_cache, v_cache, slot_mapping) -> None:
    """Store the new keys and values. k, v: (N, h_kv, d). k_cache: (num_blocks, block_size, h_kv, d).

    vLLM: the ``reshape_and_cache_flash`` kernel. Slot s is block s // block_size, offset s % block_size.
    """
    k_cache.view(-1, *k_cache.shape[2:]).index_copy_(0, slot_mapping, k)
    v_cache.view(-1, *v_cache.shape[2:]).index_copy_(0, slot_mapping, v)


def paged_attention(q, k_cache, v_cache, md: AttentionMetadata, positions, scale: float):
    """Causal attention of the flat queries over the paged cache.

    q: (N, h, d). k_cache, v_cache: (num_blocks, block_size, h_kv, d). positions: (N,).
    Query token t of request r can read key j of the same request if j <= positions[t].
    Returns (N, h, d).
    """
    R = md.block_tables.size(0)
    N, h, d = q.shape
    k = k_cache[md.block_tables].flatten(1, 2)              # (R, max_blocks * block_size, h_kv, d)
    v = v_cache[md.block_tables].flatten(1, 2)
    S = k.size(1)
    q_lens = md.query_start_loc[1:] - md.query_start_loc[:-1]
    req = torch.repeat_interleave(torch.arange(R, device=q.device), q_lens)     # (N,) request of each token
    local = torch.arange(N, device=q.device) - md.query_start_loc[req]           # index inside its request
    qp = q.new_zeros(R, md.max_query_len, h, d)
    qp[req, local] = q
    pos = torch.zeros(R, md.max_query_len, dtype=torch.long, device=q.device)    # padded rows read key 0
    pos[req, local] = positions
    key_pos = torch.arange(S, device=q.device)
    mask = (key_pos[None, None, :] <= pos[:, :, None]) & (key_pos[None, None, :] < md.seq_lens[:, None, None])
    out = F.scaled_dot_product_attention(qp.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                         attn_mask=mask[:, None], scale=scale,
                                         enable_gqa=k.size(2) != h)
    return out.transpose(1, 2)[req, local]                  # (N, h, d)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (self.weight.float() * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


def rope_tables(head_dim, max_len, theta, device=None):
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    f = torch.arange(max_len, dtype=torch.float32, device=device)[:, None] * inv[None]
    emb = torch.cat([f, f], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x: (N, h, d). cos, sin: (N, d), already gathered at the positions of the tokens."""
    x1, x2 = x.chunk(2, -1)
    return x * cos[:, None] + torch.cat([-x2, x1], -1) * sin[:, None]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.h_kv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.h * self.d, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.h_kv * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.h_kv * self.d, bias=False)
        self.o_proj = nn.Linear(self.h * self.d, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, positions, kv_cache, md, attn_fn):
        N = x.size(0)
        q = apply_rope(self.q_proj(x).view(N, self.h, self.d), cos, sin)
        k = apply_rope(self.k_proj(x).view(N, self.h_kv, self.d), cos, sin)
        v = self.v_proj(x).view(N, self.h_kv, self.d)
        k_cache, v_cache = kv_cache
        write_to_kv_cache(k, v, k_cache, v_cache, md.slot_mapping)   # write first, then read
        y = attn_fn(q, k_cache, v_cache, md, positions, 1.0 / math.sqrt(self.d))
        return self.o_proj(y.reshape(N, self.h * self.d))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, positions, kv_cache, md, attn_fn):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, positions, kv_cache, md, attn_fn)
        return x + self.mlp(self.post_attention_layernorm(x))


class MiniLlama(nn.Module):
    """forward(input_ids (N,), positions (N,), kv_caches, md) -> hidden states (N, hidden_size)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        # The RoPE tables stay in float32 on purpose: they are not buffers, so .to(torch.bfloat16)
        # does not round them. forward() moves them to the device of the model once.
        self._rope = rope_tables(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.attn_fn = paged_attention          # a notebook exercise can replace it

    @property
    def device(self):
        return self.embed_tokens.weight.device

    @property
    def dtype(self):
        return self.embed_tokens.weight.dtype

    def forward(self, input_ids, positions, kv_caches, md: AttentionMetadata):
        x = self.embed_tokens(input_ids)
        if self._rope[0].device != x.device:
            self._rope = tuple(t.to(x.device) for t in self._rope)
        cos, sin = self._rope[0][positions].to(x.dtype), self._rope[1][positions].to(x.dtype)
        for layer, kv in zip(self.layers, kv_caches):
            x = layer(x, cos, sin, positions, kv, md, self.attn_fn)
        return self.norm(x)

    def compute_logits(self, hidden):
        return self.lm_head(hidden)

    @classmethod
    def from_hf(cls, hf_model) -> "MiniLlama":
        """Copy the weights of a Hugging Face ``LlamaForCausalLM`` (no rope scaling, no biases)."""
        hc = hf_model.config
        rp = getattr(hc, "rope_parameters", None) or getattr(hc, "rope_scaling", None) or {}
        if rp.get("rope_type", rp.get("type", "default")) != "default":
            raise NotImplementedError("rope scaling is not supported")
        theta = rp.get("rope_theta", getattr(hc, "rope_theta", 10000.0))
        cfg = ModelConfig(
            vocab_size=hc.vocab_size, hidden_size=hc.hidden_size, intermediate_size=hc.intermediate_size,
            num_hidden_layers=hc.num_hidden_layers, num_attention_heads=hc.num_attention_heads,
            num_key_value_heads=hc.num_key_value_heads,
            head_dim=getattr(hc, "head_dim", None) or hc.hidden_size // hc.num_attention_heads,
            rope_theta=float(theta), rms_norm_eps=hc.rms_norm_eps,
            max_position_embeddings=hc.max_position_embeddings,
            tie_word_embeddings=bool(getattr(hc, "tie_word_embeddings", False)))
        model = cls(cfg)
        sd = {k.removeprefix("model."): v for k, v in hf_model.state_dict().items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not (cfg.tie_word_embeddings and m == "lm_head.weight")]
        if missing or [u for u in unexpected if "rotary" not in u]:
            raise RuntimeError(f"weight mismatch: missing {missing}, unexpected {unexpected}")
        return model.to(device=hf_model.device, dtype=hf_model.dtype).eval()


def tiny_config(vocab_size=128, n_layer=2) -> ModelConfig:
    """A random 2-layer model with the SmolLM2 shapes per head. For fast unit tests."""
    return ModelConfig(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=n_layer,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024)


def make_tiny_model(seed: int = 0, vocab_size: int = 128, n_layer: int = 2) -> MiniLlama:
    """A random tiny model with a fixed seed. A module-level function, so a spawned process can build it."""
    torch.manual_seed(seed)
    m = MiniLlama(tiny_config(vocab_size, n_layer))
    for p in m.parameters():
        nn.init.normal_(p, std=0.2) if p.dim() > 1 else None
    return m.eval()


@torch.no_grad()
def logits_contiguous(model: MiniLlama, input_ids: list[int]) -> torch.Tensor:
    """The logits (T, V) of one sequence, with the whole sequence in ONE cache block (no paging)."""
    T = len(input_ids)
    shape = (1, T, model.cfg.num_key_value_heads, model.cfg.head_dim)
    caches = [(torch.zeros(shape, dtype=model.dtype, device=model.device),
               torch.zeros(shape, dtype=model.dtype, device=model.device)) for _ in model.layers]
    dev = model.device
    md = AttentionMetadata(slot_mapping=torch.arange(T, device=dev), block_tables=torch.zeros(1, 1, dtype=torch.long, device=dev),
                           seq_lens=torch.tensor([T], device=dev), query_start_loc=torch.tensor([0, T], device=dev),
                           max_query_len=T)
    ids = torch.tensor(input_ids, device=dev)
    return model.compute_logits(model(ids, torch.arange(T, device=dev), caches, md))
