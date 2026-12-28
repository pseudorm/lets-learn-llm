"""Memory footprint, weight offloading, and KV cache tiering (notebook 18).

Sections of this module:

1. Hardware numbers and model shapes.
2. The memory budget calculator (weights, KV cache, activations, CUDA graphs).
3. Weight streaming: a double-buffered layer loop and its timing model.
4. A FlexGen-style cost model for decoding with offloaded weights.
5. A paged KV block manager with prefix caching, and a CPU tier for it.
6. A tiny prefix-cache engine that serves a Hugging Face model with the manager.
7. Load or compute again: break-even cost model.

Section 5 duplicates the design of the ``KVCacheManager`` of notebook 16
(``llmlab/minivllm/kv_cache_manager.py``): 16-token blocks, chained block
hashes, a free queue in LRU order, and lazy eviction. This module does not
import ``llmlab.minivllm``, so notebook 18 runs without notebook 16.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import pickle
import random
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

# ---------------------------------------------------------------------------
# 1. Hardware numbers and model shapes
# ---------------------------------------------------------------------------

GB = 1e9
GiB = 2**30

# NVIDIA L40S: 48 GB GDDR6 at 864 GB/s. BF16 Tensor Core 362 TFLOP/s dense (733 with
# sparsity). PCIe Gen4 x16: 64 GB/s bidirectional, so 32 GB/s in each direction.
# These are data-sheet peaks. The GPU cells of notebook 18 measure the real values.
L40S = dict(name="NVIDIA L40S", mem_bytes=48e9, mem_bw=864e9, bf16_flops=362e12, pcie_bw=32e9)

# Links that a KV block or a weight can cross, in bytes/s in ONE direction.
LINKS = {
    "GDDR6 on the L40S (no transfer)": 864e9,
    "NVLink-C2C (GH200, 900 GB/s both ways)": 450e9,
    "PCIe Gen4 x16 (L40S to CPU)": 32e9,
    "network, g6e.2xlarge burst (20 Gbps)": 20e9 / 8,
    "network, g6e.2xlarge baseline (5 Gbps)": 5e9 / 8,
}


@dataclass(frozen=True)
class ModelShape:
    """The shape of a dense decoder-only Transformer with SwiGLU and RMSNorm."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab: int
    tie_embeddings: bool = True
    qkv_bias: bool = False
    qk_norm: bool = False
    kv_kind: str = "gqa"          # "mha", "gqa", or "mla"
    kv_rank: int = 0              # MLA latent size d_c
    rope_dim: int = 0             # MLA decoupled RoPE key size

    @classmethod
    def from_hf_config(cls, cfg, name: str = "") -> "ModelShape":
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        mt = getattr(cfg, "model_type", "")
        return cls(name or getattr(cfg, "_name_or_path", mt), cfg.num_hidden_layers, cfg.hidden_size,
                   cfg.num_attention_heads, cfg.num_key_value_heads, hd, cfg.intermediate_size,
                   cfg.vocab_size, bool(cfg.tie_word_embeddings),
                   qkv_bias=mt == "qwen2" or bool(getattr(cfg, "attention_bias", False)),
                   qk_norm=mt.startswith("qwen3"))


# Shapes from the config.json files on the Hugging Face Hub.
QWEN3_8B = ModelShape("Qwen3-8B", 36, 4096, 32, 8, 128, 12288, 151936, tie_embeddings=False, qk_norm=True)
QWEN3_32B = ModelShape("Qwen3-32B", 64, 5120, 64, 8, 128, 25600, 151936, tie_embeddings=False, qk_norm=True)
QWEN3_06B = ModelShape("Qwen3-0.6B", 28, 1024, 16, 8, 128, 3072, 151936, tie_embeddings=True, qk_norm=True)
# The attention shape of Llama-2-7B: MHA, 32 layers, 32 heads of 128.
LLAMA2_7B = ModelShape("Llama-2-7B", 32, 4096, 32, 32, 128, 11008, 32000, tie_embeddings=False, kv_kind="mha")


# ---------------------------------------------------------------------------
# 2. The memory budget calculator
# ---------------------------------------------------------------------------


def param_count(m: ModelShape) -> int:
    """The number of weights of a dense Llama/Qwen-style model."""
    q = m.d_model * m.n_heads * m.head_dim
    kv = 2 * m.d_model * m.n_kv_heads * m.head_dim
    o = m.n_heads * m.head_dim * m.d_model
    bias = (m.n_heads + 2 * m.n_kv_heads) * m.head_dim if m.qkv_bias else 0
    mlp = 3 * m.d_model * m.d_ff
    norms = 2 * m.d_model + (2 * m.head_dim if m.qk_norm else 0)
    embed = m.vocab * m.d_model * (1 if m.tie_embeddings else 2)
    return embed + m.n_layers * (q + kv + o + bias + mlp + norms) + m.d_model


def kv_bytes_per_token(m: ModelShape, bytes_per_el: float = 2.0) -> float:
    """KV cache bytes for ONE token of context, summed over all layers."""
    if m.kv_kind == "mla":
        return m.n_layers * (m.kv_rank + m.rope_dim) * bytes_per_el
    heads = m.n_heads if m.kv_kind == "mha" else m.n_kv_heads
    return 2 * m.n_layers * heads * m.head_dim * bytes_per_el


def activation_bytes(m: ModelShape, n_tokens: int, bytes_per_el: float = 2.0) -> float:
    """A model of the peak activation memory of one forward pass over ``n_tokens`` tokens.

    In a SwiGLU block the peak is in the MLP: the gate, the up projection, and the
    activated gate (3 d_ff values per token) are alive together with about 4 vectors
    of width d (the residual, the normed input, the attention output, the output).
    The logits of the sampled positions are not counted.
    """
    return n_tokens * (3 * m.d_ff + 4 * m.d_model) * bytes_per_el


class PeakMemory(TorchDispatchMode):
    """Track the peak bytes of all tensors that the code inside the ``with`` block creates.

    Each new tensor storage adds its size. A ``weakref.finalize`` subtracts it when the
    storage is freed. Storages in ``exclude`` (the weights) are not counted. This works
    on CPU, where ``torch.cuda.max_memory_allocated`` does not exist.
    """

    def __init__(self, exclude=()):
        super().__init__()
        self.live = self.peak = 0
        self.seen = {t.untyped_storage().data_ptr() for t in exclude}

    def _free(self, key, n):
        self.live -= n
        self.seen.discard(key)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        import weakref
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor) and t.device.type != "meta":
                st = t.untyped_storage()
                key, n = st.data_ptr(), st.nbytes()
                if n == 0 or key in self.seen:
                    continue
                self.seen.add(key)
                self.live += n
                weakref.finalize(st, self._free, key, n)
                self.peak = max(self.peak, self.live)
        return out


def memory_budget(m: ModelShape, gpu_bytes: float = 48e9, util: float = 0.92,
                  weight_bytes: float = 2.0, kv_bytes: float = 2.0, act_bytes: float = 2.0,
                  max_num_batched_tokens: int = 8192, cuda_graph_bytes: float = 0.5 * GiB) -> dict:
    """Split the GPU memory as vLLM does: what is left after the fixed parts is the KV pool."""
    out = {
        "usable": util * gpu_bytes,
        "weights": param_count(m) * weight_bytes,
        "activations": activation_bytes(m, max_num_batched_tokens, act_bytes),
        "cuda_graphs": cuda_graph_bytes,
    }
    out["kv_pool"] = out["usable"] - out["weights"] - out["activations"] - out["cuda_graphs"]
    out["kv_per_token"] = kv_bytes_per_token(m, kv_bytes)
    return out


def max_concurrent_requests(budget: dict, context_len: int, block_size: int = 16) -> int:
    """How many requests of ``context_len`` tokens fit in the KV pool at the same time."""
    if budget["kv_pool"] <= 0:
        return 0
    per_request = math.ceil(context_len / block_size) * block_size * budget["kv_per_token"]
    return int(budget["kv_pool"] // per_request)


# ---------------------------------------------------------------------------
# 3. Weight streaming
# ---------------------------------------------------------------------------


def run_layers(n_layers: int, load, compute, x, prefetch: bool = True):
    """Run ``n_layers`` layers whose weights must be loaded first.

    ``load(i)`` returns the weights of layer i on the compute device.
    ``compute(i, w, x)`` returns the output of layer i. With ``prefetch``, a
    background thread loads layer i+1 while layer i computes (double buffering:
    at most two layers are on the device at the same time).
    """
    if not prefetch:
        for i in range(n_layers):
            x = compute(i, load(i), x)
        return x
    with ThreadPoolExecutor(max_workers=1) as ex:
        nxt = ex.submit(load, 0)
        for i in range(n_layers):
            w = nxt.result()
            if i + 1 < n_layers:
                nxt = ex.submit(load, i + 1)
            x = compute(i, w, x)
    return x


def streaming_time(n_layers: int, t_load: float, t_compute: float, prefetch: bool = True) -> float:
    """Time of ``run_layers`` when each load takes ``t_load`` and each compute ``t_compute``."""
    if not prefetch:
        return n_layers * (t_load + t_compute)
    return t_load + (n_layers - 1) * max(t_load, t_compute) + t_compute


# ---------------------------------------------------------------------------
# 4. FlexGen-style cost model for decoding with offloaded weights
# ---------------------------------------------------------------------------


@dataclass
class OffloadPolicy:
    """FlexGen's placement variables for weights, with the KV cache on the GPU.

    ``w_gpu`` is the fraction of each layer's weights that stays on the GPU
    (FlexGen's w_g). The rest (w_c = 1 - w_g) is on the CPU and crosses the link
    once per decode step. ``batch`` is the effective batch (FlexGen's block size).
    """

    batch: int
    w_gpu: float


def decode_step_time(m: ModelShape, policy: OffloadPolicy, context_len: int, hw: dict = L40S,
                     bytes_per_el: float = 2.0, mfu: float = 0.5, link_eff: float = 0.8) -> float:
    """Seconds for one decode step of ``policy.batch`` sequences (all layers).

    Per layer (FlexGen, Section 4.3, with perfect overlap):
        T_layer = max(load from CPU, compute on GPU)
        load    = (1 - w_gpu) * layer weight bytes / (link_eff * link bandwidth)
        compute = max(FLOPs / (mfu * peak FLOP/s), bytes read from GPU memory / memory bandwidth)
    The GPU reads all weights of the layer (resident or just streamed in) and the
    KV cache of the batch from its own memory.
    """
    w_layer = (param_count(m) - m.vocab * m.d_model * (1 if m.tie_embeddings else 2)) / m.n_layers * bytes_per_el
    kv_layer = kv_bytes_per_token(m, bytes_per_el) / m.n_layers
    load = (1 - policy.w_gpu) * w_layer / (link_eff * hw["pcie_bw"])
    flops = 2 * policy.batch * w_layer / bytes_per_el
    hbm = w_layer + policy.batch * context_len * kv_layer
    compute = max(flops / (mfu * hw["bf16_flops"]), hbm / hw["mem_bw"])
    return m.n_layers * max(load, compute)


def gpu_bytes_needed(m: ModelShape, policy: OffloadPolicy, context_len: int, bytes_per_el: float = 2.0) -> float:
    """GPU memory of a policy: the resident weights, two streaming buffers, and the KV cache."""
    w_all = param_count(m) * bytes_per_el
    w_layer = w_all / m.n_layers
    return policy.w_gpu * w_all + 2 * (1 - policy.w_gpu) * w_layer + \
        policy.batch * context_len * kv_bytes_per_token(m, bytes_per_el)


def search_policy(m: ModelShape, context_len: int, gpu_bytes: float = 0.9 * 48e9, hw: dict = L40S,
                  batches=(1, 2, 4, 8, 16, 32, 64, 128, 256), steps: int = 20, **kw):
    """A grid search over (batch, w_gpu) for the highest throughput that fits on the GPU.

    FlexGen solves a linear program over 9 placement variables for each (batch) choice.
    One variable (w_gpu) is small enough for a grid. Returns (policy, tokens/s).
    """
    best = (None, 0.0)
    for b in batches:
        for k in range(steps, -1, -1):          # on a tie, keep more weights on the GPU
            p = OffloadPolicy(b, k / steps)
            if gpu_bytes_needed(m, p, context_len) > gpu_bytes:
                continue
            tps = b / decode_step_time(m, p, context_len, hw, **kw)
            if tps > best[1]:
                best = (p, tps)
    return best


# ---------------------------------------------------------------------------
# 5. A paged KV block manager with prefix caching, and a CPU tier
# ---------------------------------------------------------------------------

NONE_HASH = hashlib.sha256(b"llmlab-offload-none-hash").digest()


def hash_block_tokens(parent_hash: bytes | None, block_token_ids) -> bytes:
    """sha256 of (parent hash, token ids): the hash of a block depends on ALL tokens before it."""
    return hashlib.sha256(pickle.dumps((parent_hash or NONE_HASH, tuple(block_token_ids)))).digest()


def hash_request_blocks(token_ids, block_size: int = 16) -> list[bytes]:
    hashes, parent = [], None
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        parent = hash_block_tokens(parent, token_ids[start:start + block_size])
        hashes.append(parent)
    return hashes


@dataclass
class Req:
    """The part of a request that the KV manager needs."""

    request_id: str
    token_ids: list
    block_size: int = 16
    num_computed_tokens: int = 0

    def __post_init__(self):
        self.token_ids = list(self.token_ids)
        self.block_hashes = hash_request_blocks(self.token_ids, self.block_size)

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)


@dataclass(eq=False)
class KVBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None
    parent_hash: bytes | None = None     # the hash of the block before it (None for the first block)


class BlockPool:
    """GPU blocks, the free queue in LRU order, and the map from hash to cached block.

    A freed block keeps its hash and stays a valid cache entry until
    ``get_new_blocks`` reuses it (lazy eviction). At that moment the pool calls
    ``on_evict(block)``. This is the hook where a CPU tier copies the block out.
    """

    def __init__(self, num_blocks: int, on_evict=None):
        self.num_blocks = num_blocks
        self.blocks = [KVBlock(i) for i in range(num_blocks)]
        self.free_queue: OrderedDict[int, KVBlock] = OrderedDict((b.block_id, b) for b in self.blocks)
        self.cached: dict[bytes, KVBlock] = {}
        self.on_evict = on_evict
        self.num_evictions = 0

    def num_free(self) -> int:
        return len(self.free_queue)

    def get_new_blocks(self, n: int) -> list[KVBlock]:
        if n > self.num_free():
            raise ValueError(f"cannot get {n} blocks: only {self.num_free()} are free")
        out = []
        for _ in range(n):
            _, b = self.free_queue.popitem(last=False)
            if b.block_hash is not None:
                if self.cached.get(b.block_hash) is b:
                    if self.on_evict is not None:
                        self.on_evict(b)
                    del self.cached[b.block_hash]
                b.block_hash = b.parent_hash = None
                self.num_evictions += 1
            b.ref_cnt = 1
            out.append(b)
        return out

    def touch(self, blocks) -> None:
        for b in blocks:
            if b.ref_cnt == 0:
                del self.free_queue[b.block_id]
            b.ref_cnt += 1

    def free_blocks(self, blocks) -> None:
        for b in blocks:
            b.ref_cnt -= 1
            assert b.ref_cnt >= 0
            if b.ref_cnt == 0:
                self.free_queue[b.block_id] = b

    def cache_block(self, b: KVBlock, h: bytes, parent: bytes | None) -> None:
        if b.block_hash is None:
            b.block_hash, b.parent_hash = h, parent
            self.cached.setdefault(h, b)


class AsyncCopier:
    """Copies blocks between two KV tensors on a background thread, in submission order.

    On CUDA, the copies run on their own CUDA stream with ``non_blocking=True`` from
    or to pinned memory, so they overlap with the compute stream. On CPU, the thread
    runs ``Tensor.copy_``, which releases the GIL. ``copy`` returns a ``Future``.

    ``link_bw`` (bytes/s) simulates a slow link: a copy of n bytes then takes at least
    n / link_bw seconds. The bytes that cross the link are those of the smaller dtype
    of the two tensors (a quantized tier stores and moves fewer bytes).
    """

    def __init__(self, device="cpu", link_bw: float | None = None):
        self.device = torch.device(device)
        self.link_bw = link_bw
        self.ex = ThreadPoolExecutor(max_workers=1)
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.bytes_copied = 0
        self.num_copies = 0

    def copy(self, src, src_ids, dst, dst_ids) -> Future:
        self.num_copies += len(src_ids)
        if src is None or dst is None or not src_ids:
            f = Future()
            f.set_result(None)
            return f
        nbytes = len(src_ids) * src[0].numel() * min(src.element_size(), dst.element_size())
        self.bytes_copied += nbytes
        ready = None
        if self.stream is not None:
            # The copy must see all earlier writes of the caller's stream (the model's KV writes).
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))

        def job():
            t0 = time.perf_counter()
            if self.stream is not None:
                self.stream.wait_event(ready)
                with torch.cuda.stream(self.stream):
                    for s, d in zip(src_ids, dst_ids):
                        dst[d].copy_(src[s], non_blocking=True)
                    done = torch.cuda.Event()
                    done.record(self.stream)
                done.synchronize()
            else:
                for s, d in zip(src_ids, dst_ids):
                    dst[d].copy_(src[s])
            if self.link_bw:
                time.sleep(max(0.0, nbytes / self.link_bw - (time.perf_counter() - t0)))
        return self.ex.submit(job)


def make_kv_tensor(num_blocks: int, kv_shape, dtype=torch.float32, device="cpu", pin=False):
    """One tensor for all blocks: (num_blocks, n_layers, 2, n_kv_heads, block_size, head_dim)."""
    if kv_shape is None:
        return None
    t = torch.zeros((num_blocks, *kv_shape), dtype=dtype, device=device)
    return t.pin_memory() if pin else t


class KVCacheManager:
    """GPU-only paged KV cache manager with prefix caching (the design of notebook 16).

    The engine calls ``get_computed_blocks(req)``, then ``allocate_slots(req, n, blocks)``,
    then ``wait_for_transfers(req)`` before the forward pass, then ``free(req)``.
    """

    def __init__(self, num_blocks: int, block_size: int = 16, kv_shape=None,
                 dtype=torch.float32, device="cpu", tail_first: bool = True):
        self.block_size = block_size
        self.tail_first = tail_first          # free the end of a prompt first, as vLLM does
        self.device = torch.device(device)
        self.pool = BlockPool(num_blocks, on_evict=self.on_gpu_evict)
        self.kv = make_kv_tensor(num_blocks, kv_shape, dtype, device)
        self.req_to_blocks: dict[str, list[KVBlock]] = {}
        self.stats = dict(query_tokens=0, gpu_hit_tokens=0, cpu_hit_tokens=0)

    # -- hooks for a second tier (no-ops here) ---------------------------------
    def on_gpu_evict(self, block: KVBlock) -> None:
        """Called just before a cached GPU block loses its content."""

    def wait_for_transfers(self, req: Req) -> None:
        """Block until the loads that the next forward pass of ``req`` needs are done."""

    def wait_for_stores(self) -> None:
        """Block until the evicted blocks are copied out. Call it before the KV writes of a step."""

    # -- lookup and allocation ---------------------------------------------------
    def max_hit_blocks(self, req: Req) -> int:
        # At least one token must run through the model to give the logits.
        return (req.num_tokens - 1) // self.block_size

    def find_gpu_hit(self, req: Req) -> list[KVBlock]:
        hit = []
        for h in req.block_hashes[: self.max_hit_blocks(req)]:
            b = self.pool.cached.get(h)
            if b is None:
                break
            hit.append(b)
        return hit

    def get_computed_blocks(self, req: Req) -> tuple[list[KVBlock], int]:
        blocks = self.find_gpu_hit(req)
        self.stats["query_tokens"] += req.num_tokens
        self.stats["gpu_hit_tokens"] += len(blocks) * self.block_size
        return blocks, len(blocks) * self.block_size

    def allocate_slots(self, req: Req, num_new_tokens: int, new_computed_blocks=None):
        new_computed_blocks = new_computed_blocks or []
        bs = self.block_size
        blocks = self.req_to_blocks.setdefault(req.request_id, [])
        total = req.num_computed_tokens + len(new_computed_blocks) * bs + num_new_tokens
        n_new = max(0, -(-total // bs) - len(blocks) - len(new_computed_blocks))
        evictable_hits = sum(1 for b in new_computed_blocks if b.ref_cnt == 0)
        if n_new > self.pool.num_free() - evictable_hits:
            return None
        self.pool.touch(new_computed_blocks)
        blocks.extend(new_computed_blocks)
        new = self.pool.get_new_blocks(n_new)
        blocks.extend(new)
        hashes = req.block_hashes
        for i in range(min(total // bs, len(hashes))):      # register the full blocks
            self.pool.cache_block(blocks[i], hashes[i], hashes[i - 1] if i else None)
        return new

    def free(self, req: Req) -> None:
        blocks = self.req_to_blocks.pop(req.request_id, [])
        self.pool.free_blocks(reversed(blocks) if self.tail_first else blocks)

    def block_ids(self, req: Req) -> list[int]:
        return [b.block_id for b in self.req_to_blocks.get(req.request_id, [])]


# -- eviction policies of the CPU tier ------------------------------------------


class LRUPolicy:
    """Least recently used. ``order`` is in eviction order: the front is evicted first."""

    def __init__(self):
        self.order: OrderedDict[bytes, None] = OrderedDict()
        self.parent: dict[bytes, bytes | None] = {}

    def insert(self, h: bytes, parent: bytes | None) -> None:
        self.order[h] = None
        self.parent[h] = parent

    def touch(self, h: bytes) -> None:
        self.order.move_to_end(h)

    def remove(self, h: bytes) -> None:
        del self.order[h]
        del self.parent[h]

    def victim(self, protected) -> bytes | None:
        return next((h for h in self.order if h not in protected), None)


class TreeLRUPolicy(LRUPolicy):
    """Evict the least recently used LEAF of the prefix tree.

    The hashes are chained, so a lookup stops at the first missing block. A block
    whose parent is gone cannot be reached by any lookup. Evicting leaves first keeps
    every stored block reachable (RadixAttention, Zheng et al., 2024, Section 3).
    A child can arrive before its parent (the GPU evicts the tail of a prompt first),
    so the child count of a hash is kept even while the hash itself is not stored.
    """

    def __init__(self):
        super().__init__()
        self.n_children: dict[bytes, int] = {}

    def insert(self, h, parent):
        super().insert(h, parent)
        if parent is not None:
            self.n_children[parent] = self.n_children.get(parent, 0) + 1

    def remove(self, h):
        p = self.parent[h]
        super().remove(h)
        if p is not None:
            self.n_children[p] -= 1
            if self.n_children[p] == 0:
                del self.n_children[p]

    def victim(self, protected):
        for h in self.order:
            if h not in protected and self.n_children.get(h, 0) == 0:
                return h
        return super().victim(protected)


POLICIES = {"lru": LRUPolicy, "tree": TreeLRUPolicy}


class CPUTier:
    """Blocks in CPU memory, found by hash. Full: evict by policy."""

    def __init__(self, num_blocks: int, kv_shape=None, policy="lru", dtype=torch.float32, pin=False):
        self.num_blocks = num_blocks
        self.kv = make_kv_tensor(num_blocks, kv_shape, dtype, "cpu", pin)
        self.slot: dict[bytes, int] = {}
        self.free_slots = list(range(num_blocks - 1, -1, -1))
        self.policy = POLICIES[policy]() if isinstance(policy, str) else policy
        self.pinned: dict[bytes, int] = {}      # hash -> number of pending loads
        self.num_evictions = 0

    def __contains__(self, h) -> bool:
        return h in self.slot

    def __len__(self) -> int:
        return len(self.slot)

    def touch(self, h) -> None:
        self.policy.touch(h)

    def allocate(self, h: bytes, parent: bytes | None) -> int | None:
        """Give ``h`` a slot. Evict a block if the tier is full. None if all blocks are pinned."""
        if not self.free_slots:
            v = self.policy.victim(self.pinned)
            if v is None:
                return None
            self.policy.remove(v)
            self.free_slots.append(self.slot.pop(v))
            self.num_evictions += 1
        s = self.free_slots.pop()
        self.slot[h] = s
        self.policy.insert(h, parent)
        return s

    def pin(self, h) -> None:
        self.pinned[h] = self.pinned.get(h, 0) + 1

    def unpin(self, h) -> None:
        self.pinned[h] -= 1
        if self.pinned[h] == 0:
            del self.pinned[h]


class TieredKVCacheManager(KVCacheManager):
    """``KVCacheManager`` with a CPU tier behind the GPU pool.

    * Store: when a cached GPU block is evicted, its data is copied to the CPU tier
      (asynchronously). The GPU block gets new data only after the copy is done.
    * Load: after the GPU prefix hit ends, the lookup continues in the CPU tier. Each
      CPU hit gets a GPU block and an asynchronous copy back. The engine waits for
      the copies just before the forward pass.
    """

    def __init__(self, num_blocks: int, num_cpu_blocks: int, block_size: int = 16, kv_shape=None,
                 dtype=torch.float32, device="cpu", policy="lru", tail_first: bool = True,
                 cpu_dtype=None, link_bw: float | None = None):
        super().__init__(num_blocks, block_size, kv_shape, dtype, device, tail_first)
        pin = self.device.type == "cuda"
        self.cpu = CPUTier(num_cpu_blocks, kv_shape, policy, cpu_dtype or dtype, pin)
        self.copier = AsyncCopier(device, link_bw)
        self.pending_stores: list[Future] = []
        self.pending_loads: dict[str, tuple[Future, list[bytes]]] = {}
        self.stats.update(stores=0, loads=0)

    def on_gpu_evict(self, block: KVBlock) -> None:
        h = block.block_hash
        if h in self.cpu:
            self.cpu.touch(h)
            return
        slot = self.cpu.allocate(h, block.parent_hash)
        if slot is None:
            return
        self.pending_stores.append(self.copier.copy(self.kv, [block.block_id], self.cpu.kv, [slot]))
        self.stats["stores"] += 1

    def get_computed_blocks(self, req: Req) -> tuple[list[KVBlock], int]:
        blocks, n = super().get_computed_blocks(req)
        hits = []
        for h in req.block_hashes[len(blocks): self.max_hit_blocks(req)]:
            if h not in self.cpu:
                break
            hits.append(h)
        self.pool.touch(blocks)                       # protect the GPU hits from eviction
        hits = hits[: self.pool.num_free()]
        for h in (reversed(hits) if self.tail_first else hits):   # protect the CPU hits from eviction
            self.cpu.touch(h)
            self.cpu.pin(h)
        new = self.pool.get_new_blocks(len(hits))     # this can evict (and store) other blocks
        self.pool.free_blocks(blocks)
        for i, (b, h) in enumerate(zip(new, hits)):
            j = len(blocks) + i
            self.pool.cache_block(b, h, req.block_hashes[j - 1] if j else None)
        if hits:
            fut = self.copier.copy(self.cpu.kv, [self.cpu.slot[h] for h in hits],
                                   self.kv, [b.block_id for b in new])
            self.pending_loads[req.request_id] = (fut, hits)
            self.stats["loads"] += len(hits)
        self.pool.free_blocks(new)                    # now they look like GPU cache hits
        self.stats["cpu_hit_tokens"] += len(hits) * self.block_size
        return blocks + new, n + len(hits) * self.block_size

    def evict_all_to_cpu(self) -> None:
        """Move every cached GPU block that no request uses to the CPU tier, and wait.

        A dummy request with no hashes takes all free blocks: this evicts (and stores)
        each cached block. Then the dummy frees them again as empty blocks.
        """
        dummy = Req("_evict_all", [], self.block_size)
        n = self.pool.num_free()
        if n and self.allocate_slots(dummy, n * self.block_size) is not None:
            self.wait_for_stores()
            self.free(dummy)

    def reachable_fraction(self) -> float:
        """The fraction of CPU blocks that a lookup can reach: all their parents are cached too."""
        if not len(self.cpu):
            return 1.0
        present = set(self.cpu.slot) | set(self.pool.cached)
        parent = dict(self.cpu.policy.parent)
        parent.update({h: b.parent_hash for h, b in self.pool.cached.items()})
        ok = 0
        for h in self.cpu.slot:
            p = parent[h]
            while p is not None and p in present:
                p = parent[p]
            ok += p is None
        return ok / len(self.cpu)

    def wait_for_stores(self) -> None:
        for f in self.pending_stores:
            f.result()
        self.pending_stores.clear()

    def wait_for_transfers(self, req: Req) -> None:
        if req.request_id in self.pending_loads:
            fut, hits = self.pending_loads.pop(req.request_id)
            fut.result()
            for h in hits:
                self.cpu.unpin(h)


# -- a request trace for the eviction experiments --------------------------------


def make_trace(n_requests: int = 1500, n_docs: int = 40, doc_blocks: int = 16, sys_blocks: int = 4,
               p_follow: float = 0.5, zipf: float = 0.8, block_size: int = 16, seed: int = 0):
    """Token lists of a chat workload: a system prompt, one of ``n_docs`` documents (Zipf
    popularity), and a question. With probability ``p_follow`` a request continues one
    of the last 30 conversations instead (multi-turn: the old turns are its prefix)."""
    rng = random.Random(seed)
    w = [1 / (i + 1) ** zipf for i in range(n_docs)]
    nxt = iter(range(10_000, 10**9))
    sys_toks = [next(nxt) for _ in range(sys_blocks * block_size)]
    docs = [[next(nxt) for _ in range(doc_blocks * block_size)] for _ in range(n_docs)]
    convs, trace = [], []
    for _ in range(n_requests):
        turn = [next(nxt) for _ in range(rng.randint(2, 6) * block_size + rng.randint(1, 15))]
        if convs and rng.random() < p_follow:
            i = rng.randrange(max(0, len(convs) - 30), len(convs))
            toks = convs[i] + turn
            convs[i] = toks if len(toks) < 40 * block_size else convs[i]
        else:
            toks = sys_toks + docs[rng.choices(range(n_docs), w)[0]] + turn
            convs.append(toks)
        trace.append(toks)
    return trace


def replay(manager: KVCacheManager, trace, block_size: int = 16) -> dict:
    """Run a list of prompts through a manager (prefill only, one at a time). Return the hit rates."""
    for i, toks in enumerate(trace):
        r = Req(f"r{i}", toks, block_size)
        blocks, n = manager.get_computed_blocks(r)
        if manager.allocate_slots(r, r.num_tokens - n, blocks) is None:
            raise RuntimeError("the GPU pool is too small for one request")
        manager.wait_for_transfers(r)
        manager.wait_for_stores()
        manager.free(r)
    s = manager.stats
    return dict(gpu=s["gpu_hit_tokens"] / s["query_tokens"], cpu=s["cpu_hit_tokens"] / s["query_tokens"],
                total=(s["gpu_hit_tokens"] + s["cpu_hit_tokens"]) / s["query_tokens"])


# ---------------------------------------------------------------------------
# 6. A prefix-cache engine for a Hugging Face model
# ---------------------------------------------------------------------------


def kv_shape_of(model, block_size: int = 16) -> tuple:
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return (c.num_hidden_layers, 2, c.num_key_value_heads, block_size, hd)


class PrefixCacheLM:
    """Prefill prompts with a Hugging Face model and a (tiered) KV manager.

    For each prompt: find the cached prefix, load it into an HF ``DynamicCache``,
    run the model only on the other tokens, and write the new keys and values
    into the blocks of the request. Then free the request: its full blocks stay
    in the prefix cache. ``prefill`` returns the logits of the last position.

    The stores of evicted blocks overlap with the forward pass: the engine waits
    for them only before it writes the new keys and values (``overlap=True``).
    With ``overlap=False`` it waits before the forward pass.
    """

    def __init__(self, model, manager: KVCacheManager, overlap: bool = True):
        self.model, self.m, self.overlap = model, manager, overlap
        self.bs = manager.block_size
        self._kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        self._n = 0

    def _cache_from_blocks(self, ids: list[int]):
        from transformers import DynamicCache
        cache = DynamicCache(config=self.model.config)
        if ids:
            kv = self.m.kv[ids].to(self.model.dtype)              # (nb, L, 2, h, bs, d)
            nb, L, _, h, bs, d = kv.shape
            kv = kv.permute(1, 2, 3, 0, 4, 5).reshape(L, 2, 1, h, nb * bs, d)
            for layer in range(L):
                cache.update(kv[layer, 0], kv[layer, 1], layer)
        return cache

    def _write_blocks(self, cache, ids: list[int], first: int, T: int) -> None:
        """Write tokens first*bs ... T-1 of the HF cache into the blocks ids[first:]."""
        bs = self.bs
        lo = first * bs
        k = torch.stack([lay.keys[0, :, lo:T] for lay in cache.layers])     # (L, h, n, d)
        v = torch.stack([lay.values[0, :, lo:T] for lay in cache.layers])
        kv = torch.stack([k, v], 1)                                          # (L, 2, h, n, d)
        nb = len(ids) - first
        kv = torch.nn.functional.pad(kv, (0, 0, 0, nb * bs - kv.shape[3]))
        L, _, h, _, d = kv.shape
        kv = kv.reshape(L, 2, h, nb, bs, d).permute(3, 0, 1, 2, 4, 5)       # (nb, L, 2, h, bs, d)
        self.m.kv[torch.tensor(ids[first:], device=self.m.kv.device)] = kv.to(self.m.kv.dtype)

    @torch.no_grad()
    def prefill(self, token_ids) -> tuple[torch.Tensor, dict]:
        sync = self.m.device.type == "cuda"
        if sync:
            torch.cuda.synchronize(self.m.device)
        t0 = time.perf_counter()
        self._n += 1
        req = Req(f"p{self._n}", token_ids, self.bs)
        blocks, n_cached = self.m.get_computed_blocks(req)
        if self.m.allocate_slots(req, req.num_tokens - n_cached, blocks) is None:
            raise RuntimeError("the GPU pool is too small for this prompt")
        self.m.wait_for_transfers(req)
        if not self.overlap:
            self.m.wait_for_stores()
        ids = self.m.block_ids(req)
        cache = self._cache_from_blocks(ids[: n_cached // self.bs])
        x = torch.tensor([req.token_ids[n_cached:]], device=self.m.device)
        out = self.model(x, **{self._kw: cache}, use_cache=True, logits_to_keep=1)
        cache = out[self._kw] if self._kw in out else out["past_key_values"]
        self.m.wait_for_stores()
        self._write_blocks(cache, ids, n_cached // self.bs, req.num_tokens)
        logits = out["logits"][0, -1]
        if sync:
            torch.cuda.synchronize(self.m.device)
        self.m.free(req)
        return logits, dict(cached=n_cached, new=req.num_tokens - n_cached, seconds=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# 7. Load or compute again
# ---------------------------------------------------------------------------


def prefill_flops_per_token(m: ModelShape, context_len: int) -> float:
    """Mean FLOPs to recompute one token of a prefix of ``context_len`` tokens.

    2 FLOPs per weight (embeddings are a lookup, the LM head is not needed for the
    cache), plus causal attention: a token at position t costs 4 * h * d_h * t per
    layer, so the mean over the prefix is 2 * L * h * d_h * context_len.
    """
    n = param_count(m) - m.vocab * m.d_model * (1 if m.tie_embeddings else 2)
    return 2 * n + 2 * m.n_layers * m.n_heads * m.head_dim * context_len


def load_seconds_per_token(kv_bytes: float, link_bw: float) -> float:
    return kv_bytes / link_bw


def recompute_seconds_per_token(flops_per_token: float, peak_flops: float, mfu: float = 0.5) -> float:
    return flops_per_token / (mfu * peak_flops)


def break_even_bandwidth(kv_bytes: float, flops_per_token: float, peak_flops: float, mfu: float = 0.5) -> float:
    """The link bandwidth at which loading a token costs the same time as computing it again."""
    return kv_bytes * mfu * peak_flops / flops_per_token
