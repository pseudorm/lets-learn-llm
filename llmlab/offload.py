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
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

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
L40S = dict(
    name="NVIDIA L40S", mem_bytes=48e9, mem_bw=864e9, bf16_flops=362e12, pcie_bw=32e9
)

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
    kv_kind: str = "gqa"  # "mha", "gqa", or "mla"
    kv_rank: int = 0  # MLA latent size d_c
    rope_dim: int = 0  # MLA decoupled RoPE key size

    @classmethod
    def from_hf_config(cls, cfg, name: str = "") -> ModelShape:
        head_dim = _head_dim_of(cfg)
        model_type = getattr(cfg, "model_type", "")
        return cls(
            name or getattr(cfg, "_name_or_path", model_type),
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            head_dim,
            cfg.intermediate_size,
            cfg.vocab_size,
            bool(cfg.tie_word_embeddings),
            # Qwen2 has q/k/v biases without the attention_bias flag in its config.
            qkv_bias=model_type == "qwen2"
            or bool(getattr(cfg, "attention_bias", False)),
            qk_norm=model_type.startswith("qwen3"),
        )


def _head_dim_of(cfg) -> int:
    """The head size of a Hugging Face config. Old configs do not store it."""
    explicit = getattr(cfg, "head_dim", None)
    return explicit or cfg.hidden_size // cfg.num_attention_heads


# Shapes from the config.json files on the Hugging Face Hub.
QWEN3_8B = ModelShape(
    "Qwen3-8B", 36, 4096, 32, 8, 128, 12288, 151936, tie_embeddings=False, qk_norm=True
)
QWEN3_32B = ModelShape(
    "Qwen3-32B", 64, 5120, 64, 8, 128, 25600, 151936, tie_embeddings=False, qk_norm=True
)
QWEN3_06B = ModelShape(
    "Qwen3-0.6B", 28, 1024, 16, 8, 128, 3072, 151936, tie_embeddings=True, qk_norm=True
)
# The attention shape of Llama-2-7B: MHA, 32 layers, 32 heads of 128.
LLAMA2_7B = ModelShape(
    "Llama-2-7B",
    32,
    4096,
    32,
    32,
    128,
    11008,
    32000,
    tie_embeddings=False,
    kv_kind="mha",
)


# ---------------------------------------------------------------------------
# 2. The memory budget calculator
# ---------------------------------------------------------------------------


def param_count(m: ModelShape) -> int:
    """The number of weights of a dense Llama/Qwen-style model."""
    query_width = m.n_heads * m.head_dim  # h * d_h
    kv_width = m.n_kv_heads * m.head_dim  # h_kv * d_h
    w_q = m.d_model * query_width
    w_k_and_w_v = 2 * m.d_model * kv_width
    w_o = query_width * m.d_model
    biases = query_width + 2 * kv_width if m.qkv_bias else 0
    mlp = 3 * m.d_model * m.d_ff  # gate, up, down
    norms = 2 * m.d_model + (2 * m.head_dim if m.qk_norm else 0)
    per_layer = w_q + w_k_and_w_v + w_o + biases + mlp + norms
    return _embedding_count(m) + m.n_layers * per_layer + m.d_model


def _embedding_count(m: ModelShape) -> int:
    """The weights of the embedding, and of the LM head if it is not tied to it."""
    num_matrices = 1 if m.tie_embeddings else 2
    return num_matrices * m.vocab * m.d_model


def _layer_param_count(m: ModelShape) -> int:
    """The weights in the layers: all weights except the embedding and the LM head."""
    return param_count(m) - _embedding_count(m)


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

    def _free(self, storage_ptr, nbytes):
        self.live -= nbytes
        self.seen.discard(storage_ptr)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        import weakref

        out = func(*args, **(kwargs or {}))
        for value in tree_flatten(out)[0]:
            if not isinstance(value, torch.Tensor) or value.device.type == "meta":
                continue
            storage = value.untyped_storage()
            storage_ptr, nbytes = storage.data_ptr(), storage.nbytes()
            # A view shares the storage of its base: count each storage once.
            if nbytes == 0 or storage_ptr in self.seen:
                continue
            self.seen.add(storage_ptr)
            self.live += nbytes
            weakref.finalize(storage, self._free, storage_ptr, nbytes)
            self.peak = max(self.peak, self.live)
        return out


def memory_budget(
    m: ModelShape,
    gpu_bytes: float = 48e9,
    util: float = 0.92,
    weight_bytes: float = 2.0,
    kv_bytes: float = 2.0,
    act_bytes: float = 2.0,
    max_num_batched_tokens: int = 8192,
    cuda_graph_bytes: float = 0.5 * GiB,
) -> dict:
    """Split the GPU memory as vLLM does: what is left after the fixed parts is the KV pool."""
    out = {
        "usable": util * gpu_bytes,
        "weights": param_count(m) * weight_bytes,
        "activations": activation_bytes(m, max_num_batched_tokens, act_bytes),
        "cuda_graphs": cuda_graph_bytes,
    }
    out["kv_pool"] = (
        out["usable"] - out["weights"] - out["activations"] - out["cuda_graphs"]
    )
    out["kv_per_token"] = kv_bytes_per_token(m, kv_bytes)
    return out


def max_concurrent_requests(
    budget: dict, context_len: int, block_size: int = 16
) -> int:
    """How many requests of ``context_len`` tokens fit in the KV pool at the same time."""
    if budget["kv_pool"] <= 0:
        return 0
    per_request = (
        math.ceil(context_len / block_size) * block_size * budget["kv_per_token"]
    )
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
    with ThreadPoolExecutor(max_workers=1) as executor:
        next_load = executor.submit(load, 0)
        for i in range(n_layers):
            weights = next_load.result()  # wait for the load of layer i
            if i + 1 < n_layers:
                next_load = executor.submit(load, i + 1)  # overlaps with compute(i)
            x = compute(i, weights, x)
    return x


def streaming_time(
    n_layers: int, t_load: float, t_compute: float, prefetch: bool = True
) -> float:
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


def decode_step_time(
    m: ModelShape,
    policy: OffloadPolicy,
    context_len: int,
    hw: dict = L40S,
    bytes_per_el: float = 2.0,
    mfu: float = 0.5,
    link_eff: float = 0.8,
) -> float:
    """Seconds for one decode step of ``policy.batch`` sequences (all layers).

    Per layer (FlexGen, Section 4.3, with perfect overlap):
        T_layer = max(load from CPU, compute on GPU)
        load    = (1 - w_gpu) * layer weight bytes / (link_eff * link bandwidth)
        compute = max(FLOPs / (mfu * peak FLOP/s), bytes read from GPU memory / memory bandwidth)
    The GPU reads all weights of the layer (resident or just streamed in) and the
    KV cache of the batch from its own memory.
    """
    layer_weight_bytes = _layer_param_count(m) / m.n_layers * bytes_per_el
    layer_kv_bytes_per_token = kv_bytes_per_token(m, bytes_per_el) / m.n_layers
    load = (1 - policy.w_gpu) * layer_weight_bytes / (link_eff * hw["pcie_bw"])
    flops = 2 * policy.batch * layer_weight_bytes / bytes_per_el
    gpu_memory_reads = (
        layer_weight_bytes + policy.batch * context_len * layer_kv_bytes_per_token
    )
    compute = max(flops / (mfu * hw["bf16_flops"]), gpu_memory_reads / hw["mem_bw"])
    return m.n_layers * max(load, compute)


def gpu_bytes_needed(
    m: ModelShape, policy: OffloadPolicy, context_len: int, bytes_per_el: float = 2.0
) -> float:
    """GPU memory of a policy: the resident weights, two streaming buffers, and the KV cache."""
    all_weight_bytes = param_count(m) * bytes_per_el
    layer_weight_bytes = all_weight_bytes / m.n_layers
    return (
        policy.w_gpu * all_weight_bytes
        + 2 * (1 - policy.w_gpu) * layer_weight_bytes
        + policy.batch * context_len * kv_bytes_per_token(m, bytes_per_el)
    )


def search_policy(
    m: ModelShape,
    context_len: int,
    gpu_bytes: float = 0.9 * 48e9,
    hw: dict = L40S,
    batches=(1, 2, 4, 8, 16, 32, 64, 128, 256),
    steps: int = 20,
    **kw,
):
    """A grid search over (batch, w_gpu) for the highest throughput that fits on the GPU.

    FlexGen solves a linear program over 9 placement variables for each (batch) choice.
    One variable (w_gpu) is small enough for a grid. Returns (policy, tokens/s).
    """
    best_policy, best_tokens_per_s = None, 0.0
    for batch in batches:
        for step in range(steps, -1, -1):  # on a tie, keep more weights on the GPU
            policy = OffloadPolicy(batch, step / steps)
            if gpu_bytes_needed(m, policy, context_len) > gpu_bytes:
                continue
            tokens_per_s = batch / decode_step_time(m, policy, context_len, hw, **kw)
            if tokens_per_s > best_tokens_per_s:
                best_policy, best_tokens_per_s = policy, tokens_per_s
    return best_policy, best_tokens_per_s


# ---------------------------------------------------------------------------
# 5. A paged KV block manager with prefix caching, and a CPU tier
# ---------------------------------------------------------------------------

NONE_HASH = hashlib.sha256(b"llmlab-offload-none-hash").digest()


def hash_block_tokens(parent_hash: bytes | None, block_token_ids) -> bytes:
    """sha256 of (parent hash, token ids): the hash of a block depends on ALL tokens before it."""
    return hashlib.sha256(
        pickle.dumps((parent_hash or NONE_HASH, tuple(block_token_ids)))
    ).digest()


def hash_request_blocks(token_ids, block_size: int = 16) -> list[bytes]:
    """The chained hashes of the full blocks of a token list. A partial last block has no hash."""
    hashes, parent_hash = [], None
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        block_tokens = token_ids[start : start + block_size]
        parent_hash = hash_block_tokens(parent_hash, block_tokens)
        hashes.append(parent_hash)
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
    # The hash of the block before it (None for the first block).
    parent_hash: bytes | None = None


class BlockPool:
    """GPU blocks, the free queue in LRU order, and the map from hash to cached block.

    A freed block keeps its hash and stays a valid cache entry until
    ``get_new_blocks`` reuses it (lazy eviction). At that moment the pool calls
    ``on_evict(block)``. This is the hook where a CPU tier copies the block out.
    """

    def __init__(self, num_blocks: int, on_evict=None):
        self.num_blocks = num_blocks
        self.blocks = [KVBlock(i) for i in range(num_blocks)]
        self.free_queue: OrderedDict[int, KVBlock] = OrderedDict(
            (b.block_id, b) for b in self.blocks
        )
        self.cached: dict[bytes, KVBlock] = {}
        self.on_evict = on_evict
        self.num_evictions = 0

    def num_free(self) -> int:
        return len(self.free_queue)

    def get_new_blocks(self, n: int) -> list[KVBlock]:
        if n > self.num_free():
            raise ValueError(f"cannot get {n} blocks: only {self.num_free()} are free")
        new_blocks = []
        for _ in range(n):
            _, block = self.free_queue.popitem(last=False)  # the least recently used
            if block.block_hash is not None:
                self._evict(block)
            block.ref_cnt = 1
            new_blocks.append(block)
        return new_blocks

    def _evict(self, block: KVBlock) -> None:
        """Remove the cached content of a free block, so that it can get new content."""
        # Two blocks can hold the same hash. Only the one in the map is a cache entry.
        if self.cached.get(block.block_hash) is block:
            if self.on_evict is not None:
                self.on_evict(block)
            del self.cached[block.block_hash]
        block.block_hash = block.parent_hash = None
        self.num_evictions += 1

    def touch(self, blocks) -> None:
        for block in blocks:
            if block.ref_cnt == 0:
                del self.free_queue[block.block_id]
            block.ref_cnt += 1

    def free_blocks(self, blocks) -> None:
        for block in blocks:
            block.ref_cnt -= 1
            assert block.ref_cnt >= 0
            if block.ref_cnt == 0:
                self.free_queue[block.block_id] = block

    def cache_block(self, b: KVBlock, h: bytes, parent: bytes | None) -> None:
        """Register block ``b`` in the prefix cache with hash ``h`` and its parent hash."""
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
        self.executor = ThreadPoolExecutor(
            max_workers=1
        )  # one worker: copies run in order
        self.stream = (
            torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        )
        self.bytes_copied = 0
        self.num_copies = 0

    def copy(self, src, src_ids, dst, dst_ids) -> Future:
        self.num_copies += len(src_ids)
        if src is None or dst is None or not src_ids:
            done_future = Future()
            done_future.set_result(None)
            return done_future
        bytes_per_element = min(src.element_size(), dst.element_size())
        nbytes = len(src_ids) * src[0].numel() * bytes_per_element
        self.bytes_copied += nbytes
        writes_done = None
        if self.stream is not None:
            # The copy must see all earlier writes of the caller's stream (the model's KV writes).
            writes_done = torch.cuda.Event()
            writes_done.record(torch.cuda.current_stream(self.device))

        def job():
            start = time.perf_counter()
            if self.stream is not None:
                self.stream.wait_event(writes_done)
                with torch.cuda.stream(self.stream):
                    for src_id, dst_id in zip(src_ids, dst_ids):
                        dst[dst_id].copy_(src[src_id], non_blocking=True)
                    copies_done = torch.cuda.Event()
                    copies_done.record(self.stream)
                copies_done.synchronize()
            else:
                for src_id, dst_id in zip(src_ids, dst_ids):
                    dst[dst_id].copy_(src[src_id])
            if self.link_bw:
                link_seconds = nbytes / self.link_bw
                elapsed = time.perf_counter() - start
                time.sleep(max(0.0, link_seconds - elapsed))

        return self.executor.submit(job)


def make_kv_tensor(
    num_blocks: int, kv_shape, dtype=torch.float32, device="cpu", pin=False
):
    """One tensor for all blocks: (num_blocks, n_layers, 2, n_kv_heads, block_size, head_dim)."""
    if kv_shape is None:
        return None
    kv = torch.zeros((num_blocks, *kv_shape), dtype=dtype, device=device)
    return kv.pin_memory() if pin else kv


class KVCacheManager:
    """GPU-only paged KV cache manager with prefix caching (the design of notebook 16).

    The engine calls ``get_computed_blocks(req)``, then ``allocate_slots(req, n, blocks)``,
    then ``wait_for_transfers(req)`` before the forward pass, then ``free(req)``.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        kv_shape=None,
        dtype=torch.float32,
        device="cpu",
        tail_first: bool = True,
    ):
        self.block_size = block_size
        self.tail_first = tail_first  # free the end of a prompt first, as vLLM does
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
        for block_hash in req.block_hashes[: self.max_hit_blocks(req)]:
            block = self.pool.cached.get(block_hash)
            if block is None:
                break  # the hashes are chained: no later block can match
            hit.append(block)
        return hit

    def get_computed_blocks(self, req: Req) -> tuple[list[KVBlock], int]:
        blocks = self.find_gpu_hit(req)
        self.stats["query_tokens"] += req.num_tokens
        self.stats["gpu_hit_tokens"] += len(blocks) * self.block_size
        return blocks, len(blocks) * self.block_size

    def allocate_slots(self, req: Req, num_new_tokens: int, new_computed_blocks=None):
        new_computed_blocks = new_computed_blocks or []
        block_size = self.block_size
        blocks = self.req_to_blocks.setdefault(req.request_id, [])
        total_tokens = (
            req.num_computed_tokens
            + len(new_computed_blocks) * block_size
            + num_new_tokens
        )
        blocks_needed = math.ceil(total_tokens / block_size)
        num_new = max(0, blocks_needed - len(blocks) - len(new_computed_blocks))
        # A free cache hit is in the free queue now, but touch() takes it out.
        free_hits = sum(1 for block in new_computed_blocks if block.ref_cnt == 0)
        if num_new > self.pool.num_free() - free_hits:
            return None
        self.pool.touch(new_computed_blocks)
        blocks.extend(new_computed_blocks)
        new_blocks = self.pool.get_new_blocks(num_new)
        blocks.extend(new_blocks)
        hashes = req.block_hashes
        num_full_blocks = min(total_tokens // block_size, len(hashes))
        for i in range(num_full_blocks):
            parent_hash = hashes[i - 1] if i > 0 else None
            self.pool.cache_block(blocks[i], hashes[i], parent_hash)
        return new_blocks

    def free(self, req: Req) -> None:
        blocks = self.req_to_blocks.pop(req.request_id, [])
        self.pool.free_blocks(reversed(blocks) if self.tail_first else blocks)

    def block_ids(self, req: Req) -> list[int]:
        return [block.block_id for block in self.req_to_blocks.get(req.request_id, [])]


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
        parent = self.parent[h]
        super().remove(h)
        if parent is not None:
            self.n_children[parent] -= 1
            if self.n_children[parent] == 0:
                del self.n_children[parent]

    def victim(self, protected):
        for h in self.order:
            if h not in protected and self.n_children.get(h, 0) == 0:
                return h
        return super().victim(protected)


POLICIES = {"lru": LRUPolicy, "tree": TreeLRUPolicy}


class CPUTier:
    """Blocks in CPU memory, found by hash. Full: evict by policy."""

    def __init__(
        self,
        num_blocks: int,
        kv_shape=None,
        policy="lru",
        dtype=torch.float32,
        pin=False,
    ):
        self.num_blocks = num_blocks
        self.kv = make_kv_tensor(num_blocks, kv_shape, dtype, "cpu", pin)
        self.slot: dict[bytes, int] = {}
        self.free_slots = list(range(num_blocks - 1, -1, -1))
        self.policy = POLICIES[policy]() if isinstance(policy, str) else policy
        self.pinned: dict[bytes, int] = {}  # hash -> number of pending loads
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
            victim = self.policy.victim(self.pinned)
            if victim is None:
                return None
            self.policy.remove(victim)
            self.free_slots.append(self.slot.pop(victim))
            self.num_evictions += 1
        slot = self.free_slots.pop()
        self.slot[h] = slot
        self.policy.insert(h, parent)
        return slot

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

    def __init__(
        self,
        num_blocks: int,
        num_cpu_blocks: int,
        block_size: int = 16,
        kv_shape=None,
        dtype=torch.float32,
        device="cpu",
        policy="lru",
        tail_first: bool = True,
        cpu_dtype=None,
        link_bw: float | None = None,
    ):
        super().__init__(num_blocks, block_size, kv_shape, dtype, device, tail_first)
        pin = self.device.type == "cuda"
        self.cpu = CPUTier(num_cpu_blocks, kv_shape, policy, cpu_dtype or dtype, pin)
        self.copier = AsyncCopier(device, link_bw)
        self.pending_stores: list[Future] = []
        self.pending_loads: dict[str, tuple[Future, list[bytes]]] = {}
        self.stats.update(stores=0, loads=0)

    def on_gpu_evict(self, block: KVBlock) -> None:
        block_hash = block.block_hash
        if block_hash in self.cpu:
            self.cpu.touch(block_hash)  # the same content is in the tier already
            return
        slot = self.cpu.allocate(block_hash, block.parent_hash)
        if slot is None:
            return  # every CPU block is pinned by a pending load
        store = self.copier.copy(self.kv, [block.block_id], self.cpu.kv, [slot])
        self.pending_stores.append(store)
        self.stats["stores"] += 1

    def get_computed_blocks(self, req: Req) -> tuple[list[KVBlock], int]:
        gpu_blocks, num_gpu_hit_tokens = super().get_computed_blocks(req)
        first_cpu_index = len(gpu_blocks)
        cpu_hits = []
        for block_hash in req.block_hashes[first_cpu_index : self.max_hit_blocks(req)]:
            if block_hash not in self.cpu:
                break  # the hashes are chained: no later block can match
            cpu_hits.append(block_hash)
        self.pool.touch(gpu_blocks)  # protect the GPU hits from eviction
        cpu_hits = cpu_hits[: self.pool.num_free()]
        touch_order = reversed(cpu_hits) if self.tail_first else cpu_hits
        for block_hash in touch_order:  # protect the CPU hits from eviction
            self.cpu.touch(block_hash)
            self.cpu.pin(block_hash)
        # This call can evict (and thus store) other GPU blocks.
        new_blocks = self.pool.get_new_blocks(len(cpu_hits))
        self.pool.free_blocks(gpu_blocks)
        for offset, (new_block, block_hash) in enumerate(zip(new_blocks, cpu_hits)):
            index = first_cpu_index + offset  # the index of the block in the request
            parent_hash = req.block_hashes[index - 1] if index > 0 else None
            self.pool.cache_block(new_block, block_hash, parent_hash)
        if cpu_hits:
            cpu_slots = [self.cpu.slot[block_hash] for block_hash in cpu_hits]
            gpu_ids = [block.block_id for block in new_blocks]
            load = self.copier.copy(self.cpu.kv, cpu_slots, self.kv, gpu_ids)
            self.pending_loads[req.request_id] = (load, cpu_hits)
            self.stats["loads"] += len(cpu_hits)
        self.pool.free_blocks(new_blocks)  # now they look like GPU cache hits
        num_cpu_hit_tokens = len(cpu_hits) * self.block_size
        self.stats["cpu_hit_tokens"] += num_cpu_hit_tokens
        return gpu_blocks + new_blocks, num_gpu_hit_tokens + num_cpu_hit_tokens

    def evict_all_to_cpu(self) -> None:
        """Move every cached GPU block that no request uses to the CPU tier, and wait.

        A dummy request with no hashes takes all free blocks: this evicts (and stores)
        each cached block. Then the dummy frees them again as empty blocks.
        """
        dummy = Req("_evict_all", [], self.block_size)
        num_free = self.pool.num_free()
        if (
            num_free
            and self.allocate_slots(dummy, num_free * self.block_size) is not None
        ):
            self.wait_for_stores()
            self.free(dummy)

    def reachable_fraction(self) -> float:
        """The fraction of CPU blocks that a lookup can reach: all their parents are cached too."""
        if not len(self.cpu):
            return 1.0
        cached = set(self.cpu.slot) | set(self.pool.cached)
        parent_of = dict(self.cpu.policy.parent)
        for block_hash, block in self.pool.cached.items():
            parent_of[block_hash] = block.parent_hash
        num_reachable = 0
        for block_hash in self.cpu.slot:
            ancestor = parent_of[block_hash]
            while ancestor is not None and ancestor in cached:
                ancestor = parent_of[ancestor]
            # The walk reached the first block of the prompt: no parent is missing.
            num_reachable += ancestor is None
        return num_reachable / len(self.cpu)

    def wait_for_stores(self) -> None:
        for store in self.pending_stores:
            store.result()
        self.pending_stores.clear()

    def wait_for_transfers(self, req: Req) -> None:
        if req.request_id in self.pending_loads:
            load, cpu_hits = self.pending_loads.pop(req.request_id)
            load.result()
            for block_hash in cpu_hits:
                self.cpu.unpin(block_hash)


# -- a request trace for the eviction experiments --------------------------------


def make_trace(
    n_requests: int = 1500,
    n_docs: int = 40,
    doc_blocks: int = 16,
    sys_blocks: int = 4,
    p_follow: float = 0.5,
    zipf: float = 0.8,
    block_size: int = 16,
    seed: int = 0,
):
    """Token lists of a chat workload: a system prompt, one of ``n_docs`` documents (Zipf
    popularity), and a question. With probability ``p_follow`` a request continues one
    of the last 30 conversations instead (multi-turn: the old turns are its prefix)."""
    rng = random.Random(seed)
    doc_weights = [1 / (rank + 1) ** zipf for rank in range(n_docs)]
    # Each new token id is unique, so two prompts share only the prefixes that we build.
    unique_ids = iter(range(10_000, 10**9))
    system_prompt = [next(unique_ids) for _ in range(sys_blocks * block_size)]
    docs = [
        [next(unique_ids) for _ in range(doc_blocks * block_size)]
        for _ in range(n_docs)
    ]
    conversations, trace = [], []
    for _ in range(n_requests):
        turn_len = rng.randint(2, 6) * block_size + rng.randint(1, 15)
        turn = [next(unique_ids) for _ in range(turn_len)]
        if conversations and rng.random() < p_follow:
            first_recent = max(0, len(conversations) - 30)
            index = rng.randrange(first_recent, len(conversations))
            tokens = conversations[index] + turn
            if len(tokens) < 40 * block_size:  # a very long conversation stops growing
                conversations[index] = tokens
        else:
            doc = docs[rng.choices(range(n_docs), doc_weights)[0]]
            tokens = system_prompt + doc + turn
            conversations.append(tokens)
        trace.append(tokens)
    return trace


def replay(manager: KVCacheManager, trace, block_size: int = 16) -> dict:
    """Run a list of prompts through a manager (prefill only, one at a time). Return the hit rates."""
    for i, tokens in enumerate(trace):
        req = Req(f"r{i}", tokens, block_size)
        hit_blocks, num_hit_tokens = manager.get_computed_blocks(req)
        num_new_tokens = req.num_tokens - num_hit_tokens
        if manager.allocate_slots(req, num_new_tokens, hit_blocks) is None:
            raise RuntimeError("the GPU pool is too small for one request")
        manager.wait_for_transfers(req)
        manager.wait_for_stores()
        manager.free(req)
    stats = manager.stats
    gpu_hits, cpu_hits = stats["gpu_hit_tokens"], stats["cpu_hit_tokens"]
    return dict(
        gpu=gpu_hits / stats["query_tokens"],
        cpu=cpu_hits / stats["query_tokens"],
        total=(gpu_hits + cpu_hits) / stats["query_tokens"],
    )


# ---------------------------------------------------------------------------
# 6. A prefix-cache engine for a Hugging Face model
# ---------------------------------------------------------------------------


def kv_shape_of(model, block_size: int = 16) -> tuple:
    """The shape of one KV block of ``model``: (n_layers, 2, n_kv_heads, block_size, head_dim)."""
    config = model.config
    head_dim = _head_dim_of(config)
    return (
        config.num_hidden_layers,
        2,
        config.num_key_value_heads,
        block_size,
        head_dim,
    )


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
        self.model, self.manager, self.overlap = model, manager, overlap
        self.block_size = manager.block_size
        # The name of the cache argument changed between transformers versions.
        forward_args = inspect.signature(model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in forward_args else "past_key_values"
        self._num_prompts = 0

    def _cache_from_blocks(self, block_ids: list[int]):
        """An HF ``DynamicCache`` that holds the keys and values of the blocks ``block_ids``."""
        from transformers import DynamicCache

        cache = DynamicCache(config=self.model.config)
        if block_ids:
            kv = self.manager.kv[block_ids].to(self.model.dtype)
            num_blocks, L, _, h, block_size, d_h = kv.shape
            # (num_blocks, L, 2, h, block_size, d_h) -> (L, 2, batch 1, h, tokens, d_h)
            kv = kv.permute(1, 2, 3, 0, 4, 5)
            kv = kv.reshape(L, 2, 1, h, num_blocks * block_size, d_h)
            for layer in range(L):
                cache.update(kv[layer, 0], kv[layer, 1], layer)
        return cache

    def _write_blocks(
        self, cache, block_ids: list[int], first_block: int, num_tokens: int
    ) -> None:
        """Write tokens first_block * block_size ... num_tokens - 1 of the HF cache into block_ids[first_block:]."""
        block_size = self.block_size
        start = first_block * block_size
        keys = torch.stack(
            [layer.keys[0, :, start:num_tokens] for layer in cache.layers]
        )
        values = torch.stack(
            [layer.values[0, :, start:num_tokens] for layer in cache.layers]
        )
        kv = torch.stack([keys, values], 1)  # (L, 2, h, new tokens, d_h)
        num_blocks = len(block_ids) - first_block
        padding = num_blocks * block_size - kv.shape[3]  # fill the last block
        kv = torch.nn.functional.pad(kv, (0, 0, 0, padding))
        L, _, h, _, d_h = kv.shape
        kv = kv.reshape(L, 2, h, num_blocks, block_size, d_h)
        kv = kv.permute(3, 0, 1, 2, 4, 5)  # (num_blocks, L, 2, h, block_size, d_h)
        target_ids = torch.tensor(
            block_ids[first_block:], device=self.manager.kv.device
        )
        self.manager.kv[target_ids] = kv.to(self.manager.kv.dtype)

    @torch.no_grad()
    def prefill(self, token_ids) -> tuple[torch.Tensor, dict]:
        sync = self.manager.device.type == "cuda"
        if sync:
            torch.cuda.synchronize(self.manager.device)
        start = time.perf_counter()
        self._num_prompts += 1
        req = Req(f"p{self._num_prompts}", token_ids, self.block_size)
        hit_blocks, num_cached_tokens = self.manager.get_computed_blocks(req)
        num_new_tokens = req.num_tokens - num_cached_tokens
        if self.manager.allocate_slots(req, num_new_tokens, hit_blocks) is None:
            raise RuntimeError("the GPU pool is too small for this prompt")
        self.manager.wait_for_transfers(req)
        if not self.overlap:
            self.manager.wait_for_stores()
        block_ids = self.manager.block_ids(req)
        num_cached_blocks = num_cached_tokens // self.block_size
        cache = self._cache_from_blocks(block_ids[:num_cached_blocks])
        new_ids = torch.tensor(
            [req.token_ids[num_cached_tokens:]], device=self.manager.device
        )
        cache_kwarg = self._cache_kwarg
        out = self.model(
            new_ids, **{cache_kwarg: cache}, use_cache=True, logits_to_keep=1
        )
        cache = out[cache_kwarg] if cache_kwarg in out else out["past_key_values"]
        self.manager.wait_for_stores()  # the evicted blocks are copied out: now overwrite them
        self._write_blocks(cache, block_ids, num_cached_blocks, req.num_tokens)
        logits = out["logits"][0, -1]
        if sync:
            torch.cuda.synchronize(self.manager.device)
        self.manager.free(req)
        return logits, dict(
            cached=num_cached_tokens,
            new=num_new_tokens,
            seconds=time.perf_counter() - start,
        )


# ---------------------------------------------------------------------------
# 7. Load or compute again
# ---------------------------------------------------------------------------


def prefill_flops_per_token(m: ModelShape, context_len: int) -> float:
    """Mean FLOPs to recompute one token of a prefix of ``context_len`` tokens.

    2 FLOPs per weight (embeddings are a lookup, the LM head is not needed for the
    cache), plus causal attention: a token at position t costs 4 * h * d_h * t per
    layer, so the mean over the prefix is 2 * L * h * d_h * context_len.
    """
    linear_flops = 2 * _layer_param_count(m)  # one multiply-add per weight
    attention_flops = 2 * m.n_layers * m.n_heads * m.head_dim * context_len
    return linear_flops + attention_flops


def load_seconds_per_token(kv_bytes: float, link_bw: float) -> float:
    return kv_bytes / link_bw


def recompute_seconds_per_token(
    flops_per_token: float, peak_flops: float, mfu: float = 0.5
) -> float:
    return flops_per_token / (mfu * peak_flops)


def break_even_bandwidth(
    kv_bytes: float, flops_per_token: float, peak_flops: float, mfu: float = 0.5
) -> float:
    """The link bandwidth at which loading a token costs the same time as computing it again."""
    return kv_bytes * mfu * peak_flops / flops_per_token
