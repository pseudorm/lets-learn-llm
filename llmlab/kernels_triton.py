"""GPU kernels (notebook 12): CPU references, cost models, and Triton kernels.

The module has three parts:

* CPU references in plain PyTorch. They show each algorithm with the same
  tiles as the kernel, so you can learn it on a laptop: a SIMT simulator
  (``simt_launch``), the online softmax, a tiled matmul, the fused RMSNorm +
  RoPE, and a blockwise FlashAttention forward pass.
* Cost models: memory sectors per warp, the traffic of softmax and
  attention, the arithmetic intensity of a matmul tile, the order of the
  output tiles (L2 reuse), a simplified occupancy model for sm_89, and a
  load/compute pipeline with s stages.
* Triton kernels (only if ``triton`` is installed): vector add, fused
  softmax, an autotuned tiled matmul, fused RMSNorm + RoPE, and a
  FlashAttention forward pass. With ``TRITON_INTERPRET=1`` they run on the
  CPU in the Triton interpreter (Linux only). Notebook 14 runs them on AMD.

The FlashAttention parts follow Dao et al. 2022 (arXiv 2205.14135, Algorithm 1)
and Dao 2023 (FlashAttention-2, arXiv 2307.08691, Algorithm 1). The online
softmax follows Milakov and Gimelshein 2018 (arXiv 1805.02867, Algorithm 3).
The tile order of the matmul follows the Triton matmul tutorial.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import torch

# ---------------------------------------------------------------------------
# 1. A SIMT simulator: the CUDA thread model, one thread at a time
# ---------------------------------------------------------------------------

WARP_SIZE = 32


@dataclass
class ThreadCtx:
    """The built-in variables of one CUDA thread (1-D grid and 1-D block)."""

    blockIdx: int
    threadIdx: int
    blockDim: int
    gridDim: int

    @property
    def warp(self) -> int:
        """The warp of this thread inside its block."""
        return self.threadIdx // WARP_SIZE

    @property
    def lane(self) -> int:
        """The position of this thread inside its warp, 0 ... 31."""
        return self.threadIdx % WARP_SIZE


def simt_launch(kernel, grid: int, block: int, *args):
    """Run ``kernel(ctx, *args)`` once for each thread of a 1-D grid.

    A GPU runs the threads at the same time. This simulator runs them one
    after the other, so it can only run kernels whose threads do not talk to
    each other (no shared memory, no barriers).
    """
    for b in range(grid):
        for t in range(block):
            kernel(ThreadCtx(b, t, block, grid), *args)


def warp_sectors(
    stride: int, elem_bytes: int = 4, warp: int = WARP_SIZE, sector: int = 32
):
    """Memory sectors that one warp touches when lane j reads element j * stride.

    Returns (sectors, efficiency). Efficiency is the useful bytes divided by
    the bytes that the memory system moves (CUDA Best Practices Guide 10.2.1).
    """
    byte_addresses = [lane * stride * elem_bytes for lane in range(warp)]
    sectors = len({address // sector for address in byte_addresses})
    useful_bytes = warp * elem_bytes
    return sectors, useful_bytes / (sectors * sector)


def occupancy_sm89(threads_per_block: int, regs_per_thread: int, smem_per_block: int):
    """A SIMPLIFIED occupancy model for compute capability 8.9 (Ada, L40).

    Limits from the CUDA Programming Guide (compute capabilities table) and the
    Ada tuning guide: 24 blocks, 48 warps, 1536 threads, 64K registers and
    100 KB of shared memory per SM. CUDA reserves 1 KB of shared memory per
    block. The model ignores the allocation granularity of registers and of
    shared memory, so the real occupancy can be lower. Returns a dict.
    """
    warps = math.ceil(threads_per_block / WARP_SIZE)
    registers_per_block = max(1, regs_per_thread * warps * WARP_SIZE)
    limits = {
        "blocks": 24,
        "warps": 48 // warps,
        "registers": 65536 // registers_per_block,
        "shared memory": (100 * 1024) // (smem_per_block + 1024),
    }
    blocks = min(limits.values())
    return {
        "blocks_per_sm": blocks,
        "occupancy": blocks * warps / 48,
        "limited_by": min(limits, key=limits.get),
        "limits": limits,
    }


# ---------------------------------------------------------------------------
# 2. Softmax
# ---------------------------------------------------------------------------


def online_softmax(x, block: int = 128):
    """Softmax over the last dim with one pass for the statistics (Milakov Alg. 3).

    The loop reads ``block`` columns at a time and keeps a running max m and a
    running sum row_sum = sum exp(x - m). A second pass writes the output.
    """
    m = torch.full(x.shape[:-1], float("-inf"), dtype=torch.float32)
    row_sum = torch.zeros(x.shape[:-1], dtype=torch.float32)
    x_float = x.float()
    for start in range(0, x.shape[-1], block):
        x_block = x_float[..., start : start + block]
        m_new = torch.maximum(m, x_block.amax(-1))
        # A row that is all -inf so far has m_new = -inf, and -inf - (-inf) is NaN.
        # A finite value in the exponent gives exp(-inf - m_finite) = 0 instead.
        m_finite = m_new.clamp_min(torch.finfo(torch.float32).min)
        old_terms = row_sum * torch.exp(m - m_finite)
        new_terms = torch.exp(x_block - m_finite[..., None]).sum(-1)
        row_sum = old_terms + new_terms
        m = m_new
    probs = torch.exp(x_float - m[..., None]) / row_sum[..., None]
    return probs.to(x.dtype)


def softmax_traffic(M: int, N: int):
    """Elements read and written by row softmax of an (M, N) matrix.

    "naive" is the five-kernel version of the Triton fused-softmax tutorial
    (read 5MN + 2M, write 3MN + 2M). "fused" reads the input once and writes the
    output once.
    """
    return {
        "naive": {"read": 5 * M * N + 2 * M, "write": 3 * M * N + 2 * M},
        "fused": {"read": M * N, "write": M * N},
    }


# ---------------------------------------------------------------------------
# 3. Tiled matmul
# ---------------------------------------------------------------------------


def tiled_matmul_ref(A, B, BM: int = 32, BN: int = 32, BK: int = 32):
    """C = A @ B, one (BM, BN) output tile at a time, BK columns of A per step."""
    M, K = A.shape
    _, N = B.shape
    C = torch.empty(M, N, dtype=torch.float32)
    for row in range(0, M, BM):
        for col in range(0, N, BN):
            tile_shape = (min(BM, M - row), min(BN, N - col))
            accumulator = torch.zeros(tile_shape, dtype=torch.float32)
            for k in range(0, K, BK):
                a_tile = A[row : row + BM, k : k + BK].float()
                b_tile = B[k : k + BK, col : col + BN].float()
                accumulator += a_tile @ b_tile
            C[row : row + BM, col : col + BN] = accumulator
    return C.to(A.dtype)


def grouped_pid(pid: int, num_pid_m: int, num_pid_n: int, group_m: int):
    """Map a program id to an output tile (pid_m, pid_n), with GROUP_M rows per group.

    This is the "grouped ordering" of the Triton matmul tutorial. With
    group_m = 1 it is the plain row-major order.
    """
    num_pid_in_group = group_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_m
    group_size_m = min(num_pid_m - first_pid_m, group_m)
    pid_in_group = pid % num_pid_in_group
    # Inside a group, the program ids go down a column of group_size_m rows first.
    pid_m = first_pid_m + pid_in_group % group_size_m
    pid_n = pid_in_group // group_size_m
    return pid_m, pid_n


def tiles_loaded(
    num_pid_m: int,
    num_pid_n: int,
    k_tiles: int,
    n_programs: int,
    group_m: int = 1,
    pid_map=None,
):
    """Distinct input tiles that the first ``n_programs`` output tiles read.

    Output tile (m, n) reads the k_tiles tiles of row-block m of A and of
    column-block n of B. Programs that run at the same time share the tiles
    through the L2 cache, so fewer distinct tiles means less DRAM traffic.
    ``pid_map`` has the signature of ``grouped_pid`` (the default).
    """
    pid_map = pid_map or grouped_pid
    rows, cols = set(), set()
    for pid in range(n_programs):
        pid_m, pid_n = pid_map(pid, num_pid_m, num_pid_n, group_m)
        rows.add(pid_m)
        cols.add(pid_n)
    return (len(rows) + len(cols)) * k_tiles


def l2_misses(
    num_pid_m: int,
    num_pid_n: int,
    k_tiles: int,
    group_m: int,
    cache_tiles: int,
    concurrent: int,
):
    """Tile loads from DRAM for a whole matmul, with an LRU cache as a model of L2.

    The programs run in waves of ``concurrent`` programs. Inside a wave, all
    programs step through K together. Each step reads one tile of A and one
    tile of B per program. The cache holds ``cache_tiles`` tiles. This is a
    model: a real L2 cache has sets, lines, and other traffic.
    """
    from collections import OrderedDict

    cache = OrderedDict()  # keys in the order of their last use: LRU first
    misses = 0
    total = num_pid_m * num_pid_n
    for wave_start in range(0, total, concurrent):
        wave_end = min(total, wave_start + concurrent)
        wave = [
            grouped_pid(pid, num_pid_m, num_pid_n, group_m)
            for pid in range(wave_start, wave_end)
        ]
        for k in range(k_tiles):
            for pid_m, pid_n in wave:
                for key in (("A", pid_m, k), ("B", k, pid_n)):
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        misses += 1
                        cache[key] = True
                        if len(cache) > cache_tiles:
                            cache.popitem(last=False)
    return misses


def tile_intensity(BM: int, BN: int, BK: int, elem_bytes: int = 2):
    """FLOP per byte of one K step of a (BM, BN) tile, if every load comes from DRAM."""
    return 2 * BM * BN * BK / ((BM + BN) * BK * elem_bytes)


# ---------------------------------------------------------------------------
# 4. Fused RMSNorm + RoPE (the QK-norm and RoPE of Qwen3)
# ---------------------------------------------------------------------------


def count_traffic(fn, *args, **kwargs):
    """Run fn in eager PyTorch. Return (op names, bytes of all op inputs and outputs).

    Each eager op reads its inputs from memory and writes its output to memory.
    Thus the byte count is a model of the memory traffic of the unfused code.
    View ops (reshape, slices) move no data and are not counted.
    """
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class _Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops, self.bytes = [], 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if not func.is_view:
                self.ops.append(func.overloadpacket.__name__)
                tensors = [
                    leaf
                    for leaf in tree_leaves((args, kwargs, out))
                    if isinstance(leaf, torch.Tensor)
                ]
                self.bytes += sum(t.numel() * t.element_size() for t in tensors)
            return out

    with _Count() as counter:
        fn(*args, **kwargs)
    return counter.ops, counter.bytes


def max_intermediate(fn, *args, **kwargs):
    """Run fn. Return the number of elements of the largest tensor that an op creates.

    FlashAttention must never create a tensor with N x N elements. This helper
    tests that claim on the CPU.
    """
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    class _Max(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.largest = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if not func.is_view:
                for leaf in tree_leaves(out):
                    if isinstance(leaf, torch.Tensor):
                        self.largest = max(self.largest, leaf.numel())
            return out

    with _Max() as tracker:
        fn(*args, **kwargs)
    return tracker.largest


def rmsnorm_rope_ref(x, weight, cos, sin, pos, eps: float = 1e-6):
    """RMSNorm over the last dim, then RoPE in the half-split layout of Llama.

    x: (R, D) rows, weight: (D,), cos and sin: (max_len, D) from
    ``llmlab.modern.rope_cache``, pos: (R,) integer positions.
    """
    x_float = x.float()
    mean_square = x_float.pow(2).mean(-1, keepdim=True)
    y = x_float * torch.rsqrt(mean_square + eps) * weight.float()
    c = cos[pos].float()  # (R, D): the cos row of the position of each row
    s = sin[pos].float()
    y1, y2 = y.chunk(2, dim=-1)
    rotated_half = torch.cat([-y2, y1], dim=-1)
    return (y * c + rotated_half * s).to(x.dtype)


# ---------------------------------------------------------------------------
# 5. FlashAttention (forward pass) and its traffic model
# ---------------------------------------------------------------------------


def flash_attention_ref(
    q,
    k,
    v,
    causal: bool = False,
    Br: int = 64,
    Bc: int = 64,
    rescale_threshold: float = 0.0,
    stats: dict | None = None,
):
    """Blockwise attention with the online softmax (FlashAttention-2 forward pass).

    q, k, v: (..., N, d). The loop keeps, for each query block, the running row
    max m, the running row sum row_sum, and the un-normalized output o_tilde.
    It never makes the (N, N) score matrix.

    rescale_threshold > 0 gives the lazy rescaling idea of FlashAttention-4:
    a row changes its reference max only if the new block max is more than the
    threshold above it. The result is still exact, because o_tilde and row_sum
    always use the same reference. The exponentials stay at most exp(threshold).

    If ``stats`` is a dict, it gets "largest_tile" (elements of the largest
    score tile), "rescales" and "row_blocks" (how many (row, key block) pairs
    changed the reference max, out of how many), and "lse" (the logsumexp
    of each row, which the backward pass of FlashAttention-2 keeps).
    """
    N, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    out = torch.empty(q.shape, dtype=torch.float32)
    lse = torch.empty(q.shape[:-1], dtype=torch.float32)
    largest = rescales = row_blocks = 0
    for i in range(0, N, Br):
        qi = q[..., i : i + Br, :].float()
        query_index = torch.arange(i, i + qi.shape[-2])
        m = torch.full(qi.shape[:-1], float("-inf"))
        row_sum = torch.zeros(qi.shape[:-1])
        o_tilde = torch.zeros(qi.shape)
        # Causal: the key blocks after the last query row of this block are all masked.
        key_end = min(N, i + Br) if causal else N
        for j in range(0, key_end, Bc):
            kj = k[..., j : j + Bc, :].float()
            vj = v[..., j : j + Bc, :].float()
            scores = qi @ kj.transpose(-2, -1) * scale  # (..., Br, Bc)
            largest = max(largest, scores.shape[-2] * scores.shape[-1])
            if causal:
                key_index = torch.arange(j, j + kj.shape[-2])
                future = key_index[None, :] > query_index[:, None]
                scores = scores.masked_fill(future, float("-inf"))
            block_max = scores.amax(-1)
            change = block_max > m + rescale_threshold
            m_new = torch.where(change, block_max, m)
            seen = m > float("-inf")  # the first block sets m: that is no rescale
            rescales += int(change[seen].sum())
            row_blocks += int(seen.sum())
            # No NaN for a fully masked row: -inf - (-inf) is NaN.
            m_finite = m_new.clamp_min(torch.finfo(torch.float32).min)
            correction = torch.exp(m - m_finite)
            p_tilde = torch.exp(scores - m_finite[..., None])
            row_sum = row_sum * correction + p_tilde.sum(-1)
            o_tilde = o_tilde * correction[..., None] + p_tilde @ vj
            m = m_new
        out[..., i : i + Br, :] = o_tilde / row_sum[..., None]
        lse[..., i : i + Br] = m + torch.log(row_sum)
    if stats is not None:
        stats.update(
            largest_tile=largest, rescales=rescales, row_blocks=row_blocks, lse=lse
        )
    return out.to(q.dtype)


def attention_hbm_elems(N: int, d: int, Br: int):
    """Elements that one attention head moves between HBM and the chip (forward pass).

    "standard": Algorithm 0 of the FlashAttention paper. It reads Q and K, writes
    S, reads S, writes P, reads P and V, writes O: 4Nd + 4N^2.
    "flash": FlashAttention-2 order with no cache. It reads Q once and all of K
    and V once for each of the ceil(N / Br) query blocks, then writes O:
    2Nd + 2Nd ceil(N/Br).
    "flash_l2": the same kernel if K and V stay in the L2 cache after the
    first read: 4Nd. The real traffic is between "flash_l2" and "flash".
    """
    return {
        "standard": 4 * N * d + 4 * N * N,
        "flash": 2 * N * d + 2 * N * d * math.ceil(N / Br),
        "flash_l2": 4 * N * d,
    }


# ---------------------------------------------------------------------------
# 6. A load/compute pipeline with s stages (the idea behind TMA, cp.async,
#    num_stages, and warp specialization)
# ---------------------------------------------------------------------------


def pipeline_time(
    n_tiles: int, t_latency: float, t_compute: float, stages: int, t_issue: float = 0.0
):
    """Total time to load and compute n tiles with an s-stage circular buffer.

    A producer issues one load per tile. A load needs ``t_latency`` until its
    data is in shared memory, and the producer can issue the next load
    ``t_issue`` later. Tile j uses buffer slot j % s, so its load waits until
    the consumer has finished tile j - s. The consumer computes tile j after its
    data is ready and after tile j - 1. With s = 1 nothing overlaps.
    """
    load_start = [0.0] * n_tiles
    compute_end = [0.0] * n_tiles
    for j in range(n_tiles):
        slot_free = compute_end[j - stages] if j >= stages else 0.0
        producer_free = load_start[j - 1] + t_issue if j > 0 else 0.0
        load_start[j] = max(producer_free, slot_free)
        data_ready = load_start[j] + t_latency
        consumer_free = compute_end[j - 1] if j > 0 else 0.0
        compute_end[j] = max(data_ready, consumer_free) + t_compute
    return compute_end[-1]


# ---------------------------------------------------------------------------
# 7. Triton kernels (optional: Linux with triton, or an NVIDIA / AMD GPU)
# ---------------------------------------------------------------------------

# On a Linux host with no GPU, run the Triton kernels in the interpreter.
# The variable must be set before triton is imported.
if os.environ.get("TRITON_INTERPRET") is None and not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS, or no triton installed
    triton = tl = None
    HAS_TRITON = False


def kernel_source(name: str) -> str:
    """The source text of a Triton kernel of this module. Works without triton installed."""
    import re
    from pathlib import Path

    text = Path(__file__).read_text()
    match = re.search(
        rf"^    @triton\.jit\n    def {name}\(.*?(?=^    @triton|^\S|\Z)",
        text,
        re.S | re.M,
    )
    if match is None:
        raise KeyError(name)
    lines = [line[4:] for line in match.group(0).rstrip().splitlines()]  # dedent
    return "\n".join(lines)


def cpu_bench(fn, quantiles=None, reps: int = 3, **_):
    """A timer for the autotuner in interpreter mode (there is no GPU driver)."""
    fn()  # warm-up
    times_ms = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - start) * 1e3)
    times_ms.sort()
    median = times_ms[len(times_ms) // 2]
    if quantiles:
        return [median, times_ms[0], times_ms[-1]]
    return median


def matmul_configs():
    """Autotune configs: small tiles for the interpreter, tutorial-style tiles for a GPU."""
    if not HAS_TRITON:
        return []
    if INTERPRET:
        return [
            triton.Config({"BM": block_m, "BN": block_n, "BK": 32, "GROUP_M": 4})
            for block_m, block_n in [(32, 32), (64, 32), (32, 64)]
        ]
    # Each config must fit in the shared memory of one block: 99 KB on sm_89 (L40).
    # Shared memory is about (BM*BK + BK*BN) * 2 bytes * num_stages for fp16.
    return [
        triton.Config(
            {"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_stages=3, num_warps=8
        ),
        triton.Config(
            {"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4
        ),
        triton.Config(
            {"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=5, num_warps=2
        ),
    ]


if HAS_TRITON:

    @triton.jit
    def add_kernel(X, Y, OUT, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n  # the last tile can be partly outside the vector
        x = tl.load(X + offs, mask=mask)
        y = tl.load(Y + offs, mask=mask)
        tl.store(OUT + offs, x + y, mask=mask)

    @triton.jit
    def softmax_kernel(X, Y, n_cols, stride, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        # Padding lanes load -inf: they do not change the max, and exp(-inf) = 0.
        x = tl.load(X + row * stride + offs, mask=mask, other=float("-inf"))
        x = x.to(tl.float32)
        numerator = tl.exp(x - tl.max(x, axis=0))
        y = numerator / tl.sum(numerator, axis=0)
        tl.store(Y + row * stride + offs, y.to(Y.dtype.element_ty), mask=mask)

    @triton.autotune(
        configs=matmul_configs(),
        key=["M", "N", "K"],
        do_bench=cpu_bench if INTERPRET else None,
    )
    @triton.jit
    def matmul_kernel(
        A,
        B,
        C,
        M,
        N,
        K,
        sam,
        sak,
        sbk,
        sbn,
        scm,
        scn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # sam, sak, sbk, sbn, scm, scn: the strides of A, B, and C (in elements).
        # The grouped launch order of grouped_pid.
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + pid_in_group % group_size_m
        pid_n = pid_in_group // group_size_m
        # The row, column, and K indices of the tiles of this program.
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        a_ptrs = A + offs_m[:, None] * sam + offs_k[None, :] * sak  # (BM, BK)
        b_ptrs = B + offs_k[:, None] * sbk + offs_n[None, :] * sbn  # (BK, BN)
        accumulator = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] + k < K)
            b_mask = (offs_k[:, None] + k < K) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            accumulator += tl.dot(a, b)
            a_ptrs += BK * sak
            b_ptrs += BK * sbk
        c_ptrs = C + offs_m[:, None] * scm + offs_n[None, :] * scn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, accumulator.to(C.dtype.element_ty), mask=c_mask)

    @triton.jit
    def rmsnorm_rope_kernel(
        X, W, COS, SIN, POS, Y, eps, D: tl.constexpr, HALF: tl.constexpr
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, HALF)
        x1 = tl.load(X + row * D + offs).to(tl.float32)
        x2 = tl.load(X + row * D + HALF + offs).to(tl.float32)
        sum_of_squares = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
        inv_rms = 1.0 / tl.sqrt(sum_of_squares / D + eps)
        y1 = x1 * inv_rms * tl.load(W + offs).to(tl.float32)
        y2 = x2 * inv_rms * tl.load(W + HALF + offs).to(tl.float32)
        # The second half of a rope_cache row repeats the first half: load one half.
        p = tl.load(POS + row)
        c = tl.load(COS + p * D + offs).to(tl.float32)
        s = tl.load(SIN + p * D + offs).to(tl.float32)
        out1 = y1 * c - y2 * s
        out2 = y2 * c + y1 * s
        tl.store(Y + row * D + offs, out1.to(Y.dtype.element_ty))
        tl.store(Y + row * D + HALF + offs, out2.to(Y.dtype.element_ty))

    @triton.jit
    def flash_fwd_kernel(
        Q,
        K,
        V,
        OUT,
        N,
        scale,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        CAUSAL: tl.constexpr,
    ):
        pid_m = tl.program_id(0)  # the query block
        batch_head = tl.program_id(1)  # the (batch, head) pair
        head_start = batch_head * N * D  # each (N, D) head is contiguous
        offs_m = pid_m * BM + tl.arange(0, BM)  # query indices
        offs_d = tl.arange(0, D)
        q_mask = offs_m[:, None] < N
        q_ptrs = Q + head_start + offs_m[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptrs, mask=q_mask, other=0.0)  # (BM, D)
        m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
        row_sum = tl.zeros((BM,), dtype=tl.float32)
        o_tilde = tl.zeros((BM, D), dtype=tl.float32)
        key_end = N
        if CAUSAL:
            # Skip the key blocks above the diagonal.
            key_end = tl.minimum(N, (pid_m + 1) * BM)
        for start in range(0, key_end, BN):
            offs_n = start + tl.arange(0, BN)  # key indices
            kv_mask = offs_n[:, None] < N
            kv_offsets = head_start + offs_n[:, None] * D + offs_d[None, :]
            k = tl.load(K + kv_offsets, mask=kv_mask, other=0.0)  # (BN, D)
            v = tl.load(V + kv_offsets, mask=kv_mask, other=0.0)
            scores = tl.dot(q, tl.trans(k)) * scale  # (BM, BN)
            valid = offs_n[None, :] < N
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            scores = tl.where(valid, scores, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            correction = tl.exp(m_i - m_new)
            p_tilde = tl.exp(scores - m_new[:, None])
            row_sum = row_sum * correction + tl.sum(p_tilde, axis=1)
            pv = tl.dot(p_tilde.to(v.dtype), v)
            o_tilde = o_tilde * correction[:, None] + pv
            m_i = m_new
        out = o_tilde / row_sum[:, None]
        out_ptrs = OUT + head_start + offs_m[:, None] * D + offs_d[None, :]
        tl.store(out_ptrs, out.to(OUT.dtype.element_ty), mask=q_mask)


if HAS_TRITON:

    @triton.jit
    def tma_scale_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
        """Y = 2 X, one (BM, BN) tile per program, through tensor descriptors.

        A tensor descriptor tells the compiler the shape, the strides, and the
        tile shape. On sm_90 and later, Triton can lower the load and the store
        to TMA instructions. On sm_89 it uses normal loads and stores. This
        kernel exists to compare the compiled code (``compile_report``). To run
        it on a GPU, you must also call ``triton.set_allocator``.
        """
        x_desc = tl.make_tensor_descriptor(
            X, shape=[M, N], strides=[N, 1], block_shape=[BM, BN]
        )
        y_desc = tl.make_tensor_descriptor(
            Y, shape=[M, N], strides=[N, 1], block_shape=[BM, BN]
        )
        tile_start = [tl.program_id(0) * BM, tl.program_id(1) * BN]
        y_desc.store(tile_start, x_desc.load(tile_start) * 2)


_INSTR = (
    r"^\s*(?:@!?%p\d+\s+)?((?:cp\.async\.bulk\.tensor|cp\.async(?!\.bulk)|mma\.sync|wgmma\.mma_async|"
    r"tcgen05\.mma|tcgen05\.alloc|ldmatrix|ld\.global|st\.global|mbarrier\.try_wait))"
)


def compile_report(
    kernel: str,
    arch: int,
    num_warps: int = 4,
    num_stages: int = 3,
    blocks=(128, 128, 32),
) -> dict:
    """Compile a kernel of this module for an NVIDIA target, with no GPU. Return facts.

    kernel is "matmul" or "tma_scale". arch is 89 (Ada, L40), 90 (Hopper,
    H100) or 100 (Blackwell, B200). The result has the PTX target, the
    families of memory and matrix instructions in the PTX, and the static
    shared memory in bytes. Linux only (Triton ships ptxas for Linux).
    """
    import json
    import re
    import subprocess
    import sys

    if INTERPRET:
        # An interpreted kernel cannot be compiled. Compile in a new process without the interpreter.
        env = dict(os.environ, TRITON_INTERPRET="0", TRITON_DEFAULT_FP_FUSION="1")
        code = (
            "import json, sys, warnings; warnings.simplefilter('ignore');"
            "from llmlab.kernels_triton import compile_report as c;"
            "k, a, w, s, b = json.loads(sys.argv[1]);"
            "print(json.dumps(c(k, a, w, s, tuple(b))))"
        )
        args = json.dumps([kernel, arch, num_warps, num_stages, list(blocks)])
        result = subprocess.run(
            [sys.executable, "-c", code, args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = result.stdout.strip().splitlines()[-1]
        return json.loads(last_line)

    from triton.backends.compiler import GPUTarget

    # Tell the compiler that these arguments are multiples of 16 (aligned pointers).
    div16 = [["tt.divisibility", 16]]
    if kernel == "matmul":
        signature = {
            "A": "*fp16",
            "B": "*fp16",
            "C": "*fp16",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "sam": "i32",
            "sak": "constexpr",
            "sbk": "i32",
            "sbn": "constexpr",
            "scm": "i32",
            "scn": "constexpr",
            "BM": "constexpr",
            "BN": "constexpr",
            "BK": "constexpr",
            "GROUP_M": "constexpr",
        }
        constants = {
            "sak": 1,
            "sbn": 1,
            "scn": 1,
            "BM": blocks[0],
            "BN": blocks[1],
            "BK": blocks[2],
            "GROUP_M": 8,
        }
        attrs = {(i,): div16 for i in (0, 1, 2, 3, 4, 5, 6, 8, 10)}
        jit_fn = matmul_kernel.fn  # the JIT function inside the autotuner
    elif kernel == "tma_scale":
        signature = {
            "X": "*fp16",
            "Y": "*fp16",
            "M": "i32",
            "N": "i32",
            "BM": "constexpr",
            "BN": "constexpr",
        }
        constants = {"BM": blocks[0], "BN": blocks[1]}
        attrs = {(i,): div16 for i in (0, 1, 3)}
        jit_fn = tma_scale_kernel
    else:
        raise ValueError(kernel)
    source = triton.compiler.ASTSource(
        fn=jit_fn, signature=signature, constexprs=constants, attrs=attrs
    )
    compiled = triton.compile(
        source,
        target=GPUTarget("cuda", arch, 32),
        options=dict(num_warps=num_warps, num_stages=num_stages),
    )
    ptx = compiled.asm["ptx"]
    return {
        "target": re.findall(r"\.target (\w+)", ptx)[0],
        "instructions": sorted(set(re.findall(_INSTR, ptx, re.M))),
        "shared_bytes": compiled.metadata.shared,
    }


def _need_triton():
    if not HAS_TRITON:
        raise RuntimeError(
            "triton is not installed. Use Linux (scripts/docker_test.sh) or a GPU host."
        )


def triton_add(x, y, block: int = 1024):
    _need_triton()
    out = torch.empty_like(x)
    n = x.numel()
    add_kernel[(triton.cdiv(n, block),)](x, y, out, n, BLOCK=block)
    return out


def triton_softmax(x):
    _need_triton()
    x = x.contiguous()
    y = torch.empty_like(x)
    softmax_kernel[(x.shape[0],)](
        x, y, x.shape[1], x.stride(0), BLOCK=triton.next_power_of_2(x.shape[1])
    )
    return y


def triton_matmul(a, b):
    _need_triton()
    M, K = a.shape
    _, N = b.shape
    c = torch.empty(M, N, device=a.device, dtype=a.dtype)

    def grid(meta):
        # The tile sizes come from the config that the autotuner selects.
        return (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)

    matmul_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )
    return c


def triton_rmsnorm_rope(x, weight, cos, sin, pos, eps: float = 1e-6):
    """x: (R, D) contiguous, D a power of 2. Same math as ``rmsnorm_rope_ref``."""
    _need_triton()
    x = x.contiguous()
    R, D = x.shape
    y = torch.empty_like(x)
    rmsnorm_rope_kernel[(R,)](
        x, weight, cos.contiguous(), sin.contiguous(), pos, y, eps, D=D, HALF=D // 2
    )
    return y


def triton_flash_attention(q, k, v, causal: bool = False, BM: int = 64, BN: int = 64):
    """q, k, v: (B, H, N, d) with d a power of 2 and d >= 16. Returns (B, H, N, d)."""
    _need_triton()
    B, H, N, D = q.shape
    # The kernel expects (B * H, N, D) with each head contiguous.
    q_heads = q.reshape(B * H, N, D).contiguous()
    k_heads = k.reshape(B * H, N, D).contiguous()
    v_heads = v.reshape(B * H, N, D).contiguous()
    out = torch.empty_like(q_heads)
    grid = (triton.cdiv(N, BM), B * H)
    scale = 1.0 / math.sqrt(D)
    flash_fwd_kernel[grid](
        q_heads, k_heads, v_heads, out, N, scale, D=D, BM=BM, BN=BN, CAUSAL=causal
    )
    return out.reshape(B, H, N, D)


def cuda_time_ms(fn, reps: int = 50, warmup: int = 10) -> float:
    """Mean time of fn() on the GPU in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps
