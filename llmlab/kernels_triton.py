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


def warp_sectors(stride: int, elem_bytes: int = 4, warp: int = WARP_SIZE, sector: int = 32):
    """Memory sectors that one warp touches when lane j reads element j * stride.

    Returns (sectors, efficiency). Efficiency is the useful bytes divided by
    the bytes that the memory system moves (CUDA Best Practices Guide 10.2.1).
    """
    addrs = [lane * stride * elem_bytes for lane in range(warp)]
    sectors = len({a // sector for a in addrs})
    return sectors, warp * elem_bytes / (sectors * sector)


def occupancy_sm89(threads_per_block: int, regs_per_thread: int, smem_per_block: int):
    """A SIMPLIFIED occupancy model for compute capability 8.9 (Ada, L40).

    Limits from the CUDA Programming Guide (compute capabilities table) and the
    Ada tuning guide: 24 blocks, 48 warps, 1536 threads, 64K registers and
    100 KB of shared memory per SM. CUDA reserves 1 KB of shared memory per
    block. The model ignores the allocation granularity of registers and of
    shared memory, so the real occupancy can be lower. Returns a dict.
    """
    warps = math.ceil(threads_per_block / WARP_SIZE)
    limits = {
        "blocks": 24,
        "warps": 48 // warps,
        "registers": 65536 // max(1, regs_per_thread * warps * WARP_SIZE),
        "shared memory": (100 * 1024) // (smem_per_block + 1024),
    }
    blocks = min(limits.values())
    return {"blocks_per_sm": blocks, "occupancy": blocks * warps / 48,
            "limited_by": min(limits, key=limits.get), "limits": limits}


# ---------------------------------------------------------------------------
# 2. Softmax
# ---------------------------------------------------------------------------


def online_softmax(x, block: int = 128):
    """Softmax over the last dim with one pass for the statistics (Milakov Alg. 3).

    The loop reads ``block`` columns at a time and keeps a running max m and a
    running sum l = sum exp(x - m). A second pass writes the output.
    """
    m = torch.full(x.shape[:-1], float("-inf"), dtype=torch.float32)
    l = torch.zeros(x.shape[:-1], dtype=torch.float32)
    xf = x.float()
    for s in range(0, x.shape[-1], block):
        xb = xf[..., s:s + block]
        m_new = torch.maximum(m, xb.amax(-1))
        # A row that is all -inf so far has m_new = -inf, and -inf - (-inf) is NaN.
        # A finite reference value gives exp(-inf - ref) = 0 instead.
        ref = m_new.clamp_min(torch.finfo(torch.float32).min)
        l = l * torch.exp(m - ref) + torch.exp(xb - ref[..., None]).sum(-1)
        m = m_new
    return (torch.exp(xf - m[..., None]) / l[..., None]).to(x.dtype)


def softmax_traffic(M: int, N: int):
    """Elements read and written by row softmax of an (M, N) matrix.

    "naive" is the five-kernel version of the Triton fused-softmax tutorial
    (read 5MN + 2M, write 3MN + 2M). "fused" reads the input once and writes the
    output once.
    """
    return {"naive": {"read": 5 * M * N + 2 * M, "write": 3 * M * N + 2 * M},
            "fused": {"read": M * N, "write": M * N}}


# ---------------------------------------------------------------------------
# 3. Tiled matmul
# ---------------------------------------------------------------------------


def tiled_matmul_ref(A, B, BM: int = 32, BN: int = 32, BK: int = 32):
    """C = A @ B, one (BM, BN) output tile at a time, BK columns of A per step."""
    M, K = A.shape
    _, N = B.shape
    C = torch.empty(M, N, dtype=torch.float32)
    for i in range(0, M, BM):
        for j in range(0, N, BN):
            acc = torch.zeros(min(BM, M - i), min(BN, N - j), dtype=torch.float32)
            for k in range(0, K, BK):
                acc += A[i:i + BM, k:k + BK].float() @ B[k:k + BK, j:j + BN].float()
            C[i:i + BM, j:j + BN] = acc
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
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


def tiles_loaded(num_pid_m: int, num_pid_n: int, k_tiles: int, n_programs: int, group_m: int = 1,
                 pid_map=None):
    """Distinct input tiles that the first ``n_programs`` output tiles read.

    Output tile (m, n) reads the k_tiles tiles of row-block m of A and of
    column-block n of B. Programs that run at the same time share the tiles
    through the L2 cache, so fewer distinct tiles means less DRAM traffic.
    ``pid_map`` has the signature of ``grouped_pid`` (the default).
    """
    pid_map = pid_map or grouped_pid
    rows, cols = set(), set()
    for pid in range(n_programs):
        m, n = pid_map(pid, num_pid_m, num_pid_n, group_m)
        rows.add(m)
        cols.add(n)
    return (len(rows) + len(cols)) * k_tiles


def l2_misses(num_pid_m: int, num_pid_n: int, k_tiles: int, group_m: int,
              cache_tiles: int, concurrent: int):
    """Tile loads from DRAM for a whole matmul, with an LRU cache as a model of L2.

    The programs run in waves of ``concurrent`` programs. Inside a wave, all
    programs step through K together. Each step reads one tile of A and one
    tile of B per program. The cache holds ``cache_tiles`` tiles. This is a
    model: a real L2 cache has sets, lines, and other traffic.
    """
    from collections import OrderedDict

    cache, misses = OrderedDict(), 0
    total = num_pid_m * num_pid_n
    for w in range(0, total, concurrent):
        wave = [grouped_pid(p, num_pid_m, num_pid_n, group_m) for p in range(w, min(total, w + concurrent))]
        for k in range(k_tiles):
            for m, n in wave:
                for key in (("A", m, k), ("B", k, n)):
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
                self.bytes += sum(t.numel() * t.element_size() for t in tree_leaves((args, kwargs, out))
                                  if isinstance(t, torch.Tensor))
            return out

    with _Count() as c:
        fn(*args, **kwargs)
    return c.ops, c.bytes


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
                for t in tree_leaves(out):
                    if isinstance(t, torch.Tensor):
                        self.largest = max(self.largest, t.numel())
            return out

    with _Max() as c:
        fn(*args, **kwargs)
    return c.largest


def rmsnorm_rope_ref(x, weight, cos, sin, pos, eps: float = 1e-6):
    """RMSNorm over the last dim, then RoPE in the half-split layout of Llama.

    x: (R, D) rows, weight: (D,), cos and sin: (max_len, D) from
    ``llmlab.modern.rope_cache``, pos: (R,) integer positions.
    """
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    c, s = cos[pos].float(), sin[pos].float()
    y1, y2 = y.chunk(2, dim=-1)
    rot = torch.cat([-y2, y1], dim=-1)
    return (y * c + rot * s).to(x.dtype)


# ---------------------------------------------------------------------------
# 5. FlashAttention (forward pass) and its traffic model
# ---------------------------------------------------------------------------


def flash_attention_ref(q, k, v, causal: bool = False, Br: int = 64, Bc: int = 64,
                        rescale_threshold: float = 0.0, stats: dict | None = None):
    """Blockwise attention with the online softmax (FlashAttention-2 forward pass).

    q, k, v: (..., N, d). The loop keeps, for each query block, the running row
    max m, the running sum l, and the un-normalized output acc. It never makes
    the (N, N) score matrix.

    rescale_threshold > 0 gives the lazy rescaling idea of FlashAttention-4:
    a row changes its reference max only if the new block max is more than the
    threshold above it. The result is still exact, because acc and l always
    use the same reference. The exponentials stay at most exp(threshold).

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
        qi = q[..., i:i + Br, :].float()
        rows = torch.arange(i, i + qi.shape[-2])
        m = torch.full(qi.shape[:-1], float("-inf"))
        l = torch.zeros(qi.shape[:-1])
        acc = torch.zeros(qi.shape)
        hi = min(N, i + Br) if causal else N
        for j in range(0, hi, Bc):
            kj, vj = k[..., j:j + Bc, :].float(), v[..., j:j + Bc, :].float()
            s = qi @ kj.transpose(-2, -1) * scale
            largest = max(largest, s.shape[-2] * s.shape[-1])
            if causal:
                cols = torch.arange(j, j + kj.shape[-2])
                s = s.masked_fill(cols[None, :] > rows[:, None], float("-inf"))
            block_max = s.amax(-1)
            change = block_max > m + rescale_threshold
            m_new = torch.where(change, block_max, m)
            rescales += int(change[m > float("-inf")].sum())   # the first block sets m: no rescale
            row_blocks += int((m > float("-inf")).sum())
            ref = m_new.clamp_min(torch.finfo(torch.float32).min)   # no NaN for a fully masked row
            alpha = torch.exp(m - ref)
            p = torch.exp(s - ref[..., None])
            l = l * alpha + p.sum(-1)
            acc = acc * alpha[..., None] + p @ vj
            m = m_new
        out[..., i:i + Br, :] = acc / l[..., None]
        lse[..., i:i + Br] = m + torch.log(l)
    if stats is not None:
        stats.update(largest_tile=largest, rescales=rescales, row_blocks=row_blocks, lse=lse)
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
    return {"standard": 4 * N * d + 4 * N * N,
            "flash": 2 * N * d + 2 * N * d * math.ceil(N / Br),
            "flash_l2": 4 * N * d}


# ---------------------------------------------------------------------------
# 6. A load/compute pipeline with s stages (the idea behind TMA, cp.async,
#    num_stages, and warp specialization)
# ---------------------------------------------------------------------------


def pipeline_time(n_tiles: int, t_latency: float, t_compute: float, stages: int, t_issue: float = 0.0):
    """Total time to load and compute n tiles with an s-stage circular buffer.

    A producer issues one load per tile. A load needs ``t_latency`` until its
    data is in shared memory, and the producer can issue the next load
    ``t_issue`` later. Tile j uses buffer slot j % s, so its load waits until
    the consumer has finished tile j - s. The consumer computes tile j after its
    data is ready and after tile j - 1. With s = 1 nothing overlaps.
    """
    start, comp_end = [0.0] * n_tiles, [0.0] * n_tiles
    for j in range(n_tiles):
        free = comp_end[j - stages] if j >= stages else 0.0
        start[j] = max(start[j - 1] + t_issue if j else 0.0, free)
        ready = start[j] + t_latency
        comp_end[j] = max(ready, comp_end[j - 1] if j else 0.0) + t_compute
    return comp_end[-1]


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

    text = open(__file__).read()
    m = re.search(rf"^    @triton\.jit\n    def {name}\(.*?(?=^    @triton|^\S|\Z)", text, re.S | re.M)
    if m is None:
        raise KeyError(name)
    lines = [ln[4:] for ln in m.group(0).rstrip().splitlines()]
    return "\n".join(lines)


def cpu_bench(fn, quantiles=None, reps: int = 3, **_):
    """A timer for the autotuner in interpreter mode (there is no GPU driver)."""
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    med = ts[len(ts) // 2]
    return [med, ts[0], ts[-1]] if quantiles else med


def matmul_configs():
    """Autotune configs: small tiles for the interpreter, tutorial-style tiles for a GPU."""
    if not HAS_TRITON:
        return []
    if INTERPRET:
        return [triton.Config({"BM": bm, "BN": bn, "BK": 32, "GROUP_M": 4})
                for bm, bn in [(32, 32), (64, 32), (32, 64)]]
    # Each config must fit in the shared memory of one block: 99 KB on sm_89 (L40).
    # Shared memory is about (BM*BK + BK*BN) * 2 bytes * num_stages for fp16.
    return [
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 128, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=5, num_warps=2),
    ]


if HAS_TRITON:

    @triton.jit
    def add_kernel(X, Y, OUT, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(OUT + offs, tl.load(X + offs, mask=mask) + tl.load(Y + offs, mask=mask), mask=mask)

    @triton.jit
    def softmax_kernel(X, Y, n_cols, stride, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(X + row * stride + offs, mask=mask, other=float("-inf")).to(tl.float32)
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        tl.store(Y + row * stride + offs, (e / tl.sum(e, axis=0)).to(Y.dtype.element_ty), mask=mask)

    @triton.autotune(configs=matmul_configs(), key=["M", "N", "K"],
                     do_bench=cpu_bench if INTERPRET else None)
    @triton.jit
    def matmul_kernel(A, B, C, M, N, K, sam, sak, sbk, sbn, scm, scn,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        a_ptrs = A + rm[:, None] * sam + rk[None, :] * sak
        b_ptrs = B + rk[:, None] * sbk + rn[None, :] * sbn
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] + k < K), other=0.0)
            b = tl.load(b_ptrs, mask=(rk[:, None] + k < K) & (rn[None, :] < N), other=0.0)
            acc += tl.dot(a, b)
            a_ptrs += BK * sak
            b_ptrs += BK * sbk
        tl.store(C + rm[:, None] * scm + rn[None, :] * scn, acc.to(C.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def rmsnorm_rope_kernel(X, W, COS, SIN, POS, Y, eps, D: tl.constexpr, HALF: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, HALF)
        x1 = tl.load(X + row * D + offs).to(tl.float32)
        x2 = tl.load(X + row * D + HALF + offs).to(tl.float32)
        rstd = 1.0 / tl.sqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D + eps)
        y1 = x1 * rstd * tl.load(W + offs).to(tl.float32)
        y2 = x2 * rstd * tl.load(W + HALF + offs).to(tl.float32)
        p = tl.load(POS + row)
        c = tl.load(COS + p * D + offs).to(tl.float32)
        s = tl.load(SIN + p * D + offs).to(tl.float32)
        tl.store(Y + row * D + offs, (y1 * c - y2 * s).to(Y.dtype.element_ty))
        tl.store(Y + row * D + HALF + offs, (y2 * c + y1 * s).to(Y.dtype.element_ty))

    @triton.jit
    def flash_fwd_kernel(Q, K, V, O, N, scale, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                         CAUSAL: tl.constexpr):
        pid_m = tl.program_id(0)
        bh = tl.program_id(1)
        base = bh * N * D
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
        m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BM,), dtype=tl.float32)
        acc = tl.zeros((BM, D), dtype=tl.float32)
        hi = N
        if CAUSAL:
            hi = tl.minimum(N, (pid_m + 1) * BM)      # skip the key blocks above the diagonal
        for start in range(0, hi, BN):
            offs_n = start + tl.arange(0, BN)
            kv_mask = offs_n[:, None] < N
            k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
            v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=kv_mask, other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            valid = offs_n[None, :] < N
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        acc = acc / l_i[:, None]
        tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(O.dtype.element_ty),
                 mask=offs_m[:, None] < N)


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
        dx = tl.make_tensor_descriptor(X, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
        dy = tl.make_tensor_descriptor(Y, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        dy.store([pid_m * BM, pid_n * BN], dx.load([pid_m * BM, pid_n * BN]) * 2)


_INSTR = (r"^\s*(?:@!?%p\d+\s+)?((?:cp\.async\.bulk\.tensor|cp\.async(?!\.bulk)|mma\.sync|wgmma\.mma_async|"
          r"tcgen05\.mma|tcgen05\.alloc|ldmatrix|ld\.global|st\.global|mbarrier\.try_wait))")


def compile_report(kernel: str, arch: int, num_warps: int = 4, num_stages: int = 3,
                   blocks=(128, 128, 32)) -> dict:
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
        code = ("import json, sys, warnings; warnings.simplefilter('ignore');"
                "from llmlab.kernels_triton import compile_report as c;"
                "k, a, w, s, b = json.loads(sys.argv[1]);"
                "print(json.dumps(c(k, a, w, s, tuple(b))))")
        args = json.dumps([kernel, arch, num_warps, num_stages, list(blocks)])
        out = subprocess.run([sys.executable, "-c", code, args], env=env, capture_output=True, text=True, check=True)
        return json.loads(out.stdout.strip().splitlines()[-1])

    from triton.backends.compiler import GPUTarget

    div16 = [["tt.divisibility", 16]]
    if kernel == "matmul":
        sig = {"A": "*fp16", "B": "*fp16", "C": "*fp16", "M": "i32", "N": "i32", "K": "i32",
               "sam": "i32", "sak": "constexpr", "sbk": "i32", "sbn": "constexpr", "scm": "i32", "scn": "constexpr",
               "BM": "constexpr", "BN": "constexpr", "BK": "constexpr", "GROUP_M": "constexpr"}
        const = {"sak": 1, "sbn": 1, "scn": 1, "BM": blocks[0], "BN": blocks[1], "BK": blocks[2], "GROUP_M": 8}
        attrs = {(i,): div16 for i in (0, 1, 2, 3, 4, 5, 6, 8, 10)}
        fn = matmul_kernel.fn                       # the JIT function inside the autotuner
    elif kernel == "tma_scale":
        sig = {"X": "*fp16", "Y": "*fp16", "M": "i32", "N": "i32", "BM": "constexpr", "BN": "constexpr"}
        const = {"BM": blocks[0], "BN": blocks[1]}
        attrs = {(i,): div16 for i in (0, 1, 3)}
        fn = tma_scale_kernel
    else:
        raise ValueError(kernel)
    src = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=const, attrs=attrs)
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                       options=dict(num_warps=num_warps, num_stages=num_stages))
    ptx = k.asm["ptx"]
    return {"target": re.findall(r"\.target (\w+)", ptx)[0],
            "instructions": sorted(set(re.findall(_INSTR, ptx, re.M))),
            "shared_bytes": k.metadata.shared}


def _need_triton():
    if not HAS_TRITON:
        raise RuntimeError("triton is not installed. Use Linux (scripts/docker_test.sh) or a GPU host.")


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
    softmax_kernel[(x.shape[0],)](x, y, x.shape[1], x.stride(0), BLOCK=triton.next_power_of_2(x.shape[1]))
    return y


def triton_matmul(a, b):
    _need_triton()
    M, K = a.shape
    _, N = b.shape
    c = torch.empty(M, N, device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    matmul_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        c.stride(0), c.stride(1))
    return c


def triton_rmsnorm_rope(x, weight, cos, sin, pos, eps: float = 1e-6):
    """x: (R, D) contiguous, D a power of 2. Same math as ``rmsnorm_rope_ref``."""
    _need_triton()
    x = x.contiguous()
    R, D = x.shape
    y = torch.empty_like(x)
    rmsnorm_rope_kernel[(R,)](x, weight, cos.contiguous(), sin.contiguous(), pos, y, eps, D=D, HALF=D // 2)
    return y


def triton_flash_attention(q, k, v, causal: bool = False, BM: int = 64, BN: int = 64):
    """q, k, v: (B, H, N, d) with d a power of 2 and d >= 16. Returns (B, H, N, d)."""
    _need_triton()
    B, H, N, D = q.shape
    q3, k3, v3 = (t.reshape(B * H, N, D).contiguous() for t in (q, k, v))
    o = torch.empty_like(q3)
    grid = (triton.cdiv(N, BM), B * H)
    flash_fwd_kernel[grid](q3, k3, v3, o, N, 1.0 / math.sqrt(D), D=D, BM=BM, BN=BN, CAUSAL=causal)
    return o.reshape(B, H, N, D)


def cuda_time_ms(fn, reps: int = 50, warmup: int = 10) -> float:
    """Mean time of fn() on the GPU in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps
