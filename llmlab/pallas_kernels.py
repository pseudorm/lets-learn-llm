"""TPU and AMD ideas that run on a CPU: the reference code of notebook 14.

Contents
--------
* ``systolic_matmul``: a cycle-by-cycle NumPy model of a weight-stationary
  systolic array (the MXU of a TPU). ``systolic_cycles`` gives its latency.
* ``mxu_utilization``: the fraction of MXU work that is not padding.
* ``bucket_len`` and ``pad_to_bucket``: shape bucketing for ``jax.jit``.
* ``pallas_matmul`` and ``pallas_rmsnorm``: JAX Pallas kernels with a grid and
  BlockSpecs. They run on a CPU with ``interpret=True`` (generic interpreter)
  or ``interpret=pltpu.InterpretParams()`` (TPU interpreter, which also
  checks TPU rules such as "do not revisit an output block").
* ``matmul_vmem_bytes``: the VMEM that one grid step of ``pallas_matmul`` uses.
* ``hlo_collectives``: the collectives in a compiled XLA program.
* ``amd_occupancy``: the occupancy formula of the ROCm workload guide.

The Triton kernel that notebook 14 compiles for AMD targets is in
``llmlab/pallas_kernels_triton.py``, because Triton is not available on macOS.

Conventions: ``M, K, N`` are the matmul sizes (``(M, K) @ (K, N)``). ``n`` is
the side of a square systolic array. ``bm, bn, bk`` are block sizes.
"""
from __future__ import annotations

import math
import re

import numpy as np


# ----------------------------------------------------------------------------
# The MXU: a weight-stationary systolic array
# ----------------------------------------------------------------------------
def systolic_cycles(M: int, n: int) -> int:
    """Cycles from the first input to the last output for M input rows on an n x n array.

    Row m enters array row i at cycle m + i and reaches column j at cycle m + i + j.
    The last result leaves the bottom of the last column at cycle (M-1) + (n-1) + (n-1).
    The weight load is not counted.
    """
    return M + 2 * n - 2


def systolic_matmul(X: np.ndarray, W: np.ndarray, return_trace: bool = False):
    """Compute X @ W on a simulated n x n weight-stationary systolic array.

    X: (M, n), W: (n, n). PE (i, j) holds W[i, j]. Inputs move right one PE per
    cycle. Partial sums move down one PE per cycle. Row i of the inputs is
    delayed by i cycles (the skew), so that X[m, i] meets the partial sum of
    output (m, j) in PE (i, j) at cycle m + i + j.

    Returns Y (M, n) and the number of cycles. With return_trace=True, also
    returns the number of busy PEs in each cycle.
    """
    M, n = X.shape
    assert W.shape == (n, n), "this model uses a square array: pad W to (n, n)"
    x_reg = np.zeros((n, n), dtype=np.float64)     # the input value that is in each PE
    p_reg = np.zeros((n, n), dtype=np.float64)     # the partial sum that leaves each PE
    Y = np.zeros((M, n), dtype=np.float64)
    T = systolic_cycles(M, n)
    busy = []
    rows = np.arange(n)
    for t in range(T):
        # Inputs: shift right by one PE. Row i gets X[t - i, i] on the left edge.
        x_reg[:, 1:] = x_reg[:, :-1].copy()
        m_in = t - rows
        ok = (m_in >= 0) & (m_in < M)
        x_reg[:, 0] = np.where(ok, X[np.clip(m_in, 0, M - 1), rows], 0.0)
        # Partial sums: take the sum from the PE above, add the local product.
        above = np.vstack([np.zeros((1, n)), p_reg[:-1]])
        p_reg = above + x_reg * W
        # Column j emits the result of input row m = t - (n - 1) - j at the bottom.
        m_out = t - (n - 1) - rows
        done = (m_out >= 0) & (m_out < M)
        Y[m_out[done], rows[done]] = p_reg[n - 1, done]
        if return_trace:
            i, j = np.meshgrid(rows, rows, indexing="ij")
            m_at = t - i - j
            busy.append(int(((m_at >= 0) & (m_at < M)).sum()))
    return (Y, T, busy) if return_trace else (Y, T)


def mxu_utilization(M: int, K: int, N: int, mxu: int) -> float:
    """Useful MACs / MACs that the MXU does when K and N are padded to multiples of mxu.

    The M dimension streams through the array, so it is not padded here.
    """
    Kp = math.ceil(K / mxu) * mxu
    Np = math.ceil(N / mxu) * mxu
    return (K * N) / (Kp * Np)


# ----------------------------------------------------------------------------
# Static shapes: buckets
# ----------------------------------------------------------------------------
def bucket_len(n: int, buckets=(16, 32, 64, 128, 256, 512)) -> int:
    """The smallest bucket that is at least n."""
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"length {n} is larger than the largest bucket {buckets[-1]}")


def pad_to_bucket(x: np.ndarray, buckets=(16, 32, 64, 128, 256, 512)):
    """Pad the last axis of x with zeros to its bucket. Returns (padded, mask)."""
    n = x.shape[-1]
    b = bucket_len(n, buckets)
    pad = [(0, 0)] * (x.ndim - 1) + [(0, b - n)]
    mask = np.zeros(x.shape[:-1] + (b,), dtype=bool)
    mask[..., :n] = True
    return np.pad(x, pad), mask


# ----------------------------------------------------------------------------
# Pallas kernels
# ----------------------------------------------------------------------------
def _matmul_kernel(x_ref, y_ref, o_ref, acc_ref):
    """One grid step (i, j, k): acc += x_block @ y_block. Write o at the last k."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    @pl.when(pl.program_id(2) == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(x_ref[...], y_ref[...], preferred_element_type=jnp.float32)

    @pl.when(pl.program_id(2) == pl.num_programs(2) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def pallas_matmul(a, b, bm: int = 128, bn: int = 128, bk: int = 128, interpret=True):
    """(M, K) @ (K, N) with a Pallas kernel. Each size must be a multiple of its block.

    The grid is (M/bm, N/bn, K/bk). The reduction axis k is the last grid axis,
    so that each output block stays in VMEM while its sum is built.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    M, K = a.shape
    K2, N = b.shape
    assert K == K2 and M % bm == 0 and N % bn == 0 and K % bk == 0
    return pl.pallas_call(
        _matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), a.dtype),
        grid=(M // bm, N // bn, K // bk),
        in_specs=[pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                  pl.BlockSpec((bk, bn), lambda i, j, k: (k, j))],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=interpret,
    )(a, b)


def _rmsnorm_kernel(x_ref, w_ref, o_ref, *, eps):
    import jax.numpy as jnp

    x = x_ref[...].astype(jnp.float32)
    inv = 1.0 / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    o_ref[...] = (x * inv * w_ref[...].astype(jnp.float32)).astype(o_ref.dtype)


def pallas_rmsnorm(x, w, eps: float = 1e-6, block_rows: int = 8, interpret=True):
    """RMSNorm over the last axis. x: (R, d), w: (1, d). One grid step = block_rows rows."""
    import functools

    import jax
    from jax.experimental import pallas as pl

    R, d = x.shape
    assert R % block_rows == 0
    return pl.pallas_call(
        functools.partial(_rmsnorm_kernel, eps=eps),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(R // block_rows,),
        in_specs=[pl.BlockSpec((block_rows, d), lambda i: (i, 0)),
                  pl.BlockSpec((1, d), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((block_rows, d), lambda i: (i, 0)),
        interpret=interpret,
    )(x, w)


def simulate_hbm_bytes(grid, operands) -> int:
    """Bytes that a pipelined pallas_call moves between HBM and VMEM.

    grid: a tuple of grid sizes. operands: a list of (index_map, block_shape, itemsize).
    The grid runs in lexicographic order (the last axis is the inner loop). A block is
    copied only when its block index is different from the index of the step before.
    The same rule holds for an output (the copy-out happens when its index changes),
    so inputs and outputs are counted the same way.
    """
    import itertools

    total = 0
    last = [None] * len(operands)
    for g in itertools.product(*(range(n) for n in grid)):
        for o, (index_map, block, itemsize) in enumerate(operands):
            idx = tuple(index_map(*g))
            if idx != last[o]:
                total += math.prod(block) * itemsize
                last[o] = idx
    return total


def matmul_vmem_bytes(bm: int, bn: int, bk: int, in_bytes: int = 2, out_bytes: int = 2,
                      buffers: int = 2) -> int:
    """VMEM for one step of pallas_matmul: double-buffered in/out blocks + the f32 accumulator."""
    blocks = (bm * bk + bk * bn) * in_bytes + bm * bn * out_bytes
    return buffers * blocks + bm * bn * 4


# ----------------------------------------------------------------------------
# Sharding
# ----------------------------------------------------------------------------
_COLL = re.compile(r"\b(all-reduce|all-gather|reduce-scatter|all-to-all|collective-permute)(?:-start)?\(")


def hlo_collectives(hlo_text: str) -> list[str]:
    """The names of the collective operations in a compiled HLO module, in order."""
    return _COLL.findall(hlo_text)


_DT_BYTES = {"f32": 4, "bf16": 2, "f16": 2, "s32": 4, "f64": 8, "s8": 1, "u8": 1, "pred": 1}
_COLL_SHAPE = re.compile(r"=\s*(\w+)\[([\d,]*)\]\S*\s+(all-reduce|all-gather|reduce-scatter|all-to-all|collective-permute)(?:-start)?\(")


def hlo_collective_bytes(hlo_text: str) -> list[tuple[str, int]]:
    """(name, bytes of the result on one device) for each collective with an array result."""
    out = []
    for dt, dims, name in _COLL_SHAPE.findall(hlo_text):
        n = math.prod(int(d) for d in dims.split(",")) if dims else 1
        out.append((name, n * _DT_BYTES.get(dt, 4)))
    return out


# ----------------------------------------------------------------------------
# AMD occupancy (ROCm workload optimization guide, "Compute the occupancy of a kernel")
# ----------------------------------------------------------------------------
AMD_ARCH = {
    # VGPRs per lane per SIMD, allocation granularity, LDS bytes per CU, SIMDs per CU, max waves per SIMD
    "gfx942": dict(vgprs=512, granule=16, lds=64 * 1024, simds=4, max_waves=8),    # CDNA3: MI300X, MI325X
    "gfx950": dict(vgprs=512, granule=8, lds=160 * 1024, simds=4, max_waves=8),    # CDNA4: MI350X, MI355X
}


def amd_occupancy(vgpr: int, lds_bytes: int, num_warps: int, arch: str = "gfx942") -> float:
    """Waves per SIMD (EU) for a kernel, with the formula of the ROCm guide.

    occ = min(floor(occ_vgpr * 4 / nW), occ_lds) * nW / 4
    occ_vgpr: waves per SIMD that the register file allows, occ_lds: workgroups per CU.
    """
    a = AMD_ARCH[arch]
    used = math.ceil(vgpr / a["granule"]) * a["granule"]
    occ_vgpr = min(a["max_waves"], a["vgprs"] // used)
    occ_lds = a["lds"] // lds_bytes if lds_bytes > 0 else 10**9
    wg_per_cu = min(occ_vgpr * a["simds"] // num_warps, occ_lds)
    return wg_per_cu * num_warps / a["simds"]
