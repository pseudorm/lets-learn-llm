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
    x_reg = np.zeros((n, n), dtype=np.float64)  # the input value that is in each PE
    p_reg = np.zeros((n, n), dtype=np.float64)  # the partial sum that leaves each PE
    Y = np.zeros((M, n), dtype=np.float64)
    num_cycles = systolic_cycles(M, n)
    busy_per_cycle = []
    rows = np.arange(n)
    pe_row, pe_col = np.meshgrid(rows, rows, indexing="ij")  # (n, n) each
    for t in range(num_cycles):
        # Inputs: shift right by one PE. Row i gets X[t - i, i] on the left edge.
        x_reg[:, 1:] = x_reg[:, :-1].copy()
        row_entering = t - rows  # the input row m that enters array row i (the skew)
        is_entering = (row_entering >= 0) & (row_entering < M)
        safe_rows = np.clip(row_entering, 0, M - 1)  # a valid index, also when masked
        x_reg[:, 0] = np.where(is_entering, X[safe_rows, rows], 0.0)
        # Partial sums: take the sum from the PE above, add the local product.
        zero_row = np.zeros((1, n))  # row 0 has no PE above it
        p_above = np.vstack([zero_row, p_reg[:-1]])
        p_reg = p_above + x_reg * W
        # Column j emits the result of input row m = t - (n - 1) - j at the bottom.
        row_leaving = t - (n - 1) - rows
        is_leaving = (row_leaving >= 0) & (row_leaving < M)
        Y[row_leaving[is_leaving], rows[is_leaving]] = p_reg[n - 1, is_leaving]
        if return_trace:
            row_in_pe = t - pe_row - pe_col  # the input row m that is in PE (i, j)
            is_busy = (row_in_pe >= 0) & (row_in_pe < M)
            busy_per_cycle.append(int(is_busy.sum()))
    if return_trace:
        return Y, num_cycles, busy_per_cycle
    return Y, num_cycles


def mxu_utilization(M: int, K: int, N: int, mxu: int) -> float:
    """Useful MACs / MACs that the MXU does when K and N are padded to multiples of mxu.

    The M dimension streams through the array, so it is not padded here.
    """
    K_padded = math.ceil(K / mxu) * mxu
    N_padded = math.ceil(N / mxu) * mxu
    return (K * N) / (K_padded * N_padded)


# ----------------------------------------------------------------------------
# Static shapes: buckets
# ----------------------------------------------------------------------------
def bucket_len(n: int, buckets=(16, 32, 64, 128, 256, 512)) -> int:
    """The smallest bucket that is at least n."""
    for bucket in buckets:
        if bucket >= n:
            return bucket
    raise ValueError(f"length {n} is larger than the largest bucket {buckets[-1]}")


def pad_to_bucket(x: np.ndarray, buckets=(16, 32, 64, 128, 256, 512)):
    """Pad the last axis of x with zeros to its bucket. Returns (padded, mask)."""
    length = x.shape[-1]
    bucket = bucket_len(length, buckets)
    no_padding = [(0, 0)] * (x.ndim - 1)
    pad_widths = no_padding + [
        (0, bucket - length)
    ]  # zeros at the end of the last axis
    mask = np.zeros(x.shape[:-1] + (bucket,), dtype=bool)
    mask[..., :length] = True
    return np.pad(x, pad_widths), mask


# ----------------------------------------------------------------------------
# Pallas kernels
# ----------------------------------------------------------------------------
def _matmul_kernel(a_ref, b_ref, o_ref, acc_ref):
    """One grid step (i, j, k): acc += a_block @ b_block. Write o at the last k."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    @pl.when(pl.program_id(2) == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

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
    _, N = b.shape
    assert b.shape[0] == K, "the inner dimensions of a and b must agree"
    assert M % bm == 0 and N % bn == 0 and K % bk == 0
    return pl.pallas_call(
        _matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), a.dtype),
        grid=(M // bm, N // bn, K // bk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
            pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        interpret=interpret,
    )(a, b)


def _rmsnorm_kernel(x_ref, w_ref, o_ref, *, eps):
    import jax.numpy as jnp

    x = x_ref[...].astype(jnp.float32)
    mean_square = jnp.mean(x * x, axis=-1, keepdims=True)  # (block_rows, 1)
    inv_rms = 1.0 / jnp.sqrt(mean_square + eps)
    w = w_ref[...].astype(jnp.float32)
    o_ref[...] = (x * inv_rms * w).astype(o_ref.dtype)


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
        in_specs=[
            pl.BlockSpec((block_rows, d), lambda i: (i, 0)),
            pl.BlockSpec((1, d), lambda i: (0, 0)),
        ],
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

    total_bytes = 0
    last_index = [None] * len(operands)  # None: no block of this operand is in VMEM
    all_steps = itertools.product(*[range(size) for size in grid])
    for step in all_steps:
        for op_index, (index_map, block_shape, itemsize) in enumerate(operands):
            block_index = tuple(index_map(*step))
            if block_index != last_index[op_index]:
                total_bytes += math.prod(block_shape) * itemsize
                last_index[op_index] = block_index
    return total_bytes


def matmul_vmem_bytes(
    bm: int, bn: int, bk: int, in_bytes: int = 2, out_bytes: int = 2, buffers: int = 2
) -> int:
    """VMEM for one step of pallas_matmul: double-buffered in/out blocks + the f32 accumulator."""
    input_block_bytes = (bm * bk + bk * bn) * in_bytes
    output_block_bytes = bm * bn * out_bytes
    accumulator_bytes = bm * bn * 4  # float32, one buffer
    return buffers * (input_block_bytes + output_block_bytes) + accumulator_bytes


# ----------------------------------------------------------------------------
# Sharding
# ----------------------------------------------------------------------------
_COLLECTIVE_NAMES = "all-reduce|all-gather|reduce-scatter|all-to-all|collective-permute"
# "all-reduce(" or "all-reduce-start(" (the async form)
_COLLECTIVE_RE = re.compile(rf"\b({_COLLECTIVE_NAMES})(?:-start)?\(")


def hlo_collectives(hlo_text: str) -> list[str]:
    """The names of the collective operations in a compiled HLO module, in order."""
    return _COLLECTIVE_RE.findall(hlo_text)


_DTYPE_BYTES = {
    "f32": 4,
    "bf16": 2,
    "f16": 2,
    "s32": 4,
    "f64": 8,
    "s8": 1,
    "u8": 1,
    "pred": 1,
}
# "= f32[8,64]{1,0} all-reduce(": the dtype, the dimensions, and the collective
_COLLECTIVE_SHAPE_RE = re.compile(
    rf"=\s*(\w+)\[([\d,]*)\]\S*\s+({_COLLECTIVE_NAMES})(?:-start)?\("
)


def hlo_collective_bytes(hlo_text: str) -> list[tuple[str, int]]:
    """(name, bytes of the result on one device) for each collective with an array result."""
    result = []
    for dtype, dims, name in _COLLECTIVE_SHAPE_RE.findall(hlo_text):
        num_elements = 1  # a scalar has no dimensions
        if dims:
            num_elements = math.prod(int(size) for size in dims.split(","))
        result.append((name, num_elements * _DTYPE_BYTES.get(dtype, 4)))
    return result


# ----------------------------------------------------------------------------
# AMD occupancy (ROCm workload optimization guide, "Compute the occupancy of a kernel")
# ----------------------------------------------------------------------------
# vgprs: VGPRs per lane on each SIMD. granule: the VGPR allocation granularity.
# lds: LDS bytes per CU. simds: SIMDs per CU. max_waves: the hardware limit per SIMD.
AMD_ARCH = {
    # CDNA3: MI300X, MI325X
    "gfx942": dict(vgprs=512, granule=16, lds=64 * 1024, simds=4, max_waves=8),
    # CDNA4: MI350X, MI355X
    "gfx950": dict(vgprs=512, granule=8, lds=160 * 1024, simds=4, max_waves=8),
}


def amd_occupancy(
    vgpr: int, lds_bytes: int, num_warps: int, arch: str = "gfx942"
) -> float:
    """Waves per SIMD (EU) for a kernel, with the formula of the ROCm guide.

    occ = min(floor(occ_vgpr * 4 / nW), occ_lds) * nW / 4
    occ_vgpr: waves per SIMD that the register file allows, occ_lds: workgroups per CU.
    """
    arch_data = AMD_ARCH[arch]
    granule = arch_data["granule"]
    vgpr_rounded = math.ceil(vgpr / granule) * granule
    occ_vgpr = min(arch_data["max_waves"], arch_data["vgprs"] // vgpr_rounded)
    # A kernel that uses no LDS gets no limit from the LDS.
    occ_lds = arch_data["lds"] // lds_bytes if lds_bytes > 0 else math.inf
    workgroups_by_vgpr = occ_vgpr * arch_data["simds"] // num_warps
    workgroups_per_cu = min(workgroups_by_vgpr, occ_lds)
    return workgroups_per_cu * num_warps / arch_data["simds"]
