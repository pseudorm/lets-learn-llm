"""A NumPy model of one Trainium2 NeuronCore, tile-level kernels, and a cost model.

This is the reference code of notebook 13 (Trainium in depth: NKI). The real NKI
kernels are in the ``%% code linux`` cells of the notebook, because the ``nki``
package installs only on Linux. This module lets you learn the same algorithms on
any CPU:

* ``Core`` is a small model of one NeuronCore-v3. It has SBUF and PSUM tiles with
  128 partitions, DMA between HBM (plain NumPy arrays) and SBUF, the Tensor Engine
  (``nc_matmul``, ``nc_transpose``), the Scalar Engine (``activation``), and the
  Vector Engine (``tensor_scalar``, ``tensor_tensor``, ``tensor_reduce``). It checks
  the tile limits of the hardware and counts the work of each engine.
* ``matmul_tiled``, ``transpose_te``, ``rmsnorm_tiled``, ``flash_attention_tiled``
  are the same kernels as the NKI kernels of the notebook, written for ``Core``.
* ``engine_times`` turns the counts of a ``Core`` into a time for each engine. It is
  a lower-bound cost model from the published engine widths and clocks, not a
  simulator of the hardware.

Conventions
-----------
* A tile has the shape ``(P, F)``. ``P`` (axis 0) is the partition axis, at most 128.
  ``F`` is the free axis.
* ``nc_matmul(dst, stationary[K, M], moving[K, N])`` computes
  ``dst[M, N] = stationary.T @ moving``. The contraction axis ``K`` is the partition
  axis of both inputs. The output goes to PSUM in float32.
* Uninitialized SBUF and PSUM tiles are full of NaN, as in the NKI simulator. Thus a
  read before a write shows up in the result.

Sources (checked 2026-12-28)
----------------------------
* Trn2 instance: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html
* NeuronCore-v3: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html
* SBUF/PSUM rules: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html
* nc_matmul: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html
* LNC: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html
"""

from __future__ import annotations

import math
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Published numbers
# ----------------------------------------------------------------------------
# One Trainium2 chip and one trn2.48xlarge (trn2-arch page). The FLOPS are dense.
TRN2_CHIP = dict(
    cores=8,  # NeuronCore-v3 per chip (Trainium2 architecture guide)
    hbm_gib=96,  # 4 HBM stacks
    hbm_tb_s=2.9,  # trn2.3xlarge row (1 chip). The NKI guide rounds it to 3 TB/s.
    bf16_tflops=670,  # "0.67 PFLOPS" (FP16/BF16/TF32). 8 cores x 79 TFLOPS is 632: the pages differ.
    fp8_tflops=1300,  # "1.3 PFLOPS"
    fp32_tflops=180,  # "0.18 PFLOPS"
    neuronlink_gib_s=1024,  # NeuronLink-v3, inside one instance, per chip
)
TRN2_48XL = dict(
    chips=16,
    topology="4x4 2D torus",
    hbm_gib=1536,
    hbm_tb_s=46.4,
    bf16_pflops=10.7,
    fp8_pflops=20.8,
    physical_cores=128,
    logical_cores_lnc2=64,
    efa_tbps=3.2,
)

# One NeuronCore-v3 (Trainium2 architecture guide, table of engines).
CORE_V3 = dict(
    tensor_ghz=2.4,  # 128 x 128 systolic array
    tensor_bf16_tflops=79,  # "158 FP8, 79 BF16/FP16/TF32 and 20 FP32 dense TFLOPS"
    vector_ghz=0.96,
    vector_lanes_bf16=512,
    vector_lanes_other=256,
    scalar_ghz=1.2,
    scalar_lanes=128,
    gpsimd_ghz=1.2,
    gpsimd_processors=8,
    dma_engines=16,
    sbuf_mib=28,
    sbuf_partition_kib=224,
    psum_mib=2,
    psum_partition_kib=16,
    psum_banks=8,
    # Not published per core: the HBM bandwidth of a chip divided by its 8 cores.
    hbm_gb_s_share=2.9e3 / 8,
)

# Tile limits (nki.language.tile_size in the NKI 0.8.1 simulator, target trn2).
PMAX = 128  # partitions of SBUF and PSUM
GEMM_STATIONARY_FMAX = 128  # free size of the stationary input of nc_matmul
GEMM_MOVING_FMAX = 512  # free size of the moving input of nc_matmul (NeuronCore-v3)
PSUM_BANK_FMAX = 512  # float32 values in one PSUM bank of one partition (2 KiB)
PSUM_NUM_BANKS = 8
# SBUF bytes per partition that one kernel can use (simulator, trn2).
SBUF_FMAX_BYTES = 212_984


# ----------------------------------------------------------------------------
# bfloat16 rounding without extra packages
# ----------------------------------------------------------------------------
def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (ties to even). Returns float32."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # bfloat16 keeps the upper 16 bits of a float32. Add half of the lower part, and
    # add 1 more when the kept part is odd, so that a tie rounds to an even value.
    lowest_kept_bit = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lowest_kept_bit
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


# ----------------------------------------------------------------------------
# On-chip tiles
# ----------------------------------------------------------------------------
class OnChip(np.ndarray):
    """A NumPy array that knows its buffer: "sbuf" or "psum". Views keep the buffer."""

    def __new__(cls, shape, dtype, buf):
        obj = np.full(shape, np.nan, dtype=dtype).view(cls)
        obj.buf = buf
        return obj

    def __array_finalize__(self, obj):
        self.buf = getattr(obj, "buf", None)


def _buffer_of(tile) -> str:
    """The memory of a tile: "sbuf", "psum", or "hbm" for a plain NumPy array."""
    return getattr(tile, "buf", "hbm")


def _free_size(tile) -> int:
    """Number of elements in one partition of a tile."""
    if tile.ndim == 1:
        return 1
    return int(np.prod(tile.shape[1:]))


UNARY = {
    "copy": lambda x: x,
    "exp": np.exp,
    "square": np.square,
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "relu": lambda x: np.maximum(x, 0),
    "reciprocal": lambda x: 1.0 / x,
    "negative": np.negative,
}
BINARY = {
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "maximum": np.maximum,
    "minimum": np.minimum,
}
REDUCE = {"add": np.sum, "maximum": np.max, "minimum": np.min}


class Core:
    """A model of one NeuronCore: tiles, DMA, three compute engines, and counters.

    ``stats`` counts:
      * ``dma_in`` / ``dma_out``: bytes between HBM and SBUF, ``n_dma``: DMA transfers
      * ``tensor_cols``: moving columns that stream through the Tensor Engine (one per cycle)
      * ``stationary_cols``: free size of each stationary tile that the Tensor Engine loads
      * ``vector_elems``, ``scalar_elems``: elements that each engine reads per partition
        (the engine processes all partitions in parallel, so this is the time axis)
      * ``n_<engine>``: number of instructions of each engine
      * ``transpose_cols``: the part of ``tensor_cols`` that transposes use
      * ``gpsimd_elems``: elements per partition on the GpSimd Engine (masks)
      * ``flops``: 2 * K * M * N of each nc_matmul (transposes excluded)
    """

    def __init__(self, dtype=np.float32, itemsize: int | None = None):
        self.dtype = np.dtype(dtype)  # dtype of the SBUF tiles that load() makes
        # Bytes per element for the DMA counters and the SBUF size check. Use 2 to count
        # a bf16 kernel while NumPy computes in float32.
        self.itemsize = itemsize or self.dtype.itemsize
        self.stats: Counter = Counter()
        self.peak_sbuf = 0  # largest SBUF tile, bytes per partition

    # --- memory -------------------------------------------------------------
    def sbuf(self, shape, dtype=None) -> OnChip:
        dtype = np.dtype(dtype or self.dtype)
        assert (
            shape[0] <= PMAX
        ), f"SBUF tile has {shape[0]} partitions, the maximum is {PMAX}"
        bytes_per_partition = int(np.prod(shape[1:])) * min(
            dtype.itemsize, self.itemsize
        )
        assert (
            bytes_per_partition <= SBUF_FMAX_BYTES
        ), f"SBUF tile needs {bytes_per_partition} B per partition"
        self.peak_sbuf = max(self.peak_sbuf, bytes_per_partition)
        return OnChip(shape, dtype, "sbuf")

    def psum(self, shape) -> OnChip:
        assert (
            shape[0] <= PMAX
        ), f"PSUM tile has {shape[0]} partitions, the maximum is {PMAX}"
        assert (
            int(np.prod(shape[1:])) <= PSUM_BANK_FMAX
        ), "a PSUM tile must fit in one 2 KiB bank"
        return OnChip(shape, np.float32, "psum")

    def load(self, src: np.ndarray, dtype=None) -> OnChip:
        """DMA from HBM into a new SBUF tile."""
        tile = self.sbuf(src.shape, dtype)
        tile[...] = src
        self.stats["dma_in"] += src.size * self.itemsize
        self.stats["n_dma"] += 1
        return tile

    def store(self, dst: np.ndarray, src: OnChip) -> None:
        """DMA from SBUF into HBM. ``dst`` is a view of an HBM array."""
        assert (
            _buffer_of(src) == "sbuf"
        ), "DMA to HBM reads from SBUF (copy PSUM to SBUF first)"
        dst[...] = src
        self.stats["dma_out"] += src.size * self.itemsize
        self.stats["n_dma"] += 1

    # --- Tensor Engine ------------------------------------------------------
    def nc_matmul(
        self, dst: OnChip, stationary: OnChip, moving: OnChip, accumulate: bool = False
    ):
        """dst[M, N] (=|+=) stationary[K, M].T @ moving[K, N], accumulated in float32."""
        K, M = stationary.shape
        K_moving, N = moving.shape
        assert (
            _buffer_of(stationary) == _buffer_of(moving) == "sbuf"
        ), "nc_matmul reads its inputs from SBUF"
        assert _buffer_of(dst) == "psum", "nc_matmul writes to PSUM"
        assert K_moving == K, f"contraction sizes differ: {K} and {K_moving}"
        assert K <= PMAX, f"contraction (partition) size {K} > {PMAX}"
        assert (
            M <= GEMM_STATIONARY_FMAX
        ), f"stationary free size {M} > {GEMM_STATIONARY_FMAX}"
        assert N <= GEMM_MOVING_FMAX, f"moving free size {N} > {GEMM_MOVING_FMAX}"
        assert dst.shape == (M, N), f"dst must be {(M, N)}, got {dst.shape}"
        product = stationary.astype(np.float32).T @ moving.astype(np.float32)
        if accumulate:
            dst[...] = dst + product
        else:
            dst[...] = product
        self.stats["tensor_cols"] += N
        self.stats["stationary_cols"] += M
        self.stats["n_tensor"] += 1
        self.stats["flops"] += 2 * K * M * N

    def nc_transpose(self, dst: OnChip, data: OnChip):
        """dst[F, P] = data[P, F].T on the Tensor Engine: a matmul with the identity."""
        P, F = data.shape
        eye = OnChip((P, P), np.float32, "sbuf")
        eye[...] = np.eye(P, dtype=np.float32)
        flops_before = self.stats["flops"]
        self.nc_matmul(dst, data, eye)
        self.stats["flops"] = flops_before  # a transpose does no useful FLOPs
        self.stats["transpose_cols"] += P
        self.stats["n_transpose"] += 1

    # --- Scalar Engine ------------------------------------------------------
    def activation(self, dst, op: str, data, bias=None, scale=1.0, reduce_res=None):
        """dst = op(data * scale + bias). reduce_res (P, 1) gets the sum over the free axis."""
        pre_activation = np.asarray(data, np.float32) * np.asarray(scale, np.float32)
        if bias is not None:
            pre_activation = pre_activation + np.asarray(bias, np.float32)
        result = UNARY[op](pre_activation)
        dst[...] = result
        if reduce_res is not None:
            rows = result.reshape(result.shape[0], -1)
            reduce_res[...] = rows.sum(axis=1, keepdims=True)
        self.stats["scalar_elems"] += _free_size(data)
        self.stats["n_scalar"] += 1

    # --- Vector Engine ------------------------------------------------------
    def tensor_scalar(
        self,
        dst,
        data,
        op0: str,
        operand0,
        op1: str | None = None,
        operand1=None,
        engine: str = "vector",
    ):
        """dst = (data op0 operand0) op1 operand1. An operand is a number or a (P, 1) tile."""
        result = BINARY[op0](
            np.asarray(data, np.float32), np.asarray(operand0, np.float32)
        )
        if op1 is not None:
            result = BINARY[op1](result, np.asarray(operand1, np.float32))
        dst[...] = result
        self._count(engine, data)

    def tensor_tensor(self, dst, data1, data2, op: str):
        assert not (
            _buffer_of(data1) == "psum" and _buffer_of(data2) == "psum"
        ), "at most one input in PSUM"
        dst[...] = BINARY[op](
            np.asarray(data1, np.float32), np.asarray(data2, np.float32)
        )
        self._count("vector", data1)

    def tensor_reduce(self, dst, op: str, data):
        """Reduce over the free axis. dst has shape (P, 1)."""
        values = np.asarray(data, np.float32)
        rows = values.reshape(values.shape[0], -1)
        dst[...] = REDUCE[op](rows, axis=1, keepdims=True)
        self._count("vector", data)

    def tensor_copy(self, dst, src, engine: str = "vector"):
        """Copy (and cast) a tile, for example from PSUM to SBUF."""
        dst[...] = src
        self._count(engine, src)

    def memset(self, dst, value):
        dst[...] = value
        self._count("vector", dst)

    def reciprocal(self, dst, data):
        dst[...] = 1.0 / np.asarray(data, np.float32)
        self._count("vector", data)

    # --- GpSimd Engine ------------------------------------------------------
    def affine_select(self, dst, keep: np.ndarray, data, fill: float):
        """dst = data where keep is True, else fill (a causal mask, on GpSimd)."""
        dst[...] = np.where(keep, np.asarray(data, np.float32), np.float32(fill))
        self._count("gpsimd", data)

    def _count(self, engine, tile):
        self.stats[f"{engine}_elems"] += _free_size(tile)
        self.stats[f"n_{engine}"] += 1


# ----------------------------------------------------------------------------
# Tile-level kernels (the same algorithms as the NKI kernels of the notebook)
# ----------------------------------------------------------------------------
def matmul_tiled(
    core: Core, a_t: np.ndarray, b: np.ndarray, TM=128, TN=512, TK=128
) -> np.ndarray:
    """C[M, N] = a_t.T @ b with a_t (K, M) and b (K, N). Loads inside the K loop."""
    K, M = a_t.shape
    _, N = b.shape
    assert M % TM == 0 and N % TN == 0 and K % TK == 0
    c = np.empty((M, N), np.float32)
    for m in range(M // TM):
        m_cols = slice(m * TM, (m + 1) * TM)
        for n in range(N // TN):
            n_cols = slice(n * TN, (n + 1) * TN)
            acc = core.psum((TM, TN))
            for k in range(K // TK):
                k_rows = slice(k * TK, (k + 1) * TK)
                a_tile = core.load(a_t[k_rows, m_cols])
                b_tile = core.load(b[k_rows, n_cols])
                core.nc_matmul(acc, a_tile, b_tile, accumulate=k > 0)
            c_tile = core.sbuf((TM, TN), np.float32)
            core.tensor_copy(c_tile, acc)
            core.store(c[m_cols, n_cols], c_tile)
    return c


def matmul_tiled_hoisted(
    core: Core, a_t: np.ndarray, b: np.ndarray, TM=128, TN=512, TK=128
) -> np.ndarray:
    """Same result as matmul_tiled, but each a_t row block is loaded once per m (NKI tutorial, "hoist load")."""
    K, M = a_t.shape
    _, N = b.shape
    c = np.empty((M, N), np.float32)
    for m in range(M // TM):
        m_cols = slice(m * TM, (m + 1) * TM)
        # The tiles of a_t do not depend on n, so load them before the n loop.
        a_tiles = []
        for k in range(K // TK):
            k_rows = slice(k * TK, (k + 1) * TK)
            a_tiles.append(core.load(a_t[k_rows, m_cols]))
        for n in range(N // TN):
            n_cols = slice(n * TN, (n + 1) * TN)
            acc = core.psum((TM, TN))
            for k in range(K // TK):
                k_rows = slice(k * TK, (k + 1) * TK)
                b_tile = core.load(b[k_rows, n_cols])
                core.nc_matmul(acc, a_tiles[k], b_tile, accumulate=k > 0)
            c_tile = core.sbuf((TM, TN), np.float32)
            core.tensor_copy(c_tile, acc)
            core.store(c[m_cols, n_cols], c_tile)
    return c


def matmul_blocked(
    core: Core, a_t: np.ndarray, b: np.ndarray, BM=512, BN=1024
) -> np.ndarray:
    """C = a_t.T @ b with a (BM x BN) output block in PSUM: (BM/128) x (BN/512) accumulators.

    Each k step loads BM/128 stationary tiles and BN/512 moving tiles once and uses each
    of them for several matmuls. The live accumulators must fit in the 8 PSUM banks.
    """
    K, M = a_t.shape
    _, N = b.shape
    TM, TN, TK = GEMM_STATIONARY_FMAX, GEMM_MOVING_FMAX, PMAX
    tiles_per_block_m = BM // TM
    tiles_per_block_n = BN // TN
    num_accumulators = tiles_per_block_m * tiles_per_block_n
    assert (
        num_accumulators <= PSUM_NUM_BANKS
    ), f"{num_accumulators} accumulators do not fit in {PSUM_NUM_BANKS} PSUM banks"
    assert M % BM == 0 and N % BN == 0 and K % TK == 0
    c = np.empty((M, N), np.float32)
    for block_m in range(M // BM):
        for block_n in range(N // BN):
            # acc[i][j] is the output tile at row tile i and column tile j of the block.
            acc = [
                [core.psum((TM, TN)) for _ in range(tiles_per_block_n)]
                for _ in range(tiles_per_block_m)
            ]
            for k in range(K // TK):
                k_rows = slice(k * TK, (k + 1) * TK)
                a_tiles = []
                for i in range(tiles_per_block_m):
                    first_col = block_m * BM + i * TM
                    a_tiles.append(core.load(a_t[k_rows, first_col : first_col + TM]))
                b_tiles = []
                for j in range(tiles_per_block_n):
                    first_col = block_n * BN + j * TN
                    b_tiles.append(core.load(b[k_rows, first_col : first_col + TN]))
                # Each loaded tile feeds a full row or column of accumulators.
                for i in range(tiles_per_block_m):
                    for j in range(tiles_per_block_n):
                        core.nc_matmul(
                            acc[i][j], a_tiles[i], b_tiles[j], accumulate=k > 0
                        )
            for i in range(tiles_per_block_m):
                for j in range(tiles_per_block_n):
                    c_tile = core.sbuf((TM, TN), np.float32)
                    core.tensor_copy(c_tile, acc[i][j])
                    first_row = block_m * BM + i * TM
                    first_col = block_n * BN + j * TN
                    core.store(
                        c[first_row : first_row + TM, first_col : first_col + TN],
                        c_tile,
                    )
    return c


def matmul_hbm_bytes(M, N, K, TM=128, TN=512, itemsize=4, hoist=False) -> int:
    """HBM bytes that matmul_tiled (hoist=False) or matmul_tiled_hoisted (hoist=True) moves.

    For matmul_blocked, pass TM=BM and TN=BN: the formula is the same with larger tiles.
    """
    # Without the hoist, a_t is read again for each n tile. With it, a_t is read once.
    a_reads = M * K if hoist else M * K * (N // TN)
    b_reads = K * N * (M // TM)  # b is read again for each m tile
    c_writes = M * N
    return (a_reads + b_reads + c_writes) * itemsize


def transpose_te(core: Core, x: OnChip) -> OnChip:
    """Return x.T as an SBUF tile. x is an SBUF tile with P <= 128 and F <= 128."""
    P, F = x.shape
    x_t_psum = core.psum((F, P))
    core.nc_transpose(x_t_psum, x)
    x_t = core.sbuf((F, P), x.dtype)
    core.tensor_copy(x_t, x_t_psum)
    return x_t


def rmsnorm_tiled(
    core: Core,
    x: np.ndarray,
    w: np.ndarray,
    eps: float = 1e-6,
    rows_per_tile: int = PMAX,
) -> np.ndarray:
    """y = x / sqrt(mean(x^2) + eps) * w. Rows on partitions, one HBM read and one write of x."""
    R, D = x.shape
    out = np.empty_like(x, dtype=np.float32)
    # One DMA puts w into all partitions, because each row (partition) needs all of w.
    w_tile = core.load(np.broadcast_to(w.reshape(1, D), (rows_per_tile, D)))
    for first_row in range(0, R, rows_per_tile):
        x_tile = core.load(x[first_row : first_row + rows_per_tile])
        P = x_tile.shape[0]  # the last tile can have fewer rows
        squares = core.sbuf((P, D), np.float32)
        ss = core.sbuf((P, 1), np.float32)
        core.activation(squares, "square", x_tile, reduce_res=ss)  # ScalarE: x^2, sum
        rs = core.sbuf((P, 1), np.float32)
        core.tensor_scalar(rs, ss, "multiply", 1.0 / D, "add", eps)  # VectorE
        core.activation(rs, "rsqrt", rs)  # ScalarE: 1/sqrt
        y_tile = core.sbuf((P, D), np.float32)
        core.tensor_scalar(y_tile, x_tile, "multiply", rs)  # VectorE: x * rs
        core.tensor_tensor(y_tile, y_tile, w_tile[:P], "multiply")  # VectorE: * w
        core.store(out[first_row : first_row + P], y_tile)
    return out


def rmsnorm_unfused(
    core: Core, x: np.ndarray, w: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """The same math as five separate kernels. Each one reads its input from HBM and writes its output."""
    R, D = x.shape
    # The intermediate results live in HBM, because each kernel ends with a store.
    squares_hbm = np.empty((R, D), np.float32)
    ss_hbm = np.empty((R, 1), np.float32)
    rs_hbm = np.empty((R, 1), np.float32)
    scaled_hbm = np.empty((R, D), np.float32)
    out = np.empty((R, D), np.float32)
    for first_row in range(0, R, PMAX):
        rows = slice(first_row, first_row + PMAX)

        # Kernel 1: x^2
        x_tile = core.load(x[rows])
        P = x_tile.shape[0]
        squares = core.sbuf((P, D), np.float32)
        core.activation(squares, "square", x_tile)
        core.store(squares_hbm[rows], squares)

        # Kernel 2: the sum of each row
        squares = core.load(squares_hbm[rows])
        ss = core.sbuf((P, 1), np.float32)
        core.tensor_reduce(ss, "add", squares)
        core.store(ss_hbm[rows], ss)

        # Kernel 3: 1 / sqrt(ss / D + eps)
        ss = core.load(ss_hbm[rows])
        rs = core.sbuf((P, 1), np.float32)
        core.tensor_scalar(rs, ss, "multiply", 1.0 / D, "add", eps)
        core.activation(rs, "rsqrt", rs)
        core.store(rs_hbm[rows], rs)

        # Kernel 4: x * rs
        x_tile = core.load(x[rows])
        rs = core.load(rs_hbm[rows])
        scaled = core.sbuf((P, D), np.float32)
        core.tensor_scalar(scaled, x_tile, "multiply", rs)
        core.store(scaled_hbm[rows], scaled)

        # Kernel 5: * w
        scaled = core.load(scaled_hbm[rows])
        w_tile = core.load(np.broadcast_to(w.reshape(1, D), (P, D)))
        y_tile = core.sbuf((P, D), np.float32)
        core.tensor_tensor(y_tile, scaled, w_tile, "multiply")
        core.store(out[rows], y_tile)
    return out


def attn_block_update(
    core: Core,
    qt: OnChip,
    kt: OnChip,
    v_blk: np.ndarray,
    row_max: OnChip,
    row_sum: OnChip,
    acc: OnChip,
    scale: float,
    keep: np.ndarray | None = None,
    evac_engine: str = "scalar",
):
    """One KV block of the online softmax. Changes row_max (TQ, 1), row_sum (TQ, 1), and acc (TQ, d) in place.

    qt (d, TQ) and kt (d, TKV) are SBUF tiles. v_blk (TKV, d) is in HBM. keep (TQ, TKV)
    is the causal mask of the block, or None. evac_engine picks the engine that copies
    the scores out of PSUM ("scalar" or "vector").
    """
    TQ, TKV = qt.shape[1], kt.shape[1]
    d = acc.shape[1]
    s_psum = core.psum((TQ, TKV))
    core.nc_matmul(s_psum, qt, kt)  # TensorE: S = Q K^T
    s = core.sbuf((TQ, TKV), np.float32)
    if evac_engine == "scalar":
        core.activation(s, "copy", s_psum, scale=scale)  # ScalarE: S * scale
    else:
        core.tensor_scalar(s, s_psum, "multiply", scale)  # VectorE: S * scale
    if keep is not None:
        core.affine_select(s, keep, s, -1e30)  # GpSimd: causal mask

    # The new running max m'.
    block_max = core.sbuf((TQ, 1), np.float32)
    core.tensor_reduce(block_max, "maximum", s)
    new_max = core.sbuf((TQ, 1), np.float32)
    core.tensor_tensor(new_max, row_max, block_max, "maximum")
    # activation adds its bias, so -m' turns exp(x + bias) into exp(x - m').
    neg_max = core.sbuf((TQ, 1), np.float32)
    core.tensor_scalar(neg_max, new_max, "multiply", -1.0)

    # P = exp(S - m') and its row sum, in one ScalarE instruction.
    p = core.sbuf((TQ, TKV), np.float32)
    block_sum = core.sbuf((TQ, 1), np.float32)
    core.activation(p, "exp", s, bias=neg_max, reduce_res=block_sum)

    # Rescale the old state by alpha = exp(m - m').
    alpha = core.sbuf((TQ, 1), np.float32)
    core.activation(alpha, "exp", row_max, bias=neg_max)
    core.tensor_tensor(row_sum, row_sum, alpha, "multiply")
    core.tensor_tensor(row_sum, row_sum, block_sum, "add")
    core.tensor_scalar(acc, acc, "multiply", alpha)

    # P V: the keys must be on the partitions, so transpose P in chunks of 128 keys.
    pv_psum = core.psum((TQ, d))
    for chunk in range(TKV // PMAX):
        keys = slice(chunk * PMAX, (chunk + 1) * PMAX)
        p_t = transpose_te(core, p[:, keys])  # TensorE: P^T, (128 keys, TQ)
        v_tile = core.load(v_blk[keys])  # (128 keys, d)
        core.nc_matmul(pv_psum, p_t, v_tile, accumulate=chunk > 0)  # TensorE: P V
    core.tensor_tensor(acc, acc, pv_psum, "add")
    core.tensor_copy(row_max, new_max)


def flash_attention_tiled(
    core: Core,
    q_t: np.ndarray,
    k_t: np.ndarray,
    v: np.ndarray,
    TQ=128,
    TKV=512,
    causal: bool = False,
    block_fn=attn_block_update,
    **block_kw,
) -> np.ndarray:
    """softmax(Q K^T / sqrt(d)) V with the online softmax. q_t, k_t (d, S) and v (S, d).

    The scores of one (TQ, TKV) block live in PSUM and SBUF only. P must be transposed
    on the Tensor Engine before P @ V, because the contraction (the keys) must be on
    the partition axis. With causal=True, blocks that are fully in the future are skipped.
    """
    d, Sq = q_t.shape
    _, Skv = k_t.shape
    assert d <= PMAX and Sq % TQ == 0 and Skv % TKV == 0 and TKV % PMAX == 0
    out = np.empty((Sq, d), np.float32)
    scale = 1.0 / math.sqrt(d)
    for i in range(Sq // TQ):
        queries = slice(i * TQ, (i + 1) * TQ)
        qt = core.load(q_t[:, queries])
        row_max = core.sbuf((TQ, 1), np.float32)
        core.memset(row_max, -1e30)
        row_sum = core.sbuf((TQ, 1), np.float32)
        core.memset(row_sum, 0.0)
        acc = core.sbuf((TQ, d), np.float32)
        core.memset(acc, 0.0)
        if causal:
            # Only the blocks that start before the last query of this tile.
            last_query = (i + 1) * TQ
            num_kv_blocks = math.ceil(last_query / TKV)
        else:
            num_kv_blocks = Skv // TKV
        for j in range(num_kv_blocks):
            keys = slice(j * TKV, (j + 1) * TKV)
            kt = core.load(k_t[:, keys])
            keep = None
            if causal and (j + 1) * TKV > i * TQ:  # the block crosses the diagonal
                key_pos = j * TKV + np.arange(TKV)
                query_pos = i * TQ + np.arange(TQ)
                keep = key_pos[None, :] <= query_pos[:, None]  # (TQ, TKV)
            block_fn(
                core, qt, kt, v[keys], row_max, row_sum, acc, scale, keep, **block_kw
            )
        inv_sum = core.sbuf((TQ, 1), np.float32)
        core.reciprocal(inv_sum, row_sum)
        o_tile = core.sbuf((TQ, d), np.float32)
        core.tensor_scalar(o_tile, acc, "multiply", inv_sum)
        core.store(out[queries], o_tile)
    return out


def attention_reference(q, k, v, causal=False):
    """NumPy softmax(Q K^T / sqrt(d)) V, with q, k, v of shape (S, d)."""
    scores = q @ k.T / math.sqrt(q.shape[1])
    if causal:
        lower_triangle = np.tril(np.ones_like(scores, dtype=bool))
        scores = np.where(lower_triangle, scores, -np.inf)
    # Subtract the row max so that exp cannot overflow.
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs @ v


# ----------------------------------------------------------------------------
# Cost model
# ----------------------------------------------------------------------------
def engine_times(
    stats, dtype: str = "bf16", vector_dtype: str | None = None, hw: dict = CORE_V3
) -> dict:
    """Seconds of work for each engine of one NeuronCore-v3, from the counts of a Core.

    * Tensor: one moving column per cycle at 2.4 GHz for BF16 (128 x 128 MACs per cycle
      gives the published 79 TFLOPS). FP32 runs at a quarter of that rate (20 TFLOPS).
      A stationary load costs M / 4 cycles: the NeuronCore-v2 guide says that LoadStationary is
      "up to 4x faster than a MultiplyMoving with the same free axis size". A stationary
      free size M < 128 leaves 128 - M columns of the array idle, so M does not change
      the time of a moving column.
    * Vector: 512 BF16 or 256 other elements per cycle over all partitions at 0.96 GHz,
      thus 4 or 2 elements of each partition per cycle.
    * Scalar: 128 elements per cycle at 1.2 GHz, thus 1 element of each partition per cycle.
    * DMA: bytes / (2.9 TB/s / 8 cores). This is a share of the chip, not a per-core limit.

    dtype is the input type of the Tensor Engine. vector_dtype (default: dtype) is the type
    that the Vector Engine reads. The GpSimd Engine is not in the model.
    The model has no instruction overhead, no dependencies, and no DMA efficiency loss.
    "overlap" is the time if all engines run in parallel, "serial" if they never overlap.
    """
    vector_dtype = vector_dtype or dtype
    tensor_rate = hw["tensor_ghz"] * 1e9 * (1.0 if dtype in ("bf16", "fp16") else 0.25)
    if vector_dtype in ("bf16", "fp16"):
        vector_lanes = hw["vector_lanes_bf16"]
    else:
        vector_lanes = hw["vector_lanes_other"]
    # Elements of each partition per second. The engines process all partitions at once.
    vector_rate = vector_lanes / PMAX * hw["vector_ghz"] * 1e9
    scalar_rate = hw["scalar_lanes"] / PMAX * hw["scalar_ghz"] * 1e9
    tensor_cycles = stats["tensor_cols"] + stats["stationary_cols"] / 4
    hbm_bytes = stats["dma_in"] + stats["dma_out"]
    times = {
        "tensor": tensor_cycles / tensor_rate,
        "vector": stats["vector_elems"] / vector_rate,
        "scalar": stats["scalar_elems"] / scalar_rate,
        "dma": hbm_bytes / (hw["hbm_gb_s_share"] * 1e9),
    }
    engine_seconds = list(times.values())
    times["overlap"] = max(engine_seconds)
    times["serial"] = sum(engine_seconds)
    return times


def ridge_point(dtype: str = "bf16") -> float:
    """FLOPs per HBM byte where one core changes from memory-bound to compute-bound."""
    flops = CORE_V3["tensor_bf16_tflops"] * 1e12 * (1.0 if dtype == "bf16" else 0.25)
    return flops / (CORE_V3["hbm_gb_s_share"] * 1e9)


# ----------------------------------------------------------------------------
# Helpers for the Linux and Trainium cells
# ----------------------------------------------------------------------------
NEURON_INDEX = "https://pip.repos.neuron.amazonaws.com"


def ensure_nki(target: str = "trn2"):
    """Import the NKI package (Linux only). If it is missing, install it into .cache/ of the repository.

    The ``nki`` wheel on the Neuron pip index exists for Linux x86_64 and aarch64
    (Python 3.11 to 3.14). It contains the CPU simulator ``nki.simulate``. The
    simulator selects its target chip from NEURON_PLATFORM_TARGET_OVERRIDE.
    """
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", target)
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")
    try:
        import nki  # noqa: F401
    except ImportError as error:
        if not sys.platform.startswith("linux"):
            raise RuntimeError(
                "the nki package exists only for Linux: run scripts/docker_test.sh 13"
            ) from error
        from .env import repo_root

        dest = (
            repo_root()
            / ".cache"
            / f"nki-{platform.machine()}-py{sys.version_info[0]}{sys.version_info[1]}"
        )
        if not (dest / "nki").exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-deps",
                    "--disable-pip-version-check",
                    "--root-user-action=ignore",
                    "--target",
                    str(dest),
                    "nki",
                    "ml-dtypes",
                    "--extra-index-url",
                    NEURON_INDEX,
                ],
                check=True,
                capture_output=True,
            )
        if str(dest) not in sys.path:
            # Append, not insert, so that the NumPy that is already loaded stays in use.
            sys.path.append(str(dest))
        import nki  # noqa: F401
    import warnings

    warnings.filterwarnings("ignore", message=".*LNC.*")
    import nki

    return nki


def on_trainium() -> bool:
    """True on a host with Neuron devices (a Trn2 or Trn3 instance)."""
    return Path("/dev/neuron0").exists()
