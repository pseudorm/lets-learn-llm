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
    cores=8,                      # NeuronCore-v3 per chip (Trainium2 architecture guide)
    hbm_gib=96,                   # 4 HBM stacks
    hbm_tb_s=2.9,                 # trn2.3xlarge row (1 chip). The NKI guide rounds it to 3 TB/s.
    bf16_tflops=670,              # "0.67 PFLOPS" (FP16/BF16/TF32). 8 cores x 79 TFLOPS is 632: the pages differ.
    fp8_tflops=1300,              # "1.3 PFLOPS"
    fp32_tflops=180,              # "0.18 PFLOPS"
    neuronlink_gib_s=1024,        # NeuronLink-v3, inside one instance, per chip
)
TRN2_48XL = dict(chips=16, topology="4x4 2D torus", hbm_gib=1536, hbm_tb_s=46.4,
                 bf16_pflops=10.7, fp8_pflops=20.8, physical_cores=128,
                 logical_cores_lnc2=64, efa_tbps=3.2)

# One NeuronCore-v3 (Trainium2 architecture guide, table of engines).
CORE_V3 = dict(
    tensor_ghz=2.4,               # 128 x 128 systolic array
    tensor_bf16_tflops=79,        # "158 FP8, 79 BF16/FP16/TF32 and 20 FP32 dense TFLOPS"
    vector_ghz=0.96, vector_lanes_bf16=512, vector_lanes_other=256,
    scalar_ghz=1.2, scalar_lanes=128,
    gpsimd_ghz=1.2, gpsimd_processors=8,
    dma_engines=16,
    sbuf_mib=28, sbuf_partition_kib=224,
    psum_mib=2, psum_partition_kib=16, psum_banks=8,
    # Not published per core: the HBM bandwidth of a chip divided by its 8 cores.
    hbm_gb_s_share=2.9e3 / 8,
)

# Tile limits (nki.language.tile_size in the NKI 0.8.1 simulator, target trn2).
PMAX = 128                    # partitions of SBUF and PSUM
GEMM_STATIONARY_FMAX = 128    # free size of the stationary input of nc_matmul
GEMM_MOVING_FMAX = 512        # free size of the moving input of nc_matmul (NeuronCore-v3)
PSUM_BANK_FMAX = 512          # float32 values in one PSUM bank of one partition (2 KiB)
PSUM_NUM_BANKS = 8
SBUF_FMAX_BYTES = 212_984     # SBUF bytes per partition that one kernel can use (simulator, trn2)


# ----------------------------------------------------------------------------
# bfloat16 rounding without extra packages
# ----------------------------------------------------------------------------
def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (ties to even). Returns float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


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


def _buf(t) -> str:
    return getattr(t, "buf", "hbm")


def _free(t) -> int:
    """Number of elements in one partition of a tile."""
    return int(np.prod(t.shape[1:])) if t.ndim > 1 else 1


UNARY = {"copy": lambda x: x, "exp": np.exp, "square": np.square, "rsqrt": lambda x: 1.0 / np.sqrt(x),
         "relu": lambda x: np.maximum(x, 0), "reciprocal": lambda x: 1.0 / x,
         "negative": np.negative}
BINARY = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply,
          "maximum": np.maximum, "minimum": np.minimum}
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
        self.dtype = np.dtype(dtype)          # dtype of the SBUF tiles that load() makes
        # Bytes per element for the DMA counters and the SBUF size check. Use 2 to count
        # a bf16 kernel while NumPy computes in float32.
        self.itemsize = itemsize or self.dtype.itemsize
        self.stats: Counter = Counter()
        self.peak_sbuf = 0                    # largest SBUF tile, bytes per partition

    # --- memory -------------------------------------------------------------
    def sbuf(self, shape, dtype=None) -> OnChip:
        dtype = np.dtype(dtype or self.dtype)
        assert shape[0] <= PMAX, f"SBUF tile has {shape[0]} partitions, the maximum is {PMAX}"
        per_part = int(np.prod(shape[1:])) * min(dtype.itemsize, self.itemsize)
        assert per_part <= SBUF_FMAX_BYTES, f"SBUF tile needs {per_part} B per partition"
        self.peak_sbuf = max(self.peak_sbuf, per_part)
        return OnChip(shape, dtype, "sbuf")

    def psum(self, shape) -> OnChip:
        assert shape[0] <= PMAX, f"PSUM tile has {shape[0]} partitions, the maximum is {PMAX}"
        assert int(np.prod(shape[1:])) <= PSUM_BANK_FMAX, "a PSUM tile must fit in one 2 KiB bank"
        return OnChip(shape, np.float32, "psum")

    def load(self, src: np.ndarray, dtype=None) -> OnChip:
        """DMA from HBM into a new SBUF tile."""
        t = self.sbuf(src.shape, dtype)
        t[...] = src
        self.stats["dma_in"] += src.size * self.itemsize
        self.stats["n_dma"] += 1
        return t

    def store(self, dst: np.ndarray, src: OnChip) -> None:
        """DMA from SBUF into HBM. ``dst`` is a view of an HBM array."""
        assert _buf(src) == "sbuf", "DMA to HBM reads from SBUF (copy PSUM to SBUF first)"
        dst[...] = src
        self.stats["dma_out"] += src.size * self.itemsize
        self.stats["n_dma"] += 1

    # --- Tensor Engine ------------------------------------------------------
    def nc_matmul(self, dst: OnChip, stationary: OnChip, moving: OnChip, accumulate: bool = False):
        """dst[M, N] (=|+=) stationary[K, M].T @ moving[K, N], accumulated in float32."""
        K, M = stationary.shape
        K2, N = moving.shape
        assert _buf(stationary) == _buf(moving) == "sbuf", "nc_matmul reads its inputs from SBUF"
        assert _buf(dst) == "psum", "nc_matmul writes to PSUM"
        assert K == K2, f"contraction sizes differ: {K} and {K2}"
        assert K <= PMAX, f"contraction (partition) size {K} > {PMAX}"
        assert M <= GEMM_STATIONARY_FMAX, f"stationary free size {M} > {GEMM_STATIONARY_FMAX}"
        assert N <= GEMM_MOVING_FMAX, f"moving free size {N} > {GEMM_MOVING_FMAX}"
        assert dst.shape == (M, N), f"dst must be {(M, N)}, got {dst.shape}"
        prod = stationary.astype(np.float32).T @ moving.astype(np.float32)
        dst[...] = dst + prod if accumulate else prod
        self.stats["tensor_cols"] += N
        self.stats["stationary_cols"] += M
        self.stats["n_tensor"] += 1
        self.stats["flops"] += 2 * K * M * N

    def nc_transpose(self, dst: OnChip, data: OnChip):
        """dst[F, P] = data[P, F].T on the Tensor Engine: a matmul with the identity."""
        P, F = data.shape
        eye = OnChip((P, P), np.float32, "sbuf")
        eye[...] = np.eye(P, dtype=np.float32)
        before = self.stats["flops"]
        self.nc_matmul(dst, data, eye)
        self.stats["flops"] = before            # a transpose does no useful FLOPs
        self.stats["transpose_cols"] += P
        self.stats["n_transpose"] += 1

    # --- Scalar Engine ------------------------------------------------------
    def activation(self, dst, op: str, data, bias=None, scale=1.0, reduce_res=None):
        """dst = op(data * scale + bias). reduce_res (P, 1) gets the sum over the free axis."""
        x = np.asarray(data, np.float32) * np.asarray(scale, np.float32)
        if bias is not None:
            x = x + np.asarray(bias, np.float32)
        y = UNARY[op](x)
        dst[...] = y
        if reduce_res is not None:
            reduce_res[...] = y.reshape(y.shape[0], -1).sum(1, keepdims=True)
        self.stats["scalar_elems"] += _free(data)
        self.stats["n_scalar"] += 1

    # --- Vector Engine ------------------------------------------------------
    def tensor_scalar(self, dst, data, op0: str, operand0, op1: str | None = None, operand1=None,
                      engine: str = "vector"):
        """dst = (data op0 operand0) op1 operand1. An operand is a number or a (P, 1) tile."""
        y = BINARY[op0](np.asarray(data, np.float32), np.asarray(operand0, np.float32))
        if op1 is not None:
            y = BINARY[op1](y, np.asarray(operand1, np.float32))
        dst[...] = y
        self._count(engine, data)

    def tensor_tensor(self, dst, data1, data2, op: str):
        assert not (_buf(data1) == "psum" and _buf(data2) == "psum"), "at most one input in PSUM"
        dst[...] = BINARY[op](np.asarray(data1, np.float32), np.asarray(data2, np.float32))
        self._count("vector", data1)

    def tensor_reduce(self, dst, op: str, data):
        """Reduce over the free axis. dst has shape (P, 1)."""
        d = np.asarray(data, np.float32)
        dst[...] = REDUCE[op](d.reshape(d.shape[0], -1), axis=1, keepdims=True)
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

    def _count(self, engine, t):
        self.stats[f"{engine}_elems"] += _free(t)
        self.stats[f"n_{engine}"] += 1


# ----------------------------------------------------------------------------
# Tile-level kernels (the same algorithms as the NKI kernels of the notebook)
# ----------------------------------------------------------------------------
def matmul_tiled(core: Core, a_t: np.ndarray, b: np.ndarray, TM=128, TN=512, TK=128) -> np.ndarray:
    """C[M, N] = a_t.T @ b with a_t (K, M) and b (K, N). Loads inside the K loop."""
    K, M = a_t.shape
    _, N = b.shape
    assert M % TM == 0 and N % TN == 0 and K % TK == 0
    c = np.empty((M, N), np.float32)
    for m in range(M // TM):
        for n in range(N // TN):
            acc = core.psum((TM, TN))
            for k in range(K // TK):
                at = core.load(a_t[k * TK:(k + 1) * TK, m * TM:(m + 1) * TM])
                bt = core.load(b[k * TK:(k + 1) * TK, n * TN:(n + 1) * TN])
                core.nc_matmul(acc, at, bt, accumulate=k > 0)
            ct = core.sbuf((TM, TN), np.float32)
            core.tensor_copy(ct, acc)
            core.store(c[m * TM:(m + 1) * TM, n * TN:(n + 1) * TN], ct)
    return c


def matmul_tiled_hoisted(core: Core, a_t: np.ndarray, b: np.ndarray, TM=128, TN=512, TK=128) -> np.ndarray:
    """Same result as matmul_tiled, but each a_t row block is loaded once per m (NKI tutorial, "hoist load")."""
    K, M = a_t.shape
    _, N = b.shape
    c = np.empty((M, N), np.float32)
    for m in range(M // TM):
        a_tiles = [core.load(a_t[k * TK:(k + 1) * TK, m * TM:(m + 1) * TM]) for k in range(K // TK)]
        for n in range(N // TN):
            acc = core.psum((TM, TN))
            for k in range(K // TK):
                bt = core.load(b[k * TK:(k + 1) * TK, n * TN:(n + 1) * TN])
                core.nc_matmul(acc, a_tiles[k], bt, accumulate=k > 0)
            ct = core.sbuf((TM, TN), np.float32)
            core.tensor_copy(ct, acc)
            core.store(c[m * TM:(m + 1) * TM, n * TN:(n + 1) * TN], ct)
    return c


def matmul_blocked(core: Core, a_t: np.ndarray, b: np.ndarray, BM=512, BN=1024) -> np.ndarray:
    """C = a_t.T @ b with a (BM x BN) output block in PSUM: (BM/128) x (BN/512) accumulators.

    Each k step loads BM/128 stationary tiles and BN/512 moving tiles once and uses each
    of them for several matmuls. The live accumulators must fit in the 8 PSUM banks.
    """
    K, M = a_t.shape
    _, N = b.shape
    nm, nn = BM // PMAX, BN // GEMM_MOVING_FMAX
    assert nm * nn <= PSUM_NUM_BANKS, f"{nm * nn} accumulators do not fit in {PSUM_NUM_BANKS} PSUM banks"
    assert M % BM == 0 and N % BN == 0 and K % PMAX == 0
    c = np.empty((M, N), np.float32)
    for mb in range(M // BM):
        for nb in range(N // BN):
            acc = [[core.psum((PMAX, GEMM_MOVING_FMAX)) for _ in range(nn)] for _ in range(nm)]
            for k in range(K // PMAX):
                ks = slice(k * PMAX, (k + 1) * PMAX)
                at = [core.load(a_t[ks, mb * BM + i * PMAX: mb * BM + (i + 1) * PMAX]) for i in range(nm)]
                bt = [core.load(b[ks, nb * BN + j * 512: nb * BN + (j + 1) * 512]) for j in range(nn)]
                for i in range(nm):
                    for j in range(nn):
                        core.nc_matmul(acc[i][j], at[i], bt[j], accumulate=k > 0)
            for i in range(nm):
                for j in range(nn):
                    ct = core.sbuf((PMAX, GEMM_MOVING_FMAX), np.float32)
                    core.tensor_copy(ct, acc[i][j])
                    r0, c0 = mb * BM + i * PMAX, nb * BN + j * 512
                    core.store(c[r0:r0 + PMAX, c0:c0 + 512], ct)
    return c


def matmul_hbm_bytes(M, N, K, TM=128, TN=512, itemsize=4, hoist=False) -> int:
    """HBM bytes that matmul_tiled (hoist=False) or matmul_tiled_hoisted (hoist=True) moves.

    For matmul_blocked, pass TM=BM and TN=BN: the formula is the same with larger tiles.
    """
    a_reads = M * K * (1 if hoist else N // TN)       # a_t is read once per n tile, or once
    b_reads = K * N * (M // TM)                       # b is read once per m tile
    return (a_reads + b_reads + M * N) * itemsize


def transpose_te(core: Core, x: OnChip) -> OnChip:
    """Return x.T as an SBUF tile. x is an SBUF tile with P <= 128 and F <= 128."""
    P, F = x.shape
    ps = core.psum((F, P))
    core.nc_transpose(ps, x)
    out = core.sbuf((F, P), x.dtype)
    core.tensor_copy(out, ps)
    return out


def rmsnorm_tiled(core: Core, x: np.ndarray, w: np.ndarray, eps: float = 1e-6, rows_per_tile: int = PMAX) -> np.ndarray:
    """y = x / sqrt(mean(x^2) + eps) * w. Rows on partitions, one HBM read and one write of x."""
    R, D = x.shape
    out = np.empty_like(x, dtype=np.float32)
    wt = core.load(np.broadcast_to(w.reshape(1, D), (rows_per_tile, D)))   # one DMA broadcasts w
    for r in range(0, R, rows_per_tile):
        xt = core.load(x[r:r + rows_per_tile])
        P = xt.shape[0]
        sq = core.sbuf((P, D), np.float32)
        ss = core.sbuf((P, 1), np.float32)
        core.activation(sq, "square", xt, reduce_res=ss)                       # ScalarE: x^2 and its sum
        rs = core.sbuf((P, 1), np.float32)
        core.tensor_scalar(rs, ss, "multiply", 1.0 / D, "add", eps)            # VectorE: mean + eps
        core.activation(rs, "rsqrt", rs)                                       # ScalarE: 1/sqrt
        yt = core.sbuf((P, D), np.float32)
        core.tensor_scalar(yt, xt, "multiply", rs)                             # VectorE: x * rstd
        core.tensor_tensor(yt, yt, wt[:P], "multiply")                         # VectorE: * w
        core.store(out[r:r + P], yt)
    return out


def rmsnorm_unfused(core: Core, x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """The same math as four separate kernels. Each one reads its input from HBM and writes its output."""
    R, D = x.shape
    sq, ss, rs, y = (np.empty((R, D), np.float32), np.empty((R, 1), np.float32),
                     np.empty((R, 1), np.float32), np.empty((R, D), np.float32))
    out = np.empty((R, D), np.float32)
    for r in range(0, R, PMAX):
        s = slice(r, r + PMAX)
        xt = core.load(x[s]); t = core.sbuf(xt.shape, np.float32); core.activation(t, "square", xt); core.store(sq[s], t)
        st = core.load(sq[s]); t = core.sbuf((st.shape[0], 1), np.float32); core.tensor_reduce(t, "add", st); core.store(ss[s], t)
        st = core.load(ss[s]); t = core.sbuf(st.shape, np.float32)
        core.tensor_scalar(t, st, "multiply", 1.0 / D, "add", eps); core.activation(t, "rsqrt", t); core.store(rs[s], t)
        xt, rt = core.load(x[s]), core.load(rs[s]); t = core.sbuf(xt.shape, np.float32)
        core.tensor_scalar(t, xt, "multiply", rt); core.store(y[s], t)
        yt, wt = core.load(y[s]), core.load(np.broadcast_to(w.reshape(1, D), (xt.shape[0], D)))
        t = core.sbuf(xt.shape, np.float32); core.tensor_tensor(t, yt, wt, "multiply"); core.store(out[s], t)
    return out


def attn_block_update(core: Core, qt: OnChip, kt: OnChip, v_blk: np.ndarray, m: OnChip, l: OnChip,
                      acc: OnChip, scale: float, keep: np.ndarray | None = None, evac_engine: str = "scalar"):
    """One KV block of the online softmax. Changes m (TQ, 1), l (TQ, 1), and acc (TQ, d) in place.

    qt (d, TQ) and kt (d, TKV) are SBUF tiles. v_blk (TKV, d) is in HBM. keep (TQ, TKV)
    is the causal mask of the block, or None. evac_engine picks the engine that copies
    the scores out of PSUM ("scalar" or "vector").
    """
    TQ, TKV = qt.shape[1], kt.shape[1]
    d = acc.shape[1]
    s_ps = core.psum((TQ, TKV))
    core.nc_matmul(s_ps, qt, kt)                                               # TensorE: S = Q K^T
    s = core.sbuf((TQ, TKV), np.float32)
    if evac_engine == "scalar":
        core.activation(s, "copy", s_ps, scale=scale)                          # ScalarE: S * scale
    else:
        core.tensor_scalar(s, s_ps, "multiply", scale)                         # VectorE: S * scale
    if keep is not None:
        core.affine_select(s, keep, s, -1e30)                                  # GpSimd: causal mask
    bmax = core.sbuf((TQ, 1), np.float32); core.tensor_reduce(bmax, "maximum", s)
    m_new = core.sbuf((TQ, 1), np.float32); core.tensor_tensor(m_new, m, bmax, "maximum")
    neg = core.sbuf((TQ, 1), np.float32); core.tensor_scalar(neg, m_new, "multiply", -1.0)
    p = core.sbuf((TQ, TKV), np.float32)
    rsum = core.sbuf((TQ, 1), np.float32)
    core.activation(p, "exp", s, bias=neg, reduce_res=rsum)                    # ScalarE: exp and row sum
    alpha = core.sbuf((TQ, 1), np.float32); core.activation(alpha, "exp", m, bias=neg)
    core.tensor_tensor(l, l, alpha, "multiply")
    core.tensor_tensor(l, l, rsum, "add")
    core.tensor_scalar(acc, acc, "multiply", alpha)
    pv = core.psum((TQ, d))
    for c in range(TKV // PMAX):
        pt = transpose_te(core, p[:, c * PMAX:(c + 1) * PMAX])                 # TensorE: P^T
        vt = core.load(v_blk[c * PMAX:(c + 1) * PMAX])
        core.nc_matmul(pv, pt, vt, accumulate=c > 0)                           # TensorE: P V, in PSUM
    core.tensor_tensor(acc, acc, pv, "add")
    core.tensor_copy(m, m_new)


def flash_attention_tiled(core: Core, q_t: np.ndarray, k_t: np.ndarray, v: np.ndarray, TQ=128, TKV=512,
                          causal: bool = False, block_fn=attn_block_update, **block_kw) -> np.ndarray:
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
        qt = core.load(q_t[:, i * TQ:(i + 1) * TQ])
        m = core.sbuf((TQ, 1), np.float32); core.memset(m, -1e30)
        l = core.sbuf((TQ, 1), np.float32); core.memset(l, 0.0)
        acc = core.sbuf((TQ, d), np.float32); core.memset(acc, 0.0)
        n_kv = Skv // TKV if not causal else -(-((i + 1) * TQ) // TKV)
        for j in range(n_kv):
            kt = core.load(k_t[:, j * TKV:(j + 1) * TKV])
            keep = None
            if causal and (j + 1) * TKV > i * TQ:          # the block crosses the diagonal
                keep = (j * TKV + np.arange(TKV))[None, :] <= (i * TQ + np.arange(TQ))[:, None]
            block_fn(core, qt, kt, v[j * TKV:(j + 1) * TKV], m, l, acc, scale, keep, **block_kw)
        inv = core.sbuf((TQ, 1), np.float32); core.reciprocal(inv, l)
        o = core.sbuf((TQ, d), np.float32); core.tensor_scalar(o, acc, "multiply", inv)
        core.store(out[i * TQ:(i + 1) * TQ], o)
    return out


def attention_reference(q, k, v, causal=False):
    """NumPy softmax(Q K^T / sqrt(d)) V, with q, k, v of shape (S, d)."""
    s = q @ k.T / math.sqrt(q.shape[1])
    if causal:
        s = np.where(np.tril(np.ones_like(s, dtype=bool)), s, -np.inf)
    p = np.exp(s - s.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True)) @ v


# ----------------------------------------------------------------------------
# Cost model
# ----------------------------------------------------------------------------
def engine_times(stats, dtype: str = "bf16", vector_dtype: str | None = None, hw: dict = CORE_V3) -> dict:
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
    vec_per_part = (hw["vector_lanes_bf16"] if vector_dtype in ("bf16", "fp16") else hw["vector_lanes_other"]) / PMAX
    t = {
        "tensor": (stats["tensor_cols"] + stats["stationary_cols"] / 4) / tensor_rate,
        "vector": stats["vector_elems"] / (vec_per_part * hw["vector_ghz"] * 1e9),
        "scalar": stats["scalar_elems"] / (hw["scalar_lanes"] / PMAX * hw["scalar_ghz"] * 1e9),
        "dma": (stats["dma_in"] + stats["dma_out"]) / (hw["hbm_gb_s_share"] * 1e9),
    }
    t["overlap"] = max(t.values())
    t["serial"] = sum(v for k, v in t.items() if k != "overlap")
    return t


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
    except ImportError:
        if not sys.platform.startswith("linux"):
            raise RuntimeError("the nki package exists only for Linux: run scripts/docker_test.sh 13")
        from .env import repo_root
        dest = repo_root() / ".cache" / f"nki-{platform.machine()}-py{sys.version_info[0]}{sys.version_info[1]}"
        if not (dest / "nki").exists():
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--disable-pip-version-check",
                            "--root-user-action=ignore", "--target", str(dest), "nki", "ml-dtypes",
                            "--extra-index-url", NEURON_INDEX], check=True, capture_output=True)
        if str(dest) not in sys.path:
            sys.path.append(str(dest))       # append: the NumPy that is already loaded stays in use
        import nki  # noqa: F401
    import warnings
    warnings.filterwarnings("ignore", message=".*LNC.*")
    import nki
    return nki


def on_trainium() -> bool:
    """True on a host with Neuron devices (a Trn2 or Trn3 instance)."""
    return Path("/dev/neuron0").exists()
