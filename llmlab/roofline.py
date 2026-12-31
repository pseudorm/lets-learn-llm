"""Roofline model, device specs, timing helpers, and number-format emulation.

Notebook 11 ("How accelerators run a model") teaches every function here.
Later notebooks (12, 13, 16, 17) import the device specs and the
quantize/dequantize emulators.

Device numbers are dense peak values (no 2:4 sparsity) from the vendor
documents in ``DeviceSpec.source``. A peak value is an upper bound. Real
kernels get less.

Number formats follow these documents:
* FP8 E4M3 / E5M2: Micikevicius et al., 2022, "FP8 Formats for Deep Learning", Table 1.
* MXFP8 / MXFP4 and the E8M0 scale: OCP Microscaling Formats (MX) Specification v1.0, 2023.
* NVFP4: NVIDIA, 2025, "Pretraining Large Language Models with NVFP4", Appendix B.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import torch

# ---------------------------------------------------------------------------
# Device specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceSpec:
    """Peak compute and memory numbers of one device (one chip)."""

    name: str
    # dense FLOP/s for each dtype key ("fp32", "bf16", "fp8", ...)
    peak_flops: dict[str, float]
    mem_bw: float  # bytes/s of the main memory (DRAM, GDDR or HBM)
    mem_bytes: float  # capacity of the main memory in bytes
    on_chip: dict[str, str] = field(default_factory=dict)
    source: str = ""

    def ridge(self, dtype: str) -> float:
        """The arithmetic intensity (FLOP/byte) where the two roofs meet."""
        return self.peak_flops[dtype] / self.mem_bw


L40 = DeviceSpec(
    name="NVIDIA L40",
    peak_flops={
        "fp32": 90.5e12,  # CUDA cores, not Tensor Cores
        "tf32": 90.5e12,  # Tensor Cores
        "bf16": 181.05e12,  # Tensor Cores, FP32 accumulate
        "fp16": 181.05e12,
        "fp8": 362e12,
        "int8": 362e12,  # TOPS
    },
    mem_bw=864e9,
    mem_bytes=48e9,
    on_chip={
        "SMs": "142",
        "register file": "256 KB per SM",
        "L1 / shared memory": "128 KB per SM",
        "L2 cache": "96 MB (98304 KB)",
        "main memory": "48 GB GDDR6 with ECC, 864 GB/s",
    },
    source=(
        "NVIDIA Ada GPU Architecture whitepaper, Appendix C (Table 4); "
        "Lenovo Press LP1718 (ThinkSystem NVIDIA L40), Table 2"
    ),
)

TRN2 = DeviceSpec(
    name="AWS Trainium2 (one chip)",
    peak_flops={
        "fp32": 181e12,
        "tf32": 667e12,
        "bf16": 667e12,
        "fp16": 667e12,
        "fp8": 1299e12,
    },
    mem_bw=2.9e12,  # the NKI Trainium2 architecture guide gives 3 TB/s
    mem_bytes=96 * 2**30,
    on_chip={
        "NeuronCores": "8 NeuronCore-v3",
        "SBUF": "28 MiB per NeuronCore (128 partitions x 224 KiB)",
        "PSUM": "2 MiB per NeuronCore",
        "main memory": "96 GiB HBM (4 stacks), 2.9 TB/s",
    },
    source=(
        "AWS Neuron docs: 'Trainium2 Architecture' and "
        "'Trainium2 Architecture Guide for NKI'. trn2.48xlarge has 16 of these chips."
    ),
)

APPLE_M4 = DeviceSpec(
    name="Apple M4 (base)",
    peak_flops={},  # Apple does not publish a CPU FLOP/s number: use measure_cpu_spec()
    mem_bw=120e9,
    mem_bytes=16 * 2**30,
    on_chip={"main memory": "unified LPDDR5X memory, 120 GB/s"},
    source="Apple Newsroom, 'Apple introduces M4 Pro and M4 Max', 30 Oct 2024",
)

DEVICES = {"l40": L40, "trn2": TRN2, "apple-m4": APPLE_M4}

# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def matmul_cost(M: int, N: int, K: int, bytes_per_el: float = 4) -> tuple[float, float]:
    """(FLOPs, bytes) of C = A @ B with A (M, K), B (K, N), C (M, N).

    One multiply-add is 2 FLOPs. Each matrix moves between memory and the chip once.
    """
    flops = 2.0 * M * N * K
    elements_moved = M * K + K * N + M * N
    return flops, float(elements_moved) * bytes_per_el


def elementwise_cost(
    n: int,
    n_inputs: int = 1,
    n_outputs: int = 1,
    flops_per_el: float = 1,
    bytes_per_el: float = 4,
) -> tuple[float, float]:
    """(FLOPs, bytes) of an element-wise op on n elements."""
    flops = float(n) * flops_per_el
    elements_moved = n * (n_inputs + n_outputs)
    return flops, float(elements_moved) * bytes_per_el


def intensity(flops: float, nbytes: float) -> float:
    """Arithmetic intensity in FLOP per byte of main-memory traffic."""
    return flops / nbytes


def roofline_time(
    flops: float, nbytes: float, peak_flops: float, mem_bw: float
) -> float:
    """The lowest possible time: the slower of the compute and the memory traffic."""
    compute_time = flops / peak_flops
    memory_time = nbytes / mem_bw
    return max(compute_time, memory_time)


def bound(flops: float, nbytes: float, peak_flops: float, mem_bw: float) -> str:
    """'memory' if the traffic takes longer than the math, else 'compute'."""
    compute_time = flops / peak_flops
    memory_time = nbytes / mem_bw
    return "memory" if memory_time > compute_time else "compute"


# The parameter name `intensity_` is public API (keyword callers), so it stays.
def attainable(intensity_: float, peak_flops: float, mem_bw: float) -> float:
    """The roofline: the highest FLOP/s at a given intensity."""
    return min(peak_flops, intensity_ * mem_bw)


# ---------------------------------------------------------------------------
# Timing and measurement
# ---------------------------------------------------------------------------


def _is_cuda(device) -> bool:
    return torch.device(device).type == "cuda"


def _sync(device) -> None:
    """Wait for the GPU, because CUDA calls return before the kernel ends."""
    if _is_cuda(device):
        torch.cuda.synchronize()


def best_time(fn, reps: int = 7, warmup: int = 1, device="cpu") -> float:
    """The fastest of `reps` runs, in seconds. The first runs include one-time costs."""
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - start)
    return min(times)


def measure_bandwidth(nbytes: int = 256 * 2**20, device="cpu", reps: int = 7) -> float:
    """Copy bandwidth in bytes/s. A copy reads nbytes and writes nbytes."""
    source = torch.empty(nbytes // 4, dtype=torch.float32, device=device).uniform_()
    target = torch.empty_like(source)
    seconds = best_time(lambda: target.copy_(source), reps=reps, device=device)
    return 2 * source.nbytes / seconds


def measure_matmul_flops(
    n: int = 2048, dtype=torch.float32, device="cpu", reps: int = 5
) -> float:
    """FLOP/s of an (n, n) @ (n, n) matmul."""
    A = torch.randn(n, n, device=device).to(dtype)
    B = torch.randn(n, n, device=device).to(dtype)
    seconds = best_time(lambda: A @ B, reps=reps, device=device)
    return 2 * n**3 / seconds


def measure_cpu_spec(name: str = "this CPU (measured)") -> DeviceSpec:
    """A DeviceSpec for this CPU from two microbenchmarks (FP32 matmul and a large copy)."""
    return DeviceSpec(
        name=name,
        peak_flops={"fp32": measure_matmul_flops(2048)},
        mem_bw=measure_bandwidth(256 * 2**20),
        mem_bytes=float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")),
        source="measured: best of several runs of a 2048^3 FP32 matmul and a 256 MiB copy",
    )


def profile_self_times(fn, reps: int = 5, device="cpu") -> dict[str, float]:
    """Run fn `reps` times under torch.profiler.

    Return {aten op: mean self time in seconds per call of fn}.
    """
    from torch.profiler import ProfilerActivity, profile

    on_cuda = _is_cuda(device)
    activities = [ProfilerActivity.CPU]
    if on_cuda:
        activities.append(ProfilerActivity.CUDA)
    fn()  # warm-up: the first call includes one-time costs
    _sync(device)
    with profile(activities=activities) as profiler:
        for _ in range(reps):
            fn()
        _sync(device)
    self_times = {}
    for event in profiler.key_averages():
        if not event.key.startswith("aten::"):
            continue
        if on_cuda:
            microseconds = event.self_device_time_total
        else:
            microseconds = event.self_cpu_time_total
        if microseconds > 0:
            self_times[event.key] = microseconds * 1e-6 / reps
    return self_times


def plot_roofline(
    ax,
    peak_flops: float,
    mem_bw: float,
    points=(),
    label: str = "",
    imin: float = 1 / 16,
    imax: float = 4096,
    color=None,
):
    """Draw the roofline on a log-log axis. points: iterable of (name, intensity, FLOP/s)."""
    num_points = int(4 * math.log2(imax / imin)) + 1  # 4 points per factor of 2
    intensities = [imin * 2 ** (step / 4) for step in range(num_points)]
    roof = [attainable(value, peak_flops, mem_bw) for value in intensities]
    (line,) = ax.loglog(intensities, roof, color=color, label=label)
    for name, point_intensity, point_flops in points:
        ax.plot(point_intensity, point_flops, "o", color=line.get_color())
        ax.annotate(
            name,
            (point_intensity, point_flops),
            textcoords="offset points",
            xytext=(4, -10),
            fontsize=8,
        )
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("FLOP/s")
    return line


# ---------------------------------------------------------------------------
# Number formats
# ---------------------------------------------------------------------------

# name: (exponent bits, mantissa bits, largest finite value)
FORMATS = {
    "fp32": (8, 23, torch.finfo(torch.float32).max),
    "bf16": (8, 7, torch.finfo(torch.bfloat16).max),
    "fp16": (5, 10, 65504.0),
    "e5m2": (5, 2, 57344.0),
    # "fn": no infinities, one NaN pattern, so the top binade is usable
    "e4m3": (4, 3, 448.0),
    "e3m2": (3, 2, 28.0),  # FP6 of the MX spec
    "e2m3": (2, 3, 7.5),  # FP6 of the MX spec
    "e2m1": (2, 1, 6.0),  # FP4 of the MX and NVFP4 formats
}


def round_to_float(
    x: torch.Tensor, exp_bits: int, man_bits: int, max_value: float
) -> torch.Tensor:
    """Round float32 values to the nearest value of a 1 + exp_bits + man_bits float format.

    Round to nearest, ties to even. Subnormals are kept. Values above max_value saturate.
    The result is float32 (an emulation: the bits are not packed).
    """
    x = x.float()
    bias = 2 ** (exp_bits - 1) - 1
    e_min = 1 - bias  # exponent of the smallest normal number
    _, frexp_exp = torch.frexp(x)  # x = mantissa * 2**frexp_exp, 0.5 <= |mantissa| < 1
    # floor(log2|x|), not below e_min (this gives the subnormals)
    exponent = (frexp_exp - 1).clamp(min=e_min)
    step = torch.ldexp(
        torch.ones_like(x), exponent - man_bits
    )  # distance to a neighbor
    rounded = torch.round(x / step) * step
    return rounded.clamp(-max_value, max_value)


def to_format(x: torch.Tensor, name: str) -> torch.Tensor:
    """round_to_float with the parameters of FORMATS[name]."""
    return round_to_float(x, *FORMATS[name])


def _largest_pow2_exp(max_value: float) -> int:
    return math.floor(math.log2(max_value))


def mx_quantize(
    x: torch.Tensor, elem: str = "e2m1", block: int = 32, scale_rule: str = "ocp"
) -> torch.Tensor:
    """Quantize then dequantize along the last dim with an MX format.

    Each block of `block` values shares one power-of-two scale X (an E8M0 value).
    scale_rule="ocp" is the rule of OCP MX v1.0, Section 6.3:
    X = (largest power of two <= amax of the block) / (largest power of two of the element type).
    Elements above the max normal of the element type saturate.
    scale_rule="ceil" rounds the scale up instead, X = 2**ceil(log2(amax / max normal)),
    so that no element saturates (NVIDIA 2025, Appendix B.4, after Mishra et al. 2025).
    Each element is round(V / X) in the element format (round to nearest even).
    """
    assert x.shape[-1] % block == 0, "the last dim must be a multiple of the block size"
    shape = x.shape
    blocks = x.float().reshape(-1, block)  # (num_blocks, block)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    max_elem = FORMATS[elem][2]
    if scale_rule == "ocp":
        _, frexp_exp = torch.frexp(amax)
        amax_exp = frexp_exp - 1  # floor(log2(amax)), exact
        shared_exp = amax_exp - _largest_pow2_exp(max_elem)
    elif scale_rule == "ceil":
        shared_exp = torch.ceil(torch.log2(amax / max_elem)).to(torch.int32)
    else:
        raise ValueError(f"unknown scale_rule {scale_rule!r}")
    # A zero block gets the scale 1. E8M0 holds the exponents -127 ... 127.
    shared_exp = torch.where(amax > 0, shared_exp, torch.zeros_like(shared_exp))
    shared_exp = shared_exp.clamp(-127, 127)
    scale = torch.ldexp(torch.ones_like(amax), shared_exp)
    return (to_format(blocks / scale, elem) * scale).reshape(shape)


def nvfp4_quantize(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Quantize then dequantize along the last dim with NVFP4 (NVIDIA 2025, Appendix B).

    Two scales: one FP32 scale for the whole tensor, and one E4M3 scale for each block of 16.
    """
    shape = x.shape
    blocks = x.float().reshape(-1, block)  # (num_blocks, block)
    amax_x = blocks.abs().max()
    if amax_x == 0:
        return torch.zeros(shape)
    s_enc = 6.0 * 448.0 / amax_x  # Eq. (1)
    s_dec = 1.0 / s_enc
    s_dec_b = blocks.abs().amax(dim=-1, keepdim=True) / 6.0  # Eq. (2)
    # Eq. (3): the cast rounds to nearest even
    s_dec_b_e4m3 = (s_dec_b * s_enc).to(torch.float8_e4m3fn).float()
    block_scale = s_dec_b_e4m3 * s_dec  # the real scale of each block
    # A block scale can underflow to 0 in E4M3: divide by 1 there, then output 0.
    is_nonzero = block_scale > 0
    safe_scale = torch.where(is_nonzero, block_scale, torch.ones_like(block_scale))
    elements = to_format(blocks / safe_scale, "e2m1")  # Eq. (4)
    dequantized = torch.where(
        is_nonzero, elements * block_scale, torch.zeros_like(elements)
    )
    return dequantized.reshape(shape)


def per_tensor_quantize(x: torch.Tensor, elem: str = "e4m3") -> torch.Tensor:
    """Quantize then dequantize with one FP32 scale for the whole tensor.

    The scale maps the amax of the tensor to the largest value of the format.
    """
    amax = x.abs().max().float()
    if amax == 0:
        return x.float().clone()
    scale = FORMATS[elem][2] / amax
    return to_format(x.float() * scale, elem) / scale


QUANTIZERS = {
    "fp32": lambda w: w.float(),
    "bf16": lambda w: w.to(torch.bfloat16).float(),
    "fp16": lambda w: w.to(torch.float16).float(),
    "fp8 e4m3 (per tensor)": lambda w: per_tensor_quantize(w, "e4m3"),
    "fp8 e5m2 (per tensor)": lambda w: per_tensor_quantize(w, "e5m2"),
    "MXFP8 (e4m3, block 32)": lambda w: mx_quantize(w, "e4m3", 32),
    "MXFP8, scale rounded up": lambda w: mx_quantize(w, "e4m3", 32, "ceil"),
    "fp4 e2m1 (per tensor)": lambda w: per_tensor_quantize(w, "e2m1"),
    "MXFP4 (block 32)": lambda w: mx_quantize(w, "e2m1", 32),
    "MXFP4, scale rounded up": lambda w: mx_quantize(w, "e2m1", 32, "ceil"),
    "NVFP4 (block 16)": lambda w: nvfp4_quantize(w, 16),
}

BITS_PER_VALUE = {
    "fp32": 32,
    "bf16": 16,
    "fp16": 16,
    "fp8 e4m3 (per tensor)": 8,
    "fp8 e5m2 (per tensor)": 8,
    "MXFP8 (e4m3, block 32)": 8 + 8 / 32,
    "MXFP8, scale rounded up": 8 + 8 / 32,
    "fp4 e2m1 (per tensor)": 4,
    "MXFP4 (block 32)": 4 + 8 / 32,
    "MXFP4, scale rounded up": 4 + 8 / 32,
    "NVFP4 (block 16)": 4 + 8 / 16,
}


def relative_error(x: torch.Tensor, xq: torch.Tensor) -> float:
    """||x - xq|| / ||x|| (a relative RMS error)."""
    return ((x.float() - xq.float()).norm() / x.float().norm()).item()


@torch.no_grad()
def fake_quantize_linears(model, quantize, skip=("lm_head",)) -> int:
    """Replace the weight of each nn.Linear in place by quantize(weight).

    Return the number of weights changed. Modules whose name contains a string of
    `skip` keep their weights. The model still computes in its own dtype: this
    measures the error of the stored weights only (weight-only quantization).
    """
    num_changed = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if any(skipped in name for skipped in skip):
            continue
        weight = module.weight
        weight.copy_(quantize(weight.data).to(weight.dtype))
        num_changed += weight.numel()
    return num_changed
