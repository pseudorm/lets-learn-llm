"""The tiled Triton matmul that notebook 14 compiles for NVIDIA and AMD targets.

This duplicates the plain tiled matmul of notebook 12 (no autotuning), so that
notebook 14 does not depend on notebook 12. Import this module only where
Triton is installed (Linux).
"""

from __future__ import annotations

import re

import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    sam,
    sak,
    sbk,
    sbn,
    scm,
    scn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program computes the (BLOCK_M, BLOCK_N) block of C at (program_id 0, 1).

    The strides are in elements: sam, sak for A (M, K), sbk, sbn for B (K, N),
    scm, scn for C (M, N). Out-of-range rows and columns are masked.
    """
    block_row = tl.program_id(0)
    block_col = tl.program_id(1)
    rows = block_row * BLOCK_M + tl.arange(0, BLOCK_M)  # (BLOCK_M,) rows of C
    cols = block_col * BLOCK_N + tl.arange(0, BLOCK_N)  # (BLOCK_N,) columns of C
    k_offsets = tl.arange(0, BLOCK_K)
    row_ok = rows[:, None] < M  # (BLOCK_M, 1)
    col_ok = cols[None, :] < N  # (1, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_indices = k_start + k_offsets  # (BLOCK_K,) the k indices of this step
        a_block = tl.load(
            a_ptr + rows[:, None] * sam + k_indices[None, :] * sak,
            mask=row_ok & (k_indices[None, :] < K),
            other=0.0,
        )
        b_block = tl.load(
            b_ptr + k_indices[:, None] * sbk + cols[None, :] * sbn,
            mask=(k_indices[:, None] < K) & col_ok,
            other=0.0,
        )
        acc += tl.dot(a_block, b_block)
    tl.store(
        c_ptr + rows[:, None] * scm + cols[None, :] * scn,
        acc,
        mask=row_ok & col_ok,
    )


def triton_matmul(a, b, BLOCK_M: int = 32, BLOCK_N: int = 32, BLOCK_K: int = 16):
    """C = A @ B with matmul_kernel. Works on CUDA, on ROCm, and with TRITON_INTERPRET=1."""
    import torch

    M, K = a.shape
    _, N = b.shape
    c = torch.empty(
        M, N, device=a.device, dtype=torch.float32
    )  # float32, the type of the accumulator
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        *a.stride(),
        *b.stride(),
        *c.stride(),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    return c


# The argument types of matmul_kernel, for an ahead-of-time compile.
_SIGNATURE = {
    "a_ptr": "*fp16",
    "b_ptr": "*fp16",
    "c_ptr": "*fp32",
    "M": "i32",
    "N": "i32",
    "K": "i32",
    "sam": "i32",
    "sak": "i32",
    "sbk": "i32",
    "sbn": "i32",
    "scm": "i32",
    "scn": "i32",
    "BLOCK_M": "constexpr",
    "BLOCK_N": "constexpr",
    "BLOCK_K": "constexpr",
}


def compile_for(
    backend: str,
    arch,
    warp_size: int,
    num_warps: int = 4,
    num_stages: int = 2,
    blocks=(128, 128, 64),
    **options,
) -> dict:
    """Compile matmul_kernel for a target without a GPU. Returns facts read from the output.

    backend "hip" with arch "gfx942" (MI300X) or "gfx950" (MI355X), or backend
    "cuda" with arch 89 (L40S). Extra options (waves_per_eu, matrix_instr_nonkdim)
    go to the AMD backend.
    """
    import json
    import os
    import subprocess
    import sys

    if os.environ.get("TRITON_INTERPRET") == "1":
        # An interpreted kernel cannot be compiled. Compile in a new process without the variable.
        env = {
            name: value
            for name, value in os.environ.items()
            if name != "TRITON_INTERPRET"
        }
        args = json.dumps(
            [backend, arch, warp_size, num_warps, num_stages, list(blocks), options]
        )
        code = (
            "import json, sys, warnings; warnings.simplefilter('ignore');"
            "from llmlab.pallas_kernels_triton import compile_for as c;"
            "b, a, w, nw, ns, bl, o = json.loads(sys.argv[1]);"
            "print(json.dumps(c(b, a, w, nw, ns, tuple(bl), **o)))"
        )
        process = subprocess.run(
            [sys.executable, "-c", code, args],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = process.stdout.strip().splitlines()[-1]
        return json.loads(last_line)

    from triton.backends.compiler import GPUTarget

    source = triton.compiler.ASTSource(
        fn=matmul_kernel,
        signature=_SIGNATURE,
        constexprs=dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K"), blocks)),
    )
    kernel = triton.compile(
        source,
        target=GPUTarget(backend, arch, warp_size),
        options=dict(num_warps=num_warps, num_stages=num_stages, **options),
    )
    # The machine code: AMD GCN assembly, or PTX for NVIDIA.
    machine_code = kernel.asm.get("amdgcn") or kernel.asm.get("ptx")
    vgpr_counts = re.findall(r"\.vgpr_count:\s+(\d+)", machine_code)  # AMD only
    threads_per_warp = re.findall(
        r'"ttg.threads-per-warp" = (\d+)', kernel.asm["ttgir"]
    )[0]
    matrix_instructions = re.findall(r"(v_mfma\w+|mma\.sync\.[\w.]+)", machine_code)
    shared_memory_ops = re.findall(
        r"\bds_(?:read|write|load|store)\w*|ld\.shared|st\.shared|ldmatrix|cp\.async",
        machine_code,
    )
    return {
        "target": f"{backend}:{arch}",
        "threads_per_warp": int(threads_per_warp),
        "num_warps": kernel.metadata.num_warps,
        "shared_bytes": kernel.metadata.shared,
        "mma_instructions": sorted(set(matrix_instructions)),
        "vgpr": int(vgpr_counts[0]) if vgpr_counts else None,
        "lds_or_shared_ops": len(shared_memory_ops),
    }
