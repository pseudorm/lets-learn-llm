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
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rm[:, None] * sam + (k0 + rk)[None, :] * sak,
                    mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K), other=0.0)
        b = tl.load(b_ptr + (k0 + rk)[:, None] * sbk + rn[None, :] * sbn,
                    mask=((k0 + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def triton_matmul(a, b, BLOCK_M: int = 32, BLOCK_N: int = 32, BLOCK_K: int = 16):
    """C = A @ B with matmul_kernel. Works on CUDA, on ROCm, and with TRITON_INTERPRET=1."""
    import torch

    M, K = a.shape
    _, N = b.shape
    c = torch.empty(M, N, device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_kernel[grid](a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride(),
                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return c


_SIG = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32", "M": "i32", "N": "i32", "K": "i32",
        "sam": "i32", "sak": "i32", "sbk": "i32", "sbn": "i32", "scm": "i32", "scn": "i32",
        "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr"}


def compile_for(backend: str, arch, warp_size: int, num_warps: int = 4, num_stages: int = 2,
                blocks=(128, 128, 64), **options) -> dict:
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
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        args = json.dumps([backend, arch, warp_size, num_warps, num_stages, list(blocks), options])
        code = ("import json, sys, warnings; warnings.simplefilter('ignore');"
                "from llmlab.pallas_kernels_triton import compile_for as c;"
                "b, a, w, nw, ns, bl, o = json.loads(sys.argv[1]);"
                "print(json.dumps(c(b, a, w, nw, ns, tuple(bl), **o)))")
        out = subprocess.run([sys.executable, "-c", code, args], env=env, capture_output=True, text=True, check=True)
        return json.loads(out.stdout.strip().splitlines()[-1])

    from triton.backends.compiler import GPUTarget

    src = triton.compiler.ASTSource(fn=matmul_kernel, signature=_SIG,
                                    constexprs=dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K"), blocks)))
    k = triton.compile(src, target=GPUTarget(backend, arch, warp_size),
                       options=dict(num_warps=num_warps, num_stages=num_stages, **options))
    asm = k.asm.get("amdgcn") or k.asm.get("ptx")
    vgpr = re.findall(r"\.vgpr_count:\s+(\d+)", asm)
    return {
        "target": f"{backend}:{arch}",
        "threads_per_warp": int(re.findall(r'"ttg.threads-per-warp" = (\d+)', k.asm["ttgir"])[0]),
        "num_warps": k.metadata.num_warps,
        "shared_bytes": k.metadata.shared,
        "mma_instructions": sorted(set(re.findall(r"(v_mfma\w+|mma\.sync\.[\w.]+)", asm))),
        "vgpr": int(vgpr[0]) if vgpr else None,
        "lds_or_shared_ops": len(re.findall(r"\bds_(?:read|write|load|store)\w*|ld\.shared|st\.shared|ldmatrix|cp\.async", asm)),
    }
