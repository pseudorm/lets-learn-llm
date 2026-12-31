"""Collectives, model parallelism, and serving simulators for notebook 20.

This is the reference code of notebook 20 ("Multi-GPU and multi-node serving").
The notebook exercises build the same functions.

Parts
-----
* ``run_procs``: run a function in ``world_size`` real processes with
  ``torch.distributed`` and the ``gloo`` backend. The function is written into a
  script file under ``data/20_scratch/`` and each rank runs that script. The
  processes meet through a ``FileStore`` (no TCP rendezvous port), and gloo uses
  the loopback interface only.
* Collectives: a ring all-reduce built from point-to-point sends, benchmarks, and
  the alpha-beta cost model (Hockney; Thakur, Rabenseifner, and Gropp, 2005, §3).
* Tensor parallelism in the Megatron style (Shoeybi et al., 2019, §3) for the
  blocks of ``llmlab.gpt``.
* Pipeline parallelism: schedules and the bubble (Huang et al., 2019; Narayanan
  et al., 2021, §2.2), and a real 2-stage pipeline over gloo.
* Context parallelism: ring attention (Liu et al., 2023) and its causal load.
* Data-parallel replicas: prefix caches and routers.
* Disaggregated prefill and decode: KV bytes, a KV hand-off between two processes,
  and a roofline-based serving simulator with TTFT, TPOT, and goodput.

Hardware numbers are vendor numbers (see ``LINKS`` and ``L40S``). The serving
simulator also uses two efficiency factors (``mfu``, ``mbu``). These factors are
assumptions, not measurements: the notebook lab measures the real hardware.
"""

from __future__ import annotations

import collections
import contextlib
import inspect
import math
import os
import random
import subprocess
import sys
import textwrap
import time
import uuid
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .env import repo_root

# ---------------------------------------------------------------------------
# Run a function in several gloo processes, from a script file
# ---------------------------------------------------------------------------
_HEADER = """\
import math, os, sys, time
import torch
import torch.nn.functional as F
import torch.distributed as dist
import llmlab.collectives as cl
from llmlab.collectives import *
"""

_MAIN = """
if __name__ == "__main__":
    rank, world_size, run_dir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(int(os.environ.get("LLMLAB_PROC_THREADS", "1")))
    store = dist.FileStore(os.path.join(run_dir, "store"), world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
    try:
        payload = torch.load(os.path.join(run_dir, "payload.pt"), weights_only=False)
        result = globals()[{fn_name!r}](rank, world_size, payload)
        torch.save(result, os.path.join(run_dir, f"result{{rank}}.pt"))
        dist.barrier()
    finally:
        dist.destroy_process_group()
"""


def loopback_ifname() -> str:
    """The name of the loopback interface: lo0 on macOS, lo on Linux."""
    return "lo0" if sys.platform == "darwin" else "lo"


def _source(obj) -> str:
    return obj if isinstance(obj, str) else textwrap.dedent(inspect.getsource(obj))


def write_script(fn, deps=(), path=None) -> str:
    """Write a script that defines deps and fn and runs fn(rank, world_size, payload).

    fn and each dep can be a function (its source is copied) or a source string.
    The script also imports everything from llmlab.collectives, so a function
    can call the reference helpers. A dep with the same name overrides them.
    """
    parts = (
        [_HEADER]
        + [_source(dep) for dep in deps]
        + [_source(fn), _MAIN.format(fn_name=fn.__name__)]
    )
    path = path or str(repo_root() / "data" / "20_scratch" / f"{fn.__name__}.py")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        file.write("\n\n".join(parts))
    return path


def run_procs(
    fn, world_size: int, payload=None, deps=(), timeout: float = 600, threads: int = 1
):
    """Run fn(rank, world_size, payload) in world_size processes with gloo. Returns a list of results.

    Each process runs the script that write_script makes. The processes find each
    other with a FileStore in a new folder under data/20_scratch/runs/. Gloo binds
    to the loopback interface only, so no other machine can connect.
    """
    root = repo_root()
    script = write_script(fn, deps)
    run_dir = (
        root / "data" / "20_scratch" / "runs" / f"{fn.__name__}-{uuid.uuid4().hex[:8]}"
    )
    run_dir.mkdir(parents=True)
    torch.save(payload, run_dir / "payload.pt")
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        GLOO_SOCKET_IFNAME=loopback_ifname(),
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        LLMLAB_PROC_THREADS=str(threads),
        TOKENIZERS_PARALLELISM="false",
        PYTHONWARNINGS="ignore",
    )
    procs = [
        subprocess.Popen(
            [sys.executable, script, str(rank), str(world_size), str(run_dir)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(world_size)
    ]
    deadline = time.time() + timeout
    errors = []
    for rank, proc in enumerate(procs):
        try:
            _, stderr = proc.communicate(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            for other in procs:
                other.kill()
            raise RuntimeError(
                f"{fn.__name__}: rank {rank} did not finish in {timeout:.0f} s"
            ) from None
        if proc.returncode != 0:
            errors.append(
                f"--- rank {rank} (exit code {proc.returncode}) ---\n{stderr[-3000:]}"
            )
    if errors:
        for other in procs:
            other.kill()
        raise RuntimeError(
            f"{fn.__name__} failed in {len(errors)} process(es):\n" + "\n".join(errors)
        )
    results = [
        torch.load(run_dir / f"result{rank}.pt", weights_only=False)
        for rank in range(world_size)
    ]
    for file in run_dir.iterdir():
        file.unlink()
    run_dir.rmdir()
    return results


# ---------------------------------------------------------------------------
# Ring all-reduce and benchmarks (run inside run_procs)
# ---------------------------------------------------------------------------
def ring_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Sum x over all ranks with a ring: p-1 reduce-scatter steps, then p-1 all-gather steps.

    Each step sends one chunk (about n/p elements) to the right neighbor and receives
    one chunk from the left neighbor. Returns a new tensor; x is not changed.
    """
    import torch.distributed as dist

    rank, p = dist.get_rank(), dist.get_world_size()
    flat = x.detach().reshape(-1).clone()
    if p == 1:
        return flat.view_as(x)
    # Views into flat. Chunk i has the same size on all ranks.
    chunks = list(flat.tensor_split(p))
    right, left = (rank + 1) % p, (rank - 1) % p
    for step in range(p - 1):  # reduce-scatter: add the chunk from the left
        send_index = (rank - step) % p
        recv_index = (rank - step - 1) % p
        received = torch.empty_like(chunks[recv_index])
        send_request = dist.isend(chunks[send_index], right)
        dist.recv(received, left)
        send_request.wait()
        chunks[recv_index] += received
    # All-gather: this rank now owns the full sum of chunk (rank + 1) % p.
    for step in range(p - 1):
        send_index = (rank - step + 1) % p
        recv_index = (rank - step) % p
        received = torch.empty_like(chunks[recv_index])
        send_request = dist.isend(chunks[send_index], right)
        dist.recv(received, left)
        send_request.wait()
        chunks[recv_index].copy_(received)
    return flat.view_as(x)


def ring_check_worker(rank, world_size, payload):
    """Compare globals()[payload['impl']] with dist.all_reduce on several shapes. Counts the sends."""
    import torch.distributed as dist

    impl = globals()[payload["impl"]]
    send_count = [0]  # a list, so that the wrappers below can change it
    real_isend, real_send = dist.isend, dist.send

    def counting_isend(*args, **kwargs):
        send_count[0] += 1
        return real_isend(*args, **kwargs)

    def counting_send(*args, **kwargs):
        send_count[0] += 1
        return real_send(*args, **kwargs)

    rows = []
    for shape in payload["shapes"]:
        generator = torch.Generator().manual_seed(1000 + rank)
        x = torch.randn(*shape, generator=generator, dtype=torch.float64)
        original = x.clone()
        dist.isend, dist.send = counting_isend, counting_send
        send_count[0] = 0
        output = impl(x)
        n_sends = send_count[0]
        dist.isend, dist.send = real_isend, real_send
        expected = original.clone()
        dist.all_reduce(expected)
        rows.append(
            dict(
                shape=tuple(shape),
                err=(output - expected).abs().max().item(),
                changed_input=not torch.equal(x, original),
                sends=n_sends,
                same_shape=tuple(output.shape) == tuple(shape),
            )
        )
    return rows


def median_time(fn, reps, device="cpu"):
    """The median wall time of fn over reps calls. All ranks start each call together (a barrier)."""
    import torch.distributed as dist

    on_gpu = str(device).startswith("cuda")
    # GPU calls are asynchronous: wait for them before the clock is read.
    sync = torch.cuda.synchronize if on_gpu else (lambda: None)
    times = []
    for _ in range(reps):
        sync()
        dist.barrier()
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def bench_worker(rank, world_size, payload):
    """Measure point-to-point and all-reduce times for each size in payload['sizes'] (bytes, float32).

    p2p: ranks 0 and 1 send a message back and forth (ping-pong). The one-way time is half
    of the round trip. The other ranks wait.
    ring_step: ALL ranks send a message to the right and receive one from the left at the
    same time. This is the step that a ring algorithm repeats.
    all_reduce: dist.all_reduce (gloo's own algorithm). ring: the ring of
    globals()[payload['impl']] (if given). Returns, on each rank, a dict of lists of seconds.
    """
    import functools

    import torch.distributed as dist

    reps, device = payload.get("reps", 9), payload.get("device", "cpu")
    right, left = (rank + 1) % world_size, (rank - 1) % world_size

    def pingpong(message, repeats):
        for _ in range(repeats):
            if rank == 0:
                dist.send(message, 1)
                dist.recv(message, 1)
            elif rank == 1:
                dist.recv(message, 0)
                dist.send(message, 0)

    def ring_step(message, received, repeats):
        for _ in range(repeats):
            # batch_isend_irecv groups the two calls (NCCL needs this).
            operations = [
                dist.P2POp(dist.isend, message, right),
                dist.P2POp(dist.irecv, received, left),
            ]
            for request in dist.batch_isend_irecv(operations):
                request.wait()

    out = {
        "sizes": payload["sizes"],
        "p2p": [],
        "ring_step": [],
        "all_reduce": [],
        "ring": [],
    }
    impl = globals()[payload["impl"]] if payload.get("impl") else None
    for nbytes in payload["sizes"]:
        message = torch.ones(max(1, nbytes // 4), device=device)
        # Repeat small messages, so that one timed call is long enough to measure.
        repeats = max(1, min(20, int(2e5 // max(1, nbytes)) + 1))
        timed_pingpong = functools.partial(pingpong, message, repeats)
        out["p2p"].append(median_time(timed_pingpong, reps, device) / (2 * repeats))
        received = torch.empty_like(message)
        timed_ring_step = functools.partial(ring_step, message, received, repeats)
        out["ring_step"].append(median_time(timed_ring_step, reps, device) / repeats)
        timed_all_reduce = functools.partial(dist.all_reduce, message)
        out["all_reduce"].append(median_time(timed_all_reduce, reps, device))
        if impl is not None:
            timed_impl = functools.partial(impl, message)
            out["ring"].append(median_time(timed_impl, reps, device))
    return out


# ---------------------------------------------------------------------------
# The alpha-beta model
# ---------------------------------------------------------------------------
def fit_alpha_beta(sizes, times):
    """Fit t = alpha + n * beta (n in bytes) by least squares on the relative error.

    Dividing each row by t gives each size the same weight, so the small messages fix alpha
    and the large messages fix beta. Returns (alpha in s, beta in s/byte).
    """
    n = torch.as_tensor(sizes, dtype=torch.float64)
    t = torch.as_tensor(times, dtype=torch.float64)
    A = torch.stack([1 / t, n / t], dim=1)  # (k, 2): one row for each message size
    solution = torch.linalg.lstsq(A, torch.ones_like(t)).solution  # [alpha, beta]
    return solution[0].item(), solution[1].item()


def ring_all_reduce_time(
    nbytes: float, p: int, alpha: float, beta: float, gamma: float = 0.0
) -> float:
    """Ring all-reduce time: 2(p-1) messages of n/p bytes, and (p-1)/p * n bytes of additions."""
    if p == 1:
        return 0.0
    return (
        2 * (p - 1) * alpha
        + 2 * (p - 1) / p * nbytes * beta
        + (p - 1) / p * nbytes * gamma
    )


def tree_all_reduce_time(nbytes: float, p: int, alpha: float, beta: float) -> float:
    """A reduce then a broadcast on a binary tree, full message each hop: 2 log2(p) (alpha + n beta)."""
    return 0.0 if p == 1 else 2 * math.ceil(math.log2(p)) * (alpha + nbytes * beta)


def bus_bandwidth(nbytes: float, seconds: float, p: int) -> float:
    """nccl-tests busbw for all-reduce: algbw * 2(p-1)/p. Compare it with the link bandwidth."""
    return nbytes / seconds * 2 * (p - 1) / p


@dataclass(frozen=True)
class Link:
    name: str
    bw: float  # bytes/s in ONE direction
    source: str


LINKS = {
    "NVLink 4 (H100 SXM)": Link(
        "NVLink 4 (H100 SXM)",
        450e9,
        "NVIDIA HGX H100 blog: 900 GB/s bidirectional per GPU (18 links)",
    ),
    "PCIe Gen4 x16 (L40S)": Link(
        "PCIe Gen4 x16 (L40S)", 32e9, "NVIDIA L40S data sheet: 64 GB/s bidirectional"
    ),
    "EFA 100 Gbps (g6e.12xlarge)": Link(
        "EFA 100 Gbps (g6e.12xlarge)",
        100e9 / 8,
        "aws ec2 describe-instance-types: 100 Gbps, EFA",
    ),
    "Ethernet 5 Gbps (g6e.2xlarge)": Link(
        "Ethernet 5 Gbps (g6e.2xlarge)",
        5e9 / 8,
        "aws ec2 describe-instance-types: 5 Gbps baseline, 20 Gbps burst, no EFA",
    ),
}


# ---------------------------------------------------------------------------
# Tensor parallelism (Megatron) for llmlab.gpt blocks
# ---------------------------------------------------------------------------
def shard_mlp(fc_w, proj_w, rank: int, world: int):
    """Column-parallel fc (rows of the nn.Linear weight), row-parallel proj (columns)."""
    return fc_w.chunk(world, dim=0)[rank], proj_w.chunk(world, dim=1)[rank]


def tp_mlp(x, fc_w, proj_w):
    """One rank of the MLP: GELU(x A_r) B_r, then one all-reduce. fc_w (h/p, d), proj_w (d, h/p)."""
    import torch.distributed as dist

    hidden = F.gelu(x @ fc_w.T)  # (B, T, d_ff/p)
    y = hidden @ proj_w.T  # (B, T, d): one term of the sum
    dist.all_reduce(y)
    return y


def shard_attention(qkv_w, proj_w, n_head: int, rank: int, world: int):
    """Split the heads: rank r keeps the q, k, and v rows of its n_head/world heads, and the matching proj columns."""
    C = proj_w.size(0)
    W_q, W_k, W_v = qkv_w.split(C, dim=0)  # each (C, C)
    q_part = W_q.chunk(world, dim=0)[rank]  # the rows of the local heads
    k_part = W_k.chunk(world, dim=0)[rank]
    v_part = W_v.chunk(world, dim=0)[rank]
    qkv_part = torch.cat([q_part, k_part, v_part])  # (3C/world, C)
    proj_part = proj_w.chunk(world, dim=1)[rank]  # (C, C/world)
    return qkv_part, proj_part


def tp_attention(x, qkv_w, proj_w, n_head_local: int):
    """One rank of causal self-attention on its local heads, then one all-reduce. x (B, T, C)."""
    import torch.distributed as dist

    B, T, _ = x.shape
    local_width = qkv_w.size(0) // 3  # the width of the local heads: C / p
    d_k = local_width // n_head_local
    q, k, v = (x @ qkv_w.T).split(local_width, dim=2)  # each (B, T, C/p)
    q = q.view(B, T, n_head_local, d_k).transpose(1, 2)  # (B, h/p, T, d_k)
    k = k.view(B, T, n_head_local, d_k).transpose(1, 2)
    v = v.view(B, T, n_head_local, d_k).transpose(1, 2)
    heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    concat = heads.transpose(1, 2).reshape(B, T, local_width)  # (B, T, C/p)
    y = concat @ proj_w.T  # (B, T, C): the term of this rank
    dist.all_reduce(y)
    return y


def tp_block_worker(rank, world_size, payload):
    """Run one llmlab.gpt Block with tensor parallelism. Uses payload['shard_mlp'], ['tp_mlp'], and so on by name."""
    import torch.distributed as dist

    from llmlab.gpt import Block, GPTConfig

    # The functions to test, by the names in the payload.
    shard_mlp_fn = globals()[payload["shard_mlp"]]
    tp_mlp_fn = globals()[payload["tp_mlp"]]
    shard_attention_fn = globals()[payload["shard_attention"]]
    tp_attention_fn = globals()[payload["tp_attention"]]
    cfg = GPTConfig(**payload["cfg"])
    block = Block(cfg)
    block.load_state_dict(payload["state"])
    all_reduce_count = [0]  # a list, so that the wrapper below can change it
    real_all_reduce = dist.all_reduce

    def counting_all_reduce(*args, **kwargs):
        all_reduce_count[0] += 1
        return real_all_reduce(*args, **kwargs)

    dist.all_reduce = counting_all_reduce
    with torch.no_grad():
        fc_part, proj_part = shard_mlp_fn(
            block.mlp.fc.weight, block.mlp.proj.weight, rank, world_size
        )
        qkv_part, attn_proj_part = shard_attention_fn(
            block.attn.qkv.weight, block.attn.proj.weight, cfg.n_head, rank, world_size
        )
        x = payload["x"]
        n_head_local = cfg.n_head // world_size
        attn_out = tp_attention_fn(block.ln1(x), qkv_part, attn_proj_part, n_head_local)
        hidden = x + attn_out
        y = hidden + tp_mlp_fn(block.ln2(hidden), fc_part, proj_part)
    dist.all_reduce = real_all_reduce
    n_params = (
        fc_part.numel() + proj_part.numel() + qkv_part.numel() + attn_proj_part.numel()
    )
    return dict(y=y, all_reduces=all_reduce_count[0], params=n_params)


# ---------------------------------------------------------------------------
# Pipeline parallelism
# ---------------------------------------------------------------------------
def pipeline_forward(stage_times, n_micro: int, comm: float = 0.0):
    """Forward-only pipeline: microbatch j runs on stage s after (j, s-1) and after (j-1, s).

    stage_times[s] is the time of one microbatch on stage s. comm is the send time between
    two stages. Returns (makespan, start) with start[j][s] the start time of (j, s).
    """
    p = len(stage_times)
    end = [[0.0] * p for _ in range(n_micro)]
    start = [[0.0] * p for _ in range(n_micro)]
    for j in range(n_micro):
        for s in range(p):
            ready = end[j][s - 1] + comm if s > 0 else 0.0
            free = end[j - 1][s] if j > 0 else 0.0
            start[j][s] = max(ready, free)
            end[j][s] = start[j][s] + stage_times[s]
    return end[-1][-1], start


def bubble_fraction(stage_times, n_micro: int, comm: float = 0.0) -> float:
    """1 - (busy time of all stages) / (p * makespan)."""
    makespan, _ = pipeline_forward(stage_times, n_micro, comm)
    return 1 - n_micro * sum(stage_times) / (len(stage_times) * makespan)


def pipeline_decode(stage_times, n_batches: int, n_steps: int, comm: float = 0.0):
    """Decode with a pipeline: n_batches batches are in flight. Each batch makes n_steps tokens.

    Step k+1 of a batch can start on stage 0 only after step k of that batch leaves the
    last stage (it needs the sampled token). Returns (makespan, utilization of the stages).
    """
    p = len(stage_times)
    free = [0.0] * p
    ready = [0.0] * n_batches  # when each batch can enter stage 0 again
    for _ in range(n_steps):
        for b in range(n_batches):  # round-robin over the batches, as a FIFO
            t = ready[b]
            for s in range(p):
                t = max(t, free[s]) + stage_times[s]
                free[s] = t
                if s < p - 1:
                    t += comm
            ready[b] = t
    makespan = max(ready)
    return makespan, n_batches * n_steps * sum(stage_times) / (p * makespan)


def pp_worker(rank, world_size, payload):
    """A real pipeline of an llmlab.gpt GPT over gloo. Rank r runs a contiguous part of the blocks.

    Rank 0 also runs the embeddings; the last rank also runs ln_f and the head. The activations
    of each microbatch go to the next rank with dist.send. Returns the logits on the last rank
    and the wall time of the run.
    """
    import torch.distributed as dist

    from llmlab.gpt import GPT, GPTConfig

    cfg = GPTConfig(**payload["cfg"])
    model = GPT(cfg)
    model.load_state_dict(payload["state"])
    model.eval()
    blocks = list(model.blocks)
    blocks_per_stage = len(blocks) // world_size
    my_blocks = blocks[rank * blocks_per_stage : (rank + 1) * blocks_per_stage]
    microbatches = payload["idx"].chunk(payload["n_micro"])
    logits, send_requests = [], []
    with torch.no_grad():
        dist.barrier()
        start = time.perf_counter()
        for microbatch in microbatches:
            B, T = microbatch.shape
            if rank == 0:
                x = model.wte(microbatch) + model.wpe(torch.arange(T))
            else:
                x = torch.empty(B, T, cfg.n_embd)
                dist.recv(x, rank - 1)
            for block in my_blocks:
                x = block(x)
            if rank < world_size - 1:
                # Do not wait for the send: start the next microbatch at once.
                send_requests.append(dist.isend(x.contiguous(), rank + 1))
            else:
                logits.append(model.lm_head(model.ln_f(x)))
        for request in send_requests:
            request.wait()
        dist.barrier()
        wall = time.perf_counter() - start
    return dict(logits=torch.cat(logits) if logits else None, wall=wall)


# ---------------------------------------------------------------------------
# Expert parallelism over gloo (the layer of llmlab.moe)
# ---------------------------------------------------------------------------
def ep_worker(rank, world_size, payload):
    """Expert-parallel forward of an llmlab.moe.MoELayer: dispatch all-to-all, local experts, combine all-to-all.

    The same steps as llmlab.moe.run_ep_gloo, but started by run_procs. Returns the output of
    this rank, the rows that it sent to each rank, and the bytes that it sent to other ranks.
    """
    import torch.distributed as dist

    from llmlab import moe

    layer = moe.MoELayer(**payload["cfg"])
    layer.load_state_dict(payload["state"])
    experts_per_rank = layer.n_experts // world_size
    x = payload["xs"][rank]  # (n_tokens, d): the tokens of this rank
    d = x.size(1)
    with torch.no_grad():
        gates, expert_ids, _, _ = layer.route(x)  # each (n_tokens, k)
        # One row for each (token, chosen expert) pair, in the order of expert_ids.
        token_of_row = torch.arange(x.size(0)).repeat_interleave(layer.k)
        expert_flat, gate_flat = expert_ids.reshape(-1), gates.reshape(-1)
        order, send_counts = moe.dispatch_plan(
            expert_flat, experts_per_rank, world_size
        )
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)
        send_sizes, recv_sizes = send_counts.tolist(), recv_counts.tolist()
        send_rows = x[token_of_row[order]].contiguous()
        send_experts = expert_flat[order].contiguous()
        recv_rows = torch.empty(sum(recv_sizes), d)
        recv_experts = torch.empty(sum(recv_sizes), dtype=send_experts.dtype)
        # The dispatch all-to-all: the rows, and the expert of each row.
        dist.all_to_all_single(recv_rows, send_rows, recv_sizes, send_sizes)
        dist.all_to_all_single(recv_experts, send_experts, recv_sizes, send_sizes)
        expert_out = moe._local_experts(
            layer, recv_rows, recv_experts, rank, experts_per_rank
        )
        # The combine all-to-all: the outputs go back to the ranks of their tokens.
        returned = torch.empty(sum(send_sizes), d)
        dist.all_to_all_single(returned, expert_out, send_sizes, recv_sizes)
        weighted = gate_flat[order][:, None] * returned
        y = torch.zeros_like(x).index_add_(0, token_of_row[order], weighted)
        for shared_expert in layer.shared:
            y = y + shared_expert(x)
    rows_off_rank = sum(count for dest, count in enumerate(send_sizes) if dest != rank)
    return dict(
        y=y,
        send_counts=send_counts,
        bytes_off_rank=2 * rows_off_rank * d * x.element_size(),
    )


# ---------------------------------------------------------------------------
# Context parallelism: ring attention
# ---------------------------------------------------------------------------
def _online_softmax_step(q, k_block, v_block, state, causal_diagonal: bool):
    """Merge one key/value block into the running (max, sum, output) of the queries q.

    state is (running_max, running_sum, running_out). Returns the new state.
    """
    running_max, running_sum, running_out = state
    c, d_k = q.shape[-2], q.shape[-1]
    scores = q @ k_block.transpose(-2, -1) / math.sqrt(d_k)  # (..., c, c)
    if causal_diagonal:
        future = torch.ones(c, c, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    new_max = torch.maximum(running_max, scores.amax(-1))
    correction = torch.exp(running_max - new_max)  # (..., c)
    weights = torch.exp(scores - new_max[..., None])  # (..., c, c)
    running_sum = running_sum * correction + weights.sum(-1)
    running_out = running_out * correction[..., None] + weights @ v_block
    return new_max, running_sum, running_out


def ring_attention_sim(qs, ks, vs, causal: bool = True):
    """Ring attention, simulated in one process. qs[i], ks[i], vs[i] (..., c, d) are the blocks of rank i.

    Rank i keeps its query block. At step s it holds the key/value block of rank (i - s) % p,
    which arrived from its left neighbor. It merges each block into a running softmax (the
    online softmax of FlashAttention): a running max, a running sum, and an output.
    """
    p, outs = len(qs), []
    for i in range(p):
        q = qs[i]
        running_max = torch.full(q.shape[:-1], float("-inf"), dtype=q.dtype)
        running_sum = torch.zeros(q.shape[:-1], dtype=q.dtype)
        state = (running_max, running_sum, torch.zeros_like(q))
        for s in range(p):
            j = (i - s) % p  # the key/value block that rank i holds at step s
            if causal and j > i:
                continue  # a future block: all scores are masked
            state = _online_softmax_step(q, ks[j], vs[j], state, causal and j == i)
        _, running_sum, running_out = state
        outs.append(running_out / running_sum[..., None])
    return outs


def ring_attention_worker(rank, world_size, payload):
    """Real ring attention over gloo: each rank sends its current k/v block right and receives one from the left.

    payload: q, k, v (B, h, T, d) of the full sequence (each rank takes its own block), causal.
    The send of the next block starts before the compute of the current block (overlap).
    """
    import torch.distributed as dist

    # run_procs copies this function into a script, and "import *" skips private names.
    from llmlab.collectives import _online_softmax_step

    p, i = world_size, rank
    causal = payload["causal"]
    q = payload["q"].chunk(p, dim=-2)[i].contiguous()
    k_block = payload["k"].chunk(p, dim=-2)[i].contiguous()
    v_block = payload["v"].chunk(p, dim=-2)[i].contiguous()
    running_max = torch.full(q.shape[:-1], float("-inf"))
    running_sum = torch.zeros(q.shape[:-1])
    state = (running_max, running_sum, torch.zeros_like(q))
    right, left = (i + 1) % p, (i - 1) % p
    bytes_received = 0
    for s in range(p):
        j = (i - s) % p  # the key/value block that this rank holds at step s
        requests, next_k, next_v = [], None, None
        if s < p - 1:  # start the transfer of the next block now
            next_k, next_v = torch.empty_like(k_block), torch.empty_like(v_block)
            requests = [
                dist.isend(k_block, right),
                dist.isend(v_block, right),
                dist.irecv(next_k, left),
                dist.irecv(next_v, left),
            ]
        if not (causal and j > i):  # a future block adds nothing
            state = _online_softmax_step(q, k_block, v_block, state, causal and j == i)
        for request in requests:
            request.wait()
        if s < p - 1:
            k_block, v_block = next_k, next_v
            bytes_received += 2 * k_block.numel() * k_block.element_size()
    _, running_sum, running_out = state
    return dict(out=running_out / running_sum[..., None], bytes_received=bytes_received)


def causal_work(positions_per_rank):
    """Ring steps with a causal mask: work[s][i] = allowed (query, key) pairs on rank i at step s.

    positions_per_rank[i] lists the token positions of rank i. Returns the time of the ring,
    in pairs, if each step waits for the slowest rank: sum over s of max over i of work[s][i].
    """
    p = len(positions_per_rank)
    positions = [
        torch.as_tensor(rank_positions) for rank_positions in positions_per_rank
    ]
    total = 0
    for s in range(p):
        work_of_step = []
        for i in range(p):
            j = (i - s) % p
            query_pos = positions[i][:, None]
            key_pos = positions[j][None, :]
            allowed_pairs = (key_pos <= query_pos).sum()  # the causal mask
            work_of_step.append(int(allowed_pairs))
        total += max(work_of_step)  # each step waits for the slowest rank
    return total


# ---------------------------------------------------------------------------
# Data-parallel replicas: prefix caches and routing
# ---------------------------------------------------------------------------
def block_hashes(tokens, block: int = 16):
    """Hash of each full block of tokens, chained with the hash of the block before (as vLLM does)."""
    hashes, previous = [], None
    for block_index in range(len(tokens) // block):
        block_tokens = tuple(tokens[block_index * block : (block_index + 1) * block])
        previous = hash((previous, block_tokens))
        hashes.append(previous)
    return hashes


class PrefixCache:
    """An LRU set of block hashes with a fixed capacity, the prefix cache of one replica."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.blocks: collections.OrderedDict = collections.OrderedDict()

    def match(self, hashes) -> int:
        """The number of leading blocks of the request that are in the cache."""
        n_matched = 0
        for block_hash in hashes:
            if block_hash not in self.blocks:
                break
            n_matched += 1
        return n_matched

    def insert(self, hashes) -> None:
        for block_hash in hashes:
            self.blocks[block_hash] = True
            self.blocks.move_to_end(block_hash)  # the most recently used block
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)


def round_robin_router():
    """A router that sends the requests to the replicas in turn. It ignores the caches."""
    last = [-1]  # a list, so that route() can change it

    def route(hashes, caches, loads):
        last[0] = (last[0] + 1) % len(caches)
        return last[0]

    return route


def least_loaded_router(hashes, caches, loads):
    """The replica with the fewest requests in flight. The lower index breaks ties."""
    return min(range(len(loads)), key=lambda replica: (loads[replica], replica))


def prefix_aware_router(hashes, caches, loads, lam: float = 1.0):
    """Score = matched blocks - lam * load. The highest score wins, the lower index breaks ties."""
    scores = [
        caches[replica].match(hashes) - lam * loads[replica]
        for replica in range(len(caches))
    ]
    return scores.index(max(scores))


def make_prefix_trace(
    n_requests: int,
    n_groups: int,
    prefix_blocks: int,
    suffix_blocks: tuple,
    zipf: float = 1.0,
    block: int = 16,
    seed: int = 0,
):
    """Requests that share a long prefix inside each group (a system prompt or a conversation).

    The group of each request follows a Zipf law, so a few prefixes are hot. Returns a list of
    (group, tokens).
    """
    rng = random.Random(seed)
    weights = [1 / (group + 1) ** zipf for group in range(n_groups)]
    prefixes = [
        [rng.randrange(50000) for _ in range(prefix_blocks * block)]
        for _ in range(n_groups)
    ]
    trace = []
    for _ in range(n_requests):
        group = rng.choices(range(n_groups), weights)[0]
        suffix_len = rng.randint(*suffix_blocks) * block
        suffix = [rng.randrange(50000) for _ in range(suffix_len)]
        trace.append((group, prefixes[group] + suffix))
    return trace


def simulate_routing(
    router,
    trace,
    n_replicas: int,
    cache_blocks: int,
    in_flight: int = 8,
    block: int = 16,
):
    """Route a trace to replicas. Each request stays on its replica for the next in_flight * n_replicas arrivals.

    load[r] is the number of requests that are in flight on replica r. Returns the fraction of
    prompt blocks found in a cache (hit rate), the mean of max(load)/mean(load) over time, and
    the number of requests on each replica.
    """
    caches = [PrefixCache(cache_blocks) for _ in range(n_replicas)]
    loads = [0] * n_replicas
    departures = collections.deque()  # (arrival index when it leaves, replica)
    hit_blocks = total_blocks = 0
    imbalance, counts = [], [0] * n_replicas
    lifetime = in_flight * n_replicas
    for arrival, (_, tokens) in enumerate(trace):
        while departures and departures[0][0] <= arrival:
            _, done_replica = departures.popleft()
            loads[done_replica] -= 1
        hashes = block_hashes(tokens, block)
        replica = router(hashes, caches, loads)
        hit_blocks += caches[replica].match(hashes)
        total_blocks += len(hashes)
        caches[replica].insert(hashes)
        loads[replica] += 1
        counts[replica] += 1
        departures.append((arrival + lifetime, replica))
        if arrival >= lifetime:  # measure only after the warm-up
            imbalance.append(max(loads) / (sum(loads) / n_replicas))
    return dict(
        hit_rate=hit_blocks / total_blocks,
        imbalance=sum(imbalance) / max(1, len(imbalance)),
        counts=counts,
    )


# ---------------------------------------------------------------------------
# Disaggregated prefill and decode
# ---------------------------------------------------------------------------
def kv_bytes_per_token(
    n_layer: int, n_kv_head: int, head_dim: int, bytes_per_el: float = 2
) -> float:
    """K and V of one token in all layers: 2 * L * h_kv * d_k * bytes."""
    return 2 * n_layer * n_kv_head * head_dim * bytes_per_el


def make_cache(kv, config):
    """A Hugging Face cache from a list of (k, v) tensors, one pair for each layer."""
    from transformers import DynamicCache

    try:
        return DynamicCache(ddp_cache_data=kv, config=config)
    except TypeError:  # older transformers
        return DynamicCache.from_legacy_cache(tuple(kv))


def hf_forward_cached(model, ids, cache):
    """model(ids) with a cache. Returns (logits, cache). Works with old and new transformers."""
    try:
        out = model(ids, cache=cache, use_cache=True)
        return out.logits, out.cache
    except TypeError:
        out = model(ids, past_key_values=cache, use_cache=True)
        return out.logits, out.past_key_values


def cache_tensors(cache):
    """The list of (k, v) tensors of a Hugging Face cache."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return [(k, v) for k, v in cache]


def decode_from_kv(model, kv, first_token, n_new: int):
    """Greedy decoding that starts from a received KV cache. Returns (1, n_new) tokens, first_token first."""
    cache = make_cache(kv, model.config)
    token = first_token.view(1, 1)
    tokens = [token]
    with torch.no_grad():
        for _ in range(n_new - 1):
            logits, cache = hf_forward_cached(model, token, cache)
            token = logits[:, -1].argmax(-1, keepdim=True)  # (1, 1)
            tokens.append(token)
    return torch.cat(tokens, dim=1)


def pd_worker(rank, world_size, payload):
    """Rank 0 is a prefill worker, rank 1 is a decode worker. The KV cache goes from 0 to 1 over gloo.

    Rank 0 runs the prompt, samples the first token, and sends the first token, the shapes,
    and all K and V tensors. Rank 1 calls globals()[payload['impl']] (decode_from_kv) on them.
    Rank 0 then runs model.generate as the reference.
    """
    import torch.distributed as dist

    from llmlab.hf import load_small_lm

    model, tok = load_small_lm(payload["model"])
    ids = tok(payload["prompt"], return_tensors="pt").input_ids
    n_layer = model.config.num_hidden_layers
    if rank == 0:
        with torch.no_grad():
            t0 = time.perf_counter()
            logits, cache = hf_forward_cached(model, ids, None)
            t_prefill = time.perf_counter() - t0
        first = logits[:, -1].argmax(-1)
        kv = cache_tensors(cache)
        dist.barrier()
        t0 = time.perf_counter()
        dist.send(first, 1)
        dist.send(torch.tensor(kv[0][0].shape), 1)
        nbytes = 0
        for k, v in kv:
            dist.send(k.contiguous(), 1)
            dist.send(v.contiguous(), 1)
            nbytes += k.numel() * k.element_size() + v.numel() * v.element_size()
        dist.barrier()
        t_send = time.perf_counter() - t0
        with torch.no_grad():
            ref = model.generate(
                ids,
                max_new_tokens=payload["n_new"],
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        return dict(
            ref=ref[:, ids.size(1) :],
            t_prefill=t_prefill,
            t_send=t_send,
            kv_bytes=nbytes,
            prompt_len=ids.size(1),
            n_layer=n_layer,
            kv_shape=tuple(kv[0][0].shape),
        )
    first = torch.empty(1, dtype=torch.long)
    shape = torch.empty(4, dtype=torch.long)
    dist.barrier()
    dist.recv(first, 0)
    dist.recv(shape, 0)
    kv = []
    for _ in range(n_layer):
        k, v = torch.empty(*shape.tolist()), torch.empty(*shape.tolist())
        dist.recv(k, 0)
        dist.recv(v, 0)
        kv.append((k, v))
    dist.barrier()
    t0 = time.perf_counter()
    gen = globals()[payload["impl"]](model, kv, first, payload["n_new"])
    return dict(gen=gen, t_decode=time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# A roofline serving simulator: colocated, replicas, and disaggregated
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPU:
    name: str
    flops: float  # dense BF16 FLOP/s
    mem_bw: float  # bytes/s
    mem: float  # bytes
    source: str = ""


L40S = GPU(
    "NVIDIA L40S",
    362e12,
    864e9,
    48e9,
    "NVIDIA L40S product page: BF16 Tensor Core 362.05 TFLOPS dense, 864 GB/s, 48 GB GDDR6",
)


@dataclass(frozen=True)
class LLM:
    name: str
    params: float  # parameters N (FLOPs per token = 2N)
    weight_bytes: float
    kv_per_token: float  # bytes
    n_layer: int
    d_model: int


QWEN25_7B = LLM(
    "Qwen2.5-7B-Instruct", 7.616e9, 15.23e9, kv_bytes_per_token(28, 4, 128), 28, 3584
)
QWEN25_32B = LLM(
    "Qwen2.5-32B-Instruct", 32.76e9, 65.53e9, kv_bytes_per_token(64, 8, 128), 64, 5120
)


@dataclass
class Engine:
    """The step-time model of one serving engine. mfu and mbu are assumed efficiencies."""

    gpu: GPU = L40S
    llm: LLM = QWEN25_7B
    mfu: float = 0.5
    mbu: float = 0.8
    overhead: float = 2e-3  # seconds of CPU and launch time per step (an assumption)
    budget: int = 2048  # tokens per step (chunked prefill)
    mem_util: float = 0.9

    def step_time(self, n_tokens: int, kv_read_tokens: int) -> float:
        flops = 2 * self.llm.params * n_tokens
        nbytes = self.llm.weight_bytes + kv_read_tokens * self.llm.kv_per_token
        return (
            max(
                flops / (self.gpu.flops * self.mfu),
                nbytes / (self.gpu.mem_bw * self.mbu),
            )
            + self.overhead
        )

    @property
    def kv_capacity(self) -> int:
        return int(
            (self.gpu.mem * self.mem_util - self.llm.weight_bytes)
            / self.llm.kv_per_token
        )


def poisson_trace(rate: float, n: int, prompt_len: int, out_len: int, seed: int = 0):
    """n requests with Poisson arrivals at `rate` per second. Returns a list of (arrival, prompt_len, out_len)."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append((t, prompt_len, out_len))
    return out


def run_engine(eng: Engine, reqs, mode: str = "mixed"):
    """Simulate one engine with continuous batching. reqs: list of (ready_time, prompt_len, out_len).

    mode "mixed": prefill chunks and decode tokens share each step (colocated, chunked prefill).
    mode "prefill": prefill only. A request is done when its prompt is done (its KV is ready).
    mode "decode": the KV of each request is already here. Each step makes one token per request.
    Returns, for each request, (first_token_time, finish_time).
    """
    order = sorted(range(len(reqs)), key=lambda i: reqs[i][0])
    waiting = collections.deque()
    running = {}  # id -> [context tokens, tokens left to make]
    prefill_left = {}
    first, finish = [None] * len(reqs), [None] * len(reqs)
    t, nxt, used, cap = 0.0, 0, 0, eng.kv_capacity
    while nxt < len(order) or waiting or running:
        while nxt < len(order) and reqs[order[nxt]][0] <= t:
            waiting.append(order[nxt])
            nxt += 1
        if not waiting and not running:
            t = reqs[order[nxt]][0]
            continue
        n_dec = len(running) if mode != "prefill" else 0
        kv_read = sum(c for c, _ in running.values()) if mode != "prefill" else 0
        chunks = []
        if mode != "decode":
            room = eng.budget - n_dec
            for i in waiting:
                if room <= 0:
                    break
                if i not in prefill_left:
                    need = reqs[i][1] + (reqs[i][2] if mode == "mixed" else 0)
                    if used + need > cap:
                        break
                    used += need
                    prefill_left[i] = reqs[i][1]
                take = min(room, prefill_left[i])
                chunks.append((i, take))
                room -= take
        else:
            while waiting and used + reqs[waiting[0]][1] + reqs[waiting[0]][2] <= cap:
                i = waiting.popleft()
                used += reqs[i][1] + reqs[i][2]
                running[i] = [reqs[i][1], reqs[i][2]]
            n_dec = len(running)
            kv_read = sum(c for c, _ in running.values())
            if not running:
                t = reqs[order[nxt]][0] if nxt < len(order) else t
                continue
        n_pre = sum(c for _, c in chunks)
        t += eng.step_time(n_dec + n_pre, kv_read)
        if mode != "prefill":
            for i in list(running):
                c, left = running[i]
                if first[i] is None:
                    first[i] = t
                left -= 1
                if left == 0:
                    finish[i] = t
                    used -= reqs[i][1] + reqs[i][2]
                    del running[i]
                else:
                    running[i] = [c + 1, left]
        for i, c in chunks:
            prefill_left[i] -= c
            if prefill_left[i] == 0:
                del prefill_left[i]
                waiting.remove(i)
                if mode == "prefill":
                    first[i] = finish[i] = t
                    used -= reqs[i][1]
                else:  # the last chunk also samples the first token
                    first[i] = t
                    if reqs[i][2] == 1:
                        finish[i] = t
                        used -= reqs[i][1] + reqs[i][2]
                    else:
                        running[i] = [reqs[i][1] + 1, reqs[i][2] - 1]
    return first, finish


def serve(
    config: str, trace, eng: Engine, link_bw: float = 5e9 / 8, link_alpha: float = 1e-3
):
    """Simulate a trace on one of the configurations. Returns (ttft, tpot) lists in seconds and the GPU count.

    "colocated": 1 GPU, prefill and decode share each step.
    "2 replicas": 2 GPUs, random routing, each GPU colocated.
    "disagg 1P1D": 1 prefill GPU, 1 decode GPU. The KV of each request crosses a link
                   (one transfer at a time, alpha + bytes / bandwidth).
    """
    arrive = [a for a, _, _ in trace]
    if config == "colocated":
        first, finish = run_engine(eng, trace, "mixed")
        gpus = 1
    elif config == "2 replicas":
        first, finish = [None] * len(trace), [None] * len(trace)
        pick = random.Random(7)  # random routing: each replica sees a Poisson stream
        side = [pick.randrange(2) for _ in trace]
        for r in range(2):
            ids = [i for i in range(len(trace)) if side[i] == r]
            f, e = run_engine(eng, [trace[i] for i in ids], "mixed")
            for k, i in enumerate(ids):
                first[i], finish[i] = f[k], e[k]
        gpus = 2
    elif config == "disagg 1P1D":
        done, _ = run_engine(eng, [(a, p, 1) for a, p, _ in trace], "prefill")
        link_free, ready = 0.0, []
        for i in sorted(range(len(trace)), key=lambda i: done[i]):
            start = max(done[i], link_free)
            link_free = (
                start + link_alpha + trace[i][1] * eng.llm.kv_per_token / link_bw
            )
            ready.append((i, link_free))
        ready.sort()
        first, finish = run_engine(
            eng, [(t, trace[i][1], trace[i][2]) for i, t in ready], "decode"
        )
        gpus = 2
    else:
        raise ValueError(config)
    ttft = [first[i] - arrive[i] for i in range(len(trace))]
    tpot = [(finish[i] - first[i]) / max(1, trace[i][2] - 1) for i in range(len(trace))]
    return ttft, tpot, gpus


def bench_metrics(starts, token_times, ttft_slo=None, tpot_slo=None):
    """The metrics of `vllm bench serve` from client-side times (seconds).

    starts[i] is the send time of request i, token_times[i] the arrival time of each output token.
    TTFT = first token - start. TPOT = (last token - first token) / (n - 1), and 0 for n = 1 (as in
    vllm/benchmarks/serve.py). ITL = the gaps between tokens, pooled over all requests.
    Goodput = requests that meet every given SLO, divided by the duration (first start to last token).
    """
    ttft = [t[0] - s for s, t in zip(starts, token_times)]
    tpot = [(t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 0.0 for t in token_times]
    itl = [b - a for t in token_times for a, b in zip(t[:-1], t[1:])]
    dur = max(t[-1] for t in token_times) - min(starts)
    good = sum(
        1
        for a, b in zip(ttft, tpot)
        if (ttft_slo is None or a <= ttft_slo) and (tpot_slo is None or b <= tpot_slo)
    )
    pct = lambda v, q: (
        float(torch.quantile(torch.tensor(v, dtype=torch.float64), q))
        if v
        else float("nan")
    )
    return dict(
        ttft_p50=pct(ttft, 0.5),
        ttft_p99=pct(ttft, 0.99),
        tpot_mean=sum(tpot) / len(tpot),
        itl_p50=pct(itl, 0.5),
        itl_p99=pct(itl, 0.99),
        request_throughput=len(starts) / dur,
        request_goodput=good / dur,
    )


def slo_attainment(ttft, tpot, ttft_slo: float, tpot_slo: float) -> float:
    """The fraction of requests that meet BOTH SLOs (vllm bench serve --goodput counts the same)."""
    ok = sum(1 for a, b in zip(ttft, tpot) if a <= ttft_slo and b <= tpot_slo)
    return ok / len(ttft)


def max_goodput(
    config: str,
    rates,
    eng: Engine,
    ttft_slo: float,
    tpot_slo: float,
    target: float = 0.9,
    n: int = 300,
    prompt_len: int = 1024,
    out_len: int = 128,
    **kw,
):
    """DistServe goodput: the highest rate in `rates` with attainment >= target, divided by the GPU count."""
    best, rows = 0.0, []
    for r in rates:
        ttft, tpot, gpus = serve(
            config, poisson_trace(r, n, prompt_len, out_len, seed=1), eng, **kw
        )
        att = slo_attainment(ttft, tpot, ttft_slo, tpot_slo)
        rows.append(
            (r, att, sorted(ttft)[len(ttft) // 2], sorted(tpot)[len(tpot) // 2])
        )
        if att >= target:
            best = max(best, r / gpus)
    return best, rows


# ---------------------------------------------------------------------------
# TP, PP, and replicas on a link: a static cost model
# ---------------------------------------------------------------------------
def parallel_forward_time(
    llm: LLM,
    gpu: GPU,
    mode: str,
    n: int,
    n_tokens: int,
    kv_tokens: int,
    alpha: float,
    link_bw: float,
    mfu: float = 0.5,
    mbu: float = 0.8,
):
    """Latency and throughput of one forward pass of n_tokens tokens on n GPUs.

    mode "replicas": each GPU holds the full model (n copies). No communication.
    mode "tp": each GPU holds 1/n of each layer. Each layer does 2 ring all-reduces of
               n_tokens * d_model * 2 bytes (BF16) over the link. No overlap of compute and communication.
    mode "pp": each GPU holds L/n layers. The activations (n_tokens * d_model * 2 bytes) cross
               the link n-1 times. With n batches in flight, the pipeline finishes one batch per stage time.
    Returns dict(latency, throughput, comm) with throughput in tokens/s for the n GPUs together.
    """

    def roof(frac):
        flops = 2 * llm.params * n_tokens * frac
        nbytes = (llm.weight_bytes + kv_tokens * llm.kv_per_token) * frac
        return max(flops / (gpu.flops * mfu), nbytes / (gpu.mem_bw * mbu))

    act = n_tokens * llm.d_model * 2
    if mode == "replicas" or n == 1:
        t = roof(1.0)
        return dict(latency=t, throughput=n * n_tokens / t, comm=0.0)
    if mode == "tp":
        comm = 2 * llm.n_layer * ring_all_reduce_time(act, n, alpha, 1 / link_bw)
        t = roof(1 / n) + comm
        return dict(latency=t, throughput=n_tokens / t, comm=comm)
    if mode == "pp":
        stage, hop = roof(1 / n), alpha + act / link_bw
        latency = n * stage + (n - 1) * hop
        return dict(
            latency=latency, throughput=n_tokens / max(stage, hop), comm=(n - 1) * hop
        )
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# The network of this machine (for the GPU lab)
# ---------------------------------------------------------------------------
def describe_network() -> dict:
    """What this machine reports about its network: interfaces, link speeds, RDMA devices, libfabric.

    On Linux it reads /sys/class/net/<if>/speed (Mb/s, often -1 in a VM) and lists
    /sys/class/infiniband (an EFA device shows up there with the efa driver). It also
    runs `fi_info -p efa` if that tool exists. Nothing is sent on the network.
    """
    import shutil
    from pathlib import Path

    info = {
        "platform": sys.platform,
        "interfaces": {},
        "rdma_devices": [],
        "efa_libfabric": None,
    }
    net = Path("/sys/class/net")
    if net.exists():
        for d in sorted(net.iterdir()):
            speed = None
            with contextlib.suppress(Exception):  # a virtual interface has no speed
                speed = int((d / "speed").read_text().strip())
            drv = d / "device" / "driver"
            info["interfaces"][d.name] = dict(
                speed_mbps=speed,
                driver=(
                    os.path.basename(os.path.realpath(drv)) if drv.exists() else None
                ),
            )
    ib = Path("/sys/class/infiniband")
    if ib.exists():
        info["rdma_devices"] = sorted(p.name for p in ib.iterdir())
    if shutil.which("fi_info"):
        r = subprocess.run(["fi_info", "-p", "efa"], capture_output=True, text=True)
        info["efa_libfabric"] = r.returncode == 0 and "provider: efa" in r.stdout
    return info


def nccl_bench_main() -> None:
    """Entry point for torchrun on GPU nodes: measure p2p and all-reduce with NCCL, save JSON on rank 0.

    Run on each node (1 GPU per node), with the private IP of node 0 as the master address:
        torchrun --nnodes 2 --nproc-per-node 1 --node-rank R --master-addr HEAD_IP \\
                 --master-port 29500 -m llmlab.collectives OUT.json
    """
    import json

    import torch.distributed as dist

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    sizes = [2**k for k in range(4, 31, 2)]
    res = bench_worker(
        rank, world, dict(sizes=sizes, device="cuda", reps=11, impl=None)
    )
    # Sustained test: the instance can burst above its baseline for a while. Measure for some time.
    x = torch.ones(2**26, device="cuda")  # 256 MiB
    t_end, trace = time.time() + float(os.environ.get("LLMLAB_SUSTAIN_S", "60")), []
    while True:
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dist.all_reduce(x)
        torch.cuda.synchronize()
        trace.append((time.time(), time.perf_counter() - t0))
        flag = torch.tensor([time.time() < t_end], device="cuda", dtype=torch.int32)
        dist.all_reduce(
            flag, op=dist.ReduceOp.MIN
        )  # all ranks stop at the same iteration
        if not flag.item():
            break
    res["sustained"] = dict(nbytes=x.numel() * 4, trace=trace)
    if rank == 0:
        with open(sys.argv[1], "w") as f:
            json.dump(dict(world_size=world, **res), f)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    nccl_bench_main()
