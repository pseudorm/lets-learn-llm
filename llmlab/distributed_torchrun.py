"""Train llmlab.gpt.GPT with DDP or FSDP2 under torchrun (notebook 15, GPU cells).

One node, one GPU (the g6e.2xlarge runner):
    python -m torch.distributed.run --standalone --nproc-per-node 1 -m llmlab.distributed_torchrun --mode fsdp

Two nodes with one L40S each. Run the same command on both nodes, with
NODE_RANK=0 on the first node and NODE_RANK=1 on the second node:
    python -m torch.distributed.run --nnodes 2 --nproc-per-node 1 --node-rank $NODE_RANK \
        --rdzv-backend c10d --rdzv-endpoint $MASTER_ADDR:29500 --rdzv-id llmlab15 \
        -m llmlab.distributed_torchrun --mode ddp

On a machine without a GPU, the script uses gloo on the CPU (use a small --width).

Modes:
    ddp    torch DistributedDataParallel
    fsdp   FSDP2 (fully_shard on each block, then on the model). --offload adds CPUOffloadPolicy.
    bench  measure the all-reduce bus bandwidth for a few message sizes
Options: --ckpt wraps each block in activation checkpointing.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from llmlab.distributed import char_data, matmul_params
from llmlab.gpt import GPT, GPTConfig, get_batch


def log(*values):
    """Print on rank 0 only, so that each line appears once."""
    if dist.get_rank() == 0:
        print(*values, flush=True)


def _synchronize(device):
    # CUDA calls are asynchronous: wait for them before the clock is read.
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench(device):
    world_size = dist.get_world_size()
    warmup_calls, timed_calls = 3, 10
    for size_mib in (1, 16, 128, 512):
        message_bytes = size_mib * 2**20
        x = torch.ones(message_bytes // 4, device=device)  # float32: 4 bytes each
        for _ in range(warmup_calls):
            dist.all_reduce(x)
        _synchronize(device)
        t0 = time.perf_counter()
        for _ in range(timed_calls):
            dist.all_reduce(x)
        _synchronize(device)
        seconds = (time.perf_counter() - t0) / timed_calls
        # bus bandwidth of a ring all-reduce: 2 (W - 1) / W bytes moved per byte of data
        ring_factor = 2 * (world_size - 1) / max(world_size, 1)
        bus_bandwidth = message_bytes * ring_factor / seconds / 1e9
        log(
            f"all-reduce {size_mib:4d} MiB: {seconds * 1e3:8.2f} ms   "
            f"bus bandwidth {bus_bandwidth:6.2f} GB/s (world size {world_size})"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="ddp", choices=["ddp", "fsdp", "bench"])
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument(
        "--batch", type=int, default=8, help="sequences per GPU per step"
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--ckpt", action="store_true")
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=362.0,
        help="dense BF16 peak of one GPU (L40S: 362)",
    )
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))  # set by torchrun
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if args.mode == "bench":
        bench(device)
        dist.destroy_process_group()
        return

    train, _, V = char_data()
    cfg = GPTConfig(
        vocab_size=V,
        block_size=args.seq,
        n_layer=args.layers,
        n_head=max(1, args.width // 64),
        n_embd=args.width,
    )
    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    N = matmul_params(model)
    if args.ckpt:
        # Each block recomputes its activations in the backward pass. GPT.forward calls
        # blk(x, cache=...), so the wrapper must accept that keyword.
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            checkpoint_wrapper,
        )

        model.blocks = torch.nn.ModuleList(
            checkpoint_wrapper(block) for block in model.blocks
        )
    if args.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        net = DDP(model, device_ids=[local_rank] if cuda else None)
    else:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import (
            CPUOffloadPolicy,
            MixedPrecisionPolicy,
            fully_shard,
        )

        mesh = init_device_mesh(device.type, (world_size,))
        shard_options = dict(mesh=mesh)
        if cuda:
            shard_options["mp_policy"] = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            )
        if args.offload:
            shard_options["offload_policy"] = CPUOffloadPolicy()
        for block in model.blocks:
            fully_shard(block, **shard_options)
        fully_shard(model, **shard_options)
        net = model
    opt = torch.optim.AdamW(
        net.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1
    )
    gen = torch.Generator().manual_seed(rank)  # a different batch on each rank
    use_amp = cuda and args.mode == "ddp"

    def loss_fn(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return net(x, y)[1]

    tokens = args.batch * args.seq
    # The FLOPs of exercise 1: block weights, output layer, attention scores.
    forward_flops_per_token = (
        2 * N + 2 * args.width * V + 4 * args.layers * args.seq * args.width
    )
    flops_per_step = 3 * tokens * forward_flops_per_token
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(args.steps):
        x, y = get_batch(train, args.seq, args.batch, device, gen)
        t0 = time.perf_counter()
        loss = loss_fn(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if step % 10 == 0 or step == args.steps - 1:
            log(f"step {step:4d}  loss {loss.item():.3f}  {times[-1] * 1e3:7.1f} ms")
    if len(times) > 3:
        timed = sorted(times[3:])  # the first steps include warmup work
        step_time = timed[len(timed) // 2]
    else:
        step_time = times[-1]
    if cuda:
        mfu = flops_per_step / step_time / (args.peak_tflops * 1e12)
    else:
        mfu = float("nan")
    options = (" +offload" if args.offload else "") + (" +ckpt" if args.ckpt else "")
    log(
        f"mode {args.mode}{options}  world {world_size}  N = {N / 1e6:.1f}M  "
        f"median step {step_time * 1e3:.1f} ms  "
        f"tokens/s per GPU {tokens / step_time:,.0f}  MFU {mfu:.1%}"
    )
    if cuda:
        log(
            f"peak GPU memory on rank 0: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
