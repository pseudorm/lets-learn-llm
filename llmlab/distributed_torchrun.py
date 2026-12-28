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


def log(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


def bench(device):
    ws = dist.get_world_size()
    for mb in (1, 16, 128, 512):
        x = torch.ones(mb * 2**20 // 4, device=device)
        for _ in range(3):
            dist.all_reduce(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 10
        for _ in range(n):
            dist.all_reduce(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / n
        # bus bandwidth of a ring all-reduce: 2 (W - 1) / W bytes moved per byte of data
        busbw = mb * 2**20 * 2 * (ws - 1) / max(ws, 1) / t / 1e9
        log(f"all-reduce {mb:4d} MiB: {t * 1e3:8.2f} ms   bus bandwidth {busbw:6.2f} GB/s (world size {ws})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="ddp", choices=["ddp", "fsdp", "bench"])
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8, help="sequences per GPU per step")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--peak-tflops", type=float, default=362.0, help="dense BF16 peak of one GPU (L40S: 362)")
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, ws = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    if args.mode == "bench":
        bench(device)
        dist.destroy_process_group()
        return

    train, _, V = char_data()
    cfg = GPTConfig(vocab_size=V, block_size=args.seq, n_layer=args.layers,
                    n_head=max(1, args.width // 64), n_embd=args.width)
    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    N = matmul_params(model)
    if args.ckpt:
        # Each block recomputes its activations in the backward pass. GPT.forward calls
        # blk(x, cache=...), so the wrapper must accept that keyword.
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        model.blocks = torch.nn.ModuleList(checkpoint_wrapper(b) for b in model.blocks)
    if args.mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        net = DDP(model, device_ids=[local] if cuda else None)
    else:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh(device.type, (ws,))
        kw = dict(mesh=mesh)
        if cuda:
            kw["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if args.offload:
            kw["offload_policy"] = CPUOffloadPolicy()
        for blk in model.blocks:
            fully_shard(blk, **kw)
        fully_shard(model, **kw)
        net = model
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(rank)
    use_amp = cuda and args.mode == "ddp"

    def loss_fn(x, y):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return net(x, y)[1]

    tokens = args.batch * args.seq
    flops_per_step = 3 * tokens * (2 * N + 2 * args.width * V + 4 * args.layers * args.seq * args.width)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(args.steps):
        x, y = get_batch(train, args.seq, args.batch, device, g)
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
    t = sorted(times[3:])[len(times[3:]) // 2] if len(times) > 3 else times[-1]
    mfu = flops_per_step / t / (args.peak_tflops * 1e12) if cuda else float("nan")
    log(f"mode {args.mode}{' +offload' if args.offload else ''}{' +ckpt' if args.ckpt else ''}  world {ws}  "
        f"N = {N / 1e6:.1f}M  median step {t * 1e3:.1f} ms  tokens/s per GPU {tokens / t:,.0f}  MFU {mfu:.1%}")
    if cuda:
        log(f"peak GPU memory on rank 0: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
