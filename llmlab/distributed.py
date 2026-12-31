"""Scaling laws and distributed training: the reference code of notebook 15.

The notebook exercises build the same functions. The parts:

* FLOP counts: ``gpt_forward_flops``, ``matmul_params``, ``measure_flops``.
* Chinchilla fits: ``chinchilla_loss``, ``lse_log_loss``, ``huber_objective``,
  ``fit_chinchilla``, ``compute_optimal``, ``load_chinchilla_points``,
  ``train_sweep``.
* Data-constrained scaling (Muennighoff et al. 2023): ``effective_data``,
  ``repeat_experiment``.
* muP (Yang et al. 2022, Table 8): ``NgramMLP``, ``sp_setup``, ``mup_setup``,
  ``mlp_lr_sweep``.
* Real multi-process code on the ``gloo`` backend: ``launch`` runs a function
  in N processes. The function can come from a notebook cell: ``launch`` sends
  it with cloudpickle, so it does not have to be in a file.
* DDP, ZeRO-1, FSDP2, Megatron tensor parallelism, sequence parallelism,
  1F1B pipelines, and ring attention (context parallelism).
* Memory: ``zero_model_state_bytes`` (ZeRO, Section 5) and
  ``saved_tensor_bytes`` (activation checkpointing).

``llmlab/distributed_torchrun.py`` is a script for ``torchrun``. It runs the
same ideas on GPUs (NCCL) or on the CPU (gloo).
"""

from __future__ import annotations

import copy
import itertools
import math
import os
import socket
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 1. FLOPs
# ----------------------------------------------------------------------------
def matmul_params(model) -> int:
    """Number of weights in the matrix multiplies of the blocks of llmlab.gpt.GPT (Kaplan's N)."""
    total = 0
    for name, param in model.named_parameters():
        if name.startswith("blocks.") and param.ndim == 2:
            total += param.numel()
    return total


def gpt_forward_flops(cfg, B: int, T: int) -> int:
    """Forward FLOPs of llmlab.gpt.GPT on a (B, T) batch, as torch's FlopCounterMode counts them.

    Each block: 12 d^2 matmul weights (qkv 3d^2, proj d^2, fc 4d^2, proj 4d^2),
    2 FLOPs per weight per token. Attention: QK^T and AV, each 2 T d FLOPs per
    token and layer (the full T x T square, the counter does not halve it for
    the causal mask). The tied output layer: 2 d V per token.
    """
    d, L, V = cfg.n_embd, cfg.n_layer, cfg.vocab_size
    per_token = 2 * 12 * L * d * d + 2 * d * V + 4 * L * T * d
    return B * T * per_token


def measure_flops(fn) -> int:
    """Run fn() under torch.utils.flop_counter.FlopCounterMode and return the total FLOPs."""
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()


# ----------------------------------------------------------------------------
# 2. Chinchilla scaling-law fits (Hoffmann et al. 2022, Section 3.3 and D.2)
# ----------------------------------------------------------------------------
HOFFMANN = dict(A=406.4, B=410.7, E=1.69, alpha=0.34, beta=0.28)  # Eq. (10)
HOFFMANN_PRECISE = dict(
    A=406.4, B=410.7, E=1.6934, alpha=0.3392, beta=0.2849
)  # Besiroglu et al., Eq. (4)
EPOCH = dict(
    A=482.01, B=2085.43, E=1.8172, alpha=0.3478, beta=0.3658
)  # Besiroglu et al., Eq. (3)
EPOCH_CSV_URL = (
    "https://raw.githubusercontent.com/epoch-research/analyzing-chinchilla/"
    "main/data/svg_extracted_data.csv"
)
# Starting points for L-BFGS: (a, b, e, alpha, beta) with A = e^a, B = e^b, E = e^e.
DEFAULT_GRID = (
    [0.0, 10.0, 20.0],
    [0.0, 10.0, 20.0],
    [-1.0, 0.0, 0.5],
    [0.25, 0.5, 1.0],
    [0.25, 0.5, 1.0],
)


def chinchilla_loss(N, D, p: dict):
    """L(N, D) = E + A / N^alpha + B / D^beta."""
    return (
        p["E"]
        + p["A"] / np.asarray(N, float) ** p["alpha"]
        + p["B"] / np.asarray(D, float) ** p["beta"]
    )


def lse_log_loss(theta, N, D):
    """log L(N, D) with theta = (a, b, e, alpha, beta), as a log-sum-exp (Hoffmann et al., Eq. 3)."""
    a, b, e, alpha, beta = theta
    log_N = np.log(np.asarray(N, float))
    log_D = np.log(np.asarray(D, float))
    terms = np.stack([a - alpha * log_N, b - beta * log_D, np.full_like(log_N, e)])
    largest = terms.max(0)  # subtract it so that exp() cannot overflow
    return largest + np.log(np.exp(terms - largest).sum(0))


def huber(r, delta: float):
    """The Huber loss of each residual: r^2 / 2 near 0, delta (|r| - delta / 2) far from 0."""
    size = np.abs(r)
    quadratic = 0.5 * size**2
    linear = delta * (size - 0.5 * delta)
    return np.where(size <= delta, quadratic, linear)


def huber_objective(theta, N, D, L, delta: float = 1e-3) -> float:
    """Sum of the Huber losses of log(predicted loss) - log(measured loss)."""
    return float(huber(lse_log_loss(theta, N, D) - np.log(L), delta).sum())


def theta_to_params(theta) -> dict:
    a, b, e, alpha, beta = theta
    return dict(
        A=math.exp(a),
        B=math.exp(b),
        E=math.exp(e),
        alpha=float(alpha),
        beta=float(beta),
    )


def fit_chinchilla(
    N, D, L, objective=huber_objective, grid=DEFAULT_GRID, delta: float = 1e-3
):
    """Fit (A, B, E, alpha, beta) with L-BFGS from each point of a grid. Returns (params, objective value)."""
    from scipy.optimize import minimize

    N = np.asarray(N, float)
    D = np.asarray(D, float)
    L = np.asarray(L, float)
    best = None
    for start in itertools.product(*grid):
        result = minimize(
            objective, np.array(start), args=(N, D, L, delta), method="L-BFGS-B"
        )
        if best is None or result.fun < best.fun:
            best = result
    return theta_to_params(best.x), float(best.fun)


def compute_optimal(C, p: dict):
    """N_opt and D_opt for a FLOP budget C with C = 6 N D (Hoffmann et al., Eq. 4)."""
    exponent_sum = p["alpha"] + p["beta"]
    G = (p["alpha"] * p["A"] / (p["beta"] * p["B"])) ** (1 / exponent_sum)
    n_exponent = p["beta"] / exponent_sum
    d_exponent = p["alpha"] / exponent_sum
    return G * (C / 6) ** n_exponent, (C / 6) ** d_exponent / G


def load_chinchilla_points(drop_outliers: int = 5):
    """The 245 runs of Hoffmann et al. Figure 4, digitized by Besiroglu et al. (2024).

    Returns (N, D, L). D = C / (6 N). With drop_outliers=5, the five runs with the
    fewest tokens per parameter are removed, as in Besiroglu et al., Section 2.
    """
    import csv

    from .data import download

    path = download(EPOCH_CSV_URL, "15_chinchilla_svg_extracted_data.csv")
    rows = list(csv.DictReader(path.open()))
    N = np.array([float(row["Model Size"]) for row in rows])
    C = np.array([float(row["Training FLOP"]) for row in rows])
    L = np.array([float(row["loss"]) for row in rows])
    D = C / (6 * N)
    keep = np.argsort(D / N)[drop_outliers:]
    keep.sort()
    return N[keep], D[keep], L[keep]


# ----------------------------------------------------------------------------
# Small character GPT runs for the sweeps
# ----------------------------------------------------------------------------
_CHAR = {}


def char_data():
    """Tiny Shakespeare as character ids: (train, val, vocab_size). The split is 90% / 10%."""
    if not _CHAR:
        from .data import tiny_shakespeare
        from .gpt import CharTokenizer

        text = tiny_shakespeare()
        tokenizer = CharTokenizer(text)
        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        n_train = int(0.9 * len(data))
        _CHAR.update(train=data[:n_train], val=data[n_train:], V=tokenizer.vocab_size)
    return _CHAR["train"], _CHAR["val"], _CHAR["V"]


def _gpt(width: int, n_layer: int, T: int, V: int):
    from .gpt import GPT, GPTConfig

    return GPT(
        GPTConfig(
            vocab_size=V,
            block_size=T,
            n_layer=n_layer,
            n_head=max(1, width // 32),
            n_embd=width,
        )
    )


def _step(model, opt, data, T, B, gen, lr):
    from .gpt import get_batch

    for group in opt.param_groups:
        group["lr"] = lr
    x, y = get_batch(data, T, B, generator=gen)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def train_sweep(
    widths,
    eval_steps,
    n_layer: int = 2,
    T: int = 64,
    B: int = 16,
    lr: float = 3e-3,
    warmup: int = 32,
    cooldown: float = 0.2,
    seed: int = 0,
    verbose: bool = True,
):
    """Train one GPT per width. For each value S in eval_steps, branch a cooldown run of S steps.

    The schedule is warmup-stable-decay (Hägele et al. 2024, Section 5): one run
    at a constant lr, and at 0.8 S a copy that decays the lr linearly to 0 by step S.
    Thus one run per width gives the final loss of len(eval_steps) training lengths.
    Returns a list of dicts: width, N (matmul weights), D (tokens), steps, loss (validation).
    """
    from .gpt import estimate_loss

    train, val, V = char_data()
    results = []
    for width in widths:
        torch.manual_seed(seed)
        model = _gpt(width, n_layer, T, V)
        N = matmul_params(model)
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
        )
        gen = torch.Generator().manual_seed(seed)
        step = 0
        for total_steps in sorted(eval_steps):
            cooldown_start = int((1 - cooldown) * total_steps)
            while step < cooldown_start:
                step += 1
                warmup_factor = min(1.0, step / warmup)
                _step(model, opt, train, T, B, gen, lr * warmup_factor)
            # One deepcopy of the pair, so that the copied optimizer updates the
            # parameters of the copied model.
            branch_model, branch_opt = copy.deepcopy((model, opt))
            branch_gen = torch.Generator()
            branch_gen.set_state(gen.get_state())
            cooldown_steps = total_steps - cooldown_start
            for i in range(cooldown_steps):
                decay = 1 - (i + 1) / cooldown_steps
                _step(branch_model, branch_opt, train, T, B, branch_gen, lr * decay)
            val_loss = estimate_loss(branch_model, val, T, batch_size=32, iters=10)
            results.append(
                dict(
                    width=width,
                    N=N,
                    D=total_steps * B * T,
                    steps=total_steps,
                    loss=val_loss,
                )
            )
            del branch_model, branch_opt
        if verbose:
            losses = [f"{r['loss']:.3f}" for r in results if r["width"] == width]
            print(f"width {width:4d}  N = {N:8,d}  losses " + " ".join(losses))
    return results


# ----------------------------------------------------------------------------
# 3. Data-constrained scaling (Muennighoff et al. 2023, Section 3.1 and Appendix A)
# ----------------------------------------------------------------------------
R_STAR_D, R_STAR_N = 15.387756, 5.309743


def effective_data(U, R, r_star: float = R_STAR_D):
    """D' = U + U R* (1 - exp(-R / R*)): U unique tokens, R repetitions (epochs - 1). Eq. (5)."""
    return U + U * r_star * (1 - np.exp(-np.asarray(R, float) / r_star))


def repeat_experiment(
    epochs,
    width: int = 64,
    n_layer: int = 2,
    steps: int = 960,
    T: int = 64,
    B: int = 16,
    lr: float = 3e-3,
    pieces: int = 64,
    seed: int = 0,
    verbose: bool = True,
):
    """Train with the same number of tokens D, but only D / epochs unique tokens.

    The unique tokens are `pieces` equal parts, spread over the training text, so
    that each subset has the same mix of plays. The batches are random windows,
    so "epochs" is the mean number of times that the model sees each unique token.
    Returns a list of dicts.
    """
    from .gpt import estimate_loss

    train, val, V = char_data()
    D = steps * B * T
    segment_len = len(train) // pieces
    results = []
    for num_epochs in epochs:
        U = D // num_epochs
        piece_len = U // pieces
        # Each piece needs T + 1 more tokens, so that a window that starts at
        # its last unique token is complete.
        window_len = piece_len + T + 1
        if window_len > segment_len:
            raise ValueError(
                f"{D:,} tokens is more than the training text: use fewer steps"
            )
        subset = torch.cat(
            [
                train[i * segment_len : i * segment_len + window_len]
                for i in range(pieces)
            ]
        )
        torch.manual_seed(seed)
        model = _gpt(width, n_layer, T, V)
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
        )
        gen = torch.Generator().manual_seed(seed)
        for step in range(1, steps + 1):
            # Constant lr, then a linear decay to 0 over the last 20% of the steps.
            in_cooldown = step >= 0.8 * steps
            decay = (steps - step) / (0.2 * steps) if in_cooldown else 1.0
            warmup_factor = min(1.0, step / 32)
            _step(model, opt, subset, T, B, gen, lr * warmup_factor * decay)
        result = dict(
            epochs=num_epochs,
            unique=U,
            D=D,
            train=estimate_loss(model, subset, T, 32, 10),
            val=estimate_loss(model, val, T, 32, 10),
        )
        results.append(result)
        if verbose:
            print(
                f"{num_epochs:3d} epochs  unique tokens {U:9,d}  "
                f"train loss {result['train']:.3f}  val loss {result['val']:.3f}"
            )
    return results


# ----------------------------------------------------------------------------
# 4. muP on an n-gram MLP (Yang et al. 2022, Table 8)
# ----------------------------------------------------------------------------
class NgramMLP(nn.Module):
    """Predict the next character from the K characters before it (one-hot input).

    input weight l1: (K V -> width), hidden weights l2, l3: (width -> width),
    output weight out: (width -> V). The output is multiplied by out_mult.
    The default initialization is the standard parametrization (SP).
    """

    def __init__(self, width: int, K: int = 4, V: int = 65):
        super().__init__()
        self.width, self.K, self.V = width, K, V
        self.l1 = nn.Linear(K * V, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, width)
        self.out = nn.Linear(width, V)
        self.out_mult = 1.0
        for lin in (self.l1, self.l2, self.l3, self.out):
            nn.init.normal_(lin.weight, std=1 / math.sqrt(lin.in_features))
            nn.init.zeros_(lin.bias)

    def hidden(self):
        return [self.l2.weight, self.l3.weight]

    def forward(self, x):
        h = F.relu(self.l1(x))
        h = F.relu(self.l2(h))
        h = F.relu(self.l3(h))
        return self.out(h) * self.out_mult


def sp_setup(model: NgramMLP, lr: float, base_width: int = 64):
    """Standard parametrization: one Adam learning rate for all parameters."""
    return [{"params": list(model.parameters()), "lr": lr}]


def mup_setup(model: NgramMLP, lr: float, base_width: int = 64):
    """muP for Adam in the form of Table 8 of Tensor Programs V. Returns Adam param groups.

    * Output weight: zero init (Appendix D.2), multiplier base_width / width, lr unchanged.
    * Hidden weights: init variance 1 / fan_in (unchanged), lr * base_width / width.
    * Input weight and all biases: unchanged.
    At width == base_width, muP and SP differ only in the zero output init.
    """
    r = base_width / model.width
    nn.init.zeros_(model.out.weight)
    model.out_mult = r
    hidden = model.hidden()
    hidden_ids = {id(param) for param in hidden}
    others = [param for param in model.parameters() if id(param) not in hidden_ids]
    return [{"params": hidden, "lr": lr * r}, {"params": others, "lr": lr}]


def ngram_batch(gen, B: int = 256, K: int = 4, split: str = "train"):
    train, val, V = char_data()
    data = train if split == "train" else val
    starts = torch.randint(0, len(data) - K - 1, (B,), generator=gen)
    context = torch.stack([data[starts + offset] for offset in range(K)], 1)  # (B, K)
    inputs = F.one_hot(context, V).float().view(B, -1)  # (B, K V)
    return inputs, data[starts + K]


def mlp_run(
    width: int, lr: float, setup, steps: int = 300, base_width: int = 64, seed: int = 0
) -> float:
    """Train one NgramMLP with Adam and return the validation loss."""
    torch.manual_seed(seed)
    model = NgramMLP(width)
    opt = torch.optim.Adam(setup(model, lr, base_width))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = ngram_batch(gen)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        x, y = ngram_batch(torch.Generator().manual_seed(1), 4096, split="val")
        return F.cross_entropy(model(x), y).item()


def mlp_lr_sweep(widths, lrs, setup, steps: int = 300, base_width: int = 64):
    """Validation loss for each (width, lr). Returns an array of shape (len(widths), len(lrs))."""
    losses = np.zeros((len(widths), len(lrs)))
    for row, width in enumerate(widths):
        for column, lr in enumerate(lrs):
            losses[row, column] = mlp_run(width, lr, setup, steps, base_width)
    return losses


def parabola_argmin(log2_lrs, losses) -> float:
    """The log2 lr at the minimum of a parabola through the best point and its two neighbors."""
    best = int(np.argmin(losses))
    center = int(np.clip(best, 1, len(losses) - 2))  # keep both neighbors in range
    window = slice(center - 1, center + 2)
    curvature, slope, _ = np.polyfit(log2_lrs[window], losses[window], 2)
    if curvature <= 0:  # no minimum: use the best grid point
        return float(log2_lrs[best])
    return float(-slope / (2 * curvature))


# ----------------------------------------------------------------------------
# 5. Run a function in N processes (gloo)
# ----------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))  # port 0: the OS picks a free port
        return sock.getsockname()[1]


def _entry(rank, world_size, port, payload, queue):
    # The spawned process imports this function by its name: keep the name.
    import cloudpickle

    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        fn, args = cloudpickle.loads(payload)
        result = ("ok", fn(rank, world_size, *args))
    except Exception:
        result = ("error", traceback.format_exc())
    try:
        queue.put((rank, cloudpickle.dumps(result)))
    finally:
        dist.destroy_process_group()


def launch(fn, world_size: int, *args, timeout: float = 600):
    """Run fn(rank, world_size, *args) in world_size processes with a gloo process group.

    fn can be defined in a notebook cell: cloudpickle sends it (and the
    functions and classes that it uses) to each process by value. Returns the
    list of the return values, in rank order.
    """
    import cloudpickle
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    payload = cloudpickle.dumps((fn, args))
    port = free_port()
    processes = [
        ctx.Process(target=_entry, args=(rank, world_size, port, payload, queue))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    results, errors = {}, []
    try:
        for _ in range(world_size):
            rank, blob = queue.get(timeout=timeout)
            status, value = cloudpickle.loads(blob)
            if status == "ok":
                results[rank] = value
            else:
                errors.append(f"rank {rank}:\n{value}")
    finally:
        for process in processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
    if errors:
        raise RuntimeError("a worker failed\n" + "\n".join(errors))
    return [results[rank] for rank in range(world_size)]


# ----------------------------------------------------------------------------
# 6. Data parallelism: DDP and ZeRO
# ----------------------------------------------------------------------------
def allreduce_gradients(model: nn.Module, world_size: int) -> None:
    """DDP by hand: replace each gradient with its mean over all ranks."""
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= world_size


def zero_model_state_bytes(psi: float, nd: int, stage: int, k: int = 12) -> float:
    """Bytes of model states per device with mixed-precision Adam (ZeRO, Section 3.1 and 5).

    2 psi (bf16/fp16 parameters) + 2 psi (gradients) + k psi (fp32 parameters,
    momentum, variance). Stage 1 shards the k psi, stage 2 also the gradients,
    stage 3 also the parameters, over nd devices. Stage 0 is plain DDP.
    """
    param_bytes = 2 * psi
    grad_bytes = 2 * psi
    optimizer_bytes = k * psi
    if stage >= 1:
        optimizer_bytes /= nd
    if stage >= 2:
        grad_bytes /= nd
    if stage >= 3:
        param_bytes /= nd
    return param_bytes + grad_bytes + optimizer_bytes


class ZeRO1Adam:
    """ZeRO stage 1: each rank keeps the Adam state for 1 / world_size of the parameters.

    The parameters are seen as one flat vector, padded to a multiple of
    world_size. Rank r owns the slice [r * S, (r + 1) * S). step():
    1. reduce-scatter the flat gradients: each rank gets the SUM of its slice,
    2. divide by world_size (the mean, as in DDP),
    3. one Adam step on the owned slice only,
    4. all-gather the updated slices, and copy them into the model parameters.
    """

    def __init__(self, params, lr: float, rank: int, world_size: int, **adam_kw):
        from torch.nn.utils import parameters_to_vector

        self.params = list(params)
        self.rank, self.world = rank, world_size
        flat = parameters_to_vector(self.params).detach()
        self.n = flat.numel()
        self.S = math.ceil(self.n / world_size)
        flat = F.pad(flat, (0, self.S * world_size - self.n))
        self.shard = (
            flat[rank * self.S : (rank + 1) * self.S].clone().requires_grad_(True)
        )
        self.opt = torch.optim.Adam([self.shard], lr=lr, **adam_kw)

    def zero_grad(self):
        for param in self.params:
            param.grad = None

    @torch.no_grad()
    def step(self):
        from torch.nn.utils import vector_to_parameters

        padded_len = self.S * self.world
        flat_grad = torch.cat([param.grad.reshape(-1) for param in self.params])
        flat_grad = F.pad(flat_grad, (0, padded_len - self.n))
        grad_shard = torch.empty(self.S)
        dist.reduce_scatter_tensor(grad_shard, flat_grad, op=dist.ReduceOp.SUM)
        self.shard.grad = grad_shard / self.world
        self.opt.step()
        flat_params = torch.empty(padded_len)
        dist.all_gather_into_tensor(flat_params, self.shard.detach())
        vector_to_parameters(flat_params[: self.n], self.params)

    def state_numel(self) -> int:
        state = self.opt.state[self.shard]
        return sum(value.numel() for key, value in state.items() if key != "step")


def make_mlp(
    d_in: int = 8, d_hidden: int = 32, d_out: int = 4, seed: int = 0
) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(d_in, d_hidden),
        nn.Tanh(),
        nn.Linear(d_hidden, d_hidden),
        nn.Tanh(),
        nn.Linear(d_hidden, d_out),
    )


def train_single(model, X, Y, steps: int, make_opt):
    """Full-batch training in one process (the reference for the parallel versions)."""
    opt = make_opt(model.parameters())
    for _ in range(steps):
        loss = F.mse_loss(model(X), Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


def fsdp2_worker(rank, world_size, state, X, Y, steps, lr):
    """FSDP2 (torch.distributed.fsdp.fully_shard) on a CPU mesh: train, then gather the full parameters."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    mesh = init_device_mesh("cpu", (world_size,))
    model = make_mlp()
    model.load_state_dict(state)
    for layer in model:
        if isinstance(layer, nn.Linear):
            fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, y = X.chunk(world_size)[rank], Y.chunk(world_size)[rank]
    for _ in range(steps):
        loss = F.mse_loss(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    local_numel = sum(param.to_local().numel() for param in model.parameters())
    full = [param.full_tensor().detach().clone() for param in model.parameters()]
    return dict(local_numel=local_numel, full=full, kind=type(model[0].weight).__name__)


# ----------------------------------------------------------------------------
# 7. Tensor parallelism (Megatron-LM, Section 3) and sequence parallelism
# ----------------------------------------------------------------------------
class CopyToTP(torch.autograd.Function):
    """f: identity in the forward pass, all-reduce (sum) of the gradient in the backward pass."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        dist.all_reduce(grad)
        return grad


class ReduceFromTP(torch.autograd.Function):
    """g: all-reduce (sum) in the forward pass, identity in the backward pass."""

    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


def tp_mlp(x, w1, b1, w2, b2):
    """y = gelu(x W1^T + b1) W2^T + b2 with W1 split by rows (column-parallel) and W2 by columns (row-parallel).

    w1: (h / t, d), b1: (h / t,), w2: (d, h / t), b2: (d,) full. x: (..., d) on every rank.
    """
    x = CopyToTP.apply(x)
    h = F.gelu(x @ w1.T + b1)
    return ReduceFromTP.apply(h @ w2.T) + b2


class GatherSeq(torch.autograd.Function):
    """g of sequence parallelism: all-gather along dim 0 forward, reduce-scatter backward."""

    @staticmethod
    def forward(ctx, x):
        world_size = dist.get_world_size()
        gathered = torch.empty((x.shape[0] * world_size, *x.shape[1:]), dtype=x.dtype)
        dist.all_gather_into_tensor(gathered, x.contiguous())
        return gathered

    @staticmethod
    def backward(ctx, grad):
        world_size = dist.get_world_size()
        shard_shape = (grad.shape[0] // world_size, *grad.shape[1:])
        grad_shard = torch.empty(shard_shape, dtype=grad.dtype)
        dist.reduce_scatter_tensor(grad_shard, grad.contiguous())
        return grad_shard


class ScatterSeq(torch.autograd.Function):
    """g-bar of sequence parallelism: reduce-scatter along dim 0 forward, all-gather backward."""

    @staticmethod
    def forward(ctx, x):
        return GatherSeq.backward(None, x)

    @staticmethod
    def backward(ctx, grad):
        return GatherSeq.forward(None, grad)


class GatherLinear(torch.autograd.Function):
    """all-gather(x_shard) @ w^T, saving only the shard (Korthikanti et al. 2022, Section 4.2.2).

    Forward: all-gather the (T / t, d) shards into (T, d), then multiply.
    Backward: all-gather the shard again (instead of storing (T, d)), compute the
    weight gradient, and reduce-scatter the input gradient back to (T / t, d).
    """

    @staticmethod
    def forward(ctx, x_shard, w):
        ctx.save_for_backward(x_shard, w)
        return GatherSeq.forward(None, x_shard) @ w.T

    @staticmethod
    def backward(ctx, grad):
        x_shard, w = ctx.saved_tensors
        x_full = GatherSeq.forward(None, x_shard)  # (T, d), gathered again
        grad_w = grad.T @ x_full
        grad_x_shard = GatherSeq.backward(None, grad @ w)  # (T / t, d)
        return grad_x_shard, grad_w


def tp_block(x, ln_w, ln_b, w1, b1, w2, b2):
    """x + MLP(LayerNorm(x)) with tensor parallelism only. x: (T, d), the full input on every rank."""
    h = F.layer_norm(x, x.shape[-1:], ln_w, ln_b)
    h = F.gelu(CopyToTP.apply(h) @ w1.T + b1)
    return x + ReduceFromTP.apply(h @ w2.T) + b2


def sp_block(x_shard, ln_w, ln_b, w1, b1, w2, b2):
    """The same block with sequence parallelism: the LayerNorm and the residual work on a sequence shard.

    x_shard: (T / t, d), the rows of this rank. g = GatherLinear (all-gather in,
    reduce-scatter of the gradient), g-bar = ScatterSeq (reduce-scatter out).
    """
    h = F.layer_norm(x_shard, x_shard.shape[-1:], ln_w, ln_b)  # (T / t, d)
    h = F.gelu(GatherLinear.apply(h, w1) + b1)  # (T, h / t)
    y = ScatterSeq.apply(h @ w2.T)  # (T / t, d): sum over ranks, rows of this rank
    return x_shard + y + b2


# ----------------------------------------------------------------------------
# 8. Pipeline schedules (GPipe and 1F1B) and a real pipeline on gloo
# ----------------------------------------------------------------------------
def gpipe_schedule(p: int, m: int, s: int):
    """GPipe: all forwards, then all backwards (in reverse order)."""
    return [("F", i) for i in range(m)] + [("B", i) for i in reversed(range(m))]


def one_f_one_b(p: int, m: int, s: int):
    """1F1B (PipeDream-Flush): p - s - 1 warmup forwards, then one forward and one backward, then the rest."""
    warm = min(p - s - 1, m)
    ops = [("F", i) for i in range(warm)]
    f, b = warm, 0
    while f < m:
        ops.append(("F", f))
        f += 1
        ops.append(("B", b))
        b += 1
    ops += [("B", i) for i in range(b, m)]
    return ops


def simulate_pipeline(schedule_fn, p: int, m: int, tf: float = 1.0, tb: float = 2.0):
    """Event simulation: each stage runs its ops in order, as soon as the inputs exist.

    F(s, i) needs F(s-1, i). B(s, i) needs F(s, i) and B(s+1, i). Messages take no time.
    Returns dict(time, bubble, peak) where peak[s] is the largest number of
    microbatches with a forward but no backward yet on stage s.
    """
    schedules = [list(schedule_fn(p, m, s)) for s in range(p)]
    expected_ops = sorted([("F", i) for i in range(m)] + [("B", i) for i in range(m)])
    for s, ops in enumerate(schedules):
        if sorted(ops) != expected_ops:
            raise ValueError(
                f"stage {s}: each microbatch needs exactly one F and one B"
            )
    finish_time = {}  # (op, stage, microbatch) -> the time when the op ends
    clock = [0.0] * p
    next_op = [0] * p  # the index of the next op of each stage
    in_flight = [0] * p
    peak = [0] * p
    while any(next_op[s] < len(schedules[s]) for s in range(p)):
        progress = False
        for s in range(p):
            if next_op[s] >= len(schedules[s]):
                continue
            op, i = schedules[s][next_op[s]]
            if op == "F":
                needs = [("F", s - 1, i)] if s > 0 else []
            else:
                needs = [("F", s, i)]
                if s < p - 1:
                    needs.append(("B", s + 1, i))
            if not all(need in finish_time for need in needs):
                continue
            start = max([clock[s]] + [finish_time[need] for need in needs])
            clock[s] = start + (tf if op == "F" else tb)
            finish_time[(op, s, i)] = clock[s]
            in_flight[s] += 1 if op == "F" else -1
            peak[s] = max(peak[s], in_flight[s])
            next_op[s] += 1
            progress = True
        if not progress:
            raise RuntimeError("deadlock: no stage can run its next op")
    total = max(clock)
    ideal = m * (tf + tb)
    return dict(time=total, bubble=(total - ideal) / ideal, peak=peak)


def make_stage(d: int, seed: int):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(d, d), nn.Tanh())


def pipeline_worker(rank, world_size, d, xs, ys, schedule_fn):
    """Run one pipeline stage with real send/recv. Returns the stage gradients, losses, and peak in-flight count.

    Activations go forward with tag i, gradients go backward with tag 100000 + i.
    Sends are non-blocking (isend), receives block. The loss is the sum of the
    microbatch MSE losses divided by m, so the gradients equal a full-batch run.
    """
    stage = make_stage(d, seed=rank)
    m = len(xs)
    microbatch_size = xs[0].shape[0]
    is_first = rank == 0
    is_last = rank == world_size - 1
    grad_tag = 100000  # gradient messages use tags grad_tag + i
    inputs, outputs, losses = {}, {}, []
    # Keep each tensor with its send handle, so that the tensor stays alive
    # until the send is complete.
    pending_sends = []
    peak = 0
    for op, i in schedule_fn(world_size, m, rank):
        if op == "F":
            if is_first:
                x = xs[i]
            else:
                x = torch.empty(microbatch_size, d)
                dist.recv(x, src=rank - 1, tag=i)
                x.requires_grad_(True)
            y = stage(x)
            inputs[i] = x
            if is_last:
                loss = F.mse_loss(y, ys[i]) / m
                losses.append(loss.item())
                outputs[i] = loss
            else:
                activation = y.detach()
                handle = dist.isend(activation, dst=rank + 1, tag=i)
                pending_sends.append((activation, handle))
                outputs[i] = y
            peak = max(peak, len(outputs))
        else:
            if is_last:
                outputs[i].backward()
            else:
                grad_output = torch.empty(microbatch_size, d)
                dist.recv(grad_output, src=rank + 1, tag=grad_tag + i)
                outputs[i].backward(grad_output)
            if not is_first:
                grad_input = inputs[i].grad.detach()
                handle = dist.isend(grad_input, dst=rank - 1, tag=grad_tag + i)
                pending_sends.append((grad_input, handle))
            del inputs[i], outputs[i]
    for _, handle in pending_sends:
        handle.wait()
    grads = [param.grad.clone() for param in stage.parameters()]
    return dict(grads=grads, losses=losses, peak=peak)


# ----------------------------------------------------------------------------
# 9. Context parallelism: ring attention (Liu et al. 2023)
# ----------------------------------------------------------------------------
def ring_attention_worker(rank, world_size, q, k, v):
    """Causal attention for the query block of this rank. The key/value blocks travel around a ring.

    q, k, v: (T / P, d_k), the block of this rank. Each step uses one key/value
    block with the online softmax (running max, running sum), then sends the
    block to rank + 1 and receives the next one from rank - 1.
    """
    block_len, d_k = q.shape
    scale = d_k**-0.5
    output = torch.zeros_like(q)  # the unnormalized sum of p @ V
    running_max = torch.full((block_len, 1), float("-inf"))
    running_sum = torch.zeros(block_len, 1)
    causal_mask = torch.ones(block_len, block_len, dtype=torch.bool).triu(1)
    kv = torch.stack([k, v])  # one tensor, so that one message sends both
    for step in range(world_size):
        owner = (rank - step) % world_size  # the rank that owned this block first
        if owner <= rank:  # causal: blocks of later positions are skipped
            keys, values = kv[0], kv[1]
            scores = (q @ keys.T) * scale
            if owner == rank:
                scores = scores.masked_fill(causal_mask, float("-inf"))
            new_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
            weights = torch.exp(scores - new_max)
            correction = torch.exp(running_max - new_max)  # rescale the old sums
            running_sum = running_sum * correction + weights.sum(-1, keepdim=True)
            output = output * correction + weights @ values
            running_max = new_max
        if step < world_size - 1:
            next_kv = torch.empty_like(kv)
            handle = dist.isend(kv.contiguous(), dst=(rank + 1) % world_size)
            dist.recv(next_kv, src=(rank - 1) % world_size)
            handle.wait()
            kv = next_kv
    return output / running_sum


# ----------------------------------------------------------------------------
# 10. Activation checkpointing
# ----------------------------------------------------------------------------
def saved_tensor_bytes(fn, exclude=()) -> tuple[float, torch.Tensor]:
    """Run loss = fn(), record the tensors that autograd saves for the backward pass, then backward.

    Returns (bytes of the distinct saved storages, loss). Tensors whose storage
    is in `exclude` (for example the parameters) are not counted.
    """
    skip = {tensor.untyped_storage().data_ptr() for tensor in exclude}
    saved_bytes = {}  # storage address -> bytes, so that a shared storage counts once

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in skip:
            saved_bytes[storage.data_ptr()] = storage.nbytes()
        return tensor

    def unpack(tensor):
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = fn()
    loss.backward()
    return float(sum(saved_bytes.values())), loss.detach()


def checkpointed_gpt_loss(model, x, y):
    """The loss of llmlab.gpt.GPT with torch.utils.checkpoint around each block."""
    from torch.utils.checkpoint import checkpoint

    T = x.shape[1]
    positions = torch.arange(T, device=x.device)
    h = model.drop(model.wte(x) + model.wpe(positions))
    for block in model.blocks:
        h = checkpoint(block, h, use_reentrant=False)
    logits = model.lm_head(model.ln_f(h))
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
