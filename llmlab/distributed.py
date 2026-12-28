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
    return sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2)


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

    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


# ----------------------------------------------------------------------------
# 2. Chinchilla scaling-law fits (Hoffmann et al. 2022, Section 3.3 and D.2)
# ----------------------------------------------------------------------------
HOFFMANN = dict(A=406.4, B=410.7, E=1.69, alpha=0.34, beta=0.28)            # Eq. (10)
HOFFMANN_PRECISE = dict(A=406.4, B=410.7, E=1.6934, alpha=0.3392, beta=0.2849)  # Besiroglu et al., Eq. (4)
EPOCH = dict(A=482.01, B=2085.43, E=1.8172, alpha=0.3478, beta=0.3658)       # Besiroglu et al., Eq. (3)
EPOCH_CSV_URL = ("https://raw.githubusercontent.com/epoch-research/analyzing-chinchilla/"
                 "main/data/svg_extracted_data.csv")
# Starting points for L-BFGS: (a, b, e, alpha, beta) with A = e^a, B = e^b, E = e^e.
DEFAULT_GRID = ([0.0, 10.0, 20.0], [0.0, 10.0, 20.0], [-1.0, 0.0, 0.5], [0.25, 0.5, 1.0], [0.25, 0.5, 1.0])


def chinchilla_loss(N, D, p: dict):
    """L(N, D) = E + A / N^alpha + B / D^beta."""
    return p["E"] + p["A"] / np.asarray(N, float) ** p["alpha"] + p["B"] / np.asarray(D, float) ** p["beta"]


def lse_log_loss(theta, N, D):
    """log L(N, D) with theta = (a, b, e, alpha, beta), as a log-sum-exp (Hoffmann et al., Eq. 3)."""
    a, b, e, alpha, beta = theta
    logN, logD = np.log(np.asarray(N, float)), np.log(np.asarray(D, float))
    terms = np.stack([a - alpha * logN, b - beta * logD, np.full_like(logN, e)])
    m = terms.max(0)
    return m + np.log(np.exp(terms - m).sum(0))


def huber(r, delta: float):
    """The Huber loss of each residual: r^2 / 2 near 0, delta (|r| - delta / 2) far from 0."""
    r = np.abs(r)
    return np.where(r <= delta, 0.5 * r ** 2, delta * (r - 0.5 * delta))


def huber_objective(theta, N, D, L, delta: float = 1e-3) -> float:
    """Sum of the Huber losses of log(predicted loss) - log(measured loss)."""
    return float(huber(lse_log_loss(theta, N, D) - np.log(L), delta).sum())


def theta_to_params(theta) -> dict:
    a, b, e, alpha, beta = theta
    return dict(A=math.exp(a), B=math.exp(b), E=math.exp(e), alpha=float(alpha), beta=float(beta))


def fit_chinchilla(N, D, L, objective=huber_objective, grid=DEFAULT_GRID, delta: float = 1e-3):
    """Fit (A, B, E, alpha, beta) with L-BFGS from each point of a grid. Returns (params, objective value)."""
    from scipy.optimize import minimize

    N, D, L = (np.asarray(v, float) for v in (N, D, L))
    best = None
    for x0 in itertools.product(*grid):
        r = minimize(objective, np.array(x0), args=(N, D, L, delta), method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    return theta_to_params(best.x), float(best.fun)


def compute_optimal(C, p: dict):
    """N_opt and D_opt for a FLOP budget C with C = 6 N D (Hoffmann et al., Eq. 4)."""
    G = (p["alpha"] * p["A"] / (p["beta"] * p["B"])) ** (1 / (p["alpha"] + p["beta"]))
    a = p["beta"] / (p["alpha"] + p["beta"])
    b = p["alpha"] / (p["alpha"] + p["beta"])
    return G * (C / 6) ** a, (C / 6) ** b / G


def load_chinchilla_points(drop_outliers: int = 5):
    """The 245 runs of Hoffmann et al. Figure 4, digitized by Besiroglu et al. (2024).

    Returns (N, D, L). D = C / (6 N). With drop_outliers=5, the five runs with the
    fewest tokens per parameter are removed, as in Besiroglu et al., Section 2.
    """
    import csv

    from .data import download

    path = download(EPOCH_CSV_URL, "15_chinchilla_svg_extracted_data.csv")
    rows = list(csv.DictReader(path.open()))
    N = np.array([float(r["Model Size"]) for r in rows])
    C = np.array([float(r["Training FLOP"]) for r in rows])
    L = np.array([float(r["loss"]) for r in rows])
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
        tok = CharTokenizer(text)
        data = torch.tensor(tok.encode(text), dtype=torch.long)
        n = int(0.9 * len(data))
        _CHAR.update(train=data[:n], val=data[n:], V=tok.vocab_size)
    return _CHAR["train"], _CHAR["val"], _CHAR["V"]


def _gpt(width: int, n_layer: int, T: int, V: int):
    from .gpt import GPT, GPTConfig

    return GPT(GPTConfig(vocab_size=V, block_size=T, n_layer=n_layer, n_head=max(1, width // 32), n_embd=width))


def _step(model, opt, data, T, B, gen, lr):
    from .gpt import get_batch

    for g in opt.param_groups:
        g["lr"] = lr
    x, y = get_batch(data, T, B, generator=gen)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def train_sweep(widths, eval_steps, n_layer: int = 2, T: int = 64, B: int = 16, lr: float = 3e-3,
                warmup: int = 32, cooldown: float = 0.2, seed: int = 0, verbose: bool = True):
    """Train one GPT per width. For each value S in eval_steps, branch a cooldown run of S steps.

    The schedule is warmup-stable-decay (Hägele et al. 2024, Section 5): one run
    at a constant lr, and at 0.8 S a copy that decays the lr linearly to 0 by step S.
    Thus one run per width gives the final loss of len(eval_steps) training lengths.
    Returns a list of dicts: width, N (matmul weights), D (tokens), steps, loss (validation).
    """
    from .gpt import estimate_loss

    train, val, V = char_data()
    out = []
    for w in widths:
        torch.manual_seed(seed)
        model = _gpt(w, n_layer, T, V)
        N = matmul_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        gen = torch.Generator().manual_seed(seed)
        s = 0
        for S in sorted(eval_steps):
            start = int((1 - cooldown) * S)
            while s < start:
                s += 1
                _step(model, opt, train, T, B, gen, lr * min(1.0, s / warmup))
            m2, o2 = copy.deepcopy((model, opt))       # one deepcopy: o2 updates the parameters of m2
            g2 = torch.Generator()
            g2.set_state(gen.get_state())
            k = S - start
            for i in range(k):
                _step(m2, o2, train, T, B, g2, lr * (1 - (i + 1) / k))
            vl = estimate_loss(m2, val, T, batch_size=32, iters=10)
            out.append(dict(width=w, N=N, D=S * B * T, steps=S, loss=vl))
            del m2, o2
        if verbose:
            print(f"width {w:4d}  N = {N:8,d}  losses " + " ".join(f"{r['loss']:.3f}" for r in out if r["width"] == w))
    return out


# ----------------------------------------------------------------------------
# 3. Data-constrained scaling (Muennighoff et al. 2023, Section 3.1 and Appendix A)
# ----------------------------------------------------------------------------
R_STAR_D, R_STAR_N = 15.387756, 5.309743


def effective_data(U, R, r_star: float = R_STAR_D):
    """D' = U + U R* (1 - exp(-R / R*)): U unique tokens, R repetitions (epochs - 1). Eq. (5)."""
    return U + U * r_star * (1 - np.exp(-np.asarray(R, float) / r_star))


def repeat_experiment(epochs, width: int = 64, n_layer: int = 2, steps: int = 960, T: int = 64,
                      B: int = 16, lr: float = 3e-3, pieces: int = 64, seed: int = 0, verbose: bool = True):
    """Train with the same number of tokens D, but only D / epochs unique tokens.

    The unique tokens are `pieces` equal parts, spread over the training text, so
    that each subset has the same mix of plays. The batches are random windows,
    so "epochs" is the mean number of times that the model sees each unique token.
    Returns a list of dicts.
    """
    from .gpt import estimate_loss

    train, val, V = char_data()
    D = steps * B * T
    seg = len(train) // pieces
    out = []
    for ep in epochs:
        U = D // ep
        k = U // pieces
        if k + T + 1 > seg:
            raise ValueError(f"{D:,} tokens is more than the training text: use fewer steps")
        sub = torch.cat([train[i * seg:i * seg + k + T + 1] for i in range(pieces)])
        torch.manual_seed(seed)
        model = _gpt(width, n_layer, T, V)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        gen = torch.Generator().manual_seed(seed)
        for s in range(1, steps + 1):
            decay = 1.0 if s < 0.8 * steps else (steps - s) / (0.2 * steps)
            _step(model, opt, sub, T, B, gen, lr * min(1.0, s / 32) * decay)
        r = dict(epochs=ep, unique=U, D=D, train=estimate_loss(model, sub, T, 32, 10),
                 val=estimate_loss(model, val, T, 32, 10))
        out.append(r)
        if verbose:
            print(f"{ep:3d} epochs  unique tokens {U:9,d}  train loss {r['train']:.3f}  val loss {r['val']:.3f}")
    return out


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
        h = F.relu(self.l3(F.relu(self.l2(F.relu(self.l1(x))))))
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
    ids = {id(p) for p in hidden}
    others = [p for p in model.parameters() if id(p) not in ids]
    return [{"params": hidden, "lr": lr * r}, {"params": others, "lr": lr}]


_NGRAM = {}


def ngram_batch(gen, B: int = 256, K: int = 4, split: str = "train"):
    train, val, V = char_data()
    data = train if split == "train" else val
    ix = torch.randint(0, len(data) - K - 1, (B,), generator=gen)
    ctx = torch.stack([data[ix + k] for k in range(K)], 1)
    return F.one_hot(ctx, V).float().view(B, -1), data[ix + K]


def mlp_run(width: int, lr: float, setup, steps: int = 300, base_width: int = 64, seed: int = 0) -> float:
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
    return np.array([[mlp_run(w, lr, setup, steps, base_width) for lr in lrs] for w in widths])


def parabola_argmin(log2_lrs, losses) -> float:
    """The log2 lr at the minimum of a parabola through the best point and its two neighbors."""
    i = int(np.clip(np.argmin(losses), 1, len(losses) - 2))
    c = np.polyfit(log2_lrs[i - 1:i + 2], losses[i - 1:i + 2], 2)
    return float(-c[1] / (2 * c[0])) if c[0] > 0 else float(log2_lrs[np.argmin(losses)])


# ----------------------------------------------------------------------------
# 5. Run a function in N processes (gloo)
# ----------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, world_size, port, payload, queue):
    import cloudpickle

    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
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
    procs = [ctx.Process(target=_entry, args=(r, world_size, port, payload, queue)) for r in range(world_size)]
    for p in procs:
        p.start()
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
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
    if errors:
        raise RuntimeError("a worker failed\n" + "\n".join(errors))
    return [results[r] for r in range(world_size)]


# ----------------------------------------------------------------------------
# 6. Data parallelism: DDP and ZeRO
# ----------------------------------------------------------------------------
def allreduce_gradients(model: nn.Module, world_size: int) -> None:
    """DDP by hand: replace each gradient with its mean over all ranks."""
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world_size


def zero_model_state_bytes(psi: float, nd: int, stage: int, k: int = 12) -> float:
    """Bytes of model states per device with mixed-precision Adam (ZeRO, Section 3.1 and 5).

    2 psi (bf16/fp16 parameters) + 2 psi (gradients) + k psi (fp32 parameters,
    momentum, variance). Stage 1 shards the k psi, stage 2 also the gradients,
    stage 3 also the parameters, over nd devices. Stage 0 is plain DDP.
    """
    p, g, o = 2 * psi, 2 * psi, k * psi
    if stage >= 1:
        o /= nd
    if stage >= 2:
        g /= nd
    if stage >= 3:
        p /= nd
    return p + g + o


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
        self.shard = flat[rank * self.S:(rank + 1) * self.S].clone().requires_grad_(True)
        self.opt = torch.optim.Adam([self.shard], lr=lr, **adam_kw)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        from torch.nn.utils import vector_to_parameters

        g = torch.cat([p.grad.reshape(-1) for p in self.params])
        g = F.pad(g, (0, self.S * self.world - self.n))
        g_shard = torch.empty(self.S)
        dist.reduce_scatter_tensor(g_shard, g, op=dist.ReduceOp.SUM)
        self.shard.grad = g_shard / self.world
        self.opt.step()
        full = torch.empty(self.S * self.world)
        dist.all_gather_into_tensor(full, self.shard.detach())
        vector_to_parameters(full[:self.n], self.params)

    def state_numel(self) -> int:
        st = self.opt.state[self.shard]
        return sum(v.numel() for k, v in st.items() if k != "step")


def make_mlp(d_in: int = 8, d_hidden: int = 32, d_out: int = 4, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.Tanh(), nn.Linear(d_hidden, d_hidden), nn.Tanh(),
                         nn.Linear(d_hidden, d_out))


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
    local = sum(p.to_local().numel() for p in model.parameters())
    full = [p.full_tensor().detach().clone() for p in model.parameters()]
    return dict(local_numel=local, full=full, kind=type(model[0].weight).__name__)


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
        ws = dist.get_world_size()
        out = torch.empty((x.shape[0] * ws, *x.shape[1:]), dtype=x.dtype)
        dist.all_gather_into_tensor(out, x.contiguous())
        return out

    @staticmethod
    def backward(ctx, grad):
        ws = dist.get_world_size()
        out = torch.empty((grad.shape[0] // ws, *grad.shape[1:]), dtype=grad.dtype)
        dist.reduce_scatter_tensor(out, grad.contiguous())
        return out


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
        full = GatherSeq.forward(None, x_shard)
        grad_w = grad.T @ full
        return GatherSeq.backward(None, grad @ w), grad_w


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
    h = F.layer_norm(x_shard, x_shard.shape[-1:], ln_w, ln_b)    # (T / t, d)
    h = F.gelu(GatherLinear.apply(h, w1) + b1)                     # (T, h / t)
    y = ScatterSeq.apply(h @ w2.T)                                 # (T / t, d): sum over ranks, rows of this rank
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
    scheds = [list(schedule_fn(p, m, s)) for s in range(p)]
    for s, ops in enumerate(scheds):
        if sorted(ops) != sorted([("F", i) for i in range(m)] + [("B", i) for i in range(m)]):
            raise ValueError(f"stage {s}: each microbatch needs exactly one F and one B")
    done = {}
    clock = [0.0] * p
    pos = [0] * p
    inflight, peak = [0] * p, [0] * p
    while any(pos[s] < len(scheds[s]) for s in range(p)):
        progress = False
        for s in range(p):
            if pos[s] >= len(scheds[s]):
                continue
            op, i = scheds[s][pos[s]]
            if op == "F":
                deps = [("F", s - 1, i)] if s > 0 else []
            else:
                deps = [("F", s, i)] + ([("B", s + 1, i)] if s < p - 1 else [])
            if all(d in done for d in deps):
                start = max([clock[s]] + [done[d] for d in deps])
                clock[s] = start + (tf if op == "F" else tb)
                done[(op, s, i)] = clock[s]
                inflight[s] += 1 if op == "F" else -1
                peak[s] = max(peak[s], inflight[s])
                pos[s] += 1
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
    m, mb = len(xs), xs[0].shape[0]
    inputs, outputs, sends, losses = {}, {}, [], []
    peak = 0
    for op, i in schedule_fn(world_size, m, rank):
        if op == "F":
            if rank == 0:
                x = xs[i]
            else:
                x = torch.empty(mb, d)
                dist.recv(x, src=rank - 1, tag=i)
                x.requires_grad_(True)
            y = stage(x)
            inputs[i] = x
            if rank == world_size - 1:
                loss = F.mse_loss(y, ys[i]) / m
                losses.append(loss.item())
                outputs[i] = loss
            else:
                out = y.detach()
                sends.append((out, dist.isend(out, dst=rank + 1, tag=i)))
                outputs[i] = y
            peak = max(peak, len(outputs))
        else:
            if rank == world_size - 1:
                outputs[i].backward()
            else:
                g = torch.empty(mb, d)
                dist.recv(g, src=rank + 1, tag=100000 + i)
                outputs[i].backward(g)
            if rank > 0:
                gin = inputs[i].grad.detach()
                sends.append((gin, dist.isend(gin, dst=rank - 1, tag=100000 + i)))
            del inputs[i], outputs[i]
    for _, h in sends:
        h.wait()
    return dict(grads=[p.grad.clone() for p in stage.parameters()], losses=losses, peak=peak)


# ----------------------------------------------------------------------------
# 9. Context parallelism: ring attention (Liu et al. 2023)
# ----------------------------------------------------------------------------
def ring_attention_worker(rank, world_size, q, k, v):
    """Causal attention for the query block of this rank. The key/value blocks travel around a ring.

    q, k, v: (T / P, d_k), the block of this rank. Each step uses one key/value
    block with the online softmax (running max m, running sum l), then sends the
    block to rank + 1 and receives the next one from rank - 1.
    """
    n, dk = q.shape
    scale = dk ** -0.5
    o = torch.zeros_like(q)
    m = torch.full((n, 1), float("-inf"))
    l = torch.zeros(n, 1)
    kv = torch.stack([k, v])
    for step in range(world_size):
        src = (rank - step) % world_size                 # the rank that owned this block first
        if src <= rank:                                   # causal: blocks of later positions are skipped
            s = (q @ kv[0].T) * scale
            if src == rank:
                s = s.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            p = torch.exp(s - m_new)
            corr = torch.exp(m - m_new)
            l = l * corr + p.sum(-1, keepdim=True)
            o = o * corr + p @ kv[1]
            m = m_new
        if step < world_size - 1:
            nxt = torch.empty_like(kv)
            h = dist.isend(kv.contiguous(), dst=(rank + 1) % world_size)
            dist.recv(nxt, src=(rank - 1) % world_size)
            h.wait()
            kv = nxt
    return o / l


# ----------------------------------------------------------------------------
# 10. Activation checkpointing
# ----------------------------------------------------------------------------
def saved_tensor_bytes(fn, exclude=()) -> tuple[float, torch.Tensor]:
    """Run loss = fn(), record the tensors that autograd saves for the backward pass, then backward.

    Returns (bytes of the distinct saved storages, loss). Tensors whose storage
    is in `exclude` (for example the parameters) are not counted.
    """
    skip = {t.untyped_storage().data_ptr() for t in exclude}
    seen = {}

    def pack(t):
        st = t.untyped_storage()
        if st.data_ptr() not in skip:
            seen[st.data_ptr()] = st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = fn()
    loss.backward()
    return float(sum(seen.values())), loss.detach()


def checkpointed_gpt_loss(model, x, y):
    """The loss of llmlab.gpt.GPT with torch.utils.checkpoint around each block."""
    from torch.utils.checkpoint import checkpoint

    T = x.shape[1]
    h = model.drop(model.wte(x) + model.wpe(torch.arange(T, device=x.device)))
    for blk in model.blocks:
        h = checkpoint(blk, h, use_reentrant=False)
    logits = model.lm_head(model.ln_f(h))
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
