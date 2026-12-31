"""Reusable training parts from notebook 03 (Train a small GPT).

Later notebooks import these parts, so you can start them without notebook 03.

Parts
-----
* Data: ``write_shards`` saves a 1-D token array as ``.npy`` shards.
  ``ShardedLoader`` reads them in order and gives ``(x, y)`` batches. Its
  ``state_dict`` lets a run resume at the exact token where it stopped.
* Optimizers: ``AdamW`` (from scratch, the same math as ``torch.optim.AdamW``)
  and ``Muon`` (momentum + Newton-Schulz orthogonalization, for 2-D hidden
  matrices). ``muon_param_groups`` splits a model into Muon and AdamW parts.
  ``TrainConfig.matrix_lr`` sets a separate peak lr for the 2-D hidden matrices.
* Schedules: ``cosine_lr`` (linear warmup + cosine decay) and ``wsd_lr``
  (warmup, stable, decay).
* ``clip_grad_norm``: global L2-norm clipping, the same as
  ``torch.nn.utils.clip_grad_norm_``.
* Checkpoints: ``save_checkpoint`` / ``load_checkpoint`` store the model,
  the optimizers, the step, the loader position, and all RNG states.
* ``train``: a small training loop with gradient accumulation, clipping,
  a schedule, optional bf16 autocast, and periodic validation.

Example::

    from llmlab.gpt import GPT, GPTConfig
    from llmlab.train import ShardedLoader, TrainConfig, train
    model = GPT(GPTConfig(vocab_size=1024, block_size=64))
    loader = ShardedLoader(sorted(Path("data/shards").glob("train_*.npy")), B=32, T=64)
    hist = train(model, loader, TrainConfig(steps=500, lr=3e-3))
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Data: token shards
# ----------------------------------------------------------------------------
def write_shards(
    ids, out_dir, prefix: str, shard_size: int = 100_000, dtype=np.uint16
) -> list[Path]:
    """Save a 1-D sequence of token ids as shards ``{prefix}_{k:04d}.npy``. Returns the paths.

    uint16 holds ids below 65536 (GPT-2 has 50257), so each token takes 2 bytes.
    """
    ids = np.asarray(ids)
    assert ids.max() < np.iinfo(dtype).max, "token ids do not fit in the dtype"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for shard_index, start in enumerate(range(0, len(ids), shard_size)):
        path = out_dir / f"{prefix}_{shard_index:04d}.npy"
        np.save(path, ids[start : start + shard_size].astype(dtype))
        paths.append(path)
    return paths


class ShardedLoader:
    """Read token shards in order and return (x, y) batches of shape (B, T).

    Each batch takes B*T + 1 consecutive tokens of the current shard. x is the
    first B*T tokens and y is the same tokens shifted by one. When the shard has
    fewer than B*T + 1 tokens left, the loader goes to the next shard. After the
    last shard it starts again at the first shard and adds 1 to ``epoch``.
    The state (shard, pos, epoch) is enough to resume exactly.
    """

    def __init__(self, paths: Sequence, B: int, T: int, device="cpu"):
        self.paths = [Path(p) for p in paths]
        assert self.paths, "no shards"
        self.B = B
        self.T = T
        self.device = device
        self.shard = 0  # index of the current shard
        self.pos = 0  # index of the next unread token in the current shard
        self.epoch = 0
        self._tokens = self._load(0)

    def _load(self, shard_index):
        array = np.load(self.paths[shard_index])
        assert (
            len(array) >= self.B * self.T + 1
        ), f"shard {self.paths[shard_index].name} is smaller than one batch"
        return torch.from_numpy(array.astype(np.int64))

    def next_batch(self):
        B, T = self.B, self.T
        window = B * T + 1  # one extra token, so that each input has a target
        if self.pos + window > len(self._tokens):
            self.shard += 1
            if self.shard == len(self.paths):
                self.shard = 0
                self.epoch += 1
            self._tokens = self._load(self.shard)
            self.pos = 0
        tokens = self._tokens[self.pos : self.pos + window]
        # Move by B*T, not B*T + 1: the last target is the first input of the next batch.
        self.pos += B * T
        x = tokens[:-1].view(B, T)
        y = tokens[1:].view(B, T)
        return x.to(self.device), y.to(self.device)

    def state_dict(self):
        return {"shard": self.shard, "pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, state):
        self.shard = state["shard"]
        self.pos = state["pos"]
        self.epoch = state["epoch"]
        self._tokens = self._load(self.shard)


# ----------------------------------------------------------------------------
# Learning-rate schedules (return the learning rate at a step, 0-based)
# ----------------------------------------------------------------------------
def cosine_lr(
    step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0
) -> float:
    """Linear warmup from 0 to max_lr over `warmup` steps, then cosine decay to min_lr at step `total`."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def wsd_lr(
    step: int,
    max_lr: float,
    warmup: int,
    total: int,
    decay_frac: float = 0.2,
    min_lr: float = 0.0,
    shape: str = "linear",
) -> float:
    """Warmup-Stable-Decay (MiniCPM, Hu et al. 2024, §4.2).

    Linear warmup, then a constant max_lr, then a decay to min_lr in the last
    `decay_frac` of the steps. shape is "linear" or "sqrt" (1 - sqrt, Hägele et al. 2024).
    """
    if step < warmup:
        return max_lr * (step + 1) / warmup
    decay_start = total - round(decay_frac * total)
    if step < decay_start:
        return max_lr
    if step >= total:
        return min_lr
    progress = (step - decay_start) / max(1, total - decay_start)  # 0 -> 1 in the decay
    remaining = 1 - progress if shape == "linear" else 1 - math.sqrt(progress)
    return min_lr + (max_lr - min_lr) * remaining


# ----------------------------------------------------------------------------
# Gradient clipping
# ----------------------------------------------------------------------------
@torch.no_grad()
def clip_grad_norm(
    params: Iterable[torch.Tensor], max_norm: float, eps: float = 1e-6
) -> torch.Tensor:
    """Scale all gradients by min(1, max_norm / (total_norm + eps)). Returns the norm before clipping."""
    grads = [p.grad for p in params if p.grad is not None]
    # The global norm is the norm of the vector of the per-tensor norms.
    per_tensor_norms = torch.stack([torch.linalg.vector_norm(g) for g in grads])
    total_norm = torch.linalg.vector_norm(per_tensor_norms)
    scale = torch.clamp(max_norm / (total_norm + eps), max=1.0)
    for grad in grads:
        grad.mul_(scale)
    return total_norm


# ----------------------------------------------------------------------------
# AdamW from scratch
# ----------------------------------------------------------------------------
class AdamW(torch.optim.Optimizer):
    """Adam with decoupled weight decay (Loshchilov and Hutter, 2019, Algorithm 2).

    The update is the same as ``torch.optim.AdamW``:
        theta <- theta * (1 - lr * wd)
        m <- b1 m + (1 - b1) g ;  v <- b2 v + (1 - b2) g^2
        theta <- theta - lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)
    """

    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        super().__init__(
            params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        )

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m = state["m"]
                v = state["v"]
                g = p.grad
                p.mul_(1 - lr * weight_decay)  # decoupled decay
                m.lerp_(g, 1 - beta1)  # m = b1 m + (1 - b1) g
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)  # v = b2 v + (1 - b2) g^2
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return None


# ----------------------------------------------------------------------------
# Muon
# ----------------------------------------------------------------------------
NS_COEFFS = (3.4445, -4.7750, 2.0315)  # Keller Jordan's quintic coefficients


def newton_schulz(
    G: torch.Tensor,
    steps: int = 5,
    coeffs=NS_COEFFS,
    eps: float = 1e-7,
    dtype=torch.float32,
) -> torch.Tensor:
    """Approximate U V^T of G = U S V^T with the quintic Newton-Schulz iteration.

    X0 = G / ||G||_F, then X <- a X + b (X X^T) X + c (X X^T)^2 X. Each singular
    value s goes to p(s) = a s + b s^3 + c s^5, and U, V do not change.
    The iteration works on the wide orientation (rows <= columns), so X X^T is small.
    """
    a, b, c = coeffs
    X = G.to(dtype)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / X.norm().clamp_min(eps)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    if tall:
        X = X.T
    return X.to(G.dtype)


def muon_scale(shape, adjust: str = "match_rms_adamw") -> float:
    """Scale of the orthogonalized update for a weight of shape (A, B) = (out, in).

    "match_rms_adamw": 0.2 * sqrt(max(A, B)) (Liu et al. 2025, Moonlight §2.2). The
    update RMS is then about 0.2, like AdamW, so the AdamW lr and wd can be reused.
    "original": sqrt(max(1, A / B)) (Keller Jordan's implementation).
    """
    A, B = shape[:2]
    if adjust == "match_rms_adamw":
        return 0.2 * math.sqrt(max(A, B))
    if adjust == "original":
        return math.sqrt(max(1.0, A / B))
    return 1.0


class Muon(torch.optim.Optimizer):
    """Muon for 2-D weight matrices: SGD momentum, then Newton-Schulz, then a scaled step.

    The same update as ``torch.optim.Muon``:
        buf <- mu buf + (1 - mu) g
        u = (1 - mu) g + mu buf  if nesterov else buf
        O = newton_schulz(u)
        W <- W (1 - lr wd) - lr * muon_scale(W.shape) * O
    The NS iteration runs in ``ns_dtype`` (torch uses bfloat16, this default is float32).
    """

    def __init__(
        self,
        params,
        lr=0.02,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.0,
        ns_steps=5,
        adjust="match_rms_adamw",
        ns_dtype=torch.float32,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                nesterov=nesterov,
                weight_decay=weight_decay,
                ns_steps=ns_steps,
                adjust=adjust,
                ns_dtype=ns_dtype,
            ),
        )
        for group in self.param_groups:
            for p in group["params"]:
                assert (
                    p.ndim == 2
                ), f"Muon is for 2-D matrices, got shape {tuple(p.shape)}"

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buffer = state["momentum_buffer"]
                buffer.lerp_(p.grad, 1 - momentum)  # M = mu M + (1 - mu) G
                # Nesterov: (1 - mu) G + mu M, a look ahead along the momentum.
                update = p.grad.lerp(buffer, momentum) if group["nesterov"] else buffer
                orthogonal = newton_schulz(
                    update, group["ns_steps"], dtype=group["ns_dtype"]
                )
                scale = muon_scale(p.shape, group["adjust"])
                p.mul_(1 - lr * weight_decay)
                p.add_(orthogonal, alpha=-lr * scale)
        return None


def muon_param_groups(model: nn.Module, exclude=("lm_head",)):
    """Split the parameters: 2-D hidden matrices go to Muon, the rest to AdamW.

    Embeddings, the output head (a module whose name is in `exclude`, or the
    embedding when the head is tied to it), LayerNorm weights, and biases use
    AdamW. This is the recipe of Keller Jordan's Muon post and of Moonlight.
    Returns (muon_params, adamw_params). Each parameter appears once.
    """
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    }
    muon_params, adamw_params = [], []
    for name, p in model.named_parameters():  # shared (tied) parameters appear once
        is_head = any(part in exclude for part in name.split("."))
        is_embedding = id(p) in embedding_ids
        if p.ndim == 2 and not is_embedding and not is_head:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    return muon_params, adamw_params


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------
def rng_state():
    """The states of the torch, numpy, Python (and CUDA) random number generators."""
    state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    """Restore the states that rng_state returned."""
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, optimizers, step, loader=None, extra=None):
    """Save everything that a run needs to continue exactly: weights, optimizer
    states, step, loader position, and RNG states. Write to a temporary file, then
    rename, so that a crash during the write does not destroy the last checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizers": [optimizer.state_dict() for optimizer in optimizers],
        "step": step,
        "loader": loader.state_dict() if loader is not None else None,
        "rng": rng_state(),
        "extra": extra or {},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)  # atomic on POSIX file systems


def load_checkpoint(path, model, optimizers, loader=None):
    """Restore what save_checkpoint stored. Returns the step to continue from."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    for optimizer, optimizer_state in zip(optimizers, checkpoint["optimizers"]):
        optimizer.load_state_dict(optimizer_state)
    if loader is not None and checkpoint["loader"] is not None:
        loader.load_state_dict(checkpoint["loader"])
    set_rng_state(checkpoint["rng"])  # last, so that nothing uses the RNG after it
    return checkpoint["step"]


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------
@dataclass
class TrainConfig:
    steps: int = 500
    lr: float = 3e-3  # peak lr of AdamW (all parameters, or the non-matrix ones)
    min_lr_frac: float = 0.1  # min_lr = min_lr_frac * lr
    warmup: int = 50
    schedule: str = "cosine"  # "cosine", "wsd", or "constant"
    decay_frac: float = 0.2  # WSD only
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0  # 0 = no clipping
    accum: int = 1  # micro-batches per optimizer step
    # The optimizer of the 2-D hidden matrices: "adamw" or "muon".
    optimizer: str = "adamw"
    # The peak lr of the 2-D hidden matrices. None = the same as lr.
    matrix_lr: float | None = None
    muon_lr: float | None = None  # old name of matrix_lr (kept for compatibility)
    autocast_dtype: torch.dtype | None = None  # torch.bfloat16 for bf16 autocast
    eval_every: int = 100
    eval_iters: int = 20
    log_every: int = 0  # 0 = print only at eval steps
    seed: int = 0


def make_optimizers(model, cfg: TrainConfig):
    """Make the optimizers for a model.

    The 2-D hidden matrices (see muon_param_groups) use ``cfg.optimizer``
    ("adamw" or "muon") at the peak lr ``cfg.matrix_lr``. The other parameters
    (embeddings, tied head, LayerNorm weights, biases) always use AdamW at
    ``cfg.lr``. If ``cfg.optimizer == "adamw"`` and no matrix_lr is set, one AdamW
    holds all parameters.

    Weight decay goes only to parameters with ndim >= 2 (matrices and embeddings),
    as in GPT-2 / nanoGPT. LayerNorm weights and biases have no decay.
    """

    def decay_groups(params):
        decayed = [p for p in params if p.ndim >= 2]
        not_decayed = [p for p in params if p.ndim < 2]
        groups = []
        if decayed:
            groups.append({"params": decayed, "weight_decay": cfg.weight_decay})
        if not_decayed:
            groups.append({"params": not_decayed, "weight_decay": 0.0})
        return groups

    matrix_lr = cfg.matrix_lr or cfg.muon_lr
    if cfg.optimizer == "adamw" and matrix_lr is None:
        params = list(dict.fromkeys(model.parameters()))  # tied weights once
        return [AdamW(decay_groups(params), lr=cfg.lr, betas=cfg.betas)]
    matrix_lr = matrix_lr or cfg.lr
    matrix_params, other_params = muon_param_groups(model)
    if cfg.optimizer == "muon":
        matrix_optimizer = Muon(
            matrix_params, lr=matrix_lr, weight_decay=cfg.weight_decay
        )
    elif cfg.optimizer == "adamw":
        matrix_optimizer = AdamW(
            decay_groups(matrix_params), lr=matrix_lr, betas=cfg.betas
        )
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    other_optimizer = AdamW(decay_groups(other_params), lr=cfg.lr, betas=cfg.betas)
    return [matrix_optimizer, other_optimizer]


def lr_multiplier(step: int, cfg: TrainConfig) -> float:
    """The schedule value at `step`, as a fraction of the peak lr."""
    if cfg.schedule == "constant":
        if not cfg.warmup:
            return 1.0
        return min(1.0, (step + 1) / cfg.warmup)
    if cfg.schedule == "cosine":
        return cosine_lr(step, 1.0, cfg.warmup, cfg.steps, min_lr=cfg.min_lr_frac)
    return wsd_lr(
        step,
        1.0,
        cfg.warmup,
        cfg.steps,
        min_lr=cfg.min_lr_frac,
        decay_frac=cfg.decay_frac,
    )


def _device_of(loader) -> torch.device:
    """The device of a loader, as a torch.device (the loader can hold a string)."""
    return torch.device(loader.device)


@torch.no_grad()
def evaluate(
    model, loader: ShardedLoader, iters: int = 20, autocast_dtype=None
) -> float:
    """Mean loss over `iters` batches. The loader state is saved and restored."""
    loader_state = loader.state_dict()
    loader.load_state_dict({"shard": 0, "pos": 0, "epoch": 0})
    was_training = model.training
    model.eval()
    device_type = _device_of(loader).type
    total_loss = 0.0
    for _ in range(iters):
        x, y = loader.next_batch()
        with torch.autocast(
            device_type, dtype=autocast_dtype, enabled=autocast_dtype is not None
        ):
            _, loss = model(x, y)
        total_loss += loss.item()
    model.train(was_training)
    loader.load_state_dict(loader_state)
    return total_loss / iters


def train(
    model,
    loader: ShardedLoader,
    cfg: TrainConfig,
    val_loader: ShardedLoader | None = None,
    optimizers=None,
    start_step: int = 0,
    stop_step: int | None = None,
    ckpt_path=None,
    ckpt_every: int = 0,
    verbose: bool = True,
) -> dict:
    """Train with accumulation, clipping, a schedule, and optional autocast.

    Returns a history dict with the lists "step", "loss", "lr", "grad_norm",
    "val_step", "val_loss", "time". Pass `optimizers`, `start_step` and
    `stop_step` to continue a run (see load_checkpoint).
    """
    optimizers = optimizers or make_optimizers(model, cfg)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])  # the peak lr of the group
    stop_step = cfg.steps if stop_step is None else stop_step
    device_type = _device_of(loader).type
    use_autocast = cfg.autocast_dtype is not None
    max_norm = cfg.grad_clip if cfg.grad_clip > 0 else float("inf")
    params = list(dict.fromkeys(model.parameters()))  # tied weights once
    history_keys = ("step", "loss", "lr", "grad_norm", "val_step", "val_loss", "time")
    history = {key: [] for key in history_keys}
    model.train()
    start_time = time.time()
    for step in range(start_step, stop_step):
        lr_scale = lr_multiplier(step, cfg)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * lr_scale
        step_loss = 0.0
        for _ in range(cfg.accum):
            x, y = loader.next_batch()
            with torch.autocast(
                device_type, dtype=cfg.autocast_dtype, enabled=use_autocast
            ):
                _, loss = model(x, y)
            (loss / cfg.accum).backward()  # .grad adds up the micro-batches
            step_loss += loss.item() / cfg.accum
        grad_norm = clip_grad_norm(params, max_norm).item()
        for optimizer in optimizers:
            optimizer.step()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        elapsed = time.time() - start_time
        history["step"].append(step)
        history["loss"].append(step_loss)
        history["lr"].append(lr_scale * cfg.lr)
        history["grad_norm"].append(grad_norm)
        history["time"].append(elapsed)

        is_last_step = step == cfg.steps - 1
        is_eval_step = cfg.eval_every and (
            (step + 1) % cfg.eval_every == 0 or is_last_step
        )
        is_log_step = cfg.log_every and (step + 1) % cfg.log_every == 0
        if val_loader is not None and is_eval_step:
            val_loss = evaluate(model, val_loader, cfg.eval_iters, cfg.autocast_dtype)
            history["val_step"].append(step)
            history["val_loss"].append(val_loss)
            if verbose:
                print(
                    f"step {step + 1:5d} | loss {step_loss:.3f} | val {val_loss:.3f} "
                    f"| lr {lr_scale * cfg.lr:.2e} | grad norm {grad_norm:.2f} "
                    f"| {elapsed:.0f}s"
                )
        elif verbose and is_log_step:
            print(
                f"step {step + 1:5d} | loss {step_loss:.3f} "
                f"| lr {lr_scale * cfg.lr:.2e} | {elapsed:.0f}s"
            )
        if ckpt_path is not None and ckpt_every and (step + 1) % ckpt_every == 0:
            save_checkpoint(
                ckpt_path, model, optimizers, step + 1, loader, {"cfg": asdict(cfg)}
            )
    return history


@torch.no_grad()
def eval_nll(model, tokens: torch.Tensor, T: int, batch: int = 64, device="cpu"):
    """Total NLL (nats) and the number of predicted tokens over a whole token stream.

    The stream is cut into non-overlapping windows of T + 1 tokens. Each window
    predicts T tokens. Use with llmlab.eval.perplexity and bits_per_byte.
    """
    was_training = model.training
    model.eval()
    num_windows = (len(tokens) - 1) // T
    total_nll, num_predicted = 0.0, 0
    for first_window in range(0, num_windows, batch):
        window_indices = torch.arange(
            first_window, min(num_windows, first_window + batch)
        )
        starts = window_indices * T
        x = torch.stack([tokens[start : start + T] for start in starts]).to(device)
        y = torch.stack([tokens[start + 1 : start + T + 1] for start in starts]).to(
            device
        )
        logits, _ = model(x)
        flat_logits = logits.reshape(-1, logits.size(-1)).float()
        nll = F.cross_entropy(flat_logits, y.reshape(-1), reduction="sum")
        total_nll += nll.item()
        num_predicted += y.numel()
    model.train(was_training)
    return total_nll, num_predicted
