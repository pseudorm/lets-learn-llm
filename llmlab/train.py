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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Data: token shards
# ----------------------------------------------------------------------------
def write_shards(ids, out_dir, prefix: str, shard_size: int = 100_000, dtype=np.uint16) -> list[Path]:
    """Save a 1-D sequence of token ids as shards ``{prefix}_{k:04d}.npy``. Returns the paths.

    uint16 holds ids below 65536 (GPT-2 has 50257), so each token takes 2 bytes.
    """
    ids = np.asarray(ids)
    assert ids.max() < np.iinfo(dtype).max, "token ids do not fit in the dtype"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, start in enumerate(range(0, len(ids), shard_size)):
        p = out / f"{prefix}_{k:04d}.npy"
        np.save(p, ids[start:start + shard_size].astype(dtype))
        paths.append(p)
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
        self.B, self.T, self.device = B, T, device
        self.shard, self.pos, self.epoch = 0, 0, 0
        self._tokens = self._load(0)

    def _load(self, k):
        arr = np.load(self.paths[k])
        assert len(arr) >= self.B * self.T + 1, f"shard {self.paths[k].name} is smaller than one batch"
        return torch.from_numpy(arr.astype(np.int64))

    def next_batch(self):
        B, T = self.B, self.T
        if self.pos + B * T + 1 > len(self._tokens):
            self.shard += 1
            if self.shard == len(self.paths):
                self.shard, self.epoch = 0, self.epoch + 1
            self._tokens, self.pos = self._load(self.shard), 0
        buf = self._tokens[self.pos:self.pos + B * T + 1]
        self.pos += B * T
        x, y = buf[:-1].view(B, T), buf[1:].view(B, T)
        return x.to(self.device), y.to(self.device)

    def state_dict(self):
        return {"shard": self.shard, "pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, s):
        self.shard, self.pos, self.epoch = s["shard"], s["pos"], s["epoch"]
        self._tokens = self._load(self.shard)


# ----------------------------------------------------------------------------
# Learning-rate schedules (return the learning rate at a step, 0-based)
# ----------------------------------------------------------------------------
def cosine_lr(step: int, max_lr: float, warmup: int, total: int, min_lr: float = 0.0) -> float:
    """Linear warmup from 0 to max_lr over `warmup` steps, then cosine decay to min_lr at step `total`."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def wsd_lr(step: int, max_lr: float, warmup: int, total: int, decay_frac: float = 0.2,
           min_lr: float = 0.0, shape: str = "linear") -> float:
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
    p = (step - decay_start) / max(1, total - decay_start)       # 0 -> 1 in the decay phase
    f = 1 - p if shape == "linear" else 1 - math.sqrt(p)
    return min_lr + (max_lr - min_lr) * f


# ----------------------------------------------------------------------------
# Gradient clipping
# ----------------------------------------------------------------------------
@torch.no_grad()
def clip_grad_norm(params: Iterable[torch.Tensor], max_norm: float, eps: float = 1e-6) -> torch.Tensor:
    """Scale all gradients by min(1, max_norm / (total_norm + eps)). Returns the norm before clipping."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    coef = torch.clamp(max_norm / (total + eps), max=1.0)
    for g in grads:
        g.mul_(coef)
    return total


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

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                t, m, v, g = st["step"], st["m"], st["v"], p.grad
                p.mul_(1 - lr * wd)                                  # decoupled decay
                m.lerp_(g, 1 - b1)                                   # m = b1 m + (1 - b1) g
                v.mul_(b2).addcmul_(g, g, value=1 - b2)              # v = b2 v + (1 - b2) g^2
                m_hat = m / (1 - b1 ** t)
                v_hat = v / (1 - b2 ** t)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return None


# ----------------------------------------------------------------------------
# Muon
# ----------------------------------------------------------------------------
NS_COEFFS = (3.4445, -4.7750, 2.0315)      # Keller Jordan's quintic coefficients


def newton_schulz(G: torch.Tensor, steps: int = 5, coeffs=NS_COEFFS, eps: float = 1e-7,
                  dtype=torch.float32) -> torch.Tensor:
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

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0,
                 ns_steps=5, adjust="match_rms_adamw", ns_dtype=torch.float32):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps,
                                      adjust=adjust, ns_dtype=ns_dtype))
        for g in self.param_groups:
            for p in g["params"]:
                assert p.ndim == 2, f"Muon is for 2-D matrices, got shape {tuple(p.shape)}"

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                buf = st["momentum_buffer"]
                buf.lerp_(p.grad, 1 - mu)
                u = p.grad.lerp(buf, mu) if group["nesterov"] else buf
                O = newton_schulz(u, group["ns_steps"], dtype=group["ns_dtype"])
                p.mul_(1 - lr * wd)
                p.add_(O, alpha=-lr * muon_scale(p.shape, group["adjust"]))
        return None


def muon_param_groups(model: nn.Module, exclude=("lm_head",)):
    """Split the parameters: 2-D hidden matrices go to Muon, the rest to AdamW.

    Embeddings, the output head (a module whose name is in `exclude`, or the
    embedding when the head is tied to it), LayerNorm weights, and biases use
    AdamW. This is the recipe of Keller Jordan's Muon post and of Moonlight.
    Returns (muon_params, adamw_params). Each parameter appears once.
    """
    embed_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    muon, other = [], []
    for name, p in model.named_parameters():            # shared (tied) parameters appear once
        is_head = any(part in exclude for part in name.split("."))
        (muon if p.ndim == 2 and id(p) not in embed_ids and not is_head else other).append(p)
    return muon, other


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------
def rng_state():
    s = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path, model, optimizers, step, loader=None, extra=None):
    """Save everything that a run needs to continue exactly: weights, optimizer
    states, step, loader position, and RNG states. Write to a temporary file, then
    rename, so that a crash during the write does not destroy the last checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "optimizers": [o.state_dict() for o in optimizers],
        "step": step,
        "loader": loader.state_dict() if loader is not None else None,
        "rng": rng_state(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_checkpoint(path, model, optimizers, loader=None):
    """Restore what save_checkpoint stored. Returns the step to continue from."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    for o, s in zip(optimizers, ckpt["optimizers"]):
        o.load_state_dict(s)
    if loader is not None and ckpt["loader"] is not None:
        loader.load_state_dict(ckpt["loader"])
    set_rng_state(ckpt["rng"])
    return ckpt["step"]


# ----------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------
@dataclass
class TrainConfig:
    steps: int = 500
    lr: float = 3e-3              # peak lr of AdamW (all parameters, or the non-matrix ones)
    min_lr_frac: float = 0.1      # min_lr = min_lr_frac * lr
    warmup: int = 50
    schedule: str = "cosine"      # "cosine", "wsd", or "constant"
    decay_frac: float = 0.2       # WSD only
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0        # 0 = no clipping
    accum: int = 1                # micro-batches per optimizer step
    optimizer: str = "adamw"      # "adamw" or "muon": the optimizer of the 2-D hidden matrices
    matrix_lr: float | None = None  # peak lr of the 2-D hidden matrices. None = same as lr
    muon_lr: float | None = None  # old name of matrix_lr (kept for compatibility)
    autocast_dtype: torch.dtype | None = None   # torch.bfloat16 for bf16 autocast
    eval_every: int = 100
    eval_iters: int = 20
    log_every: int = 0            # 0 = print only at eval steps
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
        dec = [p for p in params if p.ndim >= 2]
        nodec = [p for p in params if p.ndim < 2]
        return [g for g in ({"params": dec, "weight_decay": cfg.weight_decay},
                            {"params": nodec, "weight_decay": 0.0}) if g["params"]]

    matrix_lr = cfg.matrix_lr or cfg.muon_lr
    if cfg.optimizer == "adamw" and matrix_lr is None:
        params = list(dict.fromkeys(model.parameters()))       # tied weights once
        return [AdamW(decay_groups(params), lr=cfg.lr, betas=cfg.betas)]
    matrix_lr = matrix_lr or cfg.lr
    mats, other = muon_param_groups(model)
    if cfg.optimizer == "muon":
        first = Muon(mats, lr=matrix_lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "adamw":
        first = AdamW(decay_groups(mats), lr=matrix_lr, betas=cfg.betas)
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    return [first, AdamW(decay_groups(other), lr=cfg.lr, betas=cfg.betas)]


def lr_multiplier(step: int, cfg: TrainConfig) -> float:
    """The schedule value at `step`, as a fraction of the peak lr."""
    if cfg.schedule == "constant":
        return min(1.0, (step + 1) / cfg.warmup) if cfg.warmup else 1.0
    f = cosine_lr if cfg.schedule == "cosine" else wsd_lr
    kw = {"decay_frac": cfg.decay_frac} if cfg.schedule == "wsd" else {}
    return f(step, 1.0, cfg.warmup, cfg.steps, min_lr=cfg.min_lr_frac, **kw)


@torch.no_grad()
def evaluate(model, loader: ShardedLoader, iters: int = 20, autocast_dtype=None) -> float:
    """Mean loss over `iters` batches. The loader state is saved and restored."""
    state = loader.state_dict()
    loader.load_state_dict({"shard": 0, "pos": 0, "epoch": 0})
    was = model.training
    model.eval()
    dev = loader.device if isinstance(loader.device, torch.device) else torch.device(loader.device)
    tot = 0.0
    for _ in range(iters):
        x, y = loader.next_batch()
        with torch.autocast(dev.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            tot += model(x, y)[1].item()
    model.train(was)
    loader.load_state_dict(state)
    return tot / iters


def train(model, loader: ShardedLoader, cfg: TrainConfig, val_loader: ShardedLoader | None = None,
          optimizers=None, start_step: int = 0, stop_step: int | None = None,
          ckpt_path=None, ckpt_every: int = 0, verbose: bool = True) -> dict:
    """Train with accumulation, clipping, a schedule, and optional autocast.

    Returns a history dict with the lists "step", "loss", "lr", "grad_norm",
    "val_step", "val_loss", "time". Pass `optimizers`, `start_step` and
    `stop_step` to continue a run (see load_checkpoint).
    """
    optimizers = optimizers or make_optimizers(model, cfg)
    for o in optimizers:
        for g in o.param_groups:
            g.setdefault("initial_lr", g["lr"])
    stop_step = cfg.steps if stop_step is None else stop_step
    dev = loader.device if isinstance(loader.device, torch.device) else torch.device(loader.device)
    params = [p for p in dict.fromkeys(model.parameters())]
    hist = {k: [] for k in ("step", "loss", "lr", "grad_norm", "val_step", "val_loss", "time")}
    model.train()
    t0 = time.time()
    for step in range(start_step, stop_step):
        mult = lr_multiplier(step, cfg)
        for o in optimizers:
            for g in o.param_groups:
                g["lr"] = g["initial_lr"] * mult
        loss_acc = 0.0
        for _ in range(cfg.accum):
            x, y = loader.next_batch()
            with torch.autocast(dev.type, dtype=cfg.autocast_dtype, enabled=cfg.autocast_dtype is not None):
                _, loss = model(x, y)
            (loss / cfg.accum).backward()
            loss_acc += loss.item() / cfg.accum
        gn = clip_grad_norm(params, cfg.grad_clip if cfg.grad_clip > 0 else float("inf"))
        for o in optimizers:
            o.step()
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        hist["step"].append(step)
        hist["loss"].append(loss_acc)
        hist["lr"].append(mult * cfg.lr)
        hist["grad_norm"].append(gn.item())
        hist["time"].append(time.time() - t0)
        last = step == cfg.steps - 1
        if val_loader is not None and cfg.eval_every and ((step + 1) % cfg.eval_every == 0 or last):
            vl = evaluate(model, val_loader, cfg.eval_iters, cfg.autocast_dtype)
            hist["val_step"].append(step)
            hist["val_loss"].append(vl)
            if verbose:
                print(f"step {step + 1:5d} | loss {loss_acc:.3f} | val {vl:.3f} | lr {mult * cfg.lr:.2e} "
                      f"| grad norm {gn.item():.2f} | {time.time() - t0:.0f}s")
        elif verbose and cfg.log_every and (step + 1) % cfg.log_every == 0:
            print(f"step {step + 1:5d} | loss {loss_acc:.3f} | lr {mult * cfg.lr:.2e} | {time.time() - t0:.0f}s")
        if ckpt_path is not None and ckpt_every and (step + 1) % ckpt_every == 0:
            save_checkpoint(ckpt_path, model, optimizers, step + 1, loader, {"cfg": asdict(cfg)})
    return hist


@torch.no_grad()
def eval_nll(model, tokens: torch.Tensor, T: int, batch: int = 64, device="cpu"):
    """Total NLL (nats) and the number of predicted tokens over a whole token stream.

    The stream is cut into non-overlapping windows of T + 1 tokens. Each window
    predicts T tokens. Use with llmlab.eval.perplexity and bits_per_byte.
    """
    was = model.training
    model.eval()
    n_win = (len(tokens) - 1) // T
    total, count = 0.0, 0
    for s in range(0, n_win, batch):
        idx = torch.arange(s, min(n_win, s + batch))
        starts = idx * T
        x = torch.stack([tokens[i:i + T] for i in starts]).to(device)
        y = torch.stack([tokens[i + 1:i + T + 1] for i in starts]).to(device)
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum").item()
        count += y.numel()
    model.train(was)
    return total, count
