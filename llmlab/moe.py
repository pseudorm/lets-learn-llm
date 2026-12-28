"""Mixture-of-Experts layers, a small MoE GPT, and an expert-parallel simulator.

This is the reference code of notebook 07 (Mixture of Experts). The notebook
exercises build the same functions. Notebook 20 imports the expert-parallel
parts (``dispatch_plan``, ``all_to_all_lists``, ``ep_forward_sim``,
``run_ep_gloo``).

Conventions
-----------
* ``N`` tokens, ``E`` routed experts, ``k`` experts per token, ``d`` model width.
* ``idx`` (N, k) are the selected experts, ``gates`` (N, k) are their weights.
* An "assignment" is one (token, slot) pair. There are N * k assignments.
* Capacity priority: slot 0 of every token first (in token order), then slot 1,
  and so on. Thus a token loses its second choice before another token loses
  its first choice (GShard, Algorithm 1). A slot-0 decision depends only on
  EARLIER tokens. A slot-1 decision also depends on the slot-0 choices of LATER
  tokens, a small leak of future information in training (compare ST-MoE,
  Appendix D). With capacity_factor=None the layer drops nothing and is causal.
"""
from __future__ import annotations

import math
import os
import socket
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpt import CausalSelfAttention, GPTConfig


# ----------------------------------------------------------------------------
# Routing
# ----------------------------------------------------------------------------
def route_topk(logits: torch.Tensor, k: int, normalize: bool = False, bias: torch.Tensor | None = None,
               score: str = "softmax"):
    """Top-k routing. logits (N, E) -> gates (N, k), idx (N, k), scores (N, E).

    score="softmax": scores = softmax(logits) (Switch, GShard, DeepSeekMoE).
    score="sigmoid": scores = sigmoid(logits) (DeepSeek-V3).
    bias (E,) changes only WHICH experts are selected, never the gate values (DeepSeek-V3, Eq. 16).
    normalize=True divides the k gates by their sum.
    """
    scores = logits.softmax(-1) if score == "softmax" else logits.sigmoid()
    select = scores if bias is None else scores + bias
    idx = select.topk(k, dim=-1).indices
    gates = scores.gather(-1, idx)
    if normalize:
        gates = gates / gates.sum(-1, keepdim=True)
    return gates, idx, scores


def capacity(n_tokens: int, n_experts: int, k: int, capacity_factor: float) -> int:
    """Expert capacity = (k * tokens / experts) * capacity factor (Switch Eq. 3, with k assignments per token)."""
    return math.ceil(k * n_tokens / n_experts * capacity_factor)


def expert_positions(idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Position of each assignment in the buffer of its expert. idx (N, k) -> pos (N, k).

    The order is slot-major: all slot-0 assignments in token order, then all slot-1 assignments.
    """
    N, k = idx.shape
    flat = idx.T.reshape(-1)                                   # (k*N,) slot-major
    onehot = F.one_hot(flat, n_experts)                        # (k*N, E)
    pos = (onehot.cumsum(0) - 1).gather(1, flat[:, None]).squeeze(1)
    return pos.view(k, N).T


def load_balancing_loss(probs: torch.Tensor, idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Switch/GShard auxiliary loss E * sum_i f_i P_i. probs (N, E) rows sum to 1, idx (N, k).

    f_i = fraction of the N*k assignments that go to expert i (no gradient).
    P_i = mean router probability of expert i (has a gradient).
    The value is 1 for perfectly uniform routing and E when all tokens go to one expert.
    """
    N, k = idx.shape
    f = torch.bincount(idx.reshape(-1), minlength=n_experts).to(probs.dtype) / (N * k)
    P = probs.mean(0)
    return n_experts * (f * P).sum()


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE Eq. 5: the mean over tokens of (log sum_j exp(logit_j))^2."""
    return torch.logsumexp(logits.float(), dim=-1).pow(2).mean()


def update_bias(bias: torch.Tensor, load: torch.Tensor, gamma: float) -> torch.Tensor:
    """Loss-free balancing (Wang et al. 2024, Algorithm 1): b_i += gamma * sign(mean load - load_i)."""
    load = load.to(bias.dtype)
    return bias + gamma * torch.sign(load.mean() - load)


def max_violation(load: torch.Tensor) -> float:
    """MaxVio = max_i load_i / mean load - 1 (Wang et al. 2024, Eq. 4). 0 = perfectly balanced."""
    load = load.float()
    return (load.max() / load.mean() - 1).item()


# ----------------------------------------------------------------------------
# Experts and the MoE layer
# ----------------------------------------------------------------------------
class Expert(nn.Module):
    """One FFN expert: d -> h -> d with GELU, no bias (the same MLP as llmlab.gpt, with a free width h)."""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.fc = nn.Linear(d, h, bias=False)
        self.proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


def moe_combine(x: torch.Tensor, idx: torch.Tensor, gates: torch.Tensor, experts, keep: torch.Tensor | None = None):
    """y_t = sum over kept slots j of gates[t, j] * experts[idx[t, j]](x_t). x (N, d). Loops over experts."""
    y = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        mask = idx == e if keep is None else (idx == e) & keep
        tok, slot = mask.nonzero(as_tuple=True)
        if tok.numel():
            y.index_add_(0, tok, gates[tok, slot, None] * expert(x[tok]))
    return y


class MoELayer(nn.Module):
    """A routed MoE FFN with optional shared experts, capacity, and two balancing methods.

    balance="aux": the caller adds alpha * layer.aux_loss to the loss (Switch, GShard).
    balance="bias": selection uses scores + route_bias, and the caller calls update_bias() after each
                    optimizer step (DeepSeek-V3 auxiliary-loss-free balancing).
    balance="none": no balancing.
    After each forward: aux_loss, z_loss, load (E,) assignments per expert, dropped (fraction).
    """

    def __init__(self, d: int, n_experts: int, k: int, d_hidden: int, n_shared: int = 0,
                 d_shared: int | None = None, capacity_factor: float | None = None, score: str = "softmax",
                 normalize: bool = False, balance: str = "aux", bias_gamma: float = 1e-3):
        super().__init__()
        assert balance in ("aux", "bias", "none") and score in ("softmax", "sigmoid")
        self.n_experts, self.k, self.capacity_factor = n_experts, k, capacity_factor
        self.score, self.normalize, self.balance, self.bias_gamma = score, normalize, balance, bias_gamma
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d, d_hidden) for _ in range(n_experts)])
        self.shared = nn.ModuleList([Expert(d, d_shared or d_hidden) for _ in range(n_shared)])
        self.register_buffer("route_bias", torch.zeros(n_experts))
        self.aux_loss = self.z_loss = None
        self.load = torch.zeros(n_experts)
        self.dropped = 0.0

    def route(self, x):
        """x (N, d) -> gates (N, k), idx (N, k), logits (N, E), scores (N, E)."""
        logits = self.router(x)
        bias = self.route_bias if self.balance == "bias" else None
        gates, idx, scores = route_topk(logits, self.k, self.normalize, bias, self.score)
        return gates, idx, logits, scores

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        gates, idx, logits, scores = self.route(x)
        keep = None
        if self.capacity_factor is not None:
            cap = capacity(x.size(0), self.n_experts, self.k, self.capacity_factor)
            keep = expert_positions(idx, self.n_experts) < cap
            self.dropped = 1.0 - keep.float().mean().item()
        y = moe_combine(x, idx, gates, self.experts, keep)
        for s in self.shared:
            y = y + s(x)
        probs = scores if self.score == "softmax" else scores / scores.sum(-1, keepdim=True)
        self.aux_loss = load_balancing_loss(probs, idx, self.n_experts)
        self.z_loss = router_z_loss(logits)
        self.load = torch.bincount(idx.reshape(-1), minlength=self.n_experts).detach().cpu()
        return y.view(shape)

    @torch.no_grad()
    def update_bias(self):
        if self.balance == "bias":
            self.route_bias.copy_(update_bias(self.route_bias, self.load.to(self.route_bias.device), self.bias_gamma))

    def expert_params(self) -> int:
        return sum(p.numel() for p in self.experts[0].parameters())


# ----------------------------------------------------------------------------
# A small GPT with MoE FFNs
# ----------------------------------------------------------------------------
@dataclass
class MoEGPTConfig:
    vocab_size: int = 65
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    ffn: str = "moe"                 # "dense" or "moe"
    d_ff: int = 256                  # width of the dense FFN, or of each routed expert
    n_experts: int = 8
    k: int = 1
    n_shared: int = 0
    d_shared: int | None = None
    capacity_factor: float | None = None
    score: str = "softmax"
    normalize: bool = False
    balance: str = "aux"
    bias_gamma: float = 1e-3


class MoEBlock(nn.Module):
    def __init__(self, cfg: MoEGPTConfig):
        super().__init__()
        gcfg = GPTConfig(vocab_size=cfg.vocab_size, block_size=cfg.block_size, n_layer=cfg.n_layer,
                         n_head=cfg.n_head, n_embd=cfg.n_embd)
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=False)
        self.attn = CausalSelfAttention(gcfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=False)
        if cfg.ffn == "dense":
            self.ffn = Expert(cfg.n_embd, cfg.d_ff)
        else:
            self.ffn = MoELayer(cfg.n_embd, cfg.n_experts, cfg.k, cfg.d_ff, cfg.n_shared, cfg.d_shared,
                                cfg.capacity_factor, cfg.score, cfg.normalize, cfg.balance, cfg.bias_gamma)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class MoEGPT(nn.Module):
    """GPT with learned positions and weight tying (like llmlab.gpt.GPT), with dense or MoE FFNs."""

    def __init__(self, cfg: MoEGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([MoEBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, MoELayer)]

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.wpe.weight.numel()

    def active_params(self) -> int:
        """Parameters that one token uses: all minus the routed experts that it does not select."""
        idle = sum((m.n_experts - m.k) * m.expert_params() for m in self.moe_layers())
        return self.total_params() - idle

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def aux_loss(self):
        layers = self.moe_layers()
        return sum(m.aux_loss for m in layers) if layers else torch.zeros(())

    def z_loss(self):
        layers = self.moe_layers()
        return sum(m.z_loss for m in layers) if layers else torch.zeros(())

    def update_bias(self):
        for m in self.moe_layers():
            m.update_bias()


# ----------------------------------------------------------------------------
# Expert parallelism: dispatch, all-to-all, combine
# ----------------------------------------------------------------------------
def dispatch_plan(expert_idx: torch.Tensor, experts_per_rank: int, world_size: int):
    """Group assignments by the rank that owns their expert. expert_idx (A,) -> order (A,), send_counts (W,).

    Expert e lives on rank e // experts_per_rank. expert_idx[order] is sorted by the destination rank,
    and the original order is kept inside each destination (a stable sort).
    """
    dest = expert_idx // experts_per_rank
    order = torch.sort(dest, stable=True).indices
    send_counts = torch.bincount(dest, minlength=world_size)
    return order, send_counts


def all_to_all_lists(send):
    """A simulated all-to-all: send[src][dst] -> recv[dst][src]. This is a transpose of the list of lists."""
    W = len(send)
    return [[send[src][dst] for src in range(W)] for dst in range(W)]


def _local_experts(layer: MoELayer, rows: torch.Tensor, experts: torch.Tensor, rank: int, epr: int):
    """Run the experts of `rank` on the received rows. experts holds the global expert id of each row."""
    out = torch.zeros_like(rows)
    for e in range(rank * epr, (rank + 1) * epr):
        m = experts == e
        if m.any():
            out[m] = layer.experts[e](rows[m])
    return out


@torch.no_grad()
def ep_forward_sim(layer: MoELayer, xs, world_size: int, plan_fn=dispatch_plan, a2a_fn=all_to_all_lists):
    """Expert-parallel forward of `layer` on `world_size` simulated ranks, in one process.

    xs[r] (N_r, d) are the tokens of rank r (data parallel). The router and the shared experts are
    replicated. The routed experts are split: rank r owns experts r*epr ... (r+1)*epr - 1.
    Returns (ys, traffic). traffic[src, dst] is the number of token rows that src sends to dst.
    Capacity is not used here (no dropped tokens). plan_fn and a2a_fn let you test your own versions.
    """
    E, k = layer.n_experts, layer.k
    assert E % world_size == 0 and layer.capacity_factor is None
    epr = E // world_size
    W = world_size
    plans, send_x, send_e = [], [], []
    for r in range(W):                                           # 1. route and plan on each rank
        gates, idx, _, _ = layer.route(xs[r])
        tok = torch.arange(xs[r].size(0)).repeat_interleave(k)  # token of each assignment (token-major)
        e_flat, g_flat = idx.reshape(-1), gates.reshape(-1)
        order, counts = plan_fn(e_flat, epr, W)
        plans.append((tok[order], g_flat[order], counts))
        send_x.append(list(xs[r][tok[order]].split(counts.tolist())))
        send_e.append(list(e_flat[order].split(counts.tolist())))
    recv_x, recv_e = a2a_fn(send_x), a2a_fn(send_e)                       # 2. dispatch
    send_back = []
    for r in range(W):                                           # 3. local experts
        rows, ex = torch.cat(recv_x[r]), torch.cat(recv_e[r])
        out = _local_experts(layer, rows, ex, r, epr)
        send_back.append(list(out.split([t.size(0) for t in recv_x[r]])))
    recv_back = a2a_fn(send_back)                               # 4. combine (the reverse all-to-all)
    ys = []
    for r in range(W):                                           # 5. weighted sum on the source rank
        tok, g, _ = plans[r]
        out = torch.cat(recv_back[r])
        y = torch.zeros_like(xs[r]).index_add_(0, tok, g[:, None] * out)
        for s in layer.shared:
            y = y + s(xs[r])
        ys.append(y)
    traffic = torch.stack([p[2] for p in plans])
    return ys, traffic


def _ep_worker(rank, world_size, port, cfg, state, xs, queue):
    """One process of the real expert-parallel forward, with torch.distributed (gloo) all_to_all_single."""
    import torch.distributed as dist

    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        layer = MoELayer(**cfg)
        layer.load_state_dict(state)
        epr, k, x = layer.n_experts // world_size, layer.k, xs[rank]
        with torch.no_grad():
            gates, idx, _, _ = layer.route(x)
            tok = torch.arange(x.size(0)).repeat_interleave(k)
            e_flat, g_flat = idx.reshape(-1), gates.reshape(-1)
            order, send_counts = dispatch_plan(e_flat, epr, world_size)
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts)                 # 0. exchange the counts
            sc, rc = send_counts.tolist(), recv_counts.tolist()
            send_rows = x[tok[order]].contiguous()
            send_ex = e_flat[order].contiguous()
            recv_rows = torch.empty(sum(rc), x.size(1))
            recv_ex = torch.empty(sum(rc), dtype=send_ex.dtype)
            dist.all_to_all_single(recv_rows, send_rows, rc, sc)             # 1. dispatch the tokens
            dist.all_to_all_single(recv_ex, send_ex, rc, sc)                 #    and their expert ids
            out = _local_experts(layer, recv_rows, recv_ex, rank, epr)       # 2. local experts
            back = torch.empty(sum(sc), x.size(1))
            dist.all_to_all_single(back, out, sc, rc)                        # 3. combine
            y = torch.zeros_like(x).index_add_(0, tok[order], g_flat[order][:, None] * back)
            for s in layer.shared:
                y = y + s(x)
        queue.put((rank, y, send_counts))
    finally:
        dist.destroy_process_group()


def layer_config(layer: MoELayer) -> dict:
    """The constructor arguments of an MoELayer, so that another process can build the same layer."""
    d = layer.router.in_features
    return dict(d=d, n_experts=layer.n_experts, k=layer.k, d_hidden=layer.experts[0].fc.out_features,
                n_shared=len(layer.shared), d_shared=layer.shared[0].fc.out_features if layer.shared else None,
                capacity_factor=layer.capacity_factor, score=layer.score, normalize=layer.normalize,
                balance=layer.balance, bias_gamma=layer.bias_gamma)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_ep_gloo(layer: MoELayer, xs, world_size: int):
    """Run the expert-parallel forward in `world_size` real processes. Returns (ys, traffic)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    port = _free_port()
    cfg, state = layer_config(layer), {k: v.detach().clone() for k, v in layer.state_dict().items()}
    xs = [x.detach().clone() for x in xs]
    procs = [ctx.Process(target=_ep_worker, args=(r, world_size, port, cfg, state, xs, queue))
             for r in range(world_size)]
    for p in procs:
        p.start()
    results = dict()
    for _ in range(world_size):
        r, y, counts = queue.get()
        results[r] = (y, counts)
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"an expert-parallel worker failed (exit code {p.exitcode})"
    ys = [results[r][0] for r in range(world_size)]
    traffic = torch.stack([results[r][1] for r in range(world_size)])
    return ys, traffic
