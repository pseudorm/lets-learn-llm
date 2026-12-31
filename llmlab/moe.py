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
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpt import CausalSelfAttention, GPTConfig


# ----------------------------------------------------------------------------
# Routing
# ----------------------------------------------------------------------------
def route_topk(
    logits: torch.Tensor,
    k: int,
    normalize: bool = False,
    bias: torch.Tensor | None = None,
    score: str = "softmax",
):
    """Top-k routing. logits (N, E) -> gates (N, k), idx (N, k), scores (N, E).

    score="softmax": scores = softmax(logits) (Switch, GShard, DeepSeekMoE).
    score="sigmoid": scores = sigmoid(logits) (DeepSeek-V3).
    bias (E,) changes only WHICH experts are selected, never the gate values (DeepSeek-V3, Eq. 16).
    normalize=True divides the k gates by their sum.
    """
    scores = logits.softmax(dim=-1) if score == "softmax" else logits.sigmoid()
    selection_scores = scores if bias is None else scores + bias
    idx = selection_scores.topk(k, dim=-1).indices  # (N, k)
    gates = scores.gather(dim=-1, index=idx)  # the unbiased score of each choice
    if normalize:
        gates = gates / gates.sum(dim=-1, keepdim=True)
    return gates, idx, scores


def capacity(n_tokens: int, n_experts: int, k: int, capacity_factor: float) -> int:
    """Expert capacity = (k * tokens / experts) * capacity factor (Switch Eq. 3, with k assignments per token)."""
    return math.ceil(k * n_tokens / n_experts * capacity_factor)


def expert_positions(idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Position of each assignment in the buffer of its expert. idx (N, k) -> pos (N, k).

    The order is slot-major: all slot-0 assignments in token order, then all slot-1 assignments.
    """
    N, k = idx.shape
    slot_major = idx.T.reshape(-1)  # (k*N,): all slot-0 choices, then all slot-1
    onehot = F.one_hot(slot_major, n_experts)  # (k*N, E)
    count_so_far = onehot.cumsum(dim=0) - 1  # entry j counts row j too, so subtract 1
    own_column = slot_major.unsqueeze(1)  # (k*N, 1)
    positions = count_so_far.gather(dim=1, index=own_column).squeeze(1)
    return positions.view(k, N).T


def load_balancing_loss(
    probs: torch.Tensor, idx: torch.Tensor, n_experts: int
) -> torch.Tensor:
    """Switch/GShard auxiliary loss E * sum_i f_i P_i. probs (N, E) rows sum to 1, idx (N, k).

    f_i = fraction of the N*k assignments that go to expert i (no gradient).
    P_i = mean router probability of expert i (has a gradient).
    The value is 1 for perfectly uniform routing and E when all tokens go to one expert.
    """
    N, k = idx.shape
    assignments_per_expert = torch.bincount(idx.reshape(-1), minlength=n_experts)
    f = assignments_per_expert.to(probs.dtype) / (N * k)  # (E,)
    P = probs.mean(dim=0)  # (E,)
    return n_experts * (f * P).sum()


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """ST-MoE Eq. 5: the mean over tokens of (log sum_j exp(logit_j))^2."""
    return torch.logsumexp(logits.float(), dim=-1).pow(2).mean()


def update_bias(bias: torch.Tensor, load: torch.Tensor, gamma: float) -> torch.Tensor:
    """Loss-free balancing (Wang et al. 2024, Algorithm 1): b_i += gamma * sign(mean load - load_i)."""
    load = load.to(bias.dtype)
    underload = load.mean() - load  # > 0 for an expert with less than the mean load
    return bias + gamma * torch.sign(underload)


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


def moe_combine(
    x: torch.Tensor,
    idx: torch.Tensor,
    gates: torch.Tensor,
    experts,
    keep: torch.Tensor | None = None,
):
    """y_t = sum over kept slots j of gates[t, j] * experts[idx[t, j]](x_t). x (N, d). Loops over experts."""
    y = torch.zeros_like(x)
    for expert_id, expert in enumerate(experts):
        selected = idx == expert_id  # (N, k)
        if keep is not None:
            selected = selected & keep
        token_ids, slot_ids = selected.nonzero(as_tuple=True)
        if token_ids.numel() > 0:
            expert_out = expert(x[token_ids])  # (n_selected, d)
            token_gates = gates[token_ids, slot_ids].unsqueeze(1)  # (n_selected, 1)
            y.index_add_(0, token_ids, token_gates * expert_out)
    return y


class MoELayer(nn.Module):
    """A routed MoE FFN with optional shared experts, capacity, and two balancing methods.

    balance="aux": the caller adds alpha * layer.aux_loss to the loss (Switch, GShard).
    balance="bias": selection uses scores + route_bias, and the caller calls update_bias() after each
                    optimizer step (DeepSeek-V3 auxiliary-loss-free balancing).
    balance="none": no balancing.
    After each forward: aux_loss, z_loss, load (E,) assignments per expert, dropped (fraction).
    """

    def __init__(
        self,
        d: int,
        n_experts: int,
        k: int,
        d_hidden: int,
        n_shared: int = 0,
        d_shared: int | None = None,
        capacity_factor: float | None = None,
        score: str = "softmax",
        normalize: bool = False,
        balance: str = "aux",
        bias_gamma: float = 1e-3,
    ):
        super().__init__()
        assert balance in ("aux", "bias", "none") and score in ("softmax", "sigmoid")
        self.n_experts = n_experts
        self.k = k
        self.capacity_factor = capacity_factor
        self.score = score
        self.normalize = normalize
        self.balance = balance
        self.bias_gamma = bias_gamma
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d, d_hidden) for _ in range(n_experts)])
        self.shared = nn.ModuleList(
            [Expert(d, d_shared or d_hidden) for _ in range(n_shared)]
        )
        self.register_buffer("route_bias", torch.zeros(n_experts))
        self.aux_loss = self.z_loss = None
        self.load = torch.zeros(n_experts)
        self.dropped = 0.0

    def route(self, x):
        """x (N, d) -> gates (N, k), idx (N, k), logits (N, E), scores (N, E)."""
        logits = self.router(x)
        bias = self.route_bias if self.balance == "bias" else None
        gates, idx, scores = route_topk(
            logits, self.k, self.normalize, bias, self.score
        )
        return gates, idx, logits, scores

    def forward(self, x):
        input_shape = x.shape
        x = x.reshape(-1, input_shape[-1])  # (N, d)
        gates, idx, logits, scores = self.route(x)
        keep = None
        if self.capacity_factor is not None:
            n_tokens = x.size(0)
            cap = capacity(n_tokens, self.n_experts, self.k, self.capacity_factor)
            keep = expert_positions(idx, self.n_experts) < cap
            self.dropped = 1.0 - keep.float().mean().item()
        y = moe_combine(x, idx, gates, self.experts, keep)
        for shared_expert in self.shared:
            y = y + shared_expert(x)
        # The balance loss needs probabilities. Sigmoid scores do not sum to 1.
        if self.score == "softmax":
            probs = scores
        else:
            probs = scores / scores.sum(dim=-1, keepdim=True)
        self.aux_loss = load_balancing_loss(probs, idx, self.n_experts)
        self.z_loss = router_z_loss(logits)
        load = torch.bincount(idx.reshape(-1), minlength=self.n_experts)
        self.load = load.detach().cpu()
        return y.view(input_shape)

    @torch.no_grad()
    def update_bias(self):
        if self.balance == "bias":
            load = self.load.to(self.route_bias.device)
            new_bias = update_bias(self.route_bias, load, self.bias_gamma)
            self.route_bias.copy_(new_bias)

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
    ffn: str = "moe"  # "dense" or "moe"
    d_ff: int = 256  # width of the dense FFN, or of each routed expert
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
        attn_cfg = GPTConfig(
            vocab_size=cfg.vocab_size,
            block_size=cfg.block_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd=cfg.n_embd,
        )
        self.ln1 = nn.LayerNorm(cfg.n_embd, bias=False)
        self.attn = CausalSelfAttention(attn_cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd, bias=False)
        if cfg.ffn == "dense":
            self.ffn = Expert(cfg.n_embd, cfg.d_ff)
        else:
            self.ffn = MoELayer(
                cfg.n_embd,
                cfg.n_experts,
                cfg.k,
                cfg.d_ff,
                cfg.n_shared,
                cfg.d_shared,
                cfg.capacity_factor,
                cfg.score,
                cfg.normalize,
                cfg.balance,
                cfg.bias_gamma,
            )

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
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight"):  # scaled init of the residual projections
                nn.init.normal_(param, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def moe_layers(self):
        return [block.ffn for block in self.blocks if isinstance(block.ffn, MoELayer)]

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.wpe.weight.numel()

    def active_params(self) -> int:
        """Parameters that one token uses: all minus the routed experts that it does not select."""
        idle = 0
        for layer in self.moe_layers():
            idle += (layer.n_experts - layer.k) * layer.expert_params()
        return self.total_params() - idle

    def forward(self, idx, targets=None):
        T = idx.size(1)
        positions = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def aux_loss(self):
        layers = self.moe_layers()
        if not layers:
            return torch.zeros(())
        return sum(layer.aux_loss for layer in layers)

    def z_loss(self):
        layers = self.moe_layers()
        if not layers:
            return torch.zeros(())
        return sum(layer.z_loss for layer in layers)

    def update_bias(self):
        for layer in self.moe_layers():
            layer.update_bias()


# ----------------------------------------------------------------------------
# Expert parallelism: dispatch, all-to-all, combine
# ----------------------------------------------------------------------------
def dispatch_plan(expert_idx: torch.Tensor, experts_per_rank: int, world_size: int):
    """Group assignments by the rank that owns their expert. expert_idx (A,) -> order (A,), send_counts (W,).

    Expert e lives on rank e // experts_per_rank. expert_idx[order] is sorted by the destination rank,
    and the original order is kept inside each destination (a stable sort).
    """
    dest_rank = expert_idx // experts_per_rank
    order = torch.sort(dest_rank, stable=True).indices
    send_counts = torch.bincount(dest_rank, minlength=world_size)
    return order, send_counts


def all_to_all_lists(send):
    """A simulated all-to-all: send[src][dst] -> recv[dst][src]. This is a transpose of the list of lists."""
    W = len(send)
    recv = []
    for dst in range(W):
        recv.append([send[src][dst] for src in range(W)])
    return recv


def _local_experts(
    layer: MoELayer, rows: torch.Tensor, experts: torch.Tensor, rank: int, epr: int
):
    """Run the experts of `rank` on the received rows. experts holds the global expert id of each row."""
    out = torch.zeros_like(rows)
    first_expert = rank * epr
    for expert_id in range(first_expert, first_expert + epr):
        is_mine = experts == expert_id
        if is_mine.any():
            out[is_mine] = layer.experts[expert_id](rows[is_mine])
    return out


def _assignments(layer: MoELayer, x: torch.Tensor):
    """Route x (N, d). Returns the token, the expert, and the gate of each of the N*k assignments.

    The assignments are token-major: the k choices of token 0, then of token 1, and more.
    """
    gates, idx, _, _ = layer.route(x)
    token_ids = torch.arange(x.size(0)).repeat_interleave(layer.k)  # (N*k,)
    return token_ids, idx.reshape(-1), gates.reshape(-1)


def _weighted_sum(layer: MoELayer, x: torch.Tensor, token_ids, gates, expert_out):
    """Step 5 on the source rank: y_t = sum of gate * output over the assignments of t, plus the shared experts."""
    y = torch.zeros_like(x)
    y.index_add_(0, token_ids, gates.unsqueeze(1) * expert_out)
    for shared_expert in layer.shared:
        y = y + shared_expert(x)
    return y


@torch.no_grad()
def ep_forward_sim(
    layer: MoELayer, xs, world_size: int, plan_fn=dispatch_plan, a2a_fn=all_to_all_lists
):
    """Expert-parallel forward of `layer` on `world_size` simulated ranks, in one process.

    xs[r] (N_r, d) are the tokens of rank r (data parallel). The router and the shared experts are
    replicated. The routed experts are split: rank r owns experts r*epr ... (r+1)*epr - 1.
    Returns (ys, traffic). traffic[src, dst] is the number of token rows that src sends to dst.
    Capacity is not used here (no dropped tokens). plan_fn and a2a_fn let you test your own versions.
    """
    E = layer.n_experts
    W = world_size
    assert E % W == 0, "the experts must split evenly over the ranks"
    assert layer.capacity_factor is None, "the simulation does not drop tokens"
    epr = E // W  # experts per rank

    # 1. Route and plan on each rank. Sort the assignments by their destination rank.
    plans = []  # per rank: (token_ids, gates, send_counts), in the sorted order
    send_rows, send_experts = [], []
    for rank in range(W):
        token_ids, expert_ids, gates = _assignments(layer, xs[rank])
        order, send_counts = plan_fn(expert_ids, epr, W)
        plans.append((token_ids[order], gates[order], send_counts))
        pieces = send_counts.tolist()  # one piece for each destination rank
        send_rows.append(list(xs[rank][token_ids[order]].split(pieces)))
        send_experts.append(list(expert_ids[order].split(pieces)))

    # 2. Dispatch: each row goes to the rank that owns its expert.
    recv_rows = a2a_fn(send_rows)
    recv_experts = a2a_fn(send_experts)

    # 3. Each rank runs its own experts, and cuts the result back into the received pieces.
    send_back = []
    for rank in range(W):
        rows = torch.cat(recv_rows[rank])
        experts = torch.cat(recv_experts[rank])
        out = _local_experts(layer, rows, experts, rank, epr)
        sizes = [piece.size(0) for piece in recv_rows[rank]]
        send_back.append(list(out.split(sizes)))

    # 4. Combine: the reverse all-to-all sends each output back to the rank of its token.
    recv_back = a2a_fn(send_back)

    # 5. Weighted sum on the source rank.
    ys = []
    for rank in range(W):
        token_ids, gates, _ = plans[rank]
        expert_out = torch.cat(recv_back[rank])
        ys.append(_weighted_sum(layer, xs[rank], token_ids, gates, expert_out))
    traffic = torch.stack([send_counts for _, _, send_counts in plans])
    return ys, traffic


def _ep_worker(rank, world_size, port, cfg, state, xs, queue):
    """One process of the real expert-parallel forward, with torch.distributed (gloo) all_to_all_single."""
    import torch.distributed as dist

    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        layer = MoELayer(**cfg)
        layer.load_state_dict(state)
        epr = layer.n_experts // world_size  # experts per rank
        x = xs[rank]
        d = x.size(1)
        with torch.no_grad():
            token_ids, expert_ids, gates = _assignments(layer, x)
            order, send_counts = dispatch_plan(expert_ids, epr, world_size)
            # 0. Exchange the counts, so that each rank knows how many rows it receives.
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts)
            send_sizes = send_counts.tolist()
            recv_sizes = recv_counts.tolist()
            # 1. Dispatch the token rows and their expert ids.
            send_rows = x[token_ids[order]].contiguous()
            send_experts = expert_ids[order].contiguous()
            recv_rows = torch.empty(sum(recv_sizes), d)
            recv_experts = torch.empty(sum(recv_sizes), dtype=send_experts.dtype)
            dist.all_to_all_single(recv_rows, send_rows, recv_sizes, send_sizes)
            dist.all_to_all_single(recv_experts, send_experts, recv_sizes, send_sizes)
            # 2. Run the local experts.
            out = _local_experts(layer, recv_rows, recv_experts, rank, epr)
            # 3. Combine: the reverse all-to-all, with the sizes swapped.
            expert_out = torch.empty(sum(send_sizes), d)
            dist.all_to_all_single(expert_out, out, send_sizes, recv_sizes)
            # 4. Weighted sum.
            y = _weighted_sum(layer, x, token_ids[order], gates[order], expert_out)
        queue.put((rank, y, send_counts))
    finally:
        dist.destroy_process_group()


def layer_config(layer: MoELayer) -> dict:
    """The constructor arguments of an MoELayer, so that another process can build the same layer."""
    return dict(
        d=layer.router.in_features,
        n_experts=layer.n_experts,
        k=layer.k,
        d_hidden=layer.experts[0].fc.out_features,
        n_shared=len(layer.shared),
        d_shared=layer.shared[0].fc.out_features if layer.shared else None,
        capacity_factor=layer.capacity_factor,
        score=layer.score,
        normalize=layer.normalize,
        balance=layer.balance,
        bias_gamma=layer.bias_gamma,
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))  # port 0: the OS picks a free port
        return sock.getsockname()[1]


def run_ep_gloo(layer: MoELayer, xs, world_size: int):
    """Run the expert-parallel forward in `world_size` real processes. Returns (ys, traffic)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    port = _free_port()
    cfg = layer_config(layer)
    state = {name: value.detach().clone() for name, value in layer.state_dict().items()}
    xs = [x.detach().clone() for x in xs]
    procs = []
    for rank in range(world_size):
        args = (rank, world_size, port, cfg, state, xs, queue)
        procs.append(ctx.Process(target=_ep_worker, args=args))
    for proc in procs:
        proc.start()
    results = {}
    for _ in range(world_size):
        rank, y, send_counts = queue.get()
        results[rank] = (y, send_counts)
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(
                f"an expert-parallel worker failed (exit code {proc.exitcode})"
            )
    ys = [results[rank][0] for rank in range(world_size)]
    traffic = torch.stack([results[rank][1] for rank in range(world_size)])
    return ys, traffic
