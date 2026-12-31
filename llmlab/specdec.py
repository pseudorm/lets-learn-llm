"""Speculative decoding: rejection sampling, tree verification, and a mini-DFlash.

This is the reference module of notebook 19 (Speculative decoding: from the proof
to DFlash). It has five parts:

1. Rejection sampling (Leviathan et al., 2023, Algorithm 1; Chen et al., 2023):
   ``residual_distribution``, ``accept_or_resample``, ``verify_chain``, and a toy
   Markov language model to test them with samples.
2. Tree verification (Medusa §2.1.2, SpecInfer, EAGLE): ``tree_attention_mask``,
   ``tree_greedy_accept``, ``cartesian_tree``.
3. A small drafter with KV injection of target features (DFlash, arXiv 2602.06036,
   §4.1 and Appendix A.3): ``BlockDrafter``. With ``causal=False`` it drafts a whole
   block in one forward pass (block diffusion with one denoising step). With
   ``causal=True`` it is the same network used as an autoregressive drafter
   (the "DFlash-AR" row of Table 9).
4. Greedy speculative generation with a Hugging Face target and a KV cache:
   ``target_greedy``, ``spec_generate_greedy``.
5. A roofline cost model of speedup against batch size: ``forward_time``,
   ``spec_speedup``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Rejection sampling
# ---------------------------------------------------------------------------


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """norm(max(0, p - q)) over the last dimension. If p == q, return p."""
    excess = (p - q).clamp_min(0)  # max(0, p - q) for each token
    total = excess.sum(-1, keepdim=True)
    normalized = excess / total.clamp_min(1e-30)
    return torch.where(total > 0, normalized, p)  # p == q has no excess mass


def accept_or_resample(p, q, x: int, u: float, generator=None):
    """One step of speculative sampling. Returns (token, accepted).

    x was sampled from q. Keep x if u < p[x] / q[x]. Otherwise sample a new token
    from the residual distribution norm(max(0, p - q)).
    """
    if u * q[x] < p[x]:
        return int(x), True
    residual = residual_distribution(p, q)
    new_token = torch.multinomial(residual, 1, generator=generator)
    return int(new_token), False


def verify_chain(draft, q_probs, p_probs, generator=None):
    """Verify gamma draft tokens. Returns the list of new tokens (n accepted + 1).

    draft: (gamma,) tokens, q_probs: (gamma, V) the draft distributions,
    p_probs: (gamma + 1, V) the target distributions after each prefix.
    """
    new_tokens = []
    for i, x in enumerate(draft.tolist()):
        u = torch.rand((), generator=generator).item()
        token, accepted = accept_or_resample(p_probs[i], q_probs[i], x, u, generator)
        new_tokens.append(token)
        if not accepted:
            return new_tokens
    # All drafts are accepted: add a bonus token from the last target distribution.
    bonus = torch.multinomial(p_probs[len(draft)], 1, generator=generator)
    new_tokens.append(int(bonus))
    return new_tokens


def random_markov_lm(V: int, sharpness: float = 2.0, generator=None) -> torch.Tensor:
    """A (V, V) table of next-token distributions: row v is p(next | prev = v)."""
    logits = sharpness * torch.randn(V, V, generator=generator)
    return logits.softmax(-1)


def exact_joint(P: torch.Tensor, start: int, n: int) -> torch.Tensor:
    """The exact probability of each sequence of n tokens after `start`. Shape (V,) * n."""
    V = P.size(0)
    joint = P[start].clone()  # (V,): the first token
    for _ in range(n - 1):
        # P[prev, next] broadcasts over all dimensions of joint except the last one.
        transition = P.reshape(*([1] * (joint.dim() - 1)), V, V)
        joint = joint.unsqueeze(-1) * transition
    return joint


def spec_sample_markov(
    P, Q, start: int, n: int, gamma: int, generator=None, verify=verify_chain
):
    """Sample n tokens from the Markov target P with speculative sampling.

    The drafter is the Markov model Q. Returns (tokens, number of target calls).
    """
    seq, calls = [start], 0
    while len(seq) - 1 < n:
        prev_token = seq[-1]
        draft, draft_probs = [], []
        for _ in range(gamma):
            q = Q[prev_token]
            prev_token = int(torch.multinomial(q, 1, generator=generator))
            draft.append(prev_token)
            draft_probs.append(q)
        # The target reads these gamma + 1 tokens in one call.
        target_input = [seq[-1]] + draft
        target_probs = P[torch.tensor(target_input)]  # (gamma + 1, V)
        draft_tensor = torch.tensor(draft)
        q_probs = torch.stack(draft_probs)
        seq += verify(draft_tensor, q_probs, target_probs, generator)
        calls += 1
    return seq[1 : n + 1], calls


def chi_square_tv(counts: torch.Tensor, probs: torch.Tensor, min_expected: float = 5.0):
    """Pearson chi-square test of counts against probs. Returns (chi2, dof, p_value, TV).

    Cells with an expected count below min_expected are merged into one cell.
    TV is the total-variation distance of the empirical distribution from probs.
    """
    from scipy.stats import chi2 as chi2_dist

    counts = counts.flatten().double()
    probs = probs.flatten().double()
    num_samples = counts.sum()
    expected = probs * num_samples
    large = expected >= min_expected
    # The small cells are merged into one last cell.
    observed_cells = torch.cat([counts[large], counts[~large].sum(0, keepdim=True)])
    expected_cells = torch.cat([expected[large], expected[~large].sum(0, keepdim=True)])
    keep = expected_cells > 0
    terms = (observed_cells - expected_cells) ** 2 / expected_cells
    stat = terms[keep].sum().item()
    dof = int(keep.sum().item()) - 1
    tv = 0.5 * (counts / num_samples - probs).abs().sum().item()
    p_value = float(chi2_dist.sf(stat, dof))
    return stat, dof, p_value, tv


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """E[tokens per target call] = (1 - alpha^(gamma+1)) / (1 - alpha) (Leviathan Eq. 1)."""
    if abs(1 - alpha) < 1e-12:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


# ---------------------------------------------------------------------------
# 2. Tree verification
# ---------------------------------------------------------------------------


def tree_attention_mask(parents: list[int], prefix_len: int):
    """The attention mask and the position ids for one forward pass over a token tree.

    parents[i] is the index of the parent node of node i, or -1 for a child of the
    last prefix token. Nodes come after their parents. Returns (mask, position_ids):
    mask (P + N, P + N) bool, True = may attend. position_ids (P + N,).
    """
    N = len(parents)
    L = prefix_len + N
    mask = torch.zeros(L, L, dtype=torch.bool)
    causal = torch.ones(prefix_len, prefix_len, dtype=torch.bool).tril()
    mask[:prefix_len, :prefix_len] = causal
    mask[prefix_len:, :prefix_len] = True  # each node sees the whole prefix
    depth = torch.zeros(N, dtype=torch.long)
    for node, parent in enumerate(parents):
        assert parent < node, "a node must come after its parent"
        row = prefix_len + node
        mask[row, row] = True
        if parent >= 0:
            mask[row] |= mask[prefix_len + parent]  # the ancestors of the parent
            depth[node] = depth[parent] + 1
    pos = torch.cat([torch.arange(prefix_len), prefix_len + depth])
    return mask, pos


def tree_greedy_accept(
    parents: list[int], tokens: list[int], root_pred: int, node_preds: list[int]
):
    """Greedy verification of a token tree.

    root_pred: the target's argmax after the prefix. node_preds[i]: the target's argmax
    after node i (it reads the path from the root to node i). Returns (path, bonus):
    path is the list of accepted node indices from the root down, bonus the next token.
    """
    children: dict[int, list[int]] = {}
    for child, parent in enumerate(parents):
        children.setdefault(parent, []).append(child)
    path = []
    node = -1  # the root: the last prefix token
    wanted = root_pred
    while True:
        matches = [c for c in children.get(node, []) if tokens[c] == wanted]
        if not matches:
            return path, wanted
        node = matches[0]
        path.append(node)
        wanted = node_preds[node]


def cartesian_tree(topk_per_depth: list[list[int]]):
    """A Medusa-style tree: the Cartesian product of the top-s_k tokens at each depth.

    Returns (parents, tokens). The tree has sum_k prod_{i<=k} s_i nodes (Medusa §2.1.2).
    """
    parents, tokens = [], []
    level = [-1]  # the nodes of the current depth. -1 is the root.
    for candidates in topk_per_depth:
        next_level = []
        for parent in level:
            for token in candidates:
                parents.append(parent)
                tokens.append(int(token))
                next_level.append(len(tokens) - 1)
        level = next_level
    return parents, tokens


def topk_tree(cands_per_depth: list[list[int]], widths: list[int]):
    """A tree that keeps the first widths[k] candidates of depth k under the main path only.

    Depth k has widths[k] siblings. Only the first sibling (the drafter's top-1) has
    children. This is the "one main path with side branches" tree.
    """
    parents, tokens = [], []
    main_node = -1  # the node of the main path at the previous depth
    for candidates, width in zip(cands_per_depth, widths):
        first_child = len(tokens)  # the top-1 candidate continues the main path
        for token in candidates[:width]:
            parents.append(main_node)
            tokens.append(int(token))
        main_node = first_child
    return parents, tokens


# ---------------------------------------------------------------------------
# 3. A small drafter with KV injection (mini-DFlash)
# ---------------------------------------------------------------------------


def build_target_layer_ids(num_target_layers: int, num_features: int) -> list[int]:
    """Uniform layers from the second to the third-to-last (as in the DFlash code)."""
    if num_features == 1:
        return [num_target_layers // 2]
    start, end = 1, num_target_layers - 3
    return [
        round(start + i * (end - start) / (num_features - 1))
        for i in range(num_features)
    ]


def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotary position embedding (the rotate-half form). x (..., T, hd), pos (..., T)."""
    head_dim = x.size(-1)
    dims = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    inv_freq = base ** (-dims / head_dim)  # (hd/2,)
    angles = pos.to(torch.float32)[..., None] * inv_freq  # (..., T, hd/2)
    angles = torch.cat([angles, angles], -1)  # (..., T, hd)
    first_half, second_half = x.chunk(2, -1)
    rotated = torch.cat([-second_half, first_half], -1)
    return (x * angles.cos() + rotated * angles.sin()).to(x.dtype)


def kv_injection_attention(
    h, ctx, q_proj, k_proj, v_proj, o_proj, n_head, allowed, pos_q, pos_k
):
    """Attention of draft tokens to [target context features; draft tokens].

    h (B, T, d) draft hidden states, ctx (B, C, d) projected target features,
    allowed (B or 1, T, C + T) bool mask, pos_q (B, T) and pos_k (B, C + T) positions.
    The queries come from h only. The keys and values come from both ctx and h,
    with the same k_proj and v_proj (DFlash Appendix A.3).
    """
    B, T, d = h.shape
    head_dim = d // n_head
    kv_input = torch.cat([ctx, h], 1)  # (B, C + T, d)
    q = q_proj(h).view(B, T, n_head, head_dim).transpose(1, 2)
    k = k_proj(kv_input).view(B, -1, n_head, head_dim).transpose(1, 2)
    v = v_proj(kv_input).view(B, -1, n_head, head_dim).transpose(1, 2)
    q = rope(q, pos_q[:, None])  # (B, 1, T) broadcasts over the heads
    k = rope(k, pos_k[:, None])
    heads = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None])
    merged = heads.transpose(1, 2).reshape(B, T, d)
    return o_proj(merged)


class DraftLayer(nn.Module):
    """One pre-norm decoder layer: KV-injection attention, then a SwiGLU MLP."""

    def __init__(self, d: int, n_head: int, d_ff: int):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.RMSNorm(d)
        self.ln2 = nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * d_ff, bias=False)  # gate and value together
        self.down = nn.Linear(d_ff, d, bias=False)

    def forward(self, h, ctx, allowed, pos_q, pos_k):
        h = h + kv_injection_attention(
            self.ln1(h),
            ctx,
            self.q,
            self.k,
            self.v,
            self.o,
            self.n_head,
            allowed,
            pos_q,
            pos_k,
        )
        gate, value = self.up(self.ln2(h)).chunk(2, -1)
        return h + self.down(F.silu(gate) * value)


@dataclass
class DrafterConfig:
    # d_model = the target width, so the drafter reuses its embedding and LM head.
    d_model: int = 576
    n_layer: int = 2
    n_head: int = 9
    d_ff: int = 1152
    n_features: int = 3  # number of target layers whose hidden states are fused
    block_size: int = 8  # 1 anchor + (block_size - 1) draft tokens
    causal: bool = False  # False: one parallel pass (DFlash). True: autoregressive.
    max_ctx: int = 256  # only the last max_ctx context features are used


class BlockDrafter(nn.Module):
    """A drafter that reads fused target features as extra keys and values in each layer.

    The token embedding and the LM head are frozen copies of the target's, as in DFlash
    (§4.2, "Shared embedding and LM head"). The LM head keeps only the rows of a small
    draft vocabulary (EAGLE-3 checkpoints do the same with ``draft_vocab_size``).
    """

    def __init__(
        self,
        cfg: DrafterConfig,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        draft_vocab: torch.Tensor,
    ):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding.from_pretrained(
            embed_weight.detach().clone(), freeze=True
        )
        self.register_buffer("head_w", head_weight.detach()[draft_vocab].clone())
        self.register_buffer("draft_vocab", draft_vocab.clone())
        full_to_draft = torch.full((head_weight.size(0),), -100, dtype=torch.long)
        full_to_draft[draft_vocab] = torch.arange(len(draft_vocab))
        self.register_buffer("full_to_draft", full_to_draft)
        self.fc = nn.Linear(cfg.n_features * d, d, bias=False)
        self.fc_norm = nn.RMSNorm(d)
        self.mask_emb = nn.Parameter(torch.zeros(d))
        self.emb_scale = embed_weight.std().item()
        nn.init.normal_(self.mask_emb, std=self.emb_scale)
        self.layers = nn.ModuleList(
            DraftLayer(d, cfg.n_head, cfg.d_ff) for _ in range(cfg.n_layer)
        )
        self.norm = nn.RMSNorm(d)

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Logits over the draft vocabulary."""
        return self.norm(h) @ self.head_w.T

    def forward(self, ctx_feats, ctx_pos, block_tokens, block_pos, allowed):
        """ctx_feats (B, C, F) raw target features, block_tokens (B, T) with -1 = mask.

        Returns the draft hidden states (B, T, d).
        """
        ctx = self.fc_norm(self.fc(ctx_feats.to(self.fc.weight.dtype)))
        is_mask = block_tokens < 0
        h = self.embed(block_tokens.clamp_min(0))
        h = torch.where(is_mask[..., None], self.mask_emb.to(h.dtype), h)
        pos_k = torch.cat([ctx_pos, block_pos], 1)
        for layer in self.layers:
            h = layer(h, ctx, allowed, block_pos, pos_k)
        return h

    @torch.no_grad()
    def draft(
        self,
        ctx_feats: torch.Tensor,
        anchor: int,
        anchor_pos: int,
        n: int | None = None,
    ):
        """Draft n tokens after the anchor. ctx_feats (C, F): features of positions 0..anchor_pos-1.

        Returns (tokens (n,) in the full vocabulary, probs (n, Vd) over the draft vocabulary).
        """
        n = self.cfg.block_size - 1 if n is None else n
        device = self.head_w.device
        ctx = ctx_feats[-self.cfg.max_ctx :][None].to(device)  # (1, C, F)
        C = ctx.size(1)
        ctx_pos = torch.arange(anchor_pos - C, anchor_pos, device=device)[None]
        if not self.cfg.causal:
            # One parallel pass over [anchor, mask, ..., mask], bidirectional.
            block = torch.full((1, n + 1), -1, device=device)
            block[0, 0] = anchor
            block_pos = torch.arange(anchor_pos, anchor_pos + n + 1, device=device)
            allowed = torch.ones(1, n + 1, C + n + 1, dtype=torch.bool, device=device)
            h = self(ctx, ctx_pos, block, block_pos[None], allowed)
            probs = self.logits(h[0, 1:]).softmax(-1)  # (n, Vd)
            return self.draft_vocab[probs.argmax(-1)], probs
        # n sequential passes: each pass adds one token to the block.
        block = torch.tensor([[anchor]], device=device)
        step_probs = []
        for _ in range(n):
            T = block.size(1)
            allowed = torch.ones(1, T, C + T, dtype=torch.bool, device=device)
            allowed[0, :, C:] = torch.ones(T, T, device=device).tril().bool()
            block_pos = torch.arange(anchor_pos, anchor_pos + T, device=device)
            h = self(ctx, ctx_pos, block, block_pos[None], allowed)
            probs = self.logits(h[0, -1]).softmax(-1)  # (Vd,)
            step_probs.append(probs)
            next_token = self.draft_vocab[probs.argmax()].view(1, 1)
            block = torch.cat([block, next_token], 1)
        return block[0, 1:], torch.stack(step_probs)


def dflash_train_mask(
    anchors: torch.Tensor, L: int, block_size: int, max_ctx: int, causal: bool = False
) -> torch.Tensor:
    """The attention mask of DFlash training (Figure 4), for anchors (S, m).

    Returns (S, m * block_size, L + m * block_size) bool. Query row j * B + i belongs to
    block j, whose anchor is at position a = anchors[s, j]. It sees the context features
    of positions max(0, a - max_ctx) .. a - 1, and the positions of its own block
    (all of them, or only i' <= i if causal). It sees no other block.
    """
    S, m = anchors.shape
    B, T = block_size, m * block_size
    row_anchor = anchors.repeat_interleave(B, 1)[..., None]  # (S, T, 1)
    ctx_col = torch.arange(L)[None, None]  # (1, 1, L)
    allowed_ctx = (ctx_col < row_anchor) & (ctx_col >= row_anchor - max_ctx)
    draft_index = torch.arange(T)
    block_id = draft_index // B
    same_block = block_id[:, None] == block_id[None, :]  # (T, T)
    if causal:
        same_block = same_block & (draft_index[None, :] <= draft_index[:, None])
    return torch.cat([allowed_ctx, same_block[None].expand(S, T, T)], -1)


def training_batch(
    feats,
    tokens,
    n_anchors: int,
    block_size: int,
    causal: bool,
    lo: int,
    max_ctx: int,
    generator=None,
):
    """Build one training batch with several anchors per sequence (DFlash §4.2, Figure 4).

    feats (S, L, F), tokens (S, L). For each sequence, n_anchors anchor positions a are
    sampled in [lo, L - block_size]. Block j holds [x_a, mask, ..., mask] (or the true
    tokens x_a ... x_{a+B-2} if causal). Its queries see the context features 0 .. a-1
    and their own block only. Returns the tensors for BlockDrafter.forward and the targets.
    """
    S, L, _ = feats.shape
    B = block_size
    num_starts = L - B - lo + 1  # the anchor positions lo .. L - B
    anchor_rows = []
    for _ in range(S):
        anchor_rows.append(torch.randperm(num_starts, generator=generator)[:n_anchors])
    anchors = (torch.stack(anchor_rows) + lo).sort(-1).values  # (S, m)
    block_positions = anchors[..., None] + torch.arange(B)  # (S, m, B): a .. a+B-1
    flat_positions = block_positions.flatten(1).clamp_max(L - 1)
    true_tokens = torch.gather(tokens, 1, flat_positions).view(S, n_anchors, B)
    target_positions = block_positions[..., 1:].flatten(1)
    targets = torch.gather(tokens, 1, target_positions).view(S, n_anchors, B - 1)
    if causal:
        block_tokens = true_tokens.clone()  # teacher forcing: x_a ... x_{a+B-2}
        block_tokens[..., -1] = -1  # the last input is not used
    else:
        block_tokens = torch.full_like(true_tokens, -1)  # all masks
        block_tokens[..., 0] = true_tokens[..., 0]  # except the anchor
    T = n_anchors * B
    allowed = dflash_train_mask(anchors, L, B, max_ctx, causal)
    inputs = dict(
        ctx_feats=feats,
        ctx_pos=torch.arange(L)[None].expand(S, L),
        block_tokens=block_tokens.view(S, T),
        block_pos=block_positions.view(S, T),
        allowed=allowed,
    )
    return inputs, targets


def block_loss_ref(
    logits: torch.Tensor, targets: torch.Tensor, gamma: float | None
) -> torch.Tensor:
    """Weighted cross-entropy with w_k = exp(-(k-1)/gamma) for block position k = 1 .. B-1.

    logits (..., B-1, Vd), targets (..., B-1) with -100 = ignore. gamma=None: uniform weights.
    """
    K = targets.size(-1)
    k = torch.arange(1, K + 1, dtype=torch.float32)
    no_decay = gamma is None
    position_weight = torch.ones(K) if no_decay else torch.exp(-(k - 1) / gamma)
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(targets.shape)
    valid = (targets != -100).float()
    weight = position_weight * valid  # an ignored target has weight 0
    return (ce * weight).sum() / weight.sum().clamp_min(1)


def train_drafter(
    drafter: BlockDrafter,
    feats,
    tokens,
    steps: int,
    lr: float = 1e-3,
    seqs_per_step: int = 8,
    n_anchors: int = 12,
    lo: int = 16,
    gamma: float | None = 4.0,
    loss_fn=block_loss_ref,
    seed: int = 0,
    log_every: int = 0,
):
    """Train the drafter on target features (feats) and target tokens. Returns the losses."""
    generator = torch.Generator().manual_seed(seed)
    params = [p for p in drafter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    cfg = drafter.cfg
    device = drafter.head_w.device
    losses = []
    drafter.train()
    for step in range(steps):
        batch_seqs = torch.randint(
            0, feats.size(0), (seqs_per_step,), generator=generator
        )
        inputs, targets = training_batch(
            feats[batch_seqs].float(),
            tokens[batch_seqs],
            n_anchors,
            cfg.block_size,
            cfg.causal,
            lo,
            cfg.max_ctx,
            generator,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        targets = targets.to(device)
        h = drafter(**inputs)  # (S, m*B, d)
        h = h.view(h.size(0), n_anchors, cfg.block_size, -1)
        # The positions that predict x_{a+1} .. x_{a+B-1}: an AR drafter predicts
        # from the previous position, a block drafter from the mask at the position.
        h = h[:, :, :-1] if cfg.causal else h[:, :, 1:]
        draft_targets = drafter.full_to_draft[targets]
        loss = loss_fn(drafter.logits(h), draft_targets, gamma)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            mean_loss = sum(losses[-log_every:]) / log_every
            print(f"step {step + 1:4d} | loss {mean_loss:.3f}")
    drafter.eval()
    return losses


# ---------------------------------------------------------------------------
# 4. Target model helpers (Hugging Face causal LM, greedy)
# ---------------------------------------------------------------------------


def features_of(hidden_states, layer_ids) -> torch.Tensor:
    """Concatenate the outputs of the chosen target layers (hidden_states[i + 1] is layer i)."""
    return torch.cat([hidden_states[i + 1] for i in layer_ids], -1)


@torch.no_grad()
def make_target_data(
    target, prompts: torch.Tensor, new_tokens: int, layer_ids, batch_size: int = 32
):
    """Greedy continuations of the target (its own outputs, as in DFlash §5) and its features.

    Returns (tokens (S, P + new_tokens), feats (S, P + new_tokens, F) in float16).
    """
    all_tokens, all_feats = [], []
    for first in range(0, len(prompts), batch_size):
        batch_prompts = prompts[first : first + batch_size]
        sequences = target.generate(
            batch_prompts,
            attention_mask=torch.ones_like(batch_prompts),
            do_sample=False,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            pad_token_id=target.config.eos_token_id,
        )
        hidden_states = target(sequences, output_hidden_states=True).hidden_states
        all_tokens.append(sequences.cpu())
        all_feats.append(features_of(hidden_states, layer_ids).half().cpu())
    return torch.cat(all_tokens), torch.cat(all_feats)


def _crop(cache, keep: int) -> None:
    """Remove the KV-cache entries after the first `keep` positions."""
    remove = cache.get_seq_length() - keep
    if remove > 0:
        cache.crop(-remove)


@torch.no_grad()
def target_greedy(target, prompt: torch.Tensor, max_new: int):
    """Plain greedy decoding with a KV cache, one token per target call. Returns (tokens, seconds)."""
    from transformers import DynamicCache

    device = prompt.device
    start_time = time.perf_counter()
    cache = DynamicCache(config=target.config)
    out = target(prompt[None], cache=cache, use_cache=True)
    token = int(out.logits[0, -1].argmax())
    seq = [token]
    P = prompt.numel()
    while len(seq) < max_new:
        position = torch.tensor([[P + len(seq) - 1]], device=device)
        out = target(
            torch.tensor([[token]], device=device),
            cache=cache,
            use_cache=True,
            position_ids=position,
        )
        token = int(out.logits[0, -1].argmax())
        seq.append(token)
    return torch.tensor(seq), time.perf_counter() - start_time


@dataclass
class SpecStats:
    tokens: torch.Tensor
    seconds: float
    # Tokens per target call (accepted + bonus).
    accept_lengths: list = field(default_factory=list)
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0

    @property
    def tau(self) -> float:
        return sum(self.accept_lengths) / max(1, len(self.accept_lengths))


@torch.no_grad()
def spec_generate_greedy(
    target,
    drafter: BlockDrafter,
    prompt: torch.Tensor,
    max_new: int,
    layer_ids,
    n_draft: int | None = None,
) -> SpecStats:
    """Greedy speculative decoding: draft a chain, verify it in one target call, keep the match.

    Follows the loop of dflash_generate in the DFlash code: the context features of
    each accepted token come from the verification pass, and the KV cache of the target
    is cropped to the accepted length.
    """
    from transformers import DynamicCache

    n_draft = drafter.cfg.block_size - 1 if n_draft is None else n_draft
    device = prompt.device
    start_time = time.perf_counter()
    cache = DynamicCache(config=target.config)
    out = target(prompt[None], cache=cache, use_cache=True, output_hidden_states=True)
    ctx = features_of(out.hidden_states, layer_ids)[0].float()  # (P, F)
    anchor = int(out.logits[0, -1].argmax())
    seq, P = [anchor], prompt.numel()
    stats = SpecStats(tokens=None, seconds=0.0)
    while len(seq) < max_new:
        anchor_pos = P + len(seq) - 1
        num_draft = min(n_draft, max_new - len(seq))
        draft_start = time.perf_counter()
        draft, _ = drafter.draft(ctx, anchor, anchor_pos, num_draft)
        draft = draft.to(device)
        verify_start = time.perf_counter()
        block = torch.cat([torch.tensor([anchor], device=device), draft])[None]
        positions = torch.arange(anchor_pos, anchor_pos + num_draft + 1, device=device)
        out = target(
            block,
            cache=cache,
            use_cache=True,
            output_hidden_states=True,
            position_ids=positions[None],
        )
        target_preds = out.logits[0].argmax(-1)  # (num_draft + 1,)
        # Accept the drafts up to the first one that differs from the target.
        matches = (draft == target_preds[:-1]).long().cumprod(0)
        num_accepted = int(matches.sum())
        stats.draft_seconds += verify_start - draft_start
        stats.verify_seconds += time.perf_counter() - verify_start
        bonus = int(target_preds[num_accepted])
        seq += draft[:num_accepted].tolist() + [bonus]
        # Keep the features and the KV cache of the anchor and the accepted drafts.
        new_feats = features_of(out.hidden_states, layer_ids)[0, : num_accepted + 1]
        ctx = torch.cat([ctx, new_feats.float()])
        _crop(cache, anchor_pos + num_accepted + 1)
        anchor = seq[-1]
        stats.accept_lengths.append(num_accepted + 1)
    stats.tokens = torch.tensor(seq[:max_new])
    stats.seconds = time.perf_counter() - start_time
    return stats


@torch.no_grad()
def offline_accept_lengths(
    drafter: BlockDrafter,
    feats,
    tokens,
    anchors_per_seq: int = 8,
    lo: int = 32,
    n_draft: int | None = None,
    seed: int = 0,
):
    """Acceptance length (accepted + bonus) of greedy verification, without the target.

    The tokens are greedy outputs of the target. From a prefix of a greedy sequence,
    the greedy continuation of the target is the rest of the same sequence. Thus the
    number of accepted draft tokens is the length of the common prefix of the draft
    and the true continuation. Returns a tensor of acceptance lengths.
    """
    n_draft = drafter.cfg.block_size - 1 if n_draft is None else n_draft
    generator = torch.Generator().manual_seed(seed)
    S, L = tokens.shape
    accept_lengths = []
    for seq_index in range(S):
        offsets = torch.randperm(L - n_draft - lo, generator=generator)
        anchors = (offsets[:anchors_per_seq] + lo).tolist()
        for anchor_pos in anchors:
            context = feats[seq_index, :anchor_pos].float()
            anchor = int(tokens[seq_index, anchor_pos])
            draft, _ = drafter.draft(context, anchor, anchor_pos, n_draft)
            true_next = tokens[seq_index, anchor_pos + 1 : anchor_pos + 1 + n_draft]
            matches = (draft == true_next.to(draft.device)).long().cumprod(0)
            accept_lengths.append(int(matches.sum()) + 1)  # + 1: the bonus token
    return torch.tensor(accept_lengths, dtype=torch.float)


# ---------------------------------------------------------------------------
# 5. A roofline cost model of one forward pass, and the speedup against batch size
# ---------------------------------------------------------------------------


@dataclass
class ModelShape:
    n_params: float  # parameters that each token multiplies (no embedding table)
    n_layer: int
    kv_bytes_per_token: float  # K and V bytes of one token in all layers
    bytes_per_param: float = 2.0  # bf16


@dataclass
class Hardware:
    peak_flops: float
    mem_bw: float
    name: str = ""
    # The fraction of peak_flops that the kernels reach (an assumption).
    efficiency: float = 1.0


# NVIDIA L40S product page: BF16 Tensor Core 362.05 TFLOPS dense (733 with sparsity), 864 GB/s.
L40S = Hardware(peak_flops=362.05e12, mem_bw=864e9, name="L40S (bf16 dense)")

# Qwen3-8B (config.json): 36 layers, hidden 4096, 32 query heads and 8 KV heads of dim 128,
# MLP 12288, untied LM head over 151936 tokens. Each token multiplies about 6.95e9 parameters
# of the layers plus the 4096 x 151936 LM head. KV cache: 36 layers x (K, V) x 8 x 128 x 2 bytes.
QWEN3_8B = ModelShape(
    n_params=6.95e9 + 4096 * 151936, n_layer=36, kv_bytes_per_token=36 * 2 * 8 * 128 * 2
)


def forward_time(
    model: ModelShape, hw: Hardware, batch: int, new_tokens: int, ctx_len: int
) -> float:
    """Roofline time of one forward pass: max(compute time, memory time).

    batch sequences, each with new_tokens new tokens and ctx_len tokens in the KV cache.
    Compute: 2 FLOPs per parameter per token, at efficiency * peak_flops. Memory: all
    weights once + the KV cache of every sequence once. Attention FLOPs are ignored.
    """
    flops = 2 * model.n_params * batch * new_tokens
    weight_bytes = model.n_params * model.bytes_per_param
    kv_bytes = batch * ctx_len * model.kv_bytes_per_token
    compute_time = flops / (hw.peak_flops * hw.efficiency)
    memory_time = (weight_bytes + kv_bytes) / hw.mem_bw
    return max(compute_time, memory_time)


def spec_speedup(
    model: ModelShape,
    hw: Hardware,
    batch: int,
    tau: float,
    n_draft: int,
    ctx_len: int,
    draft: ModelShape | None = None,
    draft_passes: int = 1,
    draft_tokens: int = 1,
) -> float:
    """Speedup of speculative decoding over plain decoding at one batch size.

    tau: tokens per target call (accepted + bonus). The target verifies n_draft + 1 tokens
    per sequence. The drafter runs draft_passes passes with draft_tokens tokens per
    sequence each: an autoregressive drafter has draft_passes = n_draft, draft_tokens = 1,
    a block drafter has draft_passes = 1, draft_tokens = n_draft + 1.
    """
    t_decode = forward_time(model, hw, batch, 1, ctx_len)
    t_verify = forward_time(model, hw, batch, n_draft + 1, ctx_len)
    t_draft = 0.0
    if draft is not None:
        t_draft = draft_passes * forward_time(draft, hw, batch, draft_tokens, ctx_len)
    return tau * t_decode / (t_verify + t_draft)
