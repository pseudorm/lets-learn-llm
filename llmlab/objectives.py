"""Training objectives beyond next-token prediction (notebook 10).

This module holds the reference code of notebook 10:

* ``Transformer``: a small pre-norm Transformer that takes any attention mask
  ("causal", "full", or a boolean tensor) and explicit position ids.
* Multi-token prediction (MTP) with sequential modules, as in DeepSeek-V3 §2.2:
  ``MTPModule``, ``MTPModel``, ``mtp_logits``, ``mtp_loss``.
* Masked diffusion (MDLM / LLaDA): ``mask_tokens``, ``subs_logits``,
  ``mdlm_loss``, ``mdlm_nelbo``, ``unmask_step``, ``mdlm_sample``.
* Block diffusion (BD3-LM): ``block_diffusion_mask``, ``BlockDiffusionDenoiser``.
  Notebook 19 builds its DFlash drafter on ``BlockDiffusionDenoiser``. Its
  ``cond`` argument adds extra vectors (for example target-model hidden
  states) to the embeddings of the noisy block.
* LLM-JEPA (arXiv 2509.14252): ``two_view_mask``, ``jepa_loss``, ``jepa_step_losses``.
* Evaluation helpers that give a NLL (or a NELBO, an upper bound on the NLL) in
  nats for each sequence, so all objectives use one scale.

Conventions: token ids are ``(B, T)`` long tensors. A boolean attention mask is
True where a query can attend to a key. The linear masking schedule is used
everywhere: a token is masked with probability ``t``, so the NELBO weight is
``1 / t``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# A small Transformer with any attention mask
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        assert d % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def _split_heads(self, x):
        """(B, T, d) -> (B, n_head, T, d / n_head)."""
        B, T, d_model = x.shape
        return x.view(B, T, self.n_head, d_model // self.n_head).transpose(1, 2)

    def forward(self, x, mask="causal"):
        B, T, d_model = x.shape
        q, k, v = self.qkv(x).split(d_model, dim=2)
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)
        if isinstance(mask, str):
            is_causal = mask == "causal"
            heads = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        else:
            if (
                mask.dim() == 3
            ):  # (B, T, T) -> (B, 1, T, T): the same mask for all heads
                mask = mask[:, None]
            heads = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        merged = heads.transpose(1, 2).reshape(B, T, d_model)  # undo _split_heads
        return self.proj(merged)


class Block(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.ln1, self.ln2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn = Attention(d, n_head)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False)
        )

    def forward(self, x, mask="causal"):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Token + learned position embeddings, ``n_layer`` pre-norm blocks, RMSNorm, tied head.

    forward(idx, mask, pos, add_emb, return_hidden):
      mask     "causal", "full", or a bool tensor (T, T) / (B, T, T), True = attend
      pos      position ids (T,) or (B, T). Default: 0 ... T-1
      add_emb  optional (B, T, d) tensor added to the input embeddings
      return_hidden  also return the last residual stream h (before the final norm)
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        d: int = 128,
        n_layer: int = 4,
        n_head: int = 4,
    ):
        super().__init__()
        self.vocab_size, self.block_size, self.d = vocab_size, block_size, d
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.wte.weight
        self.apply(self._init)
        # GPT-2 init: scale down the layers that write into the residual stream.
        residual_std = 0.02 / math.sqrt(2 * n_layer)
        for name, parameter in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(parameter, std=residual_std)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, idx, mask="causal", pos=None, add_emb=None, return_hidden=False):
        T = idx.size(1)
        if pos is None:
            pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        if add_emb is not None:
            x = x + add_emb
        for block in self.blocks:
            x = block(x, mask)
        logits = self.head(self.ln_f(x))
        return (logits, x) if return_hidden else logits


def num_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# ---------------------------------------------------------------------------
# Data helpers (character-level Tiny Shakespeare)
# ---------------------------------------------------------------------------
def char_data(text: str):
    """Return (train ids, val ids, chars, mask_id, pred_id). The special ids come after the characters."""
    chars = sorted(set(text))
    char_to_id = {char: index for index, char in enumerate(chars)}
    data = torch.tensor([char_to_id[char] for char in text], dtype=torch.long)
    n_train = int(0.9 * len(data))
    n_chars = len(chars)
    mask_id, pred_id = n_chars, n_chars + 1
    return data[:n_train], data[n_train:], chars, mask_id, pred_id


def random_windows(
    data: torch.Tensor, length: int, batch: int, generator=None
) -> torch.Tensor:
    """``batch`` random windows of ``length`` tokens. Returns (batch, length)."""
    starts = torch.randint(len(data) - length, (batch,), generator=generator)
    return torch.stack([data[start : start + length] for start in starts])


def val_windows(data: torch.Tensor, length: int, n: int) -> torch.Tensor:
    """n non-overlapping windows from the start of ``data``."""
    return data[: n * length].view(n, length)


# ---------------------------------------------------------------------------
# Multi-token prediction (DeepSeek-V3 §2.2)
# ---------------------------------------------------------------------------
class MTPModule(nn.Module):
    """One MTP depth: h'_i = M [RMSNorm(h_i); RMSNorm(Emb(t_{i+k}))], then one causal block."""

    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.norm_h = nn.RMSNorm(d)  # for h^{k-1}
        self.norm_e = nn.RMSNorm(d)  # for Emb(t_{i+k})
        self.norm_out = nn.RMSNorm(d)  # before the shared output head
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.block = Block(d, n_head)
        nn.init.normal_(self.proj.weight, std=0.02)


def mtp_logits(h_main, tokens, modules, embed, out_head):
    """Logits of each MTP depth.

    h_main  (B, T, d): the residual stream of the main model at positions 0 ... T-1
    tokens  (B, T+1): the window. The main model reads tokens[:, :T].
    Depth k returns (B, T-k, V). Row i predicts tokens[:, i+k+1].
    """
    T = h_main.size(1)
    depth_logits = []
    h = h_main  # h^0: (B, T, d)
    for k, module in enumerate(modules, start=1):
        # Emb(t_{i+k}) for i = 0 ... T-k-1: (B, T-k, d)
        next_embeddings = embed(tokens[:, k:T])
        # The last row of h^{k-1} has no token t_{i+k} inside the window.
        previous_h = h[:, : T - k]
        combined = torch.cat(
            [module.norm_h(previous_h), module.norm_e(next_embeddings)], dim=-1
        )  # (B, T-k, 2d)
        h = module.block(module.proj(combined))  # h^k: (B, T-k, d)
        depth_logits.append(out_head(module.norm_out(h)))
    return depth_logits


class MTPModel(nn.Module):
    """A main Transformer plus D sequential MTP modules that share its embedding and output head."""

    def __init__(self, vocab_size, block_size=64, d=128, n_layer=4, n_head=4, depth=1):
        super().__init__()
        self.trunk = Transformer(vocab_size, block_size, d, n_layer, n_head)
        self.mtp = nn.ModuleList([MTPModule(d, n_head) for _ in range(depth)])

    def forward(self, tokens):
        """tokens (B, T+1). Returns (main logits (B, T, V), [depth-k logits (B, T-k, V)])."""
        T = tokens.size(1) - 1
        logits, h = self.trunk(tokens[:, :T], return_hidden=True)
        depth_logits = mtp_logits(h, tokens, self.mtp, self.trunk.wte, self.trunk.head)
        return logits, depth_logits


def mtp_total_loss(main_logits, depth_logits, tokens, lam: float = 0.3):
    """Main next-token loss + lam * mean over depths of the depth-k loss (DeepSeek-V3 eq. 24-25).

    main_logits (B, T, V) predicts tokens[:, 1:T+1]. depth_logits[k-1] (B, T-k, V) predicts tokens[:, k+1:T+1].
    Returns (total, main, [depth-k losses]).
    """
    T = main_logits.size(1)
    V = main_logits.size(-1)
    main_targets = tokens[:, 1 : T + 1]
    main = F.cross_entropy(main_logits.reshape(-1, V), main_targets.reshape(-1))
    depth_losses = []
    for k, logits in enumerate(depth_logits, start=1):
        targets = tokens[:, k + 1 : T + 1]
        depth_losses.append(F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1)))
    if not depth_losses:
        return main, main, depth_losses
    total = main + lam * sum(depth_losses) / len(depth_losses)
    return total, main, depth_losses


def mtp_loss(model: MTPModel, tokens, lam: float = 0.3):
    return mtp_total_loss(*model(tokens), tokens, lam)


# ---------------------------------------------------------------------------
# Masked diffusion (MDLM / LLaDA)
# ---------------------------------------------------------------------------
def mask_tokens(x, t, mask_id, generator=None):
    """Forward process: mask each token with probability t. t has shape (B,) or (B, T).

    Returns (x_t, is_masked), both (B, T).
    """
    if t.dim() < x.dim():
        t = t[:, None]  # (B, 1): one noise level for each row
    is_masked = torch.rand(x.shape, generator=generator, device=x.device) < t
    x_t = torch.where(is_masked, torch.full_like(x, mask_id), x)
    return x_t, is_masked


def subs_logits(logits, mask_id):
    """SUBS "zero masking probabilities": the model never predicts the mask token."""
    logits = logits.clone()
    logits[..., mask_id] = float("-inf")
    return logits


def mdlm_loss(logits, x0, is_masked, t):
    """Monte Carlo NELBO per token: mean over the batch of (1/t) * sum of masked NLL, divided by T.

    logits (B, T, V) with the mask logit already at -inf, x0 (B, T), is_masked (B, T), t (B,) or (B, T).
    """
    if t.dim() < x0.dim():
        t = t[:, None].expand_as(x0)
    # cross_entropy wants the classes in dim 1: (B, V, T).
    nll = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")  # (B, T)
    nelbo_per_row = (nll * is_masked / t).sum(1)  # (B,)
    return nelbo_per_row.mean() / x0.size(1)


def mdlm_train_loss(model, x0, mask_id, t_min=1e-3):
    """One Monte Carlo sample of the MDLM loss: one random t for each row."""
    t = torch.rand(x0.size(0), device=x0.device).clamp_min(t_min)
    xt, is_masked = mask_tokens(x0, t, mask_id)
    logits = subs_logits(model(xt, mask="full"), mask_id)
    return mdlm_loss(logits, x0, is_masked, t)


@torch.no_grad()
def mdlm_nelbo(model, x0, mask_id, n_t: int = 16, seed: int = 0):
    """NELBO in nats for each sequence (an upper bound on -log p(x0)). Stratified t, n_t samples."""
    generator = torch.Generator(device=x0.device).manual_seed(seed)
    B = x0.size(0)
    total = torch.zeros(B, device=x0.device)
    for stratum in range(n_t):
        # Stratified sampling: one t in each interval [stratum / n_t, (stratum + 1) / n_t).
        uniform = torch.rand(B, generator=generator, device=x0.device)
        t = ((stratum + uniform) / n_t).clamp_min(1e-4)
        xt, is_masked = mask_tokens(x0, t, mask_id, generator=generator)
        logits = subs_logits(model(xt, mask="full"), mask_id)
        nll = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")
        total += (nll * is_masked).sum(1) / t
    return total / n_t


def unmask_step(
    xt, logits, n_reveal, mask_id, strategy="random", temperature=1.0, generator=None
):
    """Reveal n_reveal masked tokens in each row. Unmasked tokens are carried over unchanged.

    strategy "random": random masked positions. "confidence": the masked positions where the
    sampled token has the highest probability (LLaDA low-confidence remasking).
    """
    probs = F.softmax(subs_logits(logits, mask_id) / temperature, dim=-1)  # (B, T, V)
    B, T, V = probs.shape
    # multinomial takes a 2-D input: one row of probabilities for each position.
    flat_probs = probs.reshape(B * T, V)
    sampled = torch.multinomial(flat_probs, 1, generator=generator).view(B, T)
    is_masked = xt == mask_id
    if strategy == "random":
        score = torch.rand(B, T, generator=generator, device=xt.device)
    elif strategy == "confidence":
        score = probs.gather(-1, sampled[..., None]).squeeze(-1)  # p(sampled token)
    else:
        raise ValueError(strategy)
    # All scores are in [0, 1], so an unmasked position with -1 never wins.
    score = score.masked_fill(~is_masked, -1.0)
    n_to_reveal = min(int(n_reveal), T)
    reveal = torch.zeros_like(is_masked)
    if n_to_reveal > 0:
        top_positions = score.topk(n_to_reveal, dim=1).indices  # (B, n_to_reveal)
        reveal.scatter_(1, top_positions, True)
    # A row with fewer masks than n_reveal also picks unmasked positions: drop them.
    reveal &= is_masked
    return torch.where(reveal, sampled, xt)


def reveal_schedule(L: int, steps: int):
    """How many tokens to reveal at each step, so that all L are revealed after ``steps`` steps."""
    # revealed_after[s] = the number of tokens revealed after step s + 1.
    revealed_after = [round(L * (step + 1) / steps) for step in range(steps)]
    revealed_before = [0] + revealed_after[:-1]
    return [after - before for before, after in zip(revealed_before, revealed_after)]


@torch.no_grad()
def mdlm_sample(
    model, n, T, steps, mask_id, strategy="random", temperature=1.0, seed=0
):
    """n samples of T tokens. Start from all masks and unmask in ``steps`` steps."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.full((n, T), mask_id, dtype=torch.long, device=device)
    for n_reveal in reveal_schedule(T, steps):
        logits = model(x, mask="full")
        x = unmask_step(x, logits, n_reveal, mask_id, strategy, temperature, generator)
    return x


# ---------------------------------------------------------------------------
# Block diffusion (BD3-LM)
# ---------------------------------------------------------------------------
def block_diffusion_mask(n: int, block_size: int, device=None):
    """The (2n, 2n) training mask of BD3-LM for the input x_t ⊕ x0 (Arriola et al. 2025, Suppl. B.6).

    Noisy tokens see their own noisy block and the clean blocks before it. Clean tokens are block-causal.
    """
    index = torch.arange(2 * n, device=device)
    is_clean = index >= n
    position = torch.where(is_clean, index - n, index)  # 0 ... n-1 in both halves
    block = position // block_size
    # Rows are queries and columns are keys: (2n, 1) against (1, 2n) gives (2n, 2n).
    query_block = block[:, None]
    key_block = block[None, :]
    query_clean = is_clean[:, None]
    key_clean = is_clean[None, :]
    block_diagonal = (query_block == key_block) & (query_clean == key_clean)
    offset_block_causal = (query_block > key_block) & ~query_clean & key_clean
    block_causal = (query_block >= key_block) & query_clean & key_clean
    return block_diagonal | offset_block_causal | block_causal


def context_block_mask(n_ctx: int, block_size: int, device=None):
    """Mask for [clean context (n_ctx) ; one noisy block]: block-causal context, the block sees everything."""
    n = n_ctx + block_size
    block = torch.arange(n, device=device) // block_size
    return block[:, None] >= block[None, :]


class BlockDiffusionDenoiser(nn.Module):
    """A masked block-diffusion LM: autoregressive over blocks, masked diffusion inside a block.

    loss(x)                      training loss (NELBO per token) with the vectorized x_t ⊕ x0 input
    nelbo(x)                     NELBO in nats for each sequence
    block_logits(ctx, noisy)     logits for one noisy block after a clean context (mask logit at -inf)
    sample(ctx, n_blocks, steps) generate blocks one at a time
    The optional ``cond`` (B, block_size, d) is added to the input embeddings of the noisy block.
    """

    def __init__(
        self, vocab_size, mask_id, block_size=8, max_len=64, d=128, n_layer=4, n_head=4
    ):
        super().__init__()
        self.mask_id, self.block_size = mask_id, block_size
        self.net = Transformer(vocab_size, max_len, d, n_layer, n_head)

    def _noisy_and_t(self, x, generator=None, t_blocks=None):
        """Mask x with one noise level for each block. Returns (x_t, is_masked, t), all (B, T)."""
        B, T = x.shape
        n_blocks = T // self.block_size
        if t_blocks is None:
            t_blocks = torch.rand(B, n_blocks, generator=generator, device=x.device)
            t_blocks = t_blocks.clamp_min(1e-3)
        t = t_blocks.repeat_interleave(self.block_size, dim=1)  # (B, T)
        xt, is_masked = mask_tokens(x, t, self.mask_id, generator=generator)
        return xt, is_masked, t

    def forward_train(self, xt, x):
        """Logits (B, T, V) for the noisy half of x_t ⊕ x0, in one forward pass."""
        T = x.size(1)
        pos = torch.arange(T, device=x.device).repeat(2)  # both halves use 0 ... T-1
        mask = block_diffusion_mask(T, self.block_size, device=x.device)
        logits = self.net(torch.cat([xt, x], 1), mask=mask, pos=pos)
        return subs_logits(logits[:, :T], self.mask_id)

    def loss(self, x):
        xt, is_masked, t = self._noisy_and_t(x)
        return mdlm_loss(self.forward_train(xt, x), x, is_masked, t)

    @torch.no_grad()
    def nelbo(self, x, n_t: int = 16, seed: int = 0):
        generator = torch.Generator(device=x.device).manual_seed(seed)
        B, T = x.shape
        n_blocks = T // self.block_size
        total = torch.zeros(B, device=x.device)
        for stratum in range(n_t):
            # Stratified t, independent for each block.
            uniform = torch.rand(B, n_blocks, generator=generator, device=x.device)
            t_blocks = ((stratum + uniform) / n_t).clamp_min(1e-4)
            xt, is_masked, t = self._noisy_and_t(
                x, generator=generator, t_blocks=t_blocks
            )
            logits = self.forward_train(xt, x)
            nll = F.cross_entropy(logits.transpose(1, 2), x, reduction="none")
            total += (nll * is_masked / t).sum(1)
        return total / n_t

    def block_logits(self, ctx, noisy, cond=None):
        """ctx (B, c) clean with c a multiple of block_size (c can be 0), noisy (B, block_size)."""
        n_ctx = ctx.size(1)
        extra_embeddings = None
        if cond is not None:
            # Nothing is added to the context, only to the noisy block.
            no_cond = cond.new_zeros(cond.size(0), n_ctx, cond.size(-1))
            extra_embeddings = torch.cat([no_cond, cond], 1)
        mask = context_block_mask(n_ctx, noisy.size(1), device=noisy.device)
        logits = self.net(
            torch.cat([ctx, noisy], 1), mask=mask, add_emb=extra_embeddings
        )
        return subs_logits(logits[:, n_ctx:], self.mask_id)

    @torch.no_grad()
    def sample_block(
        self,
        ctx,
        steps,
        strategy="confidence",
        temperature=1.0,
        cond=None,
        generator=None,
    ):
        """Generate one block after the clean context ctx, in ``steps`` unmasking steps."""
        block_shape = (ctx.size(0), self.block_size)
        x = torch.full(block_shape, self.mask_id, dtype=torch.long, device=ctx.device)
        for n_reveal in reveal_schedule(self.block_size, steps):
            logits = self.block_logits(ctx, x, cond)
            x = unmask_step(
                x, logits, n_reveal, self.mask_id, strategy, temperature, generator
            )
        return x

    @torch.no_grad()
    def sample(
        self, ctx, n_blocks, steps, strategy="confidence", temperature=1.0, seed=0
    ):
        """Append n_blocks blocks to ctx (B, c), c a multiple of block_size. One block at a time."""
        generator = torch.Generator(device=ctx.device).manual_seed(seed)
        # The longest context (whole blocks) that leaves room for one noisy block
        # inside the position embeddings of the network.
        max_ctx_blocks = (self.net.block_size - self.block_size) // self.block_size
        max_ctx = max_ctx_blocks * self.block_size
        for _ in range(n_blocks):
            context = ctx[:, -max_ctx:] if ctx.size(1) > max_ctx else ctx
            new_block = self.sample_block(
                context, steps, strategy, temperature, generator=generator
            )
            ctx = torch.cat([ctx, new_block], 1)
        return ctx


# ---------------------------------------------------------------------------
# LLM-JEPA (Huang, LeCun, Balestriero 2025, arXiv 2509.14252)
# ---------------------------------------------------------------------------
def two_view_mask(n_text: int, n_code: int, device=None):
    """Causal inside each view, no attention between the views (paper §3.2)."""
    n = n_text + n_code
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    text_causal = torch.ones(n_text, n_text, dtype=torch.bool, device=device).tril()
    code_causal = torch.ones(n_code, n_code, dtype=torch.bool, device=device).tril()
    mask[:n_text, :n_text] = text_causal
    mask[n_text:, n_text:] = code_causal
    return mask


def jepa_loss(pred, target):
    """1 - cosine similarity, averaged over the batch (paper §3.1: the metric is the cosine similarity)."""
    return (1 - F.cosine_similarity(pred, target, dim=-1)).mean()


def jepa_embeddings(model: Transformer, text, code, pred_id: int, k_pred: int = 1):
    """Pred(Enc(Text)) and Enc(Code) in ONE forward pass with the two-view mask.

    Text gets k_pred [PRED] tokens at the end. Each view restarts its position ids at 0.
    The embedding of a view is the final-norm hidden state of its last token.
    """
    B = text.size(0)
    if k_pred:
        pred_tokens = torch.full(
            (B, k_pred), pred_id, dtype=torch.long, device=text.device
        )
        text = torch.cat([text, pred_tokens], 1)
    n_text, n_code = text.size(1), code.size(1)
    pos = torch.cat([torch.arange(n_text), torch.arange(n_code)]).to(text.device)
    _, h = model(
        torch.cat([text, code], 1),
        mask=two_view_mask(n_text, n_code, text.device),
        pos=pos,
        return_hidden=True,
    )
    h = model.ln_f(h)
    pred_embedding = h[:, n_text - 1]  # the last token of Text (a [PRED] token)
    code_embedding = h[:, -1]  # the last token of Code
    return pred_embedding, code_embedding


def jepa_step_losses(
    model: Transformer,
    window,
    pred_id: int,
    split: int,
    lam: float = 1.0,
    k_pred: int = 1,
):
    """LLM-JEPA loss on a window: next-token loss on the whole window + lam * JEPA(text -> code).

    Text = window[:, :split] (context), Code = window[:, split:] (continuation), as in the
    paper's HellaSwag setup (§5.1). Two forward passes: one causal, one packed two-view.
    """
    logits = model(window[:, :-1])
    vocab_size = logits.size(-1)
    ntp = F.cross_entropy(logits.reshape(-1, vocab_size), window[:, 1:].reshape(-1))
    text, code = window[:, :split], window[:, split:]
    pred_embedding, code_embedding = jepa_embeddings(model, text, code, pred_id, k_pred)
    jepa = jepa_loss(pred_embedding, code_embedding)
    return ntp + lam * jepa, ntp, jepa


# ---------------------------------------------------------------------------
# Evaluation: NLL (or NELBO) in nats for each sequence
# ---------------------------------------------------------------------------
@torch.no_grad()
def ar_nll(model, x, first_token_logp=None):
    """Exact -log p(x) for each sequence with a causal model. Token 0 uses first_token_logp (V,), if given."""
    logits = model(x[:, :-1])
    token_nll = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
    nll = token_nll.sum(1)  # (B,)
    if first_token_logp is not None:
        nll = nll - first_token_logp[x[:, 0]]
    return nll


def unigram_logp(train: torch.Tensor, vocab_size: int):
    """Log of the token frequencies in ``train``, with add-one smoothing. Shape (vocab_size,)."""
    counts = torch.bincount(train, minlength=vocab_size).float() + 1
    return (counts / counts.sum()).log()


def train_loop(loss_fn, params, steps, lr=3e-3, log_every=None, clip=1.0):
    """AdamW + one-cycle schedule. loss_fn(step) returns a scalar loss. Returns the list of losses."""
    params = list(params)
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    losses = []
    for step in range(steps):
        loss = loss_fn(step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            mean_loss = sum(losses[-log_every:]) / log_every
            print(f"  step {step + 1:4d}  loss {mean_loss:.3f}")
    return losses
