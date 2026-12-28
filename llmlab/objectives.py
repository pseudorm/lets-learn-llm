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

    def forward(self, x, mask="causal"):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if isinstance(mask, str):
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(mask == "causal"))
        else:
            if mask.dim() == 3:                       # (B, T, T) -> (B, 1, T, T)
                mask = mask[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.ln1, self.ln2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn = Attention(d, n_head)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))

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

    def __init__(self, vocab_size: int, block_size: int = 64, d: int = 128, n_layer: int = 4, n_head: int = 4):
        super().__init__()
        self.vocab_size, self.block_size, self.d = vocab_size, block_size, d
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.wte.weight
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, mask="causal", pos=None, add_emb=None, return_hidden=False):
        T = idx.size(1)
        if pos is None:
            pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        if add_emb is not None:
            x = x + add_emb
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.head(self.ln_f(x))
        return (logits, x) if return_hidden else logits


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Data helpers (character-level Tiny Shakespeare)
# ---------------------------------------------------------------------------
def char_data(text: str):
    """Return (train ids, val ids, chars, mask_id, pred_id). The special ids come after the characters."""
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    V = len(chars)
    return data[:n], data[n:], chars, V, V + 1


def random_windows(data: torch.Tensor, length: int, batch: int, generator=None) -> torch.Tensor:
    ix = torch.randint(len(data) - length, (batch,), generator=generator)
    return torch.stack([data[i:i + length] for i in ix])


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
        self.norm_h, self.norm_e, self.norm_out = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(d)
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
    out, h = [], h_main
    for k, m in enumerate(modules, start=1):
        e = embed(tokens[:, k:T])                                   # Emb(t_{i+k}) for i = 0 ... T-k-1
        h = m.proj(torch.cat([m.norm_h(h[:, : T - k]), m.norm_e(e)], dim=-1))
        h = m.block(h)
        out.append(out_head(m.norm_out(h)))
    return out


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
        return logits, mtp_logits(h, tokens, self.mtp, self.trunk.wte, self.trunk.head)


def mtp_total_loss(main_logits, depth_logits, tokens, lam: float = 0.3):
    """Main next-token loss + lam * mean over depths of the depth-k loss (DeepSeek-V3 eq. 24-25).

    main_logits (B, T, V) predicts tokens[:, 1:T+1]. depth_logits[k-1] (B, T-k, V) predicts tokens[:, k+1:T+1].
    Returns (total, main, [depth-k losses]).
    """
    T = main_logits.size(1)
    V = main_logits.size(-1)
    main = F.cross_entropy(main_logits.reshape(-1, V), tokens[:, 1:T + 1].reshape(-1))
    depth = [F.cross_entropy(lg.reshape(-1, V), tokens[:, k + 1:T + 1].reshape(-1))
             for k, lg in enumerate(depth_logits, start=1)]
    total = main + lam * sum(depth) / len(depth) if depth else main
    return total, main, depth


def mtp_loss(model: MTPModel, tokens, lam: float = 0.3):
    return mtp_total_loss(*model(tokens), tokens, lam)


# ---------------------------------------------------------------------------
# Masked diffusion (MDLM / LLaDA)
# ---------------------------------------------------------------------------
def mask_tokens(x, t, mask_id, generator=None):
    """Forward process: mask each token with probability t. t has shape (B,) or (B, T)."""
    t = t if t.dim() == x.dim() else t[:, None]
    is_masked = torch.rand(x.shape, generator=generator, device=x.device) < t
    return torch.where(is_masked, torch.full_like(x, mask_id), x), is_masked


def subs_logits(logits, mask_id):
    """SUBS "zero masking probabilities": the model never predicts the mask token."""
    logits = logits.clone()
    logits[..., mask_id] = float("-inf")
    return logits


def mdlm_loss(logits, x0, is_masked, t):
    """Monte Carlo NELBO per token: mean over the batch of (1/t) * sum of masked NLL, divided by T.

    logits (B, T, V) with the mask logit already at -inf, x0 (B, T), is_masked (B, T), t (B,) or (B, T).
    """
    t = t if t.dim() == x0.dim() else t[:, None].expand_as(x0)
    nll = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")      # (B, T)
    return (nll * is_masked / t).sum(1).mean() / x0.size(1)


def mdlm_train_loss(model, x0, mask_id, t_min=1e-3):
    t = torch.rand(x0.size(0), device=x0.device).clamp_min(t_min)
    xt, m = mask_tokens(x0, t, mask_id)
    return mdlm_loss(subs_logits(model(xt, mask="full"), mask_id), x0, m, t)


@torch.no_grad()
def mdlm_nelbo(model, x0, mask_id, n_t: int = 16, seed: int = 0):
    """NELBO in nats for each sequence (an upper bound on -log p(x0)). Stratified t, n_t samples."""
    g = torch.Generator(device=x0.device).manual_seed(seed)
    B = x0.size(0)
    total = torch.zeros(B, device=x0.device)
    for j in range(n_t):
        t = ((j + torch.rand(B, generator=g, device=x0.device)) / n_t).clamp_min(1e-4)
        xt, m = mask_tokens(x0, t, mask_id, generator=g)
        logits = subs_logits(model(xt, mask="full"), mask_id)
        nll = F.cross_entropy(logits.transpose(1, 2), x0, reduction="none")
        total += (nll * m).sum(1) / t
    return total / n_t


def unmask_step(xt, logits, n_reveal, mask_id, strategy="random", temperature=1.0, generator=None):
    """Reveal n_reveal masked tokens in each row. Unmasked tokens are carried over unchanged.

    strategy "random": random masked positions. "confidence": the masked positions where the
    sampled token has the highest probability (LLaDA low-confidence remasking).
    """
    probs = F.softmax(subs_logits(logits, mask_id) / temperature, dim=-1)
    B, T, V = probs.shape
    sampled = torch.multinomial(probs.reshape(-1, V), 1, generator=generator).view(B, T)
    is_masked = xt == mask_id
    if strategy == "random":
        score = torch.rand(B, T, generator=generator, device=xt.device)
    elif strategy == "confidence":
        score = probs.gather(-1, sampled[..., None]).squeeze(-1)
    else:
        raise ValueError(strategy)
    score = score.masked_fill(~is_masked, -1.0)
    k = min(int(n_reveal), T)
    reveal = torch.zeros_like(is_masked)
    if k > 0:
        top = score.topk(k, dim=1).indices
        reveal.scatter_(1, top, True)
    reveal &= is_masked
    return torch.where(reveal, sampled, xt)


def reveal_schedule(L: int, steps: int):
    """How many tokens to reveal at each step, so that all L are revealed after ``steps`` steps."""
    edges = [round(L * (i + 1) / steps) for i in range(steps)]
    return [b - a for a, b in zip([0] + edges[:-1], edges)]


@torch.no_grad()
def mdlm_sample(model, n, T, steps, mask_id, strategy="random", temperature=1.0, seed=0):
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.full((n, T), mask_id, dtype=torch.long, device=device)
    for k in reveal_schedule(T, steps):
        x = unmask_step(x, model(x, mask="full"), k, mask_id, strategy, temperature, g)
    return x


# ---------------------------------------------------------------------------
# Block diffusion (BD3-LM)
# ---------------------------------------------------------------------------
def block_diffusion_mask(n: int, block_size: int, device=None):
    """The (2n, 2n) training mask of BD3-LM for the input x_t ⊕ x0 (Arriola et al. 2025, Suppl. B.6).

    Noisy tokens see their own noisy block and the clean blocks before it. Clean tokens are block-causal.
    """
    i = torch.arange(2 * n, device=device)
    is_clean = i >= n
    blk = torch.where(is_clean, i - n, i) // block_size
    qc, kc = is_clean[:, None], is_clean[None, :]
    qb, kb = blk[:, None], blk[None, :]
    block_diag = (qb == kb) & (qc == kc)
    offset_block_causal = (qb > kb) & ~qc & kc
    block_causal = (qb >= kb) & qc & kc
    return block_diag | offset_block_causal | block_causal


def context_block_mask(n_ctx: int, block_size: int, device=None):
    """Mask for [clean context (n_ctx) ; one noisy block]: block-causal context, the block sees everything."""
    n = n_ctx + block_size
    i = torch.arange(n, device=device)
    blk = i // block_size
    m = blk[:, None] >= blk[None, :]
    return m


class BlockDiffusionDenoiser(nn.Module):
    """A masked block-diffusion LM: autoregressive over blocks, masked diffusion inside a block.

    loss(x)                      training loss (NELBO per token) with the vectorized x_t ⊕ x0 input
    nelbo(x)                     NELBO in nats for each sequence
    block_logits(ctx, noisy)     logits for one noisy block after a clean context (mask logit at -inf)
    sample(ctx, n_blocks, steps) generate blocks one at a time
    The optional ``cond`` (B, block_size, d) is added to the input embeddings of the noisy block.
    """

    def __init__(self, vocab_size, mask_id, block_size=8, max_len=64, d=128, n_layer=4, n_head=4):
        super().__init__()
        self.mask_id, self.block_size = mask_id, block_size
        self.net = Transformer(vocab_size, max_len, d, n_layer, n_head)

    def _noisy_and_t(self, x, generator=None, t_blocks=None):
        B, T = x.shape
        nb = T // self.block_size
        if t_blocks is None:
            t_blocks = torch.rand(B, nb, generator=generator, device=x.device).clamp_min(1e-3)
        t = t_blocks.repeat_interleave(self.block_size, dim=1)                 # (B, T)
        xt, m = mask_tokens(x, t, self.mask_id, generator=generator)
        return xt, m, t

    def forward_train(self, xt, x):
        T = x.size(1)
        pos = torch.arange(T, device=x.device).repeat(2)
        mask = block_diffusion_mask(T, self.block_size, device=x.device)
        logits = self.net(torch.cat([xt, x], 1), mask=mask, pos=pos)[:, :T]
        return subs_logits(logits, self.mask_id)

    def loss(self, x):
        xt, m, t = self._noisy_and_t(x)
        return mdlm_loss(self.forward_train(xt, x), x, m, t)

    @torch.no_grad()
    def nelbo(self, x, n_t: int = 16, seed: int = 0):
        g = torch.Generator(device=x.device).manual_seed(seed)
        B, T = x.shape
        nb = T // self.block_size
        total = torch.zeros(B, device=x.device)
        for j in range(n_t):
            tb = ((j + torch.rand(B, nb, generator=g, device=x.device)) / n_t).clamp_min(1e-4)
            xt, m, t = self._noisy_and_t(x, generator=g, t_blocks=tb)
            nll = F.cross_entropy(self.forward_train(xt, x).transpose(1, 2), x, reduction="none")
            total += (nll * m / t).sum(1)
        return total / n_t

    def block_logits(self, ctx, noisy, cond=None):
        """ctx (B, c) clean with c a multiple of block_size (c can be 0), noisy (B, block_size)."""
        c, L = ctx.size(1), noisy.size(1)
        add = None
        if cond is not None:
            add = torch.cat([cond.new_zeros(cond.size(0), c, cond.size(-1)), cond], 1)
        mask = context_block_mask(c, L, device=noisy.device)
        logits = self.net(torch.cat([ctx, noisy], 1), mask=mask, add_emb=add)[:, c:]
        return subs_logits(logits, self.mask_id)

    @torch.no_grad()
    def sample_block(self, ctx, steps, strategy="confidence", temperature=1.0, cond=None, generator=None):
        x = torch.full((ctx.size(0), self.block_size), self.mask_id, dtype=torch.long, device=ctx.device)
        for k in reveal_schedule(self.block_size, steps):
            x = unmask_step(x, self.block_logits(ctx, x, cond), k, self.mask_id, strategy, temperature, generator)
        return x

    @torch.no_grad()
    def sample(self, ctx, n_blocks, steps, strategy="confidence", temperature=1.0, seed=0):
        """Append n_blocks blocks to ctx (B, c), c a multiple of block_size. One block at a time."""
        g = torch.Generator(device=ctx.device).manual_seed(seed)
        keep = (self.net.block_size - self.block_size) // self.block_size * self.block_size
        for _ in range(n_blocks):
            window = ctx[:, -keep:] if ctx.size(1) > keep else ctx
            ctx = torch.cat([ctx, self.sample_block(window, steps, strategy, temperature, generator=g)], 1)
        return ctx


# ---------------------------------------------------------------------------
# LLM-JEPA (Huang, LeCun, Balestriero 2025, arXiv 2509.14252)
# ---------------------------------------------------------------------------
def two_view_mask(n_text: int, n_code: int, device=None):
    """Causal inside each view, no attention between the views (paper §3.2)."""
    n = n_text + n_code
    m = torch.zeros(n, n, dtype=torch.bool, device=device)
    m[:n_text, :n_text] = torch.ones(n_text, n_text, dtype=torch.bool, device=device).tril()
    m[n_text:, n_text:] = torch.ones(n_code, n_code, dtype=torch.bool, device=device).tril()
    return m


def jepa_loss(pred, target):
    """1 - cosine similarity, averaged over the batch (paper §3.1: the metric is the cosine similarity)."""
    return (1 - F.cosine_similarity(pred, target, dim=-1)).mean()


def jepa_embeddings(model: Transformer, text, code, pred_id: int, k_pred: int = 1):
    """Pred(Enc(Text)) and Enc(Code) in ONE forward pass with the two-view mask.

    Text gets k_pred [PRED] tokens at the end. Each view restarts its position ids at 0.
    The embedding of a view is the final-norm hidden state of its last token.
    """
    B, nt = text.shape
    nc = code.size(1)
    if k_pred:
        text = torch.cat([text, torch.full((B, k_pred), pred_id, dtype=torch.long, device=text.device)], 1)
    n1 = text.size(1)
    pos = torch.cat([torch.arange(n1), torch.arange(nc)]).to(text.device)
    _, h = model(torch.cat([text, code], 1), mask=two_view_mask(n1, nc, text.device), pos=pos, return_hidden=True)
    h = model.ln_f(h)
    return h[:, n1 - 1], h[:, -1]


def jepa_step_losses(model: Transformer, window, pred_id: int, split: int, lam: float = 1.0, k_pred: int = 1):
    """LLM-JEPA loss on a window: next-token loss on the whole window + lam * JEPA(text -> code).

    Text = window[:, :split] (context), Code = window[:, split:] (continuation), as in the
    paper's HellaSwag setup (§5.1). Two forward passes: one causal, one packed two-view.
    """
    logits = model(window[:, :-1])
    ntp = F.cross_entropy(logits.reshape(-1, logits.size(-1)), window[:, 1:].reshape(-1))
    p, c = jepa_embeddings(model, window[:, :split], window[:, split:], pred_id, k_pred)
    j = jepa_loss(p, c)
    return ntp + lam * j, ntp, j


# ---------------------------------------------------------------------------
# Evaluation: NLL (or NELBO) in nats for each sequence
# ---------------------------------------------------------------------------
@torch.no_grad()
def ar_nll(model, x, first_token_logp=None):
    """Exact -log p(x) for each sequence with a causal model. Token 0 uses first_token_logp (V,), if given."""
    logits = model(x[:, :-1])
    nll = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").sum(1)
    if first_token_logp is not None:
        nll = nll - first_token_logp[x[:, 0]]
    return nll


def unigram_logp(train: torch.Tensor, vocab_size: int):
    counts = torch.bincount(train, minlength=vocab_size).float() + 1
    return (counts / counts.sum()).log()


def train_loop(loss_fn, params, steps, lr=3e-3, log_every=None, clip=1.0):
    """AdamW + one-cycle schedule. loss_fn(step) returns a scalar loss. Returns the list of losses."""
    params = list(params)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    losses = []
    for step in range(steps):
        loss = loss_fn(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            print(f"  step {step + 1:4d}  loss {sum(losses[-log_every:]) / log_every:.3f}")
    return losses
