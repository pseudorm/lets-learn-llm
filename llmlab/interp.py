"""Interpretability helpers for notebook 24 (and notebook 25, which can copy them).

The helpers work with three kinds of model:

* a Hugging Face Llama-style model (``model.model.layers``, for example SmolLM2-135M),
* a Hugging Face GPT-2 (``model.transformer.h``),
* ``llmlab.gpt.GPT`` (``model.blocks``).

Main parts:

* ``add_hook``: a context manager that registers a forward hook (or pre-hook) and
  always removes it, also after an exception.
* ``get_residuals``: the residual stream before block 0 and after each block,
  collected with forward hooks. ``stop_at`` stops the forward pass early.
* ``logit_lens`` and ``TunedLens`` (Belrose et al., 2023).
* ``repeated_tokens``, ``induction_scores``, ``prev_token_scores``,
  ``gpt_attention_patterns``, ``ablate_heads`` (Olsson et al., 2022).
* ``train_probe`` (logistic regression) and ``patch_residual`` (activation patching).
* ``TopKSAE``, ``ReLUSAE``, ``train_sae`` (Bricken et al., 2023; Gao et al., 2024).
* ``add_steering`` (activation addition, Turner et al., 2023).
* ``wikitext_ids``: token ids of WikiText-2 for the experiments.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, suppress

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- model parts
def blocks(model) -> nn.ModuleList:
    """The list of Transformer blocks of a supported model."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # Llama, Qwen, SmolLM2
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):  # GPT-2
        return model.transformer.h
    if hasattr(model, "blocks"):  # llmlab.gpt.GPT
        return model.blocks
    raise ValueError(f"unsupported model type {type(model).__name__}")


def final_norm(model) -> nn.Module:
    """The norm before the unembedding of a supported model."""
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    if hasattr(model, "transformer"):
        return model.transformer.ln_f
    return model.ln_f


def unembed(model) -> nn.Module:
    """The unembedding W_U of a supported model."""
    return model.lm_head


def _out_tensor(out):
    """A block returns a tensor or a tuple whose first item is the hidden state."""
    return out[0] if isinstance(out, tuple) else out


def _replace_out(out, new):
    """The output of a block in the same form as out (tensor or tuple), with new as the hidden state."""
    if isinstance(out, tuple):
        return (new, *out[1:])
    return new


def _logits(model, ids):
    """The logits of a Hugging Face model or of llmlab.gpt.GPT."""
    out = model(ids)
    if isinstance(out, tuple):  # llmlab.gpt.GPT returns (logits, loss)
        return out[0]
    return out.logits


def wikitext_ids(
    tok, split: str = "train", n_tokens: int = 4096, n_lines: int = 6000
) -> list[int]:
    """The first n_tokens token ids of WikiText-2 (raw).

    The text is joined from the first n_lines lines of the split.
    """
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(dataset["text"][:n_lines])
    ids = tok(text, verbose=False).input_ids
    if len(ids) < n_tokens:
        raise ValueError(f"only {len(ids)} tokens: increase n_lines")
    return ids[:n_tokens]


# ---------------------------------------------------------------- hooks
@contextmanager
def add_hook(module: nn.Module, fn, kind: str = "forward"):
    """Register fn on module for the time of the with-block.

    kind="forward": fn(module, inputs, output) -> None or a new output.
    kind="pre":     fn(module, inputs) -> None or new inputs (a tuple).
    The hook is removed when the block ends, also after an exception.
    """
    if kind == "forward":
        handle = module.register_forward_hook(fn)
    elif kind == "pre":
        handle = module.register_forward_pre_hook(fn)
    else:
        raise ValueError("kind must be 'forward' or 'pre'")
    try:
        yield handle
    finally:
        handle.remove()


class StopForward(Exception):
    """Raised inside a hook to stop a forward pass after the layers that you need."""


@torch.no_grad()
def get_residuals(model, ids: torch.Tensor, stop_at: int | None = None) -> torch.Tensor:
    """The residual stream of model on ids (B, T).

    Returns a tensor (n + 1, B, T, d). Index 0 is the input of block 0 (the embeddings).
    Index l is the output of block l - 1. With stop_at = n, the forward pass stops after
    block n - 1, so the final norm and the unembedding do not run.
    For a Hugging Face model, index l is hidden_states[l] for l < L. The last
    hidden_states of Hugging Face is after the final norm, index L here is before it.
    """
    layers = blocks(model)
    n_blocks = len(layers) if stop_at is None else stop_at
    residuals: list[torch.Tensor] = []

    def record_embeddings(module, args, kwargs=None):
        # Some models give the hidden state as a keyword argument.
        residuals.append(args[0] if args else kwargs["hidden_states"])

    def record_block_output(module, inputs, out):
        residuals.append(_out_tensor(out))
        if stop_at is not None and len(residuals) == n_blocks + 1:
            raise StopForward

    with ExitStack() as stack:
        handle = layers[0].register_forward_pre_hook(
            record_embeddings, with_kwargs=True
        )
        stack.callback(handle.remove)
        for block in layers[:n_blocks]:
            stack.enter_context(add_hook(block, record_block_output))
        with suppress(StopForward):
            _logits(model, ids)
    return torch.stack(residuals[: n_blocks + 1])


@torch.no_grad()
def get_components(
    model, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the residual stream of a Llama-style HF model into its parts.

    Returns (embed, attn, mlp): embed (B, T, d) is the input of block 0, attn and mlp are
    (L, B, T, d): what the attention and the MLP of each block add to the stream.
    Their sum embed + attn.sum(0) + mlp.sum(0) is the residual before the final norm.
    """
    layers = blocks(model)
    embeddings, attn_outputs, mlp_outputs = [], [], []

    def record_embeddings(module, args, kwargs):
        embeddings.append(args[0] if args else kwargs["hidden_states"])

    def record_attention(module, inputs, out):
        attn_outputs.append(_out_tensor(out))  # attention returns (output, weights)

    def record_mlp(module, inputs, out):
        mlp_outputs.append(out)

    with ExitStack() as stack:
        handle = layers[0].register_forward_pre_hook(
            record_embeddings, with_kwargs=True
        )
        stack.callback(handle.remove)
        for block in layers:
            stack.enter_context(add_hook(block.self_attn, record_attention))
            stack.enter_context(add_hook(block.mlp, record_mlp))
        _logits(model, ids)
    return embeddings[0], torch.stack(attn_outputs), torch.stack(mlp_outputs)


# ---------------------------------------------------------------- lenses
def logit_lens(model, h: torch.Tensor) -> torch.Tensor:
    """LogitLens(h) = unembed(final_norm(h)) (Belrose et al., 2023, Eq. 3)."""
    return unembed(model)(final_norm(model)(h))


def kl_div(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Mean KL(p || q) in nats over the rows. Both inputs are logits (..., V)."""
    log_p = F.log_softmax(p_logits.float(), -1)
    log_q = F.log_softmax(q_logits.float(), -1)
    return (log_p.exp() * (log_p - log_q)).sum(-1).mean()


class TunedLens(nn.Module):
    """One affine translator A h + b per layer, initialized to the identity (Belrose et al., §3)."""

    def __init__(self, d: int, layers: list[int]):
        super().__init__()
        self.layers = list(layers)
        self.translators = nn.ModuleList(nn.Linear(d, d) for _ in self.layers)
        for translator in self.translators:
            nn.init.eye_(translator.weight)
            nn.init.zeros_(translator.bias)

    def forward(self, model, h: torch.Tensor, layer: int) -> torch.Tensor:
        translator = self.translators[self.layers.index(layer)]
        return logit_lens(model, translator(h))


def train_tuned_lens(
    model,
    lens: TunedLens,
    H: dict,
    final_h: torch.Tensor,
    steps: int = 100,
    batch: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
) -> list[float]:
    """Train each translator to minimize KL(final || tuned lens) (Belrose et al., Eq. 9).

    H[layer] is (N, d), final_h is (N, d): the residual before the final norm.
    Returns the last loss of each translator.
    """
    for param in model.parameters():
        param.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    last_losses = []
    for layer, translator in zip(lens.layers, lens.translators):
        optimizer = torch.optim.Adam(translator.parameters(), lr=lr)
        for _ in range(steps):
            rows = torch.randint(0, len(final_h), (batch,), generator=generator)
            rows = rows.to(final_h.device)
            with torch.no_grad():
                target_logits = logit_lens(model, final_h[rows])
            lens_logits = logit_lens(model, translator(H[layer][rows]))
            loss = kl_div(target_logits, lens_logits)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        last_losses.append(loss.item())
    return last_losses


# ---------------------------------------------------------------- induction heads
def repeated_tokens(
    n: int, batch: int, low: int, high: int, seed: int = 0
) -> torch.Tensor:
    """batch rows of n random token ids in [low, high), each row repeated once: (batch, 2n)."""
    generator = torch.Generator().manual_seed(seed)
    block = torch.randint(low, high, (batch, n), generator=generator)
    return torch.cat([block, block], dim=1)


def induction_scores(attn: torch.Tensor, n: int) -> torch.Tensor:
    """Mean attention from query t to key t - n + 1, for t in [n, 2n). attn (..., T, T) -> (...)."""
    queries = torch.arange(n, 2 * n)
    return attn[..., queries, queries - n + 1].mean(-1)


def prev_token_scores(attn: torch.Tensor) -> torch.Tensor:
    """Mean attention from query t to key t - 1, for t >= 1. attn (..., T, T) -> (...)."""
    T = attn.shape[-1]
    queries = torch.arange(1, T)
    return attn[..., queries, queries - 1].mean(-1)


@torch.no_grad()
def hf_attention_patterns(model, ids: torch.Tensor) -> torch.Tensor:
    """Attention weights of a Hugging Face model: (L, B, h, T, T). Uses eager attention."""
    old_implementation = model.config._attn_implementation
    model.set_attn_implementation("eager")
    try:
        out = model(ids, output_attentions=True)
    finally:
        model.set_attn_implementation(old_implementation)
    return torch.stack(out.attentions)


@torch.no_grad()
def gpt_attention_patterns(model, idx: torch.Tensor) -> torch.Tensor:
    """Attention weights of llmlab.gpt.GPT: (L, B, h, T, T).

    The fused attention of the model does not return its weights. This function caches
    the input of each block (model.cache_residuals) and computes softmax(q k^T / sqrt(d_k)).
    """
    old_cache_residuals = model.cache_residuals
    model.cache_residuals = True
    try:
        model(idx)
        patterns = []
        for block in model.blocks:
            x = block.ln1(block.last_in)
            B, T, d_model = x.shape
            n_head = block.attn.n_head
            d_k = d_model // n_head
            Q, K, _ = block.attn.qkv(x).split(d_model, dim=2)
            Q = Q.view(B, T, n_head, d_k).transpose(1, 2)  # (B, h, T, d_k)
            K = K.view(B, T, n_head, d_k).transpose(1, 2)
            scores = Q @ K.transpose(-2, -1) / d_k**0.5  # (B, h, T, T)
            future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
            patterns.append(scores.softmax(-1))
    finally:
        model.cache_residuals = old_cache_residuals
    return torch.stack(patterns)


@contextmanager
def ablate_heads(model, heads: list[tuple[int, int]]):
    """Zero the output of the given (layer, head) pairs of a Llama-style HF model.

    The hook sets the head's slice of the input of o_proj to zero. Thus the head writes
    nothing into the residual stream.
    """
    config = model.config
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    heads_by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        heads_by_layer.setdefault(layer, []).append(head)

    def make_zero_heads_hook(layer_heads):
        def zero_heads(module, args):
            concat = args[0].clone()  # (B, T, h * head_dim): the heads side by side
            for head in layer_heads:
                concat[..., head * head_dim : (head + 1) * head_dim] = 0
            return (concat, *args[1:])

        return zero_heads

    with ExitStack() as stack:
        for layer, layer_heads in heads_by_layer.items():
            o_proj = blocks(model)[layer].self_attn.o_proj
            hook = make_zero_heads_hook(layer_heads)
            stack.enter_context(add_hook(o_proj, hook, kind="pre"))
        yield


def periodic_batch(
    batch: int,
    T: int,
    vocab: int,
    min_period: int = 6,
    max_period: int = 24,
    generator=None,
):
    """Rows of a random block of period n in [min_period, max_period], repeated to T + 1 tokens.

    Returns (x, y, mask): x and y are (batch, T), mask is True where y can be predicted by
    copying (the target position is at least n).
    """
    period = torch.randint(min_period, max_period + 1, (batch,), generator=generator)
    base = torch.randint(0, vocab, (batch, T + 1), generator=generator)
    # Position t takes the token at t mod period, so each row repeats its first block.
    source_position = torch.arange(T + 1)[None] % period[:, None]  # (batch, T + 1)
    sequence = base.gather(1, source_position)
    mask = torch.arange(1, T + 1)[None] >= period[:, None]
    return sequence[:, :-1].contiguous(), sequence[:, 1:].contiguous(), mask


# ---------------------------------------------------------------- probes and patching
def train_probe(
    X: torch.Tensor,
    y: torch.Tensor,
    Xte: torch.Tensor,
    yte: torch.Tensor,
    steps: int = 300,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    seed: int = 0,
):
    """Logistic-regression probe with standardized inputs. Returns (probe, test accuracy)."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    n_classes = int(max(y.max(), yte.max())) + 1
    linear = nn.Linear(X.shape[1], n_classes)
    optimizer = torch.optim.Adam(linear.parameters(), lr=lr, weight_decay=weight_decay)
    X_standardized = (X - mu) / sd
    for _ in range(steps):
        loss = F.cross_entropy(linear(X_standardized), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = linear((Xte - mu) / sd).argmax(-1)
        accuracy = (predictions == yte).float().mean().item()
    return (linear, mu, sd), accuracy


@contextmanager
def patch_residual(model, layer: int, pos, value: torch.Tensor):
    """Replace the output of block `layer` at positions pos with value (activation patching).

    value has the shape of output[:, pos]. Use layer = -1 for the embeddings (the input of block 0).
    """
    if layer < 0:

        def patch_embeddings(module, args):
            embeddings = args[0].clone()
            embeddings[:, pos] = value
            return (embeddings, *args[1:])

        with add_hook(blocks(model)[0], patch_embeddings, kind="pre"):
            yield
        return

    def patch_block_output(module, inputs, out):
        hidden = _out_tensor(out).clone()
        hidden[:, pos] = value
        return _replace_out(out, hidden)

    with add_hook(blocks(model)[layer], patch_block_output):
        yield


# ---------------------------------------------------------------- sparse autoencoders
class TopKSAE(nn.Module):
    """z = ReLU(TopK(W_enc (x - b_pre) + b_enc)), x_hat = W_dec z + b_pre (Gao et al., 2024, Eq. 2)."""

    def __init__(self, d: int, n_latents: int, k: int):
        super().__init__()
        self.k = k
        self.W_enc = nn.Parameter(torch.empty(d, n_latents))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.empty(n_latents, d))
        self.b_pre = nn.Parameter(torch.zeros(d))
        nn.init.kaiming_uniform_(self.W_dec)
        with torch.no_grad():
            self.W_dec /= self.W_dec.norm(dim=1, keepdim=True)
            # The encoder starts as the transpose of the decoder (Gao et al., §2.4).
            self.W_enc.copy_(self.W_dec.T)

    def encode(self, x):
        pre_activations = (x - self.b_pre) @ self.W_enc + self.b_enc
        top_values, top_indices = pre_activations.topk(self.k, dim=-1)
        z = torch.zeros_like(pre_activations)
        return z.scatter(-1, top_indices, F.relu(top_values))

    def decode(self, z):
        return z @ self.W_dec + self.b_pre

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


class ReLUSAE(TopKSAE):
    """The baseline of Bricken et al. (2023): z = ReLU(W_enc (x - b_pre) + b_enc), loss MSE + lambda ||z||_1."""

    def __init__(self, d: int, n_latents: int, l1: float):
        super().__init__(d, n_latents, k=n_latents)
        self.l1 = l1

    def encode(self, x):
        return F.relu((x - self.b_pre) @ self.W_enc + self.b_enc)


def normalized_mse(x, x_hat):
    """MSE divided by the MSE of the mean predictor (Gao et al., §2.1)."""
    return ((x - x_hat) ** 2).sum(-1).mean() / ((x - x.mean(0)) ** 2).sum(-1).mean()


def train_sae(
    sae: TopKSAE,
    X: torch.Tensor,
    steps: int = 600,
    batch: int = 1024,
    lr: float = 1e-3,
    seed: int = 0,
) -> list[float]:
    """Adam on MSE (+ L1 for ReLUSAE). The decoder rows are kept at unit norm. Returns the losses."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        sae.b_pre.copy_(X.mean(0))
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        rows = torch.randint(0, len(X), (batch,), generator=generator).to(X.device)
        x = X[rows]
        x_hat, z = sae(x)
        loss = ((x - x_hat) ** 2).sum(-1).mean()
        if isinstance(sae, ReLUSAE):
            loss = loss + sae.l1 * z.abs().sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            sae.W_dec /= sae.W_dec.norm(dim=1, keepdim=True)
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------- steering
@contextmanager
def add_steering(
    model, layer: int, vector: torch.Tensor, coeff: float = 1.0, start: int = 1
):
    """Add coeff * vector to the output of block `layer` at each position >= start.

    start = 1 skips the first token, which carries the massive activations of many models.
    In a decode step with a KV cache (one new position), the vector is added to that position.
    """

    def add_vector(module, inputs, out):
        hidden = _out_tensor(out).clone()
        is_decode_step = hidden.shape[1] == 1  # a KV cache gives 1 new position
        first_position = 0 if is_decode_step else start
        hidden[:, first_position:] += coeff * vector.to(hidden.dtype)
        return _replace_out(out, hidden)

    with add_hook(blocks(model)[layer], add_vector):
        yield
