"""Linear attention, state-space models (SSD / Mamba-2), and Gated DeltaNet.

Reference code for notebook 09 (Beyond softmax attention). Later notebooks can
import it, so that you can start them without notebook 09.

Conventions (the series uses row vectors):

* A sequence of queries is ``q`` with shape ``(..., T, d_k)``. Keys have the
  same shape. Values have the shape ``(..., T, d_v)``.
* The recurrent state is a matrix ``S`` with shape ``(..., d_k, d_v)``.
  A write adds the outer product ``k_t^T v_t``. A read is ``o_t = q_t S_t``.
* Decays are given in log space: ``g_t = log(alpha_t) <= 0``.

The SSD functions use the names of Dao and Gu (2024): ``x`` (input, like a
value), ``B`` (like a key), ``C`` (like a query), and ``a_log`` (the log of
the scalar decay ``a_t``).
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 1. Linear attention (Katharopoulos et al., 2020)
# ----------------------------------------------------------------------------
def phi_elu(x):
    """The feature map of Katharopoulos et al. (2020), eq. 7: elu(x) + 1 > 0."""
    return F.elu(x) + 1


def linear_attention_parallel(q, k, v, feature=phi_elu, normalize=True, eps=1e-6):
    """Causal linear attention in the quadratic (parallel) form.

    O = ((phi(Q) phi(K)^T) * M) V, divided by the row sums if ``normalize``.
    With ``feature=None``, phi is the identity.
    """
    phi_q, phi_k = _apply_feature(feature, q, k)
    T = q.shape[-2]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    scores = (phi_q @ phi_k.transpose(-2, -1)).masked_fill(~causal, 0.0)
    out = scores @ v
    if normalize:
        out = out / (scores.sum(-1, keepdim=True) + eps)
    return out


def linear_attention_recurrent(q, k, v, feature=phi_elu, normalize=True, eps=1e-6):
    """Causal linear attention as an RNN with the states S (d_k, d_v) and z (d_k,)."""
    phi_q, phi_k = _apply_feature(feature, q, k)
    *batch, T, d_k = q.shape
    S = q.new_zeros(*batch, d_k, v.shape[-1])
    z = q.new_zeros(*batch, d_k)
    outputs = []
    for t in range(T):
        phi_q_t = phi_q[..., t, :]  # (..., d_k)
        phi_k_t = phi_k[..., t, :]
        S = S + phi_k_t[..., :, None] * v[..., t, None, :]  # add phi(k_t)^T v_t
        z = z + phi_k_t
        o_t = (phi_q_t[..., :, None] * S).sum(-2)  # phi(q_t) S_t
        if normalize:
            o_t = o_t / ((phi_q_t * z).sum(-1, keepdim=True) + eps)
        outputs.append(o_t)
    return torch.stack(outputs, dim=-2)


def _apply_feature(feature, q, k):
    """Return (phi(q), phi(k)), or (q, k) if ``feature`` is None."""
    if feature is None:
        return q, k
    return feature(q), feature(k)


# ----------------------------------------------------------------------------
# 2. Scalar-decay state-space model: the SSD layer of Mamba-2 (Dao and Gu, 2024)
# ----------------------------------------------------------------------------
def segsum(x):
    """out[..., i, j] = x[..., j+1] + ... + x[..., i] for j <= i, and -inf for j > i.

    exp(segsum(a_log)) is the 1-semiseparable decay mask L with
    L[i, j] = a_{j+1} * ... * a_i (an empty product is 1). Listing 1 of Dao and Gu.
    """
    T = x.size(-1)
    prefix_sums = torch.cumsum(x, dim=-1)
    out = prefix_sums[..., :, None] - prefix_sums[..., None, :]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return out.masked_fill(~causal, float("-inf"))


def ssd_scan(x, a_log, B, C, h0=None):
    """The recurrent (linear) form. x: (..., T, P), a_log: (..., T), B, C: (..., T, N).

    h_t = a_t h_{t-1} + B_t^T x_t (shape N x P), y_t = C_t h_t. Returns (y, h_T).
    """
    *batch, T, P = x.shape
    N = B.shape[-1]
    h = x.new_zeros(*batch, N, P) if h0 is None else h0
    outputs = []
    for t in range(T):
        a_t = a_log[..., t, None, None].exp()  # (..., 1, 1)
        write = B[..., t, :, None] * x[..., t, None, :]  # B_t^T x_t, (..., N, P)
        h = a_t * h + write
        outputs.append((C[..., t, :, None] * h).sum(-2))  # C_t h_t
    return torch.stack(outputs, dim=-2), h


def ssd_matrix(x, a_log, B, C):
    """The quadratic (attention) form: Y = (L * (C B^T)) X with L = exp(segsum(a_log))."""
    L = segsum(a_log).exp()
    return (L * (C @ B.transpose(-2, -1))) @ x


def ssd_chunked(x, a_log, B, C, chunk=16, h0=None):
    """The chunked form (SSD algorithm, Dao and Gu §6 and Listing 1), without heads.

    Returns (y, h_T). T does not have to be a multiple of ``chunk``.
    """
    *batch, T, P = x.shape
    N = B.shape[-1]
    pad = (-T) % chunk
    if pad:
        # On the padding, x = 0 and a = 1 (a_log = 0), so the state does not change.
        x = _pad_time(x, pad)
        B = _pad_time(B, pad)
        C = _pad_time(C, pad)
        a_log = F.pad(a_log, (0, pad))
    num_chunks = (T + pad) // chunk
    x = _split_chunks(x, num_chunks, chunk)  # (..., num_chunks, Q, P)
    B = _split_chunks(B, num_chunks, chunk)  # (..., num_chunks, Q, N)
    C = _split_chunks(C, num_chunks, chunk)
    a_log = a_log.reshape(*batch, num_chunks, chunk)
    log_decay_from_start = a_log.cumsum(-1)  # (..., num_chunks, Q)
    # Step 1: diagonal blocks, the quadratic form inside each chunk (initial state 0).
    y_diag = ssd_matrix(x, a_log, B, C)
    # Step 2: the state at the end of each chunk, if the chunk starts from state 0.
    log_decay_to_end = log_decay_from_start[..., -1:] - log_decay_from_start
    B_to_end = B * log_decay_to_end.exp()[..., None]
    states = B_to_end.transpose(-2, -1) @ x  # (..., num_chunks, N, P)
    # Step 3: a short scan over the chunks gives the true state at the start of each chunk.
    h = x.new_zeros(*batch, N, P) if h0 is None else h0
    chunk_decay = log_decay_from_start[..., -1].exp()  # (..., num_chunks)
    starts = []
    for c in range(num_chunks):
        starts.append(h)
        h = chunk_decay[..., c, None, None] * h + states[..., c, :, :]
    starts = torch.stack(starts, dim=-3)  # (..., num_chunks, N, P)
    # Step 4: the effect of the start state on the outputs of each chunk.
    C_from_start = C * log_decay_from_start.exp()[..., None]
    y_off = C_from_start @ starts
    y = (y_diag + y_off).reshape(*batch, num_chunks * chunk, P)
    return y[..., :T, :], h


def _pad_time(tensor, pad):
    """Add ``pad`` zero rows at the end of the time axis of a (..., T, dim) tensor."""
    return F.pad(tensor, (0, 0, 0, pad))


def _split_chunks(tensor, num_chunks, chunk):
    """(..., num_chunks * chunk, dim) -> (..., num_chunks, chunk, dim)."""
    *batch, _, dim = tensor.shape
    return tensor.reshape(*batch, num_chunks, chunk, dim)


def associative_scan(a, b):
    """Inclusive scan of h_t = a_t * h_{t-1} + b_t (h_{-1} = 0) in ceil(log2 T) parallel steps.

    a: (..., T), b: (..., T, F). The pair (a, b) composes as
    (a1, b1) then (a2, b2) = (a1 a2, a2 b1 + b2). This is the Hillis-Steele scan.
    Returns (h with the shape of b, number of steps).
    """
    # After round j, position t holds the composition of the steps t - 2^j + 1 .. t.
    T = a.shape[-1]
    decay, offset = a.clone(), b.clone()
    shift, steps = 1, 0
    while shift < T:
        # The partner of position t is t - shift. Before the start, use the identity
        # step (a = 1, b = 0).
        partner_decay = F.pad(decay[..., :-shift], (shift, 0), value=1.0)
        partner_offset = F.pad(offset[..., :-shift, :], (0, 0, shift, 0), value=0.0)
        # (partner) then (self) = (a_p a_s, a_s b_p + b_s)
        offset = decay[..., None] * partner_offset + offset
        decay = decay * partner_decay
        shift *= 2
        steps += 1
    return offset, steps


# ----------------------------------------------------------------------------
# 3. DeltaNet and Gated DeltaNet (Schlag et al., 2021; Yang et al., 2024, 2025)
# ----------------------------------------------------------------------------
def l2norm(x, eps=1e-6):
    """Scale each row (the last axis) of x to a length of 1."""
    squared_length = (x * x).sum(-1, keepdim=True)
    return x * torch.rsqrt(squared_length + eps)


def gated_delta_recurrent(q, k, v, g, beta, S0=None):
    """S_t = alpha_t (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t, o_t = q_t S_t.

    q, k: (..., T, d_k), v: (..., T, d_v), g = log(alpha): (..., T), beta: (..., T).
    With g = 0 this is DeltaNet. Returns (o, S_T).
    """
    *batch, T, d_k = q.shape
    S = q.new_zeros(*batch, d_k, v.shape[-1]) if S0 is None else S0
    outputs = []
    for t in range(T):
        S = g[..., t, None, None].exp() * S  # decay by alpha_t
        k_t = k[..., t, :]
        v_t = v[..., t, :]
        beta_t = beta[..., t, None]
        v_old = (k_t[..., :, None] * S).sum(
            -2
        )  # k_t S: the value that S stores for k_t
        correction = beta_t * (v_t - v_old)
        S = S + k_t[..., :, None] * correction[..., None, :]
        outputs.append((q[..., t, :, None] * S).sum(-2))  # q_t S_t
    return torch.stack(outputs, dim=-2), S


def ut_transform(k, v, beta, g=None):
    """WY / UT transform for one chunk (Yang et al., 2024, eq. 6-7, and 2025, §3.3).

    k: (..., C, d_k), v: (..., C, d_v), beta: (..., C), g: (..., C) log decays or None.
    A = I + strictLower(diag(beta) (Gamma * K K^T)), with Gamma[i, j] = gamma_i / gamma_j.
    Returns W = A^{-1} diag(beta) diag(gamma) K and U = A^{-1} diag(beta) V.
    Without g, gamma = 1 and these are the W and U of DeltaNet.
    """
    chunk = k.shape[-2]
    beta_column = beta[..., :, None]  # scales row r by beta_r
    A = beta_column * (k @ k.transpose(-2, -1))
    if g is not None:
        A = A * segsum(g).exp()  # Gamma, 0 above the diagonal
        k = k * g.cumsum(-1).exp()[..., None]  # diag(gamma) K
    identity = torch.eye(chunk, dtype=k.dtype, device=k.device)
    A = A.tril(-1) + identity
    W = torch.linalg.solve_triangular(A, beta_column * k, upper=False)
    U = torch.linalg.solve_triangular(A, beta_column * v, upper=False)
    return W, U


def gated_delta_chunked(q, k, v, g, beta, chunk=16, S0=None):
    """The chunked form of the gated delta rule (Yang et al., 2025, §3.3).

    Same arguments and result as ``gated_delta_recurrent``. Inside a chunk, all
    work is matrix multiplication. A short loop runs over the chunks.
    """
    *batch, T, d_k = q.shape
    d_v = v.shape[-1]
    pad = (-T) % chunk
    if pad:
        # On the padding, beta = 0, so the padding writes nothing.
        q = _pad_time(q, pad)
        k = _pad_time(k, pad)
        v = _pad_time(v, pad)
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    num_chunks = (T + pad) // chunk
    q = _split_chunks(q, num_chunks, chunk)  # (..., num_chunks, Q, d_k)
    k = _split_chunks(k, num_chunks, chunk)
    v = _split_chunks(v, num_chunks, chunk)  # (..., num_chunks, Q, d_v)
    g = g.reshape(*batch, num_chunks, chunk)
    beta = beta.reshape(*batch, num_chunks, chunk)
    log_gamma = g.cumsum(-1)  # log gamma_r inside each chunk
    W, U = ut_transform(k, v, beta, g)  # W already holds gamma
    Gamma = segsum(g).exp()  # with the causal mask
    attn = (q @ k.transpose(-2, -1)) * Gamma  # (..., num_chunks, Q, Q)
    q_decayed = q * log_gamma.exp()[..., None]  # q decayed to the chunk start
    log_decay_to_end = log_gamma[..., -1:] - log_gamma
    k_decayed = k * log_decay_to_end.exp()[..., None]  # k decayed to the chunk end
    chunk_decay = log_gamma[..., -1].exp()  # (..., num_chunks)
    S = q.new_zeros(*batch, d_k, d_v) if S0 is None else S0
    outputs = []
    for c in range(num_chunks):
        delta = U[..., c, :, :] - W[..., c, :, :] @ S  # the corrected new values
        outputs.append(q_decayed[..., c, :, :] @ S + attn[..., c, :, :] @ delta)
        decayed_S = chunk_decay[..., c, None, None] * S
        S = decayed_S + k_decayed[..., c, :, :].transpose(-2, -1) @ delta
    o = torch.stack(outputs, dim=-3).reshape(*batch, num_chunks * chunk, d_v)
    return o[..., :T, :], S


# ----------------------------------------------------------------------------
# 4. Hybrid layouts
# ----------------------------------------------------------------------------
def hybrid_layer_types(n_layers, full_attention_interval):
    """Every ``full_attention_interval``-th layer is full attention, the rest are linear."""
    types = []
    for i in range(n_layers):
        layer_number = i + 1  # the rule counts layers from 1
        if layer_number % full_attention_interval == 0:
            types.append("full_attention")
        else:
            types.append("linear_attention")
    return types


# ----------------------------------------------------------------------------
# 5. Tiny models for the associative-recall experiment
# ----------------------------------------------------------------------------
def mqar_batch(
    batch, n_pairs, n_keys=32, n_values=32, n_queries=None, generator=None, device="cpu"
):
    """Multi-query associative recall (Arora et al., 2024), a small version.

    Sequence: k_1 v_1 ... k_n v_n  q_1 a_1 ... q_m a_m. The keys of one sequence are
    distinct. Each query q_j is one of the keys, and the target at q_j is its value.
    Token ids: keys 0..n_keys-1, values n_keys..n_keys+n_values-1.
    Returns (tokens (B, 2n + 2m), targets with -100 where there is no target).
    """
    num_queries = n_queries or n_pairs
    # A random permutation of all key ids. Its first n_pairs entries are distinct keys.
    key_permutation = torch.argsort(
        torch.rand(batch, n_keys, generator=generator), dim=1
    )
    keys = key_permutation[:, :n_pairs]
    value_ids = torch.randint(0, n_values, (batch, n_pairs), generator=generator)
    values = value_ids + n_keys  # value tokens come after the key tokens
    pair_permutation = torch.argsort(
        torch.rand(batch, n_pairs, generator=generator), dim=1
    )
    picked_pairs = pair_permutation[:, :num_queries]
    query_keys = keys.gather(1, picked_pairs)
    query_values = values.gather(1, picked_pairs)
    # Interleave: k_1 v_1 k_2 v_2 ...
    context = torch.stack([keys, values], dim=2).reshape(batch, 2 * n_pairs)
    queries = torch.stack([query_keys, query_values], dim=2).reshape(
        batch, 2 * num_queries
    )
    tokens = torch.cat([context, queries], dim=1)
    targets = torch.full_like(tokens, -100)
    targets[:, 2 * n_pairs :: 2] = query_values  # predict the value at each query
    return tokens.to(device), targets.to(device)


class ShortConv(nn.Module):
    """Depthwise causal convolution over time (kernel 4), then SiLU. Gated DeltaNet and
    Mamba-2 use a short convolution like this before the token mixer."""

    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel, groups=d)

    def forward(self, x):  # x: (B, T, d)
        channels_first = x.transpose(1, 2)  # Conv1d wants (B, d, T)
        # Pad only on the left, so that output t sees only inputs t-kernel+1 .. t.
        padded = F.pad(channels_first, (self.kernel - 1, 0))
        return F.silu(self.conv(padded).transpose(1, 2))


class Mixer(nn.Module):
    """One token mixer. kind is "softmax", "linear", "ssd", or "gdn".

    All kinds use the same short convolution and q, k, v projections. They differ
    only in how they mix the tokens.
    """

    def __init__(self, d, n_heads, kind, chunk=16):
        super().__init__()
        self.kind = kind
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.chunk = chunk
        self.conv = ShortConv(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        # One decay logit and one beta logit for each head.
        self.gate_proj = nn.Linear(d, 2 * n_heads)
        self.out = nn.Linear(d, d, bias=False)
        if hasattr(nn, "RMSNorm"):
            self.norm = nn.RMSNorm(self.head_dim)
        else:  # older PyTorch
            self.norm = nn.LayerNorm(self.head_dim)
        # Start with a slow decay: sigmoid(3) is about 0.95, so alpha is near 1.
        nn.init.constant_(self.gate_proj.bias[:n_heads], 3.0)

    def forward(self, x):
        batch, T, d = x.shape
        u = self.conv(x)
        qkv = self.qkv(u).view(batch, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (B, h, T, head_dim)
        gates = self.gate_proj(u).view(batch, T, 2, self.n_heads)
        decay_logit, beta_logit = gates.permute(2, 0, 3, 1)  # each (B, h, T)
        if self.kind == "softmax":
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "linear":
            o = linear_attention_parallel(q, k, v)
        elif self.kind == "ssd":
            log_decay = -F.softplus(-decay_logit)  # log(sigmoid), in (-inf, 0)
            o, _ = ssd_chunked(v, log_decay, l2norm(k), l2norm(q), chunk=self.chunk)
        elif self.kind == "gdn":
            log_decay = -F.softplus(-decay_logit)  # g_t = log(alpha_t)
            beta = torch.sigmoid(beta_logit)
            o, _ = gated_delta_chunked(
                l2norm(q), l2norm(k), v, log_decay, beta, chunk=self.chunk
            )
        else:
            raise ValueError(self.kind)
        if self.kind != "softmax":
            o = self.norm(o)  # the recurrent mixers have no normalizer of their own
        merged_heads = o.transpose(1, 2).reshape(batch, T, d)
        return self.out(merged_heads)


class RecallLM(nn.Module):
    """Embedding, then pre-norm blocks of (mixer, MLP), then a linear head. No positions:
    the short convolution and (for softmax) the causal mask give the order."""

    def __init__(self, vocab, d=64, n_heads=2, kinds=("gdn", "gdn"), chunk=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.mixers = nn.ModuleList(Mixer(d, n_heads, kind, chunk) for kind in kinds)
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            for _ in kinds
        )
        # The attribute names n1, n2, nf stay, so that saved state dicts still load.
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in kinds)  # before each mixer
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in kinds)  # before each MLP
        self.nf = nn.LayerNorm(d)  # the final norm
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        x = self.emb(idx)
        blocks = zip(self.mixers, self.mlps, self.n1, self.n2)
        for mixer, mlp, mixer_norm, mlp_norm in blocks:
            x = x + mixer(mixer_norm(x))
            x = x + mlp(mlp_norm(x))
        return self.head(self.nf(x))


def train_recall(
    kinds,
    n_pairs,
    steps=600,
    batch=64,
    d=64,
    n_heads=2,
    n_keys=32,
    n_values=32,
    lr=3e-3,
    seed=0,
    eval_batch=512,
    eval_pairs=None,
    device="cpu",
):
    """Train a RecallLM on MQAR. Returns (model, query accuracy on new data, seconds).

    ``n_pairs`` is an int, or a pair (lo, hi): then each batch draws its number of
    pairs uniformly from lo..hi, and the evaluation uses hi pairs.
    """
    if isinstance(n_pairs, int):
        min_pairs = max_pairs = n_pairs
    else:
        min_pairs, max_pairs = n_pairs
    vocab = n_keys + n_values
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = RecallLM(vocab, d, n_heads, kinds).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    start = time.time()
    for _ in range(steps):
        if max_pairs > min_pairs:
            pairs_tensor = torch.randint(
                min_pairs, max_pairs + 1, (1,), generator=generator
            )
            pairs = int(pairs_tensor)
        else:
            pairs = min_pairs
        tokens, targets = mqar_batch(
            batch, pairs, n_keys, n_values, generator=generator, device=device
        )
        logits = model(tokens)  # (batch, length, vocab)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab), targets.reshape(-1), ignore_index=-100
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    seconds = time.time() - start
    accuracy = recall_accuracy(
        model, eval_pairs or max_pairs, n_keys, n_values, eval_batch, seed + 1000
    )
    return model, accuracy, seconds


@torch.no_grad()
def recall_accuracy(model, n_pairs, n_keys=32, n_values=32, batch=512, seed=1234):
    """Accuracy at the query positions, on new MQAR data with ``n_pairs`` pairs."""
    generator = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    tokens, targets = mqar_batch(
        batch, n_pairs, n_keys, n_values, generator=generator, device=device
    )
    was_training = model.training
    predictions = model.eval()(tokens).argmax(-1)
    model.train(was_training)
    is_query = targets != -100
    correct = predictions[is_query] == targets[is_query]
    return correct.float().mean().item()
