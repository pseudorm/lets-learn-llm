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

import math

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
    """
    fq, fk = (feature(q), feature(k)) if feature is not None else (q, k)
    T = q.shape[-2]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    scores = (fq @ fk.transpose(-2, -1)).masked_fill(~mask, 0.0)
    out = scores @ v
    if normalize:
        out = out / (scores.sum(-1, keepdim=True) + eps)
    return out


def linear_attention_recurrent(q, k, v, feature=phi_elu, normalize=True, eps=1e-6):
    """Causal linear attention as an RNN with the states S (d_k, d_v) and z (d_k,)."""
    fq, fk = (feature(q), feature(k)) if feature is not None else (q, k)
    *batch, T, dk = q.shape
    S = q.new_zeros(*batch, dk, v.shape[-1])
    z = q.new_zeros(*batch, dk)
    outs = []
    for t in range(T):
        S = S + fk[..., t, :, None] * v[..., t, None, :]
        z = z + fk[..., t, :]
        o = (fq[..., t, :, None] * S).sum(-2)
        if normalize:
            o = o / ((fq[..., t, :] * z).sum(-1, keepdim=True) + eps)
        outs.append(o)
    return torch.stack(outs, dim=-2)


# ----------------------------------------------------------------------------
# 2. Scalar-decay state-space model: the SSD layer of Mamba-2 (Dao and Gu, 2024)
# ----------------------------------------------------------------------------
def segsum(x):
    """out[..., i, j] = x[..., j+1] + ... + x[..., i] for j <= i, and -inf for j > i.

    exp(segsum(a_log)) is the 1-semiseparable decay mask L with
    L[i, j] = a_{j+1} * ... * a_i (an empty product is 1). Listing 1 of Dao and Gu.
    """
    T = x.size(-1)
    cs = torch.cumsum(x, dim=-1)
    out = cs[..., :, None] - cs[..., None, :]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return out.masked_fill(~mask, float("-inf"))


def ssd_scan(x, a_log, B, C, h0=None):
    """The recurrent (linear) form. x: (..., T, P), a_log: (..., T), B, C: (..., T, N).

    h_t = a_t h_{t-1} + B_t^T x_t (shape N x P), y_t = C_t h_t. Returns (y, h_T).
    """
    *batch, T, P = x.shape
    N = B.shape[-1]
    h = x.new_zeros(*batch, N, P) if h0 is None else h0
    ys = []
    for t in range(T):
        h = a_log[..., t, None, None].exp() * h + B[..., t, :, None] * x[..., t, None, :]
        ys.append((C[..., t, :, None] * h).sum(-2))
    return torch.stack(ys, dim=-2), h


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
        x, B, C = (F.pad(t, (0, 0, 0, pad)) for t in (x, B, C))
        a_log = F.pad(a_log, (0, pad))      # a = 1 on the padding, x = 0: the state does not change
    nc = (T + pad) // chunk
    x, B, C = (t.reshape(*batch, nc, chunk, t.shape[-1]) for t in (x, B, C))
    a = a_log.reshape(*batch, nc, chunk)
    acs = a.cumsum(-1)                                                   # (..., nc, Q)
    # Step 1: diagonal blocks, the quadratic form inside each chunk (initial state 0).
    L = segsum(a).exp()                                                  # (..., nc, Q, Q)
    y_diag = (L * (C @ B.transpose(-2, -1))) @ x
    # Step 2: the state at the end of each chunk, if the chunk starts from state 0.
    decay_to_end = (acs[..., -1:] - acs).exp()                           # (..., nc, Q)
    states = (B * decay_to_end[..., None]).transpose(-2, -1) @ x         # (..., nc, N, P)
    # Step 3: a short scan over the chunks gives the true state at the start of each chunk.
    h = x.new_zeros(*batch, N, P) if h0 is None else h0
    chunk_decay = acs[..., -1].exp()                                     # (..., nc)
    starts = []
    for c in range(nc):
        starts.append(h)
        h = chunk_decay[..., c, None, None] * h + states[..., c, :, :]
    starts = torch.stack(starts, dim=-3)                                 # (..., nc, N, P)
    # Step 4: the effect of the start state on the outputs of each chunk.
    y_off = (C * acs.exp()[..., None]) @ starts
    y = (y_diag + y_off).reshape(*batch, nc * chunk, P)[..., :T, :]
    return y, h


def associative_scan(a, b):
    """Inclusive scan of h_t = a_t * h_{t-1} + b_t (h_{-1} = 0) in ceil(log2 T) parallel steps.

    a: (..., T), b: (..., T, F). The pair (a, b) composes as
    (a1, b1) then (a2, b2) = (a1 a2, a2 b1 + b2). This is the Hillis-Steele scan.
    Returns (h with the shape of b, number of steps).
    """
    T = a.shape[-1]
    A, Bv = a.clone(), b.clone()
    shift, steps = 1, 0
    while shift < T:
        A_prev = F.pad(A[..., :-shift], (shift, 0), value=1.0)
        B_prev = F.pad(Bv[..., :-shift, :], (0, 0, shift, 0), value=0.0)
        Bv = A[..., None] * B_prev + Bv
        A = A * A_prev
        shift *= 2
        steps += 1
    return Bv, steps


# ----------------------------------------------------------------------------
# 3. DeltaNet and Gated DeltaNet (Schlag et al., 2021; Yang et al., 2024, 2025)
# ----------------------------------------------------------------------------
def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_recurrent(q, k, v, g, beta, S0=None):
    """S_t = alpha_t (I - beta_t k_t^T k_t) S_{t-1} + beta_t k_t^T v_t, o_t = q_t S_t.

    q, k: (..., T, d_k), v: (..., T, d_v), g = log(alpha): (..., T), beta: (..., T).
    With g = 0 this is DeltaNet. Returns (o, S_T).
    """
    *batch, T, dk = q.shape
    S = q.new_zeros(*batch, dk, v.shape[-1]) if S0 is None else S0
    outs = []
    for t in range(T):
        S = g[..., t, None, None].exp() * S
        kt, vt, bt = k[..., t, :], v[..., t, :], beta[..., t, None]
        pred = (kt[..., :, None] * S).sum(-2)                 # k_t S: the value that S stores for k_t
        S = S + kt[..., :, None] * (bt * (vt - pred))[..., None, :]
        outs.append((q[..., t, :, None] * S).sum(-2))
    return torch.stack(outs, dim=-2), S


def ut_transform(k, v, beta, g=None):
    """WY / UT transform for one chunk (Yang et al., 2024, eq. 6-7, and 2025, §3.3).

    k: (..., C, d_k), v: (..., C, d_v), beta: (..., C), g: (..., C) log decays or None.
    A = I + strictLower(diag(beta) (Gamma * K K^T)), with Gamma[i, j] = gamma_i / gamma_j.
    Returns W = A^{-1} diag(beta) diag(gamma) K and U = A^{-1} diag(beta) V.
    Without g, gamma = 1 and these are the W and U of DeltaNet.
    """
    Cn = k.shape[-2]
    A = beta[..., :, None] * (k @ k.transpose(-2, -1))
    if g is not None:
        A = A * segsum(g).exp()
        k = k * g.cumsum(-1).exp()[..., None]
    A = A.tril(-1) + torch.eye(Cn, dtype=k.dtype, device=k.device)
    W = torch.linalg.solve_triangular(A, beta[..., None] * k, upper=False)
    U = torch.linalg.solve_triangular(A, beta[..., None] * v, upper=False)
    return W, U


def gated_delta_chunked(q, k, v, g, beta, chunk=16, S0=None):
    """The chunked form of the gated delta rule (Yang et al., 2025, §3.3).

    Same arguments and result as ``gated_delta_recurrent``. Inside a chunk, all
    work is matrix multiplication. A short loop runs over the chunks.
    """
    *batch, T, dk = q.shape
    dv = v.shape[-1]
    pad = (-T) % chunk
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        g, beta = F.pad(g, (0, pad)), F.pad(beta, (0, pad))   # beta = 0: padding writes nothing
    nc = (T + pad) // chunk
    q, k, v = (t.reshape(*batch, nc, chunk, t.shape[-1]) for t in (q, k, v))
    g, beta = g.reshape(*batch, nc, chunk), beta.reshape(*batch, nc, chunk)
    gc = g.cumsum(-1)                                                  # log gamma_r inside each chunk
    W, U = ut_transform(k, v, beta, g)                                 # W already holds gamma
    decay_qk = segsum(g).exp()                                         # Gamma (with the causal mask)
    attn = (q @ k.transpose(-2, -1)) * decay_qk                        # (..., nc, Q, Q)
    q_dec = q * gc.exp()[..., None]                                    # q decayed to the chunk start
    k_dec = k * (gc[..., -1:] - gc).exp()[..., None]                   # k decayed to the chunk end
    S = q.new_zeros(*batch, dk, dv) if S0 is None else S0
    outs = []
    for c in range(nc):
        u = U[..., c, :, :] - W[..., c, :, :] @ S                  # the corrected new values
        outs.append(q_dec[..., c, :, :] @ S + attn[..., c, :, :] @ u)
        S = gc[..., c, -1, None, None].exp() * S + k_dec[..., c, :, :].transpose(-2, -1) @ u
    o = torch.stack(outs, dim=-3).reshape(*batch, nc * chunk, dv)[..., :T, :]
    return o, S


# ----------------------------------------------------------------------------
# 4. Hybrid layouts
# ----------------------------------------------------------------------------
def hybrid_layer_types(n_layers, full_attention_interval):
    """Every ``full_attention_interval``-th layer is full attention, the rest are linear."""
    return ["full_attention" if (i + 1) % full_attention_interval == 0 else "linear_attention"
            for i in range(n_layers)]


# ----------------------------------------------------------------------------
# 5. Tiny models for the associative-recall experiment
# ----------------------------------------------------------------------------
def mqar_batch(batch, n_pairs, n_keys=32, n_values=32, n_queries=None, generator=None, device="cpu"):
    """Multi-query associative recall (Arora et al., 2024), a small version.

    Sequence: k_1 v_1 ... k_n v_n  q_1 a_1 ... q_m a_m. The keys of one sequence are
    distinct. Each query q_j is one of the keys, and the target at q_j is its value.
    Token ids: keys 0..n_keys-1, values n_keys..n_keys+n_values-1.
    Returns (tokens (B, 2n + 2m), targets with -100 where there is no target).
    """
    m = n_queries or n_pairs
    keys = torch.argsort(torch.rand(batch, n_keys, generator=generator), dim=1)[:, :n_pairs]
    vals = torch.randint(0, n_values, (batch, n_pairs), generator=generator) + n_keys
    pick = torch.argsort(torch.rand(batch, n_pairs, generator=generator), dim=1)[:, :m]
    qk = keys.gather(1, pick)
    qv = vals.gather(1, pick)
    ctx = torch.stack([keys, vals], dim=2).reshape(batch, 2 * n_pairs)
    qry = torch.stack([qk, qv], dim=2).reshape(batch, 2 * m)
    tokens = torch.cat([ctx, qry], dim=1)
    targets = torch.full_like(tokens, -100)
    targets[:, 2 * n_pairs::2] = qv          # predict the value at each query position
    return tokens.to(device), targets.to(device)


class ShortConv(nn.Module):
    """Depthwise causal convolution over time (kernel 4), then SiLU. Gated DeltaNet and
    Mamba-2 use a short convolution like this before the token mixer."""

    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(d, d, kernel, groups=d)

    def forward(self, x):                                 # x: (B, T, d)
        x = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))
        return F.silu(self.conv(x).transpose(1, 2))


class Mixer(nn.Module):
    """One token mixer. kind is "softmax", "linear", "ssd", or "gdn".

    All kinds use the same short convolution and q, k, v projections. They differ
    only in how they mix the tokens.
    """

    def __init__(self, d, n_heads, kind, chunk=16):
        super().__init__()
        self.kind, self.h, self.dh, self.chunk = kind, n_heads, d // n_heads, chunk
        self.conv = ShortConv(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.gate_proj = nn.Linear(d, 2 * n_heads)       # log-decay and beta, one each per head
        self.out = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(self.dh) if hasattr(nn, "RMSNorm") else nn.LayerNorm(self.dh)
        nn.init.constant_(self.gate_proj.bias[:n_heads], 3.0)   # start with slow decay (alpha near 1)

    def forward(self, x):
        Bsz, T, d = x.shape
        u = self.conv(x)
        q, k, v = self.qkv(u).view(Bsz, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # (B, h, T, dh)
        a, b = self.gate_proj(u).view(Bsz, T, 2, self.h).permute(2, 0, 3, 1)           # (B, h, T)
        if self.kind == "softmax":
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.kind == "linear":
            o = linear_attention_parallel(q, k, v)
        elif self.kind == "ssd":
            g = -F.softplus(-a)                           # log(sigmoid(a)), in (-inf, 0)
            o, _ = ssd_chunked(v, g, l2norm(k), l2norm(q), chunk=self.chunk)
        elif self.kind == "gdn":
            g = -F.softplus(-a)
            o, _ = gated_delta_chunked(l2norm(q), l2norm(k), v, g, torch.sigmoid(b), chunk=self.chunk)
        else:
            raise ValueError(self.kind)
        o = self.norm(o) if self.kind != "softmax" else o
        return self.out(o.transpose(1, 2).reshape(Bsz, T, d))


class RecallLM(nn.Module):
    """Embedding, then pre-norm blocks of (mixer, MLP), then a linear head. No positions:
    the short convolution and (for softmax) the causal mask give the order."""

    def __init__(self, vocab, d=64, n_heads=2, kinds=("gdn", "gdn"), chunk=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.mixers = nn.ModuleList(Mixer(d, n_heads, kd, chunk) for kd in kinds)
        self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in kinds)
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in kinds)
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in kinds)
        self.nf, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx):
        x = self.emb(idx)
        for mix, mlp, n1, n2 in zip(self.mixers, self.mlps, self.n1, self.n2):
            x = x + mix(n1(x))
            x = x + mlp(n2(x))
        return self.head(self.nf(x))


def train_recall(kinds, n_pairs, steps=600, batch=64, d=64, n_heads=2, n_keys=32, n_values=32,
                 lr=3e-3, seed=0, eval_batch=512, eval_pairs=None, device="cpu"):
    """Train a RecallLM on MQAR. Returns (model, query accuracy on new data, seconds).

    ``n_pairs`` is an int, or a pair (lo, hi): then each batch draws its number of
    pairs uniformly from lo..hi, and the evaluation uses hi pairs.
    """
    import time

    lo, hi = (n_pairs, n_pairs) if isinstance(n_pairs, int) else n_pairs
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = RecallLM(n_keys + n_values, d, n_heads, kinds).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for _ in range(steps):
        n = int(torch.randint(lo, hi + 1, (1,), generator=gen)) if hi > lo else lo
        x, y = mqar_batch(batch, n, n_keys, n_values, generator=gen, device=device)
        loss = F.cross_entropy(model(x).reshape(-1, n_keys + n_values), y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    secs = time.time() - t0
    acc = recall_accuracy(model, eval_pairs or hi, n_keys, n_values, eval_batch, seed + 1000)
    return model, acc, secs


@torch.no_grad()
def recall_accuracy(model, n_pairs, n_keys=32, n_values=32, batch=512, seed=1234):
    """Accuracy at the query positions, on new MQAR data with ``n_pairs`` pairs."""
    gen = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    x, y = mqar_batch(batch, n_pairs, n_keys, n_values, generator=gen, device=device)
    was_training = model.training
    pred = model.eval()(x).argmax(-1)
    model.train(was_training)
    m = y != -100
    return (pred[m] == y[m]).float().mean().item()
