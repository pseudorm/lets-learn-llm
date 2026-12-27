# Notation used in the series

Notebook 00 explains each symbol.

| Symbol | Meaning | Typical size |
|---|---|---|
| $B$ | batch size (sequences per step) | 8 – 1024 |
| $T$ | sequence length (tokens per sequence). $S$ is the key length when it differs from $T$. | 128 – 128k |
| $t, s$ | token positions, $0 \dots T-1$ | |
| $V$ | vocabulary size | 32k – 256k |
| $d$ (`d_model`) | width of the residual stream | 768 – 16k |
| $h$ | number of attention heads. $h_{kv}$ is the number of key/value heads (GQA, notebook 06). | 8 – 128 |
| $d_k$, $d_v$ | dimension of one head, usually $d/h$ | 64 – 128 |
| $d_{ff}$ | hidden width of the feed-forward network | ≈ $4d$, or ≈ $\tfrac{8}{3}d$ for SwiGLU |
| $L$ | number of layers (blocks). $\ell$ is a layer index. | 12 – 128 |
| $N$ | number of model parameters | |
| $D$ | number of training tokens | |
| $C$ | training compute in FLOPs, $C \approx 6ND$ (notebook 15) | |
| $\mathbf{x}_t^{(\ell)}$ | residual-stream vector at position $t$ after layer $\ell$ | `(d,)` |
| $Q, K, V$ | query, key, value matrices. $V$ is also the vocabulary size: the context makes the meaning clear. | `(T, d_k)` |
| $\mathbf{z}$ | logits | `(V,)` |
| $\theta$ | all model weights | |
| $\mathcal{L}$ | loss, mean NLL in nats per token | |
| $\eta$ | learning rate | |
| $\tau$ | sampling temperature | |
| $p$, $q_\theta$ | data distribution, model distribution | |

**Tensor shape convention:** activations are `(B, T, d)`. Attention tensors are `(B, h, T, d_k)`. Attention scores are `(B, h, T, S)`.
