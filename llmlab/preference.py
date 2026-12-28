"""Preference alignment: reward models, DPO, SimPO, KTO, and PPO pieces (notebook 22).

This module holds the reference code of notebook 22:

* Data: ``load_preference_pairs`` streams a small sample of
  ``HuggingFaceH4/ultrafeedback_binarized`` and keeps clear preferences.
  ``encode_completion`` and ``pad_right`` make the tensors that a causal LM needs.
* Reward model: ``bt_loss`` (Bradley-Terry), ``last_token_pool``, ``RewardHead``.
* Sequence scores: ``sequence_logps`` sums (or averages) the log-probabilities of
  the completion tokens only. ``completion_logps``, ``score_pairs`` and
  ``generate`` run a Hugging Face model on chat-formatted text.
* Offline losses: ``dpo_loss`` (Rafailov et al. 2023, Eq. 7), ``simpo_loss``
  (Meng et al. 2024, Eq. 6), ``kto_loss`` and ``kto_kl_estimate`` (Ethayarajh et
  al. 2024, Eq. 8 and Section 4.1).
* The closed-form optimum of the KL-constrained objective: ``optimal_policy``
  and ``kl_regularized_objective`` (Rafailov et al. 2023, Eq. 3 and Eq. 4).
* PPO pieces: ``kl_shaped_rewards`` (a per-token KL penalty, Ouyang et al. 2022,
  Eq. 2) and ``ppo_clip_loss`` (Schulman et al. 2017, Eq. 7).
* A minimal LoRA (``LoRALinear``, ``add_lora``, ``lora_disabled``). Notebook 21
  teaches LoRA. This copy exists so that notebook 22 does not depend on it.

Conventions: a "logp" is the log-probability of a full completion given its
prompt, shape ``(B,)``. Chosen means preferred (``y_w``), rejected means
dispreferred (``y_l``). All losses return the batch mean.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_preference_pairs(n: int, split: str = "train_prefs", min_gap: float = 3.0, max_chars: int = 700,
                          repo: str = "HuggingFaceH4/ultrafeedback_binarized") -> list[dict]:
    """Stream the first ``n`` preference pairs that pass three filters.

    The filters: the score gap is at least ``min_gap`` (UltraFeedback scores
    are 1 to 10), each text has at most ``max_chars`` characters, and no
    response is empty. Each item has the keys prompt, chosen, rejected (plain
    strings, the last assistant turn) and gap.
    """
    from datasets import load_dataset

    from .env import set_cache_dirs

    set_cache_dirs()
    out = []
    for row in load_dataset(repo, split=split, streaming=True):
        gap = row["score_chosen"] - row["score_rejected"]
        c, r = row["chosen"][-1]["content"], row["rejected"][-1]["content"]
        if gap < min_gap or max(len(row["prompt"]), len(c), len(r)) > max_chars or not c.strip() or not r.strip():
            continue
        out.append(dict(prompt=row["prompt"], chosen=c, rejected=r, gap=gap))
        if len(out) >= n:
            break
    return out


def encode_completion(tok, prompt: str, completion: str, max_len: int = 256, eos: bool = True):
    """Token ids of chat(prompt) + completion, and a 0/1 mask that is 1 on completion tokens.

    The prompt uses the chat template with the generation prompt. If the text is
    longer than ``max_len``, the end of the completion is cut.
    """
    p = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                tokenize=False)
    p_ids = tok(p, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    if eos:
        c_ids = c_ids + [tok.eos_token_id]
    p_ids = p_ids[-(max_len // 2):]                   # keep the end of a very long prompt
    c_ids = c_ids[: max_len - len(p_ids)]
    return p_ids + c_ids, [0] * len(p_ids) + [1] * len(c_ids)


def pad_right(seqs: list[list[int]], value: int) -> torch.Tensor:
    T = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (T - len(s)) for s in seqs])


def batch_tensors(tok, items: list[tuple[str, str]], max_len: int = 256):
    """items: list of (prompt, completion) -> input_ids, attention_mask, completion_mask (B, T)."""
    enc = [encode_completion(tok, p, c, max_len) for p, c in items]
    ids = pad_right([e[0] for e in enc], tok.pad_token_id)
    attn = pad_right([[1] * len(e[0]) for e in enc], 0)
    comp = pad_right([e[1] for e in enc], 0)
    return ids, attn, comp


# ---------------------------------------------------------------------------
# Reward model
# ---------------------------------------------------------------------------
def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry negative log-likelihood: -log sigma(r_w - r_l), mean over the batch."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """hidden (B, T, d), attention_mask (B, T) with right padding -> the vector of the last real token (B, d)."""
    last = attention_mask.sum(1) - 1
    return hidden[torch.arange(hidden.size(0), device=hidden.device), last]


class RewardHead(nn.Module):
    """A linear map from a pooled hidden state to one scalar reward."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin = nn.Linear(d, 1)

    def forward(self, h):
        return self.lin(self.norm(h)).squeeze(-1)


# ---------------------------------------------------------------------------
# Sequence log-probabilities
# ---------------------------------------------------------------------------
def sequence_logps(logits: torch.Tensor, input_ids: torch.Tensor, completion_mask: torch.Tensor,
                   average: bool = False) -> torch.Tensor:
    """Sum (or mean) of log p(token_t | tokens_<t) over the completion tokens. -> (B,).

    logits[:, t] predicts input_ids[:, t + 1], so the targets are shifted by one.
    """
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tok_logp = logp.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    mask = completion_mask[:, 1:].to(tok_logp.dtype)
    total = (tok_logp * mask).sum(-1)
    return total / mask.sum(-1).clamp_min(1) if average else total


def completion_logps(model, tok, items: list[tuple[str, str]], max_len: int = 128, hidden: bool = False) -> dict:
    """One forward pass over (prompt, completion) items.

    Returns a dict: "sum" (B,) summed completion log-probabilities, "mean" (B,)
    the same divided by the completion length, "n_tokens" (B,), and with
    ``hidden=True`` also "hidden" (B, d), the last-layer vector of the last token.
    """
    ids, attn, comp = batch_tensors(tok, items, max_len)
    dev = next(model.parameters()).device
    ids, attn, comp = ids.to(dev), attn.to(dev), comp.to(dev)
    out = model(input_ids=ids, attention_mask=attn, output_hidden_states=hidden)
    total = sequence_logps(out.logits, ids, comp)
    n = comp[:, 1:].sum(-1).clamp_min(1)
    res = {"sum": total, "mean": total / n, "n_tokens": n}
    if hidden:
        res["hidden"] = last_token_pool(out.hidden_states[-1], attn)
    return res


@torch.no_grad()
def score_pairs(model, tok, pairs: list[dict], max_len: int = 128, bs: int = 16, hidden: bool = True) -> dict:
    """completion_logps for the chosen and the rejected response of each pair, in batches of ``bs`` pairs.

    Returns {"chosen": {...}, "rejected": {...}} with the keys of completion_logps.
    """
    out = {"chosen": [], "rejected": []}
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        items = [(p["prompt"], p["chosen"]) for p in chunk] + [(p["prompt"], p["rejected"]) for p in chunk]
        res = completion_logps(model, tok, items, max_len, hidden)
        k = len(chunk)
        out["chosen"].append({key: v[:k] for key, v in res.items()})
        out["rejected"].append({key: v[k:] for key, v in res.items()})
    return {side: {key: torch.cat([r[key] for r in rows]).cpu() for key in rows[0]} for side, rows in out.items()}


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int = 64, temperature: float = 0.7,
             seed: int = 0, bs: int = 16) -> list[str]:
    """Sample one response for each prompt with the chat template. Left padding, as generate needs."""
    side, tok.padding_side = tok.padding_side, "left"
    dev = next(model.parameters()).device
    out = []
    try:
        for i in range(0, len(prompts), bs):
            msgs = [[{"role": "user", "content": q}] for q in prompts[i:i + bs]]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True, padding=True).to(dev)
            torch.manual_seed(seed + i)
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                               pad_token_id=tok.pad_token_id)
            out += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True) for x in g]
    finally:
        tok.padding_side = side
    return out


# ---------------------------------------------------------------------------
# Offline preference losses
# ---------------------------------------------------------------------------
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float = 0.1):
    """DPO (Rafailov et al. 2023, Eq. 7). Returns (loss, chosen_rewards, rejected_rewards).

    The implicit reward is beta * (log pi - log pi_ref). The rewards are detached.
    """
    chosen = beta * (pi_chosen - ref_chosen)
    rejected = beta * (pi_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen - rejected).mean()
    return loss, chosen.detach(), rejected.detach()


def simpo_loss(pi_chosen_avg, pi_rejected_avg, beta: float = 2.0, gamma: float = 1.0):
    """SimPO (Meng et al. 2024, Eq. 6). Inputs are length-averaged log-probabilities (no reference model)."""
    return -F.logsigmoid(beta * (pi_chosen_avg - pi_rejected_avg) - gamma).mean()


def kto_kl_estimate(pi_mismatched, ref_mismatched) -> torch.Tensor:
    """z0 of KTO (Ethayarajh et al. 2024, Section 4.1): max(0, mean log ratio) on mismatched pairs, detached."""
    return (pi_mismatched - ref_mismatched).mean().clamp_min(0).detach()


def kto_loss(pi_logps, ref_logps, desirable, z0, beta: float = 0.1, lam_d: float = 1.0, lam_u: float = 1.0):
    """KTO (Ethayarajh et al. 2024, Eq. 8): mean of lambda_y - v(x, y).

    desirable: a bool tensor (B,). z0: a scalar tensor that gets no gradient.
    """
    r = pi_logps - ref_logps
    v = torch.where(desirable, lam_d * torch.sigmoid(beta * (r - z0)), lam_u * torch.sigmoid(beta * (z0 - r)))
    lam = torch.where(desirable, torch.full_like(r, lam_d), torch.full_like(r, lam_u))
    return (lam - v).mean()


# ---------------------------------------------------------------------------
# The KL-constrained objective and its optimum (a discrete "bandit" view)
# ---------------------------------------------------------------------------
def optimal_policy(ref_probs: torch.Tensor, reward: torch.Tensor, beta: float) -> torch.Tensor:
    """pi*(y) = pi_ref(y) exp(r(y) / beta) / Z (Rafailov et al. 2023, Eq. 4). Works along the last dim."""
    return torch.softmax(torch.log(ref_probs) + reward / beta, dim=-1)


def kl_regularized_objective(probs, ref_probs, reward, beta: float):
    """E_{y~pi}[r(y)] - beta * KL(pi || pi_ref), along the last dim."""
    kl = (torch.xlogy(probs, probs) - torch.xlogy(probs, ref_probs)).sum(-1)
    return (probs * reward).sum(-1) - beta * kl


# ---------------------------------------------------------------------------
# PPO pieces
# ---------------------------------------------------------------------------
def kl_shaped_rewards(score: torch.Tensor, logp: torch.Tensor, ref_logp: torch.Tensor, mask: torch.Tensor,
                      beta: float) -> torch.Tensor:
    """Per-token rewards: -beta * (log pi - log pi_ref) at each token, plus the reward-model score at the last token.

    score (B,), logp, ref_logp, mask (B, T) -> (B, T). The sum over t is r - beta * log(pi / pi_ref).
    """
    rewards = -beta * (logp - ref_logp) * mask
    last = mask.long().cumsum(-1).argmax(-1)          # index of the last 1 in each row
    rewards[torch.arange(score.size(0)), last] += score
    return rewards


def ppo_clip_loss(logp_new, logp_old, advantages, mask, eps: float = 0.2) -> torch.Tensor:
    """Negative clipped surrogate (Schulman et al. 2017, Eq. 7), mean over the unmasked tokens."""
    ratio = torch.exp(logp_new - logp_old)
    surr = torch.minimum(ratio * advantages, ratio.clamp(1 - eps, 1 + eps) * advantages)
    return -(surr * mask).sum() / mask.sum()


# ---------------------------------------------------------------------------
# A minimal LoRA (duplicates the idea of notebook 21)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * x A^T B^T. B starts at zero, so the model starts unchanged."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        w = base.weight
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=w.device, dtype=w.dtype) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        self.scale = alpha / r
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + (x @ self.A.T @ self.B.T) * self.scale
        return y


def add_lora(model: nn.Module, targets=("q_proj", "v_proj"), r: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
    """Freeze the model, wrap each nn.Linear whose name ends with a target, and return the new parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                lora = LoRALinear(child, r, alpha)
                setattr(mod, child_name, lora)
                params += [lora.A, lora.B]
    return params


@contextlib.contextmanager
def lora_disabled(model: nn.Module):
    """Inside this block the model is the base model. DPO uses it as the reference model."""
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m in mods:
            m.enabled = True
