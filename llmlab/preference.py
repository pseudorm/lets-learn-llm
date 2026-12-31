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
def load_preference_pairs(
    n: int,
    split: str = "train_prefs",
    min_gap: float = 3.0,
    max_chars: int = 700,
    repo: str = "HuggingFaceH4/ultrafeedback_binarized",
) -> list[dict]:
    """Stream the first ``n`` preference pairs that pass three filters.

    The filters: the score gap is at least ``min_gap`` (UltraFeedback scores
    are 1 to 10), each text has at most ``max_chars`` characters, and no
    response is empty. Each item has the keys prompt, chosen, rejected (plain
    strings, the last assistant turn) and gap.
    """
    from datasets import load_dataset

    from .env import set_cache_dirs

    set_cache_dirs()
    pairs = []
    for row in load_dataset(repo, split=split, streaming=True):
        gap = row["score_chosen"] - row["score_rejected"]
        chosen = row["chosen"][-1]["content"]  # the last assistant turn
        rejected = row["rejected"][-1]["content"]
        longest = max(len(row["prompt"]), len(chosen), len(rejected))
        has_empty = not chosen.strip() or not rejected.strip()
        if gap < min_gap or longest > max_chars or has_empty:
            continue
        pairs.append(
            dict(prompt=row["prompt"], chosen=chosen, rejected=rejected, gap=gap)
        )
        if len(pairs) >= n:
            break
    return pairs


def encode_completion(
    tok, prompt: str, completion: str, max_len: int = 256, eos: bool = True
):
    """Token ids of chat(prompt) + completion, and a 0/1 mask that is 1 on completion tokens.

    The prompt uses the chat template with the generation prompt. If the text is
    longer than ``max_len``, the end of the completion is cut.
    """
    prompt_text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids = tok(completion, add_special_tokens=False)["input_ids"]
    if eos:
        completion_ids = completion_ids + [tok.eos_token_id]
    prompt_ids = prompt_ids[-(max_len // 2) :]  # keep the end of a very long prompt
    completion_ids = completion_ids[: max_len - len(prompt_ids)]
    ids = prompt_ids + completion_ids
    completion_mask = [0] * len(prompt_ids) + [1] * len(completion_ids)
    return ids, completion_mask


def pad_right(seqs: list[list[int]], value: int) -> torch.Tensor:
    """Pad each list at the end with ``value`` to the longest length -> (B, T)."""
    T = max(len(seq) for seq in seqs)
    return torch.tensor([seq + [value] * (T - len(seq)) for seq in seqs])


def batch_tensors(tok, items: list[tuple[str, str]], max_len: int = 256):
    """items: list of (prompt, completion) -> input_ids, attention_mask, completion_mask (B, T)."""
    encoded = [
        encode_completion(tok, prompt, completion, max_len)
        for prompt, completion in items
    ]
    id_lists = [ids for ids, _ in encoded]
    mask_lists = [mask for _, mask in encoded]
    input_ids = pad_right(id_lists, tok.pad_token_id)
    attention_mask = pad_right([[1] * len(ids) for ids in id_lists], 0)
    completion_mask = pad_right(mask_lists, 0)
    return input_ids, attention_mask, completion_mask


# ---------------------------------------------------------------------------
# Reward model
# ---------------------------------------------------------------------------
def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry negative log-likelihood: -log sigma(r_w - r_l), mean over the batch."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """hidden (B, T, d), attention_mask (B, T) with right padding -> the vector of the last real token (B, d)."""
    last_index = attention_mask.sum(1) - 1  # (B,)
    rows = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[rows, last_index]


class RewardHead(nn.Module):
    """A linear map from a pooled hidden state to one scalar reward."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin = nn.Linear(d, 1)

    def forward(self, hidden):
        """hidden (B, d) -> rewards (B,)."""
        return self.lin(self.norm(hidden)).squeeze(-1)


# ---------------------------------------------------------------------------
# Sequence log-probabilities
# ---------------------------------------------------------------------------
def sequence_logps(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    average: bool = False,
) -> torch.Tensor:
    """Sum (or mean) of log p(token_t | tokens_<t) over the completion tokens. -> (B,).

    logits[:, t] predicts input_ids[:, t + 1], so the targets are shifted by one.
    """
    log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)  # (B, T-1, V)
    targets = input_ids[:, 1:]  # (B, T-1)
    token_logps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    target_mask = completion_mask[:, 1:].to(token_logps.dtype)
    total = (token_logps * target_mask).sum(-1)  # (B,)
    if not average:
        return total
    return total / target_mask.sum(-1).clamp_min(1)


def completion_logps(
    model, tok, items: list[tuple[str, str]], max_len: int = 128, hidden: bool = False
) -> dict:
    """One forward pass over (prompt, completion) items.

    Returns a dict: "sum" (B,) summed completion log-probabilities, "mean" (B,)
    the same divided by the completion length, "n_tokens" (B,), and with
    ``hidden=True`` also "hidden" (B, d), the last-layer vector of the last token.
    """
    input_ids, attention_mask, completion_mask = batch_tensors(tok, items, max_len)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    completion_mask = completion_mask.to(device)
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=hidden,
    )
    total = sequence_logps(output.logits, input_ids, completion_mask)
    # the number of scored tokens (targets are shifted by one)
    num_tokens = completion_mask[:, 1:].sum(-1).clamp_min(1)
    result = {"sum": total, "mean": total / num_tokens, "n_tokens": num_tokens}
    if hidden:
        result["hidden"] = last_token_pool(output.hidden_states[-1], attention_mask)
    return result


@torch.no_grad()
def score_pairs(
    model, tok, pairs: list[dict], max_len: int = 128, bs: int = 16, hidden: bool = True
) -> dict:
    """completion_logps for the chosen and the rejected response of each pair, in batches of ``bs`` pairs.

    Returns {"chosen": {...}, "rejected": {...}} with the keys of completion_logps.
    """
    batches = {"chosen": [], "rejected": []}
    for start in range(0, len(pairs), bs):
        chunk = pairs[start : start + bs]
        chosen_items = [(pair["prompt"], pair["chosen"]) for pair in chunk]
        rejected_items = [(pair["prompt"], pair["rejected"]) for pair in chunk]
        # one forward pass: the chosen rows first, then the rejected rows
        result = completion_logps(
            model, tok, chosen_items + rejected_items, max_len, hidden
        )
        size = len(chunk)
        batches["chosen"].append({key: value[:size] for key, value in result.items()})
        batches["rejected"].append({key: value[size:] for key, value in result.items()})
    merged = {}
    for side, results in batches.items():
        merged[side] = {
            key: torch.cat([result[key] for result in results]).cpu()
            for key in results[0]
        }
    return merged


@torch.no_grad()
def generate(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    seed: int = 0,
    bs: int = 16,
) -> list[str]:
    """Sample one response for each prompt with the chat template. Left padding, as generate needs."""
    old_padding_side = tok.padding_side
    tok.padding_side = "left"
    device = next(model.parameters()).device
    responses = []
    try:
        for start in range(0, len(prompts), bs):
            conversations = [
                [{"role": "user", "content": prompt}]
                for prompt in prompts[start : start + bs]
            ]
            encoded = tok.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                padding=True,
            ).to(device)
            torch.manual_seed(seed + start)
            sequences = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=tok.pad_token_id,
            )
            prompt_length = encoded["input_ids"].shape[1]
            for sequence in sequences:
                new_tokens = sequence[prompt_length:]
                responses.append(tok.decode(new_tokens, skip_special_tokens=True))
    finally:
        tok.padding_side = old_padding_side
    return responses


# ---------------------------------------------------------------------------
# Offline preference losses
# ---------------------------------------------------------------------------
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float = 0.1):
    """DPO (Rafailov et al. 2023, Eq. 7). Returns (loss, chosen_rewards, rejected_rewards).

    The implicit reward is beta * (log pi - log pi_ref). The rewards are detached.
    """
    chosen_rewards = beta * (pi_chosen - ref_chosen)
    rejected_rewards = beta * (pi_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards.detach(), rejected_rewards.detach()


def simpo_loss(pi_chosen_avg, pi_rejected_avg, beta: float = 2.0, gamma: float = 1.0):
    """SimPO (Meng et al. 2024, Eq. 6). Inputs are length-averaged log-probabilities (no reference model)."""
    margin = beta * (pi_chosen_avg - pi_rejected_avg) - gamma
    return -F.logsigmoid(margin).mean()


def kto_kl_estimate(pi_mismatched, ref_mismatched) -> torch.Tensor:
    """z0 of KTO (Ethayarajh et al. 2024, Section 4.1): max(0, mean log ratio) on mismatched pairs, detached."""
    return (pi_mismatched - ref_mismatched).mean().clamp_min(0).detach()


def kto_loss(
    pi_logps,
    ref_logps,
    desirable,
    z0,
    beta: float = 0.1,
    lam_d: float = 1.0,
    lam_u: float = 1.0,
):
    """KTO (Ethayarajh et al. 2024, Eq. 8): mean of lambda_y - v(x, y).

    desirable: a bool tensor (B,). z0: a scalar tensor that gets no gradient.
    """
    log_ratios = pi_logps - ref_logps  # r_theta
    value_desirable = lam_d * torch.sigmoid(beta * (log_ratios - z0))
    value_undesirable = lam_u * torch.sigmoid(beta * (z0 - log_ratios))
    values = torch.where(desirable, value_desirable, value_undesirable)
    lambdas = torch.where(
        desirable,
        torch.full_like(log_ratios, lam_d),
        torch.full_like(log_ratios, lam_u),
    )
    return (lambdas - values).mean()


# ---------------------------------------------------------------------------
# The KL-constrained objective and its optimum (a discrete "bandit" view)
# ---------------------------------------------------------------------------
def optimal_policy(
    ref_probs: torch.Tensor, reward: torch.Tensor, beta: float
) -> torch.Tensor:
    """pi*(y) = pi_ref(y) exp(r(y) / beta) / Z (Rafailov et al. 2023, Eq. 4). Works along the last dim."""
    log_unnormalized = torch.log(ref_probs) + reward / beta
    return torch.softmax(log_unnormalized, dim=-1)  # the softmax divides by Z


def kl_regularized_objective(probs, ref_probs, reward, beta: float):
    """E_{y~pi}[r(y)] - beta * KL(pi || pi_ref), along the last dim."""
    kl = (torch.xlogy(probs, probs) - torch.xlogy(probs, ref_probs)).sum(-1)
    return (probs * reward).sum(-1) - beta * kl


# ---------------------------------------------------------------------------
# PPO pieces
# ---------------------------------------------------------------------------
def kl_shaped_rewards(
    score: torch.Tensor,
    logp: torch.Tensor,
    ref_logp: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Per-token rewards: -beta * (log pi - log pi_ref) at each token, plus the reward-model score at the last token.

    score (B,), logp, ref_logp, mask (B, T) -> (B, T). The sum over t is r - beta * log(pi / pi_ref).
    """
    rewards = -beta * (logp - ref_logp) * mask
    # The running count is largest first at the last 1, and argmax returns the
    # first position of the largest value: the index of the last 1 in each row.
    last_index = mask.long().cumsum(-1).argmax(-1)
    rows = torch.arange(score.size(0))
    rewards[rows, last_index] += score
    return rewards


def ppo_clip_loss(
    logp_new, logp_old, advantages, mask, eps: float = 0.2
) -> torch.Tensor:
    """Negative clipped surrogate (Schulman et al. 2017, Eq. 7), mean over the unmasked tokens."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - eps, 1 + eps) * advantages
    surrogate = torch.minimum(unclipped, clipped)
    return -(surrogate * mask).sum() / mask.sum()


# ---------------------------------------------------------------------------
# A minimal LoRA (duplicates the idea of notebook 21)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * x A^T B^T. B starts at zero, so the model starts unchanged."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        weight = base.weight
        init_A = torch.randn(
            r, base.in_features, device=weight.device, dtype=weight.dtype
        )
        self.A = nn.Parameter(init_A / math.sqrt(base.in_features))
        self.B = nn.Parameter(
            torch.zeros(base.out_features, r, device=weight.device, dtype=weight.dtype)
        )
        self.scale = alpha / r
        self.enabled = True

    def forward(self, x):
        output = self.base(x)
        if self.enabled:
            output = output + (x @ self.A.T @ self.B.T) * self.scale
        return output


def add_lora(
    model: nn.Module, targets=("q_proj", "v_proj"), r: int = 8, alpha: float = 16.0
) -> list[nn.Parameter]:
    """Freeze the model, wrap each nn.Linear whose name ends with a target, and return the new parameters."""
    for param in model.parameters():
        param.requires_grad_(False)
    lora_params = []
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                lora_layer = LoRALinear(child, r, alpha)
                setattr(parent, child_name, lora_layer)
                lora_params += [lora_layer.A, lora_layer.B]
    return lora_params


@contextlib.contextmanager
def lora_disabled(model: nn.Module):
    """Inside this block the model is the base model. DPO uses it as the reference model."""
    lora_layers = [
        module for module in model.modules() if isinstance(module, LoRALinear)
    ]
    for layer in lora_layers:
        layer.enabled = False
    try:
        yield model
    finally:
        for layer in lora_layers:
            layer.enabled = True
