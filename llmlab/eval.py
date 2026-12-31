"""Small evaluation helpers that many notebooks use.

Notebook 04 (Evaluate and benchmark an LLM) teaches these functions and
extends this module with task evaluators in ``llmlab.eval_tasks``. The
functions here are deliberately small and model-agnostic.

A "scorer" is a function ``logprobs(context_ids, continuation_ids) -> list[float]``
that returns the log-probability of each continuation token given the context.
``make_hf_scorer`` and ``make_gpt_scorer`` build one for a Hugging Face model
and for ``llmlab.gpt.GPT``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

Scorer = Callable[[list[int], list[int]], list[float]]


@torch.no_grad()
def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(targets[t] | ...) for each position. logits (T, V), targets (T,) -> (T,)."""
    return (
        F.log_softmax(logits.float(), dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    )


def perplexity(total_nll_nats: float, n_tokens: int) -> float:
    """exp(mean NLL per token)."""
    return math.exp(total_nll_nats / n_tokens)


def bits_per_byte(total_nll_nats: float, n_bytes: int) -> float:
    """Total NLL in nats over the UTF-8 byte count, in bits. It does not depend on the tokenizer."""
    return total_nll_nats / (n_bytes * math.log(2))


def make_hf_scorer(model, device="cpu", max_len: int | None = None) -> Scorer:
    """A scorer for a Hugging Face causal LM."""
    max_len = max_len or getattr(model.config, "max_position_embeddings", 2048)

    @torch.no_grad()
    def score(ctx: list[int], cont: list[int]) -> list[float]:
        ids = (ctx + cont)[-max_len:]
        n_cont = min(len(cont), len(ids) - 1)
        x = torch.tensor([ids], device=device)
        logits = model(x).logits[0, :-1]
        lp = token_logprobs(logits, x[0, 1:])
        return lp[-n_cont:].tolist()

    return score


def make_gpt_scorer(model, device="cpu") -> Scorer:
    """A scorer for llmlab.gpt.GPT (or any model that returns (logits, loss))."""
    block = model.cfg.block_size

    @torch.no_grad()
    def score(ctx: list[int], cont: list[int]) -> list[float]:
        ids = (ctx + cont)[-(block + 1) :]
        n_cont = min(len(cont), len(ids) - 1)
        x = torch.tensor([ids[:-1]], device=device)
        logits, _ = model(x)
        lp = token_logprobs(logits[0], torch.tensor(ids[1:], device=device))
        return lp[-n_cont:].tolist()

    return score


def loglik_choice(
    score: Scorer,
    ctx: list[int],
    choices: Sequence[list[int]],
    choice_texts: Sequence[str] | None = None,
    norm: str = "none",
) -> int:
    """Index of the choice with the highest (normalized) log-likelihood.

    norm: "none" (sum of log-probs), "token" (mean per token), or "char"
    (sum divided by the number of characters, needs choice_texts).
    """
    best, best_i = -float("inf"), 0
    for i, c in enumerate(choices):
        s = sum(score(ctx, c))
        if norm == "token":
            s /= max(1, len(c))
        elif norm == "char":
            s /= max(1, len(choice_texts[i]))
        if s > best:
            best, best_i = s, i
    return best_i


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
):
    """Mean and a (1 - alpha) percentile bootstrap confidence interval."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    lo, hi = means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot) - 1]
    return sum(values) / n, lo, hi


def standard_error(values: Sequence[float]) -> float:
    n = len(values)
    m = sum(values) / n
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1) / n)
