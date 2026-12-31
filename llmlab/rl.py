"""Reasoning with RL: GRPO and its fixes (notebook 23).

This module holds the reference code of notebook 23:

* A verifiable task: two-digit addition as text (``"47+85=132."``). ``AdditionTask``
  makes problems, encodes them for a character GPT, and scores answers with a
  rule (``reward``), not with a learned reward model.
* ``sft_addition_gpt`` trains a small ``llmlab.gpt.GPT`` on the task for a few
  steps, so that it starts RL with a partial accuracy.
* Sampling: ``sample_groups`` draws G completions for each prompt and returns
  the tokens, a mask of the completion tokens, and a flag for truncation.
* ``token_logps`` gives log pi(o_t | q, o_<t) for each completion token.
* GRPO pieces (Shao et al. 2024, Eq. 3 and Eq. 4):
  ``group_advantages`` (with the std scaling of GRPO, or without it as in
  Dr. GRPO), ``k3_kl`` (the KL estimator of Eq. 4), ``grpo_loss`` with three
  loss aggregations ("seq" = GRPO, "token" = DAPO, "constant" = Dr. GRPO).
* DAPO pieces (Yu et al. 2025): ``overlong_penalty`` (Eq. 13) and
  ``dynamic_sampling_mask`` (the constraint 0 < #correct < G of Eq. 11).
* Test-time compute: ``pass_at_k`` (the unbiased estimator of Chen et al.
  2021, Eq. 1), ``majority_vote``.
* ``grpo_step`` and ``grpo_train``: a complete on-policy GRPO loop on CPU.
  With ``GRPOConfig(advantage="rft")`` the same loop is online rejection
  sampling fine-tuning (Shao et al. 2024, Section 5.2.1): the advantage is the
  0/1 reward, so wrong samples get no gradient.

Conventions: a group is G completions for one prompt. Tensors of rewards have
shape (B * G,), with the G completions of a prompt next to each other.
Per-token tensors have shape (B * G, L), where L is the completion length.
"""

from __future__ import annotations

import copy
import math
import random
import time
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .gpt import GPT, GPTConfig


# ---------------------------------------------------------------------------
# The task: two-digit addition with a rule-based reward
# ---------------------------------------------------------------------------
class AdditionTask:
    """Problems "a+b=" with 10 <= a, b <= 99. The answer is the decimal sum, then ".".

    The prompt always has 6 characters, so all prompts in a batch have the same
    length and no padding is necessary.
    """

    chars = "0123456789+=."
    stop = "."

    def __init__(self, lo: int = 10, hi: int = 99):
        self.lo, self.hi = lo, hi
        self.stoi = {char: index for index, char in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
        self.stop_id = self.stoi[self.stop]
        self.prompt_len = 6

    def encode(self, s: str) -> list[int]:
        return [self.stoi[char] for char in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[token] for token in ids)

    def problems(self, n: int, seed: int = 0) -> list[tuple[int, int]]:
        rng = random.Random(seed)
        return [
            (rng.randint(self.lo, self.hi), rng.randint(self.lo, self.hi))
            for _ in range(n)
        ]

    def prompt(self, a: int, b: int) -> str:
        return f"{a}+{b}="

    def answer_of(self, completion: str) -> str | None:
        """The text before the first ".", or None if there is no "." (a truncated completion)."""
        if self.stop not in completion:
            return None
        answer = completion.split(self.stop)[0]
        return answer if answer.isdigit() else None

    def reward(self, completion: str, a: int, b: int) -> float:
        """1.0 if the completion is exactly the correct sum followed by ".", else 0.0."""
        return 1.0 if self.answer_of(completion) == str(a + b) else 0.0


def _answer_loss(model, task: AdditionTask, texts: list[str], device) -> torch.Tensor:
    """Next-token cross-entropy on the answer tokens of full strings "a+b=s.".

    The loss covers the answer up to and including the first "." after the prompt.
    The prompt and the padding get the label -100, so they add no loss.
    """
    prompt_len = task.prompt_len
    padded_len = prompt_len + 4  # the longest answer "198." has 4 characters
    rows = [task.encode(text.ljust(padded_len, ".")) for text in texts]
    tokens = torch.tensor(rows, device=device)
    logits, _ = model(tokens[:, :-1])
    targets = tokens[:, 1:].clone()
    targets[:, : prompt_len - 1] = -100  # no loss on the prompt
    for row_index, text in enumerate(texts):
        answer_end = text.index(".", prompt_len)  # no loss after the first "."
        targets[row_index, answer_end:] = -100
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
    )


def sft_addition_gpt(
    task: AdditionTask,
    steps: int = 300,
    batch_size: int = 64,
    lr: float = 3e-3,
    n_layer: int = 2,
    n_embd: int = 64,
    n_head: int = 4,
    seed: int = 0,
    device="cpu",
    verbose: bool = False,
) -> GPT:
    """Supervised training of a small GPT on "a+b=s." strings. The loss covers the answer tokens only."""
    torch.manual_seed(seed)
    cfg = GPTConfig(
        vocab_size=task.vocab_size,
        block_size=16,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
    )
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0
    )
    rng = random.Random(seed + 1)
    for step in range(steps):
        texts = []
        for _ in range(batch_size):
            a = rng.randint(task.lo, task.hi)
            b = rng.randint(task.lo, task.hi)
            texts.append(f"{a}+{b}={a + b}.")
        loss = _answer_loss(model, task, texts, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if verbose and (step + 1) % max(1, steps // 4) == 0:
            print(f"SFT step {step + 1:4d}  loss {loss.item():.3f}")
    return model.eval()


def finetune_on_texts(
    model: GPT,
    task: AdditionTask,
    texts: list[str],
    steps: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    device="cpu",
) -> GPT:
    """SFT on full strings "a+b=s." (rejection-sampling SFT). The loss covers the answer tokens only."""
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0
    )
    rng = random.Random(seed)
    for _ in range(steps):
        batch = [rng.choice(texts) for _ in range(batch_size)]
        loss = _answer_loss(model, task, batch, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


# ---------------------------------------------------------------------------
# Sampling and log-probabilities
# ---------------------------------------------------------------------------
@dataclass
class Rollout:
    """G completions for each prompt.

    ids: (N, P + L), the prompt and completion tokens.
    mask: (N, L), 1 for the completion tokens up to and including the stop token.
    truncated: (N,), True if the completion has no stop token.
    texts: the N completions as text, without the tokens after the stop token.
    """

    ids: torch.Tensor
    mask: torch.Tensor
    truncated: torch.Tensor
    texts: list[str]


@torch.no_grad()
def sample_groups(
    model,
    task: AdditionTask,
    problems,
    G: int,
    max_new: int = 5,
    temperature: float = 1.0,
    generator=None,
    device="cpu",
) -> Rollout:
    """Draw G completions for each problem. Problem i owns the rows i*G ... i*G + G - 1."""
    prompts = [task.encode(task.prompt(a, b)) for a, b in problems for _ in range(G)]
    tokens = torch.tensor(prompts, device=device)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    mask = torch.zeros(len(prompts), max_new, device=device)
    for position in range(max_new):
        logits, _ = model(tokens)
        next_logits = logits[:, -1].float() / max(temperature, 1e-6)
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1, generator=generator)
        # a finished row only repeats the stop token, and the mask hides it
        stop_tokens = torch.full_like(next_token, task.stop_id)
        next_token = torch.where(done[:, None], stop_tokens, next_token)
        mask[:, position] = (~done).float()
        done = done | (next_token[:, 0] == task.stop_id)
        tokens = torch.cat([tokens, next_token], dim=1)
    completions = tokens[:, task.prompt_len :].tolist()
    texts = []
    for completion, row_mask in zip(completions, mask.tolist()):
        kept = [token for token, keep in zip(completion, row_mask) if keep > 0]
        texts.append(task.decode(kept))
    return Rollout(ids=tokens, mask=mask, truncated=~done, texts=texts)


def token_logps(
    model, ids: torch.Tensor, prompt_len: int, temperature: float = 1.0
) -> torch.Tensor:
    """log pi(o_t | q, o_<t) for each completion token. ids (N, P + L) -> (N, L)."""
    logits, _ = model(ids[:, :-1])
    # the logits at position t predict token t + 1, so the completion starts at P - 1
    logits = logits[:, prompt_len - 1 :].float() / temperature
    logp_all = torch.log_softmax(logits, -1)  # (N, L, vocab)
    completion = ids[:, prompt_len:, None]  # (N, L, 1)
    return logp_all.gather(-1, completion).squeeze(-1)


@torch.no_grad()
def completion_entropy(
    model,
    ids: torch.Tensor,
    mask: torch.Tensor,
    prompt_len: int,
    temperature: float = 1.0,
) -> float:
    """Mean entropy (nats) of the next-token distribution over the completion tokens."""
    logits, _ = model(ids[:, :-1])
    logits = logits[:, prompt_len - 1 :].float() / temperature
    logp = torch.log_softmax(logits, -1)
    entropy = -(logp.exp() * logp).sum(-1)  # (N, L)
    num_tokens = mask.sum().clamp(min=1)
    return ((entropy * mask).sum() / num_tokens).item()


# ---------------------------------------------------------------------------
# GRPO pieces
# ---------------------------------------------------------------------------
def group_advantages(
    rewards: torch.Tensor, G: int, scale_std: bool = True, eps: float = 1e-4
) -> torch.Tensor:
    """A_i = (r_i - mean(group)) / (std(group) + eps). Without scale_std: A_i = r_i - mean(group) (Dr. GRPO).

    rewards (B * G,) -> (B * G,). The std is the sample std (Bessel correction), as in TRL.
    """
    group_rewards = rewards.view(-1, G)  # (B, G)
    advantages = group_rewards - group_rewards.mean(dim=1, keepdim=True)
    if scale_std:
        advantages = advantages / (group_rewards.std(dim=1, keepdim=True) + eps)
    return advantages.reshape(-1)


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """The KL estimator of Shao et al. 2024, Eq. 4: pi_ref/pi - log(pi_ref/pi) - 1, for each token."""
    log_ratio = ref_logp - logp
    return torch.exp(log_ratio) - log_ratio - 1


def aggregate(
    per_token: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "seq",
    max_len: int | None = None,
):
    """Reduce a (N, L) per-token loss to a scalar.

    "seq":      mean over the tokens of each sequence, then mean over sequences (GRPO, Eq. 3).
    "token":    sum over all tokens / number of tokens in the batch (DAPO, Eq. 12).
    "constant": sum over all tokens / (N * max_len) (Dr. GRPO, the MAX_TOKENS constant).
    """
    masked_loss = per_token * mask
    if mode == "seq":
        lengths = mask.sum(-1).clamp(min=1)
        return (masked_loss.sum(-1) / lengths).mean()
    if mode == "token":
        return masked_loss.sum() / mask.sum().clamp(min=1)
    if mode == "constant":
        budget = max_len or mask.size(1)
        return masked_loss.sum() / (mask.size(0) * budget)
    raise ValueError(f"unknown mode {mode!r}")


def grpo_loss(
    logp,
    old_logp,
    ref_logp,
    adv,
    mask,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    beta: float = 0.04,
    mode: str = "seq",
    max_len: int | None = None,
):
    """The negative GRPO objective (Shao et al. 2024, Eq. 3), with the DAPO clip range (Eq. 10).

    logp, old_logp, ref_logp, mask: (N, L). adv: (N,). ref_logp can be None when beta = 0.
    Returns (loss, stats). stats has the mean KL and the fraction of clipped tokens.
    """
    ratio = torch.exp(logp - old_logp)
    token_adv = adv[:, None]
    unclipped = ratio * token_adv
    clipped_term = ratio.clamp(1 - eps_low, 1 + eps_high) * token_adv
    per_token = -torch.minimum(unclipped, clipped_term)
    kl = torch.zeros_like(logp)
    if beta != 0.0:
        kl = k3_kl(logp, ref_logp)
        per_token = per_token + beta * kl
    loss = aggregate(per_token, mask, mode, max_len)
    clipped_low = (ratio < 1 - eps_low) & (token_adv < 0)
    clipped_high = (ratio > 1 + eps_high) & (token_adv > 0)
    clipped = clipped_low | clipped_high
    num_tokens = mask.sum().clamp(min=1)
    stats = dict(
        kl=((kl * mask).sum() / num_tokens).item(),
        clip_frac=((clipped.float() * mask).sum() / num_tokens).item(),
    )
    return loss, stats


# ---------------------------------------------------------------------------
# DAPO pieces
# ---------------------------------------------------------------------------
def overlong_penalty(length, l_max: int, l_cache: int):
    """Soft Overlong Punishment (Yu et al. 2025, Eq. 13), added to the correctness reward.

    0 if |y| <= l_max - l_cache, a linear ramp from 0 to -1 inside the cache, -1 if |y| > l_max.
    """
    length = torch.as_tensor(length, dtype=torch.float32)
    soft_limit = l_max - l_cache
    ramp = (soft_limit - length) / l_cache
    penalty = torch.where(length <= soft_limit, torch.zeros_like(length), ramp)
    return torch.where(length > l_max, torch.full_like(length, -1.0), penalty)


def dynamic_sampling_mask(rewards: torch.Tensor, G: int) -> torch.Tensor:
    """True for the groups with 0 < #correct < G (Yu et al. 2025, Eq. 11). (B * G,) -> (B,)."""
    correct = (rewards.view(-1, G) > 0).sum(1)
    return (correct > 0) & (correct < G)


# ---------------------------------------------------------------------------
# Test-time compute
# ---------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021, Eq. 1 and Figure 3)."""
    num_wrong = n - c
    if num_wrong < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(num_wrong + 1, n + 1))


def majority_vote(answers) -> str | None:
    """The most frequent answer that is not None. Ties go to the answer that comes first."""
    votes = Counter(answer for answer in answers if answer is not None)
    if not votes:
        return None
    best_count = max(votes.values())
    for answer in answers:
        if answer is not None and votes[answer] == best_count:
            return answer
    return None  # not reached: some answer has best_count votes


@torch.no_grad()
def accuracy(
    model,
    task: AdditionTask,
    problems,
    greedy: bool = True,
    device="cpu",
    seed: int = 0,
) -> float:
    """Fraction of problems solved with one completion (greedy, or one sample at temperature 1)."""
    generator = torch.Generator().manual_seed(seed)
    temperature = 1e-6 if greedy else 1.0  # sample_groups treats 1e-6 as argmax
    rollout = sample_groups(
        model,
        task,
        problems,
        G=1,
        temperature=temperature,
        generator=generator,
        device=device,
    )
    rewards = [task.reward(text, a, b) for text, (a, b) in zip(rollout.texts, problems)]
    return sum(rewards) / len(problems)


# ---------------------------------------------------------------------------
# A complete GRPO loop
# ---------------------------------------------------------------------------
@dataclass
class GRPOConfig:
    steps: int = 30
    prompts_per_step: int = 16
    G: int = 16
    lr: float = 1e-3
    beta: float = 0.04
    eps_low: float = 0.2
    eps_high: float = 0.2
    mu: int = 2  # policy updates per batch of rollouts (mu in Algorithm 1)
    mode: str = "seq"  # loss aggregation: "seq", "token", or "constant"
    scale_std: bool = True  # False: Dr. GRPO advantages
    # "group" (GRPO) or "rft": A = r, so only correct samples get a gradient
    advantage: str = "group"
    dynamic_sampling: bool = False
    max_new: int = 5
    temperature: float = 1.0
    seed: int = 0


def _sample_and_score(policy, task: AdditionTask, problems, cfg, generator, device):
    """Sample cfg.G completions for each problem and score them. Returns (rollout, rewards)."""
    rollout = sample_groups(
        policy, task, problems, cfg.G, cfg.max_new, cfg.temperature, generator, device
    )
    row_problems = [problem for problem in problems for _ in range(cfg.G)]
    rewards = torch.tensor(
        [task.reward(text, a, b) for text, (a, b) in zip(rollout.texts, row_problems)]
    )
    return rollout, rewards


def grpo_step(
    policy,
    ref,
    opt,
    task: AdditionTask,
    problems,
    cfg: GRPOConfig,
    generator=None,
    device="cpu",
):
    """One GRPO step: sample, reward, advantages, then cfg.mu gradient steps on the clipped loss.

    problems is a list of (a, b). With cfg.dynamic_sampling, problems can also be a function n -> list,
    and the step samples more problems until it has len(problems) groups with 0 < #correct < G
    (at most 4 extra rounds), as in DAPO Algorithm 1.
    """
    draw = problems if callable(problems) else None
    num_wanted = cfg.prompts_per_step if draw else len(problems)
    batch = draw(num_wanted) if draw else problems
    rollout, rewards = _sample_and_score(policy, task, batch, cfg, generator, device)
    useful_groups = dynamic_sampling_mask(rewards, cfg.G)
    stats = dict(
        reward=rewards.mean().item(),
        frac_zero_adv=1 - useful_groups.float().mean().item(),
        kl=0.0,
        clip_frac=0.0,
        n_sampled=len(batch),
    )
    if cfg.advantage == "group":
        adv = group_advantages(rewards, cfg.G, cfg.scale_std)
    else:
        adv = rewards.clone()
    ids, mask = rollout.ids, rollout.mask
    if cfg.dynamic_sampling:
        keep = useful_groups.repeat_interleave(cfg.G)  # one flag for each row
        ids, mask, adv = ids[keep], mask[keep], adv[keep]
        num_rows_wanted = num_wanted * cfg.G
        max_extra_rounds = 4 if draw else 0
        for _ in range(max_extra_rounds):
            if ids.size(0) >= num_rows_wanted:
                break
            extra = draw(num_wanted)
            extra_rollout, extra_rewards = _sample_and_score(
                policy, task, extra, cfg, generator, device
            )
            extra_keep = dynamic_sampling_mask(extra_rewards, cfg.G)
            extra_keep = extra_keep.repeat_interleave(cfg.G)
            extra_adv = group_advantages(extra_rewards, cfg.G, cfg.scale_std)
            ids = torch.cat([ids, extra_rollout.ids[extra_keep]])
            mask = torch.cat([mask, extra_rollout.mask[extra_keep]])
            adv = torch.cat([adv, extra_adv[extra_keep]])
            stats["n_sampled"] += len(extra)
        ids = ids[:num_rows_wanted]
        mask = mask[:num_rows_wanted]
        adv = adv[:num_rows_wanted]
    if ids.size(0) == 0:
        return stats
    prompt_len = task.prompt_len
    with torch.no_grad():
        old_logp = token_logps(policy, ids, prompt_len, cfg.temperature)
        stats["entropy"] = completion_entropy(
            policy, ids, mask, prompt_len, cfg.temperature
        )
        ref_logp = None
        if cfg.beta:
            ref_logp = token_logps(ref, ids, prompt_len, cfg.temperature)
    for _ in range(cfg.mu):
        logp = token_logps(policy, ids, prompt_len, cfg.temperature)
        loss, loss_stats = grpo_loss(
            logp,
            old_logp,
            ref_logp,
            adv,
            mask,
            cfg.eps_low,
            cfg.eps_high,
            cfg.beta,
            cfg.mode,
            cfg.max_new,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    stats.update(kl=loss_stats["kl"], clip_frac=loss_stats["clip_frac"])
    return stats


def grpo_train(
    policy,
    task: AdditionTask,
    cfg: GRPOConfig,
    eval_problems=None,
    device="cpu",
    verbose: bool = True,
    log_every: int = 5,
    step_fn=None,
):
    """Train policy in place with GRPO. The reference model is a frozen copy of the start policy.

    step_fn has the signature of grpo_step (the default). The notebook passes the learner's version.

    Returns a list of per-step stats (reward, fraction of groups with zero advantage, KL, ...).
    """
    ref = copy.deepcopy(policy).eval()
    for param in ref.parameters():
        param.requires_grad_(False)
    policy.train()
    opt = torch.optim.AdamW(
        policy.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=0.0
    )
    generator = torch.Generator().manual_seed(cfg.seed)
    rng = random.Random(cfg.seed + 7)
    step_fn = step_fn or grpo_step

    def draw(n):
        problems = []
        for _ in range(n):
            a = rng.randint(task.lo, task.hi)
            b = rng.randint(task.lo, task.hi)
            problems.append((a, b))
        return problems

    history, t0 = [], time.time()
    for step in range(1, cfg.steps + 1):
        problems = draw if cfg.dynamic_sampling else draw(cfg.prompts_per_step)
        stats = step_fn(policy, ref, opt, task, problems, cfg, generator, device)
        is_log_step = step % log_every == 0 or step == 1
        if eval_problems is not None and is_log_step:
            policy.eval()
            stats["eval_greedy"] = accuracy(
                policy, task, eval_problems, greedy=True, device=device
            )
            policy.train()
        history.append(stats)
        if verbose and is_log_step:
            print(_log_line(step, stats, time.time() - t0))
    policy.eval()
    return history


def _log_line(step: int, stats: dict, seconds: float) -> str:
    """One progress line of grpo_train. Shows only the keys that stats has."""
    parts = [f"step {step:3d}", f"reward {stats['reward']:.3f}"]
    for key, fmt in [("frac_zero_adv", ".0%"), ("kl", ".4f"), ("clip_frac", ".1%")]:
        if key in stats:
            parts.append(f"{key} {stats[key]:{fmt}}")
    if "eval_greedy" in stats:
        parts.append(f"eval greedy {stats['eval_greedy']:.1%}")
    parts.append(f"{seconds:.0f}s")
    return " | ".join(parts)
