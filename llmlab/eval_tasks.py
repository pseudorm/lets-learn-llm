"""Task evaluators from notebook 04 (Evaluate and benchmark an LLM).

This module builds on ``llmlab.eval``. It contains:

* batched log-likelihood scoring for Hugging Face models and ``llmlab.gpt.GPT``,
* loaders for small samples of HellaSwag, ARC, GSM8K, and HumanEval, with the
  same preprocessing as lm-evaluation-harness 0.4,
* scoring rules for multiple-choice tasks (cloze with none / token / char / PMI
  normalization, and the lettered MCF form),
* answer extraction for GSM8K, the unbiased pass@k estimator,
* a sandboxed runner for model-written code (subprocess, timeout, resource
  limits, no network, temporary folder inside ``data/``),
* statistics helpers (paired standard error, sample size) and n-gram overlap.

Later notebooks (05, 06, 10, 17, 21-26) import the evaluators from here.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

from .env import repo_root, set_cache_dirs

# ----------------------------------------------------------------------------- scoring

# (ids, attention mask) -> logits
LogitsFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def hf_logits_fn(model) -> LogitsFn:
    """Wrap a Hugging Face causal LM as ``f(ids, mask) -> logits``."""

    @torch.inference_mode()
    def logits_fn(ids, mask):
        return model(input_ids=ids, attention_mask=mask).logits

    return logits_fn


def gpt_logits_fn(model) -> LogitsFn:
    """Wrap ``llmlab.gpt.GPT``. It has no padding mask, so use right padding only."""

    @torch.inference_mode()
    def logits_fn(ids, mask):
        logits, _ = model(ids[:, -model.cfg.block_size :])
        return logits

    return logits_fn


def _right_pad(
    sequences: Sequence[list[int]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Put the sequences in one (B, T) tensor, padded on the right, and its mask."""
    max_length = max(len(seq) for seq in sequences)
    ids = torch.full((len(sequences), max_length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), max_length), dtype=torch.long)
    for row, seq in enumerate(sequences):
        ids[row, : len(seq)] = torch.tensor(seq)
        mask[row, : len(seq)] = 1
    return ids, mask


@torch.inference_mode()
def continuation_logprobs(
    logits_fn: LogitsFn,
    pairs: Sequence[tuple[list[int], list[int]]],
    pad_id: int = 0,
    batch_size: int = 16,
    max_len: int | None = None,
    device="cpu",
) -> list[list[float]]:
    """Log-probability of each continuation token, for many (context, continuation) pairs.

    The pairs are right-padded into batches, so one forward pass scores many choices.
    If ``max_len`` is set, the context is cut from the left.
    """
    results: list[list[float] | None] = [None] * len(pairs)
    # Longest first, so that each batch holds sequences of similar length (less padding).
    longest_first = sorted(
        range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1]))
    )
    for start in range(0, len(longest_first), batch_size):
        batch_indices = longest_first[start : start + batch_size]
        sequences, n_scored = [], []
        for pair_index in batch_indices:
            context, continuation = pairs[pair_index]
            seq = context + continuation
            if max_len is not None:
                seq = seq[-(max_len + 1) :]
            sequences.append(seq)
            # The first token has no prediction, so at most len(seq) - 1 are scored.
            n_scored.append(min(len(continuation), len(seq) - 1))
        ids, mask = _right_pad(sequences, pad_id)
        ids, mask = ids.to(device), mask.to(device)
        logits = logits_fn(ids[:, :-1], mask[:, :-1]).float()
        logprobs = F.log_softmax(logits, dim=-1)  # (B, T-1, V)
        targets = ids[:, 1:, None]
        token_logprobs = logprobs.gather(-1, targets).squeeze(-1)  # (B, T-1)
        for row, pair_index in enumerate(batch_indices):
            # Position t predicts token t + 1, so the last real target is at len - 2.
            end = len(sequences[row]) - 1
            first = end - n_scored[row]
            results[pair_index] = token_logprobs[row, first:end].tolist()
    return results  # type: ignore[return-value]


def encode_pair(
    tok_encode: Callable[[str], list[int]], context: str, continuation: str
):
    """Tokenize as lm-evaluation-harness does: encode the whole string, then split.

    A trailing space of the context moves to the continuation, so that " word"
    keeps its usual token.
    """
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole_ids = tok_encode(context + continuation)
    context_ids = tok_encode(context)
    return context_ids, whole_ids[len(context_ids) :]


def mc_predict(
    lls: Sequence[float],
    n_tokens: Sequence[int] | None = None,
    n_chars: Sequence[int] | None = None,
    lls_uncond: Sequence[float] | None = None,
    norm: str = "none",
) -> int:
    """Index of the best choice under one scoring rule (OLMES §3.3 names these rules).

    none:  sum log p(a | q)
    token: sum log p(a | q) / tokens(a)       (GPT-3)
    char:  sum log p(a | q) / chars(a)        (lm-eval ``acc_norm``)
    pmi:   sum log p(a | q) - sum log p(a | u) with a short unconditional prompt u
    """
    scores = [float(ll) for ll in lls]
    if norm == "token":
        scores = [ll / max(1, count) for ll, count in zip(scores, n_tokens)]
    elif norm == "char":
        scores = [ll / max(1, count) for ll, count in zip(scores, n_chars)]
    elif norm == "pmi":
        scores = [ll - ll_uncond for ll, ll_uncond in zip(scores, lls_uncond)]
    elif norm != "none":
        raise ValueError(norm)
    return max(range(len(scores)), key=scores.__getitem__)


# ----------------------------------------------------------------------------- datasets


def _load(*args, **kwargs):
    set_cache_dirs()
    from datasets import load_dataset

    return load_dataset(*args, **kwargs)


def _hs_preprocess(text: str) -> str:
    """The HellaSwag cleanup of lm-evaluation-harness (tasks/hellaswag/utils.py)."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


@dataclass
class MCItem:
    query: str  # the context or question
    choices: list[str]  # the answer texts
    gold: int  # index of the correct choice
    labels: list[str] | None = None  # A, B, C, ... for MCF


def load_hellaswag(n: int = 100, split: str = "validation") -> list[MCItem]:
    dataset = _load("Rowan/hellaswag", split=f"{split}[:{n}]")
    items = []
    for row in dataset:
        context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        items.append(
            MCItem(
                _hs_preprocess(row["activity_label"] + ": " + context),
                [_hs_preprocess(ending) for ending in row["endings"]],
                int(row["label"]),
            )
        )
    return items


def load_arc(
    n: int = 100, subset: str = "ARC-Easy", split: str = "test"
) -> list[MCItem]:
    dataset = _load("allenai/ai2_arc", subset, split=f"{split}[:{n}]")
    return [
        MCItem(
            row["question"],
            list(row["choices"]["text"]),
            row["choices"]["label"].index(row["answerKey"]),
            list(row["choices"]["label"]),
        )
        for row in dataset
    ]


def load_gsm8k(n: int = 50, split: str = "test") -> list[dict]:
    dataset = _load("openai/gsm8k", "main", split=f"{split}[:{n}]")
    return [
        {
            "question": row["question"],
            "answer": row["answer"],
            "target": row["answer"].split("####")[-1].strip(),
        }
        for row in dataset
    ]


def load_humaneval(n: int = 164) -> list[dict]:
    return list(_load("openai/openai_humaneval", split=f"test[:{n}]"))


def mc_loglik(
    logits_fn: LogitsFn,
    tok_encode: Callable[[str], list[int]],
    items: Sequence[MCItem],
    pad_id: int = 0,
    sep: str = " ",
    uncond_prompt: str | None = None,
    batch_size: int = 16,
    max_len: int | None = None,
    device="cpu",
):
    """Cloze scoring of each choice: query + sep + choice.

    Returns one dict per item with the keys lls (sum of log-probs per choice), n_tokens,
    n_chars, and lls_uncond (log p(choice | uncond_prompt), only if uncond_prompt is set).
    """
    # One (context, continuation) pair per choice, for all items in one flat list.
    pairs = [
        encode_pair(tok_encode, item.query, sep + choice)
        for item in items
        for choice in item.choices
    ]
    logprobs = continuation_logprobs(
        logits_fn, pairs, pad_id, batch_size, max_len, device
    )
    uncond_logprobs = None
    if uncond_prompt is not None:
        uncond_pairs = [
            encode_pair(tok_encode, uncond_prompt, sep + choice)
            for item in items
            for choice in item.choices
        ]
        uncond_logprobs = continuation_logprobs(
            logits_fn, uncond_pairs, pad_id, batch_size, max_len, device
        )
    results, start = [], 0
    for item in items:
        end = start + len(item.choices)  # the choices of this item in the flat list
        lls_uncond = None
        if uncond_logprobs:
            lls_uncond = [sum(token_lps) for token_lps in uncond_logprobs[start:end]]
        results.append(
            {
                "lls": [sum(token_lps) for token_lps in logprobs[start:end]],
                "n_tokens": [len(continuation) for _, continuation in pairs[start:end]],
                "n_chars": [len(choice) for choice in item.choices],
                "lls_uncond": lls_uncond,
            }
        )
        start = end
    return results


def evaluate_mc(
    logits_fn: LogitsFn,
    tok_encode,
    items: Sequence[MCItem],
    pad_id: int = 0,
    norms: Sequence[str] = ("none", "char"),
    **kwargs,
) -> dict[str, list[int]]:
    """Per-item correctness (0 or 1) of a cloze multiple-choice task, for each normalization."""
    if "pmi" in norms:
        kwargs.setdefault("uncond_prompt", "Answer:")
    scored = mc_loglik(logits_fn, tok_encode, items, pad_id, **kwargs)
    correct = {}
    for norm in norms:
        correct[norm] = []
        for result, item in zip(scored, items):
            prediction = mc_predict(
                result["lls"],
                result["n_tokens"],
                result["n_chars"],
                result["lls_uncond"],
                norm,
            )
            correct[norm].append(int(prediction == item.gold))
    return correct


def mcf_prompt(item: MCItem) -> str:
    """The lettered multiple-choice form (MCF). The model must answer with a letter."""
    body = "".join(
        f"{label}. {choice}\n" for label, choice in zip(item.labels, item.choices)
    )
    return f"Question: {item.query}\n{body}Answer:"


@torch.inference_mode()
def last_logits(
    logits_fn: LogitsFn,
    seqs: Sequence[list[int]],
    pad_id: int = 0,
    batch_size: int = 16,
    device="cpu",
) -> list[torch.Tensor]:
    """Logits at the last real position of each sequence (right padding)."""
    results = []
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start : start + batch_size]
        ids, mask = _right_pad(batch, pad_id)
        logits = logits_fn(ids.to(device), mask.to(device)).float()  # (B, T, V)
        for row, seq in enumerate(batch):
            results.append(logits[row, len(seq) - 1].cpu())
    return results


def mcf_predict(
    logits_fn: LogitsFn,
    tok_encode,
    items: Sequence[MCItem],
    pad_id: int = 0,
    template: Callable[[str], str] | None = None,
    letter_prefix: str = " ",
    batch_size: int = 16,
    device="cpu",
) -> list[int]:
    """Predicted index for each item: the letter with the highest next-token logit.

    template wraps the MCF prompt (for example a chat template). letter_prefix is " " for
    raw prompts that end in "Answer:" and "" after a chat template.
    """
    prompts = [mcf_prompt(item) for item in items]
    if template is not None:
        prompts = [template(prompt) for prompt in prompts]
    prompt_ids = [tok_encode(prompt) for prompt in prompts]
    next_logits = last_logits(logits_fn, prompt_ids, pad_id, batch_size, device)
    predictions = []
    for item, prompt, ids, logits in zip(items, prompts, prompt_ids, next_logits):
        letter_ids = [
            letter_token(tok_encode, prompt, letter_prefix + label, ids)
            for label in item.labels
        ]
        letter_logits = torch.stack([logits[token_id] for token_id in letter_ids])
        predictions.append(int(letter_logits.argmax()))
    return predictions


def letter_token(
    tok_encode, prompt: str, letter: str, prompt_ids: list[int] | None = None
) -> int:
    """The first token after the prompt in tok_encode(prompt + letter).

    Unlike encode_pair, this keeps a trailing newline in the prompt. A chat template
    ends with a newline, and the answer token comes after it.
    """
    if prompt_ids is None:
        prompt_ids = tok_encode(prompt)
    full_ids = tok_encode(prompt + letter)
    letter_merged_with_prompt = full_ids[: len(prompt_ids)] != prompt_ids
    if letter_merged_with_prompt:
        _, letter_ids = encode_pair(tok_encode, prompt, letter)
        return letter_ids[0]
    return full_ids[len(prompt_ids)]


def shuffle_cloze(
    text: str,
    n: int = 150,
    ctx_len: int = 96,
    cont_len: int = 32,
    n_choices: int = 4,
    seed: int = 0,
) -> list[MCItem]:
    """A small cloze task from plain text: pick the true word order of the next span.

    The context is ctx_len characters. The gold choice is the next cont_len characters.
    Each distractor has the same words in a random order, so the choices have the same
    characters and only the word order tells them apart.
    """
    import random

    rng = random.Random(seed)
    items = []
    while len(items) < n:
        start = rng.randrange(0, len(text) - ctx_len - cont_len)
        context_end = start + ctx_len
        gold_text = text[context_end : context_end + cont_len]
        words = gold_text.split(" ")
        if len(words) < 4:
            continue  # too few words to make 4 different orders
        choices = [gold_text]
        for _attempt in range(50):
            if len(choices) == n_choices:
                break
            shuffled = words[:]
            rng.shuffle(shuffled)
            distractor = " ".join(shuffled)
            if distractor not in choices:
                choices.append(distractor)
        if len(choices) < n_choices:
            continue
        # Move the gold choice to a random position (it is at index 0 until here).
        gold_index = rng.randrange(n_choices)
        choices[0], choices[gold_index] = choices[gold_index], choices[0]
        items.append(MCItem(text[start:context_end], choices, gold_index))
    return items


# ----------------------------------------------------------------------------- generation


@torch.inference_mode()
def hf_generate(
    model,
    tok,
    prompts: Sequence[str],
    max_new_tokens: int = 128,
    stop: Sequence[str] = (),
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    batch_size: int = 16,
    seed: int = 0,
) -> list[str]:
    """Batched generation with left padding. Each output is cut at the first stop string."""
    tok.padding_side = "left"
    torch.manual_seed(seed)
    generate_kwargs = dict(
        do_sample=do_sample,
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id,
    )
    if do_sample:
        generate_kwargs.update(temperature=temperature, top_p=top_p)
    if stop:
        generate_kwargs.update(stop_strings=list(stop), tokenizer=tok)
    outputs = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        encoded = tok(batch_prompts, return_tensors="pt", padding=True)
        generated = model.generate(**encoded.to(model.device), **generate_kwargs)
        prompt_length = encoded.input_ids.shape[1]  # the same for all rows (left pad)
        new_tokens = generated[:, prompt_length:]
        outputs += tok.batch_decode(new_tokens, skip_special_tokens=True)
    return [truncate_at_stop(output, stop) for output in outputs]


def truncate_at_stop(text: str, stop: Sequence[str]) -> str:
    """Cut the text at the earliest stop string."""
    positions = [text.find(stop_string) for stop_string in stop]
    found = [position for position in positions if position >= 0]
    return text[: min(found, default=len(text))]


# ----------------------------------------------------------------------------- GSM8K

GSM8K_STRICT = r"#### (\-?[0-9\.\,]+)"  # lm-eval gsm8k.yaml "strict-match"
GSM8K_FLEX = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"  # lm-eval gsm8k.yaml "flexible-extract"
GSM8K_IGNORE = [
    ",",
    "\\$",
    "(?s).*#### ",
    "\\.$",
]  # lm-eval gsm8k.yaml regexes_to_ignore


def extract_answer(text: str, mode: str = "strict") -> str | None:
    """Final answer of a GSM8K output, with the same regexes as lm-evaluation-harness 0.4.

    strict:   the first match of '#### <number>' (the format of the GSM8K references)
    flexible: the last number-like match in the text
    Returns None when nothing matches (lm-eval returns the string "[invalid]").
    """
    if mode == "strict":
        matches = re.findall(GSM8K_STRICT, text)
        return matches[0].strip() if matches else None
    # With two groups, findall gives one (group 1, group 2) tuple per match.
    matches = re.findall(GSM8K_FLEX, text)
    if not matches:
        return None
    filled_groups = [group for group in matches[-1] if group]
    return filled_groups[0].strip() if filled_groups else None


def normalize_answer(s: str) -> str:
    """The exact_match normalization of lm-eval gsm8k: drop ',', '$', a '#### ' prefix, a final '.'."""
    for pattern in GSM8K_IGNORE:
        s = re.sub(pattern, "", s)
    return s.lower()


def gsm8k_match(pred: str | None, target: str) -> bool:
    return pred is not None and normalize_answer(pred) == normalize_answer(target)


# ----------------------------------------------------------------------------- pass@k


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021, Eq. 1): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    # C(n-c, k) / C(n, k) as a product of factors in [0, 1], so that nothing overflows.
    all_fail = 1.0
    for i in range(n - c + 1, n + 1):
        all_fail *= 1.0 - k / i
    return 1.0 - all_fail


# ----------------------------------------------------------------------------- sandbox

SANDBOX_ROOT = repo_root() / "data" / "04_sandbox"
HUMANEVAL_STOP = (
    "\nclass",
    "\ndef",
    "\n#",
    "\nif",
    "\nprint",
)  # Chen et al., 2021, §3.2


@lru_cache(maxsize=1)
def sandbox_backend() -> str | None:
    """'sandbox-exec' (macOS), 'unshare' (Linux user + network namespace), or None."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "sandbox-exec"
    if sys.platform.startswith("linux") and shutil.which("unshare"):
        try:
            probe = subprocess.run(
                ["unshare", "--user", "--map-root-user", "--net", "true"],
                capture_output=True,
                timeout=10,
            )
        except Exception:  # unshare is present but cannot run here
            return None
        if probe.returncode == 0:
            return "unshare"
    return None


# The child process runs this code first: it sets the limits, then runs prog.py.
_BOOT = """import resource, runpy, sys
LIMITS = [
    ("RLIMIT_CPU", {cpu}),
    ("RLIMIT_FSIZE", 10 << 20),
    ("RLIMIT_AS", {mem} << 20),
    ("RLIMIT_NPROC", 0),
    ("RLIMIT_CORE", 0),
]
for name, value in LIMITS:
    try:
        resource.setrlimit(getattr(resource, name), (value, value))
    except (ValueError, OSError):
        pass  # macOS does not support RLIMIT_AS. The other limits still apply.
sys.argv = ["prog.py"]
runpy.run_path("prog.py", run_name="__main__")
"""


@dataclass
class RunResult:
    passed: bool
    status: str  # "passed", "failed", "timeout", or "error"
    detail: str = ""


def run_sandboxed(program: str, timeout: float = 5.0, mem_mb: int = 1024) -> RunResult:
    """Run untrusted Python in a child process with no network access.

    * The child runs in a new empty folder inside data/04_sandbox/, which is deleted after.
    * macOS: ``sandbox-exec`` denies all network access, process forks, file writes
      outside the folder, and file reads in the home folder (except Python itself). Linux: ``unshare --net`` gives the child an empty
      network namespace. If neither works, the function refuses to run the code.
    * Resource limits, set in the child before the program starts: CPU time, file size,
      no new processes, no core files (and address space on Linux). A wall-clock timeout kills the process group.
    * ``python -I`` ignores PYTHON* variables and the user site folder. The environment is minimal.
    """
    backend = sandbox_backend()
    if backend is None:
        raise RuntimeError(
            "No network sandbox is available (sandbox-exec or unshare). "
            "The code was not run."
        )
    SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    work_dir = tempfile.mkdtemp(dir=SANDBOX_ROOT)
    try:
        with open(os.path.join(work_dir, "prog.py"), "w") as file:
            file.write(program)
        boot_code = _BOOT.format(cpu=int(timeout) + 1, mem=mem_mb)
        python_cmd = [sys.executable, "-I", "-B", "-c", boot_code]
        if backend == "sandbox-exec":
            cmd = ["sandbox-exec", "-p", _macos_profile(work_dir), *python_cmd]
        else:
            cmd = ["unshare", "--user", "--map-root-user", "--net", *python_cmd]
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": work_dir,
            "TMPDIR": work_dir,
            "LANG": "C.UTF-8",
        }
        process = subprocess.Popen(
            cmd,
            cwd=work_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,  # a new process group, so that killpg stops all
        )
        try:
            _, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):  # it can stop by itself
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return RunResult(False, "timeout")
        if process.returncode == 0:
            return RunResult(True, "passed")
        stderr_lines = stderr.decode(errors="replace").strip().splitlines()
        if stderr_lines:
            last_line = stderr_lines[-1]
        else:
            last_line = f"exit code {process.returncode}"
        # A Python exception ends with "SomethingError: ...", so the test failed.
        status = "failed" if "Error" in last_line else "error"
        return RunResult(False, status, last_line[:300])
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _macos_profile(work_dir: str) -> str:
    """A sandbox-exec profile: no network, no forks, writes and reads only where needed."""
    work = os.path.realpath(work_dir)
    home = os.path.realpath(os.path.expanduser("~"))
    python_root = os.path.realpath(sys.prefix)
    python_base = os.path.realpath(sys.base_prefix)
    return (
        "(version 1)(allow default)(deny network*)(deny process-fork)"
        "(deny file-write*)"
        f'(allow file-write* (subpath "{work}") (literal "/dev/null"))'
        f'(deny file-read-data (subpath "{home}"))'
        f'(allow file-read-data (subpath "{python_root}") (subpath "{python_base}")'
        f' (subpath "{work}"))'
    )


def humaneval_program(problem: dict, completion: str) -> str:
    """The program that HumanEval runs: prompt + completion + tests + check(entry_point)."""
    return (
        problem["prompt"]
        + completion
        + "\n\n"
        + problem["test"]
        + "\n"
        + f"check({problem['entry_point']})\n"
    )


# ----------------------------------------------------------------------------- statistics


def paired_se(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Mean of (a - b) and its standard error, for per-question scores of two models."""
    diffs = [score_a - score_b for score_a, score_b in zip(a, b)]
    n = len(diffs)
    mean = sum(diffs) / n
    variance = sum((diff - mean) ** 2 for diff in diffs) / (n - 1)  # ddof = 1
    return mean, math.sqrt(variance / n)


def sample_size(
    delta: float, omega2: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Questions needed to detect a mean difference delta (Miller, 2024, Eq. 9 with K = 1)."""
    from statistics import NormalDist

    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)  # two-sided test
    z_beta = NormalDist().inv_cdf(power)
    return math.ceil((z_alpha + z_beta) ** 2 * omega2 / delta**2)


# ----------------------------------------------------------------------------- contamination


def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Word n-grams of a lowercased text with punctuation removed (GPT-3 style)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def ngram_overlap(text: str, corpus: set, n: int = 13) -> float:
    """Fraction of the text's n-grams that are in the corpus set."""
    text_ngrams = ngrams(text, n)
    if not text_ngrams:
        return 0.0
    return len(text_ngrams & corpus) / len(text_ngrams)


# ----------------------------------------------------------------------------- small GPT helpers


def char_encoder(tok) -> Callable[[str], list[int]]:
    """Encode text with a llmlab.gpt.CharTokenizer. Unknown characters become a space."""
    space = tok.stoi.get(" ", 0)
    return lambda s: [tok.stoi.get(c, space) for c in s]


def train_gpt_with_evals(
    cfg,
    train_data: torch.Tensor,
    eval_fn: Callable,
    eval_steps: Sequence[int],
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
    device="cpu",
):
    """Train llmlab.gpt.GPT with AdamW and a constant learning rate after a short warmup.

    Calls ``eval_fn(model)`` at each step in eval_steps (step 0 is the untrained model)
    and returns {step: eval_fn(model)}.
    """
    from .gpt import GPT, get_batch

    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.1
    )
    batch_generator = torch.Generator().manual_seed(seed)
    results = {}
    last_step = max(eval_steps)
    for step in range(last_step + 1):
        if step in eval_steps:
            model.eval()
            results[step] = eval_fn(model)
            model.train()
        if step == last_step:
            break
        warmup_factor = min(1.0, (step + 1) / 20)  # linear warmup over 20 steps
        for group in optimizer.param_groups:
            group["lr"] = lr * warmup_factor
        inputs, targets = get_batch(
            train_data, cfg.block_size, batch_size, device, batch_generator
        )
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return model, results


# ----------------------------------------------------------------------------- a tiny completions server


def serve_completions(model, tok, model_name: str, port: int = 0):
    """A minimal OpenAI-style ``/v1/completions`` server for loglikelihood requests.

    It listens on 127.0.0.1 only (no other machine can reach it) and supports what
    lm-eval ``local-completions`` sends for multiple-choice tasks: a prompt (text or
    token ids), ``echo=True``, ``logprobs=1``, ``max_tokens=1``. It returns the
    log-probability of each prompt token, then of one greedy token. Call
    ``server.shutdown()`` when you are done. For teaching only, not for production.
    """
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    lock = threading.Lock()

    @torch.inference_mode()
    def complete(ids: list[int], max_tokens: int):
        x = torch.tensor([ids], device=model.device)
        logprobs = F.log_softmax(model(x).logits[0].float(), -1)  # (T, V)
        next_id = int(logprobs[-1].argmax())
        all_ids = ids + [next_id] if max_tokens > 0 else ids
        # Position t - 1 predicts token t. The first token has no log-probability.
        token_logprobs = [None]
        top_logprobs = [None]
        for t in range(1, len(all_ids)):
            token_logprobs.append(float(logprobs[t - 1, all_ids[t]]))
            best_id = int(logprobs[t - 1].argmax())
            best_token = tok.convert_ids_to_tokens(best_id)
            top_logprobs.append({best_token: float(logprobs[t - 1, best_id])})
        return {
            "text": tok.decode([next_id]) if max_tokens > 0 else "",
            "logprobs": {
                "tokens": tok.convert_ids_to_tokens(all_ids),
                "token_logprobs": token_logprobs,
                "top_logprobs": top_logprobs,
            },
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # no log line for each request

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/completions":
                self.send_error(404)
                return
            body_length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(body_length))
            prompts = request["prompt"]
            # One prompt can be a string or a list of token ids. Make a list of prompts.
            if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
                prompts = [prompts]
            choices = []
            with lock:  # one forward pass at a time
                for index, prompt in enumerate(prompts):
                    if isinstance(prompt, str):
                        ids = tok(prompt, add_special_tokens=False).input_ids
                    else:
                        ids = list(prompt)
                    choice = complete(ids, request.get("max_tokens", 16))
                    choice.update(index=index, finish_reason="length")
                    choices.append(choice)
            response = {
                "object": "text_completion",
                "model": model_name,
                "choices": choices,
            }
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1/completions"
