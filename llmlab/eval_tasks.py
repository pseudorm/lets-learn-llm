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

import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from .env import repo_root, set_cache_dirs

# ----------------------------------------------------------------------------- scoring

LogitsFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]   # (ids, attention mask) -> logits


def hf_logits_fn(model) -> LogitsFn:
    """Wrap a Hugging Face causal LM as ``f(ids, mask) -> logits``."""
    @torch.inference_mode()
    def f(ids, mask):
        return model(input_ids=ids, attention_mask=mask).logits
    return f


def gpt_logits_fn(model) -> LogitsFn:
    """Wrap ``llmlab.gpt.GPT``. It has no padding mask, so use right padding only."""
    @torch.inference_mode()
    def f(ids, mask):
        return model(ids[:, -model.cfg.block_size:])[0]
    return f


@torch.inference_mode()
def continuation_logprobs(logits_fn: LogitsFn, pairs: Sequence[tuple[list[int], list[int]]],
                          pad_id: int = 0, batch_size: int = 16, max_len: int | None = None,
                          device="cpu") -> list[list[float]]:
    """Log-probability of each continuation token, for many (context, continuation) pairs.

    The pairs are right-padded into batches, so one forward pass scores many choices.
    If ``max_len`` is set, the context is cut from the left.
    """
    out: list[list[float] | None] = [None] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda i: -(len(pairs[i][0]) + len(pairs[i][1])))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        seqs, n_cont = [], []
        for i in idx:
            ctx, cont = pairs[i]
            ids = ctx + cont
            if max_len is not None:
                ids = ids[-(max_len + 1):]
            seqs.append(ids)
            n_cont.append(min(len(cont), len(ids) - 1))
        T = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for r, x in enumerate(seqs):
            ids[r, :len(x)] = torch.tensor(x)
            mask[r, :len(x)] = 1
        ids, mask = ids.to(device), mask.to(device)
        logp = F.log_softmax(logits_fn(ids[:, :-1], mask[:, :-1]).float(), dim=-1)
        tok_lp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)          # (B, T-1)
        for r, i in enumerate(idx):
            L = len(seqs[r])
            out[i] = tok_lp[r, L - 1 - n_cont[r]:L - 1].tolist()
    return out  # type: ignore[return-value]


def encode_pair(tok_encode: Callable[[str], list[int]], context: str, continuation: str):
    """Tokenize as lm-evaluation-harness does: encode the whole string, then split.

    A trailing space of the context moves to the continuation, so that " word"
    keeps its usual token.
    """
    n_sp = len(context) - len(context.rstrip())
    if n_sp:
        continuation, context = context[-n_sp:] + continuation, context[:-n_sp]
    whole, ctx = tok_encode(context + continuation), tok_encode(context)
    return ctx, whole[len(ctx):]


def mc_predict(lls: Sequence[float], n_tokens: Sequence[int] | None = None,
               n_chars: Sequence[int] | None = None, lls_uncond: Sequence[float] | None = None,
               norm: str = "none") -> int:
    """Index of the best choice under one scoring rule (OLMES §3.3 names these rules).

    none:  sum log p(a | q)
    token: sum log p(a | q) / tokens(a)       (GPT-3)
    char:  sum log p(a | q) / chars(a)        (lm-eval ``acc_norm``)
    pmi:   sum log p(a | q) - sum log p(a | u) with a short unconditional prompt u
    """
    s = list(map(float, lls))
    if norm == "token":
        s = [v / max(1, n) for v, n in zip(s, n_tokens)]
    elif norm == "char":
        s = [v / max(1, n) for v, n in zip(s, n_chars)]
    elif norm == "pmi":
        s = [v - u for v, u in zip(s, lls_uncond)]
    elif norm != "none":
        raise ValueError(norm)
    return max(range(len(s)), key=s.__getitem__)


# ----------------------------------------------------------------------------- datasets

def _load(*args, **kw):
    set_cache_dirs()
    from datasets import load_dataset
    return load_dataset(*args, **kw)


def _hs_preprocess(text: str) -> str:
    """The HellaSwag cleanup of lm-evaluation-harness (tasks/hellaswag/utils.py)."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


@dataclass
class MCItem:
    query: str            # the context or question
    choices: list[str]    # the answer texts
    gold: int             # index of the correct choice
    labels: list[str] | None = None   # A, B, C, ... for MCF


def load_hellaswag(n: int = 100, split: str = "validation") -> list[MCItem]:
    ds = _load("Rowan/hellaswag", split=f"{split}[:{n}]")
    items = []
    for d in ds:
        ctx = d["ctx_a"] + " " + d["ctx_b"].capitalize()
        items.append(MCItem(_hs_preprocess(d["activity_label"] + ": " + ctx),
                            [_hs_preprocess(e) for e in d["endings"]], int(d["label"])))
    return items


def load_arc(n: int = 100, subset: str = "ARC-Easy", split: str = "test") -> list[MCItem]:
    ds = _load("allenai/ai2_arc", subset, split=f"{split}[:{n}]")
    return [MCItem(d["question"], list(d["choices"]["text"]), d["choices"]["label"].index(d["answerKey"]),
                   list(d["choices"]["label"])) for d in ds]


def load_gsm8k(n: int = 50, split: str = "test") -> list[dict]:
    ds = _load("openai/gsm8k", "main", split=f"{split}[:{n}]")
    return [{"question": d["question"], "answer": d["answer"],
             "target": d["answer"].split("####")[-1].strip()} for d in ds]


def load_humaneval(n: int = 164) -> list[dict]:
    return list(_load("openai/openai_humaneval", split=f"test[:{n}]"))


def mc_loglik(logits_fn: LogitsFn, tok_encode: Callable[[str], list[int]], items: Sequence[MCItem],
              pad_id: int = 0, sep: str = " ", uncond_prompt: str | None = None,
              batch_size: int = 16, max_len: int | None = None, device="cpu"):
    """Cloze scoring of each choice: query + sep + choice.

    Returns one dict per item with the keys lls (sum of log-probs per choice), n_tokens,
    n_chars, and lls_uncond (log p(choice | uncond_prompt), only if uncond_prompt is set).
    """
    pairs, owner = [], []
    for i, it in enumerate(items):
        for c in it.choices:
            pairs.append(encode_pair(tok_encode, it.query, sep + c)); owner.append(i)
    lp = continuation_logprobs(logits_fn, pairs, pad_id, batch_size, max_len, device)
    un = None
    if uncond_prompt is not None:
        up = [encode_pair(tok_encode, uncond_prompt, sep + c) for it in items for c in it.choices]
        un = continuation_logprobs(logits_fn, up, pad_id, batch_size, max_len, device)
    out, k = [], 0
    for it in items:
        n = len(it.choices)
        out.append({"lls": [sum(x) for x in lp[k:k + n]],
                    "n_tokens": [len(p[1]) for p in pairs[k:k + n]],
                    "n_chars": [len(c) for c in it.choices],
                    "lls_uncond": [sum(x) for x in un[k:k + n]] if un else None})
        k += n
    return out


def evaluate_mc(logits_fn: LogitsFn, tok_encode, items: Sequence[MCItem], pad_id: int = 0,
                norms: Sequence[str] = ("none", "char"), **kw) -> dict[str, list[int]]:
    """Per-item correctness (0 or 1) of a cloze multiple-choice task, for each normalization."""
    if "pmi" in norms:
        kw.setdefault("uncond_prompt", "Answer:")
    res = mc_loglik(logits_fn, tok_encode, items, pad_id, **kw)
    return {nm: [int(mc_predict(r["lls"], r["n_tokens"], r["n_chars"], r["lls_uncond"], nm) == it.gold)
                 for r, it in zip(res, items)] for nm in norms}


def mcf_prompt(item: MCItem) -> str:
    """The lettered multiple-choice form (MCF). The model must answer with a letter."""
    body = "".join(f"{l}. {c}\n" for l, c in zip(item.labels, item.choices))
    return f"Question: {item.query}\n{body}Answer:"


@torch.inference_mode()
def last_logits(logits_fn: LogitsFn, seqs: Sequence[list[int]], pad_id: int = 0,
                batch_size: int = 16, device="cpu") -> list[torch.Tensor]:
    """Logits at the last real position of each sequence (right padding)."""
    out = []
    for s in range(0, len(seqs), batch_size):
        chunk = seqs[s:s + batch_size]
        T = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, x in enumerate(chunk):
            ids[r, :len(x)] = torch.tensor(x); mask[r, :len(x)] = 1
        lg = logits_fn(ids.to(device), mask.to(device)).float()
        out += [lg[r, len(x) - 1].cpu() for r, x in enumerate(chunk)]
    return out


def mcf_predict(logits_fn: LogitsFn, tok_encode, items: Sequence[MCItem], pad_id: int = 0,
                template: Callable[[str], str] | None = None, letter_prefix: str = " ",
                batch_size: int = 16, device="cpu") -> list[int]:
    """Predicted index for each item: the letter with the highest next-token logit.

    template wraps the MCF prompt (for example a chat template). letter_prefix is " " for
    raw prompts that end in "Answer:" and "" after a chat template.
    """
    prompts = [mcf_prompt(it) for it in items]
    if template is not None:
        prompts = [template(p) for p in prompts]
    seqs = [tok_encode(p) for p in prompts]
    logits = last_logits(logits_fn, seqs, pad_id, batch_size, device)
    preds = []
    for it, p, ctx, lg in zip(items, prompts, seqs, logits):
        ids = [letter_token(tok_encode, p, letter_prefix + l, ctx) for l in it.labels]
        preds.append(int(torch.stack([lg[i] for i in ids]).argmax()))
    return preds


def letter_token(tok_encode, prompt: str, letter: str, prompt_ids: list[int] | None = None) -> int:
    """The first token after the prompt in tok_encode(prompt + letter).

    Unlike encode_pair, this keeps a trailing newline in the prompt. A chat template
    ends with a newline, and the answer token comes after it.
    """
    prompt_ids = prompt_ids if prompt_ids is not None else tok_encode(prompt)
    full = tok_encode(prompt + letter)
    if full[:len(prompt_ids)] != prompt_ids:          # the letter merged with the end of the prompt
        return encode_pair(tok_encode, prompt, letter)[1][0]
    return full[len(prompt_ids)]


def shuffle_cloze(text: str, n: int = 150, ctx_len: int = 96, cont_len: int = 32,
                  n_choices: int = 4, seed: int = 0) -> list[MCItem]:
    """A small cloze task from plain text: pick the true word order of the next span.

    The context is ctx_len characters. The gold choice is the next cont_len characters.
    Each distractor has the same words in a random order, so the choices have the same
    characters and only the word order tells them apart.
    """
    import random
    rng = random.Random(seed)
    items = []
    while len(items) < n:
        s = rng.randrange(0, len(text) - ctx_len - cont_len)
        gold = text[s + ctx_len:s + ctx_len + cont_len]
        words = gold.split(" ")
        if len(words) < 4:
            continue
        choices = [gold]
        for _ in range(50):
            if len(choices) == n_choices:
                break
            w = words[:]
            rng.shuffle(w)
            c = " ".join(w)
            if c not in choices:
                choices.append(c)
        if len(choices) < n_choices:
            continue
        g = rng.randrange(n_choices)
        choices[0], choices[g] = choices[g], choices[0]
        items.append(MCItem(text[s:s + ctx_len], choices, g))
    return items


# ----------------------------------------------------------------------------- generation

@torch.inference_mode()
def hf_generate(model, tok, prompts: Sequence[str], max_new_tokens: int = 128,
                stop: Sequence[str] = (), do_sample: bool = False, temperature: float = 1.0,
                top_p: float = 1.0, batch_size: int = 16, seed: int = 0) -> list[str]:
    """Batched generation with left padding. Each output is cut at the first stop string."""
    tok.padding_side = "left"
    torch.manual_seed(seed)
    outs = []
    for s in range(0, len(prompts), batch_size):
        enc = tok(list(prompts[s:s + batch_size]), return_tensors="pt", padding=True)
        kw = dict(do_sample=do_sample, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if do_sample:
            kw.update(temperature=temperature, top_p=top_p)
        if stop:
            kw.update(stop_strings=list(stop), tokenizer=tok)
        g = model.generate(**enc.to(model.device), **kw)
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return [truncate_at_stop(o, stop) for o in outs]


def truncate_at_stop(text: str, stop: Sequence[str]) -> str:
    """Cut the text at the earliest stop string."""
    cut = min([i for i in (text.find(s) for s in stop) if i >= 0], default=len(text))
    return text[:cut]


# ----------------------------------------------------------------------------- GSM8K

GSM8K_STRICT = r"#### (\-?[0-9\.\,]+)"                # lm-eval gsm8k.yaml "strict-match"
GSM8K_FLEX = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"            # lm-eval gsm8k.yaml "flexible-extract"
GSM8K_IGNORE = [",", "\\$", "(?s).*#### ", "\\.$"]     # lm-eval gsm8k.yaml regexes_to_ignore


def extract_answer(text: str, mode: str = "strict") -> str | None:
    """Final answer of a GSM8K output, with the same regexes as lm-evaluation-harness 0.4.

    strict:   the first match of '#### <number>' (the format of the GSM8K references)
    flexible: the last number-like match in the text
    Returns None when nothing matches (lm-eval returns the string "[invalid]").
    """
    if mode == "strict":
        m = re.findall(GSM8K_STRICT, text)
        return m[0].strip() if m else None
    m = re.findall(GSM8K_FLEX, text)
    if not m:
        return None
    groups = [g for g in m[-1] if g]
    return groups[0].strip() if groups else None


def normalize_answer(s: str) -> str:
    """The exact_match normalization of lm-eval gsm8k: drop ',', '$', a '#### ' prefix, a final '.'."""
    for r in GSM8K_IGNORE:
        s = re.sub(r, "", s)
    return s.lower()


def gsm8k_match(pred: str | None, target: str) -> bool:
    return pred is not None and normalize_answer(pred) == normalize_answer(target)


# ----------------------------------------------------------------------------- pass@k

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021, Eq. 1): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    p = 1.0
    for i in range(n - c + 1, n + 1):
        p *= 1.0 - k / i
    return 1.0 - p


# ----------------------------------------------------------------------------- sandbox

SANDBOX_ROOT = repo_root() / "data" / "04_sandbox"
HUMANEVAL_STOP = ("\nclass", "\ndef", "\n#", "\nif", "\nprint")   # Chen et al., 2021, §3.2


@lru_cache(maxsize=1)
def sandbox_backend() -> str | None:
    """'sandbox-exec' (macOS), 'unshare' (Linux user + network namespace), or None."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "sandbox-exec"
    if sys.platform.startswith("linux") and shutil.which("unshare"):
        try:
            r = subprocess.run(["unshare", "--user", "--map-root-user", "--net", "true"],
                               capture_output=True, timeout=10)
            if r.returncode == 0:
                return "unshare"
        except Exception:
            pass
    return None


_BOOT = """import resource, runpy, sys
for name, val in [("RLIMIT_CPU", {cpu}), ("RLIMIT_FSIZE", 10 << 20), ("RLIMIT_AS", {mem} << 20),
                  ("RLIMIT_NPROC", 0), ("RLIMIT_CORE", 0)]:
    try:
        resource.setrlimit(getattr(resource, name), (val, val))
    except (ValueError, OSError):
        pass   # macOS does not support RLIMIT_AS. The other limits still apply.
sys.argv = ["prog.py"]
runpy.run_path("prog.py", run_name="__main__")
"""


@dataclass
class RunResult:
    passed: bool
    status: str          # "passed", "failed", "timeout", or "error"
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
        raise RuntimeError("No network sandbox is available (sandbox-exec or unshare). "
                           "The code was not run.")
    SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    work = tempfile.mkdtemp(dir=SANDBOX_ROOT)
    try:
        path = os.path.join(work, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        py = [sys.executable, "-I", "-B", "-c", _BOOT.format(cpu=int(timeout) + 1, mem=mem_mb)]
        if backend == "sandbox-exec":
            real = os.path.realpath(work)
            home = os.path.realpath(os.path.expanduser("~"))
            pyroot = os.path.realpath(sys.prefix)
            pybase = os.path.realpath(sys.base_prefix)
            profile = ("(version 1)(allow default)(deny network*)(deny process-fork)"
                       "(deny file-write*)"
                       f'(allow file-write* (subpath "{real}") (literal "/dev/null"))'
                       f'(deny file-read-data (subpath "{home}"))'
                       f'(allow file-read-data (subpath "{pyroot}") (subpath "{pybase}") (subpath "{real}"))')
            cmd = ["sandbox-exec", "-p", profile, *py]
        else:
            cmd = ["unshare", "--user", "--map-root-user", "--net", *py]
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "LANG": "C.UTF-8"}
        p = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.communicate()
            return RunResult(False, "timeout")
        if p.returncode == 0:
            return RunResult(True, "passed")
        msg = err.decode(errors="replace").strip().splitlines()
        last = msg[-1] if msg else f"exit code {p.returncode}"
        return RunResult(False, "failed" if "Error" in last else "error", last[:300])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def humaneval_program(problem: dict, completion: str) -> str:
    """The program that HumanEval runs: prompt + completion + tests + check(entry_point)."""
    return (problem["prompt"] + completion + "\n\n" + problem["test"] + "\n"
            + f"check({problem['entry_point']})\n")


# ----------------------------------------------------------------------------- statistics

def paired_se(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Mean of (a - b) and its standard error, for per-question scores of two models."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    return m, math.sqrt(var / n)


def sample_size(delta: float, omega2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Questions needed to detect a mean difference delta (Miller, 2024, Eq. 9 with K = 1)."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf
    return math.ceil((z(1 - alpha / 2) + z(power)) ** 2 * omega2 / delta ** 2)


# ----------------------------------------------------------------------------- contamination

def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    """Word n-grams of a lowercased text with punctuation removed (GPT-3 style)."""
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def ngram_overlap(text: str, corpus: set, n: int = 13) -> float:
    """Fraction of the text's n-grams that are in the corpus set."""
    g = ngrams(text, n)
    return len(g & corpus) / len(g) if g else 0.0


# ----------------------------------------------------------------------------- small GPT helpers

def char_encoder(tok) -> Callable[[str], list[int]]:
    """Encode text with a llmlab.gpt.CharTokenizer. Unknown characters become a space."""
    space = tok.stoi.get(" ", 0)
    return lambda s: [tok.stoi.get(c, space) for c in s]


def train_gpt_with_evals(cfg, train_data: torch.Tensor, eval_fn: Callable, eval_steps: Sequence[int],
                         batch_size: int = 32, lr: float = 3e-3, seed: int = 0, device="cpu"):
    """Train llmlab.gpt.GPT with AdamW and a constant learning rate after a short warmup.

    Calls ``eval_fn(model)`` at each step in eval_steps (step 0 is the untrained model)
    and returns {step: eval_fn(model)}.
    """
    from .gpt import GPT, get_batch
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.1)
    g = torch.Generator().manual_seed(seed)
    results, last = {}, max(eval_steps)
    for step in range(last + 1):
        if step in eval_steps:
            model.eval()
            results[step] = eval_fn(model)
            model.train()
        if step == last:
            break
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1.0, (step + 1) / 20)
        x, y = get_batch(train_data, cfg.block_size, batch_size, device, g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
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
        logp = F.log_softmax(model(x).logits[0].float(), -1)          # (T, V)
        nxt = int(logp[-1].argmax())
        all_ids = ids + [nxt] if max_tokens > 0 else ids
        tok_lp = [None] + [float(logp[t - 1, all_ids[t]]) for t in range(1, len(all_ids))]
        top = [None]
        for t in range(1, len(all_ids)):
            j = int(logp[t - 1].argmax())
            top.append({tok.convert_ids_to_tokens(j): float(logp[t - 1, j])})
        return {"text": tok.decode([nxt]) if max_tokens > 0 else "",
                "logprobs": {"tokens": tok.convert_ids_to_tokens(all_ids),
                             "token_logprobs": tok_lp, "top_logprobs": top}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/completions":
                self.send_error(404)
                return
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompts = req["prompt"]
            if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
                prompts = [prompts]
            choices = []
            with lock:
                for i, p in enumerate(prompts):
                    ids = tok(p, add_special_tokens=False).input_ids if isinstance(p, str) else list(p)
                    c = complete(ids, req.get("max_tokens", 16))
                    c.update(index=i, finish_reason="length")
                    choices.append(c)
            body = json.dumps({"object": "text_completion", "model": model_name,
                               "choices": choices}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1/completions"
