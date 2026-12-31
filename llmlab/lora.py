"""Supervised fine-tuning (SFT), LoRA, and QLoRA from scratch (notebook 21).

This module holds the reference code of notebook 21:

* Data: ``load_smoltalk`` streams a small sample of ``HuggingFaceTB/smol-smoltalk``
  (the SFT data of SmolLM2-135M-Instruct) and caches it in ``data/21_sft``.
* Chat templates: ``render_chatml`` writes the ChatML text of SmolLM2 by hand.
  ``GENERATION_TEMPLATE`` is the same template with ``{% generation %}`` markers,
  so that ``apply_chat_template(..., return_assistant_tokens_mask=True)`` gives
  a reference loss mask.
* The loss mask: ``tokenize_chat`` (labels = -100 on all non-assistant tokens),
  ``collate`` (right padding), and ``sft_loss`` (shifted, masked cross-entropy).
* Data quality: ``quality_filter``, ``near_duplicates`` (word n-gram Jaccard),
  and ``ngram_coverage`` / ``decontaminate`` (the 8-gram rule of Tulu 3, Section 3.2).
* LoRA: ``LoRALinear`` with ``merge`` / ``unmerge`` (Hu et al. 2021, Section 4.1),
  ``add_lora``, ``lora_parameters``, ``merge_lora``.
* QLoRA: ``nf4_levels`` (Dettmers et al. 2023, Eq. 4 and Appendix E),
  ``nf4_quantize`` / ``nf4_dequantize`` (blockwise absmax, block 64),
  ``double_quantize`` / ``double_dequantize`` (FP8 constants, block 256),
  ``NF4Linear`` and ``quantize_linears``.
* Training and evaluation: ``train_sft``, ``answer_nll``, ``chat_generate``,
  ``memory_gb`` (a cost model for full fine-tuning, LoRA, and QLoRA).

Conventions: ``nn.Linear`` stores ``weight`` as ``(d_out, d_in)``. LoRA uses
``A`` with shape ``(r, d_in)`` and ``B`` with shape ``(d_out, r)``, so
``delta_W = scale * B @ A`` has the shape of ``weight``. ``scale = alpha / r``.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import repo_root, set_cache_dirs

IGNORE = -100
SMOLLM2_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _data_dir():
    directory = repo_root() / "data" / "21_sft"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_smoltalk(
    n: int = 2000, split: str = "train", repo: str = "HuggingFaceTB/smol-smoltalk"
) -> list[dict]:
    """The first n rows of smol-smoltalk (streaming). Each row has 'messages' and 'source'.

    The rows cache in data/21_sft/smoltalk_<split>_<n>.json.
    """
    path = _data_dir() / f"smoltalk_{split}_{n}.json"
    if path.exists():
        return json.loads(path.read_text())
    set_cache_dirs()
    from datasets import load_dataset

    rows = []
    for attempt in range(4):
        try:
            rows = []
            for row in load_dataset(repo, split=split, streaming=True):
                rows.append({"messages": row["messages"], "source": row["source"]})
                if len(rows) >= n:
                    break
            break
        except Exception:  # a network error or HTTP 429: wait and retry
            if attempt == 3:
                raise
            time.sleep(10 * 2**attempt)
    path.write_text(json.dumps(rows))
    return rows


def first_exchange(messages: list[dict]) -> list[dict]:
    """The optional system message, the first user turn, and the first assistant turn."""
    n_messages = 3 if messages[0]["role"] == "system" else 2
    return messages[:n_messages]


# ---------------------------------------------------------------------------
# Chat templates
# ---------------------------------------------------------------------------


def render_chatml(
    messages: list[dict],
    add_generation_prompt: bool = False,
    default_system: str | None = SMOLLM2_SYSTEM,
) -> str:
    """The ChatML text of SmolLM2-Instruct, written by hand.

    <|im_start|>{role}\\n{content}<|im_end|>\\n for each message. If the first message
    is not a system message, a default system message comes first.
    """
    parts = []
    if default_system is not None and messages and messages[0]["role"] != "system":
        parts.append(f"<|im_start|>system\n{default_system}<|im_end|>\n")
    for message in messages:
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


# The template of SmolLM2-135M-Instruct, with {% generation %} around the tokens
# that the assistant must learn (its content and <|im_end|>).
GENERATION_TEMPLATE = (
    "{% for message in messages %}"
    "{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\n" + SMOLLM2_SYSTEM + "<|im_end|>\n' }}{% endif %}"
    "{% if message['role'] == 'assistant' %}{{ '<|im_start|>assistant\n' }}"
    "{% generation %}{{ message['content'] + '<|im_end|>' }}{% endgeneration %}{{ '\n' }}"
    "{% else %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


# ---------------------------------------------------------------------------
# The loss mask
# ---------------------------------------------------------------------------


def tokenize_chat(
    tok,
    messages: list[dict],
    default_system: str | None = SMOLLM2_SYSTEM,
    max_len: int | None = None,
) -> tuple[list[int], list[int]]:
    """Token ids of the ChatML text and labels with IGNORE on each non-assistant token.

    Each message is tokenized in three parts: the header '<|im_start|>role\\n',
    the body 'content<|im_end|>', and the newline. Only the body of an assistant
    message is trained. The special tokens split the text, so the parts give the
    same ids as the full string (the notebook checks this).
    """
    if default_system is not None and messages[0]["role"] != "system":
        messages = [{"role": "system", "content": default_system}, *messages]
    ids, labels = [], []
    for message in messages:
        header = f"<|im_start|>{message['role']}\n"
        header_ids = tok.encode(header, add_special_tokens=False)
        body_ids = tok.encode(
            message["content"] + "<|im_end|>", add_special_tokens=False
        )
        newline_ids = tok.encode("\n", add_special_tokens=False)
        ids += header_ids + body_ids + newline_ids

        if message["role"] == "assistant":
            body_labels = body_ids
        else:
            body_labels = [IGNORE] * len(body_ids)
        labels += [IGNORE] * len(header_ids)
        labels += body_labels
        labels += [IGNORE] * len(newline_ids)
    if max_len is not None:
        ids, labels = ids[:max_len], labels[:max_len]
    return ids, labels


def collate(batch: Sequence[tuple[list[int], list[int]]], pad_id: int):
    """Right-pad a list of (ids, labels). Returns input_ids, attention_mask, labels (B, T)."""
    B = len(batch)
    T = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    labels = torch.full((B, T), IGNORE, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    for row, (ids, row_labels) in enumerate(batch):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        labels[row, : len(row_labels)] = torch.tensor(row_labels)
        attention_mask[row, : len(ids)] = 1
    return input_ids, attention_mask, labels


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean NLL over the trained tokens. logits (B, T, V), labels (B, T) with IGNORE.

    The logits at position t predict the token at position t + 1.
    """
    vocab_size = logits.size(-1)
    predictions = logits[:, :-1]  # position t predicts token t + 1
    targets = labels[:, 1:]
    return F.cross_entropy(
        predictions.reshape(-1, vocab_size).float(),
        targets.reshape(-1),
        ignore_index=IGNORE,
    )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    """The lowercase words (runs of letters and digits) of text."""
    return _WORD.findall(text.lower())


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    """The set of word n-grams of text, each as a tuple of n words."""
    text_words = words(text)
    n_starts = len(text_words) - n + 1
    return {tuple(text_words[start : start + n]) for start in range(n_starts)}


def ngram_coverage(test_text: str, train_text: str, n: int = 8) -> float:
    """Fraction of the words of test_text that are inside an n-gram that train_text also has.

    Tulu 3 (Section 3.2) calls a test item contaminated by a training item when this
    fraction is above 0.5 (with model tokens; this version uses words).
    """
    test_words = words(test_text)
    if len(test_words) < n:
        return 0.0
    train_ngrams = word_ngrams(train_text, n)
    covered = [False] * len(test_words)
    for start in range(len(test_words) - n + 1):
        if tuple(test_words[start : start + n]) in train_ngrams:
            covered[start : start + n] = [True] * n
    return sum(covered) / len(test_words)


def decontaminate(
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    n: int = 8,
    threshold: float = 0.5,
) -> list[int]:
    """Indices of the training texts that contaminate at least one test text."""
    # An inverted index: n-gram -> the training texts that contain it.
    index: dict[tuple[str, ...], set[int]] = {}
    for train_index, train_text in enumerate(train_texts):
        for ngram in word_ngrams(train_text, n):
            index.setdefault(ngram, set()).add(train_index)
    contaminated = set()
    for test_text in test_texts:
        # Only the training texts that share at least one n-gram can match.
        candidates = set()
        for ngram in word_ngrams(test_text, n):
            candidates |= index.get(ngram, set())
        for train_index in candidates:
            coverage = ngram_coverage(test_text, train_texts[train_index], n)
            if coverage > threshold:
                contaminated.add(train_index)
    return sorted(contaminated)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def near_duplicates(
    texts: Sequence[str], n: int = 5, threshold: float = 0.7
) -> list[int]:
    """Indices of texts whose word n-gram Jaccard similarity to an earlier text is above threshold.

    This is the exact O(N^2) version. Large pipelines use MinHash (notebook 05).
    """
    ngram_sets = [word_ngrams(text, n) for text in texts]
    dropped = []
    for index in range(len(texts)):
        # Compare with the earlier texts that are kept.
        for earlier in range(index):
            if earlier in dropped:
                continue
            if jaccard(ngram_sets[index], ngram_sets[earlier]) > threshold:
                dropped.append(index)
                break
    return dropped


REFUSAL_PATTERNS = (
    "as an ai",
    "i'm sorry, but i can",
    "i cannot assist",
    "as a language model",
)


def quality_filter(
    messages: list[dict], min_chars: int = 20, max_chars: int = 4000
) -> str | None:
    """The reason to drop a conversation, or None to keep it. Simple rule-based filters."""
    user = " ".join(
        message["content"] for message in messages if message["role"] == "user"
    )
    answer = " ".join(
        message["content"] for message in messages if message["role"] == "assistant"
    )
    if not answer.strip() or not user.strip():
        return "empty turn"
    if len(answer) < min_chars:
        return "answer too short"
    if len(user) + len(answer) > max_chars:
        return "too long"
    answer_lower = answer.lower()
    if any(pattern in answer_lower for pattern in REFUSAL_PATTERNS):
        return "refusal or AI disclaimer"
    answer_words = words(answer)
    if len(answer_words) >= 20:
        distinct_fraction = len(set(answer_words)) / len(answer_words)
        if distinct_fraction < 0.3:
            return "repetitive answer"
    return None


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """h = base(x) + scale * (x A^T) B^T, scale = alpha / r (Hu et al. 2021, Eq. 3).

    A is random (the default init of nn.Linear) and B is zero, so the module
    starts as the base layer. merge() adds scale * B A into the base weight.
    """

    def __init__(
        self, base: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.0
    ):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        for param in self.base.parameters():
            param.requires_grad_(False)
        d_in = base.in_features
        d_out = base.out_features
        # An NF4Linear base has no weight: then A and B start on the default device.
        device = base.weight.device if isinstance(base, nn.Linear) else None
        self.A = nn.Parameter(torch.empty(r, d_in, device=device))
        self.B = nn.Parameter(torch.zeros(d_out, r, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # as nn.Linear and peft
        self.dropout = nn.Dropout(dropout)
        self.merged = False

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def delta_weight(self) -> torch.Tensor:
        """delta_W = scale * B A, with the shape (d_out, d_in) of base.weight."""
        return self.scale * self.B @ self.A

    def forward(self, x):
        base_output = self.base(x)
        if self.merged:  # delta_W is already inside base.weight
            return base_output
        low_rank = self.dropout(x) @ self.A.T  # (..., r)
        update = low_rank @ self.B.T  # (..., d_out)
        return base_output + update * self.scale

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False


LINEAR_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def add_lora(
    model: nn.Module,
    targets: Sequence[str] = LINEAR_TARGETS,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    cls: type = LoRALinear,
    seed: int = 0,
) -> list[nn.Parameter]:
    """Freeze the model, wrap each child module whose name is in targets, return the LoRA parameters."""
    torch.manual_seed(seed)
    for param in model.parameters():
        param.requires_grad_(False)
    params = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name not in targets or not hasattr(child, "in_features"):
                continue
            # The LoRALinear of the notebook has no dropout argument.
            if dropout:
                lora = cls(child, r=r, alpha=alpha, dropout=dropout)
            else:
                lora = cls(child, r=r, alpha=alpha)
            setattr(parent, name, lora)
            params += [lora.A, lora.B]
    return params


def _is_lora(module: nn.Module) -> bool:
    return hasattr(module, "A") and hasattr(module, "B") and hasattr(module, "base")


def lora_modules(model: nn.Module) -> list[nn.Module]:
    """The LoRA layers of model (any module with A, B, and base)."""
    return [module for module in model.modules() if _is_lora(module)]


def merge_lora(model: nn.Module) -> nn.Module:
    """Merge each LoRA module into its base weight and put the plain base layer back."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if hasattr(child, "base") and hasattr(child, "merge"):
                child.merge()
                setattr(parent, name, child.base)
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    n_trainable = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    n_total = sum(param.numel() for param in model.parameters())
    return n_trainable, n_total


# ---------------------------------------------------------------------------
# NF4 and double quantization (QLoRA)
# ---------------------------------------------------------------------------

# Appendix E of Dettmers et al. 2023 (QLoRA).
NF4_PAPER = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


def nf4_levels(offset: float = 0.9677083) -> torch.Tensor:
    """The 16 NF4 values: normal quantiles, 8 for the positive side and 7 for the negative side, plus 0.

    offset = (1 - 1/32 + 1 - 1/30) / 2 is the outermost probability. This is the
    construction of bitsandbytes (create_normal_map), which gives Appendix E.
    """
    normal = torch.distributions.Normal(0.0, 1.0)
    # The last probability of each list is 0.5, the zero: drop it, add one zero.
    positive_probs = torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1]
    negative_probs = torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1]
    positive = normal.icdf(positive_probs)  # 8 values
    negative = -normal.icdf(negative_probs)  # 7 values
    zero = torch.zeros(1, dtype=torch.float64)
    levels = torch.cat([negative, zero, positive]).sort().values
    return (levels / levels.max()).float()


def nf4_quantize(w: torch.Tensor, block: int = 64, levels: torch.Tensor | None = None):
    """Blockwise absmax NF4. Returns (codes uint8 in 0..15, absmax float32 per block).

    w.numel() must be a multiple of block. Each value maps to the nearest level.
    """
    levels = nf4_levels() if levels is None else levels
    blocks = w.detach().float().reshape(-1, block)  # (n_blocks, block)
    absmax = blocks.abs().amax(dim=1).clamp_min(1e-12)
    normalized = blocks / absmax[:, None]  # in [-1, 1]
    # (n_blocks, block, 1) - (16,) -> (n_blocks, block, 16)
    distances = (normalized[..., None] - levels.to(blocks.device)).abs()
    codes = distances.argmin(dim=-1).to(torch.uint8)
    return codes, absmax


def nf4_dequantize(
    codes: torch.Tensor, absmax: torch.Tensor, shape, levels: torch.Tensor | None = None
):
    """The inverse of nf4_quantize: level value times the absmax of the block."""
    levels = nf4_levels() if levels is None else levels
    values = levels.to(absmax.device)[codes.long()]  # (n_blocks, block)
    return (values * absmax[:, None]).reshape(shape)


_FP8_E4M3_MAX = 448.0  # the largest finite value of torch.float8_e4m3fn


def double_quantize(absmax: torch.Tensor, block: int = 256):
    """Quantize the absmax constants (Dettmers et al. 2023, Section 3, Double Quantization).

    Subtract the mean (the constants are all positive), then quantize blocks of 256
    to FP8 (e4m3) with one float32 scale per block. Returns (c2 fp8, c1 fp32, mean).
    """
    mean = absmax.mean()
    centered = absmax - mean
    n_padding = (-centered.numel()) % block  # zeros to reach a multiple of block
    groups = F.pad(centered, (0, n_padding)).reshape(-1, block)
    c1 = (groups.abs().amax(dim=1) / _FP8_E4M3_MAX).clamp_min(1e-12)
    c2 = (groups / c1[:, None]).to(torch.float8_e4m3fn)
    return c2, c1, mean


def double_dequantize(c2: torch.Tensor, c1: torch.Tensor, mean: torch.Tensor, n: int):
    """The inverse of double_quantize. n is the number of constants (no padding)."""
    centered = (c2.float() * c1[:, None]).reshape(-1)[:n]
    return centered + mean


def storage_bits(n_weights: int, block: int = 64, block2: int | None = 256) -> float:
    """Bits per weight: 4 for the code, plus the constants (Dettmers et al. 2023, Section 3)."""
    if block2 is None:
        return 4 + 32 / block
    return 4 + 8 / block + 32 / (block * block2)


class NF4Linear(nn.Module):
    """A frozen linear layer stored as NF4 codes with double-quantized constants.

    The forward pass dequantizes the weight to the compute dtype, as QLoRA does (Eq. 5, 6).
    """

    def __init__(self, lin: nn.Linear, block: int = 64, block2: int = 256):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.shape = lin.weight.shape
        codes, absmax = nf4_quantize(lin.weight, block)
        c2, c1, mean = double_quantize(absmax, block2)
        self.register_buffer("codes", codes)
        self.register_buffer("c2", c2)
        self.register_buffer("c1", c1)
        self.register_buffer("mean", mean)
        self.n_blocks = absmax.numel()
        if lin.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(lin.bias.detach().clone(), requires_grad=False)

    def weight_fp(self, dtype=torch.float32):
        absmax = double_dequantize(self.c2, self.c1, self.mean, self.n_blocks)
        return nf4_dequantize(self.codes, absmax, self.shape).to(dtype)

    def forward(self, x):
        return F.linear(x, self.weight_fp(x.dtype), self.bias)


def quantize_linears(
    model: nn.Module, targets: Sequence[str] = LINEAR_TARGETS
) -> nn.Module:
    """Replace each target nn.Linear with an NF4Linear (in place)."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, NF4Linear(child))
    return model


def fake_quant_linears(
    model: nn.Module,
    fn: Callable[[torch.Tensor], torch.Tensor],
    targets: Sequence[str] = LINEAR_TARGETS,
) -> nn.Module:
    """Replace each target weight W by fn(W) (quantize and dequantize), in place."""
    with torch.no_grad():
        for parent in model.modules():
            for name, child in parent.named_children():
                if name in targets and isinstance(child, nn.Linear):
                    child.weight.copy_(fn(child.weight))
    return model


def int4_absmax(w: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Symmetric uniform 4-bit quantization (levels -7..7) with one absmax per block, dequantized."""
    blocks = w.detach().float().reshape(-1, block)
    step = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7
    integers = (blocks / step).round().clamp(-7, 7)
    return (integers * step).reshape(w.shape)


def nf4_roundtrip(w: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Quantize w to NF4 and dequantize it again (the weight that the model sees)."""
    codes, absmax = nf4_quantize(w, block)
    return nf4_dequantize(codes, absmax, w.shape).to(w.dtype)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


def train_sft(
    model,
    examples: Sequence[tuple[list[int], list[int]]],
    params: Sequence[nn.Parameter],
    pad_id: int,
    epochs: int = 1,
    batch_size: int = 8,
    lr: float = 1e-3,
    warmup: int = 5,
    seed: int = 0,
    log_every: int = 10,
    device="cpu",
    verbose: bool = True,
    loss_fn: Callable = None,
) -> list[float]:
    """Train the given parameters with AdamW on the masked SFT loss. Returns the loss of each step.

    Linear warmup, then cosine decay to 10% of lr. Examples are sorted into batches of
    similar length to save padding, and the batch order is shuffled.
    """
    loss_fn = loss_fn or sft_loss
    generator = torch.Generator().manual_seed(seed)
    by_length = sorted(range(len(examples)), key=lambda index: len(examples[index][0]))
    batches = [
        by_length[start : start + batch_size]
        for start in range(0, len(by_length), batch_size)
    ]
    total_steps = epochs * len(batches)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def lr_factor(step_index: int) -> float:
        warmup_factor = min(1.0, (step_index + 1) / warmup)
        progress = min(1.0, step_index / max(1, total_steps - 1))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))  # 1 -> 0
        return warmup_factor * (0.1 + 0.9 * cosine)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    model.train()
    history = []
    start_time = time.time()
    step = 0
    for _ in range(epochs):
        for batch_index in torch.randperm(len(batches), generator=generator).tolist():
            batch = [examples[index] for index in batches[batch_index]]
            input_ids, attention_mask, labels = collate(batch, pad_id)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            history.append(loss.item())
            step += 1
            if verbose and (step % log_every == 0 or step == total_steps):
                recent = history[-log_every:]
                print(
                    f"step {step:4d}/{total_steps}"
                    f" | loss {sum(recent) / len(recent):.3f}"
                    f" | {time.time() - start_time:.0f}s"
                )
    model.eval()
    return history


@torch.no_grad()
def answer_nll(
    model,
    examples: Sequence[tuple[list[int], list[int]]],
    pad_id: int,
    batch_size: int = 8,
    device="cpu",
) -> list[tuple[float, int]]:
    """(sum of NLL in nats, number of trained tokens) for each example."""
    model.eval()
    results = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        input_ids, attention_mask, labels = collate(batch, pad_id)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        predictions = logits[:, :-1].float()  # position t predicts token t + 1
        targets = labels[:, 1:]
        # cross_entropy wants the classes in dimension 1: (B, V, T - 1).
        token_nll = F.cross_entropy(
            predictions.transpose(1, 2), targets, ignore_index=IGNORE, reduction="none"
        )
        trained = targets != IGNORE
        for row in range(len(targets)):
            row_nll = token_nll[row][trained[row]].sum().item()
            results.append((row_nll, int(trained[row].sum())))
    return results


@torch.no_grad()
def chat_generate(
    model,
    tok,
    prompts: Sequence[str],
    max_new_tokens: int = 64,
    stop: str = "<|im_end|>",
    batch_size: int = 8,
    device="cpu",
) -> list[tuple[str, bool]]:
    """Greedy answers for prompts that end with the generation prompt. Returns (text, stopped)."""
    tok.padding_side = "left"
    stop_id = tok.convert_tokens_to_ids(stop)
    answers = []
    for start in range(0, len(prompts), batch_size):
        encoded = tok(
            list(prompts[start : start + batch_size]),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=stop_id,
            pad_token_id=tok.pad_token_id,
        )
        prompt_length = encoded.input_ids.shape[1]
        for new_tokens in generated[:, prompt_length:].tolist():
            stopped = stop_id in new_tokens
            if stopped:
                new_tokens = new_tokens[: new_tokens.index(stop_id)]
            text = tok.decode(new_tokens, skip_special_tokens=True)
            answers.append((text, stopped))
    tok.padding_side = "right"
    return answers


def memory_gb(
    n_params: float, method: str, lora_fraction: float = 0.005
) -> dict[str, float]:
    """A cost model of training memory in GB (10^9 bytes), without activations.

    full:  bf16 weights (2) + bf16 grads (2) + fp32 master weights (4) + Adam m, v (8) = 16 B/param
    lora:  bf16 frozen weights (2) + LoRA params with the full recipe (16 B each)
    qlora: NF4 weights with double quantization (4.127 bits) + LoRA params (16 B each)
    """
    n_lora = lora_fraction * n_params
    if method == "full":
        parts = {"weights": 2 * n_params, "grads+optimizer": 14 * n_params}
    elif method == "lora":
        parts = {"weights": 2 * n_params, "grads+optimizer": 16 * n_lora}
    elif method == "qlora":
        parts = {
            "weights": storage_bits(int(n_params)) / 8 * n_params,
            "grads+optimizer": 16 * n_lora,
        }
    else:
        raise ValueError(method)
    parts = {name: n_bytes / 1e9 for name, n_bytes in parts.items()}
    parts["total"] = sum(parts.values())
    return parts
