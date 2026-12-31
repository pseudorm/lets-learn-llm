"""Load small Hugging Face models. All files cache in data/hf (see llmlab.env)."""

from __future__ import annotations

from .env import set_cache_dirs

SMALL_MODELS = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "smollm2-135m-instruct": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smollm2-360m-instruct": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "gpt2": "gpt2",
}


def load_small_lm(name: str = "smollm2-135m", device="cpu", dtype=None):
    """Return (model, tokenizer) for a short name in SMALL_MODELS or a full Hub id.

    The model is in eval mode. On CPU the default dtype is float32.
    """
    set_cache_dirs()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = SMALL_MODELS.get(name, name)
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype or torch.float32)
    return model.to(device).eval(), tok
