"""The sampler (vLLM: ``vllm/v1/worker/gpu/sample/sampler.py``).

One row of logits for each request that samples in this step. Each row has its
own parameters: greedy (temperature 0), or temperature with top-k and top-p.
A request with a ``seed`` gets its own ``torch.Generator``, so its tokens do
not depend on the other requests in the batch.
"""
from __future__ import annotations

import torch

from .request import Request


def apply_top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Set the logits outside the top-k tokens and outside the top-p nucleus to -inf. logits: (V,)."""
    logits = logits.clone()
    if top_k and top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = -float("inf")
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, -1)
        # Remove a token if the tokens BEFORE it already have probability >= top_p.
        remove = probs.cumsum(-1) - probs >= top_p
        logits[idx[remove]] = -float("inf")
    return logits


class Sampler:
    def __init__(self):
        self.generators: dict[str, torch.Generator] = {}

    def generator_for(self, req: Request) -> torch.Generator | None:
        sp = req.sampling_params
        if sp.seed is None:
            return None
        g = self.generators.get(req.request_id)
        if g is None:
            g = self.generators[req.request_id] = torch.Generator(device="cpu").manual_seed(sp.seed)
        return g

    def __call__(self, logits: torch.Tensor, requests: list[Request]) -> list[int]:
        """logits: (R, V), one row for each request in ``requests``. Return one token id each."""
        tokens = []
        logits = logits.float()
        for row, req in zip(logits, requests):
            sp = req.sampling_params
            if sp.temperature == 0:
                tokens.append(int(row.argmax()))
                continue
            row = apply_top_k_top_p(row / sp.temperature, sp.top_k, sp.top_p)
            probs = torch.softmax(row, -1).cpu()
            tokens.append(int(torch.multinomial(probs, 1, generator=self.generator_for(req))))
        return tokens

    def free(self, request_id: str) -> None:
        self.generators.pop(request_id, None)
