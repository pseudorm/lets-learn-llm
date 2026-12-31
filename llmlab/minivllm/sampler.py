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
        kth_largest = torch.topk(logits, top_k).values[-1]
        logits[logits < kth_largest] = -float("inf")
    if top_p < 1.0:
        sorted_logits, sorted_token_ids = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, -1)
        # Remove a token if the tokens BEFORE it already have probability >= top_p.
        probability_before = probs.cumsum(-1) - probs
        remove = probability_before >= top_p
        logits[sorted_token_ids[remove]] = -float("inf")
    return logits


class Sampler:
    def __init__(self):
        self.generators: dict[str, torch.Generator] = {}

    def generator_for(self, req: Request) -> torch.Generator | None:
        """The random generator of a request with a seed, or None (the global generator)."""
        seed = req.sampling_params.seed
        if seed is None:
            return None
        if req.request_id not in self.generators:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
            self.generators[req.request_id] = generator
        return self.generators[req.request_id]

    def __call__(self, logits: torch.Tensor, requests: list[Request]) -> list[int]:
        """logits: (R, V), one row for each request in ``requests``. Return one token id each."""
        tokens = []
        logits = logits.float()
        for row, req in zip(logits, requests):
            params = req.sampling_params
            if params.temperature == 0:
                tokens.append(int(row.argmax()))
                continue
            row = apply_top_k_top_p(
                row / params.temperature, params.top_k, params.top_p
            )
            probs = torch.softmax(row, -1).cpu()  # the generators are on the CPU
            token = torch.multinomial(probs, 1, generator=self.generator_for(req))
            tokens.append(int(token))
        return tokens

    def free(self, request_id: str) -> None:
        self.generators.pop(request_id, None)
