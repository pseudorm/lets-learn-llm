"""The model runner: flatten the batch, run the model, sample.

vLLM: ``vllm/v1/worker/gpu/model_runner.py`` (``GPUModelRunner``), with the block
tables in ``vllm/v1/worker/gpu/block_table.py`` and the batch state in
``vllm/v1/worker/gpu/input_batch.py``.

The runner owns the KV cache tensors. For each layer it has a pair
``(k_cache, v_cache)``, each of shape ``(num_blocks, block_size, n_kv_head, head_dim)``.
The scheduler decides which block ids a request owns. The runner turns that
into tensors for the attention kernel.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import AttentionMetadata
from .request import Request
from .sampler import Sampler
from .scheduler import SchedulerOutput


@dataclass
class ModelInput:
    input_ids: torch.Tensor          # (N,) the new tokens of all scheduled requests, end to end
    positions: torch.Tensor          # (N,) the position of each token inside its own request
    attn_metadata: AttentionMetadata
    logits_indices: torch.Tensor     # (S,) the flat index of the last token of each request that samples
    sample_requests: list[Request]   # the S requests that sample in this step


def slot_mapping_for(block_ids: list[int], positions: list[int], block_size: int) -> list[int]:
    """The cache slot of each position: block_ids[pos // block_size] * block_size + pos % block_size."""
    return [block_ids[p // block_size] * block_size + p % block_size for p in positions]


def pack_model_input(ids, pos, slots, tables, seq_lens, starts, logits_idx, samplers, device="cpu") -> ModelInput:
    """Turn the Python lists of ``prepare_inputs`` into tensors. Pads the block tables with block 0."""
    max_blocks = max(len(t) for t in tables)
    bt = torch.zeros(len(tables), max_blocks, dtype=torch.long)
    for r, t in enumerate(tables):
        bt[r, :len(t)] = torch.tensor(t, dtype=torch.long)
    q_lens = [b - a for a, b in zip(starts, starts[1:])]
    md = AttentionMetadata(
        slot_mapping=torch.tensor(slots, dtype=torch.long, device=device),
        block_tables=bt.to(device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.long, device=device),
        query_start_loc=torch.tensor(starts, dtype=torch.long, device=device),
        max_query_len=max(q_lens))
    return ModelInput(torch.tensor(ids, dtype=torch.long, device=device),
                      torch.tensor(pos, dtype=torch.long, device=device), md,
                      torch.tensor(logits_idx, dtype=torch.long, device=device), samplers)


def prepare_inputs(out: SchedulerOutput, block_ids_of, block_size: int, device="cpu") -> ModelInput:
    """Turn a scheduler plan into flat tensors.

    ``block_ids_of(request_id)`` returns the block table of a request (a list of ints).
    A request samples a token in this step only if this step reaches its last token.
    """
    ids, pos, slots, tables, seq_lens, starts, logits_idx, samplers = [], [], [], [], [], [0], [], []
    for req in out.scheduled_requests:
        n = out.num_scheduled_tokens[req.request_id]
        start = req.num_computed_tokens
        bids = block_ids_of(req.request_id)
        p = list(range(start, start + n))
        ids += req.all_token_ids[start:start + n]
        pos += p
        slots += slot_mapping_for(bids, p, block_size)
        tables.append(bids)
        seq_lens.append(start + n)
        starts.append(starts[-1] + n)
        if start + n == req.num_tokens:
            logits_idx.append(starts[-1] - 1)
            samplers.append(req)
    return pack_model_input(ids, pos, slots, tables, seq_lens, starts, logits_idx, samplers, device)


class ModelRunner:
    def __init__(self, model, num_blocks: int, block_size: int = 16):
        self.model = model
        self.block_size = block_size
        self.num_blocks = num_blocks
        cfg = model.cfg
        shape = (num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        self.kv_caches = [(torch.zeros(shape, dtype=model.dtype, device=model.device),
                           torch.zeros(shape, dtype=model.dtype, device=model.device))
                          for _ in range(cfg.num_hidden_layers)]
        self.sampler = Sampler()
        self.prepare_inputs = prepare_inputs       # a notebook exercise can replace it

    def kv_cache_bytes(self) -> int:
        return sum(k.numel() * k.element_size() * 2 for k, _ in self.kv_caches)

    @torch.no_grad()
    def execute_model(self, out: SchedulerOutput, block_ids_of) -> dict[str, int]:
        """Run one step. Return {request_id: sampled token} for the requests that sample."""
        if out.total_num_scheduled_tokens == 0:
            return {}
        mi = self.prepare_inputs(out, block_ids_of, self.block_size, self.model.device)
        hidden = self.model(mi.input_ids, mi.positions, self.kv_caches, mi.attn_metadata)
        if not mi.sample_requests:
            return {}
        logits = self.model.compute_logits(hidden[mi.logits_indices])     # only the rows that sample
        tokens = self.sampler(logits, mi.sample_requests)
        return {r.request_id: t for r, t in zip(mi.sample_requests, tokens)}
