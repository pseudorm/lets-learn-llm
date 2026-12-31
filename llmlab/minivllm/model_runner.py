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
    input_ids: torch.Tensor  # (N,) the new tokens of all scheduled requests, end to end
    positions: torch.Tensor  # (N,) the position of each token inside its own request
    attn_metadata: AttentionMetadata
    # (S,) the flat index of the last token of each request that samples
    logits_indices: torch.Tensor
    sample_requests: list[Request]  # the S requests that sample in this step


def slot_mapping_for(
    block_ids: list[int], positions: list[int], block_size: int
) -> list[int]:
    """The cache slot of each position: block_ids[pos // block_size] * block_size + pos % block_size."""
    slots = []
    for position in positions:
        physical_block = block_ids[position // block_size]
        offset = position % block_size
        slots.append(physical_block * block_size + offset)
    return slots


def pack_model_input(
    ids, pos, slots, tables, seq_lens, starts, logits_idx, samplers, device="cpu"
) -> ModelInput:
    """Turn the Python lists of ``prepare_inputs`` into tensors. Pads the block tables with block 0.

    ids, pos, slots: one entry for each new token. tables, seq_lens: one entry for
    each request. starts: ``query_start_loc`` (one more entry than requests).
    logits_idx, samplers: one entry for each request that samples.
    """

    def as_long_tensor(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    max_blocks = max(len(table) for table in tables)
    block_tables = torch.zeros(len(tables), max_blocks, dtype=torch.long)
    for request_index, table in enumerate(tables):
        block_tables[request_index, : len(table)] = torch.tensor(
            table, dtype=torch.long
        )
    query_lens = [end - start for start, end in zip(starts, starts[1:])]
    md = AttentionMetadata(
        slot_mapping=as_long_tensor(slots),
        block_tables=block_tables.to(device),
        seq_lens=as_long_tensor(seq_lens),
        query_start_loc=as_long_tensor(starts),
        max_query_len=max(query_lens),
    )
    return ModelInput(
        as_long_tensor(ids),
        as_long_tensor(pos),
        md,
        as_long_tensor(logits_idx),
        samplers,
    )


def prepare_inputs(
    out: SchedulerOutput, block_ids_of, block_size: int, device="cpu"
) -> ModelInput:
    """Turn a scheduler plan into flat tensors.

    ``block_ids_of(request_id)`` returns the block table of a request (a list of ints).
    A request samples a token in this step only if this step reaches its last token.
    """
    token_ids = []
    positions = []
    slots = []
    block_tables = []
    seq_lens = []
    query_start_loc = [0]
    logits_indices = []
    sample_requests = []
    for req in out.scheduled_requests:
        num_new = out.num_scheduled_tokens[req.request_id]
        start = req.num_computed_tokens
        end = start + num_new  # the tokens in the cache after this step
        block_ids = block_ids_of(req.request_id)
        new_positions = list(range(start, end))
        token_ids += req.all_token_ids[start:end]
        positions += new_positions
        slots += slot_mapping_for(block_ids, new_positions, block_size)
        block_tables.append(block_ids)
        seq_lens.append(end)
        query_start_loc.append(query_start_loc[-1] + num_new)
        if end == req.num_tokens:  # the step reaches the last token: sample
            logits_indices.append(query_start_loc[-1] - 1)
            sample_requests.append(req)
    return pack_model_input(
        token_ids,
        positions,
        slots,
        block_tables,
        seq_lens,
        query_start_loc,
        logits_indices,
        sample_requests,
        device,
    )


class ModelRunner:
    def __init__(self, model, num_blocks: int, block_size: int = 16):
        self.model = model
        self.block_size = block_size
        self.num_blocks = num_blocks
        cfg = model.cfg
        shape = (num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        self.kv_caches = [
            (
                torch.zeros(shape, dtype=model.dtype, device=model.device),
                torch.zeros(shape, dtype=model.dtype, device=model.device),
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        self.sampler = Sampler()
        self.prepare_inputs = prepare_inputs  # a notebook exercise can replace it

    def kv_cache_bytes(self) -> int:
        # Each layer has a key cache and a value cache of the same size.
        return sum(
            2 * k_cache.numel() * k_cache.element_size()
            for k_cache, _ in self.kv_caches
        )

    @torch.no_grad()
    def execute_model(self, out: SchedulerOutput, block_ids_of) -> dict[str, int]:
        """Run one step. Return {request_id: sampled token} for the requests that sample."""
        if out.total_num_scheduled_tokens == 0:
            return {}
        model_input = self.prepare_inputs(
            out, block_ids_of, self.block_size, self.model.device
        )
        hidden = self.model(
            model_input.input_ids,
            model_input.positions,
            self.kv_caches,
            model_input.attn_metadata,
        )
        requests = model_input.sample_requests
        if not requests:
            return {}
        # The LM head runs only on the rows that sample.
        logits = self.model.compute_logits(hidden[model_input.logits_indices])
        tokens = self.sampler(logits, requests)
        return {req.request_id: token for req, token in zip(requests, tokens)}
