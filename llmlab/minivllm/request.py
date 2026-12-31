"""Requests and sampling parameters (vLLM: ``vllm/v1/request.py``, ``vllm/sampling_params.py``).

A ``Request`` is the unit that the scheduler moves between the ``waiting`` and
``running`` queues. Its main counter is ``num_computed_tokens``: the number of
its tokens whose keys and values are already in the KV cache. Each step, the
scheduler gives a request ``num_tokens - num_computed_tokens`` new tokens or
fewer. A prompt chunk, a full prompt, and one decode token are all the same
operation for the scheduler.
"""

from __future__ import annotations

import enum
import hashlib
import pickle
import time
from dataclasses import dataclass, field

# vLLM: NONE_HASH in vllm/v1/core/kv_cache_utils.py. The parent hash of the first block.
NONE_HASH = hashlib.sha256(b"minivllm-none-hash").digest()


def hash_block_tokens(
    parent_hash: bytes | None, block_token_ids, extra_keys=None
) -> bytes:
    """The hash of one full block: sha256 of (parent hash, the block's token ids, extra keys).

    The parent hash makes the hash depend on ALL earlier tokens, not only on the
    tokens of this block. vLLM (``hash_block_tokens``) hashes the same triple with
    pickle + sha256 when ``--prefix-caching-hash-algo sha256`` (the default).
    """
    parent = parent_hash or NONE_HASH
    key = (parent, tuple(block_token_ids), extra_keys)
    return hashlib.sha256(pickle.dumps(key, protocol=pickle.HIGHEST_PROTOCOL)).digest()


def hash_request_blocks(
    token_ids, block_size: int = 16, extra_keys=None
) -> list[bytes]:
    """Chained hashes of all FULL blocks of a token list. A partial last block has no hash."""
    hashes = []
    parent_hash = None
    num_full_blocks = len(token_ids) // block_size
    for block_index in range(num_full_blocks):
        start = block_index * block_size
        block_tokens = token_ids[start : start + block_size]
        parent_hash = hash_block_tokens(parent_hash, block_tokens, extra_keys)
        hashes.append(parent_hash)
    return hashes


class RequestStatus(enum.IntEnum):
    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    FINISHED_STOPPED = enum.auto()  # an EOS or stop token
    FINISHED_LENGTH_CAPPED = enum.auto()  # max_tokens

    @property
    def finished(self) -> bool:
        return self >= RequestStatus.FINISHED_STOPPED


@dataclass
class SamplingParams:
    """A small subset of vLLM's ``SamplingParams``. temperature = 0 means greedy."""

    max_tokens: int = 16
    temperature: float = 0.0
    top_k: int = 0  # 0 = off
    top_p: float = 1.0  # 1 = off
    seed: int | None = None
    ignore_eos: bool = False
    stop_token_ids: tuple[int, ...] = ()


@dataclass
class Request:
    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    eos_token_id: int | None = None
    block_size: int = 16
    # goes into the hash of the first block only (vLLM: cache_salt)
    cache_salt: str | None = None
    arrival_time: float = field(default_factory=time.perf_counter)

    def __post_init__(self):
        self.prompt_token_ids = list(self.prompt_token_ids)
        self.output_token_ids: list[int] = []
        self.num_computed_tokens = 0
        self.num_cached_tokens = 0  # prompt tokens that came from the prefix cache
        self.status = RequestStatus.WAITING
        self.num_preemptions = 0
        self.first_token_time: float | None = None
        self.token_times: list[float] = []
        self.block_hashes: list[bytes] = []
        self._update_block_hashes()

    # ------------------------------------------------------------------ tokens
    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def is_finished(self) -> bool:
        return self.status.finished

    def append_output_token(self, token: int, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else now
        if self.first_token_time is None:
            self.first_token_time = now
        self.token_times.append(now)
        self.output_token_ids.append(int(token))
        self._update_block_hashes()

    def check_stop(self) -> bool:
        """Set a finished status if the last token stops the request. Return True if it does."""
        params = self.sampling_params
        last_token = self.output_token_ids[-1] if self.output_token_ids else None
        is_stop_token = last_token is not None and (
            last_token == self.eos_token_id or last_token in params.stop_token_ids
        )
        if is_stop_token and not params.ignore_eos:
            self.status = RequestStatus.FINISHED_STOPPED
        elif len(self.output_token_ids) >= params.max_tokens:
            self.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return self.is_finished

    def _update_block_hashes(self) -> None:
        """Hash each block that became full. vLLM does this in ``Request.block_hasher``."""
        token_ids = self.all_token_ids
        num_full_blocks = len(token_ids) // self.block_size
        while len(self.block_hashes) < num_full_blocks:
            block_index = len(self.block_hashes)
            start = block_index * self.block_size
            block_tokens = token_ids[start : start + self.block_size]
            parent_hash = self.block_hashes[-1] if self.block_hashes else None
            # The salt goes into the first hash only. The chain carries it to the others.
            use_salt = block_index == 0 and self.cache_salt
            extra_keys = (self.cache_salt,) if use_salt else None
            self.block_hashes.append(
                hash_block_tokens(parent_hash, block_tokens, extra_keys)
            )
