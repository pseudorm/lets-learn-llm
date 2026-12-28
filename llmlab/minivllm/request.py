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


def hash_block_tokens(parent_hash: bytes | None, block_token_ids, extra_keys=None) -> bytes:
    """The hash of one full block: sha256 of (parent hash, the block's token ids, extra keys).

    The parent hash makes the hash depend on ALL earlier tokens, not only on the
    tokens of this block. vLLM (``hash_block_tokens``) hashes the same triple with
    pickle + sha256 when ``--prefix-caching-hash-algo sha256`` (the default).
    """
    parent = parent_hash or NONE_HASH
    return hashlib.sha256(pickle.dumps((parent, tuple(block_token_ids), extra_keys),
                                       protocol=pickle.HIGHEST_PROTOCOL)).digest()


def hash_request_blocks(token_ids, block_size: int = 16, extra_keys=None) -> list[bytes]:
    """Chained hashes of all FULL blocks of a token list. A partial last block has no hash."""
    hashes, parent = [], None
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        parent = hash_block_tokens(parent, token_ids[start:start + block_size], extra_keys)
        hashes.append(parent)
    return hashes


class RequestStatus(enum.IntEnum):
    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    FINISHED_STOPPED = enum.auto()        # an EOS or stop token
    FINISHED_LENGTH_CAPPED = enum.auto()  # max_tokens

    @property
    def finished(self) -> bool:
        return self >= RequestStatus.FINISHED_STOPPED


@dataclass
class SamplingParams:
    """A small subset of vLLM's ``SamplingParams``. temperature = 0 means greedy."""

    max_tokens: int = 16
    temperature: float = 0.0
    top_k: int = 0                 # 0 = off
    top_p: float = 1.0             # 1 = off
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
    cache_salt: str | None = None       # goes into the hash of the first block only (vLLM: cache_salt)
    arrival_time: float = field(default_factory=time.perf_counter)

    def __post_init__(self):
        self.prompt_token_ids = list(self.prompt_token_ids)
        self.output_token_ids: list[int] = []
        self.num_computed_tokens = 0
        self.num_cached_tokens = 0          # prompt tokens that came from the prefix cache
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
        sp = self.sampling_params
        last = self.output_token_ids[-1] if self.output_token_ids else None
        if last is not None and not sp.ignore_eos and (last == self.eos_token_id or last in sp.stop_token_ids):
            self.status = RequestStatus.FINISHED_STOPPED
        elif len(self.output_token_ids) >= sp.max_tokens:
            self.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return self.is_finished

    def _update_block_hashes(self) -> None:
        """Hash each block that became full. vLLM does this in ``Request.block_hasher``."""
        toks, bs = self.all_token_ids, self.block_size
        while (len(self.block_hashes) + 1) * bs <= len(toks):
            i = len(self.block_hashes)
            parent = self.block_hashes[-1] if self.block_hashes else None
            extra = (self.cache_salt,) if (i == 0 and self.cache_salt) else None
            self.block_hashes.append(hash_block_tokens(parent, toks[i * bs:(i + 1) * bs], extra))
