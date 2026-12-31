"""Paged KV cache bookkeeping with hash-based prefix caching.

vLLM V1 splits this work over three files:

* ``vllm/v1/core/kv_cache_utils.py``: ``KVCacheBlock``, ``FreeKVCacheBlockQueue``, ``hash_block_tokens``.
* ``vllm/v1/core/block_pool.py``: ``BlockPool`` (free queue, hash -> block map, reference counts).
* ``vllm/v1/core/kv_cache_manager.py``: ``KVCacheManager`` (``get_computed_blocks``,
  ``allocate_slots``, ``free``).

This file keeps the same split and the same method names, without the parts for
hybrid models, sliding windows, KV connectors, and events.

The manager never touches a tensor. It only decides WHICH physical block holds
WHICH 16 tokens of WHICH request. The ``ModelRunner`` owns the real tensors
``k_cache`` and ``v_cache`` of shape ``(n_layer, num_blocks, block_size, n_kv_head, head_dim)``.

Notebook 18 extends ``KVCacheManager`` with a CPU tier. The extension points are:

* ``BlockPool.get_new_blocks`` -> the place where a cached block is evicted
  (``_maybe_evict_cached_block``). A CPU tier can copy the block out first.
* ``KVCacheManager.get_computed_blocks`` -> the place where a prefix hit is found.
  A CPU tier can look up the hashes that the GPU pool does not have.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

from .request import Request


@dataclass(eq=False)
class KVCacheBlock:
    """One physical block: ``block_size`` token slots in each layer of the KV cache tensors."""

    block_id: int
    ref_cnt: int = 0  # the number of running requests that use this block
    block_hash: bytes | None = None  # set when the block is full and cached

    def __repr__(self):
        short_hash = self.block_hash.hex()[:8] if self.block_hash else None
        return (
            f"KVCacheBlock(id={self.block_id}, ref={self.ref_cnt}, hash={short_hash})"
        )


class BlockPool:
    """All physical blocks, the free queue, and the map from block hash to cached block.

    The free queue is in eviction order: the front is evicted first. A freed
    block goes to the back, so the queue is LRU. A free block can still hold a
    valid cached prefix: it is evicted only when ``get_new_blocks`` reuses it.
    vLLM uses a doubly linked list for O(1) removal from the middle. An
    ``OrderedDict`` gives the same O(1) operations here.
    """

    def __init__(self, num_blocks: int, enable_caching: bool = True):
        self.num_blocks = num_blocks
        self.enable_caching = enable_caching
        self.blocks = [KVCacheBlock(i) for i in range(num_blocks)]
        self.free_block_queue: OrderedDict[int, KVCacheBlock] = OrderedDict(
            (block.block_id, block) for block in self.blocks
        )
        self.cached_block_hash_to_block: dict[bytes, KVCacheBlock] = {}
        self.num_evictions = 0

    # ------------------------------------------------------------------ queries
    def get_num_free_blocks(self) -> int:
        return len(self.free_block_queue)

    def get_cached_block(self, block_hash: bytes) -> KVCacheBlock | None:
        return self.cached_block_hash_to_block.get(block_hash)

    def get_usage(self) -> float:
        """The fraction of blocks that running requests use (ref_cnt > 0)."""
        return 1.0 - self.get_num_free_blocks() / self.num_blocks

    # ------------------------------------------------------------------ changes
    def get_new_blocks(self, n: int) -> list[KVCacheBlock]:
        """Pop ``n`` blocks from the front of the free queue. Evict their cached hashes."""
        if n > self.get_num_free_blocks():
            raise ValueError(
                f"cannot get {n} blocks: only {self.get_num_free_blocks()} are free"
            )
        new_blocks = []
        for _ in range(n):
            _, block = self.free_block_queue.popitem(last=False)  # the front: LRU
            self._maybe_evict_cached_block(block)
            block.ref_cnt = 1
            new_blocks.append(block)
        return new_blocks

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """Remove the hash of a block that is about to get new content (lazy eviction)."""
        if block.block_hash is None:
            return False
        if self.cached_block_hash_to_block.get(block.block_hash) is block:
            del self.cached_block_hash_to_block[block.block_hash]
        block.block_hash = None
        self.num_evictions += 1
        return True

    def touch(self, blocks: list[KVCacheBlock]) -> None:
        """A request starts to use cached blocks: take them out of the free queue, add a reference."""
        for block in blocks:
            if block.ref_cnt == 0:
                del self.free_block_queue[block.block_id]
            block.ref_cnt += 1

    def free_blocks(self, ordered_blocks) -> None:
        """Remove one reference from each block. A block with no reference goes to the back of the queue.

        Give the blocks in eviction order. ``KVCacheManager.free`` gives them
        tail first, so that the end of a prompt is evicted before its start.
        """
        for block in ordered_blocks:
            block.ref_cnt -= 1
            assert block.ref_cnt >= 0, f"block {block.block_id} was freed too often"
            if block.ref_cnt == 0:
                self.free_block_queue[block.block_id] = block

    def cache_full_blocks(
        self,
        blocks: list[KVCacheBlock],
        block_hashes: list[bytes],
        num_cached: int,
        num_full: int,
    ) -> None:
        """Give blocks ``num_cached ... num_full - 1`` of a request their hash, and register them."""
        if not self.enable_caching:
            return
        for block_index in range(num_cached, num_full):
            block = blocks[block_index]
            if block.block_hash is not None:  # a block that came from the cache
                continue
            block.block_hash = block_hashes[block_index]
            # If another block has the same content already, keep the first one in the map.
            self.cached_block_hash_to_block.setdefault(block.block_hash, block)


class KVCacheManager:
    """Gives each request a list of blocks (its block table) and finds cached prefixes.

    The scheduler calls, in this order:

    1. ``get_computed_blocks(req)`` once, when a waiting request is admitted.
       It returns the longest cached prefix of the request, in full blocks.
    2. ``allocate_slots(req, num_new_tokens, new_computed_blocks)`` in each step
       that the request runs. It returns the new blocks, or ``None`` if the pool
       has too few free blocks (then the scheduler must wait or preempt).
    3. ``free(req)`` when the request finishes or is preempted.
    """

    def __init__(
        self, num_blocks: int, block_size: int = 16, enable_prefix_caching: bool = True
    ):
        self.block_size = block_size
        self.enable_caching = enable_prefix_caching
        self.block_pool = BlockPool(num_blocks, enable_prefix_caching)
        self.req_to_blocks: dict[str, list[KVCacheBlock]] = {}
        # The number of blocks of each request that are registered in the hash map.
        self.num_cached_block: dict[str, int] = {}
        # Prefix cache statistics, in tokens (vLLM: vllm:prefix_cache_queries / vllm:prefix_cache_hits).
        self.prefix_cache_queries = 0
        self.prefix_cache_hits = 0

    # ------------------------------------------------------------------ queries
    @property
    def num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def usage(self) -> float:
        return self.block_pool.get_usage()

    def get_block_ids(self, request_id: str) -> list[int]:
        return [block.block_id for block in self.req_to_blocks.get(request_id, [])]

    def find_longest_cache_hit(
        self, block_hashes: list[bytes], max_blocks: int
    ) -> list[KVCacheBlock]:
        """The cached blocks of the longest prefix of ``block_hashes``, at most ``max_blocks`` blocks.

        The hashes are chained, so the search stops at the first miss: a later
        block can only be valid if all blocks before it are valid.
        """
        hit_blocks = []
        for block_hash in block_hashes[:max_blocks]:
            block = self.block_pool.get_cached_block(block_hash)
            if block is None:
                break
            hit_blocks.append(block)
        return hit_blocks

    def get_computed_blocks(self, request: Request) -> tuple[list[KVCacheBlock], int]:
        """Return (cached blocks, number of cached tokens) for a new request.

        At least one prompt token must run through the model to give the logits
        of the first output token. Thus a hit covers at most ``num_tokens - 1``
        tokens, rounded down to full blocks (vLLM: ``max_cache_hit_length``).
        """
        if not self.enable_caching:
            return [], 0
        max_blocks = (request.num_tokens - 1) // self.block_size
        blocks = self.find_longest_cache_hit(request.block_hashes, max_blocks)
        return blocks, len(blocks) * self.block_size

    def record_prefix_cache_stats(self, request: Request, num_hit_tokens: int) -> None:
        """Count one lookup. The scheduler calls this once, when it admits the request."""
        self.prefix_cache_queries += request.num_tokens
        self.prefix_cache_hits += num_hit_tokens

    # ------------------------------------------------------------------ changes
    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        new_computed_blocks: list[KVCacheBlock] | None = None,
    ) -> list[KVCacheBlock] | None:
        """Make room for ``num_new_tokens`` more tokens of ``request``.

        After this call, the block table of the request covers
        ``num_computed_tokens + len(new_computed_blocks) * block_size + num_new_tokens``
        tokens. Return the newly allocated blocks, or ``None`` (and change
        nothing) if the pool has too few free blocks.
        """
        new_computed_blocks = new_computed_blocks or []
        block_size = self.block_size
        blocks = self.req_to_blocks.setdefault(request.request_id, [])
        self.num_cached_block.setdefault(request.request_id, 0)
        num_hit_tokens = len(new_computed_blocks) * block_size
        num_computed = request.num_computed_tokens + num_hit_tokens
        total = num_computed + num_new_tokens
        num_required = math.ceil(total / block_size)
        num_new_blocks = max(0, num_required - len(blocks) - len(new_computed_blocks))
        # Cached blocks with ref_cnt == 0 are in the free queue. Touching them removes them from it.
        num_evictable_hits = sum(
            1 for block in new_computed_blocks if block.ref_cnt == 0
        )
        if num_new_blocks > self.num_free_blocks - num_evictable_hits:
            return None
        self.block_pool.touch(new_computed_blocks)
        blocks.extend(new_computed_blocks)
        self.num_cached_block[request.request_id] += len(new_computed_blocks)
        new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
        blocks.extend(new_blocks)
        # Register the blocks that are full after this step. Their keys and values are
        # written in this step, before attention reads them (the model runner writes first).
        num_full = min(total // block_size, len(request.block_hashes))
        self.cache_blocks(request, num_full)
        return new_blocks

    def cache_blocks(self, request: Request, num_full_blocks: int) -> None:
        """Register the full blocks of ``request`` that are not in the hash map yet."""
        request_id = request.request_id
        num_already_cached = self.num_cached_block[request_id]
        if num_full_blocks > num_already_cached:
            self.block_pool.cache_full_blocks(
                self.req_to_blocks[request_id],
                request.block_hashes,
                num_already_cached,
                num_full_blocks,
            )
            self.num_cached_block[request_id] = num_full_blocks

    def free(self, request: Request) -> None:
        """Release all blocks of a request. The tail goes into the free queue first (evicted first)."""
        blocks = self.req_to_blocks.pop(request.request_id, [])
        self.num_cached_block.pop(request.request_id, None)
        self.block_pool.free_blocks(reversed(blocks))

    def reset_prefix_cache(self) -> None:
        """Forget all cached hashes (only valid when no request is running)."""
        assert (
            self.num_free_blocks == self.block_pool.num_blocks
        ), "requests are still running"
        for block in self.block_pool.blocks:
            block.block_hash = None
        self.block_pool.cached_block_hash_to_block.clear()
