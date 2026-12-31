"""The scheduler: a token budget for each step (vLLM: ``vllm/v1/core/sched/scheduler.py``).

vLLM V1 has no separate "prefill phase" and "decode phase". Each request has
``num_computed_tokens`` and ``num_tokens``. In each step the scheduler gives
each request some new tokens so that ``num_computed_tokens`` catches up with
``num_tokens``. A decode is 1 new token. A prefill is many. A chunk of a long
prompt is some. The only limits are:

* ``max_num_batched_tokens``: the token budget of one step (the flat batch size).
* ``max_num_seqs``: the number of requests in the running queue.
* ``long_prefill_token_threshold``: a cap on the new tokens of one request in one step (0 = no cap).
* free KV cache blocks: if ``allocate_slots`` fails, the scheduler preempts the
  newest running request (recompute preemption: its blocks are freed and it
  starts again later).

The order is the same as in vLLM: the running requests first (mostly decodes),
then the waiting requests (new prompts), first come first served.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .kv_cache_manager import KVCacheManager
from .request import Request, RequestStatus


@dataclass
class SchedulerOutput:
    """The plan for one step (vLLM: ``vllm/v1/core/sched/output.py``)."""

    # request id -> the number of new tokens in this step
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    # the scheduled requests, in flat-batch order
    scheduled_requests: list[Request] = field(default_factory=list)
    preempted: list[str] = field(default_factory=list)
    num_new_requests: int = 0

    @property
    def total_num_scheduled_tokens(self) -> int:
        return sum(self.num_scheduled_tokens.values())


class Scheduler:
    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        max_num_batched_tokens: int = 512,
        max_num_seqs: int = 64,
        long_prefill_token_threshold: int = 0,
        enable_chunked_prefill: bool = True,
        static_batching: bool = False,
    ):
        self.kv_cache_manager = kv_cache_manager
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.long_prefill_token_threshold = long_prefill_token_threshold
        self.enable_chunked_prefill = enable_chunked_prefill
        # Static batching (the baseline): fill a group up to max_num_seqs, then admit nothing until it is empty.
        self.static_batching = static_batching
        self._group_open = True
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.requests: dict[str, Request] = {}
        self.num_preemptions = 0

    # ------------------------------------------------------------------ queues
    def add_request(self, request: Request) -> None:
        self.waiting.append(request)
        self.requests[request.request_id] = request

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------ helpers
    def num_new_tokens(
        self, request: Request, num_computed: int, token_budget: int
    ) -> int:
        """The tokens that ``request`` gets in this step: what is left, capped twice."""
        num_left = request.num_tokens - num_computed
        if 0 < self.long_prefill_token_threshold < num_left:
            num_left = self.long_prefill_token_threshold
        return min(num_left, token_budget)

    def preempt(self, request: Request) -> None:
        """Recompute preemption: free all blocks. The request starts again from token 0 later."""
        self.kv_cache_manager.free(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(request)

    def static_batch_is_closed(self) -> bool:
        """True if static batching must not admit a new request in this step.

        A group opens when the running queue is empty. It closes when it has
        ``max_num_seqs`` requests or the waiting queue is empty, and it stays closed
        until all its requests finish. Continuous batching never closes.
        """
        if not self.static_batching:
            return False
        if not self.running:
            self._group_open = True
        elif len(self.running) >= self.max_num_seqs or not self.waiting:
            self._group_open = False
        return not self._group_open

    def allocate_or_preempt(
        self, request: Request, n: int, out: SchedulerOutput
    ) -> bool:
        """Allocate blocks for ``n`` new tokens of a RUNNING request.

        If the pool is full, preempt the newest running request and try again.
        Return False if ``request`` itself was preempted.
        """
        while self.kv_cache_manager.allocate_slots(request, n) is None:
            victim = self.running.pop()  # the newest request
            self.preempt(victim)
            out.preempted.append(victim.request_id)
            if victim is request:
                return False
        return True

    def admit(
        self, request: Request, num_cached: int, n: int, out: SchedulerOutput
    ) -> None:
        """Move the first waiting request to the running queue with ``n`` new tokens."""
        assert self.waiting[0] is request
        self.waiting.popleft()
        request.num_computed_tokens = num_cached
        if request.num_preemptions == 0:
            request.num_cached_tokens = num_cached
        self.kv_cache_manager.record_prefix_cache_stats(request, num_cached)
        request.status = RequestStatus.RUNNING
        self.running.append(request)
        out.num_new_requests += 1

    # ------------------------------------------------------------------ schedule
    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        token_budget = self.max_num_batched_tokens

        # 1) Running requests (decodes, and the next chunk of a chunked prefill).
        for req in list(self.running):  # a copy: preemption changes self.running
            if token_budget == 0:
                break
            if req.status != RequestStatus.RUNNING:
                continue  # an earlier request of this loop preempted it
            num_new = self.num_new_tokens(req, req.num_computed_tokens, token_budget)
            if not self.allocate_or_preempt(req, num_new, out):
                break  # req itself was preempted
            out.num_scheduled_tokens[req.request_id] = num_new
            out.scheduled_requests.append(req)
            token_budget -= num_new

        # 2) Waiting requests (new prompts). No admission in a step that had to preempt.
        if self.static_batch_is_closed():
            return out
        while (
            self.waiting
            and token_budget > 0
            and not out.preempted
            and len(self.running) < self.max_num_seqs
        ):
            req = self.waiting[0]
            cached_blocks, num_cached = self.kv_cache_manager.get_computed_blocks(req)
            num_new = self.num_new_tokens(req, num_cached, token_budget)
            if (
                not self.enable_chunked_prefill
                and num_cached + num_new < req.num_tokens
            ):
                break  # the full prompt does not fit in this step
            if (
                self.kv_cache_manager.allocate_slots(req, num_new, cached_blocks)
                is None
            ):
                break  # no free blocks: wait for a request to finish
            self.admit(req, num_cached, num_new, out)
            out.num_scheduled_tokens[req.request_id] = num_new
            out.scheduled_requests.append(req)
            token_budget -= num_new

        assert out.total_num_scheduled_tokens <= self.max_num_batched_tokens
        return out

    # ------------------------------------------------------------------ update
    def update_from_output(
        self, out: SchedulerOutput, sampled: dict[str, int], now: float | None = None
    ) -> list[Request]:
        """Advance the counters, append the sampled tokens, and free the finished requests.

        ``sampled`` has a token only for the requests whose last scheduled token
        was their last token (a finished prefill or a decode). A request in the
        middle of a chunked prefill gets no token in this step.
        """
        finished = []
        for req in out.scheduled_requests:
            req.num_computed_tokens += out.num_scheduled_tokens[req.request_id]
            if req.request_id not in sampled:
                continue
            req.append_output_token(sampled[req.request_id], now)
            if req.check_stop():
                finished.append(req)
        for req in finished:
            self.running.remove(req)
            self.kv_cache_manager.free(req)
        return finished
