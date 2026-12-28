"""The engine core and a small ``LLM`` front end.

vLLM:

* ``vllm/v1/engine/core.py``: ``EngineCore.step()`` (schedule, execute, update) and
  ``EngineCoreProc.run_busy_loop()`` (read the input queue, step, write the output queue).
* ``vllm/v1/engine/llm_engine.py`` and ``vllm/entrypoints/llm.py``: the offline ``LLM`` class.
* ``vllm/v1/engine/core_client.py``: the client that talks to the engine core process over ZMQ.

``EngineCoreProc`` below runs the same busy loop in a background thread, with
``queue.Queue`` objects in place of the ZMQ sockets. ``serve_zmq`` (in
``zmq_server.py``) runs it behind real ZMQ sockets in a separate process.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import torch

from .kv_cache_manager import KVCacheManager
from .model_runner import ModelRunner
from .request import Request, SamplingParams
from .scheduler import Scheduler


@dataclass
class EngineConfig:
    """The engine settings. The names are the same as the ``vllm serve`` flags (with ``-`` for ``_``)."""

    block_size: int = 16
    num_blocks: int = 256
    max_num_batched_tokens: int = 512
    max_num_seqs: int = 64
    long_prefill_token_threshold: int = 0
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    static_batching: bool = False


@dataclass
class StepStats:
    num_tokens: int
    num_prefill_tokens: int
    num_decode_tokens: int
    num_running: int
    num_waiting: int
    kv_usage: float
    seconds: float


@dataclass
class EngineCoreOutput:
    request_id: str
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None = None


class EngineCore:
    """schedule -> execute_model -> update_from_output, once for each ``step()``."""

    def __init__(self, model, config: EngineConfig | None = None, eos_token_id: int | None = None,
                 kv_cache_manager_cls=KVCacheManager, scheduler_cls=Scheduler):
        self.config = cfg = config or EngineConfig()
        self.eos_token_id = eos_token_id
        self.kv_cache_manager = kv_cache_manager_cls(cfg.num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.scheduler = scheduler_cls(self.kv_cache_manager, cfg.max_num_batched_tokens, cfg.max_num_seqs,
                                   cfg.long_prefill_token_threshold, cfg.enable_chunked_prefill,
                                   cfg.static_batching)
        self.model_runner = ModelRunner(model, cfg.num_blocks, cfg.block_size)
        self.stats: list[StepStats] = []
        self._next_id = 0

    def add_request(self, prompt_token_ids, sampling_params: SamplingParams | None = None,
                    request_id: str | None = None, cache_salt: str | None = None) -> Request:
        if request_id is None:
            request_id, self._next_id = str(self._next_id), self._next_id + 1
        req = Request(request_id, list(prompt_token_ids), sampling_params or SamplingParams(),
                      eos_token_id=self.eos_token_id, block_size=self.config.block_size, cache_salt=cache_salt)
        max_blocks = -(-(req.num_tokens + req.sampling_params.max_tokens) // self.config.block_size)
        if max_blocks > self.config.num_blocks:
            raise ValueError(f"request {request_id} needs {max_blocks} blocks, the cache has {self.config.num_blocks}")
        self.scheduler.add_request(req)
        return req

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests()

    def step(self) -> list[EngineCoreOutput]:
        """One iteration: schedule, run the model, update the requests (vLLM: ``EngineCore.step``)."""
        t0 = time.perf_counter()
        out = self.scheduler.schedule()
        n_decode = self.count_decode_tokens(out)
        sampled = self.model_runner.execute_model(out, self.kv_cache_manager.get_block_ids)
        finished = self.scheduler.update_from_output(out, sampled)
        return self.finish_step(out, sampled, finished, n_decode, t0)

    # ------------------------------------------------------------------ helpers of step()
    def count_decode_tokens(self, out) -> int:
        """Scheduled tokens that are not prompt tokens. Call it BEFORE ``update_from_output``."""
        reqs = self.scheduler.requests
        return sum(n for rid, n in out.num_scheduled_tokens.items()
                   if reqs[rid].num_computed_tokens >= reqs[rid].num_prompt_tokens)

    def finish_step(self, out, sampled: dict[str, int], finished, n_decode: int, t0: float) -> list[EngineCoreOutput]:
        """Free the sampler state of finished requests, record the step statistics, make the outputs."""
        sched = self.scheduler
        for req in finished:
            self.model_runner.sampler.free(req.request_id)
        self.stats.append(StepStats(out.total_num_scheduled_tokens, out.total_num_scheduled_tokens - n_decode,
                                    n_decode, len(sched.running), len(sched.waiting),
                                    self.kv_cache_manager.usage(), time.perf_counter() - t0))
        done = {r.request_id for r in finished}
        return [EngineCoreOutput(rid, [tok], rid in done, sched.requests[rid].status.name if rid in done else None)
                for rid, tok in sampled.items()]


class LLM:
    """The offline API: ``LLM(model).generate(prompts, params)`` runs the engine until all requests finish."""

    def __init__(self, model, config: EngineConfig | None = None, eos_token_id: int | None = None,
                 engine_cls=None, **engine_kw):
        self.engine = (engine_cls or EngineCore)(model, config, eos_token_id, **engine_kw)

    def generate(self, prompts: list[list[int]], sampling_params: SamplingParams | list[SamplingParams] | None = None,
                 cache_salts: list[str | None] | None = None) -> list[Request]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params or SamplingParams()] * len(prompts)
        salts = cache_salts or [None] * len(prompts)
        reqs = [self.engine.add_request(p, sp, cache_salt=s) for p, sp, s in zip(prompts, sampling_params, salts)]
        while self.engine.has_unfinished_requests():
            self.engine.step()
        return reqs


class EngineCoreProc:
    """The busy loop of vLLM's engine core process, with Python queues as the sockets.

    An input thread would decode ZMQ messages into ``input_queue``. Here the
    caller puts ``("ADD", (prompt_ids, params, request_id))`` or
    ``("SHUTDOWN", None)`` into the queue. Outputs go to ``output_queue``.
    """

    def __init__(self, engine: EngineCore):
        self.engine = engine
        self.input_queue: queue.Queue = queue.Queue()
        self.output_queue: queue.Queue = queue.Queue()
        self._running = True

    def _handle(self, kind, payload):
        if kind == "ADD":
            ids, params, rid = payload
            self.engine.add_request(ids, params, rid)
        elif kind == "SHUTDOWN":
            self._running = False

    def _process_input_queue(self):
        """Block while there is no work. Then take all messages that are waiting, without a block."""
        if not self.engine.has_unfinished_requests():
            self._handle(*self.input_queue.get())
        while not self.input_queue.empty():
            self._handle(*self.input_queue.get_nowait())

    def run_busy_loop(self):
        while self._running:
            self._process_input_queue()                 # 1) poll the input queue
            if self.engine.has_unfinished_requests():   # 2) step the engine, send the outputs
                for o in self.engine.step():
                    self.output_queue.put(o)

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run_busy_loop, daemon=True)
        t.start()
        return t


# ----------------------------------------------------------------------------- baselines
@torch.no_grad()
def naive_generate(model, prompt_ids: list[int], max_tokens: int, eos_token_id: int | None = None) -> list[int]:
    """Greedy generation of ONE request with a contiguous cache (one block of the full length)."""
    from .model_runner import ModelRunner as _MR
    from .scheduler import SchedulerOutput

    bs = len(prompt_ids) + max_tokens
    runner = _MR(model, num_blocks=1, block_size=bs)
    req = Request("naive", prompt_ids, SamplingParams(max_tokens=max_tokens), eos_token_id=eos_token_id, block_size=bs)
    while not req.is_finished:
        n = req.num_tokens - req.num_computed_tokens
        out = SchedulerOutput({req.request_id: n}, [req])
        tok = runner.execute_model(out, lambda rid: [0])[req.request_id]
        req.num_computed_tokens += n
        req.append_output_token(tok)
        req.check_stop()
    return req.output_token_ids
