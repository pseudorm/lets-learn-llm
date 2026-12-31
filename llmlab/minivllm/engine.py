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

import math
import queue
import threading
import time
from dataclasses import dataclass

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

    def __init__(
        self,
        model,
        config: EngineConfig | None = None,
        eos_token_id: int | None = None,
        kv_cache_manager_cls=KVCacheManager,
        scheduler_cls=Scheduler,
    ):
        cfg = config or EngineConfig()
        self.config = cfg
        self.eos_token_id = eos_token_id
        self.kv_cache_manager = kv_cache_manager_cls(
            cfg.num_blocks, cfg.block_size, cfg.enable_prefix_caching
        )
        self.scheduler = scheduler_cls(
            self.kv_cache_manager,
            cfg.max_num_batched_tokens,
            cfg.max_num_seqs,
            cfg.long_prefill_token_threshold,
            cfg.enable_chunked_prefill,
            cfg.static_batching,
        )
        self.model_runner = ModelRunner(model, cfg.num_blocks, cfg.block_size)
        self.stats: list[StepStats] = []
        self._next_id = 0

    def add_request(
        self,
        prompt_token_ids,
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        cache_salt: str | None = None,
    ) -> Request:
        if request_id is None:
            request_id = str(self._next_id)
            self._next_id += 1
        req = Request(
            request_id,
            list(prompt_token_ids),
            sampling_params or SamplingParams(),
            eos_token_id=self.eos_token_id,
            block_size=self.config.block_size,
            cache_salt=cache_salt,
        )
        # A request that cannot fit even alone in the cache would wait forever.
        max_length = req.num_tokens + req.sampling_params.max_tokens
        max_blocks = math.ceil(max_length / self.config.block_size)
        if max_blocks > self.config.num_blocks:
            raise ValueError(
                f"request {request_id} needs {max_blocks} blocks, the cache has {self.config.num_blocks}"
            )
        self.scheduler.add_request(req)
        return req

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished_requests()

    def step(self) -> list[EngineCoreOutput]:
        """One iteration: schedule, run the model, update the requests (vLLM: ``EngineCore.step``)."""
        start_time = time.perf_counter()
        plan = self.scheduler.schedule()
        num_decode = self.count_decode_tokens(plan)  # before the update changes it
        sampled = self.model_runner.execute_model(
            plan, self.kv_cache_manager.get_block_ids
        )
        finished = self.scheduler.update_from_output(plan, sampled)
        return self.finish_step(plan, sampled, finished, num_decode, start_time)

    # ------------------------------------------------------------------ helpers of step()
    def count_decode_tokens(self, out) -> int:
        """Scheduled tokens that are not prompt tokens. Call it BEFORE ``update_from_output``."""
        requests = self.scheduler.requests
        num_decode = 0
        for request_id, num_new in out.num_scheduled_tokens.items():
            request = requests[request_id]
            if request.num_computed_tokens >= request.num_prompt_tokens:
                num_decode += num_new
        return num_decode

    def finish_step(
        self, out, sampled: dict[str, int], finished, n_decode: int, t0: float
    ) -> list[EngineCoreOutput]:
        """Free the sampler state of finished requests, record the step statistics, make the outputs."""
        scheduler = self.scheduler
        for req in finished:
            self.model_runner.sampler.free(req.request_id)
        num_tokens = out.total_num_scheduled_tokens
        self.stats.append(
            StepStats(
                num_tokens=num_tokens,
                num_prefill_tokens=num_tokens - n_decode,
                num_decode_tokens=n_decode,
                num_running=len(scheduler.running),
                num_waiting=len(scheduler.waiting),
                kv_usage=self.kv_cache_manager.usage(),
                seconds=time.perf_counter() - t0,
            )
        )
        finished_ids = {req.request_id for req in finished}
        outputs = []
        for request_id, token in sampled.items():
            is_finished = request_id in finished_ids
            finish_reason = (
                scheduler.requests[request_id].status.name if is_finished else None
            )
            outputs.append(
                EngineCoreOutput(request_id, [token], is_finished, finish_reason)
            )
        return outputs


class LLM:
    """The offline API: ``LLM(model).generate(prompts, params)`` runs the engine until all requests finish."""

    def __init__(
        self,
        model,
        config: EngineConfig | None = None,
        eos_token_id: int | None = None,
        engine_cls=None,
        **engine_kw,
    ):
        self.engine = (engine_cls or EngineCore)(
            model, config, eos_token_id, **engine_kw
        )

    def generate(
        self,
        prompts: list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
        cache_salts: list[str | None] | None = None,
    ) -> list[Request]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params or SamplingParams()] * len(prompts)
        salts = cache_salts or [None] * len(prompts)
        requests = [
            self.engine.add_request(prompt, params, cache_salt=salt)
            for prompt, params, salt in zip(prompts, sampling_params, salts)
        ]
        while self.engine.has_unfinished_requests():
            self.engine.step()
        return requests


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
            prompt_ids, params, request_id = payload
            self.engine.add_request(prompt_ids, params, request_id)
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
            # 1) Poll the input queue.
            self._process_input_queue()
            # 2) Step the engine core and send the outputs.
            if self.engine.has_unfinished_requests():
                for output in self.engine.step():
                    self.output_queue.put(output)

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self.run_busy_loop, daemon=True)
        thread.start()
        return thread


# ----------------------------------------------------------------------------- baselines
@torch.no_grad()
def naive_generate(
    model, prompt_ids: list[int], max_tokens: int, eos_token_id: int | None = None
) -> list[int]:
    """Greedy generation of ONE request with a contiguous cache (one block of the full length)."""
    from .scheduler import SchedulerOutput

    # One block that holds the full request: block 0 is the only block.
    full_length = len(prompt_ids) + max_tokens
    runner = ModelRunner(model, num_blocks=1, block_size=full_length)
    req = Request(
        "naive",
        prompt_ids,
        SamplingParams(max_tokens=max_tokens),
        eos_token_id=eos_token_id,
        block_size=full_length,
    )
    while not req.is_finished:
        num_new = req.num_tokens - req.num_computed_tokens
        plan = SchedulerOutput({req.request_id: num_new}, [req])
        sampled = runner.execute_model(plan, lambda request_id: [0])
        req.num_computed_tokens += num_new
        req.append_output_token(sampled[req.request_id])
        req.check_stop()
    return req.output_token_ids
