"""The engine core in its own process, behind ZMQ sockets (vLLM V1's process layout).

vLLM: the front end (``AsyncLLM`` in ``vllm/v1/engine/async_llm.py``) sends
requests through an ``AsyncMPClient`` (``vllm/v1/engine/core_client.py``) to the
engine core process (``EngineCoreProc`` in ``vllm/v1/engine/core.py``). There,
an input thread reads the socket, the main thread runs the busy loop, and an
output thread writes the results back. vLLM encodes the messages with msgpack.
This file uses pickle, because both ends are this repository.

The sockets use the ``ipc://`` transport (a socket file on the local disk), so
nothing listens on a network port.
"""

from __future__ import annotations

import pickle
import threading
import uuid
from pathlib import Path

import zmq

from .engine import EngineConfig, EngineCore, EngineCoreProc


def ipc_addresses(folder: Path) -> tuple[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:8]
    return f"ipc://{folder}/mv-in-{tag}", f"ipc://{folder}/mv-out-{tag}"


def run_engine_core(
    input_addr: str,
    output_addr: str,
    model_factory,
    config: EngineConfig,
    eos_token_id=None,
):
    """The target of the engine core process. ``model_factory()`` builds the model inside the process."""
    import torch

    torch.set_num_threads(1)
    engine = EngineCore(model_factory(), config, eos_token_id)
    proc = EngineCoreProc(engine)
    context = zmq.Context()
    input_socket = context.socket(zmq.PULL)
    input_socket.connect(input_addr)
    output_socket = context.socket(zmq.PUSH)
    output_socket.connect(output_addr)

    def input_thread():  # vLLM: EngineCoreProc.process_input_sockets
        while True:
            kind, payload = pickle.loads(input_socket.recv())
            proc.input_queue.put((kind, payload))
            if kind == "SHUTDOWN":
                return

    def output_thread():  # vLLM: EngineCoreProc.process_output_sockets
        while True:
            item = proc.output_queue.get()
            output_socket.send(pickle.dumps(item))
            if item is None:
                return

    threads = [
        threading.Thread(target=input_thread, daemon=True),
        threading.Thread(target=output_thread, daemon=True),
    ]
    for thread in threads:
        thread.start()
    output_socket.send(pickle.dumps("READY"))
    proc.run_busy_loop()  # the main thread: schedule, execute, update
    proc.output_queue.put(None)  # tell the output thread to stop
    threads[1].join(timeout=5)
    input_socket.close(0)
    output_socket.close(linger=1000)
    context.term()


class EngineCoreClient:
    """The front-end side: start the engine core process, send requests, collect outputs.

    In vLLM, the API server process tokenizes the prompt, then this client sends an
    ``EngineCoreRequest``. A background task reads the outputs and routes them to the
    waiting HTTP handlers. ``generate`` here blocks until all requests finish.
    """

    def __init__(
        self,
        model_factory,
        config: EngineConfig,
        folder: Path,
        eos_token_id=None,
        timeout_s: float = 120,
    ):
        import multiprocessing as mp

        self.input_addr, self.output_addr = ipc_addresses(folder)
        self.ctx = zmq.Context()
        self.push = self.ctx.socket(zmq.PUSH)
        self.push.bind(self.input_addr)
        self.pull = self.ctx.socket(zmq.PULL)
        self.pull.bind(self.output_addr)
        self.pull.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self.proc = mp.get_context("spawn").Process(
            target=run_engine_core,
            args=(
                self.input_addr,
                self.output_addr,
                model_factory,
                config,
                eos_token_id,
            ),
            daemon=True,
        )
        self.proc.start()
        assert (
            pickle.loads(self.pull.recv()) == "READY"
        ), "the engine core process did not start"

    def add_request(self, request_id: str, prompt_ids: list[int], params) -> None:
        self.push.send(pickle.dumps(("ADD", (prompt_ids, params, request_id))))

    def generate(self, prompts: dict[str, list[int]], params) -> dict[str, list[int]]:
        for request_id, prompt_ids in prompts.items():
            self.add_request(request_id, prompt_ids, params)
        tokens = {request_id: [] for request_id in prompts}
        pending = set(prompts)
        while pending:
            output = pickle.loads(self.pull.recv())
            tokens[output.request_id] += output.new_token_ids
            if output.finished:
                pending.discard(output.request_id)
        return tokens

    def shutdown(self) -> None:
        self.push.send(pickle.dumps(("SHUTDOWN", None)))
        try:
            while pickle.loads(self.pull.recv()) is not None:
                pass
        except zmq.Again:
            pass
        self.proc.join(timeout=10)
        if self.proc.is_alive():
            self.proc.terminate()
        self.push.close(0)
        self.pull.close(0)
        self.ctx.term()
        for address in (self.input_addr, self.output_addr):
            Path(address.removeprefix("ipc://")).unlink(missing_ok=True)
