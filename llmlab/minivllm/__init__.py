"""mini-vLLM (notebook 16): the core of vLLM V1 in plain PyTorch.

| File | Part | vLLM V1 file |
|---|---|---|
| ``request.py`` | ``Request``, ``SamplingParams``, block hashes | ``vllm/v1/request.py``, ``vllm/v1/core/kv_cache_utils.py`` |
| ``kv_cache_manager.py`` | ``BlockPool``, ``KVCacheManager`` | ``vllm/v1/core/block_pool.py``, ``vllm/v1/core/kv_cache_manager.py`` |
| ``scheduler.py`` | ``Scheduler`` with a token budget | ``vllm/v1/core/sched/scheduler.py`` |
| ``model.py`` | ``MiniLlama``, ``paged_attention`` | ``vllm/model_executor/models/llama.py``, ``vllm/v1/attention/backends/flash_attn.py`` |
| ``model_runner.py`` | ``ModelRunner``, ``prepare_inputs`` | ``vllm/v1/worker/gpu/model_runner.py`` |
| ``sampler.py`` | ``Sampler`` | ``vllm/v1/worker/gpu/sample/sampler.py`` |
| ``engine.py`` | ``EngineCore``, ``EngineCoreProc``, ``LLM`` | ``vllm/v1/engine/core.py``, ``vllm/entrypoints/llm.py`` |
| ``zmq_server.py`` | the engine core in its own process | ``vllm/v1/engine/core_client.py`` |

Notebook 18 extends ``KVCacheManager`` with a CPU tier.
"""

from .engine import (
    LLM,
    EngineConfig,
    EngineCore,
    EngineCoreOutput,
    EngineCoreProc,
    naive_generate,
)
from .kv_cache_manager import BlockPool, KVCacheBlock, KVCacheManager
from .model import (
    AttentionMetadata,
    MiniLlama,
    ModelConfig,
    logits_contiguous,
    make_tiny_model,
    paged_attention,
    tiny_config,
    write_to_kv_cache,
)
from .model_runner import (
    ModelInput,
    ModelRunner,
    pack_model_input,
    prepare_inputs,
    slot_mapping_for,
)
from .request import (
    NONE_HASH,
    Request,
    RequestStatus,
    SamplingParams,
    hash_block_tokens,
    hash_request_blocks,
)
from .sampler import Sampler, apply_top_k_top_p
from .scheduler import Scheduler, SchedulerOutput

__all__ = [
    "LLM",
    "EngineConfig",
    "EngineCore",
    "EngineCoreOutput",
    "EngineCoreProc",
    "naive_generate",
    "BlockPool",
    "KVCacheBlock",
    "KVCacheManager",
    "AttentionMetadata",
    "MiniLlama",
    "ModelConfig",
    "logits_contiguous",
    "write_to_kv_cache",
    "make_tiny_model",
    "paged_attention",
    "tiny_config",
    "ModelInput",
    "ModelRunner",
    "pack_model_input",
    "prepare_inputs",
    "slot_mapping_for",
    "NONE_HASH",
    "Request",
    "RequestStatus",
    "SamplingParams",
    "hash_block_tokens",
    "hash_request_blocks",
    "Sampler",
    "apply_top_k_top_p",
    "Scheduler",
    "SchedulerOutput",
]
