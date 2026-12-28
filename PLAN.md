# Learn LLMs: From a Transformer to a Frontier Model — Plan

Status: **draft for review**. Writing has not started.

## 1. Goal

This series teaches how modern LLMs are built, trained, evaluated, served, and changed after training. It starts from a small Transformer and ends at frontier techniques from 2025–2026.

Each notebook lets you build the idea yourself, explains why the design is what it is, and proves each claim with a test that you can run.

## 2. Notebook format

Each notebook uses the format of `notebooks/transformer_exercises.ipynb`:

1. A short explanation in plain language.
2. An exercise cell with `# TODO` markers and `raise NotImplementedError`.
3. A check cell that tests your code.
4. Hint dropdowns, then a solution dropdown.

Each major idea also gets these four parts:

| Part | Content |
|---|---|
| 📐 **Notation** | Each symbol and index, with its range and its tensor shape. Example: "`pos` is the token position, 0…T−1. `i` is the index of a dimension pair, 0…d/2−1." |
| 🧭 **Why this design?** | The problem that the authors had, the alternatives that they tried or rejected, and the reason that this version won. Each one cites the paper and the section. |
| 🧮 **Deep dive** | A full derivation in a collapsible block. The main text stays short. |
| 🔬 **Test the claim** | A small experiment that shows the argument with numbers. |

Cells that need hardware that the CPU tests cannot use have this label: `🖥️ Needs GPU / Trainium — not tested on CPU`.

## 3. Environment and testing

**Target hardware:**

| Platform | Details | Effect on the series |
|---|---|---|
| NVIDIA L40S on EKS (`g6e.2xlarge`: 1 GPU, 8 vCPU, 64 GiB RAM) | 48 GB GDDR6, Ada Lovelace (sm_89), PCIe, no NVLink. 1 GPU per node. Karpenter (`<GPU_NODEPOOL>`) can start up to 10 GPUs. | FP8 Tensor Cores exist. MXFP4 and NVFP4 are Blackwell formats, so the series emulates them. With 1 GPU per node, all multi-GPU traffic goes over the network between nodes. Notebook 20 measures this. |
| AWS `trn2.48xlarge` | 16 Trainium2 chips | Notebook 13 runs the performance cells here. I will check the core count, HBM size, and NeuronLink details in the Neuron docs before I write it. |

Each notebook also has a small CPU configuration.

**Device selection:** CUDA, then Neuron (XLA), then CPU.

**Testing (CPU path only, inside this folder only):**

- All local files stay in `learn-llm-notebooks/`. This includes the virtual environment (`.venv/`), the `uv` cache, the Hugging Face cache, and downloaded data.
- A new `uv` virtual environment with the CPU build of PyTorch.
- JAX Pallas interpret mode runs on CPU directly.
- Multi-process code (collectives, tensor parallel) runs on the `gloo` backend on CPU.
- Triton interpreter mode and the NKI simulator need Linux. A Docker container runs them (approved). Docker stores its images in the Docker Desktop VM, outside this folder. The container mounts only this folder. The Neuron packages are x86_64 only, so the NKI container uses `--platform linux/amd64` (emulated on Apple silicon). The Triton container runs natively on `linux/arm64`.
- `scripts/run_all.sh` runs all solution notebooks. You can run it on your GPU and Trainium machines to test the hardware cells.

**Repository layout:**

```
learn-llm-notebooks/
  PLAN.md
  requirements.txt            # base. Extras: requirements-gpu.txt, requirements-neuron.txt
  llmlab/                     # reference implementations that later notebooks import
  solutions/NN_name.ipynb     # source of truth, all cells filled in
  notebooks/NN_name.ipynb     # exercise versions, made from solutions by a script
  scripts/make_exercises.py   # replaces marked solution regions with TODO stubs
  scripts/run_all.sh
  data/                       # download cache, in .gitignore
```

Because of the `llmlab/` package, you can start any notebook without the earlier ones. For example, notebook 18 imports the reference mini-vLLM from notebook 16.

The script makes the exercise versions from the solutions. As a result, the two versions cannot become different.

Your filled-in copy `notebooks/transformer_exercises.ipynb` stays unchanged.

## 4. The series (27 notebooks)

| Part | # | Notebook | Hardware |
|---|---|---|---|
| **A. Foundations** | 00 | Math and notation primer | CPU |
| | 01 | Transformer from scratch (revised) | CPU |
| | 02 | Tokenization: byte-level BPE from scratch | CPU |
| | 03 | Train a small GPT | 1 GPU |
| | 04 🆕 | **Evaluate and benchmark an LLM** | 1 GPU |
| | 05 | Pretraining data: from Common Crawl to a quality dataset | 1 GPU |
| **B. Architecture** | 06 | The modern block (Llama-style and later) | 1 GPU |
| | 07 | Mixture of Experts | 1 GPU |
| | 08 | Long-context attention: compress and sparsify the KV cache (MLA, CSA, HCA) | 1 GPU |
| | 09 | Beyond softmax attention: linear attention, SSMs, hybrids | 1 GPU |
| | 10 | Beyond next-token prediction: MTP, diffusion LMs, LLM-JEPA | 1 GPU |
| **C. Hardware** | 11 | How accelerators run a model | 1 GPU |
| | 12 | GPU kernels: CUDA, Triton, FlashAttention | 1 NVIDIA GPU |
| | 13 | Trainium in depth: NKI | Trainium |
| | 14 | TPU and AMD compared | CPU (interpret mode) |
| **D. Scale** | 15 | Scaling laws and distributed training | 2+ GPUs |
| **E. Inference** | 16 | How vLLM works: build a mini-vLLM | 1 GPU |
| | 17 | Sampling and quantization | 1 GPU |
| | 18 🆕 | **Memory footprint: offloading and KV cache tiering** | 1 GPU |
| | 19 | Speculative decoding: from the proof to DFlash | 1 GPU |
| | 20 | Multi-GPU and multi-node serving with `vllm serve` | 2+ GPUs |
| **F. Post-training** | 21 | SFT and LoRA | 1 GPU |
| | 22 | Preference alignment: reward models and DPO | 1 GPU |
| | 23 | Reasoning with RL: GRPO | 1 GPU |
| **G. Inside the model** 🆕 | 24 | Interpretability: logit lens, induction heads, probes, SAEs, steering | 1 GPU |
| | 25 | **Refusal directions and abliteration** | 1 GPU |
| **H. Capstone** | 26 | Pretrain → evaluate → SFT → GRPO → quantize → serve → evaluate again | 1+ GPU |

The notebooks are in this order for a reason:

- The evaluation notebook (04) comes before the data notebook (05), because you check data quality with evaluations.
- Interpretability (24) comes before abliteration (25), because abliteration is an interpretability method.

## 5. Notebook details

### Part A — Foundations

**00 — Math and notation primer**
- Vectors, dot product, cosine similarity, and the shape rules for matrix multiplication. Also broadcasting and `einsum`.
- Softmax and temperature. Log-sum-exp and why the stable form subtracts the max.
- Probability, entropy, cross-entropy, KL divergence, and maximum likelihood. Why the next-token loss is the negative log-likelihood.
- The chain rule, the computation graph, and autograd. You build a small `Value` class that does backpropagation.
- A one-page notation sheet that all later notebooks use.

**01 — Transformer from scratch (revised)**
- Keeps the 7 exercises and the 2 experiments of the current notebook.
- Positional encoding:
  - Defines `pos`, `i`, and `d`.
  - The wavelengths make a geometric series from 2π to 10000·2π.
  - The sin/cos pairs make `pos+k` a fixed rotation of `pos`. You prove this property in a check cell.
  - The paper compares learned and sinusoidal encodings in Table 3, row E.
  - Why the encoding is added and not concatenated.
  - A link forward to RoPE in notebook 06.
- The √d_k derivation, with a variance experiment.
- Dot-product attention compared with additive attention.
- Why multiple heads.
- The FFN as key-value memory (Geva et al.).
- Residual connections, and pre-norm compared with post-norm.
- Causal masking and teacher forcing.
- Fixes the learning-rate and layer-count difference between Exercise 6 and its solution.

**02 — Tokenization**
- Byte-level BPE from scratch: train the merges, then encode and decode. Regex pre-tokenization (the GPT-4 pattern) and special tokens.
- A comparison with `tiktoken` and Hugging Face `tokenizers`.
- Fertility (tokens per word) for different languages.
- The trade-off of vocabulary size: embedding parameters against sequence length.
- Why LLMs make errors with digits and spelling.
- A short look at tokenizer-free models (Byte Latent Transformer).

**03 — Train a small GPT**
- A data loader with token shards. The dataset is TinyStories or a sample of FineWeb-Edu.
- The AdamW derivation and the reason that its weight decay is decoupled.
- Warmup + cosine and WSD learning-rate schedules, gradient clipping, and gradient accumulation.
- Initialization with scaled residuals, and weight tying.
- bf16 autocast and `torch.compile`.
- **Muon:** orthogonalization with Newton–Schulz, compared with AdamW.
- Loss curves, perplexity, and checkpoints.

**04 🆕 — Evaluate and benchmark an LLM**

*Main idea:* a benchmark score is a measurement with an error bar. The same model on the same benchmark can get different scores from different harnesses. In this notebook you build evaluators yourself, so you know what each number means.

1. **Intrinsic metrics.** Perplexity, and bits-per-byte. Bits-per-byte does not depend on the tokenizer, so you can compare models that use different tokenizers.
2. **Task formats** (📐 notation for each scoring rule):
   - Log-likelihood multiple choice in cloze form, compared with the lettered form (MCF). The two forms rank small models differently.
   - Length normalization, per-character normalization, and PMI normalization.
   - Generative tasks: answer extraction, normalization, and exact match.
   - ✍️ Derive the unbiased **pass@k** estimator.
3. **✍️ Build four evaluators from scratch:**
   - HellaSwag (cloze).
   - ARC or MMLU (MCF).
   - GSM8K (generative, chain of thought, answer extraction).
   - HumanEval (code runs in a sandboxed subprocess, pass@k).
   - You run them on the notebook-03 model and on a small open model (Qwen3-0.6B or SmolLM2).
4. **Statistics:**
   - The standard error and the bootstrap confidence interval.
   - Paired tests when you compare two models.
   - The sample size that you need to detect a difference of 1 point.
   - The variance from different random seeds.
   - FineWeb's criteria for benchmarks that give a useful signal at small scale: the score increases with training, has little noise, and is above chance.
5. **Frameworks:** `lm-evaluation-harness`, LightEval, and Inspect.
   - ✍️ Run one benchmark in two harnesses and explain why the scores are different. Look at the prompt template, the few-shot setup, and the normalization.
6. **Pitfalls:**
   - Contamination: n-gram overlap, and the drop in score on rephrased test sets.
   - A chat template that does not match the model.
   - Benchmarks that are saturated.
   - LLM-as-judge biases (position, length, self-preference). ✍️ Check a judge against human labels.
7. **The benchmark landscape today:**
   - Knowledge: MMLU-Pro, GPQA.
   - Math: AIME, MATH-500.
   - Code: LiveCodeBench, SWE-bench.
   - Long context: RULER.
   - Instruction following: IFEval.
   - Agentic benchmarks and arenas.
   - For each one: what it measures, and if it is saturated. I will search for the current list before I write this section.
8. **Evaluate a served model** through an OpenAI-compatible endpoint (`vllm serve` with the `local-completions` backend of `lm-eval`).
   - This notebook is about the quality of the answers.
   - Notebook 20 measures speed and throughput (TTFT, ITL, goodput).

*Output:* an `llmlab.eval` module. Notebooks 05, 06, 10, 17, 21–25, and 26 use it.

**05 — Pretraining data**
- **Raw data:** real Common Crawl WARC and WET files. You label a sample of documents by hand.
- **Text extraction:** your own extraction from WARC compared with WET (the FineWeb result).
- **Heuristic filters:**
  - Language ID with fastText or GlotLID.
  - The Gopher, C4, and FineWeb rules. For each rule you measure the false positives against your labels.
- **Deduplication:**
  - Exact deduplication with hashes.
  - ✍️ MinHash + LSH from scratch, with the derivation of the S-curve and the choice of `b` and `r`.
  - Why deduplication in each dump was better than global deduplication in FineWeb.
- **Model-based filters:**
  - Perplexity filtering (CCNet).
  - A DCLM-style fastText classifier.
  - ✍️ An LLM-as-annotator classifier (FineWeb-Edu).
  - How Nemotron-CC combines classifiers to keep more data, and synthetic rephrasing.
- **Hygiene:**
  - PII redaction, toxicity and URL blocklists, and licensing.
  - ✍️ Decontamination with 13-grams against the benchmarks of notebook 04.
- **Data mixtures:** DoReMi and RegMix, and upsampling of the best data at the end of training (annealing).
- **✍️ Check the data:**
  - Train four ~30M models on raw, filtered, deduplicated, and classified data. They all use the same token budget.
  - Compare them with the `llmlab.eval` harness, with several random seeds.

### Part B — Architecture

**06 — The modern block**
- RMSNorm.
- **RoPE**, derived from the rotation property that you proved in notebook 01.
- SwiGLU, and why gating helps.
- GQA, and how much KV cache it saves.
- QK-norm, and why modern models remove the bias terms.
- **Hyper-connections / mHC**, the residual design of DeepSeek-V4.
- An ablation against the notebook-03 GPT at the same compute.

**07 — Mixture of Experts**
- A top-k router, expert capacity, and token dropping.
- The load-balancing loss and the router z-loss.
- Fine-grained and shared experts.
- **Auxiliary-loss-free balancing** with a bias term (DeepSeek-V3).
- MoE compared with a dense model that has the same number of active parameters.
- An introduction to expert parallelism, which notebook 20 uses.

**08 — Long-context attention: compress and sparsify the KV cache**
- *Main idea:* each method answers two questions. How many KV bytes does each token store? How many tokens does each query read?
- **Extend the context:** RoPE scaling with PI, NTK, and YaRN.
- **Local attention:** sliding-window attention and attention sinks.
- **✍️ Build each step of the path:**
  1. MHA.
  2. GQA.
  3. MLA (with matrix absorption).
  4. DSA (a lightning indexer that selects the top-k tokens).
  5. **CSA:** compress the KV cache, then do sparse top-k attention.
  6. **HCA:** merge about 128 tokens into one KV entry, then do dense attention.
- 🧭 Why DeepSeek-V4 alternates CSA and HCA layers, and keeps a sliding window for nearby tokens.
- 🔬 **Measure:** KV bytes per token, attention FLOPs, and the accuracy of needle-in-a-haystack retrieval for each method.

**09 — Beyond softmax attention**
- Linear attention written as an RNN.
- State-space models, with the SSD form of Mamba-2.
- Gated DeltaNet.
- The chunked parallel scan.
- Hybrid stacks, for example the 3:1 linear-to-full ratio of Qwen3.5.

**10 — Beyond next-token prediction**
- **Multi-token prediction:** DeepSeek-V3 style MTP heads.
- **Diffusion LMs:** a masked-diffusion LM (MDLM / LLaDA style), then **block diffusion** (BD3-LM). Notebook 19 builds DFlash on block diffusion.
- **LLM-JEPA:** an auxiliary loss in embedding space.
- You train all objectives on the same data and compare them with the `llmlab.eval` harness.
- 🧭 For each objective: the problem that it addresses, and an honest view of the evidence.

### Part C — Hardware

**11 — How accelerators run a model**
- The memory hierarchy, the roofline model, and arithmetic intensity.
  - ✍️ Predict which operations are memory-bound. Then test the prediction with `torch.profiler`.
- Kernel fusion and `torch.compile`.
- Number formats: FP32, BF16, FP8 (E4M3 / E5M2), and MXFP4 / NVFP4.

**12 — GPU kernels**
- One CUDA kernel through `load_inline`, to learn the thread, block, and warp model.
- **Triton kernels:**
  - Vector add.
  - Fused softmax.
  - Tiled matmul with autotuning.
  - Fused RMSNorm and RoPE.
  - ✍️ **FlashAttention forward pass:** derive the online softmax, then make sure that the output is the same as the reference.
- Concepts of the Hopper and Blackwell generations: TMA, WGMMA, warp specialization, CUTLASS / CuTe, and ThunderKittens.

**13 — Trainium in depth**
- **The NeuronCore:**
  - The Tensor, Vector, Scalar, and GpSimd engines.
  - SBUF and PSUM, and the rule of 128 partitions.
  - The DMA queues.
- **NKI kernels:**
  - Tiled matmul.
  - Fused RMSNorm.
  - A fused attention kernel.
  - These are the same kernels as in notebook 12. You compare the design, not the syntax.
- **Tools:** the Neuron compiler, `torch-neuronx`, NxD Inference, vLLM on Neuron, and `neuron-profile`.
- **How to run it:**
  - The correctness tests run in the NKI simulator.
  - The performance cells run on your Trainium instance.
- I will search for the current Trn2 / Trn3 and NKI details before I write this notebook.

**14 — TPU and AMD compared**
- **TPU:**
  - The MXU systolic array, VMEM, and why XLA needs static shapes.
  - JAX Pallas kernels: BlockSpec and the grid.
  - Sharding over the ICI mesh.
- **AMD:**
  - CDNA, 64-wide wavefronts, LDS, and ROCm.
  - The Triton kernels of notebook 12, which run almost unchanged.
- A summary table: the ideas that apply to all platforms, and the ideas that apply to one vendor only.

### Part D — Scale

**15 — Scaling laws and distributed training**
- **Compute and scaling laws:**
  - Counting FLOPs with 6ND.
  - ✍️ Fit a Chinchilla-style curve to a sweep of small models.
  - μP.
  - Data-constrained scaling: the number of epochs before repeated data stops helping.
- **Parallelism:**
  - DDP.
  - FSDP and ZeRO stages 1–3.
  - Tensor and sequence parallelism.
  - Pipeline schedules (1F1B).
  - Context parallelism.
- **Memory offload for training:**
  - **ZeRO-Offload** and **ZeRO-Infinity**, which move optimizer states and parameters to CPU RAM and NVMe.
  - Activation checkpointing.
- The CPU path uses `gloo` with several processes.

### Part E — Inference

**16 — How vLLM works: build a mini-vLLM**
- **✍️ Build the parts of vLLM V1:**
  - An `EngineCore` busy loop.
  - A `Scheduler` with a token budget for each step. It mixes prefill and decode requests and splits long prompts (chunked prefill).
  - A `KVCacheManager` with 16-token blocks and prefix caching by hashes.
  - A `ModelRunner` that flattens the batch and does paged attention through block tables.
  - A sampler.
- 🔬 **Test it:**
  - The output is the same as naive generation.
  - The throughput is higher than with static batching.
- **Map to the real code:** a table that maps each part to its vLLM source file, for example `vllm/v1/core/sched/scheduler.py`.
- **The path of one request:** API server → ZMQ → EngineCore → GPU, and back.

**17 — Sampling and quantization**
- **Sampling:**
  - Greedy, top-k, top-p, and min-p sampling.
  - Repetition penalties.
  - Structured output with constrained decoding by a grammar.
- **Quantization:**
  - INT8 and INT4 group-wise quantization, from scratch.
  - GPTQ and AWQ.
  - FP8 and NVFP4.
  - Outlier features, and why they make quantization difficult.
  - **KV cache quantization**, which notebook 18 uses.
- You measure the loss of quality with the `llmlab.eval` harness.

**18 🆕 — Memory footprint: offloading and KV cache tiering**

*Main idea:* GPU memory is small and fast. CPU RAM and NVMe are large and slow. Offloading is worth it when the transfer time is smaller than the time to compute the data again, or when the alternative is to not run at all.

1. **✍️ Memory budget calculator.** It calculates the bytes for:
   - Weights.
   - KV cache, with the bytes per token for each attention type of notebook 08.
   - Activations.
   - CUDA graphs and fragmentation.
   - Example question: "How many concurrent 32k-token requests fit on one GPU?"
2. **Weight offloading:**
   - Accelerate `device_map`.
   - ✍️ Layer streaming with pinned memory: the next layer copies on a separate CUDA stream while the current layer computes.
   - The FlexGen scheduling policy.
   - 🧮 A bound on tokens/s from the PCIe or NVLink-C2C bandwidth.
3. **KV cache tiering:**
   - The tiers are GPU HBM → CPU DRAM → local NVMe → remote or shared storage.
   - ✍️ Add a CPU tier to the `KVCacheManager` of notebook 16:
     - When GPU memory is full, the manager moves blocks to CPU.
     - When a prefix hits a block on CPU, the manager loads it back.
     - The copies are asynchronous.
   - Eviction policies: LRU compared with eviction that knows the prefix tree.
4. **🧮 Load or compute again?**
   - Derive the break-even point. Compare (KV bytes/token ÷ link bandwidth) with (prefill FLOPs/token ÷ GPU throughput).
   - 🔬 Show that compressed KV (MLA, HCA, quantized KV) makes offloading much less expensive.
5. **Preemption:** swap compared with recompute. This is how vLLM handles memory pressure.
6. **In vLLM and in production:**
   - vLLM's native `OffloadingConnector` and the KV-connector API.
   - LMCache (`LMCacheConnectorV1`), which shares KV cache across instances.
   - llm-d tiered prefix cache, NVIDIA Dynamo KVBM, and Mooncake.
   - 🖥️ **Lab:** measure TTFT on repeated long prompts with the CPU tier on and off.
   - I will check the current flag names in the vLLM docs before I write this lab.

**19 — Speculative decoding: from the proof to DFlash**
- ✍️ **The proof:** speculative sampling with rejection gives the same distribution as the target model. You prove it, then test it with samples.
- **Drafter types:**
  - A separate draft model.
  - Medusa heads.
  - EAGLE-3: drafts from the target model's features, with a draft tree.
  - MTP heads as the drafter.
- ✍️ A **tree attention mask** that verifies many branches in one pass.
- ✍️ **Mini-DFlash:**
  - A block-diffusion drafter that uses the target model's hidden states.
  - Compare its acceptance length and wall-clock speedup with an autoregressive drafter.
- 🧭 Why the speedup gets smaller when the batch gets larger.
- 🖥️ **Lab:** DFlash and EAGLE-3 in `vllm serve`.

**20 — Multi-GPU and multi-node serving**
- **Collectives:**
  - The α-β cost model.
  - NVLink, PCIe, and EFA.
  - ✍️ Implement ring all-reduce yourself.
- **Parallelism:**
  - ✍️ Tensor parallelism in the Megatron style.
  - Pipeline parallelism, and the bubble.
  - Expert parallelism with all-to-all (DeepEP).
  - Context parallelism (ring attention).
- **Many replicas:** data-parallel replicas with routing that knows the prefix cache.
- **Disaggregated inference: split prefill and decode** (a full section, with exercises and a lab):
  - 🧭 **Why split them.** Prefill is compute-bound and decode is bandwidth-bound. On one GPU, each phase slows the other: prefill increases the inter-token latency of the decode requests, and decode increases TTFT. DistServe (Zhong et al., 2024) and Splitwise (Patel et al., 2024) measure this interference.
  - 🧮 **Cost model.** Derive when disaggregation wins from the prefill and decode throughput, the KV bytes per token (notebook 08), the link bandwidth, and the TTFT and ITL targets. Include the ratio of prefill workers to decode workers.
  - ✍️ **Build it on CPU.** One prefill worker and one decode worker in separate processes. The prefill worker sends the KV blocks through a queue or a socket. The decode worker continues the generation. The output must be the same as normal generation.
  - ✍️ **Simulate it.** A discrete-event simulation of colocated against disaggregated serving for a request trace. Measure goodput under TTFT and ITL targets.
  - **Real systems.** vLLM disaggregated prefill with the KV-connector API, NIXL, LMCache, llm-d, NVIDIA Dynamo, and Mooncake. I will check the current names and flags in the docs before I write this part.
  - 🖥️ **Lab on 2 nodes with 1 L40S each.** Node 1 runs prefill and node 2 runs decode. The KV cache goes over the network between the nodes. Measure TTFT, ITL, and goodput against one colocated node and against 2 colocated replicas. Compare the results with the cost model.
- **Speed benchmarks:**
  - TTFT, ITL, goodput under SLOs.
  - Sweeps of the request rate with `vllm bench serve`.
- 🖥️ **Lab on 2 g6e.2xlarge nodes with 1 L40S each:**
  - Measure the bandwidth and latency of the link between the nodes with an all-reduce benchmark. These numbers are α and β of the cost model.
  - Compare 2 × TP=1 replicas with TP=2 and with PP=2 across the nodes. Each TP layer does an all-reduce over the network, so the cost model predicts that replicas and PP win. The lab measures it.
  - Serve a model that does not fit on one L40S (48 GB) with PP=2, for example a 32B model in BF16 (about 64 GB of weights).
  - The network is known (section 8): 5 Gbps baseline, no EFA on g6e.2xlarge. The lab measures it, and also covers TP=4 inside one g6e.12xlarge.

### Part F — Post-training

**21 — SFT and LoRA**
- Chat templates, and the loss mask on prompt tokens.
- The quality of instruction data: synthetic data, filters, and decontamination.
- ✍️ **LoRA from scratch:** why a low rank is enough, and why B starts at zero.
- QLoRA.

**22 — Preference alignment**
- A Bradley-Terry reward model.
- ✍️ A step-by-step **DPO** derivation from the RL objective with a KL constraint, then the implementation.
- SimPO and KTO.
- An overview of RLHF with PPO.

**23 — Reasoning with RL**
- ✍️ **GRPO** with verifiable rewards on arithmetic: the group-relative advantage and the KL penalty.
- The DAPO and Dr. GRPO fixes.
- Best-of-N and majority voting, and scaling of compute at test time.
- The DeepSeek-R1 recipe.

### Part G — Inside the model 🆕

**24 — Interpretability**
- The residual-stream view of a Transformer.
- Logit lens and tuned lens.
- ✍️ Find **induction heads** in your notebook-03 model.
- Linear probes and activation patching.
- ✍️ Train a small **sparse autoencoder**.
- **Steering vectors.** These are the base for notebook 25.

**25 — Refusal directions and abliteration**

*Main idea:* in many chat models, a single direction in the residual stream controls refusal (Arditi et al., 2024). If you remove that direction, the model stops refusing. This result shows that safety fine-tuning is shallow. It is important for anyone who releases or deploys open-weight models.

1. **✍️ Find the refusal direction:**
   - Calculate the difference of mean activations on a harmful and a harmless instruction set. Use the token positions after the instruction.
   - Choose the layer by evaluation.
2. **✍️ Inference-time intervention with hooks:**
   - Directional ablation: refusal stops.
   - Activation addition: the model refuses harmless prompts. This shows that the direction causes refusal.
3. **✍️ Weight orthogonalization (abliteration):**
   - Remove the direction from each matrix that writes to the residual stream: the embedding, the attention output projections, and the MLP down projections.
   - 🧮 Prove that this edit is the same as the hook-based ablation.
4. **Variants:**
   - Projected abliteration.
   - Norm-preserving biprojected abliteration and MPOA.
   - Multiple directions.
   - Search for the layer and the strength (the Heretic approach): minimize the refusal rate and the KL divergence together.
   - Recent comparisons say that the evidence for the improvements is still weak. The notebook tests this claim on its own models.
5. **Measure the cost:**
   - The refusal rate, measured with a classifier. You also see why matching of keywords fails.
   - The KL divergence on harmless prompts.
   - The loss of benchmark scores, with `llmlab.eval`.
   - Over-refusal, with prompts in the style of XSTest.
6. **Defenses:**
   - Refusal aliases.
   - Decoy-direction optimization.
   - Alignment that spreads refusal across more of the model.
   - ✍️ Apply one defense and run your abliteration against it again.
7. **The opposite use:** the same method can reduce over-refusal, for example with Projected Safety Pruning.

*Scope:*
- A small open instruct model, for example Qwen3-0.6B or 1.7B. It runs on CPU.
- The published prompt datasets are used only to calculate the direction and the refusal rate. A classifier scores the outputs. The notebook does not show or keep harmful completions.
- The modified weights stay in memory. The notebook does not upload them.

### Part H — Capstone

**26 — Capstone**
- Pretrain a nano model with a Llama-style or hybrid architecture on your filtered data.
- Evaluate → SFT → GRPO → quantize → serve with `vllm serve` → evaluate the endpoint.
- A model card that lists the result and the cost of each stage.

## 6. Delivery

I deliver one batch at a time. I stop for your review after each batch. Before each notebook on a frontier topic, I search for the current state of the field.

| Batch | Notebooks |
|---|---|
| 1 | 00–02 |
| 2 | 03–05 |
| 3 | 06–10 |
| 4 | 11–14 |
| 5 | 15–20 |
| 6 | 21–26 |

## 7. Decisions

1. **SCA** means **CSA** (Compressed Sparse Attention, DeepSeek-V4). Notebook 08 covers it together with HCA.
2. **GPUs:** NVIDIA L40S (`g6e.2xlarge` on the EKS cluster `<CLUSTER>`, namespace `<NAMESPACE>`), 1 GPU per node, 2 or more nodes.
5. **Test runs:** `scripts/k8s_test.py` runs the solution notebooks in a pod on the cluster. The `cpu` runner tests the CPU path. The `gpu` runner also runs the 🖥️ cells.
3. **Trainium:** `trn2.48xlarge`.
4. **Containers:** use Docker for the Linux-only CPU tests (Triton interpreter, NKI simulator).

## 8. Open questions

1. **Network between the GPU nodes** (from `aws ec2 describe-instance-types`): a `g6e.2xlarge` has a 5 Gbps baseline, bursts to 20 Gbps, and has no EFA. A `g6e.12xlarge` has 4 L40S, 100 Gbps, and EFA. The GPUs inside one g6e node have no NVLink. The notebook 20 lab measures the real numbers on 2 × `g6e.2xlarge`. An optional second lab uses one `g6e.12xlarge` for TP=4 over PCIe.

## 9. Sources found during planning

- DFlash: [paper](https://arxiv.org/abs/2602.06036), [code](https://github.com/z-lab/dflash), [vLLM Speculators docs](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/), [LMSYS: DFlash and Spec V2](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/)
- CSA and HCA: [Raschka's architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/csa-hca/), [DeepSeek-V4 review](https://andlukyane.com/blog/paper-review-deepseekv4), [NVIDIA blog](https://developer.nvidia.com/blog/build-with-deepseek-v4-using-nvidia-blackwell-and-gpu-accelerated-endpoints/)
- SeqCond Attention: [arXiv 2604.24809](https://arxiv.org/pdf/2604.24809)
- LLM-JEPA: [arXiv 2509.14252](https://arxiv.org/abs/2509.14252)
- vLLM internals: [architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/), [Anatomy of vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm), [life of a request in V1](https://www.ubicloud.com/blog/life-of-an-inference-request-vllm-v1)
- KV offloading and tiering: [vLLM KV offloading guide](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/), [LMCache](https://github.com/lmcache/lmcache), [multi-tier offloading RFC](https://github.com/vllm-project/vllm/issues/38260), [llm-d tiered prefix cache](https://llm-d.ai/docs/well-lit-paths/foundations/tiered-prefix-cache), [Dynamo native offloading](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/backends/v-llm/native-kv-offloading)
- Abliteration: [comparison of methods (2512.13655)](https://arxiv.org/pdf/2512.13655), [Heretic and ARA analysis (2611.17846)](https://arxiv.org/html/2611.17846v1), [refusal aliases defense (2608.18093)](https://arxiv.org/pdf/2608.18093), [Projected Safety Pruning (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/file/1fb591d5a6b1da9bd0d0648d122fe2a1-Paper-Conference.pdf)
- Evaluation: [eval discrepancies across harnesses (2612.11906)](https://arxiv.org/html/2612.11906v1), [HF Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
