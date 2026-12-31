# Contract for notebook agents

Each agent writes ONE notebook. Many agents work at the same time. Obey these rules.

## Rules for files
- Work only inside this repository. Do not read, run, or write outside it. Use only `.venv/bin/python`. No global python3, pip, or pdftotext.
- You own only: `src/NN_name.nb` (your notebook) and `llmlab/<your module>.py` (the module named in your task). Create other new files only under `llmlab/` with a name that starts with your module name, or under `data/` for downloads.
- Do NOT edit: `scripts/*`, `PLAN.md`, `README.md`, `NOTATION.md`, `requirements.txt`, `pyproject.toml`, the `src/*.nb` of other notebooks, or `llmlab/*.py` modules owned by other agents, or `notebooks/transformer_exercises.ipynb`. If you need a change there, say so in your report.
- New packages: if you need one that is not installed, install it with `VIRTUAL_ENV=$PWD/.venv UV_CACHE_DIR=$PWD/.uv-cache uv pip install <pkg>` and LIST it in your report (the lead adds it to requirements.txt). Do not install CUDA builds of torch. GPU-only packages (vllm, flash-attn, triton on macOS, neuronx) must NOT be installed: put their cells in `%% code gpu` cells.
- Do not use git. The lead commits.

## Dependencies on other notebooks
- Other notebooks are written at the same time. Do not wait for them, and do not import from modules that do not exist yet.
- These `llmlab` modules exist and are stable. You can import them:
  - `llmlab.env`: `setup(seed)`, `passed(name)`, `get_device()`, `set_cache_dirs()`, `repo_root()`
  - `llmlab.data`: `download(url, name)`, `tiny_shakespeare()`
  - `llmlab.transformer`: `PositionalEncoding, scaled_dot_product_attention, MultiHeadAttention, FeedForward, TransformerBlock, TinyTransformer, generate`
  - `llmlab.tokenizer`: byte-level BPE (read the file for the API)
  - `llmlab.gpt`: a small modern GPT (`GPTConfig`, `GPT`) and a helper to train one on Tiny Shakespeare. Read the file.
  - `llmlab.eval`: small evaluation helpers (`perplexity`, `bits_per_byte`, `loglik_choice`, `bootstrap_ci`). Read the file.
  - `llmlab.hf`: `load_small_lm(name)` loads a small Hugging Face model and tokenizer into `data/hf`. Read the file.
- If your notebook needs code from an earlier notebook that is not in these modules (for example the mini-vLLM of notebook 16 for notebook 18), write the small part that you need in your own module, and note in your report that it duplicates the other notebook.

## Format and quality (copy notebook 00 and 01)
- Obey `.agents/EXERCISE_STYLE.md`: TODO lines are a specification, hints explain why, names are full words, and the code passes `scripts/lint.sh`.
- Read `scripts/build_notebooks.py` (the `.nb` format), `src/00_math_primer.nb`, and `src/01_transformer.nb` BEFORE you write. Copy their structure and depth: setup cell with `from llmlab.env import passed, setup; device = setup(seed=0)`, exercise → check → hints, 📐 Notation, 🧭 Why this design? (paper + section), 🧮 Deep dive in `<details>`, 🔬 Test the claim with real measured numbers.
- 4 to 8 exercises. Each check cell must really test the learner's code (compare with a library reference where one exists) and call `passed(...)`. Exercise ids like `1`, `2a`, `2b` are fine.
- Exercise stubs must be valid Python. The build script checks this.
- CPU budget: the whole solution notebook must run on CPU in under about 5 minutes. Use tiny models and data. For "train a model" experiments use few steps and say so.
- Hardware cells: a cell that needs a GPU, Trainium, multiple nodes, vllm, or a big download goes in `%% code gpu`. Each such cell is skipped on CPU. Every important idea must ALSO have a CPU-runnable version (a simulation, an interpreter mode, a tiny model, gloo processes, or a cost model), so the CPU run still teaches it. GPU cells must be correct code that you believe runs on an NVIDIA L40 (48 GB, sm_89, 1 GPU per node, up to 2 nodes) or on trn2.48xlarge; say in a comment what they need.
- Hugging Face downloads: only small models (≤ 1B parameters, prefer ≤ 500M: `HuggingFaceTB/SmolLM2-135M`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-0.5B-Instruct`, `gpt2`). Use `llmlab.hf.load_small_lm`. Datasets: small samples only (use `datasets` streaming, or `split="test[:200]"`). Everything caches in `data/` automatically through `setup()`.
- Facts: do not invent numbers, paper sections, flag names, or API names. If you are not sure, say less, or check: you can use WebSearch/WebFetch for papers and docs, and download PDFs to `data/papers/` and read them with `pypdf`. For fast-moving topics (2025–2026 methods, vLLM flags, Neuron APIs), search first. Quote only text that you verified. In your report, list each claim that you could not verify.
- Writing style: Simplified Technical English, pragmatic mode. Descriptive sentences ≤ 25 words, instructions ≤ 20 words, active voice, no should/may/might/could/would (use must/can), no semicolons in prose, no contractions, conditions before commands, no e.g./i.e./etc. Keep code, identifiers, and quotes unchanged.

## Test
- Run `scripts/run_all.sh NN` from the repo root (NN = your two-digit number). It builds `solutions/` and `notebooks/` and runs the solution on CPU. Fix all failures.
- Several agents run notebooks at the same time, so the machine is busy: timings are slower than usual. Do not tune to timings.
- Make sure each exercise stub raises NotImplementedError in `notebooks/NN_*.ipynb`.
- Read the outputs in `solutions/NN_*.ipynb`. Each printed number must support the claim that the text makes. If not, fix the text or the experiment, never the numbers.

## Report (keep it under 400 words)
Sections, exercises, runtime, each 🔬 experiment with its measured result, GPU cells and what they need, packages installed, claims not verified, and anything that the lead must change in shared files.

## Machine sharing (important)
About 25 agents share one laptop. When you run your notebook, limit threads:
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 scripts/run_all.sh NN`. Do not put `torch.set_num_threads` in the notebook itself. The lead runs the final version with all cores.
Use the smallest model that shows the idea. Do not load more than one Hugging Face model larger than 200M parameters at the same time. Free memory (`del model`) when you are done with a model.

## Cell tags
- `%% code gpu`: needs a GPU or Trainium. Skipped on CPU.
- `%% code linux`: needs Linux on CPU (Triton interpreter with TRITON_INTERPRET=1, NKI simulator). Skipped on macOS. `scripts/docker_test.sh NN` runs them in a Linux container that has torch (CPU) and triton. Test these cells there.

## Modules owned by the lead (read, do not edit)
`llmlab/env.py`, `llmlab/data.py`, `llmlab/transformer.py`, `llmlab/gpt.py`, `llmlab/eval.py`, `llmlab/hf.py`. `llmlab/tokenizer.py` belongs to notebook 02.

## Run your tests on the EKS cluster, not on the laptop (added 11:05)
The laptop is overloaded. When the cluster runner is ready (the lead creates it), run your notebook there:

    .venv/bin/python scripts/k8s_test.py run cpu NN --jobs 1

- It copies the repository into a pod with 28 vCPUs, runs `scripts/run_all.sh NN` there, prints ✅/❌, and copies `solutions/NN_*.ipynb` back if it passed. The full log is in `.cache/k8s-cpu-*.log`.
- If you see a lot of `+ kubectl ...` lines, that is normal. Do not run `up` or `down`: the lead owns the pods.
- If the command fails with a kubectl or AWS error (not a notebook error), fall back to the laptop: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 scripts/run_all.sh NN`.
- Quick experiments while you write (small scripts in `data/NN_scratch/`) can still run on the laptop, but keep them short and use 2 threads.
- GPU: `.venv/bin/python scripts/k8s_test.py run gpu NN --jobs 1` runs your `%% code gpu` cells on a real L40S. The executed notebook goes to `.cache/gpu-solutions/` (read its outputs there) (g6e.2xlarge: 1 GPU with 48 GB, 8 vCPU, 64 GB RAM). Use it once, near the end, to make sure that your GPU cells run. The GPU runner is shared, so do not run it more than twice.

## Hardware facts (from the cluster, verified)
The GPU nodes in the cluster are g6e.2xlarge with NVIDIA L40S (Ada, sm_89, 48 GB GDDR6, PCIe). PLAN.md now says "L40S". Use "L40S". The L40S has FP8 Tensor Cores and no NVLink. Network (aws ec2 describe-instance-types): g6e.2xlarge has a 5 Gbps baseline, bursts to 20 Gbps, no EFA. g6e.12xlarge has 4 L40S, 100 Gbps, EFA.
