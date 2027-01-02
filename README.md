# Learn LLMs: from a Transformer to a frontier model

This repository is a series of 27 hands-on Jupyter notebooks. The series starts with a small Transformer and ends with frontier methods from 2025 and 2026. Each notebook explains one topic, gives you exercises with `# TODO` markers, and tests your code with check cells. [`PLAN.md`](PLAN.md) is the full specification of the series.

## Notebooks

✅ means that the notebook is in this repository and that its solution passed a full CPU run on the EKS test runner (notebook 04 on macOS, because its code sandbox needs `sandbox-exec` or `unshare`). The 🖥️ cells (GPU or Trainium) and the 🐧 cells (Linux only) are counted separately. The CPU run skips the 🖥️ cells.

| # | Notebook | Exercises | 🖥️ | 🐧 | Status |
|---|---|---|---|---|---|
| **A** | **Foundations** | | | | |
| 00 | [Math and notation primer](notebooks/00_math_primer.ipynb) | 5 | – | – | ✅ |
| 01 | [Transformer from scratch](notebooks/01_transformer.ipynb) | 8 | – | – | ✅ |
| 02 | [Tokenization: byte-level BPE from scratch](notebooks/02_tokenization.ipynb) | 7 | – | – | ✅ |
| 03 | [Train a small GPT](notebooks/03_train_gpt.ipynb) | 8 | 3 | – | ✅ |
| 04 | [Evaluate and benchmark an LLM](notebooks/04_evaluate.ipynb) | 8 | 3 | – | ✅ |
| 05 | [Pretraining data: from Common Crawl to a quality dataset](notebooks/05_pretraining_data.ipynb) | 8 | 3 | – | ✅ |
| **B** | **Architecture** | | | | |
| 06 | [The modern block (Llama-style and later)](notebooks/06_modern_block.ipynb) | 8 | 2 | – | ✅ |
| 07 | [Mixture of Experts](notebooks/07_moe.ipynb) | 6 | 1 | – | ✅ |
| 08 | [Long-context attention: MLA, CSA, HCA](notebooks/08_long_context.ipynb) | 7 | 2 | – | ✅ |
| 09 | [Beyond softmax attention: linear attention, SSMs, hybrids](notebooks/09_beyond_softmax.ipynb) | 6 | 2 | – | ✅ |
| 10 | [Beyond next-token prediction: MTP, diffusion LMs, LLM-JEPA](notebooks/10_beyond_ntp.ipynb) | 5 | 1 | – | ✅ |
| **C** | **Hardware** | | | | |
| 11 | [How accelerators run a model](notebooks/11_accelerators.ipynb) | 8 | 4 | – | ✅ |
| 12 | [GPU kernels: CUDA, Triton, FlashAttention](notebooks/12_gpu_kernels.ipynb) | 9 | 4 | 11 | ✅ |
| 13 | [Trainium in depth: NKI](notebooks/13_trainium_nki.ipynb) | 6 | 4 | 7 | ✅ |
| 14 | [TPU and AMD compared](notebooks/14_tpu_amd.ipynb) | 8 | 2 | 2 | ✅ |
| **D** | **Scale** | | | | |
| 15 | [Scaling laws and distributed training](notebooks/15_scaling_distributed.ipynb) | 7 | 2 | – | ✅ |
| **E** | **Inference** | | | | |
| 16 | [How vLLM works: build a mini-vLLM](notebooks/16_mini_vllm.ipynb) | 7 | 3 | – | ✅ |
| 17 | [Sampling and quantization](notebooks/17_sampling_quant.ipynb) | 8 | 2 | – | ✅ |
| 18 | [Memory footprint: offloading and KV cache tiering](notebooks/18_memory_offload.ipynb) | 7 | 2 | – | ✅ |
| 19 | [Speculative decoding: from the proof to DFlash](notebooks/19_speculative.ipynb) | 7 | 1 | – | ✅ |
| 20 | [Multi-GPU and multi-node serving, and disaggregated prefill/decode](notebooks/20_multi_gpu_serving.ipynb) | 8 | 8 | – | ✅ |
| **F** | **Post-training** | | | | |
| 21 | [SFT and LoRA](notebooks/21_sft_lora.ipynb) | 6 | 1 | – | ✅ |
| 22 | [Preference alignment: reward models and DPO](notebooks/22_preference_alignment.ipynb) | 8 | 1 | – | ✅ |
| 23 | [Reasoning with RL: GRPO](notebooks/23_grpo.ipynb) | 7 | 1 | – | ✅ |
| **G** | **Inside the model** | | | | |
| 24 | [Interpretability: logit lens, induction heads, probes, SAEs, steering](notebooks/24_interpretability.ipynb) | 7 | 1 | – | ✅ |
| 25 | [Refusal directions and abliteration](notebooks/25_abliteration.ipynb) | 6 | – | – | ✅ |
| **H** | **Capstone** | | | | |
| 26 | [Capstone: pretrain → evaluate → SFT → GRPO → quantize → serve → evaluate again](notebooks/26_capstone.ipynb) | 6 | 1 | – | ✅ |

The 🖥️ cells are written for an NVIDIA L40S (`g6e`) or a `trn2.48xlarge`. Status of the hardware runs on 2026-12-28:

* The 🖥️ cells of notebooks 03 and 06 ran and passed on one L40S. In notebook 15, the single-GPU training benchmark ran (DDP 59 ms/step, FSDP 50 ms/step, FSDP with CPU offload 326 ms/step on an 85M-parameter GPT).
* The vLLM cells of notebooks 04 and 05 failed to start the vLLM engine on the L40S. The cause is not found yet. vLLM 0.36 itself works in the same pod.
* The other 🖥️ cells are written but have not run on hardware. To run them, use `scripts/k8s_test.py up gpu` and `run gpu NN` (see below).
* The HumanEval sandbox of notebook 04 needs `sandbox-exec` (macOS) or `unshare` (Linux). The EKS pods do not permit `unshare`, so notebook 04 runs on macOS.

## Each notebook

* ✍️ An **exercise cell** has `# TODO` comments and a `raise NotImplementedError` line. The `# TODO` comments give the specification: what the code must do, the shapes, and the limits. They do not tell you how. Replace the `raise` line with your code.
* ✅ The **check cell** after each exercise tests your code. Most checks compare your code with a library reference.
* 💡 The **Hint** dropdowns help when you are stuck. Each hint explains why an approach works, from the general idea to a common mistake. The **Solution** dropdown is the last resort.
* Each major idea has four parts: 📐 **Notation**, 🧭 **Why this design?** (with the paper and the section), 🧮 **Deep dive** (collapsed), and 🔬 **Test the claim** (an experiment with measured numbers).
* 🖥️ A **GPU or Trainium cell** needs that hardware. Each important idea also has a version that runs on a CPU.
* 🐧 A **Linux cell** needs Linux on a CPU, for the Triton interpreter or the NKI simulator.

You can start any notebook without the earlier ones. Later notebooks import the code of earlier ones from `llmlab/`.

## Layout

| Path | Content |
|---|---|
| `notebooks/` | The exercise notebooks. Open these to learn. |
| `solutions/` | The same notebooks with all solutions and the outputs of a CPU run. |
| `src/` | The source of each notebook. The build script makes both versions from it. |
| `llmlab/` | The reference code of each notebook, which later notebooks import. |
| `scripts/` | The build, test, and setup scripts. |
| `k8s/` | The pod template for the EKS test runner. |
| `docker/` | The Linux CPU image for the 🐧 cells. |
| `NOTATION.md` | The symbols that all notebooks use. |
| `PLAN.md` | The specification of the series. |

## Install (CPU)

All caches and downloads stay inside this folder.

```bash
export UV_CACHE_DIR=$PWD/.uv-cache UV_PYTHON_INSTALL_DIR=$PWD/.uv-python
uv venv .venv --python 3.12
VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements.txt
```

You do not need to install `llmlab`. The setup cell of each notebook finds the `llmlab/` folder of this repository and adds it to the import path. If you want to use `llmlab` in your own scripts outside the notebooks, install it with `VIRTUAL_ENV=$PWD/.venv uv pip install -e .`.

For notebook 13 on a Trainium host, also install `requirements-neuron.txt` with the Neuron pip index (the file shows the command).

## Install on a remote JupyterLab server (conda)

On a remote server, you can use a conda environment as the kernel, and keep the default kernel of the server as it is. `scripts/setup_conda_kernel.sh` does all the steps:

1. It finds conda. If conda is not installed, it installs Miniforge into `~/miniforge3`. This step needs no root access.
2. It creates the conda environment `llmlab` with Python 3.12.
3. It installs `torch` and `requirements.txt`. On a server with no GPU, it installs the CPU build of `torch`, which is much smaller.
4. It registers the environment as the Jupyter kernel "Python (llmlab)".
5. It makes sure that the kernel can import `torch` and `llmlab`.

Open a terminal in JupyterLab (**File → New → Terminal**). Then run these commands:

```bash
git clone https://github.com/pseudorm/lets-learn-llm.git
cd lets-learn-llm
scripts/setup_conda_kernel.sh
```

Then do these steps in JupyterLab:

1. Reload the page in the browser.
2. Open a notebook in `notebooks/` of the cloned repository.
3. Select **Kernel → Change Kernel… → Python (llmlab)**.
4. To make sure that the notebook uses the environment, run `import sys; print(sys.executable)` in a cell. The path must end in `llmlab/bin/python`.

The options of the script:

| Option | What it does |
|---|---|
| `--name NAME` | Use another name for the environment and the kernel (default: `llmlab`). |
| `--prefix PATH` | Create the environment in `PATH`, a folder for this environment only. The default is `~/work/.conda/envs/NAME` if `~/work` exists, else the `envs/` folder of conda. Use it if the server keeps a different folder when it restarts. |
| `--torch cpu`, `--torch cuda` | Select the build of `torch`. The default, `auto`, selects `cuda` if `nvidia-smi` finds a GPU. |
| `--python VERSION` | Use Python 3.10, 3.11, or 3.12 (default: 3.12). Python 3.13 and later do not work (see the next list). |
| `--kernel-prefix PATH` | Install the kernel into `PATH/share/jupyter/kernels`. |
| `--recreate` | Remove the environment, then create it again. |
| `--uninstall` | Remove the kernel and the environment. Give the same `--name`, `--prefix`, and `--kernel-prefix` as for the install. |

You can run the script again. It uses the environment that exists and updates the packages. The script and the kernel ignore the packages in `~/.local`, so that a package there does not hide the package of the environment.

**If the installation or the kernel does not work:**

* `Failed building wheel for fasttext-wheel`, with `'uint64_t' was not declared in this scope`: the environment has Python 3.13 or later. `fasttext-wheel` (notebook 05) has wheels only for Python 3.12 and earlier. Its source code does not compile with a new GCC. Create the environment again with Python 3.12: `scripts/setup_conda_kernel.sh --recreate`. If you made the environment yourself, run `conda create -n <name> python=3.12`.
* The server can look for kernels in other folders, for example on JupyterHub in a container. Run `jupyter --paths` in the terminal, and look at the folders under `data:`. Then run the script again with `--kernel-prefix` and one of these folders without its `share/jupyter` part.
* If the server has `nb_conda_kernels`, it shows each conda environment that has `ipykernel` as "Python [conda env:llmlab]". You can select that kernel.
* If the kernel uses CUDA and `torch.cuda.is_available()` is `False`, the driver of the server can be too old for the default `torch` build. Run `nvidia-smi` to see the CUDA version of the driver. Then install a `torch` build from the matching `https://download.pytorch.org/whl/cuXXX` index into the environment.

## Use

1. Start Jupyter with the `.venv` Python (or select the conda kernel), then open a notebook in `notebooks/`.
2. Run the setup cell first. It makes `llmlab` importable, sets the cache folders, and selects the device: CUDA, then Neuron, then CPU.
3. Replace each `raise NotImplementedError(...)` line with your code. Then run the check cell after it.

## Build and test

Do not edit the `.ipynb` files in `notebooks/` or `solutions/`. Edit `src/NN_name.nb`, then build again. The docstring of `scripts/build_notebooks.py` gives the source format. [`.agents/EXERCISE_STYLE.md`](.agents/EXERCISE_STYLE.md) gives the rules for exercises, hints, and code names.

**Format and lint.** [black](https://black.readthedocs.io) formats all code (line length 88). [ruff](https://docs.astral.sh/ruff/) checks `llmlab/`, `scripts/`, and `solutions/*.ipynb`. The settings are in `pyproject.toml`.

```bash
scripts/lint.sh          # check the format and the lint. Exit 1 if there is a problem.
scripts/lint.sh --fix    # format the code and the code cells of src/*.nb, build, and apply the safe ruff fixes
```

Run `scripts/lint.sh` before each commit.

**On your computer:**

```bash
scripts/run_all.sh                    # build all notebooks and run all solutions on CPU
scripts/run_all.sh 00 01              # build and run some notebooks
LLMLAB_RUN_GPU=1 scripts/run_all.sh   # on a GPU or Trainium host: also run the 🖥️ cells
scripts/docker_test.sh 12             # the 🐧 cells, in a Linux container
PLATFORM=linux/amd64 scripts/docker_test.sh 13   # the NKI simulator (x86_64 only)
```

The Docker container mounts only this folder. Docker stores its images in the Docker Desktop VM.

**On an EKS cluster.** The cluster must have Karpenter with a CPU NodePool and a GPU NodePool. Set the names of your cluster in environment variables. The command-line options of `scripts/k8s_test.py` override them.

```bash
export LLMLAB_K8S_CONTEXT=<CLUSTER> LLMLAB_K8S_NAMESPACE=<NAMESPACE>
export LLMLAB_K8S_CPU_NODEPOOL=<CPU_NODEPOOL> LLMLAB_K8S_GPU_NODEPOOL=<GPU_NODEPOOL>
export LLMLAB_AWS_PROFILE=<AWS_PROFILE>
aws eks update-kubeconfig --region <REGION> --name <CLUSTER> --alias <CLUSTER> \
    --kubeconfig .cache/kubeconfig --profile <AWS_PROFILE>
.venv/bin/python scripts/k8s_test.py up cpu          # start the CPU runner and install the packages
.venv/bin/python scripts/k8s_test.py run cpu 03 06   # run notebooks; the outputs come back to solutions/
.venv/bin/python scripts/k8s_test.py up gpu          # start the GPU runner (1 L40S)
.venv/bin/python scripts/k8s_test.py run gpu 16      # also runs the 🖥️ cells; outputs go to .cache/gpu-solutions/
.venv/bin/python scripts/k8s_test.py down cpu        # delete the pod and its volume
```

* The CPU runner uses an on-demand `c6a.8xlarge` node with 28 vCPUs. The GPU runner uses an on-demand `g6e.2xlarge` node with one L40S (48 GB).
* The script copies this repository into the pod. It runs up to 8 notebooks in parallel (`--jobs`), then copies back the notebooks that passed.
* The pods open no ports, and the script puts no credentials into the cluster. The kube config stays in `.cache/`.
* CAUTION: The nodes cost money while the pods exist. Run `down cpu` and `down gpu` when you finish.

## Other files

`notebooks/transformer_exercises.ipynb` is the original notebook. Notebook 01 replaces it.
