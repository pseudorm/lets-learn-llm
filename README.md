# Learn LLMs: from a Transformer to a frontier model

A series of hands-on Jupyter notebooks. Each notebook explains one topic, gives you exercises with `# TODO` markers, and tests your code with check cells. [`PLAN.md`](PLAN.md) describes the full series of 27 notebooks.

## Layout

| Path | Content |
|---|---|
| `notebooks/` | Exercise notebooks. Open these to learn. |
| `solutions/` | The same notebooks with all solutions and outputs. |
| `src/` | The source of each notebook. The build script makes both versions from it. |
| `llmlab/` | Reference code that later notebooks import. You can start any notebook without the earlier ones. |
| `scripts/` | The build and test scripts. |
| `NOTATION.md` | The symbols that all notebooks use. |

## Status

| Batch | Notebooks | Status |
|---|---|---|
| 1 | 00 Math primer, 01 Transformer, 02 Tokenization | In progress |
| 2–6 | 03–26 | Not started |

## Install (CPU)

All caches and downloads stay inside this folder.

```bash
export UV_CACHE_DIR=$PWD/.uv-cache UV_PYTHON_INSTALL_DIR=$PWD/.uv-python
uv venv .venv --python 3.12
VIRTUAL_ENV=$PWD/.venv uv pip install -r requirements.txt -e .
```

## Use

1. Start Jupyter with the `.venv` Python and open a notebook in `notebooks/`.
2. Run the setup cell first. It sets the cache folders and selects the device (CUDA, then Neuron, then CPU).
3. Replace each `raise NotImplementedError(...)` with your code. Then run the check cell after it.

## Build and test

```bash
scripts/run_all.sh          # build all notebooks and run all solutions on CPU
scripts/run_all.sh 00 01    # build and run some notebooks
LLMLAB_RUN_GPU=1 scripts/run_all.sh   # on a GPU or Trainium host: also run the 🖥️ cells
scripts/docker_test.sh 12  # Linux-only CPU cells (Triton interpreter) in Docker
PLATFORM=linux/amd64 scripts/docker_test.sh 13   # NKI simulator (x86_64 only)
```

The Docker container mounts only this folder. Docker stores its images in the Docker Desktop VM.

Do not edit the `.ipynb` files in `notebooks/` or `solutions/` directly. Edit `src/NN_name.nb`, then build again. The format is in the docstring of `scripts/build_notebooks.py`.

`notebooks/transformer_exercises.ipynb` is the original notebook. Notebook 01 replaces it.
