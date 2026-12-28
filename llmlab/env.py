"""Common setup for all notebooks: cache folders, device selection, seeds."""
import os
import random
from pathlib import Path


def repo_root() -> Path:
    """Return the folder that contains PLAN.md (the root of the series)."""
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "PLAN.md").exists():
            return p
    return here.parent


def set_cache_dirs() -> Path:
    """Keep every download inside data/ of the repository.

    This must run before you import tiktoken, transformers, or datasets.
    Variables that you set yourself are not changed.
    """
    data = repo_root() / "data"
    data.mkdir(exist_ok=True)
    os.environ.setdefault("HF_HOME", str(data / "hf"))
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(data / "tiktoken"))
    os.environ.setdefault("TORCH_HOME", str(data / "torch"))
    return data


def get_device(prefer: str | None = None):
    """Select the device in this order: CUDA, then Neuron (XLA), then CPU.

    Set the environment variable LLMLAB_DEVICE (for example "cpu") to force one.
    """
    import torch

    choice = prefer or os.environ.get("LLMLAB_DEVICE")
    if choice:
        if choice in ("xla", "neuron"):
            import torch_xla

            return torch_xla.device()
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_xla  # installed only on Trainium hosts

        return torch_xla.device()
    except Exception:
        pass
    return torch.device("cpu")


def seed_everything(seed: int = 0) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def quiet_libraries() -> None:
    """Hide progress bars and notices of Hugging Face and tqdm that carry no information.

    Real warnings (for example a wrong argument) still appear. Set LLMLAB_VERBOSE=1 to keep all output.
    """
    if os.environ.get("LLMLAB_VERBOSE") == "1":
        return
    import warnings

    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    warnings.filterwarnings("ignore", message="IProgress not found")
    warnings.filterwarnings("ignore", message="SOCKS support")
    try:
        from huggingface_hub.utils import logging as hub_logging

        hub_logging.set_verbosity_error()     # the "unauthenticated requests" notice: downloads are public
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass
    try:
        import datasets

        datasets.disable_progress_bars()
        datasets.logging.set_verbosity_error()
    except Exception:
        pass


def setup(seed: int = 0, verbose: bool = True):
    """Call this in the first cell of each notebook. Returns the device."""
    data = set_cache_dirs()
    quiet_libraries()
    seed_everything(seed)
    device = get_device()
    if verbose:
        import torch

        print(f"PyTorch {torch.__version__} | device: {device} | data dir: {data}")
    return device


def passed(name) -> None:
    print(f"✅ Exercise {name} passed.")
