"""Small datasets that the notebooks download into data/."""

import urllib.request
from pathlib import Path

from .env import set_cache_dirs

TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download(url: str, name: str) -> Path:
    """Download url to data/name once. Later calls use the local file."""
    path = set_cache_dirs() / name
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def tiny_shakespeare() -> str:
    """About 1.1 MB of Shakespeare plays (Karpathy's char-rnn dataset)."""
    return download(TINY_SHAKESPEARE_URL, "tinyshakespeare.txt").read_text(
        encoding="utf-8"
    )
