"""Run the solution notebooks from top to bottom and save them with outputs.

On a CPU machine, cells with the "gpu" tag are skipped. On a GPU or Trainium
machine, set LLMLAB_RUN_GPU=1 to run them too.

Usage:
    python scripts/run_notebooks.py              # run all solutions
    python scripts/run_notebooks.py 01 02        # run some
    python scripts/run_notebooks.py --no-save 00 # do not write outputs back
"""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
SOL = ROOT / "solutions"
KERNEL = "llmlab"


def ensure_kernel() -> None:
    """Register a kernel inside the repository that uses this Python."""
    kdir = Path(os.environ["JUPYTER_DATA_DIR"]) / "kernels" / KERNEL
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "kernel.json").write_text(
        '{"argv": ["%s", "-m", "ipykernel_launcher", "-f", "{connection_file}"],'
        ' "display_name": "llmlab", "language": "python"}' % sys.executable
    )


def run(path: Path, save: bool) -> bool:
    nb = nbformat.read(path, as_version=4)
    run_gpu = os.environ.get("LLMLAB_RUN_GPU") == "1"
    work = copy.deepcopy(nb)
    skipped = []
    for i, c in enumerate(work.cells):
        tags = c.metadata.get("tags", []) if c.cell_type == "code" else []
        if "gpu" in tags and not run_gpu:
            c.source = "print('skipped: needs GPU / Trainium')"
            skipped.append(i)
        elif "linux" in tags and not sys.platform.startswith("linux"):
            c.source = "print('skipped: needs Linux (run scripts/docker_test.sh)')"
            skipped.append(i)
    # IPC transport: the kernel uses local socket files, not a TCP port.
    # LLMLAB_KERNEL_DIR moves the socket files off a bind mount (Docker on macOS).
    kdir = Path(os.environ.get("LLMLAB_KERNEL_DIR", ROOT / ".cache"))
    kdir.mkdir(parents=True, exist_ok=True)
    km = KernelManager(kernel_name=KERNEL, transport="ipc",
                       connection_file=str(kdir / f"kernel-{path.stem}.json"))
    client = NotebookClient(work, timeout=1800, kernel_name=KERNEL, km=km, record_timing=False,
                            resources={"metadata": {"path": str(path.parent)}})
    t0 = time.time()
    ok = True
    try:
        client.execute()
    except Exception as e:  # nbclient raises CellExecutionError with the traceback
        ok = False
        print(f"❌ {path.name} failed after {time.time() - t0:.0f}s\n{str(e)[-3000:]}")
    finally_files = list(kdir.glob(f"kernel-{path.stem}*"))
    for f in finally_files:              # remove the socket and connection files
        f.unlink(missing_ok=True)
    if ok:
        print(f"✅ {path.name} passed in {time.time() - t0:.0f}s"
              + (f" ({len(skipped)} GPU/Linux cells skipped)" if skipped else ""))
    if save:
        for i in skipped:                     # keep the real source of skipped cells
            work.cells[i].source = nb.cells[i].source
        nbformat.write(work, path)
    return ok


def main(argv: list[str]) -> None:
    save = "--no-save" not in argv
    args = [a for a in argv if not a.startswith("--")]
    ensure_kernel()
    paths = sorted(SOL.glob("*.ipynb"))
    if args:
        paths = [p for p in paths if any(p.name.startswith(a) for a in args)]
    results = [run(p, save) for p in paths]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
