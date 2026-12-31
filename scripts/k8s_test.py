"""Run the solution notebooks in a pod on a Kubernetes (EKS) cluster.

The script copies this repository into a runner pod, installs the requirements
once on the pod's volume, runs scripts/run_all.sh there, and copies the
executed solution notebooks back. The pod opens no ports. Nothing is pushed
to a registry, and no credentials go into the cluster.

Usage:
    export LLMLAB_K8S_CONTEXT=<CLUSTER> LLMLAB_K8S_NAMESPACE=<NAMESPACE>
    export LLMLAB_K8S_CPU_NODEPOOL=<CPU_NODEPOOL> LLMLAB_K8S_GPU_NODEPOOL=<GPU_NODEPOOL>
    export LLMLAB_AWS_PROFILE=<AWS_PROFILE>
    aws eks update-kubeconfig --region <REGION> --name <CLUSTER> --alias <CLUSTER> \
        --kubeconfig .cache/kubeconfig --profile <AWS_PROFILE>
    python scripts/k8s_test.py up cpu
    python scripts/k8s_test.py run cpu 03 04
    python scripts/k8s_test.py up gpu
    python scripts/k8s_test.py run gpu 16 17     # also runs the 🖥️ cells (LLMLAB_RUN_GPU=1)
    python scripts/k8s_test.py status cpu
    python scripts/k8s_test.py down gpu          # deletes the pod and its volume

"up" creates the volume and the pod, then installs the packages. "run" copies
the current repository, runs the notebooks, and copies solutions/NN_*.ipynb back
into solutions/ (only for notebooks that passed; gpu runs go to .cache/gpu-solutions/). "down" deletes what "up" made.
Every kubectl call names --kubeconfig, --context, and --namespace, so nothing
else is touched. The kube config stays in .cache/ of this repository.

The cpu runner asks Karpenter for an on-demand c-family node in the
CPU NodePool. The gpu runner asks for an on-demand g6e node (1 L40S)
in the GPU NodePool. Both cost money while they exist: run "down" after use.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "k8s" / "runner.yaml.tmpl"

KINDS = {
    # Fits a c-family 8xlarge (32 vCPU, 64 GiB). The runner runs several notebooks at once.
    "cpu": dict(IMAGE="python:3.12-slim", CPU="28", MEMORY="52Gi", STORAGE="60Gi"),
    # Fits a g6e.2xlarge (1 L40S, 8 vCPU, 64 GiB; about 7.9 vCPU and 61 GiB allocatable).
    # The devel image has g++ and nvcc (torch.compile and the CUDA kernel of notebook 12 need them).
    "gpu": dict(
        IMAGE="pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel",
        CPU="6",
        MEMORY="48Gi",
        STORAGE="150Gi",
    ),
}
# The cluster settings come from environment variables. The command-line options
# override them. The script stops with an error if a setting is missing.
DEFAULTS = dict(
    context=os.environ.get("LLMLAB_K8S_CONTEXT"),
    namespace=os.environ.get("LLMLAB_K8S_NAMESPACE"),
    cpu_nodepool=os.environ.get("LLMLAB_K8S_CPU_NODEPOOL"),
    gpu_nodepool=os.environ.get("LLMLAB_K8S_GPU_NODEPOOL"),
    profile=os.environ.get("LLMLAB_AWS_PROFILE"),
    kubeconfig=str(ROOT / ".cache" / "kubeconfig"),
)
# Files that the pod does not need. data/ is excluded because the pod has its own cache.
EXCLUDE = {
    ".venv",
    ".uv-cache",
    ".uv-python",
    ".cache",
    "data",
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
}


class Kube:
    def __init__(self, context: str, namespace: str, kubeconfig: str, profile: str):
        self.base = [
            "kubectl",
            "--kubeconfig",
            kubeconfig,
            "--context",
            context,
            "--namespace",
            namespace,
        ]
        self.namespace = namespace
        # Use the named profile only. Old AWS_* keys in the environment take priority over it.
        self.env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
        }
        self.env["AWS_PROFILE"] = profile

    def __call__(self, *args, check=True, input=None, capture=False):
        cmd = self.base + list(args)
        print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
        return subprocess.run(
            cmd,
            check=check,
            input=input,
            text=isinstance(input, str) or capture,
            capture_output=capture,
            env=self.env,
        )

    def cp(self, src: str, dst: str, tries: int = 4):
        """kubectl cp with retries. A busy API server can time out a large copy."""
        for attempt in range(1, tries + 1):
            r = self("cp", "--retries=5", src, dst, check=False)
            if r.returncode == 0:
                return r
            print(
                f"kubectl cp failed (attempt {attempt}/{tries}), retrying in {10 * attempt}s",
                flush=True,
            )
            time.sleep(10 * attempt)
        raise subprocess.CalledProcessError(r.returncode, ["kubectl", "cp", src, dst])

    def sh(self, pod: str, script: str, check=True):
        return self("exec", pod, "--", "bash", "-lc", script, check=check)


def render(kind: str, namespace: str, nodepool: str) -> str:
    v = dict(KINDS[kind], KIND=kind, NAMESPACE=namespace, GPU_REQUEST="", GPU_LIMIT="")
    # On-demand capacity: a spot interruption would kill a long test run.
    sel = {"karpenter.sh/nodepool": nodepool, "karpenter.sh/capacity-type": "on-demand"}
    tol = []
    if kind == "gpu":
        v["GPU_REQUEST"] = v["GPU_LIMIT"] = ', nvidia.com/gpu: "1"'
        sel["karpenter.k8s.aws/instance-family"] = (
            "g6e"  # L40S only, not A10G, A100, or H100
        )
        tol = [
            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"},
            {"key": "ray.io/node-type", "operator": "Exists", "effect": "NoSchedule"},
        ]
    else:
        sel["kubernetes.io/arch"] = "amd64"
    v["NODE_PLACEMENT"] = (
        "nodeSelector: "
        + json.dumps(sel)
        + ("\n  tolerations: " + json.dumps(tol) if tol else "")
    )
    return Template(TEMPLATE.read_text()).substitute(v)


def up(k: Kube, kind: str, nodepool: str | None) -> None:
    k("apply", "-f", "-", input=render(kind, k.namespace, nodepool))
    k("wait", "--for=condition=Ready", f"pod/llmlab-{kind}", "--timeout=20m")
    req = "requirements.txt"
    torch_cmd = (
        "pip install --index-url https://download.pytorch.org/whl/cpu torch"
        if kind == "cpu"
        else "true  # the image already has CUDA torch"
    )
    k.cp(str(ROOT / req), f"llmlab-{kind}:/work/{req}")
    k.sh(
        f"llmlab-{kind}",
        f"""set -e
mkdir -p /work/home /work/repo
if [ ! -f /work/venv/bin/activate ]; then rm -rf /work/venv; python -m venv {'--system-site-packages --without-pip' if kind == 'gpu' else ''} /work/venv; fi
. /work/venv/bin/activate
{torch_cmd}
python -m pip install -r /work/{req}   # the gpu image has no ensurepip: its own pip installs into the venv
{'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv' if kind == 'gpu' else 'true'}
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available() or '{kind}' == 'cpu', 'CUDA is not available: the node driver can be too old for CUDA 13.2'"
""",
    )


def pack() -> Path:
    tmp = Path(tempfile.mkdtemp(dir=ROOT / ".cache")) / "repo.tar.gz"

    def keep(ti: tarfile.TarInfo):
        parts = Path(ti.name).parts
        return None if any(p in EXCLUDE for p in parts) else ti

    with tarfile.open(tmp, "w:gz") as tar:
        for p in ROOT.iterdir():
            if p.name not in EXCLUDE:
                tar.add(p, arcname=p.name, filter=keep)
    return tmp


def run(k: Kube, kind: str, notebooks: list[str], jobs: int) -> int:
    """Copy the repository to a new folder in the pod and run the notebooks there.

    Each call gets its own folder /work/runs/<id>, so that several callers can
    run at the same time. Up to `jobs` notebooks run in parallel.
    """
    pod = f"llmlab-{kind}"
    run_id = f"{time.strftime('%H%M%S')}-{os.getpid()}"
    rdir = f"/work/runs/{run_id}"
    archive = pack()
    k.cp(str(archive), f"{pod}:/work/repo-{run_id}.tar.gz")
    archive.unlink()
    archive.parent.rmdir()
    # TRITON_INTERPRET must be set before triton is imported (the same as scripts/docker_test.sh).
    # On the GPU runner, skip gpu cells that need other hardware or 15+ minutes (see run_notebooks.py).
    # The CPU cells are written for device = cpu, so they run on the CPU on both runners
    # (LLMLAB_DEVICE=cpu). The 🖥️ cells pick "cuda" themselves. TRITON_INTERPRET must stay off
    # on the GPU runner, so that the Triton kernels of the 🖥️ cells compile for the L40S.
    gpu = (
        "export LLMLAB_DEVICE=cpu LLMLAB_RUN_GPU=1 LLMLAB_GPU_ONLY_FAST=1"
        if kind == "gpu"
        else "export LLMLAB_DEVICE=cpu TRITON_INTERPRET=1"
    )
    nbs = notebooks or [p.name[:2] for p in sorted((ROOT / "src").glob("*.nb"))]
    threads = max(1, int(KINDS[kind]["CPU"]) // max(1, min(jobs, len(nbs))))
    k.sh(
        pod,
        f"""set -o pipefail
mkdir -p {rdir} && tar -xzf /work/repo-{run_id}.tar.gz -C {rdir} && rm /work/repo-{run_id}.tar.gz && cd {rdir}
. /work/venv/bin/activate
unset PYTHONPATH  # the first cell of each notebook finds llmlab, as on a learner's computer
export OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} {gpu}
export LLMLAB_KERNEL_DIR=/tmp/llmlab-kernels-{run_id}
export HF_HOME=/work/hf TIKTOKEN_CACHE_DIR=/work/tiktoken TORCH_HOME=/work/torch
mkdir -p data && for d in hf tiktoken torch; do mkdir -p /work/$d; done
cp -rn /work/shared-data/. data/ 2>/dev/null || true
cat > {rdir}/run.sh << 'RUN_EOF'
printf '%s\n' {" ".join(shlex.quote(n) for n in nbs)} | xargs -P {jobs} -I NB bash scripts/run_all.sh NB > {rdir}/run.log 2>&1
touch {rdir}/done
RUN_EOF
nohup bash {rdir}/run.sh > /dev/null 2>&1 &
""",
        check=False,
    )
    # Poll with short exec calls until the run writes its "done" file.
    reported: set[str] = set()
    while True:
        time.sleep(30)
        probe = k(
            "exec",
            pod,
            "--",
            "bash",
            "-c",
            f"test -f {rdir}/done && echo DONE; grep -E '^(✅|❌)' {rdir}/run.log || true",
            capture=True,
            check=False,
        )
        lines = (probe.stdout or "").splitlines()
        for line in lines:
            if line != "DONE" and line not in reported:
                reported.add(line)
                print(line, flush=True)
        if "DONE" in lines:
            break
    log = (
        k("exec", pod, "--", "cat", f"{rdir}/run.log", capture=True, check=False).stdout
        or ""
    )
    passed = [line.split()[1] for line in log.splitlines() if line.startswith("✅")]
    # The CPU run is the source of the committed outputs. GPU runs go to .cache/gpu-solutions/.
    dest = ROOT / "solutions" if kind == "cpu" else ROOT / ".cache" / "gpu-solutions"
    dest.mkdir(parents=True, exist_ok=True)
    for name in passed:
        k.cp(f"{pod}:{rdir}/solutions/{name}", str(dest / name))
    failed = [line for line in log.splitlines() if line.startswith("❌")]
    (ROOT / ".cache" / f"k8s-{kind}-{run_id}.log").write_text(log)
    print(
        f"\npassed: {len(passed)}  failed: {len(failed)}  full log: .cache/k8s-{kind}-{run_id}.log"
    )
    for f in failed:
        print(" ", f)
    k.sh(pod, f"rm -rf {rdir}", check=False)
    return 0 if not failed and len(passed) == len(nbs) else 1


def down(k: Kube, kind: str) -> None:
    k("delete", "pod", f"llmlab-{kind}", "--ignore-not-found", "--wait=true")
    k("delete", "pvc", f"llmlab-{kind}", "--ignore-not-found")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--context", default=DEFAULTS["context"])
    ap.add_argument("--namespace", default=DEFAULTS["namespace"])
    ap.add_argument(
        "--nodepool",
        help="Karpenter NodePool (default: LLMLAB_K8S_CPU_NODEPOOL or LLMLAB_K8S_GPU_NODEPOOL)",
    )
    ap.add_argument(
        "--profile", default=DEFAULTS["profile"], help="AWS profile for the EKS token"
    )
    ap.add_argument("--kubeconfig", default=DEFAULTS["kubeconfig"])
    ap.add_argument("action", choices=["up", "run", "down", "render", "status"])
    ap.add_argument("kind", choices=list(KINDS))
    ap.add_argument("notebooks", nargs="*", help="two-digit prefixes; none = all")
    ap.add_argument(
        "--jobs", type=int, default=4, help="notebooks to run in parallel in the pod"
    )
    a = ap.parse_args()
    nodepool = a.nodepool or DEFAULTS[f"{a.kind}_nodepool"]
    settings = {
        "--context (LLMLAB_K8S_CONTEXT)": a.context,
        "--namespace (LLMLAB_K8S_NAMESPACE)": a.namespace,
        "--profile (LLMLAB_AWS_PROFILE)": a.profile,
        f"--nodepool (LLMLAB_K8S_{a.kind.upper()}_NODEPOOL)": nodepool,
    }
    missing = [name for name, value in settings.items() if not value]
    if missing:
        ap.error("set these options or environment variables: " + ", ".join(missing))
    k = Kube(a.context, a.namespace, a.kubeconfig, a.profile)
    if a.action == "render":
        print(render(a.kind, a.namespace, nodepool))
    elif a.action == "status":
        k("get", "pod,pvc", "-l", "app=llmlab-notebook-tests", "-o", "wide")
    elif a.action == "up":
        up(k, a.kind, nodepool)
    elif a.action == "run":
        sys.exit(run(k, a.kind, a.notebooks, a.jobs))
    else:
        down(k, a.kind)


if __name__ == "__main__":
    main()
