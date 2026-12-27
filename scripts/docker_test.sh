#!/usr/bin/env bash
# Run the build and the solution notebooks inside a Linux CPU container.
#
#   scripts/docker_test.sh 12          # Triton cells (native linux/arm64 on Apple silicon)
#   PLATFORM=linux/amd64 scripts/docker_test.sh 13   # NKI simulator needs x86_64 (emulated)
#
# The container mounts only this repository at /repo. Its virtual environment
# and caches are in .cache/docker/, so that they do not mix with the macOS .venv.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PLATFORM="${PLATFORM:-linux/$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')}"
TAG="llmlab-linux-cpu:${PLATFORM##*/}"

docker build --platform "$PLATFORM" -t "$TAG" -f "$ROOT/docker/Dockerfile.linux-cpu" "$ROOT"
docker run --rm --platform "$PLATFORM" \
  -v "$ROOT:/repo" -w /repo \
  -e HOME=/repo/.cache/docker/home \
  -e TRITON_INTERPRET=1 \
  -e PYTHON=/usr/local/bin/python \
  -e PYTHONPATH=/repo \
  -e LLMLAB_KERNEL_DIR=/tmp/llmlab-kernels \
  "$TAG" scripts/run_all.sh "$@"
