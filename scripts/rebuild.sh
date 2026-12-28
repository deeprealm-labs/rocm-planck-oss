#!/usr/bin/env bash
# scripts/rebuild.sh — the edit-compile-test inner loop.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export CUDACXX="${CUDACXX:-/opt/cuda/bin/nvcc}"
pip install -e . --no-build-isolation \
  -C cmake.args="-DPLANCK_GPU_PLATFORM=nvidia" \
  -C build-dir=build "$@"
