#!/usr/bin/env bash
# scripts/check_rocm_compile.sh — the UNCHANGED kernel
# sources must compile for gfx942 (MI300X) with real hipcc. Compile-only.
#
# Requires the ROCm HIP SDK (CachyOS: `sudo pacman -S --needed hip-runtime-amd`).
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v hipcc >/dev/null 2>&1; then
  echo "ERROR: hipcc not found. Install the ROCm HIP SDK first:" >&2
  echo "       sudo pacman -S --needed hip-runtime-amd" >&2
  exit 2
fi

rm -rf build-rocm-check
cmake -S . -B build-rocm-check \
  -DPLANCK_GPU_PLATFORM=amd \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DPLANCK_BUILD_PYTHON=OFF
cmake --build build-rocm-check --target hipstatevec -j
echo "OK: hipStateVec kernels compile unchanged for gfx942 (MI300X-ready)"
