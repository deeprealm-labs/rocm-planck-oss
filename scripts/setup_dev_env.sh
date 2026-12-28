#!/usr/bin/env bash
# scripts/setup_dev_env.sh — local NVIDIA development environment.
# System python is 3.14 (no qiskit wheels) -> uv-managed 3.12 venv.
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install --upgrade pip
uv pip install "numpy>=2" "scipy>=1.12" "qiskit>=1.2" "pybind11>=2.12" \
               "scikit-build-core>=0.8" pytest
python -c "import numpy, qiskit, pybind11; \
  print('OK:', numpy.__version__, qiskit.__version__)"
