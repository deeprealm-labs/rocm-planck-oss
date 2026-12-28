# benchmarks

- `single_gpu_scaling.py` — per-gate time and effective memory bandwidth vs qubit count.
  On a 192 GB MI300X: `--max 33`.
- `limits_push.py` — capacity ceiling, deep circuits, many-term Hamiltonians, adjoint gradient.

Raw output goes in `out/` (gitignored); curated numbers go in `../docs/benchmarks/results.md`.
