# hipStateVec — HIP kernel core

- `kernels/` — gate application, Pauli expectation and reduction kernels
- `include/hipstatevec/` — device API, plus a compatibility shim for NVIDIA builds
- `bindings/` — pybind11 module

The same sources compile for AMD (ROCm) and NVIDIA (CUDA).
