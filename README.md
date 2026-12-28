# rocm-planck

**A thin statevector simulation core for AMD GPUs (ROCm/HIP).**

`rocm-planck` provides HIP kernels for gate application, expectation values `<psi|H|psi>`, and
adjoint gradients, with a Python API and optional framework adapters. The same `.hip` sources
compile for AMD (ROCm) and NVIDIA (CUDA).

## Results on MI300X

| dtype | max qubits | statevector | bandwidth |
|-------|-----------:|------------:|----------:|
| complex128 | 33 | 137 GB | ~4.0 TB/s |
| complex64  | 34 | 137 GB | ~4.0 TB/s |

Gates, expectation and the adjoint gradient are checked against Qiskit/NumPy. See
[`docs/benchmarks/results.md`](docs/benchmarks/results.md).

## Quickstart

```bash
# NVIDIA development build (needs uv and a CUDA toolkit)
bash scripts/setup_dev_env.sh && bash scripts/rebuild.sh
pytest tests/
```

On AMD, pass `-DPLANCK_GPU_PLATFORM=amd` in place of the `nvidia` value in `scripts/rebuild.sh`.

```python
import numpy as np
from planck import Circuit, PauliSum, adjoint_gradient
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

qc = QuantumCircuit(2)
qc.ry(Parameter("a"), 0); qc.cx(0, 1); qc.ry(Parameter("b"), 1)
circuit = Circuit.from_qiskit(qc)
H = PauliSum.from_qiskit(SparsePauliOp(["ZZ", "XI", "IX"], [1.0, 0.5, 0.5]))

bound  = circuit.bind(np.array([0.3, -1.2]))
energy = H.expectation(bound.run())     # <psi|H|psi>, on-GPU
grad   = adjoint_gradient(bound, H)     # dE/dtheta, one forward + one backward sweep
```

Adapters for Qiskit, Cirq, PennyLane and OpenQASM are described in
[`docs/frameworks.md`](docs/frameworks.md).

## License

Intended: Apache-2.0. Not yet finalized — see `LICENSE`.
