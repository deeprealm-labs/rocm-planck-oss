# Running your framework on rocm-planck

`planck` is a thin ROCm/HIP statevector core. Any quantum framework can drive it; each
adapter is **optional** (planck never hard-depends on a framework) and is correctness-tested
to machine precision against that framework's own simulator (`tests/test_*_adapter.py`).

| Framework | How to run on the GPU core | Surface |
|-----------|----------------------------|---------|
| **Qiskit** | `planck.adapters.qiskit` | `statevector(qc)`, `expectation(qc, op)`, `PlanckEstimator` (EstimatorV2 — drop-in for VQE/QAOA), `run_qasm` |
| **Cirq** | `planck.adapters.cirq` | `statevector(circuit)`, `expectation(circuit, pauli)`, `PlanckSimulator` (drop-in for `cirq.Simulator().simulate(...)`) |
| **PennyLane** | `qml.device("planck.qubit", wires=n)` | full `Device`: `expval` / `var` / `probs` / `state`; gradients via parameter-shift |
| **OpenQASM 2/3** | `planck.run_qasm(qasm_str)` | universal — any framework that emits QASM |
| **Amazon Braket / pytket / others** | export to OpenQASM → `run_qasm`, or convert to a Qiskit/Cirq circuit → its adapter | via the above |

## Examples

### Qiskit
```python
from planck.adapters.qiskit import PlanckEstimator
est = PlanckEstimator()
ev = est.run([(circuit, observable, theta)]).result()[0].data.evs
```

### Cirq
```python
import cirq
from planck.adapters.cirq import PlanckSimulator, statevector, expectation
psi = statevector(circuit)                      # matches cirq.Simulator final_state_vector
e   = expectation(circuit, cirq.Z(q0)*cirq.Z(q1))
res = PlanckSimulator().simulate(circuit)       # drop-in
```

### PennyLane
```python
import pennylane as qml
dev = qml.device("planck.qubit", wires=4)       # the ROCm device
@qml.qnode(dev)
def circuit(theta):
    qml.RY(theta[0], 0); qml.CNOT([0, 1])
    return qml.expval(qml.Z(0) @ qml.Z(1))
qml.grad(circuit)(theta)                         # parameter-shift, on-GPU forward passes
```

### Braket / pytket (via OpenQASM)
```python
import planck
planck.run_qasm(braket_circuit.to_ir(IRType.OPENQASM).source)   # Braket
planck.run_qasm(pytket.qasm.circuit_to_qasm_str(tk_circuit))    # pytket
```

## Conventions

planck is **Qiskit little-endian** internally (qubit 0 = least-significant bit; see
`tests/reference.py`). The Cirq and PennyLane adapters handle the big-endian /
first-qubit-most-significant conventions of those frameworks transparently, so returned
state vectors / probabilities match each framework's native simulator bit-for-bit.

## Notes

- **Gradients.** The PennyLane device uses parameter-shift (forward passes on-GPU). The
  fast on-GPU **adjoint** gradient (forward + one backward sweep) is exposed natively via
  `planck.adjoint_gradient(circuit, hamiltonian)` and through the Qiskit path — the design
  keeps the adjoint first-class for VQE.
- **dtype.** All adapters accept `dtype="complex64"` for the capacity/scaling regime
  (`complex128` is the default and is required for expectation / adjoint gradient).
- **Adding a framework.** Provide a translator that yields, per gate, a unitary with the
  first listed qubit most-significant; apply via the shared helpers in
  `planck.adapters._common` (`apply_op` + `bit_reverse_endianness`), which wrap
  `StateVector.apply_1q/apply_2q`. That's the whole contract — see `planck/adapters/cirq.py`.
