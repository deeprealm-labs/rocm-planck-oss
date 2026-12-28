"""Planck — a thin ROCm/HIP statevector simulation core for quantum chemistry.

Native core API (the primary surface — keeps the adjoint gradient first-class):

    StateVector       - device statevector: allocate, apply gates, sample/inspect
    Circuit           - ordered list of gates fed to the device
    PauliSum          - SparsePauliOp-style Hamiltonian for <psi|H|psi>
    expectation       - compute <psi|H|psi> on-GPU
    adjoint_gradient  - forward+backward sweep returning dE/dtheta for all params

Framework adapters live under `planck.adapters` (each optional, imported lazily, so planck
never hard-depends on a framework):

    planck.adapters.qiskit     - statevector/expectation + PlanckEstimator (EstimatorV2)
    planck.adapters.cirq       - statevector/expectation + PlanckSimulator (cirq drop-in)
    planck.adapters.pennylane  - PlanckDevice  ->  qml.device("planck.qubit", wires=n)

OpenQASM 2/3 (`run_qasm`) is the universal fallback for any framework that can emit it
(Braket, pytket, …). See docs/frameworks.md.
"""

__version__ = "0.0.0"

from . import gates
from .circuit import Circuit
from .gradient import adjoint_gradient
from .pauli import PauliSum
from .statevector import StateVector


def expectation(sv, h):
    """<psi|H|psi> for a StateVector sv and PauliSum h (real scalar)."""
    return h.expectation(sv)


def run_circuit(qc):
    """Convenience: final statevector (np.ndarray) of any (bound) Qiskit circuit on-GPU."""
    from .adapters.qiskit import statevector
    return statevector(qc)


def run_qasm(qasm):
    """Convenience: final statevector of an OpenQASM 2/3 program on-GPU."""
    from .adapters.qiskit import run_qasm as _run_qasm
    return _run_qasm(qasm)


def run_cirq(circuit, qubit_order=None):
    """Convenience: final statevector of a Cirq circuit on-GPU (Cirq qubit order)."""
    from .adapters.cirq import statevector as _sv
    return _sv(circuit, qubit_order=qubit_order)


__all__ = [
    "StateVector",
    "Circuit",
    "PauliSum",
    "expectation",
    "adjoint_gradient",
    "run_circuit",
    "run_qasm",
    "run_cirq",
]

