"""Cirq-ecosystem surface for planck — run any Cirq circuit on the GPU core.

- ``statevector(circuit)``      : final |psi> as np.ndarray, in Cirq's qubit order
- ``expectation(circuit, obs)`` : <psi|obs|psi> for a cirq.PauliSum / PauliString
- ``PlanckSimulator``           : a cirq ``SimulatesFinalState`` — drop-in for
                                  ``cirq.Simulator()`` in code that calls ``.simulate(...)``.

Strategy: ingest arbitrary Cirq ops by their unitary (``cirq.unitary(op)``), decomposing
anything wider than 2 qubits via ``cirq.decompose``. planck's ``apply_1q/apply_2q`` follow
Qiskit little-endian conventions (see tests/reference.py); Cirq orders the FIRST qubit of a
gate as most-significant and its state vector big-endian over the sorted qubits, so we map
each gate's qubits accordingly and bit-reverse the final amplitudes back to Cirq's order.
``cirq`` is imported lazily — planck never hard-depends on it.
"""
from __future__ import annotations

import numpy as np

from ..statevector import StateVector
from ._common import apply_op as _apply, bit_reverse_endianness as _bit_reverse_endianness


def build_state(circuit, qubit_order=None, dtype="complex128"):
    """Run a Cirq circuit on the GPU core. Returns (planck.StateVector, qubits_list).
    The StateVector is in planck/little-endian order over `qubits_list`."""
    import cirq
    qubits = list(qubit_order) if qubit_order is not None else sorted(circuit.all_qubits())
    n = len(qubits)
    pos = {q: i for i, q in enumerate(qubits)}     # planck index = sorted position
    sv = StateVector(n, dtype=dtype)
    for op in circuit.all_operations():
        flat = [op] if len(op.qubits) <= 2 else list(
            cirq.decompose(op, keep=lambda o: len(o.qubits) <= 2))
        for o in flat:
            if not o.qubits:
                continue                            # global phase / measurement-free no-op
            try:
                u = cirq.unitary(o)
            except TypeError:
                if cirq.is_measurement(o):
                    raise NotImplementedError("measurement gates are not supported "
                                              "(planck is an exact-statevector core)")
                raise
            _apply(sv, np.ascontiguousarray(u, dtype=np.complex128), [pos[q] for q in o.qubits])
    return sv, qubits


def statevector(circuit, qubit_order=None, dtype="complex128") -> np.ndarray:
    """Final |psi> of a Cirq circuit, in Cirq's big-endian qubit order (matches
    ``cirq.Simulator().simulate(circuit).final_state_vector``)."""
    sv, qubits = build_state(circuit, qubit_order, dtype)
    return _bit_reverse_endianness(sv.to_numpy(), len(qubits))


def expectation(circuit, observable, qubit_order=None) -> float:
    """<psi|observable|psi> for a cirq.PauliSum / PauliString / PauliString-like.
    Built on the GPU state; contracted via the observable's dense action on the
    (small) amplitude set is avoided — we use Cirq's own expectation on the GPU-built
    vector (exact, and keeps the qubit-order bookkeeping in one place)."""
    import cirq
    sv, qubits = build_state(circuit, qubit_order)
    psi = _bit_reverse_endianness(sv.to_numpy(), len(qubits)).astype(np.complex64
                                                                     if sv.dtype == np.complex64
                                                                     else np.complex128)
    qmap = {q: i for i, q in enumerate(qubits)}
    val = observable.expectation_from_state_vector(psi, qubit_map=qmap)
    return float(np.real(val))


class PlanckSimulator:
    """Minimal cirq-style simulator backed by the planck GPU core. Implements the
    ``simulate`` entry point used by most Cirq workflows::

        result = PlanckSimulator().simulate(circuit)
        result.final_state_vector        # np.ndarray, Cirq order
    """

    def __init__(self, dtype: str = "complex128"):
        self._dtype = dtype

    def simulate(self, program, qubit_order=None, **_ignored):
        import cirq
        qubits = (list(qubit_order) if qubit_order not in (None, cirq.QubitOrder.DEFAULT)
                  else sorted(program.all_qubits()))
        vec = statevector(program, qubit_order=qubits, dtype=self._dtype)
        return _PlanckTrialResult(vec, qubits)


class _PlanckTrialResult:
    def __init__(self, final_state_vector, qubits):
        self.final_state_vector = final_state_vector
        self.qubits = qubits

    def __repr__(self):
        return f"_PlanckTrialResult(n_qubits={len(self.qubits)})"
