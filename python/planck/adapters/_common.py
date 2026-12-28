"""Framework-neutral helpers shared by the planck adapters.

Every adapter ingests a framework's gates as unitaries with the FIRST listed qubit
most-significant (Cirq, PennyLane, Qiskit's `qml.matrix`/`cirq.unitary` convention) and
applies them to a planck StateVector, whose `apply_1q/apply_2q` follow Qiskit little-endian
(basis `bit(q1)<<1 | bit(q0)`; see tests/reference.py). These two functions are the entire
bridge: `apply_op` maps a gate matrix onto planck indices, `bit_reverse_endianness` converts
planck's little-endian amplitudes to a framework's big-endian (qubit 0 = most-significant)
state-vector ordering.
"""
from __future__ import annotations

import numpy as np


def apply_op(sv, u, idx):
    """Apply gate unitary `u` (first listed qubit = MSB) on planck indices `idx`
    (same MSB-first order). planck `apply_2q(u, q0, q1)` uses basis bit(q1)<<1|bit(q0),
    so the MSB qubit goes to q1 and the LSB qubit to q0 — matrix passed unchanged."""
    if len(idx) == 1:
        sv.apply_1q(u, idx[0])
    elif len(idx) == 2:
        sv.apply_2q(u, idx[1], idx[0])      # idx[0]=MSB->q1, idx[1]=LSB->q0
    else:
        raise NotImplementedError("op wider than 2 qubits must be decomposed first")


def bit_reverse_endianness(psi, n):
    """planck little-endian (position p -> bit p) -> framework big-endian (position p -> bit n-1-p)."""
    if n <= 1:
        return psi
    return np.asarray(psi).reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
