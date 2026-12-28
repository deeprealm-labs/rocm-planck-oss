"""Version-independent QFT builder — avoids qiskit.circuit.library.QFT, which is
deprecated (Qiskit 2.1) and removed in 3.0. Pure h + controlled-phase + swaps, so it
works across Qiskit versions and downgrades."""
import numpy as np
from qiskit import QuantumCircuit


def qft_circuit(n, inverse=False):
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            qc.cp(np.pi / 2 ** (k - j), k, j)
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)
    return qc.inverse() if inverse else qc
