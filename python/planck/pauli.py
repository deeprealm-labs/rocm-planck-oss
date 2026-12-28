"""PauliSum: term-by-term <psi|H|psi> and H|psi> — H is NEVER materialized."""
import numpy as np

from . import _core
from .statevector import StateVector


class PauliSum:
    def __init__(self, labels, coeffs):
        coeffs = np.asarray(coeffs)
        if np.any(np.abs(coeffs.imag) > 1e-12):
            raise ValueError("PauliSum requires real coefficients (Hermitian H)")
        self.n_qubits = len(labels[0])
        self.terms = []                      # (coeff, xmask, zmask, ycount)
        for label, c in zip(labels, coeffs.real.astype(float)):
            xm = zm = yc = 0
            for k, ch in enumerate(label):
                q = self.n_qubits - 1 - k
                if ch in "XY": xm |= 1 << q
                if ch in "ZY": zm |= 1 << q
                if ch == "Y": yc += 1
                if ch not in "IXYZ":
                    raise ValueError(f"bad Pauli label {label!r}")
            self.terms.append((float(c), xm, zm, yc))

    @classmethod
    def from_qiskit(cls, sparse_pauli_op):
        op = sparse_pauli_op.simplify()
        return cls(op.paulis.to_labels(), op.coeffs)

    def expectation(self, sv: StateVector) -> float:
        total = 0.0
        for c, xm, zm, yc in self.terms:
            total += c * sv._sv.pauli_expect(xm, zm, yc).real
        return float(total)

    def apply(self, sv: StateVector) -> StateVector:
        """|R> = H|psi> as a new device vector (the adjoint seed)."""
        out = StateVector.__new__(StateVector)
        out.num_qubits = sv.num_qubits
        out._sv = _core.SV.alloc_null(sv.num_qubits)
        for c, xm, zm, yc in self.terms:
            out._sv.pauli_accum_from(sv._sv, xm, zm, yc, complex(c))
        return out
