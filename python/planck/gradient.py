"""Adjoint-method gradient: one forward + one backward sweep, all on-device.

Standard reverse-mode adjoint differentiation for VQE:
    psi = U_N ... U_1 |0>
    L = psi;  R = H|psi>          # seeded WITHOUT materializing H
    for gates in reverse:
        if parameterized (generator G = Pauli/2, chain coeff c):
            grad[param] += -2 * c * Im<L| G R>
        L <- Udag L;  R <- Udag R
Shared parameters accumulate into one gradient entry. Global phase (even
parameter-dependent) cancels in <psi|H|psi> and is correctly ignored here.
"""
import numpy as np

from . import _core
from .circuit import Circuit
from .pauli import PauliSum
from .statevector import StateVector


def _generator_masks(name, qubit):
    bit = 1 << qubit
    if name == "rx":
        return bit, 0, 0          # X: xmask, zmask, ycount
    if name == "ry":
        return bit, bit, 1        # Y
    if name == "rz":
        return 0, bit, 0          # Z
    raise NotImplementedError(name)


def _dagger(u):
    return np.ascontiguousarray(u.conj().T)


def adjoint_gradient(circuit: Circuit, h: PauliSum) -> np.ndarray:
    """dE/dtheta for a BOUND circuit. Returns shape (n_params,)."""
    L = circuit.run()                       # |psi>
    R = h.apply(L)                          # H|psi>
    grad = np.zeros(circuit.n_params)
    for op in reversed(circuit.ops):
        if op.param is not None:
            xm, zm, yc = _generator_masks(op.name, op.qubits[0])
            GR = StateVector.__new__(StateVector)
            GR.num_qubits = R.num_qubits
            GR._sv = _core.SV.alloc_null(R.num_qubits)
            GR._sv.pauli_accum_from(R._sv, xm, zm, yc, 0.5 + 0j)   # G = P/2
            grad[op.param] += -2.0 * op.coeff * L.vdot(GR).imag
        ud = _dagger(op.matrix())
        if len(op.qubits) == 1:
            L.apply_1q(ud, op.qubits[0]); R.apply_1q(ud, op.qubits[0])
        else:
            L.apply_2q(ud, op.qubits[0], op.qubits[1])
            R.apply_2q(ud, op.qubits[0], op.qubits[1])
    return grad
