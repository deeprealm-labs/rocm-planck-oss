import numpy as np
import planck
from planck.pauli import PauliSum
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector


def _state(n=5):
    qc = QuantumCircuit(n)
    qc.h(0); qc.cx(0, 1); qc.ry(0.3, 2); qc.cx(2, 3); qc.rz(-1.1, 4); qc.cx(3, 4)
    return Statevector(qc).data


def test_expectation_matches_qiskit():
    rng = np.random.default_rng(4)
    psi = _state()
    labels = ["IIIII", "ZIIII", "IXXII", "IIYZI", "ZZZZZ", "XIXIX", "YZIIY", "IYYII"]
    coeffs = rng.normal(size=len(labels))
    h = SparsePauliOp(labels, coeffs)
    ref_val = float(Statevector(psi).expectation_value(h).real)
    sv = planck.StateVector.from_numpy(psi)
    got = PauliSum.from_qiskit(h).expectation(sv)
    assert abs(got - ref_val) < 1e-10


def test_apply_hamiltonian_matches_dense():
    rng = np.random.default_rng(5)
    psi = _state()
    labels = ["ZIIII", "IXXII", "YZIIY"]
    coeffs = rng.normal(size=3)
    h = SparsePauliOp(labels, coeffs)
    sv = planck.StateVector.from_numpy(psi)
    got = PauliSum.from_qiskit(h).apply(sv).to_numpy()    # |R> = H|psi>
    expect = h.to_matrix() @ psi
    assert np.allclose(got, expect, atol=1e-12)


def test_vdot_and_copy_match_numpy():
    rng = np.random.default_rng(11)
    a = rng.normal(size=64) + 1j * rng.normal(size=64)
    b = rng.normal(size=64) + 1j * rng.normal(size=64)
    sa, sb = planck.StateVector.from_numpy(a), planck.StateVector.from_numpy(b)
    assert abs(sa.vdot(sb) - np.vdot(a, b)) < 1e-12
    sc = sa.copy()
    sc.apply_1q(np.eye(2) * 1j, 0)          # mutate the copy only
    assert np.allclose(sa.to_numpy(), a, atol=0)
