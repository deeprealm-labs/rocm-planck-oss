"""complex64 (fp32) path — the capacity/scaling story (34 qubits in 192 GB, ~2x BW).
Validated vs complex128/Qiskit at fp32 tolerance (1e-5). Expectation + adjoint are
complex128-only and must raise a clear error on a c64 state."""
import numpy as np
import planck
import pytest
from planck import gates as g
from planck.circuit import Circuit
from planck.pauli import PauliSum
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector, random_unitary

FP32 = 1e-5


def _rand_state(n, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return (psi / np.linalg.norm(psi)).astype(np.complex64)


def test_c64_dtype_and_roundtrip():
    sv = planck.StateVector(4, dtype="complex64")
    d = sv.to_numpy()
    assert d.dtype == np.complex64 and d[0] == 1.0
    psi = _rand_state(5, 1)
    back = planck.StateVector.from_numpy(psi).to_numpy()
    assert back.dtype == np.complex64 and np.allclose(back, psi, atol=FP32)


@pytest.mark.parametrize("n", [1, 4, 7])
def test_c64_general_1q_2q_match(n):
    psi = _rand_state(n, n)
    u1 = random_unitary(2, seed=10 + n).data
    sv = planck.StateVector.from_numpy(psi)
    for t in range(n):
        sv = planck.StateVector.from_numpy(psi).apply_1q(u1, t)
        exp = Statevector(psi.astype(complex)).evolve(Operator(u1), [t]).data
        assert np.allclose(sv.to_numpy(), exp, atol=FP32)
    if n >= 2:
        u2 = random_unitary(4, seed=20 + n).data
        sv = planck.StateVector.from_numpy(psi).apply_2q(u2, 0, 1)
        exp = Statevector(psi.astype(complex)).evolve(Operator(u2), [0, 1]).data
        assert np.allclose(sv.to_numpy(), exp, atol=FP32)


@pytest.mark.parametrize("n,depth,seed", [(4, 40, 0), (8, 60, 1), (10, 40, 2)])
def test_c64_deep_circuit_matches_qiskit(n, depth, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n); c = Circuit(n)
    for _ in range(depth):
        q = int(rng.integers(0, n))
        kind = rng.integers(0, 4)
        if kind == 0: qc.h(q); c.h(q)
        elif kind == 1: qc.x(q); c.x(q)
        elif kind == 2:
            a = float(rng.uniform(-3, 3)); qc.ry(a, q); c.ry(a, q)
        else:
            t = (q + 1) % n; qc.cx(q, t); c.cx(q, t)
    got = c.run(planck.StateVector(n, dtype="complex64")).to_numpy()
    assert got.dtype == np.complex64
    assert np.allclose(got, Statevector(qc).data, atol=FP32)
    assert abs(np.linalg.norm(got) - 1.0) < 1e-4    # fp32 norm


def test_c64_from_qiskit_matches():
    qc = QuantumCircuit(5)
    qc.h(0); qc.cx(0, 1); qc.ry(0.3, 2); qc.cz(1, 2); qc.rx(-0.7, 4)
    got = Circuit.from_qiskit(qc).run(planck.StateVector(5, dtype="complex64")).to_numpy()
    assert np.allclose(got, Statevector(qc).data, atol=FP32)


def test_expectation_requires_c128():
    sv64 = planck.StateVector(3, dtype="complex64")
    h = PauliSum(["ZZZ"], [1.0])
    with pytest.raises(Exception):
        h.expectation(sv64)              # expectation is complex128-only
