import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector, random_unitary

import reference as ref


def _rand_state(n, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("n", [1, 4, 7])
def test_apply_1q_matches_qiskit(n):
    psi = _rand_state(n, seed=n)
    u = random_unitary(2, seed=10 + n).data
    for t in range(n):
        got = ref.apply_1q(psi, u, t)
        expect = Statevector(psi).evolve(Operator(u), qargs=[t]).data
        assert np.allclose(got, expect, atol=1e-12)
        assert abs(np.linalg.norm(got) - 1.0) < 1e-12


@pytest.mark.parametrize("n", [2, 4, 7])
def test_apply_2q_matches_qiskit(n):
    psi = _rand_state(n, seed=20 + n)
    u = random_unitary(4, seed=30 + n).data
    for q0 in range(n):
        for q1 in range(n):
            if q0 == q1:
                continue
            got = ref.apply_2q(psi, u, q0, q1)
            expect = Statevector(psi).evolve(Operator(u), qargs=[q0, q1]).data
            assert np.allclose(got, expect, atol=1e-12)


def test_apply_pauli_matches_qiskit():
    n = 5
    psi = _rand_state(n, seed=42)
    for label in ["IIIIZ", "XIIII", "IIYII", "ZXYIZ", "YYXXZ", "IIIII"]:
        xm, zm, yc = ref.pauli_masks(label)
        got = ref.apply_pauli(psi, xm, zm, yc)
        expect = SparsePauliOp([label]).to_matrix() @ psi
        assert np.allclose(got, expect, atol=1e-12), label


def test_expectation_matches_qiskit():
    n = 5
    rng = np.random.default_rng(7)
    qc = QuantumCircuit(n)
    qc.h(0); qc.cx(0, 1); qc.ry(0.3, 2); qc.cx(2, 3); qc.rz(-1.1, 4)
    psi = Statevector(qc)
    labels = ["IIIII", "ZIIII", "IXXII", "IIYZI", "ZZZZZ", "XIXIX", "YZIIY"]
    coeffs = rng.normal(size=len(labels))
    h = SparsePauliOp(labels, coeffs)
    terms = [(float(c.real), *ref.pauli_masks(l))
             for l, c in zip(labels, h.coeffs)]
    got = ref.expectation(psi.data, terms)
    assert abs(got - float(psi.expectation_value(h).real)) < 1e-10
