import numpy as np
import planck
import pytest
import reference as ref
from planck import gates as g
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector, random_unitary


def _rand_state(n, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("n", [2, 4, 7])
def test_general_2q_matches_oracles(n):
    psi = _rand_state(n, seed=n)
    u = random_unitary(4, seed=200 + n).data
    for q0 in range(n):
        for q1 in range(n):
            if q0 == q1:
                continue
            sv = planck.StateVector.from_numpy(psi)
            sv.apply_2q(u, q0, q1)
            got = sv.to_numpy()
            assert np.allclose(got, ref.apply_2q(psi, u, q0, q1), atol=1e-12)
            assert np.allclose(
                got, Statevector(psi).evolve(Operator(u), qargs=[q0, q1]).data,
                atol=1e-12)
            assert abs(np.linalg.norm(got) - 1.0) < 1e-12


def test_cx_matches_qiskit():
    n = 5
    psi = _rand_state(n, seed=77)
    for c in range(n):
        for t in range(n):
            if c == t:
                continue
            sv = planck.StateVector.from_numpy(psi).apply_2q(g.CX(), c, t)
            qc = QuantumCircuit(n); qc.cx(c, t)
            assert np.allclose(sv.to_numpy(), Statevector(psi).evolve(qc).data,
                               atol=1e-12)
