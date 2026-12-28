import numpy as np
import planck
import pytest
import reference as ref
from qiskit.quantum_info import Operator, Statevector, random_unitary


def _rand_state(n, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)


@pytest.mark.parametrize("n", [1, 4, 7])
def test_general_1q_matches_oracles(n):
    psi = _rand_state(n, seed=n)
    u = random_unitary(2, seed=100 + n).data
    for t in range(n):
        sv = planck.StateVector.from_numpy(psi)
        sv.apply_1q(u, target=t)
        got = sv.to_numpy()
        assert np.allclose(got, ref.apply_1q(psi, u, t), atol=1e-12)
        assert np.allclose(got, Statevector(psi).evolve(Operator(u), qargs=[t]).data,
                           atol=1e-12)
        assert abs(np.linalg.norm(got) - 1.0) < 1e-12     # E8 norm preservation


def test_from_numpy_roundtrip():
    psi = _rand_state(6, seed=9)
    assert np.allclose(planck.StateVector.from_numpy(psi).to_numpy(), psi, atol=0)


def test_named_1q_gates_match_qiskit():
    from planck import gates as g
    from qiskit import QuantumCircuit
    cases = [
        (g.X(),       lambda qc, q: qc.x(q)),
        (g.H(),       lambda qc, q: qc.h(q)),
        (g.RX(0.7),   lambda qc, q: qc.rx(0.7, q)),
        (g.RY(-1.3),  lambda qc, q: qc.ry(-1.3, q)),
        (g.RZ(2.1),   lambda qc, q: qc.rz(2.1, q)),
    ]
    n = 4
    psi = _rand_state(n, seed=55)
    for u, applier in cases:
        for t in range(n):
            sv = planck.StateVector.from_numpy(psi).apply_1q(u, t)
            qc = QuantumCircuit(n); applier(qc, t)
            expect = Statevector(psi).evolve(qc).data
            assert np.allclose(sv.to_numpy(), expect, atol=1e-12)
