"""Parity: planck.adapters.cirq vs cirq.Simulator to machine precision."""
import numpy as np
import pytest

cirq = pytest.importorskip("cirq")

from planck.adapters.cirq import statevector, expectation, PlanckSimulator


def _ref(circuit, qubits):
    return cirq.Simulator(dtype=np.complex128).simulate(
        circuit, qubit_order=qubits).final_state_vector.astype(np.complex128)


def test_bell():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q[0]), cirq.CNOT(q[0], q[1])])
    got = statevector(c, qubit_order=q)
    assert np.allclose(got, _ref(c, q), atol=1e-12), (got, _ref(c, q))


def test_ghz_and_singles():
    q = cirq.LineQubit.range(4)
    c = cirq.Circuit([
        cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[2], q[3]),
        cirq.rx(0.7).on(q[0]), cirq.ry(-1.2).on(q[2]), cirq.rz(0.3).on(q[3]),
        cirq.T(q[1]), cirq.S(q[3]),
    ])
    assert np.allclose(statevector(c, qubit_order=q), _ref(c, q), atol=1e-12)


def test_two_qubit_gates_and_order():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([
        cirq.H(q[1]), cirq.CZ(q[0], q[1]), cirq.ISWAP(q[1], q[2]) ** 0.5,
        cirq.CNOT(q[2], q[0]), cirq.X(q[0]),
    ])
    assert np.allclose(statevector(c, qubit_order=q), _ref(c, q), atol=1e-11)


def test_three_qubit_decompose():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.H(q[0]), cirq.H(q[1]), cirq.CCX(q[0], q[1], q[2])])  # Toffoli
    assert np.allclose(statevector(c, qubit_order=q), _ref(c, q), atol=1e-11)


def test_expectation():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q[0]), cirq.CNOT(q[0], q[1])])
    obs = cirq.Z(q[0]) * cirq.Z(q[1]) + cirq.X(q[0]) * cirq.X(q[1])
    got = expectation(c, obs, qubit_order=q)
    psi = _ref(c, q)
    ref = float(np.real(obs.expectation_from_state_vector(psi, {q[0]: 0, q[1]: 1})))
    assert abs(got - ref) < 1e-10
    assert abs(got - 2.0) < 1e-10            # Bell state: <ZZ+XX> = 2


def test_simulator_dropin():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.ry(0.5).on(q[2])])
    res = PlanckSimulator().simulate(c, qubit_order=q)
    assert np.allclose(res.final_state_vector, _ref(c, q), atol=1e-12)
