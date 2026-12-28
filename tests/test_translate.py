import numpy as np
import pytest
from planck.circuit import Circuit
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector


def _hea(n, reps=2):
    qc = QuantumCircuit(n)
    params = []
    k = 0
    for q in range(n):           # HF-prep style X on a couple of qubits
        if q % 2 == 0:
            qc.x(q)
    for _ in range(reps):
        for q in range(n):
            p = Parameter(f"t{k}"); k += 1
            qc.ry(p, q); params.append(p)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    return qc


def _check_parity(qc, theta):
    c = Circuit.from_qiskit(qc)
    assert c.n_params == qc.num_parameters
    got = c.bind(theta).run().to_numpy()
    bound = qc.assign_parameters(
        {p: v for p, v in zip(qc.parameters, theta)})
    expect = Statevector(bound).data
    assert np.allclose(got, expect, atol=1e-12)


def test_hea_translates():
    qc = _hea(4)
    rng = np.random.default_rng(1)
    _check_parity(qc, rng.normal(size=qc.num_parameters))


def test_entanglers_and_expressions_translate():
    # rzz/rxx/cz/sx + linear ParameterExpression (-theta, 0.5*theta + 0.3)
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(3)
    qc.sx(0)
    qc.rzz(-a, 0, 1)                 # angle = -1.0 * a
    qc.cz(1, 2)
    qc.rxx(0.5 * b + 0.3, 0, 2)
    qc.ry(a, 1)                      # parameter shared with the rzz
    _check_parity(qc, np.array([0.7, -1.2]))


def test_unsupported_op_raises():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)                 # measurement is out of scope, must raise
    with pytest.raises(NotImplementedError):
        Circuit.from_qiskit(qc)
