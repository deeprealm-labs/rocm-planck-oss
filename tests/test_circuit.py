import numpy as np
import planck
from planck.circuit import Circuit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def test_layered_circuit_matches_qiskit():
    c = Circuit(4)
    c.h(0); c.x(3); c.ry(0.5, 1); c.cx(0, 1); c.rz(-0.8, 2); c.cx(2, 3); c.rx(1.1, 3)
    qc = QuantumCircuit(4)
    qc.h(0); qc.x(3); qc.ry(0.5, 1); qc.cx(0, 1); qc.rz(-0.8, 2); qc.cx(2, 3); qc.rx(1.1, 3)
    assert np.allclose(c.run().to_numpy(), Statevector(qc).data, atol=1e-12)


def test_parameterized_bind_and_run():
    c = Circuit(2, n_params=2)
    c.ry(None, 0, param=0)                    # angle = 1.0 * theta0
    c.cx(0, 1)
    c.rz(None, 1, param=1, coeff=-1.0, const=0.25)   # angle = -theta1 + 0.25
    theta = np.array([0.6, 1.7])
    bound = c.bind(theta)
    qc = QuantumCircuit(2)
    qc.ry(0.6, 0); qc.cx(0, 1); qc.rz(-1.7 + 0.25, 1)
    assert np.allclose(bound.run().to_numpy(), Statevector(qc).data, atol=1e-12)
