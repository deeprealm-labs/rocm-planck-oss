import numpy as np
from planck.circuit import Circuit
from planck.gradient import adjoint_gradient
from planck.pauli import PauliSum
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp


def _fd(theta, energy_fn, eps=1e-6):
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        p = theta.copy(); p[i] += eps; ep = energy_fn(p)
        p[i] -= 2 * eps; em = energy_fn(p)
        g[i] = (ep - em) / (2 * eps)
    return g


def _problem():
    """3-qubit circuit with expressions (-a, 0.5b+0.3) and a SHARED parameter."""
    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.ry(a, 0); qc.ry(b, 1); qc.cx(0, 1)
    qc.rz(-a, 2)                       # shared param a, coeff -1
    qc.rzz(0.5 * b + 0.3, 1, 2)        # linear expression, decomposes via transpile
    qc.ry(c, 2); qc.cx(1, 2)
    h = SparsePauliOp(["ZII", "IZI", "XXI", "IZZ", "YIY"],
                      [0.3, -0.5, 0.2, 0.7, -0.4])
    return qc, h


def test_adjoint_matches_finite_difference():
    qc, h = _problem()
    circuit = Circuit.from_qiskit(qc)
    hs = PauliSum.from_qiskit(h)
    theta0 = np.array([0.3, -1.1, 0.7])

    def energy(theta):
        return hs.expectation(circuit.bind(theta).run())

    g = adjoint_gradient(circuit.bind(theta0), hs)
    assert np.allclose(g, _fd(theta0, energy), atol=1e-6)


def test_adjoint_matches_parameter_shift():
    """Tight independent oracle: parameter-shift is EXACT for Pauli rotations.
    Use a circuit with only plain rotations (coeff 1, no sharing) so a +/- pi/2
    shift of each theta_i gives the analytic gradient."""
    n = 3
    a, b, c = (Parameter("a"), Parameter("b"), Parameter("c"))
    qc = QuantumCircuit(n)
    qc.x(0); qc.ry(a, 0); qc.rz(b, 1); qc.cx(0, 1); qc.ry(c, 2); qc.cx(1, 2)
    h = SparsePauliOp(["ZII", "IZI", "XXI", "IZZ", "YIY"],
                      [0.3, -0.5, 0.2, 0.7, -0.4])
    circuit = Circuit.from_qiskit(qc)
    hs = PauliSum.from_qiskit(h)
    theta0 = np.array([0.3, -1.1, 0.7])

    def energy(theta):
        return hs.expectation(circuit.bind(theta).run())

    ps = np.zeros_like(theta0)
    for i in range(len(theta0)):
        e = np.zeros_like(theta0); e[i] = np.pi / 2
        ps[i] = 0.5 * (energy(theta0 + e) - energy(theta0 - e))
    g = adjoint_gradient(circuit.bind(theta0), hs)
    assert np.allclose(g, ps, atol=1e-9)
