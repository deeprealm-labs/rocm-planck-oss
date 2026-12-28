"""Parity: planck PennyLane device vs default.qubit (forward + parameter-shift grad)."""
import numpy as np
import pytest

qml = pytest.importorskip("pennylane")

from planck.adapters.pennylane import PlanckDevice


def _circuit(params, wires):
    qml.Hadamard(0)
    qml.RX(params[0], 0)
    qml.RY(params[1], 1)
    qml.CNOT([0, 1])
    qml.RZ(params[2], 1)
    if wires >= 3:
        qml.CNOT([1, 2])
        qml.RY(params[3], 2)


def test_expval_parity():
    n = 3
    p = np.array([0.3, -1.1, 0.7, 0.4])
    H = qml.Hamiltonian([0.5, -0.3, 0.7], [qml.Z(0), qml.X(1), qml.Z(0) @ qml.Z(2)])
    ref = qml.QNode(lambda: (_circuit(p, n), qml.expval(H))[1], qml.device("default.qubit", wires=n))()
    got = qml.QNode(lambda: (_circuit(p, n), qml.expval(H))[1], PlanckDevice(wires=n))()
    assert abs(float(got) - float(ref)) < 1e-10


def test_probs_and_state():
    n = 3
    p = np.array([0.5, 0.9, -0.2, 1.3])
    refdev, pldev = qml.device("default.qubit", wires=n), PlanckDevice(wires=n)
    rp = qml.QNode(lambda: (_circuit(p, n), qml.probs(wires=range(n)))[1], refdev)()
    gp = qml.QNode(lambda: (_circuit(p, n), qml.probs(wires=range(n)))[1], pldev)()
    assert np.allclose(gp, rp, atol=1e-11)
    rs = qml.QNode(lambda: (_circuit(p, n), qml.state())[1], refdev)()
    gs = qml.QNode(lambda: (_circuit(p, n), qml.state())[1], pldev)()
    assert np.allclose(gs, rs, atol=1e-11)


def test_var_parity():
    n = 2
    p = np.array([0.7, -0.4, 1.1, 0.0])
    ref = qml.QNode(lambda: (_circuit(p, n), qml.var(qml.Z(0)))[1], qml.device("default.qubit", wires=n))()
    got = qml.QNode(lambda: (_circuit(p, n), qml.var(qml.Z(0)))[1], PlanckDevice(wires=n))()
    assert abs(float(got) - float(ref)) < 1e-10


def test_parameter_shift_gradient_parity():
    """The headline: a trainable QNode runs on planck and its gradient matches."""
    n = 3
    H = qml.Hamiltonian([1.0, 0.4], [qml.Z(0) @ qml.Z(1), qml.X(2)])

    def make(dev):
        @qml.qnode(dev, diff_method="parameter-shift")
        def qn(params):
            _circuit(params, n)
            return qml.expval(H)
        return qn

    p = qml.numpy.array([0.3, -1.1, 0.7, 0.4], requires_grad=True)
    ref_qn, got_qn = make(qml.device("default.qubit", wires=n)), make(PlanckDevice(wires=n))
    assert abs(float(got_qn(p)) - float(ref_qn(p))) < 1e-10
    g_ref = qml.grad(ref_qn)(p)
    g_got = qml.grad(got_qn)(p)
    assert np.allclose(g_got, g_ref, atol=1e-8), (g_got, g_ref)


def test_multicontrolled_decompose():
    n = 3
    refdev, pldev = qml.device("default.qubit", wires=n), PlanckDevice(wires=n)
    def c():
        qml.Hadamard(0); qml.Hadamard(1); qml.Toffoli([0, 1, 2])
        return qml.probs(wires=range(n))
    assert np.allclose(qml.QNode(c, pldev)(), qml.QNode(c, refdev)(), atol=1e-11)
