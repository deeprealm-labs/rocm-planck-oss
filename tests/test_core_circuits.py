"""Rigorous core-quantum-circuit tests — exercise the engine across many aspects
beyond the per-gate unit tests: entanglement structures, known algorithms (QFT,
Bell/GHZ/W), deep random circuits, algebraic identities, inverses/unitarity,
diverse Hamiltonians, boundary qubits, and many-parameter binding.

All oracles are Qiskit / NumPy. fp64 tolerance 1e-12 for states,
1e-10 for energies.
"""
import numpy as np
import planck
import pytest
from planck import gates as g
from planck.circuit import Circuit
from planck.pauli import PauliSum
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector, random_unitary
from qft_helper import qft_circuit

ATOL = 1e-12


def _rand_state(n, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return psi / np.linalg.norm(psi)


# ---------------------------------------------------------------------------
# Aspect 1: known entangled states have the exact analytic amplitudes
# ---------------------------------------------------------------------------

def test_bell_state_exact():
    sv = Circuit(2).h(0).cx(0, 1).run().to_numpy()
    expect = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    assert np.allclose(sv, expect, atol=ATOL)


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_ghz_state_exact(n):
    c = Circuit(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    sv = c.run().to_numpy()
    expect = np.zeros(2**n, dtype=complex)
    expect[0] = expect[-1] = 1 / np.sqrt(2)     # (|0..0> + |1..1>)/sqrt2
    assert np.allclose(sv, expect, atol=ATOL)


def test_w_state_via_qiskit_oracle():
    # 3-qubit W state prep (a non-trivial amplitude distribution), vs Qiskit.
    qc = QuantumCircuit(3)
    qc.ry(2 * np.arccos(1 / np.sqrt(3)), 0)
    qc.cu(np.pi / 2, 0, 0, 0, 0, 1)
    qc.ccx(0, 1, 2); qc.x(0)
    # Compare planck's translation of the (transpiled) circuit to Qiskit's state.
    c = Circuit.from_qiskit(qc)
    assert np.allclose(c.run().to_numpy(), Statevector(qc).data, atol=ATOL)


# ---------------------------------------------------------------------------
# Aspect 2: a real algorithm — QFT — matches Qiskit across sizes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_qft_matches_qiskit(n):
    rng = np.random.default_rng(n)
    qc = QuantumCircuit(n)
    # non-trivial input prepared with unitary gates (transpiles cleanly), then QFT
    for q in range(n):
        qc.h(q); qc.rz(float(rng.uniform(-np.pi, np.pi)), q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.compose(qft_circuit(n), range(n), inplace=True)
    c = Circuit.from_qiskit(qc)          # from_qiskit transpiles QFT to the basis
    assert np.allclose(c.run().to_numpy(), Statevector(qc).data, atol=1e-10)


# ---------------------------------------------------------------------------
# Aspect 3: deep random circuits over the full gate set vs Qiskit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,depth,seed", [(3, 40, 0), (5, 60, 1), (8, 50, 2), (10, 30, 3)])
def test_deep_random_circuit_matches_qiskit(n, depth, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    c = Circuit(n)
    for _ in range(depth):
        kind = rng.integers(0, 6)
        q = int(rng.integers(0, n))
        if kind == 0: qc.h(q); c.h(q)
        elif kind == 1: qc.x(q); c.x(q)
        elif kind in (2, 3, 4):
            ang = float(rng.uniform(-np.pi, np.pi)); name = ["rx", "ry", "rz"][kind - 2]
            getattr(qc, name)(ang, q); getattr(c, name)(ang, q)
        else:
            t = int(rng.integers(0, n))
            if t == q: t = (q + 1) % n
            qc.cx(q, t); c.cx(q, t)
    got = c.run().to_numpy()
    assert np.allclose(got, Statevector(qc).data, atol=1e-11)
    assert abs(np.linalg.norm(got) - 1.0) < ATOL          # unitarity across depth


# ---------------------------------------------------------------------------
# Aspect 4: algebraic gate identities, verified through the engine
# ---------------------------------------------------------------------------

def test_gate_identities():
    psi = _rand_state(3, seed=7)
    # H Z H = X  on qubit 1
    a = planck.StateVector.from_numpy(psi).apply_1q(g.H(), 1).apply_1q(g.RZ(np.pi), 1).apply_1q(g.H(), 1)
    # RZ(pi) = Z up to global phase -i; compare to X up to global phase via density check
    b = planck.StateVector.from_numpy(psi).apply_1q(g.X(), 1)
    # Compare ignoring global phase: |<a|b>| == 1
    ov = abs(np.vdot(a.to_numpy(), b.to_numpy()))
    assert abs(ov - 1.0) < 1e-12

    # X X = I
    c = planck.StateVector.from_numpy(psi).apply_1q(g.X(), 0).apply_1q(g.X(), 0)
    assert np.allclose(c.to_numpy(), psi, atol=ATOL)

    # CX CX = I (on a control/target pair)
    d = planck.StateVector.from_numpy(psi).apply_2q(g.CX(), 0, 2).apply_2q(g.CX(), 0, 2)
    assert np.allclose(d.to_numpy(), psi, atol=ATOL)


# ---------------------------------------------------------------------------
# Aspect 5: inverse circuit returns to the start (U^dagger U = I), deep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n,seed", [(4, 1), (7, 2)])
def test_inverse_circuit_returns_to_start(n, seed):
    rng = np.random.default_rng(seed)
    ops = []
    sv = planck.StateVector(n)
    for _ in range(40):
        q = int(rng.integers(0, n)); ang = float(rng.uniform(-np.pi, np.pi))
        u = g.RY(ang) if rng.integers(0, 2) else g.RX(ang)
        sv.apply_1q(u, q); ops.append((u, q))
        if rng.integers(0, 3) == 0:
            t = (q + 1) % n; sv.apply_2q(g.CX(), q, t); ops.append(("cx", (q, t)))
    for u, qb in reversed(ops):
        if isinstance(u, str):                         # "cx" — self-inverse
            sv.apply_2q(g.CX(), qb[0], qb[1])
        else:
            sv.apply_1q(np.ascontiguousarray(u.conj().T), qb)
    expect = np.zeros(2**n, dtype=complex); expect[0] = 1.0
    assert np.allclose(sv.to_numpy(), expect, atol=1e-11)


# ---------------------------------------------------------------------------
# Aspect 6: boundary qubits (0 and n-1) and repeated gates
# ---------------------------------------------------------------------------

def test_boundary_qubits_and_repeats():
    n = 6
    psi = _rand_state(n, seed=3)
    qc = QuantumCircuit(n); c = Circuit(n)
    for _ in range(3):
        for q in (0, n - 1):                # only the extreme qubits
            qc.ry(0.31, q); c.ry(0.31, q)
        qc.cx(0, n - 1); c.cx(0, n - 1)     # long-range entangler
        qc.cx(n - 1, 0); c.cx(n - 1, 0)
    # apply to the same random init
    sv = planck.StateVector.from_numpy(psi)
    c.run(sv)
    qc2 = QuantumCircuit(n); qc2.initialize(psi, range(n)); qc2.compose(qc, inplace=True)
    assert np.allclose(sv.to_numpy(), Statevector(qc2).data, atol=1e-11)


# ---------------------------------------------------------------------------
# Aspect 7: expectation over diverse Hamiltonians vs Qiskit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_expectation_diverse_hamiltonians(seed):
    n = 5
    rng = np.random.default_rng(seed)
    psi = _rand_state(n, seed=100 + seed)
    # build a random Hermitian Pauli sum: random labels + real coeffs
    k = int(rng.integers(1, 40))
    labels = ["".join(rng.choice(list("IXYZ"), size=n)) for _ in range(k)]
    coeffs = rng.normal(size=k)
    h = SparsePauliOp(labels, coeffs).simplify()
    ref = float(Statevector(psi).expectation_value(h).real)
    got = PauliSum.from_qiskit(h).expectation(planck.StateVector.from_numpy(psi))
    assert abs(got - ref) < 1e-10


def test_expectation_edge_cases():
    n = 4
    psi = _rand_state(n, seed=9)
    sv = planck.StateVector.from_numpy(psi)
    # identity -> norm^2 = 1
    assert abs(PauliSum(["IIII"], [1.0]).expectation(sv) - 1.0) < 1e-12
    # single full-weight Y string and a single Z, vs Qiskit
    for label in ["YYYY", "ZIII", "IZIZ", "XYZX"]:
        ref = float(Statevector(psi).expectation_value(SparsePauliOp([label], [1.0])).real)
        assert abs(PauliSum([label], [1.0]).expectation(sv) - ref) < 1e-10


# ---------------------------------------------------------------------------
# Aspect 8: many-parameter binding (shared + expressions) vs Qiskit
# ---------------------------------------------------------------------------

def test_many_parameter_binding():
    n = 4
    params = [Parameter(f"t{i}") for i in range(6)]
    qc = QuantumCircuit(n)
    qc.ry(params[0], 0); qc.rz(2 * params[1] - 0.4, 1); qc.cx(0, 1)
    qc.rx(-params[0], 2)                          # shared param 0
    qc.ry(params[2], 3); qc.cx(2, 3)
    qc.rz(params[3], 0); qc.ry(0.5 * params[4], 1); qc.rx(params[5], 2)
    c = Circuit.from_qiskit(qc)
    assert c.n_params == 6
    rng = np.random.default_rng(5)
    for _ in range(5):
        theta = rng.uniform(-np.pi, np.pi, size=6)
        bound = qc.assign_parameters({p: v for p, v in zip(qc.parameters, theta)})
        assert np.allclose(c.bind(theta).run().to_numpy(),
                           Statevector(bound).data, atol=1e-11)


# ---------------------------------------------------------------------------
# Aspect 9: general 1q/2q unitary fallback embedded in a circuit vs Qiskit
# ---------------------------------------------------------------------------

def test_arbitrary_unitaries_in_circuit():
    n = 4
    psi = _rand_state(n, seed=11)
    u1 = random_unitary(2, seed=1).data
    u2 = random_unitary(4, seed=2).data
    sv = planck.StateVector.from_numpy(psi)
    sv.apply_1q(u1, 2).apply_2q(u2, 1, 3).apply_1q(u1, 0)
    ref = (Statevector(psi).evolve(Operator(u1), [2])
           .evolve(Operator(u2), [1, 3]).evolve(Operator(u1), [0]).data)
    assert np.allclose(sv.to_numpy(), ref, atol=ATOL)
