"""General quantum-information algorithms — proving planck runs ARBITRARY circuits
that a quantum explorer (not just a chemist) would write, via Circuit.from_qiskit.

Every test builds a real algorithm in Qiskit, runs it through planck, and checks the
statevector against Qiskit to 1e-10. Covers: Grover, QAOA, QPE, teleportation
(unitary part), random circuits over a broad gate set, and random Clifford.
"""
import numpy as np
import pytest
from planck.circuit import Circuit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, random_clifford

ATOL = 1e-10


def _match(qc):
    """planck (via from_qiskit transpile) == Qiskit Statevector."""
    got = Circuit.from_qiskit(qc).run().to_numpy()
    exp = Statevector(qc).data
    assert np.allclose(got, exp, atol=ATOL), f"max|Δ|={np.max(np.abs(got-exp)):.2e}"


# --- Grover (2-qubit, marks |11>) ---------------------------------------------
def test_grover_2q():
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    qc.cz(0, 1)                       # oracle marks |11>
    qc.h([0, 1]); qc.x([0, 1]); qc.cz(0, 1); qc.x([0, 1]); qc.h([0, 1])  # diffuser
    _match(qc)


# --- QAOA (MaxCut on a triangle, p=1) -----------------------------------------
def test_qaoa_p1_triangle():
    g, b = 0.7, 0.4
    qc = QuantumCircuit(3)
    qc.h(range(3))
    for i, j in [(0, 1), (1, 2), (0, 2)]:           # cost layer e^{-i g ZZ}
        qc.cx(i, j); qc.rz(2 * g, j); qc.cx(i, j)
    for q in range(3):
        qc.rx(2 * b, q)                              # mixer
    _match(qc)


# --- Quantum phase estimation (3 counting qubits, phase 1/8 on an Rz eigenstate)
def test_qpe_small():
    from qft_helper import qft_circuit
    nc = 3
    qc = QuantumCircuit(nc + 1)
    qc.x(nc)                                         # eigenstate |1> of the phase gate
    qc.h(range(nc))
    for j in range(nc):
        for _ in range(2 ** j):
            qc.cp(np.pi / 4, j, nc)                  # controlled phase (theta=pi/4 -> phase 1/8)
    qc.compose(qft_circuit(nc, inverse=True), range(nc), inplace=True)
    _match(qc)


# --- Teleportation (unitary portion: Bell + sender ops, no mid-circuit measure)
def test_teleportation_unitary():
    qc = QuantumCircuit(3)
    qc.ry(0.9, 0)                                    # arbitrary state to teleport on q0
    qc.h(1); qc.cx(1, 2)                             # Bell pair on q1,q2
    qc.cx(0, 1); qc.h(0)                             # sender's basis change
    _match(qc)


# --- Random Qiskit circuits over a broad gate set (the real "any circuit" test) -
@pytest.mark.parametrize("seed", range(6))
def test_random_qiskit_circuits(seed):
    from qiskit.circuit.random import random_circuit
    qc = random_circuit(num_qubits=4, depth=12, max_operands=2, measure=False, seed=seed)
    _match(qc)


# --- Random Clifford circuits (stabilizer formalism, n up to 6) ----------------
@pytest.mark.parametrize("n,seed", [(3, 1), (4, 2), (6, 3)])
def test_random_clifford(n, seed):
    qc = random_clifford(n, seed=seed).to_circuit()
    _match(qc)


# --- A genuinely deep, wide arbitrary circuit ---------------------------------
def test_deep_wide_arbitrary():
    from qiskit.circuit.random import random_circuit
    qc = random_circuit(num_qubits=7, depth=30, max_operands=2, measure=False, seed=99)
    _match(qc)


# --- Bernstein-Vazirani (hidden string via oracle) ----------------------------
@pytest.mark.parametrize("secret", ["101", "1110", "0001"])
def test_bernstein_vazirani(secret):
    n = len(secret)
    qc = QuantumCircuit(n + 1)
    qc.x(n); qc.h(range(n + 1))
    for i, b in enumerate(reversed(secret)):     # oracle: CX from set bits to ancilla
        if b == "1":
            qc.cx(i, n)
    qc.h(range(n))
    _match(qc)


# --- Deutsch-Jozsa (balanced oracle) ------------------------------------------
def test_deutsch_jozsa_balanced():
    n = 3
    qc = QuantumCircuit(n + 1)
    qc.x(n); qc.h(range(n + 1))
    for i in range(n):
        qc.cx(i, n)                              # balanced oracle
    qc.h(range(n))
    _match(qc)


# --- multi-controlled gate (Toffoli / MCX) via transpile ----------------------
def test_mcx_toffoli():
    qc = QuantumCircuit(5)
    qc.h(range(4))
    qc.mcx([0, 1, 2, 3], 4)                      # 4-controlled X -> transpiles to basis
    _match(qc)


# --- edge cases: empty, identity, single-qubit -------------------------------
def test_edge_cases():
    _match(QuantumCircuit(1))                    # empty 1q -> |0>
    qc = QuantumCircuit(3); qc.id(0); qc.id(1)   # explicit identities
    _match(qc)
    qc = QuantumCircuit(1); qc.h(0); qc.h(0)     # H H = I
    _match(qc)


# --- PlanckEstimator driving a real QAOA expectation landscape ----------------
def test_estimator_qaoa_landscape():
    from qiskit.circuit import Parameter
    from qiskit.primitives import StatevectorEstimator
    from qiskit.quantum_info import SparsePauliOp
    from planck.adapters.qiskit import PlanckEstimator
    g, b = Parameter("g"), Parameter("b")
    qc = QuantumCircuit(3); qc.h(range(3))
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        qc.cx(i, j); qc.rz(2 * g, j); qc.cx(i, j)
    for q in range(3):
        qc.rx(2 * b, q)
    cost = SparsePauliOp(["ZZI", "IZZ", "ZIZ"], [1.0, 1.0, 1.0])
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, np.pi, size=(12, 2))    # scan the landscape
    p = PlanckEstimator().run([(qc, cost, pts)]).result()[0].data.evs
    r = StatevectorEstimator().run([(qc, cost, pts)]).result()[0].data.evs
    assert np.allclose(p, r, atol=1e-10)
