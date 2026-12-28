import numpy as np
import planck
from planck.gradient import adjoint_gradient
from planck.pauli import PauliSum
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize


def _hea_qiskit(n, reps):
    """Hardware-efficient ansatz: RY layer + linear CX entangler, x reps."""
    qc = QuantumCircuit(n)
    k = 0
    for _ in range(reps):
        for q in range(n):
            qc.ry(Parameter(f"t{k}"), q); k += 1
        for q in range(n - 1):
            qc.cx(q, q + 1)
    for q in range(n):
        qc.ry(Parameter(f"t{k}"), q); k += 1
    return qc


def _solve(h_spo, qc, x0):
    circuit = planck.Circuit.from_qiskit(qc)
    hs = PauliSum.from_qiskit(h_spo)

    def energy(theta):
        return hs.expectation(circuit.bind(theta).run())

    def grad(theta):
        return adjoint_gradient(circuit.bind(theta), hs)

    res = minimize(energy, x0, jac=grad, method="L-BFGS-B",
                   options={"maxiter": 500})
    return res.fun


def test_vqe_reaches_dense_ground_state():
    n = 3
    rng = np.random.default_rng(0)
    # Random Hermitian H as a real-coeff Pauli sum (guaranteed Hermitian).
    paulis = ["IIZ", "IZI", "ZII", "IXX", "XXI", "ZIZ", "IYY", "YIY"]
    coeffs = rng.normal(size=len(paulis))
    h = SparsePauliOp(paulis, coeffs)
    exact = float(np.linalg.eigvalsh(h.to_matrix())[0])
    qc = _hea_qiskit(n, reps=3)
    best = min(_solve(h, qc, rng.normal(size=qc.num_parameters))
               for _ in range(4))           # few restarts; HEA has local minima
    assert best - exact < 1e-3               # reach the true ground state


def _h2_hamiltonian():
    """Parity-reduced 2-qubit H2/STO-3G qubit Hamiltonian (near equilibrium).

    The canonical 2-qubit H2 operator (II/IZ/ZI/ZZ/XX form) widely used in VQE
    demonstrations. We assert VQE reaches its EXACT (dense-diagonalized) ground
    state to sub-mHa — proving the full forward+adjoint+optimizer stack on a real
    molecular Hamiltonian. (The physical FCI energy lives in a fixed
    particle-number sector; constraining to it is a consumer concern — e.g. the
    N-penalty operators a chemistry framework folds into H — and is out of the
    thin core's scope.)
    """
    return SparsePauliOp(
        ["II", "IZ", "ZI", "ZZ", "XX"],
        [-1.052373245772859, 0.39793742484318045, -0.39793742484318045,
         -0.01128010425623538, 0.18093119978423156])


def test_h2_vqe_reaches_exact_ground_state():
    h = _h2_hamiltonian()
    exact = float(np.linalg.eigvalsh(h.to_matrix())[0])
    qc = _hea_qiskit(2, reps=2)
    rng = np.random.default_rng(1)
    best = min(_solve(h, qc, rng.normal(size=qc.num_parameters))
               for _ in range(8))
    # Sub-mHa (< chemical accuracy, 1.6 mHa) to the exact ground state.
    assert abs(best - exact) < 1e-3
