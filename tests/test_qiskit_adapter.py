"""Qiskit-ecosystem adapter: PlanckEstimator must be a faithful drop-in for Qiskit's
StatevectorEstimator, and the convenience functions must match Qiskit."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector

from planck.adapters.qiskit import PlanckEstimator, expectation, statevector


def _ansatz(n=4, reps=2):
    qc = QuantumCircuit(n)
    k = 0
    for _ in range(reps):
        for q in range(n):
            qc.ry(Parameter(f"t{k}"), q); k += 1
        for q in range(n - 1):
            qc.cx(q, q + 1)
    return qc


def _bound(n, reps, seed):
    qc = _ansatz(n, reps)
    return qc.assign_parameters(np.random.default_rng(seed).normal(size=qc.num_parameters))


def test_statevector_convenience():
    qc = _bound(3, 2, 0)
    assert np.allclose(statevector(qc), Statevector(qc).data, atol=1e-12)


def test_expectation_convenience():
    qc = _bound(4, 2, 1)
    op = SparsePauliOp(["ZZII", "IXXI", "IIZZ"], [0.5, -1.2, 0.8])
    ref = float(Statevector(qc).expectation_value(op).real)
    assert abs(expectation(qc, op) - ref) < 1e-10


def test_estimator_matches_qiskit_reference():
    qc = _ansatz(4, 3)
    op = SparsePauliOp(["ZIII", "IXXI", "ZZZZ", "IIYY"], [1.0, 0.4, -0.7, 0.3])
    rng = np.random.default_rng(2)
    params = rng.normal(size=(5, qc.num_parameters))   # 5 parameter sets (broadcast)

    planck_evs = PlanckEstimator().run([(qc, op, params)]).result()[0].data.evs
    ref_evs = StatevectorEstimator().run([(qc, op, params)]).result()[0].data.evs
    assert planck_evs.shape == ref_evs.shape == (5,)
    assert np.allclose(planck_evs, ref_evs, atol=1e-10)


def test_estimator_multiple_observables_broadcast():
    qc = _bound(3, 2, 3)
    obs = [SparsePauliOp("ZZZ"), SparsePauliOp("XXX"), SparsePauliOp("YIY")]
    planck_evs = PlanckEstimator().run([(qc, obs)]).result()[0].data.evs
    ref_evs = StatevectorEstimator().run([(qc, obs)]).result()[0].data.evs
    assert np.allclose(planck_evs, ref_evs, atol=1e-10)
