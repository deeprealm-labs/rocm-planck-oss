"""Qiskit-ecosystem surface for planck — let any explorer run their circuit on the
GPU core without touching the native API.

- ``statevector(qc)``        : |psi> for a Qiskit circuit, as np.ndarray
- ``expectation(qc, obs)``   : <psi|obs|psi> for a SparsePauliOp
- ``PlanckEstimator``        : a drop-in Qiskit EstimatorV2 primitive (VQE/QAOA libraries
                               consume `Estimator`; this routes them onto planck).

The Estimator mirrors qiskit's reference StatevectorEstimator pub-handling exactly and
only swaps the statevector + expectation computation for planck.
"""
from __future__ import annotations

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from ..circuit import Circuit
from ..pauli import PauliSum

# The EstimatorV2 primitive + its PUB/result containers are a Qiskit >= 1.2 API and
# their module paths shifted across versions. Import defensively so a version mismatch
# yields a clear, actionable error at *use* time (not an obscure import crash). The
# convenience functions below need none of this and work on any qiskit with quantum_info.
try:
    from qiskit.primitives import BaseEstimatorV2
    from qiskit.primitives.containers import DataBin, PrimitiveResult, PubResult
    from qiskit.primitives.containers.estimator_pub import EstimatorPub
    from qiskit.primitives.primitive_job import PrimitiveJob
    _ESTIMATOR_OK = True
    _ESTIMATOR_ERR = None
    _EstimatorBase = BaseEstimatorV2
except Exception as _e:  # pragma: no cover - exercised only on incompatible qiskit
    _ESTIMATOR_OK = False
    _ESTIMATOR_ERR = _e
    _EstimatorBase = object


def statevector(qc) -> np.ndarray:
    """Final |psi> of a (bound) Qiskit QuantumCircuit, computed on the GPU core."""
    if qc.num_parameters:
        raise ValueError("circuit has unbound parameters; assign them first")
    return Circuit.from_qiskit(qc).run().to_numpy()


def circuit_from_qasm(qasm: str):
    """Parse an OpenQASM 2 or 3 program (auto-detected) into a Qiskit circuit."""
    if "OPENQASM 3" in qasm:
        from qiskit.qasm3 import loads
    else:
        from qiskit.qasm2 import loads
    return loads(qasm)


def run_qasm(qasm: str) -> np.ndarray:
    """Statevector of an OpenQASM 2/3 program, computed on the GPU core."""
    return statevector(circuit_from_qasm(qasm))


def expectation(qc, observable) -> float:
    """<psi|observable|psi> for a (bound) circuit and a SparsePauliOp (or label)."""
    if not isinstance(observable, SparsePauliOp):
        observable = SparsePauliOp(observable)
    sv = Circuit.from_qiskit(qc).run()
    return PauliSum.from_qiskit(observable).expectation(sv)


class PlanckEstimator(_EstimatorBase):
    """Qiskit EstimatorV2 primitive backed by the planck GPU core.

    Usage (drop-in for qiskit's Estimator in VQE/QAOA code)::

        est = PlanckEstimator()
        result = est.run([(circuit, observable, parameter_values)]).result()
        result[0].data.evs   # expectation value(s)
    """

    def __init__(self, *, default_precision: float = 0.0):
        if not _ESTIMATOR_OK:
            raise RuntimeError(
                "PlanckEstimator needs Qiskit's EstimatorV2 primitive API (qiskit>=1.2). "
                f"Could not import it on this Qiskit version: {_ESTIMATOR_ERR}. "
                "The statevector()/expectation()/run_circuit() helpers still work."
            )
        self._default_precision = default_precision

    @property
    def default_precision(self) -> float:
        return self._default_precision

    def run(self, pubs, *, precision=None):
        if precision is None:
            precision = self._default_precision
        coerced = [EstimatorPub.coerce(p, precision) for p in pubs]
        job = PrimitiveJob(self._run, coerced)
        job._submit()
        return job

    def _run(self, pubs):
        return PrimitiveResult([self._run_pub(p) for p in pubs], metadata={"version": 2})

    def _run_pub(self, pub: EstimatorPub) -> PubResult:
        circuit = pub.circuit
        observables = pub.observables
        parameter_values = pub.parameter_values
        precision = pub.precision
        bound_circuits = parameter_values.bind_all(circuit)
        bc_circuits, bc_obs = np.broadcast_arrays(bound_circuits, observables)
        evs = np.zeros_like(bc_circuits, dtype=np.float64)
        stds = np.zeros_like(bc_circuits, dtype=np.float64)
        # cache one planck state per distinct bound circuit (observables broadcast over it)
        state_cache = {}
        for index in np.ndindex(*bc_circuits.shape):
            bound = bc_circuits[index]
            key = id(bound)
            sv = state_cache.get(key)
            if sv is None:
                sv = Circuit.from_qiskit(bound).run()
                state_cache[key] = sv
            obs = bc_obs[index]
            paulis, coeffs = zip(*obs.items())
            evs[index] = PauliSum.from_qiskit(SparsePauliOp(list(paulis), list(coeffs))).expectation(sv)
        data = DataBin(evs=evs, stds=stds, shape=evs.shape)
        return PubResult(data, metadata={"target_precision": precision,
                                         "circuit_metadata": pub.circuit.metadata})
