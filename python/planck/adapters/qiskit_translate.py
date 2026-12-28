"""Qiskit QuantumCircuit -> planck.Circuit.

Strategy: transpile to the closed basis
{rx, ry, rz, h, x, cx}. Then every parameterized gate is a single-qubit Pauli
rotation (adjoint generator = Pauli/2) and the only 2q gate is CX. Linear
ParameterExpressions become (param, coeff, const) tags. Anything else raises
(never a silently-wrong result).
"""
import numpy as np
from qiskit import transpile
from qiskit.circuit import ParameterExpression

from ..circuit import Circuit

BASIS = ["rx", "ry", "rz", "h", "x", "cx"]


def _linear_form(value, param_index):
    """value -> (param | None, coeff, const) for angle = coeff*theta + const."""
    if not isinstance(value, ParameterExpression) or not value.parameters:
        return None, 0.0, float(value)
    free = list(value.parameters)
    if len(free) > 1:
        raise NotImplementedError(
            f"one free parameter per gate angle supported, got {free}")
    theta = free[0]
    deriv = value.gradient(theta)
    if isinstance(deriv, ParameterExpression) and deriv.parameters:
        raise NotImplementedError(
            f"gate angle must be LINEAR in its parameter: {value}")
    coeff = float(deriv)
    const = float(value.assign(theta, 0.0))
    return param_index[theta], coeff, const


_BASIS_SET = frozenset(BASIS) | {"barrier"}


def _already_basis(qc):
    """True if every op is already in the closed basis (no transpile needed)."""
    return all(instr.operation.name in _BASIS_SET for instr in qc.data)


def circuit_from_qiskit(qc):
    # transpile() is expensive and called every VQE energy eval; skip it when the
    # circuit is already in the closed basis (e.g. an RY+CX hardware-efficient
    # ansatz). Correctness is unchanged — the ingestion loop below handles params,
    # global phase, and raises on anything outside the basis.
    tqc = qc if _already_basis(qc) else transpile(qc, basis_gates=BASIS, optimization_level=0)
    # Parameter order must match the binding convention: qc.parameters order.
    param_index = {p: i for i, p in enumerate(qc.parameters)}

    gp_param, gp_coeff, gp_const = _linear_form(tqc.global_phase, param_index)
    gp_terms = ((gp_param, gp_coeff),) if gp_param is not None else ()
    c = Circuit(tqc.num_qubits, n_params=len(param_index),
                global_phase=(gp_const, gp_terms))

    for instr in tqc.data:
        op = instr.operation
        qubits = tuple(tqc.find_bit(q).index for q in instr.qubits)
        if op.name in ("barrier",):
            continue
        if op.name in ("h", "x"):
            getattr(c, op.name)(qubits[0])
        elif op.name == "cx":
            c.cx(qubits[0], qubits[1])
        elif op.name in ("rx", "ry", "rz"):
            param, coeff, const = _linear_form(op.params[0], param_index)
            if param is None:
                getattr(c, op.name)(const, qubits[0])
            else:
                getattr(c, op.name)(None, qubits[0],
                                    param=param, coeff=coeff, const=const)
        else:
            raise NotImplementedError(
                f"gate '{op.name}' not in Planck basis after transpile")
    return c
