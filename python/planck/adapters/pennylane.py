"""PennyLane device backed by the planck GPU core — ``qml.device("planck.qubit")``.

Runs any PennyLane QNode's forward pass (expval / var / probs / state) on the ROCm/HIP
statevector core. There is no ROCm PennyLane device today; this is it.

Design: for each tape we decompose to <=2-wire ops, apply each op's matrix
(``qml.matrix(op)`` — first wire most-significant) to the planck state via
``apply_1q/apply_2q`` (Qiskit little-endian; see tests/reference.py), bit-reverse to
PennyLane's wire order, and reuse PennyLane's own ``measure(mp, state)`` to evaluate the
measurements — so results match ``default.qubit`` exactly. Gradients fall back to
PennyLane's parameter-shift (the device is a forward simulator); the cheap on-GPU adjoint
gradient stays available through the native ``planck.adjoint_gradient`` API.

``pennylane`` is imported lazily — planck never hard-depends on it.
"""
from __future__ import annotations

import numpy as np

from ..statevector import StateVector
from ._common import apply_op as _apply, bit_reverse_endianness as _bit_reverse_endianness


def _build_state(tape, wire_order, dtype):
    import pennylane as qml
    pos = {w: i for i, w in enumerate(wire_order)}
    n = len(wire_order)
    sv = StateVector(n, dtype=dtype)

    def apply_op(op):
        if len(op.wires) <= 2:
            u = np.ascontiguousarray(qml.matrix(op, wire_order=op.wires), dtype=np.complex128)
            _apply(sv, u, [pos[w] for w in op.wires])
        else:                                   # decompose anything wider than 2 wires
            for sub in op.decomposition():
                apply_op(sub)

    for op in tape.operations:
        apply_op(op)
    psi = _bit_reverse_endianness(sv.to_numpy(), n)   # -> PennyLane big-endian over wire_order
    return psi.reshape([2] * n) if n else psi


def _import_device_base():
    import pennylane as qml
    return qml.devices.Device


# Build the class lazily so importing this module doesn't require pennylane installed.
def _make_device_class():
    import pennylane as qml
    from pennylane.devices import Device
    from pennylane.devices.qubit import measure
    from pennylane.tape import QuantumScript

    class PlanckDevice(Device):
        """Exact-statevector PennyLane device on the rocm-planck GPU core."""

        name = "planck.qubit"

        def __init__(self, wires=None, shots=None, dtype: str = "complex128"):
            super().__init__(wires=wires, shots=shots)
            self._dtype = dtype

        def _execute_tape(self, tape):
            wire_order = list(self.wires) if self.wires is not None else list(tape.wires)
            state = _build_state(tape, wire_order, self._dtype)
            results = tuple(measure(mp, state) for mp in tape.measurements)
            return results[0] if len(results) == 1 else results

        def execute(self, circuits, execution_config=None):
            single = isinstance(circuits, QuantumScript)
            tapes = (circuits,) if single else tuple(circuits)
            out = tuple(self._execute_tape(t) for t in tapes)
            return out[0] if single else out

    return PlanckDevice


# Public name: instantiate on first access (so `from planck.adapters.pennylane import
# PlanckDevice` works, and the entry point `planck.qubit` resolves here).
def PlanckDevice(*args, **kwargs):
    """Construct the planck PennyLane device. ``qml.device('planck.qubit', wires=n)``
    routes here via the entry point; or call ``PlanckDevice(wires=n)`` directly."""
    cls = _make_device_class()
    return cls(*args, **kwargs)
