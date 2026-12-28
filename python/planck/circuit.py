"""Backend-neutral gate-list IR. Closed basis: rx, ry, rz, h, x, cx.

Parameterized ops record (param, coeff, const): angle = coeff * theta[param] + const
— the linear ParameterExpression form supported for the chain rule (chain-rule
coefficient = coeff). Fixed ops carry their matrix.
"""
from dataclasses import dataclass

import numpy as np

from . import gates
from .statevector import StateVector

_ROTATIONS = {"rx": gates.RX, "ry": gates.RY, "rz": gates.RZ}


@dataclass
class Op:
    name: str                 # 'rx' | 'ry' | 'rz' | 'h' | 'x' | 'cx'
    qubits: tuple             # (t,) or (control, target) for cx
    angle: float | None = None    # bound numeric angle (rotations)
    param: int | None = None      # parameter index; None = fixed gate
    coeff: float = 1.0            # d(angle)/d(theta[param])
    const: float = 0.0            # angle = coeff*theta + const

    def matrix(self):
        if self.name in _ROTATIONS:
            if self.angle is None:
                raise ValueError(f"unbound rotation {self.name} (param {self.param})")
            return _ROTATIONS[self.name](self.angle)
        return {"h": gates.H, "x": gates.X, "cx": gates.CX}[self.name]()


class Circuit:
    def __init__(self, n_qubits, n_params=0, global_phase=(0.0, ())):
        self.n_qubits = int(n_qubits)
        self.n_params = int(n_params)
        # global phase as a linear form: const + sum(coeff * theta[param])
        self.global_phase_const, self.global_phase_terms = global_phase
        self.ops: list[Op] = []

    def _rot(self, name, angle, q, param=None, coeff=1.0, const=0.0):
        if param is None and angle is None:
            raise ValueError("rotation needs an angle or a param tag")
        a = None if param is not None and angle is None else angle
        self.ops.append(Op(name, (int(q),), angle=a, param=param,
                           coeff=float(coeff), const=float(const)))
        return self

    def rx(self, angle, q, **kw): return self._rot("rx", angle, q, **kw)
    def ry(self, angle, q, **kw): return self._rot("ry", angle, q, **kw)
    def rz(self, angle, q, **kw): return self._rot("rz", angle, q, **kw)

    def h(self, q):
        self.ops.append(Op("h", (int(q),))); return self

    def x(self, q):
        self.ops.append(Op("x", (int(q),))); return self

    def cx(self, control, target):
        self.ops.append(Op("cx", (int(control), int(target)))); return self

    def bind(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.n_params,):
            raise ValueError(f"expected {self.n_params} parameters, got {theta.shape}")
        gp = self.global_phase_const + sum(c * theta[p]
                                           for p, c in self.global_phase_terms)
        out = Circuit(self.n_qubits, self.n_params, (gp, ()))
        for op in self.ops:
            angle = op.angle
            if op.param is not None:
                angle = op.coeff * theta[op.param] + op.const
            out.ops.append(Op(op.name, op.qubits, angle=angle, param=op.param,
                              coeff=op.coeff, const=op.const))
        return out

    # Gate-kind codes — must match GateKind in src/hipstatevec/include/.../device_api.hpp
    _KIND = {"rx": 0, "ry": 1, "rz": 2, "h": 3, "x": 4, "cx": 5, "cz": 6}

    def run(self, sv=None):
        """Apply all ops to |0...0> (or to sv in place) in ONE batched device call
        (single sync for the whole circuit). Circuit must be bound."""
        if sv is None:
            sv = StateVector(self.n_qubits)
        if self.ops:
            ng = len(self.ops)
            kinds = np.empty(ng, dtype=np.int32)
            q0 = np.zeros(ng, dtype=np.int32)
            q1 = np.zeros(ng, dtype=np.int32)
            params = np.zeros(ng, dtype=np.float64)
            for i, op in enumerate(self.ops):
                if op.name not in self._KIND:
                    raise NotImplementedError(f"gate '{op.name}' not batchable")
                if op.name in _ROTATIONS and op.angle is None:
                    raise ValueError(f"unbound rotation {op.name} (param {op.param})")
                kinds[i] = self._KIND[op.name]
                q0[i] = op.qubits[0]
                if len(op.qubits) > 1:
                    q1[i] = op.qubits[1]
                if op.angle is not None:
                    params[i] = op.angle
            sv.apply_gates(kinds, q0, q1, params)
        if self.global_phase_const:
            sv.scale(np.exp(1j * self.global_phase_const))
        return sv

    @classmethod
    def from_qiskit(cls, qc):
        from .adapters.qiskit_translate import circuit_from_qiskit
        return circuit_from_qiskit(qc)
