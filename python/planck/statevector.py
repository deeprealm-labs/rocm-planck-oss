import numpy as np

from . import _core


_DTYPE_CODE = {"complex128": 0, "complex64": 1}
_CODE_DTYPE = {0: np.complex128, 1: np.complex64}


class StateVector:
    """Device-resident 2^n statevector. dtype='complex128' (default, chemistry) or
    'complex64' (capacity/scaling: 34 qubits in 192 GB, ~2x bandwidth). Expectation
    and the adjoint gradient require complex128."""

    def __init__(self, num_qubits, dtype="complex128"):
        self.num_qubits = int(num_qubits)
        code = _DTYPE_CODE[str(dtype)] if not isinstance(dtype, int) else int(dtype)
        self._sv = _core.SV(self.num_qubits, code)

    @property
    def dtype(self):
        return _CODE_DTYPE[self._sv.dtype]

    def to_numpy(self):
        return np.asarray(self._sv.to_numpy())

    @classmethod
    def from_numpy(cls, arr):
        arr = np.asarray(arr)
        if arr.dtype != np.complex64:                 # default to complex128
            arr = np.ascontiguousarray(arr, dtype=np.complex128)
        else:
            arr = np.ascontiguousarray(arr)
        obj = cls.__new__(cls)
        obj._sv = _core.SV.from_numpy(arr)
        obj.num_qubits = obj._sv.num_qubits
        return obj

    def apply_1q(self, u, target):
        u = np.ascontiguousarray(u, dtype=np.complex128)
        self._sv.apply_1q(u, int(target))
        return self

    def apply_2q(self, u, q0, q1):
        u = np.ascontiguousarray(u, dtype=np.complex128)
        self._sv.apply_2q(u, int(q0), int(q1))
        return self

    def apply_gates(self, kinds, q0, q1, params):
        """Apply a whole circuit of named gates in one call (single device sync).

        kinds: int codes (GateKind); q0/q1: int qubit indices; params: float angles.
        """
        self._sv.apply_gates(
            np.ascontiguousarray(kinds, dtype=np.int32),
            np.ascontiguousarray(q0, dtype=np.int32),
            np.ascontiguousarray(q1, dtype=np.int32),
            np.ascontiguousarray(params, dtype=np.float64))
        return self

    def scale(self, s):
        self._sv.scale(complex(s))
        return self

    def vdot(self, other):
        return complex(self._sv.vdot(other._sv))

    def copy(self):
        obj = StateVector.__new__(StateVector)
        obj.num_qubits = self.num_qubits
        obj._sv = self._sv.clone()
        return obj
