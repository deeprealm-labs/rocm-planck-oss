"""2x2 / 4x4 gate matrices, Qiskit conventions (little-endian qargs basis)."""
import numpy as np


def X():
    return np.array([[0, 1], [1, 0]], dtype=np.complex128)


def H():
    return np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)


def RX(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def RY(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def RZ(theta):
    return np.array([[np.exp(-1j * theta / 2), 0],
                     [0, np.exp(1j * theta / 2)]], dtype=np.complex128)


def CX():
    # qargs (control, target): basis b = bit(target)<<1 | bit(control)
    return np.array([[1, 0, 0, 0],
                     [0, 0, 0, 1],
                     [0, 0, 1, 0],
                     [0, 1, 0, 0]], dtype=np.complex128)
