"""NumPy reference simulator — the executable spec for the hipStateVec kernels.

Mirrors the EXACT kernel algorithms (same bit-insertion index math, same Pauli
phase rule) so a failing HIP kernel can be diffed against readable Python.
Validated against Qiskit in test_reference.py; after that it is the primary
local debugging oracle. Conventions: Qiskit little-endian (qubit 0 = LSB).
"""
import numpy as np


def zero_state(n):
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0] = 1.0
    return psi


def apply_1q(psi, u, t):
    """Apply 2x2 unitary u to qubit t. Kernel: thread gid in [0, dim/2)."""
    psi = np.array(psi, dtype=np.complex128)
    gid = np.arange(psi.size >> 1)
    mlo = (1 << t) - 1
    i0 = ((gid & ~mlo) << 1) | (gid & mlo)      # insert 0-bit at position t
    i1 = i0 | (1 << t)
    a, b = psi[i0].copy(), psi[i1].copy()
    psi[i0] = u[0, 0] * a + u[0, 1] * b
    psi[i1] = u[1, 0] * a + u[1, 1] * b
    return psi


def apply_2q(psi, u, q0, q1):
    """Apply 4x4 unitary u to qargs [q0, q1] — Qiskit basis b = bit(q1)<<1 | bit(q0).

    Kernel: thread gid in [0, dim/4); insert 0-bits at lo then hi.
    """
    psi = np.array(psi, dtype=np.complex128)
    gid = np.arange(psi.size >> 2)
    lo, hi = min(q0, q1), max(q0, q1)
    mlo, mhi = (1 << lo) - 1, (1 << hi) - 1
    t = ((gid & ~mlo) << 1) | (gid & mlo)
    base = ((t & ~mhi) << 1) | (t & mhi)
    s0, s1 = 1 << q0, 1 << q1
    idx = [base, base | s0, base | s1, base | s0 | s1]
    a = [psi[i].copy() for i in idx]
    for r in range(4):
        psi[idx[r]] = u[r, 0] * a[0] + u[r, 1] * a[1] + u[r, 2] * a[2] + u[r, 3] * a[3]
    return psi


def pauli_masks(label):
    """Qiskit label (leftmost char = highest qubit) -> (x_mask, z_mask, y_count)."""
    n = len(label)
    xm = zm = yc = 0
    for k, ch in enumerate(label):
        q = n - 1 - k
        if ch in "XY":
            xm |= 1 << q
        if ch in "ZY":
            zm |= 1 << q
        if ch == "Y":
            yc += 1
        if ch not in "IXYZ":
            raise ValueError(f"bad Pauli label {label!r}")
    return xm, zm, yc


def apply_pauli(psi, xm, zm, yc):
    """P|psi>: (P psi)[j] = phase(i) * psi[i],  i = j ^ xm,
    phase(i) = i^(yc mod 4) * (-1)^popcount(i & zm)."""
    psi = np.asarray(psi, dtype=np.complex128)
    j = np.arange(psi.size)
    i = j ^ xm
    sign = 1.0 - 2.0 * (np.bitwise_count(i & zm) & 1)
    return (1j ** (yc & 3)) * sign * psi[i]


def expectation(psi, terms):
    """<psi|H|psi> for H = sum coeff * P. terms: list of (coeff, xm, zm, yc)."""
    psi = np.asarray(psi, dtype=np.complex128)
    return float(sum(c * np.vdot(psi, apply_pauli(psi, xm, zm, yc))
                     for c, xm, zm, yc in terms).real)
