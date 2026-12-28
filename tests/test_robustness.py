"""Robustness / error-handling — planck must fail cleanly and stay usable, so a
quantum explorer's session survives mistakes."""
import numpy as np
import planck
import planck.gates as g
import pytest


def test_oom_is_catchable_and_non_poisoning():
    """An over-large allocation raises RuntimeError (not SIGABRT) and does NOT poison
    the device — subsequent work succeeds."""
    with pytest.raises(RuntimeError):
        planck.StateVector(40)              # 2^40 * 16 B = 16 TB -> OOM
    sv = planck.StateVector(10).apply_1q(g.H(), 0)
    assert np.count_nonzero(np.abs(sv.to_numpy()) > 1e-9) == 2


def test_bad_unitary_shape_raises():
    sv = planck.StateVector(2)
    with pytest.raises(Exception):
        sv.apply_1q(np.eye(3), 0)           # not 2x2
    with pytest.raises(Exception):
        sv.apply_2q(np.eye(2), 0, 1)        # not 4x4


def test_non_power_of_two_from_numpy_raises():
    with pytest.raises(Exception):
        planck.StateVector.from_numpy(np.ones(6, dtype=complex))


def test_unbound_circuit_run_raises():
    from planck.circuit import Circuit
    c = Circuit(2, n_params=1)
    c.ry(None, 0, param=0)                   # left unbound
    with pytest.raises(Exception):
        c.run()


def test_repeated_alloc_free_no_leak():
    """Many alloc/free cycles must not exhaust memory (frees actually return)."""
    for _ in range(200):
        planck.StateVector(16).apply_1q(g.X(), 0).to_numpy()   # 1 MB each, must be freed


@pytest.mark.parametrize("n", [-1, 41, 60, 64])
def test_out_of_range_qubit_count_rejected(n):
    from planck import _core
    with pytest.raises(ValueError):
        _core.SV(n)
    with pytest.raises(ValueError):
        _core.SV.alloc_null(n)
