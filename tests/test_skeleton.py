import numpy as np
import planck


def test_zero_state_roundtrips():
    sv = planck.StateVector(num_qubits=3)            # |000>
    data = sv.to_numpy()
    expected = np.zeros(8, dtype=np.complex128); expected[0] = 1.0
    assert data.dtype == np.complex128
    assert np.allclose(data, expected, atol=1e-12)
