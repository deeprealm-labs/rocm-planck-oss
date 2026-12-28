"""Run OpenQASM programs through planck — the format quantum explorers share circuits in."""
import numpy as np
import planck
import pytest
from qiskit.quantum_info import Statevector


def _match_qasm(qasm):
    got = planck.run_qasm(qasm)
    from planck.adapters.qiskit import circuit_from_qasm
    exp = Statevector(circuit_from_qasm(qasm)).data
    assert np.allclose(got, exp, atol=1e-10), f"max|Δ|={np.max(np.abs(got-exp)):.2e}"


def test_qasm2_ghz_plus_rotations():
    qasm = """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[4];
    h q[0];
    cx q[0],q[1];
    cx q[1],q[2];
    cx q[2],q[3];
    rz(0.7) q[1];
    ry(-1.2) q[3];
    cx q[0],q[3];
    """
    _match_qasm(qasm)


def test_qasm2_with_nonbasis_gates():
    # t, s, ccx, cu1, crz, ch — outside planck's basis -> exercises the transpile path
    qasm = """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[4];
    h q[0]; h q[1]; h q[2];
    t q[0]; s q[1];
    ccx q[0],q[1],q[2];
    cu1(0.6) q[2],q[3];
    crz(0.4) q[1],q[3];
    ch q[0],q[3];
    rz(1.1) q[3];
    """
    _match_qasm(qasm)


def test_qasm3_basic():
    pytest.importorskip("qiskit_qasm3_import")
    qasm = """OPENQASM 3;
    include "stdgates.inc";
    qubit[3] q;
    h q[0];
    cx q[0], q[1];
    rx(0.9) q[2];
    cz q[1], q[2];
    """
    _match_qasm(qasm)


def test_qasm_roundtrip_from_qiskit():
    # build in Qiskit, export to QASM2, run the QASM through planck, compare
    from qiskit import QuantumCircuit, qasm2
    qc = QuantumCircuit(3)
    qc.h(0); qc.cx(0, 1); qc.ry(0.5, 2); qc.cx(1, 2); qc.rz(-0.8, 0)
    qasm = qasm2.dumps(qc)
    assert np.allclose(planck.run_qasm(qasm), Statevector(qc).data, atol=1e-10)
