#!/usr/bin/env python
"""Push the core to its limits and find where it needs work.

Probes: capacity ceiling (graceful failure past 33 qubits), deep-circuit throughput,
many-term Hamiltonian expectation (chemistry Hamiltonians have thousands of terms),
and the adjoint gradient at scale.
"""
import time
import numpy as np

import planck
import planck.gates as g
from planck.circuit import Circuit
from planck.gradient import adjoint_gradient
from planck.pauli import PauliSum
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter


def sec(t):
    print(f"\n### {t} ###", flush=True)


sec("1. capacity ceiling (n=34 = 274 GB > 192 GB should fail GRACEFULLY, not crash)")
for n in (32, 33, 34):
    gb = (2 ** n) * 16 / 1e9
    try:
        t = time.perf_counter()
        sv = planck.StateVector(n)
        dt = time.perf_counter() - t
        print(f"n={n} ({gb:.0f} GB): alloc+init OK in {dt:.2f}s", flush=True)
        del sv
    except Exception as e:
        print(f"n={n} ({gb:.0f} GB): graceful {type(e).__name__}: {str(e)[:70]}", flush=True)


sec("2. deep-circuit throughput (realistic depth)")
for n, ngates in [(26, 1000), (29, 500)]:
    rng = np.random.default_rng(0)
    c = Circuit(n)
    for _ in range(ngates):
        q = int(rng.integers(0, n))
        c.ry(float(rng.uniform(-3, 3)), q)
        if rng.integers(0, 2):
            c.cx(q, (q + 1) % n)
    t = time.perf_counter()
    c.run()
    dt = time.perf_counter() - t
    print(f"n={n}, {len(c.ops)} gates: {dt:.2f}s = {dt/len(c.ops)*1e3:.3f} ms/gate", flush=True)


sec("3. many-term Hamiltonian expectation (chemistry H = thousands of terms)")
n = 22
psi = planck.StateVector(n)  # |0...0>
for nterms in (1000, 5000, 20000):
    rng = np.random.default_rng(1)
    labels = ["".join(rng.choice(list("IXYZ"), size=n)) for _ in range(nterms)]
    coeffs = rng.normal(size=nterms)
    H = PauliSum(labels, coeffs)
    t = time.perf_counter()
    H.expectation(psi)
    dt = time.perf_counter() - t
    print(f"n={n}, {nterms:>5} terms: {dt:.2f}s = {dt/nterms*1e3:.3f} ms/term "
          f"(each term = full pass over 2^{n})", flush=True)


sec("4. adjoint gradient at scale (forward + backward + N generator applies)")
for n, layers in [(20, 4), (24, 3)]:
    qc = QuantumCircuit(n)
    k = 0
    for _ in range(layers):
        for q in range(n):
            qc.ry(Parameter(f"t{k}"), q); k += 1
        for q in range(n - 1):
            qc.cx(q, q + 1)
    circ = Circuit.from_qiskit(qc)
    h = PauliSum(["Z" * n, "X" + "I" * (n - 1)], [1.0, 0.5])
    theta = np.random.default_rng(2).uniform(-3, 3, size=circ.n_params)
    t = time.perf_counter()
    grad = adjoint_gradient(circ.bind(theta), h)
    dt = time.perf_counter() - t
    print(f"n={n}, {circ.n_params} params, {len(circ.ops)} gates: full gradient {dt:.2f}s", flush=True)

print("\n### LIMITS PUSH DONE ###", flush=True)
