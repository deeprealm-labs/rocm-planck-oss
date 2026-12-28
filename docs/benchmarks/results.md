# Benchmark results

Hardware: AMD Instinct MI300X (gfx942), ROCm 7.2.0, 192 GB HBM. Measured 2026-06-12.

## Capacity and bandwidth (1-qubit gate, complex128)

Effective bandwidth = 2 * 2^n * 16 B / time per gate.

| qubits | statevector | per gate | effective bandwidth |
|-------:|------------:|---------:|--------------------:|
| 28 | 4.29 GB | 2.32 ms | 3.70 TB/s |
| 30 | 17.2 GB | 9.16 ms | 3.75 TB/s |
| 31 | 34.4 GB | 18.3 ms | 3.75 TB/s |
| 32 | 68.7 GB | 36.7 ms | 3.74 TB/s |
| 33 | 137.4 GB | 68.7 ms | 4.00 TB/s |

complex64 reaches 34 qubits (137.4 GB) at 4.00 TB/s.

## Forward simulation vs Qiskit `Statevector` on CPU

RY+CX circuit, depth 4n, results identical to 1e-10. Host CPU: 20 vCPU.

| qubits | planck | Qiskit CPU | speedup |
|-------:|-------:|-----------:|--------:|
| 18 | 2.0 ms | 248 ms | 126x |
| 20 | 5.9 ms | 775 ms | 131x |
| 22 | 22 ms | 4.4 s | 202x |
| 24 | 70 ms | 32 s | 462x |
| 26 | 255 ms | 146 s | 572x |

Below about 16 qubits the two are roughly on par, and planck can be slower: per-gate launch
overhead outweighs the compute.
