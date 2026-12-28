// Host-side seam over the .hip kernels. Plain C++ (no HIP includes) so the
// pybind layer never sees GPU headers. All calls synchronize before returning.
// Device handle = raw device pointer to 2^n hipDoubleComplex amplitudes
// (bit-compatible with std::complex<double>).
#pragma once
#include <complex>
#include <cstdint>

namespace planck {
using idx_t = std::uint64_t;
using cplx  = std::complex<double>;

// dtype: 0 = complex128 (default, chemistry), 1 = complex64 (capacity/scaling).
// State + gate-apply support both; expectation/adjoint (Pauli/vdot) are complex128 only.
enum Dtype { DT_C128 = 0, DT_C64 = 1 };

void* sv_alloc(int n_qubits, int dtype);                       // alloc + set |0...0>
void  sv_free(void* d);
void  sv_to_host(const void* d, int n_qubits, int dtype, void* out);   // out matches dtype
void* sv_from_host(int n_qubits, int dtype, const void* h);    // h matches dtype
void  sv_apply_1q(void* d, int n_qubits, int dtype, int target, const cplx u[4]);
void  sv_apply_2q(void* d, int n_qubits, int dtype, int q0, int q1, const cplx u[16]);
void  sv_scale(void* d, int n_qubits, int dtype, cplx s);

// Batched circuit execution: apply `ngates` named gates in one call with a single
// final sync (eliminates the per-gate Python round-trip + device sync).
enum GateKind { G_RX = 0, G_RY = 1, G_RZ = 2, G_H = 3, G_X = 4, G_CX = 5, G_CZ = 6 };
void  sv_apply_gates(void* d, int n_qubits, int dtype, const int* kinds, const int* q0,
                     const int* q1, const double* params, int ngates);

// complex128-only (chemistry: expectation + adjoint gradient)
void* sv_alloc_null(int n_qubits);                  // alloc + all-zero (accumulator)
cplx  sv_pauli_expect(const void* d, int n_qubits, idx_t x_mask, idx_t z_mask, int y_count);
void  sv_pauli_accum(const void* psi, void* out, int n_qubits,
                     idx_t x_mask, idx_t z_mask, int y_count, cplx coeff);
void* sv_clone(const void* src, int n_qubits);
cplx  sv_vdot(const void* a, const void* b, int n_qubits);
}  // namespace planck
