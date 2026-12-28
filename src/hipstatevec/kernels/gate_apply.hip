#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include "hipstatevec/device_api.hpp"
#include "hipstatevec/cops.hpp"
#include <cmath>
#include <stdexcept>

namespace planck {
void check(hipError_t e, const char* what);          // statevector.hip
inline idx_t dim_of(int n){ return idx_t(1) << n; }
constexpr unsigned PLANCK_GRID_CAP = 65535;
inline unsigned grid_for(idx_t work){
  idx_t b = (work + 255) / 256;
  return b < PLANCK_GRID_CAP ? unsigned(b) : PLANCK_GRID_CAP;
}

// u = [u00,u01,u10,u11] row-major. Thread strides over amplitude pairs; pairs i0
// (bit t = 0) with i1. Grid-stride loop so the grid is independent of 2^n.
template <class T>
__global__ void k_apply_1q(T* v, idx_t half, int t, T u00, T u01, T u10, T u11){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  idx_t one_t = idx_t(1) << t;
  idx_t mlo = one_t - 1;
  for (idx_t gid = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; gid < half; gid += stride){
    idx_t i0 = ((gid & ~mlo) << 1) | (gid & mlo);    // insert 0-bit at t
    idx_t i1 = i0 | one_t;
    T a = v[i0], b = v[i1];
    v[i0] = cadd(cmul(u00, a), cmul(u01, b));
    v[i1] = cadd(cmul(u10, a), cmul(u11, b));
  }
}

// 16-entry row-major u on basis b = bit(q1)<<1 | bit(q0)  (Qiskit qargs [q0,q1]).
template <class T>
__global__ void k_apply_2q(T* v, idx_t quarter, int q0, int q1, const T* u){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  int lo = q0 < q1 ? q0 : q1, hi = q0 < q1 ? q1 : q0;
  idx_t mlo = (idx_t(1) << lo) - 1, mhi = (idx_t(1) << hi) - 1;
  idx_t s0 = idx_t(1) << q0, s1 = idx_t(1) << q1;
  for (idx_t gid = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; gid < quarter; gid += stride){
    idx_t t    = ((gid & ~mlo) << 1) | (gid & mlo);   // insert 0-bit at lo
    idx_t base = ((t & ~mhi) << 1) | (t & mhi);       // insert 0-bit at hi
    idx_t I[4] = { base, base | s0, base | s1, base | s0 | s1 };
    T a0 = v[I[0]], a1 = v[I[1]], a2 = v[I[2]], a3 = v[I[3]];
    for (int r = 0; r < 4; ++r){
      T acc = cmul(u[4*r + 0], a0);
      acc = cadd(acc, cmul(u[4*r + 1], a1));
      acc = cadd(acc, cmul(u[4*r + 2], a2));
      acc = cadd(acc, cmul(u[4*r + 3], a3));
      v[I[r]] = acc;
    }
  }
}

// CX fast path: where control bit = 1, swap the target-bit pair (process at target=0).
template <class T>
__global__ void k_cx(T* v, idx_t dim, int control, int target){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  idx_t cm = idx_t(1) << control, tm = idx_t(1) << target;
  for (idx_t i = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; i < dim; i += stride){
    if ((i & cm) && !(i & tm)){
      idx_t j = i | tm;
      T tmp = v[i]; v[i] = v[j]; v[j] = tmp;
    }
  }
}
// CZ fast path: phase -1 where both bits are 1.
template <class T>
__global__ void k_cz(T* v, idx_t dim, int qa, int qb){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  idx_t am = idx_t(1) << qa, bm = idx_t(1) << qb;
  for (idx_t i = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; i < dim; i += stride){
    if ((i & am) && (i & bm)) v[i] = mkc<T>(-creal_(v[i]), -cimag_(v[i]));
  }
}

template <class T>
static void apply_1q_impl(void* d, int n, int target, const cplx u[4]){
  idx_t half = dim_of(n) >> 1;
  auto c = [](cplx z){ return mkc<T>(z.real(), z.imag()); };
  hipLaunchKernelGGL(k_apply_1q<T>, dim3(grid_for(half)), dim3(256), 0, 0,
                     static_cast<T*>(d), half, target, c(u[0]), c(u[1]), c(u[2]), c(u[3]));
  check(hipGetLastError(), "k_apply_1q");
  check(hipDeviceSynchronize(), "sync");
}
void sv_apply_1q(void* d, int n, int dt, int target, const cplx u[4]){
  if (dt == DT_C64) apply_1q_impl<hipFloatComplex>(d, n, target, u);
  else              apply_1q_impl<hipDoubleComplex>(d, n, target, u);
}

template <class T>
static void apply_2q_impl(void* d, int n, int q0, int q1, const cplx u[16]){
  idx_t quarter = dim_of(n) >> 2;
  T hu[16]; for (int i = 0; i < 16; ++i) hu[i] = mkc<T>(u[i].real(), u[i].imag());
  T* du = nullptr;
  check(hipMalloc(&du, 16 * sizeof(T)), "hipMalloc(u)");
  check(hipMemcpy(du, hu, 16 * sizeof(T), hipMemcpyHostToDevice), "H2D(u)");
  hipLaunchKernelGGL(k_apply_2q<T>, dim3(grid_for(quarter)), dim3(256), 0, 0,
                     static_cast<T*>(d), quarter, q0, q1, du);
  check(hipGetLastError(), "k_apply_2q");
  check(hipDeviceSynchronize(), "sync");
  check(hipFree(du), "hipFree");
}
void sv_apply_2q(void* d, int n, int dt, int q0, int q1, const cplx u[16]){
  if (dt == DT_C64) apply_2q_impl<hipFloatComplex>(d, n, q0, q1, u);
  else              apply_2q_impl<hipDoubleComplex>(d, n, q0, q1, u);
}

// Apply a whole circuit of named gates in ONE call: launch every kernel on the
// stream with NO intermediate sync, then a single sync + error check at the end.
template <class T>
static void apply_gates_impl(void* dv, int n, const int* kinds, const int* q0,
                             const int* q1, const double* params, int ngates){
  T* v = static_cast<T*>(dv);
  idx_t dim = dim_of(n), half = dim >> 1;
  const double R2 = 0.70710678118654752440;  // 1/sqrt(2)
  for (int g = 0; g < ngates; ++g){
    double th = params[g];
    double c = std::cos(th * 0.5), s = std::sin(th * 0.5);
    auto L1 = [&](T u00, T u01, T u10, T u11){
      hipLaunchKernelGGL(k_apply_1q<T>, dim3(grid_for(half)), dim3(256), 0, 0,
                         v, half, q0[g], u00, u01, u10, u11);
    };
    switch (kinds[g]){
      case G_RX: L1(mkc<T>(c,0), mkc<T>(0,-s), mkc<T>(0,-s), mkc<T>(c,0)); break;
      case G_RY: L1(mkc<T>(c,0), mkc<T>(-s,0), mkc<T>(s,0),  mkc<T>(c,0)); break;
      case G_RZ: L1(mkc<T>(c,-s), mkc<T>(0,0), mkc<T>(0,0),  mkc<T>(c,s)); break;
      case G_H:  L1(mkc<T>(R2,0), mkc<T>(R2,0), mkc<T>(R2,0), mkc<T>(-R2,0)); break;
      case G_X:  L1(mkc<T>(0,0), mkc<T>(1,0), mkc<T>(1,0), mkc<T>(0,0)); break;
      case G_CX: hipLaunchKernelGGL(k_cx<T>, dim3(grid_for(dim)), dim3(256), 0, 0, v, dim, q0[g], q1[g]); break;
      case G_CZ: hipLaunchKernelGGL(k_cz<T>, dim3(grid_for(dim)), dim3(256), 0, 0, v, dim, q0[g], q1[g]); break;
      default: throw std::runtime_error("sv_apply_gates: unknown gate kind");
    }
  }
  check(hipGetLastError(), "sv_apply_gates");
  check(hipDeviceSynchronize(), "sync");   // ONE sync for the entire circuit
}
void sv_apply_gates(void* d, int n, int dt, const int* kinds, const int* q0,
                    const int* q1, const double* params, int ngates){
  if (dt == DT_C64) apply_gates_impl<hipFloatComplex>(d, n, kinds, q0, q1, params, ngates);
  else              apply_gates_impl<hipDoubleComplex>(d, n, kinds, q0, q1, params, ngates);
}
}  // namespace planck
