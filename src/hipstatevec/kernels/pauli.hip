#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include "hipstatevec/device_api.hpp"

namespace planck {
using amp_t = hipDoubleComplex;
void check(hipError_t e, const char* what);
inline idx_t dim_of(int n){ return idx_t(1) << n; }
constexpr unsigned PLANCK_GRID_CAP = 65535;
inline unsigned grid_for(idx_t work){
  idx_t b = (work + 255) / 256;
  return b < PLANCK_GRID_CAP ? unsigned(b) : PLANCK_GRID_CAP;
}

// phase(i) = i^(yq) * (-1)^popcount(i & zmask), yq = y_count mod 4
__device__ inline amp_t pauli_phase_times(amp_t a, idx_t i, idx_t zmask, int yq){
  double sign = (__popcll(i & zmask) & 1) ? -1.0 : 1.0;
  double re = sign * hipCreal(a), im = sign * hipCimag(a);
  switch (yq){
    case 0:  return make_hipDoubleComplex(re, im);
    case 1:  return make_hipDoubleComplex(-im, re);    // * i
    case 2:  return make_hipDoubleComplex(-re, -im);   // * -1
    default: return make_hipDoubleComplex(im, -re);    // * -i
  }
}

// partial[0] += Re, partial[1] += Im of conj(v[j]) * (P v)[j]
__global__ void k_pauli_expect(const amp_t* v, idx_t dim, idx_t xmask, idx_t zmask,
                               int yq, double* partial){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  double re_acc = 0.0, im_acc = 0.0;
  for (idx_t j = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; j < dim; j += stride){
    idx_t i = j ^ xmask;
    amp_t prod = hipCmul(hipConj(v[j]), pauli_phase_times(v[i], i, zmask, yq));
    re_acc += hipCreal(prod); im_acc += hipCimag(prod);
  }
  atomicAdd(&partial[0], re_acc);   // one atomic per thread, not per element
  atomicAdd(&partial[1], im_acc);
}

// out[j] += coeff * (P psi)[j]
__global__ void k_pauli_accum(const amp_t* psi, amp_t* out, idx_t dim,
                              idx_t xmask, idx_t zmask, int yq, amp_t coeff){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  for (idx_t j = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; j < dim; j += stride){
    idx_t i = j ^ xmask;
    amp_t pv = pauli_phase_times(psi[i], i, zmask, yq);
    out[j] = hipCadd(out[j], hipCmul(coeff, pv));
  }
}

cplx sv_pauli_expect(const void* d, int n, idx_t xmask, idx_t zmask, int y_count){
  idx_t dim = dim_of(n);
  double h[2] = {0.0, 0.0};
  double* dp = nullptr;
  check(hipMalloc(&dp, 2 * sizeof(double)), "hipMalloc(partial)");
  check(hipMemset(dp, 0, 2 * sizeof(double)), "memset");
  hipLaunchKernelGGL(k_pauli_expect, dim3(grid_for(dim)), dim3(256), 0, 0,
                     static_cast<const amp_t*>(d), dim, xmask, zmask,
                     y_count & 3, dp);
  check(hipGetLastError(), "k_pauli_expect");
  check(hipMemcpy(h, dp, 2 * sizeof(double), hipMemcpyDeviceToHost), "D2H");
  check(hipFree(dp), "hipFree");
  return cplx(h[0], h[1]);
}

void sv_pauli_accum(const void* psi, void* out, int n, idx_t xmask, idx_t zmask,
                    int y_count, cplx coeff){
  idx_t dim = dim_of(n);
  hipLaunchKernelGGL(k_pauli_accum, dim3(grid_for(dim)), dim3(256), 0, 0,
                     static_cast<const amp_t*>(psi), static_cast<amp_t*>(out), dim,
                     xmask, zmask, y_count & 3,
                     make_hipDoubleComplex(coeff.real(), coeff.imag()));
  check(hipGetLastError(), "k_pauli_accum");
  check(hipDeviceSynchronize(), "sync");
}
}  // namespace planck
