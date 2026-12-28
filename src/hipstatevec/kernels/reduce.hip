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

__global__ void k_vdot(const amp_t* a, const amp_t* b, idx_t dim, double* partial){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  double re_acc = 0.0, im_acc = 0.0;
  for (idx_t i = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; i < dim; i += stride){
    amp_t p = hipCmul(hipConj(a[i]), b[i]);
    re_acc += hipCreal(p); im_acc += hipCimag(p);
  }
  atomicAdd(&partial[0], re_acc);
  atomicAdd(&partial[1], im_acc);
}

cplx sv_vdot(const void* a, const void* b, int n){
  idx_t dim = dim_of(n);
  double h[2] = {0.0, 0.0};
  double* dp = nullptr;
  check(hipMalloc(&dp, 2 * sizeof(double)), "hipMalloc(partial)");
  check(hipMemset(dp, 0, 2 * sizeof(double)), "memset");
  hipLaunchKernelGGL(k_vdot, dim3(grid_for(dim)), dim3(256), 0, 0,
                     static_cast<const amp_t*>(a), static_cast<const amp_t*>(b),
                     dim, dp);
  check(hipGetLastError(), "k_vdot");
  check(hipMemcpy(h, dp, 2 * sizeof(double), hipMemcpyDeviceToHost), "D2H");
  check(hipFree(dp), "hipFree");
  return cplx(h[0], h[1]);
}
}  // namespace planck
