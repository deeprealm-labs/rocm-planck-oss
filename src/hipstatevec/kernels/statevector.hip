#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include "hipstatevec/device_api.hpp"
#include "hipstatevec/cops.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>

namespace planck {

// Throw on device error (was abort()): pybind translates std::runtime_error to a
// Python RuntimeError, so a bad launch is catchable instead of SIGABRT'ing the process.
// Clear the sticky error first so a caught failure (e.g. an OOM on an over-large alloc)
// doesn't poison subsequent allocations in the same process.
void check(hipError_t e, const char* what){
  if (e != hipSuccess){
    hipGetLastError();   // reset sticky error state -> device remains usable after throw
    throw std::runtime_error(std::string("planck: ") + what + " failed: "
                             + hipGetErrorString(e));
  }
}
inline idx_t dim_of(int n){ return idx_t(1) << n; }
constexpr unsigned PLANCK_GRID_CAP = 65535;
inline unsigned grid_for(idx_t work){
  idx_t b = (work + 255) / 256;
  return b < PLANCK_GRID_CAP ? unsigned(b) : PLANCK_GRID_CAP;
}
inline size_t elemsize(int dt){
  return dt == DT_C64 ? sizeof(hipFloatComplex) : sizeof(hipDoubleComplex);
}

template <class T>
__global__ void k_set_zero_state(T* v, idx_t dim){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  for (idx_t i = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; i < dim; i += stride)
    v[i] = mkc<T>(i == 0 ? 1.0 : 0.0, 0.0);
}

template <class T>
static void* alloc_impl(int n){
  idx_t dim = dim_of(n);
  T* d = nullptr;
  check(hipMalloc(&d, dim * sizeof(T)), "hipMalloc");
  hipLaunchKernelGGL(k_set_zero_state<T>, dim3(grid_for(dim)), dim3(256), 0, 0, d, dim);
  check(hipGetLastError(), "k_set_zero_state");
  check(hipDeviceSynchronize(), "sync");
  return d;
}

void* sv_alloc(int n, int dt){
  return dt == DT_C64 ? alloc_impl<hipFloatComplex>(n) : alloc_impl<hipDoubleComplex>(n);
}

void sv_free(void* d){ check(hipFree(d), "hipFree"); }

// Host transfers are plain byte copies sized by dtype (no kernel / no conversion):
// the host buffer must already match the requested dtype (complex128 or complex64).
void* sv_from_host(int n, int dt, const void* h){
  size_t bytes = dim_of(n) * elemsize(dt);
  void* d = nullptr;
  check(hipMalloc(&d, bytes), "hipMalloc");
  check(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice), "H2D");
  return d;
}

void* sv_alloc_null(int n){    // complex128 accumulator (adjoint seed)
  size_t bytes = dim_of(n) * sizeof(hipDoubleComplex);
  void* d = nullptr;
  check(hipMalloc(&d, bytes), "hipMalloc");
  check(hipMemset(d, 0, bytes), "memset");
  return d;
}

void* sv_clone(const void* src, int n){    // complex128 clone (adjoint)
  size_t bytes = dim_of(n) * sizeof(hipDoubleComplex);
  void* d = nullptr;
  check(hipMalloc(&d, bytes), "hipMalloc");
  check(hipMemcpy(d, src, bytes, hipMemcpyDeviceToDevice), "D2D");
  return d;
}

void sv_to_host(const void* d, int n, int dt, void* out){
  check(hipMemcpy(out, d, dim_of(n) * elemsize(dt), hipMemcpyDeviceToHost), "D2H");
}

template <class T>
__global__ void k_scale(T* v, idx_t dim, T s){
  idx_t stride = idx_t(gridDim.x) * blockDim.x;
  for (idx_t i = blockIdx.x * idx_t(blockDim.x) + threadIdx.x; i < dim; i += stride)
    v[i] = cmul(v[i], s);
}

template <class T>
static void scale_impl(void* d, int n, double re, double im){
  idx_t dim = dim_of(n);
  hipLaunchKernelGGL(k_scale<T>, dim3(grid_for(dim)), dim3(256), 0, 0,
                     static_cast<T*>(d), dim, mkc<T>(re, im));
  check(hipGetLastError(), "k_scale");
  check(hipDeviceSynchronize(), "sync");
}

void sv_scale(void* d, int n, int dt, cplx s){
  if (dt == DT_C64) scale_impl<hipFloatComplex>(d, n, s.real(), s.imag());
  else              scale_impl<hipDoubleComplex>(d, n, s.real(), s.imag());
}
}  // namespace planck
