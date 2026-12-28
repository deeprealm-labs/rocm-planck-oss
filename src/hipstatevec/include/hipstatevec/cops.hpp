// Overloaded complex arithmetic so kernels template on the scalar complex type T
// (hipDoubleComplex for complex128, hipFloatComplex for complex64). One source, two
// precisions; the complex128 path stays bit-identical to the original hipC* calls.
#pragma once
#include <hip/hip_complex.h>

namespace planck {

__host__ __device__ inline hipDoubleComplex cadd(hipDoubleComplex a, hipDoubleComplex b){ return hipCadd(a, b); }
__host__ __device__ inline hipFloatComplex  cadd(hipFloatComplex  a, hipFloatComplex  b){ return hipCaddf(a, b); }
__host__ __device__ inline hipDoubleComplex cmul(hipDoubleComplex a, hipDoubleComplex b){ return hipCmul(a, b); }
__host__ __device__ inline hipFloatComplex  cmul(hipFloatComplex  a, hipFloatComplex  b){ return hipCmulf(a, b); }
__host__ __device__ inline hipDoubleComplex cconj(hipDoubleComplex a){ return hipConj(a); }
__host__ __device__ inline hipFloatComplex  cconj(hipFloatComplex  a){ return hipConjf(a); }
__host__ __device__ inline double creal_(hipDoubleComplex a){ return hipCreal(a); }
__host__ __device__ inline float  creal_(hipFloatComplex  a){ return hipCrealf(a); }
__host__ __device__ inline double cimag_(hipDoubleComplex a){ return hipCimag(a); }
__host__ __device__ inline float  cimag_(hipFloatComplex  a){ return hipCimagf(a); }

// Construct a complex of type T from doubles.
template <class T> __host__ __device__ inline T mkc(double r, double i);
template <> __host__ __device__ inline hipDoubleComplex mkc<hipDoubleComplex>(double r, double i){ return make_hipDoubleComplex(r, i); }
template <> __host__ __device__ inline hipFloatComplex  mkc<hipFloatComplex>(double r, double i){ return make_hipFloatComplex(float(r), float(i)); }

}  // namespace planck
