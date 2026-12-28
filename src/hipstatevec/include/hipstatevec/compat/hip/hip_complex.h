#pragma once
#include <cuComplex.h>

using hipDoubleComplex = cuDoubleComplex;
#define make_hipDoubleComplex make_cuDoubleComplex
#define hipCadd  cuCadd
#define hipCsub  cuCsub
#define hipCmul  cuCmul
#define hipConj  cuConj
#define hipCreal cuCreal
#define hipCimag cuCimag

// single-precision complex (for the complex64 path)
using hipFloatComplex = cuFloatComplex;
#define make_hipFloatComplex make_cuFloatComplex
#define hipCaddf  cuCaddf
#define hipCsubf  cuCsubf
#define hipCmulf  cuCmulf
#define hipConjf  cuConjf
#define hipCrealf cuCrealf
#define hipCimagf cuCimagf
