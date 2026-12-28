cmake_minimum_required(VERSION 3.21)
project(rocm_planck LANGUAGES CXX)

# -----------------------------------------------------------------------------
# rocm-planck top-level build
#
# The kernel core (hipStateVec) is written in HIP. HIP is portable: the same
# .hip sources compile for AMD (ROCm) and NVIDIA (CUDA) via hipcc. This lets us
# develop/correctness-test for free on NVIDIA and benchmark on MI300X without
# changing source.
#
#
# -----------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# GPU platform: "amd" (ROCm/HIP), "nvidia" (CUDA via compat shim), or "auto".
set(PLANCK_GPU_PLATFORM "auto" CACHE STRING "Target GPU platform: amd | nvidia | auto")
if(PLANCK_GPU_PLATFORM STREQUAL "auto")
  find_program(PLANCK_HIPCC hipcc)
  if(PLANCK_HIPCC)
    set(PLANCK_GPU_PLATFORM "amd")
  else()
    set(PLANCK_GPU_PLATFORM "nvidia")
  endif()
endif()
message(STATUS "rocm-planck: target GPU platform = ${PLANCK_GPU_PLATFORM}")

option(PLANCK_BUILD_TESTS "Build C++ correctness tests" OFF)
option(PLANCK_BUILD_PYTHON "Build the pybind11 Python bindings" ON)

add_subdirectory(src/hipstatevec)
