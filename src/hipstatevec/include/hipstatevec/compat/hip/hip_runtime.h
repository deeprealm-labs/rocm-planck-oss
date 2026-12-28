// HIP -> CUDA mapping for NVIDIA builds. Real ROCm headers are used on AMD;
// this dir is only on the include path when PLANCK_GPU_PLATFORM=nvidia.
#pragma once
#include <cuda_runtime.h>

using hipError_t = cudaError_t;
#define hipSuccess              cudaSuccess
#define hipGetErrorString       cudaGetErrorString
#define hipGetLastError         cudaGetLastError
#define hipMalloc               cudaMalloc
#define hipFree                 cudaFree
#define hipMemcpy               cudaMemcpy
#define hipMemset               cudaMemset
#define hipMemcpyHostToDevice   cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost   cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipDeviceSynchronize    cudaDeviceSynchronize

#define hipLaunchKernelGGL(KERNEL, GRID, BLOCK, SHMEM, STREAM, ...) \
  KERNEL<<<(GRID), (BLOCK), (SHMEM), (STREAM)>>>(__VA_ARGS__)
