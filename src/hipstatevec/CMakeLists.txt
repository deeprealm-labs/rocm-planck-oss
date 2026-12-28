set(PLANCK_KERNEL_SOURCES
  kernels/statevector.hip
  kernels/gate_apply.hip
  kernels/pauli.hip
  kernels/reduce.hip
)

if(PLANCK_GPU_PLATFORM STREQUAL "nvidia")
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)   # GTX 1650
  endif()
  set_source_files_properties(${PLANCK_KERNEL_SOURCES} PROPERTIES LANGUAGE CUDA)
  find_package(CUDAToolkit REQUIRED)
else()
  enable_language(HIP)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx942)  # MI300X
  endif()
  set_source_files_properties(${PLANCK_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
endif()

add_library(hipstatevec STATIC ${PLANCK_KERNEL_SOURCES})
target_include_directories(hipstatevec PUBLIC include)
target_compile_features(hipstatevec PUBLIC cxx_std_17)
set_target_properties(hipstatevec PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(PLANCK_GPU_PLATFORM STREQUAL "nvidia")
  # compat dir provides <hip/hip_runtime.h> etc. on NVIDIA only
  target_include_directories(hipstatevec PRIVATE include/hipstatevec/compat)
  target_link_libraries(hipstatevec PUBLIC CUDA::cudart)
endif()

if(PLANCK_BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core bindings/planck_pybind.cpp)
  target_link_libraries(_core PRIVATE hipstatevec)
  # On ROCm the module lost its exported PyInit__core: pybind defaults to
  # visibility=hidden, AND linking the HIP static lib made the HIP compiler the
  # linker (which stripped the host module-init). Force default visibility + a
  # host-CXX link so PyInit survives. Harmless on NVIDIA.
  target_compile_options(_core PRIVATE -fvisibility=default)
  set_target_properties(_core PROPERTIES LINKER_LANGUAGE CXX)
  install(TARGETS _core DESTINATION planck)
endif()
