cmake_minimum_required(VERSION 3.18)
project(fused_scale_bias_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
if(TORCH_CXX_FLAGS)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
endif()

add_library(fused_scale_bias SHARED fused_scale_bias.cpp)
target_link_libraries(fused_scale_bias PRIVATE "${TORCH_LIBRARIES}")

find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND AND TORCH_CUDA_LIBRARIES)
  target_compile_definitions(fused_scale_bias PRIVATE ENABLE_CUDA)
  target_link_libraries(fused_scale_bias PRIVATE CUDA::cudart)
endif()
