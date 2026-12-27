cmake_minimum_required(VERSION 3.18)
project(infer_server LANGUAGES CXX)

set(INFER_CXX_STANDARD 17 CACHE STRING "C++ standard (17 or 20)")
set(CMAKE_CXX_STANDARD ${INFER_CXX_STANDARD})
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Target device selection: AUTO | CPU | GPU
set(INFER_TARGET_DEVICE "AUTO" CACHE STRING "Target device mode: AUTO, CPU, or GPU")
string(TOUPPER "${INFER_TARGET_DEVICE}" INFER_TARGET_DEVICE_UPPER)

option(ENABLE_JEMALLOC "Link jemalloc and enable heap profiling" ON)

# Resolve Torch_ROOT from -DTorch_ROOT=..., environment variable, or fallback.
if(NOT DEFINED Torch_ROOT AND DEFINED ENV{Torch_ROOT})
  set(Torch_ROOT "$ENV{Torch_ROOT}")
endif()
if(DEFINED Torch_ROOT)
  list(PREPEND CMAKE_PREFIX_PATH "${Torch_ROOT}")
endif()

find_package(Torch REQUIRED)
if(TORCH_CXX_FLAGS)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
endif()
find_package(Threads REQUIRED)
find_package(Boost COMPONENTS filesystem unit_test_framework REQUIRED)
find_package(Protobuf REQUIRED)
find_package(gRPC REQUIRED)
find_package(glog REQUIRED)
find_package(gflags REQUIRED)
find_package(absl REQUIRED)
find_package(prometheus-cpp REQUIRED)

# Detect PyTorch AOTInductor package loader header (LibTorch >= 2.6).
set(AOTI_USE_PUBLIC_HEADER OFF)
find_path(AOTI_PACKAGE_HEADER_DIR
  NAMES torch/csrc/inductor/aoti_package/model_package_loader.h
  HINTS ${TORCH_INCLUDE_DIRS}
)
if(NOT AOTI_PACKAGE_HEADER_DIR)
  find_path(AOTI_PACKAGE_HEADER_DIR
    NAMES torch/inductor/aoti_model_package_loader.h
    HINTS ${TORCH_INCLUDE_DIRS}
  )
  if(AOTI_PACKAGE_HEADER_DIR)
    set(AOTI_USE_PUBLIC_HEADER ON)
  endif()
endif()
if(AOTI_PACKAGE_HEADER_DIR)
  message(STATUS "AOTInductor (AOTI) package loader detected: ${AOTI_PACKAGE_HEADER_DIR} (public_header=${AOTI_USE_PUBLIC_HEADER})")
  option(ENABLE_AOTI "Enable PyTorch AOTInductor (.pt2) backend" ON)
else()
  message(STATUS "AOTInductor header not found; building without AOTI backend")
  option(ENABLE_AOTI "Enable PyTorch AOTInductor (.pt2) backend" OFF)
endif()

# Detect PyTorch Kineto profiler header.
find_path(KINETO_HEADER_DIR
  NAMES torch/csrc/autograd/profiler_kineto.h
  HINTS ${TORCH_INCLUDE_DIRS}
)
if(KINETO_HEADER_DIR)
  message(STATUS "PyTorch Kineto profiler header detected: ${KINETO_HEADER_DIR}")
  option(ENABLE_KINETO "Enable PyTorch Kineto CPU/GPU profiler" ON)
else()
  message(STATUS "PyTorch Kineto header not found; building without Kineto")
  option(ENABLE_KINETO "Enable PyTorch Kineto CPU/GPU profiler" OFF)
endif()

# Resolve CUDA support based on INFER_TARGET_DEVICE.
if(INFER_TARGET_DEVICE_UPPER STREQUAL "CPU")
  message(STATUS "INFER_TARGET_DEVICE=CPU -> disabling CUDA")
  set(ENABLE_CUDA OFF CACHE BOOL "Enable CUDA stream pool and CUDA Graphs" FORCE)
elseif(INFER_TARGET_DEVICE_UPPER STREQUAL "GPU")
  find_package(CUDAToolkit REQUIRED)
  if(NOT TORCH_CUDA_LIBRARIES)
    message(FATAL_ERROR "INFER_TARGET_DEVICE=GPU requested, but LibTorch CUDA libraries were not found")
  endif()
  message(STATUS "INFER_TARGET_DEVICE=GPU -> enabling CUDA")
  set(ENABLE_CUDA ON CACHE BOOL "Enable CUDA stream pool and CUDA Graphs" FORCE)
else()
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND AND TORCH_CUDA_LIBRARIES)
    message(STATUS "CUDA detected; enabling CUDA stream pool and CUDA Graphs")
    option(ENABLE_CUDA "Enable CUDA stream pool and CUDA Graphs" ON)
  else()
    message(STATUS "CUDA not detected; building CPU-only")
    option(ENABLE_CUDA "Enable CUDA stream pool and CUDA Graphs" OFF)
  endif()
endif()

# Optional jemalloc with heap profiling support.
set(JEMALLOC_FOUND_INTERNAL OFF)
if(ENABLE_JEMALLOC)
  find_path(JEMALLOC_INCLUDE_DIR NAMES jemalloc/jemalloc.h)
  find_library(JEMALLOC_LIBRARY NAMES jemalloc libjemalloc)
  if(JEMALLOC_INCLUDE_DIR AND JEMALLOC_LIBRARY)
    message(STATUS "jemalloc detected: ${JEMALLOC_LIBRARY}")
    set(JEMALLOC_FOUND_INTERNAL ON)
  else()
    message(WARNING "ENABLE_JEMALLOC=ON but jemalloc headers/library were not found; building without jemalloc")
  endif()
endif()

# Git version metadata.
set(COMMIT_HASH "unknown")
set(BRANCH_NAME "main")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} log -1 --pretty=format:%H
    OUTPUT_VARIABLE COMMIT_HASH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )
  execute_process(
    COMMAND ${GIT_EXECUTABLE} symbolic-ref --short -q HEAD
    OUTPUT_VARIABLE BRANCH_NAME
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()
message(STATUS "Git version is ${BRANCH_NAME}:${COMMIT_HASH}")
configure_file(
  src/version.h.ini
  ${CMAKE_CURRENT_BINARY_DIR}/version.h
  @ONLY
)

# Protobuf & gRPC code generation.
set(PROTO_FILES
  proto/mock.proto
  proto/server_config.proto
  proto/model_spec.proto
  proto/batch_config.proto
  proto/kserve_predict_v2.proto
  proto/profile_service.proto
  proto/data_type.proto
)

protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS ${PROTO_FILES})
list(GET PROTO_HDRS 0 PB_FILE)
get_filename_component(PB_PATH ${PB_FILE} DIRECTORY)

get_target_property(GRPC_CPP_PLUGIN_LOCATION gRPC::grpc_cpp_plugin LOCATION)

set(GRPC_PROTO_FILES
  proto/kserve_predict_v2.proto
  proto/profile_service.proto
)
set(GRPC_SRCS "")
set(GRPC_HDRS "")
foreach(grpc_proto ${GRPC_PROTO_FILES})
  get_filename_component(proto_name ${grpc_proto} NAME_WE)
  set(out_cc "${PB_PATH}/${proto_name}.grpc.pb.cc")
  set(out_h "${PB_PATH}/${proto_name}.grpc.pb.h")
  add_custom_command(
    OUTPUT ${out_cc} ${out_h}
    COMMAND ${Protobuf_PROTOC_EXECUTABLE}
    ARGS --grpc_out=${PB_PATH}
         --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN_LOCATION}
         -I ${CMAKE_CURRENT_SOURCE_DIR}/proto
         ${CMAKE_CURRENT_SOURCE_DIR}/${grpc_proto}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${grpc_proto}
    COMMENT "Generating gRPC C++ sources from ${grpc_proto}"
  )
  list(APPEND GRPC_SRCS ${out_cc})
  list(APPEND GRPC_HDRS ${out_h})
endforeach()

add_library(schema ${PROTO_SRCS} ${GRPC_SRCS})
target_include_directories(schema PUBLIC ${PB_PATH})
target_link_libraries(schema PUBLIC protobuf::libprotobuf gRPC::grpc++)

# Core inference server library (PyTorch TorchScript + optional AOTI).
set(INFER_SERVICE_SRCS
  src/batch/batch_factory.cpp
  src/batch/batch_servable.cpp
  src/batch/shared_batch_scheduler.cpp
  src/model/model_define.cpp
  src/model/model_manager.cpp
  src/model/predict_context.cpp
  src/model/predict_status.cpp
  src/model/servable_model.cpp
  src/profile/profiler.cpp
  src/servables/aoti_servable.cpp
  src/servables/cuda_execution_context.cpp
  src/servables/custom_op_registry.cpp
  src/servables/feature_checker.cpp
  src/servables/servable.cpp
  src/servables/tensor_utils.cpp
  src/servables/torch_factory.cpp
  src/servables/torch_servable.cpp
  src/service/kserve_impl.cpp
  src/service/kserve_infer.cpp
  src/service/metrics.cpp
  src/service/profile_service_impl.cpp
  src/service/torch_server.cpp
  src/utils/buffer_pool.cpp
  src/utils/item_utils.cpp
  src/utils/latency_guard.cpp
  src/utils/pbtext.cpp
  src/utils/stop_watch.cpp
)

add_library(service ${INFER_SERVICE_SRCS})
target_include_directories(service PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_BINARY_DIR}
  ${PB_PATH}
  ${TORCH_INCLUDE_DIRS}
)
target_link_libraries(service PUBLIC
  schema
  ${TORCH_LIBRARIES}
  gRPC::grpc++
  gRPC::grpc++_reflection
  glog::glog
  gflags::gflags
  absl::strings
  absl::str_format
  absl::time
  absl::cleanup
  Boost::filesystem
  prometheus-cpp::pull
  Threads::Threads
  ${CMAKE_DL_LIBS}
)

if(ENABLE_AOTI)
  target_compile_definitions(service PUBLIC ENABLE_AOTI)
  if(AOTI_USE_PUBLIC_HEADER)
    target_compile_definitions(service PUBLIC AOTI_USE_PUBLIC_HEADER)
  endif()
endif()
if(ENABLE_KINETO)
  target_compile_definitions(service PUBLIC ENABLE_KINETO)
endif()
if(ENABLE_CUDA)
  target_compile_definitions(service PUBLIC ENABLE_CUDA)
  target_link_libraries(service PUBLIC CUDA::cudart)
endif()
if(JEMALLOC_FOUND_INTERNAL)
  target_compile_definitions(service PUBLIC ENABLE_JEMALLOC)
  target_include_directories(service PUBLIC ${JEMALLOC_INCLUDE_DIR})
  target_link_libraries(service PUBLIC ${JEMALLOC_LIBRARY})
endif()

add_executable(torch_server src/main.cpp)
target_link_libraries(torch_server PRIVATE service schema)

add_executable(build_warmup src/build_warmup.cpp)
target_link_libraries(build_warmup PRIVATE service schema)

# Unit tests.
enable_testing()
set(TEST_FILES
  tests/test_batch_scheduler.cpp
  tests/test_merge.cpp
  tests/test_model_mananger.cpp
  tests/test_pools_and_profiler.cpp
  tests/test_servable.cpp
  tests/test_versions.cpp
)
foreach(testfile ${TEST_FILES})
  get_filename_component(filename ${testfile} NAME_WE)
  add_executable(${filename} ${testfile})
  target_link_libraries(${filename} PRIVATE
    service
    schema
    Boost::unit_test_framework
  )
  add_test(NAME ${filename} COMMAND ${filename})
endforeach()

# Standalone Prometheus demo executable (not registered with CTest as it loops forever).
add_executable(test_prometheus tests/test_prometheus.cpp)
target_link_libraries(test_prometheus PRIVATE
  prometheus-cpp::pull
  Boost::unit_test_framework
)
