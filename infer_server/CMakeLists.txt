cmake_minimum_required(VERSION 3.18)
project(infer_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# Resolve Torch_ROOT from -DTorch_ROOT=..., environment variable, or fallback.
if(NOT DEFINED Torch_ROOT AND DEFINED ENV{Torch_ROOT})
  set(Torch_ROOT "$ENV{Torch_ROOT}")
endif()
if(DEFINED Torch_ROOT)
  list(PREPEND CMAKE_PREFIX_PATH "${Torch_ROOT}")
endif()

find_package(Torch REQUIRED)
find_package(Threads REQUIRED)
find_package(Boost COMPONENTS filesystem unit_test_framework REQUIRED)
find_package(Protobuf REQUIRED)
find_package(gRPC REQUIRED)
find_package(glog REQUIRED)
find_package(gflags REQUIRED)
find_package(absl REQUIRED)
find_package(prometheus-cpp REQUIRED)

# Detect PyTorch AOTInductor package loader header (LibTorch >= 2.6).
find_path(AOTI_PACKAGE_HEADER_DIR
  NAMES torch/csrc/inductor/aoti_package/model_package_loader.h
  HINTS ${TORCH_INCLUDE_DIRS}
)
if(AOTI_PACKAGE_HEADER_DIR)
  message(STATUS "AOTInductor (AOTI) package loader detected: ${AOTI_PACKAGE_HEADER_DIR}")
  option(ENABLE_AOTI "Enable PyTorch AOTInductor (.pt2) backend" ON)
else()
  message(STATUS "AOTInductor header not found; building without AOTI backend")
  option(ENABLE_AOTI "Enable PyTorch AOTInductor (.pt2) backend" OFF)
endif()

# Detect optional CUDA support from LibTorch.
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND AND TORCH_CUDA_LIBRARIES)
  message(STATUS "CUDA detected; enabling optional CUDA stream integration")
  option(ENABLE_CUDA "Enable CUDA stream integration" ON)
else()
  option(ENABLE_CUDA "Enable CUDA stream integration" OFF)
endif()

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
  proto/data_type.proto
)

protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS ${PROTO_FILES})
list(GET PROTO_HDRS 0 PB_FILE)
get_filename_component(PB_PATH ${PB_FILE} DIRECTORY)

get_target_property(GRPC_CPP_PLUGIN_LOCATION gRPC::grpc_cpp_plugin LOCATION)
set(GRPC_SRCS "${PB_PATH}/kserve_predict_v2.grpc.pb.cc")
set(GRPC_HDRS "${PB_PATH}/kserve_predict_v2.grpc.pb.h")
add_custom_command(
  OUTPUT ${GRPC_SRCS} ${GRPC_HDRS}
  COMMAND ${Protobuf_PROTOC_EXECUTABLE}
  ARGS --grpc_out=${PB_PATH}
       --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN_LOCATION}
       -I ${CMAKE_CURRENT_SOURCE_DIR}/proto
       ${CMAKE_CURRENT_SOURCE_DIR}/proto/kserve_predict_v2.proto
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/proto/kserve_predict_v2.proto
  COMMENT "Generating gRPC C++ sources from kserve_predict_v2.proto"
)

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
  src/servables/aoti_servable.cpp
  src/servables/feature_checker.cpp
  src/servables/servable.cpp
  src/servables/tensor_utils.cpp
  src/servables/torch_factory.cpp
  src/servables/torch_servable.cpp
  src/service/kserve_impl.cpp
  src/service/kserve_infer.cpp
  src/service/metrics.cpp
  src/service/torch_server.cpp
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
)

if(ENABLE_AOTI)
  target_compile_definitions(service PUBLIC ENABLE_AOTI)
endif()
if(ENABLE_CUDA)
  target_compile_definitions(service PUBLIC ENABLE_CUDA)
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
