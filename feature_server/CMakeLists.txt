cmake_minimum_required(VERSION 3.18)
project(feature_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
find_package(Protobuf REQUIRED)
find_package(gRPC REQUIRED)
find_package(gflags REQUIRED)
find_package(glog REQUIRED)

# ---------------------------------------------------------------------------
# Pure C++17 core library (no Protobuf/gRPC dependency)
# ---------------------------------------------------------------------------
add_library(feature_core
  src/common/hash_utils.cpp
  src/common/fp16_utils.cpp
  src/common/string_utils.cpp
  src/core/feature_types.cpp
  src/core/operator_registry.cpp
  src/core/extraction_engine.cpp
  src/operators/single_value_ops.cpp
  src/operators/multi_value_ops.cpp
  src/operators/cross_ops.cpp
  src/operators/register_all_ops.cpp
)
target_include_directories(feature_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(feature_core PUBLIC Threads::Threads)

# ---------------------------------------------------------------------------
# Protobuf & gRPC code generation (single IMPORT_DIRS to match proto/ imports)
# ---------------------------------------------------------------------------
get_target_property(GRPC_CPP_PLUGIN_LOCATION gRPC::grpc_cpp_plugin LOCATION)

add_library(feature_protos
  proto/material.proto
  proto/material_service.proto
  proto/data_type.proto
  proto/kserve_predict_v2.proto
  proto/feature_config.proto
  proto/feature_service.proto
)

protobuf_generate(
  TARGET feature_protos
  LANGUAGE cpp
  IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}
)

protobuf_generate(
  TARGET feature_protos
  LANGUAGE grpc
  PROTOS
    proto/material_service.proto
    proto/kserve_predict_v2.proto
    proto/feature_service.proto
  IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}
  GENERATE_EXTENSIONS .grpc.pb.h .grpc.pb.cc
  PLUGIN "protoc-gen-grpc=${GRPC_CPP_PLUGIN_LOCATION}"
)

target_include_directories(feature_protos PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(feature_protos PUBLIC protobuf::libprotobuf gRPC::grpc++)

# ---------------------------------------------------------------------------
# Service & adapter library
# ---------------------------------------------------------------------------
add_library(feature_lib
  src/adapter/material_adapter.cpp
  src/adapter/config_compiler.cpp
  src/adapter/tensor_packer.cpp
  src/client/grpc_material_client.cpp
  src/client/mock_material_client.cpp
  src/service/feature_pipeline.cpp
  src/service/feature_service_impl.cpp
)
target_include_directories(feature_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(feature_lib PUBLIC
  feature_core
  feature_protos
  gRPC::grpc++
  gflags::gflags
  glog::glog
  Threads::Threads
)

# ---------------------------------------------------------------------------
# Binaries
# ---------------------------------------------------------------------------
add_executable(feature_server src/server.cpp)
target_link_libraries(feature_server PRIVATE
  feature_lib
  gRPC::grpc++_reflection
)

add_executable(feature_client src/client.cpp)
target_link_libraries(feature_client PRIVATE
  feature_protos
  gRPC::grpc++
  gflags::gflags
)

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
enable_testing()

add_executable(test_core_operators tests/test_core_operators.cpp)
target_link_libraries(test_core_operators PRIVATE feature_core)
add_test(NAME test_core_operators COMMAND test_core_operators)

add_executable(test_feature_pipeline tests/test_feature_pipeline.cpp)
target_link_libraries(test_feature_pipeline PRIVATE feature_lib)
target_compile_definitions(test_feature_pipeline PRIVATE
  FEATURE_SERVER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
add_test(NAME test_feature_pipeline COMMAND test_feature_pipeline)
