cmake_minimum_required(VERSION 3.21)
project(faiss_server)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

find_package(protobuf REQUIRED)
find_package(gflags REQUIRED)
find_package(glog REQUIRED)
find_package(absl REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(faiss REQUIRED)
find_package(gRPC REQUIRED)
get_target_property(grpc_cpp_plugin_location gRPC::grpc_cpp_plugin LOCATION)
get_target_property(protoc_location protobuf::protoc LOCATION)

include_directories(${faiss_INCLUDES})
include_directories(${Boost_INCLUDES})
include_directories(${protobuf_INCLUDES})
include_directories(${gRPC_INCLUDES})
include_directories(${gflags_INCLUDES})
include_directories(${glog_INCLUDES})
include_directories(${absl_INCLUDES})

include_directories(${CMAKE_BINARY_DIR})

include_directories(src)

add_library(faiss_proto
    proto/builder_config.proto
    proto/index_constants.proto
    proto/service.proto
    proto/source.proto
    proto/server_config.proto
    )
protobuf_generate(TARGET faiss_proto LANGUAGE cpp APPEND_PATH .)
protobuf_generate(TARGET faiss_proto LANGUAGE grpc APPEND_PATH . GENERATE_EXTENSIONS .grpc.pb.h .grpc.pb.cc PLUGIN "protoc-gen-grpc=${grpc_cpp_plugin_location}")

target_link_libraries(faiss_proto protobuf::libprotobuf)

aux_source_directory(src/common CONFIG_SRC)
add_library(common ${CONFIG_SRC})

target_link_libraries(common
    faiss_proto
    Boost::filesystem
    absl::strings
    glog::glog
    protobuf::libprotobuf
)

aux_source_directory(src/builder BUILDER_SRC)
add_executable(faiss_builder ${BUILDER_SRC})

add_executable(data_gen src/data_gen/data_gen.cpp)

aux_source_directory(src/server SERVER_SRC)
add_executable(faiss_server ${SERVER_SRC})

add_executable(client src/client/client.cpp)

target_link_libraries(
    data_gen
    common
    faiss_proto
    absl::strings
    gflags
)
target_link_libraries(
    faiss_builder
    common
    faiss_proto
    gflags
    absl::strings
    faiss
    glog::glog
)

target_link_libraries(
    faiss_server
    faiss_proto
    common
    gRPC::grpc++
    glog::glog
    gflags
    protobuf::libprotobuf
    faiss
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(faiss_builder OpenMP::OpenMP_CXX)
  target_link_libraries(faiss_server OpenMP::OpenMP_CXX)
endif()

target_link_libraries(
    client
    faiss_proto
    gRPC::grpc++
    glog::glog
    gflags
    protobuf::libprotobuf
)
