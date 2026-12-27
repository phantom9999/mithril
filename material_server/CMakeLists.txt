cmake_minimum_required(VERSION 3.18)
project(material_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_ROCKSDB "Enable RocksDB L2 local cache" ON)
option(ENABLE_JEMALLOC "Link jemalloc and enable heap profiling" ON)
option(ENABLE_CPU_PROFILER "Link gperftools libprofiler for CPU sampling profiles" ON)

find_package(Threads REQUIRED)
find_package(Protobuf REQUIRED)
find_package(gRPC REQUIRED)
find_package(gflags REQUIRED)
find_package(glog REQUIRED)

find_package(redis++ QUIET)
find_package(hiredis QUIET)

if(NOT TARGET redis++::redis++ AND NOT TARGET redis++::redis++_static)
  find_path(REDISPP_INCLUDE_DIR sw/redis++/redis++.h)
  find_library(REDISPP_LIBRARY NAMES redis++ libredis++)
  if(NOT REDISPP_INCLUDE_DIR OR NOT REDISPP_LIBRARY)
    message(FATAL_ERROR "redis-plus-plus (redis++) not found")
  endif()
endif()

if(NOT TARGET hiredis::hiredis AND NOT TARGET hiredis::hiredis_static)
  find_path(HIREDIS_INCLUDE_DIR hiredis/hiredis.h)
  find_library(HIREDIS_LIBRARY NAMES hiredis libhiredis)
  if(NOT HIREDIS_INCLUDE_DIR OR NOT HIREDIS_LIBRARY)
    message(FATAL_ERROR "hiredis not found")
  endif()
endif()

if(ENABLE_ROCKSDB)
  find_package(RocksDB QUIET)
  if(NOT RocksDB_FOUND)
    find_path(ROCKSDB_INCLUDE_DIR rocksdb/db.h)
    find_library(ROCKSDB_LIBRARY NAMES rocksdb)
    if(NOT ROCKSDB_INCLUDE_DIR OR NOT ROCKSDB_LIBRARY)
      message(FATAL_ERROR "RocksDB not found; install RocksDB or pass -DENABLE_ROCKSDB=OFF")
    endif()
  endif()
endif()

get_target_property(GRPC_CPP_PLUGIN_LOCATION gRPC::grpc_cpp_plugin LOCATION)

add_library(material_protos
  proto/material.proto
  proto/material_service.proto
  proto/profile_service.proto
  proto/server_config.proto
)

protobuf_generate(
  TARGET material_protos
  LANGUAGE cpp
  IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}
)

protobuf_generate(
  TARGET material_protos
  LANGUAGE grpc
  PROTOS proto/material_service.proto proto/profile_service.proto
  IMPORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}
  GENERATE_EXTENSIONS .grpc.pb.h .grpc.pb.cc
  PLUGIN "protoc-gen-grpc=${GRPC_CPP_PLUGIN_LOCATION}"
)

target_include_directories(material_protos PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(material_protos PUBLIC protobuf::libprotobuf gRPC::grpc++)

add_library(material_core
  src/common/config_loader.cpp
  src/cache/memory_lru_cache.cpp
  src/cache/rocksdb_cache.cpp
  src/storage/redis_store.cpp
  src/profile/profiler.cpp
  src/engine/material_engine.cpp
  src/service/material_service_impl.cpp
  src/service/profile_service_impl.cpp
)

target_include_directories(material_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_libraries(material_core PUBLIC
  material_protos
  gRPC::grpc++
  gflags::gflags
  glog::glog
  Threads::Threads
)

if(TARGET redis++::redis++_static)
  target_link_libraries(material_core PUBLIC redis++::redis++_static)
elseif(TARGET redis++::redis++)
  target_link_libraries(material_core PUBLIC redis++::redis++)
else()
  target_include_directories(material_core PUBLIC ${REDISPP_INCLUDE_DIR})
  target_link_libraries(material_core PUBLIC ${REDISPP_LIBRARY})
endif()

if(TARGET hiredis::hiredis_static)
  target_link_libraries(material_core PUBLIC hiredis::hiredis_static)
elseif(TARGET hiredis::hiredis)
  target_link_libraries(material_core PUBLIC hiredis::hiredis)
else()
  target_include_directories(material_core PUBLIC ${HIREDIS_INCLUDE_DIR})
  target_link_libraries(material_core PUBLIC ${HIREDIS_LIBRARY})
endif()

if(ENABLE_ROCKSDB)
  target_compile_definitions(material_core PUBLIC ENABLE_ROCKSDB)
  if(TARGET RocksDB::rocksdb)
    target_link_libraries(material_core PUBLIC RocksDB::rocksdb)
  elseif(TARGET RocksDB::rocksdb-shared)
    target_link_libraries(material_core PUBLIC RocksDB::rocksdb-shared)
  else()
    target_include_directories(material_core PUBLIC ${ROCKSDB_INCLUDE_DIR})
    target_link_libraries(material_core PUBLIC ${ROCKSDB_LIBRARY})
  endif()
endif()

# Optional jemalloc allocator with heap profiling support.
if(ENABLE_JEMALLOC)
  find_path(JEMALLOC_INCLUDE_DIR NAMES jemalloc/jemalloc.h)
  find_library(JEMALLOC_LIBRARY NAMES jemalloc libjemalloc)
  if(JEMALLOC_INCLUDE_DIR AND JEMALLOC_LIBRARY)
    message(STATUS "jemalloc detected: ${JEMALLOC_LIBRARY}")
    target_include_directories(material_core PUBLIC ${JEMALLOC_INCLUDE_DIR})
    target_link_libraries(material_core PUBLIC ${JEMALLOC_LIBRARY})
    target_compile_definitions(material_core PUBLIC ENABLE_JEMALLOC)
  else()
    message(WARNING "ENABLE_JEMALLOC=ON but jemalloc headers/library not found; building without jemalloc")
  endif()
endif()

# Optional gperftools libprofiler for CPU sampling profiles (do NOT link tcmalloc).
if(ENABLE_CPU_PROFILER)
  find_path(GPERFTOOLS_INCLUDE_DIR NAMES gperftools/profiler.h)
  find_library(GPERFTOOLS_PROFILER_LIBRARY NAMES profiler libprofiler)
  if(GPERFTOOLS_INCLUDE_DIR AND GPERFTOOLS_PROFILER_LIBRARY)
    message(STATUS "gperftools libprofiler detected: ${GPERFTOOLS_PROFILER_LIBRARY}")
    target_include_directories(material_core PUBLIC ${GPERFTOOLS_INCLUDE_DIR})
    target_link_libraries(material_core PUBLIC ${GPERFTOOLS_PROFILER_LIBRARY})
    target_compile_definitions(material_core PUBLIC ENABLE_CPU_PROFILER)
  else()
    message(WARNING "ENABLE_CPU_PROFILER=ON but gperftools libprofiler not found; keeping built-in Chrome Trace only")
  endif()
endif()

add_executable(material_server src/server.cpp)
target_link_libraries(material_server PRIVATE
  material_core
  gRPC::grpc++_reflection
)

add_executable(material_client src/client.cpp)
target_link_libraries(material_client PRIVATE
  material_protos
  gRPC::grpc++
  gflags::gflags
)
