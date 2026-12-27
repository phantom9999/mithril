cmake_minimum_required(VERSION 3.21)
project(faiss_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

# Target device selection: AUTO | CPU | GPU
set(FAISS_TARGET_DEVICE "AUTO" CACHE STRING "Target device mode: AUTO, CPU, or GPU")
string(TOUPPER "${FAISS_TARGET_DEVICE}" FAISS_TARGET_DEVICE_UPPER)

find_package(Threads REQUIRED)
find_package(Protobuf REQUIRED)
find_package(gflags REQUIRED)
find_package(glog REQUIRED)
find_package(absl REQUIRED)
find_package(OpenMP)
find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(faiss REQUIRED)

# Resolve gRPC via CMake config (Conan / upstream) or PkgConfig (Ubuntu apt).
find_package(gRPC CONFIG QUIET)
if(gRPC_FOUND AND TARGET gRPC::grpc++)
  set(GRPC_TARGET gRPC::grpc++)
  get_target_property(GRPC_CPP_PLUGIN_LOCATION gRPC::grpc_cpp_plugin LOCATION)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GRPC REQUIRED IMPORTED_TARGET grpc++)
  set(GRPC_TARGET PkgConfig::GRPC)
  find_program(GRPC_CPP_PLUGIN_LOCATION NAMES grpc_cpp_plugin REQUIRED)
endif()

# Resolve gflags target name across apt and Conan packages.
if(TARGET gflags::gflags)
  set(GFLAGS_TARGET gflags::gflags)
elseif(TARGET gflags)
  set(GFLAGS_TARGET gflags)
else()
  set(GFLAGS_TARGET ${gflags_LIBRARIES})
endif()

# Resolve protobuf compiler executable.
if(NOT Protobuf_PROTOC_EXECUTABLE)
  if(TARGET protobuf::protoc)
    get_target_property(Protobuf_PROTOC_EXECUTABLE protobuf::protoc LOCATION)
  else()
    find_program(Protobuf_PROTOC_EXECUTABLE NAMES protoc REQUIRED)
  endif()
endif()

# Resolve GPU support based on FAISS_TARGET_DEVICE.
set(FAISS_GPU_HEADER_PATH "")
if(FAISS_TARGET_DEVICE_UPPER STREQUAL "CPU")
  message(STATUS "FAISS_TARGET_DEVICE=CPU -> disabling Faiss GPU support")
  set(ENABLE_GPU OFF CACHE BOOL "Enable Faiss GPU support" FORCE)
elseif(FAISS_TARGET_DEVICE_UPPER STREQUAL "GPU")
  find_package(CUDAToolkit REQUIRED)
  find_path(FAISS_GPU_HEADER_PATH NAMES faiss/gpu/StandardGpuResources.h REQUIRED)
  message(STATUS "FAISS_TARGET_DEVICE=GPU -> enabling Faiss GPU support (${FAISS_GPU_HEADER_PATH})")
  set(ENABLE_GPU ON CACHE BOOL "Enable Faiss GPU support" FORCE)
else()
  find_package(CUDAToolkit QUIET)
  find_path(FAISS_GPU_HEADER_PATH NAMES faiss/gpu/StandardGpuResources.h)
  if(CUDAToolkit_FOUND AND FAISS_GPU_HEADER_PATH)
    message(STATUS "CUDA and Faiss GPU headers detected -> enabling Faiss GPU support")
    set(ENABLE_GPU ON CACHE BOOL "Enable Faiss GPU support" FORCE)
  else()
    message(STATUS "CUDA or Faiss GPU headers not found -> building CPU-only")
    set(ENABLE_GPU OFF CACHE BOOL "Enable Faiss GPU support" FORCE)
  endif()
endif()

# Generate Protobuf and gRPC C++ sources.
set(PROTO_FILES
  proto/builder_config.proto
  proto/index_constants.proto
  proto/service.proto
  proto/source.proto
  proto/server_config.proto
)

protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS ${PROTO_FILES})
list(GET PROTO_HDRS 0 PB_FIRST_HDR)
get_filename_component(PB_PATH ${PB_FIRST_HDR} DIRECTORY)

set(SERVICE_GRPC_CC "${PB_PATH}/service.grpc.pb.cc")
set(SERVICE_GRPC_H "${PB_PATH}/service.grpc.pb.h")
add_custom_command(
  OUTPUT ${SERVICE_GRPC_CC} ${SERVICE_GRPC_H}
  COMMAND ${Protobuf_PROTOC_EXECUTABLE}
  ARGS --grpc_out=${PB_PATH}
       --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN_LOCATION}
       -I ${CMAKE_CURRENT_SOURCE_DIR}/proto
       ${CMAKE_CURRENT_SOURCE_DIR}/proto/service.proto
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/proto/service.proto
          ${CMAKE_CURRENT_SOURCE_DIR}/proto/index_constants.proto
  COMMENT "Generating gRPC C++ sources from proto/service.proto"
)

add_library(faiss_proto ${PROTO_SRCS} ${SERVICE_GRPC_CC})
target_include_directories(faiss_proto PUBLIC ${PB_PATH} ${Protobuf_INCLUDE_DIRS})
target_link_libraries(faiss_proto PUBLIC protobuf::libprotobuf ${GRPC_TARGET})

aux_source_directory(src/common CONFIG_SRC)
add_library(common ${CONFIG_SRC})
target_include_directories(common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${PB_PATH})
target_link_libraries(common PUBLIC
  faiss_proto
  Boost::filesystem
  absl::strings
  glog::glog
  protobuf::libprotobuf
)

add_library(faiss_gpu_utils src/faiss_ext/gpu_resources.cpp)
target_include_directories(faiss_gpu_utils PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${PB_PATH}
  ${faiss_INCLUDE_DIRS}
)
target_link_libraries(faiss_gpu_utils PUBLIC
  faiss_proto
  faiss
  glog::glog
)
if(ENABLE_GPU)
  target_compile_definitions(faiss_gpu_utils PUBLIC ENABLE_FAISS_GPU)
  target_include_directories(faiss_gpu_utils PUBLIC ${FAISS_GPU_HEADER_PATH})
  target_link_libraries(faiss_gpu_utils PUBLIC CUDA::cudart)
endif()

aux_source_directory(src/builder BUILDER_SRC)
add_executable(faiss_builder ${BUILDER_SRC})
target_include_directories(faiss_builder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${PB_PATH})
target_link_libraries(faiss_builder PRIVATE
  common
  faiss_gpu_utils
  faiss_proto
  ${GFLAGS_TARGET}
  absl::strings
  faiss
  glog::glog
  Threads::Threads
)

add_executable(data_gen src/data_gen/data_gen.cpp)
target_include_directories(data_gen PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${PB_PATH})
target_link_libraries(data_gen PRIVATE
  common
  faiss_proto
  absl::strings
  ${GFLAGS_TARGET}
)

aux_source_directory(src/server SERVER_SRC)
add_executable(faiss_server ${SERVER_SRC})
target_include_directories(faiss_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${PB_PATH})
target_link_libraries(faiss_server PRIVATE
  faiss_proto
  common
  faiss_gpu_utils
  ${GRPC_TARGET}
  glog::glog
  ${GFLAGS_TARGET}
  protobuf::libprotobuf
  faiss
  Threads::Threads
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(faiss_builder PRIVATE OpenMP::OpenMP_CXX)
  target_link_libraries(faiss_server PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(client src/client/client.cpp)
target_include_directories(client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${PB_PATH})
target_link_libraries(client PRIVATE
  faiss_proto
  ${GRPC_TARGET}
  glog::glog
  ${GFLAGS_TARGET}
  protobuf::libprotobuf
  Threads::Threads
)

# Unit tests
enable_testing()
add_executable(test_common tests/test_common.cpp)
target_include_directories(test_common PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_common PRIVATE
  common
  Boost::filesystem
  absl::strings
  Threads::Threads
)
add_test(NAME test_common COMMAND test_common)
