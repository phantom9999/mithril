FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    pkg-config \
    ca-certificates \
    libgflags-dev \
    libgoogle-glog-dev \
    libprotobuf-dev \
    protobuf-compiler \
    libgrpc++-dev \
    protobuf-compiler-grpc \
    libhiredis-dev \
    librocksdb-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp
RUN git clone --depth 1 --branch 1.3.12 https://github.com/sewenew/redis-plus-plus.git && \
    cmake -S redis-plus-plus -B redis-plus-plus/build \
      -DREDIS_PLUS_PLUS_CXX_STANDARD=17 \
      -DREDIS_PLUS_PLUS_BUILD_TEST=OFF \
      -DREDIS_PLUS_PLUS_BUILD_SHARED=ON \
      -DREDIS_PLUS_PLUS_BUILD_STATIC=OFF && \
    cmake --build redis-plus-plus/build -j$(nproc) && \
    cmake --install redis-plus-plus/build && \
    ldconfig && \
    rm -rf /tmp/redis-plus-plus

WORKDIR /workspace/material_server
COPY . .

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_ROCKSDB=ON && \
    cmake --build build -j$(nproc)

CMD ["./build/material_server", "--config_path=conf/server.pb_txt"]
