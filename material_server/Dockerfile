FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    autoconf \
    automake \
    perl \
    graphviz \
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
    libgoogle-perftools-dev \
    && rm -rf /var/lib/apt/lists/*

# Build jemalloc 5.3.0 with heap profiling (--enable-prof) and jeprof
WORKDIR /tmp
RUN curl -fsSL https://github.com/jemalloc/jemalloc/releases/download/5.3.0/jemalloc-5.3.0.tar.bz2 -o jemalloc.tar.bz2 && \
    tar -xjf jemalloc.tar.bz2 && \
    cd jemalloc-5.3.0 && \
    ./configure --prefix=/usr/local --enable-prof --enable-prof-libunwind=no && \
    make -j$(nproc) && \
    make install && \
    ldconfig && \
    cd /tmp && rm -rf jemalloc-5.3.0 jemalloc.tar.bz2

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

ENV MALLOC_CONF="prof:true,prof_active:false,lg_prof_sample:19"

WORKDIR /workspace/material_server
COPY . .

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_ROCKSDB=ON \
      -DENABLE_JEMALLOC=ON \
      -DENABLE_CPU_PROFILER=ON && \
    cmake --build build -j$(nproc)

CMD ["./build/material_server", "--config_path=conf/server.pb_txt"]
