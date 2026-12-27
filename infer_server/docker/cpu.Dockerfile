FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    unzip \
    autoconf \
    automake \
    pkg-config \
    ca-certificates \
    perl \
    graphviz \
    libboost-filesystem-dev \
    libboost-test-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libabsl-dev \
    libprotobuf-dev \
    protobuf-compiler \
    libgrpc++-dev \
    protobuf-compiler-grpc \
    libcurl4-openssl-dev \
    zlib1g-dev \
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

# Build prometheus-cpp
WORKDIR /tmp
RUN git clone --depth 1 --branch v1.2.4 https://github.com/jupp0r/prometheus-cpp.git && \
    cd prometheus-cpp && git submodule update --init --depth 1 && \
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTING=OFF -DENABLE_PUSH=OFF && \
    cmake --build build -j$(nproc) && \
    cmake --install build && \
    ldconfig && \
    cd /tmp && rm -rf prometheus-cpp

# Install LibTorch 2.16.0 CPU (C++11 ABI by default since PyTorch 2.7+) with TorchScript & AOTInductor (.pt2) support
ARG PYTORCH_VERSION=2.16.0
WORKDIR /opt
RUN curl -fsSL "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-${PYTORCH_VERSION}%2Bcpu.zip" -o libtorch.zip && \
    unzip -q libtorch.zip && \
    rm -f libtorch.zip

ENV Torch_ROOT=/opt/libtorch
ENV MALLOC_CONF="prof:true,prof_active:false,lg_prof_sample:19"

WORKDIR /workspace/infer_server
COPY . .

RUN chmod +x scripts/build_cpu.sh scripts/build_gpu.sh && \
    ./scripts/build_cpu.sh --torch-root /opt/libtorch --build-type Release

CMD ["./build_cpu/torch_server", "--config=config/server.txt", "--device_mode=cpu"]
