FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    unzip \
    pkg-config \
    ca-certificates \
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

# Build prometheus-cpp
WORKDIR /tmp
RUN git clone --depth 1 --branch v1.2.4 https://github.com/jupp0r/prometheus-cpp.git && \
    cd prometheus-cpp && git submodule update --init --depth 1 && \
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTING=OFF -DENABLE_PUSH=OFF && \
    cmake --build build -j$(nproc) && \
    cmake --install build && \
    cd /tmp && rm -rf prometheus-cpp

# Install LibTorch 2.6.0 CPU (cxx11 ABI) with TorchScript & AOTInductor (.pt2) support
WORKDIR /opt
RUN curl -fsSL https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.6.0%2Bcpu.zip -o libtorch.zip && \
    unzip -q libtorch.zip && \
    rm -f libtorch.zip

ENV Torch_ROOT=/opt/libtorch

WORKDIR /workspace/infer_server
COPY . .

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTorch_ROOT=/opt/libtorch && \
    cmake --build build -j$(nproc)

CMD ["./build/torch_server", "--config=config/server.txt"]
