ARG CUDA_IMAGE_TAG=12.6.3-devel-ubuntu24.04
FROM nvidia/cuda:${CUDA_IMAGE_TAG}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    pkg-config \
    ca-certificates \
    libopenblas-dev \
    liblapacke-dev \
    libboost-filesystem-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libabsl-dev \
    libprotobuf-dev \
    protobuf-compiler \
    libgrpc++-dev \
    protobuf-compiler-grpc \
    libssl-dev \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Build Faiss with CUDA GPU support (without cuVS/RAPIDS to avoid extra external fetch deps)
ARG FAISS_VERSION=v1.9.0
ARG CMAKE_CUDA_ARCHITECTURES="75;80;86;89;90"
WORKDIR /tmp
RUN curl -fsSL "https://github.com/facebookresearch/faiss/archive/refs/tags/${FAISS_VERSION}.tar.gz" -o faiss.tar.gz && \
    tar -xf faiss.tar.gz && \
    ARCH="$(uname -m)" && \
    if [ "${ARCH}" = "x86_64" ]; then OPT_LEVEL="avx2"; else OPT_LEVEL="generic"; fi && \
    cmake -S "faiss-${FAISS_VERSION#v}" -B faiss-build \
      -DCMAKE_BUILD_TYPE=Release \
      -DFAISS_OPT_LEVEL="${OPT_LEVEL}" \
      -DFAISS_ENABLE_GPU=ON \
      -DFAISS_ENABLE_CUVS=OFF \
      -DFAISS_ENABLE_PYTHON=OFF \
      -DBUILD_TESTING=OFF \
      -DBUILD_SHARED_LIBS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES}" && \
    cmake --build faiss-build -j"$(nproc)" && \
    cmake --install faiss-build && \
    ldconfig && \
    cd /tmp && rm -rf faiss.tar.gz "faiss-${FAISS_VERSION#v}" faiss-build

WORKDIR /workspace/faiss_server
COPY . .

RUN chmod +x scripts/build_cpu.sh scripts/build_gpu.sh && \
    ./scripts/build_gpu.sh --build-type Release --test

EXPOSE 8080
CMD ["./build_gpu/faiss_server", "--server_config=conf/server_gpu.pb_txt", "--device_mode=gpu", "--alsologtostderr"]
