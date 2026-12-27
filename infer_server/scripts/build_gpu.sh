#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_DIR}/build_gpu"
BUILD_TYPE="Release"
TORCH_ROOT="${Torch_ROOT:-/opt/libtorch}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
ENABLE_JEMALLOC="ON"
USE_BAZEL=0
RUN_TESTS=0
CLEAN=0

usage() {
  cat <<EOF
Usage: $0 [options]
Options:
  --bazel                 Build with Bazel (Bzlmod) instead of CMake
  --torch-root <path>     Path to CUDA LibTorch (default: \$Torch_ROOT or /opt/libtorch)
  --cuda-home <path>      Path to CUDA toolkit (default: \$CUDA_HOME or /usr/local/cuda)
  --build-type <type>     CMake build type (default: Release)
  --build-dir <path>      CMake build output directory (default: build_gpu)
  --jobs <n>              Parallel build jobs (default: ${JOBS})
  --no-jemalloc           Disable jemalloc linking
  --test                  Run tests after building
  --clean                 Clean build outputs before building
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bazel) USE_BAZEL=1; shift ;;
    --torch-root) TORCH_ROOT="$2"; shift 2 ;;
    --cuda-home) CUDA_HOME="$2"; shift 2 ;;
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --no-jemalloc) ENABLE_JEMALLOC="OFF"; shift ;;
    --test) RUN_TESTS=1; shift ;;
    --clean) CLEAN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "${USE_BAZEL}" -eq 1 ]]; then
  cd "${PROJECT_DIR}"
  export TORCH_ROOT="${TORCH_ROOT}"
  export CUDA_HOME="${CUDA_HOME}"
  BAZEL_ARGS=("--config=gpu" "--jobs=${JOBS}")
  if [[ "${BUILD_TYPE}" == "Release" ]]; then
    BAZEL_ARGS+=("--config=release")
  fi
  if [[ "${ENABLE_JEMALLOC}" == "OFF" ]]; then
    BAZEL_ARGS+=("--config=no_jemalloc")
  fi
  if [[ "${CLEAN}" -eq 1 ]]; then
    bazel clean
  fi
  echo "[build_gpu] Building with Bazel (TORCH_ROOT=${TORCH_ROOT}, CUDA_HOME=${CUDA_HOME}, args=${BAZEL_ARGS[*]})"
  bazel build "${BAZEL_ARGS[@]}" //:torch_server //:build_warmup
  if [[ "${RUN_TESTS}" -eq 1 ]]; then
    bazel test "${BAZEL_ARGS[@]}" //:all_tests
  fi
  echo "[build_gpu] Done. Binary: ${PROJECT_DIR}/bazel-bin/src/torch_server"
  exit 0
fi

if [[ "${CLEAN}" -eq 1 ]]; then
  rm -rf "${BUILD_DIR}"
fi

echo "[build_gpu] Project: ${PROJECT_DIR}"
echo "[build_gpu] Build dir: ${BUILD_DIR}"
echo "[build_gpu] Torch_ROOT: ${TORCH_ROOT}"
echo "[build_gpu] Build type: ${BUILD_TYPE}, jobs: ${JOBS}, jemalloc: ${ENABLE_JEMALLOC}"

cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DINFER_TARGET_DEVICE=GPU \
  -DENABLE_JEMALLOC="${ENABLE_JEMALLOC}" \
  -DTorch_ROOT="${TORCH_ROOT}"

cmake --build "${BUILD_DIR}" -j"${JOBS}"

if [[ "${RUN_TESTS}" -eq 1 ]]; then
  ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

echo "[build_gpu] Done. Binary: ${BUILD_DIR}/torch_server"
