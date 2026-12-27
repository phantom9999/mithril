#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_DIR}/build_cpu"
BUILD_TYPE="Release"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
RUN_TESTS=0
CLEAN=0

usage() {
  cat <<EOF
Usage: $0 [options]
Options:
  --build-type <type>     CMake build type (default: Release)
  --build-dir <path>      CMake build output directory (default: build_cpu)
  --jobs <n>              Parallel build jobs (default: ${JOBS})
  --test                  Run unit tests after building
  --clean                 Clean build directory before building
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --test) RUN_TESTS=1; shift ;;
    --clean) CLEAN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "${CLEAN}" -eq 1 ]]; then
  rm -rf "${BUILD_DIR}"
fi

echo "[build_cpu] Project: ${PROJECT_DIR}"
echo "[build_cpu] Build dir: ${BUILD_DIR}"
echo "[build_cpu] Build type: ${BUILD_TYPE}, jobs: ${JOBS}"

cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DFAISS_TARGET_DEVICE=CPU

cmake --build "${BUILD_DIR}" -j"${JOBS}"

if [[ "${RUN_TESTS}" -eq 1 ]]; then
  ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

echo "[build_cpu] Done. Binaries: ${BUILD_DIR}/faiss_server, ${BUILD_DIR}/faiss_builder"
