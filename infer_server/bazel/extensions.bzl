"""Bzlmod extension registering host-installed LibTorch, CUDA, and jemalloc."""

load(":local_deps.bzl", "libtorch_repository", "local_cuda_repository", "local_jemalloc_repository")

def _local_deps_impl(_ctx):
    libtorch_repository(name = "libtorch")
    local_cuda_repository(name = "local_cuda")
    local_jemalloc_repository(name = "local_jemalloc")

local_deps = module_extension(implementation = _local_deps_impl)
