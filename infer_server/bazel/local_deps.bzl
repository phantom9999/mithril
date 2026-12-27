"""Repository rules for host-installed LibTorch, CUDA, and jemalloc."""

def _pick_env(repository_ctx, names, default):
    for name in names:
        val = repository_ctx.os.environ.get(name, "")
        if val:
            return val
    return default

def _libtorch_impl(repository_ctx):
    torch_root = _pick_env(repository_ctx, ["TORCH_ROOT", "Torch_ROOT"], "/opt/libtorch")
    root_path = repository_ctx.path(torch_root)

    if not root_path.exists:
        repository_ctx.file(
            "BUILD.bazel",
            """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "torch_cpu",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "torch_cuda",
    visibility = ["//visibility:public"],
)
""",
        )
        return

    inc_dir = root_path.get_child("include")
    lib_dir = root_path.get_child("lib")
    repository_ctx.symlink(inc_dir, "include")
    repository_ctx.symlink(lib_dir, "lib")

    defines = []
    aoti_hdr = inc_dir.get_child("torch/csrc/inductor/aoti_package/model_package_loader.h")
    aoti_public_hdr = inc_dir.get_child("torch/inductor/aoti_model_package_loader.h")
    if aoti_hdr.exists:
        defines.append("ENABLE_AOTI")
    elif aoti_public_hdr.exists:
        defines.append("ENABLE_AOTI")
        defines.append("AOTI_USE_PUBLIC_HEADER")

    kineto_hdr = inc_dir.get_child("torch/csrc/autograd/profiler_kineto.h")
    if kineto_hdr.exists:
        defines.append("ENABLE_KINETO")

    has_cuda = lib_dir.get_child("libtorch_cuda.so").exists
    cuda_linkopts = ""
    if has_cuda:
        cuda_linkopts = """
        "-Wl,--no-as-needed",
        "-L{lib_dir}",
        "-ltorch_cuda",
        "-lc10_cuda",
        "-Wl,--as-needed",
        "-Wl,-rpath,{lib_dir}",
""".format(lib_dir = str(lib_dir))

    build_content = """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "torch_cpu",
    hdrs = glob([
        "include/**/*.h",
        "include/**/*.hpp",
    ]),
    defines = {defines},
    includes = [
        "include",
        "include/torch/csrc/api/include",
    ],
    linkopts = [
        "-L{lib_dir}",
        "-Wl,--no-as-needed",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-Wl,--as-needed",
        "-Wl,-rpath,{lib_dir}",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "torch_cuda",
    linkopts = [{cuda_linkopts}],
    visibility = ["//visibility:public"],
    deps = [":torch_cpu"],
)
""".format(
        defines = repr(defines),
        lib_dir = str(lib_dir),
        cuda_linkopts = cuda_linkopts,
    )
    repository_ctx.file("BUILD.bazel", build_content)

libtorch_repository = repository_rule(
    implementation = _libtorch_impl,
    environ = [
        "TORCH_ROOT",
        "Torch_ROOT",
    ],
    local = True,
)

def _local_cuda_impl(repository_ctx):
    cuda_home = _pick_env(repository_ctx, ["CUDA_HOME", "CUDA_PATH"], "/usr/local/cuda")
    root_path = repository_ctx.path(cuda_home)
    inc_dir = root_path.get_child("include")
    lib_dir = root_path.get_child("lib64")

    if not inc_dir.exists or not lib_dir.exists:
        repository_ctx.file(
            "BUILD.bazel",
            """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "cudart",
    visibility = ["//visibility:public"],
)
""",
        )
        return

    repository_ctx.symlink(inc_dir, "include")
    repository_ctx.symlink(lib_dir, "lib64")

    repository_ctx.file(
        "BUILD.bazel",
        """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "cudart",
    hdrs = glob(["include/**/*.h"]),
    defines = ["ENABLE_CUDA"],
    includes = ["include"],
    linkopts = [
        "-L{lib_dir}",
        "-lcudart",
        "-Wl,-rpath,{lib_dir}",
    ],
    visibility = ["//visibility:public"],
)
""".format(lib_dir = str(lib_dir)),
    )

local_cuda_repository = repository_rule(
    implementation = _local_cuda_impl,
    environ = [
        "CUDA_HOME",
        "CUDA_PATH",
    ],
    local = True,
)

def _find_jemalloc(repository_ctx):
    candidates = []
    env_root = _pick_env(repository_ctx, ["JEMALLOC_ROOT"], "")
    if env_root:
        candidates.append(env_root)
    candidates.extend(["/usr/local", "/usr"])

    for base in candidates:
        base_path = repository_ctx.path(base)
        inc = base_path.get_child("include/jemalloc/jemalloc.h")
        if not inc.exists:
            continue
        for lib_sub in ["lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"]:
            lib_dir = base_path.get_child(lib_sub)
            if lib_dir.get_child("libjemalloc.so").exists or lib_dir.get_child("libjemalloc.a").exists:
                return (base_path.get_child("include"), lib_dir)
    return (None, None)

def _local_jemalloc_impl(repository_ctx):
    inc_dir, lib_dir = _find_jemalloc(repository_ctx)
    if inc_dir == None or lib_dir == None:
        repository_ctx.file(
            "BUILD.bazel",
            """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "jemalloc",
    visibility = ["//visibility:public"],
)
""",
        )
        return

    repository_ctx.symlink(inc_dir, "include")
    repository_ctx.symlink(lib_dir, "lib")

    repository_ctx.file(
        "BUILD.bazel",
        """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "jemalloc",
    hdrs = glob(["include/jemalloc/**/*.h"]),
    defines = ["ENABLE_JEMALLOC"],
    includes = ["include"],
    linkopts = [
        "-L{lib_dir}",
        "-ljemalloc",
        "-Wl,-rpath,{lib_dir}",
    ],
    visibility = ["//visibility:public"],
)
""".format(lib_dir = str(lib_dir)),
    )

local_jemalloc_repository = repository_rule(
    implementation = _local_jemalloc_impl,
    environ = ["JEMALLOC_ROOT"],
    local = True,
)
