# infer_server

基于 PyTorch（LibTorch）实现的高性能 C++ 在线推理服务，兼容 KServe Predict V2 gRPC 协议，同时支持 **TorchScript (`.pt`)** 与 **AOTInductor (`.pt2`)** 双后端、**CPU/GPU 双运行模式**、TF-Serving 风格的多模型/多版本动态管理、事件驱动异步动态 Batching、CUDA Graph / Stream 池、对象/内存池、jemalloc 堆内存分析以及接口级 CPU/GPU Profile 抓取。

## 架构与请求链路

```text
gRPC Client (KServe Predict V2 / ProfileService)
    │
    ▼
[1] KServeImpl — gRPC CallbackService (src/service/kserve_impl.cpp, kserve_infer.cpp)
    │  • 非阻塞 ServerUnaryReactor，Batch/推理期间释放 gRPC 工作线程
    │  • Prometheus 服务/模型延迟统计与请求计数
    │  • 按 model_version / version_label / 默认最新版本路由
    │  • 支持 RepositoryModelLoad / RepositoryModelUnload 动态控制
    ▼
[2] ModelManager (src/model/model_manager.cpp, servable_model.cpp)
    │  • Latest / All / Specific 版本策略（Load-before-Unload 零停机切换）
    │  • model_config_file 热更新 + model_repository_path 按需加载
    │  • CPU / GPU / AUTO 模式统一控制
    │  • 生命周期状态机：START -> LOADING -> AVAILABLE -> UNLOADING -> END / DISABLED
    ▼
[3] FeatureChecker (预编译 CompiledModelSpec，热路径零堆分配校验)
    │  • 校验特征名/重复特征/数据类型/形状（支持动态维度 -1、DT_BOOL、raw_input_contents）
    ▼
[4] BatchServable + SharedBatchScheduler (可选，src/batch/)
    │  • condition_variable + steady_clock 微秒级调度（无忙等轮询）
    │  • 池化 BatchTask + on_complete 异步回调（零 promise/future 阻塞）
    │  • max_enqueued_batches 背压（返回 RESOURCE_EXHAUSTED）
    │  • allowed_batch_sizes 对齐补齐、变长输入 padding、超大请求异步切片并发
    ▼
[5] TensorUtils + HostBufferPool (src/servables/tensor_utils.cpp, src/utils/buffer_pool.cpp)
    │  • 单请求 CPU 零拷贝 from_blob；多请求从 2^k 分桶 HostBufferPool 分配 + memcpy
    │  • CUDA 下使用 pinned memory 池 + non_blocking 异步拷贝
    ▼
[6] 推理后端 (src/servables/)
    ├── TorchServable (model.pt)：eval() + optimize_for_inference() + c10::InferenceMode
    ├── AotiServable  (model.pt2)：AOTIModelPackageLoader（多 runner + 可选 CUDA stream）
    └── CudaStreamPool + CudaGraphCache：按 (dtype, shape) 签名捕获与复用 CUDA Graph
```

## 核心能力

- **双 PyTorch 推理后端**
  - **TorchScript (`TORCH_BACKEND_TORCHSCRIPT`, `model.pt`)**：自动识别 `Dict[str, Tensor]` 与位置参数 `Tensor` 输入格式（也可在 `feature.txt` 中显式指定 `input_format`）；支持 `Dict` / `Tensor` / `Tuple` / `TensorList` 输出；加载期执行 `eval()` 与 `torch::jit::optimize_for_inference()`（可通过 `disable_optimize_for_inference` 关闭）。
  - **AOTInductor (`TORCH_BACKEND_AOTI`, `model.pt2`)**：基于 `torch::inductor::AOTIModelPackageLoader`（默认目标 **LibTorch 2.16.0**，向下兼容 LibTorch 2.6+，CMake/Bazel 自动探测新旧两种 AOTI 头文件并定义 `ENABLE_AOTI` / `AOTI_USE_PUBLIC_HEADER`）；支持 `aoti_num_runners`、`aoti_run_single_threaded`、`aoti_use_stream_affinity`（PyTorch >= 2.9，自动与 `run_single_threaded` 互斥校验）、`aoti_model_name`，加载期读取 `get_metadata()` 校验 `AOTI_DEVICE_KEY` 与运行设备一致性，eager 路径使用零拷贝移动语义的 `boxed_run(std::move(inputs), stream_handle)`。
  - **自动探测 (`TORCH_BACKEND_AUTO`)**：优先加载 `model.pt2`，否则回退到 `model.pt`。
  - **数据类型支持**：`DT_BOOL`、`DT_INT32`、`DT_UINT32`、`DT_INT64`、`DT_UINT64`、`DT_FLOAT`、`DT_DOUBLE`，以及通过 `raw_input_contents` / `raw_output_contents` 传输的 `DT_FP16` / `DT_BF16`。
- **CPU / GPU 双模式与双镜像/双脚本编译**
  - 支持 `--device_mode=auto|cpu|gpu` 与 `torch_runtime_config.server_mode`（`SERVER_MODE_AUTO` / `SERVER_MODE_CPU` / `SERVER_MODE_GPU`）及 `--gpu_id`。
  - `CPU` 模式强制关闭 CUDA 与 CUDA Graph；`GPU` 模式启动期强校验 CUDA 可用性与卡号合法性。
  - 提供独立构建脚本 [`scripts/build_cpu.sh`](scripts/build_cpu.sh) / [`scripts/build_gpu.sh`](scripts/build_gpu.sh)（支持 CMake 与 `--bazel`），以及独立镜像 [`docker/cpu.Dockerfile`](docker/cpu.Dockerfile) / [`docker/gpu.Dockerfile`](docker/gpu.Dockerfile)（Ubuntu 24.04，内置 gRPC 1.51+、jemalloc 5.3.0 `--enable-prof`、`jeprof` 与 **LibTorch 2.16.0** / CUDA 13.0）。
- **TF-Serving 风格多模型 / 多版本动态管理（无多平台抽象）**
  - **版本策略**：`Latest(num_versions)`、`All`、`Specific`，统一采用 **Load-before-Unload**（先加载新版本成功，再卸载淘汰/删除版本）。
  - **版本标签 (`version_labels`)**：配置中为指定版本号绑定标签（优先级高于 `feature.txt` 中的 `label`），可热更新路由而无需重载模型权重。
  - **配置热更新 (`model_config_file`)**：后台定时轮询 `ModelConfigList` 变化，自动增删模型、热更新标签或重建变更模型。
  - **模型仓库动态加载/卸载**：通过 `RepositoryModelLoad` / `RepositoryModelUnload` RPC 从 `model_repository_path` 按需注册加载或卸载释放内存。
  - **生命周期与失败重试**：维护 `START -> LOADING -> AVAILABLE -> UNLOADING -> END / DISABLED` 状态；失败版本达到 `max_load_retries` 后暂停重试，磁盘文件 `mtime` 变更后自动恢复重试。
  - **并行加载**：支持 `num_load_threads` 并行扫描与加载多模型，加快冷启动。
- **外挂自定义 Kernel / Triton 算子插件**
  - **C++/CUDA `.so` 插件 (`CustomOpRegistry`)**：通过 `--custom_op_libs`（CLI）、`torch_runtime_config.custom_op_libs`（全局）或 `model_configs.custom_op_libs`（模型级）动态 `dlopen(..., RTLD_NOW | RTLD_GLOBAL)`，自动按规范路径去重。参考插件见 [`example/custom_op/fused_scale_bias.cpp`](example/custom_op/fused_scale_bias.cpp) 与 [`example/custom_op/CMakeLists.txt`](example/custom_op/CMakeLists.txt)（基于 `TORCH_LIBRARY` 与 `c10::cuda::getCurrentCUDAStream()`，兼容多流与 CUDA Graph）。
  - **Triton 算子融入 AOTI (`.pt2`)**：纯 C++ 服务无 Python 运行时，推荐通过 `@torch.library.triton_op` 将 `@triton.jit` 编译并打包进 `.pt2`，运行时零 Python 依赖即可直接执行并兼容 CUDA Graph。参考脚本见 [`example/custom_op/export_triton_aoti.py`](example/custom_op/export_triton_aoti.py)。
- **事件驱动异步动态 Batching & 性能优化**
  - **gRPC Async Callback API**：`KServeImpl` 基于 `GRPCInferenceService::CallbackService` 与 `ServerUnaryReactor`，请求在 Batch 等待与推理期间不阻塞 gRPC 线程。
  - **Deadline 丢弃 & 取消感知**：透传 gRPC `deadline()` 与 `OnCancel()` 至 `PredictContext` / `BatchTask`，在入队前和出队推理前自动丢弃超时/已取消请求（返回 `DEADLINE_EXCEEDED` / `CANCELLED`），防止过载雪崩时浪费 GPU 算力。
  - **自适应 Batch 超时 & 变长分桶**：支持 `enable_adaptive_batching` / `min_batch_timeout_micros`（低负载压低延迟，高负载放宽凑满 batch）以及 `length_buckets`（按输入最大变长维度分桶合批，减少无效 padding）。
  - **Zero-protobuf-merge**：直接在 Tensor 层完成批量合并与结果切片，避免中间 Protobuf 二次拷贝。
  - **CUDA Stream 池 + 多槽位 CUDA Graph 缓存（预捕获 + 直拷 pinned host）**：
    - 每个模型支持 `cuda_stream_pool_size`、`enable_cuda_graph`、`cuda_graph_warmup_iters` 与 `cuda_graph_pool_size`（同档位多槽位 `try_lock` 并行 replay，避免高并发串行）。
    - 回放后直接将 `static_outputs` 异步拷入 `HostBufferPool` 的 pinned host tensor（**消除 GPU `t.clone()` 显存分配与 D2D 拷贝**）。
    - 加载期自动为固定 shape 模型的 `allowed_batch_sizes` 档位预捕获 CUDA Graph（可用 `disable_cuda_graph_pre_capture` 关闭），消除首请求毛刺。
    - 全程使用 `c10::cuda::CUDAGuard` 绑定目标 GPU（多卡安全），并在 `empty_cuda_cache_on_unload: true` 时在卸载旧版本后触发 `CUDACachingAllocator::emptyCache()`。
  - **jemalloc + 对象池 + Host Buffer 池**：
    - `ObjectPool<PredictContext>`、`ObjectPool<BatchTask>` 复用请求上下文与任务对象。
    - `HostBufferPool`（4 KB ~ 64 MB 2^k 分桶，可配置 `host_buffer_pool_max_bytes`）复用 64B 对齐 CPU 内存或 CUDA pinned memory。
    - 集成 **jemalloc 5.3.0**（`ENABLE_JEMALLOC`），支持在线堆内存统计、动态启停采样与 `prof.dump` 泄漏分析。
  - **预编译校验 & 原始字节传输**：`CompiledModelSpec` + 栈位图 `uint64_t seen_mask` 零堆分配校验；支持 `raw_input_contents` / `raw_output_contents`（含 `DT_FP16` / `DT_BF16`）。
  - **优雅停机与低开销日志**：逐请求调试日志降为 `VLOG(1)`；`SIGINT`/`SIGTERM` 通过 `sig_atomic_t` + 监听线程触发优雅停机并释放池与 Profiler 资源。
- **接口级 Profile 抓取（CPU / GPU / jemalloc Heap）**
  - 提供独立 gRPC 服务 `inference.ProfileService`（与推理服务同端口，支持 Reflection）。
  - 支持 `PROFILE_TARGET_CPU`、`PROFILE_TARGET_GPU`、`PROFILE_TARGET_CPU_AND_GPU`、`PROFILE_TARGET_JEMALLOC_HEAP`。
  - **CPU/GPU Trace**：同时采集服务级端到端 Span（`grpc.ModelInfer`、`feature.Check`、`batch.Execute`、`tensor.Pack`、`tensor.Unpack`、`torchscript.Forward`、`aoti.Run`、`cuda_graph.Replay`）导出 Chrome Trace JSON（可直接用 `chrome://tracing` 或 `https://ui.perfetto.dev` 打开），并在编译 `ENABLE_KINETO` 时在专用持久化线程上同步抓取 PyTorch Kineto CPU/CUDA kernel trace；GPU 模式下额外触发 `cudaProfilerStart()` / `cudaProfilerStop()`（可配合 Nsight Systems）。
  - **Safety Watchdog**：默认 `max_duration_sec=60`，防止调用方忘记调 `StopProfile` 导致持续开销或 OOM。
  - **jemalloc Heap Profile**：支持在线开启/重置采样、随时 `DumpHeapProfile` 与停采，结合 `jeprof` 定位 C++ 内存泄漏。

## Protobuf 与 gRPC 接口

### Schema 定义

- [`proto/kserve_predict_v2.proto`](proto/kserve_predict_v2.proto)：KServe Predict V2 gRPC 服务接口。
- [`proto/profile_service.proto`](proto/profile_service.proto)：接口级 CPU/GPU Trace 与 jemalloc Heap Profile 服务。
- [`proto/server_config.proto`](proto/server_config.proto)：`ServerConfig`、`ModelManagerConfig`、`ModelConfigList`、`ModelConfig`、`ServerMode`、`ServableVersionPolicy`、`TorchRuntimeConfig`、`GrpcConfig`、`MetricsConfig` 配置 Schema。
- [`proto/batch_config.proto`](proto/batch_config.proto)：`BatchConfig` 动态批处理配置。
- [`proto/model_spec.proto`](proto/model_spec.proto)：`ModelSpec`、`FeatureSpec`、`InputFormat`（对应模型目录下的 `feature.txt`）。
- [`proto/data_type.proto`](proto/data_type.proto)：张量数据类型枚举（含 `DT_FP16`、`DT_BF16`）。

### gRPC RPC 列表

#### `inference.GRPCInferenceService`

| RPC | 说明 |
| --- | --- |
| `ServerLive` | 服务存活检查 |
| `ServerReady` | 服务就绪检查（`ModelManager` 已初始化运行） |
| `ModelReady` | 指定模型（及可选 `version`）是否就绪 |
| `ServerMetadata` | 返回服务名、Git 版本及支持的扩展（`torchscript`、`aoti`、`cuda`、`cuda_graph`、`jemalloc`、`kineto_profiler`、`mode_cpu/gpu/auto`、`async_callback_grpc`、`dynamic_batching`、`model_repository_control`、`profile_service`） |
| `ModelMetadata` | 返回模型平台（`pytorch_torchscript` / `pytorch_aoti`）、已加载版本列表、输入/输出张量元信息 |
| `ModelInfer` | 异步回调式执行推理，支持 `model_version` / `version_label` / 默认最新版本选择，支持 typed contents 与 raw bytes |
| `RepositoryModelLoad` | 动态加载/重新扫描指定模型（未注册且配置了 `model_repository_path` 时自动注册加载） |
| `RepositoryModelUnload` | 动态卸载指定模型并释放资源 |

#### `inference.ProfileService`

| RPC | 说明 |
| --- | --- |
| `StartProfile` | 开始抓取指定 `target`（`PROFILE_TARGET_CPU` / `PROFILE_TARGET_GPU` / `PROFILE_TARGET_CPU_AND_GPU` / `PROFILE_TARGET_JEMALLOC_HEAP`） |
| `StopProfile` | 结束抓取并输出 Chrome Trace JSON / Kineto Trace / `.heap` 文件，返回耗时、事件数与 jemalloc 统计 |
| `DumpHeapProfile` | 不中断采样直接 dump 一份 jemalloc `.heap` 文件（可选 `reset_after_dump`） |
| `GetProfileStatus` | 查询当前是否正在抓取、已耗时、最近输出文件路径与实时 jemalloc 内存统计 |

错误码映射：输入/特征/形状错误返回 `INVALID_ARGUMENT`，模型或版本不存在返回 `NOT_FOUND`，batch 队列满返回 `RESOURCE_EXHAUSTED`，未启用后端返回 `UNIMPLEMENTED`，Profile 状态冲突/未启用返回 `FAILED_PRECONDITION`，其余内部错误返回 `INTERNAL`。

## 模型目录结构、描述与导出

```text
<model_repository>/<model_name>/
└── <version_number>/          # 纯数字版本号，例如 20220101
    ├── model.pt               # TorchScript 模型（与 model.pt2 二选一）
    ├── model.pt2              # AOTInductor 模型包（与 model.pt 二选一，AUTO 优先）
    ├── feature.txt            # ModelSpec 文本 Proto（输入/输出/标签/输入格式）
    ├── _SUCCESS               # 就绪标记文件（可配置 skip_success_file_check: true 跳过）
    ├── md5.txt                # 可选校验文件
    └── warmup.bin             # 可选预热请求（二进制 Protobuf，可配置 require_warmup）
```

### 导出模型与生成预热文件

```bash
# 同时导出 TorchScript (model.pt) 与动态 batch AOTInductor (model.pt2)
python3 example/export_aoti.py --out-dir data/export --format both --device cpu --max-batch 64

# 导出 CUDA BF16 + max_autotune 优化的 AOTI 包
python3 example/export_aoti.py --out-dir data/model_aoti/20261227 --format aoti --device cuda --dtype bf16 --max-autotune --max-batch 64

# 生成预热文件 warmup.bin
./build_cpu/build_warmup --input=example/request_2.json --output=data/model_1/20220101/warmup.bin
```

## 构建、镜像与运行

### 方式一：使用编译脚本分别编译 CPU / GPU 目标

依赖：CMake >= 3.18、Ubuntu 24.04（gRPC >= 1.51 稳定提供 `CallbackService`）、LibTorch 2.16.0（向下兼容 2.6+，PyTorch 2.7+ 官方 Linux 包默认 C++11 ABI 且文件名简化为 `libtorch-shared-with-deps-*.zip`）、Protobuf、Boost、glog、gflags、Abseil、prometheus-cpp、jemalloc（建议 `--enable-prof` 编译，缺省时自动降级关闭）。CMake 支持 `-DINFER_CXX_STANDARD=17|20`（默认 `17`）并自动继承 `${TORCH_CXX_FLAGS}`。

```bash
# 编译 CPU 目标并运行单元测试（产物在 build_cpu/）
./scripts/build_cpu.sh --torch-root /opt/libtorch --build-type Release --test

# 编译 GPU 目标并运行单元测试（产物在 build_gpu/，需 CUDA 13.0 LibTorch 与 CUDA Toolkit）
./scripts/build_gpu.sh --torch-root /opt/libtorch_cu130 --build-type Release --test
```

### 方式二：Bazel（Bzlmod）构建与测试

项目提供完整的 Bzlmod 配置（[`MODULE.bazel`](MODULE.bazel)、[`.bazelrc`](.bazelrc)、[`bazel/`](bazel/)），Protobuf / gRPC / Abseil / glog / gflags / prometheus-cpp / Boost 由 BCR 自动拉取，宿主安装的 LibTorch / CUDA / jemalloc 通过环境变量 `TORCH_ROOT`（或 `Torch_ROOT`）、`CUDA_HOME`、`JEMALLOC_ROOT` 注入（自动检测 `ENABLE_AOTI` / `ENABLE_KINETO` / `ENABLE_CUDA` / `ENABLE_JEMALLOC`）。

```bash
# 直接使用 bazel 命令
TORCH_ROOT=/opt/libtorch bazel build --config=cpu --config=release //:torch_server //:build_warmup
TORCH_ROOT=/opt/libtorch bazel test --config=cpu //tests:test_batch_scheduler //tests:test_pools_and_profiler

TORCH_ROOT=/opt/libtorch_cu130 CUDA_HOME=/usr/local/cuda bazel build --config=gpu --config=release //:torch_server

# 关闭 jemalloc 构建
bazel build --config=cpu --config=no_jemalloc //:torch_server

# 或复用脚本的 --bazel 参数
./scripts/build_cpu.sh --bazel --torch-root /opt/libtorch --test
./scripts/build_gpu.sh --bazel --torch-root /opt/libtorch_cu130 --cuda-home /usr/local/cuda --test
```

### 方式三：构建 CPU / GPU 两个 Docker 镜像

```bash
# CPU 镜像（Ubuntu 24.04 + jemalloc 5.3.0 + LibTorch 2.16.0 CPU）
docker build -f docker/cpu.Dockerfile -t infer_server:cpu .
# 可按需覆盖版本：--build-arg PYTORCH_VERSION=2.16.0
docker run --rm -p 8080:8080 -p 9090:9090 -v /tmp/infer_profiles:/tmp/infer_profiles infer_server:cpu

# GPU 镜像（CUDA 13.0.3 cuDNN Ubuntu 24.04 + jemalloc 5.3.0 + LibTorch 2.16.0 cu130）
docker build -f docker/gpu.Dockerfile -t infer_server:gpu .
# 可按需覆盖 CUDA/PyTorch 版本：--build-arg CUDA_IMAGE_TAG=12.8.1-cudnn-devel-ubuntu24.04 --build-arg PYTORCH_CUDA_TAG=cu128
docker run --rm --gpus all -p 8080:8080 -p 9090:9090 -v /tmp/infer_profiles:/tmp/infer_profiles infer_server:gpu
```

### 配置文件

- [`config/server.txt`](config/server.txt)：CPU 模式主配置（`server_mode: SERVER_MODE_CPU`、`host_buffer_pool_max_bytes`）。
- [`config/server_gpu.txt`](config/server_gpu.txt)：GPU 模式主配置（`server_mode: SERVER_MODE_GPU`、`enable_cuda_graph: true`、`cuda_graph_warmup_iters`、`cuda_stream_pool_size`、`allowed_batch_sizes`）。
- [`config/models.config`](config/models.config)：热更新 `ModelConfigList` 示例。
- [`config/server.flags`](config/server.flags)：默认启动参数（`--config`、`--alsologtostderr`）。

运行期可通过 CLI 覆盖：

```bash
./build_cpu/torch_server --config=config/server.txt --device_mode=cpu --profile_dir=/tmp/infer_profiles
./build_gpu/torch_server --config=config/server_gpu.txt --device_mode=gpu --gpu_id=0 --profile_dir=/tmp/infer_profiles
```

## Profile 抓取与内存泄漏分析指南

### 1. CPU / GPU 接口级性能 Profile

```bash
# 开始抓取（支持 PROFILE_TARGET_CPU / PROFILE_TARGET_GPU / PROFILE_TARGET_CPU_AND_GPU）
grpcurl -plaintext -d '{
  "target": "PROFILE_TARGET_CPU_AND_GPU",
  "record_shapes": true,
  "profile_memory": true,
  "max_duration_sec": 30
}' 127.0.0.1:8080 inference.ProfileService/StartProfile

# 压测期间结束后停止抓取（导出服务 Span JSON 与 *_kineto.json）
grpcurl -plaintext -d '{
  "target": "PROFILE_TARGET_CPU_AND_GPU"
}' 127.0.0.1:8080 inference.ProfileService/StopProfile
```

将输出的 `.json` 与 `*_kineto.json` 文件拖入 Chrome `chrome://tracing` 或 [ui.perfetto.dev](https://ui.perfetto.dev) 即可查看完整的 RPC、特征校验、Batch 排队/执行、Tensor 打包/解包与 GPU Kernel 时间轴。

### 2. jemalloc 堆内存 Profile（定位内存泄漏）

启动服务时设置环境变量（Docker 镜像已默认配置，采样开销极低）：

```bash
export MALLOC_CONF="prof:true,prof_active:false,lg_prof_sample:19"
```

动态开启、抓取并生成差异火焰图/SVG：

```bash
# 开启采样（重置旧采样点）
grpcurl -plaintext -d '{
  "target": "PROFILE_TARGET_JEMALLOC_HEAP",
  "reset_heap_before_start": true
}' 127.0.0.1:8080 inference.ProfileService/StartProfile

# 抓基线快照
grpcurl -plaintext -d '{"output_path": "/tmp/infer_profiles/base.heap"}' \
  127.0.0.1:8080 inference.ProfileService/DumpHeapProfile

# 运行一段时间/压测后停止并抓终态快照
grpcurl -plaintext -d '{
  "target": "PROFILE_TARGET_JEMALLOC_HEAP",
  "output_path": "/tmp/infer_profiles/leak.heap"
}' 127.0.0.1:8080 inference.ProfileService/StopProfile

# 查看实时内存状态
grpcurl -plaintext 127.0.0.1:8080 inference.ProfileService/GetProfileStatus

# 使用 jeprof 对比两次快照定位增量泄漏
jeprof --show_bytes --svg --base=/tmp/infer_profiles/base.heap \
  ./build_cpu/torch_server /tmp/infer_profiles/leak.heap > /tmp/infer_profiles/leak_diff.svg
```

## 监控指标（Prometheus）

开启 `metrics_config.enable: true` 后默认暴露在 `:9090/metrics`：

| 指标名 | 类型 | 标签 | 说明 |
| --- | --- | --- | --- |
| `service_latency_us` | Summary | `service` | gRPC 接口端到端耗时（微秒） |
| `model_latency_us` | Summary | `model` | 模型推理请求耗时（微秒，支持动态新增模型） |
| `infer_requests_total` | Counter | `model`, `status` | 推理请求计数（`OK` / `NOT_FOUND` / `ERROR`） |
| `infer_shed_requests_total` | Counter | `model`, `reason` | 被丢弃/拒绝请求计数（`deadline_exceeded` / `cancelled` / `queue_full`） |
| `cuda_graph_events_total` | Counter | `model`, `event` | CUDA Graph 缓存事件（`hit` / `miss` / `capture` / `fallback`） |
| `model_loaded_versions` | Gauge | `model` | 当前已加载模型版本数 |
| `model_batch_size` | Summary | `model` | 实际执行批次大小 |
| `model_queue_wait_us` | Summary | `model` | Batch 队列平均等待耗时（微秒） |
| `host_buffer_pool_cached_bytes` | Gauge | - | `HostBufferPool` 当前缓存字节数 |
| `host_buffer_pool_ops_total` | Gauge | `result` | `HostBufferPool` 累计命中/未命中次数（`hit` / `miss`） |
| `cuda_memory_allocated_bytes` | Gauge | `device` | CUDA CachingAllocator 当前已分配显存字节数 |
| `cuda_memory_reserved_bytes` | Gauge | `device` | CUDA CachingAllocator 当前已预留显存字节数 |

## 源码目录结构

```text
infer_server/
├── CMakeLists.txt
├── MODULE.bazel                # Bazel Bzlmod 依赖定义
├── BUILD.bazel                 # Bazel 顶层别名与 test_suite
├── .bazelrc                    # Bazel cpu/gpu/release/no_jemalloc 配置
├── bazel/
│   ├── BUILD.bazel             # target_device / enable_jemalloc flags
│   ├── extensions.bzl          # local_deps Bzlmod 扩展
│   └── local_deps.bzl          # LibTorch / CUDA / jemalloc 仓库规则
├── docker/
│   ├── cpu.Dockerfile          # CPU 镜像 (Ubuntu 24.04 + jemalloc + LibTorch 2.16.0 CPU)
│   └── gpu.Dockerfile          # GPU 镜像 (CUDA 13.0.3 cuDNN + jemalloc + LibTorch 2.16.0 cu130)
├── scripts/
│   ├── build_cpu.sh            # CPU 编译脚本 (CMake / --bazel)
│   └── build_gpu.sh            # GPU 编译脚本 (CMake / --bazel)
├── config/
│   ├── server.txt              # CPU 模式主配置
│   ├── server_gpu.txt          # GPU 模式主配置 (CUDA Graph + Stream Pool)
│   ├── models.config           # 热更新模型配置示例
│   └── server.flags            # 默认启动 flags
├── proto/                      # KServe V2 / ProfileService / 配置 / Batch / ModelSpec / DataType Proto
├── src/
│   ├── main.cpp                # 入口与 SIGINT/SIGTERM 优雅停机
│   ├── build_warmup.cpp        # warmup.bin 生成工具
│   ├── batch/                  # SharedBatchScheduler / BatchServable / BatchFactory (异步非阻塞)
│   ├── model/                  # ModelManager / ServableModel / 版本策略 / 池化 PredictContext
│   ├── profile/                # ServerTraceRecorder / Kineto 线程 / JemallocProfiler / ProfileManager
│   ├── servables/              # TorchServable / AotiServable / CudaStreamPool / CudaGraphCache / TensorUtils
│   ├── service/                # TorchServer / KServeImpl (CallbackService) / ProfileServiceImpl / Metrics
│   └── utils/                  # ObjectPool / HostBufferPool / StopWatch / PbText / ItemUtils / LatencyGuard
├── example/
│   ├── model.py                # 示例模型定义
│   ├── export_aoti.py          # TorchScript & AOTInductor (.pt2) 导出脚本
│   └── ...
└── tests/
    ├── test_batch_scheduler.cpp
    ├── test_model_mananger.cpp
    ├── test_pools_and_profiler.cpp
    ├── test_servable.cpp
    ├── test_merge.cpp
    ├── test_versions.cpp
    └── test_prometheus.cpp     # 独立 Prometheus 演示程序（不纳入 CTest）
```
