# infer_server

基于 PyTorch（LibTorch）实现的高性能 C++ 在线推理服务，兼容 KServe Predict V2 gRPC 协议，同时支持 **TorchScript (`.pt`)** 与 **AOTInductor (`.pt2`)** 双后端、TF-Serving 风格的多模型/多版本动态管理以及事件驱动动态 Batching。

## 架构与请求链路

```text
gRPC Client (KServe Predict V2)
    │
    ▼
[1] KServeImpl (src/service/kserve_impl.cpp, kserve_infer.cpp)
    │  • Prometheus 服务/模型延迟统计与请求计数
    │  • 按 model_version / version_label / 默认最新版本路由
    │  • 支持 RepositoryModelLoad / RepositoryModelUnload 动态控制
    ▼
[2] ModelManager (src/model/model_manager.cpp, servable_model.cpp)
    │  • Latest / All / Specific 版本策略（Load-before-Unload 零停机切换）
    │  • model_config_file 热更新 + model_repository_path 按需加载
    │  • 生命周期状态机：START -> LOADING -> AVAILABLE -> UNLOADING -> END / DISABLED
    ▼
[3] FeatureChecker (预编译 CompiledModelSpec，热路径零堆分配校验)
    │  • 校验特征名/重复特征/数据类型/形状（支持动态维度 -1、DT_BOOL、raw_input_contents）
    ▼
[4] BatchServable + SharedBatchScheduler (可选，src/batch/)
    │  • condition_variable + steady_clock 微秒级调度（无忙等轮询）
    │  • max_enqueued_batches 背压（返回 RESOURCE_EXHAUSTED）
    │  • allowed_batch_sizes 对齐补齐、变长输入 padding、超大请求切片并发
    ▼
[5] TensorUtils (src/servables/tensor_utils.cpp)
    │  • 单请求 CPU 零拷贝 from_blob；多请求每特征单次连续分配 + memcpy
    │  • CUDA 下使用 pinned memory + non_blocking 异步拷贝
    ▼
[6] 推理后端 (src/servables/)
    ├── TorchServable (model.pt)：eval() + optimize_for_inference() + c10::InferenceMode
    └── AotiServable  (model.pt2)：AOTIModelPackageLoader（多 runner + 可选 CUDA stream）
```

## 核心能力

- **双 PyTorch 推理后端**
  - **TorchScript (`TORCH_BACKEND_TORCHSCRIPT`, `model.pt`)**：自动识别 `Dict[str, Tensor]` 与位置参数 `Tensor` 输入格式（也可在 `feature.txt` 中显式指定 `input_format`）；支持 `Dict` / `Tensor` / `Tuple` / `TensorList` 输出；加载期执行 `eval()` 与 `torch::jit::optimize_for_inference()`（可通过 `disable_optimize_for_inference` 关闭）。
  - **AOTInductor (`TORCH_BACKEND_AOTI`, `model.pt2`)**：基于 `torch::inductor::AOTIModelPackageLoader`（需 LibTorch >= 2.6，CMake 自动探测 `ENABLE_AOTI`），支持 `aoti_num_runners` 多 runner 并发、`aoti_run_single_threaded`、`aoti_model_name`，CUDA 编译环境下自动传递当前 `cudaStream_t`。
  - **自动探测 (`TORCH_BACKEND_AUTO`)**：优先加载 `model.pt2`，否则回退到 `model.pt`。
  - **数据类型支持**：`DT_BOOL`、`DT_INT32`、`DT_UINT32`、`DT_INT64`、`DT_UINT64`、`DT_FLOAT`、`DT_DOUBLE`，以及通过 `raw_input_contents` / `raw_output_contents` 传输的 `DT_FP16` / `DT_BF16`。
- **TF-Serving 风格多模型 / 多版本动态管理（无多平台抽象）**
  - **版本策略**：`Latest(num_versions)`、`All`、`Specific`，统一采用 **Load-before-Unload**（先加载新版本成功，再卸载淘汰/删除版本）。
  - **版本标签 (`version_labels`)**：支持在配置中为指定版本号绑定标签（优先级高于 `feature.txt` 中的 `label`），变更时可热更新路由而无需重载模型权重。
  - **配置热更新 (`model_config_file`)**：后台定时轮询 `ModelConfigList` 文件变化（`config_poll_interval_sec`），自动新增模型、卸载移除模型、热更新标签或重建变更模型。
  - **模型仓库动态加载/卸载**：通过 `RepositoryModelLoad` / `RepositoryModelUnload` RPC 从 `model_repository_path` 按需注册加载或卸载释放内存。
  - **生命周期与失败重试**：维护 `START -> LOADING -> AVAILABLE -> UNLOADING -> END / DISABLED` 状态；失败版本达到 `max_load_retries` 后暂停重试，磁盘文件 `mtime` 变更后自动恢复重试。
  - **并行加载**：支持 `num_load_threads` 并行扫描与加载多模型，加快冷启动。
- **事件驱动动态 Batching**
  - 基于 `std::condition_variable` + `std::chrono::steady_clock` 的事件驱动微秒级调度（无 `sleep` 轮询）。
  - **Zero-protobuf-merge**：直接在 Tensor 层完成批量合并与结果切片，避免中间 Protobuf 二次拷贝。
  - 支持 `max_batch_size`、`batch_timeout_micros`、`max_enqueued_batches` 背压保护（队列满直接返回 gRPC `RESOURCE_EXHAUSTED`）。
  - 支持 `allowed_batch_sizes` 档位补齐、`pad_variable_length_inputs` 变长特征补齐、`enable_large_batch_splitting` 超大请求按 `max_batch_size` 分片并发执行并自动拼接回包。
  - 支持全局 `BatchConfig` 及模型级 `ModelConfig.batch_config` 独立覆盖。
- **性能优化与工程健壮性**
  - 预编译 `CompiledModelSpec` + 栈位图 `uint64_t seen_mask` 校验输入（支持 `> 64` 特征回退），消除热路径集合构造与堆分配。
  - 支持 `raw_input_contents` / `raw_output_contents`（请求含 `raw_input_contents` 或 `parameters["raw_output"].bool_param = true` 时返回原始字节，降低 Protobuf repeated 字段序列化开销）。
  - 启动期统一配置 PyTorch `intra_op_threads` / `inter_op_threads` 与 `setGraphExecutorOptimize(true)`，推理路径仅保留 `c10::InferenceMode`。
  - 逐请求调试日志降为 `VLOG(1)`，避免高 QPS 日志 I/O 阻塞；`SIGINT`/`SIGTERM` 通过 `sig_atomic_t` + 监听线程触发优雅停机。

## Protobuf 与 gRPC 接口

### Schema 定义

- [`proto/kserve_predict_v2.proto`](proto/kserve_predict_v2.proto)：KServe Predict V2 gRPC 服务接口。
- [`proto/server_config.proto`](proto/server_config.proto)：`ServerConfig`、`ModelManagerConfig`、`ModelConfigList`、`ModelConfig`、`ServableVersionPolicy`、`TorchRuntimeConfig`、`GrpcConfig`、`MetricsConfig` 配置 Schema。
- [`proto/batch_config.proto`](proto/batch_config.proto)：`BatchConfig` 动态批处理配置。
- [`proto/model_spec.proto`](proto/model_spec.proto)：`ModelSpec`、`FeatureSpec`、`InputFormat`（对应模型目录下的 `feature.txt`）。
- [`proto/data_type.proto`](proto/data_type.proto)：张量数据类型枚举（含 `DT_FP16`、`DT_BF16`）。

### gRPC RPC 列表（`inference.GRPCInferenceService`）

| RPC | 说明 |
| --- | --- |
| `ServerLive` | 服务存活检查 |
| `ServerReady` | 服务就绪检查（`ModelManager` 已初始化运行） |
| `ModelReady` | 指定模型（及可选 `version`）是否就绪 |
| `ServerMetadata` | 返回服务名、Git 版本及支持的扩展（`torchscript`、`aoti`、`dynamic_batching`、`model_repository_control`） |
| `ModelMetadata` | 返回模型平台（`pytorch_torchscript` / `pytorch_aoti`）、已加载版本列表、输入/输出张量元信息 |
| `ModelInfer` | 执行推理，支持 `model_version` / `version_label` / 默认最新版本选择，支持 typed contents 与 raw bytes |
| `RepositoryModelLoad` | 动态加载/重新扫描指定模型（未注册且配置了 `model_repository_path` 时自动注册加载） |
| `RepositoryModelUnload` | 动态卸载指定模型并释放资源 |

错误码映射：输入/特征/形状错误返回 `INVALID_ARGUMENT`，模型或版本不存在返回 `NOT_FOUND`，batch 队列满返回 `RESOURCE_EXHAUSTED`，未启用后端（如未编译 `ENABLE_AOTI`）返回 `UNIMPLEMENTED`，其余内部错误返回 `INTERNAL`。

## 模型目录结构、描述与导出

### 模型目录结构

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

### `feature.txt` 示例

```text
feature_specs {
  name: "img"
  shape: 1
  shape: 28
  shape: 28
  dtype: DT_FLOAT
}
output_specs {
  name: "result"
  shape: 10
  dtype: DT_FLOAT
}
# label: "stable"                       # 可选默认标签（会被 ModelConfig.version_labels 覆盖）
input_format: INPUT_FORMAT_TENSOR_LIST  # 可选：AUTO / DICT / TENSOR_LIST
```

- `feature_specs.shape` 描述单条样本形状（不含 batch 维），变长维度可填 `-1`。
- `output_specs` 对位置参数输出的 AOTI 模型及 `ModelMetadata` 响应尤为有用；缺省时自动命名为 `output_0`、`output_1`...

### 导出 TorchScript & AOTI 模型

```bash
# 同时导出 TorchScript (model.pt) 与动态 batch AOTInductor (model.pt2)
python3 example/export_aoti.py --out-dir data/export --format both --device cpu --max-batch 64

# 仅导出 AOTI
python3 example/export_aoti.py --out-dir data/model_aoti/20260101 --format aoti --device cpu --max-batch 64
```

### 生成预热文件 `warmup.bin`

```bash
./build/build_warmup --input=example/request_2.json --output=data/model_1/20220101/warmup.bin
```

## 配置与热更新说明

- [`config/server.txt`](config/server.txt)：主配置文件（TextFormat `ServerConfig`），包含：
  - `grpc_port` / `grpc_config`：监听端口及最大收发消息字节数（默认 64 MB）。
  - `torch_runtime_config`：`intra_op_threads`、`inter_op_threads`。
  - `metrics_config`：Prometheus 开关、端口、滑动窗口（秒）与分位数配置。
  - `model_manager_config`：
    - `poll_interval_sec`：模型目录版本扫描间隔。
    - `model_config_file` / `config_poll_interval_sec`：外置 `ModelConfigList` 配置文件路径与热更新轮询间隔。
    - `model_repository_path`：`RepositoryModelLoad` 自动发现模型的根目录。
    - `num_load_threads` / `max_load_retries`：并行加载线程数与失败重试上限。
    - `batch_config`：全局动态 Batching 默认配置。
    - `model_configs`：模型列表（支持 `backend`、`device`、`device_index`、`policy`、`version_labels`、`use_batch`、`batch_config`、`aoti_num_runners`、`aoti_run_single_threaded`、`aoti_model_name`、`disable_optimize_for_inference`、`require_warmup`、`skip_success_file_check`）。
- [`config/models.config`](config/models.config)：热更新 `ModelConfigList` 示例。在 `server.txt` 的 `model_manager_config` 中添加 `model_config_file: "config/models.config"` 即可启用配置文件热更新。
- [`config/server.flags`](config/server.flags)：默认启动参数（`--config`、`--alsologtostderr`）。

## 监控指标（Prometheus）

开启 `metrics_config.enable: true` 后默认暴露在 `:9090/metrics`：

| 指标名 | 类型 | 标签 | 说明 |
| --- | --- | --- | --- |
| `service_latency_us` | Summary | `service` | gRPC 接口端到端耗时（微秒） |
| `model_latency_us` | Summary | `model` | 模型推理请求耗时（微秒，支持动态新增模型） |
| `infer_requests_total` | Counter | `model`, `status` | 推理请求计数（`OK` / `NOT_FOUND` / `ERROR`） |
| `model_batch_size` | Summary | `model` | 实际执行批次大小 |
| `model_queue_wait_us` | Summary | `model` | Batch 队列平均等待耗时（微秒） |

## 构建、测试与运行

### 方式一：CMake 构建

依赖：CMake >= 3.18、LibTorch（2.6+ 自动开启 `ENABLE_AOTI`）、Protobuf、gRPC、Boost（`filesystem` / `unit_test_framework`）、glog、gflags、Abseil、prometheus-cpp；检测到 CUDA 与 `TORCH_CUDA_LIBRARIES` 时自动开启 `ENABLE_CUDA`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTorch_ROOT=/opt/libtorch
cmake --build build -j$(nproc)

# 运行单元测试（test_batch_scheduler / test_model_mananger / test_servable / test_merge / test_versions）
ctest --test-dir build --output-on-failure

# 启动服务（也可使用 --flagfile=config/server.flags）
./build/torch_server --config=config/server.txt
```

### 方式二：Docker 构建与运行

[`Dockerfile`](Dockerfile) 基于 Ubuntu 22.04 + LibTorch 2.6.0 CPU（同时支持 TorchScript 与 AOTInductor）：

```bash
docker build -t infer_server:latest .
docker run --rm -p 8080:8080 -p 9090:9090 infer_server:latest
```

### gRPC 快速验证（`grpcurl`）

```bash
# 健康检查与服务元信息
grpcurl -plaintext 127.0.0.1:8080 inference.GRPCInferenceService/ServerReady
grpcurl -plaintext 127.0.0.1:8080 inference.GRPCInferenceService/ServerMetadata

# 查询模型元信息
grpcurl -plaintext -d '{"name":"MODEL_1"}' 127.0.0.1:8080 inference.GRPCInferenceService/ModelMetadata

# 动态加载 / 卸载模型
grpcurl -plaintext -d '{"model_name":"MODEL_1"}' 127.0.0.1:8080 inference.GRPCInferenceService/RepositoryModelLoad
grpcurl -plaintext -d '{"model_name":"MODEL_1"}' 127.0.0.1:8080 inference.GRPCInferenceService/RepositoryModelUnload

# 查看 Prometheus 指标
curl -s http://127.0.0.1:9090/metrics | grep -E 'model_latency_us|infer_requests_total|model_batch_size'
```

## 源码目录结构

```text
infer_server/
├── CMakeLists.txt
├── Dockerfile
├── config/
│   ├── server.txt              # 主服务配置
│   ├── models.config           # 热更新模型配置示例
│   └── server.flags            # 默认启动 flags
├── proto/                      # KServe V2 / 配置 / Batch / ModelSpec / DataType Proto
├── src/
│   ├── main.cpp                # 入口与 SIGINT/SIGTERM 优雅停机
│   ├── build_warmup.cpp        # warmup.bin 生成工具
│   ├── batch/                  # SharedBatchScheduler / BatchServable / BatchFactory
│   ├── model/                  # ModelManager / ServableModel / 版本策略 / Context / Status
│   ├── servables/              # TorchServable / AotiServable / TorchFactory / FeatureChecker / TensorUtils
│   ├── service/                # TorchServer / KServeImpl / Metrics
│   └── utils/                  # StopWatch / PbText / ItemUtils / LatencyGuard
├── example/
│   ├── model.py                # 示例模型定义
│   ├── export_aoti.py          # TorchScript & AOTInductor (.pt2) 导出脚本
│   └── ...
└── tests/
    ├── test_batch_scheduler.cpp
    ├── test_model_mananger.cpp
    ├── test_servable.cpp
    ├── test_merge.cpp
    ├── test_versions.cpp
    └── test_prometheus.cpp     # 独立 Prometheus 演示程序（不纳入 CTest）
```
