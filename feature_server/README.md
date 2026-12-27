# feature_server

配置化 + 算子化的 C++17 在线特征提取服务。根据请求中的 `model_name` 与 `item_ids`（以及可选 `user_id` 和 `context_features`），自动推导模型所需的最小正排字段，调用外部 `material_server` (`MaterialService::BatchGet`) 拉取原始特征，按模型 DAG 执行单值 / 多值 / 交叉特征算子及张量分组拼接，最终打包输出面向 `infer_server` 的标准 KServe Predict V2 `inference.ModelInferRequest`。

## 架构与请求链路

```text
上游调用方 (gRPC FeatureService::ExtractFeature)
    │  model_name, item_ids, user_id, context_features
    ▼
[1] FeaturePipeline — 配置快照与 ID 去重
    │  • 根据 CompiledModelPlan 自动推导 required_item_features / required_user_features
    │  • 并发拉取 material_server item/user 命名空间（支持自动分片、超时与重试）
    ▼
[2] MaterialAdapter — material.FeatureValue -> core.RawValue
    │  • 按 MissingItemPolicy (FILL_DEFAULT / SKIP) 处理缺失 item
    ▼
[3] ExtractionEngine — 拓扑排序 DAG 执行引擎
    │  • 13 个内置特征算子（单值 / 多值 / 交叉），支持 ENTITY_DERIVED 级联
    │  • 可选 TensorGroupConfig 沿 dim-1 拼接为统一张量（如 dense_features）
    ▼
[4] TensorPacker — inference.ModelInferRequest 打包
    │  • 兼容 infer_server FeatureChecker 校验
    │  • 支持 typed InferTensorContents 及 raw_input_contents（含 IEEE-754 FP16/BF16）
    ▼
ExtractFeatureResponse { infer_request, item_ids, missing_item_ids, stats }
```

## 目录结构

```text
feature_server/
├── CMakeLists.txt
├── Dockerfile
├── README.md
├── conf/
│   ├── server.pb_txt               # 服务与 material_server 客户端配置
│   └── models/
│       └── ctr_deepfm.pb_txt       # 精排模型特征配置示例
├── proto/
│   ├── material.proto              # 与 material_server 完全一致
│   ├── material_service.proto      # 与 material_server 完全一致
│   ├── data_type.proto             # 与 infer_server 完全一致
│   ├── kserve_predict_v2.proto     # 与 infer_server 线格式完全一致（仅 import 路径统一为 proto/）
│   ├── feature_config.proto        # 特征算子与模型配置 Schema
│   └── feature_service.proto       # FeatureService gRPC 接口
├── src/
│   ├── common/                     # MurmurHash64A、FP16/BF16 转换、字符串与时间工具（零外部依赖）
│   ├── core/                       # 类型系统、OperatorRegistry、DAG ExtractionEngine（零外部依赖）
│   ├── operators/                  # 13 个内置特征算子及显式注册入口
│   ├── adapter/                    # Protobuf 转换、TextFormat 配置编译、ModelInferRequest 打包
│   ├── client/                     # IMaterialClient、GrpcMaterialClient、MockMaterialClient
│   ├── service/                    # FeaturePipeline 与 FeatureServiceImpl
│   ├── server.cpp                  # gRPC 服务端入口（Reflection、HealthCheck、热更新、优雅退出）
│   └── client.cpp                  # 命令行调试客户端
└── tests/
    ├── test_core_operators.cpp     # 纯 C++17 核心与全算子单测
    └── test_feature_pipeline.cpp   # 端到端 Pipeline 与 ModelInferRequest 打包单测
```

## 内置算子一览（13 个）

### 单值特征（5 个）
| 算子名 | 功能 | 关键参数 |
| --- | --- | --- |
| `raw_identity` | 原值透传、类型转换、可选线性缩放 | `default_value/string/bool`, `apply_linear`, `scale`, `offset` |
| `numeric_transform` | 数值变换与截断 | `TRANSFORM_LINEAR / ZSCORE / MIN_MAX / LOG1P / SIGNED_LOG1P / CLIP`, `clip_min/max` |
| `bucketize` | 递增边界分桶（ID 或 one-hot） | `boundaries`, `missing_to_zero_bucket`, `one_hot` |
| `hash_bucket` | MurmurHash64A 哈希分桶 | `num_buckets`, `seed`, `id_offset`, `missing_id`, `prefix` |
| `vocab_lookup` | 词表/文件查表（支持 OOV 哈希回退） | `vocab`, `vocab_file`, `oov_id`, `hash_oov`, `oov_buckets` |

### 多值特征（5 个）
| 算子名 | 功能 | 关键参数 |
| --- | --- | --- |
| `multi_hash_bucket` | 多值/分隔符切分 + 去重 + 截断补齐 + 哈希 | `num_buckets`, `max_length`, `delimiter`, `deduplicate`, `truncate_tail` |
| `multi_vocab_lookup` | 多值/分隔符切分 + 词表查表 + OOV 哈希 | `vocab`, `vocab_file`, `max_length`, `hash_oov`, `oov_buckets` |
| `multi_hot` | Multi-Hot 二值/计数编码（可选 L2 归一化） | `vocab_tokens`, `vocab_file`, `count_mode`, `l2_normalize`, `include_oov_slot` |
| `sequence_pool` | 数值序列多统计量池化 | `pool_types: [MEAN, SUM, MAX, MIN, COUNT, L2_NORM]` |
| `dense_vector` | 定长稠密向量提取/补齐/L2 归一化 | `dim`, `default_value`, `l2_normalize` |

### 交叉特征（3 个）
| 算子名 | 功能 | 关键参数 |
| --- | --- | --- |
| `cross_hash` | 任意 N 路交叉哈希（支持单×单/单×多/多×多笛卡尔积） | `num_buckets`, `max_length`, `max_combinations`, `separator`, `skip_if_any_missing` |
| `cross_numeric` | 双路标量运算或向量点积/余弦相似度 | `ADD / SUB / MUL / DIV / ABS_DIFF / RATIO_DIFF / DOT_PRODUCT / COSINE_SIMILARITY` |
| `cross_set_intersect` | 双路集合交集统计或交集哈希 ID | `SET_COUNT / JACCARD / HIT_FLAG / OVERLAP_LEFT / OVERLAP_RIGHT / INTERSECT_HASH_IDS` |

## gRPC 接口列表

服务名：`feature.FeatureService`（默认监听 `:8081`，启用了 HealthCheck 与 Reflection）：

| RPC | 请求 / 响应 | 说明 |
| --- | --- | --- |
| `ExtractFeature` | `ExtractFeatureRequest` / `ExtractFeatureResponse` | 按 `model_name` + `item_ids`（及可选 `user_id`、`context_features`）拉取正排特征、执行特征算子并打包返回 `inference.ModelInferRequest` |
| `ListModels` | `ListModelsRequest` / `ListModelsResponse` | 列出已加载模型及所需正排字段摘要 |
| `GetModelSchema` | `GetModelSchemaRequest` / `GetModelSchemaResponse` | 查看指定模型的依赖特征与输出推理张量 Schema（首维为 `-1`） |
| `ReloadConfig` | `ReloadConfigRequest` / `ReloadConfigResponse` | 手动重新加载模型配置文件并原子切换快照 |
| `GetStats` | `GetStatsRequest` / `GetStatsResponse` | 查询请求数、失败数、缺失 item 数、正排错误数与已加载模型数 |

错误码映射：参数非法返回 `INVALID_ARGUMENT`，模型不存在返回 `NOT_FOUND`，正排服务调用失败返回 `UNAVAILABLE`，内部错误返回 `INTERNAL`。

## 配置说明

### 服务配置（`conf/server.pb_txt`）

采用 Protobuf TextFormat，未显式填写的字段由 `src/adapter/config_compiler.cpp` 补齐默认值：

| 模块 | 关键字段 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `grpc` | `listen_address` | `"0.0.0.0:8081"` | gRPC 监听地址 |
| `grpc` | `max_receive_message_size_mb` / `max_send_message_size_mb` | `16` / `64` | 最大收发消息大小（MB） |
| `material` | `target` | 必填（示例 `"127.0.0.1:8080"`） | 上游 `material_server` 地址 |
| `material` | `timeout_ms` / `retry_count` | `200` / `0`（示例 `1`） | 单次 RPC 超时（ms）与重试次数（仅对 `UNAVAILABLE` / `DEADLINE_EXCEEDED` / `RESOURCE_EXHAUSTED` 重试） |
| `material` | `max_batch_ids` / `channel_pool_size` | `500` / `2` | 单批 `BatchGet` ID 上限与 gRPC Channel 轮询池大小 |
| `material` | `bypass_local_cache` | `false` | 是否强制跳过正排本地缓存 |
| `service` | `max_items_per_request` | `1000` | 单请求 `item_ids` 数量上限 |
| `service` | `default_item_namespace` / `default_user_namespace` | `"item"` / `"user"` | 模型未显式配置命名空间时的默认值 |
| `service` | `config_reload_interval_sec` | `0` | 定时热更新间隔（秒，`0` 表示关闭） |
| 顶层 | `models_config_dir` / `model_config_files` | 示例 `"conf/models"` | 扫描目录下所有 `*.pb_txt` 模型配置或显式指定文件列表 |

### 模型配置（如 `conf/models/ctr_deepfm.pb_txt`）

- **数据源（`EntitySource`）**：支持 `ENTITY_ITEM`（正排 item）、`ENTITY_USER`（正排 user）、`ENTITY_CONTEXT`（请求携带的 `context_features`）和 `ENTITY_DERIVED`（上游算子产物，支持拓扑排序 DAG 级联与环检测）。
- **缺失策略（`MissingItemPolicy`）**：`MISSING_ITEM_FILL_DEFAULT`（默认填充并保留 batch 对齐）或 `MISSING_ITEM_SKIP`（跳过缺失 item，并记录在 `missing_item_ids` 中）。
- **算子类型推断**：`FeatureSpecConfig.operator_type` 可省略，配置加载时自动根据 `oneof op_param` 推断。
- **派生中间特征与张量分组**：设置 `intermediate_only: true` 的特征仅供下游 `ENTITY_DERIVED` 算子消费，不会输出到 `ModelInferRequest`；`tensor_groups` 可将多个数值型特征沿 dim-1 拼接为统一张量（如 `dense_features` `[B, sum(D_i)]`），被分组吸收的成员特征不再单独输出。

## 协议对接说明

- **正排服务 (`material_server`)**：直接复用 `material.MaterialService::BatchGet`，通过 `feature_server` 中预编译的 `required_item_features` / `required_user_features` 按需拉取最小字段集。
- **推理服务 (`infer_server`)**：输出 `inference.ModelInferRequest`。当任一张量类型为 `DT_FP16` 或 `DT_BF16`，或开启 `use_raw_input_contents` 时，所有张量自动统一编码为 little-endian `raw_input_contents`（不填充 `contents`），以严格满足 KServe V2 与 `infer_server` 的 `FeatureChecker` 规范。

## 自定义算子扩展

1. 继承 `feature::core::FeatureOperator`（定义于 [`src/core/operator_base.h`](src/core/operator_base.h)），实现 `Type()`、`Init(...)`、`OutputFeatureWidth()` 与 `Compute(...)`。
2. 注册算子工厂：在实现文件中使用 `REGISTER_FEATURE_OPERATOR("my_op", MyOp)` 宏，或（推荐，避免静态链接裁剪）在 [`src/operators/register_all_ops.cpp`](src/operators/register_all_ops.cpp) 的 `RegisterAllBuiltinOperators()` 中显式调用 `OperatorRegistry::Instance().Register(...)`。
3. 若需专属参数，在 [`proto/feature_config.proto`](proto/feature_config.proto) 的 `FeatureSpecConfig.op_param` 中新增参数 message，并在 [`src/adapter/config_compiler.cpp`](src/adapter/config_compiler.cpp) 的 `InferOperatorType()` / `ConvertOpParams()` 中补齐转换。

## 构建与运行

```bash
# CMake 构建并运行测试
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure

# 启动服务
./build/feature_server --config_path=conf/server.pb_txt

# 客户端调试
./build/feature_client --server_addr=127.0.0.1:8081 --mode=list_models
./build/feature_client --server_addr=127.0.0.1:8081 --mode=schema --model=ctr_deepfm
./build/feature_client --server_addr=127.0.0.1:8081 --mode=extract \
  --model=ctr_deepfm --user_id=u100 --item_ids=i1,i2
```

### Docker 构建

```bash
docker build -t feature_server:latest .
docker run --rm -p 8081:8081 feature_server:latest
```
