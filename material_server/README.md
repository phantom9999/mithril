# material_server

通用正排（物料）查询服务，基于 gRPC + Protobuf + Redis（`redis-plus-plus`）实现，支持可选的 L1 本地内存 LRU 缓存、L2 本地 RocksDB 持久化缓存，以及在线 **CPU Profile（gperftools `libprofiler` 采样 + 内置阶段级 Chrome Trace）** 与 **jemalloc 堆内存分析** gRPC 接口。

## 目录结构

```text
material_server/
├── CMakeLists.txt                     # C++17 构建脚本（RocksDB / jemalloc / gperftools 均为可选开关）
├── Dockerfile                         # Ubuntu 22.04 构建镜像（内置 jemalloc 5.3.0 --enable-prof 与 libprofiler）
├── README.md                          # 服务说明文档
├── conf/
│   └── server.pb_txt                  # Protobuf TextFormat 配置示例
├── proto/
│   ├── material.proto                 # 正排数据模型（FeatureValue、MaterialRecord、CacheEnvelope）
│   ├── material_service.proto         # 正排查询与统计 gRPC 接口（BatchGet、GetStats）
│   ├── profile_service.proto          # 性能与内存分析 gRPC 接口（ProfileService）
│   └── server_config.proto            # 服务配置 Schema
└── src/
    ├── common/
    │   ├── config_loader.h/.cpp       # TextFormat 配置加载、默认值填充与校验
    │   └── time_utils.h               # 毫秒 / 微秒时间戳工具
    ├── cache/
    │   ├── cache_stats.h              # 本地缓存通用类型与统计结构
    │   ├── memory_lru_cache.h/.cpp    # L1：分片线程安全内存 LRU 缓存
    │   └── rocksdb_cache.h/.cpp       # L2：本地 RocksDB 持久化缓存（ENABLE_ROCKSDB）
    ├── storage/
    │   └── redis_store.h/.cpp         # L3：远端 Redis 存储（STANDALONE / CLUSTER 按 slot 分组）
    ├── profile/
    │   └── profiler.h/.cpp            # TraceRecorder、CpuSamplingProfiler、JemallocProfiler、ProfileManager
    ├── engine/
    │   └── material_engine.h/.cpp     # 核心调度引擎（多级查透、回填、特征过滤与 Trace 埋点）
    ├── service/
    │   ├── material_service_impl.h/.cpp  # MaterialService gRPC 实现
    │   └── profile_service_impl.h/.cpp   # ProfileService gRPC 实现
    ├── server.cpp                     # 服务端入口（健康检查、Reflection、信号优雅退出）
    └── client.cpp                     # 命令行示例客户端（查询 / 统计 / Profile 控制）
```

## 架构与查询链路

请求进入 `BatchGet` 后，按以下三级链路查透并自动回填：

```text
BatchGetRequest (namespace, ids, feature_names, bypass_local_cache)
    │
    ▼
[1] L1 MemoryLruCache（可选，分片并发 LRU，零反序列化读取）
    │ miss
    ▼
[2] L2 RocksDBCache（可选，MultiGet / WriteBatch，本地持久化缓存）
    │ miss  (命中则回填 L1)
    ▼
[3] L3 RedisStore（STANDALONE / CLUSTER 按 slot 分组 MGET）
    │       (命中则原始字节回填 L2，反序列化后回填 L1)
    ▼
按 feature_names 过滤特征（为空返回全量）并组装 BatchGetResponse
```

## Protobuf 定义

- [`proto/material.proto`](proto/material.proto)
  - `FeatureValue`：通过 `oneof` 支持标量（`int32`/`int64`/`uint32`/`uint64`/`float`/`double`/`bool`/`string`/`bytes`）与对应数组类型（`Int32List` .. `BytesList`）。
  - `MaterialRecord`：Redis 实际存储的值结构（`id`、`map<string, FeatureValue> features`、`update_time_ms`、`version`）。
  - `CacheEnvelope`：RocksDB L2 缓存内部包装（存原始 `MaterialRecord` 字节流 + `expire_at_ms`）。
- [`proto/material_service.proto`](proto/material_service.proto)
  - `rpc BatchGet(BatchGetRequest) returns (BatchGetResponse)`：批量查询物料并按特征列表过滤。
  - `rpc GetStats(GetStatsRequest) returns (GetStatsResponse)`：查询全局与各级缓存命中统计。
- [`proto/profile_service.proto`](proto/profile_service.proto)
  - `rpc StartProfile(StartProfileRequest) returns (StartProfileResponse)`：启动 CPU Profile（gperftools `.prof` + Chrome Trace `.json`）或 jemalloc 堆采样。
  - `rpc StopProfile(StopProfileRequest) returns (StopProfileResponse)`：停止并导出 Profile 文件与 jemalloc 实时统计。
  - `rpc DumpHeapProfile(DumpHeapProfileRequest) returns (DumpHeapProfileResponse)`：导出 jemalloc 堆快照（`.heap`），支持导出后重置采样计数。
  - `rpc GetProfileStatus(GetProfileStatusRequest) returns (GetProfileStatusResponse)`：查询当前 Profiling 状态、历史产物路径及 jemalloc 内存统计。
- [`proto/server_config.proto`](proto/server_config.proto)
  - TextFormat 配置文件 Schema，对应示例 [`conf/server.pb_txt`](conf/server.pb_txt)。

### Redis Key 规则

- 若配置了 `redis.key_prefix`：`<key_prefix>:<namespace_name>:<id>`
- 否则：`<namespace_name>:<id>`
- 若请求中 `namespace_name` 为空，使用 `service.default_namespace`（默认 `"default"`）。

## 配置说明

配置文件采用 Protobuf TextFormat（示例见 [`conf/server.pb_txt`](conf/server.pb_txt)），未显式填写的字段由 `config_loader.cpp` 自动补齐默认值：

| 模块 | 关键字段 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `grpc` | `listen_address` | `"0.0.0.0:8080"` | gRPC 监听地址 |
| `grpc` | `max_receive_message_size_mb` / `max_send_message_size_mb` | `16` / `64` | 最大收发消息大小（MB） |
| `redis` | `mode` | `STANDALONE` | `STANDALONE` 或 `CLUSTER`（集群模式按 CRC16 slot 分组查询） |
| `redis` | `host` / `port` / `password` / `db` | 必填 / `6379` / `""` / `0` | Redis 连接信息（`db` 仅单机模式生效） |
| `redis` | `connect_timeout_ms` / `socket_timeout_ms` | `500` / `500` | 连接与读写超时（ms） |
| `redis` | `pool_size` / `mget_batch_size` | `8` / `100` | 连接池大小与单批 `MGET` 数量 |
| `redis` | `key_prefix` | `""`（示例 `"mat"`） | 可选 Redis Key 前缀 |
| `memory_cache` | `enabled` / `max_entries` / `shard_count` / `ttl_seconds` | `false`（示例 `true`） / `100000` / `64` / `0`（示例 `300`） | L1 分片内存 LRU 开关、容量、分片数与 TTL（`0` 表示永不过期） |
| `rocksdb_cache` | `enabled` / `db_path` / `ttl_seconds` | `false` / 启用时必填 / `0`（示例 `3600`） | L2 本地 RocksDB 开关、目录与 TTL |
| `rocksdb_cache` | `block_cache_mb` / `write_buffer_mb` / `max_open_files` | `256` / `64` / `1000` | RocksDB 内存与文件句柄参数 |
| `service` | `max_batch_ids` / `default_namespace` | `1000` / `"default"` | 单请求 ID 数上限与默认命名空间 |
| `profile` | `output_dir` / `default_cpu_duration_sec` / `max_trace_events` | `"/tmp/material_profiles"` / `60` / `500000` | Profile 默认输出目录、CPU 自动停止超时（秒）与 Trace 事件上限 |

## 构建方式

### 方式一：CMake 构建

```bash
# 默认启用 RocksDB、jemalloc 堆分析与 gperftools CPU 采样（仅链接 libprofiler，不链接 tcmalloc）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_ROCKSDB=ON \
  -DENABLE_JEMALLOC=ON \
  -DENABLE_CPU_PROFILER=ON
cmake --build build -j$(nproc)

# 可按需关闭任意可选组件
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_ROCKSDB=OFF \
  -DENABLE_JEMALLOC=OFF \
  -DENABLE_CPU_PROFILER=OFF
cmake --build build -j$(nproc)
```

> 说明：`gperftools` 仅链接 CPU 采样库 `libprofiler`，**不会**链接 `tcmalloc`，因此可与 `jemalloc` 安全共存，无分配器冲突。

### 方式二：Docker 构建

```bash
docker build -t material_server:latest .
```

## 运行与调用示例

```bash
# 启动服务端（若需运行时动态启停 jemalloc 堆采样，需携带 MALLOC_CONF）
MALLOC_CONF="prof:true,prof_active:false,lg_prof_sample:19" \
  ./build/material_server --config_path=conf/server.pb_txt

# 批量查询（返回全部特征）
./build/material_client --server_addr=127.0.0.1:8080 --mode=get --namespace_name=default --ids=item_1,item_2

# 批量查询（仅返回指定特征，跳过本地缓存）
./build/material_client --server_addr=127.0.0.1:8080 --mode=get --ids=item_1 --features=title,score --bypass_local_cache=true

# 查看统计信息
./build/material_client --server_addr=127.0.0.1:8080 --mode=stats
```

## CPU 与 jemalloc 性能分析

### 内置阶段级 Trace Span

开启 CPU Profile 后，除 `libprofiler` 采样 `.prof` 外，内置 `TraceRecorder`（未开启时仅一次 relaxed atomic 判断）会在 `BatchGet` 全链路自动记录以下 7 个 Span 并导出为 Chrome Trace / Perfetto JSON：

- `BatchGet`（顶层总耗时）
- `L1.BatchGet`（L1 内存 LRU 查询）
- `L2.BatchGet`（L2 RocksDB `MultiGet`）
- `L2.ParseAndBackfillL1`（L2 反序列化与回填 L1）
- `Redis.BatchGet`（L3 Redis 回源）
- `Redis.ParseAndBackfill`（Redis 反序列化与回填 L1/L2）
- `FilterAndAssemble`（特征过滤与响应组装）

### `MALLOC_CONF` 参数说明

- `prof:true`：启用 jemalloc 堆采样基础设施（运行时动态控制的前提）。
- `prof_active:false`：默认不激活采样，线上零额外开销，需要排查时再通过 `StartProfile` 打开。
- `lg_prof_sample:19`：采样间隔为 $2^{19}$ 字节（512 KiB），可根据性能与精度需求调整。

### 抓取与分析命令

```bash
# 1. 启动 CPU Profile（默认 60s 后 watchdog 自动停止并刷盘；未指定路径时输出到 profile.output_dir）
./build/material_client --server_addr=127.0.0.1:8080 \
  --mode=profile_start --profile_target=cpu --profile_duration=30 --profile_output=/tmp/mat_cpu

# 2. 手动停止 CPU Profile（生成 /tmp/mat_cpu.prof 和 /tmp/mat_cpu.json）
./build/material_client --server_addr=127.0.0.1:8080 \
  --mode=profile_stop --profile_target=cpu

# 3. 启停 jemalloc 堆采样并导出快照
./build/material_client --server_addr=127.0.0.1:8080 \
  --mode=profile_start --profile_target=heap --reset_heap=true
./build/material_client --server_addr=127.0.0.1:8080 \
  --mode=heap_dump --profile_output=/tmp/mat_before.heap
./build/material_client --server_addr=127.0.0.1:8080 \
  --mode=profile_stop --profile_target=heap --profile_output=/tmp/mat_after.heap

# 4. 查看当前 Profiling 状态及 jemalloc 内存统计
./build/material_client --server_addr=127.0.0.1:8080 --mode=profile_status

# 5. 分析产物
#   - CPU 采样火焰图 / 热点函数：
pprof --svg ./build/material_server /tmp/mat_cpu.prof > cpu.svg
#   - 阶段耗时 Trace：用 Perfetto (https://ui.perfetto.dev) 或 chrome://tracing 打开 /tmp/mat_cpu.json
#   - jemalloc 堆增长 / 泄漏对比：
jeprof --show_bytes --pdf --base=/tmp/mat_before.heap ./build/material_server /tmp/mat_after.heap > heap_diff.pdf
```
