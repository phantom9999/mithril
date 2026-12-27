# material_server

通用正排（物料）查询服务，基于 gRPC + Protobuf + Redis（`redis-plus-plus`）实现，支持可选的 L1 本地内存 LRU 缓存与 L2 本地 RocksDB 持久化缓存。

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
- [`proto/server_config.proto`](proto/server_config.proto)
  - TextFormat 配置文件 Schema，对应示例 [`conf/server.pb_txt`](conf/server.pb_txt)。

### Redis Key 规则

- 若配置了 `redis.key_prefix`：`<key_prefix>:<namespace_name>:<id>`
- 否则：`<namespace_name>:<id>`
- 若请求中 `namespace_name` 为空，使用 `service.default_namespace`（默认 `"default"`）。

## 构建方式

### 方式一：CMake 构建

```bash
# 默认启用 RocksDB L2 缓存支持
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_ROCKSDB=ON
cmake --build build -j$(nproc)

# 若构建环境未安装 RocksDB，可关闭编译选项
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_ROCKSDB=OFF
cmake --build build -j$(nproc)
```

### 方式二：Docker 构建

```bash
docker build -t material_server:latest .
```

## 运行与调用示例

```bash
# 启动服务端
./build/material_server --config_path=conf/server.pb_txt

# 批量查询（返回全部特征）
./build/material_client --server_addr=127.0.0.1:8080 --mode=get --namespace_name=default --ids=item_1,item_2

# 批量查询（仅返回指定特征，跳过本地缓存）
./build/material_client --server_addr=127.0.0.1:8080 --mode=get --ids=item_1 --features=title,score --bypass_local_cache=true

# 查看统计信息
./build/material_client --server_addr=127.0.0.1:8080 --mode=stats
```
