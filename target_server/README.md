# target_server

基于 **Rust + gRPC (`tonic`) + `RoaringBitmap` + `petgraph` + `rayon`** 的高性能在线广告定向与业务过滤服务。

面向百 GB 级纯内存计算（无外部 RPC I/O）、高并发低延迟场景设计：
- **四层正排 + 独立 `Target` 定向表**：`Account` → `Campaign` → `Unit` → `Creative` 为真实业务字段（负责逻辑过滤），每个 `Unit` 通过 `target_id` 关联一份 `Target` 定向表。
- **单元粒度分片倒排**：按 `unit_id % num_shards` 分片，每片独立 `DoubleBuffer<ShardIndex>`，支持 2 小时全量快照**逐片滚动热切换**（峰值额外内存仅 `1 / num_shards`）。
- **三层更新策略**：快变状态/余额/预算走 O(1) `AtomicU8` 就地失效；`Target` 变更走备槽原地增量 `patch`；结构/排期变更与 2 小时全量做分片重建与 Compaction。
- **启动追平闸门**：开启 Kafka 时，先加载全量并追平至分区高水位线、同步分片索引，再开放 gRPC 端口。
- **编译期 DAG + 纯 CPU 隔离执行**：启动期用 `petgraph` 判环并拓扑编译业务过滤规则；请求期通过 `oneshot` 派发至独立 `rayon::ThreadPool`，支持 `rayon::scope` 图级并行与 `par_chunks` 数据级并行，彻底隔离 Tokio 网络 I/O。

## 目录结构

```text
target_server/
├── Cargo.toml                 # 工程依赖与 Release LTO 配置
├── build.rs                   # protoc-bin-vendored 自动编译 proto
├── conf/
│   └── server.toml            # 分片、计算线程池、Kafka 追平、2h 热重载、DAG 与维度配置
├── proto/
│   ├── ad_model.proto         # 四层真实字段实体、Target 定向表与增量消息
│   └── target_service.proto   # gRPC 接口（定向特征 + 业务过滤参数 + 分片统计）
├── src/
│   ├── lib.rs
│   ├── target_fields.rs       # Target 13 维度元信息（密集数组 / premerge 配置）
│   ├── config.rs              # 配置加载与校验
│   ├── metrics.rs             # 运行指标（含 patch_count / full_reload_count）
│   ├── forward.rs             # 四层正排 + Target + DeltaRing 增量环形缓冲
│   ├── updater.rs             # 版本幂等增量应用逻辑
│   ├── snapshot.rs            # length-delimited protobuf 快照读写
│   ├── double_buffer.rs       # 无锁双 Buffer（支持 update 与 patch_or_rebuild）
│   ├── inverted.rs            # 单元粒度 ShardIndex、SOA 元信息、密集数组与 Run 压缩
│   ├── sharded_index.rs       # 分片管理器与三层更新调度
│   ├── reloader.rs            # 2 小时周期全量快照滚动热切换（Staging + DeltaRing 回放）
│   ├── dag.rs                 # petgraph 编译 + rayon 执行的纯内存业务过滤 DAG
│   ├── filter.rs              # 定向（自适应 SmallVec/RoaringBitmap）+ 业务 DAG 流水线
│   ├── service.rs             # tonic 服务（派发计算至 rayon 线程池）
│   ├── kafka.rs               # Kafka 水位追平与稳态增量消费
│   └── bin/
│       ├── server.rs
│       ├── client.rs
│       └── gen_data.rs
└── tests/
    └── grpc_e2e.rs
```

## 请求与索引架构

```mermaid
flowchart TB
    subgraph Update["三层更新与热重载"]
        Snap["全量快照 (2h)"] --> Reloader["FullReloader (Staging + DeltaRing)"]
        Kafka["Kafka 增量 (启动追平水位)"] --> Ring["DeltaRing"]
        Kafka --> Fwd["ForwardIndex (ArcSwap)"]
        Reloader --> Fwd
        Fwd -->|"第 1 层: 状态/余额/预算"| Live["AtomicU8 就地失效"]
        Fwd -->|"第 2 层: Target diff"| Patch["DoubleBuffer::patch_or_rebuild"]
        Reloader -->|"第 3 层: 逐片 Compaction"| Roll["rolling_full_reload"]
    end

    subgraph Query["请求处理（独立 rayon 线程池）"]
        Req["gRPC FilterRequest"] --> Route["按 creative_id 路由分片"]
        Route --> Target["单元粒度定向过滤\n(<=32 SmallVec / >32 RoaringBitmap)"]
        Target --> DAG["petgraph + rayon 业务过滤 DAG\n(media_block / creative_spec / bid_floor -> dedup_cap -> bid_rank_truncate)"]
        DAG --> Resp["gRPC FilterResponse"]
    end
```

## 核心性能优化点

1. **单元粒度倒排**：倒排只索引 `unit_doc_id`（而非 `creative_doc_id`），创意数倍于单元数时显著降低内存与求交规模；创意审核/停投不影响定向倒排。
2. **`doc_id` 聚簇分配**：全量建索引时按 `(account_id, campaign_id, unit_id)` 排序分配连续 `doc_id`，并用 `push()` 顺序写入 `RoaringBitmap`（`roaring-rs` 0.10 内置 Array/Bitmap 自适应容器；如需 Run Container RLE 压缩可评估 `croaring`）。
3. **密集数组 + 预并入 `no_include`**：小值域单值维度（`age`/`gender`/`os`/`network`/`carrier`/`device_brand`/`app_category`/`slot`/`hour`/`weekday`）直接用 `Vec<RoaringBitmap>` 预存 `effective[v] = raw[v] | no_include`，检索时一次原地 `result &= eff` 零临时分配。高基数维度使用 `FxHashMap` 替代默认 `SipHash`。
4. **按过滤率排序维度 (`dim_order`)**：依据 `restricted.len()` 降序遍历维度，尽早触发空结果提前退出。
5. **自适应小候选集快路径**：分片内有效单元数 `<= 32` 时跳过 `RoaringBitmap` 构造，直接用 `SmallVec` + `contains`。
6. **SOA 扁平正排**：`UnitMeta` / `CreativeMeta` 按 `doc_id` 连续排列，供业务过滤 DAG O(1) 无锁下标直读。
7. **生产 Linux 部署建议**：
   - 使用 `--release` 构建（已开启 `lto = "thin"`, `codegen-units = 1`）。
   - 百 GB 规模建议启用 `tikv-jemallocator`、大页内存（THP `madvise`）以及按 NUMA 节点绑核多实例部署（或 `numactl --interleave=all`）。

## 业务过滤 DAG 说明

在 [conf/server.toml](conf/server.toml) 的 `[[dag.nodes]]` 中配置依赖关系，启动时由 `petgraph` 做环检测与拓扑排序。内置算子：

- `media_block`：行业/客户黑名单（`BIZ_BLOCKED_INDUSTRY` / `BIZ_BLOCKED_ACCOUNT`）
- `creative_spec`：创意类型与尺寸（`BIZ_CREATIVE_TYPE` / `BIZ_CREATIVE_SIZE`）
- `bid_floor`：底价过滤（`BIZ_BELOW_MIN_BID`）
- `dedup_cap`：同客户/同计划频次上限（`BIZ_ACCOUNT_CAP` / `BIZ_CAMPAIGN_CAP`）
- `bid_rank_truncate`：按出价降序排序并按 `top_k` 截断（`BIZ_TRUNCATED`）

前三个纯谓词节点无依赖时通过 `rayon::scope` 并行执行；单节点候选较多时通过 `par_chunks` 数据并行。

## 构建、测试与运行

```bash
cd target_server

# 调试构建 / 测试（含 kafka 与不含 kafka）
cargo build
cargo test
cargo test --no-default-features

# 生产优化构建（thin LTO）
cargo build --release --bins

# 1. 生成全量快照
cargo run --release --bin gen_data -- snapshot --out data/snapshot.pb

# 2. 启动服务端
./target/release/server --config conf/server.toml

# 3. 查看统计信息
./target/release/client stats

# 4. 定向 + 业务过滤查询（debug 模式）
./target/release/client filter \
  --candidates 1,2,3,4,5,6,7,8,9,10,99999 \
  --user age=3 --user region=10 --req os=1 --req weekday=6 \
  --min-bid 500 --max-per-account 1 --top-k 5 --debug

# 5. 并发压测
./target/release/client bench --requests 10000 --concurrency 16 --num-candidates 500 --min-bid 100 --top-k 50
```
