# mithril

C++ 在线服务、基础组件与工具代码集合。

## 代码汇总

### 项目类代码
- [apollo-cpp](apollo-cpp)
  - Apollo 配置平台的 C++ 客户端
  - 支持一站式配置反序列化、容灾等功能
- [infer_server](infer_server)
  - 支持 PyTorch、ONNX 的在线推理服务
- [faiss_server](faiss_server)
  - 基于 Faiss 实现的向量检索服务
  - 支持建库、超参优化
- [strategy_server](strategy_server)
  - 基于 Taskflow 实现的策略服务
- [flow_engine](flow_engine)
  - 基于 Boost.Fiber 实现的图引擎服务
- [feature_server](feature_server)
  - 基于 gRPC + Protobuf 的配置化、算子化在线特征提取服务
  - 对接 `material_server` 正排服务，支持单值/多值/交叉特征算子、DAG 派生与张量分组，并直接打包面向 `infer_server` 的 KServe Predict V2 推理请求
- [material_server](material_server)
  - 基于 gRPC + Protobuf + Redis 的通用正排（物料）查询服务
  - 支持多类型特征过滤、可选本地内存 LRU 与 RocksDB 多级缓存及统计接口
- [target_server](target_server)
  - 基于 Rust + gRPC (`tonic`) + `RoaringBitmap` + `petgraph` + `rayon` 的广告定向与业务过滤服务
  - 单元粒度分片倒排 + 三层更新（`AtomicU8` 就地失效 / 双 buffer 原地 patch / 2h 滚动全量热切换）+ 启动 Kafka 追平 + 纯 CPU 业务过滤 DAG

### 工具与学习代码
- [pb_base_conf](pb_base_conf)
  - 基于 Protobuf TextFormat 实现的配置系统
- [jeprof_in_use](jeprof_in_use)
  - 在线服务集成 jeprof 内存分析工具
- [concurrent_lru_cache](concurrent_lru_cache)
  - 支持并发的 LRU 缓存
- [normal_structs](normal_structs)
  - 一些常用的数据结构
- [cuda_learning](cuda_learning)
  - CUDA 编程学习示例

### 构建与开发环境
- [cmake_source](cmake_source)
  - 基于 CMake 实现依赖拉取及打平
- [docker_dev](docker_dev)
  - Docker 编译镜像集合
