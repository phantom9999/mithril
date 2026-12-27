# 简介

基于 Faiss 实现的向量检索服务，包含离线建库工具 `faiss_builder` 和在线 gRPC 检索服务 `faiss_server`。

## 目录结构

- `proto/`: 配置、数据源、Manifest 与 gRPC 服务协议定义
- `conf/`: 建库配置 `builder.pb_txt` 与服务配置 `server.pb_txt`
- `src/common/`: 配置读写、路径/原子发布工具、计时器、L2 归一化与索引映射
- `src/builder/`: 离线建库程序，支持临时目录写入 + `manifest.pb_txt` + 原子 `rename` 发布
- `src/server/`: 在线检索服务，支持单原子快照热更新、多索引参数配置、可选 mmap、健康检查与优雅退出
- `src/data_gen/`: 随机测试数据生成工具
- `src/client/`: 检索/状态查询与延迟压测客户端（`--method=recall|status|bench`）

## 主要特性

- 字符串驱动的 `model_name` 与 `index_name`，无需修改 proto 即可新增模型和 Faiss factory 描述
- 支持 `METRIC_L2`、`METRIC_INNER_PRODUCT`、`METRIC_COSINE`（自动 L2 归一化）
- 支持建库采样训练（`train_sample_size`）、分批 `add` 与 OpenMP 线程数控制
- 服务端通过 `manifest.pb_txt` 校验并原子切换索引版本，支持 `search_params`（如 `nprobe=16`、`efSearch=64`）与 `use_mmap`
- 支持 `SIGINT`/`SIGTERM` 异步信号安全优雅停机、gRPC Health Check 与标准状态码映射

## 构建与运行

```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j

# 生成测试数据
./data_gen --output_dir=. --dim=128 --data_size=200000

# 离线建库
./faiss_builder --conf=../conf/builder.pb_txt --alsologtostderr

# 启动检索服务（在线默认 omp_threads=1）
./faiss_server --server_config=../conf/server.pb_txt --port=8080 --alsologtostderr

# 检索 / 状态 / 压测
./client --server=localhost:8080 --method=status --alsologtostderr
./client --server=localhost:8080 --method=recall --model_name=DSSM_V1 --index_name=IVF100 --alsologtostderr
./client --server=localhost:8080 --method=bench --model_name=DSSM_V1 --index_name=IVF100 --iterations=200 --alsologtostderr
```
