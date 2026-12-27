# 简介

基于 Faiss 实现的向量检索服务，包含离线建库工具 `faiss_builder` 和在线 gRPC 检索服务 `faiss_server`，同时支持 **CPU** 与 **GPU** 两种构建与运行模式。

## 目录结构

- `proto/`: 配置、数据源、Manifest、GPU 配置与 gRPC 服务协议定义
- `conf/`: CPU 配置（`builder.pb_txt`、`server.pb_txt`）与 GPU 配置（`builder_gpu.pb_txt`、`server_gpu.pb_txt`）
- `src/common/`: 配置读写、路径/原子发布工具、计时器、L2 归一化与索引映射
- `src/faiss_ext/`: Faiss GPU 资源池封装（隔离 CUDA/GPU 头文件，支持单卡/多卡与 CPU fallback）
- `src/builder/`: 离线建库程序，支持临时目录写入 + `manifest.pb_txt` + 原子 `rename` 发布（GPU 建库完成后自动回拷 CPU 落盘，索引文件与运行设备解耦）
- `src/server/`: 在线检索服务，支持单原子快照热更新、多索引参数配置、可选 mmap（CPU 模式）、GPU 线程安全检索、健康检查与优雅退出
- `src/data_gen/`: 随机测试数据生成工具
- `src/client/`: 检索/状态查询与延迟压测客户端（`--method=recall|status|bench`）
- `scripts/`: `build_cpu.sh` / `build_gpu.sh` 一键构建脚本
- `docker/`: `cpu.Dockerfile` / `gpu.Dockerfile` 双镜像构建文件
- `tests/`: 单元测试（CTest）

## 主要特性

- **CPU / GPU 双模式**：编译期通过 `-DFAISS_TARGET_DEVICE=CPU|GPU|AUTO` 控制，运行期通过 `--device_mode=cpu|gpu` 或配置 `device_mode` 选择
- **多卡与混合部署**：支持 `device_ids`、`temp_memory_mb`、`use_float16`、`shard`，并通过 `fallback_to_cpu` / `force_cpu` 让 HNSW 等不支持 GPU 的索引回退/固定在 CPU
- **字符串驱动配置**：`model_name` 与 `index_name` 均为字符串，无需修改 proto 即可新增模型和 Faiss factory 描述
- **原子热更新**：`manifest.pb_txt` 校验 + `boost::atomic_shared_ptr<const IndexWrapper>` 单原子快照切换
- **服务治理**：`SIGINT`/`SIGTERM` 异步信号安全优雅停机、gRPC Health Check 与标准状态码映射

## Docker 镜像构建与运行（推荐）

由于本地环境（如 macOS）可能缺少 `faiss` / `grpc` / `cuda` 等依赖，推荐使用提供的 CPU / GPU 两个镜像进行编译和运行。

### CPU 镜像

```bash
cd faiss_server
docker build -f docker/cpu.Dockerfile -t faiss_server:cpu .

# 启动检索服务
docker run --rm -p 8080:8080 -v "$PWD/index:/workspace/faiss_server/index" faiss_server:cpu

# 或在容器内生成数据并建库
docker run --rm -v "$PWD/index:/workspace/faiss_server/index" -v "$PWD/data:/workspace/data" faiss_server:cpu \
  bash -c "./build_cpu/data_gen --output_dir=/workspace/data --dim=128 --data_size=200000 && \
           ./build_cpu/faiss_builder --conf=conf/builder.pb_txt --device_mode=cpu --alsologtostderr"
```

### GPU 镜像

```bash
cd faiss_server
# 默认 CUDA 12.6.3 (Ubuntu 24.04) 与常见架构 75;80;86;89;90，可按需通过 --build-arg 覆盖
docker build -f docker/gpu.Dockerfile -t faiss_server:gpu .

# 启动 GPU 检索服务
docker run --rm --gpus all -p 8080:8080 -v "$PWD/index:/workspace/faiss_server/index" faiss_server:gpu

# 如需指定 CUDA 基础镜像或 GPU 算力架构
docker build -f docker/gpu.Dockerfile \
  --build-arg CUDA_IMAGE_TAG=12.8.2-devel-ubuntu24.04 \
  --build-arg CMAKE_CUDA_ARCHITECTURES="80;89;90" \
  -t faiss_server:gpu .
```

## 源码构建（Ubuntu 24.04）

```bash
# CPU 版本
./scripts/build_cpu.sh --build-type Release --test

# GPU 版本（需安装 CUDA Toolkit 与开启 FAISS_ENABLE_GPU=ON 编译的 Faiss）
./scripts/build_gpu.sh --build-type Release --test

# 状态 / 检索 / 压测
./build_cpu/client --server=localhost:8080 --method=status --alsologtostderr
./build_cpu/client --server=localhost:8080 --method=recall --model_name=DSSM_V1 --index_name=IVF100 --alsologtostderr
./build_cpu/client --server=localhost:8080 --method=bench --model_name=DSSM_V1 --index_name=IVF100 --iterations=200 --alsologtostderr
```
