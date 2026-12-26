# flow_engine

基于 **Boost.Fiber** 实现的轻量级 C++17 DAG 图执行引擎，支持算子自动注册、配置驱动建图、协程栈池调度、类型安全上下文传递以及异步 gRPC 客户端组件。

## 核心特性

- **IO / 计算混合友好**：基于 `Boost.Fiber` + `work_stealing` 调度器，算子内部可安全执行协程级阻塞 IO（如 sleep、异步 gRPC 等待）而不阻塞 OS 线程。
- **静态图与执行会话分离**：图结构（`Graph`）与无状态算子（`Operator`）在初始化阶段构建并校验一次，跨会话并发复用；每次请求仅创建轻量的 `GraphSession`、`FlowContext` 与连续依赖计数数组。
- **尾调用复用 Fiber + 协程栈池**：`RunChain()` 对最后一个就绪后继直接内联循环执行，其余就绪后继通过线程安全的 `SharedStackPool` 派生，减少协程栈分配与上下文切换。
- **编译期类型安全上下文**：`FlowContext` 基于预分配 `std::vector<std::any>` 实现，支持 `ContextKey<T>` 强类型读写（同时兼容旧的下标版指针 / `shared_ptr` 接口）。
- **完备的建图校验与失败语义**：建图期统一检查空名、重复节点、未注册算子、悬空边、自环、重复边与拓扑环；运行期捕获算子异常，支持 `optional` 可选节点失败降级与必需节点 fail-fast 中止。
- **同步 / 异步双入口**：`GraphSession` 同时提供阻塞的 `Run()` 与非阻塞的 `RunAsync()`。
- **多 CQ 异步 gRPC 客户端**：`GrpcClient` 支持多 `CompletionQueue` 轮询（Round-Robin）、按请求动态计算 deadline、`server/method` 二级键防冲突、工厂化注册与文本配置加载。

## 目录结构

```text
flow_engine/
├── MODULE.bazel             # Bazel Bzlmod 依赖配置
├── .bazelrc                 # Bazel 编译与测试参数
├── .bazelignore             # Bazel 忽略目录
├── BUILD.bazel              # 根目录便捷 alias 目标
├── CMakeLists.txt           # CMake 构建配置
├── config/
│   ├── BUILD.bazel
│   └── graph.txt            # 示例图配置（Protobuf TextFormat）
├── protos/
│   ├── BUILD.bazel
│   ├── graph.proto          # 图定义与算子属性 schema
│   ├── rpc_config.proto     # gRPC 客户端配置 schema
│   └── service.proto        # 示例 gRPC 服务定义
├── src/
│   ├── BUILD.bazel
│   ├── server.cpp           # 示例 gRPC 服务端
│   ├── other_ops.cpp        # 示例算子定义与注册
│   └── framework/
│       ├── fiber_grpc.{h,cpp}     # 多 CQ 异步 gRPC 客户端
│       ├── fiber_latch.{h,cpp}    # Fiber 级 Latch 同步原语
│       ├── fiber_pool.{h,cc}      # FiberPool 与线程安全栈池
│       ├── fiber_task.{h,cc}      # 类型擦除任务与活跃计数
│       ├── flow_context.{h,cpp}   # FlowContext 与 ContextKey<T>
│       ├── flow_executor.{h,cpp}  # GraphExecutor 与 GraphSession
│       ├── flow_graph.{h,cpp}     # 扁平化 Graph / Node 结构
│       └── flow_op.{h,cpp}        # Operator 接口与注册宏
└── test/
    ├── BUILD.bazel
    └── test_graph.cpp       # 上下文与图执行测试
```

## 环境依赖

- C++17 编译器（GCC / Clang）
- Boost 1.66+（`fiber`、`log`、`core`）
- Protobuf 3
- gRPC C++
- 构建工具二选一：**Bazel 7/8（Bzlmod）** 或 **CMake >= 3.22**

## 构建与运行

### 方式一：Bazel（Bzlmod）

```bash
cd flow_engine

# 构建全部目标（framework、flow_engine、test_graph）
bazel build //...

# 运行测试
bazel test //test:test_graph

# 启动示例 gRPC 服务（默认自动定位 config/graph.txt，也可传参指定路径）
bazel run //src:flow_engine
# 或指定配置文件
bazel run //src:flow_engine -- /abs/path/to/graph.txt
```

> 说明：由于 `boost.fiber` 与 `boost.log` 暂未作为独立模块发布到 BCR，`MODULE.bazel` 通过 `rules_boost` 拉取 Boost；首次构建会下载 BCR 与 `rules_boost` 依赖。生产/CI 场景建议将 `archive_override` 中的 URL 固定为具体 commit 并补充 `integrity` 校验值。

### 方式二：CMake

```bash
cd flow_engine
mkdir -p build && cd build
cmake ..
make -j

# 运行测试
./test_graph

# 启动示例 gRPC 服务
./flow_engine
```

## 使用指南

### 1. 定义与注册无状态算子

算子继承 `flow::Operator`，实现 `const` 版本的 `Compute` 方法，并使用 `OP_REGISTER` 宏注册。所有请求级状态应存放在 `FlowContext` 中，算子本身保持无状态以支持多会话并发复用：

```cpp
#include "framework/flow_op.h"

namespace flow {

class MyOp : public Operator {
 public:
  explicit MyOp(const OpAttrPtr& attr) : Operator(attr), attr_(attr) {}

  bool Compute(const FlowContextPtr& data) const override {
    // 读取/写入 FlowContext 中的数据，返回 false 表示算子执行失败
    return true;
  }

 private:
  OpAttrPtr attr_;
};

OP_REGISTER("MyOp", MyOp);

}  // namespace flow
```

> 提示：若将算子封装在静态库中，请确保链接器不会裁剪静态注册对象（Bazel 中设置 `alwayslink = True`，见 [src/BUILD.bazel](src/BUILD.bazel)；CMake/ld 使用 `--whole-archive` 或 macOS `-force_load`）。

### 2. 使用 `ContextKey<T>` 传递上下文数据

```cpp
const flow::ContextKey<const Request*> kRequestKey;
const flow::ContextKey<Response*> kResponseKey;

// 写入
auto ctx = session->GetContext();
ctx->Put(kRequestKey, request);
ctx->Put(kResponseKey, response);

// 读取（不存在或类型不匹配时返回 nullptr）
if (const auto* req_ptr = ctx->Get(kRequestKey); req_ptr != nullptr) {
  const Request* req = *req_ptr;
  (void)req;
}
```

### 3. 编写图配置

图名、节点名与边端点均为字符串，节点可选配置 `optional: true`（失败或抛异常时仅记录日志而不中止整图）：

```textproto
thread_size : 8
queue_size : 128

graph_defs: {
  name : "GRAPH_DEMO"
  nodes : {
    name : "NODE_1"
    op_name : "Op1"
    op_attr : {
      attr_map : {
        key : "timeout_ms"
        value : { int_val : 100 }
      }
    }
  }
  nodes : {
    name : "NODE_2"
    op_name : "Op2"
    optional : true
  }
  edges : {
    from : "NODE_1"
    to : "NODE_2"
  }
}
```

### 4. 初始化与执行图

```cpp
flow::GraphExecutor executor;
if (!executor.Init("config/graph.txt")) {
  return -1;
}

auto session = executor.BuildGraphSession("GRAPH_DEMO");
if (session == nullptr) {
  return -1;
}

// 同步执行
bool ok = session->Run();

// 或异步执行（调用方需保证 session 在 future 就绪前保持存活）
// if (auto fu = session->RunAsync(); fu.has_value()) {
//   bool ok = fu->get();
// }
```

### 5. 异步 gRPC 客户端组件

使用 `REGISTER_METHOD` 注册 RPC 方法，通过 `GrpcClient`（可指定 CompletionQueue 数量）发起协程友好调用：

```cpp
REGISTER_METHOD(GraphService, ::Request, ::Response, AsyncCall, Call, "my_service");

flow::GrpcClient client(/*cq_count=*/2);
if (!client.Init("config/rpc_config.txt")) {
  return -1;
}

Request req;
req.set_graph_name("GRAPH_DEMO");
auto future = client.Call("my_service", "Call", req);
flow::RpcResult result = future.get();  // 仅挂起当前 fiber，不阻塞 OS 线程
```
