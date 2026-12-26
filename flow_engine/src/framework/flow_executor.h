#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <boost/fiber/future.hpp>
#include <boost/noncopyable.hpp>

namespace flow {

struct Graph;
class FlowContext;
class FiberLatch;
class FiberPool;
class SharedStackPool;
class ExecutorDef;
class GraphDef;

// Per-request execution session. Callers using RunAsync() must keep the
// GraphSession alive until the returned future becomes ready.
class GraphSession : boost::noncopyable {
 public:
  explicit GraphSession(std::shared_ptr<const Graph> graph,
                        std::shared_ptr<FiberPool> fiber_pool,
                        std::size_t context_size = 0);

  bool Run();

  std::optional<boost::fibers::future<bool>> RunAsync();

  std::shared_ptr<FlowContext> GetContext() const noexcept;

 private:
  bool Work();

  void RunChain(std::size_t current_idx,
                std::atomic<int32_t>* remain_deps,
                FiberLatch* latch,
                std::atomic<bool>* failed,
                const std::shared_ptr<SharedStackPool>& stack_pool);

 private:
  std::shared_ptr<const Graph> graph_;
  std::atomic<bool> run_{false};
  std::shared_ptr<FlowContext> flow_context_;
  std::shared_ptr<FiberPool> fiber_pool_;
};

// Compiles static graphs and dispatches sessions onto a shared FiberPool.
class GraphExecutor : public boost::noncopyable {
 public:
  ~GraphExecutor();

  bool Init(const std::string& filename);

  bool Init(const ExecutorDef& executor_def);

  std::unique_ptr<GraphSession> BuildGraphSession(const std::string& graph_name,
                                                  std::size_t context_size = 0) const;

  std::shared_ptr<const Graph> BuildGraph(const GraphDef& graph_def) const;

 private:
  std::unordered_map<std::string, std::shared_ptr<const Graph>> graphs_;
  std::shared_ptr<FiberPool> fiber_pool_;
};

}  // namespace flow
