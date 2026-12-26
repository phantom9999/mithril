#include "flow_executor.h"

#include <fcntl.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/fiber/all.hpp>
#include <boost/log/trivial.hpp>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <google/protobuf/text_format.h>

#include "fiber_latch.h"
#include "fiber_pool.h"
#include "flow_context.h"
#include "flow_graph.h"
#include "flow_op.h"
#include "protos/graph.pb.h"

namespace {

struct LatchGuard {
  flow::FiberLatch* latch;

  explicit LatchGuard(flow::FiberLatch* l) noexcept : latch(l) {}
  ~LatchGuard() {
    latch->CountDown(1);
  }

  LatchGuard(const LatchGuard&) = delete;
  LatchGuard& operator=(const LatchGuard&) = delete;
};

}  // namespace

namespace flow {

GraphSession::GraphSession(std::shared_ptr<const Graph> graph,
                           std::shared_ptr<FiberPool> fiber_pool,
                           std::size_t context_size)
    : graph_(std::move(graph)),
      flow_context_(std::make_shared<FlowContext>(context_size)),
      fiber_pool_(std::move(fiber_pool)) {}

bool GraphSession::Run() {
  auto future = RunAsync();
  if (!future.has_value()) {
    return false;
  }
  try {
    return future->get();
  } catch (const std::exception& e) {
    BOOST_LOG_TRIVIAL(error) << "graph execution exception: " << e.what();
    return false;
  } catch (...) {
    BOOST_LOG_TRIVIAL(error) << "graph execution unknown exception";
    return false;
  }
}

std::optional<boost::fibers::future<bool>> GraphSession::RunAsync() {
  bool expected = false;
  if (!run_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    BOOST_LOG_TRIVIAL(warning) << "graph session already executed";
    return std::nullopt;
  }
  if (graph_ == nullptr || fiber_pool_ == nullptr) {
    return std::nullopt;
  }
  return fiber_pool_->Submit(&GraphSession::Work, this);
}

std::shared_ptr<FlowContext> GraphSession::GetContext() const noexcept {
  return flow_context_;
}

bool GraphSession::Work() {
  const std::size_t node_count = graph_->nodes_.size();
  const auto& roots = graph_->root_indices_;
  if (node_count == 0 || roots.empty()) {
    return true;
  }

  auto remain_deps = std::make_unique<std::atomic<int32_t>[]>(node_count);
  for (std::size_t i = 0; i < node_count; ++i) {
    remain_deps[i].store(graph_->nodes_[i].dependent_count_, std::memory_order_relaxed);
  }

  FiberLatch latch(1);
  std::atomic<bool> failed{false};
  auto stack_pool = fiber_pool_->GetStackPool();

  for (std::size_t i = 0; i + 1 < roots.size(); ++i) {
    const std::size_t root_idx = roots[i];
    latch.Add(1);
    try {
      boost::fibers::fiber(
          boost::fibers::launch::post,
          std::allocator_arg,
          PooledStackAllocator(stack_pool),
          [this, root_idx, deps = remain_deps.get(), &latch, &failed, stack_pool]() {
            LatchGuard guard(&latch);
            RunChain(root_idx, deps, &latch, &failed, stack_pool);
          })
          .detach();
    } catch (const std::exception& e) {
      BOOST_LOG_TRIVIAL(error) << "failed to spawn root fiber for node "
                               << graph_->nodes_[root_idx].name_ << ": " << e.what();
      failed.store(true, std::memory_order_release);
      latch.CountDown(1);
      break;
    } catch (...) {
      BOOST_LOG_TRIVIAL(error) << "failed to spawn root fiber for node "
                               << graph_->nodes_[root_idx].name_;
      failed.store(true, std::memory_order_release);
      latch.CountDown(1);
      break;
    }
  }

  if (!failed.load(std::memory_order_acquire)) {
    RunChain(roots.back(), remain_deps.get(), &latch, &failed, stack_pool);
  }

  latch.CountDown(1);
  latch.Wait();
  return !failed.load(std::memory_order_acquire);
}

void GraphSession::RunChain(std::size_t current_idx,
                            std::atomic<int32_t>* remain_deps,
                            FiberLatch* latch,
                            std::atomic<bool>* failed,
                            const std::shared_ptr<SharedStackPool>& stack_pool) {
  std::vector<std::size_t> ready_successors;
  while (true) {
    if (failed->load(std::memory_order_acquire)) {
      return;
    }

    const Node& node = graph_->nodes_[current_idx];
    bool ok = false;
    try {
      ok = node.op_->Compute(flow_context_);
    } catch (const std::exception& e) {
      BOOST_LOG_TRIVIAL(error) << "node " << node.name_ << " threw exception: " << e.what();
      ok = false;
    } catch (...) {
      BOOST_LOG_TRIVIAL(error) << "node " << node.name_ << " threw unknown exception";
      ok = false;
    }

    if (!ok) {
      if (!node.optional_) {
        BOOST_LOG_TRIVIAL(warning) << "node " << node.name_ << " failed, aborting graph "
                                   << graph_->name_;
        failed->store(true, std::memory_order_release);
        return;
      }
      BOOST_LOG_TRIVIAL(warning) << "optional node " << node.name_ << " failed, continuing";
    }

    ready_successors.clear();
    for (std::size_t succ_idx : node.successors_) {
      const int32_t prev = remain_deps[succ_idx].fetch_sub(1, std::memory_order_acq_rel);
      if (prev == 1) {
        ready_successors.push_back(succ_idx);
      }
    }

    if (ready_successors.empty() || failed->load(std::memory_order_acquire)) {
      return;
    }

    for (std::size_t i = 0; i + 1 < ready_successors.size(); ++i) {
      const std::size_t succ_idx = ready_successors[i];
      latch->Add(1);
      try {
        boost::fibers::fiber(
            boost::fibers::launch::post,
            std::allocator_arg,
            PooledStackAllocator(stack_pool),
            [this, succ_idx, remain_deps, latch, failed, stack_pool]() {
              LatchGuard guard(latch);
              RunChain(succ_idx, remain_deps, latch, failed, stack_pool);
            })
            .detach();
      } catch (const std::exception& e) {
        BOOST_LOG_TRIVIAL(error) << "failed to spawn fiber for node "
                                 << graph_->nodes_[succ_idx].name_ << ": " << e.what();
        failed->store(true, std::memory_order_release);
        latch->CountDown(1);
        return;
      } catch (...) {
        BOOST_LOG_TRIVIAL(error) << "failed to spawn fiber for node "
                                 << graph_->nodes_[succ_idx].name_;
        failed->store(true, std::memory_order_release);
        latch->CountDown(1);
        return;
      }
    }

    // Tail-call continuation: execute the last ready successor inline on this fiber.
    current_idx = ready_successors.back();
  }
}

GraphExecutor::~GraphExecutor() {
  if (fiber_pool_ != nullptr) {
    fiber_pool_->CloseQueue();
  }
}

bool GraphExecutor::Init(const std::string& filename) {
  ExecutorDef executor_def;
  const int file = open(filename.c_str(), O_RDONLY);
  if (file < 0) {
    BOOST_LOG_TRIVIAL(warning) << "open " << filename << " fail";
    return false;
  }
  google::protobuf::io::FileInputStream reader{file};
  reader.SetCloseOnDelete(true);
  if (!google::protobuf::TextFormat::Parse(&reader, &executor_def)) {
    BOOST_LOG_TRIVIAL(warning) << "parse " << filename << " error";
    return false;
  }

  return Init(executor_def);
}

bool GraphExecutor::Init(const ExecutorDef& executor_def) {
  std::size_t thread_size = executor_def.thread_size();
  std::size_t queue_size = executor_def.queue_size();
  if (thread_size == 0) {
    thread_size = std::thread::hardware_concurrency();
  }
  if (thread_size == 0) {
    thread_size = 1;
  }
  if (queue_size == 0) {
    queue_size = thread_size * 8;
  }

  BOOST_LOG_TRIVIAL(info) << "create pool with thread: " << thread_size
                          << " queue: " << queue_size;
  fiber_pool_ = std::make_shared<FiberPool>(thread_size, queue_size);

  graphs_.clear();
  for (const auto& def : executor_def.graph_defs()) {
    if (graphs_.find(def.name()) != graphs_.end()) {
      BOOST_LOG_TRIVIAL(warning) << "duplicate graph name: " << def.name();
      continue;
    }
    auto graph = BuildGraph(def);
    if (graph == nullptr) {
      BOOST_LOG_TRIVIAL(warning) << "build graph failed: " << def.name();
      continue;
    }
    graphs_.emplace(graph->name_, std::move(graph));
  }
  return true;
}

std::unique_ptr<GraphSession> GraphExecutor::BuildGraphSession(const std::string& graph_name,
                                                               std::size_t context_size) const {
  auto it = graphs_.find(graph_name);
  if (it == graphs_.end() || it->second == nullptr) {
    BOOST_LOG_TRIVIAL(warning) << "miss graph " << graph_name;
    return nullptr;
  }
  return std::make_unique<GraphSession>(it->second, fiber_pool_, context_size);
}

std::shared_ptr<const Graph> GraphExecutor::BuildGraph(const GraphDef& graph_def) const {
  if (graph_def.name().empty()) {
    BOOST_LOG_TRIVIAL(warning) << "graph name is empty";
    return nullptr;
  }

  auto graph = std::make_shared<Graph>();
  graph->name_ = graph_def.name();

  const std::size_t node_count = static_cast<std::size_t>(graph_def.nodes_size());
  graph->nodes_.reserve(node_count);
  std::unordered_map<std::string, std::size_t> name_to_id;
  name_to_id.reserve(node_count);

  const auto& op_map = OperatorCollector::Instance().op_map;
  for (const auto& node_def : graph_def.nodes()) {
    if (node_def.name().empty()) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " has empty node name";
      return nullptr;
    }
    if (op_map.find(node_def.op_name()) == op_map.end()) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " node " << node_def.name()
                                 << " miss op " << node_def.op_name();
      return nullptr;
    }

    const std::size_t id = graph->nodes_.size();
    if (!name_to_id.emplace(node_def.name(), id).second) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " has dup node "
                                 << node_def.name();
      return nullptr;
    }

    Node node;
    node.id_ = id;
    node.name_ = node_def.name();
    node.optional_ = node_def.optional();
    node.attr_ = std::make_shared<OpAttr>(node_def.op_attr());
    graph->nodes_.push_back(std::move(node));
  }

  std::set<std::pair<std::size_t, std::size_t>> edge_set;
  for (const auto& edge : graph_def.edges()) {
    auto from_it = name_to_id.find(edge.from());
    auto to_it = name_to_id.find(edge.to());
    if (from_it == name_to_id.end() || to_it == name_to_id.end()) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " has invalid edge "
                                 << edge.from() << " -> " << edge.to();
      return nullptr;
    }

    const std::size_t from_id = from_it->second;
    const std::size_t to_id = to_it->second;
    if (from_id == to_id) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " has self-loop on "
                                 << edge.from();
      return nullptr;
    }
    if (!edge_set.emplace(from_id, to_id).second) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " has dup edge "
                                 << edge.from() << " -> " << edge.to();
      return nullptr;
    }

    graph->nodes_[from_id].successors_.push_back(to_id);
    graph->nodes_[to_id].dependent_count_ += 1;
  }

  // Kahn's topological check for cycles and root discovery.
  std::vector<int32_t> in_degree(node_count, 0);
  std::queue<std::size_t> que;
  for (std::size_t i = 0; i < node_count; ++i) {
    in_degree[i] = graph->nodes_[i].dependent_count_;
    if (in_degree[i] == 0) {
      que.push(i);
      graph->root_indices_.push_back(i);
    }
  }

  std::size_t visited = 0;
  while (!que.empty()) {
    const std::size_t curr = que.front();
    que.pop();
    ++visited;
    for (std::size_t succ : graph->nodes_[curr].successors_) {
      in_degree[succ] -= 1;
      if (in_degree[succ] == 0) {
        que.push(succ);
      }
    }
  }

  if (visited != node_count) {
    BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " has ring";
    return nullptr;
  }

  // Instantiate reusable stateless operators after validation passes.
  for (std::size_t i = 0; i < node_count; ++i) {
    const auto& node_def = graph_def.nodes(static_cast<int>(i));
    auto op_it = op_map.find(node_def.op_name());
    if (op_it == op_map.end()) {
      return nullptr;
    }
    graph->nodes_[i].op_ = op_it->second(graph->nodes_[i].attr_);
    if (graph->nodes_[i].op_ == nullptr) {
      BOOST_LOG_TRIVIAL(warning) << "graph " << graph->name_ << " failed to create op "
                                 << node_def.op_name() << " for node " << node_def.name();
      return nullptr;
    }
  }

  return graph;
}

}  // namespace flow
