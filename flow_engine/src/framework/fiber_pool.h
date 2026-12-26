#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <boost/fiber/all.hpp>
#include <boost/log/trivial.hpp>
#include <boost/noncopyable.hpp>
#include "fiber_task.h"

namespace flow {

using WorkTask = std::tuple<boost::fibers::launch, std::unique_ptr<flow::IFiberTask>>;
using FiberQueue = boost::fibers::buffered_channel<WorkTask>;

inline std::size_t RoundUpPowerOfTwo(std::size_t n) noexcept {
  if (n <= 2) {
    return 2;
  }
  --n;
  for (std::size_t shift = 1; shift < sizeof(std::size_t) * 8; shift <<= 1) {
    n |= n >> shift;
  }
  return n + 1;
}

/**
 * Thread-safe stack pool so pooled stacks remain safe even when
 * work_stealing migrates fibers across OS worker threads.
 */
class SharedStackPool : public boost::noncopyable {
 public:
  explicit SharedStackPool(
      std::size_t stack_size = boost::fibers::fixedsize_stack::traits_type::default_size(),
      std::size_t max_cached = 1024)
      : allocator_(stack_size), max_cached_(max_cached) {}

  ~SharedStackPool() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& sctx : free_stacks_) {
      allocator_.deallocate(sctx);
    }
    free_stacks_.clear();
  }

  boost::context::stack_context allocate() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!free_stacks_.empty()) {
        auto sctx = free_stacks_.back();
        free_stacks_.pop_back();
        return sctx;
      }
    }
    return allocator_.allocate();
  }

  void deallocate(boost::context::stack_context& sctx) noexcept {
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      if (free_stacks_.size() < max_cached_) {
        free_stacks_.push_back(sctx);
        return;
      }
    } catch (...) {
      // Fall through to direct deallocation if vector growth fails.
    }
    allocator_.deallocate(sctx);
  }

 private:
  boost::fibers::fixedsize_stack allocator_;
  std::size_t max_cached_;
  std::mutex mutex_;
  std::vector<boost::context::stack_context> free_stacks_;
};

class PooledStackAllocator {
 public:
  explicit PooledStackAllocator(std::shared_ptr<SharedStackPool> pool) noexcept
      : pool_(std::move(pool)) {}

  boost::context::stack_context allocate() {
    return pool_->allocate();
  }

  void deallocate(boost::context::stack_context& sctx) noexcept {
    pool_->deallocate(sctx);
  }

 private:
  std::shared_ptr<SharedStackPool> pool_;
};

class FiberPool : boost::noncopyable {
 public:
  explicit FiberPool(std::size_t thread_size, std::size_t queue_size = 32);

  template <typename Func, typename... Args>
  auto Submit(boost::fibers::launch launch_policy, Func&& func, Args&&... args) {
    auto capture = [fn = std::forward<Func>(func),
                    tup = std::make_tuple(std::forward<Args>(args)...)]() mutable {
      return std::apply(std::move(fn), std::move(tup));
    };

    using task_result_t = std::invoke_result_t<decltype(capture)>;
    using packaged_task_t = boost::fibers::packaged_task<task_result_t()>;
    packaged_task_t task{std::move(capture)};
    using task_t = flow::FiberTask<packaged_task_t>;
    auto result_future = task.get_future();
    auto status = task_queue_.push(
        std::make_tuple(launch_policy, std::make_unique<task_t>(std::move(task))));

    if (status != boost::fibers::channel_op_status::success) {
      BOOST_LOG_TRIVIAL(warning) << "submit task to fiber pool failed, channel status: "
                                 << static_cast<int>(status);
      return std::optional<std::decay_t<decltype(result_future)>>{};
    }
    return std::make_optional(std::move(result_future));
  }

  template <typename Func, typename... Args>
  auto Submit(Func&& func, Args&&... args) {
    return Submit(boost::fibers::launch::post, std::forward<Func>(func),
                  std::forward<Args>(args)...);
  }

  std::shared_ptr<SharedStackPool> GetStackPool() const noexcept {
    return stack_pool_;
  }

  void CloseQueue() noexcept {
    task_queue_.close();
  }

  ~FiberPool();

 private:
  void Worker();

  std::size_t thread_size_;
  std::vector<std::thread> threads_;
  FiberQueue task_queue_;
  std::shared_ptr<SharedStackPool> stack_pool_;
};

}  // namespace flow
