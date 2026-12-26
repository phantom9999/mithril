#include "fiber_pool.h"
#include <algorithm>
#include <cstdint>
#include <boost/log/trivial.hpp>

namespace flow {

FiberPool::FiberPool(std::size_t thread_size, std::size_t queue_size)
    : thread_size_{std::max<std::size_t>(thread_size, 1)},
      task_queue_{RoundUpPowerOfTwo(queue_size)},
      stack_pool_{std::make_shared<SharedStackPool>()} {
  try {
    threads_.reserve(thread_size_);
    for (std::size_t i = 0; i < thread_size_; ++i) {
      threads_.emplace_back(&FiberPool::Worker, this);
    }
  } catch (...) {
    CloseQueue();
    for (auto& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
    throw;
  }
}

FiberPool::~FiberPool() {
  CloseQueue();
  for (auto& thread : threads_) {
    if (thread.joinable()) {
      thread.join();
    }
  }
}

void FiberPool::Worker() {
  BOOST_LOG_TRIVIAL(info) << "add to pool";
  boost::fibers::use_scheduling_algorithm<boost::fibers::algo::work_stealing>(
      static_cast<std::uint32_t>(thread_size_), true);
  WorkTask task_tuple;
  while (boost::fibers::channel_op_status::success == task_queue_.pop(task_tuple)) {
    auto& [launch_policy, task_to_run] = task_tuple;
    boost::fibers::fiber(launch_policy, std::allocator_arg,
                         PooledStackAllocator(stack_pool_),
                         [task = std::move(task_to_run)]() {
                           task->execute();
                         })
        .detach();
  }
}

}  // namespace flow
