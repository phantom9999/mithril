#pragma once

#include <atomic>
#include <cstddef>
#include <utility>
#include <boost/noncopyable.hpp>

namespace flow {

/**
 * Type-erased task interface executed inside a fiber.
 */
class IFiberTask : public boost::noncopyable {
 public:
  IFiberTask() = default;
  virtual ~IFiberTask() = default;

  virtual void execute() = 0;

 public:
  inline static std::atomic_size_t fibers_size{0};
};

template <typename Func>
class FiberTask : public IFiberTask {
 public:
  explicit FiberTask(Func&& func) : func_{std::move(func)} {}

  ~FiberTask() override = default;

  /**
   * Run the task with an exception-safe active fiber counter.
   */
  void execute() override {
    struct ScopeCounter {
      ScopeCounter() noexcept {
        fibers_size.fetch_add(1, std::memory_order_relaxed);
      }
      ~ScopeCounter() noexcept {
        fibers_size.fetch_sub(1, std::memory_order_relaxed);
      }
    };
    ScopeCounter counter;
    func_();
  }

 private:
  Func func_;
};

}  // namespace flow
