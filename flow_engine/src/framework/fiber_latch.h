#pragma once

#include <cstdint>
#include <boost/fiber/condition_variable.hpp>
#include <boost/fiber/mutex.hpp>
#include <boost/noncopyable.hpp>

namespace flow {

class FiberLatch : public boost::noncopyable {
 public:
  explicit FiberLatch(int32_t size) : count_(size) {}
  ~FiberLatch() = default;

  void Add(int32_t n = 1);
  void CountDown(int32_t n = 1);
  void Wait();

 private:
  int32_t count_;
  boost::fibers::mutex mutex_;
  boost::fibers::condition_variable condition_variable_;
};

}  // namespace flow
