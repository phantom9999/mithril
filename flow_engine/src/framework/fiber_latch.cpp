#include "fiber_latch.h"
#include <mutex>

namespace flow {

void FiberLatch::Add(int32_t n) {
  if (n <= 0) {
    return;
  }
  std::lock_guard<boost::fibers::mutex> lock(mutex_);
  count_ += n;
}

void FiberLatch::CountDown(int32_t n) {
  if (n <= 0) {
    return;
  }
  std::lock_guard<boost::fibers::mutex> lock(mutex_);
  count_ -= n;
  if (count_ <= 0) {
    condition_variable_.notify_all();
  }
}

void FiberLatch::Wait() {
  std::unique_lock<boost::fibers::mutex> lock(mutex_);
  condition_variable_.wait(lock, [this]() {
    return count_ <= 0;
  });
}

}  // namespace flow
