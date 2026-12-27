#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

namespace torch::serving {

// Thread-safe bounded object pool returning std::shared_ptr<T> whose deleter
// resets and recycles the instance safely (guarded by weak_ptr).
template <typename T>
class ObjectPool {
 public:
  explicit ObjectPool(size_t max_capacity = 1024)
      : state_(std::make_shared<PoolState>(max_capacity)) {}

  ~ObjectPool() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    for (T* ptr : state_->free_list) {
      delete ptr;
    }
    state_->free_list.clear();
  }

  ObjectPool(const ObjectPool&) = delete;
  ObjectPool& operator=(const ObjectPool&) = delete;

  std::shared_ptr<T> Acquire() {
    T* raw = nullptr;
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      if (!state_->free_list.empty()) {
        raw = state_->free_list.back();
        state_->free_list.pop_back();
        state_->hits.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (raw == nullptr) {
      raw = new T();
      state_->misses.fetch_add(1, std::memory_order_relaxed);
    }
    std::weak_ptr<PoolState> weak_state = state_;
    return std::shared_ptr<T>(raw, [weak_state](T* ptr) {
      if (ptr == nullptr) {
        return;
      }
      ptr->Reset();
      auto st = weak_state.lock();
      if (!st) {
        delete ptr;
        return;
      }
      std::lock_guard<std::mutex> lock(st->mutex);
      if (st->free_list.size() < st->max_capacity) {
        st->free_list.push_back(ptr);
      } else {
        delete ptr;
      }
    });
  }

  size_t Size() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->free_list.size();
  }

  uint64_t Hits() const { return state_->hits.load(std::memory_order_relaxed); }
  uint64_t Misses() const { return state_->misses.load(std::memory_order_relaxed); }

 private:
  struct PoolState {
    explicit PoolState(size_t cap) : max_capacity(cap) { free_list.reserve(cap < 256 ? cap : 256); }
    const size_t max_capacity;
    mutable std::mutex mutex;
    std::vector<T*> free_list;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
  };

  std::shared_ptr<PoolState> state_;
};

}
