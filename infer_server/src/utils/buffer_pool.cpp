#include "buffer_pool.h"

#include <cstdlib>

#ifdef ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace torch::serving {

HostBufferPool::HostBufferPool(size_t max_pool_bytes)
    : state_(std::make_shared<PoolState>(max_pool_bytes > 0 ? max_pool_bytes : kDefaultMaxPoolBytes)) {}

HostBufferPool::~HostBufferPool() {
  Clear();
}

HostBufferPool& HostBufferPool::Global() {
  static HostBufferPool instance(kDefaultMaxPoolBytes);
  return instance;
}

void HostBufferPool::ConfigureMaxBytes(size_t max_pool_bytes) {
  std::lock_guard<std::mutex> lock(state_->mutex);
  state_->max_pool_bytes = max_pool_bytes > 0 ? max_pool_bytes : kDefaultMaxPoolBytes;
}

bool HostBufferPool::SelectBucket(size_t min_bytes, size_t* bucket_index, size_t* bucket_bytes) {
  if (min_bytes == 0) {
    *bucket_index = 0;
    *bucket_bytes = kMinBucketBytes;
    return true;
  }
  if (min_bytes > kMaxBucketBytes) {
    return false;
  }
  size_t size = kMinBucketBytes;
  size_t idx = 0;
  while (size < min_bytes && idx + 1 < kNumBuckets) {
    size <<= 1;
    ++idx;
  }
  *bucket_index = idx;
  *bucket_bytes = size;
  return true;
}

void* HostBufferPool::AllocateRaw(size_t bytes, bool pinned, bool* actual_pinned) {
  *actual_pinned = false;
#ifdef ENABLE_CUDA
  if (pinned) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) == cudaSuccess && ptr != nullptr) {
      *actual_pinned = true;
      return ptr;
    }
  }
#else
  (void)pinned;
#endif
  void* ptr = nullptr;
  if (posix_memalign(&ptr, 64, bytes) != 0) {
    return nullptr;
  }
  return ptr;
}

void HostBufferPool::FreeRaw(void* ptr, bool pinned) {
  if (ptr == nullptr) {
    return;
  }
#ifdef ENABLE_CUDA
  if (pinned) {
    cudaFreeHost(ptr);
    return;
  }
#else
  (void)pinned;
#endif
  std::free(ptr);
}

std::shared_ptr<void> HostBufferPool::Acquire(size_t min_bytes, bool pinned) {
  const size_t safe_bytes = min_bytes > 0 ? min_bytes : 1;
  size_t bucket_idx = 0;
  size_t bucket_bytes = 0;
  const bool pooled = SelectBucket(safe_bytes, &bucket_idx, &bucket_bytes);

  if (!pooled) {
    bool actual_pinned = false;
    void* ptr = AllocateRaw(safe_bytes, pinned, &actual_pinned);
    if (ptr == nullptr) {
      return nullptr;
    }
    state_->misses.fetch_add(1, std::memory_order_relaxed);
    return std::shared_ptr<void>(ptr, [actual_pinned](void* p) { FreeRaw(p, actual_pinned); });
  }

  void* cached_ptr = nullptr;
  bool use_pinned_bucket = false;
#ifdef ENABLE_CUDA
  use_pinned_bucket = pinned;
#else
  (void)pinned;
  use_pinned_bucket = false;
#endif

  {
    std::lock_guard<std::mutex> lock(state_->mutex);
    auto& bucket = use_pinned_bucket ? state_->pinned_buckets[bucket_idx] : state_->regular_buckets[bucket_idx];
    if (!bucket.empty()) {
      cached_ptr = bucket.back();
      bucket.pop_back();
      state_->cached_bytes = (state_->cached_bytes >= bucket_bytes) ? (state_->cached_bytes - bucket_bytes) : 0;
      state_->hits.fetch_add(1, std::memory_order_relaxed);
    }
  }

  bool actual_pinned = use_pinned_bucket;
  if (cached_ptr == nullptr) {
    cached_ptr = AllocateRaw(bucket_bytes, use_pinned_bucket, &actual_pinned);
    if (cached_ptr == nullptr) {
      return nullptr;
    }
    state_->misses.fetch_add(1, std::memory_order_relaxed);
  }

  std::weak_ptr<PoolState> weak_state = state_;
  return std::shared_ptr<void>(cached_ptr, [weak_state, bucket_idx, bucket_bytes, actual_pinned](void* p) {
    if (p == nullptr) {
      return;
    }
    auto st = weak_state.lock();
    if (!st) {
      FreeRaw(p, actual_pinned);
      return;
    }
    std::lock_guard<std::mutex> lock(st->mutex);
    if (st->cached_bytes + bucket_bytes <= st->max_pool_bytes) {
      auto& bucket = actual_pinned ? st->pinned_buckets[bucket_idx] : st->regular_buckets[bucket_idx];
      bucket.push_back(p);
      st->cached_bytes += bucket_bytes;
    } else {
      FreeRaw(p, actual_pinned);
    }
  });
}

void HostBufferPool::Clear() {
  std::lock_guard<std::mutex> lock(state_->mutex);
  for (size_t i = 0; i < kNumBuckets; ++i) {
    for (void* p : state_->regular_buckets[i]) {
      FreeRaw(p, false);
    }
    state_->regular_buckets[i].clear();
    for (void* p : state_->pinned_buckets[i]) {
      FreeRaw(p, true);
    }
    state_->pinned_buckets[i].clear();
  }
  state_->cached_bytes = 0;
}

BufferPoolStats HostBufferPool::Stats() const {
  std::lock_guard<std::mutex> lock(state_->mutex);
  BufferPoolStats s;
  s.hits = state_->hits.load(std::memory_order_relaxed);
  s.misses = state_->misses.load(std::memory_order_relaxed);
  s.cached_bytes = state_->cached_bytes;
  s.max_pool_bytes = state_->max_pool_bytes;
  return s;
}

}
