#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace torch::serving {

struct BufferPoolStats {
  uint64_t hits{0};
  uint64_t misses{0};
  size_t cached_bytes{0};
  size_t max_pool_bytes{0};
};

// Power-of-2 bucketed host memory pool (4 KB .. 64 MB).
// Supports 64-byte aligned CPU memory and optional CUDA pinned host memory.
class HostBufferPool {
 public:
  static constexpr size_t kDefaultMaxPoolBytes = 256ULL * 1024ULL * 1024ULL;  // 256 MB
  static constexpr size_t kMinBucketBytes = 4096ULL;                          // 4 KB
  static constexpr size_t kMaxBucketBytes = 64ULL * 1024ULL * 1024ULL;        // 64 MB
  static constexpr size_t kNumBuckets = 15;  // log2(64MB) - log2(4KB) + 1 = 26 - 12 + 1 = 15

  explicit HostBufferPool(size_t max_pool_bytes = kDefaultMaxPoolBytes);
  ~HostBufferPool();

  HostBufferPool(const HostBufferPool&) = delete;
  HostBufferPool& operator=(const HostBufferPool&) = delete;

  static HostBufferPool& Global();

  void ConfigureMaxBytes(size_t max_pool_bytes);
  std::shared_ptr<void> Acquire(size_t min_bytes, bool pinned = false);
  void Clear();
  BufferPoolStats Stats() const;

 private:
  struct Block {
    void* ptr{nullptr};
    size_t capacity{0};
    bool pinned{false};
  };

  struct PoolState {
    explicit PoolState(size_t max_bytes) : max_pool_bytes(max_bytes) {}
    mutable std::mutex mutex;
    size_t max_pool_bytes{kDefaultMaxPoolBytes};
    size_t cached_bytes{0};
    std::vector<void*> regular_buckets[kNumBuckets];
    std::vector<void*> pinned_buckets[kNumBuckets];
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
  };

  static bool SelectBucket(size_t min_bytes, size_t* bucket_index, size_t* bucket_bytes);
  static void* AllocateRaw(size_t bytes, bool pinned, bool* actual_pinned);
  static void FreeRaw(void* ptr, bool pinned);

  std::shared_ptr<PoolState> state_;
};

}
