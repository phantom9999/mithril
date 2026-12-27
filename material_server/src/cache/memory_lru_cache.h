#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/cache_stats.h"
#include "proto/server_config.pb.h"

namespace material {

class MemoryLruCache {
 public:
  explicit MemoryLruCache(const MemoryCacheConfig& config);

  std::unordered_map<std::string, MaterialRecordPtr> BatchGet(
      const std::vector<std::string>& keys);

  void BatchPut(
      const std::vector<std::pair<std::string, MaterialRecordPtr>>& entries);

  LocalCacheStats GetStats() const;

 private:
  struct Entry {
    std::string key;
    MaterialRecordPtr record;
    int64_t expire_at_ms = 0;
  };

  using ListType = std::list<Entry>;

  struct Shard {
    std::mutex mu;
    ListType lru_list;
    std::unordered_map<std::string, ListType::iterator> index;
  };

  size_t ShardIndex(const std::string& key) const;
  int64_t ComputeExpireAtMs(int64_t now_ms) const;

  size_t shard_count_ = 1;
  size_t per_shard_capacity_ = 1;
  int64_t ttl_ms_ = 0;
  std::vector<std::unique_ptr<Shard>> shards_;

  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> entry_count_{0};
  std::atomic<uint64_t> evictions_{0};
};

}  // namespace material
