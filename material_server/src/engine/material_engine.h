#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "cache/memory_lru_cache.h"
#include "cache/rocksdb_cache.h"
#include "proto/material_service.pb.h"
#include "proto/server_config.pb.h"
#include "storage/redis_store.h"

namespace material {

class MaterialEngine {
 public:
  MaterialEngine() = default;

  bool Init(const ServerConfig& config);

  void BatchGet(const BatchGetRequest& request, BatchGetResponse* response);

  void GetStats(GetStatsResponse* response) const;

 private:
  std::string BuildStorageKey(const std::string& ns,
                              const std::string& id) const;

  ServerConfig config_;
  std::unique_ptr<RedisStore> redis_store_;
  std::unique_ptr<MemoryLruCache> memory_cache_;
  std::unique_ptr<RocksDBCache> rocksdb_cache_;

  std::atomic<uint64_t> total_requests_{0};
  std::atomic<uint64_t> total_queried_ids_{0};
  std::atomic<uint64_t> total_found_ids_{0};
  std::atomic<uint64_t> total_missing_ids_{0};
  std::atomic<uint64_t> redis_errors_{0};
  std::atomic<uint64_t> parse_errors_{0};
  std::atomic<uint64_t> redis_hits_{0};
  std::atomic<uint64_t> redis_misses_{0};
};

}  // namespace material
