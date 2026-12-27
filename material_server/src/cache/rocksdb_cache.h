#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/cache_stats.h"
#include "proto/server_config.pb.h"

#ifdef ENABLE_ROCKSDB
namespace rocksdb {
class DB;
}
#endif

namespace material {

class RocksDBCache {
 public:
  RocksDBCache();
  ~RocksDBCache();

  RocksDBCache(const RocksDBCache&) = delete;
  RocksDBCache& operator=(const RocksDBCache&) = delete;

  bool Init(const RocksDBCacheConfig& config);

  std::unordered_map<std::string, std::string> BatchGet(
      const std::vector<std::string>& keys);

  void BatchPut(
      const std::vector<std::pair<std::string, std::string>>& entries);

  LocalCacheStats GetStats() const;

 private:
  int64_t ttl_ms_ = 0;
#ifdef ENABLE_ROCKSDB
  std::unique_ptr<rocksdb::DB> db_;
#endif

  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
};

}  // namespace material
