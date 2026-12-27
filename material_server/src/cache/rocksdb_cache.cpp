#include "cache/rocksdb_cache.h"

#include <glog/logging.h>

#include "common/time_utils.h"
#include "proto/material.pb.h"

#ifdef ENABLE_ROCKSDB
#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/table.h>
#include <rocksdb/write_batch.h>
#endif

namespace material {

RocksDBCache::RocksDBCache() = default;

RocksDBCache::~RocksDBCache() = default;

bool RocksDBCache::Init(const RocksDBCacheConfig& config) {
#ifdef ENABLE_ROCKSDB
  ttl_ms_ = config.ttl_seconds() > 0 ? config.ttl_seconds() * 1000 : 0;

  rocksdb::Options options;
  options.create_if_missing = config.create_if_missing();
  options.write_buffer_size =
      static_cast<size_t>(config.write_buffer_mb()) * 1024 * 1024;
  options.max_open_files = config.max_open_files();

  rocksdb::BlockBasedTableOptions table_options;
  table_options.block_cache = rocksdb::NewLRUCache(
      static_cast<size_t>(config.block_cache_mb()) * 1024 * 1024);
  options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(table_options));

  rocksdb::DB* raw_db = nullptr;
  const rocksdb::Status status =
      rocksdb::DB::Open(options, config.db_path(), &raw_db);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to open RocksDB cache at " << config.db_path()
               << ": " << status.ToString();
    return false;
  }

  db_.reset(raw_db);
  LOG(INFO) << "RocksDB L2 cache initialized at " << config.db_path()
            << ", ttl_ms=" << ttl_ms_;
  return true;
#else
  (void)config;
  LOG(ERROR) << "RocksDB support is disabled at compile time (ENABLE_ROCKSDB=OFF)";
  return false;
#endif
}

std::unordered_map<std::string, std::string> RocksDBCache::BatchGet(
    const std::vector<std::string>& keys) {
  std::unordered_map<std::string, std::string> results;
#ifdef ENABLE_ROCKSDB
  if (!db_ || keys.empty()) {
    return results;
  }

  std::vector<rocksdb::Slice> slices;
  slices.reserve(keys.size());
  for (const auto& key : keys) {
    slices.emplace_back(key);
  }

  std::vector<std::string> values;
  const std::vector<rocksdb::Status> statuses =
      db_->MultiGet(rocksdb::ReadOptions(), slices, &values);

  const int64_t now_ms = ttl_ms_ > 0 ? NowMs() : 0;
  uint64_t local_hits = 0;
  uint64_t local_misses = 0;

  for (size_t i = 0; i < keys.size(); ++i) {
    if (!statuses[i].ok()) {
      if (!statuses[i].IsNotFound()) {
        LOG_EVERY_N(WARNING, 100)
            << "RocksDB MultiGet error for key " << keys[i] << ": "
            << statuses[i].ToString();
      }
      ++local_misses;
      continue;
    }

    CacheEnvelope envelope;
    if (!envelope.ParseFromString(values[i])) {
      LOG_EVERY_N(WARNING, 100)
          << "Failed to parse CacheEnvelope from RocksDB for key " << keys[i];
      ++local_misses;
      continue;
    }

    if (envelope.expire_at_ms() > 0 && now_ms >= envelope.expire_at_ms()) {
      ++local_misses;
      continue;
    }

    results.emplace(keys[i], std::move(*envelope.mutable_payload()));
    ++local_hits;
  }

  if (local_hits > 0) {
    hits_.fetch_add(local_hits, std::memory_order_relaxed);
  }
  if (local_misses > 0) {
    misses_.fetch_add(local_misses, std::memory_order_relaxed);
  }
#else
  (void)keys;
#endif
  return results;
}

void RocksDBCache::BatchPut(
    const std::vector<std::pair<std::string, std::string>>& entries) {
#ifdef ENABLE_ROCKSDB
  if (!db_ || entries.empty()) {
    return;
  }

  const int64_t expire_at_ms = ttl_ms_ > 0 ? NowMs() + ttl_ms_ : 0;
  rocksdb::WriteBatch batch;
  std::string encoded;

  for (const auto& [key, payload] : entries) {
    CacheEnvelope envelope;
    envelope.set_payload(payload);
    envelope.set_expire_at_ms(expire_at_ms);
    if (!envelope.SerializeToString(&encoded)) {
      LOG_EVERY_N(WARNING, 100)
          << "Failed to serialize CacheEnvelope for key " << key;
      continue;
    }
    batch.Put(key, encoded);
  }

  rocksdb::WriteOptions write_options;
  write_options.sync = false;
  const rocksdb::Status status = db_->Write(write_options, &batch);
  if (!status.ok()) {
    LOG_EVERY_N(WARNING, 100)
        << "RocksDB WriteBatch failed: " << status.ToString();
  }
#else
  (void)entries;
#endif
}

LocalCacheStats RocksDBCache::GetStats() const {
  LocalCacheStats stats;
  stats.hits = hits_.load(std::memory_order_relaxed);
  stats.misses = misses_.load(std::memory_order_relaxed);
#ifdef ENABLE_ROCKSDB
  if (db_) {
    uint64_t est_keys = 0;
    if (db_->GetIntProperty("rocksdb.estimate-num-keys", &est_keys)) {
      stats.entry_count = est_keys;
    }
  }
#endif
  return stats;
}

}  // namespace material
