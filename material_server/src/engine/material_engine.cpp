#include "engine/material_engine.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <glog/logging.h>

#include "profile/profiler.h"
#include "proto/material.pb.h"

namespace material {

bool MaterialEngine::Init(const ServerConfig& config) {
  config_ = config;

  redis_store_ = std::make_unique<RedisStore>();
  if (!redis_store_->Init(config_.redis())) {
    LOG(ERROR) << "Failed to initialize RedisStore";
    return false;
  }

  if (config_.memory_cache().enabled()) {
    memory_cache_ = std::make_unique<MemoryLruCache>(config_.memory_cache());
    LOG(INFO) << "Memory L1 LRU cache enabled: max_entries="
              << config_.memory_cache().max_entries()
              << ", shard_count=" << config_.memory_cache().shard_count()
              << ", ttl_seconds=" << config_.memory_cache().ttl_seconds();
  } else {
    memory_cache_.reset();
    LOG(INFO) << "Memory L1 LRU cache disabled";
  }

  if (config_.rocksdb_cache().enabled()) {
    rocksdb_cache_ = std::make_unique<RocksDBCache>();
    if (!rocksdb_cache_->Init(config_.rocksdb_cache())) {
      LOG(ERROR) << "Failed to initialize RocksDB L2 cache";
      return false;
    }
  } else {
    rocksdb_cache_.reset();
    LOG(INFO) << "RocksDB L2 cache disabled";
  }

  return true;
}

std::string MaterialEngine::BuildStorageKey(const std::string& ns,
                                            const std::string& id) const {
  const std::string& prefix = config_.redis().key_prefix();
  if (!prefix.empty()) {
    std::string key;
    key.reserve(prefix.size() + ns.size() + id.size() + 2);
    key.append(prefix);
    key.push_back(':');
    key.append(ns);
    key.push_back(':');
    key.append(id);
    return key;
  }
  std::string key;
  key.reserve(ns.size() + id.size() + 1);
  key.append(ns);
  key.push_back(':');
  key.append(id);
  return key;
}

void MaterialEngine::BatchGet(const BatchGetRequest& request,
                              BatchGetResponse* response) {
  if (response == nullptr) {
    return;
  }

  ScopedTraceSpan root_span("BatchGet", "material");
  response->Clear();
  response->set_trace_id(request.trace_id());
  total_requests_.fetch_add(1, std::memory_order_relaxed);

  if (request.ids().empty()) {
    response->set_code(0);
    response->set_message("OK");
    return;
  }

  const int32_t max_batch_ids = config_.service().max_batch_ids();
  if (request.ids_size() > max_batch_ids) {
    response->set_code(400);
    response->set_message("ids size exceeds max_batch_ids limit: " +
                          std::to_string(max_batch_ids));
    return;
  }

  const std::string& ns = request.namespace_name().empty()
                              ? config_.service().default_namespace()
                              : request.namespace_name();

  // Deduplicate requested IDs while preserving request order.
  std::vector<std::string> unique_ids;
  std::vector<std::string> unique_keys;
  unique_ids.reserve(static_cast<size_t>(request.ids_size()));
  unique_keys.reserve(static_cast<size_t>(request.ids_size()));
  std::unordered_set<std::string> seen_ids;
  seen_ids.reserve(static_cast<size_t>(request.ids_size()));

  for (const auto& id : request.ids()) {
    if (seen_ids.insert(id).second) {
      unique_ids.push_back(id);
      unique_keys.push_back(BuildStorageKey(ns, id));
    }
  }

  total_queried_ids_.fetch_add(unique_ids.size(), std::memory_order_relaxed);

  std::unordered_map<std::string, MaterialRecordPtr> found_records;
  found_records.reserve(unique_keys.size());
  std::vector<std::string> remaining_keys = unique_keys;

  uint32_t l1_hits = 0;
  uint32_t l2_hits = 0;
  uint32_t redis_hits = 0;
  const bool use_local_cache = !request.bypass_local_cache();

  // L1: local sharded in-memory LRU cache.
  if (memory_cache_ && use_local_cache && !remaining_keys.empty()) {
    ScopedTraceSpan l1_span("L1.BatchGet", "cache");
    auto l1_results = memory_cache_->BatchGet(remaining_keys);
    std::vector<std::string> next_remaining;
    next_remaining.reserve(remaining_keys.size() -
                           std::min(remaining_keys.size(), l1_results.size()));
    for (auto& key : remaining_keys) {
      auto it = l1_results.find(key);
      if (it != l1_results.end()) {
        found_records.emplace(key, std::move(it->second));
        ++l1_hits;
      } else {
        next_remaining.push_back(std::move(key));
      }
    }
    remaining_keys = std::move(next_remaining);
  }

  // L2: local RocksDB persistent cache.
  if (rocksdb_cache_ && use_local_cache && !remaining_keys.empty()) {
    std::unordered_map<std::string, std::string> l2_results;
    {
      ScopedTraceSpan l2_span("L2.BatchGet", "cache");
      l2_results = rocksdb_cache_->BatchGet(remaining_keys);
    }
    ScopedTraceSpan l2_parse_span("L2.ParseAndBackfillL1", "cache");
    std::vector<std::string> next_remaining;
    next_remaining.reserve(remaining_keys.size());
    std::vector<std::pair<std::string, MaterialRecordPtr>> l1_backfill;
    l1_backfill.reserve(l2_results.size());

    for (auto& key : remaining_keys) {
      auto it = l2_results.find(key);
      if (it == l2_results.end()) {
        next_remaining.push_back(std::move(key));
        continue;
      }

      auto record = std::make_shared<MaterialRecord>();
      if (!record->ParseFromString(it->second)) {
        parse_errors_.fetch_add(1, std::memory_order_relaxed);
        LOG_EVERY_N(WARNING, 100)
            << "Failed to parse MaterialRecord from L2 cache for key " << key;
        next_remaining.push_back(std::move(key));
        continue;
      }

      MaterialRecordPtr const_record = record;
      if (memory_cache_) {
        l1_backfill.emplace_back(key, const_record);
      }
      found_records.emplace(std::move(key), std::move(const_record));
      ++l2_hits;
    }

    if (memory_cache_ && !l1_backfill.empty()) {
      memory_cache_->BatchPut(l1_backfill);
    }
    remaining_keys = std::move(next_remaining);
  }

  // L3: remote Redis storage.
  if (!remaining_keys.empty()) {
    std::unordered_map<std::string, std::string> redis_results;
    redis_results.reserve(remaining_keys.size());
    bool redis_ok = false;
    {
      ScopedTraceSpan redis_span("Redis.BatchGet", "storage");
      redis_ok = redis_store_->BatchGet(remaining_keys, &redis_results);
    }
    if (!redis_ok) {
      redis_errors_.fetch_add(1, std::memory_order_relaxed);
    }

    ScopedTraceSpan redis_parse_span("Redis.ParseAndBackfill", "storage");
    std::vector<std::pair<std::string, std::string>> l2_backfill;
    std::vector<std::pair<std::string, MaterialRecordPtr>> l1_backfill;
    if (rocksdb_cache_) {
      l2_backfill.reserve(redis_results.size());
    }
    if (memory_cache_) {
      l1_backfill.reserve(redis_results.size());
    }

    uint64_t local_redis_misses = 0;
    for (const auto& key : remaining_keys) {
      auto it = redis_results.find(key);
      if (it == redis_results.end()) {
        ++local_redis_misses;
        continue;
      }

      auto record = std::make_shared<MaterialRecord>();
      if (!record->ParseFromString(it->second)) {
        parse_errors_.fetch_add(1, std::memory_order_relaxed);
        LOG_EVERY_N(WARNING, 100)
            << "Failed to parse MaterialRecord from Redis for key " << key;
        ++local_redis_misses;
        continue;
      }

      if (rocksdb_cache_) {
        l2_backfill.emplace_back(key, it->second);
      }
      MaterialRecordPtr const_record = record;
      if (memory_cache_) {
        l1_backfill.emplace_back(key, const_record);
      }
      found_records.emplace(key, std::move(const_record));
      ++redis_hits;
    }

    if (rocksdb_cache_ && !l2_backfill.empty()) {
      rocksdb_cache_->BatchPut(l2_backfill);
    }
    if (memory_cache_ && !l1_backfill.empty()) {
      memory_cache_->BatchPut(l1_backfill);
    }

    if (redis_hits > 0) {
      redis_hits_.fetch_add(redis_hits, std::memory_order_relaxed);
    }
    if (local_redis_misses > 0) {
      redis_misses_.fetch_add(local_redis_misses, std::memory_order_relaxed);
    }
  }

  // Deduplicate requested feature names once per batch request.
  std::vector<std::string> requested_features;
  if (!request.feature_names().empty()) {
    requested_features.reserve(static_cast<size_t>(request.feature_names_size()));
    std::unordered_set<std::string> seen_features;
    seen_features.reserve(static_cast<size_t>(request.feature_names_size()));
    for (const auto& name : request.feature_names()) {
      if (seen_features.insert(name).second) {
        requested_features.push_back(name);
      }
    }
  }

  // Assemble response items in request order with optional feature projection.
  ScopedTraceSpan assemble_span("FilterAndAssemble", "material");
  uint32_t misses = 0;
  uint64_t found_count = 0;
  for (size_t i = 0; i < unique_ids.size(); ++i) {
    auto it = found_records.find(unique_keys[i]);
    if (it == found_records.end()) {
      response->add_missing_ids(unique_ids[i]);
      ++misses;
      continue;
    }

    const MaterialRecord& record = *it->second;
    MaterialItem* item = response->add_items();
    item->set_id(record.id().empty() ? unique_ids[i] : record.id());
    item->set_update_time_ms(record.update_time_ms());
    item->set_version(record.version());

    auto* out_features = item->mutable_features();
    const auto& src_features = record.features();
    if (requested_features.empty()) {
      out_features->insert(src_features.begin(), src_features.end());
    } else {
      for (const auto& fname : requested_features) {
        auto feat_it = src_features.find(fname);
        if (feat_it != src_features.end()) {
          out_features->insert(*feat_it);
        }
      }
    }
    ++found_count;
  }

  auto* hit_stats = response->mutable_stats();
  hit_stats->set_l1_hits(l1_hits);
  hit_stats->set_l2_hits(l2_hits);
  hit_stats->set_redis_hits(redis_hits);
  hit_stats->set_misses(misses);

  total_found_ids_.fetch_add(found_count, std::memory_order_relaxed);
  total_missing_ids_.fetch_add(misses, std::memory_order_relaxed);

  response->set_code(0);
  response->set_message("OK");
}

void MaterialEngine::GetStats(GetStatsResponse* response) const {
  if (response == nullptr) {
    return;
  }

  response->Clear();
  response->set_total_requests(total_requests_.load(std::memory_order_relaxed));
  response->set_total_queried_ids(
      total_queried_ids_.load(std::memory_order_relaxed));
  response->set_total_found_ids(
      total_found_ids_.load(std::memory_order_relaxed));
  response->set_total_missing_ids(
      total_missing_ids_.load(std::memory_order_relaxed));
  response->set_redis_errors(redis_errors_.load(std::memory_order_relaxed));
  response->set_parse_errors(parse_errors_.load(std::memory_order_relaxed));
  response->set_redis_hits(redis_hits_.load(std::memory_order_relaxed));
  response->set_redis_misses(redis_misses_.load(std::memory_order_relaxed));

  auto* mem_stats = response->mutable_memory_cache();
  if (memory_cache_) {
    const LocalCacheStats s = memory_cache_->GetStats();
    mem_stats->set_enabled(true);
    mem_stats->set_hits(s.hits);
    mem_stats->set_misses(s.misses);
    mem_stats->set_entry_count(s.entry_count);
    mem_stats->set_evictions(s.evictions);
  } else {
    mem_stats->set_enabled(false);
  }

  auto* rocks_stats = response->mutable_rocksdb_cache();
  if (rocksdb_cache_) {
    const LocalCacheStats s = rocksdb_cache_->GetStats();
    rocks_stats->set_enabled(true);
    rocks_stats->set_hits(s.hits);
    rocks_stats->set_misses(s.misses);
    rocks_stats->set_entry_count(s.entry_count);
    rocks_stats->set_evictions(s.evictions);
  } else {
    rocks_stats->set_enabled(false);
  }
}

}  // namespace material
