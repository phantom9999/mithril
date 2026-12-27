#include "cache/memory_lru_cache.h"

#include <algorithm>
#include <functional>

#include "common/time_utils.h"

namespace material {

MemoryLruCache::MemoryLruCache(const MemoryCacheConfig& config) {
  shard_count_ = std::max<size_t>(1, config.shard_count());
  const size_t max_entries = std::max<size_t>(1, config.max_entries());
  per_shard_capacity_ =
      std::max<size_t>(1, (max_entries + shard_count_ - 1) / shard_count_);
  ttl_ms_ = config.ttl_seconds() > 0 ? config.ttl_seconds() * 1000 : 0;

  shards_.reserve(shard_count_);
  for (size_t i = 0; i < shard_count_; ++i) {
    shards_.push_back(std::make_unique<Shard>());
  }
}

size_t MemoryLruCache::ShardIndex(const std::string& key) const {
  return std::hash<std::string>{}(key) % shard_count_;
}

int64_t MemoryLruCache::ComputeExpireAtMs(int64_t now_ms) const {
  return ttl_ms_ > 0 ? now_ms + ttl_ms_ : 0;
}

std::unordered_map<std::string, MaterialRecordPtr> MemoryLruCache::BatchGet(
    const std::vector<std::string>& keys) {
  std::unordered_map<std::string, MaterialRecordPtr> results;
  if (keys.empty()) {
    return results;
  }

  std::vector<std::vector<size_t>> shard_key_indices(shard_count_);
  for (size_t i = 0; i < keys.size(); ++i) {
    shard_key_indices[ShardIndex(keys[i])].push_back(i);
  }

  const int64_t now_ms = ttl_ms_ > 0 ? NowMs() : 0;
  uint64_t local_hits = 0;
  uint64_t local_misses = 0;
  uint64_t local_removed = 0;

  for (size_t s = 0; s < shard_count_; ++s) {
    const auto& indices = shard_key_indices[s];
    if (indices.empty()) {
      continue;
    }

    auto& shard = *shards_[s];
    std::lock_guard<std::mutex> lock(shard.mu);
    for (size_t idx : indices) {
      const std::string& key = keys[idx];
      auto it = shard.index.find(key);
      if (it == shard.index.end()) {
        ++local_misses;
        continue;
      }

      if (it->second->expire_at_ms > 0 && now_ms >= it->second->expire_at_ms) {
        shard.lru_list.erase(it->second);
        shard.index.erase(it);
        ++local_removed;
        ++local_misses;
        continue;
      }

      shard.lru_list.splice(shard.lru_list.begin(), shard.lru_list, it->second);
      results.emplace(key, it->second->record);
      ++local_hits;
    }
  }

  if (local_hits > 0) {
    hits_.fetch_add(local_hits, std::memory_order_relaxed);
  }
  if (local_misses > 0) {
    misses_.fetch_add(local_misses, std::memory_order_relaxed);
  }
  if (local_removed > 0) {
    entry_count_.fetch_sub(local_removed, std::memory_order_relaxed);
  }
  return results;
}

void MemoryLruCache::BatchPut(
    const std::vector<std::pair<std::string, MaterialRecordPtr>>& entries) {
  if (entries.empty()) {
    return;
  }

  std::vector<std::vector<size_t>> shard_entry_indices(shard_count_);
  for (size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].second != nullptr) {
      shard_entry_indices[ShardIndex(entries[i].first)].push_back(i);
    }
  }

  const int64_t now_ms = ttl_ms_ > 0 ? NowMs() : 0;
  const int64_t expire_at_ms = ComputeExpireAtMs(now_ms);
  int64_t entry_delta = 0;
  uint64_t local_evictions = 0;

  for (size_t s = 0; s < shard_count_; ++s) {
    const auto& indices = shard_entry_indices[s];
    if (indices.empty()) {
      continue;
    }

    auto& shard = *shards_[s];
    std::lock_guard<std::mutex> lock(shard.mu);
    for (size_t idx : indices) {
      const auto& [key, record] = entries[idx];
      auto it = shard.index.find(key);
      if (it != shard.index.end()) {
        it->second->record = record;
        it->second->expire_at_ms = expire_at_ms;
        shard.lru_list.splice(
            shard.lru_list.begin(), shard.lru_list, it->second);
        continue;
      }

      if (shard.index.size() >= per_shard_capacity_) {
        auto& oldest = shard.lru_list.back();
        shard.index.erase(oldest.key);
        shard.lru_list.pop_back();
        --entry_delta;
        ++local_evictions;
      }

      shard.lru_list.push_front(Entry{key, record, expire_at_ms});
      shard.index.emplace(key, shard.lru_list.begin());
      ++entry_delta;
    }
  }

  if (entry_delta > 0) {
    entry_count_.fetch_add(static_cast<uint64_t>(entry_delta),
                           std::memory_order_relaxed);
  } else if (entry_delta < 0) {
    entry_count_.fetch_sub(static_cast<uint64_t>(-entry_delta),
                           std::memory_order_relaxed);
  }
  if (local_evictions > 0) {
    evictions_.fetch_add(local_evictions, std::memory_order_relaxed);
  }
}

LocalCacheStats MemoryLruCache::GetStats() const {
  return LocalCacheStats{
      hits_.load(std::memory_order_relaxed),
      misses_.load(std::memory_order_relaxed),
      entry_count_.load(std::memory_order_relaxed),
      evictions_.load(std::memory_order_relaxed),
  };
}

}  // namespace material
