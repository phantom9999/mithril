#include "storage/redis_store.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <string_view>

#include <glog/logging.h>
#include <sw/redis++/redis++.h>

namespace material {
namespace {

constexpr uint16_t kRedisClusterSlots = 16384;

// Standard CRC16-CCITT (XMODEM) table/computation used by Redis Cluster hash slots.
uint16_t Crc16(std::string_view data) {
  uint16_t crc = 0;
  for (unsigned char ch : data) {
    crc ^= static_cast<uint16_t>(ch) << 8;
    for (int bit = 0; bit < 8; ++bit) {
      if ((crc & 0x8000U) != 0) {
        crc = static_cast<uint16_t>((crc << 1) ^ 0x1021U);
      } else {
        crc = static_cast<uint16_t>(crc << 1);
      }
    }
  }
  return crc;
}

uint16_t HashSlot(std::string_view key) {
  const size_t open = key.find('{');
  if (open != std::string_view::npos) {
    const size_t close = key.find('}', open + 1);
    if (close != std::string_view::npos && close > open + 1) {
      return static_cast<uint16_t>(Crc16(key.substr(open + 1, close - open - 1)) %
                                   kRedisClusterSlots);
    }
  }
  return static_cast<uint16_t>(Crc16(key) % kRedisClusterSlots);
}

template <typename ClientT>
void MGetChunk(ClientT* client,
               std::vector<std::string>::const_iterator begin,
               std::vector<std::string>::const_iterator end,
               std::unordered_map<std::string, std::string>* results) {
  std::vector<sw::redis::OptionalString> vals;
  vals.reserve(static_cast<size_t>(std::distance(begin, end)));
  client->mget(begin, end, std::back_inserter(vals));

  auto key_it = begin;
  for (size_t i = 0; i < vals.size() && key_it != end; ++i, ++key_it) {
    if (vals[i].has_value()) {
      results->emplace(*key_it, std::move(vals[i].value()));
    }
  }
}

}  // namespace

RedisStore::RedisStore() = default;

RedisStore::~RedisStore() = default;

bool RedisStore::Init(const RedisConfig& config) {
  mode_ = config.mode();
  mget_batch_size_ = std::max<size_t>(
      1, static_cast<size_t>(config.mget_batch_size()));

  sw::redis::ConnectionOptions conn_opts;
  conn_opts.host = config.host();
  conn_opts.port = config.port();
  conn_opts.password = config.password();
  conn_opts.connect_timeout =
      std::chrono::milliseconds(config.connect_timeout_ms());
  conn_opts.socket_timeout =
      std::chrono::milliseconds(config.socket_timeout_ms());
  if (mode_ == RedisConfig::STANDALONE) {
    conn_opts.db = config.db();
  }

  sw::redis::ConnectionPoolOptions pool_opts;
  pool_opts.size = static_cast<size_t>(std::max(1, config.pool_size()));

  try {
    if (mode_ == RedisConfig::CLUSTER) {
      cluster_ = std::make_unique<sw::redis::RedisCluster>(conn_opts, pool_opts);
    } else {
      redis_ = std::make_unique<sw::redis::Redis>(conn_opts, pool_opts);
    }
  } catch (const sw::redis::Error& e) {
    LOG(ERROR) << "Failed to initialize Redis client ("
               << (mode_ == RedisConfig::CLUSTER ? "CLUSTER" : "STANDALONE")
               << ") at " << config.host() << ":" << config.port() << ": "
               << e.what();
    return false;
  }

  LOG(INFO) << "Redis store initialized ("
            << (mode_ == RedisConfig::CLUSTER ? "CLUSTER" : "STANDALONE")
            << ") at " << config.host() << ":" << config.port()
            << ", pool_size=" << pool_opts.size
            << ", mget_batch_size=" << mget_batch_size_;
  return true;
}

bool RedisStore::BatchGet(
    const std::vector<std::string>& keys,
    std::unordered_map<std::string, std::string>* results) {
  if (results == nullptr) {
    return false;
  }
  if (keys.empty()) {
    return true;
  }

  if (mode_ == RedisConfig::CLUSTER) {
    return BatchGetCluster(keys, results);
  }
  return BatchGetStandalone(keys, results);
}

bool RedisStore::BatchGetStandalone(
    const std::vector<std::string>& keys,
    std::unordered_map<std::string, std::string>* results) {
  if (!redis_) {
    return false;
  }

  bool all_ok = true;
  for (size_t offset = 0; offset < keys.size(); offset += mget_batch_size_) {
    const size_t end_offset = std::min(offset + mget_batch_size_, keys.size());
    try {
      MGetChunk(redis_.get(),
                keys.begin() + static_cast<std::ptrdiff_t>(offset),
                keys.begin() + static_cast<std::ptrdiff_t>(end_offset),
                results);
    } catch (const sw::redis::Error& e) {
      LOG(WARNING) << "Redis standalone MGET failed: " << e.what();
      all_ok = false;
    }
  }
  return all_ok;
}

bool RedisStore::BatchGetCluster(
    const std::vector<std::string>& keys,
    std::unordered_map<std::string, std::string>* results) {
  if (!cluster_) {
    return false;
  }

  // Group keys by Redis Cluster hash slot to avoid CROSSSLOT errors on MGET.
  std::unordered_map<uint16_t, std::vector<std::string>> slot_groups;
  for (const auto& key : keys) {
    slot_groups[HashSlot(key)].push_back(key);
  }

  bool all_ok = true;
  for (const auto& [slot, group_keys] : slot_groups) {
    (void)slot;
    if (group_keys.size() == 1) {
      try {
        auto val = cluster_->get(group_keys.front());
        if (val.has_value()) {
          results->emplace(group_keys.front(), std::move(val.value()));
        }
      } catch (const sw::redis::Error& e) {
        LOG(WARNING) << "Redis cluster GET failed for key "
                     << group_keys.front() << ": " << e.what();
        all_ok = false;
      }
      continue;
    }

    for (size_t offset = 0; offset < group_keys.size();
         offset += mget_batch_size_) {
      const size_t end_offset =
          std::min(offset + mget_batch_size_, group_keys.size());
      try {
        MGetChunk(cluster_.get(),
                  group_keys.begin() + static_cast<std::ptrdiff_t>(offset),
                  group_keys.begin() + static_cast<std::ptrdiff_t>(end_offset),
                  results);
      } catch (const sw::redis::Error& e) {
        LOG(WARNING) << "Redis cluster MGET failed on slot " << slot << ": "
                     << e.what();
        all_ok = false;
      }
    }
  }
  return all_ok;
}

}  // namespace material
