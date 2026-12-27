#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "proto/server_config.pb.h"

namespace sw::redis {
class Redis;
class RedisCluster;
}  // namespace sw::redis

namespace material {

class RedisStore {
 public:
  RedisStore();
  ~RedisStore();

  RedisStore(const RedisStore&) = delete;
  RedisStore& operator=(const RedisStore&) = delete;

  bool Init(const RedisConfig& config);

  // Returns false if one or more Redis operations failed (partial results may still be populated).
  bool BatchGet(const std::vector<std::string>& keys,
                std::unordered_map<std::string, std::string>* results);

 private:
  bool BatchGetStandalone(
      const std::vector<std::string>& keys,
      std::unordered_map<std::string, std::string>* results);

  bool BatchGetCluster(
      const std::vector<std::string>& keys,
      std::unordered_map<std::string, std::string>* results);

  RedisConfig::Mode mode_ = RedisConfig::STANDALONE;
  size_t mget_batch_size_ = 100;
  std::unique_ptr<sw::redis::Redis> redis_;
  std::unique_ptr<sw::redis::RedisCluster> cluster_;
};

}  // namespace material
