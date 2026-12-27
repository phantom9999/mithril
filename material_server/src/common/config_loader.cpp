#include "common/config_loader.h"

#include <fstream>
#include <sstream>

#include <google/protobuf/text_format.h>

namespace material {
namespace {

void ApplyDefaults(ServerConfig* config) {
  auto* grpc = config->mutable_grpc();
  if (grpc->listen_address().empty()) {
    grpc->set_listen_address("0.0.0.0:8080");
  }
  if (grpc->max_receive_message_size_mb() <= 0) {
    grpc->set_max_receive_message_size_mb(16);
  }
  if (grpc->max_send_message_size_mb() <= 0) {
    grpc->set_max_send_message_size_mb(64);
  }

  auto* redis = config->mutable_redis();
  if (redis->port() <= 0) {
    redis->set_port(6379);
  }
  if (redis->connect_timeout_ms() <= 0) {
    redis->set_connect_timeout_ms(500);
  }
  if (redis->socket_timeout_ms() <= 0) {
    redis->set_socket_timeout_ms(500);
  }
  if (redis->pool_size() <= 0) {
    redis->set_pool_size(8);
  }
  if (redis->mget_batch_size() <= 0) {
    redis->set_mget_batch_size(100);
  }

  auto* mem = config->mutable_memory_cache();
  if (mem->max_entries() == 0) {
    mem->set_max_entries(100000);
  }
  if (mem->shard_count() == 0) {
    mem->set_shard_count(64);
  }

  auto* rocks = config->mutable_rocksdb_cache();
  if (rocks->block_cache_mb() == 0) {
    rocks->set_block_cache_mb(256);
  }
  if (rocks->write_buffer_mb() == 0) {
    rocks->set_write_buffer_mb(64);
  }
  if (rocks->max_open_files() == 0) {
    rocks->set_max_open_files(1000);
  }

  auto* svc = config->mutable_service();
  if (svc->max_batch_ids() <= 0) {
    svc->set_max_batch_ids(1000);
  }
  if (svc->default_namespace().empty()) {
    svc->set_default_namespace("default");
  }

  auto* profile = config->mutable_profile();
  if (profile->output_dir().empty()) {
    profile->set_output_dir("/tmp/material_profiles");
  }
  if (profile->default_cpu_duration_sec() <= 0) {
    profile->set_default_cpu_duration_sec(60);
  }
  if (profile->max_trace_events() == 0) {
    profile->set_max_trace_events(500000);
  }
}

bool ValidateConfig(const ServerConfig& config, std::string* error_msg) {
  if (config.redis().host().empty()) {
    *error_msg = "redis.host must not be empty";
    return false;
  }
  if (config.redis().port() <= 0 || config.redis().port() > 65535) {
    *error_msg = "redis.port must be in range [1, 65535]";
    return false;
  }
  if (config.rocksdb_cache().enabled() &&
      config.rocksdb_cache().db_path().empty()) {
    *error_msg = "rocksdb_cache.db_path must not be empty when enabled";
    return false;
  }
  return true;
}

}  // namespace

bool LoadServerConfig(const std::string& path,
                      ServerConfig* config,
                      std::string* error_msg) {
  if (config == nullptr || error_msg == nullptr) {
    return false;
  }

  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    *error_msg = "failed to open config file: " + path;
    return false;
  }

  std::stringstream buffer;
  buffer << ifs.rdbuf();
  const std::string content = buffer.str();

  config->Clear();
  if (!google::protobuf::TextFormat::ParseFromString(content, config)) {
    *error_msg = "failed to parse protobuf text config: " + path;
    return false;
  }

  ApplyDefaults(config);
  return ValidateConfig(*config, error_msg);
}

}  // namespace material
