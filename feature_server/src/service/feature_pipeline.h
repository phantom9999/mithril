#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

#include "adapter/config_compiler.h"
#include "client/material_client.h"
#include "proto/feature_config.pb.h"
#include "proto/feature_service.pb.h"

namespace feature::service {

enum class PipelineErrorKind {
  OK = 0,
  INVALID_ARGUMENT = 1,
  NOT_FOUND = 2,
  UNAVAILABLE = 3,
  INTERNAL = 4,
};

struct PipelineStatus {
  PipelineErrorKind kind = PipelineErrorKind::OK;
  std::string message;

  bool ok() const { return kind == PipelineErrorKind::OK; }
  static PipelineStatus Ok() { return {}; }
  static PipelineStatus Error(PipelineErrorKind k, std::string msg) {
    return {k, std::move(msg)};
  }
};

class FeaturePipeline {
 public:
  FeaturePipeline(const ServerConfig& config,
                  std::shared_ptr<client::IMaterialClient> material_client);

  bool Init(std::string* error);

  // Useful for tests to inject a pre-compiled catalog directly.
  void SetCatalog(std::shared_ptr<adapter::ModelCatalog> catalog);

  PipelineStatus Extract(const ExtractFeatureRequest& request,
                         ExtractFeatureResponse* response);

  void ListModels(ListModelsResponse* response) const;

  PipelineStatus GetModelSchema(const GetModelSchemaRequest& request,
                                GetModelSchemaResponse* response) const;

  void ReloadConfig(ReloadConfigResponse* response);

  void GetStats(GetStatsResponse* response) const;

 private:
  std::shared_ptr<adapter::ModelCatalog> GetCatalogSnapshot() const;

  ServerConfig config_;
  std::shared_ptr<client::IMaterialClient> material_client_;

  mutable std::mutex catalog_mutex_;
  std::shared_ptr<adapter::ModelCatalog> catalog_;

  std::atomic<uint64_t> total_requests_{0};
  std::atomic<uint64_t> failed_requests_{0};
  std::atomic<uint64_t> total_requested_items_{0};
  std::atomic<uint64_t> total_extracted_items_{0};
  std::atomic<uint64_t> total_missing_items_{0};
  std::atomic<uint64_t> material_errors_{0};
  std::atomic<uint64_t> config_reload_count_{0};
};

}  // namespace feature::service
