#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "client/material_client.h"
#include "proto/feature_config.pb.h"
#include "proto/material_service.grpc.pb.h"

namespace feature::client {

class GrpcMaterialClient final : public IMaterialClient {
 public:
  explicit GrpcMaterialClient(const MaterialClientConfig& config);

  bool Init(std::string* error);

  bool BatchGet(const material::BatchGetRequest& request,
                material::BatchGetResponse* response,
                std::string* error) override;

 private:
  bool CallOnceWithRetry(const material::BatchGetRequest& chunk_req,
                         material::BatchGetResponse* chunk_resp,
                         std::string* error);

  MaterialClientConfig config_;
  std::vector<std::unique_ptr<material::MaterialService::Stub>> stubs_;
  std::atomic<uint64_t> next_stub_idx_{0};
};

}  // namespace feature::client
