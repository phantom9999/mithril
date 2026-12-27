#pragma once

#include <memory>

#include <grpcpp/grpcpp.h>

#include "engine/material_engine.h"
#include "proto/material_service.grpc.pb.h"

namespace material {

class MaterialServiceImpl final : public MaterialService::Service {
 public:
  explicit MaterialServiceImpl(std::shared_ptr<MaterialEngine> engine);

  grpc::Status BatchGet(grpc::ServerContext* context,
                        const BatchGetRequest* request,
                        BatchGetResponse* response) override;

  grpc::Status GetStats(grpc::ServerContext* context,
                        const GetStatsRequest* request,
                        GetStatsResponse* response) override;

 private:
  std::shared_ptr<MaterialEngine> engine_;
};

}  // namespace material
