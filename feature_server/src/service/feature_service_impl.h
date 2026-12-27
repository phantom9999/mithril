#pragma once

#include <memory>

#include "proto/feature_service.grpc.pb.h"
#include "service/feature_pipeline.h"

namespace feature::service {

class FeatureServiceImpl final : public FeatureService::Service {
 public:
  explicit FeatureServiceImpl(std::shared_ptr<FeaturePipeline> pipeline);

  grpc::Status ExtractFeature(grpc::ServerContext* context,
                              const ExtractFeatureRequest* request,
                              ExtractFeatureResponse* response) override;

  grpc::Status ListModels(grpc::ServerContext* context,
                          const ListModelsRequest* request,
                          ListModelsResponse* response) override;

  grpc::Status GetModelSchema(grpc::ServerContext* context,
                              const GetModelSchemaRequest* request,
                              GetModelSchemaResponse* response) override;

  grpc::Status ReloadConfig(grpc::ServerContext* context,
                            const ReloadConfigRequest* request,
                            ReloadConfigResponse* response) override;

  grpc::Status GetStats(grpc::ServerContext* context,
                        const GetStatsRequest* request,
                        GetStatsResponse* response) override;

 private:
  std::shared_ptr<FeaturePipeline> pipeline_;
};

}  // namespace feature::service
