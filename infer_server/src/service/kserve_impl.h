#pragma once

#include <memory>

#include "kserve_predict_v2.grpc.pb.h"
#include "model/model_define.h"

namespace prometheus {
class Summary;
}

namespace torch::serving {

class Metrics;
class ModelManager;

class KServeImpl final : public inference::GRPCInferenceService::CallbackService {
 public:
  KServeImpl(std::shared_ptr<ModelManager> model_manager,
             std::shared_ptr<Metrics> metrics,
             ServerMode server_mode = ServerMode::AUTO);

  grpc::ServerUnaryReactor* ServerLive(::grpc::CallbackServerContext* context,
                                       const ::inference::ServerLiveRequest* request,
                                       ::inference::ServerLiveResponse* response) override;
  grpc::ServerUnaryReactor* ServerReady(::grpc::CallbackServerContext* context,
                                        const ::inference::ServerReadyRequest* request,
                                        ::inference::ServerReadyResponse* response) override;
  grpc::ServerUnaryReactor* ModelReady(::grpc::CallbackServerContext* context,
                                       const ::inference::ModelReadyRequest* request,
                                       ::inference::ModelReadyResponse* response) override;
  grpc::ServerUnaryReactor* ServerMetadata(::grpc::CallbackServerContext* context,
                                           const ::inference::ServerMetadataRequest* request,
                                           ::inference::ServerMetadataResponse* response) override;
  grpc::ServerUnaryReactor* ModelMetadata(::grpc::CallbackServerContext* context,
                                          const ::inference::ModelMetadataRequest* request,
                                          ::inference::ModelMetadataResponse* response) override;
  grpc::ServerUnaryReactor* ModelInfer(::grpc::CallbackServerContext* context,
                                       const ::inference::ModelInferRequest* request,
                                       ::inference::ModelInferResponse* response) override;
  grpc::ServerUnaryReactor* RepositoryModelLoad(::grpc::CallbackServerContext* context,
                                                const ::inference::RepositoryModelLoadRequest* request,
                                                ::inference::RepositoryModelLoadResponse* response) override;
  grpc::ServerUnaryReactor* RepositoryModelUnload(::grpc::CallbackServerContext* context,
                                                  const ::inference::RepositoryModelUnloadRequest* request,
                                                  ::inference::RepositoryModelUnloadResponse* response) override;

 private:
  std::shared_ptr<ModelManager> model_manager_;
  std::shared_ptr<Metrics> metrics_;
  ServerMode server_mode_{ServerMode::AUTO};
  prometheus::Summary* service_metrics_{nullptr};
};

}
