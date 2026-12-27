#include "kserve_impl.h"

#include <unordered_set>
#include <utility>
#include <vector>

#include <absl/strings/str_format.h>
#include <glog/logging.h>

#include "model/model_manager.h"
#include "model/servable_model.h"
#include "model_spec.pb.h"
#include "servables/servable.h"
#include "service/metrics.h"
#include "version.h"

namespace torch::serving {

KServeImpl::KServeImpl(std::shared_ptr<ModelManager> model_manager, std::shared_ptr<Metrics> metrics)
    : model_manager_(std::move(model_manager)), metrics_(std::move(metrics)) {
  if (metrics_ != nullptr) {
    service_metrics_ = metrics_->GetServiceSummary(inference::GRPCInferenceService::service_full_name());
  }
}

grpc::Status KServeImpl::ServerLive(::grpc::ServerContext* /*context*/,
                                    const ::inference::ServerLiveRequest* /*request*/,
                                    ::inference::ServerLiveResponse* response) {
  response->set_live(model_manager_ != nullptr);
  return grpc::Status::OK;
}

grpc::Status KServeImpl::ServerReady(::grpc::ServerContext* /*context*/,
                                     const ::inference::ServerReadyRequest* /*request*/,
                                     ::inference::ServerReadyResponse* response) {
  response->set_ready(model_manager_ != nullptr && model_manager_->Ready());
  return grpc::Status::OK;
}

grpc::Status KServeImpl::ModelReady(::grpc::ServerContext* /*context*/,
                                    const ::inference::ModelReadyRequest* request,
                                    ::inference::ModelReadyResponse* response) {
  if (model_manager_ == nullptr || !model_manager_->Ready()) {
    response->set_ready(false);
    return grpc::Status::OK;
  }
  auto servable = model_manager_->GetServableByVersion(request->name(), request->version());
  response->set_ready(servable != nullptr);
  return grpc::Status::OK;
}

grpc::Status KServeImpl::ServerMetadata(::grpc::ServerContext* /*context*/,
                                        const ::inference::ServerMetadataRequest* /*request*/,
                                        ::inference::ServerMetadataResponse* response) {
  response->set_name("torch-infer-server");
  response->set_version(absl::StrFormat("%s:%s", branch_name.c_str(), commit_hash.c_str()));
  response->add_extensions("torchscript");
#ifdef ENABLE_AOTI
  response->add_extensions("aoti");
#endif
  response->add_extensions("dynamic_batching");
  response->add_extensions("model_repository_control");
  return grpc::Status::OK;
}

grpc::Status KServeImpl::ModelMetadata(::grpc::ServerContext* /*context*/,
                                       const ::inference::ModelMetadataRequest* request,
                                       ::inference::ModelMetadataResponse* response) {
  if (model_manager_ == nullptr) {
    return {grpc::UNAVAILABLE, "model manager not initialized"};
  }
  auto model = model_manager_->GetModel(request->name());
  if (model == nullptr) {
    return {grpc::NOT_FOUND, "model not found: " + request->name()};
  }

  response->set_name(request->name());
  std::unordered_set<ModelVersion> versions;
  model->GetAllVersion(&versions);
  response->mutable_versions()->Add(versions.begin(), versions.end());

  auto servable = model->GetServableByVersion(request->version());
  if (servable == nullptr) {
    return {grpc::NOT_FOUND, "requested model version not available: " + request->name()};
  }

  response->set_platform("pytorch_" + servable->GetBackendName());
  const auto& spec = servable->GetSpec();
  for (const auto& sub : spec.feature_specs()) {
    auto* input = response->add_inputs();
    input->set_name(sub.name());
    input->set_datatype(sub.dtype());
    input->mutable_shape()->Add(sub.shape().begin(), sub.shape().end());
  }
  for (const auto& sub : spec.output_specs()) {
    auto* output = response->add_outputs();
    output->set_name(sub.name());
    output->set_datatype(sub.dtype());
    output->mutable_shape()->Add(sub.shape().begin(), sub.shape().end());
  }
  return grpc::Status::OK;
}

grpc::Status KServeImpl::RepositoryModelLoad(::grpc::ServerContext* /*context*/,
                                             const ::inference::RepositoryModelLoadRequest* request,
                                             ::inference::RepositoryModelLoadResponse* response) {
  response->set_model_name(request->model_name());
  if (model_manager_ == nullptr) {
    response->set_isloaded(false);
    return {grpc::UNAVAILABLE, "model manager not initialized"};
  }
  if (request->model_name().empty()) {
    response->set_isloaded(false);
    return {grpc::INVALID_ARGUMENT, "model_name is empty"};
  }
  const bool loaded = model_manager_->LoadModel(request->model_name());
  response->set_isloaded(loaded);
  if (!loaded) {
    return {grpc::INTERNAL, "failed to load model: " + request->model_name()};
  }
  LOG(INFO) << "RepositoryModelLoad succeeded for " << request->model_name();
  return grpc::Status::OK;
}

grpc::Status KServeImpl::RepositoryModelUnload(::grpc::ServerContext* /*context*/,
                                               const ::inference::RepositoryModelUnloadRequest* request,
                                               ::inference::RepositoryModelUnloadResponse* response) {
  response->set_model_name(request->model_name());
  if (model_manager_ == nullptr) {
    response->set_isunloaded(false);
    return {grpc::UNAVAILABLE, "model manager not initialized"};
  }
  if (request->model_name().empty()) {
    response->set_isunloaded(false);
    return {grpc::INVALID_ARGUMENT, "model_name is empty"};
  }
  const bool unloaded = model_manager_->UnloadModel(request->model_name());
  response->set_isunloaded(unloaded);
  if (!unloaded) {
    return {grpc::NOT_FOUND, "model not found: " + request->model_name()};
  }
  LOG(INFO) << "RepositoryModelUnload succeeded for " << request->model_name();
  return grpc::Status::OK;
}

}
