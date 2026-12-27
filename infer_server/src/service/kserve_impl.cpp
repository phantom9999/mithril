#include "kserve_impl.h"

#include <unordered_set>
#include <utility>

#include <absl/strings/str_format.h>
#include <glog/logging.h>
#include <torch/version.h>

#include "model/model_manager.h"
#include "model/servable_model.h"
#include "model_spec.pb.h"
#include "servables/servable.h"
#include "service/metrics.h"
#include "version.h"

namespace torch::serving {

KServeImpl::KServeImpl(std::shared_ptr<ModelManager> model_manager,
                       std::shared_ptr<Metrics> metrics,
                       ServerMode server_mode)
    : model_manager_(std::move(model_manager)),
      metrics_(std::move(metrics)),
      server_mode_(server_mode) {
  if (metrics_ != nullptr) {
    service_metrics_ = metrics_->GetServiceSummary(inference::GRPCInferenceService::service_full_name());
  }
}

grpc::ServerUnaryReactor* KServeImpl::ServerLive(::grpc::CallbackServerContext* context,
                                                 const ::inference::ServerLiveRequest* /*request*/,
                                                 ::inference::ServerLiveResponse* response) {
  auto* reactor = context->DefaultReactor();
  response->set_live(model_manager_ != nullptr);
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* KServeImpl::ServerReady(::grpc::CallbackServerContext* context,
                                                  const ::inference::ServerReadyRequest* /*request*/,
                                                  ::inference::ServerReadyResponse* response) {
  auto* reactor = context->DefaultReactor();
  response->set_ready(model_manager_ != nullptr && model_manager_->Ready());
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* KServeImpl::ModelReady(::grpc::CallbackServerContext* context,
                                                 const ::inference::ModelReadyRequest* request,
                                                 ::inference::ModelReadyResponse* response) {
  auto* reactor = context->DefaultReactor();
  if (model_manager_ == nullptr || !model_manager_->Ready()) {
    response->set_ready(false);
  } else {
    auto servable = model_manager_->GetServableByVersion(request->name(), request->version());
    response->set_ready(servable != nullptr);
  }
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* KServeImpl::ServerMetadata(::grpc::CallbackServerContext* context,
                                                     const ::inference::ServerMetadataRequest* /*request*/,
                                                     ::inference::ServerMetadataResponse* response) {
  auto* reactor = context->DefaultReactor();
  response->set_name("torch-infer-server");
  response->set_version(absl::StrFormat("%s:%s", branch_name.c_str(), commit_hash.c_str()));
  response->add_extensions(
      absl::StrFormat("pytorch_%d.%d.%d", TORCH_VERSION_MAJOR, TORCH_VERSION_MINOR, TORCH_VERSION_PATCH));
  response->add_extensions("torchscript");
#ifdef ENABLE_AOTI
  response->add_extensions("aoti");
#endif
#ifdef ENABLE_CUDA
  response->add_extensions("cuda");
  response->add_extensions("cuda_graph");
#endif
#ifdef ENABLE_JEMALLOC
  response->add_extensions("jemalloc");
#endif
#ifdef ENABLE_KINETO
  response->add_extensions("kineto_profiler");
#endif
  response->add_extensions(std::string("mode_") + ServerModeToString(server_mode_));
  response->add_extensions("async_callback_grpc");
  response->add_extensions("dynamic_batching");
  response->add_extensions("adaptive_batching");
  response->add_extensions("deadline_shedding");
  response->add_extensions("custom_ops");
  response->add_extensions("model_repository_control");
  response->add_extensions("profile_service");
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* KServeImpl::ModelMetadata(::grpc::CallbackServerContext* context,
                                                    const ::inference::ModelMetadataRequest* request,
                                                    ::inference::ModelMetadataResponse* response) {
  auto* reactor = context->DefaultReactor();
  if (model_manager_ == nullptr) {
    reactor->Finish({grpc::UNAVAILABLE, "model manager not initialized"});
    return reactor;
  }
  auto model = model_manager_->GetModel(request->name());
  if (model == nullptr) {
    reactor->Finish({grpc::NOT_FOUND, "model not found: " + request->name()});
    return reactor;
  }

  response->set_name(request->name());
  std::unordered_set<ModelVersion> versions;
  model->GetAllVersion(&versions);
  response->mutable_versions()->Add(versions.begin(), versions.end());

  auto servable = model->GetServableByVersion(request->version());
  if (servable == nullptr) {
    reactor->Finish({grpc::NOT_FOUND, "requested model version not available: " + request->name()});
    return reactor;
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
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* KServeImpl::RepositoryModelLoad(::grpc::CallbackServerContext* context,
                                                          const ::inference::RepositoryModelLoadRequest* request,
                                                          ::inference::RepositoryModelLoadResponse* response) {
  auto* reactor = context->DefaultReactor();
  response->set_model_name(request->model_name());
  if (model_manager_ == nullptr) {
    response->set_isloaded(false);
    reactor->Finish({grpc::UNAVAILABLE, "model manager not initialized"});
    return reactor;
  }
  if (request->model_name().empty()) {
    response->set_isloaded(false);
    reactor->Finish({grpc::INVALID_ARGUMENT, "model_name is empty"});
    return reactor;
  }
  const bool loaded = model_manager_->LoadModel(request->model_name());
  response->set_isloaded(loaded);
  if (!loaded) {
    reactor->Finish({grpc::INTERNAL, "failed to load model: " + request->model_name()});
    return reactor;
  }
  LOG(INFO) << "RepositoryModelLoad succeeded for " << request->model_name();
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* KServeImpl::RepositoryModelUnload(::grpc::CallbackServerContext* context,
                                                            const ::inference::RepositoryModelUnloadRequest* request,
                                                            ::inference::RepositoryModelUnloadResponse* response) {
  auto* reactor = context->DefaultReactor();
  response->set_model_name(request->model_name());
  if (model_manager_ == nullptr) {
    response->set_isunloaded(false);
    reactor->Finish({grpc::UNAVAILABLE, "model manager not initialized"});
    return reactor;
  }
  if (request->model_name().empty()) {
    response->set_isunloaded(false);
    reactor->Finish({grpc::INVALID_ARGUMENT, "model_name is empty"});
    return reactor;
  }
  const bool unloaded = model_manager_->UnloadModel(request->model_name());
  response->set_isunloaded(unloaded);
  if (!unloaded) {
    reactor->Finish({grpc::NOT_FOUND, "model not found: " + request->model_name()});
    return reactor;
  }
  LOG(INFO) << "RepositoryModelUnload succeeded for " << request->model_name();
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

}
