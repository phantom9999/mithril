#include "kserve_impl.h"

#include <memory>
#include <string>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <glog/logging.h>

#include "model/model_manager.h"
#include "model/predict_context.h"
#include "servables/servable.h"
#include "service/metrics.h"
#include "utils/latency_guard.h"

namespace torch::serving {
namespace {

grpc::StatusCode ToGrpcCode(PredictStatus::Status code) {
  switch (code) {
    case PredictStatus::OK:
      return grpc::OK;
    case PredictStatus::MISS_FEATURE:
    case PredictStatus::SHAPE_ERROR:
    case PredictStatus::ITEM_ERROR:
    case PredictStatus::FEATURE_TYPE_ERROR:
    case PredictStatus::FEATURE_SIZE_ERROR:
    case PredictStatus::INVALID_ARGUMENT:
      return grpc::INVALID_ARGUMENT;
    case PredictStatus::MISS_SERVABLE:
    case PredictStatus::MODEL_NOT_FOUND:
      return grpc::NOT_FOUND;
    case PredictStatus::QUEUE_FULL:
      return grpc::RESOURCE_EXHAUSTED;
    case PredictStatus::UNSUPPORTED_BACKEND:
      return grpc::UNIMPLEMENTED;
    case PredictStatus::NULLPTR:
    case PredictStatus::PREDICT_ERROR:
    case PredictStatus::RESULT_TYPE_ERROR:
    case PredictStatus::RESULT_SIZE_ERROR:
    default:
      return grpc::INTERNAL;
  }
}

std::shared_ptr<IServable> GetServableBySpec(const std::shared_ptr<ModelManager>& model_manager,
                                             const inference::ModelInferRequest& request) {
  if (model_manager == nullptr) {
    return nullptr;
  }
  switch (request.version_choice_case()) {
    case inference::ModelInferRequest::kModelVersion:
      return model_manager->GetServableByVersion(request.model_name(), request.model_version());
    case inference::ModelInferRequest::kVersionLabel:
      return model_manager->GetServableByLabel(request.model_name(), request.version_label());
    case inference::ModelInferRequest::VERSION_CHOICE_NOT_SET:
      return model_manager->GetServableByVersion(request.model_name());
  }
  return nullptr;
}

PredictStatus PredictInner(const std::shared_ptr<IServable>& servable,
                           const std::shared_ptr<PredictContext>& predict_context) {
  auto status = servable->Predict(predict_context);
  if (!status.Ok()) {
    return status;
  }

  if (VLOG_IS_ON(1)) {
    int64_t item_size = 0;
    std::vector<std::string> feature_names;
    feature_names.reserve(predict_context->request_->inputs_size());
    for (const auto& entry : predict_context->request_->inputs()) {
      if (entry.shape_size() > 0) {
        item_size = entry.shape(0);
      }
      feature_names.push_back(entry.name());
    }
    const auto* response = predict_context->response_;
    VLOG(1) << response->model_name() << ":" << response->model_version()
            << " (" << servable->GetBackendName() << ")"
            << "; features:" << absl::StrJoin(feature_names, ",")
            << "; items:" << item_size
            << "; " << predict_context->time_state_.ToString();
  }
  return {PredictStatus::OK};
}

}  // namespace

grpc::Status KServeImpl::ModelInfer(::grpc::ServerContext* /*context*/,
                                    const ::inference::ModelInferRequest* request,
                                    ::inference::ModelInferResponse* response) {
  LatencyGuard service_lr(service_metrics_);
  if (request == nullptr || response == nullptr) {
    return {grpc::INTERNAL, "null request or response"};
  }
  if (request->model_name().empty()) {
    return {grpc::INVALID_ARGUMENT, "missing model_name"};
  }
  if (model_manager_ == nullptr) {
    return {grpc::UNAVAILABLE, "model manager not initialized"};
  }

  prometheus::Summary* model_summary =
      metrics_ != nullptr ? metrics_->GetOrCreateModelSummary(request->model_name()) : nullptr;
  LatencyGuard model_lr(model_summary);

  auto servable = GetServableBySpec(model_manager_, *request);
  if (servable == nullptr) {
    if (metrics_ != nullptr) {
      metrics_->RecordRequest(request->model_name(), "NOT_FOUND");
    }
    return {grpc::NOT_FOUND, absl::StrCat(request->model_name(), "'s servable not found")};
  }

  auto predict_context = std::make_shared<PredictContext>(request, response);
  auto status = PredictInner(servable, predict_context);
  if (!status.Ok()) {
    const auto code = ToGrpcCode(status.Code());
    if (metrics_ != nullptr) {
      metrics_->RecordRequest(request->model_name(), "ERROR");
    }
    return {code, status.Message()};
  }

  if (metrics_ != nullptr) {
    metrics_->RecordRequest(request->model_name(), "OK");
  }
  return grpc::Status::OK;
}

}
