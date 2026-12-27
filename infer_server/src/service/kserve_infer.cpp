#include "kserve_impl.h"

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <absl/time/clock.h>
#include <glog/logging.h>
#include <prometheus/summary.h>

#include "model/model_manager.h"
#include "model/predict_context.h"
#include "profile/profiler.h"
#include "servables/servable.h"
#include "service/metrics.h"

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
    case PredictStatus::DEADLINE_EXCEEDED:
      return grpc::DEADLINE_EXCEEDED;
    case PredictStatus::CANCELLED:
      return grpc::CANCELLED;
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

class InferUnaryReactor final : public grpc::ServerUnaryReactor {
 public:
  InferUnaryReactor(grpc::CallbackServerContext* rpc_context,
                    const inference::ModelInferRequest* request,
                    inference::ModelInferResponse* response,
                    std::shared_ptr<Metrics> metrics,
                    prometheus::Summary* service_summary,
                    prometheus::Summary* model_summary,
                    std::shared_ptr<IServable> servable)
      : request_(request),
        response_(response),
        deadline_(rpc_context != nullptr ? rpc_context->deadline()
                                         : std::chrono::system_clock::time_point::max()),
        metrics_(std::move(metrics)),
        service_summary_(service_summary),
        model_summary_(model_summary),
        servable_(std::move(servable)),
        start_time_(absl::Now()),
        trace_enabled_(ServerTraceRecorder::Global().IsActive()),
        trace_start_us_(trace_enabled_ ? absl::ToUnixMicros(start_time_) : 0) {
    model_name_ = request_ != nullptr ? request_->model_name() : "";
  }

  void Start() {
    auto ctx = PredictContext::Acquire(request_, response_);
    ctx->SetDeadline(deadline_);
    if (cancelled_.load(std::memory_order_acquire)) {
      ctx->MarkCancelled();
    }
    predict_ctx_ = ctx;
    servable_->PredictAsync(ctx, [this, ctx](PredictStatus status) { OnComplete(ctx, std::move(status)); });
  }

  void OnCancel() override {
    cancelled_.store(true, std::memory_order_release);
    if (predict_ctx_ != nullptr) {
      predict_ctx_->MarkCancelled();
    }
  }

  void OnDone() override { delete this; }

 private:
  void OnComplete(const PredictContextPtr& ctx, PredictStatus status) {
    bool expected = false;
    if (!finished_.compare_exchange_strong(expected, true)) {
      return;
    }

    const absl::Time end_time = absl::Now();
    const double latency_us = absl::ToDoubleMicroseconds(end_time - start_time_);
    if (service_summary_ != nullptr) {
      service_summary_->Observe(latency_us);
    }
    if (model_summary_ != nullptr) {
      model_summary_->Observe(latency_us);
    }
    if (trace_enabled_) {
      const int64_t end_us = absl::ToUnixMicros(end_time);
      ServerTraceRecorder::Global().Record(
          "grpc.ModelInfer",
          "rpc",
          trace_start_us_,
          end_us - trace_start_us_,
          absl::StrCat("{\"model\":\"", model_name_, "\"}"));
    }

    if (!status.Ok()) {
      if (metrics_ != nullptr) {
        if (status.Code() == PredictStatus::DEADLINE_EXCEEDED) {
          metrics_->RecordShed(model_name_, "deadline_exceeded");
        } else if (status.Code() == PredictStatus::CANCELLED) {
          metrics_->RecordShed(model_name_, "cancelled");
        } else if (status.Code() == PredictStatus::QUEUE_FULL) {
          metrics_->RecordShed(model_name_, "queue_full");
        }
        metrics_->RecordRequest(model_name_, "ERROR");
      }
      Finish({ToGrpcCode(status.Code()), status.Message()});
      return;
    }

    if (VLOG_IS_ON(1)) {
      int64_t item_size = 0;
      std::vector<std::string> feature_names;
      feature_names.reserve(ctx->request_->inputs_size());
      for (const auto& entry : ctx->request_->inputs()) {
        if (entry.shape_size() > 0) {
          item_size = entry.shape(0);
        }
        feature_names.push_back(entry.name());
      }
      VLOG(1) << ctx->response_->model_name() << ":" << ctx->response_->model_version()
              << " (" << servable_->GetBackendName() << ")"
              << "; features:" << absl::StrJoin(feature_names, ",")
              << "; items:" << item_size
              << "; " << ctx->time_state_.ToString();
    }

    if (metrics_ != nullptr) {
      metrics_->RecordRequest(model_name_, "OK");
    }
    Finish(grpc::Status::OK);
  }

  const inference::ModelInferRequest* request_{nullptr};
  inference::ModelInferResponse* response_{nullptr};
  std::chrono::system_clock::time_point deadline_{std::chrono::system_clock::time_point::max()};
  std::shared_ptr<Metrics> metrics_;
  prometheus::Summary* service_summary_{nullptr};
  prometheus::Summary* model_summary_{nullptr};
  std::shared_ptr<IServable> servable_;
  PredictContextPtr predict_ctx_;
  std::string model_name_;
  absl::Time start_time_;
  bool trace_enabled_{false};
  int64_t trace_start_us_{0};
  std::atomic<bool> cancelled_{false};
  std::atomic<bool> finished_{false};
};

}  // namespace

grpc::ServerUnaryReactor* KServeImpl::ModelInfer(::grpc::CallbackServerContext* context,
                                                 const ::inference::ModelInferRequest* request,
                                                 ::inference::ModelInferResponse* response) {
  if (request == nullptr || response == nullptr) {
    auto* reactor = context->DefaultReactor();
    reactor->Finish({grpc::INTERNAL, "null request or response"});
    return reactor;
  }
  if (request->model_name().empty()) {
    auto* reactor = context->DefaultReactor();
    reactor->Finish({grpc::INVALID_ARGUMENT, "missing model_name"});
    return reactor;
  }
  if (context != nullptr && context->IsCancelled()) {
    if (metrics_ != nullptr) {
      metrics_->RecordShed(request->model_name(), "cancelled");
    }
    auto* reactor = context->DefaultReactor();
    reactor->Finish({grpc::CANCELLED, "request already cancelled"});
    return reactor;
  }
  if (model_manager_ == nullptr) {
    auto* reactor = context->DefaultReactor();
    reactor->Finish({grpc::UNAVAILABLE, "model manager not initialized"});
    return reactor;
  }

  auto servable = GetServableBySpec(model_manager_, *request);
  if (servable == nullptr) {
    if (metrics_ != nullptr) {
      metrics_->RecordRequest(request->model_name(), "NOT_FOUND");
    }
    auto* reactor = context->DefaultReactor();
    reactor->Finish({grpc::NOT_FOUND, absl::StrCat(request->model_name(), "'s servable not found")});
    return reactor;
  }

  prometheus::Summary* model_summary =
      metrics_ != nullptr ? metrics_->GetOrCreateModelSummary(request->model_name()) : nullptr;
  auto* reactor = new InferUnaryReactor(
      context, request, response, metrics_, service_metrics_, model_summary, std::move(servable));
  reactor->Start();
  return reactor;
}

}
