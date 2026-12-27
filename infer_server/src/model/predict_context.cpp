#include "predict_context.h"

#include <absl/strings/str_format.h>
#include <absl/time/clock.h>

#include "kserve_predict_v2.pb.h"
#include "utils/object_pool.h"

namespace torch::serving {
namespace {

ObjectPool<PredictContext>& GetContextPool() {
  static ObjectPool<PredictContext> pool(2048);
  return pool;
}

}  // namespace

void TimeState::Reset() {
  start_us = 0;
  before_check_us = 0;
  after_check_us = 0;
  before_queue_us = 0;
  after_queue_us = 0;
  before_pack_us = 0;
  before_predict_us = 0;
  before_unpack_us = 0;
  after_unpack_us = 0;
}

PredictContext::PredictContext(const inference::ModelInferRequest* request, inference::ModelInferResponse* response) {
  Init(request, response);
}

std::shared_ptr<PredictContext> PredictContext::Acquire(const inference::ModelInferRequest* request,
                                                        inference::ModelInferResponse* response) {
  auto ctx = GetContextPool().Acquire();
  ctx->Init(request, response);
  return ctx;
}

void PredictContext::Init(const inference::ModelInferRequest* request, inference::ModelInferResponse* response) {
  request_ = request;
  response_ = response;
  time_state_.Reset();
  time_state_.start_us = absl::ToUnixMicros(absl::Now());
  deadline_ = {};
  has_deadline_ = false;
  cancelled_.store(false, std::memory_order_release);
}

void PredictContext::Reset() {
  request_ = nullptr;
  response_ = nullptr;
  time_state_.Reset();
  deadline_ = {};
  has_deadline_ = false;
  cancelled_.store(false, std::memory_order_release);
}

bool PredictContext::Check() const {
  return request_ != nullptr && response_ != nullptr;
}

bool PredictContext::UseRawOutput() const {
  if (request_ == nullptr) {
    return false;
  }
  auto it = request_->parameters().find("raw_output");
  if (it != request_->parameters().end() &&
      it->second.parameter_choice_case() == inference::InferParameter::kBoolParam) {
    return it->second.bool_param();
  }
  return request_->raw_input_contents_size() > 0;
}

void PredictContext::SetDeadline(std::chrono::system_clock::time_point deadline) {
  if (deadline != std::chrono::system_clock::time_point::max()) {
    deadline_ = deadline;
    has_deadline_ = true;
  }
}

void PredictContext::MarkCancelled() {
  cancelled_.store(true, std::memory_order_release);
}

bool PredictContext::IsExpired() const {
  if (!has_deadline_) {
    return false;
  }
  return std::chrono::system_clock::now() >= deadline_;
}

PredictStatus PredictContext::CheckCancelledOrExpired() const {
  if (IsCancelled()) {
    return {PredictStatus::CANCELLED, "request cancelled by client"};
  }
  if (IsExpired()) {
    return {PredictStatus::DEADLINE_EXCEEDED, "request deadline exceeded before execution"};
  }
  return {PredictStatus::OK};
}

std::string TimeState::ToString() const {
  if (start_us == 0 || after_unpack_us == 0) {
    return "miss time state";
  }
  const int64_t total_us = after_unpack_us - start_us;
  const int64_t check_us = (after_check_us >= before_check_us) ? (after_check_us - before_check_us) : 0;
  const int64_t queue_us =
      (before_queue_us > 0 && after_queue_us >= before_queue_us) ? (after_queue_us - before_queue_us) : 0;
  const int64_t pack_us = (before_predict_us >= before_pack_us) ? (before_predict_us - before_pack_us) : 0;
  const int64_t predict_us = (before_unpack_us >= before_predict_us) ? (before_unpack_us - before_predict_us) : 0;
  const int64_t unpack_us = (after_unpack_us >= before_unpack_us) ? (after_unpack_us - before_unpack_us) : 0;
  return absl::StrFormat("all:%lldus; queue:%lldus; check:%lldus; pack:%lldus; predict:%lldus; unpack:%lldus",
                         static_cast<long long>(total_us),
                         static_cast<long long>(queue_us),
                         static_cast<long long>(check_us),
                         static_cast<long long>(pack_us),
                         static_cast<long long>(predict_us),
                         static_cast<long long>(unpack_us));
}

}
