#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "model/predict_status.h"

namespace inference {
class ModelInferRequest;
class ModelInferResponse;
}

namespace torch::serving {

struct TimeState {
  int64_t start_us{0};
  int64_t before_check_us{0};
  int64_t after_check_us{0};
  int64_t before_queue_us{0};
  int64_t after_queue_us{0};
  int64_t before_pack_us{0};
  int64_t before_predict_us{0};
  int64_t before_unpack_us{0};
  int64_t after_unpack_us{0};

  void Reset();
  std::string ToString() const;
};

class PredictContext {
 public:
  PredictContext() = default;
  PredictContext(const inference::ModelInferRequest* request, inference::ModelInferResponse* response);

  static std::shared_ptr<PredictContext> Acquire(const inference::ModelInferRequest* request,
                                                 inference::ModelInferResponse* response);

  void Init(const inference::ModelInferRequest* request, inference::ModelInferResponse* response);
  void Reset();
  bool Check() const;
  bool UseRawOutput() const;

  void SetDeadline(std::chrono::system_clock::time_point deadline);
  bool HasDeadline() const { return has_deadline_; }
  std::chrono::system_clock::time_point Deadline() const { return deadline_; }

  void MarkCancelled();
  bool IsCancelled() const { return cancelled_.load(std::memory_order_acquire); }
  bool IsExpired() const;
  PredictStatus CheckCancelledOrExpired() const;

  const inference::ModelInferRequest* request_{nullptr};
  inference::ModelInferResponse* response_{nullptr};
  TimeState time_state_;

 private:
  std::chrono::system_clock::time_point deadline_{};
  bool has_deadline_{false};
  std::atomic<bool> cancelled_{false};
};

using PredictContextPtr = std::shared_ptr<PredictContext>;

}
