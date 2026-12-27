#pragma once

#include <cstdint>
#include <memory>
#include <string>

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

  std::string ToString() const;
};

class PredictContext {
 public:
  PredictContext(const inference::ModelInferRequest* request, inference::ModelInferResponse* response);
  bool Check() const;
  bool UseRawOutput() const;

  const inference::ModelInferRequest* request_;
  inference::ModelInferResponse* response_;
  TimeState time_state_;
};

using PredictContextPtr = std::shared_ptr<PredictContext>;

}
