#include "servable.h"

#include <absl/strings/numbers.h>
#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>
#include <glog/logging.h>

#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "model_spec.pb.h"
#include "profile/profiler.h"
#include "utils/pbtext.h"
#include "utils/stop_watch.h"

namespace torch::serving {

PredictStatus IServable::Check(const std::shared_ptr<PredictContext>& predict_context) const {
  ScopedTraceSpan span("feature.Check", "check");
  if (predict_context == nullptr || !predict_context->Check()) {
    LOG(WARNING) << "predict context nullptr";
    return {PredictStatus::NULLPTR, "predict context is null"};
  }

  predict_context->time_state_.before_check_us = StopWatch::NowMicros();
  auto status = checker_.Check(*predict_context->request_, GetCompiledSpec());
  predict_context->time_state_.after_check_us = StopWatch::NowMicros();
  return status;
}

PredictStatus IServable::Predict(const std::shared_ptr<PredictContext>& predict_context) {
  auto status = Check(predict_context);
  if (!status.Ok()) {
    return status;
  }
  return PredictWithoutCheck(predict_context);
}

void IServable::PredictAsync(const std::shared_ptr<PredictContext>& predict_context,
                             std::function<void(PredictStatus)> callback) {
  auto status = Predict(predict_context);
  if (callback != nullptr) {
    callback(std::move(status));
  }
}

bool IServable::ReadSpec(const std::string& model_dir, inference::ModelSpec* model_spec) {
  if (model_spec == nullptr) {
    return false;
  }
  boost::filesystem::path path(model_dir);
  auto spec_file = path / FEATURE_SPEC_FILE;

  if (!ReadPbText(spec_file.string(), model_spec)) {
    LOG(WARNING) << "parse " << spec_file.string() << " error";
    return false;
  }
  return true;
}

bool IServable::ReadVersion(const std::string& model_dir, ModelVersion* model_version) {
  if (model_version == nullptr) {
    return false;
  }
  boost::filesystem::path path(model_dir);
  return absl::SimpleAtoi(path.filename().string(), model_version);
}

bool IServable::Warmup(const std::string& model_dir, bool require_warmup) {
  boost::filesystem::path path(model_dir);
  auto warmup_file = path / WARMUP_FILE;
  boost::system::error_code ec;
  if (!boost::filesystem::exists(warmup_file, ec) || !boost::filesystem::is_regular_file(warmup_file, ec)) {
    if (require_warmup) {
      LOG(WARNING) << "required warmup file missing: " << warmup_file.string();
      return false;
    }
    LOG(INFO) << "warmup file not found, skipping warmup: " << warmup_file.string();
    return true;
  }

  inference::ModelInferRequest request;
  inference::ModelInferResponse response;
  if (!ReadPbBin(warmup_file.string(), &request)) {
    LOG(WARNING) << "read warmup file error: " << warmup_file.string();
    return false;
  }
  auto context = std::make_shared<PredictContext>(&request, &response);
  auto status = Predict(context);
  if (!status.Ok()) {
    LOG(WARNING) << "warmup error for " << model_dir << ": " << status.Message();
    return false;
  }
  return true;
}

}
