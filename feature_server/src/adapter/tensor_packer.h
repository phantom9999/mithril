#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/extraction_engine.h"
#include "proto/kserve_predict_v2.pb.h"

namespace feature::adapter {

struct PackOptions {
  std::string trace_id;
  bool has_explicit_version = false;
  uint64_t model_version = 0;
  std::string version_label;
  bool force_raw_input_contents = false;
};

bool PackToInferRequest(const core::CompiledModelPlan& plan,
                        const std::vector<core::FeatureTensor>& tensors,
                        const PackOptions& options,
                        inference::ModelInferRequest* infer_request,
                        std::string* error);

}  // namespace feature::adapter
