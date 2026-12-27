#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "data_type.pb.h"
#include "model/predict_status.h"

namespace inference {
class ModelInferRequest;
class ModelInferRequest_InferInputTensor;
class ModelSpec;
class FeatureSpec;
}

namespace torch::serving {

struct CompiledFeature {
  std::string name;
  inference::DataType dtype{inference::DT_INVALID};
  std::vector<int64_t> shape;  // per-item shape (without batch dim)
  bool has_dynamic_dim{false};
  int64_t fixed_element_count{1};  // valid when !has_dynamic_dim
  size_t element_byte_size{0};
};

struct CompiledModelSpec {
  std::vector<CompiledFeature> features;
  std::unordered_map<std::string, size_t> name_to_index;
  std::vector<CompiledFeature> outputs;
  std::unordered_map<std::string, size_t> output_name_to_index;

  static CompiledModelSpec Build(const inference::ModelSpec& model_spec);
};

class FeatureChecker {
 public:
  PredictStatus Check(const inference::ModelInferRequest& request,
                      const CompiledModelSpec& compiled_spec) const;

  PredictStatus Check(const inference::ModelInferRequest& request,
                      const inference::ModelSpec& model_spec) const;

  PredictStatus FeatureCheck(const inference::ModelInferRequest_InferInputTensor& tensor_proto,
                             const CompiledFeature& feature,
                             const std::string* raw_bytes) const;

  PredictStatus FeatureCheck(const inference::ModelInferRequest_InferInputTensor& tensor_proto,
                             const inference::FeatureSpec& feature) const;
};

}
