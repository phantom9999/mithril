#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/feature_types.h"
#include "core/operator_base.h"

namespace feature::core {

struct TensorSchemaInfo {
  std::string name;
  ScalarType dtype = ScalarType::INVALID;
  // First dimension is -1 (dynamic batch size).
  std::vector<int64_t> shape;
};

struct CompiledFeatureNode {
  FeatureSpec spec;
  std::unique_ptr<FeatureOperator> op;
  int64_t output_width = 0;
  bool consumed_by_group = false;
};

struct CompiledTensorGroup {
  std::string name;
  std::vector<std::string> member_names;
  std::vector<size_t> member_node_indices;
  std::vector<int64_t> member_widths;
  int64_t total_width = 0;
  ScalarType output_dtype = ScalarType::FLOAT;
};

struct CompiledModelPlan {
  std::string model_name;
  uint64_t model_version = 0;
  std::string version_label;
  std::string item_namespace;
  std::string user_namespace;
  MissingItemPolicy missing_item_policy = MissingItemPolicy::FILL_DEFAULT;
  bool use_raw_input_contents = false;
  bool requires_raw_input_contents = false;  // true if any output is FP16/BF16
  std::vector<std::string> requested_outputs;

  // Derived minimal raw feature sets to fetch from material_server / request.
  std::vector<std::string> required_item_features;
  std::vector<std::string> required_user_features;
  std::vector<std::string> required_context_features;

  // Topologically sorted feature operator nodes.
  std::vector<CompiledFeatureNode> nodes;
  std::unordered_map<std::string, size_t> node_index_by_name;

  // Tensor group concatenations.
  std::vector<CompiledTensorGroup> tensor_groups;

  // Precomputed output schema (matches ModelInferRequest inputs order).
  std::vector<TensorSchemaInfo> output_schemas;
};

class ExtractionEngine {
 public:
  static bool CompileModel(const ModelPlanSpec& spec,
                           std::shared_ptr<CompiledModelPlan>* out,
                           std::string* error);

  static bool Extract(
      const CompiledModelPlan& plan,
      const std::vector<const EntityRecord*>& item_records,
      const EntityRecord* user_record,
      const std::unordered_map<std::string, RawValue>* context_features,
      std::vector<FeatureTensor>* outputs,
      std::string* error);
};

}  // namespace feature::core
