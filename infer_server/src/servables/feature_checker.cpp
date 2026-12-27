#include "feature_checker.h"

#include <limits>
#include <vector>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>

#include "kserve_predict_v2.pb.h"
#include "model_spec.pb.h"

namespace torch::serving {
namespace {

size_t GetDataTypeByteSize(inference::DataType dtype) {
  switch (dtype) {
    case inference::DT_BOOL: return sizeof(bool);
    case inference::DT_INT32: return sizeof(int32_t);
    case inference::DT_UINT32: return sizeof(uint32_t);
    case inference::DT_INT64: return sizeof(int64_t);
    case inference::DT_UINT64: return sizeof(uint64_t);
    case inference::DT_FLOAT: return sizeof(float);
    case inference::DT_DOUBLE: return sizeof(double);
    case inference::DT_FP16: return 2;
    case inference::DT_BF16: return 2;
    default: return 0;
  }
}

bool SafeMul(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) {
    return false;
  }
  if (a == 0 || b == 0) {
    *out = 0;
    return true;
  }
  if (a > std::numeric_limits<int64_t>::max() / b) {
    return false;
  }
  *out = a * b;
  return true;
}

CompiledFeature CompileSingleFeature(const inference::FeatureSpec& spec) {
  CompiledFeature compiled;
  compiled.name = spec.name();
  compiled.dtype = spec.dtype();
  compiled.element_byte_size = GetDataTypeByteSize(spec.dtype());
  compiled.shape.reserve(spec.shape_size());
  int64_t prod = 1;
  for (int i = 0; i < spec.shape_size(); ++i) {
    const int64_t dim = spec.shape(i);
    compiled.shape.push_back(dim);
    if (dim < 0) {
      compiled.has_dynamic_dim = true;
    } else if (!compiled.has_dynamic_dim) {
      if (!SafeMul(prod, dim, &prod)) {
        prod = -1;
        compiled.has_dynamic_dim = true;
      }
    }
  }
  compiled.fixed_element_count = compiled.has_dynamic_dim ? -1 : prod;
  return compiled;
}

int64_t GetTypedContentsSize(const inference::ModelInferRequest::InferInputTensor& tensor_proto) {
  const auto& contents = tensor_proto.contents();
  switch (tensor_proto.datatype()) {
    case inference::DT_BOOL:
      return contents.bool_contents_size();
    case inference::DT_FLOAT:
      return contents.fp32_contents_size();
    case inference::DT_DOUBLE:
      return contents.fp64_contents_size();
    case inference::DT_INT32:
      return contents.int_contents_size();
    case inference::DT_UINT32:
      return contents.uint_contents_size();
    case inference::DT_INT64:
      return contents.int64_contents_size();
    case inference::DT_UINT64:
      return contents.uint64_contents_size();
    default:
      return -1;
  }
}

}  // namespace

CompiledModelSpec CompiledModelSpec::Build(const inference::ModelSpec& model_spec) {
  CompiledModelSpec compiled;
  compiled.features.reserve(model_spec.feature_specs_size());
  compiled.name_to_index.reserve(model_spec.feature_specs_size());
  for (int i = 0; i < model_spec.feature_specs_size(); ++i) {
    auto feature = CompileSingleFeature(model_spec.feature_specs(i));
    compiled.name_to_index[feature.name] = compiled.features.size();
    compiled.features.push_back(std::move(feature));
  }

  compiled.outputs.reserve(model_spec.output_specs_size());
  compiled.output_name_to_index.reserve(model_spec.output_specs_size());
  for (int i = 0; i < model_spec.output_specs_size(); ++i) {
    auto output = CompileSingleFeature(model_spec.output_specs(i));
    compiled.output_name_to_index[output.name] = compiled.outputs.size();
    compiled.outputs.push_back(std::move(output));
  }
  return compiled;
}

PredictStatus FeatureChecker::Check(const inference::ModelInferRequest& request,
                                    const CompiledModelSpec& compiled_spec) const {
  const size_t expected_count = compiled_spec.features.size();
  if (static_cast<size_t>(request.inputs_size()) != expected_count) {
    return {PredictStatus::FEATURE_SIZE_ERROR,
            absl::StrCat("input:", request.inputs_size(), " and expect:", expected_count)};
  }

  const bool use_raw = request.raw_input_contents_size() > 0;
  if (use_raw && request.raw_input_contents_size() != request.inputs_size()) {
    return {PredictStatus::INVALID_ARGUMENT,
            absl::StrCat("raw_input_contents size:", request.raw_input_contents_size(),
                         " does not match inputs size:", request.inputs_size())};
  }

  uint64_t seen_mask = 0;
  std::vector<bool> seen_vec;
  const bool use_mask = expected_count <= 64;
  if (!use_mask) {
    seen_vec.assign(expected_count, false);
  }

  int64_t item_size = -1;
  for (int i = 0; i < request.inputs_size(); ++i) {
    const auto& tensor_proto = request.inputs(i);
    auto it = compiled_spec.name_to_index.find(tensor_proto.name());
    if (it == compiled_spec.name_to_index.end()) {
      return {PredictStatus::MISS_FEATURE, absl::StrCat("unknown input feature: ", tensor_proto.name())};
    }

    const size_t idx = it->second;
    if (use_mask) {
      const uint64_t bit = uint64_t{1} << idx;
      if ((seen_mask & bit) != 0) {
        return {PredictStatus::INVALID_ARGUMENT, absl::StrCat("duplicate input feature: ", tensor_proto.name())};
      }
      seen_mask |= bit;
    } else {
      if (seen_vec[idx]) {
        return {PredictStatus::INVALID_ARGUMENT, absl::StrCat("duplicate input feature: ", tensor_proto.name())};
      }
      seen_vec[idx] = true;
    }

    const std::string* raw_ptr = use_raw ? &request.raw_input_contents(i) : nullptr;
    auto status = FeatureCheck(tensor_proto, compiled_spec.features[idx], raw_ptr);
    if (!status.Ok()) {
      return status;
    }

    if (item_size == -1) {
      item_size = tensor_proto.shape(0);
    } else if (item_size != tensor_proto.shape(0)) {
      return {PredictStatus::ITEM_ERROR,
              absl::StrCat("batch size mismatch for ", tensor_proto.name(),
                           ": got ", tensor_proto.shape(0), ", expected ", item_size)};
    }
  }

  if (item_size == 0) {
    return {PredictStatus::ITEM_ERROR, "empty batch"};
  }

  return {PredictStatus::OK};
}

PredictStatus FeatureChecker::Check(const inference::ModelInferRequest& request,
                                    const inference::ModelSpec& model_spec) const {
  return Check(request, CompiledModelSpec::Build(model_spec));
}

PredictStatus FeatureChecker::FeatureCheck(const inference::ModelInferRequest_InferInputTensor& tensor_proto,
                                           const CompiledFeature& feature,
                                           const std::string* raw_bytes) const {
  if (tensor_proto.datatype() != feature.dtype) {
    return {PredictStatus::FEATURE_TYPE_ERROR,
            absl::StrCat(feature.name, " input:", inference::DataType_Name(tensor_proto.datatype()),
                         " and expect:", inference::DataType_Name(feature.dtype))};
  }

  if (feature.element_byte_size == 0) {
    return {PredictStatus::FEATURE_TYPE_ERROR,
            absl::StrCat(feature.name, " unsupported dtype:", inference::DataType_Name(feature.dtype))};
  }

  if (tensor_proto.shape_size() != static_cast<int>(feature.shape.size()) + 1) {
    return {PredictStatus::SHAPE_ERROR,
            absl::StrCat(feature.name, " rank:", tensor_proto.shape_size(),
                         " and expect:", feature.shape.size() + 1)};
  }

  const int64_t batch_dim = tensor_proto.shape(0);
  if (batch_dim <= 0) {
    return {PredictStatus::SHAPE_ERROR,
            absl::StrCat(feature.name, " invalid batch dim:", batch_dim)};
  }

  int64_t expect_size = batch_dim;
  for (size_t i = 0; i < feature.shape.size(); ++i) {
    const int64_t input_dim = tensor_proto.shape(static_cast<int>(i) + 1);
    const int64_t spec_dim = feature.shape[i];
    if (spec_dim < 0) {
      if (input_dim <= 0) {
        return {PredictStatus::SHAPE_ERROR,
                absl::StrCat(feature.name, " invalid dynamic dim[", i + 1, "]:", input_dim)};
      }
    } else if (input_dim != spec_dim) {
      return {PredictStatus::SHAPE_ERROR,
              absl::StrCat(feature.name, " dim[", i + 1, "] input:", input_dim,
                           " and expect:", spec_dim)};
    }
    if (!SafeMul(expect_size, input_dim, &expect_size)) {
      return {PredictStatus::SHAPE_ERROR, absl::StrCat(feature.name, " element count overflow")};
    }
  }

  if (raw_bytes != nullptr) {
    const size_t expected_bytes = static_cast<size_t>(expect_size) * feature.element_byte_size;
    if (feature.element_byte_size > 0 &&
        static_cast<uint64_t>(expect_size) > std::numeric_limits<size_t>::max() / feature.element_byte_size) {
      return {PredictStatus::SHAPE_ERROR, absl::StrCat(feature.name, " byte size overflow")};
    }
    if (raw_bytes->size() != expected_bytes) {
      return {PredictStatus::SHAPE_ERROR,
              absl::StrCat(feature.name, " raw bytes:", raw_bytes->size(),
                           " and expect:", expected_bytes)};
    }
    return {PredictStatus::OK};
  }

  if (tensor_proto.datatype() == inference::DT_FP16 || tensor_proto.datatype() == inference::DT_BF16) {
    return {PredictStatus::FEATURE_TYPE_ERROR,
            absl::StrCat(feature.name, " FP16/BF16 must be sent via raw_input_contents")};
  }

  const int64_t input_size = GetTypedContentsSize(tensor_proto);
  if (input_size < 0) {
    return {PredictStatus::FEATURE_TYPE_ERROR,
            absl::StrCat(feature.name, " unsupported contents dtype:",
                         inference::DataType_Name(tensor_proto.datatype()))};
  }
  if (input_size != expect_size) {
    return {PredictStatus::SHAPE_ERROR,
            absl::StrCat(feature.name, " input:", input_size, " and expect:", expect_size)};
  }
  return {PredictStatus::OK};
}

PredictStatus FeatureChecker::FeatureCheck(const inference::ModelInferRequest_InferInputTensor& tensor_proto,
                                           const inference::FeatureSpec& feature) const {
  return FeatureCheck(tensor_proto, CompileSingleFeature(feature), nullptr);
}

}
