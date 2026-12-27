#include "adapter/tensor_packer.h"

#include <cstring>
#include <vector>

#include "common/fp16_utils.h"

namespace feature::adapter {
namespace {

inference::DataType ToProtoDataType(core::ScalarType dt) {
  return static_cast<inference::DataType>(static_cast<int>(dt));
}

template <typename T>
void AppendPodBytes(const std::vector<T>& values, std::string* out) {
  if (values.empty()) {
    return;
  }
  const size_t nbytes = values.size() * sizeof(T);
  const size_t old_size = out->size();
  out->resize(old_size + nbytes);
  std::memcpy(out->data() + old_size, values.data(), nbytes);
}

bool PackRawTensor(const core::FeatureTensor& tensor,
                   std::string* raw_out,
                   std::string* error) {
  raw_out->clear();
  switch (tensor.dtype) {
    case core::ScalarType::BOOL: {
      raw_out->resize(tensor.bool_data.size());
      for (size_t i = 0; i < tensor.bool_data.size(); ++i) {
        (*raw_out)[i] = tensor.bool_data[i] ? '\1' : '\0';
      }
      return true;
    }
    case core::ScalarType::INT32:
      AppendPodBytes(tensor.int32_data, raw_out);
      return true;
    case core::ScalarType::UINT32:
      AppendPodBytes(tensor.uint32_data, raw_out);
      return true;
    case core::ScalarType::INT64:
      AppendPodBytes(tensor.int64_data, raw_out);
      return true;
    case core::ScalarType::UINT64:
      AppendPodBytes(tensor.uint64_data, raw_out);
      return true;
    case core::ScalarType::FLOAT:
      AppendPodBytes(tensor.float_data, raw_out);
      return true;
    case core::ScalarType::DOUBLE:
      AppendPodBytes(tensor.double_data, raw_out);
      return true;
    case core::ScalarType::FP16: {
      std::vector<uint16_t> fp16_bits(tensor.float_data.size());
      for (size_t i = 0; i < tensor.float_data.size(); ++i) {
        fp16_bits[i] = common::FloatToFp16(tensor.float_data[i]);
      }
      AppendPodBytes(fp16_bits, raw_out);
      return true;
    }
    case core::ScalarType::BF16: {
      std::vector<uint16_t> bf16_bits(tensor.float_data.size());
      for (size_t i = 0; i < tensor.float_data.size(); ++i) {
        bf16_bits[i] = common::FloatToBf16(tensor.float_data[i]);
      }
      AppendPodBytes(bf16_bits, raw_out);
      return true;
    }
    case core::ScalarType::STRING:
    default:
      if (error != nullptr) {
        *error = "raw_input_contents does not support dtype " +
                 std::string(core::ScalarTypeName(tensor.dtype)) +
                 " for tensor '" + tensor.name + "'";
      }
      return false;
  }
}

bool PackTypedTensor(const core::FeatureTensor& tensor,
                     inference::ModelInferRequest::InferInputTensor* proto_tensor,
                     std::string* error) {
  auto* contents = proto_tensor->mutable_contents();
  switch (tensor.dtype) {
    case core::ScalarType::BOOL:
      for (bool v : tensor.bool_data) {
        contents->add_bool_contents(v);
      }
      return true;
    case core::ScalarType::INT32:
      contents->mutable_int_contents()->Reserve(
          static_cast<int>(tensor.int32_data.size()));
      for (int32_t v : tensor.int32_data) {
        contents->add_int_contents(v);
      }
      return true;
    case core::ScalarType::UINT32:
      contents->mutable_uint_contents()->Reserve(
          static_cast<int>(tensor.uint32_data.size()));
      for (uint32_t v : tensor.uint32_data) {
        contents->add_uint_contents(v);
      }
      return true;
    case core::ScalarType::INT64:
      contents->mutable_int64_contents()->Reserve(
          static_cast<int>(tensor.int64_data.size()));
      for (int64_t v : tensor.int64_data) {
        contents->add_int64_contents(v);
      }
      return true;
    case core::ScalarType::UINT64:
      contents->mutable_uint64_contents()->Reserve(
          static_cast<int>(tensor.uint64_data.size()));
      for (uint64_t v : tensor.uint64_data) {
        contents->add_uint64_contents(v);
      }
      return true;
    case core::ScalarType::FLOAT:
      contents->mutable_fp32_contents()->Reserve(
          static_cast<int>(tensor.float_data.size()));
      for (float v : tensor.float_data) {
        contents->add_fp32_contents(v);
      }
      return true;
    case core::ScalarType::DOUBLE:
      contents->mutable_fp64_contents()->Reserve(
          static_cast<int>(tensor.double_data.size()));
      for (double v : tensor.double_data) {
        contents->add_fp64_contents(v);
      }
      return true;
    case core::ScalarType::STRING:
      contents->mutable_bytes_contents()->Reserve(
          static_cast<int>(tensor.string_data.size()));
      for (const std::string& v : tensor.string_data) {
        contents->add_bytes_contents(v);
      }
      return true;
    case core::ScalarType::FP16:
    case core::ScalarType::BF16:
    default:
      if (error != nullptr) {
        *error = "typed InferTensorContents does not support dtype " +
                 std::string(core::ScalarTypeName(tensor.dtype)) +
                 " for tensor '" + tensor.name + "'";
      }
      return false;
  }
}

}  // namespace

bool PackToInferRequest(const core::CompiledModelPlan& plan,
                        const std::vector<core::FeatureTensor>& tensors,
                        const PackOptions& options,
                        inference::ModelInferRequest* infer_request,
                        std::string* error) {
  if (infer_request == nullptr) {
    if (error != nullptr) {
      *error = "infer_request pointer is null";
    }
    return false;
  }

  infer_request->Clear();
  infer_request->set_model_name(plan.model_name);
  if (!options.trace_id.empty()) {
    infer_request->set_id(options.trace_id);
  }

  if (options.has_explicit_version) {
    infer_request->set_model_version(options.model_version);
  } else if (!options.version_label.empty()) {
    infer_request->set_version_label(options.version_label);
  } else if (plan.model_version > 0) {
    infer_request->set_model_version(plan.model_version);
  } else if (!plan.version_label.empty()) {
    infer_request->set_version_label(plan.version_label);
  }

  for (const auto& out_name : plan.requested_outputs) {
    infer_request->add_outputs()->set_name(out_name);
  }

  // KServe V2 & infer_server's FeatureChecker require either ALL tensors in
  // raw_input_contents or ALL tensors in typed contents (never mixed).
  bool use_raw = options.force_raw_input_contents ||
                 plan.requires_raw_input_contents;
  if (!use_raw) {
    for (const auto& t : tensors) {
      if (t.dtype == core::ScalarType::FP16 ||
          t.dtype == core::ScalarType::BF16) {
        use_raw = true;
        break;
      }
    }
  }

  for (const auto& tensor : tensors) {
    auto* input = infer_request->add_inputs();
    input->set_name(tensor.name);
    input->set_datatype(ToProtoDataType(tensor.dtype));
    for (int64_t d : tensor.shape) {
      input->add_shape(d);
    }

    if (use_raw) {
      if (!PackRawTensor(tensor, infer_request->add_raw_input_contents(),
                         error)) {
        return false;
      }
    } else {
      if (!PackTypedTensor(tensor, input, error)) {
        return false;
      }
    }
  }

  return true;
}

}  // namespace feature::adapter
