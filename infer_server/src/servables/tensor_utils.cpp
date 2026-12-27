#include "tensor_utils.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

#include <absl/strings/str_cat.h>
#include <glog/logging.h>

#include "kserve_predict_v2.pb.h"
#include "profile/profiler.h"
#include "utils/buffer_pool.h"

namespace torch::serving {
namespace {

const void* GetInputDataPtr(const inference::ModelInferRequest::InferInputTensor& proto,
                            const std::string* raw_bytes,
                            size_t* out_num_elements) {
  if (raw_bytes != nullptr) {
    const size_t elem_size = DataTypeByteSize(proto.datatype());
    *out_num_elements = elem_size > 0 ? (raw_bytes->size() / elem_size) : 0;
    return raw_bytes->data();
  }

  const auto& c = proto.contents();
  switch (proto.datatype()) {
    case inference::DT_BOOL:
      *out_num_elements = static_cast<size_t>(c.bool_contents_size());
      return c.bool_contents().data();
    case inference::DT_INT32:
      *out_num_elements = static_cast<size_t>(c.int_contents_size());
      return c.int_contents().data();
    case inference::DT_UINT32:
      *out_num_elements = static_cast<size_t>(c.uint_contents_size());
      return c.uint_contents().data();
    case inference::DT_INT64:
      *out_num_elements = static_cast<size_t>(c.int64_contents_size());
      return c.int64_contents().data();
    case inference::DT_UINT64:
      *out_num_elements = static_cast<size_t>(c.uint64_contents_size());
      return c.uint64_contents().data();
    case inference::DT_FLOAT:
      *out_num_elements = static_cast<size_t>(c.fp32_contents_size());
      return c.fp32_contents().data();
    case inference::DT_DOUBLE:
      *out_num_elements = static_cast<size_t>(c.fp64_contents_size());
      return c.fp64_contents().data();
    default:
      *out_num_elements = 0;
      return nullptr;
  }
}

void CopyIntoPaddedSlice(torch::Tensor dst_slice,
                         const torch::Tensor& src,
                         const std::vector<int64_t>& src_shape) {
  torch::Tensor target = dst_slice;
  for (size_t d = 0; d < src_shape.size(); ++d) {
    if (target.size(static_cast<int64_t>(d)) != src_shape[d]) {
      target = target.narrow(static_cast<int64_t>(d), 0, src_shape[d]);
    }
  }
  target.copy_(src);
}

template <typename T>
void CopyTensorSliceToRepeated(const T* src_ptr,
                               size_t num_elems,
                               google::protobuf::RepeatedField<T>* repeated) {
  if (num_elems == 0) {
    return;
  }
  repeated->Resize(static_cast<int>(num_elems), static_cast<T>(0));
  std::memcpy(repeated->mutable_data(), src_ptr, num_elems * sizeof(T));
}

bool PackTensorSlice(const torch::Tensor& cpu_contiguous_tensor,
                     const std::string& name,
                     int64_t batch_offset,
                     int64_t item_count,
                     const std::vector<int64_t>& slice_shape,
                     size_t num_elems,
                     bool use_raw_output,
                     inference::ModelInferResponse* response) {
  inference::DataType dtype = inference::DT_INVALID;
  const torch::ScalarType scalar_type = torch::typeMetaToScalarType(cpu_contiguous_tensor.dtype());
  if (!ScalarTypeToDataType(scalar_type, &dtype)) {
    return false;
  }
  const size_t elem_bytes = DataTypeByteSize(dtype);
  if (elem_bytes == 0) {
    return false;
  }

  auto* out_tensor = response->add_outputs();
  out_tensor->set_name(name);
  out_tensor->set_datatype(dtype);
  for (int64_t d : slice_shape) {
    out_tensor->add_shape(d);
  }

  int64_t elems_per_item = 1;
  for (size_t i = 1; i < slice_shape.size(); ++i) {
    elems_per_item *= slice_shape[i];
  }
  const size_t byte_offset = static_cast<size_t>(batch_offset * elems_per_item) * elem_bytes;
  const size_t byte_count = num_elems * elem_bytes;
  const auto* base_bytes = static_cast<const uint8_t*>(cpu_contiguous_tensor.data_ptr()) + byte_offset;

  if (use_raw_output) {
    std::string* raw_out = response->add_raw_output_contents();
    raw_out->resize(byte_count);
    if (byte_count > 0) {
      std::memcpy(raw_out->data(), base_bytes, byte_count);
    }
    return true;
  }

  auto* contents = out_tensor->mutable_contents();
  switch (scalar_type) {
    case torch::ScalarType::Bool: {
      static_assert(sizeof(bool) == 1, "bool must be 1 byte");
      CopyTensorSliceToRepeated<bool>(
          reinterpret_cast<const bool*>(base_bytes), num_elems, contents->mutable_bool_contents());
      return true;
    }
    case torch::ScalarType::Int: {
      CopyTensorSliceToRepeated<int32_t>(
          reinterpret_cast<const int32_t*>(base_bytes), num_elems, contents->mutable_int_contents());
      return true;
    }
    case torch::ScalarType::Long: {
      CopyTensorSliceToRepeated<int64_t>(
          reinterpret_cast<const int64_t*>(base_bytes), num_elems, contents->mutable_int64_contents());
      return true;
    }
    case torch::ScalarType::Float: {
      CopyTensorSliceToRepeated<float>(
          reinterpret_cast<const float*>(base_bytes), num_elems, contents->mutable_fp32_contents());
      return true;
    }
    case torch::ScalarType::Double: {
      CopyTensorSliceToRepeated<double>(
          reinterpret_cast<const double*>(base_bytes), num_elems, contents->mutable_fp64_contents());
      return true;
    }
    default:
      // FP16 / BF16 have no typed repeated field in KServe V2 proto.
      return false;
  }
}

}  // namespace

bool DataTypeToScalarType(inference::DataType dtype, torch::ScalarType* scalar_type) {
  if (scalar_type == nullptr) {
    return false;
  }
  switch (dtype) {
    case inference::DT_BOOL:
      *scalar_type = torch::ScalarType::Bool;
      return true;
    case inference::DT_INT32:
    case inference::DT_UINT32:
      *scalar_type = torch::ScalarType::Int;
      return true;
    case inference::DT_INT64:
    case inference::DT_UINT64:
      *scalar_type = torch::ScalarType::Long;
      return true;
    case inference::DT_FLOAT:
      *scalar_type = torch::ScalarType::Float;
      return true;
    case inference::DT_DOUBLE:
      *scalar_type = torch::ScalarType::Double;
      return true;
    case inference::DT_FP16:
      *scalar_type = torch::ScalarType::Half;
      return true;
    case inference::DT_BF16:
      *scalar_type = torch::ScalarType::BFloat16;
      return true;
    default:
      return false;
  }
}

bool ScalarTypeToDataType(torch::ScalarType scalar_type, inference::DataType* dtype) {
  if (dtype == nullptr) {
    return false;
  }
  switch (scalar_type) {
    case torch::ScalarType::Bool:
      *dtype = inference::DT_BOOL;
      return true;
    case torch::ScalarType::Int:
      *dtype = inference::DT_INT32;
      return true;
    case torch::ScalarType::Long:
      *dtype = inference::DT_INT64;
      return true;
    case torch::ScalarType::Float:
      *dtype = inference::DT_FLOAT;
      return true;
    case torch::ScalarType::Double:
      *dtype = inference::DT_DOUBLE;
      return true;
    case torch::ScalarType::Half:
      *dtype = inference::DT_FP16;
      return true;
    case torch::ScalarType::BFloat16:
      *dtype = inference::DT_BF16;
      return true;
    default:
      return false;
  }
}

size_t DataTypeByteSize(inference::DataType dtype) {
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

PredictStatus BuildSingleInputTensor(
    const inference::ModelInferRequest_InferInputTensor& proto,
    const std::string* raw_bytes,
    const torch::Device& device,
    torch::Tensor* out_tensor) {
  if (out_tensor == nullptr) {
    return {PredictStatus::NULLPTR, "out_tensor is null"};
  }
  torch::ScalarType scalar_type;
  if (!DataTypeToScalarType(proto.datatype(), &scalar_type)) {
    return {PredictStatus::FEATURE_TYPE_ERROR,
            absl::StrCat("feature [", proto.name(), "] unsupported dtype: ",
                         inference::DataType_Name(proto.datatype()))};
  }

  std::vector<int64_t> shape;
  shape.reserve(proto.shape_size());
  for (int i = 0; i < proto.shape_size(); ++i) {
    shape.push_back(proto.shape(i));
  }

  size_t num_elems = 0;
  const void* data_ptr = GetInputDataPtr(proto, raw_bytes, &num_elems);
  if (data_ptr == nullptr && num_elems > 0) {
    return {PredictStatus::FEATURE_TYPE_ERROR,
            absl::StrCat("feature [", proto.name(), "] missing data buffer")};
  }

  auto cpu_options = torch::TensorOptions().dtype(scalar_type).device(torch::kCPU);
  torch::Tensor cpu_tensor = torch::from_blob(const_cast<void*>(data_ptr), shape, cpu_options);
  if (device.is_cpu()) {
    *out_tensor = std::move(cpu_tensor);
  } else {
    *out_tensor = cpu_tensor.to(device, /*non_blocking=*/true);
  }
  return {PredictStatus::OK};
}

PredictStatus BuildBatchedInputTensors(
    const std::vector<PredictContextPtr>& contexts,
    const CompiledModelSpec& compiled_spec,
    const torch::Device& device,
    uint32_t padded_batch_size,
    bool pad_variable_length_inputs,
    std::vector<torch::Tensor>* out_tensors,
    std::vector<size_t>* out_item_sizes) {
  ScopedTraceSpan span("tensor.Pack", "tensor");
  if (out_tensors == nullptr || out_item_sizes == nullptr) {
    return {PredictStatus::NULLPTR, "output containers are null"};
  }
  if (contexts.empty()) {
    return {PredictStatus::INVALID_ARGUMENT, "empty context batch"};
  }

  const size_t num_features = compiled_spec.features.size();
  const size_t num_requests = contexts.size();

  out_tensors->clear();
  out_tensors->resize(num_features);
  out_item_sizes->clear();
  out_item_sizes->reserve(num_requests);

  // Map (request_index, feature_index) -> (tensor_proto*, raw_bytes*)
  std::vector<std::vector<std::pair<const inference::ModelInferRequest::InferInputTensor*, const std::string*>>>
      feature_inputs(num_features);
  for (size_t f = 0; f < num_features; ++f) {
    feature_inputs[f].resize(num_requests, {nullptr, nullptr});
  }

  size_t total_items = 0;
  for (size_t r = 0; r < num_requests; ++r) {
    const auto& ctx = contexts[r];
    if (ctx == nullptr || !ctx->Check()) {
      return {PredictStatus::NULLPTR, "null predict context in batch"};
    }
    const auto& req = *ctx->request_;
    const bool use_raw = req.raw_input_contents_size() > 0;
    size_t req_items = 0;
    for (int i = 0; i < req.inputs_size(); ++i) {
      const auto& input = req.inputs(i);
      auto it = compiled_spec.name_to_index.find(input.name());
      if (it == compiled_spec.name_to_index.end()) {
        return {PredictStatus::MISS_FEATURE, absl::StrCat("unknown feature: ", input.name())};
      }
      if (input.shape_size() == 0 || input.shape(0) <= 0) {
        return {PredictStatus::SHAPE_ERROR, absl::StrCat("invalid batch dim for feature: ", input.name())};
      }
      const std::string* raw_ptr = use_raw ? &req.raw_input_contents(i) : nullptr;
      feature_inputs[it->second][r] = {&input, raw_ptr};
      if (req_items == 0) {
        req_items = static_cast<size_t>(input.shape(0));
      } else if (req_items != static_cast<size_t>(input.shape(0))) {
        return {PredictStatus::ITEM_ERROR, "mismatched batch sizes across features"};
      }
    }
    out_item_sizes->push_back(req_items);
    total_items += req_items;
  }

  const int64_t target_batch = static_cast<int64_t>(
      std::max<size_t>(total_items, static_cast<size_t>(padded_batch_size)));
  const bool batch_padded = static_cast<size_t>(target_batch) > total_items;

  // Single-request unpadded fast path: zero-copy on CPU.
  if (num_requests == 1 && !batch_padded) {
    for (size_t f = 0; f < num_features; ++f) {
      const auto& entry = feature_inputs[f][0];
      if (entry.first == nullptr) {
        return {PredictStatus::MISS_FEATURE, absl::StrCat("miss feature: ", compiled_spec.features[f].name)};
      }
      auto status = BuildSingleInputTensor(*entry.first, entry.second, device, &(*out_tensors)[f]);
      if (!status.Ok()) {
        return status;
      }
    }
    return {PredictStatus::OK};
  }

  // Multi-request or padded batch path: allocate one contiguous tensor per feature.
  for (size_t f = 0; f < num_features; ++f) {
    const auto& spec = compiled_spec.features[f];
    torch::ScalarType scalar_type;
    if (!DataTypeToScalarType(spec.dtype, &scalar_type)) {
      return {PredictStatus::FEATURE_TYPE_ERROR,
              absl::StrCat("feature [", spec.name, "] unsupported dtype")};
    }
    const size_t elem_bytes = DataTypeByteSize(spec.dtype);
    const auto& first_proto = feature_inputs[f][0].first;
    if (first_proto == nullptr) {
      return {PredictStatus::MISS_FEATURE, absl::StrCat("miss feature: ", spec.name)};
    }

    const int rank = first_proto->shape_size();
    std::vector<int64_t> target_shape(rank);
    target_shape[0] = target_batch;
    for (int d = 1; d < rank; ++d) {
      target_shape[d] = first_proto->shape(d);
    }

    bool trailing_dim_mismatch = false;
    for (size_t r = 1; r < num_requests; ++r) {
      const auto* proto = feature_inputs[f][r].first;
      if (proto == nullptr) {
        return {PredictStatus::MISS_FEATURE, absl::StrCat("miss feature: ", spec.name)};
      }
      if (proto->shape_size() != rank) {
        return {PredictStatus::SHAPE_ERROR, absl::StrCat("rank mismatch in batch for ", spec.name)};
      }
      for (int d = 1; d < rank; ++d) {
        const int64_t dim_val = proto->shape(d);
        if (dim_val != target_shape[d]) {
          if (!pad_variable_length_inputs) {
            return {PredictStatus::SHAPE_ERROR,
                    absl::StrCat("variable length dim mismatch for ", spec.name,
                                 " (set pad_variable_length_inputs=true to pad)")};
          }
          trailing_dim_mismatch = true;
          target_shape[d] = std::max(target_shape[d], dim_val);
        }
      }
    }

    const bool needs_zero_init = batch_padded || trailing_dim_mismatch;
    const bool pin_memory = device.is_cuda();
    int64_t total_elems = 1;
    for (int64_t d : target_shape) {
      total_elems *= d;
    }
    const size_t total_bytes = static_cast<size_t>(total_elems) * elem_bytes;
    auto cpu_opts = torch::TensorOptions().dtype(scalar_type).device(torch::kCPU);
    auto host_buf = HostBufferPool::Global().Acquire(total_bytes, pin_memory);
    torch::Tensor cpu_batch;
    if (host_buf != nullptr) {
      if (needs_zero_init && total_bytes > 0) {
        std::memset(host_buf.get(), 0, total_bytes);
      }
      cpu_batch = torch::from_blob(
          host_buf.get(), target_shape, [host_buf](void*) mutable { host_buf.reset(); }, cpu_opts);
    } else {
      auto fallback_opts = cpu_opts.pinned_memory(pin_memory);
      cpu_batch = needs_zero_init ? torch::zeros(target_shape, fallback_opts)
                                  : torch::empty(target_shape, fallback_opts);
    }

    if (!trailing_dim_mismatch) {
      // Fast contiguous memcpy directly into the pre-allocated batch buffer.
      auto* dst_base = static_cast<uint8_t*>(cpu_batch.data_ptr());
      size_t byte_offset = 0;
      for (size_t r = 0; r < num_requests; ++r) {
        const auto& entry = feature_inputs[f][r];
        size_t num_elems = 0;
        const void* src_ptr = GetInputDataPtr(*entry.first, entry.second, &num_elems);
        const size_t bytes_to_copy = num_elems * elem_bytes;
        if (bytes_to_copy > 0 && src_ptr != nullptr) {
          std::memcpy(dst_base + byte_offset, src_ptr, bytes_to_copy);
        }
        byte_offset += bytes_to_copy;
      }
    } else {
      // Variable-length trailing dim copy with zero-padding.
      int64_t row_offset = 0;
      auto view_opts = torch::TensorOptions().dtype(scalar_type).device(torch::kCPU);
      for (size_t r = 0; r < num_requests; ++r) {
        const auto& entry = feature_inputs[f][r];
        std::vector<int64_t> src_shape(rank);
        for (int d = 0; d < rank; ++d) {
          src_shape[d] = entry.first->shape(d);
        }
        size_t num_elems = 0;
        const void* src_ptr = GetInputDataPtr(*entry.first, entry.second, &num_elems);
        if (num_elems > 0 && src_ptr != nullptr) {
          torch::Tensor src_tensor = torch::from_blob(const_cast<void*>(src_ptr), src_shape, view_opts);
          torch::Tensor dst_slice = cpu_batch.narrow(0, row_offset, src_shape[0]);
          CopyIntoPaddedSlice(dst_slice, src_tensor, src_shape);
        }
        row_offset += src_shape[0];
      }
    }

    if (device.is_cpu()) {
      (*out_tensors)[f] = std::move(cpu_batch);
    } else {
      (*out_tensors)[f] = cpu_batch.to(device, /*non_blocking=*/true);
    }
  }

  return {PredictStatus::OK};
}

PredictStatus UnpackBatchedOutputTensors(
    const std::vector<std::pair<std::string, torch::Tensor>>& named_outputs,
    const std::vector<PredictContextPtr>& contexts,
    const std::vector<size_t>& item_sizes,
    ModelVersion version) {
  ScopedTraceSpan span("tensor.Unpack", "tensor");
  if (contexts.size() != item_sizes.size()) {
    return {PredictStatus::INVALID_ARGUMENT, "contexts and item_sizes length mismatch"};
  }

  size_t total_items = 0;
  for (size_t sz : item_sizes) {
    total_items += sz;
  }

  // Initialize response headers once.
  for (const auto& ctx : contexts) {
    if (ctx == nullptr || !ctx->Check()) {
      return {PredictStatus::NULLPTR, "null predict context during unpack"};
    }
    ctx->response_->set_id(ctx->request_->id());
    ctx->response_->set_model_name(ctx->request_->model_name());
    ctx->response_->set_model_version(version);
  }

  for (const auto& [name, raw_tensor] : named_outputs) {
    if (!raw_tensor.defined()) {
      return {PredictStatus::RESULT_TYPE_ERROR, absl::StrCat("output tensor [", name, "] is undefined")};
    }

    torch::Tensor cpu_tensor = raw_tensor;
    if (!cpu_tensor.is_cpu()) {
      cpu_tensor = cpu_tensor.cpu();
    }
    if (!cpu_tensor.is_contiguous()) {
      cpu_tensor = cpu_tensor.contiguous();
    }

    if (cpu_tensor.dim() == 0 || static_cast<size_t>(cpu_tensor.size(0)) < total_items) {
      if (contexts.size() == 1 && cpu_tensor.dim() == 0) {
        // Scalar output for single unbatched request.
        std::vector<int64_t> shape;
        const bool use_raw = contexts[0]->UseRawOutput();
        if (!PackTensorSlice(cpu_tensor, name, 0, 1, shape, 1, use_raw, contexts[0]->response_)) {
          return {PredictStatus::RESULT_TYPE_ERROR,
                  absl::StrCat("output [", name, "] dtype not supported")};
        }
        continue;
      }
      return {PredictStatus::RESULT_SIZE_ERROR,
              absl::StrCat("output [", name, "] batch size too small: got ",
                           cpu_tensor.dim() > 0 ? cpu_tensor.size(0) : 0,
                           ", need at least ", total_items)};
    }

    std::vector<int64_t> base_shape;
    base_shape.reserve(cpu_tensor.dim());
    int64_t elems_per_item = 1;
    for (int64_t d = 0; d < cpu_tensor.dim(); ++d) {
      base_shape.push_back(cpu_tensor.size(d));
      if (d > 0) {
        elems_per_item *= cpu_tensor.size(d);
      }
    }

    int64_t batch_offset = 0;
    for (size_t r = 0; r < contexts.size(); ++r) {
      const int64_t count = static_cast<int64_t>(item_sizes[r]);
      base_shape[0] = count;
      const size_t slice_elems = static_cast<size_t>(count * elems_per_item);
      const bool use_raw = contexts[r]->UseRawOutput();
      if (!PackTensorSlice(cpu_tensor, name, batch_offset, count, base_shape, slice_elems,
                           use_raw, contexts[r]->response_)) {
        return {PredictStatus::RESULT_TYPE_ERROR,
                absl::StrCat("output [", name, "] dtype not supported")};
      }
      batch_offset += count;
    }
  }

  return {PredictStatus::OK};
}

}
