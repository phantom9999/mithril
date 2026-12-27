#include "torch_servable.h"

#include <utility>
#include <vector>

#include <absl/strings/str_cat.h>
#include <boost/filesystem.hpp>
#include <glog/logging.h>
#include <torch/script.h>
#include <torch/torch.h>

#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "model_spec.pb.h"
#include "profile/profiler.h"
#include "servables/cuda_execution_context.h"
#include "servables/custom_op_registry.h"
#include "servables/tensor_utils.h"
#include "utils/stop_watch.h"

#ifdef ENABLE_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

namespace torch::serving {
namespace {

const std::string& EmptyString() {
  static const std::string kEmpty;
  return kEmpty;
}

const inference::ModelSpec& EmptySpec() {
  static const inference::ModelSpec kEmpty;
  return kEmpty;
}

const CompiledModelSpec& EmptyCompiledSpec() {
  static const CompiledModelSpec kEmpty;
  return kEmpty;
}

bool DetectDictInput(const torch::jit::script::Module& module) {
  try {
    auto method = module.get_method("forward");
    const auto& args = method.function().getSchema().arguments();
    // arguments[0] is 'self'
    if (args.size() == 2 && args[1].type()->kind() == c10::TypeKind::DictType) {
      return true;
    }
    return false;
  } catch (const c10::Error& e) {
    LOG(WARNING) << "failed to inspect TorchScript forward schema, defaulting to dict input: " << e.msg();
    return true;
  }
}

PredictStatus ExtractNamedOutputs(const torch::IValue& result,
                                  const inference::ModelSpec& spec,
                                  std::vector<std::pair<std::string, torch::Tensor>>* named_outputs) {
  named_outputs->clear();
  if (result.isGenericDict()) {
    for (const auto& entry : result.toGenericDict()) {
      const auto& key = entry.key();
      const auto& value = entry.value();
      if (!key.isString() || !value.isTensor()) {
        LOG(WARNING) << "ignoring non-(string, tensor) entry in dict output";
        continue;
      }
      named_outputs->emplace_back(key.toStringRef(), value.toTensor());
    }
    if (named_outputs->empty()) {
      return {PredictStatus::RESULT_TYPE_ERROR, "model dict output contained no tensor values"};
    }
    return {PredictStatus::OK};
  }

  auto output_name_for = [&spec](size_t idx) -> std::string {
    if (idx < static_cast<size_t>(spec.output_specs_size()) && !spec.output_specs(static_cast<int>(idx)).name().empty()) {
      return spec.output_specs(static_cast<int>(idx)).name();
    }
    return absl::StrCat("output_", idx);
  };

  if (result.isTensor()) {
    named_outputs->emplace_back(output_name_for(0), result.toTensor());
    return {PredictStatus::OK};
  }
  if (result.isTuple()) {
    const auto& elems = result.toTupleRef().elements();
    named_outputs->reserve(elems.size());
    for (size_t i = 0; i < elems.size(); ++i) {
      if (!elems[i].isTensor()) {
        return {PredictStatus::RESULT_TYPE_ERROR,
                absl::StrCat("tuple output element ", i, " is not a tensor")};
      }
      named_outputs->emplace_back(output_name_for(i), elems[i].toTensor());
    }
    return {PredictStatus::OK};
  }
  if (result.isTensorList()) {
    const auto tensors = result.toTensorVector();
    named_outputs->reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      named_outputs->emplace_back(output_name_for(i), tensors[i]);
    }
    return {PredictStatus::OK};
  }

  return {PredictStatus::RESULT_TYPE_ERROR, "unsupported TorchScript output type"};
}

}  // namespace

struct TorchServable::TorchModule {
  torch::jit::script::Module a_module;
  inference::ModelSpec spec;
  CompiledModelSpec compiled_spec;
  ModelVersion version{0};
  std::string label;
  torch::Device device{torch::kCPU};
  bool use_dict_input{true};
  std::unique_ptr<CudaStreamPool> stream_pool;
  std::unique_ptr<CudaGraphCache> graph_cache;
};

TorchServable::TorchServable(TorchRuntimeOptions options) : options_(std::move(options)) {}

bool TorchServable::Init(const std::string& path) {
  StopWatch stop_watch;
  auto torch_model = std::make_shared<TorchModule>();
  boost::filesystem::path model_dir(path);

  if (!ReadVersion(path, &torch_model->version)) {
    LOG(WARNING) << "invalid model version directory: " << path;
    return false;
  }
  if (!ReadSpec(path, &torch_model->spec)) {
    return false;
  }
  torch_model->compiled_spec = CompiledModelSpec::Build(torch_model->spec);
  torch_model->label = torch_model->spec.label();

  if (options_.use_cuda && torch::cuda::is_available()) {
    torch_model->device = torch::Device(torch::kCUDA, static_cast<torch::DeviceIndex>(options_.device_index));
    torch_model->stream_pool = std::make_unique<CudaStreamPool>(
        static_cast<c10::DeviceIndex>(options_.device_index), options_.cuda_stream_pool_size);
    if (options_.enable_cuda_graph) {
      CudaGraphEventCallback ev_cb;
      if (options_.cuda_graph_event_cb) {
        const std::string model_name = options_.model_name;
        auto cb = options_.cuda_graph_event_cb;
        ev_cb = [model_name, cb](const std::string& ev) { cb(model_name, ev); };
      }
      torch_model->graph_cache = std::make_unique<CudaGraphCache>(
          static_cast<c10::DeviceIndex>(options_.device_index),
          options_.cuda_graph_warmup_iters,
          options_.cuda_graph_pool_size,
          std::move(ev_cb));
    }
  } else {
    if (options_.use_cuda) {
      LOG(WARNING) << "CUDA requested for " << path << " but CUDA is unavailable; falling back to CPU";
    }
    torch_model->device = torch::Device(torch::kCPU);
  }

  if (!options_.custom_op_libs.empty()) {
    std::string op_err;
    if (!CustomOpRegistry::Global().LoadLibraries(options_.custom_op_libs, &op_err)) {
      LOG(WARNING) << "failed loading custom op libs for TorchScript model " << path << ": " << op_err;
      return false;
    }
  }

  auto model_file = model_dir / TORCHSCRIPT_MODEL_FILE;
  c10::InferenceMode inference_mode(true);
  try {
    auto loaded_module = torch::jit::load(model_file.string(), torch_model->device);
    loaded_module.eval();

    if (options_.optimize_for_inference) {
      try {
        loaded_module = torch::jit::optimize_for_inference(loaded_module);
      } catch (const c10::Error& e) {
        LOG(WARNING) << "optimize_for_inference failed for " << model_file.string()
                     << ", using unoptimized eval module: " << e.msg();
      }
    }

    switch (torch_model->spec.input_format()) {
      case inference::INPUT_FORMAT_DICT:
        torch_model->use_dict_input = true;
        break;
      case inference::INPUT_FORMAT_TENSOR_LIST:
        torch_model->use_dict_input = false;
        break;
      case inference::INPUT_FORMAT_AUTO:
      default:
        torch_model->use_dict_input = DetectDictInput(loaded_module);
        break;
    }

    torch_model->a_module = std::move(loaded_module);
  } catch (const c10::Error& e) {
    LOG(WARNING) << "load TorchScript model " << model_file.string() << " error: " << e.msg();
    return false;
  }

  // Tentatively publish module for Warmup(), revert if warmup fails.
  torch_module_ = torch_model;
  if (!Warmup(path, options_.require_warmup)) {
    torch_module_.reset();
    return false;
  }

  // Eagerly pre-capture CUDA Graphs for allowed_batch_sizes to eliminate first-request latency spikes.
  if (torch_model->graph_cache != nullptr &&
      torch_model->device.is_cuda() &&
      options_.pre_capture_cuda_graphs &&
      !options_.pre_capture_batch_sizes.empty()) {
    auto pre_fn = [&torch_model](const std::vector<torch::Tensor>& static_inputs,
                                 void* /*stream_handle*/,
                                 std::vector<torch::Tensor>* out_tensors) -> bool {
      std::vector<torch::jit::IValue> ivals;
      if (torch_model->use_dict_input) {
        torch::Dict<std::string, torch::Tensor> dict;
        dict.reserve(static_inputs.size());
        for (size_t i = 0; i < static_inputs.size(); ++i) {
          dict.insert(torch_model->compiled_spec.features[i].name, static_inputs[i]);
        }
        ivals.emplace_back(std::move(dict));
      } else {
        ivals.reserve(static_inputs.size());
        for (const auto& t : static_inputs) {
          ivals.emplace_back(t);
        }
      }
      try {
        c10::InferenceMode im(true);
        torch::IValue iv = torch_model->a_module.forward(ivals);
        std::vector<std::pair<std::string, torch::Tensor>> pairs;
        if (!ExtractNamedOutputs(iv, torch_model->spec, &pairs).Ok()) {
          return false;
        }
        out_tensors->clear();
        out_tensors->reserve(pairs.size());
        for (auto& kv : pairs) {
          out_tensors->push_back(std::move(kv.second));
        }
        return true;
      } catch (const std::exception& e) {
        LOG(WARNING) << "TorchScript pre-capture error: " << e.what();
        return false;
      }
    };
    const size_t captured = torch_model->graph_cache->PreCaptureBatchSizes(
        options_.pre_capture_batch_sizes, torch_model->compiled_spec, pre_fn);
    LOG(INFO) << "TorchScript pre-captured " << captured << " CUDA Graph batch tiers for " << path;
  }

  LOG(INFO) << "loaded TorchScript model path:" << path
            << "; version:" << torch_module_->version
            << "; device:" << torch_module_->device.str()
            << "; dict_input:" << torch_module_->use_dict_input
            << "; label:" << torch_module_->label
            << "; spec:" << torch_module_->spec.ShortDebugString()
            << "; cost:" << stop_watch.Elapsed() << "us";
  return true;
}

const std::string& TorchServable::GetLabel() const {
  if (torch_module_ == nullptr) {
    return EmptyString();
  }
  return torch_module_->label;
}

const inference::ModelSpec& TorchServable::GetSpec() const {
  if (torch_module_ == nullptr) {
    return EmptySpec();
  }
  return torch_module_->spec;
}

const CompiledModelSpec& TorchServable::GetCompiledSpec() const {
  if (torch_module_ == nullptr) {
    return EmptyCompiledSpec();
  }
  return torch_module_->compiled_spec;
}

ModelVersion TorchServable::GetVersion() const {
  if (torch_module_ == nullptr) {
    return 0;
  }
  return torch_module_->version;
}

PredictStatus TorchServable::PredictWithoutCheck(const PredictContextPtr& predict_context) {
  return PredictBatch({predict_context}, 0, false);
}

PredictStatus TorchServable::PredictBatch(const std::vector<PredictContextPtr>& contexts,
                                          uint32_t padded_batch_size,
                                          bool pad_variable_length_inputs) {
  auto module = torch_module_;
  if (module == nullptr) {
    return {PredictStatus::NULLPTR, "TorchScript module is not initialized"};
  }
  if (contexts.empty()) {
    return {PredictStatus::INVALID_ARGUMENT, "empty context batch"};
  }

  const int64_t before_pack_us = StopWatch::NowMicros();
  std::vector<torch::Tensor> input_tensors;
  std::vector<size_t> item_sizes;
  auto status = BuildBatchedInputTensors(contexts,
                                         module->compiled_spec,
                                         module->device,
                                         padded_batch_size,
                                         pad_variable_length_inputs,
                                         &input_tensors,
                                         &item_sizes);
  if (!status.Ok()) {
    return status;
  }

  auto run_forward_on_inputs = [&module](const std::vector<torch::Tensor>& tensors,
                                         torch::IValue* out_ivalue,
                                         std::string* err) -> bool {
    std::vector<torch::jit::IValue> ivals;
    if (module->use_dict_input) {
      torch::Dict<std::string, torch::Tensor> dict;
      dict.reserve(tensors.size());
      for (size_t i = 0; i < tensors.size(); ++i) {
        dict.insert(module->compiled_spec.features[i].name, tensors[i]);
      }
      ivals.emplace_back(std::move(dict));
    } else {
      ivals.reserve(tensors.size());
      for (const auto& tensor : tensors) {
        ivals.emplace_back(tensor);
      }
    }
    try {
      c10::InferenceMode inference_mode(true);
      *out_ivalue = module->a_module.forward(ivals);
      return true;
    } catch (const c10::Error& e) {
      if (err != nullptr) *err = e.msg();
      return false;
    } catch (const std::exception& e) {
      if (err != nullptr) *err = e.what();
      return false;
    } catch (...) {
      if (err != nullptr) *err = "unknown error";
      return false;
    }
  };

  const int64_t before_predict_us = StopWatch::NowMicros();
  std::vector<std::pair<std::string, torch::Tensor>> named_outputs;
  bool executed_via_graph = false;

  if (module->graph_cache != nullptr && module->device.is_cuda()) {
    std::vector<torch::Tensor> graph_outputs;
    std::vector<std::string> output_names;
    auto graph_fn = [&](const std::vector<torch::Tensor>& static_inputs,
                        void* /*stream_handle*/,
                        std::vector<torch::Tensor>* out_tensors) -> bool {
      torch::IValue iv;
      std::string err;
      if (!run_forward_on_inputs(static_inputs, &iv, &err)) {
        return false;
      }
      std::vector<std::pair<std::string, torch::Tensor>> pairs;
      if (!ExtractNamedOutputs(iv, module->spec, &pairs).Ok()) {
        return false;
      }
      out_tensors->clear();
      out_tensors->reserve(pairs.size());
      output_names.clear();
      output_names.reserve(pairs.size());
      for (auto& kv : pairs) {
        output_names.push_back(std::move(kv.first));
        out_tensors->push_back(std::move(kv.second));
      }
      return true;
    };
    if (module->graph_cache->TryExecute(input_tensors, graph_fn, &graph_outputs)) {
      executed_via_graph = true;
      named_outputs.reserve(graph_outputs.size());
      for (size_t i = 0; i < graph_outputs.size(); ++i) {
        const std::string name =
            i < output_names.size() ? output_names[i] : absl::StrCat("output_", i);
        named_outputs.emplace_back(name, std::move(graph_outputs[i]));
      }
    }
  }

  torch::IValue result;
  if (!executed_via_graph) {
    ScopedTraceSpan span("torchscript.Forward", "torch");
    std::string err;
    bool ok = false;
#ifdef ENABLE_CUDA
    if (module->stream_pool != nullptr && module->stream_pool->IsEnabled()) {
      auto lease = module->stream_pool->Acquire();
      if (lease.Valid()) {
        c10::cuda::CUDAStreamGuard guard(lease.CudaStream());
        ok = run_forward_on_inputs(input_tensors, &result, &err);
      } else {
        ok = run_forward_on_inputs(input_tensors, &result, &err);
      }
    } else {
      ok = run_forward_on_inputs(input_tensors, &result, &err);
    }
#else
    ok = run_forward_on_inputs(input_tensors, &result, &err);
#endif
    if (!ok) {
      LOG(WARNING) << "TorchScript predict error: " << err;
      return {PredictStatus::PREDICT_ERROR, err};
    }
    status = ExtractNamedOutputs(result, module->spec, &named_outputs);
    if (!status.Ok()) {
      return status;
    }
  }

  const int64_t before_unpack_us = StopWatch::NowMicros();

  status = UnpackBatchedOutputTensors(named_outputs, contexts, item_sizes, module->version);
  if (!status.Ok()) {
    return status;
  }
  const int64_t after_unpack_us = StopWatch::NowMicros();

  for (const auto& ctx : contexts) {
    ctx->time_state_.before_pack_us = before_pack_us;
    ctx->time_state_.before_predict_us = before_predict_us;
    ctx->time_state_.before_unpack_us = before_unpack_us;
    ctx->time_state_.after_unpack_us = after_unpack_us;
  }

  return {PredictStatus::OK};
}

}
