#include "aoti_servable.h"

#include <algorithm>
#include <utility>
#include <vector>

#include <absl/strings/str_cat.h>
#include <boost/filesystem.hpp>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/version.h>

#ifdef ENABLE_AOTI
#ifdef AOTI_USE_PUBLIC_HEADER
#include <torch/inductor/aoti_model_package_loader.h>
#else
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#endif
#endif

#ifdef ENABLE_CUDA
#include <ATen/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#endif

#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "model_spec.pb.h"
#include "profile/profiler.h"
#include "servables/cuda_execution_context.h"
#include "servables/custom_op_registry.h"
#include "servables/tensor_utils.h"
#include "utils/stop_watch.h"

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

std::string OutputNameFor(const inference::ModelSpec& spec, size_t idx) {
  if (idx < static_cast<size_t>(spec.output_specs_size()) &&
      !spec.output_specs(static_cast<int>(idx)).name().empty()) {
    return spec.output_specs(static_cast<int>(idx)).name();
  }
  return absl::StrCat("output_", idx);
}

}  // namespace

struct AotiServable::AotiModule {
#ifdef ENABLE_AOTI
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
#endif
  inference::ModelSpec spec;
  CompiledModelSpec compiled_spec;
  ModelVersion version{0};
  std::string label;
  torch::Device device{torch::kCPU};
  std::unique_ptr<CudaStreamPool> stream_pool;
  std::unique_ptr<CudaGraphCache> graph_cache;
};

AotiServable::AotiServable(TorchRuntimeOptions options) : options_(std::move(options)) {}

bool AotiServable::Init(const std::string& path) {
#ifndef ENABLE_AOTI
  LOG(ERROR) << "AOTI backend is disabled at build time for " << path
             << " (requires LibTorch >= 2.6 with aoti_package/model_package_loader.h)";
  return false;
#else
  StopWatch stop_watch;
  auto module = std::make_shared<AotiModule>();
  boost::filesystem::path model_dir(path);

  if (!ReadVersion(path, &module->version)) {
    LOG(WARNING) << "invalid model version directory: " << path;
    return false;
  }
  if (!ReadSpec(path, &module->spec)) {
    return false;
  }
  module->compiled_spec = CompiledModelSpec::Build(module->spec);
  module->label = module->spec.label();

  c10::DeviceIndex device_index = -1;
  if (options_.use_cuda && torch::cuda::is_available()) {
    device_index = static_cast<c10::DeviceIndex>(options_.device_index);
    module->device = torch::Device(torch::kCUDA, device_index);
    module->stream_pool =
        std::make_unique<CudaStreamPool>(device_index, options_.cuda_stream_pool_size);
    if (options_.enable_cuda_graph) {
      CudaGraphEventCallback ev_cb;
      if (options_.cuda_graph_event_cb) {
        const std::string model_name = options_.model_name;
        auto cb = options_.cuda_graph_event_cb;
        ev_cb = [model_name, cb](const std::string& ev) { cb(model_name, ev); };
      }
      module->graph_cache = std::make_unique<CudaGraphCache>(
          device_index,
          options_.cuda_graph_warmup_iters,
          options_.cuda_graph_pool_size,
          std::move(ev_cb));
    }
  } else {
    if (options_.use_cuda) {
      LOG(WARNING) << "CUDA requested for AOTI model " << path
                   << " but CUDA is unavailable; falling back to CPU";
    }
    module->device = torch::Device(torch::kCPU);
  }

  if (!options_.custom_op_libs.empty()) {
    std::string op_err;
    if (!CustomOpRegistry::Global().LoadLibraries(options_.custom_op_libs, &op_err)) {
      LOG(WARNING) << "failed loading custom op libs for AOTI model " << path << ": " << op_err;
      return false;
    }
  }

  auto model_file = model_dir / AOTI_MODEL_FILE;
  const std::string model_name = options_.aoti_model_name.empty() ? "model" : options_.aoti_model_name;
  const size_t num_runners = std::max<size_t>(1, options_.aoti_num_runners);
  bool use_stream_affinity = options_.aoti_use_stream_affinity;
  if (use_stream_affinity && options_.aoti_run_single_threaded) {
    LOG(WARNING) << "aoti_use_stream_affinity cannot be combined with aoti_run_single_threaded for "
                 << path << "; disabling stream affinity";
    use_stream_affinity = false;
  }

  c10::InferenceMode inference_mode(true);
  try {
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9)
    module->loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        model_file.string(),
        model_name,
        options_.aoti_run_single_threaded,
        num_runners,
        device_index,
        use_stream_affinity);
#else
    if (use_stream_affinity) {
      LOG(WARNING) << "aoti_use_stream_affinity requires PyTorch >= 2.9; ignoring for " << path;
    }
    module->loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        model_file.string(),
        model_name,
        options_.aoti_run_single_threaded,
        num_runners,
        device_index);
#endif
  } catch (const c10::Error& e) {
    LOG(WARNING) << "load AOTI package " << model_file.string() << " error: " << e.msg();
    return false;
  } catch (const std::exception& e) {
    LOG(WARNING) << "load AOTI package " << model_file.string() << " exception: " << e.what();
    return false;
  }

  // Inspect embedded package metadata (e.g. AOTI_DEVICE_KEY) for device compatibility.
  try {
    const auto metadata = module->loader->get_metadata();
    auto dev_it = metadata.find("AOTI_DEVICE_KEY");
    if (dev_it != metadata.end()) {
      const bool pkg_is_cuda = (dev_it->second.find("cuda") != std::string::npos);
      if (pkg_is_cuda && !module->device.is_cuda()) {
        LOG(ERROR) << "AOTI package " << model_file.string()
                   << " was compiled for CUDA (" << dev_it->second << ") but server is running on CPU";
        return false;
      }
      if (!pkg_is_cuda && module->device.is_cuda()) {
        LOG(WARNING) << "AOTI package " << model_file.string()
                     << " metadata reports device=" << dev_it->second
                     << " while model config requested " << module->device.str();
        module->device = torch::Device(torch::kCPU);
        module->stream_pool.reset();
        module->graph_cache.reset();
      }
      LOG(INFO) << "AOTI package metadata device_key=" << dev_it->second
                << " (" << model_file.string() << ")";
    }
  } catch (const std::exception& e) {
    LOG(WARNING) << "failed to read AOTI metadata for " << model_file.string() << ": " << e.what();
  }

  aoti_module_ = module;
  if (!Warmup(path, options_.require_warmup)) {
    aoti_module_.reset();
    return false;
  }

  if (module->graph_cache != nullptr &&
      module->device.is_cuda() &&
      options_.pre_capture_cuda_graphs &&
      !options_.pre_capture_batch_sizes.empty()) {
    auto pre_fn = [&module](const std::vector<torch::Tensor>& static_inputs,
                            void* stream_handle,
                            std::vector<torch::Tensor>* out_tensors) -> bool {
      try {
        c10::InferenceMode im(true);
#ifdef ENABLE_CUDA
        *out_tensors = module->loader->run(static_inputs, stream_handle);
#else
        (void)stream_handle;
        *out_tensors = module->loader->run(static_inputs);
#endif
        return true;
      } catch (const std::exception& e) {
        LOG(WARNING) << "AOTI pre-capture error: " << e.what();
        return false;
      }
    };
    const size_t captured = module->graph_cache->PreCaptureBatchSizes(
        options_.pre_capture_batch_sizes, module->compiled_spec, pre_fn);
    LOG(INFO) << "AOTI pre-captured " << captured << " CUDA Graph batch tiers for " << path;
  }

  LOG(INFO) << "loaded AOTI model path:" << path
            << "; version:" << aoti_module_->version
            << "; device:" << aoti_module_->device.str()
            << "; runners:" << num_runners
            << "; single_threaded:" << options_.aoti_run_single_threaded
            << "; stream_affinity:" << use_stream_affinity
            << "; label:" << aoti_module_->label
            << "; spec:" << aoti_module_->spec.ShortDebugString()
            << "; cost:" << stop_watch.Elapsed() << "us";
  return true;
#endif
}

const std::string& AotiServable::GetLabel() const {
  if (aoti_module_ == nullptr) {
    return EmptyString();
  }
  return aoti_module_->label;
}

const inference::ModelSpec& AotiServable::GetSpec() const {
  if (aoti_module_ == nullptr) {
    return EmptySpec();
  }
  return aoti_module_->spec;
}

const CompiledModelSpec& AotiServable::GetCompiledSpec() const {
  if (aoti_module_ == nullptr) {
    return EmptyCompiledSpec();
  }
  return aoti_module_->compiled_spec;
}

ModelVersion AotiServable::GetVersion() const {
  if (aoti_module_ == nullptr) {
    return 0;
  }
  return aoti_module_->version;
}

PredictStatus AotiServable::PredictWithoutCheck(const PredictContextPtr& predict_context) {
  return PredictBatch({predict_context}, 0, false);
}

PredictStatus AotiServable::PredictBatch(const std::vector<PredictContextPtr>& contexts,
                                         uint32_t padded_batch_size,
                                         bool pad_variable_length_inputs) {
#ifndef ENABLE_AOTI
  (void)contexts;
  (void)padded_batch_size;
  (void)pad_variable_length_inputs;
  return {PredictStatus::UNSUPPORTED_BACKEND, "AOTI backend is not enabled in this build"};
#else
  auto module = aoti_module_;
  if (module == nullptr || module->loader == nullptr) {
    return {PredictStatus::NULLPTR, "AOTI module is not initialized"};
  }
  if (contexts.empty()) {
    return {PredictStatus::INVALID_ARGUMENT, "empty context batch"};
  }

  const int64_t before_pack_us = StopWatch::NowMicros();
  std::vector<at::Tensor> input_tensors;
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

  const int64_t before_predict_us = StopWatch::NowMicros();
  std::vector<at::Tensor> output_tensors;
  bool executed_via_graph = false;

  if (module->graph_cache != nullptr && module->device.is_cuda()) {
    auto graph_fn = [&module](const std::vector<torch::Tensor>& static_inputs,
                              void* stream_handle,
                              std::vector<torch::Tensor>* out_tensors) -> bool {
      try {
        c10::InferenceMode inference_mode(true);
#ifdef ENABLE_CUDA
        *out_tensors = module->loader->run(static_inputs, stream_handle);
#else
        (void)stream_handle;
        *out_tensors = module->loader->run(static_inputs);
#endif
        return true;
      } catch (const std::exception& e) {
        LOG(WARNING) << "AOTI CUDA Graph run error: " << e.what();
        return false;
      }
    };
    executed_via_graph = module->graph_cache->TryExecute(input_tensors, graph_fn, &output_tensors);
  }

  if (!executed_via_graph) {
    ScopedTraceSpan span("aoti.Run", "torch");
    try {
      c10::InferenceMode inference_mode(true);
#ifdef ENABLE_CUDA
      if (module->device.is_cuda()) {
        if (module->stream_pool != nullptr && module->stream_pool->IsEnabled()) {
          auto lease = module->stream_pool->Acquire();
          if (lease.Valid()) {
            c10::cuda::CUDAStreamGuard guard(lease.CudaStream());
            output_tensors = module->loader->boxed_run(std::move(input_tensors), lease.RawStream());
          } else {
            auto stream = c10::cuda::getCurrentCUDAStream(module->device.index());
            output_tensors = module->loader->boxed_run(
                std::move(input_tensors), reinterpret_cast<void*>(stream.stream()));
          }
        } else {
          auto stream = c10::cuda::getCurrentCUDAStream(module->device.index());
          output_tensors = module->loader->boxed_run(
              std::move(input_tensors), reinterpret_cast<void*>(stream.stream()));
        }
      } else {
        output_tensors = module->loader->boxed_run(std::move(input_tensors), nullptr);
      }
#else
      output_tensors = module->loader->boxed_run(std::move(input_tensors), nullptr);
#endif
    } catch (const c10::Error& e) {
      LOG(WARNING) << "AOTI predict error: " << e.msg();
      return {PredictStatus::PREDICT_ERROR, e.msg()};
    } catch (const std::exception& e) {
      LOG(WARNING) << "AOTI predict exception: " << e.what();
      return {PredictStatus::PREDICT_ERROR, e.what()};
    } catch (...) {
      LOG(WARNING) << "AOTI predict unknown error";
      return {PredictStatus::PREDICT_ERROR, "unknown error"};
    }
  }

  const int64_t before_unpack_us = StopWatch::NowMicros();
  std::vector<std::pair<std::string, torch::Tensor>> named_outputs;
  named_outputs.reserve(output_tensors.size());
  for (size_t i = 0; i < output_tensors.size(); ++i) {
    named_outputs.emplace_back(OutputNameFor(module->spec, i), std::move(output_tensors[i]));
  }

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
#endif
}

}
