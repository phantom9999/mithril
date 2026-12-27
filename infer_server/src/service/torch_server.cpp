#include "torch_server.h"

#include <algorithm>
#include <cctype>
#include <string>

#include <ATen/Parallel.h>
#include <absl/strings/str_format.h>
#include <absl/strings/str_split.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <grpcpp/ext/proto_server_reflection_plugin.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/server.h>
#include <prometheus/exposer.h>
#include <prometheus/registry.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <torch/version.h>

#include "model/model_define.h"
#include "model/model_manager.h"
#include "profile/profiler.h"
#include "servables/custom_op_registry.h"
#include "server_config.pb.h"
#include "service/kserve_impl.h"
#include "service/metrics.h"
#include "service/profile_service_impl.h"
#include "utils/buffer_pool.h"
#include "utils/pbtext.h"

DEFINE_string(config, "config/server.txt", "Path to server config text proto");
DEFINE_string(device_mode, "", "Override runtime device mode: auto | cpu | gpu");
DEFINE_int32(gpu_id, -1, "Override default GPU device index when running in gpu mode");
DEFINE_string(profile_dir, "/tmp/infer_profiles", "Default output directory for CPU/GPU/jemalloc profiles");
DEFINE_string(custom_op_libs, "", "Comma-separated paths to external custom op plugin .so libraries");

namespace torch::serving {
namespace {

constexpr int kDefaultMaxGrpcMessageBytes = 64 * 1024 * 1024;  // 64 MB

bool ParseServerModeFlag(const std::string& raw, ServerMode* out) {
  std::string lower = raw;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower == "cpu") {
    *out = ServerMode::CPU;
    return true;
  }
  if (lower == "gpu" || lower == "cuda") {
    *out = ServerMode::GPU;
    return true;
  }
  if (lower == "auto") {
    *out = ServerMode::AUTO;
    return true;
  }
  return false;
}

}  // namespace

bool TorchServer::Init() {
  ServerConfig server_config;
  if (!ReadPbText(FLAGS_config, &server_config)) {
    LOG(WARNING) << "parse " << FLAGS_config << " error";
    return false;
  }

  LOG(INFO) << "PyTorch/LibTorch version: "
            << TORCH_VERSION_MAJOR << "." << TORCH_VERSION_MINOR << "." << TORCH_VERSION_PATCH;
  ProfileManager::Global().SetDefaultOutputDir(FLAGS_profile_dir);

  // Resolve ServerMode (CLI flag overrides config).
  ServerMode resolved_mode = ServerMode::AUTO;
  int32_t default_gpu_id = 0;
  if (server_config.has_torch_runtime_config()) {
    const auto& rt = server_config.torch_runtime_config();
    switch (rt.server_mode()) {
      case SERVER_MODE_CPU:
        resolved_mode = ServerMode::CPU;
        break;
      case SERVER_MODE_GPU:
        resolved_mode = ServerMode::GPU;
        break;
      case SERVER_MODE_AUTO:
      default:
        resolved_mode = ServerMode::AUTO;
        break;
    }
    if (rt.default_gpu_id() >= 0) {
      default_gpu_id = rt.default_gpu_id();
    }
    if (rt.host_buffer_pool_max_bytes() > 0) {
      HostBufferPool::Global().ConfigureMaxBytes(static_cast<size_t>(rt.host_buffer_pool_max_bytes()));
      LOG(INFO) << "HostBufferPool max bytes set to " << rt.host_buffer_pool_max_bytes();
    }
    if (rt.intra_op_threads() > 0) {
      at::set_num_threads(rt.intra_op_threads());
      LOG(INFO) << "PyTorch intra_op_threads set to " << rt.intra_op_threads();
    }
    if (rt.inter_op_threads() > 0) {
      at::set_num_interop_threads(rt.inter_op_threads());
      LOG(INFO) << "PyTorch inter_op_threads set to " << rt.inter_op_threads();
    }
  }

  if (!FLAGS_device_mode.empty()) {
    if (!ParseServerModeFlag(FLAGS_device_mode, &resolved_mode)) {
      LOG(ERROR) << "invalid --device_mode value: " << FLAGS_device_mode << " (expected auto|cpu|gpu)";
      return false;
    }
  }
  if (FLAGS_gpu_id >= 0) {
    default_gpu_id = FLAGS_gpu_id;
  }

  if (resolved_mode == ServerMode::GPU) {
    if (!torch::cuda::is_available()) {
      LOG(ERROR) << "Server started in GPU mode (--device_mode=gpu / SERVER_MODE_GPU) "
                    "but CUDA is not available in this environment!";
      return false;
    }
    const int device_count = static_cast<int>(torch::cuda::device_count());
    if (default_gpu_id < 0 || default_gpu_id >= device_count) {
      LOG(ERROR) << "Invalid default_gpu_id=" << default_gpu_id
                 << " (available CUDA devices: " << device_count << ")";
      return false;
    }
    LOG(INFO) << "Running in GPU mode (default cuda:" << default_gpu_id
              << ", total GPUs=" << device_count << ")";
  } else {
    LOG(INFO) << "Running in " << ServerModeToString(resolved_mode) << " mode";
  }

  // Load global external custom op / Triton-AOT plugin libraries before model loading.
  std::vector<std::string> global_op_libs;
  bool empty_cuda_cache_on_unload = false;
  if (server_config.has_torch_runtime_config()) {
    const auto& rt = server_config.torch_runtime_config();
    global_op_libs.assign(rt.custom_op_libs().begin(), rt.custom_op_libs().end());
    empty_cuda_cache_on_unload = rt.empty_cuda_cache_on_unload();
  }
  if (!FLAGS_custom_op_libs.empty()) {
    for (absl::string_view part : absl::StrSplit(FLAGS_custom_op_libs, ',', absl::SkipEmpty())) {
      global_op_libs.emplace_back(part);
    }
  }
  if (!global_op_libs.empty()) {
    std::string op_err;
    if (!CustomOpRegistry::Global().LoadLibraries(global_op_libs, &op_err)) {
      LOG(ERROR) << "Failed loading global custom_op_libs: " << op_err;
      return false;
    }
  }

  torch::jit::setGraphExecutorOptimize(true);

  auto registry = std::make_shared<prometheus::Registry>();
  if (server_config.has_metrics_config() && server_config.metrics_config().enable()) {
    metrics_ = std::make_shared<Metrics>(registry, server_config.metrics_config());
    const int32_t metrics_port =
        server_config.metrics_config().port() > 0 ? server_config.metrics_config().port() : 9090;
    metrics_server_ =
        std::make_shared<prometheus::Exposer>(absl::StrFormat("0.0.0.0:%d", metrics_port));
    metrics_server_->RegisterCollectable(registry);
    LOG(INFO) << "Metrics server listening on 0.0.0.0:" << metrics_port;
  } else {
    metrics_ = std::make_shared<Metrics>(registry);
  }

  ModelManager::Hooks hooks;
  hooks.empty_cuda_cache_on_unload = empty_cuda_cache_on_unload;
  hooks.batch_metrics_cb = [metrics = metrics_](const std::string& model_name,
                                                size_t batch_size,
                                                double avg_queue_wait_us) {
    if (metrics != nullptr) {
      metrics->ObserveBatch(model_name, batch_size, avg_queue_wait_us);
    }
  };
  hooks.cuda_graph_event_cb = [metrics = metrics_](const std::string& model_name,
                                                   const std::string& event) {
    if (metrics != nullptr) {
      metrics->RecordCudaGraphEvent(model_name, event);
    }
  };
  hooks.loaded_versions_cb = [metrics = metrics_](const std::string& model_name, size_t count) {
    if (metrics != nullptr) {
      metrics->SetModelLoadedVersions(model_name, count);
    }
  };
  hooks.refresh_gauges_cb = [metrics = metrics_]() {
    if (metrics != nullptr) {
      metrics->RefreshRuntimeGauges();
    }
  };
  model_manager_ = std::make_shared<ModelManager>(std::move(hooks));

  if (!model_manager_->Init(server_config.model_manager_config(), resolved_mode, default_gpu_id)) {
    LOG(WARNING) << "model manager init error";
    return false;
  }

  int32_t grpc_port = server_config.grpc_port();
  int32_t max_recv_bytes = kDefaultMaxGrpcMessageBytes;
  int32_t max_send_bytes = kDefaultMaxGrpcMessageBytes;
  if (server_config.has_grpc_config()) {
    const auto& gc = server_config.grpc_config();
    if (gc.port() > 0) {
      grpc_port = gc.port();
    }
    if (gc.max_receive_message_bytes() > 0) {
      max_recv_bytes = gc.max_receive_message_bytes();
    }
    if (gc.max_send_message_bytes() > 0) {
      max_send_bytes = gc.max_send_message_bytes();
    }
  }
  if (grpc_port <= 0) {
    grpc_port = 8080;
  }

  const std::string server_address = absl::StrFormat("0.0.0.0:%d", grpc_port);
  grpc::EnableDefaultHealthCheckService(true);
  grpc::reflection::InitProtoReflectionServerBuilderPlugin();
  grpc::ServerBuilder builder;
  builder.SetMaxReceiveMessageSize(max_recv_bytes);
  builder.SetMaxSendMessageSize(max_send_bytes);
  builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());

  kserve_ = std::make_shared<KServeImpl>(model_manager_, metrics_, resolved_mode);
  profile_service_ = std::make_shared<ProfileServiceImpl>(&ProfileManager::Global());
  builder.RegisterService(kserve_.get());
  builder.RegisterService(profile_service_.get());

  grpc_server_ = builder.BuildAndStart();
  if (grpc_server_ == nullptr) {
    LOG(ERROR) << "failed to start gRPC server on " << server_address;
    model_manager_->Stop();
    return false;
  }

  LOG(INFO) << "Server listening on " << server_address
            << " (mode=" << ServerModeToString(resolved_mode)
            << ", max_recv=" << max_recv_bytes
            << ", max_send=" << max_send_bytes
            << ", profile_dir=" << FLAGS_profile_dir << ")";
  return true;
}

void TorchServer::Shutdown() {
  bool expected = false;
  if (!shutting_down_.compare_exchange_strong(expected, true)) {
    return;
  }
  LOG(INFO) << "Shutting down TorchServer...";
  if (grpc_server_ != nullptr) {
    grpc_server_->Shutdown();
  }
  if (model_manager_ != nullptr) {
    model_manager_->Stop();
  }
  ProfileManager::Global().Shutdown();
  HostBufferPool::Global().Clear();
}

void TorchServer::WaitUntilStop() {
  if (grpc_server_ != nullptr) {
    grpc_server_->Wait();
  }
  if (model_manager_ != nullptr) {
    model_manager_->Stop();
  }
  ProfileManager::Global().Shutdown();
}

}
