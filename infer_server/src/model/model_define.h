#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace torch::serving {

extern const char* TORCHSCRIPT_MODEL_FILE;
extern const char* AOTI_MODEL_FILE;
extern const char* FEATURE_SPEC_FILE;
extern const char* CHECK_FILE;
extern const char* MD5_FILE;
extern const char* WARMUP_FILE;

using ModelVersion = uint64_t;

enum class RuntimeBackend {
  AUTO = 0,
  TORCHSCRIPT = 1,
  AOTI = 2,
};

enum class ServerMode {
  AUTO = 0,
  CPU = 1,
  GPU = 2,
};

enum class ServableState {
  START = 0,
  LOADING = 1,
  AVAILABLE = 2,
  UNLOADING = 3,
  END = 4,
  DISABLED = 5,
};

const char* ServableStateToString(ServableState state);
const char* RuntimeBackendToString(RuntimeBackend backend);
const char* ServerModeToString(ServerMode mode);

struct ServableStateInfo {
  std::string model_name;
  ModelVersion version{0};
  ServableState state{ServableState::START};
  std::string backend;
  std::string label;
  std::string error_message;
  int64_t load_time_us{0};
};

struct TorchRuntimeOptions {
  RuntimeBackend backend{RuntimeBackend::AUTO};
  bool use_cuda{false};
  int32_t device_index{0};
  uint32_t aoti_num_runners{1};
  bool aoti_run_single_threaded{false};
  std::string aoti_model_name{"model"};
  bool optimize_for_inference{true};
  bool require_warmup{false};
  bool enable_cuda_graph{false};
  uint32_t cuda_graph_warmup_iters{3};
  uint32_t cuda_stream_pool_size{4};
  uint32_t cuda_graph_pool_size{2};
  bool pre_capture_cuda_graphs{true};
  std::vector<uint32_t> pre_capture_batch_sizes;
  bool aoti_use_stream_affinity{false};
  std::vector<std::string> custom_op_libs;
  std::string model_name;
  std::function<void(const std::string& model_name, const std::string& event)> cuda_graph_event_cb;
};

}
