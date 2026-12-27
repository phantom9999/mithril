#include "model_define.h"

namespace torch::serving {

const char* TORCHSCRIPT_MODEL_FILE = "model.pt";
const char* AOTI_MODEL_FILE = "model.pt2";
const char* FEATURE_SPEC_FILE = "feature.txt";
const char* CHECK_FILE = "_SUCCESS";
const char* MD5_FILE = "md5.txt";
const char* WARMUP_FILE = "warmup.bin";

const char* ServableStateToString(ServableState state) {
  switch (state) {
    case ServableState::START: return "START";
    case ServableState::LOADING: return "LOADING";
    case ServableState::AVAILABLE: return "AVAILABLE";
    case ServableState::UNLOADING: return "UNLOADING";
    case ServableState::END: return "END";
    case ServableState::DISABLED: return "DISABLED";
  }
  return "UNKNOWN";
}

const char* RuntimeBackendToString(RuntimeBackend backend) {
  switch (backend) {
    case RuntimeBackend::AUTO: return "auto";
    case RuntimeBackend::TORCHSCRIPT: return "torchscript";
    case RuntimeBackend::AOTI: return "aoti";
  }
  return "unknown";
}

const char* ServerModeToString(ServerMode mode) {
  switch (mode) {
    case ServerMode::AUTO: return "auto";
    case ServerMode::CPU: return "cpu";
    case ServerMode::GPU: return "gpu";
  }
  return "unknown";
}

}
