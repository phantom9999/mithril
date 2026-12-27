#include <memory>
#include <string>

#include <absl/strings/ascii.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "builder_config.pb.h"

#include "builder/build_task.h"
#include "builder/builder_flags.h"
#include "common/config_loader.h"
#include "faiss_ext/gpu_resources.h"

namespace {

bool ResolveDeviceMode(const std::string& flag_mode,
                       proto::DeviceMode config_mode,
                       proto::DeviceMode* out) {
  if (flag_mode.empty()) {
    *out = config_mode;
    return true;
  }
  const std::string lower = absl::AsciiStrToLower(flag_mode);
  if (lower == "cpu") {
    *out = proto::DEVICE_CPU;
    return true;
  }
  if (lower == "gpu") {
    *out = proto::DEVICE_GPU;
    return true;
  }
  LOG(ERROR) << "invalid --device_mode: " << flag_mode << " (expected cpu or gpu)";
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  google::InstallFailureSignalHandler();

  proto::BuilderConfig builder_config;
  if (!ConfigLoader::LoadPb(FLAGS_conf, &builder_config)) {
    LOG(ERROR) << "load builder config failed: " << FLAGS_conf;
    return 1;
  }

  proto::DeviceMode device_mode = proto::DEVICE_CPU;
  if (!ResolveDeviceMode(FLAGS_device_mode, builder_config.device_mode(), &device_mode)) {
    return 1;
  }

  std::shared_ptr<GpuResourcePool> gpu_pool;
  if (device_mode == proto::DEVICE_GPU) {
    if (!GpuResourcePool::IsGpuCompiled()) {
      LOG(ERROR) << "GPU mode requested, but faiss_builder was compiled without GPU support";
      return 1;
    }
    gpu_pool = std::make_shared<GpuResourcePool>();
    if (!gpu_pool->Init(builder_config.gpu_config())) {
      LOG(ERROR) << "failed to initialize GPU resource pool for builder";
      return 1;
    }
    LOG(INFO) << "faiss_builder running in GPU mode";
  } else {
    LOG(INFO) << "faiss_builder running in CPU mode";
  }

  uint32_t threads = FLAGS_omp_threads > 0 ? FLAGS_omp_threads : builder_config.omp_threads();
#ifdef _OPENMP
  if (threads > 0) {
    omp_set_num_threads(static_cast<int>(threads));
    LOG(INFO) << "set OpenMP threads to " << threads;
  }
#else
  (void)threads;
#endif

  bool all_ok = true;
  for (const auto& sub_config : builder_config.tasks()) {
    BuildTask task{sub_config, builder_config.output_path(), gpu_pool};
    if (!task.BuildIndex()) {
      LOG(ERROR) << "build task failed for model: " << sub_config.model_name();
      all_ok = false;
    }
  }
  return all_ok ? 0 : 1;
}
