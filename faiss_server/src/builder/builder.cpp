#include <gflags/gflags.h>
#include <glog/logging.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "builder_config.pb.h"

#include "builder/build_task.h"
#include "builder/builder_flags.h"
#include "common/config_loader.h"

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  google::InstallFailureSignalHandler();

  proto::BuilderConfig builder_config;
  if (!ConfigLoader::LoadPb(FLAGS_conf, &builder_config)) {
    LOG(ERROR) << "load builder config failed: " << FLAGS_conf;
    return 1;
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
    BuildTask task{sub_config, builder_config.output_path()};
    if (!task.BuildIndex()) {
      LOG(ERROR) << "build task failed for model: " << sub_config.model_name();
      all_ok = false;
    }
  }
  return all_ok ? 0 : 1;
}
