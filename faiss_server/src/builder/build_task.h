#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "builder_config.pb.h"
#include "index_constants.pb.h"

class GpuResourcePool;

class BuildTask {
 public:
  BuildTask(const proto::TaskConfig& task_config,
            const std::string& output_path,
            std::shared_ptr<GpuResourcePool> gpu_pool = nullptr);

  bool BuildIndex();

 private:
  bool ReadBinary(const std::string& path);

  bool WriteIds(const std::string& path);

  bool WriteMultiIndex(const std::string& model_dir, proto::VersionManifest* manifest);

 private:
  proto::TaskConfig task_config_;
  std::string output_path_;
  std::shared_ptr<GpuResourcePool> gpu_pool_;
  uint32_t dim_{0};
  size_t length_{0};
  std::vector<std::string> labels_;
  std::vector<float> matrix_;
};
