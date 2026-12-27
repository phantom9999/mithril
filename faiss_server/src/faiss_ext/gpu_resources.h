#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <faiss/Index.h>

#include "index_constants.pb.h"

namespace faiss::gpu {
class StandardGpuResources;
}

class GpuResourcePool {
 public:
  GpuResourcePool() = default;
  ~GpuResourcePool();

  GpuResourcePool(const GpuResourcePool&) = delete;
  GpuResourcePool& operator=(const GpuResourcePool&) = delete;

  static bool IsGpuCompiled();
  static int GetAvailableDeviceCount();

  bool Init(const proto::GpuConfig& config);

  std::unique_ptr<faiss::Index> CloneCpuToGpu(const faiss::Index* cpu_index,
                                              bool* used_multi_gpu,
                                              int* single_device_id) const;

  std::unique_ptr<faiss::Index> CloneGpuToCpu(const faiss::Index* gpu_index) const;

  bool ApplyGpuSearchParams(faiss::Index* gpu_index, const std::string& search_params) const;

  std::mutex& GetSearchMutex(bool multi_gpu, int device_id) const;

  bool fallback_to_cpu() const { return fallback_to_cpu_; }
  bool use_float16() const { return use_float16_; }
  bool shard() const { return shard_; }
  const std::vector<int>& device_ids() const { return device_ids_; }

 private:
  std::vector<int> device_ids_;
  std::vector<std::unique_ptr<faiss::gpu::StandardGpuResources>> resources_;
  mutable std::unordered_map<int, std::unique_ptr<std::mutex>> device_mutexes_;
  mutable std::mutex multi_gpu_mutex_;
  bool use_float16_{false};
  bool shard_{false};
  bool fallback_to_cpu_{false};
};
