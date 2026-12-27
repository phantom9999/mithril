#include "faiss_ext/gpu_resources.h"

#include <exception>
#include <unordered_set>

#include <glog/logging.h>

#ifdef ENABLE_FAISS_GPU
#include <faiss/gpu/GpuAutoTune.h>
#include <faiss/gpu/GpuCloner.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#endif

GpuResourcePool::~GpuResourcePool() = default;

bool GpuResourcePool::IsGpuCompiled() {
#ifdef ENABLE_FAISS_GPU
  return true;
#else
  return false;
#endif
}

int GpuResourcePool::GetAvailableDeviceCount() {
#ifdef ENABLE_FAISS_GPU
  try {
    return faiss::gpu::getNumDevices();
  } catch (const std::exception& e) {
    LOG(WARNING) << "failed to query GPU device count: " << e.what();
    return 0;
  }
#else
  return 0;
#endif
}

bool GpuResourcePool::Init(const proto::GpuConfig& config) {
#ifdef ENABLE_FAISS_GPU
  const int num_devices = GetAvailableDeviceCount();
  if (num_devices <= 0) {
    LOG(ERROR) << "GPU mode requested, but no CUDA devices are available";
    return false;
  }

  std::vector<int> requested_ids;
  if (config.device_ids().empty()) {
    requested_ids.push_back(0);
  } else {
    std::unordered_set<int> seen;
    for (int id : config.device_ids()) {
      if (id < 0 || id >= num_devices) {
        LOG(ERROR) << "invalid GPU device_id=" << id << " (available: 0.." << (num_devices - 1) << ")";
        return false;
      }
      if (seen.insert(id).second) {
        requested_ids.push_back(id);
      }
    }
  }

  if (requested_ids.empty()) {
    LOG(ERROR) << "no valid GPU device IDs configured";
    return false;
  }

  device_ids_ = std::move(requested_ids);
  use_float16_ = config.use_float16();
  shard_ = config.shard();
  fallback_to_cpu_ = config.fallback_to_cpu();
  resources_.clear();
  device_mutexes_.clear();

  const size_t temp_bytes = static_cast<size_t>(config.temp_memory_mb()) * 1024ULL * 1024ULL;
  try {
    resources_.reserve(device_ids_.size());
    for (int dev_id : device_ids_) {
      auto res = std::make_unique<faiss::gpu::StandardGpuResources>();
      if (temp_bytes > 0) {
        res->setTempMemory(temp_bytes);
      }
      resources_.push_back(std::move(res));
      device_mutexes_.emplace(dev_id, std::make_unique<std::mutex>());
    }
  } catch (const std::exception& e) {
    LOG(ERROR) << "failed to initialize GPU resources: " << e.what();
    resources_.clear();
    device_mutexes_.clear();
    return false;
  }

  LOG(INFO) << "initialized GpuResourcePool devices=" << device_ids_.size()
            << " temp_memory_mb=" << config.temp_memory_mb()
            << " use_float16=" << use_float16_
            << " shard=" << shard_
            << " fallback_to_cpu=" << fallback_to_cpu_;
  return true;
#else
  (void)config;
  LOG(ERROR) << "binary was compiled without GPU support (ENABLE_FAISS_GPU is off)";
  return false;
#endif
}

std::unique_ptr<faiss::Index> GpuResourcePool::CloneCpuToGpu(const faiss::Index* cpu_index,
                                                             bool* used_multi_gpu,
                                                             int* single_device_id) const {
#ifdef ENABLE_FAISS_GPU
  if (cpu_index == nullptr || resources_.empty() || device_ids_.empty()) {
    return nullptr;
  }
  if (device_ids_.size() == 1) {
    faiss::gpu::GpuClonerOptions options;
    options.useFloat16 = use_float16_;
    std::unique_ptr<faiss::Index> gpu_index(
        faiss::gpu::index_cpu_to_gpu(resources_[0].get(), device_ids_[0], cpu_index, &options));
    if (used_multi_gpu != nullptr) {
      *used_multi_gpu = false;
    }
    if (single_device_id != nullptr) {
      *single_device_id = device_ids_[0];
    }
    return gpu_index;
  }

  std::vector<faiss::gpu::GpuResourcesProvider*> providers;
  providers.reserve(resources_.size());
  for (const auto& res : resources_) {
    providers.push_back(res.get());
  }
  faiss::gpu::GpuMultipleClonerOptions options;
  options.useFloat16 = use_float16_;
  options.shard = shard_;
  std::unique_ptr<faiss::Index> gpu_index(
      faiss::gpu::index_cpu_to_gpu_multiple(providers, device_ids_, cpu_index, &options));
  if (used_multi_gpu != nullptr) {
    *used_multi_gpu = true;
  }
  if (single_device_id != nullptr) {
    *single_device_id = -1;
  }
  return gpu_index;
#else
  (void)cpu_index;
  if (used_multi_gpu != nullptr) {
    *used_multi_gpu = false;
  }
  if (single_device_id != nullptr) {
    *single_device_id = -1;
  }
  return nullptr;
#endif
}

std::unique_ptr<faiss::Index> GpuResourcePool::CloneGpuToCpu(const faiss::Index* gpu_index) const {
#ifdef ENABLE_FAISS_GPU
  if (gpu_index == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<faiss::Index>(faiss::gpu::index_gpu_to_cpu(gpu_index));
#else
  (void)gpu_index;
  return nullptr;
#endif
}

bool GpuResourcePool::ApplyGpuSearchParams(faiss::Index* gpu_index,
                                           const std::string& search_params) const {
#ifdef ENABLE_FAISS_GPU
  if (gpu_index == nullptr) {
    return false;
  }
  if (search_params.empty()) {
    return true;
  }
  try {
    faiss::gpu::GpuParameterSpace params;
    params.set_index_parameters(gpu_index, search_params);
    return true;
  } catch (const std::exception& e) {
    LOG(WARNING) << "apply GPU search_params '" << search_params << "' failed: " << e.what();
    return false;
  }
#else
  (void)gpu_index;
  (void)search_params;
  return false;
#endif
}

std::mutex& GpuResourcePool::GetSearchMutex(bool multi_gpu, int device_id) const {
  if (multi_gpu) {
    return multi_gpu_mutex_;
  }
  auto it = device_mutexes_.find(device_id);
  if (it != device_mutexes_.end() && it->second != nullptr) {
    return *it->second;
  }
  return multi_gpu_mutex_;
}
