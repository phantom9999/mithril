#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <boost/noncopyable.hpp>
#include <boost/smart_ptr/atomic_shared_ptr.hpp>

#include "server_config.pb.h"

#include "server/index_wrapper.h"
#include "server/search_param.h"

class GpuResourcePool;

class IndexManager {
 public:
  IndexManager() = default;
  ~IndexManager();

  bool Init(const proto::IndexConfig& index_config,
            uint32_t max_topk,
            uint32_t max_query_size,
            std::shared_ptr<const GpuResourcePool> gpu_pool = nullptr);

  bool Stop();

  SearchStatus Search(const SearchParam& param, SearchResult* result) const;

  void GetAllStatus(std::vector<ModelStatusInfo>* out) const;

  bool HasAnyLoadedModel() const;

 private:
  struct ModelSlot : private boost::noncopyable {
    boost::atomic_shared_ptr<const IndexWrapper> index_;
    proto::ModelConfig config_;
    uint64_t last_failed_version_{0};
  };

  void LoadModel();

 private:
  std::unordered_map<std::string, std::unique_ptr<ModelSlot>> model_slots_;
  std::shared_ptr<const GpuResourcePool> gpu_pool_;
  std::string index_path_;
  uint32_t reload_interval_sec_{10};
  bool default_use_mmap_{false};
  uint32_t max_topk_{1000};
  uint32_t max_query_size_{1024};

  std::thread worker_;
  std::mutex cv_mutex_;
  std::condition_variable cv_;
  std::atomic_bool running_{false};
};
