#pragma once

#include <atomic>
#include <condition_variable>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <boost/noncopyable.hpp>

#include "batch/shared_batch_scheduler.h"
#include "model/model_define.h"
#include "server_config.pb.h"

namespace torch::serving {

class IServable;
class ModelLoadPolicy;

class ModelManager : public boost::noncopyable {
 public:
  struct Hooks {
    BatchMetricsCallback batch_metrics_cb;
    std::function<void(const std::string& model_name, const std::string& event)> cuda_graph_event_cb;
    std::function<void(const std::string& model_name, size_t count)> loaded_versions_cb;
    std::function<void()> refresh_gauges_cb;
    bool empty_cuda_cache_on_unload{false};
  };

  explicit ModelManager(BatchMetricsCallback batch_metrics_callback = nullptr);
  explicit ModelManager(Hooks hooks);
  ~ModelManager();

  bool Init(const ModelManagerConfig& model_manager_config,
            ServerMode server_mode = ServerMode::AUTO,
            int32_t default_gpu_id = 0);
  void Stop();

  std::shared_ptr<IServable> GetServableByLabel(const std::string& name, const std::string& label);
  std::shared_ptr<IServable> GetServableByVersion(const std::string& name, ModelVersion version = 0);
  std::shared_ptr<ModelLoadPolicy> GetModel(const std::string& name);

  void GetModelList(std::vector<std::string>* model_list) const;
  void GetAllModelStates(std::vector<ServableStateInfo>* states) const;

  bool ReloadConfig(const ModelConfigList& config_list);
  bool LoadModel(const std::string& model_name);
  bool UnloadModel(const std::string& model_name);

  bool Ready() const;

 private:
  struct ModelEntry {
    ModelConfig config;
    std::shared_ptr<ModelLoadPolicy> policy;
  };

  std::shared_ptr<ModelLoadPolicy> BuildModelPolicy(const ModelConfig& config);
  void ScanAllModels();
  void ScanSingleModel(const ModelEntry& entry);
  void MaybeReloadConfigFile();
  void BackgroundLoop();

  ModelManagerConfig config_;
  ServerMode server_mode_{ServerMode::AUTO};
  int32_t default_gpu_id_{0};
  Hooks hooks_;
  BatchMetricsCallback batch_metrics_callback_;
  std::shared_ptr<SharedBatchScheduler> scheduler_;

  mutable std::shared_mutex models_mutex_;
  std::unordered_map<std::string, ModelEntry> models_;

  std::string last_config_file_content_;
  std::time_t last_config_file_mtime_{0};

  std::mutex cv_mutex_;
  std::condition_variable cv_;
  std::thread worker_;
  std::atomic<bool> running_{false};
};

}
