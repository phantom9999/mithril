#pragma once

#include <cstdint>
#include <ctime>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "model/model_define.h"

namespace torch::serving {

class IServable;
class ServableFactory;

struct ModelState {
  std::vector<ModelVersion> to_add_list;
  std::vector<ModelVersion> to_rm_list;
  std::unordered_map<ModelVersion, std::time_t> disk_mtimes;
};

struct FailedVersionRecord {
  uint32_t retries{0};
  std::time_t disk_mtime{0};
  std::string last_error;
};

class ServableModel {
 public:
  ServableModel(std::shared_ptr<ServableFactory> factory,
                std::string model_name,
                std::string model_path,
                uint32_t max_load_retries = 3,
                bool empty_cuda_cache_on_unload = false);
  virtual ~ServableModel() = default;

  std::shared_ptr<IServable> GetServableByLabel(const std::string& label);
  std::shared_ptr<IServable> GetServableByVersion(ModelVersion model_version = 0);
  void GetAllVersion(std::unordered_set<ModelVersion>* versions) const;
  void GetVersionStates(std::vector<ServableStateInfo>* states) const;

  const std::string& GetName() const { return model_name_; }
  const std::string& GetPath() const { return model_path_; }

  void UpdateVersionLabels(const std::unordered_map<std::string, ModelVersion>& labels);
  bool ShouldAttemptLoad(ModelVersion version, std::time_t disk_mtime) const;
  void ClearFailedRecord(ModelVersion version);
  void RecordLoadFailure(ModelVersion version, std::time_t disk_mtime, const std::string& error);

  bool AddServable(ModelVersion model_version, std::time_t disk_mtime = 0);
  void RmServable(ModelVersion model_version);
  void UnloadAll();

  bool IsAvailable(ModelVersion model_version) const;

 protected:
  const std::string model_name_;
  const std::string model_path_;
  const uint32_t max_load_retries_{3};
  const bool empty_cuda_cache_on_unload_{false};
  mutable std::shared_mutex shared_mutex_{};
  std::map<ModelVersion, std::shared_ptr<IServable>, std::greater<>> servable_versions_{};
  std::unordered_map<std::string, std::set<ModelVersion, std::greater<>>> label_to_version_{};
  std::unordered_map<std::string, ModelVersion> configured_labels_{};
  std::map<ModelVersion, ServableStateInfo, std::greater<>> version_states_{};
  std::unordered_map<ModelVersion, FailedVersionRecord> failed_records_{};
  const std::shared_ptr<ServableFactory> factory_;
};

class ModelLoadPolicy {
 public:
  explicit ModelLoadPolicy(std::unique_ptr<ServableModel> model);
  virtual ~ModelLoadPolicy() = default;

  virtual void UpdateModel(ModelState* model_state) = 0;

  std::shared_ptr<IServable> GetServableByLabel(const std::string& label);
  std::shared_ptr<IServable> GetServableByVersion(ModelVersion model_version = 0);
  void GetAllVersion(std::unordered_set<ModelVersion>* versions) const;
  void GetVersionStates(std::vector<ServableStateInfo>* states) const;
  void UpdateVersionLabels(const std::unordered_map<std::string, ModelVersion>& labels);
  void UnloadAll();
  const std::string& GetName() const;
  const std::string& GetPath() const;
  bool ShouldAttemptLoad(ModelVersion version, std::time_t disk_mtime) const;

 protected:
  std::unique_ptr<ServableModel> wrapper_;
};

// 只保留版本最大的几个版本 (Load-before-Unload)
class LatestPolicyTorchModel : public ModelLoadPolicy {
 public:
  LatestPolicyTorchModel(std::unique_ptr<ServableModel> model, uint32_t num);
  void UpdateModel(ModelState* model_state) override;

 private:
  const uint32_t num_;
};

// 保留所有版本 (Load-before-Unload)
class AllPolicyTorchModel : public ModelLoadPolicy {
 public:
  using ModelLoadPolicy::ModelLoadPolicy;
  void UpdateModel(ModelState* model_state) override;
};

// 保留指定版本 (Load-before-Unload)
class SpecificPolicyTorchModel : public ModelLoadPolicy {
 public:
  SpecificPolicyTorchModel(std::unique_ptr<ServableModel> model,
                           std::unordered_set<ModelVersion> versions);
  void UpdateModel(ModelState* model_state) override;

 private:
  const std::unordered_set<ModelVersion> specific_versions_;
};

}
