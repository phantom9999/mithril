#include "servable_model.h"

#include <algorithm>
#include <queue>
#include <set>
#include <utility>

#include <boost/filesystem.hpp>
#include <glog/logging.h>

#ifdef ENABLE_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#endif

#include "servables/servable.h"
#include "utils/stop_watch.h"

namespace torch::serving {

ServableModel::ServableModel(std::shared_ptr<ServableFactory> factory,
                             std::string model_name,
                             std::string model_path,
                             uint32_t max_load_retries,
                             bool empty_cuda_cache_on_unload)
    : model_name_(std::move(model_name)),
      model_path_(std::move(model_path)),
      max_load_retries_(max_load_retries),
      empty_cuda_cache_on_unload_(empty_cuda_cache_on_unload),
      factory_(std::move(factory)) {}

std::shared_ptr<IServable> ServableModel::GetServableByLabel(const std::string& label) {
  if (label.empty()) {
    return nullptr;
  }
  std::shared_lock lock(shared_mutex_);

  // Configured TF-Serving style version_labels take priority over feature.txt label.
  auto cfg_it = configured_labels_.find(label);
  if (cfg_it != configured_labels_.end()) {
    auto v_it = servable_versions_.find(cfg_it->second);
    if (v_it != servable_versions_.end()) {
      return v_it->second;
    }
    return nullptr;
  }

  auto it = label_to_version_.find(label);
  if (it == label_to_version_.end() || it->second.empty()) {
    return nullptr;
  }
  auto sub_it = servable_versions_.find(*it->second.begin());
  if (sub_it == servable_versions_.end()) {
    return nullptr;
  }
  return sub_it->second;
}

std::shared_ptr<IServable> ServableModel::GetServableByVersion(ModelVersion model_version) {
  std::shared_lock lock(shared_mutex_);
  if (servable_versions_.empty()) {
    return nullptr;
  }
  if (model_version == 0) {
    return servable_versions_.begin()->second;
  }
  auto it = servable_versions_.find(model_version);
  if (it == servable_versions_.end()) {
    return nullptr;
  }
  return it->second;
}

void ServableModel::GetAllVersion(std::unordered_set<ModelVersion>* versions) const {
  if (versions == nullptr) {
    return;
  }
  std::shared_lock lock(shared_mutex_);
  for (const auto& entry : servable_versions_) {
    versions->insert(entry.first);
  }
}

void ServableModel::GetVersionStates(std::vector<ServableStateInfo>* states) const {
  if (states == nullptr) {
    return;
  }
  std::shared_lock lock(shared_mutex_);
  for (const auto& entry : version_states_) {
    states->push_back(entry.second);
  }
}

void ServableModel::UpdateVersionLabels(const std::unordered_map<std::string, ModelVersion>& labels) {
  std::unique_lock lock(shared_mutex_);
  configured_labels_ = labels;
}

bool ServableModel::ShouldAttemptLoad(ModelVersion version, std::time_t disk_mtime) const {
  std::shared_lock lock(shared_mutex_);
  auto it = failed_records_.find(version);
  if (it == failed_records_.end()) {
    return true;
  }
  if (disk_mtime != 0 && it->second.disk_mtime != disk_mtime) {
    return true;  // files changed on disk -> retry immediately
  }
  return it->second.retries < max_load_retries_;
}

void ServableModel::ClearFailedRecord(ModelVersion version) {
  std::unique_lock lock(shared_mutex_);
  failed_records_.erase(version);
}

void ServableModel::RecordLoadFailure(ModelVersion version, std::time_t disk_mtime, const std::string& error) {
  std::unique_lock lock(shared_mutex_);
  auto& rec = failed_records_[version];
  if (disk_mtime != 0 && rec.disk_mtime != disk_mtime) {
    rec.retries = 1;
  } else {
    ++rec.retries;
  }
  rec.disk_mtime = disk_mtime;
  rec.last_error = error;

  auto& state = version_states_[version];
  state.model_name = model_name_;
  state.version = version;
  state.state = (rec.retries >= max_load_retries_) ? ServableState::DISABLED : ServableState::END;
  state.error_message = error;
}

bool ServableModel::IsAvailable(ModelVersion model_version) const {
  std::shared_lock lock(shared_mutex_);
  return servable_versions_.find(model_version) != servable_versions_.end();
}

bool ServableModel::AddServable(ModelVersion model_version, std::time_t disk_mtime) {
  if (factory_ == nullptr) {
    RecordLoadFailure(model_version, disk_mtime, "servable factory is null");
    return false;
  }

  {
    std::unique_lock lock(shared_mutex_);
    auto& state = version_states_[model_version];
    state.model_name = model_name_;
    state.version = model_version;
    state.state = ServableState::LOADING;
    state.error_message.clear();
  }

  StopWatch watch;
  const auto version_path = (boost::filesystem::path(model_path_) / std::to_string(model_version)).string();
  auto servable = factory_->New(version_path);
  if (servable == nullptr) {
    RecordLoadFailure(model_version, disk_mtime, "factory failed to create servable");
    LOG(WARNING) << model_name_ << ":" << model_version << " factory returned nullptr for " << version_path;
    return false;
  }
  if (!servable->Init(version_path)) {
    RecordLoadFailure(model_version, disk_mtime, "servable Init failed");
    LOG(WARNING) << model_name_ << ":" << model_version << " init failed for " << version_path;
    return false;
  }

  const int64_t load_cost_us = watch.Elapsed();
  {
    std::unique_lock lock(shared_mutex_);
    // Remove old label mapping if overwriting an existing version.
    auto prev_it = servable_versions_.find(model_version);
    if (prev_it != servable_versions_.end() && prev_it->second != nullptr) {
      const auto& old_label = prev_it->second->GetLabel();
      if (!old_label.empty()) {
        auto lit = label_to_version_.find(old_label);
        if (lit != label_to_version_.end()) {
          lit->second.erase(model_version);
          if (lit->second.empty()) {
            label_to_version_.erase(lit);
          }
        }
      }
    }

    servable_versions_[model_version] = servable;
    const auto& label = servable->GetLabel();
    if (!label.empty()) {
      label_to_version_[label].insert(model_version);
    }
    failed_records_.erase(model_version);

    auto& state = version_states_[model_version];
    state.model_name = model_name_;
    state.version = model_version;
    state.state = ServableState::AVAILABLE;
    state.backend = servable->GetBackendName();
    state.label = label;
    state.error_message.clear();
    state.load_time_us = load_cost_us;
  }
  LOG(INFO) << "model " << model_name_ << " version " << model_version
            << " (" << servable->GetBackendName() << ") AVAILABLE in " << load_cost_us << "us";
  return true;
}

void ServableModel::RmServable(ModelVersion model_version) {
  std::shared_ptr<IServable> removed;
  {
    std::unique_lock lock(shared_mutex_);
    auto it = servable_versions_.find(model_version);
    if (it == servable_versions_.end()) {
      return;
    }
    auto st_it = version_states_.find(model_version);
    if (st_it != version_states_.end()) {
      st_it->second.state = ServableState::UNLOADING;
    }
    removed = std::move(it->second);
    if (removed != nullptr) {
      const auto& label = removed->GetLabel();
      if (!label.empty()) {
        auto lit = label_to_version_.find(label);
        if (lit != label_to_version_.end()) {
          lit->second.erase(model_version);
          if (lit->second.empty()) {
            label_to_version_.erase(lit);
          }
        }
      }
    }
    servable_versions_.erase(it);
    if (st_it != version_states_.end()) {
      st_it->second.state = ServableState::END;
    }
  }
  // Destroy servable outside the lock so in-flight callers finish safely.
  removed.reset();
#ifdef ENABLE_CUDA
  if (empty_cuda_cache_on_unload_) {
    c10::cuda::CUDACachingAllocator::emptyCache();
  }
#endif
  LOG(INFO) << "model " << model_name_ << " version " << model_version << " UNLOADED";
}

void ServableModel::UnloadAll() {
  std::vector<std::shared_ptr<IServable>> to_release;
  {
    std::unique_lock lock(shared_mutex_);
    to_release.reserve(servable_versions_.size());
    for (auto& entry : servable_versions_) {
      to_release.push_back(std::move(entry.second));
      auto st_it = version_states_.find(entry.first);
      if (st_it != version_states_.end()) {
        st_it->second.state = ServableState::END;
      }
    }
    servable_versions_.clear();
    label_to_version_.clear();
  }
  to_release.clear();
#ifdef ENABLE_CUDA
  if (empty_cuda_cache_on_unload_) {
    c10::cuda::CUDACachingAllocator::emptyCache();
  }
#endif
  LOG(INFO) << "model " << model_name_ << " unloaded all versions";
}

// ---------- ModelLoadPolicy ----------

ModelLoadPolicy::ModelLoadPolicy(std::unique_ptr<ServableModel> model) : wrapper_(std::move(model)) {}

std::shared_ptr<IServable> ModelLoadPolicy::GetServableByLabel(const std::string& label) {
  return wrapper_ != nullptr ? wrapper_->GetServableByLabel(label) : nullptr;
}

std::shared_ptr<IServable> ModelLoadPolicy::GetServableByVersion(ModelVersion model_version) {
  return wrapper_ != nullptr ? wrapper_->GetServableByVersion(model_version) : nullptr;
}

void ModelLoadPolicy::GetAllVersion(std::unordered_set<ModelVersion>* versions) const {
  if (wrapper_ != nullptr) {
    wrapper_->GetAllVersion(versions);
  }
}

void ModelLoadPolicy::GetVersionStates(std::vector<ServableStateInfo>* states) const {
  if (wrapper_ != nullptr) {
    wrapper_->GetVersionStates(states);
  }
}

void ModelLoadPolicy::UpdateVersionLabels(const std::unordered_map<std::string, ModelVersion>& labels) {
  if (wrapper_ != nullptr) {
    wrapper_->UpdateVersionLabels(labels);
  }
}

void ModelLoadPolicy::UnloadAll() {
  if (wrapper_ != nullptr) {
    wrapper_->UnloadAll();
  }
}

const std::string& ModelLoadPolicy::GetName() const {
  static const std::string kEmpty;
  return wrapper_ != nullptr ? wrapper_->GetName() : kEmpty;
}

const std::string& ModelLoadPolicy::GetPath() const {
  static const std::string kEmpty;
  return wrapper_ != nullptr ? wrapper_->GetPath() : kEmpty;
}

bool ModelLoadPolicy::ShouldAttemptLoad(ModelVersion version, std::time_t disk_mtime) const {
  return wrapper_ != nullptr && wrapper_->ShouldAttemptLoad(version, disk_mtime);
}

// ---------- LatestPolicyTorchModel ----------

LatestPolicyTorchModel::LatestPolicyTorchModel(std::unique_ptr<ServableModel> model, uint32_t num)
    : ModelLoadPolicy(std::move(model)), num_(num == 0 ? 1 : num) {}

void LatestPolicyTorchModel::UpdateModel(ModelState* model_state) {
  if (model_state == nullptr || wrapper_ == nullptr) {
    return;
  }

  std::unordered_set<ModelVersion> currently_loaded;
  wrapper_->GetAllVersion(&currently_loaded);

  std::unordered_set<ModelVersion> rm_set(model_state->to_rm_list.begin(), model_state->to_rm_list.end());
  std::unordered_set<ModelVersion> surviving;
  for (ModelVersion v : currently_loaded) {
    if (rm_set.find(v) == rm_set.end()) {
      surviving.insert(v);
    }
  }

  // Build candidate set: surviving + valid new versions (sorted descending).
  std::vector<ModelVersion> add_candidates = model_state->to_add_list;
  std::sort(add_candidates.begin(), add_candidates.end(), std::greater<>());

  std::priority_queue<ModelVersion, std::vector<ModelVersion>, std::greater<>> min_heap(
      surviving.begin(), surviving.end());

  std::vector<ModelVersion> added_versions;
  std::vector<ModelVersion> evicted_versions;

  // Phase 1: Load new versions first (Load-before-Unload for zero-downtime swap).
  for (ModelVersion version : add_candidates) {
    if (min_heap.size() >= num_ && version <= min_heap.top()) {
      continue;
    }
    const auto mtime_it = model_state->disk_mtimes.find(version);
    const std::time_t mtime = mtime_it != model_state->disk_mtimes.end() ? mtime_it->second : 0;
    if (!wrapper_->ShouldAttemptLoad(version, mtime)) {
      continue;
    }
    if (!wrapper_->AddServable(version, mtime)) {
      continue;
    }
    added_versions.push_back(version);
    min_heap.push(version);
    while (min_heap.size() > num_) {
      ModelVersion oldest = min_heap.top();
      min_heap.pop();
      evicted_versions.push_back(oldest);
    }
  }

  // Also trim excess surviving versions if num_ was reduced.
  while (min_heap.size() > num_) {
    ModelVersion oldest = min_heap.top();
    min_heap.pop();
    evicted_versions.push_back(oldest);
  }

  // Phase 2: Unload versions removed from disk AND versions evicted by Latest(num_).
  std::unordered_set<ModelVersion> to_unload(model_state->to_rm_list.begin(), model_state->to_rm_list.end());
  to_unload.insert(evicted_versions.begin(), evicted_versions.end());
  for (ModelVersion version : to_unload) {
    wrapper_->RmServable(version);
  }

  model_state->to_add_list = std::move(added_versions);
  model_state->to_rm_list.assign(to_unload.begin(), to_unload.end());
}

// ---------- AllPolicyTorchModel ----------

void AllPolicyTorchModel::UpdateModel(ModelState* model_state) {
  if (model_state == nullptr || wrapper_ == nullptr) {
    return;
  }

  // Phase 1: Load new versions first.
  std::vector<ModelVersion> added_versions;
  added_versions.reserve(model_state->to_add_list.size());
  for (ModelVersion version : model_state->to_add_list) {
    const auto mtime_it = model_state->disk_mtimes.find(version);
    const std::time_t mtime = mtime_it != model_state->disk_mtimes.end() ? mtime_it->second : 0;
    if (!wrapper_->ShouldAttemptLoad(version, mtime)) {
      continue;
    }
    if (wrapper_->AddServable(version, mtime)) {
      added_versions.push_back(version);
    }
  }

  // Phase 2: Unload removed versions.
  for (ModelVersion version : model_state->to_rm_list) {
    wrapper_->RmServable(version);
  }
  model_state->to_add_list.swap(added_versions);
}

// ---------- SpecificPolicyTorchModel ----------

SpecificPolicyTorchModel::SpecificPolicyTorchModel(std::unique_ptr<ServableModel> model,
                                                   std::unordered_set<ModelVersion> versions)
    : ModelLoadPolicy(std::move(model)), specific_versions_(std::move(versions)) {}

void SpecificPolicyTorchModel::UpdateModel(ModelState* model_state) {
  if (model_state == nullptr || wrapper_ == nullptr) {
    return;
  }

  // Phase 1: Load matching versions first.
  std::vector<ModelVersion> added_versions;
  added_versions.reserve(model_state->to_add_list.size());
  for (ModelVersion version : model_state->to_add_list) {
    if (specific_versions_.find(version) == specific_versions_.end()) {
      continue;
    }
    const auto mtime_it = model_state->disk_mtimes.find(version);
    const std::time_t mtime = mtime_it != model_state->disk_mtimes.end() ? mtime_it->second : 0;
    if (!wrapper_->ShouldAttemptLoad(version, mtime)) {
      continue;
    }
    if (wrapper_->AddServable(version, mtime)) {
      added_versions.push_back(version);
    }
  }

  // Phase 2: Unload removed versions and any loaded versions outside specific_versions_.
  std::unordered_set<ModelVersion> to_unload(model_state->to_rm_list.begin(), model_state->to_rm_list.end());
  std::unordered_set<ModelVersion> loaded;
  wrapper_->GetAllVersion(&loaded);
  for (ModelVersion version : loaded) {
    if (specific_versions_.find(version) == specific_versions_.end()) {
      to_unload.insert(version);
    }
  }
  for (ModelVersion version : to_unload) {
    wrapper_->RmServable(version);
  }

  model_state->to_add_list.swap(added_versions);
  model_state->to_rm_list.assign(to_unload.begin(), to_unload.end());
}

}
