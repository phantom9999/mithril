#include "server/index_manager.h"

#include <chrono>

#include <absl/strings/numbers.h>
#include <boost/filesystem.hpp>
#include <boost/make_shared.hpp>
#include <boost/system/error_code.hpp>
#include <glog/logging.h>

#include "common/constants.h"
#include "common/path.h"
#include "common/timer.h"

IndexManager::~IndexManager() {
  Stop();
}

bool IndexManager::Init(const proto::IndexConfig& index_config,
                        uint32_t max_topk,
                        uint32_t max_query_size,
                        std::shared_ptr<const GpuResourcePool> gpu_pool) {
  if (index_config.index_path().empty()) {
    LOG(WARNING) << "index_path is empty";
    return false;
  }
  if (index_config.model_config().empty()) {
    LOG(WARNING) << "model_config is empty";
    return false;
  }

  index_path_ = index_config.index_path();
  reload_interval_sec_ = index_config.reload_interval_sec() > 0 ? index_config.reload_interval_sec() : 10;
  default_use_mmap_ = index_config.default_use_mmap();
  max_topk_ = max_topk > 0 ? max_topk : 1000;
  max_query_size_ = max_query_size > 0 ? max_query_size : 1024;
  gpu_pool_ = std::move(gpu_pool);

  model_slots_.clear();
  for (const auto& sub_config : index_config.model_config()) {
    const std::string& model_name = sub_config.model_name();
    if (!IsSafeName(model_name)) {
      LOG(WARNING) << "invalid model_name in server config: " << model_name;
      return false;
    }
    if (model_slots_.find(model_name) != model_slots_.end()) {
      LOG(WARNING) << "duplicate model_name in server config: " << model_name;
      return false;
    }
    auto slot = std::make_unique<ModelSlot>();
    slot->config_ = sub_config;
    model_slots_.emplace(model_name, std::move(slot));
  }

  LoadModel();

  running_.store(true);
  worker_ = std::thread([this]() {
    std::unique_lock<std::mutex> lock(cv_mutex_);
    while (running_.load()) {
      if (cv_.wait_for(lock, std::chrono::seconds(reload_interval_sec_), [this]() { return !running_.load(); })) {
        break;
      }
      lock.unlock();
      LoadModel();
      lock.lock();
    }
  });

  return true;
}

SearchStatus IndexManager::Search(const SearchParam& param, SearchResult* result) const {
  if (result == nullptr) {
    return SearchStatus::INVALID_PARAM;
  }
  auto it = model_slots_.find(param.model_name);
  if (it == model_slots_.end()) {
    return SearchStatus::MODEL_NOT_FOUND;
  }
  boost::shared_ptr<const IndexWrapper> index = it->second->index_.load();
  if (index == nullptr) {
    return SearchStatus::MODEL_NOT_FOUND;
  }
  result->owner = index;
  return index->Search(param, max_topk_, max_query_size_, result);
}

void IndexManager::LoadModel() {
  const boost::filesystem::path index_dir(index_path_);
  boost::system::error_code ec;

  for (auto& [model_name, slot] : model_slots_) {
    const auto model_dir = index_dir / model_name;
    ec.clear();
    if (!boost::filesystem::is_directory(model_dir, ec) || ec) {
      continue;
    }

    uint64_t new_version = 0;
    ec.clear();
    boost::filesystem::directory_iterator dir_it(model_dir, ec);
    if (ec) {
      LOG(WARNING) << "iterate dir failed: " << model_dir.string() << ", err: " << ec.message();
      continue;
    }
    const boost::filesystem::directory_iterator dir_end;
    for (; dir_it != dir_end; dir_it.increment(ec)) {
      if (ec) {
        LOG(WARNING) << "iterate entry failed under " << model_dir.string() << ", err: " << ec.message();
        break;
      }
      const auto& entry_path = dir_it->path();
      boost::system::error_code entry_ec;
      if (!boost::filesystem::is_directory(entry_path, entry_ec) || entry_ec) {
        continue;
      }
      const std::string str_version = entry_path.filename().string();
      if (str_version.empty() || str_version[0] == '.') {
        continue;
      }
      uint64_t current_version = 0;
      if (!absl::SimpleAtoi(str_version, &current_version) || current_version == 0) {
        LOG(WARNING) << "skip non-numeric version dir: " << entry_path.string();
        continue;
      }
      if (current_version <= new_version) {
        continue;
      }
      const auto manifest_file = entry_path / kManifestFileName;
      if (!boost::filesystem::is_regular_file(manifest_file, entry_ec) || entry_ec) {
        continue;
      }
      new_version = current_version;
    }

    if (new_version == 0) {
      continue;
    }

    boost::shared_ptr<const IndexWrapper> current_index = slot->index_.load();
    const uint64_t current_version = current_index ? current_index->version() : 0;
    if (new_version <= current_version || new_version == slot->last_failed_version_) {
      continue;
    }

    auto new_index = boost::make_shared<IndexWrapper>();
    const auto version_path = model_dir / std::to_string(new_version);
    Timer timer;
    if (!new_index->Init(version_path.string(), new_version, slot->config_, default_use_mmap_, gpu_pool_)) {
      slot->last_failed_version_ = new_version;
      LOG(WARNING) << "model " << model_name << " load version " << new_version << " failed, will skip until newer version";
      continue;
    }

    slot->index_.store(new_index);
    slot->last_failed_version_ = 0;
    LOG(INFO) << "model " << model_name << " switched to version " << new_version << " cost " << timer.MsCost() << "ms";
  }
}

void IndexManager::GetAllStatus(std::vector<ModelStatusInfo>* out) const {
  if (out == nullptr) {
    return;
  }
  out->clear();
  out->reserve(model_slots_.size());
  for (const auto& [model_name, slot] : model_slots_) {
    boost::shared_ptr<const IndexWrapper> index = slot->index_.load();
    if (index == nullptr) {
      continue;
    }
    ModelStatusInfo info;
    info.model_name = model_name;
    info.version = index->version();
    index->Status(&info.indexes);
    out->push_back(std::move(info));
  }
}

bool IndexManager::HasAnyLoadedModel() const {
  for (const auto& [model_name, slot] : model_slots_) {
    (void)model_name;
    if (slot->index_.load() != nullptr) {
      return true;
    }
  }
  return false;
}

bool IndexManager::Stop() {
  {
    std::lock_guard<std::mutex> lock(cv_mutex_);
    running_.store(false);
  }
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  return true;
}
