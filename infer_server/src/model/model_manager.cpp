#include "model_manager.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <unordered_set>
#include <utility>

#include <absl/strings/numbers.h>
#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>
#include <glog/logging.h>
#include <google/protobuf/text_format.h>
#include <google/protobuf/util/message_differencer.h>

#include "batch/batch_factory.h"
#include "model/servable_model.h"
#include "servables/servable.h"
#include "servables/torch_factory.h"
#include "utils/pbtext.h"

namespace torch::serving {
namespace {

RuntimeBackend ConvertBackend(TorchBackend backend) {
  switch (backend) {
    case TORCH_BACKEND_TORCHSCRIPT:
      return RuntimeBackend::TORCHSCRIPT;
    case TORCH_BACKEND_AOTI:
      return RuntimeBackend::AOTI;
    case TORCH_BACKEND_AUTO:
    default:
      return RuntimeBackend::AUTO;
  }
}

bool HasRequiredModelFile(const boost::filesystem::path& version_dir, TorchBackend backend) {
  boost::system::error_code ec;
  auto has_file = [&](const char* name) {
    auto p = version_dir / name;
    return boost::filesystem::exists(p, ec) && boost::filesystem::is_regular_file(p, ec);
  };
  switch (backend) {
    case TORCH_BACKEND_AOTI:
      return has_file(AOTI_MODEL_FILE);
    case TORCH_BACKEND_TORCHSCRIPT:
      return has_file(TORCHSCRIPT_MODEL_FILE);
    case TORCH_BACKEND_AUTO:
    default:
      return has_file(AOTI_MODEL_FILE) || has_file(TORCHSCRIPT_MODEL_FILE);
  }
}

std::time_t ComputeVersionMtime(const boost::filesystem::path& version_dir) {
  boost::system::error_code ec;
  std::time_t latest = boost::filesystem::last_write_time(version_dir, ec);
  for (const auto& entry : boost::filesystem::directory_iterator(version_dir, ec)) {
    const auto t = boost::filesystem::last_write_time(entry.path(), ec);
    if (!ec && t > latest) {
      latest = t;
    }
  }
  return latest;
}

void ModelVersionCheck(const boost::filesystem::path& model_path,
                       const ModelConfig& config,
                       const std::unordered_set<ModelVersion>& current_versions,
                       ModelState* model_state) {
  if (model_state == nullptr) {
    return;
  }
  boost::system::error_code ec;
  std::unordered_set<ModelVersion> existing_versions;

  for (const auto& version_dir : boost::filesystem::directory_iterator(model_path, ec)) {
    if (!boost::filesystem::is_directory(version_dir, ec)) {
      continue;
    }
    ModelVersion version = 0;
    if (!absl::SimpleAtoi(version_dir.path().filename().string(), &version)) {
      LOG(WARNING) << "skip non-numeric version dir: " << version_dir.path().string();
      continue;
    }
    if (current_versions.find(version) != current_versions.end()) {
      existing_versions.insert(version);
      continue;
    }

    // Validate required files.
    if (!config.skip_success_file_check()) {
      auto success_file = version_dir.path() / CHECK_FILE;
      if (!boost::filesystem::exists(success_file, ec) ||
          !boost::filesystem::is_regular_file(success_file, ec)) {
        LOG(WARNING) << "missing " << success_file.string() << ", skipping version " << version;
        continue;
      }
    }
    auto spec_file = version_dir.path() / FEATURE_SPEC_FILE;
    if (!boost::filesystem::exists(spec_file, ec) ||
        !boost::filesystem::is_regular_file(spec_file, ec)) {
      LOG(WARNING) << "missing " << spec_file.string() << ", skipping version " << version;
      continue;
    }
    if (!HasRequiredModelFile(version_dir.path(), config.backend())) {
      LOG(WARNING) << "missing model artifact in " << version_dir.path().string()
                   << " for backend " << TorchBackend_Name(config.backend());
      continue;
    }

    model_state->disk_mtimes[version] = ComputeVersionMtime(version_dir.path());
    model_state->to_add_list.push_back(version);
  }

  for (ModelVersion version : current_versions) {
    if (existing_versions.find(version) == existing_versions.end()) {
      model_state->to_rm_list.push_back(version);
    }
  }
}

bool SameDeploymentTarget(const ModelConfig& a, const ModelConfig& b) {
  if (a.path() != b.path() ||
      a.backend() != b.backend() ||
      a.use_batch() != b.use_batch() ||
      a.device() != b.device() ||
      a.device_index() != b.device_index() ||
      a.aoti_num_runners() != b.aoti_num_runners() ||
      a.aoti_run_single_threaded() != b.aoti_run_single_threaded() ||
      a.aoti_model_name() != b.aoti_model_name() ||
      a.disable_optimize_for_inference() != b.disable_optimize_for_inference() ||
      a.require_warmup() != b.require_warmup() ||
      a.skip_success_file_check() != b.skip_success_file_check() ||
      a.enable_cuda_graph() != b.enable_cuda_graph() ||
      a.cuda_graph_warmup_iters() != b.cuda_graph_warmup_iters() ||
      a.cuda_stream_pool_size() != b.cuda_stream_pool_size() ||
      a.cuda_graph_pool_size() != b.cuda_graph_pool_size() ||
      a.disable_cuda_graph_pre_capture() != b.disable_cuda_graph_pre_capture() ||
      a.aoti_use_stream_affinity() != b.aoti_use_stream_affinity()) {
    return false;
  }
  if (a.custom_op_libs_size() != b.custom_op_libs_size()) {
    return false;
  }
  for (int i = 0; i < a.custom_op_libs_size(); ++i) {
    if (a.custom_op_libs(i) != b.custom_op_libs(i)) {
      return false;
    }
  }
  return google::protobuf::util::MessageDifferencer::Equals(a.policy(), b.policy()) &&
         google::protobuf::util::MessageDifferencer::Equals(a.batch_config(), b.batch_config());
}

std::unordered_map<std::string, ModelVersion> ExtractLabels(const ModelConfig& config) {
  std::unordered_map<std::string, ModelVersion> labels;
  for (const auto& entry : config.version_labels()) {
    labels[entry.first] = entry.second;
  }
  return labels;
}

bool ReadFileToString(const std::string& path, std::string* out) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return false;
  }
  out->assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  return !ifs.bad();
}

}  // namespace

ModelManager::ModelManager(BatchMetricsCallback batch_metrics_callback)
    : batch_metrics_callback_(std::move(batch_metrics_callback)) {
  hooks_.batch_metrics_cb = batch_metrics_callback_;
}

ModelManager::ModelManager(Hooks hooks)
    : hooks_(std::move(hooks)),
      batch_metrics_callback_(hooks_.batch_metrics_cb) {}

ModelManager::~ModelManager() {
  Stop();
}

std::shared_ptr<ModelLoadPolicy> ModelManager::BuildModelPolicy(const ModelConfig& config) {
  TorchRuntimeOptions runtime_opts;
  runtime_opts.backend = ConvertBackend(config.backend());
  if (server_mode_ == ServerMode::CPU) {
    runtime_opts.use_cuda = false;
    runtime_opts.device_index = 0;
    runtime_opts.enable_cuda_graph = false;
  } else if (server_mode_ == ServerMode::GPU) {
    runtime_opts.use_cuda = true;
    runtime_opts.device_index = config.device_index() > 0 ? config.device_index() : default_gpu_id_;
    runtime_opts.enable_cuda_graph = config.enable_cuda_graph();
  } else {
    runtime_opts.use_cuda = (config.device() == DEVICE_CUDA);
    runtime_opts.device_index = config.device_index();
    runtime_opts.enable_cuda_graph = config.enable_cuda_graph() && runtime_opts.use_cuda;
  }
  runtime_opts.cuda_graph_warmup_iters =
      config.cuda_graph_warmup_iters() > 0 ? config.cuda_graph_warmup_iters() : 3;
  runtime_opts.cuda_stream_pool_size =
      config.cuda_stream_pool_size() > 0 ? config.cuda_stream_pool_size() : 4;
  runtime_opts.cuda_graph_pool_size =
      config.cuda_graph_pool_size() > 0 ? config.cuda_graph_pool_size() : 2;
  runtime_opts.pre_capture_cuda_graphs = !config.disable_cuda_graph_pre_capture();
  runtime_opts.model_name = config.name();
  runtime_opts.cuda_graph_event_cb = hooks_.cuda_graph_event_cb;
  runtime_opts.custom_op_libs.assign(config.custom_op_libs().begin(), config.custom_op_libs().end());
  const BatchConfig& effective_batch_cfg =
      config.has_batch_config() ? config.batch_config() : config_.batch_config();
  runtime_opts.pre_capture_batch_sizes.reserve(effective_batch_cfg.allowed_batch_sizes_size());
  for (int i = 0; i < effective_batch_cfg.allowed_batch_sizes_size(); ++i) {
    if (effective_batch_cfg.allowed_batch_sizes(i) > 0) {
      runtime_opts.pre_capture_batch_sizes.push_back(effective_batch_cfg.allowed_batch_sizes(i));
    }
  }
  runtime_opts.aoti_num_runners = config.aoti_num_runners() > 0 ? config.aoti_num_runners() : 1;
  runtime_opts.aoti_run_single_threaded = config.aoti_run_single_threaded();
  runtime_opts.aoti_use_stream_affinity = config.aoti_use_stream_affinity();
  runtime_opts.aoti_model_name = config.aoti_model_name().empty() ? "model" : config.aoti_model_name();
  runtime_opts.optimize_for_inference = !config.disable_optimize_for_inference();
  runtime_opts.require_warmup = config.require_warmup();

  std::shared_ptr<ServableFactory> factory = std::make_shared<TorchFactory>(runtime_opts);
  if (config.use_batch() && scheduler_ != nullptr) {
    auto queue_opts = BatchQueueOptions::FromConfig(effective_batch_cfg, config.name());
    factory = std::make_shared<BatchFactory>(std::move(factory), scheduler_, std::move(queue_opts));
  }

  const uint32_t max_retries = config_.max_load_retries() > 0 ? config_.max_load_retries() : 3;
  auto servable_model = std::make_unique<ServableModel>(
      std::move(factory), config.name(), config.path(), max_retries, hooks_.empty_cuda_cache_on_unload);
  servable_model->UpdateVersionLabels(ExtractLabels(config));

  switch (config.policy().policy_choice_case()) {
    case ServableVersionPolicy::kLatest: {
      const uint32_t n = config.policy().latest().num_versions();
      LOG(INFO) << "register model " << config.name() << " path:" << config.path()
                << " backend:" << TorchBackend_Name(config.backend())
                << " policy:latest(" << (n == 0 ? 1 : n) << ")"
                << " batch:" << config.use_batch();
      return std::make_shared<LatestPolicyTorchModel>(std::move(servable_model), n);
    }
    case ServableVersionPolicy::kSpecific: {
      const auto& versions = config.policy().specific().versions();
      std::unordered_set<ModelVersion> specific(versions.begin(), versions.end());
      LOG(INFO) << "register model " << config.name() << " path:" << config.path()
                << " backend:" << TorchBackend_Name(config.backend())
                << " policy:specific(count=" << specific.size() << ")"
                << " batch:" << config.use_batch();
      return std::make_shared<SpecificPolicyTorchModel>(std::move(servable_model), std::move(specific));
    }
    case ServableVersionPolicy::kAll:
    case ServableVersionPolicy::POLICY_CHOICE_NOT_SET:
    default: {
      LOG(INFO) << "register model " << config.name() << " path:" << config.path()
                << " backend:" << TorchBackend_Name(config.backend())
                << " policy:all"
                << " batch:" << config.use_batch();
      return std::make_shared<AllPolicyTorchModel>(std::move(servable_model));
    }
  }
}

bool ModelManager::Init(const ModelManagerConfig& model_manager_config,
                        ServerMode server_mode,
                        int32_t default_gpu_id) {
  if (running_.load()) {
    return false;
  }
  config_ = model_manager_config;
  server_mode_ = server_mode;
  default_gpu_id_ = default_gpu_id;

  // Create batch scheduler if globally enabled or if any model enables batching.
  bool need_scheduler = config_.has_batch_config() && config_.batch_config().enable();
  if (!need_scheduler) {
    for (const auto& mc : config_.model_configs()) {
      if (mc.use_batch()) {
        need_scheduler = true;
        break;
      }
    }
  }
  if (need_scheduler) {
    scheduler_ = std::make_shared<SharedBatchScheduler>(config_.batch_config(), batch_metrics_callback_);
  }

  // Register inline configured models.
  {
    std::unique_lock lock(models_mutex_);
    for (const auto& mc : config_.model_configs()) {
      if (mc.name().empty() || mc.path().empty()) {
        LOG(WARNING) << "skipping invalid ModelConfig (empty name or path)";
        continue;
      }
      auto policy = BuildModelPolicy(mc);
      models_[mc.name()] = ModelEntry{mc, std::move(policy)};
    }
  }

  // Load initial model_config_file if specified.
  if (!config_.model_config_file().empty()) {
    ModelConfigList list;
    if (ReadPbText(config_.model_config_file(), &list)) {
      ReadFileToString(config_.model_config_file(), &last_config_file_content_);
      boost::system::error_code ec;
      last_config_file_mtime_ = boost::filesystem::last_write_time(config_.model_config_file(), ec);
      ReloadConfig(list);
    } else {
      LOG(WARNING) << "failed to read model_config_file: " << config_.model_config_file();
    }
  }

  running_.store(true);
  ScanAllModels();

  worker_ = std::thread([this]() { BackgroundLoop(); });
  return true;
}

void ModelManager::Stop() {
  bool expected = true;
  if (!running_.compare_exchange_strong(expected, false)) {
    return;
  }
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }

  std::vector<std::shared_ptr<ModelLoadPolicy>> policies;
  {
    std::unique_lock lock(models_mutex_);
    for (auto& kv : models_) {
      if (kv.second.policy != nullptr) {
        policies.push_back(std::move(kv.second.policy));
      }
    }
    models_.clear();
  }
  for (auto& p : policies) {
    p->UnloadAll();
  }
  policies.clear();

  if (scheduler_ != nullptr) {
    scheduler_->Stop();
    scheduler_.reset();
  }
}

void ModelManager::ScanSingleModel(const ModelEntry& entry) {
  if (entry.policy == nullptr) {
    return;
  }
  boost::system::error_code ec;
  boost::filesystem::path model_dir(entry.config.path());
  if (!boost::filesystem::exists(model_dir, ec) || !boost::filesystem::is_directory(model_dir, ec)) {
    LOG(WARNING) << "model dir missing or not a directory: " << model_dir.string();
    return;
  }

  std::unordered_set<ModelVersion> current_versions;
  entry.policy->GetAllVersion(&current_versions);

  ModelState model_state;
  ModelVersionCheck(model_dir, entry.config, current_versions, &model_state);

  // Filter out versions that already exhausted retry attempts with unchanged disk mtime.
  bool has_actionable_add = false;
  for (ModelVersion v : model_state.to_add_list) {
    const auto it = model_state.disk_mtimes.find(v);
    const std::time_t mtime = it != model_state.disk_mtimes.end() ? it->second : 0;
    if (entry.policy->ShouldAttemptLoad(v, mtime)) {
      has_actionable_add = true;
      break;
    }
  }
  if (!has_actionable_add && model_state.to_rm_list.empty()) {
    VLOG(1) << entry.config.name() << " has no version updates";
    return;
  }

  entry.policy->UpdateModel(&model_state);
  if (hooks_.loaded_versions_cb) {
    std::unordered_set<ModelVersion> updated_versions;
    entry.policy->GetAllVersion(&updated_versions);
    hooks_.loaded_versions_cb(entry.config.name(), updated_versions.size());
  }
}

void ModelManager::ScanAllModels() {
  std::vector<ModelEntry> snapshot;
  {
    std::shared_lock lock(models_mutex_);
    snapshot.reserve(models_.size());
    for (const auto& kv : models_) {
      snapshot.push_back(kv.second);
    }
  }
  if (snapshot.empty()) {
    return;
  }

  const size_t num_threads = std::min<size_t>(
      snapshot.size(),
      std::max<size_t>(1, config_.num_load_threads() > 0 ? config_.num_load_threads() : 2));
  if (num_threads <= 1) {
    for (const auto& entry : snapshot) {
      ScanSingleModel(entry);
    }
    return;
  }

  std::atomic<size_t> next_idx{0};
  std::vector<std::thread> pool;
  pool.reserve(num_threads);
  for (size_t t = 0; t < num_threads; ++t) {
    pool.emplace_back([this, &snapshot, &next_idx]() {
      while (true) {
        const size_t idx = next_idx.fetch_add(1);
        if (idx >= snapshot.size()) {
          break;
        }
        ScanSingleModel(snapshot[idx]);
      }
    });
  }
  for (auto& th : pool) {
    if (th.joinable()) {
      th.join();
    }
  }
}

void ModelManager::MaybeReloadConfigFile() {
  if (config_.model_config_file().empty()) {
    return;
  }
  boost::system::error_code ec;
  if (!boost::filesystem::exists(config_.model_config_file(), ec)) {
    return;
  }
  const std::time_t mtime = boost::filesystem::last_write_time(config_.model_config_file(), ec);
  if (ec || mtime == last_config_file_mtime_) {
    return;
  }
  std::string content;
  if (!ReadFileToString(config_.model_config_file(), &content) || content == last_config_file_content_) {
    last_config_file_mtime_ = mtime;
    return;
  }
  ModelConfigList config_list;
  if (!google::protobuf::TextFormat::ParseFromString(content, &config_list)) {
    LOG(WARNING) << "failed to parse updated model_config_file: " << config_.model_config_file();
    last_config_file_mtime_ = mtime;
    return;
  }
  last_config_file_mtime_ = mtime;
  last_config_file_content_ = std::move(content);
  LOG(INFO) << "reloading models from updated config file: " << config_.model_config_file();
  ReloadConfig(config_list);
}

void ModelManager::BackgroundLoop() {
  const int64_t poll_sec = config_.poll_interval_sec() > 0 ? config_.poll_interval_sec() : 10;
  const int64_t cfg_poll_sec =
      config_.config_poll_interval_sec() > 0 ? config_.config_poll_interval_sec() : poll_sec;

  auto next_model_scan = std::chrono::steady_clock::now() + std::chrono::seconds(poll_sec);
  auto next_cfg_scan = std::chrono::steady_clock::now() + std::chrono::seconds(cfg_poll_sec);

  while (running_.load()) {
    const auto wake_at = std::min(next_model_scan, next_cfg_scan);
    {
      std::unique_lock lock(cv_mutex_);
      cv_.wait_until(lock, wake_at, [this]() { return !running_.load(); });
    }
    if (!running_.load()) {
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= next_cfg_scan) {
      MaybeReloadConfigFile();
      next_cfg_scan = std::chrono::steady_clock::now() + std::chrono::seconds(cfg_poll_sec);
    }
    if (now >= next_model_scan) {
      ScanAllModels();
      if (hooks_.refresh_gauges_cb) {
        hooks_.refresh_gauges_cb();
      }
      next_model_scan = std::chrono::steady_clock::now() + std::chrono::seconds(poll_sec);
    }
  }
}

bool ModelManager::ReloadConfig(const ModelConfigList& config_list) {
  std::unordered_map<std::string, ModelConfig> desired;
  for (const auto& mc : config_list.model_configs()) {
    if (mc.name().empty() || mc.path().empty()) {
      LOG(WARNING) << "ReloadConfig skipping invalid model entry";
      continue;
    }
    desired[mc.name()] = mc;
  }

  // Ensure scheduler exists if any desired model needs batching.
  if (scheduler_ == nullptr) {
    for (const auto& kv : desired) {
      if (kv.second.use_batch()) {
        scheduler_ = std::make_shared<SharedBatchScheduler>(config_.batch_config(), batch_metrics_callback_);
        break;
      }
    }
  }

  std::vector<std::shared_ptr<ModelLoadPolicy>> removed_policies;
  std::vector<ModelEntry> entries_to_scan;

  {
    std::unique_lock lock(models_mutex_);
    // Remove models no longer in desired config.
    for (auto it = models_.begin(); it != models_.end();) {
      if (desired.find(it->first) == desired.end()) {
        LOG(INFO) << "ReloadConfig removing model " << it->first;
        removed_policies.push_back(std::move(it->second.policy));
        it = models_.erase(it);
      } else {
        ++it;
      }
    }

    // Add new models or update existing ones.
    for (const auto& kv : desired) {
      const auto& name = kv.first;
      const auto& new_cfg = kv.second;
      auto it = models_.find(name);
      if (it == models_.end()) {
        auto policy = BuildModelPolicy(new_cfg);
        ModelEntry entry{new_cfg, std::move(policy)};
        models_[name] = entry;
        entries_to_scan.push_back(std::move(entry));
      } else if (SameDeploymentTarget(it->second.config, new_cfg)) {
        // Hot-update version_labels without reloading weights.
        it->second.config = new_cfg;
        if (it->second.policy != nullptr) {
          it->second.policy->UpdateVersionLabels(ExtractLabels(new_cfg));
        }
      } else {
        LOG(INFO) << "ReloadConfig recreating model " << name << " due to config change";
        removed_policies.push_back(std::move(it->second.policy));
        auto policy = BuildModelPolicy(new_cfg);
        ModelEntry entry{new_cfg, std::move(policy)};
        it->second = entry;
        entries_to_scan.push_back(std::move(entry));
      }
    }
  }

  for (const auto& entry : entries_to_scan) {
    ScanSingleModel(entry);
  }
  for (auto& old_policy : removed_policies) {
    if (old_policy != nullptr) {
      old_policy->UnloadAll();
    }
  }
  return true;
}

bool ModelManager::LoadModel(const std::string& model_name) {
  if (model_name.empty()) {
    return false;
  }

  ModelEntry entry;
  bool found = false;
  {
    std::shared_lock lock(models_mutex_);
    auto it = models_.find(model_name);
    if (it != models_.end()) {
      entry = it->second;
      found = true;
    }
  }

  if (!found) {
    if (config_.model_repository_path().empty()) {
      LOG(WARNING) << "LoadModel: unknown model " << model_name
                   << " and model_repository_path is not configured";
      return false;
    }
    boost::filesystem::path model_dir = boost::filesystem::path(config_.model_repository_path()) / model_name;
    boost::system::error_code ec;
    if (!boost::filesystem::exists(model_dir, ec) || !boost::filesystem::is_directory(model_dir, ec)) {
      LOG(WARNING) << "LoadModel: repository dir not found: " << model_dir.string();
      return false;
    }

    ModelConfig mc;
    mc.set_name(model_name);
    mc.set_path(model_dir.string());
    mc.set_backend(TORCH_BACKEND_AUTO);
    mc.mutable_policy()->mutable_latest()->set_num_versions(1);
    mc.set_use_batch(config_.has_batch_config() && config_.batch_config().enable());

    std::unique_lock lock(models_mutex_);
    auto policy = BuildModelPolicy(mc);
    entry = ModelEntry{std::move(mc), std::move(policy)};
    models_[model_name] = entry;
  }

  ScanSingleModel(entry);
  return entry.policy != nullptr && entry.policy->GetServableByVersion(0) != nullptr;
}

bool ModelManager::UnloadModel(const std::string& model_name) {
  if (model_name.empty()) {
    return false;
  }
  std::shared_ptr<ModelLoadPolicy> removed;
  {
    std::unique_lock lock(models_mutex_);
    auto it = models_.find(model_name);
    if (it == models_.end()) {
      return false;
    }
    removed = std::move(it->second.policy);
    models_.erase(it);
  }
  if (removed != nullptr) {
    removed->UnloadAll();
  }
  return true;
}

std::shared_ptr<IServable> ModelManager::GetServableByLabel(const std::string& name, const std::string& label) {
  std::shared_lock lock(models_mutex_);
  auto it = models_.find(name);
  if (it == models_.end() || it->second.policy == nullptr) {
    return nullptr;
  }
  return it->second.policy->GetServableByLabel(label);
}

std::shared_ptr<IServable> ModelManager::GetServableByVersion(const std::string& name, ModelVersion version) {
  std::shared_lock lock(models_mutex_);
  auto it = models_.find(name);
  if (it == models_.end() || it->second.policy == nullptr) {
    return nullptr;
  }
  return it->second.policy->GetServableByVersion(version);
}

std::shared_ptr<ModelLoadPolicy> ModelManager::GetModel(const std::string& name) {
  std::shared_lock lock(models_mutex_);
  auto it = models_.find(name);
  if (it == models_.end()) {
    return nullptr;
  }
  return it->second.policy;
}

void ModelManager::GetModelList(std::vector<std::string>* model_list) const {
  if (model_list == nullptr) {
    return;
  }
  std::shared_lock lock(models_mutex_);
  model_list->reserve(model_list->size() + models_.size());
  for (const auto& entry : models_) {
    model_list->push_back(entry.first);
  }
}

void ModelManager::GetAllModelStates(std::vector<ServableStateInfo>* states) const {
  if (states == nullptr) {
    return;
  }
  std::shared_lock lock(models_mutex_);
  for (const auto& entry : models_) {
    if (entry.second.policy != nullptr) {
      entry.second.policy->GetVersionStates(states);
    }
  }
}

bool ModelManager::Ready() const {
  return running_.load();
}

}
