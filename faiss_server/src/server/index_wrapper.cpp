#include "server/index_wrapper.h"

#include <algorithm>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <faiss/AutoTune.h>
#include <faiss/Index.h>
#include <faiss/index_io.h>
#include <glog/logging.h>

#include "common/config_loader.h"
#include "common/constants.h"
#include "common/path.h"
#include "common/vector_utils.h"
#include "faiss_ext/gpu_resources.h"

bool IndexWrapper::Init(const std::string& path,
                        uint64_t version,
                        const proto::ModelConfig& model_config,
                        bool default_use_mmap,
                        std::shared_ptr<const GpuResourcePool> gpu_pool) {
  gpu_pool_ = std::move(gpu_pool);

  const std::string manifest_path = absl::StrCat(path, "/", kManifestFileName);
  proto::VersionManifest manifest;
  if (!ConfigLoader::LoadPb(manifest_path, &manifest)) {
    LOG(WARNING) << "load manifest failed: " << manifest_path;
    return false;
  }

  const std::string ids_name = manifest.ids_file().empty() ? kFaissIdsName : manifest.ids_file();
  if (!IsSafeName(ids_name)) {
    LOG(WARNING) << "invalid ids_file in manifest: " << ids_name;
    return false;
  }
  const std::string ids_file = absl::StrCat(path, "/", ids_name);
  if (!LoadIds(ids_file, manifest.length())) {
    return false;
  }

  if (!LoadFaiss(path, manifest, model_config, default_use_mmap)) {
    return false;
  }

  if (indexes_.empty()) {
    LOG(WARNING) << "no indexes loaded from " << path;
    return false;
  }

  version_ = version;

  std::vector<std::string> debugs;
  debugs.reserve(indexes_.size());
  for (const auto& [name, loaded] : indexes_) {
    debugs.push_back(absl::StrCat(name, "<", loaded.index->ntotal, ",", loaded.index->d, ",",
                                  loaded.on_gpu ? "GPU" : "CPU", ">"));
  }
  LOG(INFO) << "load " << path << " version=" << version_ << " success, [" << absl::StrJoin(debugs, ", ") << "]";
  return true;
}

SearchStatus IndexWrapper::Search(const SearchParam& param,
                                  uint32_t max_topk,
                                  uint32_t max_query_size,
                                  SearchResult* result) const {
  if (result == nullptr || param.vec == nullptr || param.query_size == 0 || param.topk == 0 ||
      param.query_size > max_query_size || param.topk > max_topk) {
    return SearchStatus::INVALID_PARAM;
  }

  const std::string index_name = param.index_name.empty() ? kDefaultIndexName : param.index_name;
  auto it = indexes_.find(index_name);
  if (it == indexes_.end() || it->second.index == nullptr) {
    return SearchStatus::INDEX_NOT_FOUND;
  }

  const LoadedIndex& loaded = it->second;
  faiss::Index* index = loaded.index.get();
  if (index->d <= 0) {
    return SearchStatus::FAISS_ERROR;
  }

  const size_t dim = static_cast<size_t>(index->d);
  const size_t query_size = static_cast<size_t>(param.query_size);
  const size_t topk = static_cast<size_t>(param.topk);

  if (query_size > std::numeric_limits<size_t>::max() / dim || dim * query_size != param.vec_size) {
    return SearchStatus::DIM_ERROR;
  }
  if (query_size > std::numeric_limits<size_t>::max() / topk) {
    return SearchStatus::INVALID_PARAM;
  }

  const float* query_ptr = param.vec;
  std::vector<float> normalized_query;
  if (loaded.metric_type == proto::METRIC_COSINE) {
    normalized_query.assign(param.vec, param.vec + param.vec_size);
    NormalizeL2(normalized_query.data(), query_size, dim);
    query_ptr = normalized_query.data();
  }

  const size_t result_size = query_size * topk;
  std::vector<faiss::idx_t> ids(result_size, -1);
  std::vector<float> scores(result_size, 0.0f);
  try {
    if (loaded.on_gpu && gpu_pool_ != nullptr) {
      std::lock_guard<std::mutex> lock(gpu_pool_->GetSearchMutex(loaded.gpu_multi, loaded.gpu_device_id));
      index->search(static_cast<faiss::idx_t>(query_size),
                    query_ptr,
                    static_cast<faiss::idx_t>(topk),
                    scores.data(),
                    ids.data());
    } else {
      index->search(static_cast<faiss::idx_t>(query_size),
                    query_ptr,
                    static_cast<faiss::idx_t>(topk),
                    scores.data(),
                    ids.data());
    }
  } catch (const std::exception& e) {
    LOG(WARNING) << "search error on index " << index_name << ": " << e.what();
    return SearchStatus::FAISS_ERROR;
  }

  result->batches.clear();
  result->batches.resize(query_size);
  for (size_t i = 0; i < query_size; ++i) {
    auto& batch = result->batches[i];
    batch.reserve(topk);
    for (size_t j = 0; j < topk; ++j) {
      const size_t pos = i * topk + j;
      const faiss::idx_t id = ids[pos];
      if (id < 0 || static_cast<size_t>(id) >= labels_.size()) {
        continue;
      }
      batch.push_back({labels_[static_cast<size_t>(id)], scores[pos]});
    }
  }

  result->version = version_;
  result->batch_size = param.query_size;
  return SearchStatus::OK;
}

bool IndexWrapper::LoadIds(const std::string& path, uint64_t expected_length) {
  std::ifstream reader{path};
  if (!reader.is_open()) {
    LOG(WARNING) << path << " not found";
    return false;
  }
  labels_.clear();
  if (expected_length > 0) {
    labels_.reserve(static_cast<size_t>(expected_length));
  }
  std::string line;
  while (std::getline(reader, line)) {
    labels_.push_back(std::move(line));
  }
  if (expected_length > 0 && labels_.size() != static_cast<size_t>(expected_length)) {
    LOG(WARNING) << "ids count mismatch in " << path << ": got " << labels_.size()
                 << ", expected " << expected_length;
    return false;
  }
  return !labels_.empty();
}

bool IndexWrapper::LoadFaiss(const std::string& path,
                             const proto::VersionManifest& manifest,
                             const proto::ModelConfig& model_config,
                             bool default_use_mmap) {
  std::unordered_map<std::string, proto::IndexLoadOption> option_map;
  for (const auto& opt : model_config.index_options()) {
    option_map[opt.index_name()] = opt;
  }

  const bool load_all = model_config.index_options().empty() || model_config.load_all_from_manifest();

  for (const auto& meta : manifest.indexes()) {
    const std::string& index_name = meta.index_name();
    auto opt_it = option_map.find(index_name);
    if (!load_all && opt_it == option_map.end()) {
      continue;
    }

    const std::string file_name = meta.file_name().empty() ? GetIndexFileName(index_name) : meta.file_name();
    if (!IsSafeName(index_name) || !IsSafeName(file_name)) {
      LOG(WARNING) << "invalid index/file name in manifest: " << index_name << " / " << file_name;
      return false;
    }

    bool use_mmap = default_use_mmap;
    bool force_cpu = false;
    std::string search_params;
    if (opt_it != option_map.end()) {
      use_mmap = default_use_mmap || opt_it->second.use_mmap();
      force_cpu = opt_it->second.force_cpu();
      search_params = opt_it->second.search_params();
    }

    const bool want_gpu = (gpu_pool_ != nullptr) && !force_cpu;
    const int io_flags = (!want_gpu && use_mmap) ? (faiss::IO_FLAG_MMAP | faiss::IO_FLAG_READ_ONLY) : 0;
    const std::string file_path = absl::StrCat(path, "/", file_name);

    std::unique_ptr<faiss::Index> index;
    try {
      index.reset(faiss::read_index(file_path.c_str(), io_flags));
    } catch (const std::exception& e) {
      LOG(WARNING) << "load faiss index error (" << file_path << "): " << e.what();
      return false;
    }
    if (index == nullptr) {
      LOG(WARNING) << "faiss::read_index returned null for " << file_path;
      return false;
    }
    if (static_cast<size_t>(index->ntotal) != labels_.size()) {
      LOG(WARNING) << "ntotal mismatch for " << file_path << ": index=" << index->ntotal
                   << ", labels=" << labels_.size();
      return false;
    }
    if (meta.dim() > 0 && static_cast<uint64_t>(index->d) != meta.dim()) {
      LOG(WARNING) << "dim mismatch for " << file_path << ": index=" << index->d
                   << ", manifest=" << meta.dim();
      return false;
    }

    bool on_gpu = false;
    bool gpu_multi = false;
    int gpu_device_id = -1;
    if (want_gpu) {
      try {
        auto gpu_index = gpu_pool_->CloneCpuToGpu(index.get(), &gpu_multi, &gpu_device_id);
        if (gpu_index != nullptr) {
          index = std::move(gpu_index);
          on_gpu = true;
        }
      } catch (const std::exception& e) {
        if (gpu_pool_->fallback_to_cpu()) {
          LOG(WARNING) << "GPU clone failed for " << index_name
                       << ", falling back to CPU: " << e.what();
        } else {
          LOG(WARNING) << "GPU clone failed for " << index_name << ": " << e.what();
          return false;
        }
      }
    }

    if (!search_params.empty()) {
      if (on_gpu) {
        if (!gpu_pool_->ApplyGpuSearchParams(index.get(), search_params)) {
          return false;
        }
        LOG(INFO) << "applied GPU search_params '" << search_params << "' to index " << index_name;
      } else {
        try {
          faiss::ParameterSpace params;
          params.set_index_parameters(index.get(), search_params);
          LOG(INFO) << "applied CPU search_params '" << search_params << "' to index " << index_name;
        } catch (const std::exception& e) {
          LOG(WARNING) << "apply search_params '" << search_params << "' failed on " << index_name
                       << ": " << e.what();
          return false;
        }
      }
    }

    LoadedIndex loaded;
    loaded.index = std::move(index);
    loaded.metric_type = meta.metric_type();
    loaded.factory_desc = meta.factory_desc();
    loaded.on_gpu = on_gpu;
    loaded.gpu_multi = gpu_multi;
    loaded.gpu_device_id = gpu_device_id;
    indexes_[index_name] = std::move(loaded);
  }
  return true;
}

void IndexWrapper::Status(std::vector<IndexStatusInfo>* status) const {
  if (status == nullptr) {
    return;
  }
  status->reserve(status->size() + indexes_.size());
  for (const auto& [name, loaded] : indexes_) {
    if (loaded.index == nullptr) {
      continue;
    }
    IndexStatusInfo info;
    info.index_name = name;
    info.length = static_cast<uint64_t>(loaded.index->ntotal);
    info.dim = static_cast<uint64_t>(loaded.index->d);
    info.metric_type = loaded.metric_type;
    info.on_gpu = loaded.on_gpu;
    status->push_back(std::move(info));
  }
}
