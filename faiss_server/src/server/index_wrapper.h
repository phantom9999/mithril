#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <faiss/Index.h>

#include "index_constants.pb.h"
#include "server_config.pb.h"

#include "server/search_param.h"

class IndexWrapper {
 public:
  IndexWrapper() = default;

  bool Init(const std::string& path,
            uint64_t version,
            const proto::ModelConfig& model_config,
            bool default_use_mmap);

  SearchStatus Search(const SearchParam& param,
                      uint32_t max_topk,
                      uint32_t max_query_size,
                      SearchResult* result) const;

  void Status(std::vector<IndexStatusInfo>* status) const;

  uint64_t version() const { return version_; }

 private:
  struct LoadedIndex {
    std::unique_ptr<faiss::Index> index;
    proto::MetricType metric_type{proto::METRIC_L2};
    std::string factory_desc;
  };

  bool LoadIds(const std::string& path, uint64_t expected_length);

  bool LoadFaiss(const std::string& path,
                 const proto::VersionManifest& manifest,
                 const proto::ModelConfig& model_config,
                 bool default_use_mmap);

 private:
  uint64_t version_{0};
  std::vector<std::string> labels_;
  std::unordered_map<std::string, LoadedIndex> indexes_;
};
