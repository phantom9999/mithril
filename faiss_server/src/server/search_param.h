#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <boost/smart_ptr/shared_ptr.hpp>

#include "index_constants.pb.h"

class IndexWrapper;

struct SearchParam {
  std::string model_name;
  std::string index_name;
  uint32_t query_size{0};
  uint32_t topk{0};
  size_t vec_size{0};
  const float* vec{nullptr};
};

struct SearchResultItem {
  std::string_view label;
  float score{0.0f};
};

struct SearchResult {
  uint64_t version{0};
  uint32_t batch_size{0};
  std::vector<std::vector<SearchResultItem>> batches;
  boost::shared_ptr<const IndexWrapper> owner;
};

struct IndexStatusInfo {
  std::string index_name;
  uint64_t length{0};
  uint64_t dim{0};
  proto::MetricType metric_type{proto::METRIC_L2};
  bool on_gpu{false};
};

struct ModelStatusInfo {
  std::string model_name;
  uint64_t version{0};
  std::vector<IndexStatusInfo> indexes;
};

enum class SearchStatus {
  OK = 0,
  INVALID_PARAM,
  MODEL_NOT_FOUND,
  INDEX_NOT_FOUND,
  DIM_ERROR,
  FAISS_ERROR,
};

std::string ToString(SearchStatus status);
