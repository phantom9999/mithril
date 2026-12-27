#include "builder/build_task.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_set>

#include <absl/strings/str_cat.h>
#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>
#include <faiss/Index.h>
#include <faiss/MetricType.h>
#include <faiss/index_factory.h>
#include <faiss/index_io.h>
#include <glog/logging.h>

#include "source.pb.h"

#include "common/config_loader.h"
#include "common/constants.h"
#include "common/path.h"
#include "common/timer.h"
#include "common/vector_utils.h"
#include "faiss_ext/gpu_resources.h"

namespace {

constexpr uint64_t kMaxRecordBytes = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kAddBatchSize = 100000;

class TempDirGuard {
 public:
  explicit TempDirGuard(std::string path) : path_(std::move(path)) {}

  ~TempDirGuard() {
    if (armed_ && !path_.empty()) {
      boost::system::error_code ec;
      boost::filesystem::remove_all(path_, ec);
      if (ec) {
        LOG(WARNING) << "cleanup temp dir failed: " << path_ << ", err: " << ec.message();
      }
    }
  }

  void Disarm() { armed_ = false; }

 private:
  std::string path_;
  bool armed_{true};
};

faiss::MetricType ToFaissMetric(proto::MetricType metric) {
  switch (metric) {
    case proto::METRIC_INNER_PRODUCT:
    case proto::METRIC_COSINE:
      return faiss::METRIC_INNER_PRODUCT;
    case proto::METRIC_L2:
    default:
      return faiss::METRIC_L2;
  }
}

std::vector<float> SampleVectors(const float* data, size_t total, size_t dim, size_t sample_size) {
  std::vector<size_t> indices(total);
  std::iota(indices.begin(), indices.end(), 0);
  std::mt19937_64 rng{std::random_device{}()};
  for (size_t i = 0; i < sample_size; ++i) {
    std::uniform_int_distribution<size_t> dist(i, total - 1);
    std::swap(indices[i], indices[dist(rng)]);
  }

  std::vector<float> sample_buf(sample_size * dim);
  for (size_t i = 0; i < sample_size; ++i) {
    const float* src = data + indices[i] * dim;
    float* dst = sample_buf.data() + i * dim;
    std::copy(src, src + dim, dst);
  }
  return sample_buf;
}

}  // namespace

BuildTask::BuildTask(const proto::TaskConfig& task_config,
                     const std::string& output_path,
                     std::shared_ptr<GpuResourcePool> gpu_pool)
    : task_config_(task_config), output_path_(output_path), gpu_pool_(std::move(gpu_pool)) {}

bool BuildTask::BuildIndex() {
  const std::string& model_name = task_config_.model_name();
  if (!IsSafeName(model_name)) {
    LOG(WARNING) << "invalid model_name: " << model_name;
    return false;
  }
  if (task_config_.indexes().empty()) {
    LOG(WARNING) << "no indexes configured for model: " << model_name;
    return false;
  }

  const std::string model_root = absl::StrCat(output_path_, "/", model_name);
  if (!MkdirIfNotExist(model_root)) {
    LOG(WARNING) << "mkdir error " << model_root;
    return false;
  }

  uint64_t version = GenTimeVersion();
  std::string final_dir = GenVersionDir(output_path_, model_name, version);
  boost::system::error_code ec;
  while (boost::filesystem::exists(final_dir, ec)) {
    ++version;
    final_dir = GenVersionDir(output_path_, model_name, version);
  }

  const std::string tmp_dir = GenTempVersionDir(output_path_, model_name, version);
  if (!MkdirIfNotExist(tmp_dir)) {
    LOG(WARNING) << "mkdir temp dir error " << tmp_dir;
    return false;
  }
  TempDirGuard cleanup_guard(tmp_dir);

  const std::string source_file = absl::StrCat(task_config_.input_path(), "/", kSourceFileName, kSourceBinarySuffix);
  const std::string ids_file = absl::StrCat(tmp_dir, "/", kFaissIdsName);

  Timer timer;
  if (!ReadBinary(source_file)) {
    LOG(WARNING) << "read source error: " << source_file;
    return false;
  }

  if (!WriteIds(ids_file)) {
    LOG(WARNING) << "write ids file error: " << ids_file;
    return false;
  }

  proto::VersionManifest manifest;
  manifest.set_model_name(model_name);
  manifest.set_version(version);
  manifest.set_ids_file(kFaissIdsName);
  manifest.set_length(length_);
  manifest.set_dim(dim_);

  if (!WriteMultiIndex(tmp_dir, &manifest)) {
    LOG(WARNING) << "write index error for model: " << model_name;
    return false;
  }

  const std::string manifest_file = absl::StrCat(tmp_dir, "/", kManifestFileName);
  if (!ConfigLoader::SavePb(manifest_file, manifest)) {
    LOG(WARNING) << "write manifest error: " << manifest_file;
    return false;
  }

  if (!AtomicRenameDir(tmp_dir, final_dir)) {
    LOG(WARNING) << "atomic rename failed from " << tmp_dir << " to " << final_dir;
    return false;
  }
  cleanup_guard.Disarm();

  LOG(INFO) << "build " << model_name << " version " << version << " success with <" << length_ << "," << dim_
            << ">, cost: " << timer.MsCost() << "ms";
  return true;
}

bool BuildTask::ReadBinary(const std::string& path) {
  std::ifstream reader(path, std::ios::binary);
  if (!reader.is_open()) {
    LOG(WARNING) << "open " << path << " error";
    return false;
  }

  std::string buffer;
  buffer.resize(1024 * 1024);

  uint64_t len = 0;
  if (!reader.read(reinterpret_cast<char*>(&len), sizeof(uint64_t))) {
    LOG(WARNING) << "read meta len error from " << path;
    return false;
  }
  if (len == 0 || len > kMaxRecordBytes) {
    LOG(WARNING) << "invalid meta len: " << len;
    return false;
  }
  if (buffer.size() < len) {
    buffer.resize(len);
  }
  if (!reader.read(buffer.data(), static_cast<std::streamsize>(len))) {
    LOG(WARNING) << "read meta payload error, expected len: " << len;
    return false;
  }

  proto::SourceMeta source_meta;
  if (!source_meta.ParseFromArray(buffer.data(), static_cast<int>(len))) {
    LOG(WARNING) << "meta parse error, size: " << len;
    return false;
  }
  dim_ = source_meta.dim();
  const size_t expected_length = static_cast<size_t>(source_meta.length());
  if (dim_ == 0 || expected_length == 0) {
    LOG(WARNING) << "invalid meta dim=" << dim_ << ", length=" << expected_length;
    return false;
  }
  if (expected_length > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim_)) {
    LOG(WARNING) << "matrix size overflow: length=" << expected_length << ", dim=" << dim_;
    return false;
  }

  labels_.clear();
  matrix_.clear();
  labels_.reserve(expected_length);
  matrix_.reserve(expected_length * static_cast<size_t>(dim_));

  for (size_t i = 0; i < expected_length; ++i) {
    if (!reader.read(reinterpret_cast<char*>(&len), sizeof(uint64_t))) {
      if (reader.eof()) {
        LOG(INFO) << "reached EOF after " << labels_.size() << " records (expected " << expected_length << ")";
      } else {
        LOG(WARNING) << "read record len failed at index " << i;
      }
      break;
    }
    if (len == 0) {
      break;
    }
    if (len > kMaxRecordBytes) {
      LOG(WARNING) << "record len exceeds limit: " << len << " at index " << i;
      return false;
    }
    if (buffer.size() < len) {
      buffer.resize(len);
    }
    if (!reader.read(buffer.data(), static_cast<std::streamsize>(len))) {
      LOG(WARNING) << "truncated record at index " << i << ", expected len: " << len;
      return false;
    }

    proto::Source source;
    if (!source.ParseFromArray(buffer.data(), static_cast<int>(len))) {
      LOG(WARNING) << "parse record error at index " << i;
      continue;
    }
    if (static_cast<uint32_t>(source.vec_size()) != dim_) {
      LOG(WARNING) << "source dim error at index " << i << ": <" << source.vec_size() << "," << dim_ << ">";
      continue;
    }

    labels_.push_back(std::move(*source.mutable_label()));
    matrix_.insert(matrix_.end(), source.vec().begin(), source.vec().end());
  }

  length_ = labels_.size();
  if (length_ == 0) {
    LOG(WARNING) << "no valid records loaded from " << path;
    return false;
  }
  LOG(INFO) << "read from " << path << " get " << length_ << " with dim " << dim_;
  return true;
}

bool BuildTask::WriteIds(const std::string& path) {
  std::ofstream writer(path, std::ios::out | std::ios::trunc);
  if (!writer.is_open()) {
    LOG(WARNING) << "open " << path << " error";
    return false;
  }
  for (const auto& label : labels_) {
    writer << label << "\n";
  }
  writer.flush();
  bool ok = writer.good();
  writer.close();
  return ok;
}

bool BuildTask::WriteMultiIndex(const std::string& model_dir, proto::VersionManifest* manifest) {
  if (manifest == nullptr) {
    return false;
  }

  std::vector<float> normalized_matrix;
  bool normalized_ready = false;
  std::unordered_set<std::string> seen_names;

  for (const auto& spec : task_config_.indexes()) {
    const std::string& index_name = spec.index_name();
    if (!IsSafeName(index_name)) {
      LOG(WARNING) << "invalid index_name: " << index_name;
      return false;
    }
    if (!seen_names.insert(index_name).second) {
      LOG(WARNING) << "duplicate index_name in task: " << index_name;
      return false;
    }

    const std::string factory_desc = ResolveFactoryDesc(index_name, spec.factory_desc());
    const faiss::MetricType faiss_metric = ToFaissMetric(spec.metric_type());

    const float* data_ptr = matrix_.data();
    if (spec.metric_type() == proto::METRIC_COSINE) {
      if (!normalized_ready) {
        normalized_matrix = matrix_;
        NormalizeL2(normalized_matrix.data(), length_, dim_);
        normalized_ready = true;
      }
      data_ptr = normalized_matrix.data();
    }

    std::unique_ptr<faiss::Index> active_index;
    try {
      active_index.reset(faiss::index_factory(static_cast<int>(dim_), factory_desc.c_str(), faiss_metric));
    } catch (const std::exception& e) {
      LOG(WARNING) << "create index " << index_name << " (" << factory_desc << ") error: " << e.what();
      return false;
    }
    if (active_index == nullptr) {
      LOG(WARNING) << "create index " << index_name << " (" << factory_desc << ") returned null";
      return false;
    }

    bool built_on_gpu = false;
    if (gpu_pool_ != nullptr) {
      try {
        auto gpu_index = gpu_pool_->CloneCpuToGpu(active_index.get(), nullptr, nullptr);
        if (gpu_index != nullptr) {
          active_index = std::move(gpu_index);
          built_on_gpu = true;
        }
      } catch (const std::exception& e) {
        if (gpu_pool_->fallback_to_cpu()) {
          LOG(WARNING) << "GPU clone failed for " << index_name << " (" << factory_desc
                       << "), falling back to CPU: " << e.what();
        } else {
          LOG(WARNING) << "GPU clone failed for " << index_name << " (" << factory_desc << "): " << e.what();
          return false;
        }
      }
    }

    uint64_t train_ms = 0;
    uint64_t add_ms = 0;
    uint64_t write_ms = 0;

    try {
      if (!active_index->is_trained) {
        Timer train_timer;
        const size_t sample_size = static_cast<size_t>(spec.train_sample_size());
        if (sample_size > 0 && sample_size < length_) {
          std::vector<float> train_buf = SampleVectors(data_ptr, length_, dim_, sample_size);
          active_index->train(static_cast<faiss::idx_t>(sample_size), train_buf.data());
        } else {
          active_index->train(static_cast<faiss::idx_t>(length_), data_ptr);
        }
        train_ms = train_timer.MsCost();
      }

      Timer add_timer;
      for (size_t offset = 0; offset < length_; offset += kAddBatchSize) {
        const size_t batch = std::min(kAddBatchSize, length_ - offset);
        active_index->add(static_cast<faiss::idx_t>(batch), data_ptr + offset * static_cast<size_t>(dim_));
      }
      add_ms = add_timer.MsCost();
    } catch (const std::exception& e) {
      LOG(WARNING) << "train/add index " << index_name << " (" << factory_desc << ") error: " << e.what();
      return false;
    }

    std::unique_ptr<faiss::Index> index_to_write;
    if (built_on_gpu) {
      try {
        index_to_write = gpu_pool_->CloneGpuToCpu(active_index.get());
      } catch (const std::exception& e) {
        LOG(WARNING) << "convert GPU index back to CPU failed for " << index_name << ": " << e.what();
        return false;
      }
      if (index_to_write == nullptr) {
        LOG(WARNING) << "convert GPU index back to CPU returned null for " << index_name;
        return false;
      }
    } else {
      index_to_write = std::move(active_index);
    }

    const std::string file_name = GetIndexFileName(index_name);
    const std::string file_path = absl::StrCat(model_dir, "/", file_name);
    try {
      Timer write_timer;
      faiss::write_index(index_to_write.get(), file_path.c_str());
      write_ms = write_timer.MsCost();
    } catch (const std::exception& e) {
      LOG(WARNING) << "write " << file_path << " error: " << e.what();
      return false;
    }

    auto* meta = manifest->add_indexes();
    meta->set_index_name(index_name);
    meta->set_file_name(file_name);
    meta->set_factory_desc(factory_desc);
    meta->set_metric_type(spec.metric_type());
    meta->set_dim(dim_);
    meta->set_ntotal(static_cast<uint64_t>(index_to_write->ntotal));

    LOG(INFO) << "built index " << index_name << " (" << factory_desc << ") device="
              << (built_on_gpu ? "GPU" : "CPU") << " metric="
              << proto::MetricType_Name(spec.metric_type()) << " ntotal=" << index_to_write->ntotal
              << " train=" << train_ms << "ms add=" << add_ms << "ms write=" << write_ms << "ms";
  }

  return true;
}
