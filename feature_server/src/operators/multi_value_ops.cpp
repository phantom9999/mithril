#include "operators/multi_value_ops.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "common/hash_utils.h"

namespace feature::ops {
namespace {

std::vector<std::string> NormalizeTokens(const std::vector<std::string>& raw,
                                         bool deduplicate,
                                         size_t max_length,
                                         bool truncate_tail) {
  std::vector<std::string> tokens;
  tokens.reserve(raw.size());
  if (deduplicate) {
    std::unordered_set<std::string> seen;
    seen.reserve(raw.size());
    for (const auto& t : raw) {
      if (!t.empty() && seen.insert(t).second) {
        tokens.push_back(t);
      }
    }
  } else {
    for (const auto& t : raw) {
      if (!t.empty()) {
        tokens.push_back(t);
      }
    }
  }

  if (max_length > 0 && tokens.size() > max_length) {
    if (truncate_tail) {
      tokens.erase(tokens.begin(),
                   tokens.begin() +
                       static_cast<ptrdiff_t>(tokens.size() - max_length));
    } else {
      tokens.resize(max_length);
    }
  }
  return tokens;
}

}  // namespace

// ---------------------------------------------------------------------------
// MultiHashBucketOp
// ---------------------------------------------------------------------------

bool MultiHashBucketOp::Init(const core::FeatureSpec& spec,
                             std::string* error) {
  if (spec.inputs.size() != 1) {
    if (error != nullptr) {
      *error = "multi_hash_bucket requires exactly 1 input";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "multi_hash_bucket requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::MultiHashBucketParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "multi_hash_bucket requires MultiHashBucketParams";
    }
    return false;
  }
  if (params_.num_buckets == 0) {
    if (error != nullptr) {
      *error = "multi_hash_bucket num_buckets must be > 0";
    }
    return false;
  }
  if (params_.max_length == 0) {
    if (error != nullptr) {
      *error = "multi_hash_bucket max_length must be > 0";
    }
    return false;
  }
  return true;
}

bool MultiHashBucketOp::Compute(const core::ExtractionBatchContext& ctx,
                                core::FeatureTensor* out,
                                std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t W = params_.max_length;
  out->Allocate(
      dtype_,
      core::MakeOutputShape(B, static_cast<int64_t>(W), squeeze_unit_dim_));
  core::RawValue scratch;
  std::vector<std::string> raw_tokens;

  for (size_t i = 0; i < B; ++i) {
    const size_t base = i * W;
    for (size_t j = 0; j < W; ++j) {
      if (dtype_ == core::ScalarType::UINT64) {
        out->uint64_data[base + j] = params_.pad_id;
      } else if (dtype_ == core::ScalarType::INT64) {
        out->int64_data[base + j] = static_cast<int64_t>(params_.pad_id);
      } else {
        out->SetNumeric(base + j, static_cast<double>(params_.pad_id));
      }
    }

    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    if (val == nullptr || !val->AsStringList(params_.delimiter, &raw_tokens)) {
      continue;
    }
    auto tokens = NormalizeTokens(raw_tokens, params_.deduplicate, W,
                                  params_.truncate_tail);
    for (size_t j = 0; j < tokens.size(); ++j) {
      const uint64_t id = common::HashToken(params_.prefix, tokens[j],
                                            params_.num_buckets, params_.seed,
                                            params_.id_offset);
      if (dtype_ == core::ScalarType::UINT64) {
        out->uint64_data[base + j] = id;
      } else if (dtype_ == core::ScalarType::INT64) {
        out->int64_data[base + j] = static_cast<int64_t>(id);
      } else {
        out->SetNumeric(base + j, static_cast<double>(id));
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// MultiVocabLookupOp
// ---------------------------------------------------------------------------

bool MultiVocabLookupOp::Init(const core::FeatureSpec& spec,
                              std::string* error) {
  if (spec.inputs.size() != 1) {
    if (error != nullptr) {
      *error = "multi_vocab_lookup requires exactly 1 input";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "multi_vocab_lookup requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::MultiVocabLookupParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "multi_vocab_lookup requires MultiVocabLookupParams";
    }
    return false;
  }
  if (params_.max_length == 0) {
    if (error != nullptr) {
      *error = "multi_vocab_lookup max_length must be > 0";
    }
    return false;
  }
  vocab_ = params_.vocab;
  if (!params_.vocab_file.empty()) {
    if (!core::LoadVocabFile(params_.vocab_file, &vocab_, nullptr, 1, error)) {
      return false;
    }
  }
  if (params_.hash_oov && params_.oov_buckets == 0) {
    if (error != nullptr) {
      *error = "multi_vocab_lookup hash_oov requires oov_buckets > 0";
    }
    return false;
  }
  return true;
}

bool MultiVocabLookupOp::Compute(const core::ExtractionBatchContext& ctx,
                                 core::FeatureTensor* out,
                                 std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t W = params_.max_length;
  out->Allocate(
      dtype_,
      core::MakeOutputShape(B, static_cast<int64_t>(W), squeeze_unit_dim_));
  core::RawValue scratch;
  std::vector<std::string> raw_tokens;

  for (size_t i = 0; i < B; ++i) {
    const size_t base = i * W;
    for (size_t j = 0; j < W; ++j) {
      if (dtype_ == core::ScalarType::INT64) {
        out->int64_data[base + j] = params_.pad_id;
      } else if (dtype_ == core::ScalarType::UINT64) {
        out->uint64_data[base + j] = static_cast<uint64_t>(params_.pad_id);
      } else {
        out->SetNumeric(base + j, static_cast<double>(params_.pad_id));
      }
    }

    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    if (val == nullptr || !val->AsStringList(params_.delimiter, &raw_tokens)) {
      continue;
    }
    auto tokens = NormalizeTokens(raw_tokens, params_.deduplicate, W,
                                  params_.truncate_tail);
    for (size_t j = 0; j < tokens.size(); ++j) {
      int64_t id = params_.oov_id;
      auto it = vocab_.find(tokens[j]);
      if (it != vocab_.end()) {
        id = it->second;
      } else if (params_.hash_oov) {
        id = static_cast<int64_t>(common::HashToBucket(
            tokens[j], params_.oov_buckets, params_.hash_seed,
            params_.oov_bucket_offset));
      }
      if (dtype_ == core::ScalarType::INT64) {
        out->int64_data[base + j] = id;
      } else if (dtype_ == core::ScalarType::UINT64) {
        out->uint64_data[base + j] = static_cast<uint64_t>(id);
      } else {
        out->SetNumeric(base + j, static_cast<double>(id));
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// MultiHotOp
// ---------------------------------------------------------------------------

bool MultiHotOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (spec.inputs.size() != 1) {
    if (error != nullptr) {
      *error = "multi_hot requires exactly 1 input";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "multi_hot requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::MultiHotParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "multi_hot requires MultiHotParams";
    }
    return false;
  }

  std::vector<std::string> tokens = params_.vocab_tokens;
  if (!params_.vocab_file.empty()) {
    if (!core::LoadVocabFile(params_.vocab_file, nullptr, &tokens, 0, error)) {
      return false;
    }
  }
  token_to_slot_.clear();
  for (const auto& t : tokens) {
    if (token_to_slot_.find(t) == token_to_slot_.end()) {
      const size_t slot = token_to_slot_.size();
      token_to_slot_[t] = slot;
    }
  }
  if (token_to_slot_.empty() && !params_.include_oov_slot) {
    if (error != nullptr) {
      *error = "multi_hot requires non-empty vocab_tokens or vocab_file";
    }
    return false;
  }
  oov_slot_ = token_to_slot_.size();
  output_width_ =
      static_cast<int64_t>(token_to_slot_.size() + (params_.include_oov_slot ? 1 : 0));
  return true;
}

bool MultiHotOp::Compute(const core::ExtractionBatchContext& ctx,
                         core::FeatureTensor* out,
                         std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t W = static_cast<size_t>(output_width_);
  out->Allocate(
      dtype_, core::MakeOutputShape(B, output_width_, squeeze_unit_dim_));
  core::RawValue scratch;
  std::vector<std::string> raw_tokens;
  std::vector<double> row(W, 0.0);

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    if (val == nullptr || !val->AsStringList(params_.delimiter, &raw_tokens)) {
      continue;
    }
    std::fill(row.begin(), row.end(), 0.0);
    for (const auto& t : raw_tokens) {
      if (t.empty()) {
        continue;
      }
      auto it = token_to_slot_.find(t);
      size_t slot = W;
      if (it != token_to_slot_.end()) {
        slot = it->second;
      } else if (params_.include_oov_slot) {
        slot = oov_slot_;
      }
      if (slot < W) {
        row[slot] = params_.count_mode ? (row[slot] + 1.0) : 1.0;
      }
    }

    if (params_.l2_normalize) {
      double norm_sq = 0.0;
      for (double v : row) {
        norm_sq += v * v;
      }
      if (norm_sq > 0.0) {
        const double inv = 1.0 / std::sqrt(norm_sq);
        for (double& v : row) {
          v *= inv;
        }
      }
    }

    const size_t base = i * W;
    for (size_t j = 0; j < W; ++j) {
      out->SetNumeric(base + j, row[j]);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// SequencePoolOp
// ---------------------------------------------------------------------------

bool SequencePoolOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (spec.inputs.size() != 1) {
    if (error != nullptr) {
      *error = "sequence_pool requires exactly 1 input";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "sequence_pool requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::SequencePoolParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "sequence_pool requires SequencePoolParams";
    }
    return false;
  }
  if (params_.pool_types.empty()) {
    params_.pool_types.push_back(core::SequencePoolType::MEAN);
  }
  return true;
}

bool SequencePoolOp::Compute(const core::ExtractionBatchContext& ctx,
                             core::FeatureTensor* out,
                             std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t W = params_.pool_types.size();
  out->Allocate(
      dtype_,
      core::MakeOutputShape(B, static_cast<int64_t>(W), squeeze_unit_dim_));
  core::RawValue scratch;
  std::vector<double> values;

  for (size_t i = 0; i < B; ++i) {
    const size_t base = i * W;
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    const bool has_list =
        (val != nullptr) && val->AsDoubleList(&values) && !values.empty();
    if (!has_list) {
      for (size_t j = 0; j < W; ++j) {
        const double fill =
            (params_.pool_types[j] == core::SequencePoolType::COUNT)
                ? 0.0
                : params_.default_value;
        out->SetNumeric(base + j, fill);
      }
      continue;
    }

    size_t begin = 0;
    size_t end = values.size();
    if (params_.max_length > 0 && values.size() > params_.max_length) {
      if (params_.truncate_tail) {
        begin = values.size() - params_.max_length;
      } else {
        end = params_.max_length;
      }
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    double min_v = values[begin];
    double max_v = values[begin];
    size_t count = 0;
    for (size_t k = begin; k < end; ++k) {
      const double x = values[k];
      if (!std::isfinite(x)) {
        continue;
      }
      sum += x;
      sum_sq += x * x;
      if (count == 0) {
        min_v = x;
        max_v = x;
      } else {
        min_v = std::min(min_v, x);
        max_v = std::max(max_v, x);
      }
      ++count;
    }

    for (size_t j = 0; j < W; ++j) {
      double res = params_.default_value;
      switch (params_.pool_types[j]) {
        case core::SequencePoolType::MEAN:
          res = count > 0 ? (sum / static_cast<double>(count))
                          : params_.default_value;
          break;
        case core::SequencePoolType::SUM:
          res = count > 0 ? sum : params_.default_value;
          break;
        case core::SequencePoolType::MAX:
          res = count > 0 ? max_v : params_.default_value;
          break;
        case core::SequencePoolType::MIN:
          res = count > 0 ? min_v : params_.default_value;
          break;
        case core::SequencePoolType::COUNT:
          res = static_cast<double>(count);
          break;
        case core::SequencePoolType::L2_NORM:
          res = count > 0 ? std::sqrt(sum_sq) : params_.default_value;
          break;
      }
      out->SetNumeric(base + j, res);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// DenseVectorOp
// ---------------------------------------------------------------------------

bool DenseVectorOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (spec.inputs.size() != 1) {
    if (error != nullptr) {
      *error = "dense_vector requires exactly 1 input";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "dense_vector requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::DenseVectorParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "dense_vector requires DenseVectorParams";
    }
    return false;
  }
  if (params_.dim == 0) {
    if (error != nullptr) {
      *error = "dense_vector dim must be > 0";
    }
    return false;
  }
  return true;
}

bool DenseVectorOp::Compute(const core::ExtractionBatchContext& ctx,
                            core::FeatureTensor* out,
                            std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t D = params_.dim;
  out->Allocate(
      dtype_,
      core::MakeOutputShape(B, static_cast<int64_t>(D), squeeze_unit_dim_));
  core::RawValue scratch;
  std::vector<double> values;
  std::vector<double> row(D, params_.default_value);

  for (size_t i = 0; i < B; ++i) {
    std::fill(row.begin(), row.end(), params_.default_value);
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    if (val != nullptr && val->AsDoubleList(&values)) {
      const size_t copy_n = std::min(D, values.size());
      for (size_t j = 0; j < copy_n; ++j) {
        if (std::isfinite(values[j])) {
          row[j] = values[j];
        }
      }
    }

    if (params_.l2_normalize) {
      double norm_sq = 0.0;
      for (double v : row) {
        norm_sq += v * v;
      }
      if (norm_sq > 0.0) {
        const double inv = 1.0 / std::sqrt(norm_sq);
        for (double& v : row) {
          v *= inv;
        }
      }
    }

    const size_t base = i * D;
    for (size_t j = 0; j < D; ++j) {
      out->SetNumeric(base + j, row[j]);
    }
  }
  return true;
}

}  // namespace feature::ops
