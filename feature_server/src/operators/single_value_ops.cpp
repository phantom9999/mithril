#include "operators/single_value_ops.h"

#include <algorithm>
#include <cmath>

#include "common/hash_utils.h"

namespace feature::ops {
namespace {

bool ValidateSingleInput(const core::FeatureSpec& spec,
                         const char* op_name,
                         std::string* error) {
  if (spec.inputs.size() != 1) {
    if (error != nullptr) {
      *error = std::string(op_name) + " requires exactly 1 input";
    }
    return false;
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// RawIdentityOp
// ---------------------------------------------------------------------------

bool RawIdentityOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (!ValidateSingleInput(spec, "raw_identity", error)) {
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::RawIdentityParams>(&spec.params)) {
    params_ = *p;
  } else if (!std::holds_alternative<std::monostate>(spec.params)) {
    if (error != nullptr) {
      *error = "raw_identity received incompatible params";
    }
    return false;
  }
  return true;
}

bool RawIdentityOp::Compute(const core::ExtractionBatchContext& ctx,
                            core::FeatureTensor* out,
                            std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  out->Allocate(dtype_, core::MakeOutputShape(B, 1, squeeze_unit_dim_));
  core::RawValue scratch;

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    if (dtype_ == core::ScalarType::STRING) {
      std::string s = params_.default_string;
      if (val != nullptr) {
        std::string parsed;
        if (val->AsString(&parsed)) {
          s = std::move(parsed);
        }
      }
      out->SetString(i, std::move(s));
      continue;
    }

    if (dtype_ == core::ScalarType::BOOL) {
      bool b = params_.default_bool;
      if (val != nullptr) {
        bool parsed = false;
        if (val->AsBool(&parsed)) {
          b = parsed;
        }
      }
      out->bool_data[i] = b;
      continue;
    }

    double v = params_.default_value;
    if (val != nullptr) {
      double parsed = 0.0;
      if (val->AsDouble(&parsed)) {
        v = parsed;
      }
    }
    if (params_.apply_linear) {
      v = v * params_.scale + params_.offset;
    }
    out->SetNumeric(i, v);
  }
  return true;
}

// ---------------------------------------------------------------------------
// NumericTransformOp
// ---------------------------------------------------------------------------

bool NumericTransformOp::Init(const core::FeatureSpec& spec,
                              std::string* error) {
  if (!ValidateSingleInput(spec, "numeric_transform", error)) {
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "numeric_transform requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::NumericTransformParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "numeric_transform requires NumericTransformParams";
    }
    return false;
  }
  if (params_.transform == core::NumericTransformType::ZSCORE &&
      params_.std == 0.0) {
    if (error != nullptr) {
      *error = "numeric_transform ZSCORE requires non-zero std";
    }
    return false;
  }
  if (params_.transform == core::NumericTransformType::MIN_MAX &&
      params_.max_val <= params_.min_val) {
    if (error != nullptr) {
      *error = "numeric_transform MIN_MAX requires max_val > min_val";
    }
    return false;
  }
  if (params_.has_clip_min && params_.has_clip_max &&
      params_.clip_min > params_.clip_max) {
    if (error != nullptr) {
      *error = "numeric_transform clip_min must be <= clip_max";
    }
    return false;
  }
  if (params_.log_scale == 0.0) {
    params_.log_scale = 1.0;
  }
  return true;
}

bool NumericTransformOp::Compute(const core::ExtractionBatchContext& ctx,
                                 core::FeatureTensor* out,
                                 std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  out->Allocate(dtype_, core::MakeOutputShape(B, 1, squeeze_unit_dim_));
  core::RawValue scratch;

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    double x = params_.default_value;
    bool has_value = false;
    if (val != nullptr) {
      double parsed = 0.0;
      if (val->AsDouble(&parsed) && std::isfinite(parsed)) {
        x = parsed;
        has_value = true;
      }
    }

    double y = x;
    if (has_value) {
      switch (params_.transform) {
        case core::NumericTransformType::LINEAR:
          y = x * params_.scale + params_.offset;
          break;
        case core::NumericTransformType::ZSCORE:
          y = (x - params_.mean) / params_.std;
          break;
        case core::NumericTransformType::MIN_MAX:
          y = (x - params_.min_val) / (params_.max_val - params_.min_val);
          break;
        case core::NumericTransformType::LOG1P:
          y = std::log1p(std::max(0.0, x)) * params_.log_scale;
          break;
        case core::NumericTransformType::SIGNED_LOG1P: {
          const double sign = x < 0.0 ? -1.0 : 1.0;
          y = sign * std::log1p(std::fabs(x)) * params_.log_scale;
          break;
        }
        case core::NumericTransformType::CLIP:
        case core::NumericTransformType::NONE:
        default:
          y = x;
          break;
      }
    }

    if (params_.has_clip_min && y < params_.clip_min) {
      y = params_.clip_min;
    }
    if (params_.has_clip_max && y > params_.clip_max) {
      y = params_.clip_max;
    }
    out->SetNumeric(i, y);
  }
  return true;
}

// ---------------------------------------------------------------------------
// BucketizeOp
// ---------------------------------------------------------------------------

bool BucketizeOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (!ValidateSingleInput(spec, "bucketize", error)) {
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "bucketize requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::BucketizeParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "bucketize requires BucketizeParams";
    }
    return false;
  }
  if (params_.boundaries.empty()) {
    if (error != nullptr) {
      *error = "bucketize requires non-empty boundaries";
    }
    return false;
  }
  for (size_t i = 1; i < params_.boundaries.size(); ++i) {
    if (!(params_.boundaries[i] > params_.boundaries[i - 1])) {
      if (error != nullptr) {
        *error = "bucketize boundaries must be strictly increasing";
      }
      return false;
    }
  }
  output_width_ =
      params_.one_hot ? static_cast<int64_t>(params_.boundaries.size() + 1) : 1;
  return true;
}

bool BucketizeOp::Compute(const core::ExtractionBatchContext& ctx,
                          core::FeatureTensor* out,
                          std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  out->Allocate(
      dtype_, core::MakeOutputShape(B, output_width_, squeeze_unit_dim_));
  core::RawValue scratch;

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    double x = params_.default_value;
    bool missing = true;
    if (val != nullptr) {
      double parsed = 0.0;
      if (val->AsDouble(&parsed) && !std::isnan(parsed)) {
        x = parsed;
        missing = false;
      }
    }

    size_t bucket = 0;
    if (missing && params_.missing_to_zero_bucket) {
      bucket = 0;
    } else {
      auto it = std::upper_bound(params_.boundaries.begin(),
                                 params_.boundaries.end(), x);
      bucket = static_cast<size_t>(it - params_.boundaries.begin());
    }

    if (params_.one_hot) {
      const size_t base = i * static_cast<size_t>(output_width_);
      out->SetNumeric(base + bucket, 1.0);
    } else {
      out->SetNumeric(i, static_cast<double>(bucket));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// HashBucketOp
// ---------------------------------------------------------------------------

bool HashBucketOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (!ValidateSingleInput(spec, "hash_bucket", error)) {
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "hash_bucket requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::HashBucketParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "hash_bucket requires HashBucketParams";
    }
    return false;
  }
  if (params_.num_buckets == 0) {
    if (error != nullptr) {
      *error = "hash_bucket num_buckets must be > 0";
    }
    return false;
  }
  return true;
}

bool HashBucketOp::Compute(const core::ExtractionBatchContext& ctx,
                           core::FeatureTensor* out,
                           std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  out->Allocate(dtype_, core::MakeOutputShape(B, 1, squeeze_unit_dim_));
  core::RawValue scratch;
  std::string token;

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    uint64_t id = params_.missing_id;
    if (val != nullptr && val->AsString(&token) && !token.empty()) {
      id = common::HashToken(params_.prefix, token, params_.num_buckets,
                             params_.seed, params_.id_offset);
    }
    if (dtype_ == core::ScalarType::UINT64) {
      out->uint64_data[i] = id;
    } else if (dtype_ == core::ScalarType::INT64) {
      out->int64_data[i] = static_cast<int64_t>(id);
    } else {
      out->SetNumeric(i, static_cast<double>(id));
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// VocabLookupOp
// ---------------------------------------------------------------------------

bool VocabLookupOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (!ValidateSingleInput(spec, "vocab_lookup", error)) {
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "vocab_lookup requires numeric output_dtype";
    }
    return false;
  }
  input_ = spec.inputs[0];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::VocabLookupParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "vocab_lookup requires VocabLookupParams";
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
      *error = "vocab_lookup hash_oov requires oov_buckets > 0";
    }
    return false;
  }
  return true;
}

bool VocabLookupOp::Compute(const core::ExtractionBatchContext& ctx,
                            core::FeatureTensor* out,
                            std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  out->Allocate(dtype_, core::MakeOutputShape(B, 1, squeeze_unit_dim_));
  core::RawValue scratch;
  std::string token;

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* val = ctx.GetRawValue(input_, i, &scratch);
    int64_t id = params_.missing_id;
    if (val != nullptr && val->AsString(&token) && !token.empty()) {
      auto it = vocab_.find(token);
      if (it != vocab_.end()) {
        id = it->second;
      } else if (params_.hash_oov) {
        id = static_cast<int64_t>(common::HashToBucket(
            token, params_.oov_buckets, params_.hash_seed,
            params_.oov_bucket_offset));
      } else {
        id = params_.oov_id;
      }
    }
    if (dtype_ == core::ScalarType::INT64) {
      out->int64_data[i] = id;
    } else if (dtype_ == core::ScalarType::UINT64) {
      out->uint64_data[i] = static_cast<uint64_t>(id);
    } else {
      out->SetNumeric(i, static_cast<double>(id));
    }
  }
  return true;
}

}  // namespace feature::ops
