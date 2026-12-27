#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include "core/operator_base.h"

namespace feature::ops {

class RawIdentityOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "raw_identity"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return 1; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::RawIdentityParams params_;
};

class NumericTransformOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "numeric_transform"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return 1; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::NumericTransformParams params_;
};

class BucketizeOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "bucketize"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return output_width_; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::INT64;
  bool squeeze_unit_dim_ = false;
  core::BucketizeParams params_;
  int64_t output_width_ = 1;
};

class HashBucketOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "hash_bucket"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return 1; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::INT64;
  bool squeeze_unit_dim_ = false;
  core::HashBucketParams params_;
};

class VocabLookupOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "vocab_lookup"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return 1; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::INT64;
  bool squeeze_unit_dim_ = false;
  core::VocabLookupParams params_;
  std::unordered_map<std::string, int64_t> vocab_;
};

}  // namespace feature::ops
