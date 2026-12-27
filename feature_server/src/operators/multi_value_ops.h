#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include "core/operator_base.h"

namespace feature::ops {

class MultiHashBucketOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "multi_hash_bucket"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override {
    return static_cast<int64_t>(params_.max_length);
  }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::INT64;
  bool squeeze_unit_dim_ = false;
  core::MultiHashBucketParams params_;
};

class MultiVocabLookupOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "multi_vocab_lookup"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override {
    return static_cast<int64_t>(params_.max_length);
  }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::INT64;
  bool squeeze_unit_dim_ = false;
  core::MultiVocabLookupParams params_;
  std::unordered_map<std::string, int64_t> vocab_;
};

class MultiHotOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "multi_hot"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return output_width_; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::MultiHotParams params_;
  std::unordered_map<std::string, size_t> token_to_slot_;
  int64_t output_width_ = 0;
  size_t oov_slot_ = 0;
};

class SequencePoolOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "sequence_pool"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override {
    return static_cast<int64_t>(params_.pool_types.size());
  }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::SequencePoolParams params_;
};

class DenseVectorOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "dense_vector"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override {
    return static_cast<int64_t>(params_.dim);
  }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef input_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::DenseVectorParams params_;
};

}  // namespace feature::ops
