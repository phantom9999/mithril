#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/operator_base.h"

namespace feature::ops {

class CrossHashOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "cross_hash"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override {
    return static_cast<int64_t>(params_.max_length);
  }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  std::vector<core::InputRef> inputs_;
  core::ScalarType dtype_ = core::ScalarType::INT64;
  bool squeeze_unit_dim_ = false;
  core::CrossHashParams params_;
};

class CrossNumericOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "cross_numeric"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return 1; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef lhs_;
  core::InputRef rhs_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::CrossNumericParams params_;
};

class CrossSetIntersectOp final : public core::FeatureOperator {
 public:
  std::string Type() const override { return "cross_set_intersect"; }
  bool Init(const core::FeatureSpec& spec, std::string* error) override;
  int64_t OutputFeatureWidth() const override { return output_width_; }
  bool Compute(const core::ExtractionBatchContext& ctx,
               core::FeatureTensor* out,
               std::string* error) const override;

 private:
  core::InputRef lhs_;
  core::InputRef rhs_;
  core::ScalarType dtype_ = core::ScalarType::FLOAT;
  bool squeeze_unit_dim_ = false;
  core::CrossSetIntersectParams params_;
  int64_t output_width_ = 1;
};

}  // namespace feature::ops
