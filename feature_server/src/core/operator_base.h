#pragma once

#include <cstdint>
#include <string>

#include "core/feature_types.h"

namespace feature::core {

class FeatureOperator {
 public:
  virtual ~FeatureOperator() = default;

  virtual std::string Type() const = 0;

  virtual bool Init(const FeatureSpec& spec, std::string* error) = 0;

  // Fixed per-item output width (e.g. 1 for scalar, K for multi-value/vector).
  virtual int64_t OutputFeatureWidth() const = 0;

  // Computes the output tensor for all rows in ctx.item_records.
  virtual bool Compute(const ExtractionBatchContext& ctx,
                       FeatureTensor* out,
                       std::string* error) const = 0;
};

}  // namespace feature::core
