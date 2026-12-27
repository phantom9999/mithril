#include "operators/register_all_ops.h"

#include <memory>
#include <mutex>

#include "core/operator_registry.h"
#include "operators/cross_ops.h"
#include "operators/multi_value_ops.h"
#include "operators/single_value_ops.h"

namespace feature::ops {

void RegisterAllBuiltinOperators() {
  static std::once_flag once_flag;
  std::call_once(once_flag, []() {
    auto& reg = core::OperatorRegistry::Instance();

    // Single-value operators (5)
    reg.Register("raw_identity", []() {
      return std::make_unique<RawIdentityOp>();
    });
    reg.Register("numeric_transform", []() {
      return std::make_unique<NumericTransformOp>();
    });
    reg.Register("bucketize", []() {
      return std::make_unique<BucketizeOp>();
    });
    reg.Register("hash_bucket", []() {
      return std::make_unique<HashBucketOp>();
    });
    reg.Register("vocab_lookup", []() {
      return std::make_unique<VocabLookupOp>();
    });

    // Multi-value operators (5)
    reg.Register("multi_hash_bucket", []() {
      return std::make_unique<MultiHashBucketOp>();
    });
    reg.Register("multi_vocab_lookup", []() {
      return std::make_unique<MultiVocabLookupOp>();
    });
    reg.Register("multi_hot", []() {
      return std::make_unique<MultiHotOp>();
    });
    reg.Register("sequence_pool", []() {
      return std::make_unique<SequencePoolOp>();
    });
    reg.Register("dense_vector", []() {
      return std::make_unique<DenseVectorOp>();
    });

    // Cross operators (3)
    reg.Register("cross_hash", []() {
      return std::make_unique<CrossHashOp>();
    });
    reg.Register("cross_numeric", []() {
      return std::make_unique<CrossNumericOp>();
    });
    reg.Register("cross_set_intersect", []() {
      return std::make_unique<CrossSetIntersectOp>();
    });
  });
}

}  // namespace feature::ops
