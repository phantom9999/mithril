#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace feature::core {

// Mirrors inference::DataType in proto/data_type.proto.
enum class ScalarType : int {
  INVALID = 0,
  BOOL = 1,
  INT32 = 2,
  UINT32 = 3,
  INT64 = 4,
  UINT64 = 5,
  FLOAT = 6,
  DOUBLE = 7,
  STRING = 8,
  FP16 = 9,
  BF16 = 10,
};

size_t ScalarTypeByteSize(ScalarType dtype);
const char* ScalarTypeName(ScalarType dtype);
bool IsNumericScalarType(ScalarType dtype);

enum class EntitySource : int {
  ITEM = 0,
  USER = 1,
  CONTEXT = 2,
  DERIVED = 3,
};

enum class FeatureCategory : int {
  SINGLE_VALUE = 0,
  MULTI_VALUE = 1,
  CROSS = 2,
  DENSE_VECTOR = 3,
};

enum class MissingItemPolicy : int {
  FILL_DEFAULT = 0,
  SKIP = 1,
};

struct InputRef {
  EntitySource source = EntitySource::ITEM;
  std::string field;
};

// Unified raw feature value (decoupled from material::FeatureValue).
struct RawValue {
  using Variant = std::variant<
      std::monostate,
      int32_t,
      int64_t,
      uint32_t,
      uint64_t,
      float,
      double,
      bool,
      std::string,
      std::vector<int32_t>,
      std::vector<int64_t>,
      std::vector<uint32_t>,
      std::vector<uint64_t>,
      std::vector<float>,
      std::vector<double>,
      std::vector<bool>,
      std::vector<std::string>>;

  Variant data;

  bool IsMissing() const { return std::holds_alternative<std::monostate>(data); }
  bool IsList() const;

  bool AsDouble(double* out) const;
  bool AsInt64(int64_t* out) const;
  bool AsBool(bool* out) const;
  bool AsString(std::string* out) const;

  // Extracts tokens for multi-value/cross operators.
  // If value is a string scalar and delimiter is non-empty, splits by delimiter.
  // If value is any other scalar, returns a 1-element vector.
  bool AsStringList(const std::string& delimiter,
                    std::vector<std::string>* out) const;

  // Extracts numeric list (scalar returns 1-element vector).
  bool AsDoubleList(std::vector<double>* out) const;
};

struct EntityRecord {
  std::string id;
  std::unordered_map<std::string, RawValue> features;
};

// Flat row-major tensor produced by operators and tensor group concatenation.
// For ScalarType::FP16 and BF16, values are stored in float_data during
// operator execution and converted to 2-byte IEEE-754 bytes in TensorPacker.
struct FeatureTensor {
  std::string name;
  ScalarType dtype = ScalarType::INVALID;
  std::vector<int64_t> shape;

  std::vector<bool> bool_data;
  std::vector<int32_t> int32_data;
  std::vector<uint32_t> uint32_data;
  std::vector<int64_t> int64_data;
  std::vector<uint64_t> uint64_data;
  std::vector<float> float_data;
  std::vector<double> double_data;
  std::vector<std::string> string_data;

  int64_t NumElements() const;
  int64_t BatchSize() const;
  int64_t RowWidth() const;

  // Allocates backing storage matching dtype and shape.
  void Allocate(ScalarType target_dtype,
                const std::vector<int64_t>& target_shape);

  // Writes a numeric value at flat index (with static_cast to target dtype).
  void SetNumeric(size_t index, double value);
  // Reads a numeric value at flat index as double (returns false for STRING).
  bool GetNumeric(size_t index, double* out) const;
  // Writes a string value at flat index (only valid for STRING dtype).
  void SetString(size_t index, std::string value);

  // Reads a row as a RawValue (used for ENTITY_DERIVED downstream operators).
  bool ExtractRowAsRawValue(size_t row_idx, RawValue* out) const;
};

struct ExtractionBatchContext {
  // Length B; nullptr marks a missing item under FILL_DEFAULT policy.
  std::vector<const EntityRecord*> item_records;
  const EntityRecord* user_record = nullptr;
  const std::unordered_map<std::string, RawValue>* context_features = nullptr;
  std::unordered_map<std::string, const FeatureTensor*> derived_features;

  size_t BatchSize() const { return item_records.size(); }

  // Returns pointer to RawValue for item/user/context, or fills derived_scratch
  // and returns its address for DERIVED. Returns nullptr when missing.
  const RawValue* GetRawValue(const InputRef& ref,
                              size_t row_idx,
                              RawValue* derived_scratch) const;
};

// ---------------------------------------------------------------------------
// Operator parameter structs (mirror proto/feature_config.proto)
// ---------------------------------------------------------------------------

struct RawIdentityParams {
  double default_value = 0.0;
  std::string default_string;
  bool default_bool = false;
  bool apply_linear = false;
  double scale = 1.0;
  double offset = 0.0;
};

enum class NumericTransformType : int {
  NONE = 0,
  LINEAR = 1,
  ZSCORE = 2,
  MIN_MAX = 3,
  LOG1P = 4,
  SIGNED_LOG1P = 5,
  CLIP = 6,
};

struct NumericTransformParams {
  NumericTransformType transform = NumericTransformType::NONE;
  double default_value = 0.0;
  bool has_clip_min = false;
  double clip_min = 0.0;
  bool has_clip_max = false;
  double clip_max = 0.0;
  double scale = 1.0;
  double offset = 0.0;
  double mean = 0.0;
  double std = 1.0;
  double min_val = 0.0;
  double max_val = 1.0;
  double log_scale = 1.0;
};

struct BucketizeParams {
  std::vector<double> boundaries;
  double default_value = 0.0;
  bool missing_to_zero_bucket = false;
  bool one_hot = false;
};

struct HashBucketParams {
  uint64_t num_buckets = 0;
  uint64_t seed = 0;
  uint64_t id_offset = 0;
  uint64_t missing_id = 0;
  std::string prefix;
};

struct VocabLookupParams {
  std::unordered_map<std::string, int64_t> vocab;
  std::string vocab_file;
  int64_t missing_id = 0;
  int64_t oov_id = 0;
  bool hash_oov = false;
  uint64_t oov_buckets = 0;
  uint64_t oov_bucket_offset = 0;
  uint64_t hash_seed = 0;
};

struct MultiHashBucketParams {
  uint64_t num_buckets = 0;
  uint32_t max_length = 1;
  uint64_t seed = 0;
  uint64_t id_offset = 0;
  uint64_t pad_id = 0;
  std::string delimiter;
  bool deduplicate = false;
  bool truncate_tail = false;
  std::string prefix;
};

struct MultiVocabLookupParams {
  std::unordered_map<std::string, int64_t> vocab;
  std::string vocab_file;
  uint32_t max_length = 1;
  int64_t pad_id = 0;
  int64_t oov_id = 0;
  bool hash_oov = false;
  uint64_t oov_buckets = 0;
  uint64_t oov_bucket_offset = 0;
  uint64_t hash_seed = 0;
  std::string delimiter;
  bool deduplicate = false;
  bool truncate_tail = false;
};

struct MultiHotParams {
  std::vector<std::string> vocab_tokens;
  std::string vocab_file;
  std::string delimiter;
  bool count_mode = false;
  bool l2_normalize = false;
  bool include_oov_slot = false;
};

enum class SequencePoolType : int {
  MEAN = 0,
  SUM = 1,
  MAX = 2,
  MIN = 3,
  COUNT = 4,
  L2_NORM = 5,
};

struct SequencePoolParams {
  std::vector<SequencePoolType> pool_types;
  double default_value = 0.0;
  uint32_t max_length = 0;
  bool truncate_tail = false;
};

struct DenseVectorParams {
  uint32_t dim = 0;
  double default_value = 0.0;
  bool l2_normalize = false;
};

struct CrossHashParams {
  uint64_t num_buckets = 0;
  uint64_t seed = 0;
  uint64_t id_offset = 0;
  uint64_t missing_id = 0;
  std::string separator = "#";
  uint32_t max_length = 1;
  uint64_t pad_id = 0;
  uint32_t max_combinations = 0;
  std::string delimiter;
  bool deduplicate = false;
  bool skip_if_any_missing = true;
  bool include_field_names = false;
};

enum class CrossNumericOpType : int {
  ADD = 0,
  SUB = 1,
  MUL = 2,
  DIV = 3,
  ABS_DIFF = 4,
  RATIO_DIFF = 5,
  DOT_PRODUCT = 6,
  COSINE_SIMILARITY = 7,
};

struct CrossNumericParams {
  CrossNumericOpType op = CrossNumericOpType::ADD;
  double epsilon = 1e-8;
  double default_value = 0.0;
};

enum class CrossSetMode : int {
  COUNT = 0,
  JACCARD = 1,
  HIT_FLAG = 2,
  OVERLAP_LEFT = 3,
  OVERLAP_RIGHT = 4,
  INTERSECT_HASH_IDS = 5,
};

struct CrossSetIntersectParams {
  CrossSetMode mode = CrossSetMode::COUNT;
  std::string delimiter;
  uint32_t max_length = 1;
  uint64_t num_buckets = 0;
  uint64_t seed = 0;
  uint64_t id_offset = 0;
  uint64_t pad_id = 0;
  double default_value = 0.0;
};

using OperatorParams = std::variant<
    std::monostate,
    RawIdentityParams,
    NumericTransformParams,
    BucketizeParams,
    HashBucketParams,
    VocabLookupParams,
    MultiHashBucketParams,
    MultiVocabLookupParams,
    MultiHotParams,
    SequencePoolParams,
    DenseVectorParams,
    CrossHashParams,
    CrossNumericParams,
    CrossSetIntersectParams>;

struct FeatureSpec {
  std::string name;
  FeatureCategory category = FeatureCategory::SINGLE_VALUE;
  std::string operator_type;
  std::vector<InputRef> inputs;
  ScalarType output_dtype = ScalarType::FLOAT;
  bool squeeze_unit_dim = false;
  bool intermediate_only = false;
  OperatorParams params;
};

struct TensorGroupSpec {
  std::string name;
  std::vector<std::string> feature_names;
  ScalarType output_dtype = ScalarType::FLOAT;
};

struct ModelPlanSpec {
  std::string model_name;
  uint64_t model_version = 0;
  std::string version_label;
  std::string item_namespace;
  std::string user_namespace;
  MissingItemPolicy missing_item_policy = MissingItemPolicy::FILL_DEFAULT;
  bool use_raw_input_contents = false;
  std::vector<FeatureSpec> features;
  std::vector<TensorGroupSpec> tensor_groups;
  std::vector<std::string> requested_outputs;
};

// Shared helper to compute output tensor shape given batch size, width, and flag.
std::vector<int64_t> MakeOutputShape(size_t batch_size,
                                     int64_t feature_width,
                                     bool squeeze_unit_dim);

// Loads vocab tokens from a text file.
// Each non-empty, non-comment ('#') line can be either:
//   "<token>\t<id>" or "<token> <id>" -> explicit mapping
//   "<token>" -> auto-assigned id starting at start_id_if_implicit
bool LoadVocabFile(const std::string& path,
                   std::unordered_map<std::string, int64_t>* vocab,
                   std::vector<std::string>* ordered_tokens,
                   int64_t start_id_if_implicit,
                   std::string* error);

}  // namespace feature::core
