#include "adapter/config_compiler.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include <google/protobuf/text_format.h>

namespace feature::adapter {
namespace {

bool ReadFileToString(const std::string& path,
                      std::string* content,
                      std::string* error) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    if (error != nullptr) {
      *error = "failed to open file: " + path;
    }
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  *content = oss.str();
  return true;
}

void ApplyServerConfigDefaults(ServerConfig* config) {
  auto* grpc = config->mutable_grpc();
  if (grpc->listen_address().empty()) {
    grpc->set_listen_address("0.0.0.0:8081");
  }
  if (grpc->max_receive_message_size_mb() <= 0) {
    grpc->set_max_receive_message_size_mb(16);
  }
  if (grpc->max_send_message_size_mb() <= 0) {
    grpc->set_max_send_message_size_mb(64);
  }

  auto* material = config->mutable_material();
  if (material->timeout_ms() <= 0) {
    material->set_timeout_ms(200);
  }
  if (material->retry_count() < 0) {
    material->set_retry_count(0);
  }
  if (material->max_batch_ids() <= 0) {
    material->set_max_batch_ids(500);
  }
  if (material->channel_pool_size() <= 0) {
    material->set_channel_pool_size(2);
  }

  auto* svc = config->mutable_service();
  if (svc->max_items_per_request() <= 0) {
    svc->set_max_items_per_request(1000);
  }
  if (svc->default_item_namespace().empty()) {
    svc->set_default_item_namespace("item");
  }
  if (svc->default_user_namespace().empty()) {
    svc->set_default_user_namespace("user");
  }
}

bool ValidateServerConfig(const ServerConfig& config, std::string* error) {
  if (config.material().target().empty()) {
    if (error != nullptr) {
      *error = "material.target must not be empty";
    }
    return false;
  }
  return true;
}

core::EntitySource ConvertSource(EntitySource src) {
  switch (src) {
    case ENTITY_USER:
      return core::EntitySource::USER;
    case ENTITY_CONTEXT:
      return core::EntitySource::CONTEXT;
    case ENTITY_DERIVED:
      return core::EntitySource::DERIVED;
    case ENTITY_ITEM:
    default:
      return core::EntitySource::ITEM;
  }
}

core::FeatureCategory ConvertCategory(FeatureCategory cat) {
  switch (cat) {
    case CATEGORY_MULTI_VALUE:
      return core::FeatureCategory::MULTI_VALUE;
    case CATEGORY_CROSS:
      return core::FeatureCategory::CROSS;
    case CATEGORY_DENSE_VECTOR:
      return core::FeatureCategory::DENSE_VECTOR;
    case CATEGORY_SINGLE_VALUE:
    default:
      return core::FeatureCategory::SINGLE_VALUE;
  }
}

core::MissingItemPolicy ConvertMissingPolicy(MissingItemPolicy p) {
  switch (p) {
    case MISSING_ITEM_SKIP:
      return core::MissingItemPolicy::SKIP;
    case MISSING_ITEM_FILL_DEFAULT:
    default:
      return core::MissingItemPolicy::FILL_DEFAULT;
  }
}

core::ScalarType ConvertDataType(inference::DataType dt) {
  return static_cast<core::ScalarType>(static_cast<int>(dt));
}

std::string InferOperatorType(const FeatureSpecConfig& cfg) {
  switch (cfg.op_param_case()) {
    case FeatureSpecConfig::kRawIdentity:
      return "raw_identity";
    case FeatureSpecConfig::kNumericTransform:
      return "numeric_transform";
    case FeatureSpecConfig::kBucketize:
      return "bucketize";
    case FeatureSpecConfig::kHashBucket:
      return "hash_bucket";
    case FeatureSpecConfig::kVocabLookup:
      return "vocab_lookup";
    case FeatureSpecConfig::kMultiHashBucket:
      return "multi_hash_bucket";
    case FeatureSpecConfig::kMultiVocabLookup:
      return "multi_vocab_lookup";
    case FeatureSpecConfig::kMultiHot:
      return "multi_hot";
    case FeatureSpecConfig::kSequencePool:
      return "sequence_pool";
    case FeatureSpecConfig::kDenseVector:
      return "dense_vector";
    case FeatureSpecConfig::kCrossHash:
      return "cross_hash";
    case FeatureSpecConfig::kCrossNumeric:
      return "cross_numeric";
    case FeatureSpecConfig::kCrossSetIntersect:
      return "cross_set_intersect";
    case FeatureSpecConfig::OP_PARAM_NOT_SET:
    default:
      return "";
  }
}

void ConvertOpParams(const FeatureSpecConfig& cfg, core::OperatorParams* out) {
  switch (cfg.op_param_case()) {
    case FeatureSpecConfig::kRawIdentity: {
      const auto& p = cfg.raw_identity();
      core::RawIdentityParams dst;
      dst.default_value = p.default_value();
      dst.default_string = p.default_string();
      dst.default_bool = p.default_bool();
      dst.apply_linear = p.apply_linear();
      dst.scale = p.scale();
      dst.offset = p.offset();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kNumericTransform: {
      const auto& p = cfg.numeric_transform();
      core::NumericTransformParams dst;
      dst.transform =
          static_cast<core::NumericTransformType>(static_cast<int>(p.transform()));
      dst.default_value = p.default_value();
      dst.has_clip_min = p.has_clip_min();
      dst.clip_min = p.clip_min();
      dst.has_clip_max = p.has_clip_max();
      dst.clip_max = p.clip_max();
      dst.scale = p.scale();
      dst.offset = p.offset();
      dst.mean = p.mean();
      dst.std = p.std();
      dst.min_val = p.min_val();
      dst.max_val = p.max_val();
      dst.log_scale = p.log_scale();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kBucketize: {
      const auto& p = cfg.bucketize();
      core::BucketizeParams dst;
      dst.boundaries.assign(p.boundaries().begin(), p.boundaries().end());
      dst.default_value = p.default_value();
      dst.missing_to_zero_bucket = p.missing_to_zero_bucket();
      dst.one_hot = p.one_hot();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kHashBucket: {
      const auto& p = cfg.hash_bucket();
      core::HashBucketParams dst;
      dst.num_buckets = p.num_buckets();
      dst.seed = p.seed();
      dst.id_offset = p.id_offset();
      dst.missing_id = p.missing_id();
      dst.prefix = p.prefix();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kVocabLookup: {
      const auto& p = cfg.vocab_lookup();
      core::VocabLookupParams dst;
      for (const auto& kv : p.vocab()) {
        dst.vocab.emplace(kv.first, kv.second);
      }
      dst.vocab_file = p.vocab_file();
      dst.missing_id = p.missing_id();
      dst.oov_id = p.oov_id();
      dst.hash_oov = p.hash_oov();
      dst.oov_buckets = p.oov_buckets();
      dst.oov_bucket_offset = p.oov_bucket_offset();
      dst.hash_seed = p.hash_seed();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kMultiHashBucket: {
      const auto& p = cfg.multi_hash_bucket();
      core::MultiHashBucketParams dst;
      dst.num_buckets = p.num_buckets();
      dst.max_length = p.max_length();
      dst.seed = p.seed();
      dst.id_offset = p.id_offset();
      dst.pad_id = p.pad_id();
      dst.delimiter = p.delimiter();
      dst.deduplicate = p.deduplicate();
      dst.truncate_tail = p.truncate_tail();
      dst.prefix = p.prefix();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kMultiVocabLookup: {
      const auto& p = cfg.multi_vocab_lookup();
      core::MultiVocabLookupParams dst;
      for (const auto& kv : p.vocab()) {
        dst.vocab.emplace(kv.first, kv.second);
      }
      dst.vocab_file = p.vocab_file();
      dst.max_length = p.max_length();
      dst.pad_id = p.pad_id();
      dst.oov_id = p.oov_id();
      dst.hash_oov = p.hash_oov();
      dst.oov_buckets = p.oov_buckets();
      dst.oov_bucket_offset = p.oov_bucket_offset();
      dst.hash_seed = p.hash_seed();
      dst.delimiter = p.delimiter();
      dst.deduplicate = p.deduplicate();
      dst.truncate_tail = p.truncate_tail();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kMultiHot: {
      const auto& p = cfg.multi_hot();
      core::MultiHotParams dst;
      dst.vocab_tokens.assign(p.vocab_tokens().begin(), p.vocab_tokens().end());
      dst.vocab_file = p.vocab_file();
      dst.delimiter = p.delimiter();
      dst.count_mode = p.count_mode();
      dst.l2_normalize = p.l2_normalize();
      dst.include_oov_slot = p.include_oov_slot();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kSequencePool: {
      const auto& p = cfg.sequence_pool();
      core::SequencePoolParams dst;
      for (int pt : p.pool_types()) {
        dst.pool_types.push_back(static_cast<core::SequencePoolType>(pt));
      }
      dst.default_value = p.default_value();
      dst.max_length = p.max_length();
      dst.truncate_tail = p.truncate_tail();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kDenseVector: {
      const auto& p = cfg.dense_vector();
      core::DenseVectorParams dst;
      dst.dim = p.dim();
      dst.default_value = p.default_value();
      dst.l2_normalize = p.l2_normalize();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kCrossHash: {
      const auto& p = cfg.cross_hash();
      core::CrossHashParams dst;
      dst.num_buckets = p.num_buckets();
      dst.seed = p.seed();
      dst.id_offset = p.id_offset();
      dst.missing_id = p.missing_id();
      dst.separator = p.separator().empty() ? "#" : p.separator();
      dst.max_length = p.max_length();
      dst.pad_id = p.pad_id();
      dst.max_combinations = p.max_combinations();
      dst.delimiter = p.delimiter();
      dst.deduplicate = p.deduplicate();
      dst.skip_if_any_missing = p.skip_if_any_missing();
      dst.include_field_names = p.include_field_names();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kCrossNumeric: {
      const auto& p = cfg.cross_numeric();
      core::CrossNumericParams dst;
      dst.op = static_cast<core::CrossNumericOpType>(static_cast<int>(p.op()));
      dst.epsilon = p.epsilon() > 0.0 ? p.epsilon() : 1e-8;
      dst.default_value = p.default_value();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::kCrossSetIntersect: {
      const auto& p = cfg.cross_set_intersect();
      core::CrossSetIntersectParams dst;
      dst.mode = static_cast<core::CrossSetMode>(static_cast<int>(p.mode()));
      dst.delimiter = p.delimiter();
      dst.max_length = p.max_length();
      dst.num_buckets = p.num_buckets();
      dst.seed = p.seed();
      dst.id_offset = p.id_offset();
      dst.pad_id = p.pad_id();
      dst.default_value = p.default_value();
      *out = std::move(dst);
      break;
    }
    case FeatureSpecConfig::OP_PARAM_NOT_SET:
    default:
      *out = std::monostate{};
      break;
  }
}

}  // namespace

bool LoadServerConfig(const std::string& path,
                      ServerConfig* config,
                      std::string* error) {
  if (config == nullptr) {
    if (error != nullptr) {
      *error = "config pointer is null";
    }
    return false;
  }
  std::string content;
  if (!ReadFileToString(path, &content, error)) {
    return false;
  }
  config->Clear();
  if (!google::protobuf::TextFormat::ParseFromString(content, config)) {
    if (error != nullptr) {
      *error = "failed to parse ServerConfig text proto: " + path;
    }
    return false;
  }
  ApplyServerConfigDefaults(config);
  return ValidateServerConfig(*config, error);
}

bool ConvertModelConfig(const ModelFeatureConfig& proto_cfg,
                        const std::string& default_item_namespace,
                        const std::string& default_user_namespace,
                        core::ModelPlanSpec* out,
                        std::string* error) {
  if (out == nullptr) {
    if (error != nullptr) {
      *error = "output ModelPlanSpec pointer is null";
    }
    return false;
  }

  core::ModelPlanSpec spec;
  spec.model_name = proto_cfg.model_name();
  spec.model_version = proto_cfg.model_version();
  spec.version_label = proto_cfg.version_label();
  spec.item_namespace = proto_cfg.item_namespace().empty()
                            ? default_item_namespace
                            : proto_cfg.item_namespace();
  spec.user_namespace = proto_cfg.user_namespace().empty()
                            ? default_user_namespace
                            : proto_cfg.user_namespace();
  spec.missing_item_policy =
      ConvertMissingPolicy(proto_cfg.missing_item_policy());
  spec.use_raw_input_contents = proto_cfg.use_raw_input_contents();
  spec.requested_outputs.assign(proto_cfg.requested_outputs().begin(),
                                proto_cfg.requested_outputs().end());

  spec.features.reserve(static_cast<size_t>(proto_cfg.features_size()));
  for (const auto& fcfg : proto_cfg.features()) {
    core::FeatureSpec fspec;
    fspec.name = fcfg.name();
    fspec.category = ConvertCategory(fcfg.category());
    fspec.operator_type = fcfg.operator_type().empty()
                              ? InferOperatorType(fcfg)
                              : fcfg.operator_type();
    if (fspec.operator_type.empty()) {
      if (error != nullptr) {
        *error = "feature '" + fcfg.name() +
                 "' must specify operator_type or op_param";
      }
      return false;
    }
    fspec.output_dtype = ConvertDataType(fcfg.output_dtype());
    fspec.squeeze_unit_dim = fcfg.squeeze_unit_dim();
    fspec.intermediate_only = fcfg.intermediate_only();
    fspec.inputs.reserve(static_cast<size_t>(fcfg.inputs_size()));
    for (const auto& in : fcfg.inputs()) {
      fspec.inputs.push_back({ConvertSource(in.source()), in.field()});
    }
    ConvertOpParams(fcfg, &fspec.params);
    spec.features.push_back(std::move(fspec));
  }

  spec.tensor_groups.reserve(static_cast<size_t>(proto_cfg.tensor_groups_size()));
  for (const auto& gcfg : proto_cfg.tensor_groups()) {
    core::TensorGroupSpec gspec;
    gspec.name = gcfg.name();
    gspec.feature_names.assign(gcfg.feature_names().begin(),
                               gcfg.feature_names().end());
    gspec.output_dtype = ConvertDataType(gcfg.output_dtype());
    spec.tensor_groups.push_back(std::move(gspec));
  }

  *out = std::move(spec);
  return true;
}

bool LoadModelConfigFile(const std::string& path,
                         const std::string& default_item_namespace,
                         const std::string& default_user_namespace,
                         std::shared_ptr<core::CompiledModelPlan>* out,
                         std::string* error) {
  std::string content;
  if (!ReadFileToString(path, &content, error)) {
    return false;
  }
  ModelFeatureConfig proto_cfg;
  if (!google::protobuf::TextFormat::ParseFromString(content, &proto_cfg)) {
    if (error != nullptr) {
      *error = "failed to parse ModelFeatureConfig text proto: " + path;
    }
    return false;
  }
  core::ModelPlanSpec spec;
  if (!ConvertModelConfig(proto_cfg, default_item_namespace,
                          default_user_namespace, &spec, error)) {
    return false;
  }
  return core::ExtractionEngine::CompileModel(spec, out, error);
}

bool LoadModelCatalog(const ServerConfig& config,
                      std::shared_ptr<ModelCatalog>* out,
                      std::string* error) {
  if (out == nullptr) {
    if (error != nullptr) {
      *error = "output catalog pointer is null";
    }
    return false;
  }

  std::vector<std::string> files;
  if (!config.models_config_dir().empty()) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists(config.models_config_dir(), ec) &&
        fs::is_directory(config.models_config_dir(), ec)) {
      for (const auto& entry :
           fs::directory_iterator(config.models_config_dir(), ec)) {
        if (!entry.is_regular_file()) {
          continue;
        }
        if (entry.path().extension() == ".pb_txt") {
          files.push_back(entry.path().string());
        }
      }
      if (ec) {
        if (error != nullptr) {
          *error = "failed to scan models_config_dir '" +
                   config.models_config_dir() + "': " + ec.message();
        }
        return false;
      }
    } else if (error != nullptr && config.model_config_files_size() == 0) {
      *error = "models_config_dir does not exist or is not a directory: " +
               config.models_config_dir();
      return false;
    }
  }
  for (const auto& f : config.model_config_files()) {
    files.push_back(f);
  }
  std::sort(files.begin(), files.end());

  auto catalog = std::make_shared<ModelCatalog>();
  const std::string& default_item_ns =
      config.service().default_item_namespace();
  const std::string& default_user_ns =
      config.service().default_user_namespace();

  for (const auto& path : files) {
    std::shared_ptr<core::CompiledModelPlan> plan;
    std::string model_err;
    if (!LoadModelConfigFile(path, default_item_ns, default_user_ns, &plan,
                             &model_err)) {
      if (error != nullptr) {
        *error = "failed to load model config '" + path + "': " + model_err;
      }
      return false;
    }
    if (catalog->count(plan->model_name) > 0) {
      if (error != nullptr) {
        *error = "duplicate model_name '" + plan->model_name +
                 "' found in '" + path + "'";
      }
      return false;
    }
    catalog->emplace(plan->model_name, std::move(plan));
  }

  *out = std::move(catalog);
  return true;
}

}  // namespace feature::adapter
