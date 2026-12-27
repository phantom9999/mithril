#include "adapter/material_adapter.h"

namespace feature::adapter {

bool ConvertMaterialValue(const material::FeatureValue& src,
                          core::RawValue* dst) {
  if (dst == nullptr) {
    return false;
  }
  switch (src.value_case()) {
    case material::FeatureValue::kInt32Val:
      dst->data = src.int32_val();
      return true;
    case material::FeatureValue::kInt64Val:
      dst->data = src.int64_val();
      return true;
    case material::FeatureValue::kUint32Val:
      dst->data = src.uint32_val();
      return true;
    case material::FeatureValue::kUint64Val:
      dst->data = src.uint64_val();
      return true;
    case material::FeatureValue::kFloatVal:
      dst->data = src.float_val();
      return true;
    case material::FeatureValue::kDoubleVal:
      dst->data = src.double_val();
      return true;
    case material::FeatureValue::kBoolVal:
      dst->data = src.bool_val();
      return true;
    case material::FeatureValue::kStringVal:
      dst->data = src.string_val();
      return true;
    case material::FeatureValue::kBytesVal:
      dst->data = src.bytes_val();
      return true;
    case material::FeatureValue::kInt32List:
      dst->data = std::vector<int32_t>(src.int32_list().values().begin(),
                                       src.int32_list().values().end());
      return true;
    case material::FeatureValue::kInt64List:
      dst->data = std::vector<int64_t>(src.int64_list().values().begin(),
                                       src.int64_list().values().end());
      return true;
    case material::FeatureValue::kUint32List:
      dst->data = std::vector<uint32_t>(src.uint32_list().values().begin(),
                                        src.uint32_list().values().end());
      return true;
    case material::FeatureValue::kUint64List:
      dst->data = std::vector<uint64_t>(src.uint64_list().values().begin(),
                                        src.uint64_list().values().end());
      return true;
    case material::FeatureValue::kFloatList:
      dst->data = std::vector<float>(src.float_list().values().begin(),
                                     src.float_list().values().end());
      return true;
    case material::FeatureValue::kDoubleList:
      dst->data = std::vector<double>(src.double_list().values().begin(),
                                      src.double_list().values().end());
      return true;
    case material::FeatureValue::kBoolList:
      dst->data = std::vector<bool>(src.bool_list().values().begin(),
                                    src.bool_list().values().end());
      return true;
    case material::FeatureValue::kStringList:
      dst->data = std::vector<std::string>(src.string_list().values().begin(),
                                           src.string_list().values().end());
      return true;
    case material::FeatureValue::kBytesList:
      dst->data = std::vector<std::string>(src.bytes_list().values().begin(),
                                           src.bytes_list().values().end());
      return true;
    case material::FeatureValue::VALUE_NOT_SET:
    default:
      dst->data = std::monostate{};
      return false;
  }
}

void ConvertMaterialItem(const material::MaterialItem& src,
                         core::EntityRecord* dst) {
  if (dst == nullptr) {
    return;
  }
  dst->id = src.id();
  dst->features.clear();
  dst->features.reserve(static_cast<size_t>(src.features_size()));
  for (const auto& kv : src.features()) {
    core::RawValue raw;
    if (ConvertMaterialValue(kv.second, &raw)) {
      dst->features.emplace(kv.first, std::move(raw));
    }
  }
}

void ConvertContextMap(
    const google::protobuf::Map<std::string, material::FeatureValue>& src,
    std::unordered_map<std::string, core::RawValue>* dst) {
  if (dst == nullptr) {
    return;
  }
  dst->clear();
  dst->reserve(static_cast<size_t>(src.size()));
  for (const auto& kv : src) {
    core::RawValue raw;
    if (ConvertMaterialValue(kv.second, &raw)) {
      dst->emplace(kv.first, std::move(raw));
    }
  }
}

}  // namespace feature::adapter
