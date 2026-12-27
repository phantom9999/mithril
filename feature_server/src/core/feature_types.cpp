#include "core/feature_types.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <type_traits>

#include "common/string_utils.h"

namespace feature::core {

size_t ScalarTypeByteSize(ScalarType dtype) {
  switch (dtype) {
    case ScalarType::BOOL:
      return sizeof(bool);
    case ScalarType::INT32:
      return sizeof(int32_t);
    case ScalarType::UINT32:
      return sizeof(uint32_t);
    case ScalarType::INT64:
      return sizeof(int64_t);
    case ScalarType::UINT64:
      return sizeof(uint64_t);
    case ScalarType::FLOAT:
      return sizeof(float);
    case ScalarType::DOUBLE:
      return sizeof(double);
    case ScalarType::FP16:
      return 2;
    case ScalarType::BF16:
      return 2;
    case ScalarType::STRING:
    case ScalarType::INVALID:
    default:
      return 0;
  }
}

const char* ScalarTypeName(ScalarType dtype) {
  switch (dtype) {
    case ScalarType::BOOL:
      return "DT_BOOL";
    case ScalarType::INT32:
      return "DT_INT32";
    case ScalarType::UINT32:
      return "DT_UINT32";
    case ScalarType::INT64:
      return "DT_INT64";
    case ScalarType::UINT64:
      return "DT_UINT64";
    case ScalarType::FLOAT:
      return "DT_FLOAT";
    case ScalarType::DOUBLE:
      return "DT_DOUBLE";
    case ScalarType::STRING:
      return "DT_STRING";
    case ScalarType::FP16:
      return "DT_FP16";
    case ScalarType::BF16:
      return "DT_BF16";
    case ScalarType::INVALID:
    default:
      return "DT_INVALID";
  }
}

bool IsNumericScalarType(ScalarType dtype) {
  return dtype != ScalarType::INVALID && dtype != ScalarType::STRING;
}

bool RawValue::IsList() const {
  return std::holds_alternative<std::vector<int32_t>>(data) ||
         std::holds_alternative<std::vector<int64_t>>(data) ||
         std::holds_alternative<std::vector<uint32_t>>(data) ||
         std::holds_alternative<std::vector<uint64_t>>(data) ||
         std::holds_alternative<std::vector<float>>(data) ||
         std::holds_alternative<std::vector<double>>(data) ||
         std::holds_alternative<std::vector<bool>>(data) ||
         std::holds_alternative<std::vector<std::string>>(data);
}

bool RawValue::AsDouble(double* out) const {
  if (out == nullptr) {
    return false;
  }
  return std::visit(
      [out](const auto& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return false;
        } else if constexpr (std::is_same_v<T, bool>) {
          *out = v ? 1.0 : 0.0;
          return true;
        } else if constexpr (std::is_arithmetic_v<T>) {
          *out = static_cast<double>(v);
          return true;
        } else if constexpr (std::is_same_v<T, std::string>) {
          return common::ParseDouble(v, out);
        } else {
          return false;
        }
      },
      data);
}

bool RawValue::AsInt64(int64_t* out) const {
  if (out == nullptr) {
    return false;
  }
  return std::visit(
      [out](const auto& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return false;
        } else if constexpr (std::is_same_v<T, bool>) {
          *out = v ? 1 : 0;
          return true;
        } else if constexpr (std::is_integral_v<T>) {
          *out = static_cast<int64_t>(v);
          return true;
        } else if constexpr (std::is_floating_point_v<T>) {
          *out = static_cast<int64_t>(std::llround(v));
          return true;
        } else if constexpr (std::is_same_v<T, std::string>) {
          return common::ParseInt64(v, out);
        } else {
          return false;
        }
      },
      data);
}

bool RawValue::AsBool(bool* out) const {
  if (out == nullptr) {
    return false;
  }
  return std::visit(
      [out](const auto& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return false;
        } else if constexpr (std::is_same_v<T, bool>) {
          *out = v;
          return true;
        } else if constexpr (std::is_arithmetic_v<T>) {
          *out = (v != 0);
          return true;
        } else if constexpr (std::is_same_v<T, std::string>) {
          const std::string_view t = common::Trim(v);
          if (t == "1" || t == "true" || t == "TRUE" || t == "True") {
            *out = true;
            return true;
          }
          if (t == "0" || t == "false" || t == "FALSE" || t == "False") {
            *out = false;
            return true;
          }
          return false;
        } else {
          return false;
        }
      },
      data);
}

bool RawValue::AsString(std::string* out) const {
  if (out == nullptr) {
    return false;
  }
  return std::visit(
      [out](const auto& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return false;
        } else if constexpr (std::is_same_v<T, std::string>) {
          *out = v;
          return true;
        } else if constexpr (std::is_same_v<T, bool>) {
          *out = v ? "1" : "0";
          return true;
        } else if constexpr (std::is_integral_v<T>) {
          *out = std::to_string(v);
          return true;
        } else if constexpr (std::is_floating_point_v<T>) {
          *out = common::FormatDoubleCanonical(static_cast<double>(v));
          return true;
        } else {
          return false;
        }
      },
      data);
}

bool RawValue::AsStringList(const std::string& delimiter,
                            std::vector<std::string>* out) const {
  if (out == nullptr) {
    return false;
  }
  out->clear();
  return std::visit(
      [&delimiter, out](const auto& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return false;
        } else if constexpr (std::is_same_v<T, std::string>) {
          if (!delimiter.empty()) {
            *out = common::SplitString(v, delimiter, true);
          } else if (!v.empty()) {
            out->push_back(v);
          }
          return true;
        } else if constexpr (std::is_same_v<T, bool>) {
          out->emplace_back(v ? "1" : "0");
          return true;
        } else if constexpr (std::is_integral_v<T>) {
          out->push_back(std::to_string(v));
          return true;
        } else if constexpr (std::is_floating_point_v<T>) {
          out->push_back(common::FormatDoubleCanonical(static_cast<double>(v)));
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
          *out = v;
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<bool>>) {
          out->reserve(v.size());
          for (bool elem : v) {
            out->emplace_back(elem ? "1" : "0");
          }
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<int32_t>> ||
                             std::is_same_v<T, std::vector<int64_t>> ||
                             std::is_same_v<T, std::vector<uint32_t>> ||
                             std::is_same_v<T, std::vector<uint64_t>>) {
          out->reserve(v.size());
          for (auto elem : v) {
            out->push_back(std::to_string(elem));
          }
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<float>> ||
                             std::is_same_v<T, std::vector<double>>) {
          out->reserve(v.size());
          for (auto elem : v) {
            out->push_back(
                common::FormatDoubleCanonical(static_cast<double>(elem)));
          }
          return true;
        } else {
          return false;
        }
      },
      data);
}

bool RawValue::AsDoubleList(std::vector<double>* out) const {
  if (out == nullptr) {
    return false;
  }
  out->clear();
  return std::visit(
      [out](const auto& v) -> bool {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return false;
        } else if constexpr (std::is_same_v<T, bool>) {
          out->push_back(v ? 1.0 : 0.0);
          return true;
        } else if constexpr (std::is_arithmetic_v<T>) {
          out->push_back(static_cast<double>(v));
          return true;
        } else if constexpr (std::is_same_v<T, std::string>) {
          double d = 0.0;
          if (!common::ParseDouble(v, &d)) {
            return false;
          }
          out->push_back(d);
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<bool>>) {
          out->reserve(v.size());
          for (bool elem : v) {
            out->push_back(elem ? 1.0 : 0.0);
          }
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<int32_t>> ||
                             std::is_same_v<T, std::vector<int64_t>> ||
                             std::is_same_v<T, std::vector<uint32_t>> ||
                             std::is_same_v<T, std::vector<uint64_t>> ||
                             std::is_same_v<T, std::vector<float>> ||
                             std::is_same_v<T, std::vector<double>>) {
          out->reserve(v.size());
          for (auto elem : v) {
            out->push_back(static_cast<double>(elem));
          }
          return true;
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
          out->reserve(v.size());
          for (const auto& elem : v) {
            double d = 0.0;
            if (!common::ParseDouble(elem, &d)) {
              return false;
            }
            out->push_back(d);
          }
          return true;
        } else {
          return false;
        }
      },
      data);
}

int64_t FeatureTensor::NumElements() const {
  if (shape.empty()) {
    return 0;
  }
  int64_t prod = 1;
  for (int64_t d : shape) {
    if (d <= 0) {
      return 0;
    }
    prod *= d;
  }
  return prod;
}

int64_t FeatureTensor::BatchSize() const {
  return shape.empty() ? 0 : shape[0];
}

int64_t FeatureTensor::RowWidth() const {
  if (shape.empty()) {
    return 0;
  }
  if (shape.size() == 1) {
    return 1;
  }
  int64_t width = 1;
  for (size_t i = 1; i < shape.size(); ++i) {
    width *= shape[i];
  }
  return width;
}

void FeatureTensor::Allocate(ScalarType target_dtype,
                             const std::vector<int64_t>& target_shape) {
  dtype = target_dtype;
  shape = target_shape;

  bool_data.clear();
  int32_data.clear();
  uint32_data.clear();
  int64_data.clear();
  uint64_data.clear();
  float_data.clear();
  double_data.clear();
  string_data.clear();

  const size_t n = static_cast<size_t>(NumElements());
  switch (dtype) {
    case ScalarType::BOOL:
      bool_data.assign(n, false);
      break;
    case ScalarType::INT32:
      int32_data.assign(n, 0);
      break;
    case ScalarType::UINT32:
      uint32_data.assign(n, 0);
      break;
    case ScalarType::INT64:
      int64_data.assign(n, 0);
      break;
    case ScalarType::UINT64:
      uint64_data.assign(n, 0);
      break;
    case ScalarType::FLOAT:
    case ScalarType::FP16:
    case ScalarType::BF16:
      float_data.assign(n, 0.0f);
      break;
    case ScalarType::DOUBLE:
      double_data.assign(n, 0.0);
      break;
    case ScalarType::STRING:
      string_data.assign(n, std::string());
      break;
    case ScalarType::INVALID:
    default:
      break;
  }
}

void FeatureTensor::SetNumeric(size_t index, double value) {
  switch (dtype) {
    case ScalarType::BOOL:
      bool_data[index] = (value != 0.0);
      break;
    case ScalarType::INT32:
      int32_data[index] = static_cast<int32_t>(value);
      break;
    case ScalarType::UINT32:
      uint32_data[index] = static_cast<uint32_t>(value < 0.0 ? 0.0 : value);
      break;
    case ScalarType::INT64:
      int64_data[index] = static_cast<int64_t>(value);
      break;
    case ScalarType::UINT64:
      uint64_data[index] = static_cast<uint64_t>(value < 0.0 ? 0.0 : value);
      break;
    case ScalarType::FLOAT:
    case ScalarType::FP16:
    case ScalarType::BF16:
      float_data[index] = static_cast<float>(value);
      break;
    case ScalarType::DOUBLE:
      double_data[index] = value;
      break;
    case ScalarType::STRING:
    case ScalarType::INVALID:
    default:
      break;
  }
}

bool FeatureTensor::GetNumeric(size_t index, double* out) const {
  if (out == nullptr) {
    return false;
  }
  switch (dtype) {
    case ScalarType::BOOL:
      *out = bool_data[index] ? 1.0 : 0.0;
      return true;
    case ScalarType::INT32:
      *out = static_cast<double>(int32_data[index]);
      return true;
    case ScalarType::UINT32:
      *out = static_cast<double>(uint32_data[index]);
      return true;
    case ScalarType::INT64:
      *out = static_cast<double>(int64_data[index]);
      return true;
    case ScalarType::UINT64:
      *out = static_cast<double>(uint64_data[index]);
      return true;
    case ScalarType::FLOAT:
    case ScalarType::FP16:
    case ScalarType::BF16:
      *out = static_cast<double>(float_data[index]);
      return true;
    case ScalarType::DOUBLE:
      *out = double_data[index];
      return true;
    case ScalarType::STRING:
    case ScalarType::INVALID:
    default:
      return false;
  }
}

void FeatureTensor::SetString(size_t index, std::string value) {
  if (dtype == ScalarType::STRING) {
    string_data[index] = std::move(value);
  }
}

bool FeatureTensor::ExtractRowAsRawValue(size_t row_idx, RawValue* out) const {
  if (out == nullptr) {
    return false;
  }
  const int64_t width = RowWidth();
  if (width <= 0 || static_cast<int64_t>(row_idx) >= BatchSize()) {
    return false;
  }
  const size_t base = row_idx * static_cast<size_t>(width);

  if (width == 1) {
    switch (dtype) {
      case ScalarType::BOOL:
        out->data = static_cast<bool>(bool_data[base]);
        return true;
      case ScalarType::INT32:
        out->data = int32_data[base];
        return true;
      case ScalarType::UINT32:
        out->data = uint32_data[base];
        return true;
      case ScalarType::INT64:
        out->data = int64_data[base];
        return true;
      case ScalarType::UINT64:
        out->data = uint64_data[base];
        return true;
      case ScalarType::FLOAT:
      case ScalarType::FP16:
      case ScalarType::BF16:
        out->data = float_data[base];
        return true;
      case ScalarType::DOUBLE:
        out->data = double_data[base];
        return true;
      case ScalarType::STRING:
        out->data = string_data[base];
        return true;
      default:
        return false;
    }
  }

  const size_t count = static_cast<size_t>(width);
  switch (dtype) {
    case ScalarType::BOOL:
      out->data = std::vector<bool>(bool_data.begin() + static_cast<ptrdiff_t>(base),
                                    bool_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::INT32:
      out->data = std::vector<int32_t>(int32_data.begin() + static_cast<ptrdiff_t>(base),
                                       int32_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::UINT32:
      out->data = std::vector<uint32_t>(uint32_data.begin() + static_cast<ptrdiff_t>(base),
                                        uint32_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::INT64:
      out->data = std::vector<int64_t>(int64_data.begin() + static_cast<ptrdiff_t>(base),
                                       int64_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::UINT64:
      out->data = std::vector<uint64_t>(uint64_data.begin() + static_cast<ptrdiff_t>(base),
                                        uint64_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::FLOAT:
    case ScalarType::FP16:
    case ScalarType::BF16:
      out->data = std::vector<float>(float_data.begin() + static_cast<ptrdiff_t>(base),
                                     float_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::DOUBLE:
      out->data = std::vector<double>(double_data.begin() + static_cast<ptrdiff_t>(base),
                                      double_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    case ScalarType::STRING:
      out->data = std::vector<std::string>(string_data.begin() + static_cast<ptrdiff_t>(base),
                                           string_data.begin() + static_cast<ptrdiff_t>(base + count));
      return true;
    default:
      return false;
  }
}

const RawValue* ExtractionBatchContext::GetRawValue(
    const InputRef& ref,
    size_t row_idx,
    RawValue* derived_scratch) const {
  switch (ref.source) {
    case EntitySource::ITEM: {
      if (row_idx >= item_records.size() || item_records[row_idx] == nullptr) {
        return nullptr;
      }
      const auto& feats = item_records[row_idx]->features;
      auto it = feats.find(ref.field);
      return (it == feats.end() || it->second.IsMissing()) ? nullptr : &it->second;
    }
    case EntitySource::USER: {
      if (user_record == nullptr) {
        return nullptr;
      }
      auto it = user_record->features.find(ref.field);
      return (it == user_record->features.end() || it->second.IsMissing())
                 ? nullptr
                 : &it->second;
    }
    case EntitySource::CONTEXT: {
      if (context_features == nullptr) {
        return nullptr;
      }
      auto it = context_features->find(ref.field);
      return (it == context_features->end() || it->second.IsMissing())
                 ? nullptr
                 : &it->second;
    }
    case EntitySource::DERIVED: {
      if (derived_scratch == nullptr) {
        return nullptr;
      }
      auto it = derived_features.find(ref.field);
      if (it == derived_features.end() || it->second == nullptr) {
        return nullptr;
      }
      if (!it->second->ExtractRowAsRawValue(row_idx, derived_scratch)) {
        return nullptr;
      }
      return derived_scratch;
    }
    default:
      return nullptr;
  }
}

std::vector<int64_t> MakeOutputShape(size_t batch_size,
                                     int64_t feature_width,
                                     bool squeeze_unit_dim) {
  if (feature_width == 1 && squeeze_unit_dim) {
    return {static_cast<int64_t>(batch_size)};
  }
  return {static_cast<int64_t>(batch_size), feature_width};
}

bool LoadVocabFile(const std::string& path,
                   std::unordered_map<std::string, int64_t>* vocab,
                   std::vector<std::string>* ordered_tokens,
                   int64_t start_id_if_implicit,
                   std::string* error) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    if (error != nullptr) {
      *error = "failed to open vocab file: " + path;
    }
    return false;
  }

  std::string line;
  int64_t next_id = start_id_if_implicit;
  size_t line_no = 0;
  while (std::getline(ifs, line)) {
    ++line_no;
    std::string_view trimmed = common::Trim(line);
    if (trimmed.empty() || trimmed[0] == '#') {
      continue;
    }

    size_t sep = trimmed.find('\t');
    if (sep == std::string_view::npos) {
      sep = trimmed.find(' ');
    }

    std::string token;
    int64_t id = 0;
    if (sep == std::string_view::npos) {
      token.assign(trimmed);
      id = next_id++;
    } else {
      token.assign(common::Trim(trimmed.substr(0, sep)));
      std::string_view id_str = common::Trim(trimmed.substr(sep + 1));
      if (token.empty() || !common::ParseInt64(id_str, &id)) {
        if (error != nullptr) {
          *error = "invalid vocab entry at " + path + ":" + std::to_string(line_no);
        }
        return false;
      }
      if (id >= next_id) {
        next_id = id + 1;
      }
    }

    if (vocab != nullptr) {
      (*vocab)[token] = id;
    }
    if (ordered_tokens != nullptr) {
      ordered_tokens->push_back(token);
    }
  }
  return true;
}

}  // namespace feature::core
