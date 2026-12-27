#include "operators/cross_ops.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "common/hash_utils.h"

namespace feature::ops {
namespace {

std::vector<std::string> DedupPreserveOrder(
    const std::vector<std::string>& input) {
  std::vector<std::string> out;
  out.reserve(input.size());
  std::unordered_set<std::string> seen;
  seen.reserve(input.size());
  for (const auto& t : input) {
    if (!t.empty() && seen.insert(t).second) {
      out.push_back(t);
    }
  }
  return out;
}

void WriteHashId(core::FeatureTensor* out, size_t idx, uint64_t id) {
  if (out->dtype == core::ScalarType::UINT64) {
    out->uint64_data[idx] = id;
  } else if (out->dtype == core::ScalarType::INT64) {
    out->int64_data[idx] = static_cast<int64_t>(id);
  } else {
    out->SetNumeric(idx, static_cast<double>(id));
  }
}

void GenerateCartesianHashes(
    const std::vector<std::vector<std::string>>& slot_tokens,
    const std::vector<core::InputRef>& inputs,
    size_t slot_idx,
    std::string* current_key,
    const core::CrossHashParams& params,
    size_t max_emit,
    std::unordered_set<uint64_t>* seen_ids,
    std::vector<uint64_t>* out_ids) {
  if (out_ids->size() >= max_emit) {
    return;
  }
  if (slot_idx == slot_tokens.size()) {
    const uint64_t id = common::HashToBucket(
        *current_key, params.num_buckets, params.seed, params.id_offset);
    if (params.deduplicate && seen_ids != nullptr) {
      if (!seen_ids->insert(id).second) {
        return;
      }
    }
    out_ids->push_back(id);
    return;
  }

  const size_t saved_len = current_key->size();
  for (const auto& token : slot_tokens[slot_idx]) {
    if (out_ids->size() >= max_emit) {
      break;
    }
    if (slot_idx > 0) {
      current_key->append(params.separator);
    }
    if (params.include_field_names) {
      current_key->append(inputs[slot_idx].field);
      current_key->push_back('=');
    }
    current_key->append(token);

    GenerateCartesianHashes(slot_tokens, inputs, slot_idx + 1, current_key,
                            params, max_emit, seen_ids, out_ids);
    current_key->resize(saved_len);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// CrossHashOp
// ---------------------------------------------------------------------------

bool CrossHashOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (spec.inputs.size() < 2) {
    if (error != nullptr) {
      *error = "cross_hash requires at least 2 inputs";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "cross_hash requires numeric output_dtype";
    }
    return false;
  }
  inputs_ = spec.inputs;
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::CrossHashParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "cross_hash requires CrossHashParams";
    }
    return false;
  }
  if (params_.num_buckets == 0) {
    if (error != nullptr) {
      *error = "cross_hash num_buckets must be > 0";
    }
    return false;
  }
  if (params_.max_length == 0) {
    params_.max_length = 1;
  }
  if (params_.separator.empty()) {
    params_.separator = "#";
  }
  return true;
}

bool CrossHashOp::Compute(const core::ExtractionBatchContext& ctx,
                          core::FeatureTensor* out,
                          std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t W = params_.max_length;
  out->Allocate(
      dtype_,
      core::MakeOutputShape(B, static_cast<int64_t>(W), squeeze_unit_dim_));

  const size_t num_slots = inputs_.size();
  std::vector<std::vector<std::string>> slot_tokens(num_slots);
  std::vector<uint64_t> emitted;
  std::unordered_set<uint64_t> seen_ids;
  core::RawValue scratch;
  std::string key_buf;

  const size_t max_emit =
      (params_.max_combinations > 0 && params_.max_combinations < W)
          ? static_cast<size_t>(params_.max_combinations)
          : W;

  for (size_t i = 0; i < B; ++i) {
    const size_t base = i * W;
    const uint64_t fill_id = (W == 1) ? params_.missing_id : params_.pad_id;
    for (size_t j = 0; j < W; ++j) {
      WriteHashId(out, base + j, fill_id);
    }

    bool skip_row = false;
    for (size_t s = 0; s < num_slots; ++s) {
      slot_tokens[s].clear();
      const core::RawValue* val = ctx.GetRawValue(inputs_[s], i, &scratch);
      if (val != nullptr &&
          val->AsStringList(params_.delimiter, &slot_tokens[s])) {
        if (params_.deduplicate) {
          slot_tokens[s] = DedupPreserveOrder(slot_tokens[s]);
        } else {
          slot_tokens[s].erase(
              std::remove_if(slot_tokens[s].begin(), slot_tokens[s].end(),
                             [](const std::string& t) { return t.empty(); }),
              slot_tokens[s].end());
        }
      }
      if (slot_tokens[s].empty()) {
        if (params_.skip_if_any_missing) {
          skip_row = true;
          break;
        }
        slot_tokens[s].emplace_back("__MISSING__");
      }
    }

    if (skip_row) {
      continue;
    }

    emitted.clear();
    seen_ids.clear();
    key_buf.clear();
    GenerateCartesianHashes(slot_tokens, inputs_, 0, &key_buf, params_,
                            max_emit, params_.deduplicate ? &seen_ids : nullptr,
                            &emitted);
    if (emitted.empty() && W == 1) {
      WriteHashId(out, base, params_.missing_id);
    } else {
      for (size_t j = 0; j < emitted.size() && j < W; ++j) {
        WriteHashId(out, base + j, emitted[j]);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// CrossNumericOp
// ---------------------------------------------------------------------------

bool CrossNumericOp::Init(const core::FeatureSpec& spec, std::string* error) {
  if (spec.inputs.size() != 2) {
    if (error != nullptr) {
      *error = "cross_numeric requires exactly 2 inputs";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "cross_numeric requires numeric output_dtype";
    }
    return false;
  }
  lhs_ = spec.inputs[0];
  rhs_ = spec.inputs[1];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::CrossNumericParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "cross_numeric requires CrossNumericParams";
    }
    return false;
  }
  if (params_.epsilon <= 0.0) {
    params_.epsilon = 1e-8;
  }
  return true;
}

bool CrossNumericOp::Compute(const core::ExtractionBatchContext& ctx,
                             core::FeatureTensor* out,
                             std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  out->Allocate(dtype_, core::MakeOutputShape(B, 1, squeeze_unit_dim_));
  core::RawValue scratch_a;
  core::RawValue scratch_b;
  std::vector<double> vec_a;
  std::vector<double> vec_b;

  const bool is_vector_op =
      (params_.op == core::CrossNumericOpType::DOT_PRODUCT ||
       params_.op == core::CrossNumericOpType::COSINE_SIMILARITY);

  for (size_t i = 0; i < B; ++i) {
    const core::RawValue* va = ctx.GetRawValue(lhs_, i, &scratch_a);
    const core::RawValue* vb = ctx.GetRawValue(rhs_, i, &scratch_b);
    double result = params_.default_value;

    if (va != nullptr && vb != nullptr) {
      if (is_vector_op) {
        if (va->AsDoubleList(&vec_a) && vb->AsDoubleList(&vec_b)) {
          const size_t len = std::min(vec_a.size(), vec_b.size());
          if (len > 0) {
            double dot = 0.0;
            double norm_a = 0.0;
            double norm_b = 0.0;
            for (size_t k = 0; k < len; ++k) {
              dot += vec_a[k] * vec_b[k];
              norm_a += vec_a[k] * vec_a[k];
              norm_b += vec_b[k] * vec_b[k];
            }
            if (params_.op == core::CrossNumericOpType::DOT_PRODUCT) {
              result = dot;
            } else {
              const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
              result = denom > params_.epsilon ? (dot / denom)
                                               : params_.default_value;
            }
          }
        }
      } else {
        double a = 0.0;
        double b = 0.0;
        if (va->AsDouble(&a) && vb->AsDouble(&b) &&
            std::isfinite(a) && std::isfinite(b)) {
          switch (params_.op) {
            case core::CrossNumericOpType::ADD:
              result = a + b;
              break;
            case core::CrossNumericOpType::SUB:
              result = a - b;
              break;
            case core::CrossNumericOpType::MUL:
              result = a * b;
              break;
            case core::CrossNumericOpType::DIV:
              result = std::fabs(b) > params_.epsilon ? (a / b)
                                                      : params_.default_value;
              break;
            case core::CrossNumericOpType::ABS_DIFF:
              result = std::fabs(a - b);
              break;
            case core::CrossNumericOpType::RATIO_DIFF:
              result = (a - b) / (std::fabs(b) + params_.epsilon);
              break;
            default:
              break;
          }
        }
      }
    }

    out->SetNumeric(i, result);
  }
  return true;
}

// ---------------------------------------------------------------------------
// CrossSetIntersectOp
// ---------------------------------------------------------------------------

bool CrossSetIntersectOp::Init(const core::FeatureSpec& spec,
                               std::string* error) {
  if (spec.inputs.size() != 2) {
    if (error != nullptr) {
      *error = "cross_set_intersect requires exactly 2 inputs";
    }
    return false;
  }
  if (!core::IsNumericScalarType(spec.output_dtype)) {
    if (error != nullptr) {
      *error = "cross_set_intersect requires numeric output_dtype";
    }
    return false;
  }
  lhs_ = spec.inputs[0];
  rhs_ = spec.inputs[1];
  dtype_ = spec.output_dtype;
  squeeze_unit_dim_ = spec.squeeze_unit_dim;
  if (const auto* p = std::get_if<core::CrossSetIntersectParams>(&spec.params)) {
    params_ = *p;
  } else {
    if (error != nullptr) {
      *error = "cross_set_intersect requires CrossSetIntersectParams";
    }
    return false;
  }

  if (params_.mode == core::CrossSetMode::INTERSECT_HASH_IDS) {
    if (params_.max_length == 0) {
      if (error != nullptr) {
        *error = "cross_set_intersect INTERSECT_HASH_IDS requires max_length > 0";
      }
      return false;
    }
    if (params_.num_buckets == 0) {
      if (error != nullptr) {
        *error = "cross_set_intersect INTERSECT_HASH_IDS requires num_buckets > 0";
      }
      return false;
    }
    output_width_ = static_cast<int64_t>(params_.max_length);
  } else {
    output_width_ = 1;
  }
  return true;
}

bool CrossSetIntersectOp::Compute(const core::ExtractionBatchContext& ctx,
                                  core::FeatureTensor* out,
                                  std::string* /*error*/) const {
  const size_t B = ctx.BatchSize();
  const size_t W = static_cast<size_t>(output_width_);
  out->Allocate(
      dtype_, core::MakeOutputShape(B, output_width_, squeeze_unit_dim_));
  core::RawValue scratch_a;
  core::RawValue scratch_b;
  std::vector<std::string> raw_a;
  std::vector<std::string> raw_b;

  for (size_t i = 0; i < B; ++i) {
    const size_t base = i * W;
    if (params_.mode == core::CrossSetMode::INTERSECT_HASH_IDS) {
      for (size_t j = 0; j < W; ++j) {
        WriteHashId(out, base + j, params_.pad_id);
      }
    } else {
      out->SetNumeric(base, params_.default_value);
    }

    const core::RawValue* va = ctx.GetRawValue(lhs_, i, &scratch_a);
    const core::RawValue* vb = ctx.GetRawValue(rhs_, i, &scratch_b);
    if (va == nullptr || vb == nullptr) {
      continue;
    }
    if (!va->AsStringList(params_.delimiter, &raw_a) ||
        !vb->AsStringList(params_.delimiter, &raw_b)) {
      continue;
    }

    const auto set_a_vec = DedupPreserveOrder(raw_a);
    const auto set_b_vec = DedupPreserveOrder(raw_b);
    std::unordered_set<std::string> set_b(set_b_vec.begin(), set_b_vec.end());

    std::vector<std::string> inter;
    for (const auto& t : set_a_vec) {
      if (set_b.count(t) > 0) {
        inter.push_back(t);
      }
    }

    if (params_.mode == core::CrossSetMode::INTERSECT_HASH_IDS) {
      for (size_t j = 0; j < inter.size() && j < W; ++j) {
        const uint64_t id = common::HashToBucket(
            inter[j], params_.num_buckets, params_.seed, params_.id_offset);
        WriteHashId(out, base + j, id);
      }
      continue;
    }

    double res = params_.default_value;
    const size_t inter_cnt = inter.size();
    switch (params_.mode) {
      case core::CrossSetMode::COUNT:
        res = static_cast<double>(inter_cnt);
        break;
      case core::CrossSetMode::HIT_FLAG:
        res = inter_cnt > 0 ? 1.0 : 0.0;
        break;
      case core::CrossSetMode::JACCARD: {
        const size_t union_cnt = set_a_vec.size() + set_b_vec.size() - inter_cnt;
        res = union_cnt > 0
                  ? (static_cast<double>(inter_cnt) /
                     static_cast<double>(union_cnt))
                  : params_.default_value;
        break;
      }
      case core::CrossSetMode::OVERLAP_LEFT:
        res = !set_a_vec.empty()
                  ? (static_cast<double>(inter_cnt) /
                     static_cast<double>(set_a_vec.size()))
                  : params_.default_value;
        break;
      case core::CrossSetMode::OVERLAP_RIGHT:
        res = !set_b_vec.empty()
                  ? (static_cast<double>(inter_cnt) /
                     static_cast<double>(set_b_vec.size()))
                  : params_.default_value;
        break;
      default:
        break;
    }
    out->SetNumeric(base, res);
  }
  return true;
}

}  // namespace feature::ops
