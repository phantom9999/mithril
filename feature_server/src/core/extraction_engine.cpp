#include "core/extraction_engine.h"

#include <algorithm>
#include <queue>
#include <set>

#include "core/operator_registry.h"

namespace feature::core {

bool ExtractionEngine::CompileModel(const ModelPlanSpec& spec,
                                    std::shared_ptr<CompiledModelPlan>* out,
                                    std::string* error) {
  if (out == nullptr) {
    if (error != nullptr) {
      *error = "output plan pointer is null";
    }
    return false;
  }
  if (spec.model_name.empty()) {
    if (error != nullptr) {
      *error = "model_name must not be empty";
    }
    return false;
  }
  if (spec.features.empty()) {
    if (error != nullptr) {
      *error = "model '" + spec.model_name + "' has no configured features";
    }
    return false;
  }

  // 1. Validate unique feature names and index them.
  std::unordered_map<std::string, size_t> raw_index;
  raw_index.reserve(spec.features.size());
  for (size_t i = 0; i < spec.features.size(); ++i) {
    const auto& f = spec.features[i];
    if (f.name.empty()) {
      if (error != nullptr) {
        *error = "feature name must not be empty in model '" + spec.model_name + "'";
      }
      return false;
    }
    if (f.output_dtype == ScalarType::INVALID) {
      if (error != nullptr) {
        *error = "feature '" + f.name + "' has INVALID output_dtype";
      }
      return false;
    }
    if (!raw_index.emplace(f.name, i).second) {
      if (error != nullptr) {
        *error = "duplicate feature name '" + f.name + "' in model '" +
                 spec.model_name + "'";
      }
      return false;
    }
  }

  // 2. Build dependency graph for ENTITY_DERIVED and run Kahn topological sort.
  const size_t n = spec.features.size();
  std::vector<std::vector<size_t>> adj(n);
  std::vector<size_t> indegree(n, 0);

  for (size_t i = 0; i < n; ++i) {
    const auto& f = spec.features[i];
    std::unordered_set<size_t> seen_deps;
    for (const auto& input : f.inputs) {
      if (input.source == EntitySource::DERIVED) {
        auto it = raw_index.find(input.field);
        if (it == raw_index.end()) {
          if (error != nullptr) {
            *error = "feature '" + f.name + "' references unknown derived feature '" +
                     input.field + "'";
          }
          return false;
        }
        const size_t dep = it->second;
        if (dep == i) {
          if (error != nullptr) {
            *error = "feature '" + f.name + "' has a self-dependency cycle";
          }
          return false;
        }
        if (seen_deps.insert(dep).second) {
          adj[dep].push_back(i);
          ++indegree[i];
        }
      }
    }
  }

  std::queue<size_t> q;
  for (size_t i = 0; i < n; ++i) {
    if (indegree[i] == 0) {
      q.push(i);
    }
  }

  std::vector<size_t> topo_order;
  topo_order.reserve(n);
  while (!q.empty()) {
    const size_t u = q.front();
    q.pop();
    topo_order.push_back(u);
    for (size_t v : adj[u]) {
      if (--indegree[v] == 0) {
        q.push(v);
      }
    }
  }

  if (topo_order.size() != n) {
    if (error != nullptr) {
      *error = "cycle detected among derived features in model '" +
               spec.model_name + "'";
    }
    return false;
  }

  // 3. Instantiate and initialize operators in topological order; derive raw sets.
  auto plan = std::make_shared<CompiledModelPlan>();
  plan->model_name = spec.model_name;
  plan->model_version = spec.model_version;
  plan->version_label = spec.version_label;
  plan->item_namespace = spec.item_namespace;
  plan->user_namespace = spec.user_namespace;
  plan->missing_item_policy = spec.missing_item_policy;
  plan->use_raw_input_contents = spec.use_raw_input_contents;
  plan->requested_outputs = spec.requested_outputs;
  plan->nodes.reserve(n);

  std::set<std::string> item_fields;
  std::set<std::string> user_fields;
  std::set<std::string> ctx_fields;

  for (size_t raw_i : topo_order) {
    const FeatureSpec& fspec = spec.features[raw_i];
    auto op = OperatorRegistry::Instance().Create(fspec.operator_type);
    if (!op) {
      if (error != nullptr) {
        *error = "unknown operator_type '" + fspec.operator_type +
                 "' for feature '" + fspec.name + "'";
      }
      return false;
    }

    std::string init_err;
    if (!op->Init(fspec, &init_err)) {
      if (error != nullptr) {
        *error = "failed to init operator '" + fspec.operator_type +
                 "' for feature '" + fspec.name + "': " + init_err;
      }
      return false;
    }

    const int64_t width = op->OutputFeatureWidth();
    if (width <= 0) {
      if (error != nullptr) {
        *error = "operator '" + fspec.operator_type + "' for feature '" +
                 fspec.name + "' reported non-positive output width";
      }
      return false;
    }

    for (const auto& input : fspec.inputs) {
      if (input.field.empty()) {
        if (error != nullptr) {
          *error = "feature '" + fspec.name + "' has an empty input field name";
        }
        return false;
      }
      switch (input.source) {
        case EntitySource::ITEM:
          item_fields.insert(input.field);
          break;
        case EntitySource::USER:
          user_fields.insert(input.field);
          break;
        case EntitySource::CONTEXT:
          ctx_fields.insert(input.field);
          break;
        case EntitySource::DERIVED:
          break;
      }
    }

    CompiledFeatureNode node;
    node.spec = fspec;
    node.op = std::move(op);
    node.output_width = width;
    plan->node_index_by_name[fspec.name] = plan->nodes.size();
    plan->nodes.push_back(std::move(node));
  }

  plan->required_item_features.assign(item_fields.begin(), item_fields.end());
  plan->required_user_features.assign(user_fields.begin(), user_fields.end());
  plan->required_context_features.assign(ctx_fields.begin(), ctx_fields.end());

  // 4. Validate and compile tensor groups (concatenating along dim-1).
  std::unordered_set<std::string> group_names;
  for (const auto& group_spec : spec.tensor_groups) {
    if (group_spec.name.empty()) {
      if (error != nullptr) {
        *error = "tensor group name must not be empty";
      }
      return false;
    }
    if (!group_names.insert(group_spec.name).second) {
      if (error != nullptr) {
        *error = "duplicate tensor group name '" + group_spec.name + "'";
      }
      return false;
    }
    if (group_spec.feature_names.empty()) {
      if (error != nullptr) {
        *error = "tensor group '" + group_spec.name + "' has no member features";
      }
      return false;
    }
    if (!IsNumericScalarType(group_spec.output_dtype)) {
      if (error != nullptr) {
        *error = "tensor group '" + group_spec.name +
                 "' must have a numeric output_dtype";
      }
      return false;
    }

    CompiledTensorGroup group;
    group.name = group_spec.name;
    group.output_dtype = group_spec.output_dtype;

    for (const auto& member_name : group_spec.feature_names) {
      auto it = plan->node_index_by_name.find(member_name);
      if (it == plan->node_index_by_name.end()) {
        if (error != nullptr) {
          *error = "tensor group '" + group_spec.name +
                   "' references unknown feature '" + member_name + "'";
        }
        return false;
      }
      CompiledFeatureNode& member = plan->nodes[it->second];
      if (member.spec.intermediate_only) {
        if (error != nullptr) {
          *error = "tensor group '" + group_spec.name +
                   "' cannot include intermediate_only feature '" + member_name + "'";
        }
        return false;
      }
      if (!IsNumericScalarType(member.spec.output_dtype)) {
        if (error != nullptr) {
          *error = "tensor group '" + group_spec.name +
                   "' cannot include non-numeric feature '" + member_name + "'";
        }
        return false;
      }
      if (member.consumed_by_group) {
        if (error != nullptr) {
          *error = "feature '" + member_name +
                   "' is already assigned to another tensor group";
        }
        return false;
      }
      member.consumed_by_group = true;
      group.member_names.push_back(member_name);
      group.member_node_indices.push_back(it->second);
      group.member_widths.push_back(member.output_width);
      group.total_width += member.output_width;
    }

    plan->tensor_groups.push_back(std::move(group));
  }

  // Ensure group names do not collide with standalone output feature names.
  for (const auto& node : plan->nodes) {
    if (!node.spec.intermediate_only && !node.consumed_by_group &&
        group_names.count(node.spec.name) > 0) {
      if (error != nullptr) {
        *error = "tensor group name collides with standalone output feature '" +
                 node.spec.name + "'";
      }
      return false;
    }
  }

  // 5. Build output schema and detect FP16/BF16 raw requirement.
  plan->requires_raw_input_contents = plan->use_raw_input_contents;
  for (const auto& node : plan->nodes) {
    if (node.spec.intermediate_only || node.consumed_by_group) {
      continue;
    }
    TensorSchemaInfo schema;
    schema.name = node.spec.name;
    schema.dtype = node.spec.output_dtype;
    if (node.output_width == 1 && node.spec.squeeze_unit_dim) {
      schema.shape = {-1};
    } else {
      schema.shape = {-1, node.output_width};
    }
    if (schema.dtype == ScalarType::FP16 || schema.dtype == ScalarType::BF16) {
      plan->requires_raw_input_contents = true;
    }
    plan->output_schemas.push_back(std::move(schema));
  }

  for (const auto& group : plan->tensor_groups) {
    TensorSchemaInfo schema;
    schema.name = group.name;
    schema.dtype = group.output_dtype;
    schema.shape = {-1, group.total_width};
    if (schema.dtype == ScalarType::FP16 || schema.dtype == ScalarType::BF16) {
      plan->requires_raw_input_contents = true;
    }
    plan->output_schemas.push_back(std::move(schema));
  }

  *out = std::move(plan);
  return true;
}

bool ExtractionEngine::Extract(
    const CompiledModelPlan& plan,
    const std::vector<const EntityRecord*>& item_records,
    const EntityRecord* user_record,
    const std::unordered_map<std::string, RawValue>* context_features,
    std::vector<FeatureTensor>* outputs,
    std::string* error) {
  if (outputs == nullptr) {
    if (error != nullptr) {
      *error = "outputs pointer is null";
    }
    return false;
  }
  outputs->clear();

  const size_t batch_size = item_records.size();
  if (batch_size == 0) {
    if (error != nullptr) {
      *error = "batch_size must be > 0";
    }
    return false;
  }

  ExtractionBatchContext ctx;
  ctx.item_records = item_records;
  ctx.user_record = user_record;
  ctx.context_features = context_features;

  std::vector<FeatureTensor> node_tensors(plan.nodes.size());
  for (size_t i = 0; i < plan.nodes.size(); ++i) {
    const auto& node = plan.nodes[i];
    FeatureTensor& tensor = node_tensors[i];
    tensor.name = node.spec.name;
    std::string op_err;
    if (!node.op->Compute(ctx, &tensor, &op_err)) {
      if (error != nullptr) {
        *error = "operator '" + node.spec.operator_type + "' failed on feature '" +
                 node.spec.name + "': " + op_err;
      }
      return false;
    }
    ctx.derived_features[node.spec.name] = &tensor;
  }

  outputs->reserve(plan.output_schemas.size());
  for (size_t i = 0; i < plan.nodes.size(); ++i) {
    const auto& node = plan.nodes[i];
    if (node.spec.intermediate_only || node.consumed_by_group) {
      continue;
    }
    outputs->push_back(std::move(node_tensors[i]));
  }

  // Concatenate tensor groups along dim-1 -> [B, total_width].
  for (const auto& group : plan.tensor_groups) {
    FeatureTensor grouped;
    grouped.name = group.name;
    grouped.Allocate(group.output_dtype,
                     {static_cast<int64_t>(batch_size), group.total_width});

    size_t col_offset = 0;
    const size_t total_w = static_cast<size_t>(group.total_width);
    for (size_t m = 0; m < group.member_node_indices.size(); ++m) {
      const size_t node_idx = group.member_node_indices[m];
      const size_t width = static_cast<size_t>(group.member_widths[m]);
      const FeatureTensor& src = node_tensors[node_idx];

      for (size_t row = 0; row < batch_size; ++row) {
        const size_t src_base = row * width;
        const size_t dst_base = row * total_w + col_offset;
        for (size_t c = 0; c < width; ++c) {
          double v = 0.0;
          if (!src.GetNumeric(src_base + c, &v)) {
            if (error != nullptr) {
              *error = "failed to read numeric value from feature '" +
                       src.name + "' for group '" + group.name + "'";
            }
            return false;
          }
          grouped.SetNumeric(dst_base + c, v);
        }
      }
      col_offset += width;
    }
    outputs->push_back(std::move(grouped));
  }

  return true;
}

}  // namespace feature::core
