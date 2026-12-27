#include "service/feature_pipeline.h"

#include <algorithm>
#include <future>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "adapter/material_adapter.h"
#include "adapter/tensor_packer.h"
#include "common/time_utils.h"
#include "core/extraction_engine.h"
#include "operators/register_all_ops.h"

namespace feature::service {

FeaturePipeline::FeaturePipeline(
    const ServerConfig& config,
    std::shared_ptr<client::IMaterialClient> material_client)
    : config_(config), material_client_(std::move(material_client)) {
  if (config_.service().max_items_per_request() <= 0) {
    config_.mutable_service()->set_max_items_per_request(1000);
  }
  if (config_.service().default_item_namespace().empty()) {
    config_.mutable_service()->set_default_item_namespace("item");
  }
  if (config_.service().default_user_namespace().empty()) {
    config_.mutable_service()->set_default_user_namespace("user");
  }
}

bool FeaturePipeline::Init(std::string* error) {
  ops::RegisterAllBuiltinOperators();
  if (!material_client_) {
    if (error != nullptr) {
      *error = "material_client must not be null";
    }
    return false;
  }
  std::shared_ptr<adapter::ModelCatalog> catalog;
  if (!adapter::LoadModelCatalog(config_, &catalog, error)) {
    return false;
  }
  SetCatalog(std::move(catalog));
  return true;
}

void FeaturePipeline::SetCatalog(
    std::shared_ptr<adapter::ModelCatalog> catalog) {
  std::lock_guard<std::mutex> lock(catalog_mutex_);
  catalog_ = std::move(catalog);
}

std::shared_ptr<adapter::ModelCatalog> FeaturePipeline::GetCatalogSnapshot()
    const {
  std::lock_guard<std::mutex> lock(catalog_mutex_);
  return catalog_;
}

PipelineStatus FeaturePipeline::Extract(const ExtractFeatureRequest& request,
                                        ExtractFeatureResponse* response) {
  if (response == nullptr) {
    return PipelineStatus::Error(PipelineErrorKind::INTERNAL,
                                 "response pointer is null");
  }
  total_requests_.fetch_add(1, std::memory_order_relaxed);
  const uint64_t total_start_us = common::NowMicros();

  response->Clear();
  response->set_trace_id(request.trace_id());

  if (request.model_name().empty()) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(PipelineErrorKind::INVALID_ARGUMENT,
                                 "model_name must not be empty");
  }
  if (request.item_ids_size() == 0) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(PipelineErrorKind::INVALID_ARGUMENT,
                                 "item_ids must not be empty");
  }
  if (request.item_ids_size() > config_.service().max_items_per_request()) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(
        PipelineErrorKind::INVALID_ARGUMENT,
        "item_ids size exceeds max_items_per_request (" +
            std::to_string(config_.service().max_items_per_request()) + ")");
  }

  auto catalog = GetCatalogSnapshot();
  if (!catalog) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(PipelineErrorKind::INTERNAL,
                                 "model catalog is not initialized");
  }
  auto plan_it = catalog->find(request.model_name());
  if (plan_it == catalog->end()) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(
        PipelineErrorKind::NOT_FOUND,
        "unknown model_name: " + request.model_name());
  }
  const core::CompiledModelPlan& plan = *plan_it->second;
  total_requested_items_.fetch_add(static_cast<uint64_t>(request.item_ids_size()),
                                   std::memory_order_relaxed);

  // Deduplicate item IDs while preserving request order.
  std::vector<std::string> unique_item_ids;
  unique_item_ids.reserve(static_cast<size_t>(request.item_ids_size()));
  std::unordered_set<std::string> seen_ids;
  seen_ids.reserve(static_cast<size_t>(request.item_ids_size()));
  for (const auto& id : request.item_ids()) {
    if (seen_ids.insert(id).second) {
      unique_item_ids.push_back(id);
    }
  }

  const bool need_items = !plan.required_item_features.empty();
  const bool need_user =
      !request.user_id().empty() && !plan.required_user_features.empty();

  const uint64_t material_start_us = common::NowMicros();
  material::BatchGetResponse item_resp;
  material::BatchGetResponse user_resp;
  std::string item_err;
  std::string user_err;
  bool item_ok = true;
  bool user_ok = true;

  auto fetch_user = [&]() {
    material::BatchGetRequest req;
    req.set_trace_id(request.trace_id());
    req.set_namespace_name(plan.user_namespace);
    req.set_bypass_local_cache(request.bypass_material_cache());
    req.add_ids(request.user_id());
    for (const auto& f : plan.required_user_features) {
      req.add_feature_names(f);
    }
    user_ok = material_client_->BatchGet(req, &user_resp, &user_err);
  };

  auto fetch_items = [&]() {
    material::BatchGetRequest req;
    req.set_trace_id(request.trace_id());
    req.set_namespace_name(plan.item_namespace);
    req.set_bypass_local_cache(request.bypass_material_cache());
    for (const auto& id : unique_item_ids) {
      req.add_ids(id);
    }
    for (const auto& f : plan.required_item_features) {
      req.add_feature_names(f);
    }
    item_ok = material_client_->BatchGet(req, &item_resp, &item_err);
  };

  if (need_items && need_user) {
    auto user_future = std::async(std::launch::async, fetch_user);
    fetch_items();
    user_future.wait();
  } else if (need_items) {
    fetch_items();
  } else if (need_user) {
    fetch_user();
  }
  const uint64_t material_latency_us = common::NowMicros() - material_start_us;

  if (!item_ok || !user_ok) {
    material_errors_.fetch_add(1, std::memory_order_relaxed);
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    std::string combined_err;
    if (!item_ok) {
      combined_err += "item fetch error: " + item_err;
    }
    if (!user_ok) {
      if (!combined_err.empty()) {
        combined_err += "; ";
      }
      combined_err += "user fetch error: " + user_err;
    }
    return PipelineStatus::Error(PipelineErrorKind::UNAVAILABLE, combined_err);
  }

  // Convert item records from material_server response.
  std::unordered_map<std::string, core::EntityRecord> item_record_map;
  if (need_items) {
    item_record_map.reserve(static_cast<size_t>(item_resp.items_size()));
    for (const auto& m_item : item_resp.items()) {
      core::EntityRecord rec;
      adapter::ConvertMaterialItem(m_item, &rec);
      item_record_map.emplace(rec.id, std::move(rec));
    }
  }

  // Convert user record if fetched and found.
  core::EntityRecord user_record;
  const core::EntityRecord* user_ptr = nullptr;
  if (need_user && user_resp.items_size() > 0) {
    adapter::ConvertMaterialItem(user_resp.items(0), &user_record);
    user_ptr = &user_record;
  }

  // Build ordered batch pointers according to MissingItemPolicy.
  std::vector<const core::EntityRecord*> item_ptrs;
  item_ptrs.reserve(static_cast<size_t>(request.item_ids_size()));
  uint32_t missing_count = 0;

  for (const auto& id : request.item_ids()) {
    if (!need_items) {
      item_ptrs.push_back(nullptr);
      response->add_item_ids(id);
      continue;
    }
    auto it = item_record_map.find(id);
    if (it != item_record_map.end()) {
      item_ptrs.push_back(&it->second);
      response->add_item_ids(id);
    } else {
      ++missing_count;
      response->add_missing_item_ids(id);
      if (plan.missing_item_policy == core::MissingItemPolicy::FILL_DEFAULT) {
        item_ptrs.push_back(nullptr);
        response->add_item_ids(id);
      }
    }
  }

  auto* stats = response->mutable_stats();
  stats->set_requested_items(static_cast<uint32_t>(request.item_ids_size()));
  stats->set_extracted_items(static_cast<uint32_t>(item_ptrs.size()));
  stats->set_missing_items(missing_count);
  stats->set_user_found(user_ptr != nullptr);
  stats->set_material_item_fields(
      static_cast<uint32_t>(plan.required_item_features.size()));
  stats->set_material_user_fields(
      static_cast<uint32_t>(plan.required_user_features.size()));
  stats->set_material_latency_us(material_latency_us);

  total_missing_items_.fetch_add(missing_count, std::memory_order_relaxed);
  total_extracted_items_.fetch_add(item_ptrs.size(), std::memory_order_relaxed);

  // If all items were missing and policy is SKIP, return empty infer_request.
  if (item_ptrs.empty()) {
    response->set_code(0);
    response->set_message("all requested items were missing and skipped");
    stats->set_total_latency_us(common::NowMicros() - total_start_us);
    return PipelineStatus::Ok();
  }

  // Convert optional request context features.
  std::unordered_map<std::string, core::RawValue> ctx_map;
  if (request.context_features_size() > 0) {
    adapter::ConvertContextMap(request.context_features(), &ctx_map);
  }

  // Execute configured operator DAG.
  const uint64_t extract_start_us = common::NowMicros();
  std::vector<core::FeatureTensor> output_tensors;
  std::string extract_err;
  if (!core::ExtractionEngine::Extract(
          plan, item_ptrs, user_ptr, ctx_map.empty() ? nullptr : &ctx_map,
          &output_tensors, &extract_err)) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(PipelineErrorKind::INTERNAL, extract_err);
  }
  const uint64_t extract_latency_us = common::NowMicros() - extract_start_us;
  stats->set_extract_latency_us(extract_latency_us);

  // Pack into inference.ModelInferRequest.
  const uint64_t pack_start_us = common::NowMicros();
  adapter::PackOptions pack_opts;
  pack_opts.trace_id = request.trace_id();
  pack_opts.force_raw_input_contents = request.use_raw_input_contents();
  if (request.version_choice_case() == ExtractFeatureRequest::kModelVersion) {
    pack_opts.has_explicit_version = true;
    pack_opts.model_version = request.model_version();
  } else if (request.version_choice_case() ==
             ExtractFeatureRequest::kVersionLabel) {
    pack_opts.version_label = request.version_label();
  }

  std::string pack_err;
  if (!adapter::PackToInferRequest(plan, output_tensors, pack_opts,
                                   response->mutable_infer_request(),
                                   &pack_err)) {
    failed_requests_.fetch_add(1, std::memory_order_relaxed);
    return PipelineStatus::Error(PipelineErrorKind::INTERNAL, pack_err);
  }
  stats->set_pack_latency_us(common::NowMicros() - pack_start_us);
  stats->set_total_latency_us(common::NowMicros() - total_start_us);

  response->set_code(0);
  response->set_message("OK");
  return PipelineStatus::Ok();
}

void FeaturePipeline::ListModels(ListModelsResponse* response) const {
  response->Clear();
  auto catalog = GetCatalogSnapshot();
  if (!catalog) {
    return;
  }

  std::vector<std::string> names;
  names.reserve(catalog->size());
  for (const auto& kv : *catalog) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());

  for (const auto& name : names) {
    const core::CompiledModelPlan& plan = *catalog->at(name);
    auto* summary = response->add_models();
    summary->set_model_name(plan.model_name);
    summary->set_model_version(plan.model_version);
    summary->set_version_label(plan.version_label);
    summary->set_feature_count(static_cast<uint32_t>(plan.nodes.size()));
    summary->set_output_tensor_count(
        static_cast<uint32_t>(plan.output_schemas.size()));
    for (const auto& f : plan.required_item_features) {
      summary->add_required_item_features(f);
    }
    for (const auto& f : plan.required_user_features) {
      summary->add_required_user_features(f);
    }
  }
}

PipelineStatus FeaturePipeline::GetModelSchema(
    const GetModelSchemaRequest& request,
    GetModelSchemaResponse* response) const {
  response->Clear();
  if (request.model_name().empty()) {
    return PipelineStatus::Error(PipelineErrorKind::INVALID_ARGUMENT,
                                 "model_name must not be empty");
  }
  auto catalog = GetCatalogSnapshot();
  if (!catalog) {
    return PipelineStatus::Error(PipelineErrorKind::INTERNAL,
                                 "model catalog is not initialized");
  }
  auto it = catalog->find(request.model_name());
  if (it == catalog->end()) {
    return PipelineStatus::Error(
        PipelineErrorKind::NOT_FOUND,
        "unknown model_name: " + request.model_name());
  }
  const core::CompiledModelPlan& plan = *it->second;
  response->set_model_name(plan.model_name);
  response->set_model_version(plan.model_version);
  response->set_version_label(plan.version_label);
  response->set_item_namespace(plan.item_namespace);
  response->set_user_namespace(plan.user_namespace);
  for (const auto& f : plan.required_item_features) {
    response->add_required_item_features(f);
  }
  for (const auto& f : plan.required_user_features) {
    response->add_required_user_features(f);
  }
  for (const auto& f : plan.required_context_features) {
    response->add_required_context_features(f);
  }
  for (const auto& schema : plan.output_schemas) {
    auto* t = response->add_infer_inputs();
    t->set_name(schema.name);
    t->set_datatype(
        static_cast<inference::DataType>(static_cast<int>(schema.dtype)));
    for (int64_t d : schema.shape) {
      t->add_shape(d);
    }
  }
  return PipelineStatus::Ok();
}

void FeaturePipeline::ReloadConfig(ReloadConfigResponse* response) {
  response->Clear();
  std::shared_ptr<adapter::ModelCatalog> new_catalog;
  std::string err;
  if (!adapter::LoadModelCatalog(config_, &new_catalog, &err)) {
    response->set_success(false);
    response->set_message(err);
    auto current = GetCatalogSnapshot();
    response->set_loaded_models(
        current ? static_cast<uint32_t>(current->size()) : 0U);
    return;
  }
  const uint32_t count = static_cast<uint32_t>(new_catalog->size());
  SetCatalog(std::move(new_catalog));
  config_reload_count_.fetch_add(1, std::memory_order_relaxed);
  response->set_success(true);
  response->set_message("reloaded successfully");
  response->set_loaded_models(count);
}

void FeaturePipeline::GetStats(GetStatsResponse* response) const {
  response->Clear();
  response->set_total_requests(total_requests_.load(std::memory_order_relaxed));
  response->set_failed_requests(
      failed_requests_.load(std::memory_order_relaxed));
  response->set_total_requested_items(
      total_requested_items_.load(std::memory_order_relaxed));
  response->set_total_extracted_items(
      total_extracted_items_.load(std::memory_order_relaxed));
  response->set_total_missing_items(
      total_missing_items_.load(std::memory_order_relaxed));
  response->set_material_errors(
      material_errors_.load(std::memory_order_relaxed));
  response->set_config_reload_count(
      config_reload_count_.load(std::memory_order_relaxed));
  auto catalog = GetCatalogSnapshot();
  response->set_loaded_models(
      catalog ? static_cast<uint64_t>(catalog->size()) : 0ULL);
}

}  // namespace feature::service
