#include "client/mock_material_client.h"

#include <unordered_set>

namespace feature::client {

void MockMaterialClient::PutItem(const std::string& namespace_name,
                                 const material::MaterialItem& item) {
  std::lock_guard<std::mutex> lock(mutex_);
  store_[namespace_name][item.id()] = item;
}

void MockMaterialClient::SetFailWith(const std::string& error_message) {
  std::lock_guard<std::mutex> lock(mutex_);
  forced_error_ = error_message;
}

void MockMaterialClient::ClearFail() {
  std::lock_guard<std::mutex> lock(mutex_);
  forced_error_.clear();
}

bool MockMaterialClient::BatchGet(const material::BatchGetRequest& request,
                                  material::BatchGetResponse* response,
                                  std::string* error) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!forced_error_.empty()) {
    if (error != nullptr) {
      *error = forced_error_;
    }
    return false;
  }

  response->Clear();
  response->set_trace_id(request.trace_id());
  response->set_code(0);

  auto ns_it = store_.find(request.namespace_name());
  std::unordered_set<std::string> requested_fields(
      request.feature_names().begin(), request.feature_names().end());
  const bool filter_fields = !requested_fields.empty();

  uint32_t hits = 0;
  uint32_t misses = 0;
  for (const auto& id : request.ids()) {
    if (ns_it == store_.end()) {
      response->add_missing_ids(id);
      ++misses;
      continue;
    }
    auto item_it = ns_it->second.find(id);
    if (item_it == ns_it->second.end()) {
      response->add_missing_ids(id);
      ++misses;
      continue;
    }

    auto* out_item = response->add_items();
    out_item->set_id(item_it->second.id());
    out_item->set_update_time_ms(item_it->second.update_time_ms());
    out_item->set_version(item_it->second.version());
    if (!filter_fields) {
      *out_item->mutable_features() = item_it->second.features();
    } else {
      for (const auto& kv : item_it->second.features()) {
        if (requested_fields.count(kv.first) > 0) {
          (*out_item->mutable_features())[kv.first] = kv.second;
        }
      }
    }
    ++hits;
  }

  response->mutable_stats()->set_l1_hits(hits);
  response->mutable_stats()->set_misses(misses);
  return true;
}

}  // namespace feature::client
