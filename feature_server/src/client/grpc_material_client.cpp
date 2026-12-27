#include "client/grpc_material_client.h"

#include <algorithm>
#include <chrono>

#include <grpcpp/grpcpp.h>

namespace feature::client {

GrpcMaterialClient::GrpcMaterialClient(const MaterialClientConfig& config)
    : config_(config) {
  if (config_.timeout_ms() <= 0) {
    config_.set_timeout_ms(200);
  }
  if (config_.max_batch_ids() <= 0) {
    config_.set_max_batch_ids(500);
  }
  if (config_.channel_pool_size() <= 0) {
    config_.set_channel_pool_size(2);
  }
}

bool GrpcMaterialClient::Init(std::string* error) {
  if (config_.target().empty()) {
    if (error != nullptr) {
      *error = "material.target must not be empty";
    }
    return false;
  }

  stubs_.clear();
  stubs_.reserve(static_cast<size_t>(config_.channel_pool_size()));

  grpc::ChannelArguments args;
  args.SetMaxReceiveMessageSize(64 * 1024 * 1024);
  args.SetMaxSendMessageSize(16 * 1024 * 1024);
  args.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, 30000);
  args.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
  args.SetInt(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);

  for (int i = 0; i < config_.channel_pool_size(); ++i) {
    auto channel = grpc::CreateCustomChannel(
        config_.target(), grpc::InsecureChannelCredentials(), args);
    stubs_.push_back(material::MaterialService::NewStub(channel));
  }
  return true;
}

bool GrpcMaterialClient::CallOnceWithRetry(
    const material::BatchGetRequest& chunk_req,
    material::BatchGetResponse* chunk_resp,
    std::string* error) {
  const int max_attempts = std::max(1, config_.retry_count() + 1);
  grpc::Status last_status;

  for (int attempt = 0; attempt < max_attempts; ++attempt) {
    chunk_resp->Clear();
    const uint64_t idx =
        next_stub_idx_.fetch_add(1, std::memory_order_relaxed) % stubs_.size();
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() +
                     std::chrono::milliseconds(config_.timeout_ms()));

    last_status = stubs_[idx]->BatchGet(&ctx, chunk_req, chunk_resp);
    if (last_status.ok()) {
      if (chunk_resp->code() != 0) {
        if (error != nullptr) {
          *error = "material_server error code=" +
                   std::to_string(chunk_resp->code()) +
                   " msg=" + chunk_resp->message();
        }
        return false;
      }
      return true;
    }

    const auto code = last_status.error_code();
    const bool retryable = (code == grpc::StatusCode::UNAVAILABLE ||
                            code == grpc::StatusCode::DEADLINE_EXCEEDED ||
                            code == grpc::StatusCode::RESOURCE_EXHAUSTED);
    if (!retryable) {
      break;
    }
  }

  if (error != nullptr) {
    *error = "material_server RPC failed: " + last_status.error_message();
  }
  return false;
}

bool GrpcMaterialClient::BatchGet(const material::BatchGetRequest& request,
                                  material::BatchGetResponse* response,
                                  std::string* error) {
  if (response == nullptr) {
    if (error != nullptr) {
      *error = "response pointer is null";
    }
    return false;
  }
  if (stubs_.empty()) {
    if (error != nullptr) {
      *error = "GrpcMaterialClient is not initialized";
    }
    return false;
  }

  response->Clear();
  response->set_trace_id(request.trace_id());

  const int total_ids = request.ids_size();
  if (total_ids == 0) {
    return true;
  }

  const int batch_size = config_.max_batch_ids();
  const bool bypass_cache =
      request.bypass_local_cache() || config_.bypass_local_cache();

  if (total_ids <= batch_size) {
    if (bypass_cache == request.bypass_local_cache()) {
      return CallOnceWithRetry(request, response, error);
    }
    material::BatchGetRequest single_req = request;
    single_req.set_bypass_local_cache(bypass_cache);
    return CallOnceWithRetry(single_req, response, error);
  }

  for (int offset = 0; offset < total_ids; offset += batch_size) {
    const int end = std::min(offset + batch_size, total_ids);
    material::BatchGetRequest chunk_req;
    chunk_req.set_trace_id(request.trace_id());
    chunk_req.set_namespace_name(request.namespace_name());
    chunk_req.set_bypass_local_cache(bypass_cache);
    for (int i = offset; i < end; ++i) {
      chunk_req.add_ids(request.ids(i));
    }
    for (const auto& f : request.feature_names()) {
      chunk_req.add_feature_names(f);
    }

    material::BatchGetResponse chunk_resp;
    if (!CallOnceWithRetry(chunk_req, &chunk_resp, error)) {
      return false;
    }

    for (auto& item : *chunk_resp.mutable_items()) {
      response->add_items()->Swap(&item);
    }
    for (auto& missing : *chunk_resp.mutable_missing_ids()) {
      response->add_missing_ids()->Swap(&missing);
    }
    auto* stats = response->mutable_stats();
    stats->set_l1_hits(stats->l1_hits() + chunk_resp.stats().l1_hits());
    stats->set_l2_hits(stats->l2_hits() + chunk_resp.stats().l2_hits());
    stats->set_redis_hits(stats->redis_hits() + chunk_resp.stats().redis_hits());
    stats->set_misses(stats->misses() + chunk_resp.stats().misses());
  }

  return true;
}

}  // namespace feature::client
