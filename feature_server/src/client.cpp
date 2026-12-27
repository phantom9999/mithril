#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <gflags/gflags.h>
#include <grpcpp/grpcpp.h>

#include "proto/feature_service.grpc.pb.h"

DEFINE_string(server_addr, "127.0.0.1:8081", "feature_server gRPC address");
DEFINE_string(mode,
              "extract",
              "Mode: extract | list_models | schema | reload | stats");
DEFINE_string(model, "ctr_deepfm", "Model name");
DEFINE_string(user_id, "", "Optional user ID");
DEFINE_string(item_ids, "", "Comma-separated item IDs");
DEFINE_bool(bypass_material_cache, false, "Bypass material_server local cache");
DEFINE_bool(use_raw, false, "Pack infer_request using raw_input_contents");

namespace {

std::vector<std::string> SplitCsv(const std::string& input) {
  std::vector<std::string> parts;
  if (input.empty()) {
    return parts;
  }
  std::stringstream ss(input);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      parts.push_back(item);
    }
  }
  return parts;
}

}  // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  auto channel = grpc::CreateChannel(FLAGS_server_addr,
                                     grpc::InsecureChannelCredentials());
  auto stub = feature::FeatureService::NewStub(channel);
  grpc::ClientContext ctx;

  if (FLAGS_mode == "list_models") {
    feature::ListModelsRequest req;
    feature::ListModelsResponse resp;
    const grpc::Status st = stub->ListModels(&ctx, req, &resp);
    if (!st.ok()) {
      std::cerr << "ListModels failed: " << st.error_code() << " - "
                << st.error_message() << std::endl;
      return 1;
    }
    std::cout << resp.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "schema") {
    feature::GetModelSchemaRequest req;
    req.set_model_name(FLAGS_model);
    feature::GetModelSchemaResponse resp;
    const grpc::Status st = stub->GetModelSchema(&ctx, req, &resp);
    if (!st.ok()) {
      std::cerr << "GetModelSchema failed: " << st.error_code() << " - "
                << st.error_message() << std::endl;
      return 1;
    }
    std::cout << resp.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "reload") {
    feature::ReloadConfigRequest req;
    feature::ReloadConfigResponse resp;
    const grpc::Status st = stub->ReloadConfig(&ctx, req, &resp);
    if (!st.ok()) {
      std::cerr << "ReloadConfig failed: " << st.error_code() << " - "
                << st.error_message() << std::endl;
      return 1;
    }
    std::cout << resp.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "stats") {
    feature::GetStatsRequest req;
    feature::GetStatsResponse resp;
    const grpc::Status st = stub->GetStats(&ctx, req, &resp);
    if (!st.ok()) {
      std::cerr << "GetStats failed: " << st.error_code() << " - "
                << st.error_message() << std::endl;
      return 1;
    }
    std::cout << resp.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "extract") {
    feature::ExtractFeatureRequest req;
    req.set_trace_id("cli-trace");
    req.set_model_name(FLAGS_model);
    req.set_user_id(FLAGS_user_id);
    req.set_bypass_material_cache(FLAGS_bypass_material_cache);
    req.set_use_raw_input_contents(FLAGS_use_raw);
    for (const auto& id : SplitCsv(FLAGS_item_ids)) {
      req.add_item_ids(id);
    }

    feature::ExtractFeatureResponse resp;
    const grpc::Status st = stub->ExtractFeature(&ctx, req, &resp);
    if (!st.ok()) {
      std::cerr << "ExtractFeature failed: " << st.error_code() << " - "
                << st.error_message() << std::endl;
      return 1;
    }
    std::cout << resp.DebugString() << std::endl;
    return 0;
  }

  std::cerr << "Unsupported mode: " << FLAGS_mode
            << " (expected extract | list_models | schema | reload | stats)"
            << std::endl;
  return 1;
}
