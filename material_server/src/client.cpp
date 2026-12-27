#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <gflags/gflags.h>
#include <grpcpp/grpcpp.h>

#include "proto/material_service.grpc.pb.h"

DEFINE_string(server_addr, "127.0.0.1:8080", "gRPC server address");
DEFINE_string(mode, "get", "Request mode: get | stats");
DEFINE_string(namespace_name, "default", "Namespace for BatchGet");
DEFINE_string(ids, "", "Comma-separated material IDs");
DEFINE_string(features, "", "Comma-separated feature names (empty for all)");
DEFINE_bool(bypass_local_cache, false, "Bypass L1/L2 local caches");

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
  auto stub = material::MaterialService::NewStub(channel);

  if (FLAGS_mode == "stats") {
    material::GetStatsRequest request;
    material::GetStatsResponse response;
    grpc::ClientContext context;

    const grpc::Status status = stub->GetStats(&context, request, &response);
    if (!status.ok()) {
      std::cerr << "GetStats failed: " << status.error_code() << " - "
                << status.error_message() << std::endl;
      return 1;
    }
    std::cout << response.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "get") {
    material::BatchGetRequest request;
    request.set_trace_id("cli-trace");
    request.set_namespace_name(FLAGS_namespace_name);
    request.set_bypass_local_cache(FLAGS_bypass_local_cache);

    for (const auto& id : SplitCsv(FLAGS_ids)) {
      request.add_ids(id);
    }
    for (const auto& feature : SplitCsv(FLAGS_features)) {
      request.add_feature_names(feature);
    }

    material::BatchGetResponse response;
    grpc::ClientContext context;

    const grpc::Status status = stub->BatchGet(&context, request, &response);
    if (!status.ok()) {
      std::cerr << "BatchGet failed: " << status.error_code() << " - "
                << status.error_message() << std::endl;
      return 1;
    }
    std::cout << response.DebugString() << std::endl;
    return 0;
  }

  std::cerr << "Unsupported mode: " << FLAGS_mode
            << " (expected 'get' or 'stats')" << std::endl;
  return 1;
}
