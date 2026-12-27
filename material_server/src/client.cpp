#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <gflags/gflags.h>
#include <grpcpp/grpcpp.h>

#include "proto/material_service.grpc.pb.h"
#include "proto/profile_service.grpc.pb.h"

DEFINE_string(server_addr, "127.0.0.1:8080", "gRPC server address");
DEFINE_string(
    mode,
    "get",
    "Request mode: get | stats | profile_start | profile_stop | heap_dump | profile_status");
DEFINE_string(namespace_name, "default", "Namespace for BatchGet");
DEFINE_string(ids, "", "Comma-separated material IDs");
DEFINE_string(features, "", "Comma-separated feature names (empty for all)");
DEFINE_bool(bypass_local_cache, false, "Bypass L1/L2 local caches");

DEFINE_string(profile_target, "cpu", "Profile target: cpu | heap");
DEFINE_string(profile_output, "", "Optional output path for profile files");
DEFINE_int32(profile_duration,
             60,
             "Auto-stop duration in seconds for CPU profiling");
DEFINE_bool(reset_heap,
            false,
            "Reset jemalloc prof counters before start or after dump");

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

bool ParseProfileTarget(const std::string& raw,
                        material::ProfileTarget* target) {
  if (raw == "cpu") {
    *target = material::PROFILE_TARGET_CPU;
    return true;
  }
  if (raw == "heap") {
    *target = material::PROFILE_TARGET_JEMALLOC_HEAP;
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  auto channel = grpc::CreateChannel(FLAGS_server_addr,
                                     grpc::InsecureChannelCredentials());

  if (FLAGS_mode == "stats") {
    auto stub = material::MaterialService::NewStub(channel);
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
    auto stub = material::MaterialService::NewStub(channel);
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

  if (FLAGS_mode == "profile_start") {
    material::ProfileTarget target;
    if (!ParseProfileTarget(FLAGS_profile_target, &target)) {
      std::cerr << "Unsupported profile_target: " << FLAGS_profile_target
                << " (expected 'cpu' or 'heap')" << std::endl;
      return 1;
    }
    auto stub = material::ProfileService::NewStub(channel);
    material::StartProfileRequest request;
    request.set_target(target);
    request.set_output_path(FLAGS_profile_output);
    request.set_max_duration_sec(FLAGS_profile_duration);
    request.set_reset_heap_before_start(FLAGS_reset_heap);

    material::StartProfileResponse response;
    grpc::ClientContext context;
    const grpc::Status status =
        stub->StartProfile(&context, request, &response);
    if (!status.ok()) {
      std::cerr << "StartProfile failed: " << status.error_code() << " - "
                << status.error_message() << std::endl;
      return 1;
    }
    std::cout << response.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "profile_stop") {
    material::ProfileTarget target;
    if (!ParseProfileTarget(FLAGS_profile_target, &target)) {
      std::cerr << "Unsupported profile_target: " << FLAGS_profile_target
                << " (expected 'cpu' or 'heap')" << std::endl;
      return 1;
    }
    auto stub = material::ProfileService::NewStub(channel);
    material::StopProfileRequest request;
    request.set_target(target);
    request.set_output_path(FLAGS_profile_output);

    material::StopProfileResponse response;
    grpc::ClientContext context;
    const grpc::Status status = stub->StopProfile(&context, request, &response);
    if (!status.ok()) {
      std::cerr << "StopProfile failed: " << status.error_code() << " - "
                << status.error_message() << std::endl;
      return 1;
    }
    std::cout << response.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "heap_dump") {
    auto stub = material::ProfileService::NewStub(channel);
    material::DumpHeapProfileRequest request;
    request.set_output_path(FLAGS_profile_output);
    request.set_reset_after_dump(FLAGS_reset_heap);

    material::DumpHeapProfileResponse response;
    grpc::ClientContext context;
    const grpc::Status status =
        stub->DumpHeapProfile(&context, request, &response);
    if (!status.ok()) {
      std::cerr << "DumpHeapProfile failed: " << status.error_code() << " - "
                << status.error_message() << std::endl;
      return 1;
    }
    std::cout << response.DebugString() << std::endl;
    return 0;
  }

  if (FLAGS_mode == "profile_status") {
    auto stub = material::ProfileService::NewStub(channel);
    material::GetProfileStatusRequest request;
    material::GetProfileStatusResponse response;
    grpc::ClientContext context;

    const grpc::Status status =
        stub->GetProfileStatus(&context, request, &response);
    if (!status.ok()) {
      std::cerr << "GetProfileStatus failed: " << status.error_code() << " - "
                << status.error_message() << std::endl;
      return 1;
    }
    std::cout << response.DebugString() << std::endl;
    return 0;
  }

  std::cerr << "Unsupported mode: " << FLAGS_mode
            << " (expected get | stats | profile_start | profile_stop | "
               "heap_dump | profile_status)"
            << std::endl;
  return 1;
}
