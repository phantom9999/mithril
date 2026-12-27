#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <grpcpp/grpcpp.h>

#include "service.grpc.pb.h"

DEFINE_string(server, "localhost:8080", "server address");
DEFINE_string(method, "recall", "method of rpc: recall | status | bench");
DEFINE_string(model_name, "DSSM_V2", "model name");
DEFINE_string(index_name, "DEFAULT", "index name");
DEFINE_uint32(dim, 128, "vector dimension");
DEFINE_uint32(query_size, 2, "batch query size");
DEFINE_uint32(topk, 10, "topk");
DEFINE_uint32(iterations, 100, "number of benchmark iterations");

void BuildRequest(proto::RetrievalRequest* request, uint32_t size, uint32_t dim, uint32_t topk) {
  std::mt19937 rng{std::random_device{}()};
  std::uniform_real_distribution<float> distrib;

  request->set_model_name(FLAGS_model_name);
  request->set_index_name(FLAGS_index_name);
  request->set_topk(topk);
  request->set_query_size(size);

  const size_t total = static_cast<size_t>(size) * static_cast<size_t>(dim);
  request->mutable_query_vec()->Reserve(static_cast<int>(total));
  for (size_t i = 0; i < total; ++i) {
    request->add_query_vec(distrib(rng));
  }
}

void Recall(const std::unique_ptr<proto::IndexService::Stub>& stub) {
  proto::RetrievalRequest request;
  proto::RetrievalResponse response;
  BuildRequest(&request, FLAGS_query_size, FLAGS_dim, FLAGS_topk);

  grpc::ClientContext context;
  auto status = stub->Retrieval(&context, request, &response);
  if (status.ok()) {
    LOG(INFO) << response.DebugString();
  } else {
    LOG(WARNING) << "rpc failed (" << status.error_code() << "): " << status.error_message();
  }
}

void Status(const std::unique_ptr<proto::IndexService::Stub>& stub) {
  proto::StatusRequest request;
  proto::StatusResponse response;
  grpc::ClientContext context;
  auto status = stub->Status(&context, request, &response);
  if (status.ok()) {
    LOG(INFO) << response.DebugString();
  } else {
    LOG(WARNING) << "rpc failed (" << status.error_code() << "): " << status.error_message();
  }
}

void Bench(const std::unique_ptr<proto::IndexService::Stub>& stub) {
  if (FLAGS_iterations == 0) {
    LOG(WARNING) << "iterations must be > 0";
    return;
  }
  proto::RetrievalRequest request;
  BuildRequest(&request, FLAGS_query_size, FLAGS_dim, FLAGS_topk);

  std::vector<uint64_t> latencies_us;
  latencies_us.reserve(FLAGS_iterations);
  uint32_t failures = 0;

  auto total_start = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < FLAGS_iterations; ++i) {
    proto::RetrievalResponse response;
    grpc::ClientContext context;
    auto start = std::chrono::steady_clock::now();
    auto status = stub->Retrieval(&context, request, &response);
    auto end = std::chrono::steady_clock::now();
    if (!status.ok()) {
      ++failures;
      continue;
    }
    latencies_us.push_back(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count()));
  }
  auto total_end = std::chrono::steady_clock::now();

  if (latencies_us.empty()) {
    LOG(ERROR) << "all " << FLAGS_iterations << " requests failed";
    return;
  }

  std::sort(latencies_us.begin(), latencies_us.end());
  auto percentile = [&latencies_us](double p) -> uint64_t {
    const size_t idx = std::min(latencies_us.size() - 1,
                                static_cast<size_t>(p * static_cast<double>(latencies_us.size())));
    return latencies_us[idx];
  };
  const double total_sec =
      std::chrono::duration_cast<std::chrono::duration<double>>(total_end - total_start).count();
  const double qps = total_sec > 0.0 ? static_cast<double>(latencies_us.size()) / total_sec : 0.0;

  LOG(INFO) << "bench model=" << FLAGS_model_name << " index=" << FLAGS_index_name
            << " ok=" << latencies_us.size() << " fail=" << failures
            << " qps=" << qps
            << " p50=" << percentile(0.50) << "us"
            << " p95=" << percentile(0.95) << "us"
            << " p99=" << percentile(0.99) << "us";
}

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  auto channel = grpc::CreateChannel(FLAGS_server, grpc::InsecureChannelCredentials());
  auto stub = proto::IndexService::NewStub(channel);

  if (FLAGS_method == "recall") {
    Recall(stub);
  } else if (FLAGS_method == "status") {
    Status(stub);
  } else if (FLAGS_method == "bench") {
    Bench(stub);
  } else {
    LOG(ERROR) << "unknown method: " << FLAGS_method;
    return 1;
  }

  return 0;
}
