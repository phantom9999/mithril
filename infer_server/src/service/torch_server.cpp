#include "torch_server.h"

#include <string>

#include <ATen/Parallel.h>
#include <absl/strings/str_format.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <grpcpp/ext/proto_server_reflection_plugin.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/server.h>
#include <prometheus/exposer.h>
#include <prometheus/registry.h>
#include <torch/script.h>

#include "model/model_manager.h"
#include "server_config.pb.h"
#include "service/kserve_impl.h"
#include "service/metrics.h"
#include "utils/pbtext.h"

DEFINE_string(config, "config/server.txt", "Path to server config text proto");

namespace torch::serving {
namespace {
constexpr int kDefaultMaxGrpcMessageBytes = 64 * 1024 * 1024;  // 64 MB
}

bool TorchServer::Init() {
  ServerConfig server_config;
  if (!ReadPbText(FLAGS_config, &server_config)) {
    LOG(WARNING) << "parse " << FLAGS_config << " error";
    return false;
  }

  // Configure global PyTorch runtime settings once before loading any model.
  if (server_config.has_torch_runtime_config()) {
    const auto& rt = server_config.torch_runtime_config();
    if (rt.intra_op_threads() > 0) {
      at::set_num_threads(rt.intra_op_threads());
      LOG(INFO) << "PyTorch intra_op_threads set to " << rt.intra_op_threads();
    }
    if (rt.inter_op_threads() > 0) {
      at::set_num_interop_threads(rt.inter_op_threads());
      LOG(INFO) << "PyTorch inter_op_threads set to " << rt.inter_op_threads();
    }
  }
  torch::jit::setGraphExecutorOptimize(true);

  auto registry = std::make_shared<prometheus::Registry>();
  if (server_config.has_metrics_config() && server_config.metrics_config().enable()) {
    metrics_ = std::make_shared<Metrics>(registry, server_config.metrics_config());
    const int32_t metrics_port =
        server_config.metrics_config().port() > 0 ? server_config.metrics_config().port() : 9090;
    metrics_server_ =
        std::make_shared<prometheus::Exposer>(absl::StrFormat("0.0.0.0:%d", metrics_port));
    metrics_server_->RegisterCollectable(registry);
    LOG(INFO) << "Metrics server listening on 0.0.0.0:" << metrics_port;
  } else {
    metrics_ = std::make_shared<Metrics>(registry);
  }

  auto batch_metrics_cb = [metrics = metrics_](const std::string& model_name,
                                               size_t batch_size,
                                               double avg_queue_wait_us) {
    if (metrics != nullptr) {
      metrics->ObserveBatch(model_name, batch_size, avg_queue_wait_us);
    }
  };
  model_manager_ = std::make_shared<ModelManager>(batch_metrics_cb);

  if (!model_manager_->Init(server_config.model_manager_config())) {
    LOG(WARNING) << "model manager init error";
    return false;
  }

  int32_t grpc_port = server_config.grpc_port();
  int32_t max_recv_bytes = kDefaultMaxGrpcMessageBytes;
  int32_t max_send_bytes = kDefaultMaxGrpcMessageBytes;
  if (server_config.has_grpc_config()) {
    const auto& gc = server_config.grpc_config();
    if (gc.port() > 0) {
      grpc_port = gc.port();
    }
    if (gc.max_receive_message_bytes() > 0) {
      max_recv_bytes = gc.max_receive_message_bytes();
    }
    if (gc.max_send_message_bytes() > 0) {
      max_send_bytes = gc.max_send_message_bytes();
    }
  }
  if (grpc_port <= 0) {
    grpc_port = 8080;
  }

  const std::string server_address = absl::StrFormat("0.0.0.0:%d", grpc_port);
  grpc::EnableDefaultHealthCheckService(true);
  grpc::reflection::InitProtoReflectionServerBuilderPlugin();
  grpc::ServerBuilder builder;
  builder.SetMaxReceiveMessageSize(max_recv_bytes);
  builder.SetMaxSendMessageSize(max_send_bytes);
  builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());

  kserve_ = std::make_shared<KServeImpl>(model_manager_, metrics_);
  builder.RegisterService(kserve_.get());

  grpc_server_ = builder.BuildAndStart();
  if (grpc_server_ == nullptr) {
    LOG(ERROR) << "failed to start gRPC server on " << server_address;
    model_manager_->Stop();
    return false;
  }

  LOG(INFO) << "Server listening on " << server_address
            << " (max_recv=" << max_recv_bytes << ", max_send=" << max_send_bytes << ")";
  return true;
}

void TorchServer::Shutdown() {
  bool expected = false;
  if (!shutting_down_.compare_exchange_strong(expected, true)) {
    return;
  }
  LOG(INFO) << "Shutting down TorchServer...";
  if (grpc_server_ != nullptr) {
    grpc_server_->Shutdown();
  }
  if (model_manager_ != nullptr) {
    model_manager_->Stop();
  }
}

void TorchServer::WaitUntilStop() {
  if (grpc_server_ != nullptr) {
    grpc_server_->Wait();
  }
  if (model_manager_ != nullptr) {
    model_manager_->Stop();
  }
}

}
