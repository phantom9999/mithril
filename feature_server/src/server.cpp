#include <atomic>
#include <chrono>
#include <csignal>
#include <memory>
#include <string>
#include <thread>

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <grpcpp/ext/proto_server_reflection_plugin.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/health_check_service_interface.h>

#include "adapter/config_compiler.h"
#include "client/grpc_material_client.h"
#include "service/feature_pipeline.h"
#include "service/feature_service_impl.h"

DEFINE_string(config_path, "conf/server.pb_txt", "Path to server config file");

namespace {

std::atomic<bool> g_shutdown_requested{false};

void HandleSignal(int /*sig*/) {
  g_shutdown_requested.store(true, std::memory_order_relaxed);
}

}  // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  google::InstallFailureSignalHandler();
  FLAGS_alsologtostderr = true;

  feature::ServerConfig config;
  std::string error_msg;
  if (!feature::adapter::LoadServerConfig(FLAGS_config_path, &config,
                                          &error_msg)) {
    LOG(ERROR) << "Failed to load server config: " << error_msg;
    google::ShutdownGoogleLogging();
    gflags::ShutDownCommandLineFlags();
    return 1;
  }

  auto material_client =
      std::make_shared<feature::client::GrpcMaterialClient>(config.material());
  if (!material_client->Init(&error_msg)) {
    LOG(ERROR) << "Failed to initialize GrpcMaterialClient: " << error_msg;
    google::ShutdownGoogleLogging();
    gflags::ShutDownCommandLineFlags();
    return 1;
  }

  auto pipeline =
      std::make_shared<feature::service::FeaturePipeline>(config, material_client);
  if (!pipeline->Init(&error_msg)) {
    LOG(ERROR) << "Failed to initialize FeaturePipeline: " << error_msg;
    google::ShutdownGoogleLogging();
    gflags::ShutDownCommandLineFlags();
    return 1;
  }

  feature::service::FeatureServiceImpl service(pipeline);

  grpc::EnableDefaultHealthCheckService(true);
  grpc::reflection::InitProtoReflectionServerBuilderPlugin();

  grpc::ServerBuilder builder;
  constexpr int kBytesPerMb = 1024 * 1024;
  builder.SetMaxReceiveMessageSize(
      config.grpc().max_receive_message_size_mb() * kBytesPerMb);
  builder.SetMaxSendMessageSize(
      config.grpc().max_send_message_size_mb() * kBytesPerMb);
  builder.AddListeningPort(config.grpc().listen_address(),
                           grpc::InsecureServerCredentials());
  builder.RegisterService(&service);

  std::unique_ptr<grpc::Server> server(builder.BuildAndStart());
  if (!server) {
    LOG(ERROR) << "Failed to start gRPC server on "
               << config.grpc().listen_address();
    google::ShutdownGoogleLogging();
    gflags::ShutDownCommandLineFlags();
    return 1;
  }

  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);

  std::atomic<bool> monitor_stop{false};
  std::thread shutdown_thread([&server, &monitor_stop]() {
    while (!monitor_stop.load(std::memory_order_relaxed)) {
      if (g_shutdown_requested.load(std::memory_order_relaxed)) {
        LOG(INFO) << "Shutdown signal received, stopping gRPC server...";
        server->Shutdown();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  });

  std::thread reload_thread;
  const int reload_interval_sec = config.service().config_reload_interval_sec();
  if (reload_interval_sec > 0) {
    reload_thread = std::thread([pipeline, &monitor_stop, reload_interval_sec]() {
      int elapsed_ms = 0;
      const int target_ms = reload_interval_sec * 1000;
      while (!monitor_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        elapsed_ms += 200;
        if (elapsed_ms >= target_ms) {
          elapsed_ms = 0;
          feature::ReloadConfigResponse reload_resp;
          pipeline->ReloadConfig(&reload_resp);
          if (reload_resp.success()) {
            LOG(INFO) << "Auto-reloaded model configs: "
                      << reload_resp.loaded_models() << " model(s)";
          } else {
            LOG(WARNING) << "Auto-reload failed: " << reload_resp.message();
          }
        }
      }
    });
  }

  LOG(INFO) << "FeatureServer listening on " << config.grpc().listen_address()
            << " (material_server=" << config.material().target() << ")";
  server->Wait();

  monitor_stop.store(true, std::memory_order_relaxed);
  if (shutdown_thread.joinable()) {
    shutdown_thread.join();
  }
  if (reload_thread.joinable()) {
    reload_thread.join();
  }

  LOG(INFO) << "FeatureServer stopped cleanly";
  google::ShutdownGoogleLogging();
  gflags::ShutDownCommandLineFlags();
  return 0;
}
