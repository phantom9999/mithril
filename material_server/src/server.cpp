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

#include "common/config_loader.h"
#include "engine/material_engine.h"
#include "profile/profiler.h"
#include "service/material_service_impl.h"
#include "service/profile_service_impl.h"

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

  material::ServerConfig config;
  std::string error_msg;
  if (!material::LoadServerConfig(FLAGS_config_path, &config, &error_msg)) {
    LOG(ERROR) << "Failed to load config: " << error_msg;
    google::ShutdownGoogleLogging();
    gflags::ShutDownCommandLineFlags();
    return 1;
  }

  material::ProfileManager::Global().Configure(config.profile());

  auto engine = std::make_shared<material::MaterialEngine>();
  if (!engine->Init(config)) {
    LOG(ERROR) << "Failed to initialize MaterialEngine";
    google::ShutdownGoogleLogging();
    gflags::ShutDownCommandLineFlags();
    return 1;
  }

  material::MaterialServiceImpl service(engine);
  material::ProfileServiceImpl profile_service;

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
  builder.RegisterService(&profile_service);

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

  LOG(INFO) << "MaterialServer listening on " << config.grpc().listen_address();
  server->Wait();

  monitor_stop.store(true, std::memory_order_relaxed);
  if (shutdown_thread.joinable()) {
    shutdown_thread.join();
  }

  material::ProfileManager::Global().Shutdown();
  LOG(INFO) << "MaterialServer stopped cleanly";
  google::ShutdownGoogleLogging();
  gflags::ShutDownCommandLineFlags();
  return 0;
}
