#include <cerrno>
#include <chrono>
#include <csignal>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>

#include <absl/strings/ascii.h>
#include <gflags/gflags.h>
#include <glog/logging.h>
#include <grpcpp/health_check_service_interface.h>
#include <grpcpp/server_builder.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "server_config.pb.h"

#include "common/config_loader.h"
#include "faiss_ext/gpu_resources.h"
#include "server/index_manager.h"
#include "server/server_flags.h"
#include "server/service_impl.h"

namespace {

int g_signal_pipe[2] = {-1, -1};

void SignalHandler(int /*signum*/) {
  if (g_signal_pipe[1] >= 0) {
    const char byte = '1';
    ssize_t written = write(g_signal_pipe[1], &byte, 1);
    (void)written;
  }
}

bool ResolveDeviceMode(const std::string& flag_mode,
                       proto::DeviceMode config_mode,
                       proto::DeviceMode* out) {
  if (flag_mode.empty()) {
    *out = config_mode;
    return true;
  }
  const std::string lower = absl::AsciiStrToLower(flag_mode);
  if (lower == "cpu") {
    *out = proto::DEVICE_CPU;
    return true;
  }
  if (lower == "gpu") {
    *out = proto::DEVICE_GPU;
    return true;
  }
  LOG(ERROR) << "invalid --device_mode: " << flag_mode << " (expected cpu or gpu)";
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  google::InstallFailureSignalHandler();

  proto::ServerConfig server_config;
  if (!ConfigLoader::LoadPb(FLAGS_server_config, &server_config)) {
    LOG(ERROR) << "load config error: " << FLAGS_server_config;
    return 1;
  }

  proto::DeviceMode device_mode = proto::DEVICE_CPU;
  if (!ResolveDeviceMode(FLAGS_device_mode, server_config.device_mode(), &device_mode)) {
    return 1;
  }

  std::shared_ptr<GpuResourcePool> gpu_pool;
  if (device_mode == proto::DEVICE_GPU) {
    if (!GpuResourcePool::IsGpuCompiled()) {
      LOG(ERROR) << "GPU mode requested, but faiss_server was compiled without GPU support";
      return 1;
    }
    gpu_pool = std::make_shared<GpuResourcePool>();
    if (!gpu_pool->Init(server_config.gpu_config())) {
      LOG(ERROR) << "failed to initialize GPU resource pool for server";
      return 1;
    }
    LOG(INFO) << "faiss_server running in GPU mode";
  } else {
    LOG(INFO) << "faiss_server running in CPU mode";
  }

  const uint32_t omp_threads =
      FLAGS_omp_threads > 0 ? FLAGS_omp_threads
                            : (server_config.omp_threads() > 0 ? server_config.omp_threads() : 1);
#ifdef _OPENMP
  omp_set_num_threads(static_cast<int>(omp_threads));
  LOG(INFO) << "set OpenMP threads to " << omp_threads;
#else
  (void)omp_threads;
#endif

  const uint32_t max_topk = server_config.max_topk() > 0 ? server_config.max_topk() : 1000;
  const uint32_t max_query_size = server_config.max_query_size() > 0 ? server_config.max_query_size() : 1024;

  IndexManager index_manager;
  if (!index_manager.Init(server_config.index_config(), max_topk, max_query_size, gpu_pool)) {
    LOG(ERROR) << "index manager init error for dir: " << server_config.index_config().index_path();
    return 1;
  }

  if (pipe(g_signal_pipe) != 0) {
    LOG(ERROR) << "create signal pipe failed";
    index_manager.Stop();
    return 1;
  }

  std::signal(SIGINT, SignalHandler);
  std::signal(SIGTERM, SignalHandler);

  grpc::EnableDefaultHealthCheckService(true);

  const uint32_t max_msg_mb =
      server_config.max_message_size_mb() > 0 ? server_config.max_message_size_mb() : 64;
  const int max_msg_bytes =
      max_msg_mb > static_cast<uint32_t>(std::numeric_limits<int>::max() / (1024 * 1024))
          ? std::numeric_limits<int>::max()
          : static_cast<int>(max_msg_mb * 1024 * 1024);

  std::string address = "0.0.0.0:" + std::to_string(FLAGS_port);
  grpc::ServerBuilder builder;
  builder.AddListeningPort(address, grpc::InsecureServerCredentials());
  builder.SetMaxReceiveMessageSize(max_msg_bytes);
  builder.SetMaxSendMessageSize(max_msg_bytes);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIME_MS, 60000);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 10000);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);

  ServiceImpl service{&index_manager};
  builder.RegisterService(&service);

  std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
  if (server == nullptr) {
    LOG(ERROR) << "failed to start grpc server at " << address;
    close(g_signal_pipe[0]);
    close(g_signal_pipe[1]);
    g_signal_pipe[0] = -1;
    g_signal_pipe[1] = -1;
    index_manager.Stop();
    return 1;
  }

  grpc::HealthCheckServiceInterface* health_service = server->GetHealthCheckService();
  if (health_service != nullptr) {
    health_service->SetServingStatus(true);
  }

  LOG(INFO) << "faiss_server started at " << address;

  std::thread shutdown_watcher([&server, health_service]() {
    char byte = 0;
    while (true) {
      ssize_t n = read(g_signal_pipe[0], &byte, 1);
      if (n < 0 && errno == EINTR) {
        continue;
      }
      break;
    }
    if (health_service != nullptr) {
      health_service->SetServingStatus(false);
    }
    server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(5));
  });

  server->Wait();

  // Wake shutdown_watcher if server->Wait() exited without a signal.
  const char wake = '0';
  ssize_t written = write(g_signal_pipe[1], &wake, 1);
  (void)written;
  if (shutdown_watcher.joinable()) {
    shutdown_watcher.join();
  }

  close(g_signal_pipe[0]);
  close(g_signal_pipe[1]);
  g_signal_pipe[0] = -1;
  g_signal_pipe[1] = -1;

  index_manager.Stop();
  LOG(INFO) << "faiss_server stopped cleanly";
  return 0;
}
