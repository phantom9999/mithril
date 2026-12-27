#include <atomic>
#include <chrono>
#include <csignal>
#include <thread>

#include <absl/cleanup/cleanup.h>
#include <absl/strings/str_format.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include "service/torch_server.h"
#include "version.h"

namespace {
volatile std::sig_atomic_t g_stop_requested = 0;

void SignalHandler(int /*signum*/) {
  g_stop_requested = 1;
}
}  // namespace

int main(int argc, char** argv) {
  google::SetVersionString(
      absl::StrFormat("%s:%s", torch::serving::branch_name.c_str(), torch::serving::commit_hash.c_str()));
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  auto cleanup = absl::MakeCleanup([]() {
    google::ShutdownGoogleLogging();
    google::ShutDownCommandLineFlags();
  });

  torch::serving::TorchServer torch_server;
  std::signal(SIGINT, SignalHandler);
  std::signal(SIGTERM, SignalHandler);

  if (!torch_server.Init()) {
    return -1;
  }

  std::atomic<bool> done{false};
  std::thread signal_watcher([&]() {
    while (!done.load()) {
      if (g_stop_requested != 0) {
        LOG(INFO) << "Stop signal received, shutting down server...";
        torch_server.Shutdown();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });

  torch_server.WaitUntilStop();
  done.store(true);
  if (signal_watcher.joinable()) {
    signal_watcher.join();
  }

  return 0;
}
