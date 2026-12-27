#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "profile_service.pb.h"

namespace torch::serving {

struct TraceEvent {
  std::string name;
  std::string category;
  uint64_t tid{0};
  int64_t ts_us{0};
  int64_t dur_us{0};
  std::string args_json;
};

// Low-overhead multi-threaded Chrome Trace / Perfetto recorder.
// When inactive, checking IsActive() is a single relaxed atomic load.
class ServerTraceRecorder {
 public:
  static constexpr size_t kDefaultMaxEvents = 500000;

  explicit ServerTraceRecorder(size_t max_events = kDefaultMaxEvents);

  static ServerTraceRecorder& Global();

  bool IsActive() const { return active_.load(std::memory_order_relaxed); }
  void Start();
  void Stop();
  void Record(const char* name,
              const char* category,
              int64_t start_us,
              int64_t dur_us,
              std::string args_json = "");
  bool ExportChromeTraceJson(const std::string& output_path, uint64_t* out_event_count);

 private:
  const size_t max_events_;
  std::atomic<bool> active_{false};
  std::mutex mutex_;
  std::vector<TraceEvent> events_;
  uint64_t dropped_events_{0};
};

// RAII span that records into ServerTraceRecorder only when profiling is active.
class ScopedTraceSpan {
 public:
  ScopedTraceSpan(const char* name, const char* category = "infer", std::string args_json = "");
  ~ScopedTraceSpan();

  ScopedTraceSpan(const ScopedTraceSpan&) = delete;
  ScopedTraceSpan& operator=(const ScopedTraceSpan&) = delete;

 private:
  const char* name_{nullptr};
  const char* category_{nullptr};
  int64_t start_us_{0};
  std::string args_json_;
  bool enabled_{false};
};

// Runtime wrapper over jemalloc mallctl profiling APIs.
class JemallocProfiler {
 public:
  static bool IsCompiled();
  static void FillStats(inference::JemallocStats* stats);
  static bool Start(bool reset_before_start, std::string* error_msg);
  static bool Dump(const std::string& output_path, std::string* error_msg);
  static bool Stop(const std::string& output_path, std::string* error_msg);
};

struct ProfileStartOptions {
  inference::ProfileTarget target{inference::PROFILE_TARGET_CPU};
  std::string output_path;
  bool record_shapes{true};
  bool profile_memory{true};
  bool with_stack{false};
  int32_t max_duration_sec{60};
  bool reset_heap_before_start{false};
};

struct ProfileStartResult {
  bool started{false};
  std::string message;
  std::string session_id;
  std::string output_path;
};

struct ProfileStopResult {
  bool stopped{false};
  std::string message;
  std::vector<std::string> output_files;
  int64_t duration_ms{0};
  uint64_t recorded_events{0};
  inference::JemallocStats heap_stats;
};

struct ProfileDumpResult {
  bool dumped{false};
  std::string message;
  std::string output_path;
  inference::JemallocStats heap_stats;
};

// Unified manager coordinating:
//   - ServerTraceRecorder (Chrome Trace JSON for end-to-end RPC/batch/tensor spans)
//   - PyTorch Kineto profiler (CPU + CUDA kernels, run on a dedicated persistent thread)
//   - NVIDIA CUDA profiler API (cudaProfilerStart/Stop for Nsight)
//   - Jemalloc heap profiler (opt.prof / prof.active / prof.dump)
class ProfileManager {
 public:
  ProfileManager();
  ~ProfileManager();

  ProfileManager(const ProfileManager&) = delete;
  ProfileManager& operator=(const ProfileManager&) = delete;

  static ProfileManager& Global();

  void SetDefaultOutputDir(const std::string& dir);
  std::string DefaultOutputDir() const;

  ProfileStartResult StartProfile(const ProfileStartOptions& options);
  ProfileStopResult StopProfile(inference::ProfileTarget target, const std::string& output_path_override = "");
  ProfileDumpResult DumpHeapProfile(const std::string& output_path, bool reset_after_dump);
  void GetStatus(inference::GetProfileStatusResponse* response) const;
  void Shutdown();

 private:
  struct KinetoCommand {
    enum class Type { START, STOP, EXIT };
    Type type{Type::START};
    ProfileStartOptions start_opts;
    std::string trace_output_path;
    bool ok{false};
    std::string error;
    bool done{false};
    std::mutex mu;
    std::condition_variable cv;
  };

  void EnsureKinetoThread();
  void KinetoThreadLoop();
  bool SubmitKinetoCommand(KinetoCommand* cmd);
  void StartWatchdog(int32_t max_duration_sec, const std::string& session_id);
  void StopWatchdog();
  std::string BuildDefaultPath(const std::string& session_id, const std::string& ext) const;
  static std::string GenerateSessionId(inference::ProfileTarget target);
  static bool EnsureParentDir(const std::string& file_path);

  mutable std::mutex mutex_;
  std::string default_output_dir_{"/tmp/infer_profiles"};

  bool cpu_gpu_active_{false};
  bool kineto_active_{false};
  bool cuda_profiler_active_{false};
  inference::ProfileTarget active_target_{inference::PROFILE_TARGET_CPU};
  std::string active_session_id_;
  std::string active_output_path_;
  std::chrono::steady_clock::time_point session_start_{};
  std::string last_trace_file_;
  std::string last_heap_file_;

  std::mutex kineto_mutex_;
  std::condition_variable kineto_cv_;
  std::deque<KinetoCommand*> kineto_queue_;
  std::thread kineto_thread_;
  bool kineto_thread_started_{false};

  std::mutex watchdog_mutex_;
  std::condition_variable watchdog_cv_;
  std::thread watchdog_thread_;
  bool watchdog_cancel_{false};
};

}
