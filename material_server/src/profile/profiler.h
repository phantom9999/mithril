#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "proto/profile_service.pb.h"
#include "proto/server_config.pb.h"

namespace material {

struct TraceEvent {
  std::string name;
  std::string category;
  uint64_t tid = 0;
  int64_t ts_us = 0;
  int64_t dur_us = 0;
  std::string args_json;
};

// Low-overhead multi-threaded Chrome Trace / Perfetto recorder.
// Checking IsActive() when disabled is a single relaxed atomic load.
class TraceRecorder {
 public:
  static constexpr size_t kDefaultMaxEvents = 500000;

  explicit TraceRecorder(size_t max_events = kDefaultMaxEvents);

  static TraceRecorder& Global();

  void Configure(size_t max_events);
  bool IsActive() const { return active_.load(std::memory_order_relaxed); }
  void Start();
  void Stop();
  void Record(const char* name,
              const char* category,
              int64_t start_us,
              int64_t dur_us,
              std::string args_json = "");
  bool ExportChromeTraceJson(const std::string& output_path,
                             uint64_t* out_event_count);

 private:
  std::atomic<bool> active_{false};
  std::mutex mutex_;
  size_t max_events_ = kDefaultMaxEvents;
  std::vector<TraceEvent> events_;
  uint64_t dropped_events_ = 0;
};

// RAII span recording into TraceRecorder only when profiling is active.
class ScopedTraceSpan {
 public:
  ScopedTraceSpan(const char* name,
                  const char* category = "material",
                  std::string args_json = "");
  ~ScopedTraceSpan();

  ScopedTraceSpan(const ScopedTraceSpan&) = delete;
  ScopedTraceSpan& operator=(const ScopedTraceSpan&) = delete;

 private:
  const char* name_ = nullptr;
  const char* category_ = nullptr;
  int64_t start_us_ = 0;
  std::string args_json_;
  bool enabled_ = false;
};

// Runtime wrapper around jemalloc mallctl heap profiling APIs.
class JemallocProfiler {
 public:
  static bool IsCompiled();
  static void FillStats(JemallocStats* stats);
  static bool Start(bool reset_before_start, std::string* error_msg);
  static bool Dump(const std::string& output_path, std::string* error_msg);
  static bool Reset(std::string* error_msg);
  static bool Stop(const std::string& output_path, std::string* error_msg);
};

// Runtime wrapper around gperftools libprofiler (CPU sampling only; no tcmalloc).
class CpuSamplingProfiler {
 public:
  static bool IsCompiled();
  static bool Start(const std::string& output_path, std::string* error_msg);
  static void Stop();
};

// Coordinates CPU sampling (.prof), Chrome Trace (.json), and jemalloc heap profiling.
class ProfileManager {
 public:
  ProfileManager() = default;
  ~ProfileManager();

  ProfileManager(const ProfileManager&) = delete;
  ProfileManager& operator=(const ProfileManager&) = delete;

  static ProfileManager& Global();

  void Configure(const ProfileConfig& config);
  void StartProfile(const StartProfileRequest& request,
                    StartProfileResponse* response);
  void StopProfile(const StopProfileRequest& request,
                   StopProfileResponse* response);
  void DumpHeapProfile(const DumpHeapProfileRequest& request,
                       DumpHeapProfileResponse* response);
  void GetStatus(GetProfileStatusResponse* response) const;
  void Shutdown();

 private:
  void StartWatchdog(int32_t max_duration_sec, const std::string& session_id);
  void StopWatchdog();
  void ResolveCpuOutputPaths(const std::string& requested_path,
                             const std::string& session_id,
                             std::string* cpu_prof_path,
                             std::string* trace_json_path) const;
  std::string BuildDefaultPath(const std::string& session_id,
                               const std::string& ext) const;
  static std::string GenerateSessionId(ProfileTarget target);
  static bool EnsureParentDir(const std::string& file_path);

  mutable std::mutex mutex_;
  std::string output_dir_ = "/tmp/material_profiles";
  int32_t default_cpu_duration_sec_ = 60;

  bool cpu_active_ = false;
  bool cpu_sampling_active_ = false;
  std::string active_session_id_;
  std::string active_cpu_prof_path_;
  std::string active_trace_path_;
  std::chrono::steady_clock::time_point session_start_{};

  std::string last_cpu_prof_file_;
  std::string last_trace_file_;
  std::string last_heap_file_;

  std::mutex watchdog_mutex_;
  std::condition_variable watchdog_cv_;
  std::thread watchdog_thread_;
  bool watchdog_cancel_ = false;
};

}  // namespace material
