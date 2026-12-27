#include "profiler.h"

#include <atomic>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <functional>
#include <sstream>
#include <thread>

#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <absl/time/clock.h>
#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>
#include <glog/logging.h>

#ifdef ENABLE_JEMALLOC
#include <jemalloc/jemalloc.h>
#endif

#ifdef ENABLE_CUDA
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#endif

#ifdef ENABLE_KINETO
#include <torch/csrc/autograd/profiler_kineto.h>
#include <torch/torch.h>
#endif

namespace torch::serving {
namespace {

uint64_t CurrentThreadIdHash() {
  static thread_local const uint64_t tid =
      static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0x7FFFFFFFFFFFFFFFULL);
  return tid;
}

std::string EscapeJsonString(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 4);
  for (char c : input) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c; break;
    }
  }
  return out;
}

std::string AppendSuffixBeforeExt(const std::string& path, const std::string& suffix, const std::string& fallback_ext) {
  boost::filesystem::path p(path);
  if (p.has_extension()) {
    return (p.parent_path() / (p.stem().string() + suffix + p.extension().string())).string();
  }
  return path + suffix + fallback_ext;
}

#ifdef ENABLE_JEMALLOC
bool MallctlReadBool(const char* name, bool* out) {
  size_t sz = sizeof(bool);
  return mallctl(name, out, &sz, nullptr, 0) == 0;
}

bool MallctlReadSize(const char* name, size_t* out) {
  size_t sz = sizeof(size_t);
  return mallctl(name, out, &sz, nullptr, 0) == 0;
}

void JemallocRefreshEpoch() {
  uint64_t epoch = 1;
  size_t sz = sizeof(epoch);
  mallctl("epoch", &epoch, &sz, &epoch, sz);
}
#endif

}  // namespace

// ---------- ServerTraceRecorder ----------

ServerTraceRecorder::ServerTraceRecorder(size_t max_events) : max_events_(max_events) {}

ServerTraceRecorder& ServerTraceRecorder::Global() {
  static ServerTraceRecorder instance(kDefaultMaxEvents);
  return instance;
}

void ServerTraceRecorder::Start() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.clear();
    events_.reserve(4096);
    dropped_events_ = 0;
  }
  active_.store(true, std::memory_order_release);
}

void ServerTraceRecorder::Stop() {
  active_.store(false, std::memory_order_release);
}

void ServerTraceRecorder::Record(const char* name,
                                 const char* category,
                                 int64_t start_us,
                                 int64_t dur_us,
                                 std::string args_json) {
  if (!active_.load(std::memory_order_relaxed)) {
    return;
  }
  TraceEvent ev;
  ev.name = name != nullptr ? name : "unnamed";
  ev.category = category != nullptr ? category : "infer";
  ev.tid = CurrentThreadIdHash();
  ev.ts_us = start_us;
  ev.dur_us = dur_us >= 0 ? dur_us : 0;
  ev.args_json = std::move(args_json);

  std::lock_guard<std::mutex> lock(mutex_);
  if (events_.size() < max_events_) {
    events_.push_back(std::move(ev));
  } else {
    ++dropped_events_;
  }
}

bool ServerTraceRecorder::ExportChromeTraceJson(const std::string& output_path, uint64_t* out_event_count) {
  std::vector<TraceEvent> snapshot;
  uint64_t dropped = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot.swap(events_);
    dropped = dropped_events_;
    dropped_events_ = 0;
  }

  std::ofstream ofs(output_path, std::ios::trunc);
  if (!ofs.is_open()) {
    LOG(WARNING) << "failed to open trace output file: " << output_path;
    return false;
  }

  ofs << "{\"traceEvents\":[";
  for (size_t i = 0; i < snapshot.size(); ++i) {
    const auto& ev = snapshot[i];
    if (i > 0) {
      ofs << ',';
    }
    ofs << "{\"name\":\"" << EscapeJsonString(ev.name)
        << "\",\"cat\":\"" << EscapeJsonString(ev.category)
        << "\",\"ph\":\"X\",\"pid\":1,\"tid\":" << ev.tid
        << ",\"ts\":" << ev.ts_us
        << ",\"dur\":" << ev.dur_us;
    if (!ev.args_json.empty()) {
      ofs << ",\"args\":" << ev.args_json;
    }
    ofs << '}';
  }
  ofs << "],\"displayTimeUnit\":\"ms\"";
  if (dropped > 0) {
    ofs << ",\"droppedEvents\":" << dropped;
  }
  ofs << "}\n";
  ofs.flush();

  if (out_event_count != nullptr) {
    *out_event_count = static_cast<uint64_t>(snapshot.size());
  }
  return ofs.good();
}

// ---------- ScopedTraceSpan ----------

ScopedTraceSpan::ScopedTraceSpan(const char* name, const char* category, std::string args_json)
    : name_(name),
      category_(category),
      args_json_(std::move(args_json)),
      enabled_(ServerTraceRecorder::Global().IsActive()) {
  if (enabled_) {
    start_us_ = absl::ToUnixMicros(absl::Now());
  }
}

ScopedTraceSpan::~ScopedTraceSpan() {
  if (enabled_) {
    const int64_t end_us = absl::ToUnixMicros(absl::Now());
    ServerTraceRecorder::Global().Record(name_, category_, start_us_, end_us - start_us_, std::move(args_json_));
  }
}

// ---------- JemallocProfiler ----------

bool JemallocProfiler::IsCompiled() {
#ifdef ENABLE_JEMALLOC
  return true;
#else
  return false;
#endif
}

void JemallocProfiler::FillStats(inference::JemallocStats* stats) {
  if (stats == nullptr) {
    return;
  }
  stats->Clear();
#ifdef ENABLE_JEMALLOC
  stats->set_jemalloc_enabled(true);
  bool opt_prof = false;
  if (MallctlReadBool("opt.prof", &opt_prof)) {
    stats->set_prof_compiled(opt_prof);
  }
  bool prof_active = false;
  if (MallctlReadBool("prof.active", &prof_active)) {
    stats->set_prof_active(prof_active);
  }
  JemallocRefreshEpoch();
  size_t val = 0;
  if (MallctlReadSize("stats.allocated", &val)) stats->set_allocated_bytes(val);
  if (MallctlReadSize("stats.active", &val)) stats->set_active_bytes(val);
  if (MallctlReadSize("stats.resident", &val)) stats->set_resident_bytes(val);
  if (MallctlReadSize("stats.mapped", &val)) stats->set_mapped_bytes(val);
  if (MallctlReadSize("stats.metadata", &val)) stats->set_metadata_bytes(val);
#else
  stats->set_jemalloc_enabled(false);
  stats->set_prof_compiled(false);
  stats->set_prof_active(false);
#endif
}

bool JemallocProfiler::Start(bool reset_before_start, std::string* error_msg) {
#ifndef ENABLE_JEMALLOC
  if (error_msg != nullptr) {
    *error_msg = "jemalloc is not enabled in this build (rebuild with -DENABLE_JEMALLOC=ON)";
  }
  return false;
#else
  bool opt_prof = false;
  if (!MallctlReadBool("opt.prof", &opt_prof) || !opt_prof) {
    if (error_msg != nullptr) {
      *error_msg = "jemalloc profiling is not active at runtime; launch with "
                   "MALLOC_CONF=\"prof:true,prof_active:false,lg_prof_sample:19\"";
    }
    return false;
  }
  if (reset_before_start) {
    size_t lg_sample = 19;
    size_t sz = sizeof(lg_sample);
    mallctl("prof.lg_sample", &lg_sample, &sz, nullptr, 0);
    mallctl("prof.reset", nullptr, nullptr, &lg_sample, sizeof(lg_sample));
  }
  bool active = true;
  if (mallctl("prof.active", nullptr, nullptr, &active, sizeof(active)) != 0) {
    if (error_msg != nullptr) {
      *error_msg = "mallctl(prof.active=true) failed";
    }
    return false;
  }
  LOG(INFO) << "jemalloc heap profiling started (reset=" << reset_before_start << ")";
  return true;
#endif
}

bool JemallocProfiler::Dump(const std::string& output_path, std::string* error_msg) {
#ifndef ENABLE_JEMALLOC
  (void)output_path;
  if (error_msg != nullptr) {
    *error_msg = "jemalloc is not enabled in this build";
  }
  return false;
#else
  bool opt_prof = false;
  if (!MallctlReadBool("opt.prof", &opt_prof) || !opt_prof) {
    if (error_msg != nullptr) {
      *error_msg = "jemalloc profiling not enabled; set MALLOC_CONF=\"prof:true,...\"";
    }
    return false;
  }
  const char* path_ptr = output_path.c_str();
  const int rc = mallctl("prof.dump", nullptr, nullptr, &path_ptr, sizeof(path_ptr));
  if (rc != 0) {
    if (error_msg != nullptr) {
      *error_msg = absl::StrFormat("mallctl(prof.dump) failed with errno=%d", rc);
    }
    return false;
  }
  LOG(INFO) << "jemalloc heap profile dumped to " << output_path;
  return true;
#endif
}

bool JemallocProfiler::Stop(const std::string& output_path, std::string* error_msg) {
#ifndef ENABLE_JEMALLOC
  (void)output_path;
  if (error_msg != nullptr) {
    *error_msg = "jemalloc is not enabled in this build";
  }
  return false;
#else
  bool dump_ok = true;
  if (!output_path.empty()) {
    dump_ok = Dump(output_path, error_msg);
  }
  bool active = false;
  const int rc = mallctl("prof.active", nullptr, nullptr, &active, sizeof(active));
  if (rc != 0) {
    if (error_msg != nullptr) {
      *error_msg = absl::StrFormat("mallctl(prof.active=false) failed with errno=%d", rc);
    }
    return false;
  }
  LOG(INFO) << "jemalloc heap profiling stopped";
  return dump_ok;
#endif
}

// ---------- ProfileManager ----------

ProfileManager::ProfileManager() = default;

ProfileManager::~ProfileManager() {
  Shutdown();
}

ProfileManager& ProfileManager::Global() {
  static ProfileManager instance;
  return instance;
}

void ProfileManager::SetDefaultOutputDir(const std::string& dir) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!dir.empty()) {
    default_output_dir_ = dir;
  }
}

std::string ProfileManager::DefaultOutputDir() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return default_output_dir_;
}

std::string ProfileManager::GenerateSessionId(inference::ProfileTarget target) {
  const auto now_us = absl::ToUnixMicros(absl::Now());
  return absl::StrFormat("%s_%lld", inference::ProfileTarget_Name(target).c_str(),
                         static_cast<long long>(now_us));
}

std::string ProfileManager::BuildDefaultPath(const std::string& session_id, const std::string& ext) const {
  return (boost::filesystem::path(default_output_dir_) / (session_id + ext)).string();
}

bool ProfileManager::EnsureParentDir(const std::string& file_path) {
  boost::filesystem::path p(file_path);
  auto parent = p.parent_path();
  if (parent.empty()) {
    return true;
  }
  boost::system::error_code ec;
  if (!boost::filesystem::exists(parent, ec)) {
    boost::filesystem::create_directories(parent, ec);
    if (ec) {
      LOG(WARNING) << "failed to create profile dir " << parent.string() << ": " << ec.message();
      return false;
    }
  }
  return true;
}

void ProfileManager::EnsureKinetoThread() {
  std::lock_guard<std::mutex> lock(kineto_mutex_);
  if (kineto_thread_started_) {
    return;
  }
  kineto_thread_started_ = true;
  kineto_thread_ = std::thread([this]() { KinetoThreadLoop(); });
}

void ProfileManager::KinetoThreadLoop() {
  while (true) {
    KinetoCommand* cmd = nullptr;
    {
      std::unique_lock<std::mutex> lock(kineto_mutex_);
      kineto_cv_.wait(lock, [this]() { return !kineto_queue_.empty(); });
      cmd = kineto_queue_.front();
      kineto_queue_.pop_front();
    }
    if (cmd == nullptr) {
      continue;
    }
    if (cmd->type == KinetoCommand::Type::EXIT) {
      std::lock_guard<std::mutex> lk(cmd->mu);
      cmd->ok = true;
      cmd->done = true;
      cmd->cv.notify_one();
      return;
    }

#ifdef ENABLE_KINETO
    using namespace torch::autograd::profiler;
    try {
      if (cmd->type == KinetoCommand::Type::START) {
        std::set<ActivityType> activities;
        const auto target = cmd->start_opts.target;
        if (target == inference::PROFILE_TARGET_CPU || target == inference::PROFILE_TARGET_CPU_AND_GPU) {
          activities.insert(ActivityType::CPU);
        }
        if ((target == inference::PROFILE_TARGET_GPU || target == inference::PROFILE_TARGET_CPU_AND_GPU) &&
            torch::cuda::is_available()) {
          activities.insert(ActivityType::CUDA);
        }
        if (activities.empty()) {
          activities.insert(ActivityType::CPU);
        }
        ProfilerConfig cfg(
            ProfilerState::KINETO,
            cmd->start_opts.record_shapes,
            cmd->start_opts.profile_memory,
            cmd->start_opts.with_stack,
            /*with_flops=*/false,
            /*with_modules=*/false);
        prepareProfiler(cfg, activities);
        enableProfiler(cfg, activities);
        cmd->ok = true;
      } else if (cmd->type == KinetoCommand::Type::STOP) {
#ifdef ENABLE_CUDA
        if (torch::cuda::is_available()) {
          torch::cuda::synchronize();
        }
#endif
        auto result = disableProfiler();
        if (result != nullptr && !cmd->trace_output_path.empty()) {
          result->save(cmd->trace_output_path);
          cmd->ok = true;
        } else {
          cmd->error = "Kineto disableProfiler returned null result";
          cmd->ok = false;
        }
      }
    } catch (const std::exception& e) {
      cmd->error = e.what();
      cmd->ok = false;
    } catch (...) {
      cmd->error = "unknown Kineto profiler error";
      cmd->ok = false;
    }
#else
    cmd->error = "Kineto profiler not compiled in this build";
    cmd->ok = false;
#endif

    {
      std::lock_guard<std::mutex> lk(cmd->mu);
      cmd->done = true;
      cmd->cv.notify_one();
    }
  }
}

bool ProfileManager::SubmitKinetoCommand(KinetoCommand* cmd) {
  EnsureKinetoThread();
  {
    std::lock_guard<std::mutex> lock(kineto_mutex_);
    kineto_queue_.push_back(cmd);
  }
  kineto_cv_.notify_one();

  std::unique_lock<std::mutex> lk(cmd->mu);
  cmd->cv.wait(lk, [cmd]() { return cmd->done; });
  return cmd->ok;
}

void ProfileManager::StartWatchdog(int32_t max_duration_sec, const std::string& session_id) {
  StopWatchdog();
  if (max_duration_sec <= 0) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(watchdog_mutex_);
    watchdog_cancel_ = false;
  }
  watchdog_thread_ = std::thread([this, max_duration_sec, session_id]() {
    std::unique_lock<std::mutex> lock(watchdog_mutex_);
    const bool cancelled = watchdog_cv_.wait_for(
        lock, std::chrono::seconds(max_duration_sec), [this]() { return watchdog_cancel_; });
    if (!cancelled) {
      lock.unlock();
      inference::ProfileTarget target_to_stop;
      {
        std::lock_guard<std::mutex> st_lock(mutex_);
        if (!cpu_gpu_active_ || active_session_id_ != session_id) {
          return;
        }
        target_to_stop = active_target_;
      }
      LOG(INFO) << "Profile watchdog expired after " << max_duration_sec
                << "s; auto-stopping session " << session_id;
      StopProfile(target_to_stop);
    }
  });
}

void ProfileManager::StopWatchdog() {
  {
    std::lock_guard<std::mutex> lock(watchdog_mutex_);
    watchdog_cancel_ = true;
  }
  watchdog_cv_.notify_all();
  if (watchdog_thread_.joinable()) {
    if (watchdog_thread_.get_id() != std::this_thread::get_id()) {
      watchdog_thread_.join();
    } else {
      watchdog_thread_.detach();
    }
  }
}

ProfileStartResult ProfileManager::StartProfile(const ProfileStartOptions& options) {
  ProfileStartResult res;

  if (options.target == inference::PROFILE_TARGET_JEMALLOC_HEAP) {
    const std::string session_id = GenerateSessionId(options.target);
    const std::string path =
        options.output_path.empty() ? BuildDefaultPath(session_id, ".heap") : options.output_path;
    EnsureParentDir(path);
    std::string err;
    if (!JemallocProfiler::Start(options.reset_heap_before_start, &err)) {
      res.started = false;
      res.message = err;
      return res;
    }
    res.started = true;
    res.session_id = session_id;
    res.output_path = path;
    res.message = "jemalloc heap profiling started";
    return res;
  }

  // CPU / GPU / CPU_AND_GPU profiling.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cpu_gpu_active_) {
      res.started = false;
      res.message = absl::StrCat("profiling session already active: ", active_session_id_);
      res.session_id = active_session_id_;
      res.output_path = active_output_path_;
      return res;
    }
    active_session_id_ = GenerateSessionId(options.target);
    active_target_ = options.target;
    active_output_path_ =
        options.output_path.empty() ? BuildDefaultPath(active_session_id_, ".json") : options.output_path;
    session_start_ = std::chrono::steady_clock::now();
    cpu_gpu_active_ = true;
    res.session_id = active_session_id_;
    res.output_path = active_output_path_;
  }

  EnsureParentDir(res.output_path);
  ServerTraceRecorder::Global().Start();

  std::string notes = "server trace started";
#ifdef ENABLE_KINETO
  KinetoCommand cmd;
  cmd.type = KinetoCommand::Type::START;
  cmd.start_opts = options;
  if (SubmitKinetoCommand(&cmd)) {
    std::lock_guard<std::mutex> lock(mutex_);
    kineto_active_ = true;
    notes += "; kineto enabled";
  } else {
    LOG(WARNING) << "Kineto start failed (continuing with server trace): " << cmd.error;
    notes += "; kineto failed: " + cmd.error;
  }
#endif

#ifdef ENABLE_CUDA
  if (options.target == inference::PROFILE_TARGET_GPU ||
      options.target == inference::PROFILE_TARGET_CPU_AND_GPU) {
    if (cudaProfilerStart() == cudaSuccess) {
      std::lock_guard<std::mutex> lock(mutex_);
      cuda_profiler_active_ = true;
      notes += "; cudaProfilerStart ok";
    }
  }
#endif

  const int32_t max_sec = options.max_duration_sec > 0 ? options.max_duration_sec : 60;
  StartWatchdog(max_sec, res.session_id);

  res.started = true;
  res.message = notes;
  LOG(INFO) << "Started profile session " << res.session_id << " (" << notes << ") -> " << res.output_path;
  return res;
}

ProfileStopResult ProfileManager::StopProfile(inference::ProfileTarget target,
                                              const std::string& output_path_override) {
  ProfileStopResult res;

  if (target == inference::PROFILE_TARGET_JEMALLOC_HEAP) {
    const std::string session_id = GenerateSessionId(target);
    const std::string path =
        output_path_override.empty() ? BuildDefaultPath(session_id, ".heap") : output_path_override;
    EnsureParentDir(path);
    std::string err;
    if (!JemallocProfiler::Stop(path, &err)) {
      res.stopped = false;
      res.message = err;
    } else {
      res.stopped = true;
      res.message = "jemalloc heap profiling stopped and dumped";
      res.output_files.push_back(path);
      std::lock_guard<std::mutex> lock(mutex_);
      last_heap_file_ = path;
    }
    JemallocProfiler::FillStats(&res.heap_stats);
    return res;
  }

  std::string out_path;
  std::string session_id;
  bool stop_kineto = false;
  bool stop_cuda_profiler = false;
  std::chrono::steady_clock::time_point start_tp{};
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!cpu_gpu_active_) {
      res.stopped = false;
      res.message = "no active CPU/GPU profile session";
      JemallocProfiler::FillStats(&res.heap_stats);
      return res;
    }
    cpu_gpu_active_ = false;
    stop_kineto = kineto_active_;
    kineto_active_ = false;
    stop_cuda_profiler = cuda_profiler_active_;
    cuda_profiler_active_ = false;
    session_id = active_session_id_;
    out_path = output_path_override.empty() ? active_output_path_ : output_path_override;
    start_tp = session_start_;
  }

  StopWatchdog();
  res.duration_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_tp).count();

  ServerTraceRecorder::Global().Stop();
  EnsureParentDir(out_path);

  uint64_t event_count = 0;
  if (ServerTraceRecorder::Global().ExportChromeTraceJson(out_path, &event_count)) {
    res.output_files.push_back(out_path);
    res.recorded_events = event_count;
    std::lock_guard<std::mutex> lock(mutex_);
    last_trace_file_ = out_path;
  } else {
    LOG(WARNING) << "failed to export server Chrome trace JSON to " << out_path;
  }

#ifdef ENABLE_CUDA
  if (stop_cuda_profiler) {
    cudaProfilerStop();
  }
#else
  (void)stop_cuda_profiler;
#endif

#ifdef ENABLE_KINETO
  if (stop_kineto) {
    const std::string kineto_path = AppendSuffixBeforeExt(out_path, "_kineto", ".json");
    KinetoCommand cmd;
    cmd.type = KinetoCommand::Type::STOP;
    cmd.trace_output_path = kineto_path;
    if (SubmitKinetoCommand(&cmd)) {
      res.output_files.push_back(kineto_path);
    } else {
      LOG(WARNING) << "Kineto stop failed: " << cmd.error;
    }
  }
#else
  (void)stop_kineto;
#endif

  JemallocProfiler::FillStats(&res.heap_stats);
  res.stopped = true;
  res.message = absl::StrFormat("stopped session %s (%lld ms, %llu trace events)",
                                session_id.c_str(),
                                static_cast<long long>(res.duration_ms),
                                static_cast<unsigned long long>(res.recorded_events));
  LOG(INFO) << res.message;
  return res;
}

ProfileDumpResult ProfileManager::DumpHeapProfile(const std::string& output_path, bool reset_after_dump) {
  ProfileDumpResult res;
  const std::string session_id = GenerateSessionId(inference::PROFILE_TARGET_JEMALLOC_HEAP);
  const std::string path =
      output_path.empty() ? BuildDefaultPath(session_id, ".heap") : output_path;
  EnsureParentDir(path);

  std::string err;
  if (!JemallocProfiler::Dump(path, &err)) {
    res.dumped = false;
    res.message = err;
  } else {
    res.dumped = true;
    res.output_path = path;
    res.message = "heap profile dumped";
    {
      std::lock_guard<std::mutex> lock(mutex_);
      last_heap_file_ = path;
    }
    if (reset_after_dump) {
#ifdef ENABLE_JEMALLOC
      size_t lg_sample = 19;
      size_t sz = sizeof(lg_sample);
      mallctl("prof.lg_sample", &lg_sample, &sz, nullptr, 0);
      mallctl("prof.reset", nullptr, nullptr, &lg_sample, sizeof(lg_sample));
#endif
    }
  }
  JemallocProfiler::FillStats(&res.heap_stats);
  return res;
}

void ProfileManager::GetStatus(inference::GetProfileStatusResponse* response) const {
  if (response == nullptr) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    response->set_cpu_gpu_profiling(cpu_gpu_active_);
    response->set_active_target(active_target_);
    response->set_session_id(active_session_id_);
    if (cpu_gpu_active_) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - session_start_)
                               .count();
      response->set_elapsed_ms(elapsed);
    }
    response->set_last_trace_file(last_trace_file_);
    response->set_last_heap_file(last_heap_file_);
  }
  JemallocProfiler::FillStats(response->mutable_heap_stats());
}

void ProfileManager::Shutdown() {
  StopWatchdog();
  bool was_active = false;
  inference::ProfileTarget target = inference::PROFILE_TARGET_CPU;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    was_active = cpu_gpu_active_;
    target = active_target_;
  }
  if (was_active) {
    StopProfile(target);
  }

  bool join_thread = false;
  {
    std::lock_guard<std::mutex> lock(kineto_mutex_);
    join_thread = kineto_thread_started_;
  }
  if (join_thread) {
    KinetoCommand exit_cmd;
    exit_cmd.type = KinetoCommand::Type::EXIT;
    SubmitKinetoCommand(&exit_cmd);
    if (kineto_thread_.joinable()) {
      kineto_thread_.join();
    }
    std::lock_guard<std::mutex> lock(kineto_mutex_);
    kineto_thread_started_ = false;
  }
}

}
