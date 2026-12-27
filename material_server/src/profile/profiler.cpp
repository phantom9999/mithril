#include "profile/profiler.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <system_error>
#include <utility>

#include <glog/logging.h>

#include "common/time_utils.h"

#ifdef ENABLE_JEMALLOC
#include <jemalloc/jemalloc.h>
#endif

#ifdef ENABLE_CPU_PROFILER
#include <gperftools/profiler.h>
#endif

namespace material {
namespace {

uint64_t CurrentThreadIdHash() {
  static thread_local const uint64_t tid = static_cast<uint64_t>(
      std::hash<std::thread::id>{}(std::this_thread::get_id()) &
      0x7FFFFFFFFFFFFFFFULL);
  return tid;
}

std::string EscapeJsonString(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 4);
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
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

bool EnsureJemallocProfOptEnabled(std::string* error_msg) {
  bool opt_prof = false;
  if (!MallctlReadBool("opt.prof", &opt_prof) || !opt_prof) {
    if (error_msg != nullptr) {
      *error_msg =
          "jemalloc profiling is not enabled at runtime; launch with "
          "MALLOC_CONF=\"prof:true,prof_active:false,lg_prof_sample:19\"";
    }
    return false;
  }
  return true;
}
#endif

}  // namespace

// ---------- TraceRecorder ----------

TraceRecorder::TraceRecorder(size_t max_events)
    : max_events_(std::max<size_t>(1, max_events)) {}

TraceRecorder& TraceRecorder::Global() {
  static TraceRecorder instance(kDefaultMaxEvents);
  return instance;
}

void TraceRecorder::Configure(size_t max_events) {
  if (max_events == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  max_events_ = max_events;
}

void TraceRecorder::Start() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.clear();
    events_.reserve(std::min<size_t>(max_events_, 4096));
    dropped_events_ = 0;
  }
  active_.store(true, std::memory_order_release);
}

void TraceRecorder::Stop() {
  active_.store(false, std::memory_order_release);
}

void TraceRecorder::Record(const char* name,
                           const char* category,
                           int64_t start_us,
                           int64_t dur_us,
                           std::string args_json) {
  if (!active_.load(std::memory_order_relaxed)) {
    return;
  }

  TraceEvent ev;
  ev.name = name != nullptr ? name : "unnamed";
  ev.category = category != nullptr ? category : "material";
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

bool TraceRecorder::ExportChromeTraceJson(const std::string& output_path,
                                          uint64_t* out_event_count) {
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
    LOG(WARNING) << "Failed to open trace output file: " << output_path;
    return false;
  }

  ofs << "{\"traceEvents\":[";
  for (size_t i = 0; i < snapshot.size(); ++i) {
    const auto& ev = snapshot[i];
    if (i > 0) {
      ofs << ',';
    }
    ofs << "{\"name\":\"" << EscapeJsonString(ev.name) << "\",\"cat\":\""
        << EscapeJsonString(ev.category) << "\",\"ph\":\"X\",\"pid\":1,\"tid\":"
        << ev.tid << ",\"ts\":" << ev.ts_us << ",\"dur\":" << ev.dur_us;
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

ScopedTraceSpan::ScopedTraceSpan(const char* name,
                                 const char* category,
                                 std::string args_json)
    : name_(name),
      category_(category),
      args_json_(std::move(args_json)),
      enabled_(TraceRecorder::Global().IsActive()) {
  if (enabled_) {
    start_us_ = NowUs();
  }
}

ScopedTraceSpan::~ScopedTraceSpan() {
  if (enabled_) {
    const int64_t end_us = NowUs();
    TraceRecorder::Global().Record(
        name_, category_, start_us_, end_us - start_us_, std::move(args_json_));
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

void JemallocProfiler::FillStats(JemallocStats* stats) {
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
  if (MallctlReadSize("stats.allocated", &val)) {
    stats->set_allocated_bytes(val);
  }
  if (MallctlReadSize("stats.active", &val)) {
    stats->set_active_bytes(val);
  }
  if (MallctlReadSize("stats.resident", &val)) {
    stats->set_resident_bytes(val);
  }
  if (MallctlReadSize("stats.mapped", &val)) {
    stats->set_mapped_bytes(val);
  }
  if (MallctlReadSize("stats.metadata", &val)) {
    stats->set_metadata_bytes(val);
  }
  if (MallctlReadSize("stats.retained", &val)) {
    stats->set_retained_bytes(val);
  }
#else
  stats->set_jemalloc_enabled(false);
  stats->set_prof_compiled(false);
  stats->set_prof_active(false);
#endif
}

bool JemallocProfiler::Start(bool reset_before_start, std::string* error_msg) {
#ifndef ENABLE_JEMALLOC
  (void)reset_before_start;
  if (error_msg != nullptr) {
    *error_msg =
        "jemalloc is not enabled in this build (rebuild with -DENABLE_JEMALLOC=ON)";
  }
  return false;
#else
  if (!EnsureJemallocProfOptEnabled(error_msg)) {
    return false;
  }
  if (reset_before_start && !Reset(error_msg)) {
    return false;
  }

  bool active = true;
  const int rc =
      mallctl("prof.active", nullptr, nullptr, &active, sizeof(active));
  if (rc != 0) {
    if (error_msg != nullptr) {
      *error_msg = "mallctl(prof.active=true) failed with errno=" +
                   std::to_string(rc);
    }
    return false;
  }

  LOG(INFO) << "jemalloc heap profiling started (reset=" << reset_before_start
            << ")";
  return true;
#endif
}

bool JemallocProfiler::Dump(const std::string& output_path,
                            std::string* error_msg) {
#ifndef ENABLE_JEMALLOC
  (void)output_path;
  if (error_msg != nullptr) {
    *error_msg = "jemalloc is not enabled in this build";
  }
  return false;
#else
  if (!EnsureJemallocProfOptEnabled(error_msg)) {
    return false;
  }
  if (output_path.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "heap profile output_path must not be empty";
    }
    return false;
  }

  const char* path_ptr = output_path.c_str();
  const int rc =
      mallctl("prof.dump", nullptr, nullptr, &path_ptr, sizeof(path_ptr));
  if (rc != 0) {
    if (error_msg != nullptr) {
      *error_msg =
          "mallctl(prof.dump) failed with errno=" + std::to_string(rc);
    }
    return false;
  }

  LOG(INFO) << "jemalloc heap profile dumped to " << output_path;
  return true;
#endif
}

bool JemallocProfiler::Reset(std::string* error_msg) {
#ifndef ENABLE_JEMALLOC
  if (error_msg != nullptr) {
    *error_msg = "jemalloc is not enabled in this build";
  }
  return false;
#else
  if (!EnsureJemallocProfOptEnabled(error_msg)) {
    return false;
  }

  size_t lg_sample = 19;
  size_t sz = sizeof(lg_sample);
  mallctl("prof.lg_sample", &lg_sample, &sz, nullptr, 0);
  const int rc =
      mallctl("prof.reset", nullptr, nullptr, &lg_sample, sizeof(lg_sample));
  if (rc != 0) {
    if (error_msg != nullptr) {
      *error_msg =
          "mallctl(prof.reset) failed with errno=" + std::to_string(rc);
    }
    return false;
  }

  LOG(INFO) << "jemalloc heap profile reset (lg_sample=" << lg_sample << ")";
  return true;
#endif
}

bool JemallocProfiler::Stop(const std::string& output_path,
                            std::string* error_msg) {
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
  const int rc =
      mallctl("prof.active", nullptr, nullptr, &active, sizeof(active));
  if (rc != 0) {
    if (error_msg != nullptr) {
      *error_msg = "mallctl(prof.active=false) failed with errno=" +
                   std::to_string(rc);
    }
    return false;
  }

  LOG(INFO) << "jemalloc heap profiling stopped";
  return dump_ok;
#endif
}

// ---------- CpuSamplingProfiler ----------

bool CpuSamplingProfiler::IsCompiled() {
#ifdef ENABLE_CPU_PROFILER
  return true;
#else
  return false;
#endif
}

bool CpuSamplingProfiler::Start(const std::string& output_path,
                                std::string* error_msg) {
#ifndef ENABLE_CPU_PROFILER
  (void)output_path;
  if (error_msg != nullptr) {
    *error_msg =
        "gperftools libprofiler is not enabled in this build (ENABLE_CPU_PROFILER=OFF)";
  }
  return false;
#else
  if (output_path.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "CPU profile output_path must not be empty";
    }
    return false;
  }
  if (ProfilerStart(output_path.c_str()) == 0) {
    if (error_msg != nullptr) {
      *error_msg = "ProfilerStart failed for path: " + output_path;
    }
    return false;
  }
  LOG(INFO) << "gperftools CPU sampling profiler started -> " << output_path;
  return true;
#endif
}

void CpuSamplingProfiler::Stop() {
#ifdef ENABLE_CPU_PROFILER
  ProfilerFlush();
  ProfilerStop();
  LOG(INFO) << "gperftools CPU sampling profiler stopped";
#endif
}

// ---------- ProfileManager ----------

ProfileManager::~ProfileManager() {
  Shutdown();
}

ProfileManager& ProfileManager::Global() {
  static ProfileManager instance;
  return instance;
}

void ProfileManager::Configure(const ProfileConfig& config) {
  std::string configured_dir;
  int32_t configured_duration = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config.output_dir().empty()) {
      output_dir_ = config.output_dir();
    }
    if (config.default_cpu_duration_sec() > 0) {
      default_cpu_duration_sec_ = config.default_cpu_duration_sec();
    }
    configured_dir = output_dir_;
    configured_duration = default_cpu_duration_sec_;
  }
  if (config.max_trace_events() > 0) {
    TraceRecorder::Global().Configure(
        static_cast<size_t>(config.max_trace_events()));
  }
  LOG(INFO) << "ProfileManager configured: output_dir=" << configured_dir
            << ", default_cpu_duration_sec=" << configured_duration
            << ", max_trace_events=" << config.max_trace_events()
            << ", cpu_profiler_compiled=" << CpuSamplingProfiler::IsCompiled()
            << ", jemalloc_compiled=" << JemallocProfiler::IsCompiled();
}

std::string ProfileManager::GenerateSessionId(ProfileTarget target) {
  const std::string prefix =
      (target == PROFILE_TARGET_JEMALLOC_HEAP) ? "heap" : "cpu";
  return prefix + "_" + std::to_string(NowUs());
}

std::string ProfileManager::BuildDefaultPath(const std::string& session_id,
                                             const std::string& ext) const {
  return (std::filesystem::path(output_dir_) / (session_id + ext)).string();
}

void ProfileManager::ResolveCpuOutputPaths(const std::string& requested_path,
                                           const std::string& session_id,
                                           std::string* cpu_prof_path,
                                           std::string* trace_json_path) const {
  if (requested_path.empty()) {
    *cpu_prof_path = BuildDefaultPath(session_id, ".prof");
    *trace_json_path = BuildDefaultPath(session_id, ".json");
    return;
  }

  const std::filesystem::path p(requested_path);
  const std::string ext = p.extension().string();
  if (ext == ".json") {
    *trace_json_path = p.string();
    *cpu_prof_path =
        (p.parent_path() / (p.stem().string() + ".prof")).string();
  } else if (ext == ".prof") {
    *cpu_prof_path = p.string();
    *trace_json_path =
        (p.parent_path() / (p.stem().string() + ".json")).string();
  } else {
    *cpu_prof_path = requested_path + ".prof";
    *trace_json_path = requested_path + ".json";
  }
}

bool ProfileManager::EnsureParentDir(const std::string& file_path) {
  const std::filesystem::path parent =
      std::filesystem::path(file_path).parent_path();
  if (parent.empty()) {
    return true;
  }
  std::error_code ec;
  if (!std::filesystem::exists(parent, ec)) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      LOG(WARNING) << "Failed to create profile dir " << parent.string() << ": "
                   << ec.message();
      return false;
    }
  }
  return true;
}

void ProfileManager::StartWatchdog(int32_t max_duration_sec,
                                   const std::string& session_id) {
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
        lock,
        std::chrono::seconds(max_duration_sec),
        [this]() { return watchdog_cancel_; });
    if (cancelled) {
      return;
    }
    lock.unlock();

    {
      std::lock_guard<std::mutex> state_lock(mutex_);
      if (!cpu_active_ || active_session_id_ != session_id) {
        return;
      }
    }

    LOG(INFO) << "CPU profile watchdog expired after " << max_duration_sec
              << "s; auto-stopping session " << session_id;
    StopProfileRequest stop_req;
    stop_req.set_target(PROFILE_TARGET_CPU);
    StopProfileResponse stop_resp;
    StopProfile(stop_req, &stop_resp);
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

void ProfileManager::StartProfile(const StartProfileRequest& request,
                                  StartProfileResponse* response) {
  if (response == nullptr) {
    return;
  }
  response->Clear();

  if (request.target() == PROFILE_TARGET_JEMALLOC_HEAP) {
    const std::string session_id = GenerateSessionId(PROFILE_TARGET_JEMALLOC_HEAP);
    std::string path;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      path = request.output_path().empty()
                 ? BuildDefaultPath(session_id, ".heap")
                 : request.output_path();
    }
    EnsureParentDir(path);

    std::string err;
    if (!JemallocProfiler::Start(request.reset_heap_before_start(), &err)) {
      response->set_started(false);
      response->set_message(err);
      return;
    }

    response->set_started(true);
    response->set_session_id(session_id);
    response->set_message("jemalloc heap profiling started");
    response->add_output_files(path);
    return;
  }

  if (request.target() != PROFILE_TARGET_CPU) {
    response->set_started(false);
    response->set_message("unsupported profile target");
    return;
  }

  std::string session_id;
  std::string cpu_prof_path;
  std::string trace_json_path;
  int32_t max_duration_sec = 60;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cpu_active_) {
      response->set_started(false);
      response->set_session_id(active_session_id_);
      response->set_message("CPU profiling session already active: " +
                            active_session_id_);
      if (cpu_sampling_active_) {
        response->add_output_files(active_cpu_prof_path_);
      }
      response->add_output_files(active_trace_path_);
      return;
    }

    session_id = GenerateSessionId(PROFILE_TARGET_CPU);
    ResolveCpuOutputPaths(
        request.output_path(), session_id, &cpu_prof_path, &trace_json_path);
    max_duration_sec = request.max_duration_sec() > 0
                           ? request.max_duration_sec()
                           : default_cpu_duration_sec_;

    active_session_id_ = session_id;
    active_cpu_prof_path_ = cpu_prof_path;
    active_trace_path_ = trace_json_path;
    session_start_ = std::chrono::steady_clock::now();
    cpu_active_ = true;
    cpu_sampling_active_ = false;
  }

  EnsureParentDir(trace_json_path);
  TraceRecorder::Global().Start();
  std::string notes = "chrome trace started";
  response->add_output_files(trace_json_path);

  if (CpuSamplingProfiler::IsCompiled()) {
    EnsureParentDir(cpu_prof_path);
    std::string err;
    if (CpuSamplingProfiler::Start(cpu_prof_path, &err)) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        cpu_sampling_active_ = true;
      }
      response->add_output_files(cpu_prof_path);
      notes += "; gperftools cpu sampling started";
    } else {
      LOG(WARNING) << "CPU sampling start failed (continuing with trace): "
                   << err;
      notes += "; cpu sampling failed: " + err;
    }
  } else {
    notes += "; gperftools libprofiler not compiled";
  }

  StartWatchdog(max_duration_sec, session_id);

  response->set_started(true);
  response->set_session_id(session_id);
  response->set_message(notes);
  LOG(INFO) << "Started CPU profile session " << session_id << " (" << notes
            << ")";
}

void ProfileManager::StopProfile(const StopProfileRequest& request,
                                 StopProfileResponse* response) {
  if (response == nullptr) {
    return;
  }
  response->Clear();

  if (request.target() == PROFILE_TARGET_JEMALLOC_HEAP) {
    const std::string session_id = GenerateSessionId(PROFILE_TARGET_JEMALLOC_HEAP);
    std::string path;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      path = request.output_path().empty()
                 ? BuildDefaultPath(session_id, ".heap")
                 : request.output_path();
    }
    EnsureParentDir(path);

    std::string err;
    if (!JemallocProfiler::Stop(path, &err)) {
      response->set_stopped(false);
      response->set_message(err);
    } else {
      response->set_stopped(true);
      response->set_message("jemalloc heap profiling stopped and dumped");
      response->add_output_files(path);
      std::lock_guard<std::mutex> lock(mutex_);
      last_heap_file_ = path;
    }
    JemallocProfiler::FillStats(response->mutable_heap_stats());
    return;
  }

  if (request.target() != PROFILE_TARGET_CPU) {
    response->set_stopped(false);
    response->set_message("unsupported profile target");
    JemallocProfiler::FillStats(response->mutable_heap_stats());
    return;
  }

  std::string session_id;
  std::string cpu_prof_path;
  std::string trace_json_path;
  bool stop_sampling = false;
  std::chrono::steady_clock::time_point start_tp{};
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!cpu_active_) {
      response->set_stopped(false);
      response->set_message("no active CPU profiling session");
      JemallocProfiler::FillStats(response->mutable_heap_stats());
      return;
    }

    cpu_active_ = false;
    stop_sampling = cpu_sampling_active_;
    cpu_sampling_active_ = false;
    session_id = active_session_id_;
    cpu_prof_path = active_cpu_prof_path_;
    trace_json_path = active_trace_path_;
    start_tp = session_start_;

    if (!request.output_path().empty()) {
      std::string override_prof;
      std::string override_trace;
      ResolveCpuOutputPaths(
          request.output_path(), session_id, &override_prof, &override_trace);
      trace_json_path = override_trace;
    }
  }

  StopWatchdog();
  const int64_t duration_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - start_tp)
          .count();

  if (stop_sampling) {
    CpuSamplingProfiler::Stop();
    response->add_output_files(cpu_prof_path);
    std::lock_guard<std::mutex> lock(mutex_);
    last_cpu_prof_file_ = cpu_prof_path;
  }

  TraceRecorder::Global().Stop();
  EnsureParentDir(trace_json_path);
  uint64_t event_count = 0;
  if (TraceRecorder::Global().ExportChromeTraceJson(trace_json_path,
                                                    &event_count)) {
    response->add_output_files(trace_json_path);
    std::lock_guard<std::mutex> lock(mutex_);
    last_trace_file_ = trace_json_path;
  } else {
    LOG(WARNING) << "Failed to export Chrome trace JSON to " << trace_json_path;
  }

  JemallocProfiler::FillStats(response->mutable_heap_stats());
  response->set_stopped(true);
  response->set_duration_ms(duration_ms);
  response->set_recorded_events(event_count);
  response->set_message("stopped session " + session_id + " (" +
                        std::to_string(duration_ms) + " ms, " +
                        std::to_string(event_count) + " trace events)");
  LOG(INFO) << response->message();
}

void ProfileManager::DumpHeapProfile(const DumpHeapProfileRequest& request,
                                     DumpHeapProfileResponse* response) {
  if (response == nullptr) {
    return;
  }
  response->Clear();

  const std::string session_id = GenerateSessionId(PROFILE_TARGET_JEMALLOC_HEAP);
  std::string path;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    path = request.output_path().empty()
               ? BuildDefaultPath(session_id, ".heap")
               : request.output_path();
  }
  EnsureParentDir(path);

  std::string err;
  if (!JemallocProfiler::Dump(path, &err)) {
    response->set_dumped(false);
    response->set_message(err);
  } else {
    response->set_dumped(true);
    response->set_output_path(path);
    response->set_message("heap profile dumped");
    {
      std::lock_guard<std::mutex> lock(mutex_);
      last_heap_file_ = path;
    }
    if (request.reset_after_dump()) {
      std::string reset_err;
      if (!JemallocProfiler::Reset(&reset_err)) {
        response->set_message("heap profile dumped, but reset failed: " +
                              reset_err);
      }
    }
  }

  JemallocProfiler::FillStats(response->mutable_heap_stats());
}

void ProfileManager::GetStatus(GetProfileStatusResponse* response) const {
  if (response == nullptr) {
    return;
  }
  response->Clear();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    response->set_cpu_profiling(cpu_active_);
    response->set_cpu_profiler_compiled(CpuSamplingProfiler::IsCompiled());
    response->set_session_id(active_session_id_);
    if (cpu_active_) {
      const int64_t elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - session_start_)
              .count();
      response->set_elapsed_ms(elapsed_ms);
    }
    response->set_last_cpu_prof_file(last_cpu_prof_file_);
    response->set_last_trace_file(last_trace_file_);
    response->set_last_heap_file(last_heap_file_);
  }
  JemallocProfiler::FillStats(response->mutable_heap_stats());
}

void ProfileManager::Shutdown() {
  StopWatchdog();
  bool was_active = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    was_active = cpu_active_;
  }
  if (was_active) {
    StopProfileRequest stop_req;
    stop_req.set_target(PROFILE_TARGET_CPU);
    StopProfileResponse stop_resp;
    StopProfile(stop_req, &stop_resp);
  }
}

}  // namespace material
