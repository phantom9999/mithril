#include "metrics.h"

#include <chrono>
#include <mutex>

#include <prometheus/registry.h>

#ifdef ENABLE_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>
#endif

#include "server_config.pb.h"
#include "utils/buffer_pool.h"

namespace torch::serving {
namespace {

prometheus::Summary::Quantiles BuildQuantiles(const MetricsConfig* config) {
  prometheus::Summary::Quantiles quantiles;
  if (config != nullptr && config->quantiles_size() > 0) {
    quantiles.reserve(config->quantiles_size());
    for (const auto& entry : config->quantiles()) {
      if (entry.quantile_percent() <= 0.0 || entry.error_percent() <= 0.0) {
        continue;
      }
      quantiles.emplace_back(entry.quantile_percent(), entry.error_percent());
    }
  }
  if (quantiles.empty()) {
    quantiles = {{0.5, 0.01}, {0.95, 0.005}, {0.99, 0.001}, {0.9999, 0.001}};
  }
  return quantiles;
}

}  // namespace

Metrics::Metrics(const std::shared_ptr<prometheus::Registry>& registry, const MetricsConfig& config)
    : registry_(registry),
      model_family_(prometheus::BuildSummary()
                        .Name("model_latency_us")
                        .Help("Model inference latency in microseconds")
                        .Register(*registry)),
      service_family_(prometheus::BuildSummary()
                          .Name("service_latency_us")
                          .Help("gRPC service latency in microseconds")
                          .Register(*registry)),
      request_counter_family_(prometheus::BuildCounter()
                                  .Name("infer_requests_total")
                                  .Help("Total inference requests by model and status")
                                  .Register(*registry)),
      shed_counter_family_(prometheus::BuildCounter()
                               .Name("infer_shed_requests_total")
                               .Help("Total shed/rejected inference requests by model and reason")
                               .Register(*registry)),
      cuda_graph_counter_family_(prometheus::BuildCounter()
                                     .Name("cuda_graph_events_total")
                                     .Help("CUDA Graph cache events by model and event (hit/miss/capture/fallback)")
                                     .Register(*registry)),
      loaded_versions_family_(prometheus::BuildGauge()
                                  .Name("model_loaded_versions")
                                  .Help("Number of loaded versions per model")
                                  .Register(*registry)),
      batch_size_family_(prometheus::BuildSummary()
                             .Name("model_batch_size")
                             .Help("Effective batch size per model execution")
                             .Register(*registry)),
      queue_wait_family_(prometheus::BuildSummary()
                             .Name("model_queue_wait_us")
                             .Help("Average batch queue wait latency in microseconds")
                             .Register(*registry)),
      host_pool_bytes_family_(prometheus::BuildGauge()
                                  .Name("host_buffer_pool_cached_bytes")
                                  .Help("Cached bytes held in HostBufferPool")
                                  .Register(*registry)),
      host_pool_ops_family_(prometheus::BuildGauge()
                                .Name("host_buffer_pool_ops_total")
                                .Help("Cumulative HostBufferPool hit/miss counts")
                                .Register(*registry)),
      cuda_mem_allocated_family_(prometheus::BuildGauge()
                                     .Name("cuda_memory_allocated_bytes")
                                     .Help("Current CUDA CachingAllocator allocated bytes per device")
                                     .Register(*registry)),
      cuda_mem_reserved_family_(prometheus::BuildGauge()
                                    .Name("cuda_memory_reserved_bytes")
                                    .Help("Current CUDA CachingAllocator reserved bytes per device")
                                    .Register(*registry)),
      quantiles_(BuildQuantiles(&config)),
      windows_(config.time_windows() > 0 ? config.time_windows() : 60) {
  InitStaticGauges();
}

Metrics::Metrics(const std::shared_ptr<prometheus::Registry>& registry)
    : registry_(registry),
      model_family_(prometheus::BuildSummary()
                        .Name("model_latency_us")
                        .Help("Model inference latency in microseconds")
                        .Register(*registry)),
      service_family_(prometheus::BuildSummary()
                          .Name("service_latency_us")
                          .Help("gRPC service latency in microseconds")
                          .Register(*registry)),
      request_counter_family_(prometheus::BuildCounter()
                                  .Name("infer_requests_total")
                                  .Help("Total inference requests by model and status")
                                  .Register(*registry)),
      shed_counter_family_(prometheus::BuildCounter()
                               .Name("infer_shed_requests_total")
                               .Help("Total shed/rejected inference requests by model and reason")
                               .Register(*registry)),
      cuda_graph_counter_family_(prometheus::BuildCounter()
                                     .Name("cuda_graph_events_total")
                                     .Help("CUDA Graph cache events by model and event (hit/miss/capture/fallback)")
                                     .Register(*registry)),
      loaded_versions_family_(prometheus::BuildGauge()
                                  .Name("model_loaded_versions")
                                  .Help("Number of loaded versions per model")
                                  .Register(*registry)),
      batch_size_family_(prometheus::BuildSummary()
                             .Name("model_batch_size")
                             .Help("Effective batch size per model execution")
                             .Register(*registry)),
      queue_wait_family_(prometheus::BuildSummary()
                             .Name("model_queue_wait_us")
                             .Help("Average batch queue wait latency in microseconds")
                             .Register(*registry)),
      host_pool_bytes_family_(prometheus::BuildGauge()
                                  .Name("host_buffer_pool_cached_bytes")
                                  .Help("Cached bytes held in HostBufferPool")
                                  .Register(*registry)),
      host_pool_ops_family_(prometheus::BuildGauge()
                                .Name("host_buffer_pool_ops_total")
                                .Help("Cumulative HostBufferPool hit/miss counts")
                                .Register(*registry)),
      cuda_mem_allocated_family_(prometheus::BuildGauge()
                                     .Name("cuda_memory_allocated_bytes")
                                     .Help("Current CUDA CachingAllocator allocated bytes per device")
                                     .Register(*registry)),
      cuda_mem_reserved_family_(prometheus::BuildGauge()
                                    .Name("cuda_memory_reserved_bytes")
                                    .Help("Current CUDA CachingAllocator reserved bytes per device")
                                    .Register(*registry)),
      quantiles_(BuildQuantiles(nullptr)),
      windows_(60) {
  InitStaticGauges();
}

void Metrics::InitStaticGauges() {
  host_pool_cached_bytes_ = &host_pool_bytes_family_.Add({});
  host_pool_hits_ = &host_pool_ops_family_.Add({{"result", "hit"}});
  host_pool_misses_ = &host_pool_ops_family_.Add({{"result", "miss"}});
}

prometheus::Summary* Metrics::GetOrCreateModelSummary(const std::string& model) {
  {
    std::shared_lock lock(mutex_);
    auto it = model_summaries_.find(model);
    if (it != model_summaries_.end()) {
      return it->second;
    }
  }
  std::unique_lock lock(mutex_);
  auto& slot = model_summaries_[model];
  if (slot == nullptr) {
    slot = &model_family_.Add({{"model", model}}, quantiles_, std::chrono::seconds{windows_});
  }
  return slot;
}

prometheus::Summary* Metrics::GetServiceSummary(const std::string& service) {
  return &service_family_.Add({{"service", service}}, quantiles_, std::chrono::seconds{windows_});
}

void Metrics::RecordRequest(const std::string& model, const std::string& status) {
  const std::string key = model + "|" + status;
  prometheus::Counter* counter = nullptr;
  {
    std::shared_lock lock(mutex_);
    auto it = request_counters_.find(key);
    if (it != request_counters_.end()) {
      counter = it->second;
    }
  }
  if (counter == nullptr) {
    std::unique_lock lock(mutex_);
    auto& slot = request_counters_[key];
    if (slot == nullptr) {
      slot = &request_counter_family_.Add({{"model", model}, {"status", status}});
    }
    counter = slot;
  }
  counter->Increment();
}

void Metrics::RecordShed(const std::string& model, const std::string& reason) {
  const std::string key = model + "|" + reason;
  prometheus::Counter* counter = nullptr;
  {
    std::shared_lock lock(mutex_);
    auto it = shed_counters_.find(key);
    if (it != shed_counters_.end()) {
      counter = it->second;
    }
  }
  if (counter == nullptr) {
    std::unique_lock lock(mutex_);
    auto& slot = shed_counters_[key];
    if (slot == nullptr) {
      slot = &shed_counter_family_.Add({{"model", model}, {"reason", reason}});
    }
    counter = slot;
  }
  counter->Increment();
}

void Metrics::RecordCudaGraphEvent(const std::string& model, const std::string& event) {
  const std::string key = model + "|" + event;
  prometheus::Counter* counter = nullptr;
  {
    std::shared_lock lock(mutex_);
    auto it = cuda_graph_counters_.find(key);
    if (it != cuda_graph_counters_.end()) {
      counter = it->second;
    }
  }
  if (counter == nullptr) {
    std::unique_lock lock(mutex_);
    auto& slot = cuda_graph_counters_[key];
    if (slot == nullptr) {
      slot = &cuda_graph_counter_family_.Add({{"model", model}, {"event", event}});
    }
    counter = slot;
  }
  counter->Increment();
}

void Metrics::SetModelLoadedVersions(const std::string& model, size_t count) {
  prometheus::Gauge* gauge = nullptr;
  {
    std::shared_lock lock(mutex_);
    auto it = loaded_version_gauges_.find(model);
    if (it != loaded_version_gauges_.end()) {
      gauge = it->second;
    }
  }
  if (gauge == nullptr) {
    std::unique_lock lock(mutex_);
    auto& slot = loaded_version_gauges_[model];
    if (slot == nullptr) {
      slot = &loaded_versions_family_.Add({{"model", model}});
    }
    gauge = slot;
  }
  gauge->Set(static_cast<double>(count));
}

void Metrics::ObserveBatch(const std::string& model, size_t batch_size, double avg_queue_wait_us) {
  prometheus::Summary* bs_summary = nullptr;
  prometheus::Summary* qw_summary = nullptr;
  {
    std::shared_lock lock(mutex_);
    auto bs_it = batch_size_summaries_.find(model);
    auto qw_it = queue_wait_summaries_.find(model);
    if (bs_it != batch_size_summaries_.end()) {
      bs_summary = bs_it->second;
    }
    if (qw_it != queue_wait_summaries_.end()) {
      qw_summary = qw_it->second;
    }
  }
  if (bs_summary == nullptr || qw_summary == nullptr) {
    std::unique_lock lock(mutex_);
    auto& bs_slot = batch_size_summaries_[model];
    if (bs_slot == nullptr) {
      bs_slot = &batch_size_family_.Add({{"model", model}}, quantiles_, std::chrono::seconds{windows_});
    }
    bs_summary = bs_slot;

    auto& qw_slot = queue_wait_summaries_[model];
    if (qw_slot == nullptr) {
      qw_slot = &queue_wait_family_.Add({{"model", model}}, quantiles_, std::chrono::seconds{windows_});
    }
    qw_summary = qw_slot;
  }
  bs_summary->Observe(static_cast<double>(batch_size));
  qw_summary->Observe(avg_queue_wait_us);
}

void Metrics::RefreshRuntimeGauges() {
  const auto pool_stats = HostBufferPool::Global().Stats();
  if (host_pool_cached_bytes_ != nullptr) {
    host_pool_cached_bytes_->Set(static_cast<double>(pool_stats.cached_bytes));
  }
  if (host_pool_hits_ != nullptr) {
    host_pool_hits_->Set(static_cast<double>(pool_stats.hits));
  }
  if (host_pool_misses_ != nullptr) {
    host_pool_misses_->Set(static_cast<double>(pool_stats.misses));
  }

#ifdef ENABLE_CUDA
  if (torch::cuda::is_available()) {
    const int device_count = static_cast<int>(torch::cuda::device_count());
    for (int dev = 0; dev < device_count; ++dev) {
      const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(dev);
      const size_t agg = static_cast<size_t>(c10::cuda::CUDACachingAllocator::StatType::AGGREGATE);
      const double allocated = static_cast<double>(stats.allocated_bytes[agg].current);
      const double reserved = static_cast<double>(stats.reserved_bytes[agg].current);

      prometheus::Gauge* alloc_g = nullptr;
      prometheus::Gauge* res_g = nullptr;
      {
        std::unique_lock lock(mutex_);
        auto& a_slot = cuda_alloc_gauges_[dev];
        if (a_slot == nullptr) {
          a_slot = &cuda_mem_allocated_family_.Add({{"device", std::to_string(dev)}});
        }
        alloc_g = a_slot;
        auto& r_slot = cuda_reserved_gauges_[dev];
        if (r_slot == nullptr) {
          r_slot = &cuda_mem_reserved_family_.Add({{"device", std::to_string(dev)}});
        }
        res_g = r_slot;
      }
      alloc_g->Set(allocated);
      res_g->Set(reserved);
    }
  }
#endif
}

}
