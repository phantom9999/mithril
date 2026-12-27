#include "metrics.h"

#include <chrono>
#include <mutex>

#include <prometheus/registry.h>

#include "server_config.pb.h"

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
      batch_size_family_(prometheus::BuildSummary()
                             .Name("model_batch_size")
                             .Help("Effective batch size per model execution")
                             .Register(*registry)),
      queue_wait_family_(prometheus::BuildSummary()
                             .Name("model_queue_wait_us")
                             .Help("Average batch queue wait latency in microseconds")
                             .Register(*registry)),
      quantiles_(BuildQuantiles(&config)),
      windows_(config.time_windows() > 0 ? config.time_windows() : 60) {}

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
      batch_size_family_(prometheus::BuildSummary()
                             .Name("model_batch_size")
                             .Help("Effective batch size per model execution")
                             .Register(*registry)),
      queue_wait_family_(prometheus::BuildSummary()
                             .Name("model_queue_wait_us")
                             .Help("Average batch queue wait latency in microseconds")
                             .Register(*registry)),
      quantiles_(BuildQuantiles(nullptr)),
      windows_(60) {}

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

}
