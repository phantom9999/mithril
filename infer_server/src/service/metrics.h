#pragma once

#include <cstdint>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include <prometheus/counter.h>
#include <prometheus/summary.h>

namespace prometheus {
class Registry;

template <typename TT>
class Family;
}

namespace torch::serving {
class MetricsConfig;

class Metrics {
 public:
  Metrics(const std::shared_ptr<prometheus::Registry>& registry, const MetricsConfig& config);
  explicit Metrics(const std::shared_ptr<prometheus::Registry>& registry);

  prometheus::Summary* GetOrCreateModelSummary(const std::string& model);
  prometheus::Summary* GetModelSummary(const std::string& model) { return GetOrCreateModelSummary(model); }
  prometheus::Summary* GetServiceSummary(const std::string& service);

  void RecordRequest(const std::string& model, const std::string& status);
  void ObserveBatch(const std::string& model, size_t batch_size, double avg_queue_wait_us);

 private:
  const std::shared_ptr<prometheus::Registry> registry_;
  prometheus::Family<prometheus::Summary>& model_family_;
  prometheus::Family<prometheus::Summary>& service_family_;
  prometheus::Family<prometheus::Counter>& request_counter_family_;
  prometheus::Family<prometheus::Summary>& batch_size_family_;
  prometheus::Family<prometheus::Summary>& queue_wait_family_;
  prometheus::Summary::Quantiles quantiles_;
  const uint32_t windows_;

  std::shared_mutex mutex_;
  std::unordered_map<std::string, prometheus::Summary*> model_summaries_;
  std::unordered_map<std::string, prometheus::Summary*> batch_size_summaries_;
  std::unordered_map<std::string, prometheus::Summary*> queue_wait_summaries_;
  std::unordered_map<std::string, prometheus::Counter*> request_counters_;
};

}
