#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "model/predict_status.h"

namespace inference {
class ModelInferRequest;
class ModelInferResponse;
class ModelSpec;
}

namespace torch::serving {

class IServable;
class BatchConfig;
class PredictContext;

struct BatchQueueOptions {
  uint32_t max_batch_size{1};
  uint32_t batch_timeout_micros{0};
  uint32_t max_enqueued_batches{64};
  std::vector<uint32_t> allowed_batch_sizes;
  bool pad_variable_length_inputs{false};
  bool enable_large_batch_splitting{false};
  bool enable_adaptive_batching{false};
  uint32_t min_batch_timeout_micros{0};
  std::vector<uint32_t> length_buckets;
  std::string model_name;

  static BatchQueueOptions FromConfig(const BatchConfig& config, const std::string& model_name = "");
  uint32_t SelectPaddedBatchSize(size_t actual_batch_size) const;
  size_t SelectLengthBucket(size_t max_seq_len) const;
};

struct BatchTask {
  std::shared_ptr<PredictContext> context;
  std::promise<PredictStatus> promise;
  std::function<void(PredictStatus)> on_complete;
  size_t size{0};
  size_t length_bucket{0};
  std::shared_ptr<IServable> servable;
  int64_t enqueue_unix_us{0};

  static std::shared_ptr<BatchTask> Acquire();
  void Reset();
};
using BatchTaskPtr = std::shared_ptr<BatchTask>;

struct BatchTaskGroup {
  std::chrono::steady_clock::time_point earliest_enqueue_time{};
  size_t item_size{0};
  size_t length_bucket{0};
  bool closed{false};
  std::vector<BatchTaskPtr> task_list;
};
using BatchTaskGroupPtr = std::shared_ptr<BatchTaskGroup>;

using BatchMetricsCallback = std::function<void(const std::string& model_name,
                                                size_t batch_size,
                                                double avg_queue_wait_us)>;
using BatchShedCallback = std::function<void(const std::string& model_name,
                                             const std::string& reason)>;

class ServableQueue {
 public:
  explicit ServableQueue(BatchQueueOptions options);

  // Enqueues a task. Sets *should_notify_now if a batch is immediately ready,
  // or *earliest_deadline_updated with the deadline of the newly created batch.
  PredictStatus AddTask(const BatchTaskPtr& task,
                        bool* should_notify_now,
                        bool* has_new_deadline,
                        std::chrono::steady_clock::time_point* new_deadline);

  // Pops the front batch if it is ready to execute.
  // Otherwise, if non-empty, updates *next_deadline with its timeout deadline.
  BatchTaskGroupPtr PopReadyBatch(std::chrono::steady_clock::time_point now,
                                  bool* has_pending_deadline,
                                  std::chrono::steady_clock::time_point* next_deadline);

  void Stop();
  bool IsDrained() const;
  void AbortAll(const PredictStatus& status);
  uint32_t EffectiveTimeoutMicros() const;
  void RecordBatchExecuted(size_t actual_batch_size);

  const BatchQueueOptions& Options() const { return options_; }

 private:
  size_t TotalQueuedBatchesLocked() const;
  uint32_t EffectiveTimeoutMicrosLocked() const;

  BatchQueueOptions options_;
  mutable std::mutex mutex_;
  std::deque<BatchTaskGroupPtr> ready_batches_;
  std::unordered_map<size_t, BatchTaskGroupPtr> open_by_bucket_;
  double ewma_fill_ratio_{0.5};
  bool closing_{false};
};

using ServableQueuePtr = std::shared_ptr<ServableQueue>;

class SharedBatchScheduler {
 public:
  explicit SharedBatchScheduler(const BatchConfig& config,
                                BatchMetricsCallback metrics_callback = nullptr,
                                BatchShedCallback shed_callback = nullptr);
  ~SharedBatchScheduler();

  ServableQueuePtr AddQueue(const BatchQueueOptions& options);
  void NotifyTaskAdded(const ServableQueuePtr& queue,
                       bool notify_now,
                       bool has_new_deadline,
                       std::chrono::steady_clock::time_point new_deadline);
  void NotifyStop();
  void Stop();

  const BatchQueueOptions& DefaultQueueOptions() const { return default_options_; }

 private:
  void WorkerLoop();

  BatchQueueOptions default_options_;
  BatchMetricsCallback metrics_callback_;
  BatchShedCallback shed_callback_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<ServableQueuePtr> queues_;
  size_t next_queue_index_{0};
  std::atomic<bool> stopping_{false};
  std::vector<std::thread> workers_;
};

// Utility helpers preserved for testing and request/response manipulation.
void MergeRequest(const std::vector<const inference::ModelInferRequest*>& request_list,
                  const inference::ModelSpec& spec,
                  inference::ModelInferRequest* request);

void SplitResponse(const inference::ModelInferResponse& response,
                   const std::vector<inference::ModelInferResponse*>& response_list,
                   const std::vector<size_t>& item_size_list);

}
