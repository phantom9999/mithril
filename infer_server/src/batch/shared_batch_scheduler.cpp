#include "shared_batch_scheduler.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>

#include <glog/logging.h>

#include "batch_config.pb.h"
#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "model_spec.pb.h"
#include "profile/profiler.h"
#include "servables/servable.h"
#include "servables/tensor_utils.h"
#include "utils/object_pool.h"
#include "utils/stop_watch.h"

namespace torch::serving {
namespace {

ObjectPool<BatchTask>& GetBatchTaskPool() {
  static ObjectPool<BatchTask> pool(4096);
  return pool;
}

template <typename T>
void AppendRepeated(const google::protobuf::RepeatedField<T>& src,
                    google::protobuf::RepeatedField<T>* dst) {
  if (src.empty()) {
    return;
  }
  const int old_size = dst->size();
  const int add_size = src.size();
  dst->Resize(old_size + add_size, static_cast<T>(0));
  std::memcpy(dst->mutable_data() + old_size, src.data(), static_cast<size_t>(add_size) * sizeof(T));
}

template <typename T>
void CopySliceToRepeated(const google::protobuf::RepeatedField<T>& src,
                         size_t offset,
                         size_t count,
                         google::protobuf::RepeatedField<T>* dst) {
  if (count == 0) {
    return;
  }
  dst->Resize(static_cast<int>(count), static_cast<T>(0));
  std::memcpy(dst->mutable_data(), src.data() + offset, count * sizeof(T));
}

}  // namespace

BatchTaskPtr BatchTask::Acquire() {
  return GetBatchTaskPool().Acquire();
}

void CompleteTask(const BatchTaskPtr& task, const PredictStatus& status) {
  if (task == nullptr) {
    return;
  }
  if (task->on_complete) {
    auto cb = std::move(task->on_complete);
    try {
      cb(status);
    } catch (...) {
    }
  } else {
    try {
      task->promise.set_value(status);
    } catch (...) {
    }
  }
}

void BatchTask::Reset() {
  context.reset();
  promise = std::promise<PredictStatus>{};
  on_complete = nullptr;
  size = 0;
  length_bucket = 0;
  servable.reset();
  enqueue_unix_us = 0;
}

BatchQueueOptions BatchQueueOptions::FromConfig(const BatchConfig& config, const std::string& model_name) {
  BatchQueueOptions opts;
  opts.max_batch_size = config.max_batch_size() > 0 ? config.max_batch_size() : 1;
  opts.batch_timeout_micros = config.batch_timeout_micros();
  opts.max_enqueued_batches = config.max_enqueued_batches() > 0 ? config.max_enqueued_batches() : 64;
  opts.pad_variable_length_inputs = config.pad_variable_length_inputs();
  opts.enable_large_batch_splitting = config.enable_large_batch_splitting();
  opts.enable_adaptive_batching = config.enable_adaptive_batching();
  opts.min_batch_timeout_micros =
      std::min(config.min_batch_timeout_micros(), opts.batch_timeout_micros);
  opts.model_name = model_name;

  opts.allowed_batch_sizes.reserve(config.allowed_batch_sizes_size());
  for (int i = 0; i < config.allowed_batch_sizes_size(); ++i) {
    const uint32_t sz = config.allowed_batch_sizes(i);
    if (sz > 0) {
      opts.allowed_batch_sizes.push_back(sz);
    }
  }
  std::sort(opts.allowed_batch_sizes.begin(), opts.allowed_batch_sizes.end());
  opts.allowed_batch_sizes.erase(
      std::unique(opts.allowed_batch_sizes.begin(), opts.allowed_batch_sizes.end()),
      opts.allowed_batch_sizes.end());
  if (!opts.allowed_batch_sizes.empty() && opts.allowed_batch_sizes.back() > opts.max_batch_size) {
    opts.max_batch_size = opts.allowed_batch_sizes.back();
  }

  opts.length_buckets.reserve(config.length_buckets_size());
  for (int i = 0; i < config.length_buckets_size(); ++i) {
    const uint32_t b = config.length_buckets(i);
    if (b > 0) {
      opts.length_buckets.push_back(b);
    }
  }
  std::sort(opts.length_buckets.begin(), opts.length_buckets.end());
  opts.length_buckets.erase(
      std::unique(opts.length_buckets.begin(), opts.length_buckets.end()),
      opts.length_buckets.end());
  return opts;
}

uint32_t BatchQueueOptions::SelectPaddedBatchSize(size_t actual_batch_size) const {
  if (allowed_batch_sizes.empty()) {
    return 0;
  }
  for (uint32_t allowed : allowed_batch_sizes) {
    if (static_cast<size_t>(allowed) >= actual_batch_size) {
      return allowed;
    }
  }
  return 0;
}

size_t BatchQueueOptions::SelectLengthBucket(size_t max_seq_len) const {
  if (length_buckets.empty()) {
    return 0;
  }
  for (uint32_t b : length_buckets) {
    if (max_seq_len <= static_cast<size_t>(b)) {
      return static_cast<size_t>(b);
    }
  }
  return std::numeric_limits<size_t>::max();
}

void MergeRequest(const std::vector<const inference::ModelInferRequest*>& request_list,
                  const inference::ModelSpec& spec,
                  inference::ModelInferRequest* request) {
  if (request_list.empty() || request == nullptr) {
    return;
  }
  const auto* first = request_list[0];
  request->set_id(first->id());
  request->set_model_name(first->model_name());
  if (first->version_choice_case() == inference::ModelInferRequest::kModelVersion) {
    request->set_model_version(first->model_version());
  }

  std::unordered_map<std::string, std::vector<const inference::ModelInferRequest::InferInputTensor*>> tensor_map;
  for (const auto* sub_request : request_list) {
    for (const auto& input : sub_request->inputs()) {
      tensor_map[input.name()].push_back(&input);
    }
  }

  for (const auto& feature_spec : spec.feature_specs()) {
    auto it = tensor_map.find(feature_spec.name());
    if (it == tensor_map.end() || it->second.empty()) {
      continue;
    }
    const auto& proto_list = it->second;
    auto* merge_proto = request->add_inputs();
    merge_proto->set_name(feature_spec.name());
    merge_proto->set_datatype(feature_spec.dtype());

    size_t total_elems = 0;
    size_t total_items = 0;
    for (const auto* proto : proto_list) {
      if (proto->shape_size() == 0) {
        continue;
      }
      size_t cur = 1;
      for (int i = 0; i < proto->shape_size(); ++i) {
        cur *= static_cast<size_t>(proto->shape(i));
      }
      total_elems += cur;
      total_items += static_cast<size_t>(proto->shape(0));
    }

    auto* content = merge_proto->mutable_contents();
    switch (feature_spec.dtype()) {
      case inference::DT_BOOL:
        content->mutable_bool_contents()->Reserve(static_cast<int>(total_elems));
        break;
      case inference::DT_FLOAT:
        content->mutable_fp32_contents()->Reserve(static_cast<int>(total_elems));
        break;
      case inference::DT_DOUBLE:
        content->mutable_fp64_contents()->Reserve(static_cast<int>(total_elems));
        break;
      case inference::DT_INT32:
        content->mutable_int_contents()->Reserve(static_cast<int>(total_elems));
        break;
      case inference::DT_UINT32:
        content->mutable_uint_contents()->Reserve(static_cast<int>(total_elems));
        break;
      case inference::DT_INT64:
        content->mutable_int64_contents()->Reserve(static_cast<int>(total_elems));
        break;
      case inference::DT_UINT64:
        content->mutable_uint64_contents()->Reserve(static_cast<int>(total_elems));
        break;
      default:
        break;
    }

    for (const auto* proto : proto_list) {
      const auto& sub_content = proto->contents();
      switch (feature_spec.dtype()) {
        case inference::DT_BOOL:
          AppendRepeated(sub_content.bool_contents(), content->mutable_bool_contents());
          break;
        case inference::DT_FLOAT:
          AppendRepeated(sub_content.fp32_contents(), content->mutable_fp32_contents());
          break;
        case inference::DT_DOUBLE:
          AppendRepeated(sub_content.fp64_contents(), content->mutable_fp64_contents());
          break;
        case inference::DT_INT32:
          AppendRepeated(sub_content.int_contents(), content->mutable_int_contents());
          break;
        case inference::DT_UINT32:
          AppendRepeated(sub_content.uint_contents(), content->mutable_uint_contents());
          break;
        case inference::DT_INT64:
          AppendRepeated(sub_content.int64_contents(), content->mutable_int64_contents());
          break;
        case inference::DT_UINT64:
          AppendRepeated(sub_content.uint64_contents(), content->mutable_uint64_contents());
          break;
        default:
          break;
      }
    }

    merge_proto->add_shape(static_cast<int64_t>(total_items));
    for (int d = 1; d < proto_list[0]->shape_size(); ++d) {
      merge_proto->add_shape(proto_list[0]->shape(d));
    }
  }
}

void SplitResponse(const inference::ModelInferResponse& response,
                   const std::vector<inference::ModelInferResponse*>& response_list,
                   const std::vector<size_t>& item_size_list) {
  if (response_list.size() != item_size_list.size()) {
    return;
  }

  for (auto* sub_response : response_list) {
    if (sub_response == nullptr) {
      continue;
    }
    sub_response->set_model_name(response.model_name());
    sub_response->set_model_version(response.model_version());
  }

  for (int out_idx = 0; out_idx < response.outputs_size(); ++out_idx) {
    const auto& merge_proto = response.outputs(out_idx);
    if (merge_proto.shape_size() == 0) {
      continue;
    }

    size_t elems_per_item = 1;
    for (int i = 1; i < merge_proto.shape_size(); ++i) {
      elems_per_item *= static_cast<size_t>(merge_proto.shape(i));
    }
    const bool use_raw = response.raw_output_contents_size() == response.outputs_size();
    const size_t elem_bytes = DataTypeByteSize(merge_proto.datatype());

    size_t elem_offset = 0;
    for (size_t i = 0; i < response_list.size(); ++i) {
      auto* sub_response = response_list[i];
      if (sub_response == nullptr) {
        elem_offset += item_size_list[i] * elems_per_item;
        continue;
      }
      const size_t item_size = item_size_list[i];
      const size_t item_elems = item_size * elems_per_item;

      auto* proto = sub_response->add_outputs();
      proto->set_name(merge_proto.name());
      proto->set_datatype(merge_proto.datatype());
      proto->add_shape(static_cast<int64_t>(item_size));
      for (int d = 1; d < merge_proto.shape_size(); ++d) {
        proto->add_shape(merge_proto.shape(d));
      }

      if (use_raw && elem_bytes > 0) {
        const auto& raw = response.raw_output_contents(out_idx);
        const size_t byte_offset = elem_offset * elem_bytes;
        const size_t byte_count = item_elems * elem_bytes;
        if (byte_offset + byte_count <= raw.size()) {
          sub_response->add_raw_output_contents(raw.data() + byte_offset, byte_count);
        }
      } else {
        const auto& merge_content = merge_proto.contents();
        auto* sub_content = proto->mutable_contents();
        switch (merge_proto.datatype()) {
          case inference::DT_BOOL:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.bool_contents_size())) {
              CopySliceToRepeated(merge_content.bool_contents(), elem_offset, item_elems,
                                  sub_content->mutable_bool_contents());
            }
            break;
          case inference::DT_FLOAT:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.fp32_contents_size())) {
              CopySliceToRepeated(merge_content.fp32_contents(), elem_offset, item_elems,
                                  sub_content->mutable_fp32_contents());
            }
            break;
          case inference::DT_DOUBLE:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.fp64_contents_size())) {
              CopySliceToRepeated(merge_content.fp64_contents(), elem_offset, item_elems,
                                  sub_content->mutable_fp64_contents());
            }
            break;
          case inference::DT_INT32:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.int_contents_size())) {
              CopySliceToRepeated(merge_content.int_contents(), elem_offset, item_elems,
                                  sub_content->mutable_int_contents());
            }
            break;
          case inference::DT_UINT32:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.uint_contents_size())) {
              CopySliceToRepeated(merge_content.uint_contents(), elem_offset, item_elems,
                                  sub_content->mutable_uint_contents());
            }
            break;
          case inference::DT_INT64:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.int64_contents_size())) {
              CopySliceToRepeated(merge_content.int64_contents(), elem_offset, item_elems,
                                  sub_content->mutable_int64_contents());
            }
            break;
          case inference::DT_UINT64:
            if (elem_offset + item_elems <= static_cast<size_t>(merge_content.uint64_contents_size())) {
              CopySliceToRepeated(merge_content.uint64_contents(), elem_offset, item_elems,
                                  sub_content->mutable_uint64_contents());
            }
            break;
          default:
            break;
        }
      }
      elem_offset += item_elems;
    }
  }
}

ServableQueue::ServableQueue(BatchQueueOptions options) : options_(std::move(options)) {}

size_t ServableQueue::TotalQueuedBatchesLocked() const {
  return ready_batches_.size() + open_by_bucket_.size();
}

uint32_t ServableQueue::EffectiveTimeoutMicrosLocked() const {
  if (!options_.enable_adaptive_batching || options_.batch_timeout_micros == 0) {
    return options_.batch_timeout_micros;
  }
  // Combine queue pressure and EWMA fill ratio to tune timeout dynamically:
  // low load -> near min_batch_timeout_micros (lower latency);
  // high load -> near batch_timeout_micros (higher throughput).
  const double queue_pressure = std::min(1.0, static_cast<double>(ready_batches_.size()) / 2.0);
  const double load_factor = std::max(ewma_fill_ratio_, queue_pressure);
  const double min_us = static_cast<double>(options_.min_batch_timeout_micros);
  const double max_us = static_cast<double>(options_.batch_timeout_micros);
  return static_cast<uint32_t>(min_us + (max_us - min_us) * std::clamp(load_factor, 0.0, 1.0));
}

uint32_t ServableQueue::EffectiveTimeoutMicros() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return EffectiveTimeoutMicrosLocked();
}

void ServableQueue::RecordBatchExecuted(size_t actual_batch_size) {
  std::lock_guard<std::mutex> lock(mutex_);
  const double fill =
      std::min(1.0, static_cast<double>(actual_batch_size) / std::max<double>(1.0, options_.max_batch_size));
  ewma_fill_ratio_ = 0.7 * ewma_fill_ratio_ + 0.3 * fill;
}

PredictStatus ServableQueue::AddTask(const BatchTaskPtr& task,
                                     bool* should_notify_now,
                                     bool* has_new_deadline,
                                     std::chrono::steady_clock::time_point* new_deadline) {
  *should_notify_now = false;
  *has_new_deadline = false;

  if (task == nullptr || task->size == 0) {
    return {PredictStatus::INVALID_ARGUMENT, "invalid batch task"};
  }
  if (task->size > options_.max_batch_size) {
    return {PredictStatus::INVALID_ARGUMENT, "task size exceeds max_batch_size"};
  }

  const size_t bucket_key = options_.length_buckets.empty() ? 0 : task->length_bucket;
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(mutex_);
  if (closing_) {
    return {PredictStatus::MISS_SERVABLE, "servable queue is closing"};
  }

  auto it = open_by_bucket_.find(bucket_key);
  if (it != open_by_bucket_.end()) {
    auto& open_group = it->second;
    if (open_group->item_size + task->size > options_.max_batch_size) {
      open_group->closed = true;
      ready_batches_.push_back(std::move(open_group));
      open_by_bucket_.erase(it);
      it = open_by_bucket_.end();
      *should_notify_now = true;
    }
  }

  bool created_new_batch = false;
  BatchTaskGroupPtr target_group;
  if (it == open_by_bucket_.end()) {
    if (TotalQueuedBatchesLocked() >= options_.max_enqueued_batches) {
      return {PredictStatus::QUEUE_FULL, "batch queue is full"};
    }
    target_group = std::make_shared<BatchTaskGroup>();
    target_group->earliest_enqueue_time = now;
    target_group->length_bucket = bucket_key;
    target_group->task_list.reserve(std::min<size_t>(options_.max_batch_size, 64));
    created_new_batch = true;
  } else {
    target_group = it->second;
  }

  target_group->task_list.push_back(task);
  target_group->item_size += task->size;

  const uint32_t timeout_us = EffectiveTimeoutMicrosLocked();
  if (target_group->item_size >= options_.max_batch_size || timeout_us == 0) {
    target_group->closed = true;
    ready_batches_.push_back(std::move(target_group));
    if (it != open_by_bucket_.end()) {
      open_by_bucket_.erase(it);
    }
    *should_notify_now = true;
  } else if (created_new_batch) {
    open_by_bucket_[bucket_key] = target_group;
    *has_new_deadline = true;
    *new_deadline = target_group->earliest_enqueue_time + std::chrono::microseconds(timeout_us);
  }

  return {PredictStatus::OK};
}

BatchTaskGroupPtr ServableQueue::PopReadyBatch(std::chrono::steady_clock::time_point now,
                                               bool* has_pending_deadline,
                                               std::chrono::steady_clock::time_point* next_deadline) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!ready_batches_.empty()) {
    auto group = std::move(ready_batches_.front());
    ready_batches_.pop_front();
    return group;
  }
  if (open_by_bucket_.empty()) {
    return nullptr;
  }

  const uint32_t timeout_us = EffectiveTimeoutMicrosLocked();
  // Find any expired/closing open bucket; otherwise track the earliest deadline.
  for (auto it = open_by_bucket_.begin(); it != open_by_bucket_.end(); ++it) {
    auto& group = it->second;
    const auto deadline = group->earliest_enqueue_time + std::chrono::microseconds(timeout_us);
    if (group->closed || group->item_size >= options_.max_batch_size || now >= deadline ||
        (closing_ && !group->task_list.empty())) {
      auto ready = std::move(group);
      open_by_bucket_.erase(it);
      return ready;
    }
    if (has_pending_deadline != nullptr && next_deadline != nullptr) {
      if (!*has_pending_deadline || deadline < *next_deadline) {
        *has_pending_deadline = true;
        *next_deadline = deadline;
      }
    }
  }
  return nullptr;
}

void ServableQueue::Stop() {
  std::lock_guard<std::mutex> lock(mutex_);
  closing_ = true;
  for (auto& kv : open_by_bucket_) {
    if (kv.second != nullptr && !kv.second->task_list.empty()) {
      kv.second->closed = true;
      ready_batches_.push_back(std::move(kv.second));
    }
  }
  open_by_bucket_.clear();
}

bool ServableQueue::IsDrained() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return closing_ && ready_batches_.empty() && open_by_bucket_.empty();
}

void ServableQueue::AbortAll(const PredictStatus& status) {
  std::deque<BatchTaskGroupPtr> pending;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
    pending.swap(ready_batches_);
    for (auto& kv : open_by_bucket_) {
      if (kv.second != nullptr) {
        pending.push_back(std::move(kv.second));
      }
    }
    open_by_bucket_.clear();
  }
  for (auto& group : pending) {
    for (auto& task : group->task_list) {
      CompleteTask(task, status);
    }
  }
}

SharedBatchScheduler::SharedBatchScheduler(const BatchConfig& config,
                                           BatchMetricsCallback metrics_callback,
                                           BatchShedCallback shed_callback)
    : default_options_(BatchQueueOptions::FromConfig(config)),
      metrics_callback_(std::move(metrics_callback)),
      shed_callback_(std::move(shed_callback)) {
  uint32_t num_threads = config.num_batch_threads();
  if (num_threads == 0) {
    num_threads = std::max<uint32_t>(1, std::thread::hardware_concurrency());
  }
  workers_.reserve(num_threads);
  for (uint32_t i = 0; i < num_threads; ++i) {
    workers_.emplace_back([this]() { WorkerLoop(); });
  }
}

SharedBatchScheduler::~SharedBatchScheduler() {
  Stop();
}

ServableQueuePtr SharedBatchScheduler::AddQueue(const BatchQueueOptions& options) {
  auto queue = std::make_shared<ServableQueue>(options);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queues_.push_back(queue);
  }
  cv_.notify_one();
  return queue;
}

void SharedBatchScheduler::NotifyTaskAdded(const ServableQueuePtr& /*queue*/,
                                           bool notify_now,
                                           bool has_new_deadline,
                                           std::chrono::steady_clock::time_point /*new_deadline*/) {
  if (notify_now) {
    cv_.notify_one();
  } else if (has_new_deadline) {
    cv_.notify_all();
  }
}

void SharedBatchScheduler::NotifyStop() {
  cv_.notify_all();
}

void SharedBatchScheduler::Stop() {
  bool expected = false;
  if (!stopping_.compare_exchange_strong(expected, true)) {
    return;
  }

  std::vector<ServableQueuePtr> queues_snapshot;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queues_snapshot = queues_;
  }
  for (auto& q : queues_snapshot) {
    q->Stop();
  }
  cv_.notify_all();

  for (auto& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
  workers_.clear();

  for (auto& q : queues_snapshot) {
    q->AbortAll({PredictStatus::MISS_SERVABLE, "batch scheduler stopped"});
  }
}

void SharedBatchScheduler::WorkerLoop() {
  while (true) {
    BatchTaskGroupPtr ready_group;
    ServableQueuePtr ready_queue;
    BatchQueueOptions group_options;
    bool has_pending_deadline = false;
    std::chrono::steady_clock::time_point next_deadline{};

    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (true) {
        const auto now = std::chrono::steady_clock::now();
        has_pending_deadline = false;

        // Round-robin scan across active queues, reaping drained stopped queues.
        size_t visited = 0;
        while (!queues_.empty() && visited < queues_.size()) {
          if (next_queue_index_ >= queues_.size()) {
            next_queue_index_ = 0;
          }
          auto q = queues_[next_queue_index_];
          auto group = q->PopReadyBatch(now, &has_pending_deadline, &next_deadline);
          if (group != nullptr) {
            ready_group = std::move(group);
            ready_queue = q;
            group_options = q->Options();
            next_queue_index_ = (next_queue_index_ + 1) % queues_.size();
            break;
          }
          if (q->IsDrained()) {
            queues_.erase(queues_.begin() + static_cast<std::ptrdiff_t>(next_queue_index_));
            if (next_queue_index_ >= queues_.size()) {
              next_queue_index_ = 0;
            }
            continue;
          }
          next_queue_index_ = (next_queue_index_ + 1) % queues_.size();
          ++visited;
        }

        if (ready_group != nullptr) {
          break;
        }
        if (stopping_.load()) {
          return;
        }
        if (has_pending_deadline) {
          cv_.wait_until(lock, next_deadline);
        } else {
          cv_.wait(lock);
        }
      }
    }

    if (ready_group == nullptr || ready_group->task_list.empty()) {
      continue;
    }

    const int64_t after_queue_us = StopWatch::NowMicros();

    // Deadline shedding & client cancellation filter before packing/inference.
    std::vector<BatchTaskPtr> active_tasks;
    active_tasks.reserve(ready_group->task_list.size());
    size_t active_items = 0;
    for (auto& task : ready_group->task_list) {
      if (task == nullptr || task->context == nullptr) {
        CompleteTask(task, {PredictStatus::NULLPTR, "null task context"});
        continue;
      }
      auto shed_status = task->context->CheckCancelledOrExpired();
      if (!shed_status.Ok()) {
        if (shed_callback_ != nullptr && !group_options.model_name.empty()) {
          shed_callback_(group_options.model_name,
                         shed_status.Code() == PredictStatus::CANCELLED ? "cancelled" : "deadline_exceeded");
        }
        CompleteTask(task, std::move(shed_status));
        continue;
      }
      active_items += task->size;
      active_tasks.push_back(std::move(task));
    }
    if (active_tasks.empty()) {
      continue;
    }

    auto servable = active_tasks.front()->servable;
    std::vector<PredictContextPtr> contexts;
    contexts.reserve(active_tasks.size());
    double queue_wait_sum_us = 0.0;
    for (const auto& task : active_tasks) {
      task->context->time_state_.before_queue_us = task->enqueue_unix_us;
      task->context->time_state_.after_queue_us = after_queue_us;
      if (after_queue_us >= task->enqueue_unix_us) {
        queue_wait_sum_us += static_cast<double>(after_queue_us - task->enqueue_unix_us);
      }
      contexts.push_back(task->context);
    }

    const uint32_t padded_batch_size = group_options.SelectPaddedBatchSize(active_items);
    PredictStatus status;
    if (servable == nullptr) {
      status = {PredictStatus::NULLPTR, "servable is null in batch worker"};
    } else {
      ScopedTraceSpan span("batch.Execute", "batch");
      try {
        status = servable->PredictBatch(contexts, padded_batch_size, group_options.pad_variable_length_inputs);
      } catch (const std::exception& e) {
        LOG(WARNING) << "batch PredictBatch exception: " << e.what();
        status = {PredictStatus::PREDICT_ERROR, e.what()};
      } catch (...) {
        LOG(WARNING) << "batch PredictBatch unknown exception";
        status = {PredictStatus::PREDICT_ERROR, "unknown batch error"};
      }
    }

    if (ready_queue != nullptr) {
      ready_queue->RecordBatchExecuted(active_items);
    }
    if (metrics_callback_ != nullptr && !group_options.model_name.empty()) {
      const double avg_wait = queue_wait_sum_us / static_cast<double>(active_tasks.size());
      metrics_callback_(group_options.model_name, active_items, avg_wait);
    }

    for (auto& task : active_tasks) {
      CompleteTask(task, status);
    }
  }
}

}
