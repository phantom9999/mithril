#include "shared_batch_scheduler.h"

#include <algorithm>
#include <cstring>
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

void BatchTask::Reset() {
  context.reset();
  promise = std::promise<PredictStatus>{};
  on_complete = nullptr;
  size = 0;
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

  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(mutex_);
  if (closing_) {
    return {PredictStatus::MISS_SERVABLE, "servable queue is closing"};
  }

  // Close current open batch if adding this task would exceed max_batch_size.
  if (!batches_.empty()) {
    auto& back = batches_.back();
    if (!back->closed && back->item_size + task->size > options_.max_batch_size) {
      back->closed = true;
      *should_notify_now = true;
    }
  }

  bool created_new_batch = false;
  if (batches_.empty() || batches_.back()->closed) {
    if (batches_.size() >= options_.max_enqueued_batches) {
      return {PredictStatus::QUEUE_FULL, "batch queue is full"};
    }
    auto group = std::make_shared<BatchTaskGroup>();
    group->earliest_enqueue_time = now;
    group->task_list.reserve(std::min<size_t>(options_.max_batch_size, 64));
    batches_.push_back(std::move(group));
    created_new_batch = true;
  }

  auto& back = batches_.back();
  back->task_list.push_back(task);
  back->item_size += task->size;

  if (back->item_size >= options_.max_batch_size || options_.batch_timeout_micros == 0) {
    back->closed = true;
    *should_notify_now = true;
  } else if (created_new_batch) {
    *has_new_deadline = true;
    *new_deadline = back->earliest_enqueue_time + std::chrono::microseconds(options_.batch_timeout_micros);
  }

  return {PredictStatus::OK};
}

BatchTaskGroupPtr ServableQueue::PopReadyBatch(std::chrono::steady_clock::time_point now,
                                               bool* has_pending_deadline,
                                               std::chrono::steady_clock::time_point* next_deadline) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (batches_.empty()) {
    return nullptr;
  }

  auto& front = batches_.front();
  const auto deadline =
      front->earliest_enqueue_time + std::chrono::microseconds(options_.batch_timeout_micros);
  const bool ready = front->closed ||
                     front->item_size >= options_.max_batch_size ||
                     now >= deadline ||
                     (closing_ && !front->task_list.empty());
  if (ready) {
    auto group = std::move(front);
    batches_.pop_front();
    return group;
  }

  if (has_pending_deadline != nullptr && next_deadline != nullptr) {
    if (!*has_pending_deadline || deadline < *next_deadline) {
      *has_pending_deadline = true;
      *next_deadline = deadline;
    }
  }
  return nullptr;
}

void ServableQueue::Stop() {
  std::lock_guard<std::mutex> lock(mutex_);
  closing_ = true;
}

bool ServableQueue::IsDrained() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return closing_ && batches_.empty();
}

void ServableQueue::AbortAll(const PredictStatus& status) {
  std::deque<BatchTaskGroupPtr> pending;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
    pending.swap(batches_);
  }
  for (auto& group : pending) {
    for (auto& task : group->task_list) {
      if (task != nullptr) {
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
    }
  }
}

SharedBatchScheduler::SharedBatchScheduler(const BatchConfig& config,
                                           BatchMetricsCallback metrics_callback)
    : default_options_(BatchQueueOptions::FromConfig(config)),
      metrics_callback_(std::move(metrics_callback)) {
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
    auto servable = ready_group->task_list.front()->servable;
    std::vector<PredictContextPtr> contexts;
    contexts.reserve(ready_group->task_list.size());
    double queue_wait_sum_us = 0.0;
    for (const auto& task : ready_group->task_list) {
      task->context->time_state_.before_queue_us = task->enqueue_unix_us;
      task->context->time_state_.after_queue_us = after_queue_us;
      if (after_queue_us >= task->enqueue_unix_us) {
        queue_wait_sum_us += static_cast<double>(after_queue_us - task->enqueue_unix_us);
      }
      contexts.push_back(task->context);
    }

    const uint32_t padded_batch_size = group_options.SelectPaddedBatchSize(ready_group->item_size);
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

    if (metrics_callback_ != nullptr && !group_options.model_name.empty()) {
      const double avg_wait = queue_wait_sum_us / static_cast<double>(ready_group->task_list.size());
      metrics_callback_(group_options.model_name, ready_group->item_size, avg_wait);
    }

    for (auto& task : ready_group->task_list) {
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
  }
}

}
