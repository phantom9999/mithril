#include "batch_servable.h"

#include <algorithm>
#include <cstring>
#include <future>
#include <utility>
#include <vector>

#include "batch/shared_batch_scheduler.h"
#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "servables/tensor_utils.h"
#include "utils/item_utils.h"
#include "utils/stop_watch.h"

namespace torch::serving {
namespace {

template <typename T>
void CopyChunkRepeated(const google::protobuf::RepeatedField<T>& src,
                       size_t offset,
                       size_t count,
                       google::protobuf::RepeatedField<T>* dst) {
  if (count == 0) {
    return;
  }
  dst->Resize(static_cast<int>(count), static_cast<T>(0));
  std::memcpy(dst->mutable_data(), src.data() + offset, count * sizeof(T));
}

template <typename T>
void AppendChunkRepeated(const google::protobuf::RepeatedField<T>& src,
                         google::protobuf::RepeatedField<T>* dst) {
  if (src.empty()) {
    return;
  }
  const int old_size = dst->size();
  const int add_size = src.size();
  dst->Resize(old_size + add_size, static_cast<T>(0));
  std::memcpy(dst->mutable_data() + old_size, src.data(), static_cast<size_t>(add_size) * sizeof(T));
}

void SliceRequestChunk(const inference::ModelInferRequest& src,
                       size_t row_offset,
                       size_t row_count,
                       inference::ModelInferRequest* dst) {
  dst->set_model_name(src.model_name());
  if (src.version_choice_case() == inference::ModelInferRequest::kModelVersion) {
    dst->set_model_version(src.model_version());
  }
  dst->set_id(src.id());
  *dst->mutable_parameters() = src.parameters();

  const bool use_raw = src.raw_input_contents_size() > 0;
  for (int i = 0; i < src.inputs_size(); ++i) {
    const auto& in = src.inputs(i);
    auto* out = dst->add_inputs();
    out->set_name(in.name());
    out->set_datatype(in.datatype());
    out->add_shape(static_cast<int64_t>(row_count));

    size_t elems_per_item = 1;
    for (int d = 1; d < in.shape_size(); ++d) {
      out->add_shape(in.shape(d));
      elems_per_item *= static_cast<size_t>(in.shape(d));
    }

    const size_t elem_offset = row_offset * elems_per_item;
    const size_t elem_count = row_count * elems_per_item;
    if (use_raw) {
      const size_t elem_bytes = DataTypeByteSize(in.datatype());
      const auto& raw = src.raw_input_contents(i);
      const size_t byte_offset = elem_offset * elem_bytes;
      const size_t byte_count = elem_count * elem_bytes;
      if (byte_offset + byte_count <= raw.size()) {
        dst->add_raw_input_contents(raw.data() + byte_offset, byte_count);
      }
    } else {
      const auto& sc = in.contents();
      auto* dc = out->mutable_contents();
      switch (in.datatype()) {
        case inference::DT_BOOL:
          CopyChunkRepeated(sc.bool_contents(), elem_offset, elem_count, dc->mutable_bool_contents());
          break;
        case inference::DT_INT32:
          CopyChunkRepeated(sc.int_contents(), elem_offset, elem_count, dc->mutable_int_contents());
          break;
        case inference::DT_UINT32:
          CopyChunkRepeated(sc.uint_contents(), elem_offset, elem_count, dc->mutable_uint_contents());
          break;
        case inference::DT_INT64:
          CopyChunkRepeated(sc.int64_contents(), elem_offset, elem_count, dc->mutable_int64_contents());
          break;
        case inference::DT_UINT64:
          CopyChunkRepeated(sc.uint64_contents(), elem_offset, elem_count, dc->mutable_uint64_contents());
          break;
        case inference::DT_FLOAT:
          CopyChunkRepeated(sc.fp32_contents(), elem_offset, elem_count, dc->mutable_fp32_contents());
          break;
        case inference::DT_DOUBLE:
          CopyChunkRepeated(sc.fp64_contents(), elem_offset, elem_count, dc->mutable_fp64_contents());
          break;
        default:
          break;
      }
    }
  }
}

void StitchChunkResponses(const std::vector<inference::ModelInferResponse>& chunk_responses,
                          inference::ModelInferResponse* out_response) {
  if (chunk_responses.empty() || out_response == nullptr) {
    return;
  }
  const auto& first = chunk_responses[0];
  out_response->set_id(first.id());
  out_response->set_model_name(first.model_name());
  out_response->set_model_version(first.model_version());

  const bool use_raw = first.raw_output_contents_size() == first.outputs_size() && first.outputs_size() > 0;
  for (int out_idx = 0; out_idx < first.outputs_size(); ++out_idx) {
    const auto& first_out = first.outputs(out_idx);
    auto* merged = out_response->add_outputs();
    merged->set_name(first_out.name());
    merged->set_datatype(first_out.datatype());

    int64_t total_items = 0;
    for (const auto& cr : chunk_responses) {
      if (out_idx < cr.outputs_size() && cr.outputs(out_idx).shape_size() > 0) {
        total_items += cr.outputs(out_idx).shape(0);
      }
    }
    merged->add_shape(total_items);
    for (int d = 1; d < first_out.shape_size(); ++d) {
      merged->add_shape(first_out.shape(d));
    }

    if (use_raw) {
      std::string* merged_raw = out_response->add_raw_output_contents();
      size_t total_bytes = 0;
      for (const auto& cr : chunk_responses) {
        if (out_idx < cr.raw_output_contents_size()) {
          total_bytes += cr.raw_output_contents(out_idx).size();
        }
      }
      merged_raw->reserve(total_bytes);
      for (const auto& cr : chunk_responses) {
        if (out_idx < cr.raw_output_contents_size()) {
          merged_raw->append(cr.raw_output_contents(out_idx));
        }
      }
    } else {
      auto* mc = merged->mutable_contents();
      for (const auto& cr : chunk_responses) {
        if (out_idx >= cr.outputs_size()) {
          continue;
        }
        const auto& cc = cr.outputs(out_idx).contents();
        switch (first_out.datatype()) {
          case inference::DT_BOOL:
            AppendChunkRepeated(cc.bool_contents(), mc->mutable_bool_contents());
            break;
          case inference::DT_INT32:
            AppendChunkRepeated(cc.int_contents(), mc->mutable_int_contents());
            break;
          case inference::DT_UINT32:
            AppendChunkRepeated(cc.uint_contents(), mc->mutable_uint_contents());
            break;
          case inference::DT_INT64:
            AppendChunkRepeated(cc.int64_contents(), mc->mutable_int64_contents());
            break;
          case inference::DT_UINT64:
            AppendChunkRepeated(cc.uint64_contents(), mc->mutable_uint64_contents());
            break;
          case inference::DT_FLOAT:
            AppendChunkRepeated(cc.fp32_contents(), mc->mutable_fp32_contents());
            break;
          case inference::DT_DOUBLE:
            AppendChunkRepeated(cc.fp64_contents(), mc->mutable_fp64_contents());
            break;
          default:
            break;
        }
      }
    }
  }
}

}  // namespace

BatchServable::BatchServable(std::shared_ptr<IServable> servable,
                             std::shared_ptr<SharedBatchScheduler> scheduler,
                             std::shared_ptr<ServableQueue> servable_queue)
    : servable_(std::move(servable)),
      scheduler_(std::move(scheduler)),
      servable_queue_(std::move(servable_queue)) {}

BatchServable::~BatchServable() {
  if (servable_queue_ != nullptr) {
    servable_queue_->Stop();
    if (scheduler_ != nullptr) {
      scheduler_->NotifyStop();
    }
  }
}

bool BatchServable::Init(const std::string& path) {
  if (servable_ == nullptr) {
    if (servable_queue_ != nullptr) {
      servable_queue_->Stop();
    }
    return false;
  }
  if (!servable_->Init(path)) {
    if (servable_queue_ != nullptr) {
      servable_queue_->Stop();
      if (scheduler_ != nullptr) {
        scheduler_->NotifyStop();
      }
    }
    return false;
  }
  return true;
}

PredictStatus BatchServable::PredictLargeSplit(const std::shared_ptr<PredictContext>& predict_context,
                                               size_t total_items,
                                               size_t max_chunk_size) {
  const size_t num_chunks = (total_items + max_chunk_size - 1) / max_chunk_size;
  std::vector<inference::ModelInferRequest> chunk_requests(num_chunks);
  std::vector<inference::ModelInferResponse> chunk_responses(num_chunks);
  std::vector<std::future<PredictStatus>> futures;
  futures.reserve(num_chunks);

  size_t offset = 0;
  for (size_t i = 0; i < num_chunks; ++i) {
    const size_t count = std::min(max_chunk_size, total_items - offset);
    SliceRequestChunk(*predict_context->request_, offset, count, &chunk_requests[i]);
    offset += count;

    auto chunk_ctx = std::make_shared<PredictContext>(&chunk_requests[i], &chunk_responses[i]);
    chunk_ctx->time_state_.before_check_us = predict_context->time_state_.before_check_us;
    chunk_ctx->time_state_.after_check_us = predict_context->time_state_.after_check_us;

    auto task = std::make_shared<BatchTask>();
    task->servable = servable_;
    task->context = chunk_ctx;
    task->size = count;
    task->enqueue_unix_us = StopWatch::NowMicros();
    auto fu = task->promise.get_future();

    bool notify_now = false;
    bool has_new_deadline = false;
    std::chrono::steady_clock::time_point new_deadline{};
    auto enqueue_status = servable_queue_->AddTask(task, &notify_now, &has_new_deadline, &new_deadline);
    if (!enqueue_status.Ok()) {
      return enqueue_status;
    }
    if (scheduler_ != nullptr) {
      scheduler_->NotifyTaskAdded(servable_queue_, notify_now, has_new_deadline, new_deadline);
    }
    futures.push_back(std::move(fu));
  }

  for (auto& fu : futures) {
    try {
      auto status = fu.get();
      if (!status.Ok()) {
        return status;
      }
    } catch (...) {
      return {PredictStatus::PREDICT_ERROR, "split batch future failed"};
    }
  }

  StitchChunkResponses(chunk_responses, predict_context->response_);
  predict_context->time_state_.after_unpack_us = StopWatch::NowMicros();
  return {PredictStatus::OK};
}

PredictStatus BatchServable::Predict(const std::shared_ptr<PredictContext>& predict_context) {
  if (servable_ == nullptr) {
    return {PredictStatus::NULLPTR, "underlying servable is null"};
  }
  if (servable_queue_ == nullptr || scheduler_ == nullptr) {
    return servable_->Predict(predict_context);
  }

  auto check_status = servable_->Check(predict_context);
  if (!check_status.Ok()) {
    return check_status;
  }

  const size_t item_count = CountItem(*predict_context->request_);
  if (item_count == 0) {
    return {PredictStatus::ITEM_ERROR, "empty batch request"};
  }

  const auto& opts = servable_queue_->Options();
  if (item_count > opts.max_batch_size) {
    if (opts.enable_large_batch_splitting && opts.max_batch_size > 0) {
      return PredictLargeSplit(predict_context, item_count, opts.max_batch_size);
    }
    return servable_->PredictWithoutCheck(predict_context);
  }

  auto task = std::make_shared<BatchTask>();
  task->servable = servable_;
  task->context = predict_context;
  task->size = item_count;
  task->enqueue_unix_us = StopWatch::NowMicros();
  auto fu = task->promise.get_future();

  bool notify_now = false;
  bool has_new_deadline = false;
  std::chrono::steady_clock::time_point new_deadline{};
  auto enqueue_status = servable_queue_->AddTask(task, &notify_now, &has_new_deadline, &new_deadline);
  if (!enqueue_status.Ok()) {
    return enqueue_status;
  }
  scheduler_->NotifyTaskAdded(servable_queue_, notify_now, has_new_deadline, new_deadline);

  try {
    return fu.get();
  } catch (...) {
    return {PredictStatus::PREDICT_ERROR, "batch future error"};
  }
}

PredictStatus BatchServable::PredictWithoutCheck(const std::shared_ptr<PredictContext>& predict_context) {
  if (servable_ == nullptr) {
    return {PredictStatus::NULLPTR, "underlying servable is null"};
  }
  return servable_->PredictWithoutCheck(predict_context);
}

PredictStatus BatchServable::PredictBatch(const std::vector<std::shared_ptr<PredictContext>>& contexts,
                                          uint32_t padded_batch_size,
                                          bool pad_variable_length_inputs) {
  if (servable_ == nullptr) {
    return {PredictStatus::NULLPTR, "underlying servable is null"};
  }
  return servable_->PredictBatch(contexts, padded_batch_size, pad_variable_length_inputs);
}

const std::string& BatchServable::GetLabel() const {
  return servable_->GetLabel();
}

const inference::ModelSpec& BatchServable::GetSpec() const {
  return servable_->GetSpec();
}

const CompiledModelSpec& BatchServable::GetCompiledSpec() const {
  return servable_->GetCompiledSpec();
}

ModelVersion BatchServable::GetVersion() const {
  return servable_->GetVersion();
}

std::string BatchServable::GetBackendName() const {
  return servable_ != nullptr ? servable_->GetBackendName() : "unknown";
}

}
