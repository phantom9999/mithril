#include "cuda_execution_context.h"

#include <sstream>

#include <glog/logging.h>

#ifdef ENABLE_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

#include "profile/profiler.h"
#include "servables/feature_checker.h"
#include "servables/tensor_utils.h"
#include "utils/buffer_pool.h"

namespace torch::serving {

// ---------- CudaStreamPool ----------

#ifdef ENABLE_CUDA
CudaStreamPool::StreamLease::StreamLease(CudaStreamPool* pool, size_t index, c10::cuda::CUDAStream stream)
    : pool_(pool),
      index_(index),
      raw_stream_(reinterpret_cast<void*>(stream.stream())),
      stream_(stream) {}
#else
CudaStreamPool::StreamLease::StreamLease(CudaStreamPool* pool, size_t index, void* raw_stream)
    : pool_(pool), index_(index), raw_stream_(raw_stream) {}
#endif

CudaStreamPool::StreamLease::~StreamLease() {
  if (pool_ != nullptr) {
    pool_->Release(index_);
  }
}

CudaStreamPool::StreamLease::StreamLease(StreamLease&& other) noexcept
    : pool_(other.pool_),
      index_(other.index_),
      raw_stream_(other.raw_stream_)
#ifdef ENABLE_CUDA
      , stream_(other.stream_)
#endif
{
  other.pool_ = nullptr;
  other.raw_stream_ = nullptr;
}

CudaStreamPool::StreamLease& CudaStreamPool::StreamLease::operator=(StreamLease&& other) noexcept {
  if (this != &other) {
    if (pool_ != nullptr) {
      pool_->Release(index_);
    }
    pool_ = other.pool_;
    index_ = other.index_;
    raw_stream_ = other.raw_stream_;
#ifdef ENABLE_CUDA
    stream_ = other.stream_;
#endif
    other.pool_ = nullptr;
    other.raw_stream_ = nullptr;
  }
  return *this;
}

CudaStreamPool::CudaStreamPool(c10::DeviceIndex device_index, uint32_t pool_size)
    : device_index_(device_index) {
#ifdef ENABLE_CUDA
  if (device_index_ >= 0 && torch::cuda::is_available()) {
    c10::cuda::CUDAGuard device_guard(device_index_);
    const size_t count = pool_size > 0 ? pool_size : 4;
    streams_.reserve(count);
    free_indices_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      streams_.push_back(c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device_index_));
      free_indices_.push_back(i);
    }
    LOG(INFO) << "Initialized CudaStreamPool on cuda:" << static_cast<int>(device_index_)
              << " with " << count << " streams";
  }
#else
  (void)pool_size;
#endif
}

bool CudaStreamPool::IsEnabled() const {
#ifdef ENABLE_CUDA
  return !streams_.empty();
#else
  return false;
#endif
}

size_t CudaStreamPool::Size() const {
#ifdef ENABLE_CUDA
  return streams_.size();
#else
  return 0;
#endif
}

CudaStreamPool::StreamLease CudaStreamPool::Acquire() {
#ifdef ENABLE_CUDA
  if (streams_.empty()) {
    return {};
  }
  size_t idx = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!free_indices_.empty()) {
      idx = free_indices_.back();
      free_indices_.pop_back();
    } else {
      // Pool saturated: share round-robin stream without blocking.
      idx = rr_cursor_ % streams_.size();
      ++rr_cursor_;
      return StreamLease(nullptr, idx, streams_[idx]);
    }
  }
  return StreamLease(this, idx, streams_[idx]);
#else
  return {};
#endif
}

void CudaStreamPool::Release(size_t index) {
#ifdef ENABLE_CUDA
  std::lock_guard<std::mutex> lock(mutex_);
  free_indices_.push_back(index);
#else
  (void)index;
#endif
}

// ---------- CudaGraphCache ----------

namespace {

#ifdef ENABLE_CUDA
// Copies GPU static_outputs directly into pooled pinned CPU tensors on capture_stream,
// eliminating the intermediate GPU t.clone() allocation and D2D copy.
std::vector<torch::Tensor> CopyOutputsToPinnedHost(const std::vector<torch::Tensor>& gpu_outputs,
                                                   c10::cuda::CUDAStream stream) {
  std::vector<torch::Tensor> host_outputs;
  host_outputs.reserve(gpu_outputs.size());
  for (const auto& gpu_t : gpu_outputs) {
    torch::Tensor contig = gpu_t.is_contiguous() ? gpu_t : gpu_t.contiguous();
    const size_t nbytes = static_cast<size_t>(contig.nbytes());
    auto cpu_opts = torch::TensorOptions().dtype(contig.dtype()).device(torch::kCPU);
    auto host_buf = HostBufferPool::Global().Acquire(nbytes, /*pinned=*/true);
    torch::Tensor cpu_t;
    if (host_buf != nullptr) {
      cpu_t = torch::from_blob(
          host_buf.get(), contig.sizes(), [host_buf](void*) mutable { host_buf.reset(); }, cpu_opts);
    } else {
      cpu_t = torch::empty(contig.sizes(), cpu_opts.pinned_memory(true));
    }
    cpu_t.copy_(contig, /*non_blocking=*/true);
    host_outputs.push_back(std::move(cpu_t));
  }
  stream.synchronize();
  return host_outputs;
}
#endif

}  // namespace

CudaGraphCache::CudaGraphCache(c10::DeviceIndex device_index,
                               uint32_t warmup_iters,
                               uint32_t pool_size_per_shape,
                               CudaGraphEventCallback event_cb)
    : device_index_(device_index),
      warmup_iters_(warmup_iters > 0 ? warmup_iters : 3),
      pool_size_per_shape_(pool_size_per_shape > 0 ? pool_size_per_shape : 2),
      event_cb_(std::move(event_cb)) {}

void CudaGraphCache::EmitEvent(const char* event_name) const {
  if (event_cb_ != nullptr) {
    event_cb_(event_name);
  }
}

std::string CudaGraphCache::BuildSignatureKey(const std::vector<torch::Tensor>& inputs) {
  std::ostringstream oss;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i > 0) {
      oss << '|';
    }
    oss << static_cast<int>(inputs[i].scalar_type()) << ':';
    const auto sizes = inputs[i].sizes();
    for (int64_t d = 0; d < static_cast<int64_t>(sizes.size()); ++d) {
      if (d > 0) {
        oss << 'x';
      }
      oss << sizes[d];
    }
  }
  return oss.str();
}

size_t CudaGraphCache::CachedGraphCount() const {
  std::lock_guard<std::mutex> lock(map_mutex_);
  return entries_.size();
}

CudaGraphStats CudaGraphCache::Stats() const {
  CudaGraphStats s;
  s.hits = hits_.load(std::memory_order_relaxed);
  s.misses = misses_.load(std::memory_order_relaxed);
  s.captures = captures_.load(std::memory_order_relaxed);
  s.fallbacks = fallbacks_.load(std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(map_mutex_);
  s.cached_shapes = entries_.size();
  for (const auto& kv : entries_) {
    std::lock_guard<std::mutex> plock(kv.second->pool_mu);
    s.total_slots += kv.second->slots.size();
  }
  return s;
}

std::shared_ptr<CudaGraphCache::GraphSlot> CudaGraphCache::CaptureNewSlot(
    const std::string& key,
    const std::vector<torch::Tensor>& template_inputs,
    const ExecuteFn& fn,
    std::vector<torch::Tensor>* first_outputs_cpu) {
#ifndef ENABLE_CUDA
  (void)key;
  (void)template_inputs;
  (void)fn;
  (void)first_outputs_cpu;
  return nullptr;
#else
  ScopedTraceSpan span("cuda_graph.Capture", "gpu");
  c10::cuda::CUDAGuard device_guard(device_index_);
  auto slot = std::make_shared<GraphSlot>();
  slot->capture_stream = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device_index_);

  std::lock_guard<std::mutex> lock(slot->mu);
  c10::cuda::CUDAStreamGuard guard(slot->capture_stream);
  void* stream_handle = reinterpret_cast<void*>(slot->capture_stream.stream());
  try {
    slot->static_inputs.reserve(template_inputs.size());
    for (const auto& t : template_inputs) {
      slot->static_inputs.push_back(t.contiguous().clone());
    }

    // Warm up internal PyTorch caches/cuDNN kernels before capture.
    for (uint32_t i = 0; i < warmup_iters_; ++i) {
      std::vector<torch::Tensor> warmup_out;
      if (!fn(slot->static_inputs, stream_handle, &warmup_out)) {
        std::lock_guard<std::mutex> mlock(map_mutex_);
        non_capturable_.insert(key);
        fallbacks_.fetch_add(1, std::memory_order_relaxed);
        EmitEvent("fallback");
        return nullptr;
      }
    }
    slot->capture_stream.synchronize();

    slot->graph.capture_begin();
    const bool ok = fn(slot->static_inputs, stream_handle, &slot->static_outputs);
    slot->graph.capture_end();
    if (!ok || slot->static_outputs.empty()) {
      std::lock_guard<std::mutex> mlock(map_mutex_);
      non_capturable_.insert(key);
      fallbacks_.fetch_add(1, std::memory_order_relaxed);
      EmitEvent("fallback");
      return nullptr;
    }

    if (first_outputs_cpu != nullptr) {
      *first_outputs_cpu = CopyOutputsToPinnedHost(slot->static_outputs, slot->capture_stream);
    } else {
      slot->capture_stream.synchronize();
    }
    captures_.fetch_add(1, std::memory_order_relaxed);
    EmitEvent("capture");
    return slot;
  } catch (const std::exception& e) {
    LOG(WARNING) << "CUDA Graph capture failed for key=" << key
                 << " (falling back to eager stream): " << e.what();
    std::lock_guard<std::mutex> mlock(map_mutex_);
    non_capturable_.insert(key);
    fallbacks_.fetch_add(1, std::memory_order_relaxed);
    EmitEvent("fallback");
    return nullptr;
  }
#endif
}

bool CudaGraphCache::TryExecute(const std::vector<torch::Tensor>& inputs,
                                const ExecuteFn& fn,
                                std::vector<torch::Tensor>* outputs) {
#ifndef ENABLE_CUDA
  (void)inputs;
  (void)fn;
  (void)outputs;
  return false;
#else
  if (device_index_ < 0 || !torch::cuda::is_available() || outputs == nullptr || inputs.empty()) {
    return false;
  }

  const std::string key = BuildSignatureKey(inputs);
  std::shared_ptr<ShapeGraphPool> shape_pool;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (non_capturable_.find(key) != non_capturable_.end()) {
      fallbacks_.fetch_add(1, std::memory_order_relaxed);
      EmitEvent("fallback");
      return false;
    }
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      shape_pool = it->second;
    } else {
      shape_pool = std::make_shared<ShapeGraphPool>();
      entries_[key] = shape_pool;
    }
  }

  // Try acquiring an idle slot without blocking.
  std::vector<std::shared_ptr<GraphSlot>> slots_snapshot;
  bool should_capture_new = false;
  size_t fallback_rr_idx = 0;
  {
    std::lock_guard<std::mutex> plock(shape_pool->pool_mu);
    slots_snapshot = shape_pool->slots;
    if (slots_snapshot.empty()) {
      should_capture_new = true;
    } else {
      fallback_rr_idx = shape_pool->rr_cursor % slots_snapshot.size();
      ++shape_pool->rr_cursor;
    }
  }

  auto replay_on_locked_slot = [&](const std::shared_ptr<GraphSlot>& slot) -> bool {
    ScopedTraceSpan span("cuda_graph.Replay", "gpu");
    c10::cuda::CUDAGuard device_guard(device_index_);
    c10::cuda::CUDAStreamGuard guard(slot->capture_stream);
    try {
      for (size_t i = 0; i < inputs.size(); ++i) {
        slot->static_inputs[i].copy_(inputs[i], /*non_blocking=*/true);
      }
      slot->graph.replay();
      *outputs = CopyOutputsToPinnedHost(slot->static_outputs, slot->capture_stream);
      hits_.fetch_add(1, std::memory_order_relaxed);
      EmitEvent("hit");
      return true;
    } catch (const std::exception& e) {
      LOG(WARNING) << "CUDA Graph replay failed for key=" << key << ": " << e.what();
      fallbacks_.fetch_add(1, std::memory_order_relaxed);
      EmitEvent("fallback");
      return false;
    }
  };

  for (const auto& slot : slots_snapshot) {
    std::unique_lock<std::mutex> slock(slot->mu, std::try_to_lock);
    if (slock.owns_lock()) {
      return replay_on_locked_slot(slot);
    }
  }

  // All existing slots are busy (or none exist yet): capture a parallel slot if under pool limit.
  {
    std::lock_guard<std::mutex> plock(shape_pool->pool_mu);
    should_capture_new = (shape_pool->slots.size() < pool_size_per_shape_);
  }

  if (should_capture_new) {
    misses_.fetch_add(1, std::memory_order_relaxed);
    EmitEvent("miss");
    auto new_slot = CaptureNewSlot(key, inputs, fn, outputs);
    if (new_slot != nullptr) {
      std::lock_guard<std::mutex> plock(shape_pool->pool_mu);
      shape_pool->slots.push_back(std::move(new_slot));
      LOG(INFO) << "Captured CUDA Graph slot for key=" << key
                << " (slots=" << shape_pool->slots.size() << "/" << pool_size_per_shape_
                << ") on cuda:" << static_cast<int>(device_index_);
      return true;
    }
    return false;
  }

  // Pool at capacity: block on round-robin slot.
  auto target_slot = slots_snapshot[fallback_rr_idx];
  std::lock_guard<std::mutex> slock(target_slot->mu);
  return replay_on_locked_slot(target_slot);
#endif
}

size_t CudaGraphCache::PreCaptureBatchSizes(const std::vector<uint32_t>& batch_sizes,
                                            const CompiledModelSpec& compiled_spec,
                                            const ExecuteFn& fn) {
#ifndef ENABLE_CUDA
  (void)batch_sizes;
  (void)compiled_spec;
  (void)fn;
  return 0;
#else
  if (device_index_ < 0 || !torch::cuda::is_available() || batch_sizes.empty() ||
      compiled_spec.features.empty()) {
    return 0;
  }

  // Only pre-capture fixed-shape models (dynamic trailing dims cannot be guessed).
  for (const auto& feat : compiled_spec.features) {
    if (feat.has_dynamic_dim) {
      LOG(INFO) << "Skipping CUDA Graph pre-capture for model with dynamic dim feature: " << feat.name;
      return 0;
    }
  }

  c10::cuda::CUDAGuard device_guard(device_index_);
  torch::Device device(torch::kCUDA, device_index_);
  size_t captured_count = 0;

  for (uint32_t bs : batch_sizes) {
    if (bs == 0) {
      continue;
    }
    std::vector<torch::Tensor> dummy_inputs;
    dummy_inputs.reserve(compiled_spec.features.size());
    bool supported = true;
    for (const auto& feat : compiled_spec.features) {
      torch::ScalarType st;
      if (!DataTypeToScalarType(feat.dtype, &st)) {
        supported = false;
        break;
      }
      std::vector<int64_t> shape;
      shape.reserve(feat.shape.size() + 1);
      shape.push_back(static_cast<int64_t>(bs));
      for (int64_t d : feat.shape) {
        shape.push_back(d);
      }
      auto opts = torch::TensorOptions().dtype(st).device(device);
      dummy_inputs.push_back(torch::zeros(shape, opts));
    }
    if (!supported) {
      break;
    }

    const std::string key = BuildSignatureKey(dummy_inputs);
    auto slot = CaptureNewSlot(key, dummy_inputs, fn, nullptr);
    if (slot != nullptr) {
      std::lock_guard<std::mutex> mlock(map_mutex_);
      auto& shape_pool = entries_[key];
      if (shape_pool == nullptr) {
        shape_pool = std::make_shared<ShapeGraphPool>();
      }
      std::lock_guard<std::mutex> plock(shape_pool->pool_mu);
      shape_pool->slots.push_back(std::move(slot));
      ++captured_count;
      LOG(INFO) << "Pre-captured CUDA Graph for batch_size=" << bs << " (key=" << key << ")";
    }
  }
  return captured_count;
#endif
}

}
