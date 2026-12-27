#include "cuda_execution_context.h"

#include <sstream>

#include <glog/logging.h>

#ifdef ENABLE_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

#include "profile/profiler.h"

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

CudaGraphCache::CudaGraphCache(c10::DeviceIndex device_index, uint32_t warmup_iters)
    : device_index_(device_index), warmup_iters_(warmup_iters > 0 ? warmup_iters : 3) {}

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
  std::shared_ptr<GraphEntry> entry;
  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    if (non_capturable_.find(key) != non_capturable_.end()) {
      return false;
    }
    auto it = entries_.find(key);
    if (it != entries_.end()) {
      entry = it->second;
    }
  }

  if (entry != nullptr) {
    ScopedTraceSpan span("cuda_graph.Replay", "gpu");
    std::lock_guard<std::mutex> lock(entry->mu);
    c10::cuda::CUDAGuard device_guard(device_index_);
    c10::cuda::CUDAStreamGuard guard(entry->capture_stream);
    try {
      for (size_t i = 0; i < inputs.size(); ++i) {
        entry->static_inputs[i].copy_(inputs[i], /*non_blocking=*/true);
      }
      entry->graph.replay();
      outputs->clear();
      outputs->reserve(entry->static_outputs.size());
      for (const auto& t : entry->static_outputs) {
        outputs->push_back(t.clone());
      }
      entry->capture_stream.synchronize();
      return true;
    } catch (const std::exception& e) {
      LOG(WARNING) << "CUDA Graph replay failed for key=" << key << ": " << e.what();
      return false;
    }
  }

  // Capture path for new input signature.
  c10::cuda::CUDAGuard outer_device_guard(device_index_);
  auto new_entry = std::make_shared<GraphEntry>();
  new_entry->capture_stream = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device_index_);
  {
    ScopedTraceSpan span("cuda_graph.Capture", "gpu");
    std::lock_guard<std::mutex> lock(new_entry->mu);
    c10::cuda::CUDAStreamGuard guard(new_entry->capture_stream);
    void* stream_handle = reinterpret_cast<void*>(new_entry->capture_stream.stream());
    try {
      new_entry->static_inputs.reserve(inputs.size());
      for (const auto& t : inputs) {
        new_entry->static_inputs.push_back(t.contiguous().clone());
      }

      // Warm up internal PyTorch caches/cuDNN kernels before capture.
      for (uint32_t i = 0; i < warmup_iters_; ++i) {
        std::vector<torch::Tensor> warmup_out;
        if (!fn(new_entry->static_inputs, stream_handle, &warmup_out)) {
          std::lock_guard<std::mutex> mlock(map_mutex_);
          non_capturable_.insert(key);
          return false;
        }
      }
      new_entry->capture_stream.synchronize();

      new_entry->graph.capture_begin();
      const bool ok = fn(new_entry->static_inputs, stream_handle, &new_entry->static_outputs);
      new_entry->graph.capture_end();
      if (!ok || new_entry->static_outputs.empty()) {
        std::lock_guard<std::mutex> mlock(map_mutex_);
        non_capturable_.insert(key);
        return false;
      }

      outputs->clear();
      outputs->reserve(new_entry->static_outputs.size());
      for (const auto& t : new_entry->static_outputs) {
        outputs->push_back(t.clone());
      }
      new_entry->capture_stream.synchronize();
    } catch (const std::exception& e) {
      LOG(WARNING) << "CUDA Graph capture failed for key=" << key
                   << " (falling back to eager stream): " << e.what();
      std::lock_guard<std::mutex> mlock(map_mutex_);
      non_capturable_.insert(key);
      return false;
    }
  }

  {
    std::lock_guard<std::mutex> lock(map_mutex_);
    entries_[key] = std::move(new_entry);
  }
  LOG(INFO) << "Captured CUDA Graph for input signature: " << key
            << " on cuda:" << static_cast<int>(device_index_);
  return true;
#endif
}

}
