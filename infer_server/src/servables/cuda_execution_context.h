#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <torch/torch.h>

#ifdef ENABLE_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#endif

namespace torch::serving {

struct CompiledModelSpec;

struct CudaGraphStats {
  uint64_t hits{0};
  uint64_t misses{0};
  uint64_t captures{0};
  uint64_t fallbacks{0};
  size_t cached_shapes{0};
  size_t total_slots{0};
};

using CudaGraphEventCallback = std::function<void(const std::string& event)>;

// Per-model pool of non-default CUDA streams enabling concurrent kernel execution.
// Compiles to a lightweight no-op stub when ENABLE_CUDA is not defined.
class CudaStreamPool {
 public:
  class StreamLease {
   public:
    StreamLease() = default;
#ifdef ENABLE_CUDA
    StreamLease(CudaStreamPool* pool, size_t index, c10::cuda::CUDAStream stream);
#else
    StreamLease(CudaStreamPool* pool, size_t index, void* raw_stream);
#endif
    ~StreamLease();

    StreamLease(const StreamLease&) = delete;
    StreamLease& operator=(const StreamLease&) = delete;
    StreamLease(StreamLease&& other) noexcept;
    StreamLease& operator=(StreamLease&& other) noexcept;

    void* RawStream() const { return raw_stream_; }
    bool Valid() const { return raw_stream_ != nullptr; }

#ifdef ENABLE_CUDA
    const c10::cuda::CUDAStream& CudaStream() const { return stream_; }
#endif

   private:
    CudaStreamPool* pool_{nullptr};
    size_t index_{0};
    void* raw_stream_{nullptr};
#ifdef ENABLE_CUDA
    c10::cuda::CUDAStream stream_{c10::cuda::getDefaultCUDAStream()};
#endif
  };

  CudaStreamPool(c10::DeviceIndex device_index, uint32_t pool_size);

  bool IsEnabled() const;
  size_t Size() const;
  StreamLease Acquire();

 private:
  void Release(size_t index);

  c10::DeviceIndex device_index_{-1};
  std::mutex mutex_;
  std::vector<size_t> free_indices_;
  size_t rr_cursor_{0};
#ifdef ENABLE_CUDA
  std::vector<c10::cuda::CUDAStream> streams_;
#endif
};

// Per-model multi-slot cache of captured CUDA Graphs keyed by input (dtype, shape) signature.
// Features:
//   - Multiple parallel graph slots per hot batch tier (avoids mutex serialization).
//   - Direct replay -> pinned HostBufferPool D2H copy (eliminates GPU t.clone() overhead).
//   - Warmup-time eager pre-capture for fixed allowed_batch_sizes tiers.
class CudaGraphCache {
 public:
  using ExecuteFn = std::function<bool(const std::vector<torch::Tensor>& inputs,
                                       void* stream_handle,
                                       std::vector<torch::Tensor>* outputs)>;

  CudaGraphCache(c10::DeviceIndex device_index,
                 uint32_t warmup_iters = 3,
                 uint32_t pool_size_per_shape = 2,
                 CudaGraphEventCallback event_cb = nullptr);

  // Attempts to execute via a cached or newly captured CUDA Graph.
  // When successful, outputs contain ready-to-unpack CPU tensors copied directly
  // into pooled pinned host buffers (no intermediate GPU clone).
  bool TryExecute(const std::vector<torch::Tensor>& inputs,
                  const ExecuteFn& fn,
                  std::vector<torch::Tensor>* outputs);

  // Pre-captures one graph slot per batch size during model Init() when all trailing
  // feature dimensions are static. Returns the number of successfully captured tiers.
  size_t PreCaptureBatchSizes(const std::vector<uint32_t>& batch_sizes,
                              const CompiledModelSpec& compiled_spec,
                              const ExecuteFn& fn);

  size_t CachedGraphCount() const;
  CudaGraphStats Stats() const;

 private:
  struct GraphSlot {
    std::mutex mu;
    std::vector<torch::Tensor> static_inputs;
    std::vector<torch::Tensor> static_outputs;
#ifdef ENABLE_CUDA
    at::cuda::CUDAGraph graph;
    c10::cuda::CUDAStream capture_stream{c10::cuda::getDefaultCUDAStream()};
#endif
  };

  struct ShapeGraphPool {
    std::mutex pool_mu;
    std::vector<std::shared_ptr<GraphSlot>> slots;
    size_t rr_cursor{0};
  };

  static std::string BuildSignatureKey(const std::vector<torch::Tensor>& inputs);
  void EmitEvent(const char* event_name) const;
  std::shared_ptr<GraphSlot> CaptureNewSlot(const std::string& key,
                                            const std::vector<torch::Tensor>& template_inputs,
                                            const ExecuteFn& fn,
                                            std::vector<torch::Tensor>* first_outputs_cpu);

  c10::DeviceIndex device_index_{-1};
  uint32_t warmup_iters_{3};
  uint32_t pool_size_per_shape_{2};
  CudaGraphEventCallback event_cb_;

  mutable std::mutex map_mutex_;
  std::unordered_map<std::string, std::shared_ptr<ShapeGraphPool>> entries_;
  std::unordered_set<std::string> non_capturable_;

  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> captures_{0};
  std::atomic<uint64_t> fallbacks_{0};
};

}
