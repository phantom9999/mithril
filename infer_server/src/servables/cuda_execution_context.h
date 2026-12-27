#pragma once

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

// Per-model cache of captured CUDA Graphs keyed by input (dtype, shape) signature.
// Works seamlessly with BatchConfig.allowed_batch_sizes fixed batch tiers.
class CudaGraphCache {
 public:
  using ExecuteFn = std::function<bool(const std::vector<torch::Tensor>& inputs,
                                       void* stream_handle,
                                       std::vector<torch::Tensor>* outputs)>;

  CudaGraphCache(c10::DeviceIndex device_index, uint32_t warmup_iters = 3);

  // Attempts to execute via a cached or newly captured CUDA Graph.
  // Returns true on success (outputs populated).
  // Returns false if CUDA Graphs are disabled or capture failed for this signature
  // (caller should fall back to normal stream execution).
  bool TryExecute(const std::vector<torch::Tensor>& inputs,
                  const ExecuteFn& fn,
                  std::vector<torch::Tensor>* outputs);

  size_t CachedGraphCount() const;

 private:
  static std::string BuildSignatureKey(const std::vector<torch::Tensor>& inputs);

  struct GraphEntry {
    std::mutex mu;
    std::vector<torch::Tensor> static_inputs;
    std::vector<torch::Tensor> static_outputs;
#ifdef ENABLE_CUDA
    at::cuda::CUDAGraph graph;
    c10::cuda::CUDAStream capture_stream{c10::cuda::getDefaultCUDAStream()};
#endif
  };

  c10::DeviceIndex device_index_{-1};
  uint32_t warmup_iters_{3};
  mutable std::mutex map_mutex_;
  std::unordered_map<std::string, std::shared_ptr<GraphEntry>> entries_;
  std::unordered_set<std::string> non_capturable_;
};

}
