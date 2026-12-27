// Example external custom operator plugin (.so) for infer_server.
//
// Registers: infer_ops::fused_scale_bias(Tensor x, Tensor scale, Tensor bias) -> Tensor
// Load dynamically via:
//   - CLI:    --custom_op_libs=/path/to/libfused_scale_bias.so
//   - Config: torch_runtime_config.custom_op_libs / model_configs.custom_op_libs
//
// Multi-stream & CUDA Graph rule:
//   Always launch CUDA kernels on c10::cuda::getCurrentCUDAStream() and avoid
//   cudaDeviceSynchronize() inside the op implementation.

#include <torch/extension.h>

#ifdef ENABLE_CUDA
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#endif

namespace infer_ops {

torch::Tensor fused_scale_bias_cpu(const torch::Tensor& x,
                                   const torch::Tensor& scale,
                                   const torch::Tensor& bias) {
  return x * scale + bias;
}

#ifdef ENABLE_CUDA
torch::Tensor fused_scale_bias_cuda(const torch::Tensor& x,
                                    const torch::Tensor& scale,
                                    const torch::Tensor& bias) {
  // Replace with your hand-written CUDA / CUTLASS / Triton-AOT kernel launcher
  // using: cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  (void)c10::cuda::getCurrentCUDAStream(x.get_device());
  return x * scale + bias;
}
#endif

TORCH_LIBRARY(infer_ops, m) {
  m.def("fused_scale_bias(Tensor x, Tensor scale, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(infer_ops, CPU, m) {
  m.impl("fused_scale_bias", fused_scale_bias_cpu);
}

#ifdef ENABLE_CUDA
TORCH_LIBRARY_IMPL(infer_ops, CUDA, m) {
  m.impl("fused_scale_bias", fused_scale_bias_cuda);
}
#endif

}  // namespace infer_ops
