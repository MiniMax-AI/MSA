#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {

constexpr int kHidden = 6144;
constexpr int kMiddle = 768;
constexpr int kGateUp = 2 * kMiddle;
constexpr int kThreads = 256;
constexpr float kActivationClamp = 7.0f;
constexpr float kActivationSlope = 1.702f;

__global__ void shared_activation_kernel(const __nv_bfloat16 *__restrict__ gate_up,
                                         __nv_bfloat16 *__restrict__ output, int elements) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements)
    return;
  const int row = index / kMiddle;
  const int column = index % kMiddle;
  const auto *input = gate_up + row * kGateUp + column;
  const float gate = fminf(__bfloat162float(input[0]), kActivationClamp);
  const float up =
      fminf(fmaxf(__bfloat162float(input[kMiddle]), -kActivationClamp), kActivationClamp);
  const float sigmoid = 1.0f / (1.0f + __expf(-kActivationSlope * gate));
  output[index] = __float2bfloat16_rn(gate * sigmoid * (up + 1.0f));
}

__global__ void residual_kernel(const __nv_bfloat16 *__restrict__ reduced,
                                const __nv_bfloat16 *__restrict__ residual,
                                __nv_bfloat16 *__restrict__ output, int elements) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    const float sum = __bfloat162float(reduced[index]) + __bfloat162float(residual[index]);
    output[index] = __float2bfloat16_rn(sum);
  }
}

void check_bf16(const torch::Tensor &tensor, int rows, int columns, const char *name) {
  TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.scalar_type() == at::kBFloat16 &&
                  tensor.dim() == 2 && tensor.size(0) == rows && tensor.size(1) == columns,
              name, " must be contiguous CUDA BF16 [", rows, ",", columns, "]");
}

} // namespace

void shared_activation(torch::Tensor gate_up, torch::Tensor output) {
  const int tokens = gate_up.size(0);
  check_bf16(gate_up, tokens, kGateUp, "gate_up");
  check_bf16(output, tokens, kMiddle, "output");
  TORCH_CHECK(gate_up.device() == output.device(), "activation tensors must share a device");
  const int elements = tokens * kMiddle;
  shared_activation_kernel<<<(elements + kThreads - 1) / kThreads, kThreads, 0,
                             at::cuda::getCurrentCUDAStream().stream()>>>(
      reinterpret_cast<const __nv_bfloat16 *>(gate_up.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(output.data_ptr()), elements);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void add_residual(torch::Tensor reduced, torch::Tensor residual, torch::Tensor output) {
  const int tokens = reduced.size(0);
  check_bf16(reduced, tokens, kHidden, "reduced");
  check_bf16(residual, tokens, kHidden, "residual");
  check_bf16(output, tokens, kHidden, "output");
  TORCH_CHECK(reduced.device() == residual.device() && reduced.device() == output.device(),
              "residual tensors must share a device");
  const int elements = tokens * kHidden;
  residual_kernel<<<(elements + kThreads - 1) / kThreads, kThreads, 0,
                    at::cuda::getCurrentCUDAStream().stream()>>>(
      reinterpret_cast<const __nv_bfloat16 *>(reduced.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(residual.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(output.data_ptr()), elements);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("shared_activation", &shared_activation);
  module.def("add_residual", &add_residual);
}
