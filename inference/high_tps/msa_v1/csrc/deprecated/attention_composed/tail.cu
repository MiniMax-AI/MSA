#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cmath>

namespace m3_attention_postprocess {

constexpr int kHiddenSize = 6144;
constexpr int kThreads = 768;
constexpr int kValuesPerThread = kHiddenSize / kThreads;

__device__ __forceinline__ float unpack_bf16(uint32_t packed, int half) {
  return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(packed >> (half * 16))));
}

__device__ __forceinline__ uint32_t pack_bf16(float first, float second) {
  const uint32_t low = __bfloat16_as_ushort(__float2bfloat16_rn(first));
  const uint32_t high = __bfloat16_as_ushort(__float2bfloat16_rn(second));
  return low | (high << 16);
}

__global__ void residual_postnorm_kernel(const __nv_bfloat16 *local_output,
                                         const __nv_bfloat16 *layer_input,
                                         const __nv_bfloat16 *gamma, __nv_bfloat16 *residual_output,
                                         __nv_bfloat16 *norm_output, float epsilon) {
  const int token = blockIdx.x;
  const int thread = threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int offset = token * kHiddenSize + thread * kValuesPerThread;
  const uint4 local = *reinterpret_cast<const uint4 *>(local_output + offset);
  const uint4 original = *reinterpret_cast<const uint4 *>(layer_input + offset);
  const uint32_t local_words[4] = {local.x, local.y, local.z, local.w};
  const uint32_t original_words[4] = {original.x, original.y, original.z, original.w};
  uint32_t rounded_words[4];
  extern __shared__ float shared[];
  float *warp_sums = shared;
  float *residual = shared + 32;
  float sum_squares = 0.0f;
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const float first = unpack_bf16(local_words[pair], 0) + unpack_bf16(original_words[pair], 0);
    const float second = unpack_bf16(local_words[pair], 1) + unpack_bf16(original_words[pair], 1);
    const uint32_t packed = pack_bf16(first, second);
    rounded_words[pair] = packed;
    const float rounded_first = unpack_bf16(packed, 0);
    const float rounded_second = unpack_bf16(packed, 1);
    residual[thread * kValuesPerThread + pair * 2] = rounded_first;
    residual[thread * kValuesPerThread + pair * 2 + 1] = rounded_second;
    sum_squares += rounded_first * rounded_first + rounded_second * rounded_second;
  }
  const uint4 rounded = {rounded_words[0], rounded_words[1], rounded_words[2], rounded_words[3]};
  *reinterpret_cast<uint4 *>(residual_output + offset) = rounded;
#pragma unroll
  for (int shift = 16; shift > 0; shift >>= 1) {
    sum_squares += __shfl_down_sync(0xffffffffu, sum_squares, shift);
  }
  if (lane == 0)
    warp_sums[warp] = sum_squares;
  __syncthreads();
  if (warp == 0) {
    float total = lane < kThreads / 32 ? warp_sums[lane] : 0.0f;
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, shift);
    }
    if (lane == 0)
      warp_sums[0] = total;
  }
  __syncthreads();
  const float inv_rms = rsqrtf(warp_sums[0] / static_cast<float>(kHiddenSize) + epsilon);
  const uint4 gamma_values = *reinterpret_cast<const uint4 *>(gamma + thread * kValuesPerThread);
  const uint32_t gamma_words[4] = {gamma_values.x, gamma_values.y, gamma_values.z, gamma_values.w};
  uint32_t norm_words[4];
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const float first = residual[thread * kValuesPerThread + pair * 2] * inv_rms *
                        (1.0f + unpack_bf16(gamma_words[pair], 0));
    const float second = residual[thread * kValuesPerThread + pair * 2 + 1] * inv_rms *
                         (1.0f + unpack_bf16(gamma_words[pair], 1));
    norm_words[pair] = pack_bf16(first, second);
  }
  const uint4 normalized = {norm_words[0], norm_words[1], norm_words[2], norm_words[3]};
  *reinterpret_cast<uint4 *>(norm_output + offset) = normalized;
}

void residual_postnorm(at::Tensor local_output, at::Tensor layer_input, at::Tensor gamma,
                       at::Tensor residual_output, at::Tensor norm_output, double epsilon) {
  TORCH_CHECK(local_output.is_cuda() && local_output.scalar_type() == at::kBFloat16 &&
                  local_output.dim() == 2 && local_output.size(1) == kHiddenSize &&
                  local_output.is_contiguous(),
              "local_output must be contiguous CUDA BF16 [tokens, 6144]");
  const auto device = local_output.device();
  const auto shape = local_output.sizes();
  TORCH_CHECK(layer_input.device() == device && residual_output.device() == device &&
                  norm_output.device() == device && gamma.device() == device &&
                  layer_input.sizes() == shape && residual_output.sizes() == shape &&
                  norm_output.sizes() == shape && gamma.sizes() == at::IntArrayRef{6144} &&
                  layer_input.scalar_type() == at::kBFloat16 &&
                  residual_output.scalar_type() == at::kBFloat16 &&
                  norm_output.scalar_type() == at::kBFloat16 &&
                  gamma.scalar_type() == at::kBFloat16 && layer_input.is_contiguous() &&
                  residual_output.is_contiguous() && norm_output.is_contiguous() &&
                  gamma.is_contiguous(),
              "Attention tail inputs and outputs must be contiguous BF16 on one device");
  TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0, "epsilon must be finite and positive");
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  residual_postnorm_kernel<<<local_output.size(0), kThreads, (kHiddenSize + 32) * sizeof(float),
                             stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(local_output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(layer_input.data_ptr()),
      reinterpret_cast<const __nv_bfloat16 *>(gamma.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(residual_output.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(norm_output.data_ptr()), static_cast<float>(epsilon));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace m3_attention_postprocess
