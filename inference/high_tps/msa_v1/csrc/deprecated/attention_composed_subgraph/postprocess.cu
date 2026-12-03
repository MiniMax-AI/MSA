// SPDX-License-Identifier: Apache-2.0
// Derived from MiniMax-M3 Q/K norm, RoPE, and NVFP4 cache postprocess in SGLang.
// Copyright 2026 SGLang contributors.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace m3_attention_postprocess {

constexpr int kHeadDim = 128;
constexpr int kNormJobsPerToken = 19;
constexpr int kWarpsPerBlock = 8;

__device__ __forceinline__ float reciprocal_approx(float value) {
  float result;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

template <typename T> __device__ __forceinline__ float to_float(T value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(value);
  } else {
    return static_cast<float>(value);
  }
}

__device__ __forceinline__ uint32_t pack_e2m1x8(const float (&values)[8]) {
  uint32_t result;
  asm volatile("{\n"
               ".reg .b8 b0, b1, b2, b3;\n"
               "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
               "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
               "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
               "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
               "mov.b32 %0, {b0, b1, b2, b3};\n"
               "}"
               : "=r"(result)
               : "f"(values[0]), "f"(values[1]), "f"(values[2]), "f"(values[3]), "f"(values[4]),
                 "f"(values[5]), "f"(values[6]), "f"(values[7]));
  return result;
}

__device__ __forceinline__ uint64_t quantize_nvfp4(const __nv_bfloat16 *source, float global_scale,
                                                   uint8_t *scale) {
  float values[16];
  float maximum = 0.0f;
#pragma unroll
  for (int index = 0; index < 16; ++index) {
    values[index] = __bfloat162float(source[index]);
    maximum = fmaxf(maximum, fabsf(values[index]));
  }
  float block_scale = reciprocal_approx(global_scale) * (maximum * reciprocal_approx(6.0f));
  const __nv_fp8_e4m3 fp8_scale(block_scale);
  *scale = fp8_scale.__x;
  block_scale = static_cast<float>(fp8_scale);
  const float multiplier = maximum != 0.0f ? reciprocal_approx(block_scale * global_scale) : 0.0f;
  float lower[8], upper[8];
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    lower[index] = values[index] * multiplier;
    upper[index] = values[index + 8] * multiplier;
  }
  return static_cast<uint64_t>(pack_e2m1x8(lower)) |
         (static_cast<uint64_t>(pack_e2m1x8(upper)) << 32);
}

template <typename SlotT>
__device__ __forceinline__ void store_cache_branch(const __nv_bfloat16 *source, uint8_t *payload,
                                                   uint8_t *scale, const SlotT *slot_mapping,
                                                   int token, int lane, float global_scale) {
  if (lane >= 8)
    return;
  const int64_t slot = static_cast<int64_t>(slot_mapping[token]);
  if (slot < 0)
    return;
  const int64_t base = slot * kHeadDim / 2;
  const int64_t scale_base = slot * kHeadDim / 16;
  uint8_t scale_byte;
  const uint64_t packed = quantize_nvfp4(source + lane * 16, global_scale, &scale_byte);
  *reinterpret_cast<uint64_t *>(payload + base + lane * 8) = packed;
  scale[scale_base + lane] = scale_byte;
}

template <typename PosT, typename SlotT, typename CosT, bool kWriteCache>
__global__ void
postprocess_kernel(__nv_bfloat16 *qkv, const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
                   const __nv_bfloat16 *qi_norm, const __nv_bfloat16 *ki_norm, const CosT *cos_sin,
                   const PosT *positions, const SlotT *slot_mapping, uint8_t *q_out,
                   uint8_t *qi_out, uint8_t *k_cache, uint8_t *v_cache, uint8_t *ki_cache,
                   uint8_t *k_scale, uint8_t *v_scale, uint8_t *ki_scale, int tokens,
                   int64_t qkv_stride, float eps, float k_global_scale, float v_global_scale,
                   float ki_global_scale) {
  const int lane = threadIdx.x & 31;
  const int job = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
  if (job >= tokens * kNormJobsPerToken)
    return;
  const int token = job / kNormJobsPerToken;
  const int group_head = job % kNormJobsPerToken;
  const int head = group_head < 17 ? group_head : group_head + 1;
  const __nv_bfloat16 *gamma = group_head < 16    ? q_norm
                               : group_head == 16 ? k_norm
                               : group_head == 17 ? qi_norm
                                                  : ki_norm;
  __nv_bfloat16 *row = qkv + token * qkv_stride + head * kHeadDim;

  const float x0 = __bfloat162float(row[lane]);
  const float x1 = __bfloat162float(row[lane + 32]);
  const float x2 = __bfloat162float(row[lane + 64]);
  const float x3 = __bfloat162float(row[lane + 96]);
  float sum = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  sum = __shfl_sync(0xffffffffu, sum, 0);
  const float inv_rms = rsqrtf(sum / static_cast<float>(kHeadDim) + eps);
  const float n0 = x0 * inv_rms * (1.0f + __bfloat162float(gamma[lane]));
  const float n1 = x1 * inv_rms * (1.0f + __bfloat162float(gamma[lane + 32]));
  const float n2 = x2 * inv_rms * (1.0f + __bfloat162float(gamma[lane + 64]));
  const float n3 = x3 * inv_rms * (1.0f + __bfloat162float(gamma[lane + 96]));

  const int64_t position = static_cast<int64_t>(positions[token]);
  const float cosine = to_float(cos_sin[position * 64 + lane]);
  const float sine = to_float(cos_sin[position * 64 + lane + 32]);
  const __nv_bfloat16 y0 = __float2bfloat16_rn(n0 * cosine - n1 * sine);
  const __nv_bfloat16 y1 = __float2bfloat16_rn(n1 * cosine + n0 * sine);
  const __nv_bfloat16 y2 = __float2bfloat16_rn(n2);
  const __nv_bfloat16 y3 = __float2bfloat16_rn(n3);
  row[lane] = y0;
  row[lane + 32] = y1;
  row[lane + 64] = y2;
  row[lane + 96] = y3;

  uint8_t *fp8 = group_head < 16    ? q_out + token * 16 * kHeadDim + group_head * kHeadDim
                 : group_head == 17 ? qi_out + token * kHeadDim
                                    : nullptr;
  if (fp8 != nullptr) {
    fp8[lane] = __nv_fp8_e4m3(__bfloat162float(y0)).__x;
    fp8[lane + 32] = __nv_fp8_e4m3(__bfloat162float(y1)).__x;
    fp8[lane + 64] = __nv_fp8_e4m3(__bfloat162float(y2)).__x;
    fp8[lane + 96] = __nv_fp8_e4m3(__bfloat162float(y3)).__x;
  }
  if constexpr (kWriteCache) {
    __syncwarp();
    if (group_head == 16) {
      store_cache_branch(row, k_cache, k_scale, slot_mapping, token, lane, k_global_scale);
      store_cache_branch(qkv + token * qkv_stride + 17 * kHeadDim, v_cache, v_scale, slot_mapping,
                         token, lane, v_global_scale);
    } else if (group_head == 18) {
      store_cache_branch(row, ki_cache, ki_scale, slot_mapping, token, lane, ki_global_scale);
    }
  }
}

template <typename SlotT>
__global__ void cache_store_kernel(const __nv_bfloat16 *qkv, const SlotT *slot_mapping,
                                   uint8_t *k_cache, uint8_t *v_cache, uint8_t *ki_cache,
                                   uint8_t *k_scale, uint8_t *v_scale, uint8_t *ki_scale,
                                   int tokens, int64_t qkv_stride, float k_global_scale,
                                   float v_global_scale, float ki_global_scale) {
  const int lane = threadIdx.x & 31;
  const int branch = blockIdx.x % 3;
  const int token = blockIdx.x / 3;
  if (token >= tokens)
    return;
  const int head = branch == 0 ? 16 : branch == 1 ? 17 : 19;
  const __nv_bfloat16 *source = qkv + token * qkv_stride + head * kHeadDim;
  uint8_t *payload = branch == 0 ? k_cache : branch == 1 ? v_cache : ki_cache;
  uint8_t *scale = branch == 0 ? k_scale : branch == 1 ? v_scale : ki_scale;
  store_cache_branch(source, payload, scale, slot_mapping, token, lane,
                     branch == 2   ? ki_global_scale
                     : branch == 1 ? v_global_scale
                                   : k_global_scale);
}

void check_arguments(const at::Tensor &qkv, const at::Tensor &q_norm, const at::Tensor &k_norm,
                     const at::Tensor &qi_norm, const at::Tensor &ki_norm,
                     const at::Tensor &cos_sin, const at::Tensor &positions,
                     const at::Tensor &slot_mapping, const at::Tensor &q_out,
                     const at::Tensor &qi_out, const at::Tensor &k_cache, const at::Tensor &v_cache,
                     const at::Tensor &ki_cache, const at::Tensor &k_scale,
                     const at::Tensor &v_scale, const at::Tensor &ki_scale) {
  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 &&
                  qkv.size(1) == 2560 && qkv.is_contiguous(),
              "qkv must be contiguous CUDA BF16 [tokens, 2560]");
  const auto device = qkv.device();
  for (const auto &weight : {q_norm, k_norm, qi_norm, ki_norm}) {
    TORCH_CHECK(weight.device() == device && weight.scalar_type() == at::kBFloat16 &&
                    weight.sizes() == at::IntArrayRef{128} && weight.is_contiguous(),
                "norm weights must be contiguous BF16 [128]");
  }
  TORCH_CHECK(cos_sin.device() == device && cos_sin.dim() == 2 && cos_sin.size(1) == 64 &&
                  cos_sin.is_contiguous() &&
                  (cos_sin.scalar_type() == at::kFloat || cos_sin.scalar_type() == at::kBFloat16),
              "cos_sin must be contiguous FP32 or BF16 [max_position, 64]");
  TORCH_CHECK(positions.device() == device && positions.numel() == qkv.size(0) &&
                  positions.is_contiguous() &&
                  (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
              "positions must be contiguous int32/int64 [tokens]");
  TORCH_CHECK(
      slot_mapping.device() == device && slot_mapping.numel() == qkv.size(0) &&
          slot_mapping.is_contiguous() &&
          (slot_mapping.scalar_type() == at::kInt || slot_mapping.scalar_type() == at::kLong),
      "slot_mapping must be contiguous int32/int64 [tokens]");
  TORCH_CHECK(q_out.device() == device && q_out.scalar_type() == at::kFloat8_e4m3fn &&
                  q_out.dim() == 3 && q_out.size(0) == qkv.size(0) && q_out.size(1) == 16 &&
                  q_out.size(2) == 128 && q_out.is_contiguous(),
              "q_out must be E4M3 [tokens, 16, 128]");
  TORCH_CHECK(qi_out.device() == device && qi_out.scalar_type() == at::kFloat8_e4m3fn &&
                  qi_out.dim() == 2 && qi_out.size(0) == qkv.size(0) && qi_out.size(1) == 128 &&
                  qi_out.is_contiguous(),
              "qi_out must be E4M3 [tokens, 128]");
  TORCH_CHECK(k_cache.device() == device && v_cache.device() == device &&
                  ki_cache.device() == device && k_scale.device() == device &&
                  v_scale.device() == device && ki_scale.device() == device,
              "all cache tensors must be on the qkv device");
  TORCH_CHECK(k_cache.scalar_type() == at::kByte && v_cache.scalar_type() == at::kByte &&
                  ki_cache.scalar_type() == at::kByte && k_scale.element_size() == 1 &&
                  v_scale.element_size() == 1 && ki_scale.element_size() == 1,
              "cache payloads must be uint8 and scale elements must be one byte");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && ki_cache.is_contiguous() &&
                  k_scale.is_contiguous() && v_scale.is_contiguous() && ki_scale.is_contiguous(),
              "cache tensors must be contiguous");
  TORCH_CHECK(k_cache.numel() == v_cache.numel() && k_cache.numel() == ki_cache.numel() &&
                  k_scale.numel() == v_scale.numel() && k_scale.numel() == ki_scale.numel() &&
                  k_cache.numel() / 8 == k_scale.numel(),
              "K/V/KI cache data and scale capacities must agree");
}

template <typename PosT, typename SlotT, typename CosT>
void launch_postprocess(at::Tensor qkv, at::Tensor q_norm, at::Tensor k_norm, at::Tensor qi_norm,
                        at::Tensor ki_norm, at::Tensor cos_sin, at::Tensor positions,
                        at::Tensor slot_mapping, at::Tensor q_out, at::Tensor qi_out,
                        at::Tensor k_cache, at::Tensor v_cache, at::Tensor ki_cache,
                        at::Tensor k_scale, at::Tensor v_scale, at::Tensor ki_scale, float eps,
                        float k_global_scale, float v_global_scale, float ki_global_scale,
                        bool write_cache) {
  const int jobs = static_cast<int>(qkv.size(0)) * kNormJobsPerToken;
  const dim3 grid((jobs + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (write_cache) {
    postprocess_kernel<PosT, SlotT, CosT, true><<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(q_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(k_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(qi_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(ki_norm.data_ptr()),
        reinterpret_cast<const CosT *>(cos_sin.data_ptr()),
        reinterpret_cast<const PosT *>(positions.data_ptr()),
        reinterpret_cast<const SlotT *>(slot_mapping.data_ptr()),
        reinterpret_cast<uint8_t *>(q_out.data_ptr()),
        reinterpret_cast<uint8_t *>(qi_out.data_ptr()),
        reinterpret_cast<uint8_t *>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(v_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(k_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(v_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_scale.data_ptr()), static_cast<int>(qkv.size(0)),
        qkv.stride(0), eps, k_global_scale, v_global_scale, ki_global_scale);
  } else {
    postprocess_kernel<PosT, SlotT, CosT, false><<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(q_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(k_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(qi_norm.data_ptr()),
        reinterpret_cast<const __nv_bfloat16 *>(ki_norm.data_ptr()),
        reinterpret_cast<const CosT *>(cos_sin.data_ptr()),
        reinterpret_cast<const PosT *>(positions.data_ptr()),
        reinterpret_cast<const SlotT *>(slot_mapping.data_ptr()),
        reinterpret_cast<uint8_t *>(q_out.data_ptr()),
        reinterpret_cast<uint8_t *>(qi_out.data_ptr()),
        reinterpret_cast<uint8_t *>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(v_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(k_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(v_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_scale.data_ptr()), static_cast<int>(qkv.size(0)),
        qkv.stride(0), eps, k_global_scale, v_global_scale, ki_global_scale);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void postprocess(at::Tensor qkv, at::Tensor q_norm, at::Tensor k_norm, at::Tensor qi_norm,
                 at::Tensor ki_norm, at::Tensor cos_sin, at::Tensor positions,
                 at::Tensor slot_mapping, at::Tensor q_out, at::Tensor qi_out, at::Tensor k_cache,
                 at::Tensor v_cache, at::Tensor ki_cache, at::Tensor k_scale, at::Tensor v_scale,
                 at::Tensor ki_scale, double eps, double k_global_scale, double v_global_scale,
                 double ki_global_scale, bool write_cache) {
  check_arguments(qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out,
                  qi_out, k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale);
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0 && std::isfinite(k_global_scale) &&
                  k_global_scale > 0.0 && std::isfinite(v_global_scale) && v_global_scale > 0.0 &&
                  std::isfinite(ki_global_scale) && ki_global_scale > 0.0,
              "eps and global scales must be finite and positive");
  if (positions.scalar_type() == at::kInt) {
    if (slot_mapping.scalar_type() == at::kInt) {
      if (cos_sin.scalar_type() == at::kFloat) {
        launch_postprocess<int32_t, int32_t, float>(
            qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
            k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
            static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
            static_cast<float>(ki_global_scale), write_cache);
      } else {
        launch_postprocess<int32_t, int32_t, __nv_bfloat16>(
            qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
            k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
            static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
            static_cast<float>(ki_global_scale), write_cache);
      }
    } else if (cos_sin.scalar_type() == at::kFloat) {
      launch_postprocess<int32_t, int64_t, float>(
          qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
          k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
          static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
          static_cast<float>(ki_global_scale), write_cache);
    } else {
      launch_postprocess<int32_t, int64_t, __nv_bfloat16>(
          qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
          k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
          static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
          static_cast<float>(ki_global_scale), write_cache);
    }
  } else {
    if (slot_mapping.scalar_type() == at::kInt) {
      if (cos_sin.scalar_type() == at::kFloat) {
        launch_postprocess<int64_t, int32_t, float>(
            qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
            k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
            static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
            static_cast<float>(ki_global_scale), write_cache);
      } else {
        launch_postprocess<int64_t, int32_t, __nv_bfloat16>(
            qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
            k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
            static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
            static_cast<float>(ki_global_scale), write_cache);
      }
    } else if (cos_sin.scalar_type() == at::kFloat) {
      launch_postprocess<int64_t, int64_t, float>(
          qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
          k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
          static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
          static_cast<float>(ki_global_scale), write_cache);
    } else {
      launch_postprocess<int64_t, int64_t, __nv_bfloat16>(
          qkv, q_norm, k_norm, qi_norm, ki_norm, cos_sin, positions, slot_mapping, q_out, qi_out,
          k_cache, v_cache, ki_cache, k_scale, v_scale, ki_scale, static_cast<float>(eps),
          static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
          static_cast<float>(ki_global_scale), write_cache);
    }
  }
}

void cache_store(at::Tensor qkv, at::Tensor slot_mapping, at::Tensor k_cache, at::Tensor v_cache,
                 at::Tensor ki_cache, at::Tensor k_scale, at::Tensor v_scale, at::Tensor ki_scale,
                 double k_global_scale, double v_global_scale, double ki_global_scale) {
  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 &&
                  qkv.size(1) == 2560 && qkv.is_contiguous(),
              "qkv must be contiguous CUDA BF16 [tokens, 2560]");
  TORCH_CHECK(
      slot_mapping.is_cuda() && slot_mapping.numel() == qkv.size(0) &&
          (slot_mapping.scalar_type() == at::kInt || slot_mapping.scalar_type() == at::kLong),
      "slot_mapping must be int32/int64 [tokens]");
  TORCH_CHECK(k_cache.device() == qkv.device() && v_cache.device() == qkv.device() &&
                  ki_cache.device() == qkv.device() && k_scale.device() == qkv.device() &&
                  v_scale.device() == qkv.device() && ki_scale.device() == qkv.device(),
              "cache tensors must use the qkv device");
  TORCH_CHECK(std::isfinite(k_global_scale) && k_global_scale > 0.0 &&
                  std::isfinite(v_global_scale) && v_global_scale > 0.0 &&
                  std::isfinite(ki_global_scale) && ki_global_scale > 0.0,
              "global scales must be finite and positive");
  const dim3 grid(static_cast<unsigned>(qkv.size(0) * 3));
  const auto stream = at::cuda::getCurrentCUDAStream().stream();
  if (slot_mapping.scalar_type() == at::kInt) {
    cache_store_kernel<int32_t><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
        reinterpret_cast<const int32_t *>(slot_mapping.data_ptr()),
        reinterpret_cast<uint8_t *>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(v_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(k_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(v_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_scale.data_ptr()), static_cast<int>(qkv.size(0)),
        qkv.stride(0), static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
        static_cast<float>(ki_global_scale));
  } else {
    cache_store_kernel<int64_t><<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(qkv.data_ptr()),
        reinterpret_cast<const int64_t *>(slot_mapping.data_ptr()),
        reinterpret_cast<uint8_t *>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(v_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_cache.data_ptr()),
        reinterpret_cast<uint8_t *>(k_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(v_scale.data_ptr()),
        reinterpret_cast<uint8_t *>(ki_scale.data_ptr()), static_cast<int>(qkv.size(0)),
        qkv.stride(0), static_cast<float>(k_global_scale), static_cast<float>(v_global_scale),
        static_cast<float>(ki_global_scale));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace m3_attention_postprocess

namespace m3_attention_postprocess {
void residual_postnorm(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("postprocess", &m3_attention_postprocess::postprocess);
  module.def("cache_store", &m3_attention_postprocess::cache_store);
  module.def("residual_postnorm", &m3_attention_postprocess::residual_postnorm);
}
