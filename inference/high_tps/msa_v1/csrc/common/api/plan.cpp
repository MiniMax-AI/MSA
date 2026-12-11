#include "common/api/plan.hpp"

#include <ATen/cuda/CUDAContext.h>

#include "common/kernel/include/m3_decode_output_projection_handoff.hpp"

namespace mega_atten::m3_decode {

static std::vector<int32_t> tensor_to_vec_i32(const at::Tensor &t) {
  auto cpu = t.cpu().contiguous().to(torch::kInt32);
  auto ptr = cpu.data_ptr<int32_t>();
  return std::vector<int32_t>(ptr, ptr + cpu.numel());
}

PlanInfo m3_decode_plan(at::Tensor qo_segment_lens, at::Tensor kv_segment_lens, int64_t topk,
                        std::optional<int> device_opt) {
  TORCH_CHECK(topk == 16,
              "m3_decode_megakernel plan requires sparse attention topK=16; got topK=", topk);
  TORCH_CHECK(qo_segment_lens.dim() == 1 && qo_segment_lens.numel() == 1 &&
                  kv_segment_lens.dim() == 1 && kv_segment_lens.numel() == 1,
              "m3_decode_megakernel requires one batch entry");
  std::vector<int32_t> const qo_lens = tensor_to_vec_i32(qo_segment_lens);
  std::vector<int32_t> const kv_lens = tensor_to_vec_i32(kv_segment_lens);
  TORCH_CHECK(qo_lens[0] == 8, "m3_decode_megakernel requires q_len=8; got q_len=", qo_lens[0]);
  TORCH_CHECK(kv_lens[0] >= 8, "m3_decode_megakernel requires kv_len>=8; got kv_len=", kv_lens[0]);

  int const device = device_opt.value_or(at::cuda::current_device());
  PlanInfo info;
  info.kv_segment_lens = kv_segment_lens.to(at::Device(at::kCUDA, device), at::kInt,
                                            /*non_blocking=*/false, /*copy=*/true);
  info.output_projection_barrier =
      torch::zeros({mega_atten::m3_decode::output_projection::kHandoffStateWords32},
                   torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device));
  info.kv_block_num = static_cast<int>(topk);
  info.kv_lens_cpu = kv_lens;
  return info;
}

} // namespace mega_atten::m3_decode
