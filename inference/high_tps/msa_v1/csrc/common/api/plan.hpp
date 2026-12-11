#pragma once

#include <torch/torch.h>

#include <optional>
#include <vector>

namespace mega_atten::m3_decode {

// Device copy of one decode call's KV lengths plus the host copy the backends validate against.
// output_projection_barrier is the handoff state of the deprecated MegaAttention kernel.
struct PlanInfo {
  at::Tensor kv_segment_lens;
  at::Tensor output_projection_barrier;
  int kv_block_num = 0;
  std::vector<int32_t> kv_lens_cpu;

  bool is_valid() const { return kv_segment_lens.defined(); }
};

PlanInfo m3_decode_plan(at::Tensor qo_segment_lens, at::Tensor kv_segment_lens, int64_t topk = 16,
                        std::optional<int> device = std::nullopt);

} // namespace mega_atten::m3_decode
