#pragma once

#include "deprecated/attention_mega_v0/kernel/include/sm100_m3_decode_tma_descriptors.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_tma_common.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_tma_descriptors.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_tma_descriptors.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
cudaError_t M3DecodeMegaKernelParamsBuilder<Traits>::build(const M3DecodeMegaKernelParams &src,
                                                           Sm100M3DecodeKernelParams<Traits> &dst) {
  copy_common_params(src, dst);
  build_attention_projection_params(src, dst);
  cudaError_t status = build_attention_descs(src, dst);
  if (status != cudaSuccess) {
    return status;
  }
  return build_moe_descs(src, dst);
}

} // namespace cutlass::m3_decode::collective
