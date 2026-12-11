#pragma once

#include "deprecated/common/kernel/include/m3_decode_sm100_params.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_megakernel.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_traits.hpp"
#include "cutlass/cutlass.h"
#include "deprecated/layer_tp4_mega/kernel/include/sm100_m3_decode_mainloop.hpp"
#include "deprecated/layer_tp4_mega/kernel/include/sm100_m3_decode_tma_descriptors.hpp"
namespace mega_atten::m3_decode {
using namespace cutlass::m3_decode::collective;
template <bool RouterGammaPrepacked = true, int IndexerTopKItemsPerThread = 0,
          bool WaveBalancedIndexerPages = false, bool MaskPaddedMoeRoutes = false>
struct M3DecodeRunner {
  using Traits =
      Sm100M3DecodeTraits<RouterGammaPrepacked, IndexerTopKItemsPerThread, WaveBalancedIndexerPages,
                          Sm100M3DecodeKernelPath::kMonolithic, 8, MaskPaddedMoeRoutes>;
  using Kernel = cutlass::m3_decode::kernel::Sm100M3DecodeMegaKernel<Traits>;

  static cudaError_t run(M3DecodeMegaKernelParams const &params) {
    if (!Kernel::can_implement(params)) {
      return cudaErrorNotSupported;
    }
    typename Kernel::Params kernel_params;
    cudaError_t const status = Kernel::initialize_params(params, kernel_params);
    if (status != cudaSuccess) {
      return status;
    }
    return Kernel::run(kernel_params, params.stream);
  }
};

template <bool RouterGammaPrepacked = true, int IndexerTopKItemsPerThread = 0,
          bool WaveBalancedIndexerPages = false, bool MaskPaddedMoeRoutes = false>
cudaError_t run_m3_decode_megakernel(M3DecodeMegaKernelParams const &params) {
  return M3DecodeRunner<RouterGammaPrepacked, IndexerTopKItemsPerThread, WaveBalancedIndexerPages,
                        MaskPaddedMoeRoutes>::run(params);
}

} // namespace mega_atten::m3_decode
