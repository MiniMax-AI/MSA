#pragma once
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"

namespace mega_dense_mlp_b2::kernels {
cudaError_t encode_maps(Args const &a, Maps *maps);
cudaError_t configure_kernel(int device, int *resident_ctas);
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream);
} // namespace mega_dense_mlp_b2::kernels
