#pragma once
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"

namespace moe_b17_32::kernels {
// Encode every tensor map of one plan; fails if any descriptor is invalid.
cudaError_t encode_maps(Args const &args, Maps *maps);
// Set the kernels' dynamic shared memory and report how many route-kernel CTAs can be
// co-resident on the device (zero without cooperative launch support).
cudaError_t configure_kernel(int device, int *resident_ctas);
// Enqueue the complete MoE on the stream: route, FC1, FC2 and combine kernels.
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream);
} // namespace moe_b17_32::kernels
