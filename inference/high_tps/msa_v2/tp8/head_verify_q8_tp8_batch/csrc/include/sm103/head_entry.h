#pragma once
// The C entry points of the head between the binding (csrc/api/head_verify_api.cpp) and the units
// that define them (csrc/src/head_gemm_kernel.cu, csrc/src/head_gemm_pack.cu). The binding and the
// defining units include this header, so a definition that differs from its declaration does not
// compile.
#include <cstddef>
#include <cuda_runtime.h>

#include "m3_abi.h"

extern "C" {
// 0 = ready, -2 = the device, the shared memory attribute or an occupancy query failed, -4 = the
// kGrid GEMM CTAs cannot be co-resident; the caller's current device is unchanged.
int m3_head_init(int device);
// One call's three-kernel chain on `stream`: a cudaError_t value.
int m3_launch_head(const m3::HeadArgs *args, cudaStream_t stream);
// The packed weight blocks (kV16 x kH x 2 bytes) and the split-K partial scratch (HeadArgs::carry).
size_t m3_head_pages_bytes();
size_t m3_head_carry_bytes();
// w: BF16 [kV16][kH] row-major; out: the weight blocks, m3_head_pages_bytes() in total. A
// cudaError_t value.
int m3_head_pack_pages(const void *w, void *out, cudaStream_t stream);
}
