#pragma once

// Host launch interface of the die-aware MXFP8 forward GEMM.

#include <cuda_runtime_api.h>

#include <cstdint>

namespace minimax::training::ops::gemm::sm100 {

struct Mxfp8GemmLimits {
  int n_sms;
  int max_clusters;
};

// One block-scaled operand: `rows` rows of K bytes (E4M3) at `data` with row stride `ld` bytes, its
// compact row-major E8M0 scales (`scale`, row stride `scale_ld` bytes, K / 32 per row) and the
// device buffer that receives the GEMM-swizzled copy of the scales (`swizzled`, round_up(rows, 128)
// * round_up(K / 32, 4) bytes, 16-byte aligned).
struct Mxfp8Operand {
  void const *data;
  int64_t rows;
  int64_t ld;
  void const *scale;
  int64_t scale_ld;
  void *swizzled;
};

// out[M, N] = A[M, K] x B[N, K]^T: a = activation, b = weight, out BF16 with row stride out_ld
// elements.
struct Mxfp8GemmArgs {
  Mxfp8Operand a;
  Mxfp8Operand b;
  void *out;
  int64_t out_ld;
  int64_t k;
  int32_t const *sm_table;
  int32_t const *meta;
  int32_t *ws;
  int sms_die1;
  int clusters;
};

Mxfp8GemmLimits mxfp8_gemm_init();

// Enqueues the scale swizzle of both operands and the GEMM (a programmatic dependent of the
// swizzle) on `stream`.
void launch_mxfp8_gemm(Mxfp8GemmArgs const &args, cudaStream_t stream);

} // namespace minimax::training::ops::gemm::sm100
