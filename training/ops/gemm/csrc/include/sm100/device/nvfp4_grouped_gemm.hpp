#pragma once

// Host launch interface of the die-aware NVFP4 grouped (routed-expert) forward GEMM.

#include <cuda_runtime_api.h>

#include <cstdint>

#include "sm100/common/config.hpp"

namespace minimax::training::ops::gemm::sm100 {

struct Nvfp4GroupedLimits {
  int n_sms;
  int max_clusters;
};

// One NVFP4 operand of an expert: `rows` rows of K / 2 bytes (two E2M1 codes per byte, low nibble =
// even element) at `data` with row stride `ld` bytes; its compact row-major E4M3 scales (`scale`,
// row stride `scale_ld` bytes, K / 16 per row, 16-byte aligned rows); `amax`: device fp32
// per-tensor amax; `swizzled`: device buffer of the converted scales.
struct Nvfp4Operand {
  void const *data;
  int64_t rows;
  int64_t ld;
  void const *scale;
  int64_t scale_ld;
  float const *amax;
  void *swizzled;
};

// One expert: out rows [rows of a] at `out` (BF16, row stride out_ld elements) = alpha * a @ b^T;
// m_base is the expert's first M tile in the plan. An expert without rows (a.rows == 0) owns no M
// tile.
struct Nvfp4Expert {
  Nvfp4Operand a;
  Nvfp4Operand b;
  void *out;
  int64_t out_ld;
  int32_t m_base;
};

struct Nvfp4GroupedArgs {
  int count;
  Nvfp4Expert experts[kGroupMax];
  int64_t n;
  int64_t k;
  bool wide; // K = 96 MMAs and wide units (SM103); false: K = 64 MMAs
  int32_t const *sm_table;
  int32_t const *meta;
  int32_t const *m_owner;
  int32_t *ws;
  uint64_t *flags; // swizzle flags: one per 128-row block of the converted scales, zero before the
                   // first launch
  int sms_die1;
  int clusters;
  bool programmatic; // launch as a programmatic dependent of the preceding kernel on the stream
};

// Bytes of the converted scales of one operand (rows of the weight in the wide-unit layout when
// `wide_weight`).
int64_t nvfp4_swizzled_scale_bytes(int64_t rows, int64_t k, bool wide_weight);
// 128-row blocks of the converted scales of one operand (the swizzle flags it needs).
int64_t nvfp4_scale_row_blocks(int64_t rows, bool wide_weight);

Nvfp4GroupedLimits nvfp4_grouped_gemm_init();

void launch_nvfp4_grouped_gemm(Nvfp4GroupedArgs const &args, cudaStream_t stream);

} // namespace minimax::training::ops::gemm::sm100
