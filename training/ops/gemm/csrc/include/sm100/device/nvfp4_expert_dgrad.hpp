#pragma once

// Host launch interface of the die-aware NVFP4 expert dgrad: dX_e = dY_e @ dequant(W_e) for a group
// of experts.

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

#include "sm100/common/config.hpp"
#include "sm100/common/host_utils.hpp"

namespace minimax::training::ops::gemm::sm100 {

struct Nvfp4ExpertDgradLimits {
  int n_sms;
  int max_clusters; // resident clusters of the grouped kernel variants
  int l2_bytes;
};

// The row-wise NVFP4 storage of one expert weight [n_out, k_in]: packed E2M1 codes (row stride
// packed_ld bytes), E4M3 scales per 16 elements of a row (row stride scales_ld bytes), fp32 amax
// (one value, or one per row with row_scaled), and the largest E4M3 scale of the recipe (448 or
// 256).
struct Nvfp4WeightView {
  void const *packed;
  int64_t packed_ld;
  void const *scales;
  int64_t scales_ld;
  float const *amax;
  bool row_scaled;
  int e4m3_max;
};

// One launch group: count experts of shared n_out / k_in, expert e with dY rows dy[e] [rows_e,
// n_out] and output rows out[e] [rows_e, k_in]. wq: the BF16 workspace of count * n_out * k_in
// elements (16-byte aligned) that receives the dequantized weights. m_owner: device int32 expert of
// every M tile of the group (the experts' 256-row tiles back to back).
//   Die split (slot_die != nullptr): wq is cut into slots of 64 weight rows x one N half;
//   slot_die[s] is the die that holds slot s (2 * count * n_out / 64 slots). The plan header is
//   built here from max_clusters, n_sms, l2_bytes. M split (slot_die == nullptr): meta / scratch /
//   clusters are the host plan of the group.
struct Nvfp4ExpertDgradArgs {
  int count;
  Nvfp4WeightView weights[kGroupMax];
  MatrixView dy[kGroupMax];
  MatrixView out[kGroupMax];
  int64_t n_out;
  int64_t k_in;
  __nv_bfloat16 *wq;
  int32_t const *sm_table;
  int32_t *ws;
  int sms_die1;
  int32_t const *m_owner;
  int8_t const *slot_die;
  int max_clusters;
  int n_sms;
  int l2_bytes;
  int32_t const *meta;
  int32_t *scratch;
  int clusters;
};

Nvfp4ExpertDgradLimits nvfp4_expert_dgrad_init();

// Enqueues the dequantization and the grouped GEMM on `stream`. Returns false (nothing enqueued)
// when a die-split call has a plan the kernel cannot take (too many items); the caller then runs
// the M-split launch.
bool launch_nvfp4_expert_dgrad(Nvfp4ExpertDgradArgs const &args, cudaStream_t stream);

} // namespace minimax::training::ops::gemm::sm100
