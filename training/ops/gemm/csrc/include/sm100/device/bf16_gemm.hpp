#pragma once

// Host launch interface of the BF16 die-aware GEMM (dgrad and wgrad of a linear layer).

#include <cuda_runtime_api.h>

#include <cstdint>

#include "sm100/common/host_utils.hpp"

namespace minimax::training::ops::gemm::sm100 {

// Limits of the current device for the BF16 kernel variants.
struct Bf16GemmLimits {
  int n_sms;
  int max_clusters; // resident 2-CTA clusters (cluster occupancy of the kernel variants)
  int l2_bytes;
};

// Arguments of one launch. The operands, in GEMM terms C[M, N] = A[M, K] x B[K, N]:
//        dgrad (kind 0)                         wgrad (kind 1)
//   a    dY  [T, N_out]     BF16                dY        [T, N_out]     BF16
//   b    W   [N_out, K_in]  BF16                x         [T, K_in]      BF16
//   c    dX  [T, K_in]      BF16, overwritten   main_grad [N_out, K_in]  fp32, added to
// sm_table: int32[kSmTableInts] SM-id -> die table; meta: int32[kMetaInts] plan; ws:
// int32[kWorkspaceInts] self-resetting claim counters; scratch: the K-split cell buffer of a dgrad
// plan with kMetaKPartTail, nullptr otherwise. clusters: grid size; the plans use cluster launch
// control (one cluster per item plus the resident clusters).
struct Bf16GemmArgs {
  int kind;
  MatrixView a;
  MatrixView b;
  MatrixView c;
  int32_t const *sm_table;
  int32_t const *meta;        // device plan, or nullptr with an inline plan
  int32_t const *inline_meta; // host plan copied into the launch parameters (meta == nullptr)
  int inline_count;           // entries of inline_meta (<= kInlineMetaInts)
  int32_t *ws;
  int32_t *scratch;
  int sms_die1;
  int clusters;
};

// Entries of a plan that fit the launch parameters of the dense kernel (kInlineMetaInts).
int bf16_inline_meta_capacity();

// Raises the dynamic shared-memory limit of every kernel variant on the current device and returns
// its limits.
Bf16GemmLimits bf16_gemm_init();

// Encodes the tensor maps of one call and enqueues the kernel on `stream`; throws
// std::runtime_error on a tensor-map or launch failure.
void launch_bf16_gemm(Bf16GemmArgs const &args, cudaStream_t stream);

} // namespace minimax::training::ops::gemm::sm100
