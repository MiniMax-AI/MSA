#pragma once
// NORM task geometry and the task's input loads (ia_tp7m_norm.cuh), separate so that the kernel
// entry (ia_tp7m_body.cuh) can issue a CTA's first NORM task loads at the entry (before the request
// table read when the task exists in every call of the instance, a token below kNMin; else right
// after it): the row loads then overlap the entry's slot bookkeeping, barrier initialization and
// TMEM allocation. Without a predecessor MoE only (the packet rows are self-validating records and
// the residual rows follow the MoE's NORM stamp, both read in the task).
#include "ia_m3_abi.h"
#include "ia_tp7m_policy.h"

namespace m3ia {
namespace tp7m {
namespace norm {

constexpr int kThreads = kBlock;                                    // the whole CTA
constexpr int kRowRecords = kH / 8;                                 // 16-B records of a row (896)
constexpr int kRecIters = (kRowRecords + kThreads - 1) / kThreads;  // 3
constexpr int kRowGroups = kH / 32;                                 // K32 groups of a row (224)
constexpr int kSliceGroups = kRowGroups / tp7m_policy::kNormSlices; // 112
constexpr int kSliceRecords =
    kRowRecords / tp7m_policy::kNormSlices; // 448: residual_out records of a slice
constexpr int kGroupLanes =
    2; // lanes per K32 group (16 columns each: the slice's 112 groups in one round)
constexpr int kGroupCols = 32 / kGroupLanes; // 16
constexpr int kGammaVecs = kGroupCols / 8;   // 16-B gamma vectors of a lane (2)
constexpr int kGroupsPerRound = (kThreads / 32) * (32 / kGroupLanes);                // 192
constexpr int kGroupRounds = (kSliceGroups + kGroupsPerRound - 1) / kGroupsPerRound; // 1
static_assert(kGroupRounds == 1 && kGroupCols == 16,
              "the slice's K32 groups in one round, 16 columns per lane");

// A task's inputs in registers: the thread's gamma columns of the slice, its records of the
// residual row and of x.
struct Loads {
  uint4 gg[kGroupRounds][kGammaVecs];
  uint4 rr[kRecIters], xr[kRecIters];
};

// The CTA's first task index (2 tok + slice) of a call of n_tokens tokens, -1: none.
__device__ __forceinline__ int first_task(int cta, int n_tokens) {
  const int k = tp7m_policy::norm_position(cta); // the NORM placement (ia_tp7m_policy.h)
  return k < tp7m_policy::kNormSlices * n_tokens ? k : -1;
}

// Every thread of the CTA: the loads of task (tok, slice); x == nullptr: the x records are left
// zero (staged later from the predecessor MoE's packets).
__device__ __forceinline__ void issue_loads(const __nv_bfloat16 *x, const __nv_bfloat16 *residual,
                                            const __nv_bfloat16 *gamma, int tok, int slice, int tid,
                                            Loads &ld) {
  const size_t row = size_t(tok) * kH;
  const int lane = tid & 31, warp = tid >> 5, q = kGroupCols * (lane & (kGroupLanes - 1));
  const int g0 = slice * kSliceGroups;
#pragma unroll
  for (int it = 0; it < kGroupRounds; ++it) {
    const int g = it * kGroupsPerRound + (32 / kGroupLanes) * warp + lane / kGroupLanes;
#pragma unroll
    for (int v = 0; v < kGammaVecs; ++v)
      ld.gg[it][v] = g < kSliceGroups
                         ? __ldg(reinterpret_cast<const uint4 *>(gamma + 32 * (g0 + g) + q + 8 * v))
                         : make_uint4(0u, 0u, 0u, 0u);
  }
  // records tid + 384 i of iterations whose whole range lies below kRowRecords (i = 0, 1) are
  // loaded without the bound test and the zero initialization (one test for the last iteration: the
  // same loads and values)
#pragma unroll
  for (int i = 0; i < kRecIters; ++i) {
    const int m = tid + i * kThreads;
    const bool whole = (i + 1) * kThreads <= kRowRecords;
    if (!whole) {
      ld.rr[i] = make_uint4(0u, 0u, 0u, 0u);
      ld.xr[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (whole || m < kRowRecords) {
      ld.rr[i] = __ldcg(reinterpret_cast<const uint4 *>(residual + row) + m);
      if (x != nullptr)
        ld.xr[i] = __ldcg(reinterpret_cast<const uint4 *>(x + row) + m);
      else
        ld.xr[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

} // namespace norm
} // namespace tp7m
} // namespace m3ia
