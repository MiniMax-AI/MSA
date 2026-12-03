#pragma once
// Owner role of the rank-0 multi-request index kernel (the receive calls): the layer's X rows of
// rank0. The attention output has no rank-0 slice in this instance's owner geometry (ia_m3_abi.h
// AttnOwners: the attention ranks 1..7 own its rows and all-gather them to every rank, rank0's MoE
// reads them like any other rank's), so the role is one table of 2 N warp tasks per call:
//   task i < 2 N   residual half row (token i / 2, half i % 2): x + residual in BF16 into
//                  attn_residual_out (as store_residual_slice of the single-request stack,
//                  ia_moe_q8_tp7/csrc/src/indexer_kernel.cu); x from the predecessor MoE's
//                  all-gather packets behind the token's NORM stamp (moe_packet_input.cuh) or,
//                  without a predecessor, from the x rows; then one red.release per X-ready
//                  replica line (IA set B, lines 64..67; 2 N arrivals per call), rank0's MoE's
//                  residual gate.
// Owner-done: every task adds to the owner ticket (2 N per call); the last sets stamp_owner =
// epoch.
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "moe_packet_input.cuh"

namespace m3idxb {
namespace owner {

static_assert(m3ia::moe_input::kHeaderGenerationReader, "the multi-request packet reader");
static_assert(m3ia::AttnOwners<m3ia::attn_owner_count(m3batch::seg::kThisSegment)>::kFirst == 1 &&
                  kResidHalves == 2,
              "the attention ranks own the attention output: rank0 only stores its X rows");

struct OwnerArgs {
  uint8_t *ia_main;              // rank0's main IA arena: the X-ready lines of set B
  const uint8_t *moe_ag;         // the predecessor MoE's arena (packets, NORM stamps); nullptr
  const __nv_bfloat16 *x;        // without a predecessor: the hidden rows [N][kH]
  const __nv_bfloat16 *residual; // the residual rows [N][kH]
  __nv_bfloat16 *residual_out;   // attn_residual_out [N][kH]
  uint32_t *ticket_owner;        // owner tasks of the call, reset by the last
  uint32_t *stamp_owner;         // = epoch once every owner task of the call is done
  uint32_t input_epoch;          // the predecessor MoE's epoch (its packets and stamps)
  uint32_t epoch;                // the call's epoch (stamp value)
};

constexpr unsigned kFull = 0xffffffffu;
// The owner warp pair's named barrier (producer warps 2 and 3 of a residual CTA, 64 threads):
// 0 .. 7 the kernel's, 8 kBarKStamp, 9 kBarProjTicket, 10 / 11 the SCORE mailbox's, 12 the early
// QKFIN rehearsal's (kBarQkfinEarly, indexer_batch_body.cuh).
constexpr int kBarOwnerPair = 13;
// The residual CTAs of a compute call: logical CTAs kResidCta0 .. kResidCta0 + 2 N - 1, PROJ CTAs
// without a NORM token (the token CTAs are logical CTAs 0 .. kSegTokens, norm::token_cta_of).
constexpr int kResidCta0 = kTokensPerRequest * SegRange::kBMax + 1;
static_assert(kResidCta0 + 2 * kTokensPerRequest * SegRange::kBMax <=
                  proj_units(policy::kProjSplits),
              "every residual half of the segment's calls has a PROJ CTA without a token");
constexpr int kOwnerWarps = 3; // producer warps 1..3 of a CTA

__host__ __device__ constexpr int resid_tasks(int n_tokens) { return kResidHalves * n_tokens; }
__host__ __device__ constexpr uint32_t owner_arrivals(int n_tokens) {
  return uint32_t(resid_tasks(n_tokens));
}
static_assert(resid_tasks(kTokensPerRequest * SegRange::kBMax) <= kOwnerWarps * kGrid,
              "a receive-only call places every residual half statically (no claims)");

__device__ __forceinline__ uint32_t *x_ready_word(uint8_t *ia_main, int B, int r) {
  return reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::counter_set_off(B) +
                                      size_t(m3ia::x_ready_line(r)) * m3ia::arena::kCounterLine);
}

__device__ __forceinline__ void owner_arrive(const OwnerArgs &a, int n_tokens, uint32_t count) {
  const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_owner, count);
  if (old + count == owner_arrivals(n_tokens)) {
    m3idx::fence_acquire_gpu();
    m3idx::st_relaxed_gpu(a.ticket_owner, 0u);
    m3idx::st_release_gpu(a.stamp_owner, a.epoch);
  }
}

// One warp: the eight-lane groups of kN pages of token `token`'s hidden row (the 8 lanes 8 g .. 8 g
// + 7 read the 8 data records of page[k], lane l record l % 8, and share one header load; every
// group of the warp is active): hidden8_group's loads, checks and decode, page by page, except that
// every data record and header of the kN pages is loaded before the first page is checked, so the
// kN pages cost one memory round trip instead of one each (hidden8_group's loop waits for its own
// loads before it returns). A page whose header shows another generation or whose record does not
// match its header is re-read exactly as in hidden8_group.
template <int kN>
__device__ __forceinline__ void hidden8_groups(const uint8_t *arena, uint32_t expected, int token,
                                               const int (&page)[kN], uint4 (&out)[kN]) {
  namespace mi = m3ia::moe_input;
  const int lane = int(threadIdx.x & 31u), rec = lane & 7, leader = lane & ~7;
  uint64_t lo[kN], hi[kN], hlo[kN], hhi[kN];
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    mi::detail::ld_rec(arena + mi::packet_record_off(expected, token, page[k], rec), lo[k], hi[k]);
    hlo[k] = 0u;
    hhi[k] = 0u;
    if (rec == 0)
      mi::detail::ld_rec(arena + mi::packet_record_off(expected, token, page[k], mi::kPageRecords),
                         hlo[k], hhi[k]);
  }
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    bool pending = true;
    while (__any_sync(kFull, pending)) {
      const uint64_t gh = __shfl_sync(kFull, hhi[k], leader);
      const uint64_t gl = __shfl_sync(kFull, hlo[k], leader);
      if (pending) {
        if (!mi::detail::header_is(gh, expected)) {
          if (rec == 0)
            mi::detail::ld_rec(
                arena + mi::packet_record_off(expected, token, page[k], mi::kPageRecords), hlo[k],
                hhi[k]);
        } else if (!mi::detail::record_is(hi[k], gl)) {
          mi::detail::ld_rec(arena + mi::packet_record_off(expected, token, page[k], rec), lo[k],
                             hi[k]);
        } else {
          pending = false;
        }
      }
    }
    const uint64_t gl = __shfl_sync(kFull, hlo[k], leader);
    out[k] = mi::detail::decode(lo[k], hi[k], gl, rec);
  }
}
// One warp: the steps [it_lo, it_hi) of half `half` of token tok's X row (14 steps of four
// eight-lane groups; residual_half runs all of them, a paired residual task one batch per warp).
constexpr int kResidSteps = kH / 2 / m3ia::moe_input::kPageRows / 4; // 14
constexpr int kResidBatch = 7;
static_assert(kResidSteps % kResidBatch == 0 && kResidSteps == 2 * kResidBatch,
              "two batches of steps per residual half");
__device__ __forceinline__ void residual_steps(const OwnerArgs &a, int tok, int half, int it_lo,
                                               int it_hi, int lane) {
  constexpr int kHalfPages = kH / 2 / m3ia::moe_input::kPageRows; // 56 pages of 64 columns
  static_assert(kHalfPages % 4 == 0, "four eight-lane groups per step");
  // every lane that reads the token's rows (packets, residual) acquires its NORM stamp itself (the
  // lanes poll the same word in one request): no read depends on another lane's acquire
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  const size_t row = size_t(tok) * kH;
  // the half row in batches of kBatch steps: every load of a batch is issued before the first
  // value is used (one memory round trip per batch instead of one per step); the same values and
  // stores per column as one step at a time
  constexpr int kSteps = kHalfPages / 4, kBatch = kResidBatch;
  static_assert(kSteps % kBatch == 0 && kSteps == kResidSteps, "whole batches of steps");
#pragma unroll 1
  for (int it0 = it_lo; it0 < it_hi; it0 += kBatch) {
    uint4 xs[kBatch], rs[kBatch];
    int pages[kBatch];
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
      pages[k] = half * kHalfPages + 4 * (it0 + k) + (lane >> 3);
      const int col = pages[k] * m3ia::moe_input::kPageRows + 8 * (lane & 7);
      rs[k] = __ldcg(reinterpret_cast<const uint4 *>(a.residual + row + col));
      if (a.moe_ag == nullptr)
        xs[k] = __ldcg(reinterpret_cast<const uint4 *>(a.x + row + col));
    }
    if (a.moe_ag != nullptr) // warp-uniform: the packets' loads of the batch in one round trip
      hidden8_groups<kBatch>(a.moe_ag, a.input_epoch, tok, pages, xs);
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
      const int page = half * kHalfPages + 4 * (it0 + k) + (lane >> 3);
      const int col = page * m3ia::moe_input::kPageRows + 8 * (lane & 7);
      const uint4 x = xs[k], r = rs[k];
      const uint32_t xv[4] = {x.x, x.y, x.z, x.w}, rv[4] = {r.x, r.y, r.z, r.w};
      uint32_t sum[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sum[j] = m3idx::pack_bf16x2(__fadd_rn(m3idx::bf16_lo(xv[j]), m3idx::bf16_lo(rv[j])),
                                    __fadd_rn(m3idx::bf16_hi(xv[j]), m3idx::bf16_hi(rv[j])));
      *reinterpret_cast<uint4 *>(a.residual_out + row + col) =
          make_uint4(sum[0], sum[1], sum[2], sum[3]);
    }
  }
}
// One warp: half `half` of token tok's X row.
__device__ __forceinline__ void residual_half(const OwnerArgs &a, int B, int tok, int half,
                                              int lane) {
  residual_steps(a, tok, half, 0, kResidSteps, lane);
  // the half row is stored (every lane, then the warp barrier): one arrival per replica line
  __syncwarp();
  if (lane == 0) {
    m3idx::fence_acq_rel_gpu();
#pragma unroll
    for (int r = 0; r < m3ia::kCntReps; ++r)
      m3idx::red_release_gpu_add(x_ready_word(a.ia_main, B, r), 1u);
  }
}

// One owner warp (producer warp pw = 1..3 of CTA cta): the call's residual halves.
// Not inlined: the owner role (off the index chain) is kept out of the kernel's hot code (one copy,
// called once per owner warp).
__device__ __noinline__ void owner_tasks_run(const OwnerArgs &a, const BatchShape &s, int cta,
                                             int free0, int pw, int lane) {
  const int n = s.n_tokens, B = s.n_requests;
  if (free0 > 0) {
    // A compute call: the owner warps are producer warps 2 and 3 of the PROJ CTAs without a NORM
    // token (indexer_batch_body.cuh). Residual half h < 2 N runs on the pair of owner CTA
    // kResidCta0 + h, one batch of seven steps per warp at the same time (warp 2 steps 0 .. 6,
    // warp 3 steps 7 .. 13), then the pair's named barrier (both warps' stores before it), then
    // warp 2's lane 0 makes the half row's X-ready arrivals (fence.acq_rel.gpu, cumulative over the
    // barrier, then one relaxed reduction per replica line: the release pattern; one arrival per
    // half row and line, 2 N per call) and the task's owner arrival.
    const int h = cta - kResidCta0;
    if (h >= 0 && h < resid_tasks(n)) {
      const int tok = h / kResidHalves, half = h % kResidHalves;
      residual_steps(a, tok, half, pw == 2 ? 0 : kResidBatch, pw == 2 ? kResidBatch : kResidSteps,
                     lane);
      __syncwarp();
      asm volatile("bar.sync %0, %1;" ::"n"(kBarOwnerPair), "n"(64) : "memory");
      if (pw == 2 && lane == 0) {
        m3idx::fence_acq_rel_gpu();
#pragma unroll
        for (int r = 0; r < m3ia::kCntReps; ++r)
          asm volatile(
              "red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(x_ready_word(a.ia_main, B, r)),
              "r"(1u)
              : "memory");
        owner_arrive(a, n, 1u);
      }
    }
    return;
  }
  // A receive-only call (free0 = 0): every CTA's warps take the static tasks w = 3 cta + pw - 1 <
  // 2 N (static_assert above: every task has a warp).
  const int task = kOwnerWarps * cta + pw - 1;
  if (task < resid_tasks(n)) {
    residual_half(a, B, task / kResidHalves, task % kResidHalves, lane);
    if (lane == 0)
      owner_arrive(a, n, 1u);
  }
}

} // namespace owner
} // namespace m3idxb
