#pragma once
// Owner role of the rank-0 multi-request index kernel (the receive calls): the layer's X rows of
// rank0. The attention output has no rank-0 slice in this instance's owner geometry (ia_m3_abi.h
// AttnOwners: the attention ranks 1..7 own its rows and all-gather them to every rank, rank0's MoE
// reads them like any other rank's), so the role is one table of 2 N warp tasks per call:
//   task i < 2 N   residual half row (token i / 2, half i % 2): x + residual in BF16 into
//                  attn_residual_out (as store_residual_slice of the single-request stack,
//                  ia_moe_q8_tp7/csrc/src/indexer_kernel.cu); x from the predecessor MoE's
//                  all-gather packets behind the token's NORM stamp
//                  (moe_packet_input.cuh's records, validated with its reader primitives two steps
//                  of the half row at a time) or, without a predecessor, from the x rows, the half
//                  row's packet pages and residual lines first prefetched into L2 behind the same
//                  stamp; then one release fence and one relaxed arrival per X-ready replica line
//                  (IA set B, lines 64..67; 2 N arrivals per call), rank0's MoE's residual gate.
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

// The owner warp: producer warp 2 of every CTA (in every call form it has no role after its PROJ
// unit's ring arrivals; the residual half rows set the owner role's end).
constexpr int kResidWarp = 2;

__host__ __device__ constexpr int resid_tasks(int n_tokens) { return kResidHalves * n_tokens; }
__host__ __device__ constexpr uint32_t owner_arrivals(int n_tokens) {
  return uint32_t(resid_tasks(n_tokens));
}
static_assert(resid_tasks(kTokensPerRequest * m3batch::seg::ThisRange::kBMax) <= kGrid,
              "every residual half of the segment's calls has a CTA's owner warp");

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

// One warp: half `half` of token tok's X row.
__device__ __forceinline__ void residual_half(const OwnerArgs &a, int B, int tok, int half,
                                              int lane) {
  constexpr int kHalfPages = kH / 2 / m3ia::moe_input::kPageRows; // 56 pages of 64 columns
  static_assert(kHalfPages % 4 == 0, "four eight-lane groups per step");
  // every lane acquires the token's NORM stamp itself (wait_residual), so its own L2-coherent loads
  // of the MoE's residual row below follow its own acquire; the lanes' polls of the one word
  // coalesce
  if (a.moe_ag != nullptr) {
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp(); // the warp reconverges behind its lanes' waits
  }
  const size_t row = size_t(tok) * kH;
  // the half row's packet pages (data records and header) and residual lines into L2 at once,
  // behind the token's NORM stamp (each lane's acquire above; value-free hints, no data returned),
  // so the loop below finds them in L2: per page, the lines of its first and last data record and
  // of its header (a page's nine 16-B records span at most three 128-B lines) and its residual line
  // (64 BF16 = 128 B); one lane of each eight-lane group per line
#pragma unroll 1
  for (int it = 0; it < kHalfPages / 4; ++it) {
    const int page = half * kHalfPages + 4 * it + (lane >> 3), sub = lane & 7;
    if (sub < 3 && a.moe_ag != nullptr) {
      const int rec = sub == 0   ? 0
                      : sub == 1 ? m3ia::moe_input::kPageRecords - 1
                                 : m3ia::moe_input::kPageRecords;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          a.moe_ag + m3ia::moe_input::packet_record_off(a.input_epoch, tok, page, rec)));
    }
    if (sub == 3)
      asm volatile(
          "prefetch.global.L2 [%0];" ::"l"(a.residual + row + page * m3ia::moe_input::kPageRows));
  }
  // two steps per batch: the residual lines and the packet records (data records, and the header on
  // each group's leader) of both steps' pages are loaded before either step's records are tested,
  // so a batch costs one round trip instead of two; the records are validated exactly as
  // hidden8_group does (the packet reader's ld_rec / header_is / record_is / decode: the page
  // header carries the call's epoch, the record the header's generation), the values and stores are
  // the single step's
  constexpr int kSteps = 2;
  static_assert((kHalfPages / 4) % kSteps == 0, "whole batches of steps");
  namespace mi = m3ia::moe_input;
  const int rec = lane & 7, leader = lane & ~7;
#pragma unroll 1
  for (int it = 0; it < kHalfPages / 4; it += kSteps) {
    uint64_t lo[kSteps], hi[kSteps], hlo[kSteps], hhi[kSteps];
    uint4 r[kSteps], xg[kSteps];
    int col[kSteps];
    uint32_t pending = 0u;
#pragma unroll
    for (int j = 0; j < kSteps; ++j) {
      const int page = half * kHalfPages + 4 * (it + j) + (lane >> 3);
      col[j] = page * mi::kPageRows + 8 * (lane & 7);
      lo[j] = hi[j] = hlo[j] = hhi[j] = 0u;
      if (a.moe_ag != nullptr) {
        mi::detail::ld_rec(a.moe_ag + mi::packet_record_off(a.input_epoch, tok, page, rec), lo[j],
                           hi[j]);
        if (rec == 0)
          mi::detail::ld_rec(a.moe_ag +
                                 mi::packet_record_off(a.input_epoch, tok, page, mi::kPageRecords),
                             hlo[j], hhi[j]);
        pending |= 1u << j;
      } else {
        xg[j] = __ldcg(reinterpret_cast<const uint4 *>(a.x + row + col[j]));
      }
      r[j] = __ldcg(reinterpret_cast<const uint4 *>(a.residual + row + col[j]));
    }
    while (__any_sync(0xffffffffu, pending != 0u)) {
#pragma unroll
      for (int j = 0; j < kSteps; ++j) {
        const uint64_t gh = __shfl_sync(0xffffffffu, hhi[j], leader);
        const uint64_t gl = __shfl_sync(0xffffffffu, hlo[j], leader);
        if ((pending >> j) & 1u) {
          const int page = half * kHalfPages + 4 * (it + j) + (lane >> 3);
          if (!mi::detail::header_is(gh, a.input_epoch)) {
            if (rec == 0)
              mi::detail::ld_rec(
                  a.moe_ag + mi::packet_record_off(a.input_epoch, tok, page, mi::kPageRecords),
                  hlo[j], hhi[j]);
          } else if (!mi::detail::record_is(hi[j], gl)) {
            mi::detail::ld_rec(a.moe_ag + mi::packet_record_off(a.input_epoch, tok, page, rec),
                               lo[j], hi[j]);
          } else {
            pending &= ~(1u << j);
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kSteps; ++j) {
      if (a.moe_ag != nullptr)
        xg[j] = mi::detail::decode(lo[j], hi[j], __shfl_sync(0xffffffffu, hlo[j], leader), rec);
      const uint32_t xv[4] = {xg[j].x, xg[j].y, xg[j].z, xg[j].w},
                     rv[4] = {r[j].x, r[j].y, r[j].z, r[j].w};
      uint32_t sum[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        sum[q] = m3idx::pack_bf16x2(__fadd_rn(m3idx::bf16_lo(xv[q]), m3idx::bf16_lo(rv[q])),
                                    __fadd_rn(m3idx::bf16_hi(xv[q]), m3idx::bf16_hi(rv[q])));
      *reinterpret_cast<uint4 *>(a.residual_out + row + col[j]) =
          make_uint4(sum[0], sum[1], sum[2], sum[3]);
    }
  }
  // the half row is stored (every lane, then the warp barrier): one arrival per replica line. One
  // release fence, then the kCntReps arrivals as relaxed reductions (the release pattern:
  // fence.release followed by strong writes, as the counter replicas' arrive does with
  // fence.acq_rel), not a red.release per line (each red.release compiles to its own
  // MEMBAR.ALL.GPU)
  __syncwarp();
  if (lane == 0) {
    asm volatile("fence.release.gpu;" ::: "memory");
#pragma unroll
    for (int r = 0; r < m3ia::kCntReps; ++r)
      m3idx::red_relaxed_gpu_add(x_ready_word(a.ia_main, B, r), 1u);
  }
}

// The owner warp of CTA cta: residual half h = cta of the call when h < 2 N (<= 128 < kGrid; the
// static placement of the half rows), no claims.
__device__ __forceinline__ void owner_tasks_run(const OwnerArgs &a, const BatchShape &s, int cta,
                                                int lane) {
  const int n = s.n_tokens;
  if (cta < resid_tasks(n)) {
    residual_half(a, s.n_requests, cta / kResidHalves, cta % kResidHalves, lane);
    // the half row's stores and X-ready arrivals (residual_half's closing __syncwarp, then lane 0)
    // precede lane 0's owner arrival (atom.release)
    if (lane == 0)
      owner_arrive(a, n, 1u);
  }
}

} // namespace owner
} // namespace m3idxb
