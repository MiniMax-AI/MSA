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
// epoch. In calls of a short context sum a residual task first sends value-free L2 hints of its
// half row's residual and packet records (residual_half), so that its 14 steps read L2.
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
  uint32_t *claim;               // owner claim word of the call
  uint32_t input_epoch;          // the predecessor MoE's epoch (its packets and stamps)
  uint32_t epoch;                // the call's epoch (stamp value)
};

constexpr unsigned kFull = 0xffffffffu;
constexpr int kOwnerWarps = 3; // producer warps 1..3 of a CTA

__host__ __device__ constexpr int resid_tasks(int n_tokens) { return kResidHalves * n_tokens; }
__host__ __device__ constexpr int owner_tasks(int n_tokens) { return resid_tasks(n_tokens); }
__host__ __device__ constexpr uint32_t owner_arrivals(int n_tokens) {
  return uint32_t(resid_tasks(n_tokens));
}

__device__ __forceinline__ uint32_t *x_ready_word(uint8_t *ia_main, int B, int r) {
  return reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::counter_set_off(B) +
                                      size_t(m3ia::x_ready_line(r)) * m3ia::arena::kCounterLine);
}

__device__ __forceinline__ void owner_arrive(const OwnerArgs &a, int n_tokens, uint32_t count) {
  const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_owner, count);
  if (old + count == owner_arrivals(n_tokens)) {
    // the stamp first: its release has no store of this thread to wait for
    m3idx::fence_acquire_gpu();
    m3idx::st_release_gpu(a.stamp_owner, a.epoch);
    m3idx::st_relaxed_gpu(a.ticket_owner, 0u);
  }
}

// One warp: half `half` of token tok's X row. (The call's B is read from the shape at the X-ready
// arrivals, not kept in a register across the owner warp's task loop.)
__device__ __forceinline__ void residual_half(const OwnerArgs &a, const BatchShape &s, int tok,
                                              int half, int lane, bool hint) {
  constexpr int kHalfPages = kH / 2 / m3ia::moe_input::kPageRows; // 56 pages of 64 columns
  static_assert(kHalfPages % 4 == 0, "four eight-lane groups per step");
  const size_t row = size_t(tok) * kH;
  // lane 0, ahead of the acquire, in calls of a short context sum (hint: owner_tasks_run):
  // value-free L2 prefetch hints of the half row's residual records and of its packet records (the
  // half's four owners, 14 pages x 9 records each, consecutive per owner: packet_record_off's
  // static_assert), so that the loop's 14 steps, one round trip each, read L2 instead of HBM (a
  // hint moves no byte into the SM and orders nothing; every read below stays behind the lane's own
  // acquire). Long calls stream the SCORE keys through HBM at the same time (their hints,
  // policy::score_hint_warps): there the residual reads keep their own pace.
  static_assert(
      kHalfPages % m3ia::moe_input::kOwnerPages == 0 &&
          (kH / 2) * sizeof(__nv_bfloat16) % 16u == 0 &&
          (m3ia::moe_input::kOwnerPages * m3ia::moe_input::kPacketRecords * m3moe::kRecBytes) %
                  16u ==
              0,
      "whole owners per half row; bulk prefetch granules");
  if (hint && lane == 0) {
    m3idx::prefetch_l2_bulk(a.residual + row + size_t(half) * (kH / 2),
                            uint32_t((kH / 2) * sizeof(__nv_bfloat16)));
    if (a.moe_ag != nullptr) {
#pragma unroll 1
      for (int o = 0; o < kHalfPages / m3ia::moe_input::kOwnerPages; ++o)
        m3idx::prefetch_l2_bulk(a.moe_ag + m3ia::moe_input::packet_record_off(
                                               a.input_epoch, tok,
                                               half * kHalfPages + o * m3ia::moe_input::kOwnerPages,
                                               0),
                                uint32_t(m3ia::moe_input::kOwnerPages *
                                         m3ia::moe_input::kPacketRecords * m3moe::kRecBytes));
    }
  }
  // every lane acquires the token's NORM stamp itself (the stamp poll, fence.acquire.gpu and
  // fence.proxy.async.global per lane: the same word, one coalesced load per round), so each lane's
  // reads of the predecessor's rows are behind its own acquire, without an intra-warp chain
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
#pragma unroll 1
  for (int it = 0; it < kHalfPages / 4; ++it) {
    const int page = half * kHalfPages + 4 * it + (lane >> 3);
    const int col = page * m3ia::moe_input::kPageRows + 8 * (lane & 7);
    // the residual record first: its load is in flight while the packet's records are read and
    // validated (one round trip per step instead of two; the packet reader's loads are ordered
    // after it)
    const uint4 r = __ldcg(reinterpret_cast<const uint4 *>(a.residual + row + col));
    const uint4 x = a.moe_ag != nullptr
                        ? m3ia::moe_input::hidden8_group(a.moe_ag, a.input_epoch, tok, page, true)
                        : __ldcg(reinterpret_cast<const uint4 *>(a.x + row + col));
    const uint32_t xv[4] = {x.x, x.y, x.z, x.w}, rv[4] = {r.x, r.y, r.z, r.w};
    uint32_t sum[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum[j] = m3idx::pack_bf16x2(__fadd_rn(m3idx::bf16_lo(xv[j]), m3idx::bf16_lo(rv[j])),
                                  __fadd_rn(m3idx::bf16_hi(xv[j]), m3idx::bf16_hi(rv[j])));
    *reinterpret_cast<uint4 *>(a.residual_out + row + col) =
        make_uint4(sum[0], sum[1], sum[2], sum[3]);
  }
  // the half row is stored (every lane, then the warp barrier): one arrival per replica line
  __syncwarp();
  if (lane == 0) {
    const int B = *reinterpret_cast<const volatile int *>(&s.n_requests);
    m3idx::fence_acq_rel_gpu();
#pragma unroll
    for (int r = 0; r < m3ia::kCntReps; ++r)
      m3idx::red_release_gpu_add(x_ready_word(a.ia_main, B, r), 1u);
  }
}

// One owner warp (producer warp pw = 1..3 of CTA cta): the call's residual halves. The warps of
// the CTAs cta >= free0 (no PROJ unit) start with the static tasks w = 3 (cta - free0) + pw - 1 <
// U = min(3 (kGrid - free0), tasks); every warp then claims tasks U + claim.
// (Out of line: the owner warps' code stays outside the kernel body's index path.)
__device__ __noinline__ void owner_tasks_run(const OwnerArgs &a, const BatchShape &s, int cta,
                                             int free0, int pw, int lane) {
  const int n = s.n_tokens;
  const int tasks = owner_tasks(n);
  // the residual tasks' L2 hints only in calls of a short context sum (the sum over requests of
  // past + 8 from the shape's head fields, stored before the entry barrier; the long-call threshold
  // of the SCORE policy, policy::score_first_long)
  int64_t ctx = 0;
#pragma unroll 1
  for (int b = 0; b < s.n_requests; ++b)
    ctx += int64_t(s.past[b]) + kTokensPerRequest;
  const bool hint = !policy::score_first_long(ctx);
  const int base = imin(kOwnerWarps * (kGrid - free0), tasks);
  int task = cta >= free0 ? kOwnerWarps * (cta - free0) + pw - 1 : tasks;
  if (task >= base)
    task = -1;
  // the warp's arrivals on the owner ticket, made once after its last task (one atom.add.release
  // of their sum: its release orders every task's stores, each task ending with a warp barrier)
  uint32_t arrivals = 0u;
#pragma unroll 1
  for (;;) {
    if (task < 0) {
      uint32_t t = 0;
      if (lane == 0)
        t = atomicAdd(a.claim, 1u);
      task = base + int(__shfl_sync(kFull, t, 0));
    }
    if (task >= tasks)
      break;
    residual_half(a, s, task / kResidHalves, task % kResidHalves, lane, hint);
    arrivals += 1u;
    task = -1;
  }
  if (lane == 0 && arrivals != 0u)
    owner_arrive(a, *reinterpret_cast<const volatile int *>(&s.n_tokens), arrivals);
}

} // namespace owner
} // namespace m3idxb
