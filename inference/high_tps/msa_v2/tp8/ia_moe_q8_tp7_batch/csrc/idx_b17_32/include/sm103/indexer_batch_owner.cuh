#pragma once
// Owner role of the rank-0 multi-request index kernel (the receive calls): rank0's rows of the
// layer's attention result and the layer's X rows. One table of warp tasks per call, in order:
//   tasks 0 .. 2 N - 1      residual half row (token i / 2, half i % 2): x + residual in BF16 into
//                           attn_residual_out (as store_residual_slice of the single-request
//                           stack, ia_moe_q8_tp7/csrc/src/indexer_kernel.cu);
//                           x from the predecessor MoE's all-gather packets behind the token's NORM
//                           stamp (moe_packet_input.cuh) or, without a predecessor, from the x
//                           rows; then one red.release per X-ready replica line (IA set B,
//                           lines 64..67; 2 N arrivals per call);
//   tasks 2 N .. 9 N - 1    OWNER pair j: items 2 j and 2 j + 1 of the 14 N OWNER items, item k =
//                           (token k / 14, 64-row chunk k % 14) of rank0's 896 owner rows: the
//                           eight sources' reduce-scatter records summed in source order (FP32 from
//                           +0; source 0 is rank0, which has no attention heads and adds +0), the
//                           BF16 rows into attn_out and the chunk's two 32-row groups published to
//                           the eight ranks' all-gather inboxes (the arithmetic and records of
//                           the single-request stack's owner_chunk_pair_producer,
//                           ia_moe_q8_tp7/csrc/include/sm103/ia_m3_collective.cuh).
// A task is one warp: lanes 0..15 take the first item of a pair, lanes 16..31 the second; lane
// r < 11 of an item polls record r of the seven remote sources (seven 16-B loads in flight) and
// sums its six rows. The group streams go through a 288-B slab per warp of static shared memory.
// Owner-done: every item counts on the owner ticket (16 N per call; a warp adds its tasks' items
// with one release after its last task); the last arrival resets the ticket and sets
// stamp_owner = epoch (relaxed stores: the exit rule only reads the value).
#include <cuda_bf16.h>

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "moe_packet_input.cuh"

namespace m3idxb {
namespace owner {

static_assert(m3ia::moe_input::kHeaderGenerationReader, "the multi-request packet reader");
static_assert(kOwnerChunks == m3ia::kOwnerChunks && kResidHalves == 2 &&
                  m3ia::kAttnRsRecPerTok == 11 && m3ia::kAttnRsRecElems == 6 &&
                  m3ia::kAgRecPerGroup == 6 && m3ia::kAgGroupStreamBytes == 72 &&
                  m3ia::kOwnerRows == kOwnerChunks * 64,
              "owner geometry: 14 chunks of 64 rows, 11 records of 6 rows, groups of 6 records");

struct OwnerArgs {
  uint8_t *peers[m3ia::kWorld];  // rank p's main IA arena of the slot (p = 0: rank0's: inbox1)
  uint8_t *ia_main;              // rank0's main IA arena: the X-ready lines of set B
  const uint8_t *moe_ag;         // the predecessor MoE's arena (packets, NORM stamps); nullptr
  const __nv_bfloat16 *x;        // without a predecessor: the hidden rows [N][kH]
  const __nv_bfloat16 *residual; // the residual rows [N][kH]
  __nv_bfloat16 *residual_out;   // attn_residual_out [N][kH]
  __nv_bfloat16 *attn_out;       // [N][kH]: rank0's owner rows 0 .. 895
  uint32_t *ticket_owner;        // owner items of the call, reset by the last
  uint32_t *stamp_owner;         // = epoch once every owner item of the call is done
  uint32_t *claim;               // owner claim word of the call
  uint32_t slot_epoch;           // the slot epoch after the receive advance: tags and banks
  uint32_t input_epoch;          // the predecessor MoE's epoch (its packets and stamps)
  uint32_t epoch;                // the call's epoch (stamp value)
};

constexpr unsigned kFull = 0xffffffffu;
constexpr int kSources = m3ia::kWorld;
constexpr int kRecs = m3ia::kAttnRsRecPerTok;
constexpr int kGroupHalfs = m3ia::kAgGroupStreamBytes / 2; // 36: 32 rows + 4 zero halfs
constexpr int kSlabHalfs = 2 * 2 * kGroupHalfs;            // two items x two groups
constexpr int kOwnerWarps = 3;                             // producer warps 1..3 of a CTA

__host__ __device__ constexpr int owner_items(int n_tokens) { return kOwnerChunks * n_tokens; }
__host__ __device__ constexpr int resid_tasks(int n_tokens) { return kResidHalves * n_tokens; }
__host__ __device__ constexpr int owner_tasks(int n_tokens) {
  return resid_tasks(n_tokens) + owner_items(n_tokens) / 2;
}
__host__ __device__ constexpr uint32_t owner_arrivals(int n_tokens) {
  return uint32_t(resid_tasks(n_tokens) + owner_items(n_tokens));
}
static_assert(owner_items(1) % 2 == 0, "OWNER items come in pairs");

__device__ __forceinline__ uint32_t *x_ready_word(uint8_t *ia_main, int B, int r) {
  return reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::counter_set_off(B) +
                                      size_t(m3ia::x_ready_line(r)) * m3ia::arena::kCounterLine);
}

__device__ __forceinline__ void owner_arrive(const OwnerArgs &a, int n_tokens, uint32_t count) {
  const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_owner, count);
  if (old + count == owner_arrivals(n_tokens)) {
    // no fences: the reset follows the arrival on the same word (coherence order), and
    // stamp_owner's only reader within the call is the exit rule (indexer_batch_body.cuh
    // may_leave), which reads no owner datum behind it -- it only decides whether a CTA may leave
    // -- so a relaxed store
    m3idx::st_relaxed_gpu(a.ticket_owner, 0u);
    m3idx::st_relaxed_gpu(a.stamp_owner, a.epoch);
  }
}

// The packet reader (moe_packet_input.cuh hidden8_group) for kN pages page0 + 4 k (k < n) at once:
// every record and header load of the batch in flight together, then the reader's own validation
// (header generation, record generation bit; a failed check re-reads that record or header) until
// every page of the batch is valid, then its decode.
template <int kN>
__device__ __forceinline__ void hidden8_group_batch(const uint8_t *arena, uint32_t expected,
                                                    int token, int page0, int n, int lane,
                                                    uint4 (&out)[kN]) {
  namespace mi = m3ia::moe_input;
  const int rec = lane & 7, leader = lane & ~7;
  uint64_t lo[kN], hi[kN], hlo[kN], hhi[kN];
  bool pend[kN];
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    lo[k] = hi[k] = hlo[k] = hhi[k] = 0u;
    pend[k] = k < n;
    if (k < n) {
      mi::detail::ld_rec(arena + mi::packet_record_off(expected, token, page0 + 4 * k, rec), lo[k],
                         hi[k]);
      if (rec == 0)
        mi::detail::ld_rec(
            arena + mi::packet_record_off(expected, token, page0 + 4 * k, mi::kPageRecords), hlo[k],
            hhi[k]);
    }
  }
  bool any = n > 0;
#pragma unroll 1
  while (__any_sync(kFull, any)) {
    any = false;
#pragma unroll
    for (int k = 0; k < kN; ++k) {
      const uint64_t gh = __shfl_sync(kFull, hhi[k], leader);
      const uint64_t gl = __shfl_sync(kFull, hlo[k], leader);
      if (pend[k]) {
        if (!mi::detail::header_is(gh, expected)) {
          if (rec == 0)
            mi::detail::ld_rec(
                arena + mi::packet_record_off(expected, token, page0 + 4 * k, mi::kPageRecords),
                hlo[k], hhi[k]);
        } else if (!mi::detail::record_is(hi[k], gl)) {
          mi::detail::ld_rec(arena + mi::packet_record_off(expected, token, page0 + 4 * k, rec),
                             lo[k], hi[k]);
        } else {
          pend[k] = false;
        }
      }
      any = any || pend[k];
    }
  }
#pragma unroll
  for (int k = 0; k < kN; ++k) {
    const uint64_t gl = __shfl_sync(kFull, hlo[k], leader);
    out[k] = mi::detail::decode(lo[k], hi[k], gl, rec);
  }
}

// One warp: half `half` of token tok's X row, `steps` (1 or kResidSteps) steps of four pages per
// batch: the batch's residual words first, then its packets (hidden8_group_batch), all in flight
// together, so the half row costs ceil(14 / steps) dependent round trips. The caller batches
// kResidSteps steps in calls whose index work is short (policy::owner_resid_steps), where the owner
// role can bound the span; calls with a long SCORE phase keep one step per round trip.
constexpr int kResidSteps = 4;
__device__ __forceinline__ void residual_half(const OwnerArgs &a, int B, int tok, int half,
                                              int lane, int steps) {
  constexpr int kHalfPages = kH / 2 / m3ia::moe_input::kPageRows; // 56 pages of 64 columns
  static_assert(kHalfPages % 4 == 0, "four eight-lane groups per step");
  // every lane that reads the token's rows acquires the predecessor's NORM stamp itself
  if (a.moe_ag != nullptr)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
  const size_t row = size_t(tok) * kH;
  if (steps == 1) {
    // one step per round trip: the packet reader per page, the residual word in flight across it
#pragma unroll 1
    for (int it = 0; it < kHalfPages / 4; ++it) {
      const int page = half * kHalfPages + 4 * it + (lane >> 3);
      const int col = page * m3ia::moe_input::kPageRows + 8 * (lane & 7);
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
  } else {
#pragma unroll 1
    for (int it0 = 0; it0 < kHalfPages / 4; it0 += steps) {
      const int n = imin(steps, kHalfPages / 4 - it0);
      const int page0 = half * kHalfPages + 4 * it0 + (lane >> 3);
      uint4 xs[kResidSteps], rs[kResidSteps];
      // the residual words first: in flight across the packet reads (and their checks)
#pragma unroll
      for (int k = 0; k < kResidSteps; ++k)
        if (k < n)
          rs[k] = __ldcg(reinterpret_cast<const uint4 *>(
              a.residual + row + (page0 + 4 * k) * m3ia::moe_input::kPageRows + 8 * (lane & 7)));
      if (a.moe_ag != nullptr) {
        hidden8_group_batch<kResidSteps>(a.moe_ag, a.input_epoch, tok, page0, n, lane, xs);
      } else {
#pragma unroll
        for (int k = 0; k < kResidSteps; ++k)
          if (k < n)
            xs[k] = __ldcg(reinterpret_cast<const uint4 *>(
                a.x + row + (page0 + 4 * k) * m3ia::moe_input::kPageRows + 8 * (lane & 7)));
      }
#pragma unroll
      for (int k = 0; k < kResidSteps; ++k) {
        if (k >= n)
          break;
        const int col = (page0 + 4 * k) * m3ia::moe_input::kPageRows + 8 * (lane & 7);
        const uint32_t xv[4] = {xs[k].x, xs[k].y, xs[k].z, xs[k].w},
                       rv[4] = {rs[k].x, rs[k].y, rs[k].z, rs[k].w};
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
  // the half row is stored (every lane, then the warp barrier): one arrival per replica line
  __syncwarp();
  if (lane == 0) {
    m3idx::fence_acq_rel_gpu();
#pragma unroll
    for (int r = 0; r < m3ia::kCntReps; ++r)
      m3idx::red_release_gpu_add(x_ready_word(a.ia_main, B, r), 1u);
  }
}

// One warp: OWNER items k0 and k0 + 1; slab = the warp's 2 x 2 x 36 halfs.
__device__ __forceinline__ void owner_pair(const OwnerArgs &a, int k0, int lane, uint16_t *slab) {
  const int sub = lane >> 4, rec = lane & 15;
  const int item = k0 + sub, tok = item / kOwnerChunks, cp = item % kOwnerChunks;
  uint16_t *stream = slab + sub * 2 * kGroupHalfs;
  const bool act = rec < kRecs;
  if (act) {
    uint32_t w[kSources - 1][3];
    uint32_t pending = 0u;
    const uint8_t *src_rec[kSources - 1];
#pragma unroll
    for (int s = 1; s < kSources; ++s) {
      src_rec[s - 1] = a.peers[0] + m3ia::arena::inbox1_off(a.slot_epoch, s, cp, tok, rec);
      uint64_t lo, hi;
      m3idx::ld_rec(src_rec[s - 1], lo, hi);
      w[s - 1][0] = uint32_t(lo);
      w[s - 1][1] = uint32_t(lo >> 32);
      w[s - 1][2] = uint32_t(hi);
      pending |= uint32_t(uint32_t(hi >> 32) != a.slot_epoch) << (s - 1);
    }
#pragma unroll 1
    while (pending != 0u) {
      __nanosleep(32);
#pragma unroll
      for (int s = 1; s < kSources; ++s)
        if ((pending >> (s - 1)) & 1u) {
          uint64_t lo, hi;
          m3idx::ld_rec(src_rec[s - 1], lo, hi);
          w[s - 1][0] = uint32_t(lo);
          w[s - 1][1] = uint32_t(lo >> 32);
          w[s - 1][2] = uint32_t(hi);
          if (uint32_t(hi >> 32) == a.slot_epoch)
            pending &= ~(1u << (s - 1));
        }
    }
    // rows 6 rec + e: the sources in order from +0 (source 0 adds +0)
    uint16_t out[m3ia::kAttnRsRecElems];
#pragma unroll
    for (int e = 0; e < m3ia::kAttnRsRecElems; ++e) {
      float acc = 0.f;
#pragma unroll
      for (int s = 1; s < kSources; ++s) {
        const uint32_t word = w[s - 1][e >> 1];
        acc = __fadd_rn(acc, (e & 1) ? m3idx::bf16_hi(word) : m3idx::bf16_lo(word));
      }
      out[e] = m3idx::f32_to_bf16_bits(acc);
    }
    const int rows = imin(m3ia::kAttnRsRecElems, 64 - m3ia::kAttnRsRecElems * rec);
    uint16_t *dst = reinterpret_cast<uint16_t *>(a.attn_out) + size_t(tok) * kH + size_t(cp) * 64 +
                    size_t(m3ia::kAttnRsRecElems) * rec;
#pragma unroll
    for (int e = 0; e < m3ia::kAttnRsRecElems; e += 2)
      if (e < rows)
        *reinterpret_cast<uint32_t *>(dst + e) = uint32_t(out[e]) | (uint32_t(out[e + 1]) << 16);
#pragma unroll
    for (int e = 0; e < m3ia::kAttnRsRecElems; ++e) {
      const int r = m3ia::kAttnRsRecElems * rec + e;
      if (r < 64)
        stream[(r >> 5) * kGroupHalfs + (r & 31)] = out[e];
    }
  }
  if (rec < 2 * (kGroupHalfs - 32))
    stream[(rec >> 2) * kGroupHalfs + 32 + (rec & 3)] = 0;
  __syncwarp();
  // the 2 groups x 6 records of the item to the 8 ranks (remote 0..6: ranks 1..7; 7: rank0)
#pragma unroll 1
  for (int i = rec; i < 2 * kSources * m3ia::kAgRecPerGroup; i += 16) {
    const int grp = i / (kSources * m3ia::kAgRecPerGroup),
              j = i % (kSources * m3ia::kAgRecPerGroup);
    const int remote = j / m3ia::kAgRecPerGroup, part = j % m3ia::kAgRecPerGroup;
    const int peer = remote == kSources - 1 ? 0 : remote + 1;
    const uint16_t *h = stream + grp * kGroupHalfs + part * m3ia::kAttnRsRecElems;
    m3idx::st_rec(a.peers[peer] +
                      m3ia::arena::inbox2_off(a.slot_epoch, 0, tok,
                                              (2 * cp + grp) * m3ia::kAgRecPerGroup + part),
                  uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16),
                  uint32_t(h[4]) | (uint32_t(h[5]) << 16), a.slot_epoch);
  }
  __syncwarp();
}

// One owner warp (producer warp pw = 1..3 of CTA cta): the call's owner tasks. No task belongs to a
// warp before its claim: every warp claims tasks from task 0 until the table is claimed out, so the
// warps of CTAs that are not resident hold none and the resident ones absorb every task -- except a
// warp called with static_only (the accountant warp of a delegated call, indexer_batch_body.cuh),
// which takes no owner task. stop_bar (0: none): an mbarrier; once its phase 0 has completed the
// warp takes no further task, so the warp can take another role (the kernel's call passes 0).
// claims_done() (every lane, once): after the warp's last claim of the owner claim word and before
// its owner-ticket arrival (the CTA's exit arrival may then overlap that arrival's round trip;
// indexer_batch_body.cuh).
template <class ClaimsDone>
__device__ __forceinline__ void owner_tasks_run(const OwnerArgs &a, const BatchShape &s, int pw,
                                                int lane, uint32_t stop_bar, bool static_only,
                                                ClaimsDone &&claims_done) {
  __shared__ uint16_t s_slab[kOwnerWarps][kSlabHalfs];
  static_assert(sizeof(s_slab) == 864, "the owner slab");
  const int n = s.n_tokens, B = s.n_requests;
  const int tasks = owner_tasks(n);
  // every task is claimed: no static first task
  constexpr int base = 0;
  int task = -1;
  // the warp's arrivals on the owner ticket are summed over its tasks and added once after its
  // last task (one release orders every store of those tasks: __syncwarp, then lane 0's
  // atom.add.release); the ticket's total and its last arrival's stamp_owner are unchanged
  uint32_t arrivals = 0u;
#pragma unroll 1
  for (;;) {
    if (task < 0) {
      if (static_only)
        break; // the accountant warp of a delegated call: no owner task
      if (stop_bar != 0u && m3idx::mbar_try(stop_bar, 0u))
        break; // the CTA's consumers are in the index tail: the warp turns to its other role
      uint32_t t = 0;
      if (lane == 0)
        t = atomicAdd(a.claim, 1u);
      task = base + int(__shfl_sync(kFull, t, 0));
    }
    if (task >= tasks)
      break;
    if (task < resid_tasks(n)) {
      residual_half(a, B, task / kResidHalves, task % kResidHalves, lane,
                    policy::owner_resid_steps(B, s.score_units, kGrid, kResidSteps));
      arrivals += 1u;
    } else {
      owner_pair(a, 2 * (task - resid_tasks(n)), lane, s_slab[pw - 1]);
      arrivals += 2u;
    }
    task = -1;
  }
  __syncwarp();
  claims_done();
  if (lane == 0 && arrivals != 0u)
    owner_arrive(a, n, arrivals);
}

} // namespace owner
} // namespace m3idxb
