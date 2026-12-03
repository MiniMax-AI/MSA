#pragma once
// Owner role of the rank-0 multi-request index kernel (the receive calls): rank0's rows of the
// layer's attention result and the layer's X rows. One table of warp tasks per call, in order:
//   tasks 0 .. 2 N - 1      residual half row (token i / 2, half i % 2): x + residual in BF16 into
//                           attn_residual_out (as store_residual_slice of the single-request
//                           stack, ia_moe_q8_tp7/csrc/src/indexer_kernel.cu; two elements per
//                           owner_bf16x2_sum, per element the same arithmetic);
//                           x from the predecessor MoE's all-gather packets behind the token's NORM
//                           stamp, acquired by every lane of the task's warp
//                           (moe_packet_input.cuh's header-generation rule, seven pages' loads in
//                           flight together: hidden8_group_batch) or, without a predecessor, from
//                           the x rows; the X-ready arrivals of a warp's run of consecutive
//                           residual halves: after the run's last half (before the warp's next
//                           OWNER pair, or after its last task), the warp barrier, lane 0's
//                           fence.acq_rel.gpu and one red.relaxed.gpu.add of the run's length per
//                           X-ready replica line (the fence + relaxed RMW release pattern; IA set
//                           B, lines 64..67; 2 N arrivals per call, whatever the slicing:
//                           ia_m3_abi.h);
//   tasks 2 N .. 9 N - 1    OWNER pair j: items 2 j and 2 j + 1 of the 14 N OWNER items, item k =
//                           (token k / 14, 64-row chunk k % 14) of rank0's 896 owner rows: the
//                           eight sources' reduce-scatter records summed in source order (FP32 from
//                           +0; source 0 is rank0, which has no attention heads and adds +0; two
//                           elements per owner_add2 chain and owner_bf16x2 rounding), the
//                           BF16 rows into attn_out and the chunk's two 32-row groups published to
//                           the eight ranks' all-gather inboxes (the arithmetic and records of
//                           the single-request stack's owner_chunk_pair_producer,
//                           ia_moe_q8_tp7/csrc/include/sm103/ia_m3_collective.cuh).
// A task is one warp: lanes 0..15 take the first item of a pair, lanes 16..31 the second; lane r <
// 11 of an item polls record r of the seven remote sources (seven 16-B loads in flight) and sums
// its six rows. The group streams go through a 288-B slab per warp (4-byte aligned: written and
// read by 32-bit words only, two rows or two zero halfs per word): static shared memory for the
// owner warps (producer warps 1..3; in calls with index work behind the shape-ready barrier and
// then either the CTA's SCORE pipe-ready barrier, i.e. once the CTA's PROJ unit is consumed or, in
// a CTA without a unit, its NORM items are over, or, in a call with policy::owner_early, the
// NORM-done barrier and, on a CTA with a PROJ unit, its PROJ-gate barrier; warp 1 of a call with
// the SCORE ticket helper, never owner_early, only after its helper role, which ends with the
// CTA's SCORE; from the entry in owner-only calls), the op scratch's join slabs for the warps that
// join after their own phases (the SCORE loader, the consumer warps after the index loop) while
// the table is not claimed out.
// Claims: the owner warps of the CTAs without a PROJ unit start with one static task each (not
// warp 1 in a ticket-helper call: owner_static_warps), every other task is claimed by one atomicAdd
// on the call's owner claim word, the next one issued while the current task runs, so no task
// waits for a warp that is busy elsewhere.
// Owner-done: every item adds to the owner ticket (16 N per call); the last sets stamp_owner =
// epoch.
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
constexpr int kOwnerWarps = 3; // the owner warps: producer warps 1..3 of a CTA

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
    // the stamp first: its release does not wait for the reset store (done by the call's end; no
    // thread of the call reads the ticket after its last arrival)
    m3idx::fence_acquire_gpu();
    m3idx::st_release_gpu(a.stamp_owner, a.epoch);
    m3idx::st_relaxed_gpu(a.ticket_owner, 0u);
  }
}

// The predecessor's all-gather packets of kN pages of token `token`, eight-lane groups as
// moe_input::hidden8_group (lane l reads data record l % 8 of page page[q] of its group; the
// group's lane 0 loads the page's header and shares it by shuffles), with the same
// header-generation read rule and moe_input's own loads and checks (moe_input::detail:
// single-copy-atomic 16-B relaxed loads; a record is accepted when its page header carries the
// call's epoch and the record carries the header's generation, else the stale header or record is
// loaded again), but every page's data and header loads are issued before any of them is checked:
// one round trip for the kN pages instead of one per page (hidden8_group's poll loop, whose loads
// are asm volatile with a memory clobber, serialises consecutive calls). All 32 lanes call it
// together.
template <int kN>
__device__ __forceinline__ void hidden8_group_batch(const uint8_t *arena, uint32_t expected,
                                                    int token, const int (&page)[kN],
                                                    uint4 (&out)[kN]) {
  namespace mi = m3ia::moe_input;
  namespace md = m3ia::moe_input::detail;
  static_assert(kN >= 1 && kN <= 32, "one pending bit per page");
  const int lane = int(threadIdx.x & 31u), rec = lane & 7, leader = lane & ~7;
  uint64_t lo[kN], hi[kN], hlo[kN], hhi[kN];
#pragma unroll
  for (int q = 0; q < kN; ++q) {
    hlo[q] = 0u;
    hhi[q] = 0u;
    md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], rec), lo[q], hi[q]);
    if (rec == 0)
      md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], mi::kPageRecords), hlo[q],
                 hhi[q]);
  }
  uint32_t pending = kN == 32 ? 0xffffffffu : (1u << kN) - 1u;
  while (__any_sync(kFull, pending != 0u)) {
#pragma unroll
    for (int q = 0; q < kN; ++q) {
      const uint64_t gh = __shfl_sync(kFull, hhi[q], leader);
      const uint64_t gl = __shfl_sync(kFull, hlo[q], leader);
      if ((pending >> q) & 1u) {
        if (!md::header_is(gh, expected)) {
          if (rec == 0)
            md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], mi::kPageRecords),
                       hlo[q], hhi[q]);
        } else if (!md::record_is(hi[q], gl)) {
          md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], rec), lo[q], hi[q]);
        } else {
          pending &= ~(1u << q);
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < kN; ++q) {
    const uint64_t gl = __shfl_sync(kFull, hlo[q], leader);
    out[q] = md::decode(lo[q], hi[q], gl, rec);
  }
}

// One warp: value-free L2 prefetches (cp.async.bulk.prefetch.L2: no value is read, no cache hint)
// of the inputs of the residual half tasks of tokens cta, cta + kGrid, ... (lane j: token cta + j
// kGrid): the token's residual row and, with a predecessor, the range of its all-gather packet
// records (the rows the tasks read behind each lane's own acquire of the token's NORM stamp find
// the lines in L2). In a call with policy::owner_early (the owner start right after NORM, while the
// PROJ operand streams run) only the first kEarlyPrefetchRounds tokens per CTA (lanes
// 0 .. kEarlyPrefetchRounds - 1: tokens below 2 kGrid), so that the prefetches do not compete with
// PROJ for the later rounds' rows.
constexpr int kEarlyPrefetchRounds = 2;
__device__ __forceinline__ void owner_prefetch_rows_l2(const OwnerArgs &a, int n_tokens, int cta,
                                                       int lane, bool early) {
  namespace mi = m3ia::moe_input;
  constexpr int kPages = kH / mi::kPageRows;
  const int tok = cta + kGrid * lane;
  if (tok >= n_tokens || (early && lane >= kEarlyPrefetchRounds))
    return;
  m3idx::prefetch_l2_bulk(a.residual + size_t(tok) * kH, uint32_t(kH * sizeof(__nv_bfloat16)));
  if (a.moe_ag != nullptr) {
    const size_t lo = mi::packet_record_off(a.input_epoch, tok, 0, 0);
    const size_t hi = mi::packet_record_off(a.input_epoch, tok, kPages - 1, mi::kPageRecords) + 16;
    if (hi > lo && hi - lo <= size_t(2 * kH * sizeof(__nv_bfloat16)) && (lo & 15u) == 0u)
      m3idx::prefetch_l2_bulk(a.moe_ag + lo, uint32_t(hi - lo));
  }
}

// The X row's word of two BF16 pairs x, r: add.rn.f32x2 of their values (each element the IEEE
// round-to-nearest result of the scalar add.rn, subnormals kept: no .ftz) and cvt.rn.bf16x2.f32
// (each element rounded as cvt.rn.bf16.f32, element 0 in the low half), as plain (non-volatile)
// asm: per element the operations and roundings of m3idx::pack_bf16x2(x_lo + r_lo, x_hi + r_hi).
__device__ __forceinline__ uint32_t owner_bf16x2_sum(uint32_t x, uint32_t r) {
  uint32_t d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\t.reg .f32 d0, d1;\n\tmov.b64 ra, {%1, %2};\n\t"
      "mov.b64 rb, {%3, %4};\n\tadd.rn.f32x2 rd, ra, rb;\n\tmov.b64 {d0, d1}, rd;\n\t"
      "cvt.rn.bf16x2.f32 %0, d1, d0;\n\t}"
      : "=r"(d)
      : "f"(m3idx::bf16_lo(x)), "f"(m3idx::bf16_hi(x)), "f"(m3idx::bf16_lo(r)),
        "f"(m3idx::bf16_hi(r)));
  return d;
}

// Two elements at a time, as plain asm: add.rn.f32x2 (as owner_bf16x2_sum) and
// cvt.rn.bf16x2.f32 (element 0 in the low half; per element m3idx::f32_to_bf16_bits).
__device__ __forceinline__ float2 owner_add2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ uint32_t owner_bf16x2(float2 v) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(v.y), "f"(v.x));
  return r;
}

// One warp: half `half` of token tok's X row.
__device__ __forceinline__ void residual_half(const OwnerArgs &a, int B, int tok, int half,
                                              int lane) {
  constexpr int kHalfPages = kH / 2 / m3ia::moe_input::kPageRows; // 56 pages of 64 columns
  static_assert(kHalfPages % 4 == 0, "four eight-lane groups per step");
  if (a.moe_ag != nullptr) {
    // every lane acquires the predecessor's stamp of the token itself before it reads the
    // token's rows (generic L2-coherent loads: no proxy fence needed)
    m3ia::moe_input::wait_residual(a.moe_ag, tok, a.input_epoch);
    __syncwarp();
  }
  const size_t row = size_t(tok) * kH;
  // the half row in batches of kBatch steps: every residual and x load of a batch in flight
  // together, then the sums and stores (the same elements, the same per-element arithmetic)
  constexpr int kSteps = kHalfPages / 4, kBatch = 7;
  static_assert(kSteps % kBatch == 0, "whole batches of steps");
#pragma unroll 1
  for (int it0 = 0; it0 < kSteps; it0 += kBatch) {
    uint4 xb[kBatch], rb[kBatch];
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      const int page = half * kHalfPages + 4 * (it0 + q) + (lane >> 3);
      const int col = page * m3ia::moe_input::kPageRows + 8 * (lane & 7);
      rb[q] = __ldcg(reinterpret_cast<const uint4 *>(a.residual + row + col));
    }
    if (a.moe_ag != nullptr) {
      // the batch's packet pages: every data and header load in flight together (with the
      // residual loads above), then the header-generation checks
      int pages[kBatch];
#pragma unroll
      for (int q = 0; q < kBatch; ++q)
        pages[q] = half * kHalfPages + 4 * (it0 + q) + (lane >> 3);
      hidden8_group_batch<kBatch>(a.moe_ag, a.input_epoch, tok, pages, xb);
    } else {
#pragma unroll
      for (int q = 0; q < kBatch; ++q) {
        const int page = half * kHalfPages + 4 * (it0 + q) + (lane >> 3);
        const int col = page * m3ia::moe_input::kPageRows + 8 * (lane & 7);
        xb[q] = __ldcg(reinterpret_cast<const uint4 *>(a.x + row + col));
      }
    }
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      const int page = half * kHalfPages + 4 * (it0 + q) + (lane >> 3);
      const int col = page * m3ia::moe_input::kPageRows + 8 * (lane & 7);
      const uint32_t xv[4] = {xb[q].x, xb[q].y, xb[q].z, xb[q].w},
                     rv[4] = {rb[q].x, rb[q].y, rb[q].z, rb[q].w};
      uint32_t sum[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sum[j] = owner_bf16x2_sum(xv[j], rv[j]);
      *reinterpret_cast<uint4 *>(a.residual_out + row + col) =
          make_uint4(sum[0], sum[1], sum[2], sum[3]);
    }
  }
  // (the half row's X-ready arrivals: added by the caller, owner_tasks_loop's xready_flush, for the
  // warp's run of consecutive residual halves)
}

// The X-ready arrivals of the warp's run of `count` residual halves, whose rows every lane has
// stored: the warp barrier, then lane 0's fence and one relaxed add of `count` per replica line
// (the fence + relaxed RMW release pattern; X-ready counts 2 N arrivals per call on each line,
// whatever the slicing of the work that stores the rows, ia_m3_abi.h).
__device__ __forceinline__ void xready_flush(const OwnerArgs &a, int B, uint32_t count, int lane) {
  __syncwarp();
  if (lane == 0 && count != 0u) {
    m3idx::fence_acq_rel_gpu();
#pragma unroll
    for (int r = 0; r < m3ia::kCntReps; ++r)
      m3idx::red_relaxed_gpu_add(x_ready_word(a.ia_main, B, r), count);
  }
}

// One warp: OWNER items k0 and k0 + 1; slab = the warp's 2 x 2 x 36 halfs (4-byte aligned).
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
    // rows 6 rec + e: the sources in order from +0 (source 0 adds +0); the elements 2 j, 2 j + 1
    // (word j of the records) as one pair: per element the scalar operations and rounding
    uint32_t ow[m3ia::kAttnRsRecElems / 2]; // rows 6 rec + 2 j (low half), + 2 j + 1 (high)
#pragma unroll
    for (int j = 0; j < m3ia::kAttnRsRecElems / 2; ++j) {
      float2 acc = make_float2(0.f, 0.f);
#pragma unroll
      for (int s = 1; s < kSources; ++s)
        acc =
            owner_add2(acc, make_float2(m3idx::bf16_lo(w[s - 1][j]), m3idx::bf16_hi(w[s - 1][j])));
      ow[j] = owner_bf16x2(acc);
    }
    const int rows = imin(m3ia::kAttnRsRecElems, 64 - m3ia::kAttnRsRecElems * rec);
    uint16_t *dst = reinterpret_cast<uint16_t *>(a.attn_out) + size_t(tok) * kH + size_t(cp) * 64 +
                    size_t(m3ia::kAttnRsRecElems) * rec;
#pragma unroll
    for (int e = 0; e < m3ia::kAttnRsRecElems; e += 2)
      if (e < rows)
        *reinterpret_cast<uint32_t *>(dst + e) = ow[e >> 1];
    // the stream rows by words: row r = 6 rec + e is even for even e, so r and r + 1 lie in one
    // 32-row group (r & 31 <= 30) at an even half index of the 4-byte aligned slab, and r < 64
    // exactly when r + 1 < 64
    static_assert(m3ia::kAttnRsRecElems % 2 == 0 && kGroupHalfs % 2 == 0, "word-aligned rows");
#pragma unroll
    for (int e = 0; e < m3ia::kAttnRsRecElems; e += 2) {
      const int r = m3ia::kAttnRsRecElems * rec + e;
      if (r < 64)
        *reinterpret_cast<uint32_t *>(stream + (r >> 5) * kGroupHalfs + (r & 31)) = ow[e >> 1];
    }
  }
  // the four zero halfs of each group (32 .. 35) as two words: lanes rec < 4 of the item
  static_assert(kGroupHalfs - 32 == 4, "two zero words per group");
  if (rec < 4)
    *reinterpret_cast<uint32_t *>(stream + (rec >> 1) * kGroupHalfs + 32 + 2 * (rec & 1)) = 0u;
  __syncwarp();
  // the 2 groups x 6 records of the item to the 8 ranks (remote 0..6: ranks 1..7; 7: rank0)
#pragma unroll 1
  for (int i = rec; i < 2 * kSources * m3ia::kAgRecPerGroup; i += 16) {
    const int grp = i / (kSources * m3ia::kAgRecPerGroup),
              j = i % (kSources * m3ia::kAgRecPerGroup);
    const int remote = j / m3ia::kAgRecPerGroup, part = j % m3ia::kAgRecPerGroup;
    const int peer = remote == kSources - 1 ? 0 : remote + 1;
    // the record's six halfs as three words (even half index of the 4-byte aligned slab)
    const uint32_t *h = reinterpret_cast<const uint32_t *>(stream + grp * kGroupHalfs +
                                                           part * m3ia::kAttnRsRecElems);
    m3idx::st_rec(a.peers[peer] +
                      m3ia::arena::inbox2_off(a.slot_epoch, 0, tok,
                                              (2 * cp + grp) * m3ia::kAgRecPerGroup + part),
                  h[0], h[1], h[2], a.slot_epoch);
  }
  __syncwarp();
}

// The owner warps per CTA cta >= free0 that start with a static task (nsw, call-uniform: every
// warp of the call computes the same U = min(nsw (kGrid - free0), tasks)): warps 1..3, or only
// warps 2 and 3 in a call with the SCORE ticket helper, whose warp 1 runs the helper role until
// the CTA's SCORE is over (a static task of its own, a residual half, would hold that token's
// X-ready arrival and the owner stamp, which every CTA's exit rule waits for, until then).
__host__ __device__ constexpr int owner_static_warps(bool ticket_helper) {
  return ticket_helper ? kOwnerWarps - 1 : kOwnerWarps;
}

// One warp: claims owner tasks U + claim until the table is empty (task: its static task, or -1),
// slab: the warp's 2 x 2 x 36 halfs of shared memory; nsw: owner_static_warps of the call.
// out (shared, nullptr: none): the CTA's claimed-out flag, set (atomic exchange) by a warp whose
// claim reaches the table's end; a joining warp that finds it set skips its claim (the table is
// empty for every warp from then on, so the join would claim nothing).
__device__ __forceinline__ void owner_tasks_loop(const OwnerArgs &a, const BatchShape &s, int free0,
                                                 int nsw, int task, uint16_t *slab, int lane,
                                                 uint32_t *out) {
  const int n = s.n_tokens, B = s.n_requests;
  const int tasks = owner_tasks(n);
  const int base = imin(nsw * (kGrid - free0), tasks);
  uint32_t arrivals = 0u; // the warp's owner-ticket arrivals, added once after its last task
  // the X-ready arrivals of the warp's current run of consecutive residual halves (added before
  // the warp's next OWNER pair, or after its last task: the run's last half row's arrival is added
  // right after it; the earlier halves' arrivals ride on it)
  uint32_t xr = 0u;
  // lane 0: the next claim, issued while the current task runs (its value is used after it; a
  // claimed task is always run: the loop ends only on a claim at or beyond the table's end)
  uint32_t nxt = 0u;
  bool has_nxt = false;
#pragma unroll 1
  for (;;) {
    if (task < 0) {
      if (!has_nxt && lane == 0)
        nxt = atomicAdd(a.claim, 1u);
      task = base + int(__shfl_sync(kFull, nxt, 0));
      has_nxt = false;
    }
    if (task >= tasks) {
      if (lane == 0 && out != nullptr)
        atomicExch(out, 1u);
      break;
    }
    if (lane == 0)
      nxt = atomicAdd(a.claim, 1u);
    has_nxt = true;
    if (task < resid_tasks(n)) {
      residual_half(a, B, task / kResidHalves, task % kResidHalves, lane);
      arrivals += 1u;
      xr += 1u;
    } else {
      if (xr != 0u) {
        xready_flush(a, B, xr, lane);
        xr = 0u;
      }
      owner_pair(a, 2 * (task - resid_tasks(n)), lane, slab);
      arrivals += 2u;
    }
    task = -1;
  }
  xready_flush(a, B, xr, lane);
  // every task's stores precede the release of its arrivals (the warp barrier, then lane 0's
  // atom.add.release)
  __syncwarp();
  if (lane == 0 && arrivals != 0u)
    owner_arrive(a, n, arrivals);
}

// One owner warp (producer warp pw = 1..3 of CTA cta): the call's owner tasks. The warps
// pw >= p0 = 4 - nsw of the CTAs cta >= free0 (no PROJ unit) start with the static tasks
// w = nsw (cta - free0) + pw - p0 < U = min(nsw (kGrid - free0), tasks); every warp then claims
// tasks U + claim.
__device__ __forceinline__ void owner_tasks_run(const OwnerArgs &a, const BatchShape &s, int cta,
                                                int free0, int nsw, int pw, int lane,
                                                uint32_t *out) {
  // (as words: the slab's 4-byte alignment for the word accesses of owner_pair)
  __shared__ uint32_t s_slab[kOwnerWarps][kSlabHalfs / 2];
  static_assert(sizeof(s_slab) == 864 && kSlabHalfs % 2 == 0, "the owner slab");
  const int tasks = owner_tasks(s.n_tokens);
  const int base = imin(nsw * (kGrid - free0), tasks);
  const int p0 = kOwnerWarps + 1 - nsw;
  int task = cta >= free0 && pw >= p0 ? nsw * (cta - free0) + pw - p0 : tasks;
  if (task >= base)
    task = -1;
  owner_tasks_loop(a, s, free0, nsw, task, reinterpret_cast<uint16_t *>(s_slab[pw - 1]), lane, out);
}

// A warp that has finished its own phases (the SCORE loader, a consumer warp after the index
// loop) joins the owner table: claims only; slab in the dynamic shared memory region kJoinSlabOff
// (free once the CTA's index work is over), slot j of kJoinSlabs.
constexpr uint32_t kJoinSlabOff = 88064u;
constexpr uint32_t kJoinSlabBytes = uint32_t(kSlabHalfs) * 2u;
constexpr int kJoinSlabs = 9; // eight consumer warps and the loader
static_assert(kJoinSlabOff + kJoinSlabs * kJoinSlabBytes <= m3ia::kOpScratchBytes &&
                  kJoinSlabBytes % 16u == 0u && kJoinSlabOff % 16u == 0u,
              "the joining warps' owner slabs in the op scratch (16-B aligned)");
__device__ __forceinline__ void owner_tasks_join(const OwnerArgs &a, const BatchShape &s, int free0,
                                                 int nsw, uint8_t *dyn, int j, int lane,
                                                 uint32_t *out) {
  // the table is claimed out (a warp of this CTA saw its end): nothing to claim, no arrivals
  uint32_t done = 0u;
  if (lane == 0)
    done = *reinterpret_cast<volatile uint32_t *>(out);
  if (__shfl_sync(kFull, done, 0) != 0u)
    return;
  owner_tasks_loop(a, s, free0, nsw, -1,
                   reinterpret_cast<uint16_t *>(dyn + kJoinSlabOff + uint32_t(j) * kJoinSlabBytes),
                   lane, out);
}

} // namespace owner
} // namespace m3idxb
