#pragma once
#include "moe_m3_pdl.cuh"
#include "moe_moe_mxfp8_ops.cuh"
#include "segment.h"

namespace m3moe {
namespace moeb {

using namespace moe; // the operators and constants shared with the token-parallel layer

// ---- shared memory: the token-parallel layer's layout, the NVFP4 GU / Down map, the expert table
// The NVFP4 instance's GU / Down ring. The ROUTER phase (router pages, 28672 B, and the
// shared-expert GU units, whose four 29568-B MXFP8 pages are resident at once) streams through the
// token-parallel layer's four 29568-B slots.
// From the NVFP4 instance's GU phase on, every ring item is at most 23552 B (a routed GU page of
// 23040 B (its SFB rides with its B codes in the B ring), a routed Down item of 23040 B): those
// phases stream through kRsN = 6 slots of 23552 B on a barrier set of their own (fresh phases; item
// 0 at the GU phase start). The kRsN-slot ring lies above the GU phase's B ring, GU fold and Down
// image buffer 1 (kNvImg1Off), over the bytes the earlier phases use as the fold region's top, the
// route / NORM / shared-GU scratch and the four-slot ring (kNvRingOff), the expert table behind it.
// The switch needs no drain: the ROUTER phase's slots were all consumed, the help phase's too, and
// every generic store of the earlier phases into these bytes is fenced
// (fence.proxy.async.shared::cta by every consumer thread at the end of build_table, or of the help
// phase's last task) before the barrier behind which the producer issues its first GU copy.
constexpr int kRsN = 6;
constexpr uint32_t kRsbN = 23552u;
constexpr uint32_t kNvImg1Off = // B ring (kRsN x 4608 B), then the GU fold [256][kGroupCap + 1] f32
    (moe::kBigOff + uint32_t(kRsN) * uint32_t(kGroupCap) * 144u +
     256u * (uint32_t(kGroupCap) + 1u) * 4u + 127u) &
    ~127u;
constexpr uint32_t kNvRingOff = kNvImg1Off + uint32_t(arena::kDnImgBytes);
static_assert(kNvRingOff % 128u == 0u && kNvRingOff >= moe::kFoldOff && kRsbN % 128u == 0u &&
                  kGuPage4Bytes + uint32_t(kGroupCap) * 16u <= kRsbN && kDownItem4Bytes <= kRsbN &&
                  kDownPageBytes <= kRsbN,
              "the NVFP4 GU / Down ring above Down image buffer 1; every item fits a slot");
// The expert table after both rings. Its entry arrays hold this segment's 4 N <= 4 kNMax (token,
// selection) entries; the groups (each holds >= 1 entry) are as many at most.
constexpr uint32_t kSegEntCap = uint32_t(kTopExperts) * uint32_t(m3batch::seg::ThisRange::kNMax);
static_assert(kSegEntCap <= uint32_t(kGroupsCap) && kSegEntCap <= uint32_t(arena::kDnImgGroupsCap),
              "the segment's entries / groups fit the ABI's capacities");
constexpr uint32_t kTableOff = (kNvRingOff + uint32_t(kRsN) * kRsbN > moe::kDynamicSmemBytes)
                                   ? kNvRingOff + uint32_t(kRsN) * kRsbN
                                   : moe::kDynamicSmemBytes;
// The expert table (build_table): kTabCountOff the first entries' prefix words [kExperts],
// kTabEoffOff the group descriptors [groups], kTabGbaseOff[kExperts] the call's group count,
// kTabMiscOff the warp totals; list / pos / ent per entry; the token masks at kTabMaskOff. The
// kTabSbOff and kTabGexpOff ranges and kTabGbaseOff[0 .. kExperts - 1] are not used.
constexpr uint32_t kTabCountOff = kTableOff;                        // [kExperts] u32
constexpr uint32_t kTabEoffOff = kTabCountOff + kExperts * 4;       // [kExperts + 1] u32
constexpr uint32_t kTabGbaseOff = kTabEoffOff + (kExperts + 1) * 4; // [kExperts + 1] u32
constexpr uint32_t kTabSbOff = kTabGbaseOff + (kExperts + 1) * 4;   // [kExperts + 1] u32
constexpr uint32_t kTabListOff = kTabSbOff + (kExperts + 1) * 4;    // [kSegEntCap] u16
constexpr uint32_t kTabPosOff = kTabListOff + kSegEntCap * 2;       // [kSegEntCap] u16
constexpr uint32_t kTabEntOff = kTabPosOff + kSegEntCap * 2;        // [kSegEntCap] u16
constexpr uint32_t kTabMiscOff = kTabEntOff + kSegEntCap * 2;       // [32] u32
constexpr uint32_t kTabGexpOff = kTabMiscOff + 128;                 // [kSegEntCap] u16
// build_table's per-expert token masks (two 32-token halves).
constexpr uint32_t kTabMaskOff = kTabGexpOff + kSegEntCap * 2; // [2][kExperts] u32
static_assert(kExperts <= 65535 && kTabMiscOff % 4u == 0u && kTabMaskOff % 4u == 0u,
              "the entry array holds u16 expert ids during the build");
constexpr uint32_t kDynamicSmemBytes = kTabMaskOff + 2u * kExperts * 4u;
static_assert(kDynamicSmemBytes <= 232448 - 4096,
              "expert-major smem fits beside the static arrays");
// Invariant of the switch: no item larger than a kRsN-ring slot is issued after it. The router
// pages and the shared-expert GU pages do not fit, so the NVFP4 instance runs every router job and
// every shared GU unit in the ROUTER phase (four-slot ring) and its GU phase has no shared units
// (S = 0 in producer_lane and moeb_body); an edit that schedules either kind after the table
// barrier in the NVFP4 instance must restore the four-slot geometry first.
static_assert(kGuPageBytes > kRsbN && kRouterPageBytes > kRsbN,
              "router / shared GU pages stay on the four-slot ring (ROUTER phase only)");

// Task channel producer -> consumers: the producer's lane 0 claims a streamed task (router job,
// GU / Down unit), writes it to task[k % 2] and arrives tfull[k % 2]; the consumers read it behind
// that barrier and arrive tfree[k % 2] when they are done with the slot (count 1: tid 0 after the
// unit's closing consumer sync). A task word of ~0u ends the phase.
struct TaskSlot {
  uint32_t word;
  uint32_t aux;
};

// Profiling: %globaltimer stamp i of CTA cta into the layer's MoE trace table (Args::trace !=
// nullptr only).
__device__ __forceinline__ void stamp(const Args &a, uint8_t *, int cta, int i) {
  if (a.trace != nullptr) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    a.trace[cta * 32 + i] = t;
  }
}
// The consumer thread that acquires other CTAs' data for its CTA (NORM rows before ROUTER, a
// token's Down partials in FIN, a block's activations at its last arrival) and issues the bulk
// copies of acquired data; the other consumer threads read that data only with ld.global.cg after
// the consumer_sync (bar.sync 1 over every consumer thread) that follows the acquire.
constexpr int kAcqTid = 0;
static_assert(kAcqTid == 0 && kAcqTid < kConsumerThreads,
              "the acquiring thread is tid 0 (the staging copies' issuer) and takes part in "
              "consumer_sync, which orders its acquire before every consumer thread's reads");
// The counter lines of the call: line id of the request count's set.
__shared__ size_t gb_counters; // arena offset of the call's counter set (counter_set_off(B))
__device__ __forceinline__ uint32_t *cnt(uint8_t *arena, int id) {
  return reinterpret_cast<uint32_t *>(arena + gb_counters +
                                      size_t(id) * m3moe::arena::kCounterLine);
}
__device__ __forceinline__ uint32_t claim(uint8_t *arena, int id) {
  return atomicAdd(cnt(arena, id), 1u);
}
// The consumer thread that acquires NORM's rows for the consumer warps (kCntNormDone, then
// fence.proxy.async.global, before ROUTER) and issues their bulk copies of those rows (router,
// shared GU xq staging: `tid == 0` at those sites); the other consumer threads' generic loads of
// the rows (the SwiGLU's s_t, OWNER's / TAIL's residual_out) follow consumer_sync (bar.sync 1,
// kConsumerThreads), in which it takes part; the producer
// thread and PACK's thread 0 (producer warps) take its acquire through gb_normacq.
constexpr int kNormAcqTid = kAcqTid; // the same thread as kAcqTid (one acquiring thread)
static_assert(kNormAcqTid == 0 && kNormAcqTid < kConsumerThreads && kConsumerThreads % 32 == 0,
              "the NORM acquirer is the staging copies' thread and takes part in consumer_sync");
// Ticket claims of the consumers (PACK runs on producer warps 8..9 with its own claims, pack_lane;
// NORM / ROUTE and FIN / OWNER / TAIL take one ticket per CTA: FIN's claimed by the
// producer thread at its Down phase end, the others by tid 0). The ticket-loop rule below (the
// loops that use kNoTicket): while at least kGrid tickets remain behind the current one (ticket +
// kGrid < total: only when the phase has more tasks than CTAs), tid 0 claims the CTA's next ticket
// right after reading the current one, so the claim's round trip overlaps the task instead of
// following it; in the last wave every claim is made after the task (one held ticket per CTA there,
// the phase's end unchanged). A prefetched ticket is the next one processed by the CTA (kNoTicket:
// none held). Every loop that prefetches has a consumer barrier between all threads' reads of the
// broadcast word and tid 0's next write of it.
constexpr uint32_t kNoTicket = 0xffffffffu;
__device__ __forceinline__ void count_release(uint8_t *arena, int id, uint32_t v) {
  red_release_gpu_add(cnt(arena, id), v);
}
__device__ __forceinline__ void wait_count(uint8_t *arena, int id, uint32_t target) {
  while (static_cast<int32_t>(ld_relaxed_gpu(cnt(arena, id)) - target) < 0)
    __nanosleep(32);
  fence_acquire_gpu();
}
__device__ __forceinline__ uint32_t *down_tok_word(uint8_t *arena, int tok) {
  return cnt(arena, kCntDownTok + (tok >> 5)) + (tok & 31);
}
// Counter lines of a request count's set that this copy uses beyond the root's 0..31 / 64..95
// (moe_m3_abi.h reserves 96..127 for the MoE kernel; N <= kNMax = 64 in this segment), each zeroed
// for the next call by the call's last CTA in the exit reset of moeb_body:
//   96..103   kCntFinSel: per-(token, selection) Down piece words (FIN's part targets).
//   127       kNormSegLine of the set of kBMin: the segment's NORM ticket word, shared by the calls
//             of every B of the segment.
// Lines 32..63 and 104..126 are not used.
// Per-(token, selection) Down piece words in this kernel's reserved counter lines
// (arena::kReservedLine0 = 96 ..; per call, zeroed by the exit reset like lines 64..95): token t's
// four selections are the words 4 t .. 4 t + 3 (16-B aligned: one 16-B relaxed poll reads them).
// The release warp (rel_agent) adds a finished routed Down part's pieces to its tokens' selection
// words (a selection's target: its four sibling units x kDnPiecesWhole); FIN loads a part (a
// selection's partial, the shared partial) once that part is complete.
constexpr int kCntFinSel = m3moe::arena::kReservedLine0;
constexpr int kFinSelLines =
    (kTopExperts * m3batch::seg::ThisRange::kNMax + int(m3moe::arena::kCounterLine / 4) - 1) /
    int(m3moe::arena::kCounterLine / 4);
static_assert(kCntFinSel >= int(kCntEnd) &&
                  kCntFinSel + kFinSelLines <= m3moe::arena::kCounterLines && kTopExperts == 4 &&
                  m3moe::arena::kCounterLine == 128,
              "the per-selection words lie in the reserved lines of the request count's set");
__device__ __forceinline__ uint32_t *fin_sel_word(uint8_t *arena, int tok, int sel) {
  return cnt(arena, kCntFinSel) + kTopExperts * tok + sel;
}
// The segment's NORM ticket word: word 0 of reserved line kNormSegLine of the counter set of
// the segment's first request count (kBMin), independent of the call's B, so that thread 0 claims
// the CTA's NORM ticket at entry beside the request-table read instead of after it. Every call of
// this segment (B = kBMin .. kBMax: this instance only; no other kernel writes the reserved lines
// of a set of this range, and the reference instance of the other request counts uses their own
// sets) claims on it once per CTA, and the call's last CTA zeroes it with the call's per-call lines
// (kCntExit scheme), so the next call of any B of the range starts from 0. The kCntNormTicket line
// of the call's own set is not used (it stays 0).
constexpr int kNormSegLine = m3moe::arena::kCounterLines - 1; // 127
__device__ __forceinline__ uint32_t *norm_seg_word(uint8_t *arena) {
  return reinterpret_cast<uint32_t *>(
      arena + m3moe::arena::counter_set_off(m3batch::seg::ThisRange::kBMin) +
      size_t(kNormSegLine) * m3moe::arena::kCounterLine);
}
static_assert(kCntFinSel + kFinSelLines <= kNormSegLine &&
                  kNormSegLine < m3moe::arena::kCounterLines &&
                  kNormSegLine >= m3moe::arena::kReservedLine0,
              "the segment's NORM ticket line is a reserved line no other word uses");
__device__ __forceinline__ uint4 ld_relaxed_gpu_v4(const uint32_t *a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
// Non-blocking phase test (acquire.cta when it returns true).
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0u;
}
// FIN's part barriers (count 1; phase 0 only: a CTA runs at most one FIN task per call):
// [sel] for the token's selection sel, [kTopExperts] for the shared partial; arrived by the
// producer thread after its acquire of the part's word (fin_part_poll), waited by every consumer
// thread before its loads of that part (fin_token<true>).
__shared__ __align__(8) uint64_t gb_finp[kTopExperts + 1];
__device__ __forceinline__ uint32_t *sh_blk_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShBlk) + blk;
}
// The per-call word of expert group gid: its GU epilogues'
// arrivals, then the release of its Down B image.
__device__ __forceinline__ uint32_t *group_done_word(uint8_t *arena, int g) {
  return cnt(arena, kCntGroupDone + (g >> 5)) + (g & 31);
}
__device__ __forceinline__ uint32_t *sh_q_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShQ) + blk;
}
// Slab epilogues per group (the group word's first target): the 8 slabs of the rank slice; the
// group's Down B image is released by a ninth arrival.
constexpr uint32_t kGroupDoneTarget = uint32_t(kGuTcSlabs);
constexpr uint32_t kGroupImgTarget = kGroupDoneTarget + 1u;
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(a), "r"(v)
               : "memory");
  return old;
}
// Cache hint: the 128-B line at p (128-B aligned) of a per-call arena scratch region is dead for
// the rest of the call -- L2 drops it without writing it back, and its bytes are undefined until
// they are written again. Issued only after the line's last reader in the call completed (each
// discard point states its lines' last reader), and only on scratch whose readers in a later call
// are released through a counter or barrier after that call's writer, never on records that
// their readers poll by epoch tag.
__device__ __forceinline__ void l2_discard(const void *p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}
// Keep completed FC2 image bytes readable until the next use of the workspace.
__device__ __forceinline__ void release_down_image_line(const void *p) {
  asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(p) : "memory");
}


// z = x + r of bf16 words xa, xb (lo halves, hi halves as f32x2): norm_sum_sq_quad's z values
// without the squares (the same add.rn.f32x2 of the same operands, so bitwise its z0 .. z3).
__device__ __forceinline__ void norm_z_quad(uint32_t xa, uint32_t xb, uint32_t ra, uint32_t rb,
                                            float &z0, float &z1, float &z2, float &z3) {
  asm("{ .reg .b64 vxl, vxh, vrl, vrh, vzl, vzh;\n"
      "  mov.b64 vxl, {%4, %5};\n"
      "  mov.b64 vxh, {%6, %7};\n"
      "  mov.b64 vrl, {%8, %9};\n"
      "  mov.b64 vrh, {%10, %11};\n"
      "  add.rn.f32x2 vzl, vxl, vrl;\n"
      "  add.rn.f32x2 vzh, vxh, vrh;\n"
      "  mov.b64 {%0, %2}, vzl;\n"
      "  mov.b64 {%1, %3}, vzh;\n"
      "}"
      : "=f"(z0), "=f"(z1), "=f"(z2), "=f"(z3)
      : "f"(bf16_lo(xa)), "f"(bf16_lo(xb)), "f"(bf16_hi(xa)), "f"(bf16_hi(xb)), "f"(bf16_lo(ra)),
        "f"(bf16_lo(rb)), "f"(bf16_hi(ra)), "f"(bf16_hi(rb)));
}

// The NVFP4 image of n (the token-parallel layer's NVFP4 row image with the N-token row pitch).
// row_amax: the thread's maximum of |n| over its four groups; the group's n values are re-read as
// the BF16 words that norm_token_n left in the thread's own x-row slot of the group (its last
// reader of those bytes), one group per round of a rolled loop: this code runs once per layer on
// the NORM CTAs, fetched cold into the instruction cache, so code size matters more than issue
// rate.
__device__ __forceinline__ void norm_token_nvfp4_n(uint8_t *arena, int t, const uint8_t *smem,
                                                   float row_amax, float *red, int tid, int lane,
                                                   int warp, bool active) {
  if (active) {
    float m = warp_max(row_amax);
    if (lane == 0)
      red[8 + warp] = m;
    named_sync(3, kG);
    float amax = red[8];
#pragma unroll
    for (int w = 1; w < kG / 32; ++w)
      amax = fmaxf(amax, red[8 + w]);
    const float s = nvfp4_row_scale(amax), inv_s = nvfp4_inv_row_scale(s);
    uint8_t *row = arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride;
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 nv = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint32_t nw[4] = {nv.x, nv.y, nv.z, nv.w};
      float z[8];
      float n_amax = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        z[2 * j] = bf16_lo(nw[j]);
        z[2 * j + 1] = bf16_hi(nw[j]);
        n_amax = fmaxf(n_amax, fmaxf(fabsf(z[2 * j]), fabsf(z[2 * j + 1])));
      }
      const float bmax = fmaxf(n_amax, __shfl_xor_sync(0xffffffffu, n_amax, 1));
      const uint32_t sf = nvfp4_block_scale(bmax, inv_s);
      *reinterpret_cast<uint32_t *>(row + elem0 / 2) = nvfp4_codes8(z, nvfp4_code_mul(sf, s));
      if ((tid & 1) == 0)
        row[m3moe::arena::kXq4ScaleOff + elem0 / 16] = uint8_t(sf);
    }
    if (tid == 0)
      *reinterpret_cast<float *>(row + m3moe::arena::kXq4TokScaleOff) = s;
  }
}

// NORM of token t (the token-parallel layer's NORM with the N-token arena as destination):
// z = x + r, residual_out = BF16(z), rs = torch's reciprocal-root statistic, n = BF16((z rs)
// (1 + gamma)) -> the BF16 row (router), the MXFP8 image xq / scales (shared expert), the NVFP4
// image xq4 (routed experts); the rows x (kNormXOff), r (kNormResOff) and gamma (kNormGammaOff)
// are in smem (gamma behind nin_bar + 16; r landed: the caller waited the token's phase of
// nin_bar + 8). kNr is false in this segment's NVFP4 instances (their NORM publishes every row
// under kCntNormDone).
// An active thread (tid < kG) owns the four 8-element groups elem0 = 8 tid + 1792 i (i < 4) of
// the row. This code runs once per layer on the NORM CTAs (the MoE front's critical path), fetched
// cold into the instruction cache, so each pass is a rolled loop over the groups (code size matters
// more than issue rate): the sum of squares (the squares' accumulators take the groups in order
// 0 .. 3), then one pass per group that recomputes the group's z = x + r from the smem rows (the
// same add.rn of the same operands as the sum of squares, so the same z) and makes its
// residual_out, n, MXFP8 and the n words for the NVFP4 pass (left in the thread's own x-row slot of
// the group, which no other thread reads), then the NVFP4 pass.
template <bool kNr>
__device__ __forceinline__ void norm_token_n(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t nin_bar_s) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;

  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  if (active) {
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + kNormResOff + elem0 * 2);
      float z[8];
      norm_sum_sq_quad(x.x, x.y, r.x, r.y, z[0], z[1], z[2], z[3], zsq[0], zsq[1]);
      norm_sum_sq_quad(x.z, x.w, r.z, r.w, z[4], z[5], z[6], z[7], zsq[2], zsq[3]);
    }
    // The x-row records (norm_row_n's generic stores into kNormXOff) and this thread's x / r reads
    // precede later async-proxy copies into those bytes (router / shared-GU staging). The fence
    // stands here, ahead of the residual_out global stores below, so that its MEMBAR.ALL.CTA does
    // not wait for those stores; the thread's later accesses of its x / r slots (the per-group
    // pass below re-reads them and leaves its n words in its x slots) are ordered before those
    // copies by the task's closing fence and barrier (below), as are every other store's.
    fence_proxy_async();
  }
  // Every active thread forms rs itself from the seven warp sums (the same loads, order and
  // rounding as thread 0's: bitwise the same value), so the n rows do not wait for a serial sum by
  // thread 0 and a broadcast barrier; thread 0 still publishes the rs record.
  float rs = 0.f;
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG);
    {
      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      rs = gemma_rs_mean(mean, kRmsNormEps);
      if (tid == 0)
        publish_norm_factor(arena, t, rs, epoch);
    }
  } else {
    // Threads kG.. wrote x-row records into kNormXOff (norm_row_n) with generic stores; later
    // async-proxy copies (router / shared-GU staging) overwrite those bytes: proxy fence on the
    // writing side, ordered before the copies by the barriers that follow.
    fence_proxy_async();
  }
  // No barrier here (it only broadcast thread 0's rs); the token's closing consumer barrier
  // below still follows every thread's fences and stores before thread 0's releases.

  mbar_wait(nin_bar_s + 16, 0);
  float row_amax = 0.f; // max |n| over the thread's groups (the NVFP4 row scale)
  if (active) {
    // residual_out = BF16(z) straight from the registers (one 16-B store per group), no smem
    // staging and no bulk store: the token's closing consumer barrier and tid 0's
    // fence.proxy.async.global + kCntNormDone release publish these rows as they publish the xq /
    // xq4 / n images (the readers: OWNER / TAIL behind the kCntNormDone acquire, the next layer
    // behind the norm stamp, which the producer thread publishes after the CTA's acquire of
    // kCntNormDone).
    uint16_t *const yrow = reinterpret_cast<uint16_t *>(a.residual_out) + size_t(t) * kH;
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + kNormResOff + elem0 * 2);
      float z[8];
      norm_z_quad(x.x, x.y, r.x, r.y, z[0], z[1], z[2], z[3]);
      norm_z_quad(x.z, x.w, r.z, r.w, z[4], z[5], z[6], z[7]);
      *reinterpret_cast<uint4 *>(yrow + elem0) =
          make_uint4(pack_bf16x2(z[0], z[1]), pack_bf16x2(z[2], z[3]), pack_bf16x2(z[4], z[5]),
                     pack_bf16x2(z[6], z[7]));
      const uint4 gv = *reinterpret_cast<const uint4 *>(smem + kNormGammaOff + elem0 * 2);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t nw[4];
      float n_amax = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g0 = __fadd_rn(1.f, bf16_lo(gw[j])), g1 = __fadd_rn(1.f, bf16_hi(gw[j]));
        const float n0 = __fmul_rn(__fmul_rn(z[2 * j], rs), g0);
        const float n1 = __fmul_rn(__fmul_rn(z[2 * j + 1], rs), g1);
        nw[j] = pack_bf16x2(n0, n1);
        z[2 * j] = bf16_lo(nw[j]);
        z[2 * j + 1] = bf16_hi(nw[j]);
        n_amax = fmaxf(n_amax, fmaxf(fabsf(z[2 * j]), fabsf(z[2 * j + 1])));
      }
      // The BF16 row n for the router (the router of the token-parallel layer recomputes these
      // values from x, r, rs and gamma; the same products and rounding), split-major: elements
      // 1792 i + 8 tid .. + 7 are K split i (the router stages a token tile of a split as one
      // copy).
      *reinterpret_cast<uint4 *>(arena + arena::n_split_off(i, t) + size_t(8 * tid) * 2) =
          make_uint4(nw[0], nw[1], nw[2], nw[3]);
      // the group's n words for the NVFP4 pass, in this thread's own x-row slot of the group (its
      // x values were read above, for the last time)
      *reinterpret_cast<uint4 *>(smem + kNormXOff + elem0 * 2) =
          make_uint4(nw[0], nw[1], nw[2], nw[3]);
      row_amax = fmaxf(row_amax, n_amax);
      float amax = fmaxf(n_amax, __shfl_xor_sync(0xffffffffu, n_amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const int e = mx_exponent_bf16_value(amax);
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t words[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int z0 = 4 * j;
        const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(z[z0], mul), __fmul_rn(z[z0 + 1], mul));
        const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(z[z0 + 2], mul), __fmul_rn(z[z0 + 3], mul));
        words[j] = (p01 | (p23 << 16)) & mask;
      }
      const int group = 56 * i + (tid >> 2), quarter = tid & 3;

      // The MXFP8 row at the shared GU's staging pitch (eight consecutive tokens are one copy).
      uint32_t *dst = reinterpret_cast<uint32_t *>(arena + arena::xq_pitched_off(t) + group * 32);
      const int word = 4 * (quarter & 1) + (quarter >> 1);
      dst[word] = words[0];
      dst[word + 2] = words[1];
      if (quarter == 0)
        arena[m3moe::arena::kXqScales + size_t(t) * m3moe::arena::kXqScalesTok + group] =
            uint8_t(mx_scale_byte(e));
    }
  }

  norm_token_nvfp4_n(arena, t, smem, row_amax, red, tid, lane, warp, active);
  // Every generic access of the token's NORM rows in smem (the gamma reads above included) precedes
  // the async-proxy copies that later overwrite them (the router's staging, issued right after the
  // phase by a router job's kAcqTid without a further barrier).
  fence_proxy_async();
  consumer_sync();
  if (tid == 0) {
    fence_proxy_async_global(); // the release follows the Y / image stores across the barrier
    // The ROUTER phase's gate (kCntNormDone), covering every thread's stores (ordered by the
    // barrier above). The norm stamp (the next layer's) is not published here: its st.release
    // (a second MEMBAR.GPU + ERRBAR sequence, which waits for this RMW) would hold thread 0 -- and,
    // behind phase_norm's closing barrier, every consumer warp -- before the CTA's router job; the
    // producer thread publishes it after the CTA's NORM-done acquire (producer_lane, gb_normacq).
    red_release_gpu_add(cnt(arena, kCntNormDone), 1u);
  }
}

// An all-gather record into a row: three bf16 pairs, or one for the sixth record of a group.
__device__ __forceinline__ void put_rec(uint32_t *dst, int rec, uint64_t lo, uint64_t hi) {
  dst[0] = uint32_t(lo);
  if (rec % ia::kAgRecPerGroup != ia::kAgRecPerGroup - 1) {
    dst[1] = uint32_t(lo >> 32);
    dst[2] = uint32_t(hi);
  }
}

// ---- NORM task: the attention output row of token t from the IA arena's all-gather records ----
// The owners' records of the token in the instance's owner geometry (ia::AttnOwners: the attention
// ranks 1..7, 1024 rows each; AttnOwnersOfCall::inbox2_off) into the x row at kNormXOff (records
// are polled on the epoch tag); the call's last layer also stores the other owners' slices into
// attn_out (this rank's slice is the attention kernel's; rank 0 owns none, so it stores every
// slice).
using AttnOwnersOfCall = ia::AttnOwners<ia::attn_owner_count(m3batch::seg::kThisSegment)>;
__device__ __forceinline__ void norm_row_n(const Args &a, uint32_t epoch, int t, uint8_t *smem,
                                           int tid, bool out_slices) {
  using Owners = AttnOwnersOfCall;
  constexpr int kRecs = Owners::kAgRecPerTok, kGrp = ia::kAgRecPerGroup;
  constexpr int kTotal = Owners::kCount * kRecs;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  const uint8_t *addr[kPer];
  int elem[kPer], rec[kPer];
  uint32_t valid = 0u, remote = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int k = i / kRecs, r = i - k * kRecs, owner = Owners::kFirst + k;
    const int g = r / kGrp;
    addr[j] = a.ia_arena + Owners::inbox2_off(epoch, owner, t, r);
    elem[j] = Owners::row0(owner) + g * 32 + (r - g * kGrp) * 6;
    rec[j] = r;
    if (i < kTotal)
      valid |= 1u << j;
    if (owner != a.rank)
      remote |= 1u << j;
  }
  uint64_t lo[kPer], hi[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u)
      ld_rec(addr[j], lo[j], hi[j]);
  uint32_t pending = valid;
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((miss >> j) & 1u)
        ld_rec(addr[j], lo[j], hi[j]);
    pending = miss;
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u) {
      put_rec(reinterpret_cast<uint32_t *>(smem + moe::kNormXOff + elem[j] * 2), rec[j], lo[j],
              hi[j]);
      if (out_slices && ((remote >> j) & 1u))
        put_rec(reinterpret_cast<uint32_t *>(a.attn_out + size_t(t) * kH + elem[j]), rec[j], lo[j],
                hi[j]);
    }
}

// The NORM phase on the consumer warps: one token per CTA at most (one claim per CTA, made
// by thread 0 at entry on the segment's NORM ticket word); the residual row is bulk-copied
// by tid 0 (nin_bar + 8), the attention row decoded by all, then norm_token_n. The residual rows
// are released by the attention kernel's X-ready counter lines of the call's request count's set
// (ia::x_ready_arrivals(N) arrivals per call on each replica line; the IA arena carries the same
// use count as this arena). gb_rtgo: the router pages' go barrier (count 1, one phase per call,
// initialised at entry by thread 0). tid 0 arrives once in the NORM phase: right after the CTA's
// NORM task's loads have landed (the attention row's records in smem, the residual row's copy
// complete: the consumer barrier and the residual wait before norm_token_n), or, for a CTA without
// a NORM task, when its claim returns past N. A router job's producer waits phase 0 before it
// issues the job's four page copies (router_job_producer), so those 114.7 KB do not share the SM's
// L2 -> SM path with the CTA's own NORM loads, which gate every router job (kCntNormDone). A
// scheduling edge only: no data is published through it.
__shared__ __align__(8) uint64_t gb_rtgo;
// The CTA's NORM-done acquire is complete (count 1, one phase per call): arrived by kAcqTid
// right after its relaxed poll of kCntNormDone reached N and its fence.acquire.gpu (the ROUTER
// phase's first task: router_block's acquire_stage0 or norm_wait); waited (acquire.cta) by the
// NVFP4 producer thread before its shared-expert L2 prefetch / gather-mode xq4 copies (its own
// fence.proxy.async.global follows, in gu_unit_producer) and by PACK's thread 0 before its loads,
// instead of each polling the counter line itself; also by the producer thread of either
// instance before it publishes the norm stamp of the CTA's NORM token.
__shared__ __align__(8) uint64_t gb_normacq;
// The CTA's NORM ticket and its first read of the X-ready line, taken by thread 0 at entry
// together with the CTA's epoch / use-count reads (one round trip; read by thread 0 in phase_norm).
__shared__ uint32_t gb_norm_pre;
__shared__ uint32_t gb_xready;
// Returns the number of NORM tokens this CTA ran (0 or 1; uniform). kNr: as norm_token_n's.
template <bool kNr>
__device__ __forceinline__ uint32_t phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                               uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                               int warp, uint32_t nin_bar_s, bool last_layer,
                                               uint32_t pre_ticket, uint32_t xready0) {
  const int n = a.tokens;
  if (tid == 0) {
    // The CTA's single NORM ticket (pre_ticket) was claimed by this thread at entry (moeb_body),
    // in flight together with the CTA's epoch / use-count reads and the first read of the X-ready
    // line (xready0): an atomic on this grid's own per-call ticket line (pre-wait rule: records,
    // counters and smem of its own grid), whose reset by the slot's previous user completed before
    // this kernel started (its predecessor-but-one has completed at start).
    // X rows released (every replica line; the first suffices): the entry read, re-polled until the
    // target, then the acquire (the fence follows the relaxed read that observed the target).
    const uint32_t *line =
        reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(a.requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    uint32_t xr = xready0;
    while (static_cast<int32_t>(xr - ia::x_ready_arrivals(n) * epoch_b) < 0) {
      __nanosleep(32);
      xr = ld_relaxed_gpu(line);
    }
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  // gamma (nin_bar + 16) is waited by norm_token_n before its first gamma read and by
  // every consumer thread at the end of this phase, not before the row loads. One NORM claim
  // per CTA. N <= kNMax < kGrid (static_assert below): the kGrid CTAs' single claims return tickets
  // 0 .. kGrid - 1, so every token t < N is held by exactly one CTA after its first claim, and a
  // second claim could only return a ticket >= kGrid > N. Every thread takes the ticket from
  // gb_norm_pre (passed in; written by thread 0 before the entry __syncthreads), and the attention
  // rows are self-validating 16-B records (norm_row_n polls each on its epoch tag), so no barrier
  // is needed behind thread 0's X-ready acquire, which orders only thread 0's own residual-row copy
  // (issued below by thread 0, after it). The call's last layer keeps the barrier: its NORM also
  // stores the other owners' slices into attn_out (out_slices), which stay behind the X-ready
  // acquire.
  if (last_layer)
    consumer_sync();
  const int t = int(pre_ticket);
  if (t < n) {
    if (tid == 0) {
      mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
      bulk_g2s(smem_u32(smem + kNormResOff), a.residual_in + size_t(t) * kH, kH * 2, nin_bar_s + 8);
    }
    norm_row_n(a, epoch, t, smem, tid, last_layer);
    consumer_sync();
    mbar_wait(nin_bar_s + 8, 0u); // the CTA's only residual copy of the call
    if (tid == 0)                 // this CTA's NORM loads have landed
      mbar_arrive(smem_u32(&gb_rtgo));
    norm_token_n<kNr>(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s);
    consumer_sync();
  }
  // (A CTA without a NORM task arrived on gb_rtgo at entry.)
  // gamma landed (phase 0 of nin_bar[2]) in every CTA before it leaves the phase: the router /
  // shared-GU staging copies overwrite those bytes, and the Down phase re-arms that barrier (buffer
  // 1's images, phases 1 + j) only after the table barrier, which follows this wait.
  mbar_wait(nin_bar_s + 16, 0);
  return t < n ? 1u : 0u;
}
static_assert(m3batch::seg::ThisRange::kNMax < kGrid,
              "one NORM / ROUTE claim per CTA covers every token of the segment's calls");

constexpr uint32_t kRtPitch = uint32_t(kRouterK) * 2u + 16u;    // 3600
constexpr uint32_t kRtBufBytes = uint32_t(kTokTile) * kRtPitch; // 28800
static_assert((kRtPitch / 4u) % 32u == 4u && kRtPitch % 16u == 0u && kRtBufBytes % 16u == 0u &&
                  moe::kBigOff + 2u * kRtBufBytes <= moe::kBigOff + moe::kBigBytes,
              "two router staging buffers fit the big region, bank-spread token rows");
// The staging buffers of a router job: kRtBig in the big region, then one over each of the job's
// kRingSlots ring slots (router_block); one mbarrier each (gb_rt_bar).
constexpr int kRtBig = 2, kRtStage = kRtBig + 2;
// The eight warps' partial logits of the CTA's staged tile g go to fold bank g & 1 (bank 1 at
// kFoldOff + 8 KB): tile g + 1 writes the other bank, and tile g + 2 writes this one only after the
// consumer barrier of tile g + 1, which the fold readers of tile g reach after their reads; so one
// barrier per tile (after the partial stores) orders the fold. A staging buffer's next copy (big
// buffer k for tile k + kRtStage, router_block) follows the consumer barrier of tile k, which every
// thread reaches after its B-fragment loads of tile k (their registers feed the partial stores).
constexpr uint32_t kRtFoldBankFloats = 2048u;
static_assert(kRtFoldBankFloats * 4u >= uint32_t(kConsumerWarps) * 128u * 4u &&
                  2u * kRtFoldBankFloats * 4u <= moe::kFoldBytes,
              "two router fold banks of eight warp partials fit the fold region");
struct RouterA {
  uint4 h0[7], h1[7];
};
__device__ __forceinline__ void router_load_a(const Ring &ring, uint32_t item0, int warp, int lane,
                                              RouterA &ra) {
  // Each page's seven fragment loads right after its own full wait (pages in issue order),
  // so the loads of the first pages overlap the later pages' arrival.
  const auto page_s = [&](int p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  };
  const uint32_t p0 = page_s(0);
#pragma unroll
  for (int i = 0; i < 7; ++i)
    ra.h0[i] = router_a_frag(p0, warp * 7 + i, lane);
  const uint32_t p1 = page_s(1);
#pragma unroll
  for (int i = 0; i < 7; ++i)
    ra.h1[i] = router_a_frag(p1, warp * 7 + i, lane);
}
// The job's NORM-done acquire (norm_acquired false: the phase's first task) is kAcqTid's here: tid
// 0 (the staging copies' issuer) waits kCntNormDone, fence.acquire.gpu, fence.proxy.async.global,
// then issues the staging copies of tiles 0 / 1. A CTA that ran a NORM token (norm_first: its own
// token is among the last ones the counter waits for) does that before the A-fragment loads, which
// the other warps run meanwhile; a CTA without one (idle until the counter completes) loads its A
// fragments first. The other consumer threads read NORM's rows only through the staged copies
// (behind the staging barriers) in this job, and every later phase's reads of them follow this
// job's tile consumer barriers, which follow tid 0's acquire and proxy fence. kNr is false in this
// segment's NVFP4 instances.
template <bool kNr>
__device__ __forceinline__ void
router_block(const Args &a, uint8_t *arena, uint32_t epoch, uint32_t job, uint8_t *smem, int tid,
             int lane, int warp, const Ring &ring, uint32_t item0, bool norm_acquired,
             bool norm_first, uint32_t rt_bar_s, uint32_t &nrow_use) {
  const int blocks = (a.tokens + kRouterBlock - 1) / kRouterBlock;
  const int blk = int(job) % blocks, tj = int(job) / blocks; // (tile, split) job index 0..95
  const int tile = tj >> 2, split = tj & 3;
  const int t0 = blk * kRouterBlock, t1 = min(t0 + kRouterBlock, a.tokens);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  const uint32_t raw_s = smem_u32(smem);
  // Staging: token tile k of the job (tokens t0 + 8 k ..) goes to buffer rt_buf(k) of kRtStage:
  // buffers 0 / 1 in the big region, buffers 2 .. 5 over the job's four ring slots (items item0 ..
  // item0 + 3: the router pages, dead once every consumer thread's A-fragment loads are behind its
  // proxy fence and the consumer barrier below; the slots return to the producer only after the
  // job, through the caller's sfa / mma arrivals). Tiles 0 / 1 are staged by tid 0 after its
  // NORM-done acquire, tiles 2 .. 5 after that barrier, tile k + kRtStage (big buffer k reused:
  // k < 2) after tile k's consumer barrier, which follows every thread's reads of the buffer for
  // tile k and its proxy fence. Barrier rt_bar[b] per buffer, phase k / kRtStage for tile k: a
  // router job is its CTA's first and only ROUTER-phase task (static_assert at moeb_body: nrow_use
  // == 0 at entry), so every rt_bar[b] starts the job at phase 0. One bulk copy per tile (tid 0):
  // the eight rows of split `split` are consecutive in the split-major n rows at the staging pitch
  // (kRtPitch == kNSplitPitch), written by NORM.
  static_assert(kRouterBlock / kTokTile <= 2 * kRtStage && kRtBufBytes <= kRingSlotBytes &&
                    kRingSlotBytes % 128u == 0u && moe::kRingOff % 128u == 0u,
                "a job uses at most two passes through the four staging buffers");
  const int ntiles = (t1 - t0) / kTokTile;
  const auto rt_buf = [&](int k) { return k < kRtStage ? k : k - kRtStage; };
  const auto rt_addr = [&](int b) {
    return b < kRtBig ? raw_s + moe::kBigOff + uint32_t(b) * kRtBufBytes
                      : ring.ring_s + ((item0 + uint32_t(b - kRtBig)) % uint32_t(kRingSlots)) *
                                          kRingSlotBytes;
  };
  const auto stage = [&](int k) { // tid 0 only
    const uint32_t bar = rt_bar_s + 8u * uint32_t(rt_buf(k));
    mbar_arrive_expect_tx(bar, kRtBufBytes);
    bulk_g2s(rt_addr(rt_buf(k)), arena + arena::n_split_off(split, t0 + k * kTokTile), kRtBufBytes,
             bar);
  };
  static_assert(size_t(kRtPitch) == arena::kNSplitPitch && kRouterK * 4 == kH,
                "the split-major n rows are one bulk copy per token tile at the staging pitch");
  const auto acquire_stage0 = [&]() {
    if (tid == kAcqTid) {
      if (!norm_acquired) {
        wait_count(arena, kCntNormDone, uint32_t(a.tokens));
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_arrive(smem_u32(&gb_normacq)); // the CTA's NORM-done acquire is complete
      }
      for (int k = 0; k < kRtBig && k < ntiles; ++k)
        stage(k);
    }
  };
  RouterA ra;
  if (norm_first) {
    acquire_stage0();
    router_load_a(ring, item0, warp, lane, ra);
  } else {
    router_load_a(ring, item0, warp, lane, ra);
    acquire_stage0();
  }
  // The job's ring slots become staging buffers 2 .. 5: this thread's generic reads of them (its A
  // fragments, above) precede its proxy fence, and the barrier orders every thread's fence before
  // tid 0's async-proxy copies into them (tid 0 issues them after its NORM-done acquire above).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    for (int k = kRtBig; k < kRtStage && k < ntiles; ++k)
      stage(k);
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    const int kt = (tt - t0) / kTokTile;
    const uint32_t gi = nrow_use + uint32_t(kt), buf = gi & 1u; // buf: the fold bank
    mbar_wait(rt_bar_s + 8u * uint32_t(rt_buf(kt)), uint32_t(kt / kRtStage) & 1u);
    uint32_t b0[2][7], b1[2][7];
    const uint32_t bufs = rt_addr(rt_buf(kt));
    const auto ldm = [&](int j) {
      const int m = lane >> 3, r = lane & 7;
      const int s = 2 * j + (m >> 1), p = s / 7, i = s - 7 * (s / 7);
      const uint32_t addr = bufs + uint32_t(r) * kRtPitch +
                            uint32_t(p * kRouterPageK + (warp * 7 + i) * 16) * 2u +
                            16u * uint32_t(m & 1);
      uint32_t d0, d1, d2, d3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                   : "r"(addr));
      b0[(2 * j) / 7][(2 * j) % 7] = d0;
      b1[(2 * j) / 7][(2 * j) % 7] = d1;
      b0[(2 * j + 1) / 7][(2 * j + 1) % 7] = d2;
      b1[(2 * j + 1) / 7][(2 * j + 1) % 7] = d3;
    };
    float accp[2][4] = {};
    float accq[7][4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j)
      ldm(j);
#pragma unroll
    for (int i = 0; i < 7; ++i)
      hmma_bf16(accp[i & 1], ra.h0[i], b0[0][i], b1[0][i]);
#pragma unroll
    for (int j = 4; j < 7; ++j)
      ldm(j);
#pragma unroll
    for (int i = 0; i < 7; ++i)
      hmma_bf16(accq[i], ra.h1[i], b0[1][i], b1[1][i]);
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float page1 =
          __fadd_rn(__fadd_rn(__fadd_rn(accq[0][r], accq[1][r]), __fadd_rn(accq[2][r], accq[3][r])),
                    __fadd_rn(__fadd_rn(accq[4][r], accq[5][r]), accq[6][r]));
      acc[r] = __fadd_rn(__fadd_rn(accp[0][r], accp[1][r]), page1);
    }
    float *const fb = fold + buf * kRtFoldBankFloats;
    router_store_partial(fb, warp, lane, acc);
    // This thread's generic reads of staging buffer rt_buf(kt) precede the async-proxy refills
    // behind the tile's consumer barrier: the buffer's next copy by tid 0 (a big buffer,
    // kt < kRtBig, whose tile kt + kRtStage exists) and, after the job's last tile, the slots' next
    // copies by the producer and every later async-proxy write into the staged buffers. Only those
    // tiles fence: a fence orders every earlier generic access of the thread (the reads of the
    // tiles staged in between too), so the last tile's fence covers the slots (buffers 2 .. 5) and
    // the other tiles' buffers, which no async-proxy write reaches inside the job; the fold banks
    // are generic-only within the job (the barrier orders them). The fence (MEMBAR.ALL.CTA +
    // FENCE.VIEW.ASYNC.S) is thus off the other tiles' path, where it would also wait for the
    // previous tile's record stores. It is issued after the partial stores, which consume the HMMA
    // results, so that ptxas keeps its MEMBAR behind the HMMAs (a fence that only follows the HMMAs
    // in the source may be scheduled ahead of all 28).
    if (kt + kRtStage < ntiles || tt + kTokTile >= t1)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
    // Big buffer rt_buf(kt) (kt < kRtBig) reused for tile kt + kRtStage: every thread's reads of it
    // for tile kt precede its proxy fence and the barrier above.
    if (tid == 0 && kt + kRtStage < ntiles)
      stage(kt + kRtStage);
    if (tid < kTokTile * kRouterTileExperts) {
      const int k = tid >> 4, e = tid & 15;
      const float v = router_fold_partial(fb, k, e);
      router_record_store(
          reinterpret_cast<uint64_t *>(arena + arena::router_part_off(split, tt + k)) +
              tile * kRouterTileExperts + e,
          v, epoch);
    }
  }
  // The last tile's fold reads (the fold bank only) are ordered before that bank's next writer (the
  // FIN rows / shared folds, many consumer barriers later) by the ROUTE block's barrier; the job's
  // ring slots were last read before the last tile's barrier above, after which the caller releases
  // them (without a barrier of its own).
  nrow_use += uint32_t((t1 - t0) / kTokTile);
}

// ---- ROUTE task: token t's top-4 from the four split records -----------------------------------
// The token-parallel layer's route of a token on the N-token planes; the route record {ids01,
// ids23, w0, epoch} {w1, w2, w3, epoch} and route_ids[t]. prefetch_gu (NVFP4 instance): after the
// route records, lanes 0..3 of warp 0 put the four selected expert ids into candidate_sm[0..3] (its
// last reader is warp 0's merge above), and after the task's closing barrier every consumer thread
// issues prefetch.global.L2 of its share of the experts' first 184,320 GU bytes (page 0 of slabs
// 0..7: the first page of each of the expert's eight slab units, contiguous in the packer's
// page-major layout; every ROUTE task, the router CTAs' too, takes the whole window), while the
// HBM is nearly idle between the router pages and the TABLE; the GU
// producers' evict_first copies then find those pages in L2. A cache hint only (weak; plan
// constants): no data, order or synchronisation depends on it. The eight slabs share the front
// window with the shared expert's prefetch; the window stays one page per slab, since lines
// prefetched further ahead leave L2 before their use.
__device__ __forceinline__ void route_task(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                           uint8_t *smem, int tid, int lane, int warp,
                                           bool prefetch_gu) {
  const int e0 = 2 * tid;
  const bool live = tid < kExperts / 2;
  float bv[2] = {0.f, 0.f};
  if (live) {
    bv[0] = a.bias[e0];
    bv[1] = a.bias[e0 + 1];
  }
  float *p_sm = reinterpret_cast<float *>(smem + kBigOff);
  uint32_t *key_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteKeyOff);
  uint32_t *candidate_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kWarpRouteIdOff);
  float logits[2] = {0.f, 0.f};
  if (live) {
    constexpr size_t kPlane = size_t(kExperts); // the token's four split planes follow each other
    const uint64_t *part =
        reinterpret_cast<const uint64_t *>(arena + arena::router_part_off(0, t)) + e0;
    static_assert(m3moe::arena::router_part_off(1, 0) - m3moe::arena::router_part_off(0, 0) ==
                      kPlane * 8,
                  "split planes of one token");
    uint64_t records[2][4];
#pragma unroll
    for (int split = 0; split < 4; ++split)
      router_record_load_pair(part + split * kPlane, records[0][split], records[1][split]);
    bool missing;
    do {
      missing = false;
#pragma unroll
      for (int split = 0; split < 4; ++split)
        if (uint32_t(records[0][split] >> 32) != epoch ||
            uint32_t(records[1][split] >> 32) != epoch) {
          router_record_load_pair(part + split * kPlane, records[0][split], records[1][split]);
          missing = true;
        }
    } while (missing);
#pragma unroll
    for (int it = 0; it < 2; ++it)
      logits[it] = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(uint32_t(records[it][0])),
                                                 __uint_as_float(uint32_t(records[it][1]))),
                                       __uint_as_float(uint32_t(records[it][2]))),
                             __uint_as_float(uint32_t(records[it][3])));
  }
  uint32_t local_key[2] = {0u, 0u};
  if (live) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const float p = sigmoid_f32(logits[it]);
      p_sm[e0 + it] = p;
      local_key[it] = mono_key(__fadd_rn(p, bv[it]));
    }
  }
  const bool second0 = local_key[1] > local_key[0];
  uint32_t hi_key = second0 ? local_key[1] : local_key[0],
           lo_key = second0 ? local_key[0] : local_key[1];
  uint32_t hi_id = uint32_t(e0 + (second0 ? 1 : 0)), lo_id = uint32_t(e0 + (second0 ? 0 : 1));
#pragma unroll
  for (int k = 0; k < kTopExperts; ++k) {
    const uint32_t wmax = __reduce_max_sync(0xffffffffu, hi_key);
    const uint32_t winner = __reduce_min_sync(0xffffffffu, hi_key == wmax ? hi_id : 0xffffffffu);
    if (lane == k) {
      key_sm[warp * kTopExperts + k] = wmax;
      candidate_sm[warp * kTopExperts + k] = winner;
    }
    if (winner == hi_id) {
      hi_key = lo_key;
      hi_id = lo_id;
      lo_key = 0u;
    }
  }
  consumer_sync();
  if (warp == 0) {
    uint32_t key = key_sm[lane];
    const uint32_t candidate_expert = candidate_sm[lane];
    float mine = 0.f;
    int ids[kTopExperts];
#pragma unroll
    for (int k = 0; k < kTopExperts; ++k) {
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, key);
      const uint32_t cand = key == wmax ? candidate_expert : 0xffffffffu;
      const int idx = int(__reduce_min_sync(0xffffffffu, cand));
      if (candidate_expert == uint32_t(idx))
        key = 0u;
      ids[k] = idx;
      if (lane == k)
        mine = p_sm[idx];
    }
    const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
    const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
    const float ssum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
    const float norm = ssum > 0.f ? ssum : 1.f;
    const float w = __fmul_rn(__fdiv_rn(mine, norm), 2.0f);
    const float w0 = __shfl_sync(0xffffffffu, w, 0), w1 = __shfl_sync(0xffffffffu, w, 1);
    const float w2 = __shfl_sync(0xffffffffu, w, 2), w3 = __shfl_sync(0xffffffffu, w, 3);
    if (lane == 0) {
      uint8_t *rec = arena + arena::route_off(t);
      st_rec(rec + 16, __float_as_uint(w1), __float_as_uint(w2), __float_as_uint(w3), epoch);
      st_rec(rec, uint32_t(ids[0]) | (uint32_t(ids[1]) << 16),
             uint32_t(ids[2]) | (uint32_t(ids[3]) << 16), __float_as_uint(w0), epoch);
      if (a.route_ids != nullptr) {
#pragma unroll
        for (int k = 0; k < kTopExperts; ++k)
          a.route_ids[t * kTopExperts + k] = ids[k];
      }
    }
    if (prefetch_gu && lane < kTopExperts)
      candidate_sm[lane] =
          uint32_t(lane == 0 ? ids[0] : (lane == 1 ? ids[1] : (lane == 2 ? ids[2] : ids[3])));
  }
  consumer_sync();
  if (prefetch_gu) {
    constexpr int kLines = int(8u * kGuPage4Bytes / 128u); // slabs 0..7: 1440 per selection
    static_assert(kGuTcSlabs * kGuPage4Bytes % 128u == 0u, "whole lines");
#pragma unroll 1
    for (int i = tid; i < kTopExperts * kLines; i += kConsumerThreads) {
      const int k = i / kLines, l = i - k * kLines;
      const uint8_t *p = a.gu_pages + size_t(candidate_sm[k]) * kGuExpert4Bytes + size_t(l) * 128u;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory");
    }
  }
}
// ---- TABLE: the (token, selection) lists, groups and packed-row offsets, by first entry -------
// Built by every CTA from the N tokens' route records (polled on their epoch tags). Entry i = 4 t +
// s selects expert e(i); count(e) = the popcount of e's token masks; rank(i) = the tokens t' < t of
// e's mask (the stable rank of i in e's list, increasing i). Experts are laid out in the order of
// their first entry (the entry of rank 0): expert e's list starts at the sum of count() of the
// experts whose first entry precedes e's, its groups of kGroupCap tokens are numbered from the sum
// of their ceil(count / 32) (groups numbered by their expert's first entry, an expert's groups
// consecutive) and its packed 8-row sub-blocks start at the sum of their
// ceil(count / 8). Group q of e holds list positions q kGroupCap .. of e. One 32-bit descriptor
// per group (descriptor[gid]): e | (n - 1) << 9 | list0 << 14 | first sub-block << 22. After the
// build, ent[i] holds entry i's group id and pos[i] its row j within the group (list[list0 + j] =
// i), gbase[kExperts] = G, the call's group count.
constexpr uint32_t kTableFieldMask = 511u;
constexpr uint32_t kTableGroupShift = 9u, kTableBlockShift = 18u, kTableWarpShift = 27u;
static_assert(kSegEntCap <= 256u && kExperts <= 512 && kGroupCap == 32 && kConsumerWarps == 8 &&
                  kSegEntCap <= uint32_t(kExperts) &&
                  uint32_t(kTopExperts * m3batch::seg::ThisRange::kNMax) <= kSegEntCap,
              "table fields fit 9 bits; descriptor list0 / sub-block starts fit 8 / 10 bits; eight "
              "warp totals");
__device__ __forceinline__ void build_table(const Args &a, uint8_t *arena, uint32_t epoch,
                                            uint8_t *smem, int tid, int lane, int warp) {
  // Per-expert token masks. Bit t & 31 of tmask[t >> 5][e] is set iff token t selects expert e (a
  // token's four ids are distinct: ROUTE's top-4), so count(e) = the popcount of both halves and
  // entry i = 4 t + s of expert e has the list rank = the popcount of the lower bits.
  uint32_t *tmask = reinterpret_cast<uint32_t *>(smem + kTabMaskOff); // [2][kExperts]
  uint32_t *first_pre = reinterpret_cast<uint32_t *>(smem + kTabCountOff); // [kExperts]
  uint32_t *descriptor = reinterpret_cast<uint32_t *>(smem + kTabEoffOff); // [groups]
  uint32_t *gbase = reinterpret_cast<uint32_t *>(smem + kTabGbaseOff);
  uint32_t *wtot = reinterpret_cast<uint32_t *>(smem + kTabMiscOff); // [kConsumerWarps]
  uint16_t *list = reinterpret_cast<uint16_t *>(smem + kTabListOff);
  uint16_t *pos = reinterpret_cast<uint16_t *>(smem + kTabPosOff);
  uint16_t *ent = reinterpret_cast<uint16_t *>(smem + kTabEntOff);
  const int n = a.tokens, entries = kTopExperts * n;
  static_assert(m3batch::seg::ThisRange::kNMax <= 64 && kSegEntCap <= uint32_t(kConsumerThreads),
                "two 32-token mask halves cover the call; one fill entry per consumer thread");
  // tmask[] was zeroed by every consumer thread before the ROUTE claim (moeb_body);
  // the ROUTE phase's consumer barrier ordered those stores before these atomics.
  for (int t = tid; t < n; t += kConsumerThreads) {
    // The token's first route record (ids), polled on its tag (written by the token's ROUTE task in
    // this call).
    uint32_t a0, a1, a2;
    wait_rec(arena + arena::route_off(t), epoch, a0, a1, a2);
    const int ids[4] = {int(a0 & 0xffffu), int(a0 >> 16), int(a1 & 0xffffu), int(a1 >> 16)};
    uint32_t *mh = tmask + (t >> 5) * kExperts;
    const uint32_t bit = 1u << (t & 31);
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      ent[kTopExperts * t + s] = uint16_t(ids[s]);
      atomicOr(mh + ids[s], bit);
    }
  }
  consumer_sync();
  // Entry tid (one per consumer thread: 4 N <= kSegEntCap <= kConsumerThreads): its expert, the
  // expert's count and the entry's rank. The first entry (rank 0) contributes one packed word of
  // three 9-bit fields: count | ceil(count / 32) << 9 | ceil(count / 8) << 18. A field's call
  // total is at most 4 N <= kSegEntCap <= 256 < 2^9 (summed over distinct experts: count <= its
  // entries, ceil(count / 32) and ceil(count / 8) <= count), so no partial sum carries into the
  // next field; integer sums, so every offset is the sequential scan's value.
  const bool live = tid < entries;
  uint32_t expert = 0u, count = 0u, rank = 0u;
  if (live) {
    expert = ent[tid];
    const int t = tid / kTopExperts;
    const uint32_t m0 = tmask[expert], m1 = tmask[kExperts + expert];
    const uint32_t c0 = uint32_t(__popc(m0));
    count = c0 + uint32_t(__popc(m1));
    rank = t < 32 ? uint32_t(__popc(m0 & ((1u << t) - 1u)))
                  : c0 + uint32_t(__popc(m1 & ((1u << (t - 32)) - 1u)));
  }
  const bool first = live && rank == 0u;
  const uint32_t step = first
                            ? count | (((count + kGroupCap - 1u) / kGroupCap) << kTableGroupShift) |
                                  (((count + 7u) / 8u) << kTableBlockShift)
                            : 0u;
  uint32_t inc = step;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o)
      inc += y;
  }
  // The first entry publishes its warp-exclusive prefix and its warp (bits 27..29) for every entry
  // of its expert; lane 31 the warp total.
  if (first)
    first_pre[expert] = (inc - step) | (uint32_t(warp) << kTableWarpShift);
  if (lane == 31)
    wtot[warp] = inc;
  consumer_sync();
  // Every eight-lane subgroup scans the eight warp totals (lane l: warps 0 .. l % 8); an entry adds
  // its first entry's warp-exclusive prefix to the exclusive prefix of that warp (lane w = the
  // first entry's warp holds it).
  const int wl = lane % kConsumerWarps;
  const uint32_t wsub = wtot[wl];
  uint32_t thru = wsub;
#pragma unroll
  for (int o = 1; o < kConsumerWarps; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, thru, o, kConsumerWarps);
    if (wl >= o)
      thru += y;
  }
  const uint32_t fp = live ? first_pre[expert] : 0u;
  const uint32_t pre = __shfl_sync(0xffffffffu, thru - wsub, int(fp >> kTableWarpShift)) +
                       (fp & ((1u << kTableWarpShift) - 1u));
  if (live) {
    const uint32_t q = rank / uint32_t(kGroupCap), j = rank % uint32_t(kGroupCap);
    const uint32_t list0 = (pre & kTableFieldMask) + q * uint32_t(kGroupCap);
    const uint32_t gid = ((pre >> kTableGroupShift) & kTableFieldMask) + q;
    list[list0 + j] = uint16_t(tid);
    pos[tid] = uint16_t(j);
    ent[tid] = uint16_t(gid); // only this thread reads ent[tid] after the mask barrier
    if (j == 0u) {
      // A nonempty group's list0 and first sub-block are below the call totals (<= 256).
      const uint32_t gn = min(uint32_t(kGroupCap), count - q * uint32_t(kGroupCap));
      const uint32_t blk0 = (pre >> kTableBlockShift) + q * uint32_t(kGroupCap / 8);
      descriptor[gid] = expert | ((gn - 1u) << 9) | (list0 << 14) | (blk0 << 22);
    }
  }
  if (tid == kConsumerWarps - 1) { // lane 7 of warp 0: thru = the call's totals
    const uint32_t groups = (thru >> kTableGroupShift) & kTableFieldMask;
    const uint32_t blocks = thru >> kTableBlockShift;
    // The per-call group words, the Down B images and the packed rows are laid out for the
    // routing bounds of the token capacity (moe_m3_abi.h: sum_e ceil(n_e / 32) <=
    // kDnImgGroupsCap, sum_e ceil(n_e / 8) <= packed_subblocks_cap(kTokCap)).
    if (groups > uint32_t(arena::kDnImgGroupsCap) ||
        blocks > uint32_t(arena::packed_subblocks_cap(kTokCap)))
      __trap();
    gbase[kExperts] = groups;
  }
  // Every consumer thread's earlier generic stores into bytes the producer's bulk copies (async
  // proxy) refill right behind the table barrier (route_task's scratch at kBigOff, ...) are fenced
  // before it.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// Group gid: its expert, token count and padded width (a multiple of 8), its packed block (byte
// offset into arena::kPacked) and the list range, from the group's descriptor.
struct Group {
  int e, n, npad;
  uint32_t list0;
  size_t packed;
};
__device__ __forceinline__ Group group_of(const uint8_t *smem, uint32_t gid) {
  const uint32_t d = reinterpret_cast<const uint32_t *>(smem + kTabEoffOff)[gid];
  Group g;
  g.e = int(d & kTableFieldMask);
  g.n = 1 + int((d >> 9) & 31u);
  g.npad = (g.n + 7) & ~7;
  g.list0 = (d >> 14) & 255u;
  g.packed = arena::kPacked + size_t(d >> 22) * (8u * kPackRowBytes);
  return g;
}

// ---- PACK task: (token t, selection s) -> its group's packed block ------------------------------
// Row j = pos[4 t + s] of the group, K-page-major: K page kp's block of npad x 144 B at kp npad 144
// holds the page's B codes [c 2][grp 4][npad][16 B] (K32 chunk kc = 2 grp + c of K page kp = bytes
// 128 kp + 16 kc of the xq4 row), then its SFB block [npad][16 B] at + npad x 128 (the 16 K16
// scales of K page kp of row j at + npad 128 + 16 j), so that the GU producer streams a page's B
// codes and SFB with ONE bulk copy; s_t at + npad x 4032 + 4 j (28 x 144 = 4032).
constexpr uint32_t kBsfbRowBytes = 128u + 16u; // per token row and K page: B codes, then SFB
// Chunk ch of an entry: ch < 224 code chunk, 224 <= ch < 252 scale chunk kp = ch - 224, ch = 252
// the 4-B s_t; PACK thread t (64 on the producer warps, pack_entry_lane) runs chunks t + 64 k.
constexpr int kPackChunks = kH / 32 + kG16 / 16 + 1; // 253
static_assert(kPackChunks <= kConsumerThreads,
              "an entry's chunks fit one index per consumer thread");

// ---- GU unit: (expert e, slab s, group q) on NVFP4 pages, N = the group's padded width --------
// A = the slab's 28 K256 pages (ring items, the token-parallel layer's page format), B = the
// group's packed rows in the K-page-major layout [kp][c 2][grp 4][npad][16 B] (one bulk copy of
// npad x 144 B per page, B codes and SFB, into a kRsN-slot B ring at kBigOff): K64 group grp of the
// page is the descriptor start + grp npad 16 with LBO 64 npad (the two K32 planes), SBO 128, and
// the same planes read from the start with N = 4 npad are the "stacked" B whose row grp npad + j is
// token j's K64 group grp. Scale factors: SFA per page (the page's 640-B scale groups,
// tc_st_sfa20), SFB per page as well: the page's npad x 16-B SFB block (packed K-page-major by PACK
// behind the page's B codes) rides with the B codes into the B slot (+ npad x 128; on the page's
// full phase with its A copy, a gather unit's warp-built slot on bfull) and warps 4..7 store it
// with the SFA into the slot's SFB bank: columns + 0 .. + 7 the four K64 words of lane = token at
// two-column spacing (odd columns zero; the main MMAs), columns + 8 .. + 11 the stacked SFB (column
// c, lane l = N row 32 c + l = grp npad + j: token j's word of group grp, zero beyond 4 npad or for
// padding tokens). Per page five MMAs: K64 group g of tile 0 (rows 0..127) into acc (N = npad
// columns at kGuAccCol), and one remainder MMA of N = 4 npad: A = the remainder tile (rows 128..159
// of the four groups stacked, virtual row 32 g' + r = page row 128 + r at group g'), B = the
// stacked rows, so that column block g (columns kGuRemCol + g npad .. + npad - 1) holds the right
// partial of group g in rows 32 g .. 32 g + 31 (discarded products elsewhere): the same
// one-FP32-partial-per-group remainder arithmetic as the token-parallel layer, the epilogue adds
// the four partials in group order. TMEM: acc [0, 32), rem [32, 32 + 4 npad), SFA banks [160, 352)
// (kRsN x 32), SFB banks [352, 448) (kRsN x 16); [448, 512) unused by the GU.
constexpr uint32_t kGuAccCol = 0;
constexpr uint32_t kGuRemCol = kGroupCap;                                    // 32 + npad g
constexpr uint32_t kGuSfaCol = kGroupCap * 5;                                // 160
constexpr uint32_t kGuSfbCol = kGuSfaCol + uint32_t(kRsN) * moe::kTcSfaBank; // 352
constexpr uint32_t kGuSfbBank = 16u;                          // columns per ring slot
constexpr uint32_t kGuRemSfbOff = 2u * uint32_t(kGuTcGroups); // 8: the stacked SFB columns
// A K page's packed [B codes | SFB] (PACK's per-page layout, one bulk copy into a B slot): the
// npad x 128-B B block, then the npad x 16-B SFB block at + npad x 128.
constexpr uint32_t kBRingOff = moe::kBigOff;                          // kRsN x 4.5 KB B slots
constexpr uint32_t kBSlotBytes = uint32_t(kGroupCap) * kBsfbRowBytes; // npad x 144 B <= 4.5 KB
constexpr uint32_t kGuFoldOff =
    moe::kBigOff + uint32_t(kRsN) * kBSlotBytes; // [256 rows][npad + 1] f32
static_assert(uint32_t(kGuTcPages) * kBsfbRowBytes == uint32_t(kH / 2 + kG16) &&
                  kBSlotBytes % 128u == 0u,
              "the per-page [B | SFB] blocks fill the packed row's codes and scales exactly; B "
              "slots stay 128-B aligned");
// Fold row pitch npad + 1 (odd): the drain's lanes (one row each) and the SwiGLU's tokens hit
// distinct banks (with a pitch of npad, a multiple of 8, the drain stores conflict up to 32-way).
__device__ __forceinline__ int gu_fold_pitch(int npad) { return npad + 1; }
static_assert(kGuSfbCol + uint32_t(kRsN) * kGuSfbBank <= moe::kTcCols &&
                  kGuRemSfbOff + 4u <= kGuSfbBank && kGuRemCol + 4u * kGroupCap <= kGuSfaCol &&
                  (kGuSfbCol + kGuRemSfbOff) % 4u == 0u && kGuSfbBank % 4u == 0u,
              "GU TMEM: acc, the stacked remainder, SFA banks, SFB banks (stacked SFB 4-aligned)");
// The fold may run past the big region into the fold region's bottom (idle in the NVFP4 GU / Down
// phases: its other users are the ROUTER / help phases before and OWNER after them), below Down
// image buffer 1 (kNvImg1Off).
static_assert(kGuFoldOff + 256u * (kGroupCap + 1u) * 4u <= kNvImg1Off,
              "GU fold fits below Down image buffer 1");
// One slot's SFB bank: this lane quarter's four K64 words at columns taddr, +2, +4, +6, the odd
// columns zero (the layout of tc_st_sfb16 restricted to one K page).
__device__ __forceinline__ void tc_st_sfb4(uint32_t taddr, const uint4 &w) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%5,%2,%5,%3,%5,%4,%5};" ::"r"(taddr),
      "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(0u)
      : "memory");
}
// Four consecutive columns of this lane quarter (the stacked remainder SFB).
__device__ __forceinline__ void tc_st4(uint32_t taddr, const uint32_t (&w)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr), "r"(w[0]),
               "r"(w[1]), "r"(w[2]), "r"(w[3])
               : "memory");
}
__device__ __forceinline__ uint32_t idesc_nvf4(int npad) {
  return (1u << 7) | (1u << 10) | (uint32_t(npad >> 3) << 17) | (1u << 27);
}
// Warp-collective forms (all 32 lanes execute the asm with warp-uniform operands, lane 0 issues):
// the issuing loops run on the whole of warp 0, so the descriptors stay in uniform registers.
__device__ __forceinline__ void tc_mma_nvf4_w(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                              uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{ .reg .pred acc, p; .reg .b32 l; setp.ne.b32 acc, %6, 0; mov.u32 l, %%laneid; "
               "setp.eq.u32 p, l, 0; "
               "@p tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(d),
               "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
__device__ __forceinline__ void tc_commit_w(uint32_t bar) {
  asm volatile(
      "{ .reg .pred p; .reg .b32 l; mov.u32 l, %%laneid; setp.eq.u32 p, l, 0; "
      "@p tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0]; }" ::"r"(bar)
      : "memory");
}
// tcgen05.cp of a 512-B SFA panel (32 rows x 16 B: word c of row l = the scale word of tile row
// 32 c + l) into 4 columns of every lane quarter (lane 0 issues).
__device__ __forceinline__ void tc_cp_sf_w(uint32_t taddr, uint64_t desc) {
  asm volatile("{ .reg .pred p; .reg .b32 l; mov.u32 l, %%laneid; setp.eq.u32 p, l, 0; "
               "@p tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1; }" ::"r"(taddr),
               "l"(desc)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive4_w(uint32_t bar) {
  asm volatile("{ .reg .pred p; .reg .b32 l; mov.u32 l, %%laneid; setp.eq.u32 p, l, 0; "
               "@p mbarrier.arrive.shared::cta.b64 _, [%0], 4; }" ::"r"(bar)
               : "memory");
}
// tcgen05.ld of 8 consecutive columns (this warp's 32 lanes) at taddr.
__device__ __forceinline__ void tc_ld8(uint32_t taddr, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7])
               : "r"(taddr)
               : "memory");
}
// Producer side of a GU unit: 28 ring items (the slab's pages). Per page ONE arm of the slot's full
// phase (after the slot's previous sfa / mma phases, item - kRsN) for the A codes + scales (one
// copy) and the packed [B codes | SFB] block (one copy into B slot item % kRsN, completing on the
// same full phase; the page's MMAs read B and warps 4..7 read the SFB before the sfa arrival that
// precedes those MMAs). A gather unit arms the A bytes only (bfull carries its warp-built B slots).
// item0: the unit's first ring item. The producer claims its next ticket kClaimAhead items before
// the end of a routed unit (at the start of the other units), so the claim's round trip overlaps
// the unit's last copies instead of stalling the ring between units; the ticket is only used after
// the unit's copies are issued.
constexpr int kClaimAhead = 6;
// Routed NVFP4 GU units stream at the ring's full depth kRsN while the NVFP4 shared expert's slots
// still run (its block word below kShDownUnitsPerBlock: those CTAs stream no routed pages yet, so
// the grid has fewer streams), else at kGuDepthLate items in flight (a capped unit's item i waits
// item i - depth's MMAs: its slot's mma barrier, whose next phase belongs to item
// i - depth + kRsN > i). The block word is a scheduling hint only (relaxed load, no data read).
constexpr int kGuDepthLate = 5; // items in flight once the shared expert's slots are done
static_assert(kGuDepthLate >= 2 && kGuDepthLate <= kRsN &&
                  m3batch::seg::ThisRange::kNMax <= kRouterBlock,
              "GU depth within the ring; the segment's tokens form one shared block (word 0)");
// Routed NVFP4 Down units claim their next ticket only kDnClaimAhead items before their end: a
// claim binds the ticket to this CTA while its ring still holds up to kRsN items of the current
// unit, so at the phase's end (the last, short units) a ticket claimed further ahead would wait
// behind those items of its claimer while other CTAs are already idle. The claim's round trip still
// overlaps the slot wait of the unit's last items and the kRsN items the consumers have queued.
constexpr int kDnClaimAhead = 1;
// Routed NVFP4 Down parts keep at most kDnDepthCap items in flight (the Down stream depth of this
// segment's request counts): item i of a part is issued only after item i - kDnDepthCap's MMAs
// completed (its slot's mma barrier, whose next phase belongs to item i - kDnDepthCap + kRsN > i:
// no aliasing); the group image copy is forced at item kDnDepthCap - 1 at the latest
// (down_unit_producer).
constexpr int kDnDepthCap = 5;
static_assert(kDnDepthCap >= 2 && kDnDepthCap <= kRsN, "Down depth cap within the ring");
// Gather mode (the CTA's first routed NVFP4 GU unit of a group of at most kGatherMaxTok tokens,
// gu_gather_unit; producer and consumers evaluate the same predicate): the unit's B operand is not
// read from the group's packed block (PACK's output, behind the grid-wide kCntPackDone) but built
// from the tokens' xq4 rows (NORM's output, acquired by the producer thread before its table wait),
// so the unit's first MMAs do not wait for the end of PACK. The producer copies each real token's
// xq4 row (codes and block scales, kGatRowBytes) with one bulk copy into the staging rows at
// kGatStageOff (the GU fold region, unused until the unit's own fold: a gather unit is the CTA's
// first GU unit, with no pending epilogue) on gat_bar; the consumers' warps 1..3 (idle in that
// unit) then build every page's [B | SFB] block in its B slot -- per real token j the eight 16-B
// K32 code chunks kc (row bytes 128 kp + 16 kc) at plane position 4 (kc & 1) + kc / 2 ([c 2][grp
// 4][npad][16 B]) and the 16-B SFB chunk (row + kXq4ScaleOff + 16 kp) at + npad 128 + 16 j: the
// bytes PACK puts there -- after the slot's previous use released it (its sfa and mma barriers, as
// the producer waits them before a packed-row copy), then proxy fence, barrier and one arrival on
// the slot's bfull (in place of the copy's transaction). Padding rows j >= n are not written; their
// SFB is zeroed by warps 4..7, as for packed blocks, whose padding rows PACK does not write either.
// PACK stays ordered before every publication of the CTA: the gather unit's group-word arrival
// waits kCntPackDone first (gu_group_arrive), and the CTA's next routed unit is the first to read
// packed rows (its producer acquires them, pack_target).
constexpr int kGatherMaxTok = 8; // 9 x n 16-B chunks per page over warps 1..3 (96 threads)
constexpr uint32_t kGatRowBytes = uint32_t(m3moe::arena::kXq4TokScaleOff); // codes + scales: 4032
constexpr int kGatBarId = 8; // named barrier: warps 1..3 built a page's B slot (gather mode)
static_assert(kGatherMaxTok >= 1 && kGatherMaxTok <= kGroupCap && 9 * kGatherMaxTok <= 3 * 32 &&
                  kGatRowBytes == uint32_t(kH / 2 + kG16) && kGatRowBytes % 16u == 0u &&
                  m3moe::arena::kXq4Stride % 16u == 0u && m3moe::arena::kXq4 % 16u == 0u,
              "gather mode: one 16-B chunk per thread of warps 1..3 per page; whole 16-B rows");
// Gather mode's staging rows (gu_unit_producer): the GU fold region, whose first writer is the
// gather unit's own fold (after the unit's last MMA, i.e. after its last page's B slot was built).
constexpr uint32_t kGatStageOff = kGuFoldOff;
static_assert(kGatStageOff % 16u == 0u &&
                  uint32_t(kGatherMaxTok) * kGatRowBytes <= 256u * (kGroupCap + 1u) * 4u,
              "the gather staging rows fit the GU fold region");
__device__ __forceinline__ bool gu_gather_unit(bool first_routed, const Group &g) {
  return first_routed && g.n <= kGatherMaxTok;
}
__device__ __forceinline__ void
gu_unit_producer(Producer &prod, const Args &a, const Group &g, int slab, uint32_t mma_bar_s,
                 uint32_t gsfull_bar_s, uint32_t sfa_bar_s, uint32_t bfull_bar_s, uint8_t *smem,
                 uint8_t *arena, uint32_t &next, uint32_t pack_target, bool gather,
                 uint32_t gat_bar_s, int depth, bool &sh_busy) {
  constexpr uint32_t kCodes = kGuPage4PayloadBytes, kScales = kGuPage4Bytes - kGuPage4PayloadBytes;
  const uint8_t *ebase = a.gu_pages + size_t(g.e) * kGuExpert4Bytes;
  const uint8_t *bbase = arena + g.packed;
  const uint32_t bbytes = uint32_t(g.npad) * kBsfbRowBytes; // a page's [B codes | SFB] block
  const uint32_t item0 = prod.item;
  // The CTA's first non-gather routed unit (pack_target != 0: the packed rows not yet acquired):
  // the A copies (codes, scales: the expert's pages, no dependence on PACK) of its first
  // kFirstPrePages pages are issued before the packed rows' acquire (kCntPackDone = pack_target),
  // their [B | SFB] copies (the only readers of the packed rows) right after it, completing on the
  // full phases their pages already armed with A + B bytes (each slot's previous use was waited
  // before the arm).
  // Two pre-acquire pages, not kRsN: the weight streams every CTA issues right after its table
  // compete with the PACK phase's L2 traffic, which every CTA's first MMAs wait for.
  constexpr int kFirstPrePages = 2;
  const int npre = (pack_target != 0u && !gather) ? kFirstPrePages : 0;
  static_assert(kFirstPrePages >= 1 && kFirstPrePages <= kRsN && kFirstPrePages <= kGuTcPages,
                "the deferred [B | SFB] copies cover whole first-ring pages; the acquire follows "
                "page kFirstPrePages - 1");
  // A page's [B | SFB] copy completes on the page's full barrier, which its A arm already counted
  // (one arrive.expect_tx of A + B bytes per page, after the slot's previous use was waited).
  const auto b_copy = [&](int kp) {
    const uint32_t slot = (item0 + uint32_t(kp)) % uint32_t(kRsN);
    bulk_g2s(smem_u32(smem + kBRingOff) + slot * kBSlotBytes, bbase + size_t(kp) * bbytes, bbytes,
             prod.ring.full_s + slot * 8u);
  };
  // Gather mode: the n real tokens' xq4 rows into the staging rows (one bulk copy each, gat_bar's
  // only phase of the call), ahead of the unit's pages. NORM's xq4 rows (generic stores, released
  // by kCntNormDone) are acquired for this thread by kAcqTid's acquire, handed over by gb_normacq
  // (producer_lane waits it before the table wait), and read by these async-proxy copies:
  // the proxy fence orders them first.
  if (gather) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
    mbar_arrive_expect_tx(gat_bar_s, uint32_t(g.n) * kGatRowBytes);
#pragma unroll 1
    for (int j = 0; j < g.n; ++j)
      bulk_g2s(smem_u32(smem + kGatStageOff) + uint32_t(j) * kGatRowBytes,
               arena + m3moe::arena::kXq4 +
                   size_t(list[g.list0 + uint32_t(j)] >> 2) * m3moe::arena::kXq4Stride,
               kGatRowBytes, gat_bar_s);
  }
#pragma unroll 1
  for (int kp = 0; kp < kGuTcPages; ++kp) {
    if (kp == kGuTcPages - kClaimAhead) {
      next = claim(arena, kCntGuTicket);
      if (sh_busy)
        sh_busy = ld_relaxed_gpu(sh_blk_word(arena, 0)) < uint32_t(kShDownUnitsPerBlock);
    }
    const uint32_t item = item0 + uint32_t(kp);
    const uint32_t slot = item % uint32_t(kRsN);
    const uint32_t full = prod.ring.full_s + slot * 8u;
    const uint32_t dst = prod.ring.ring_s + slot * kRsbN;
    const uint8_t *page = ebase + size_t(kGuTcSlabs * kp + slab) * kGuPage4Bytes;
    // Slot reuse: the previous occupant of ring slot `slot` (this unit's page kp - kRsN or an
    // earlier unit's last pages) has been read once its sfa (scales, SFB) / mma (codes, B) barriers
    // completed the use before; a fresh slot's barriers pass on the fresh parity.
    const uint32_t use = item / uint32_t(kRsN);
    if (use > 0u) {
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    }
    if (depth < kRsN && item >= uint32_t(depth)) {
      const uint32_t d = item - uint32_t(depth);
      mbar_wait(mma_bar_s + (d % uint32_t(kRsN)) * 8u, (d / uint32_t(kRsN)) & 1u);
    }
    // ONE barrier per page: the A codes + scales (contiguous: one copy) and the page's [B | SFB]
    // block (its own copy, b_copy; a deferred one lands later on the same phase) on full, armed
    // after both previous-use waits; a gather page's B slot is built by warps 1..3 (bfull).
    mbar_arrive_expect_tx(full, kCodes + kScales + (gather ? 0u : bbytes));
    bulk_g2s_hint(dst, page, kCodes + kScales, full, prod.policy);
    if (gather) {
      // The page's B slot is built by the consumers' warps 1..3 (their arrival completes bfull).
    } else if (kp >= npre) {
      b_copy(kp);
    } else if (kp == npre - 1) {
      // PACK wrote the packed rows with generic stores; this thread's [B | SFB] bulk copies read
      // them through the async proxy, which the acquire alone does not order: the proxy fence
      // orders the acquired writes before those reads.
      wait_count(arena, kCntPackDone, pack_target);
      asm volatile("fence.proxy.async.global;" ::: "memory");
#pragma unroll 1
      for (int j = 0; j < npre; ++j)
        b_copy(j);
    }
  }
  prod.item += uint32_t(kGuTcPages);
}
// Epilogue pieces of a GU unit. The accumulators of lane quarter q (warp q or warp 4 + q) ->
// fold [row 256][npad + 1]: rows 0..127 tile 0, rows 128 + 32 grp + r = the remainder's group-grp
// partial; lane quarter q holds tile-0 rows 32 q + lane and, of the stacked remainder, column
// block q (group q's rows 32 q .. 32 q + 31): two loads per 8 columns, one wait.
__device__ __forceinline__ void gu_fold_quarter(const Group &g, uint8_t *smem, uint32_t tmem, int q,
                                                int lane) {
  float *fold = reinterpret_cast<float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  const uint32_t lanes = uint32_t(q * 32) << 16;
#pragma unroll 1
  for (int c = 0; c < g.npad; c += 8) {
    float v[8], r[8];
    tc_ld8(tmem + lanes + kGuAccCol + uint32_t(c), v);
    tc_ld8(tmem + lanes + kGuRemCol + uint32_t(g.npad * q) + uint32_t(c), r);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      fold[(q * 32 + lane) * pitch + c + m] = v[m];
      fold[(128 + 32 * q + lane) * pitch + c + m] = r[m];
    }
  }
}
// The SwiGLU epilogue from the fold: (token j, chunk c of 16 channels = slab chunk 5 slab + c): h =
// SwiGLU(gate, up) with the token's s_t g1, BF16, six records of three values; tasks t0,
// t0 + nthreads, .. of the n x 5.
__device__ __forceinline__ void gu_swiglu(uint8_t *arena, uint32_t epoch, const Group &g, int slab,
                                          float g1v, const uint8_t *smem, int t0, int nthreads) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float *fold = reinterpret_cast<const float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  for (int task = t0; task < g.n * 5; task += nthreads) {
    const int j = task / 5, c = task % 5;
    const int ent = list[g.list0 + j];
    const int tok = ent >> 2, sel = ent & 3;
    // The token's s_t from its xq4 row (NORM's output, acquired before ROUTER; PACK copies these
    // four bytes into the packed block unchanged), so that a gather-mode unit's epilogue reads
    // nothing of PACK's.
    const float stv = __ldcg(reinterpret_cast<const float *>(
        arena + m3moe::arena::kXq4 + size_t(tok) * m3moe::arena::kXq4Stride +
        m3moe::arena::kXq4TokScaleOff));
    const float sg = __fmul_rn(stv, g1v);
    // Channel ch of the chunk: the SwiGLU expression chain (gate, up, clamps, sigmoid, BF16).
    const auto chan = [&](int ch) -> float {
      const float gate = __fmul_rn(fold[ch * pitch + j], sg);
      float uraw;
      if (ch < 48) {
        uraw = fold[(80 + ch) * pitch + j];
      } else {
        const int ur = ch - 48;
        uraw = __fadd_rn(
            __fadd_rn(__fadd_rn(fold[(128 + ur) * pitch + j], fold[(160 + ur) * pitch + j]),
                      fold[(192 + ur) * pitch + j]),
            fold[(224 + ur) * pitch + j]);
      }
      const float up = __fmul_rn(uraw, sg);
      const float gg = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
      const float t_u = __fadd_rn(u, 1.0f);
      return round_bf16(__fmul_rn(__fmul_rn(gg, sigmoid_f32(__fmul_rn(1.702f, gg))), t_u));
    };
    uint8_t *recs = arena + arena::hrec_off(tok, sel) + size_t(5 * slab + c) * 6 * 16;
    // The same 16 values (BF16-exact) into the compact row of list position list0 + j (the Down
    // units' B source, arena kHBuf), as eight BF16 pairs (4-B stores; pair m = channels 2 m,
    // 2 m + 1).
    uint32_t *hrow = reinterpret_cast<uint32_t *>(arena + arena::h_row_off(g.list0 + uint32_t(j)) +
                                                  size_t(kGuTcSlabChannels * slab + 16 * c) * 2);
    // Rolled over the six h records (three channels per iteration; record 5 holds channel 15
    // only): the record of channels 3 r .. 3 r + 2 is stored as soon as they are computed, and
    // the compact row's pairs as they complete (an even r leaves channel 3 r + 2 pending for the
    // next pair). Same values, same records and rows as the fully unrolled form; a much smaller
    // epilogue body next to the MMA / staging warps.
    uint32_t pend = 0u;
#pragma unroll 1
    for (int r = 0; r < 6; ++r) {
      float h[3];
#pragma unroll
      for (int i = 0; i < 3; ++i)
        h[i] = 3 * r + i < 16 ? chan(16 * c + 3 * r + i) : 0.f;
      routed_act_store(recs + r * 16, h[0], h[1], h[2], epoch);
      const uint32_t b0 = uint32_t(f32_to_bf16_bits(h[0])), b1 = uint32_t(f32_to_bf16_bits(h[1])),
                     b2 = uint32_t(f32_to_bf16_bits(h[2]));
      if ((r & 1) == 0) {
        hrow[(3 * r) >> 1] = b0 | (b1 << 16);
        pend = b2;
      } else {
        hrow[(3 * r - 1) >> 1] = pend | (b0 << 16);
        if (r < 5)
          hrow[(3 * r + 1) >> 1] = b1 | (b2 << 16);
      }
    }
  }
}
static_assert(arena::kHBufRowBytes == 8u * 10u * 16u, "eight 160-B parts of a compact row");
__device__ __forceinline__ void group_img_quant(uint8_t *arena, const Group &g, int gid, float gs,
                                                int t0, int nthreads) {
  uint8_t *img = arena + arena::dn_img_off(gid);
  constexpr int kHalves = kRoutedF / 8; // 80
  constexpr int kQBatch = 1;            // tasks' loads in flight per thread
  const int total = g.npad * kHalves;
#pragma unroll 1
  for (int idx0 = t0; idx0 < total; idx0 += kQBatch * nthreads) {
    uint4 x[kQBatch], px[kQBatch];
#pragma unroll
    for (int b = 0; b < kQBatch; ++b) {
      const int idx = idx0 + b * nthreads, j = idx / kHalves, hb = idx % kHalves;
      x[b] = make_uint4(0u, 0u, 0u, 0u);
      px[b] = make_uint4(0u, 0u, 0u, 0u);
      if (idx < total && j < g.n) {
        const uint4 *row =
            reinterpret_cast<const uint4 *>(arena + arena::h_row_off(g.list0 + uint32_t(j)));
        x[b] = __ldcg(row + hb);
        px[b] = __ldcg(row + (hb ^ 1));
      }
    }
#pragma unroll
    for (int b = 0; b < kQBatch; ++b) {
      const int idx = idx0 + b * nthreads, j = idx / kHalves, hb = idx % kHalves;
      if (idx >= total)
        continue;
      const uint32_t w[4] = {x[b].x, x[b].y, x[b].z, x[b].w},
                     pw[4] = {px[b].x, px[b].y, px[b].z, px[b].w};
      float v[8];
      float hmax = 0.f, pmax = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        v[2 * m] = bf16_bits_to_f32(w[m] & 0xffffu);
        v[2 * m + 1] = bf16_bits_to_f32(w[m] >> 16);
        hmax = fmaxf(hmax, fmaxf(fabsf(v[2 * m]), fabsf(v[2 * m + 1])));
        pmax = fmaxf(pmax, fmaxf(fabsf(bf16_bits_to_f32(pw[m] & 0xffffu)),
                                 fabsf(bf16_bits_to_f32(pw[m] >> 16))));
      }
      const float bmax = fmaxf(hmax, pmax);
      float mul;
      const uint32_t sf = nvfp4_static_sf(bmax, gs, mul);
      // K32 column kc = hb / 4, 16-B chunk of token j: bytes 4 (hb % 4) .. + 3.
      *reinterpret_cast<uint32_t *>(img + (size_t(hb / 4) * g.npad + j) * 16 + 4 * (hb % 4)) =
          nvfp4_codes8(v, mul);
      if ((hb & 1) == 0)
        img[arena::kDnImgScalesRel + size_t(j) * 40 + hb / 2] = uint8_t(sf);
    }
  }
}
__shared__ uint32_t gb_lastarr;       // the slab epilogue's group word arrival result
// A routed GU unit whose MMAs are issued and whose epilogue (fold + SwiGLU) is pending: it runs
// inside the next routed unit (gu_unit_consumer) or, for the GU phase's last unit, as gu_pend_fold
// at the phase end plus gu_pend_epilogue in the Down phase. `valid` is uniform over the consumer
// threads.
struct GuPend {
  Group g;
  int slab;
  float g1v;
  uint32_t last; // the unit's last ring item: mma[last % 4] phase last / 4 retires all its MMAs
  bool valid;
  bool mma_done; // its MMAs were observed retired (gu_pend_quiesce): no further wait on `last`
  int gid;       // the group's global id (group word)
  float gs;      // Down input global scale for this expert
  uint32_t
      pack_wait; // gather-mode unit: kCntPackDone target waited before its group arrival (0: none)
};
constexpr int kGuFoldBarId = 5;        // named barrier: the pending unit's fold rows are written
constexpr int kGuFoldBarThreads = 224; // warps 4..7 arrive, warps 1..3 sync
constexpr int kGuEpiBarId = 6;         // named barrier: warps 1..3 finished the pending epilogue
__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// The slab epilogue's arrival on the group word after its compact rows are stored (the caller's
// barrier): the last of the group's eight slab epilogues (the arrival returning 7) quantises the
// group's Down image and releases it (9); t0 / nthreads = the calling thread range, lead = its
// first thread, sync = its barrier.
template <typename Sync>
__device__ __forceinline__ void gu_group_arrive(uint8_t *arena, const GuPend &pend, int t0,
                                                int nthreads, Sync sync) {
  // Thread t0 == 0 (the range's first thread: tid 0 with consumer_sync, or thread 32 with named
  // barrier kGuEpiBarId over warps 1..3) acquires (PACK wait, acq_rel arrival) and takes part in
  // sync(), which orders that before the range's ld.global.cg reads of the compact h rows.
  if (t0 == 0) {
    // A gather-mode unit read no packed row: PACK (every entry, kCntPackDone) is acquired before
    // its publication, as every other unit's producer acquired it before its packed-row copies.
    if (pend.pack_wait != 0u)
      wait_count(arena, kCntPackDone, pend.pack_wait);
    gb_lastarr = atom_add_acq_rel_gpu(group_done_word(arena, pend.gid), 1u);
  }
  sync();
  if (gb_lastarr == kGroupDoneTarget - 1u) {
    group_img_quant(arena, pend.g, pend.gid, pend.gs, t0, nthreads);
    sync();
    if (t0 == 0)
      red_release_gpu_add(group_done_word(arena, pend.gid), 1u);
    // Dead after the group's last slab epilogue: (a) the group's packed block (npad x 4096 B: B
    // codes, SFB, s_t), read only by the eight slab units' B / SFB bulk copies and their epilogues'
    // s_t loads, each of which completed before that slab's acq_rel arrival, all acquired by this
    // (the eighth) arrival; (b) the group's compact h rows, read only by the amax / quantisation
    // passes above (this thread range, complete before the barrier). Only the compact h rows are
    // discarded; the packed block is not discarded (a hint only: its lines age out of L2).
    const int h_lines = pend.g.n * int(arena::kHBufRowBytes / 128);
    const uint8_t *hr = arena + arena::h_row_off(pend.g.list0);
    for (int i = t0; i < h_lines; i += nthreads)
      l2_discard(hr + size_t(i) * 128u);
  }
}
// The end of the GU phase, part 1 (all consumer threads): the pending unit's accumulators into the
// fold (its last MMA retired), so that TMEM is free for the Down units. Its SwiGLU and group-word
// arrival stay pending (pend.valid): gu_pend_epilogue, run by warps 1..3 at the start of the CTA's
// NVFP4 Down phase (beside the Down units of warps 0 / 4..7) or by all consumer threads
// before a shared Down unit. The fold rows stay in smem until then (the GU fold region; the first
// routed Down unit's image goes to buffer 1, which does not overlap it).
__device__ __forceinline__ void gu_pend_fold(const GuPend &pend, uint8_t *smem, int tid, int lane,
                                             int warp, uint32_t tmem, uint32_t mma_bar_s) {
  if (!pend.valid)
    return;
  if (tid == 0) {
    if (!pend.mma_done)
      mbar_wait(mma_bar_s + (pend.last % uint32_t(kRsN)) * 8u, (pend.last / uint32_t(kRsN)) & 1u);
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
  tc_fence_before();
  // Every consumer thread fences its generic fold stores (this fold's warps 0..3, the earlier
  // units' warps 4..7) for the producer's later copies into Down image buffer 0, which overlaps the
  // fold; gu_pend_epilogue's gudone arrival follows this barrier.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// Part 2: the pending unit's SwiGLU from the fold and its group-word arrival (the eighth arrival
// quantises and releases the group's Down image) on the thread range t0 / nthreads (a multiple of
// 32) with barrier `sync`; then the GU phase's smem (fold, B ring) is free: every thread's generic
// accesses are fenced against the async proxy, the range syncs, and its first thread arrives on
// the gudone barrier (the producer's image copies into Down buffer 0, which overlaps the fold,
// wait it). Waits for nothing outside the range (no image, no ticket): the group image it may
// release can be the one the CTA's first Down unit waits for.
template <typename Sync>
__device__ __forceinline__ void gu_pend_epilogue(const GuPend &pend, uint8_t *arena, uint32_t epoch,
                                                 const uint8_t *smem, int t0, int nthreads,
                                                 uint32_t gudone_bar_s, Sync sync) {
  gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, smem, t0, nthreads);
  sync();
  gu_group_arrive(arena, pend, t0, nthreads, sync);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  sync();
  if (t0 == 0)
    mbar_arrive(gudone_bar_s);
}
// Before a shared-expert GU unit (mma.sync, no TMEM; its xq rows overwrite the B ring at kBigOff):
// the pending unit's MMAs are waited for (they read the B ring): each of its last kRsN items (the
// slots not refilled since: unambiguous parities) on its own mma phase, then every thread's proxy
// fence (its generic smem accesses before the shared unit's bulk copies); its accumulators stay
// in TMEM, its epilogue pending. mma_done records the wait (the shared unit's items advance the
// mma barriers).
static_assert(kGuTcPages >= kRsN, "a routed GU unit's last kRsN items lie in distinct slots");
__device__ __forceinline__ void gu_pend_quiesce(GuPend &pend, int tid, uint32_t mma_bar_s) {
  if (!pend.valid || pend.mma_done)
    return;
  if (tid == 0) {
#pragma unroll 1
    for (uint32_t i = 0; i < uint32_t(kRsN); ++i) {
      const uint32_t it = pend.last - i;
      mbar_wait(mma_bar_s + (it % uint32_t(kRsN)) * 8u, (it / uint32_t(kRsN)) & 1u);
    }
    tc_fence_before();
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  pend.mma_done = true;
}
// Consumer side of a GU unit (all 256 consumer threads; TMEM allocated by the kernel). Roles: warp
// 0 runs the issue loop, lane 0 issues the MMAs (no wait for their completion: the next unit's
// warps 4..7 or gu_pend_fold observe it); warps 4..7 first drain the pending unit's accumulators
// into the fold (if any), then feed the SFA / SFB banks per page (lane quarter warp & 3);
// warps 1..3 run the pending unit's SwiGLU epilogue meanwhile. The caller makes this unit the
// pending one.
__device__ __forceinline__ void
gu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, uint32_t epoch, const Group &g,
                 int slab, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                 uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                 uint32_t bfull_bar_s, const GuPend &pend, bool gather, uint32_t gat_bar_s) {
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  tc_fence_after();
  if (warp == 0) {
    // The whole of warp 0 runs the issue loop on warp-uniform operands (lane 0 issues: the _w
    // forms), so the MMA descriptors stay in uniform registers.
    const uint32_t npad_u = __shfl_sync(0xffffffffu, uint32_t(g.npad), 0);
    const uint32_t ring_u = __shfl_sync(0xffffffffu, cons.ring.ring_s, 0);
    const uint32_t tmem_u = __shfl_sync(0xffffffffu, tmem, 0);
    const uint32_t bring_u = __shfl_sync(0xffffffffu, bring, 0);
    const uint32_t lbo_b = npad_u * 64u; // the two K32 planes of a B page
    const uint32_t grp_b = npad_u * 16u; // K64 group stride within a plane
    const uint32_t idesc_u = idesc_nvf4(int(npad_u));
    const uint32_t idesc_rem = idesc_nvf4(4 * int(npad_u)); // the stacked remainder: N = 4 npad
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0 + uint32_t(kp);
      const uint32_t slot = item % uint32_t(kRsN), ph = (item / uint32_t(kRsN)) & 1u;
      const uint32_t page = ring_u + slot * kRsbN;
      const uint32_t sfa = tmem_u + kGuSfaCol + slot * kTcSfaBank;
      const uint32_t bslot = bring_u + slot * kBSlotBytes;
      // sfa: warps 4..7 staged the page's banks after waiting its full phase (A codes + scales and
      // the [B | SFB] copy) and, in a gather unit, its bfull phase (the B slot built by
      // warps 1..3), so every operand of the page's MMAs is covered.
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      tc_fence_after();
      const uint32_t sfb = tmem_u + kGuSfbCol + kGuSfbBank * slot;
#pragma unroll
      for (int grp = 0; grp < kGuTcGroups; ++grp) {
        const uint64_t ad = tc_desc(page + 2u * uint32_t(grp) * kGuT0Lbo, kGuT0Lbo, 128u);
        const uint64_t bd = tc_desc(bslot + uint32_t(grp) * grp_b, lbo_b, 128u);
        tc_mma_nvf4_w(tmem_u + kGuAccCol, ad, bd, idesc_u, sfa + 4u * uint32_t(grp),
                      sfb + 2u * uint32_t(grp), uint32_t((kp | grp) != 0));
      }
      // The remainder tile against the stacked B (column block grp = K64 group grp).
      tc_mma_nvf4_w(tmem_u + kGuRemCol, tc_desc(page + kGuRemOff, kGuT0Lbo, 128u),
                    tc_desc(bslot, lbo_b, 128u), idesc_rem, sfa + 16u, sfb + kGuRemSfbOff,
                    uint32_t(kp != 0));
      tc_commit_w(mma_bar_s + slot * 8u);
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    if (pend.valid) {
      // The pending unit's accumulators (its last MMA retired) -> fold rows of lane quarter
      // warp & 3, then hand the fold to warps 1..3. Done before this unit's page-0 SFA arrive,
      // so the issuer's first MMA (overwriting acc / rem) follows these tcgen05.ld.
      if (!pend.mma_done)
        mbar_wait(mma_bar_s + (pend.last % uint32_t(kRsN)) * 8u, (pend.last / uint32_t(kRsN)) & 1u);
      tc_fence_after();
      gu_fold_quarter(pend.g, smem, tmem, warp & 3, lane);
      tc_fence_before();
      named_arrive(kGuFoldBarId, kGuFoldBarThreads);
    }
    const bool live = lane < g.n; // SFB lanes of padding tokens are zero
    // Stacked SFB: column c, lane l = N row 32 c + l = grp npad + j -> the 4-B word grp of token
    // j's 16-B block (byte 16 j + 4 grp of the slot's SFB tail), zero if grp >= 4 or j >= n.
    uint32_t roff[4];
    bool rlive[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int nrow = 32 * c + lane, grp = nrow / g.npad, j = nrow - grp * g.npad;
      rlive[c] = grp < kGuTcGroups && j < g.n;
      roff[c] = uint32_t(16 * j + 4 * grp);
    }
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0 + uint32_t(kp);
      const uint32_t slot = item % uint32_t(kRsN), use = item / uint32_t(kRsN);
      // The page's A codes + scales and its [B | SFB] block, all on full (one arm per page). The
      // slot's SFA / SFB banks are free: full's phase is armed after the slot's previous MMAs
      // completed (the producer waits that mma phase before the page's arrive.expect_tx), so this
      // wait orders them first. A gather unit's B slot is built by warps 1..3 (bfull: they arrive
      // after their own waits of the slot's previous sfa / mma phases); the gather unit is the
      // CTA's first routed unit, items 0..27 of the kRsN-slot ring, so bfull's phases are
      // item-indexed for these, its only waits.
      mbar_wait(cons.ring.full_s + slot * 8u, use & 1u);
      if (gather)
        mbar_wait(bfull_bar_s + slot * 8u, use & 1u);
      tc_fence_after();
      const uint32_t slot_s = cons.ring.ring_s + slot * kRsbN;
      const uint32_t src = slot_s + kGuPage4PayloadBytes;
      const uint32_t sfb_s =
          smem_u32(smem + kBRingOff) + slot * kBSlotBytes + uint32_t(g.npad) * 128u;
      // SFB: lane j < n = token j's four K64 scale words of this page (every lane quarter).
      uint4 sfb = make_uint4(0u, 0u, 0u, 0u);
      if (live)
        sfb = lds_128(sfb_s + uint32_t(lane) * 16u);
      tc_st_sfb4(tmem + quarter + kGuSfbCol + kGuSfbBank * slot, sfb);
      uint32_t rw[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        rw[c] = rlive[c] ? lds_u32(sfb_s + roff[c]) : 0u;
      tc_st4(tmem + quarter + kGuSfbCol + kGuSfbBank * slot + kGuRemSfbOff, rw);
      uint32_t v[20];
#pragma unroll
      for (int grp = 0; grp < kGuTcGroups; ++grp) {
        const uint32_t gp = src + kGuTcGroupScaleBytes * uint32_t(grp);
        const uint4 x = lds_128(gp + uint32_t(lane) * 16u);
        v[4 * grp] = x.x;
        v[4 * grp + 1] = x.y;
        v[4 * grp + 2] = x.z;
        v[4 * grp + 3] = x.w;
        v[16 + grp] = lds_u32(gp + kTcSfBlockBytes + uint32_t(lane) * 4u);
      }
      // SFA (and the SFB stores above, same thread) retired by tc_st_sfa20's wait::st.
      tc_st_sfa20(tmem + quarter + kGuSfaCol + slot * kTcSfaBank, v);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sfa_bar_s + slot * 8u);
    }
  } else if (warp >= 1) {
    if (gather) {
      // Gather mode (the CTA's first GU unit: no pending epilogue): every page's [B | SFB] block
      // from the staging rows into its B slot, one 16-B chunk per thread (j = t / 9: real token,
      // ck = t % 9: K32 code chunk ck < 8 or the SFB chunk), once the slot's previous use is done
      // (its sfa: warps 4..7 read the SFB; its mma: the MMAs read the codes -- the producer's waits
      // before a packed-row copy); then the proxy fence (generic stores -> the MMAs' async-proxy
      // reads), barrier kGatBarId and one arrival on bfull (count 1), which tid 0 and warps 4..7
      // wait as for a copied page.
      const int t = tid - 32, j = t / 9, ck = t - 9 * j;
      const bool act = t < 9 * g.n;
      const uint32_t src0 = smem_u32(smem + kGatStageOff) + uint32_t(j) * kGatRowBytes +
                            (ck < 8 ? 16u * uint32_t(ck) : uint32_t(m3moe::arena::kXq4ScaleOff));
      const uint32_t sstep = ck < 8 ? 128u : 16u;
      const uint32_t doff =
          ck < 8 ? (uint32_t(4 * (ck & 1) + (ck >> 1)) * uint32_t(g.npad) + uint32_t(j)) * 16u
                 : uint32_t(g.npad) * 128u + uint32_t(j) * 16u;
      mbar_wait(gat_bar_s, 0u); // the call's only gather staging (the CTA's first GU unit)
#pragma unroll 1
      for (int kp = 0; kp < kGuTcPages; ++kp) {
        const uint32_t item = item0 + uint32_t(kp);
        const uint32_t slot = item % uint32_t(kRsN), use = item / uint32_t(kRsN);
        if (use > 0u) {
          mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
          mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
        }
        if (act) {
          sts_128(bring + slot * kBSlotBytes + doff, lds_128(src0 + uint32_t(kp) * sstep));
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        named_sync(kGatBarId, 3 * 32);
        if (t == 0)
          mbar_arrive(bfull_bar_s + slot * 8u);
      }
    } else if (pend.valid) {
      // Warps 1..3: the pending unit's SwiGLU epilogue from the fold, next to this unit's MMAs,
      // then its arrival on the group word (the three warps' compact rows stored: barrier 6).
      named_sync(kGuFoldBarId, kGuFoldBarThreads);
      gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, smem, tid - 32, 3 * 32);
      named_sync(kGuEpiBarId, 3 * 32);
      gu_group_arrive(arena, pend, tid - 32, 3 * 32, [] { named_sync(kGuEpiBarId, 3 * 32); });
    }
  }
  cons.item += uint32_t(kGuTcPages);
}

constexpr uint32_t kDnImgSmemOff =
    moe::kBigOff + ((uint32_t(kRouterBlock) * moe::kDownActStride +
                     uint32_t(kRoutedFGroups) * kRouterBlock * 2u + 127u) &
                    ~127u);       // 46592: after the shared Down staging (kShQOff / kShSclOff)
constexpr uint32_t kDnAccCol = 0; // 4 x npad columns
constexpr uint32_t kDnSfaCol = kGroupCap * 4;                                // 128
constexpr uint32_t kDnSfbCol = kDnSfaCol + uint32_t(kRsN) * moe::kTcSfaBank; // 320
static_assert(kDnImgSmemOff + uint32_t(arena::kDnImgBytes) <= moe::kBigOff + moe::kBigBytes &&
                  kDnImgSmemOff % 128u == 0u,
              "the Down image buffer fits the big region");
// The second Down image buffer (routed NVFP4 Down units alternate buffers: unit u of the CTA uses
// buffer u & 1, so the next unit's image is copied while this unit's MMAs read the other one):
// kNvImg1Off, right behind the GU fold and below the kRsN-slot ring (kNvRingOff), over fold-region
// bytes whose other users (shared GU / Down folds, router fold banks, OWNER) run in the ROUTER /
// help phases or after the Down phase, never beside a routed NVFP4 Down unit.
constexpr uint32_t kDnImgSmemOff1 = kNvImg1Off;
static_assert(kDnImgSmemOff1 % 128u == 0u &&
                  kDnImgSmemOff1 >= kDnImgSmemOff + uint32_t(arena::kDnImgBytes) &&
                  kDnImgSmemOff1 + uint32_t(arena::kDnImgBytes) <= kNvRingOff,
              "the second Down image buffer: 128-B aligned, after buffer 0, below the ring");
// Buffer 1 lies above every smem byte the NVFP4 GU phase uses (the B ring and the GU fold), so the
// CTA's first routed Down unit (buffer 1) copies its image without waiting for the GU phase's end.
static_assert(kDnImgSmemOff1 >= kBRingOff + uint32_t(kRsN) * kBSlotBytes &&
                  kDnImgSmemOff1 >= kGuFoldOff + 256u * (uint32_t(kGroupCap) + 1u) * 4u,
              "Down image buffer 1 clears the GU phase's B ring and fold");
static_assert(kDnSfbCol + 2u * (kRoutedF / 64) <= moe::kTcCols, "Down TMEM");
__shared__ float gb_alpha2;
__shared__ __align__(8) uint64_t gb_dnfree[2];
// A finished Down task's releases (a request to the release warp, rel_post / rel_agent): the routed
// unit's (token, selection) entries (list positions list0 .. list0 + n - 1: `pieces` each on that
// entry's selection word fin_sel_word; the NVFP4 instance does not use the token word
// down_tok_word) or a shared unit's block word (blk >= 0); n < 0 ends the release warp's loop.
// Every store they publish (the unit's partial / sh_partial rows) precedes the task's closing
// consumer barrier, which precedes the post.
struct DnRel {
  uint32_t list0;
  int n;         // routed tokens to release (0: none)
  int blk;       // shared block word to release (-1: none)
  uint32_t blkw; // its weight: the shared Down pages of the finished ticket
  uint32_t
      pieces; // Down pieces per token of the routed unit (dn_unit_of: whole 6, half 3, third 2)
};

static_assert(arena::kDnImgScalesRel % 16u == 0u && 320u * kGroupCap <= arena::kDnImgScalesRel &&
                  arena::kDnImgScalesRel + 40u * kGroupCap <= arena::kDnImgBytes,
              "the image's three ranges for npad (a multiple of 8) rows are 16-B copies");
static_assert(kDownItem4ScaleOff < kDownItem4Bytes && kDownItem4Bytes % 16u == 0u &&
                  kDownItem4Bytes <= kRsbN,
              "one bulk copy per Down item");
__device__ __forceinline__ void
down_unit_producer(Producer &prod, const Args &a, const Group &g, int gid, int sib, int first,
                   int nitems, uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                   uint32_t bfull_bar_s, uint8_t *arena, uint32_t img_s, uint32_t img_bar_s,
                   uint32_t gudone_bar_s, bool need_gudone, bool &gudone_seen, uint32_t &next,
                   int depth, uint32_t free_bar_s, uint32_t img_j) {
  constexpr uint32_t kCodes = kDownItem4ScaleOff, kScales = kDownItem4Bytes - kDownItem4ScaleOff;
  const uint8_t *cursor = a.down_pages + size_t(g.e) * kDownExpert4Bytes +
                          (size_t(sib) * kDownItems4PerSlab + size_t(first)) * kDownItem4Bytes;
  const uint32_t item0 = prod.item;
  uint32_t *const gdw = group_done_word(arena, gid);
  uint32_t gd = ld_relaxed_gpu(gdw); // consumed after item 1 at the earliest (latency overlapped)
  bool img_issued = false;
#pragma unroll 1
  for (int i = 0; i < nitems; ++i) {
    if (i == nitems - kDnClaimAhead)
      next = claim(arena, kCntDownTicket);
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % uint32_t(kRsN), use = item / uint32_t(kRsN);
    const uint32_t dst = prod.ring.ring_s + slot * kRsbN;
    if (use > 0u) {
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    }
    if (depth < kRsN && item >= uint32_t(depth)) {
      const uint32_t d = item - uint32_t(depth);
      mbar_wait(mma_bar_s + (d % uint32_t(kRsN)) * 8u, (d / uint32_t(kRsN)) & 1u);
    }
    // ONE barrier per item: codes + scales (contiguous) in one copy on full.
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kCodes + kScales);
    bulk_g2s_hint(dst, cursor, kCodes + kScales, prod.ring.full_s + slot * 8u, prod.policy);
    cursor += kDownItem4Bytes;
    // Buffer 0's gudone (the CTA's last GU unit's deferred SwiGLU, run by warps 1..3 at the
    // Down phase's start, normally complete long before the second unit's copies) tested
    // without blocking at items 1 .. depth - 2, so the CTA's second routed unit copies its image as
    // early as every other unit (at item 1 when the group word shows the release) instead of always
    // at item depth - 1. mbarrier.test_wait (acquire.cta) gives the same edge as the blocking wait
    // below; a failed test changes nothing.
    if (!img_issued && need_gudone && !gudone_seen && i >= 1 && i < depth - 1)
      gudone_seen = mbar_test(gudone_bar_s, 0u);
    if (!img_issued && i >= 1 && i <= depth - 1 &&
        (i == depth - 1 ||
         ((gudone_seen || !need_gudone) && static_cast<int32_t>(gd - kGroupImgTarget) >= 0))) {
      if (need_gudone && !gudone_seen) {
        mbar_wait(gudone_bar_s, 0u);
        gudone_seen = true;
      }
      while (static_cast<int32_t>(gd - kGroupImgTarget) < 0) {
        __nanosleep(32);
        gd = ld_relaxed_gpu(gdw);
      }
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      // The buffer's previous image (unit u - 2 of this CTA) released by its generic readers
      // (its consumers' arrival after their opening barrier). Satisfied here in practice: the slot
      // waits of this item already needed an item of unit u - 1 consumed.
      if (img_j >= 1u)
        mbar_wait(free_bar_s, (img_j - 1u) & 1u);
      const uint32_t np = uint32_t(g.npad);
      const uint8_t *img_g = arena + arena::dn_img_off(gid);
      mbar_arrive_expect_tx(img_bar_s, 360u * np);
      bulk_g2s(img_s, img_g, 320u * np, img_bar_s);
      bulk_g2s(img_s + uint32_t(arena::kDnImgScalesRel), img_g + arena::kDnImgScalesRel, 40u * np,
               img_bar_s);
      img_issued = true;
    } else if (!img_issued && i < depth - 2 && static_cast<int32_t>(gd - kGroupImgTarget) < 0) {
      // The group word re-polled (one relaxed load, consumed at the next item's test, so its
      // latency overlaps that item's slot waits) while the image is not released, so a release that
      // lands during items 1 .. depth - 2 starts the copy at the next item instead of at item
      // depth - 1. A scheduling poll only: the copy still follows fence.acquire.gpu after the load
      // that observed the target (as the blocking poll above).
      gd = ld_relaxed_gpu(gdw);
    }
  }
  prod.item += uint32_t(nitems);
}
__device__ __forceinline__ void down_unit_epilogue(uint8_t *arena, const Args &a, const Group &g,
                                                   int sib, uint8_t *smem, uint32_t tmem, int p,
                                                   int warp, int lane) {
  const int q = warp & 3;
  const int spread = down_spread_page(sib, a.rank, 2 * p + (q >> 1));
  const int row = spread * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float alpha2 = gb_alpha2;
  const uint32_t acc =
      tmem + (uint32_t(q * 32) << 16) + kDnAccCol + uint32_t(g.npad) * uint32_t(p & 3);
#pragma unroll 1
  for (int c = 0; c < g.npad; c += 8) {
    float v[8];
    tc_ld8(acc + uint32_t(c), v);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int j = c + m;
      if (j < g.n) {
        const int ent = list[g.list0 + j];
        float *dst = reinterpret_cast<float *>(arena + arena::partial_off(ent >> 2, ent & 3)) + row;
        *dst = __fmul_rn(__fadd_rn(__fadd_rn(0.f, v[m]), 0.f), alpha2);
      }
    }
  }
}
// Two pairs' drains at once (pairs p, p + 1: one mma wait for both, two tcgen05.ld under one
// wait::ld per 8 columns), the per-element arithmetic and stores of down_unit_epilogue.
__device__ __forceinline__ void down_unit_epilogue2(uint8_t *arena, const Args &a, const Group &g,
                                                    int sib, uint8_t *smem, uint32_t tmem, int p,
                                                    int warp, int lane) {
  const int q = warp & 3;
  const int row0 =
      down_spread_page(sib, a.rank, 2 * p + (q >> 1)) * kDownRowsPerPage + 32 * (q & 1) + lane;
  const int row1 =
      down_spread_page(sib, a.rank, 2 * p + 2 + (q >> 1)) * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const uint32_t lq = uint32_t(q * 32) << 16;
  const uint32_t acc0 = tmem + lq + kDnAccCol + uint32_t(g.npad) * uint32_t(p & 3);
  const uint32_t acc1 = tmem + lq + kDnAccCol + uint32_t(g.npad) * uint32_t((p + 1) & 3);
#pragma unroll 1
  for (int c = 0; c < g.npad; c += 8) {
    float v0[8], v1[8];
    tc_ld8(acc0 + uint32_t(c), v0);
    tc_ld8(acc1 + uint32_t(c), v1);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int j = c + m;
      if (j < g.n) {
        const int ent = list[g.list0 + j];
        float *base = reinterpret_cast<float *>(arena + arena::partial_off(ent >> 2, ent & 3));
        base[row0] = __fmul_rn(__fadd_rn(__fadd_rn(0.f, v0[m]), 0.f), gb_alpha2);
        base[row1] = __fmul_rn(__fadd_rn(__fadd_rn(0.f, v1[m]), 0.f), gb_alpha2);
      }
    }
  }
}
// The NVFP4 Down loop's barrier (warps 0 and 4..7: every routed Down unit's opening and
// closing barriers and its task-slot release; warps 1..3 run the background FIN on barrier 6).
// Named barrier ids in use: 1 consumer_sync, 3 NORM, 4 this one, 5 / 6 GU epilogue (6 also the
// background FIN), 7 MXFP8 page release, 8 gather mode's B slots, 9 PACK.
constexpr int kDnOpenBarId = 4;
constexpr int kDnOpenBarThreads = 5 * 32;
// The unit's items: nitems items of the sibling from item `first` (even: whole page pairs); item
// first + i is K half (first + i) % 2 of pair (first + i) / 2, whose accumulator (column block pair
// & 3) and drain rows are the pair's, so a half unit runs exactly the MMAs and drains of its pairs
// in the whole unit.
__device__ __forceinline__ void
down_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, const Group &g, int sib,
                   int first, int nitems, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                   uint32_t mma_bar_s, uint32_t dacc_bar_s, uint32_t sfa_bar_s, uint32_t dn_ev0,
                   uint32_t img_bar0_s, uint32_t img_bar1_s, uint32_t img_use) {
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  // The unit's image buffer (unit img_use of the CTA: buffer 1 for even img_use, buffer 0 for odd,
  // as the producer) and its barrier phase: buffer 0 on gb_dnimg_bar (phase j = its j-th image),
  // buffer 1 on the gamma barrier (phase 1 + j; phase 0 was the gamma copy); unit img_use is image
  // j = img_use >> 1 of its buffer.
  const bool b1 = (img_use & 1u) == 0u;
  // Run by warps 0 and 4..7 only (kDnOpenBarThreads); warps 1..3 run the GU phase's pending
  // epilogue and then the background FIN loop (bg_fin_loop) beside the Down units.
  const uint32_t img_bar_s = b1 ? img_bar1_s : img_bar0_s;
  const uint32_t img_par = ((img_use >> 1) + (b1 ? 1u : 0u)) & 1u;
  const uint32_t img_off = b1 ? kDnImgSmemOff1 : kDnImgSmemOff;
  mbar_wait(img_bar_s, img_par);
  if (tid == 0)
    gb_alpha2 = __ldg(a.alpha2 + g.e);
  if (warp >= 4) {
    // SFB: lane j's 10 scale words (40 B) in every lane quarter.
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    const uint8_t *scales = smem + img_off + uint32_t(arena::kDnImgScalesRel) + lane * 40;
    uint32_t sf[16];
#pragma unroll
    for (int m = 0; m < 16; ++m)
      sf[m] = (m < kRoutedF / 64 && lane < g.npad)
                  ? *reinterpret_cast<const uint32_t *>(scales + 4 * m)
                  : 0u;
    tc_fence_after();
    tc_st_sfb16(tmem + quarter + kDnSfbCol, sf);
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    tc_fence_before();
  }
  named_sync(kDnOpenBarId, kDnOpenBarThreads);
  // Thread 0 loads the group's per-expert alpha2; warps 4..7 read the image's block scales.
  // The barrier completes those loads before thread 0 releases the image buffer.
  static_assert(kGroupCap <= 32, "the block-scale rows fit in the lanes of each SFB warp");
  if (tid == 0)
    mbar_arrive(smem_u32(&gb_dnfree[b1 ? 1 : 0]));
  tc_fence_after();
  if (warp == 0) {
    // The whole of warp 0 runs the issue loop on warp-uniform operands (lane 0 issues: the _w
    // forms), so the MMA descriptors stay in uniform registers.
    const uint32_t npad_u = __shfl_sync(0xffffffffu, uint32_t(g.npad), 0);
    const uint32_t ring_u = __shfl_sync(0xffffffffu, cons.ring.ring_s, 0);
    const uint32_t tmem_u = __shfl_sync(0xffffffffu, tmem, 0);
    const uint32_t h_s = __shfl_sync(0xffffffffu, smem_u32(smem + img_off), 0);
    const uint32_t full_u = __shfl_sync(0xffffffffu, cons.ring.full_s, 0);
    const uint32_t lbo_b = npad_u * 16u;
    const uint32_t idesc_u = idesc_nvf4(int(npad_u));
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      const int pair = (first + i) / kDownKPages, h = (first + i) % kDownKPages;
      const uint32_t item = item0 + uint32_t(i);
      const uint32_t slot = item % uint32_t(kRsN), ph = (item / uint32_t(kRsN)) & 1u;
      const uint32_t page = ring_u + slot * kRsbN;
      const uint32_t sfa = tmem_u + kDnSfaCol + 32u * slot;
      const uint32_t acc = tmem_u + kDnAccCol + npad_u * uint32_t(pair & 3);
      // The item's codes and scale panels (one copy on full). Its SFA bank's last reader (the MMAs
      // of the slot's previous use) completed before this phase was armed (the producer's mma
      // wait).
      mbar_wait(full_u + slot * 8u, ph);
      // In-unit pair i / 2 >= 4 overwrites the accumulator block of pair i / 2 - 4: wait the drain
      // event of that pair (warps 4..7's tcgen05.ld retired before their arrival).
      if (h == 0 && i >= 4 * kDownKPages) {
        const uint32_t e = dn_ev0 + uint32_t((i / kDownKPages - 4) >> 1);
        mbar_wait(dacc_bar_s + 8u * (e & 1u), (e >> 1) & 1u);
      }
      tc_fence_after();
      // SFA: the five 512-B scale panels -> the slot's bank (4 columns each, all lane quarters),
      // pipelined with the MMAs below (tcgen05.cp -> tcgen05.mma, same thread).
#pragma unroll
      for (int grp = 0; grp < kDownTcGroups; ++grp)
        tc_cp_sf_w(
            sfa + 4u * uint32_t(grp),
            tc_desc(page + kDownItem4ScaleOff + kTcSfBlockBytes * uint32_t(grp), 128u, 128u));
#pragma unroll
      for (int grp = 0; grp < kDownTcGroups; ++grp) {
        const int k = kDownTcGroups * h + grp; // K64 group of the slice
        // B: K32 columns 2 k, 2 k + 1 of the h codes.
        tc_mma_nvf4_w(acc, tc_desc(page + 256u * uint32_t(grp), 128u, kDownTcSbo),
                      tc_desc(h_s + 2u * uint32_t(k) * lbo_b, lbo_b, 128u), idesc_u,
                      sfa + 4u * uint32_t(grp), tmem_u + kDnSfbCol + 2u * uint32_t(k),
                      uint32_t(k != 0));
      }
      tc_commit_w(mma_bar_s + slot * 8u);
      // The slot's sfa phase (count 4, one arrival): the producer's refill waits it with mma.
      mbar_arrive4_w(sfa_bar_s + slot * 8u);
    }
  } else if (warp >= 4) {
    // Drain event e: in-unit pairs 2 e, 2 e + 1 (the last alone if np is odd) once the MMA of its
    // last item completed, then one arrival on dacc[(dn_ev0 + e) & 1] (count 4: warps 4..7). The
    // waited item d's mma barrier next completes for item d + kRsN (pair 2 e + 4's second item
    // with six slots), which the issuer starts only after this event (no phase aliasing;
    // static_assert below).
    static_assert(kDownKPages == 2 && kRsN >= 5,
                  "drain event e frees pairs 2 e, 2 e + 1 before item 4 e + 3 + kRsN (pair 2 e + 4 "
                  "or later) is issued");
    const int np = nitems / kDownKPages, p0 = first / kDownKPages;
#pragma unroll 1
    for (int dk = 0; dk < np; dk += 2) {
      const int two = dk + 1 < np ? 1 : 0;
      const uint32_t ditem = item0 + uint32_t(2 * (dk + two) + 1);
      mbar_wait(mma_bar_s + (ditem % uint32_t(kRsN)) * 8u, (ditem / uint32_t(kRsN)) & 1u);
      tc_fence_after();
      if (two)
        down_unit_epilogue2(arena, a, g, sib, smem, tmem, p0 + dk, warp, lane);
      else
        down_unit_epilogue(arena, a, g, sib, smem, tmem, p0 + dk, warp, lane);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(dacc_bar_s + 8u * ((dn_ev0 + uint32_t(dk >> 1)) & 1u));
    }
  }
  cons.item += uint32_t(nitems);
  tc_fence_before();
  named_sync(kDnOpenBarId, kDnOpenBarThreads);
  // The group's tokens (the unit's Down pieces each) are released by the caller's release request
  // (rel_post, after this barrier).
}

// ---- Shared expert (MXFP8, mma.sync), unit = (16-row GU tile, 64-token block) ----------------
// A = the tile's four K1792 pages, resident in the four ring slots for the unit (the token-parallel
// layer's mma.sync GU page arithmetic per token tile of eight); B = the block's xq rows staged per
// token tile at kBigOff (eight rows, the MXFP8 scales as BF16 words at kActScaleOff); the fold over
// the eight warps and the token-parallel layer's MXFP8 SwiGLU (BF16 gate / up, clamps, the exact
// sigmoid_f32); a_s BF16 into arena::kAct.
__device__ __forceinline__ void shgu_unit_producer(Producer &prod, const Args &a, int tile,
                                                   uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                   uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
  const uint8_t *base = a.sh_gu_pages + size_t(tile) * kGuPages * size_t(kGuPageBytes);
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kGuPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, base + size_t(p) * kGuPageBytes,
                  kGuPageBytes, prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u);
  }
  prod.item += uint32_t(kGuPages);
}
// One MXFP8 GU page of a token tile (the slot release is the caller's, mx_page_release).
__device__ __forceinline__ void shgu_page(uint32_t page_s, const uint32_t (&b0)[7],
                                          const uint32_t (&b1)[7], const uint32_t (&sb)[7],
                                          int warp, int lane, float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint4 af[7];
  uint32_t sw[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int g = warp * 7 + i;
    af[i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    float d[4];
    qmma_zero_h(d, af[i], b0[i], b1[i]);
    const uint32_t scale = ue8m0_pair_to_bf16x2(sw[i]);
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    const float sb_lo = __uint_as_float(sb[i] << 16), sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
    // Paired by row (adjacent HMMA outputs d[0], d[1] / d[2], d[3]: no register moves); per
    // element r += d (sa sb) exactly as the column pairing (same exact power-of-two scale product).
    scaled_accumulate_pair(run[0], run[1], d[0], d[1], sb_lo, sb_hi, sa_lo);
    scaled_accumulate_pair(run[2], run[3], d[2], d[3], sb_lo, sb_hi, sa_hi);
  }
}
// The MXFP8 GU units' (shared and routed) second fold buffer: the fold region's tail past the
// routed units' gate / up sums. Token tiles alternate between the two buffers, so a tile's fold
// reduction (warps 0..1) needs no closing CTA barrier: buffer b is rewritten only by the tile after
// next, whose stores follow the next tile's post-MMA barrier, which the reducing warps pass after
// their reduction.
constexpr uint32_t kMxFoldBytes =
    uint32_t(kConsumerWarps) * kTokTile * 20u * 4u; // [8 warps][8 tokens][20 rows]
constexpr uint32_t kMxFold1Off = kFoldOff + kMxFoldBytes + 64u * 32u * 4u; // + 13312
static_assert(kMxFold1Off + kMxFoldBytes <= kFoldOff + kFoldBytes,
              "two MXFP8 GU fold buffers beside the gate / up sums");
__device__ __forceinline__ float *mx_fold(uint8_t *smem, int tile_idx) {
  return reinterpret_cast<float *>(smem + ((tile_idx & 1) ? kMxFold1Off : kFoldOff));
}
// The BF16 scale words of a staged token tile ([group][8 tokens] at kActScaleOff, from the raw
// UE8M0 bytes [token][group] at kXsRawOff) for the groups this warp's gu_cache<true> reads (page p:
// groups 56 p + 7 warp + i, i < 7): every warp converts and reads only its own 28 groups, so the
// conversion ends with a __syncwarp instead of a CTA barrier (the words of tokens k >= m are zero,
// as the CTA-wide pass wrote them).
// Lane l takes page p = l / 8 and token k = l % 8 of this warp's groups (g = 56 p + 7 w + i, i <
// 7): the same 224 (group, token) entries as a (group, token)-major walk, each written once with
// the same value, at addresses base + compile-time offsets (no per-entry division by 7).
__device__ __forceinline__ void mx_scales_warp(uint8_t *smem, int warp, int lane, int m) {
  static_assert(kGuPageGroups == 7 * kConsumerWarps && kGuPages * kGuPageGroups == kG &&
                    kGuPages * kTokTile == 32,
                "warp w's groups: 56 p + 7 w + i; one (page, token) per lane");
  const int k = lane & (kTokTile - 1), g0 = (lane >> 3) * kGuPageGroups + warp * 7;
  const uint8_t *raw = smem + kXsRawOff + k * kG + g0;
  uint16_t *scales = reinterpret_cast<uint16_t *>(smem + kActScaleOff) + g0 * kTokTile + k;
  const bool live = k < m;
#pragma unroll
  for (int i = 0; i < 7; ++i)
    scales[i * kTokTile] = live ? uint16_t(ue8m0_byte_to_bf16_bits(raw[i])) : uint16_t(0);
  __syncwarp();
}
// The ring slot of a resident MXFP8 GU page (four-slot ring) whose last reads are done (the last
// token tile's page MMAs: every warp's fragments and scale words of the page are in registers):
// warps 4..7 arrive on the slot's sfa barrier (count 4) after their own reads, warps 0..3 sync on
// named barrier kPageRelBarId and tid 0 arrives on its mma barrier, so the producer refills the
// slot while the token tile's other pages, the fold and the reduction run. Named barrier ids in
// use: 1 consumers, 3 NORM, 4 Down opening, 5 / 6 GU epilogue, 7 this one (warps 0..3 only), 8
// gather mode (warps 1..3).
constexpr int kPageRelBarId = 7;
__device__ __forceinline__ void mx_page_release(uint32_t slot, int tid, int lane, int warp,
                                                uint32_t mma_bar_s, uint32_t sfa_bar_s) {
  if (warp >= 4) {
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sfa_bar_s + slot * 8u);
  } else {
    named_sync(kPageRelBarId, 4 * 32);
    if (tid == 0)
      mbar_arrive(mma_bar_s + slot * 8u);
  }
}
// The e4m3 k32 MMA's f16 expansion (see the shared Down page below for its derivation).
struct AWide {
  uint32_t lo[4], hi[4];
};
__device__ __forceinline__ uint32_t f16x2_of_e4m3x2(uint32_t w, int half) {
  uint32_t r;
  const uint16_t v = uint16_t(half ? (w >> 16) : (w & 0xffffu));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
__device__ __forceinline__ void widen_a(AWide &w, const uint4 &a) {
  w.lo[0] = f16x2_of_e4m3x2(a.x, 0);
  w.lo[1] = f16x2_of_e4m3x2(a.y, 0);
  w.lo[2] = f16x2_of_e4m3x2(a.z, 0);
  w.lo[3] = f16x2_of_e4m3x2(a.w, 0);
  w.hi[0] = f16x2_of_e4m3x2(a.x, 1);
  w.hi[1] = f16x2_of_e4m3x2(a.y, 1);
  w.hi[2] = f16x2_of_e4m3x2(a.z, 1);
  w.hi[3] = f16x2_of_e4m3x2(a.w, 1);
}
__device__ __forceinline__ void qmma_zero_w(float (&d)[4], const AWide &a, uint32_t b0,
                                            uint32_t b1) {
  const uint32_t b0l = f16x2_of_e4m3x2(b0, 0), b1l = f16x2_of_e4m3x2(b1, 0);
  const uint32_t b0h = f16x2_of_e4m3x2(b0, 1), b1h = f16x2_of_e4m3x2(b1, 1);
  const float z = 0.f;
  float c0, c1, c2, c3;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
      : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
      : "r"(a.lo[0]), "r"(a.lo[1]), "r"(a.lo[2]), "r"(a.lo[3]), "r"(b0l), "r"(b1l), "f"(z));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a.hi[0]), "r"(a.hi[1]), "r"(a.hi[2]), "r"(a.hi[3]), "r"(b0h), "r"(b1h));
  // No trailing zero add (the instruction's expansion adds its zero accumulator last): it only
  // turns a -0 sum into +0, and every caller folds d into its running sum with a fused
  // multiply-add (scaled_accumulate_pair), whose result is the same for +-0 (the running sum starts
  // at +0 and never becomes -0), so the outputs are unchanged.
  d[0] = c0;
  d[1] = c1;
  d[2] = c2;
  d[3] = c3;
}
// ---- The NVFP4 instance's shared GU unit with its A operand widened once into TMEM ------------
// In the NVFP4 instance the shared GU units run in the ROUTER phase, where TMEM (its 512 columns,
// allocated at entry) is idle until the GU phase. Every warp widens its 28 e4m3 A fragments (4
// pages x 7 K32 groups; the f16 halves of the mma expansion, 8 of its 12 F2FP per group and token
// tile) once per UNIT instead of once per token tile and parks them in its lane quarter of TMEM
// (warp w: columns (w / 4) x kShgTmCols .., page p at + kShgTmPage p: group i's lo / hi halves at +
// 8 i, the page's seven BF16x2 scale pairs at + 56), then each token tile reads them back with
// tcgen05.ld; the four pages' ring slots return as soon as they are parked (the producer streams
// the next task's pages meanwhile). Per token tile the arithmetic is that of a per-tile widening
// (qmma_zero_w, the same operands and HMMA chain; groups 0..6 of pages 0..3 in order; the same
// fold, reduction and SwiGLU), so every a_s value is the same.
constexpr uint32_t kShgTmPage = 64u; // columns per page: 56 A + 8 scales
constexpr uint32_t kShgTmCols = uint32_t(kGuPages) * kShgTmPage; // 256 per warp
static_assert(2u * kShgTmCols <= moe::kTcCols && kGuPageGroups == 7 * kConsumerWarps,
              "two warps per TMEM lane quarter, 256 columns each");
__device__ __forceinline__ void tc_st_x8(uint32_t taddr, const uint32_t (&v)[8]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
      : "memory");
}
__device__ __forceinline__ void tc_ld_x8(uint32_t taddr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
                 "=r"(v[7])
               : "r"(taddr)
               : "memory");
}
__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// Group i of a token tile on the parked A (eight words: lo[0..3], hi[0..3]) and scale pair sc.
__device__ __forceinline__ void shgu_group_tm(const uint32_t (&w8)[8], uint32_t sc, uint32_t b0,
                                              uint32_t b1, uint32_t sb, float (&run)[4]) {
  AWide w;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    w.lo[k] = w8[k];
    w.hi[k] = w8[4 + k];
  }
  float d[4];
  qmma_zero_w(d, w, b0, b1);
  const float sa_lo = __uint_as_float(sc << 16), sa_hi = __uint_as_float(sc & 0xffff0000u);
  const float sb_lo = __uint_as_float(sb << 16), sb_hi = __uint_as_float(sb & 0xffff0000u);
  // Both row pairs in one statement (d[0], d[1] / d[2], d[3]: adjacent HMMA outputs, no register
  // moves): per element r += d (sa sb) exactly as the column pairing (the same exact power-of-two
  // scale product, the same FMA).
  asm("{\n"
      " .reg .b64 vr0, vr1, vd0, vd1, vs, vx0, vx1;\n"
      " mov.b64 vr0, {%0, %1};\n"
      " mov.b64 vr1, {%2, %3};\n"
      " mov.b64 vd0, {%4, %5};\n"
      " mov.b64 vd1, {%6, %7};\n"
      " mov.b64 vs, {%8, %9};\n"
      " mov.b64 vx0, {%10, %10};\n"
      " mov.b64 vx1, {%11, %11};\n"
      " mul.rn.f32x2 vx0, vs, vx0;\n"
      " mul.rn.f32x2 vx1, vs, vx1;\n"
      " fma.rn.f32x2 vr0, vd0, vx0, vr0;\n"
      " fma.rn.f32x2 vr1, vd1, vx1, vr1;\n"
      " mov.b64 {%0, %1}, vr0;\n"
      " mov.b64 {%2, %3}, vr1;\n"
      "}"
      : "+f"(run[0]), "+f"(run[1]), "+f"(run[2]), "+f"(run[3])
      : "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]), "f"(sb_lo), "f"(sb_hi), "f"(sa_lo), "f"(sa_hi));
}
__device__ __forceinline__ void shgu_unit_consumer_tm(Consumer &cons, const Args &a, uint8_t *arena,
                                                      int tile, int blk, uint8_t *smem, int tid,
                                                      int lane, int warp, uint32_t mma_bar_s,
                                                      uint32_t sfa_bar_s, uint32_t xq_bar_s,
                                                      uint32_t &xq_use, uint32_t tmem) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, t1 = min(t0 + kRouterBlock, a.tokens);
  const auto stage = [&](int tt) {
    if (tid == 0) {
      mbar_arrive_expect_tx(xq_bar_s, uint32_t(kTokTile) * (kActStride + kG));
      bulk_g2s(smem_u32(smem + kBigOff), arena + arena::xq_pitched_off(tt),
               uint32_t(kTokTile) * kActStride, xq_bar_s);
      bulk_g2s(smem_u32(smem + kXsRawOff),
               arena + m3moe::arena::kXqScales + size_t(tt) * m3moe::arena::kXqScalesTok,
               uint32_t(kTokTile) * kG, xq_bar_s);
    }
  };
  static_assert(size_t(kActStride) == arena::kXqPitch && kTokTile * kActStride == kActScaleOff,
                "the eight pitched xq rows are one bulk copy filling the staging rows exactly");
  stage(t0);
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  // This warp's TMEM columns (its lane quarter; the previous task's TMEM accesses of these columns,
  // by this warp, completed before its fence::before_thread_sync and the barriers since).
  const uint32_t tq = tmem + (uint32_t((warp & 3) * 32) << 16) + uint32_t(warp >> 2) * kShgTmCols;
  tc_fence_after();
#pragma unroll 1
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t item = item0 + uint32_t(p), slot = item % uint32_t(kRingSlots);
    mbar_wait(cons.ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
    const uint32_t page_s = cons.ring.ring_s + slot * kRingSlotBytes;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      AWide w;
      widen_a(w, lds_128(page_s + uint32_t(warp * 7 + i) * kFragBytes + uint32_t(lane) * 16u));
      const uint32_t v[8] = {w.lo[0], w.lo[1], w.lo[2], w.lo[3],
                             w.hi[0], w.hi[1], w.hi[2], w.hi[3]};
      tc_st_x8(tq + kShgTmPage * uint32_t(p) + 8u * uint32_t(i), v);
    }
    uint32_t sv[8];
#pragma unroll
    for (int i = 0; i < 7; ++i)
      sv[i] = ue8m0_pair_to_bf16x2(
          lds_u16(page_s + kScaleOff + uint32_t(warp * 7 + i) * 16u + uint32_t(lane >> 2) * 2u));
    sv[7] = 0u;
    tc_st_x8(tq + kShgTmPage * uint32_t(p) + 56u, sv);
    // The stores retired (their source registers free, the columns readable by this warp's loads).
    tc_wait_st();
    // Every warp's reads of page p are parked in TMEM: its ring slot returns.
    mx_page_release(slot, tid, lane, warp, mma_bar_s, sfa_bar_s);
  }
  constexpr int kFoldRows = 16 + 4;
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    const bool last = tt + kTokTile >= t1;
    float *fold = mx_fold(smem, (tt - t0) / kTokTile);
    mbar_wait(xq_bar_s, xq_use & 1u);
    ++xq_use;
    mx_scales_warp(smem, warp, lane, kTokTile);
    uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
    gu_cache<true>(smem_u32(smem + kBigOff), smem_u32(smem + kActScaleOff), warp, lane, b0, b1, bs);
    // Every warp's B fragments are in registers: the rows, raw scales and BF16 scales of this
    // tile are dead, so the next tile's copies may overwrite them.
    consumer_sync();
    if (tt + kTokTile < t1)
      stage(tt + kTokTile);
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t tp = tq + kShgTmPage * uint32_t(p);
      {
        uint32_t w0[8], w1[8], w2[8], w3[8], sv[8];
        tc_ld_x8(tp, w0);
        tc_ld_x8(tp + 8u, w1);
        tc_ld_x8(tp + 16u, w2);
        tc_ld_x8(tp + 24u, w3);
        tc_ld_x8(tp + 56u, sv);
        tc_wait_ld();
        shgu_group_tm(w0, sv[0], b0[p][0], b1[p][0], bs[p][0], run);
        shgu_group_tm(w1, sv[1], b0[p][1], b1[p][1], bs[p][1], run);
        shgu_group_tm(w2, sv[2], b0[p][2], b1[p][2], bs[p][2], run);
        shgu_group_tm(w3, sv[3], b0[p][3], b1[p][3], bs[p][3], run);
        uint32_t w4[8], w5[8], w6[8];
        tc_ld_x8(tp + 32u, w4);
        tc_ld_x8(tp + 40u, w5);
        tc_ld_x8(tp + 48u, w6);
        tc_wait_ld();
        shgu_group_tm(w4, sv[4], b0[p][4], b1[p][4], bs[p][4], run);
        shgu_group_tm(w5, sv[5], b0[p][5], b1[p][5], bs[p][5], run);
        shgu_group_tm(w6, sv[6], b0[p][6], b1[p][6], bs[p][6], run);
      }
    }
    store_partial(fold, kFoldRows, warp, 0, lane, run);
    consumer_sync();
    if (tid < kTokTile * 8) {
      const int tok = tid / 8, ch = tid % 8;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int off = (w * kTokTile + tok) * kFoldRows + ch;
        gate = __fadd_rn(gate, fold[off]);
        up = __fadd_rn(up, fold[off + 8]);
      }
      gate = round_bf16(gate);
      up = round_bf16(up);
      const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
      const float t_u = __fadd_rn(u, 1.0f);
      const float act = __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
      reinterpret_cast<uint16_t *>(
          arena + m3moe::arena::kAct)[size_t(tt + tok) * kSharedF + tile * 8 + ch] =
          f32_to_bf16_bits(act);
    }
    // The last tile's reduction (warps 0..1: its a_s stores, published by the caller's tid 0 after
    // this barrier) and the fold are closed by a CTA barrier; earlier tiles alternate fold buffers.
    if (last)
      consumer_sync();
  }
  // This unit's TMEM loads (waited) precede the next task's TMEM accesses (the GU phase's MMAs and
  // scale stores, or the next shared unit's stores) across the barriers in between.
  tc_fence_before();
  cons.item += uint32_t(kGuPages);
}

__device__ __forceinline__ void shgu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                   int tile, int blk, uint8_t *smem, int tid,
                                                   int lane, int warp, uint32_t mma_bar_s,
                                                   uint32_t sfa_bar_s, uint32_t xq_bar_s,
                                                   uint32_t &xq_use) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, t1 = min(t0 + kRouterBlock, a.tokens);
  // Stage token tile tt on xq_bar (tid 0, two copies): the eight pitched xq rows, consecutive at
  // the staging pitch (kActStride == kXqPitch, written by NORM), then the eight tokens' scales.
  // Tile tt + 8 is staged as soon as every warp holds tile tt's B fragments in registers (gu_cache,
  // then the consumer barrier), so its copies land while tile tt's MMAs, fold and SwiGLU run.
  const auto stage = [&](int tt) {
    if (tid == 0) {
      mbar_arrive_expect_tx(xq_bar_s, uint32_t(kTokTile) * (kActStride + kG));
      bulk_g2s(smem_u32(smem + kBigOff), arena + arena::xq_pitched_off(tt),
               uint32_t(kTokTile) * kActStride, xq_bar_s);
      bulk_g2s(smem_u32(smem + kXsRawOff),
               arena + m3moe::arena::kXqScales + size_t(tt) * m3moe::arena::kXqScalesTok,
               uint32_t(kTokTile) * kG, xq_bar_s);
    }
  };
  static_assert(size_t(kActStride) == arena::kXqPitch && kTokTile * kActStride == kActScaleOff,
                "the eight pitched xq rows are one bulk copy filling the staging rows exactly");
  // The first tile is staged at the unit start: the big region's earlier readers passed the
  // previous task's closing barrier.
  stage(t0);
  // The four pages (full barriers of ring items item0 .. item0 + 3).
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    mbar_wait(cons.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
              (item / uint32_t(kRingSlots)) & 1u);
  }
  constexpr int kFoldRows = 16 + 4;
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    const bool last = tt + kTokTile >= t1;
    float *fold = mx_fold(smem, (tt - t0) / kTokTile);
    mbar_wait(xq_bar_s, xq_use & 1u);
    ++xq_use;
    mx_scales_warp(smem, warp, lane, kTokTile);
    uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
    gu_cache<true>(smem_u32(smem + kBigOff), smem_u32(smem + kActScaleOff), warp, lane, b0, b1, bs);
    // Every warp's B fragments are in registers: the rows, raw scales and BF16 scales of this
    // tile are dead, so the next tile's copies may overwrite them.
    consumer_sync();
    if (tt + kTokTile < t1)
      stage(tt + kTokTile);
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t item = item0 + uint32_t(p);
      shgu_page(cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes, b0[p], b1[p],
                bs[p], warp, lane, run);
      // The last token tile: page p's slot returns right after its reads (mx_page_release), so
      // the producer refills it while the remaining pages, the fold and the reduction run.
      if (last)
        mx_page_release(item % uint32_t(kRingSlots), tid, lane, warp, mma_bar_s, sfa_bar_s);
    }
    store_partial(fold, kFoldRows, warp, 0, lane, run);
    consumer_sync();
    if (tid < kTokTile * 8) {
      const int tok = tid / 8, ch = tid % 8;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int off = (w * kTokTile + tok) * kFoldRows + ch;
        gate = __fadd_rn(gate, fold[off]);
        up = __fadd_rn(up, fold[off + 8]);
      }
      gate = round_bf16(gate);
      up = round_bf16(up);
      const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
      const float t_u = __fadd_rn(u, 1.0f);
      const float act = __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
      reinterpret_cast<uint16_t *>(
          arena + m3moe::arena::kAct)[size_t(tt + tok) * kSharedF + tile * 8 + ch] =
          f32_to_bf16_bits(act);
    }
    // The last tile's reduction (warps 0..1: its a_s stores, published by the caller's tid 0 after
    // this barrier) and the fold are closed by a CTA barrier; earlier tiles alternate fold buffers
    // instead (mx_fold).
    if (last)
      consumer_sync();
  }
  cons.item += uint32_t(kGuPages);
}

// ---- Shared expert Down, unit = (64-row page p of the 112, 64-token block) -------------------
// A = the page's two K320 half pages (ring slots, resident for the unit), B = the block's a_s rows
// quantized to MXFP8 per token (qmx_group32_bf16_pair) at kBigOff (Qmx rows at kDownActStride,
// then the BF16 scale words), 8 tokens per inner step; the two K-half partials of a row are
// added in the fixed order (0 + p0) + p1 and stored to the shared partial [tok][kH].
constexpr uint32_t kShQOff = moe::kBigOff; // [64][kDownActStride]
constexpr uint32_t kShSclOff =
    kShQOff + uint32_t(kRouterBlock) * moe::kDownActStride; // [20][64] u16
static_assert(kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u <=
                  moe::kBigOff + moe::kBigBytes,
              "shared Down staging fits");
static_assert(kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u <= kDnImgSmemOff,
              "the shared Down staging ends before the routed Down image buffer");
// The shared Down units' token-tile fold in two banks of kSharedDownFoldFloats:
// token tile i uses bank i & 1, so a tile's fold reduction needs no closing CTA barrier (the fold
// region is the Down phase's own).
constexpr uint32_t kDnFoldBankBytes = kSharedDownFoldFloats * 4u;
static_assert(2u * kDnFoldBankBytes <= kFoldBytes, "two Down fold banks fit the fold region");
// The banks sit at the top of the fold region. Their users (the shared Down units) never run beside
// the Down image buffer 1 / kRsN-slot ring that overlap them: the shared Down pages run on the
// ROUTER-phase slots only (no shared unit in the Down phase, below).
constexpr uint32_t kDnFoldOff = kFoldOff + kFoldBytes - 2u * kDnFoldBankBytes;
static_assert(kDnFoldOff >= kFoldOff && kDnFoldOff % 16u == 0u, "the Down fold banks");
__device__ __forceinline__ float *dn_fold(uint8_t *smem, int tile_idx) {
  return reinterpret_cast<float *>(smem + kDnFoldOff + uint32_t(tile_idx & 1) * kDnFoldBankBytes);
}
template <int kRS, uint32_t kRSB>
__device__ __forceinline__ void shdown_unit_producer(Producer &prod, const Args &a, int page,
                                                     uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                     uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
  const uint8_t *base = a.sh_down_pages + size_t(page) * kDownKPages * kDownPageBytes;
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    const uint32_t slot = item % uint32_t(kRS), use = item / uint32_t(kRS);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kDownPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRSB, base + size_t(h) * kDownPageBytes, kDownPageBytes,
                  prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u);
  }
  prod.item += uint32_t(kDownKPages);
}
// One MXFP8 Down half page (64 rows x K320) of eight tokens without the slot release (the
// token-parallel layer's Down page otherwise): warp (tile = warp / 2, groups g0 .. g0 + 4). The
// page's A fragments and scale words do not depend on the token tile: shdown_page_frags loads them
// once per unit, shdown_page_mma runs one token tile on them (the token-parallel layer's Down page
// arithmetic and order). The e4m3 k32 MMA from zero as its own sm_103a expansion on A widened ONCE
// per unit (the f16 mirror of the instruction): ptxas expands mma.sync.m16n8k32 e4m3 into the f16x2
// widening (F2FP) of the LOW and HIGH 16-bit halves of every 32-bit operand word, HMMA.16816.F32 of
// the low halves from zero, HMMA.16816.F32 of the high halves chained on it, and the accumulator
// (here zero) added last. The shared Down unit's A fragments (the warp's 5 groups of each half
// page) and scale words are the same for every token tile of the unit, so their halves are widened
// once per unit (AWide) instead of once per token tile; per token tile only the B words' halves are
// widened. Same operands, same grouping, same HMMA chain and the same final FADD as the
// instruction: bitwise the instruction's result.
__device__ __forceinline__ void shdown_page_frags(uint32_t page, int tile, int g0, int lane,
                                                  uint4 (&af)[5], uint32_t (&sw)[5]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int tg = tile * kDownPageGroups + g0 + i;
    af[i] = lds_128(page + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = lds_u16(page + kScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u);
  }
}
// One token tile on the unit's widened A fragments and BF16x2 scale pairs (both converted once per
// unit).
__device__ __forceinline__ void shdown_page_mma(const AWide (&aw)[5], const uint32_t (&sc)[5],
                                                const uint32_t (&b0)[5], const uint32_t (&b1)[5],
                                                const uint32_t (&sb)[5], float (&run)[4]) {
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    float d[4];
    qmma_zero_w(d, aw[i], b0[i], b1[i]);
    const uint32_t scale = sc[i];
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    const float sb_lo = __uint_as_float(sb[i] << 16), sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
    // Paired by row (adjacent HMMA outputs d[0], d[1] / d[2], d[3]: no register moves); per
    // element r += d (sa sb) exactly as the column pairing (same exact power-of-two scale product).
    scaled_accumulate_pair(run[0], run[1], d[0], d[1], sb_lo, sb_hi, sa_lo);
    scaled_accumulate_pair(run[2], run[3], d[2], d[3], sb_lo, sb_hi, sa_hi);
  }
}
// The block's Qmx image of a_s (token k of the block: row k at kDownActStride, scale words [g][k]),
// quantised ONCE per 64-token block into arena::kShQB (the reserved shared-Down image region) by
// the CTA of the block's last shared GU unit (sh_block_arrive) instead of once per shared Down
// unit: the same qmx_group32_bf16_pair bytes a per-unit staging would store into shared memory,
// stored to the image (the layout is the staging layout: rows, then the scale words at
// kDnQmxSclRel). kShBatch tasks' loads (ld.global.cg: a_s acquired through the block word) in
// flight per thread; the task count n x 40 is a multiple of 320, so every pass runs whole warps
// (the pair shuffles).
constexpr uint32_t kShQDoneTarget =
    uint32_t(kGuTilesPerExpert); // the block word: its shared GU units' arrivals
constexpr uint32_t kShQImgTarget = kShQDoneTarget + 1u; // then the release of its image
static_assert(arena::kDnQmxSclRel == size_t(kRouterBlock) * moe::kDownActStride &&
                  kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  arena::sh_q_off(1) - arena::sh_q_off(0) == arena::kDnQmxBytes &&
                  arena::kShQB % 16 == 0 && arena::kDnQmxBytes % 16 == 0 &&
                  (8u * moe::kDownActStride) % 16u == 0,
              "the block image is the shared Down staging layout, bulk-copyable");
__device__ __forceinline__ void sh_block_quant(const Args &a, uint8_t *arena, int blk, int tid) {
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  uint8_t *img = arena + arena::sh_q_off(blk);
  constexpr int kLanesPerTok = 2 * kRoutedFGroups; // 40 (pairs of half-groups)
  constexpr int kShBatch = 2;                      // once per block
  const int total = n * kLanesPerTok;
#pragma unroll 1
  for (int i0 = tid; i0 < total; i0 += kShBatch * kConsumerThreads) {
    uint4 v[kShBatch][2];
#pragma unroll
    for (int b = 0; b < kShBatch; ++b) {
      const int i = i0 + b * kConsumerThreads;
      if (i < total) {
        const int k = i / kLanesPerTok, q = (i % kLanesPerTok) >> 1, half = i & 1;
        const uint4 *src = reinterpret_cast<const uint4 *>(
            arena + m3moe::arena::kAct + (size_t(t0 + k) * kSharedF + q * 32) * 2);
        v[b][0] = __ldcg(src + 2 * half);
        v[b][1] = __ldcg(src + 2 * half + 1);
      }
    }
#pragma unroll
    for (int b = 0; b < kShBatch; ++b) {
      const int i = i0 + b * kConsumerThreads;
      if (i < total) {
        const int k = i / kLanesPerTok, q = (i % kLanesPerTok) >> 1;
        qmx_group32_bf16_pair(v[b], img + k * kDownActStride + q * 32,
                              reinterpret_cast<uint16_t *>(img + arena::kDnQmxSclRel) +
                                  q * kRouterBlock + k,
                              i, 0xffffffffu);
      }
    }
  }
}
// After a shared GU unit of block blk (its a_s stores precede the unit consumer's closing
// barrier): one acq_rel arrival on the block word (kCntShQ, reserved for this, reset at
// exit); the arrival returning kShQDoneTarget - 1 (the block's last unit; the RMW chain's release
// sequence orders every unit's a_s stores before it) quantises the block's image and releases it
// (kShQImgTarget). All consumer threads.
__device__ __forceinline__ void sh_block_arrive(const Args &a, uint8_t *arena, int blk, int tid,
                                                bool discard_xq = false) {
  if (tid == kAcqTid) // acq_rel: the block's other units' a_s rows (read below with ld.global.cg)
    gb_lastarr = atom_add_acq_rel_gpu(sh_q_word(arena, blk), 1u);
  consumer_sync();
  if (gb_lastarr != kShQDoneTarget - 1u)
    return;
  sh_block_quant(a, arena, blk, tid);
  consumer_sync();
  if (tid == 0)
    red_release_gpu_add(sh_q_word(arena, blk), 1u);
  if (discard_xq) {
    // NVFP4 (discard_xq; a discard point): the block's pitched MXFP8 rows and their scales
    // are dead: their only readers in this instance are the block's shared GU units' staging copies
    // (completed before each unit's a_s stores and its acq_rel arrival, all acquired by this, the
    // last, arrival). Whole lines: eight rows / scale rows are 449 / 14 lines.
    static_assert(arena::kXqPitched % 128 == 0 && (8 * arena::kXqPitch) % 128 == 0 &&
                      m3moe::arena::kXqScales % 128 == 0 &&
                      (8 * m3moe::arena::kXqScalesTok) % 128 == 0,
                  "eight pitched xq rows / scale rows are whole lines");
    const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
    const int xl = int(size_t(n) * arena::kXqPitch / 128),
              sl = int(size_t(n) * m3moe::arena::kXqScalesTok / 128);
    const uint8_t *xb = arena + arena::xq_pitched_off(t0);
    const uint8_t *sb = arena + m3moe::arena::kXqScales + size_t(t0) * m3moe::arena::kXqScalesTok;
    for (int l = tid; l < xl + sl; l += kConsumerThreads)
      l2_discard(l < xl ? xb + size_t(l) * 128u : sb + size_t(l - xl) * 128u);
  }
}
template <int kRS, uint32_t kRSB>
__device__ __forceinline__ void
shdown_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, int page, int blk,
                     uint8_t *smem, int tid, int lane, int warp, uint32_t mma_bar_s,
                     uint32_t sfa_bar_s, uint32_t img_bar_s, uint32_t &img_use, int &img_blk) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  // The block's image (released on its word: every shared GU unit of the block done, then
  // quantised) into the staging rows / scale words: rows 0 .. n - 1 and the scale block, one bulk
  // copy each on img_bar (this CTA's earlier readers of the staging region passed the previous
  // task's closing barrier; its generic writers fenced before it: at the GU phase end, a previous
  // shared Down unit's caller (done_task's fence)). img_blk = the block whose image the staging
  // rows already hold (this CTA's previous shared Down unit, nothing written to the staging region
  // since: the caller resets it to -1 at the phase start): then neither the copy nor its wait is
  // needed (the image of a block is written once per call, before its word's release, which that
  // earlier unit acquired).
  const bool reuse = img_blk == blk;
  img_blk = blk;
  if (!reuse && tid == 0) {
    uint32_t *const w = sh_q_word(arena, blk);
    while (static_cast<int32_t>(ld_relaxed_gpu(w) - kShQImgTarget) < 0)
      __nanosleep(32);
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    const uint8_t *img = arena + arena::sh_q_off(blk);
    constexpr uint32_t kSclBytes = uint32_t(kRoutedFGroups) * kRouterBlock * 2u;
    mbar_arrive_expect_tx(img_bar_s, uint32_t(n) * moe::kDownActStride + kSclBytes);
    bulk_g2s(smem_u32(smem + kShQOff), img, uint32_t(n) * moe::kDownActStride, img_bar_s);
    bulk_g2s(smem_u32(smem + kShSclOff), img + arena::kDnQmxSclRel, kSclBytes, img_bar_s);
  }
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    mbar_wait(cons.ring.full_s + (item % uint32_t(kRS)) * 8u, (item / uint32_t(kRS)) & 1u);
  }
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint4 af[kDownKPages][5];
  uint32_t sw[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
    shdown_page_frags(cons.ring.ring_s + ((item0 + uint32_t(h)) % uint32_t(kRS)) * kRSB, tile, g0,
                      lane, af[h], sw[h]);
  // A widened and the scale pairs converted once per unit (registers; the ring slots' last reads
  // are above).
  AWide aw[kDownKPages][5];
  uint32_t sc[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      widen_a(aw[h][i], af[h][i]);
      sc[h][i] = ue8m0_pair_to_bf16x2(sw[h][i]);
    }
  // The image is waited only now: the page fragments above (ring slots, not the staging region) are
  // read while its copy is in flight.
  if (!reuse) {
    mbar_wait(img_bar_s, img_use & 1u);
    ++img_use;
  }
#pragma unroll 1
  for (int k0 = 0; k0 < n; k0 += kTokTile) {
    float *fold = dn_fold(smem, k0 / kTokTile); // [2 halves][8 tok][68], alternating banks
    uint32_t b0[kDownKPages][5], b1[kDownKPages][5], sb[kDownKPages][5];
#pragma unroll
    for (int h = 0; h < kDownKPages; ++h)
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        const int g = kDownPageGroups * h + g0 + i;
        act_frag(smem_u32(smem + kShQOff + k0 * kDownActStride), kDownActStride, uint32_t(g) * 32u,
                 lane, b0[h][i], b1[h][i]);
        sb[h][i] =
            lds_u32(smem_u32(smem + kShSclOff) + (uint32_t(g) * kRouterBlock + uint32_t(k0)) * 2u +
                    uint32_t(lane & 3) * 4u);
      }
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < kDownKPages; ++h)
      shdown_page_mma(aw[h], sc[h], b0[h], b1[h], sb[h], run);
    const int tok0 = 2 * (lane & 3), row0 = tile * 16 + (lane >> 2);
    float *dst = fold + (warp & 1) * kSharedDownHalfFloats + tok0 * kSharedDownFoldStride + row0;
    dst[0] = run[0];
    dst[kSharedDownFoldStride] = run[1];
    dst[8] = run[2];
    dst[kSharedDownFoldStride + 8] = run[3];
    consumer_sync();
    if (k0 == 0) {
      // The two half pages' slots return after the first token tile: the page reads of every warp
      // (its A fragments and scale words, shdown_page_frags, kept in registers for the unit)
      // precede the barrier above, so the producer streams the next unit's pages while the
      // remaining token tiles run.
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h) {
        const uint32_t slot = (item0 + uint32_t(h)) % uint32_t(kRS);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_bar_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_bar_s + slot * 8u);
      }
    }
    for (int i = tid; i < kTokTile * kDownRowsPerPage; i += kConsumerThreads) {
      const int k = i / kDownRowsPerPage, r = i % kDownRowsPerPage;
      if (k0 + k < n) {
        const float p0 = fold[k * kSharedDownFoldStride + r];
        const float p1 = fold[kSharedDownHalfFloats + k * kSharedDownFoldStride + r];
        reinterpret_cast<float *>(arena +
                                  arena::sh_partial_off(t0 + k0 + k))[page * kDownRowsPerPage + r] =
            __fadd_rn(__fadd_rn(0.f, p0), p1);
      }
    }
    // No closing barrier: the next token tile folds into the other bank; bank b is rewritten two
    // tiles later, behind the next tile's post-fold barrier, which every thread reaches after its
    // reads of bank b. The unit's sh_partial stores are ordered before the block word's release by
    // the caller's barrier.
  }
  cons.item += uint32_t(kDownKPages);
}

// The shared expert's Qmx block image (arena::sh_q_off, staged into kShQOff / kShSclOff): the
// rows [64][kDownActStride], then the BF16 scale words [20][64], one contiguous copy.
static_assert(kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u ==
                      kShQOff + uint32_t(arena::kDnQmxBytes) &&
                  uint32_t(moe::kDownActStride) == uint32_t(kMoeActQRowStride),
              "a Qmx block image is the staging rows and scale words, contiguous");

// ---- FIN task: token t, owner slices o0 .. o1 - 1 -> this rank's pre-merged RS records ----------
// m[r] = (((p0 w0 + p1 w1) + p2 w2) + p3 w3) + sh (FP32, the selections in order, the shared expert
// last; sh = +0 in a layer without a shared expert) for the rows of the token, as kRsRecPerSlice
// records of three values per owner slice o into owner o's inbox1 slot of this rank. Waits the
// token's kDnFinPiecesPerTok Down pieces and, with a shared expert, its block's
// kShDownUnitsPerBlock shared Down units (both counters polled together). The rows are read in warp
// windows of 128 records (384 rows of one slice; the window map below): every load instruction is
// one contiguous 512-B range of a part (the 4-B windows' lines with a quarter of the load
// instructions); rows past the slice end are 0, records past kRsRecPerSlice are not stored.
constexpr int kFinWRows = 384; // rows (128 records) per window
constexpr int kFinSliceW = (kOwnerRows + kFinWRows - 1) / kFinWRows; // 3 windows per owner slice
// A warp's row buffer: one full window (384 rows), then one short window (128 rows and the
// zero row 896 read by the slice's last record), padded to 16 B.
constexpr int kFinBufFloats = kFinWRows + 128 + 4;
static_assert(
    kFinWRows % 3 == 0 && kFinWRows == 3 * 128 && kFinSliceW == 3 &&
        kOwnerRows == 2 * kFinWRows + 128 && kRsRecPerSlice == 2 * (kFinWRows / 3) + 43 &&
        kRsRecPerSlice * 3 >= kOwnerRows && (kRsRecPerSlice - 1) * 3 < kOwnerRows &&
        kOwnerRows % 4 == 0 && kH % 4 == 0 && kFinBufFloats % 4 == 0 &&
        uint32_t(kConsumerWarps * kFinBufFloats * 4) <= moe::kFoldBytes && kConsumerWarps == 8,
    "a slice is two full windows and one short window (16-B loads); its last record holds "
    "its last rows; the warps' row buffers fit the fold region");
// kParts (true in this segment's NVFP4 instances): no token-word poll here; every consumer thread
// issues a part's loads (a selection's partial or the shared partial) once that part's barrier
// gb_finp[part] completed (the producer thread's acquire of the part's word, fin_part_poll), so at
// the token's last Down part only that selection's loads remain.
// owner_pre (tid 0): the CTA's OWNER ticket, claimed here as soon as this thread's loads of every
// part are issued (the task's data are complete), so that the claim's round trip overlaps the rest
// of the task (the sums, the record stores, the barrier and the discards); moeb_body publishes it
// as gb_owner_word. The claims follow the order in which the CTAs' FIN tasks complete, up to the
// task's last part.
template <bool kParts>
__device__ __forceinline__ void fin_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int o0, int o1, int tid, bool shared, uint8_t *smem,
                                          uint32_t &owner_pre) {
  // The token's route weights (two epoch-tagged route records, written by ROUTE long before; data
  // and tag in one 16-B record, the tag checked below against this call's epoch) are loaded by
  // every thread before the piece wait, so their round trip overlaps it instead of following the
  // barrier; the partial loads still follow the acquire.
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0, hi0, lo1, hi1;
  ld_rec(rr, lo0, hi0);
  ld_rec(rr + 16, lo1, hi1);

  // The route weights (the records loaded above; re-polled only if a tag is not this call's epoch).
  float w[4];
  {
    while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
      __nanosleep(32);
      ld_rec(rr, lo0, hi0);
      ld_rec(rr + 16, lo1, hi1);
    }
    w[0] = __uint_as_float(uint32_t(hi0));
    w[1] = __uint_as_float(uint32_t(lo1));
    w[2] = __uint_as_float(uint32_t(lo1 >> 32));
    w[3] = __uint_as_float(uint32_t(hi1));
  }
  // Partials: other CTAs' stores, acquired by the producer thread, per part, before its gb_finp
  // arrival, read with ld.global.cg after this thread's own wait of the part's barrier.
  const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
  // lane / warp from a fresh %tid.x (at the register cap the kernel's own warp index may live in
  // local memory, whose reload, an L2 round trip, would precede the partial loads).
  uint32_t tid_r;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_r));
  const int lane = int(tid_r & 31u), warp = int(tid_r >> 5);
  // Windows of one slice: a full window is kFinWRows = 384 rows (128 records: rows
  // 0..383 or 384..767 of the slice, chunks c = 0..2 of 128 rows), the short window the slice's
  // last 128 rows (768..895, 43 records; one chunk). Lane l loads rows 4 l .. 4 l + 3 of a chunk of
  // each part with one 16-B ld.global.cg (each load instruction one contiguous 512-B range),
  // computes their m with the chain above into the warp's row buffer (kFoldOff, kFinBufFloats per
  // warp), and lane l stores records 32 q + l of the window from it (rows 3 (32 q + l) + i:
  // coalesced record stores). A part of S = o1 - o0 slices (2 <= S <= 4 in this segment: the
  // static_assert at tail_parts_spare) has 2 S full and S short windows; warp w takes full window w
  // if w < 2 S (slice w / 2, half w & 1) and short window js = (w - 2 S) mod 8 if js < S (slice js:
  // a bijection of the warps, so every short window has one warp), so every warp loads its <= 4
  // chunks x 5 parts in ONE batch (one L2 round trip per task).
  float *mrow = reinterpret_cast<float *>(smem + kFoldOff) + warp * kFinBufFloats;
  float *mrow_s = mrow + kFinWRows; // the short window's rows (+ the zero row 896 at [128])
  const int S = o1 - o0;
  const bool has_full = warp < 2 * S;
  const int js = (warp - 2 * S + kConsumerWarps) & (kConsumerWarps - 1);
  const bool has_short = js < S;
  float4 x[4][kTopExperts + 1];
  int R[4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    R[c] = c < 3 ? (o0 + (warp >> 1)) * kOwnerRows + (warp & 1) * kFinWRows + 128 * c + 4 * lane
                 : (o0 + js) * kOwnerRows + 2 * kFinWRows + 4 * lane;
  // The loads of part `part` (a selection's partial, or the shared partial: +0 without a shared
  // expert) for this warp's chunks.
  const auto load_part = [&](int part) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const bool act = c < 3 ? has_full : has_short; // warp-uniform
      if (act)
        x[c][part] = part < kTopExperts
                         ? __ldcg(reinterpret_cast<const float4 *>(p + part * kH + R[c]))
                         : (shared ? __ldcg(reinterpret_cast<const float4 *>(sh + R[c]))
                                   : make_float4(0.f, 0.f, 0.f, 0.f));
    }
  };
  // Every part in the order its barrier completes (each thread's own acquire.cta test of
  // the producer's release.cta arrival, which follows its fence.acquire.gpu of the part's word).
  uint32_t pend = shared ? 0x1Fu : 0x0Fu;
  if (!shared)
    load_part(kTopExperts); // the zero shared part
  for (;;) {
    uint32_t got = 0u;
#pragma unroll
    for (int part = 0; part <= kTopExperts; ++part) {
      if (((pend >> part) & 1u) && mbar_test(smem_u32(&gb_finp[part]), 0u)) {
        load_part(part);
        got |= 1u << part;
      }
    }
    pend &= ~got;
    if (pend == 0u)
      break;
    if (got == 0u)
      __nanosleep(32);
  }
  if (tid == 0)
    owner_pre = claim(arena, kCntOwnerTicket); // its value is first used after the task

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const bool act = c < 3 ? has_full : has_short;
    if (act) {
      float mm[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const auto comp = [e](const float4 &q) {
          return e == 0 ? q.x : (e == 1 ? q.y : (e == 2 ? q.z : q.w));
        };
        float routed = __fmul_rn(comp(x[c][0]), w[0]);
        routed = __fadd_rn(routed, __fmul_rn(comp(x[c][1]), w[1]));
        routed = __fadd_rn(routed, __fmul_rn(comp(x[c][2]), w[2]));
        routed = __fadd_rn(routed, __fmul_rn(comp(x[c][3]), w[3]));
        mm[e] = __fadd_rn(routed, comp(x[c][kTopExperts])); // every loaded row < kOwnerRows
      }
      *reinterpret_cast<float4 *>((c < 3 ? mrow + 128 * c : mrow_s) + 4 * lane) =
          make_float4(mm[0], mm[1], mm[2], mm[3]);
    }
  }
  if (has_short && lane == 0)
    mrow_s[128] = 0.f; // row 896 (past the slice): the third value of the slice's last record
  __syncwarp();
  if (has_full) {
    const int o = o0 + (warp >> 1), wi = warp & 1;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int rw = 32 * q + lane, rec = wi * (kFinWRows / 3) + rw;
      st_rec(a.peers[o] + arena::inbox1_off(epoch, a.rank, t, rec), __float_as_uint(mrow[3 * rw]),
             __float_as_uint(mrow[3 * rw + 1]), __float_as_uint(mrow[3 * rw + 2]), epoch);
    }
  }
  if (has_short) {
    const int o = o0 + js;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int rw = 32 * q + lane, rec = 2 * (kFinWRows / 3) + rw;
      if (rec < kRsRecPerSlice)
        st_rec(a.peers[o] + arena::inbox1_off(epoch, a.rank, t, rec),
               __float_as_uint(mrow_s[3 * rw]), __float_as_uint(mrow_s[3 * rw + 1]),
               __float_as_uint(mrow_s[3 * rw + 2]), epoch);
    }
  }
  consumer_sync();
  // The rows of slices o0 .. o1 - 1 of the token's four Down partials and its shared partial are
  // dead: the owner ranges of a token's FIN tasks are disjoint, so this task is their only reader,
  // and every load above returned before the barrier (its value is in a stored record). Slice o of
  // a partial is 28 whole 128-B lines.
  constexpr int kSliceLines = kOwnerRows * 4 / 128;
  static_assert(kOwnerRows * 4 % 128 == 0 && kH * 4 % 128 == 0 && arena::kPartial % 128 == 0 &&
                    arena::kShPartial % 128 == 0 && arena::kShPartialTok % 128 == 0,
                "partial slices are whole L2 lines");
  const int lines = (o1 - o0) * kSliceLines;
  const int parts = shared ? kTopExperts + 1 : kTopExperts;
  for (int i = tid; i < parts * lines; i += kConsumerThreads) {
    const int part = i / lines, l = i - part * lines;
    const uint8_t *base = part < kTopExperts ? reinterpret_cast<const uint8_t *>(p + part * kH)
                                             : reinterpret_cast<const uint8_t *>(sh);
    l2_discard(base + size_t(o0) * (kOwnerRows * 4) + size_t(l) * 128u);
  }
  // Once all Down units have released their pieces, every image copy for the group has finished.
  // FIN part 0 of the group's first token resets L2 eviction priority on its image lines.
  if (o0 == 0) {
    const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff); // group ids
    const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
    constexpr int kImgLines = int(arena::kDnImgBytes / 128u);
    static_assert(arena::kDnImgBytes % 128u == 0u && arena::kDnImg % 128u == 0u,
                  "group images are whole 128-B lines");
    for (int i = tid; i < kTopExperts * kImgLines; i += kConsumerThreads) {
      const int sel = i / kImgLines, l = i - sel * kImgLines;
      const int ix = kTopExperts * t + sel;
      const uint32_t ps = uint32_t(pos[ix]);
      if (ps == 0u) {
        const int gid = int(ent[ix]);
        release_down_image_line(arena + arena::dn_img_off(gid) + size_t(l) * 128u);
      }
    }
    // Discard point: the token's xq4 row (32 whole lines) is dead: its readers (PACK,
    // gather units, the epilogues' s_t loads of its four groups) precede the groups' eighth
    // arrivals that released the images, acquired here through gb_finp.
    static_assert(m3moe::arena::kXq4 % 128 == 0 && m3moe::arena::kXq4Stride % 128 == 0,
                  "a token's xq4 row is whole lines");
    if (tid < int(m3moe::arena::kXq4Stride / 128))
      l2_discard(arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride +
                 size_t(tid) * 128u);
  }
}

// The OWNER record sum for up to two records of a thread at once: the 2 x 8 source records are
// loaded together and re-polled until all carry the epoch; per record the arithmetic is the fixed
// 8 -> 4 -> 2 -> 1 tree (f32x2 pairs for words 0 / 1, scalar word 2), one BF16 rounding.
// Low-traffic wait: while the thread's first record from its own rank (source `own`: this rank's
// FIN, a local store, normally the first of the eight sources to land) does not carry the epoch,
// that record alone is re-polled (one 16-B load per round, kOwnerPollNs apart; the warp's lanes
// poll consecutive records of one source, four lines) instead of all 2 x 8, then every missing
// record is reloaded once and the tight re-poll below takes over. OWNER tasks are claimed long
// before their tokens' FIN tasks complete (late in the Down phase most CTAs sit here), so the
// 8 nrec loads per thread per round of a plain re-poll would load the L2 while the phase's last
// Down units and the FIN tasks still stream through it. Only the polling
// differs: every record is accepted only from a single 16-B load that carries the epoch, and the
// sums are those of a plain re-poll.
constexpr unsigned kOwnerPollNs = 32;
__device__ __forceinline__ void owner_poll_sum_x2(const uint8_t *base0, const uint8_t *base1,
                                                  int nrec, size_t stride, uint32_t epoch, int own,
                                                  float (&v)[2][3]) {
  uint64_t lo[2][kWorld], hi[2][kWorld];
#pragma unroll
  for (int q = 0; q < 2; ++q)
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (q < nrec)
        ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src]);
      else
        hi[q][src] = uint64_t(epoch) << 32, lo[q][src] = 0u;
  {
    bool own_ok = false;
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (src == own)
        own_ok = uint32_t(hi[0][src] >> 32) == epoch;
    if (!own_ok) {
      const uint8_t *const wait_rec = base0 + size_t(own) * stride;
      uint64_t wl, wh;
      do {
        __nanosleep(kOwnerPollNs);
        ld_rec(wait_rec, wl, wh);
      } while (uint32_t(wh >> 32) != epoch);
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int src = 0; src < kWorld; ++src)
          if (uint32_t(hi[q][src] >> 32) != epoch)
            ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src]);
    }
  }
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        ok &= (uint32_t(hi[q][src] >> 32) == epoch);
    if (ok)
      break;
    __nanosleep(32); // short backoff before re-loading the missing records
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        if (uint32_t(hi[q][src] >> 32) != epoch)
          ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src]);
  }
  const auto add2 = [](uint64_t x, uint64_t y) {
    uint64_t d;
    asm("{ .reg .b64 a, b;\n mov.b64 a, %1;\n mov.b64 b, %2;\n add.rn.f32x2 a, a, b;\n mov.b64 %0, "
        "a; }"
        : "=l"(d)
        : "l"(x), "l"(y));
    return d;
  };
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint64_t t01[kWorld / 2];
    float t2[kWorld / 2];
#pragma unroll
    for (int src = 0; src < kWorld / 2; ++src) {
      t01[src] = add2(lo[q][src], lo[q][src + kWorld / 2]);
      t2[src] = __fadd_rn(__uint_as_float(uint32_t(hi[q][src])),
                          __uint_as_float(uint32_t(hi[q][src + kWorld / 2])));
    }
#pragma unroll
    for (int w = kWorld >> 2; w > 0; w >>= 1)
#pragma unroll
      for (int i = 0; i < w; ++i) {
        t01[i] = add2(t01[i], t01[i + w]);
        t2[i] = __fadd_rn(t2[i], t2[i + w]);
      }
    v[q][0] = round_bf16(__uint_as_float(uint32_t(t01[0])));
    v[q][1] = round_bf16(__uint_as_float(uint32_t(t01[0] >> 32)));
    v[q][2] = round_bf16(t2[0]);
  }
}

// ---- OWNER task: token t, pages pg0 .. pg1 - 1 of this rank's owner slice ---------------------
// The eight ranks' records of the pages' rows summed in the fixed tree (owner_poll_sum_x2 -> BF16,
// one rounding), the pages' all-gather packets (eight data records plus the sign header each) into
// every rank's inbox2 slot of this rank (own slot too), then the hidden / output / aux rows of the
// own slice: the packets go out first because the next layer's NORM on every rank waits for them,
// while the own rows have no reader before this grid completes. A record that straddles a part
// boundary is polled by both parts, each keeping its own rows. Every page's generation is the
// flipped generation of this rank's own copy of the page's header (the bank's previous use for this
// token), read ahead of the RS polling.
// Parts per token of the FIN / OWNER / TAIL tasks (tail_parts_spare, comment at tail_parts below).
constexpr int kTailSpare = 20;
static_assert((kGrid - kTailSpare) / m3batch::seg::ThisRange::kNMax >= 2,
              "FIN parts per token >= 2 in this segment: a task has at most four slices");
__device__ __forceinline__ int tail_parts_spare(int n, int pmax) {
  const int q = (kGrid - kTailSpare) / n;
  const int p = q > 2 ? 2 : (q > 1 ? q : 1); // at most two parts (every N of the segment)
  return p < pmax ? p : pmax;
}
// OWNER / TAIL part bounds: tail_parts_spare(N, pmax) >= kTailPartsMin for every N of the segment
// (q = (kGrid - kTailSpare) / N >= 2 at N <= kNMax, and pmax >= 2 at both call sites), so an OWNER
// part spans at most kOwnPagesMax = ceil(14 / 2) = 7 pages (448 rows): one page per consumer warp
// (owner_tok below), warp 7 never holding one.
constexpr int kTailPartsMin = 2;
static_assert((kGrid - kTailSpare) / m3batch::seg::ThisRange::kNMax >= kTailPartsMin &&
                  kDownPagesPerSlice / 2 >= kTailPartsMin,
              "every OWNER / TAIL partition of the segment has at least two parts per token");
constexpr int kOwnPagesMax = (kDownPagesPerSlice + kTailPartsMin - 1) / kTailPartsMin; // 7
static_assert(kDownRowsPerPage == 64, "eight header sign rows 8 q + 7 per 64-row page");
// One consumer warp per page (warp w: page pg0 + w; kOwnPagesMax <= kConsumerWarps, so warp 7
// never holds a page): the warp polls and sums the page's records (lane l: record row0 / 3 + l, 22
// records cover a 64-row page; a record that straddles two pages is polled by both warps, each
// keeping its own rows), stores the page's BF16 rows into its own 128 B of the fold region, then,
// behind a warp barrier only, forms the page's sign word (lanes q < 8: row 8 q + 7) and publishes
// the page's 72 all-gather records (8 peers x 9). No CTA barrier stands between a page's last
// record and its publication, so the publication waits for no other warp, in particular not for
// the release fence and acq_rel add of thread kExitTid's exit arrival (warp 7).
static_assert(
    kOwnPagesMax <= kConsumerWarps && (kConsumerThreads - 1) / 32 >= kOwnPagesMax &&
        (kDownRowsPerPage + 2) / 3 + 1 <= 32 && kMoeAgPacketRecPerPage <= 32 &&
        kDownRowsPerPage / 8 <= 32 && kDownRowsPerPage == 2 * 32,
    "one consumer warp per OWNER page (the exit thread's warp holds none), one record per "
    "lane, two rows per lane");
static_assert(uint32_t(kConsumerWarps * kDownRowsPerPage * 2) <= moe::kFoldBytes,
              "the warps' page rows fit the fold region");
__device__ __forceinline__ void owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int pg0, int pg1, uint8_t *smem, int tid) {
  const int lane = tid & 31, w = tid >> 5;
  const int pg = pg0 + w;
  const bool has_page = pg < pg1; // warp-uniform
  const int row0 = pg * kDownRowsPerPage;
  // the warp's page rows (BF16): page w of the part at hidden + 64 w
  uint16_t *hidden = reinterpret_cast<uint16_t *>(smem + kFoldOff) + w * kDownRowsPerPage;
  constexpr size_t kSrcStride = arena::inbox1_off(0u, 1, 0, 0) - arena::inbox1_off(0u, 0, 0, 0);
  // rows 2 lane, 2 lane + 1 of the page in the token's full row
  const size_t off = size_t(t) * kH + size_t(a.rank) * kOwnerRows + size_t(row0) + 2u * lane;
  uint32_t rw = 0u; // the lane's two residual_out values (BF16 pair)
  if (has_page) {
    // This rank's own copy of the page's header (its generation, flipped, is the page's next one),
    // loaded by lane 0 ahead of the RS polling; the residual_out pair of the lane's rows (NORM's
    // rows, acquired before ROUTER), loaded before the polls so that they are in flight together.
    uint64_t hlo = 0u, hhi = 0u;
    if (lane == 0)
      ag_own_header_load(
          a.peers[a.rank] +
              arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg) + kMoeAgRecPerPage),
          hlo, hhi);
    rw = __ldcg(reinterpret_cast<const unsigned int *>(
        reinterpret_cast<const uint16_t *>(a.residual_out) + off));
    // Record row0 / 3 + lane of the page (22 records), polled and summed by owner_poll_sum_x2
    // with one record (nrec = 1: the second record's words are preset to the epoch and never
    // loaded, and its sums are not used).
    {
      const int rec = row0 / 3 + lane, rec1 = (row0 + kDownRowsPerPage - 1) / 3;
      if (rec <= rec1) {
        float v[2][3];
        const uint8_t *const base = arena + arena::inbox1_off(epoch, 0, t, rec);
        owner_poll_sum_x2(base, base, 1, kSrcStride, epoch, a.rank, v);
        const int r = 3 * rec - row0;
#pragma unroll
        for (int c = 0; c < 3; ++c)
          if (unsigned(r + c) < unsigned(kDownRowsPerPage))
            hidden[r + c] = f32_to_bf16_bits(v[0][c]);
      }
    }
    // The page's rows are complete and read-only from here (warp barrier: only this warp writes
    // them). Sign word: bit q = the sign of row 8 q + 7 (lane q < 8).
    __syncwarp();
    const uint32_t sgn =
        __ballot_sync(0xffffffffu, lane < kDownRowsPerPage / 8 &&
                                       (uint32_t(hidden[(8 * lane + 7) & (kDownRowsPerPage - 1)]) &
                                        0x8000u) != 0u);
    // The page's own header word (lane 0's load) on every lane.
    const uint64_t own_lo = __shfl_sync(0xffffffffu, hlo, 0);
    // The page's all-gather packet (eight data records plus the sign header) into every rank's
    // inbox2 slot of this rank (own slot too): item i = 9 remote + rec, lane-strided.
    for (int i = lane; i < kWorld * kMoeAgPacketRecPerPage; i += 32) {
      const int remote = i / kMoeAgPacketRecPerPage, rec = i - remote * kMoeAgPacketRecPerPage;
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg)),
                      rec, reinterpret_cast<const uint32_t *>(hidden), sgn, epoch,
                      ag_header_generation(own_lo) ^ 1u);
    }
  }
  // The PDL grid wait before the first stores into hidden_states / output / aux (they may
  // alias the predecessor's buffers: at the first layer x may alias hidden_states); everything
  // above reads only epoch-tagged records (RS), NORM's acquired rows (residual_out), this grid's
  // own header copies and smem, and writes only smem and the all-gather packets (the MoE arena's
  // inbox2 bank epoch & 1 of every rank, which no predecessor reads). The plain
  // griddepcontrol.wait: no bulk copy (async proxy) reads predecessor data after it, so
  // fused_pred_wait's proxy fence (which would also wait for the packets' remote stores above) is
  // not needed.
  pdl_wait();
  // The own slice's rows 2 lane, 2 lane + 1 of the warp's page (hidden[] is read-only since the
  // warp barrier above), stored as 4-B pairs: hidden_states = h, output (and aux) = bf16(h + r) per
  // row.
  if (has_page) {
    const uint32_t hp = reinterpret_cast<const uint32_t *>(hidden)[lane];
    *reinterpret_cast<uint32_t *>(reinterpret_cast<uint16_t *>(a.hidden_states) + off) = hp;
    uint32_t ob = 0u; // rows 2 lane + q: bf16(h + r), the halves of the 4-B pair
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint16_t obits = f32_to_bf16_bits(__fadd_rn(__uint_as_float((hp >> (16 * q)) << 16),
                                                        __uint_as_float((rw >> (16 * q)) << 16)));
      ob |= uint32_t(obits) << (16 * q);
    }
    *reinterpret_cast<uint32_t *>(reinterpret_cast<uint16_t *>(a.output) + off) = ob;
    if (a.aux_out != nullptr)
      *reinterpret_cast<uint32_t *>(reinterpret_cast<uint16_t *>(a.aux_out) + off) = ob;
  }
  consumer_sync();
}

// ---- TAIL task: token t, data records i0 .. i1 - 1 of the seven other owners' slices ---------
// Each thread takes up to kTailBatch = 2 of the task's records (a part of P >= 2 holds at most
// 392 of the token's 784 <= 2 x 256) and polls them together: a record is complete when its page
// header carries the epoch and the record's bit 31 equals the header's generation; then hidden /
// output / aux rows.
constexpr int kTailRecsPerOwner = kDownPagesPerSlice * kMoeAgRecPerPage; // 112
constexpr int kTailRecs = (kWorld - 1) * kTailRecsPerOwner;              // 784
constexpr int kTailBatch =
    ((kTailRecs + kTailPartsMin - 1) / kTailPartsMin + kConsumerThreads - 1) / kConsumerThreads;
static_assert(kTailBatch == 2,
              "two TAIL records per thread: a TAIL part holds at most 392 records");
__device__ __forceinline__ void tail_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                         int i0, int i1, int tid) {
  const uint8_t *ro = reinterpret_cast<const uint8_t *>(a.residual_out) + size_t(t) * kH * 2;
  uint8_t *hs = reinterpret_cast<uint8_t *>(a.hidden_states) + size_t(t) * kH * 2;
  uint8_t *out = reinterpret_cast<uint8_t *>(a.output) + size_t(t) * kH * 2;
  const uint8_t *src[kTailBatch], *header[kTailBatch];
  size_t off[kTailBatch];
  int rec_in[kTailBatch];
  uint64_t lo[kTailBatch], hi[kTailBatch], hlo[kTailBatch], hhi[kTailBatch];
  uint4 residual[kTailBatch];
#pragma unroll
  for (int b = 0; b < kTailBatch; ++b) {
    const int idx = min(i0 + tid + b * kConsumerThreads, i1 - 1);
    const int peer_group = idx / kTailRecsPerOwner, rr = idx - peer_group * kTailRecsPerOwner;
    const int o = (a.rank - 1 - peer_group) & (kWorld - 1);
    const int part = rr / kMoeAgRecPerPage;
    rec_in[b] = rr - part * kMoeAgRecPerPage;
    const int rec0 = finalize_rec0(part);
    const int c0 = part * kDownRowsPerPage + 8 * rec_in[b];
    off[b] = size_t(o) * (kOwnerRows * 2) + size_t(c0) * 2;
    src[b] = arena + arena::moe_inbox2_off(epoch, o, t, rec0 + rec_in[b]);
    header[b] = arena + arena::moe_inbox2_off(epoch, o, t, rec0 + kMoeAgRecPerPage);
    // NORM's residual_out rows (other CTAs' direct 16-B stores from registers in
    // norm_token_n), released by kCntNormDone and acquired by kAcqTid in the ROUTER phase
    // (norm_wait or the router job's acquire_stage0), consumer barriers before this point:
    // L2-coherent loads.
    residual[b] = __ldcg(reinterpret_cast<const uint4 *>(ro + off[b]));
    ld_rec(src[b], lo[b], hi[b]);
    ld_rec(header[b], hlo[b], hhi[b]);
  }
  for (;;) {
    bool miss = false;
#pragma unroll
    for (int b = 0; b < kTailBatch; ++b) {
      if (uint32_t(hhi[b] >> 32) != epoch) {
        ld_rec(header[b], hlo[b], hhi[b]);
        miss = true;
      } else if (uint32_t(hi[b] >> 63) != ag_header_generation(hlo[b])) {
        ld_rec(src[b], lo[b], hi[b]);
        miss = true;
      }
    }
    if (!miss)
      break;
  }
#pragma unroll
  for (int b = 0; b < kTailBatch; ++b) {
    if (i0 + tid + b * kConsumerThreads < i1) {
      const uint32_t rw[4] = {residual[b].x, residual[b].y, residual[b].z, residual[b].w};
      const uint32_t last =
          (uint32_t(hi[b] >> 32) & 0x7fffffffu) | (((uint32_t(hlo[b]) >> rec_in[b]) & 1u) << 31);
      const uint32_t w[4] = {uint32_t(lo[b]), uint32_t(lo[b] >> 32), uint32_t(hi[b]), last};
      uint32_t ow[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        ow[q] = pack_bf16x2(__fadd_rn(bf16_lo(w[q]), bf16_lo(rw[q])),
                            __fadd_rn(bf16_hi(w[q]), bf16_hi(rw[q])));
      *reinterpret_cast<uint4 *>(hs + off[b]) = make_uint4(w[0], w[1], w[2], w[3]);
      *reinterpret_cast<uint4 *>(out + off[b]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      if (a.aux_out != nullptr)
        *reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(a.aux_out) + size_t(t) * kH * 2 +
                                   off[b]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  }
}

// Parts per token of the FIN / OWNER / TAIL tasks: floor(kGrid / N) (at least 1), at most pmax, so
// that small N still spreads over the grid (FIN: owner ranges, OWNER: page ranges, TAIL: record
// ranges) while the N x P tasks fit one wave of the kGrid CTAs (ceil(kGrid / N) would put up to
// kGrid - 1 CTAs on a second task, e.g. 192 tasks at N = 64); 1 for N > kGrid / 2. Every phase
// handles any part count (P = 1 for N >= kGrid). FIN / OWNER / TAIL parts leave >= kTailSpare of
// the kGrid tickets without a task (kTailSpare: N = 48 runs 2 parts (52 tickets without a task)
// instead of 3 (4 without), so the CTAs that leave the Down phase / FIN last hold no FIN / OWNER
// task; tail_parts_spare also caps the parts at two, so N = 40 runs 2 (68 without a task) instead
// of 3, and N = 56 / 64 keep 2).
// (kTailSpare and tail_parts_spare are defined ahead of the OWNER task: its page bound kOwnPagesMax
// and the TAIL batch kTailBatch follow from them.)
// fin_token's one-batch window map. P = tail_parts_spare(N, kWorld) >= 2 for every N of the
// segment, so a FIN part holds at most ceil(kWorld / 2) = 4 owner slices: its 2 S <= 8 full windows
// take one consumer warp each and its S short windows one warp each (js = (w - 2 S) mod 8).
static_assert(2 * ((kWorld + (kGrid - kTailSpare) / m3batch::seg::ThisRange::kNMax - 1) /
                   ((kGrid - kTailSpare) / m3batch::seg::ThisRange::kNMax)) <=
                      kConsumerWarps &&
                  (kGrid - kTailSpare) / m3batch::seg::ThisRange::kNMax >= 2,
              "one full window and at most one short window per warp cover a FIN part at the "
              "segment's largest N");
__device__ __forceinline__ int tail_parts(int n, int pmax) {
  const int p = kGrid / n > 1 ? kGrid / n : 1;
  return p < pmax ? p : pmax;
}

// ---- kernel body ----------------------------------------------------------------------------
constexpr uint32_t kTaskEnd = 0xffffffffu;
// The consumer thread that issues the CTA's kCntExit arrival and writes gb_exit_word (the last
// consumer warp's last lane: not tid 0, which makes the tail phases' claims).
constexpr int kExitTid = kConsumerThreads - 1;
// The producer thread: lane 0 of the last producer warp (warp 11, SM sub-partition 3), so that its
// mbarrier polling shares a sub-partition with consumer warps 3 and 7 instead of with warps 0 (tid
// 0, the MMA issuer, also polling) and 4 (lane quarter 0's scale staging and drains): warps are
// assigned to sub-partitions by warp index mod 4, so warp 8 would share warp 4's (and warp 0's).
constexpr int kProducerTid = kConsumerThreads + 96;
static_assert(
    kProducerTid >= kConsumerThreads && kProducerTid < kBlock && kProducerTid % 32 == 0 &&
        kProducerTid != kConsumerThreads + 32 && kProducerTid != kConsumerThreads + 64,
    "the producer thread is lane 0 of a producer warp, apart from the epoch / PDL threads");
static_assert(kExitTid > 0 && kExitTid < kConsumerThreads,
              "the exit arrival's thread is a consumer");
// The exit arrival is an acq_rel RMW: its acquire (of every other CTA's release arrival, through
// the RMW chain on kCntExit) precedes, in thread kExitTid, its gb_exit_word store and the exit's
// consumer_sync, which every consumer thread (the counter resetters) passes before its reset
// stores: the barrier orders the acquire before every reset of the last CTA.
static_assert(kExitTid < kConsumerThreads && kConsumerThreads % 32 == 0,
              "thread kExitTid takes part in consumer_sync (bar.sync 1, kConsumerThreads)");

__shared__ Args gb_args; // MoeArgsMx + the step's N / B, assembled by thread 0 at entry
__shared__ uint32_t gb_epoch;
__shared__ uint32_t gb_epoch_b;
__shared__ __align__(8) uint64_t gb_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t gb_gsfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_bfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_sfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_mma_bar[kRingSlots];
// The NVFP4 GU / Down ring's barriers (kRsN slots; same roles and counts as the four above).
__shared__ __align__(8) uint64_t gb_fullN[kRsN];
__shared__ __align__(8) uint64_t gb_gsfullN[kRsN];
__shared__ __align__(8) uint64_t gb_bfullN[kRsN];
__shared__ __align__(8) uint64_t gb_sfaN[kRsN];
__shared__ __align__(8) uint64_t gb_mmaN[kRsN];
__shared__ __align__(8) uint64_t gb_nin_bar[3];
__shared__ __align__(8) uint64_t gb_xq_bar;
__shared__ __align__(8) uint64_t gb_packdone_bar; // the PACK warps' last counter access is done
__shared__ uint32_t gb_pack_word;                 // the PACK warps' ticket broadcast
__shared__ __align__(8) uint64_t gb_rt_bar[kRtStage]; // router staging buffers 0 .. kRtStage - 1
__shared__ __align__(8) uint64_t gb_tfull_bar[2];
__shared__ __align__(8) uint64_t gb_tfree_bar[2];
__shared__ __align__(8) uint64_t gb_table_bar;

__shared__ __align__(8) uint64_t gb_dnimg_bar;  // Down: the group's B image landed in shared memory
__shared__ __align__(8) uint64_t gb_gudone_bar; // consumers left the GU phase (image buffer free)
__shared__ __align__(8) uint64_t gb_gat_bar;    // gather mode: the staging rows' copies (one phase)
__shared__ __align__(8) uint64_t gb_dacc[2]; // routed Down: drain events (accumulator blocks free)
// NVFP4 Down-phase release requests (rel_post -> rel_agent): two slots, posted / served barriers
// (count 1 each) and the release warp's last-counter-access barrier (waited by kExitTid).
__shared__ DnRel gb_relq[2];
__shared__ __align__(8) uint64_t gb_relf[2];
__shared__ __align__(8) uint64_t gb_rele[2];
__shared__ __align__(8) uint64_t gb_reldone;
__shared__ TaskSlot gb_task[2];
__shared__ uint32_t gb_tmem;
__shared__ uint32_t gb_word;
// The OWNER ticket (its own broadcast word, written by tid 0 after the Down phase's closing
// barrier; the FIN ticket arrives with the Down phase's end task) and the CTA's kCntExit
// arrival result (written by thread kExitTid before the exit barrier).
__shared__ uint32_t gb_owner_word;
// NVFP4: the Down loop's end (tid 0: gb_dn_end = 1 and the FIN ticket in gb_fin_word) for
// the background FIN warps 1..3, and their ticket broadcast (gb_bg_word, warp 1 lane 0).
__shared__ uint32_t gb_dn_end, gb_fin_word, gb_bg_word, gb_dn_claim;
__shared__ uint32_t gb_exit_word;

__device__ __forceinline__ int router_jobs(int tokens) {
  return kRouterCtas * ((tokens + kRouterBlock - 1) / kRouterBlock);
}
// The GU / Down unit spaces: R routed units (8 / 4 per group) and S shared-expert units
// (kGuTilesPerExpert /
// kDownPagesPerExpert per 64-token block), interleaved by unit_of_ticket: the first 2 min(S, R)
// tickets alternate shared (even) / routed (odd), the rest are the remaining units of the larger
// kind (the same mapping in the producer and the consumers), so the latency-bound shared units
// finish early while half of the claims keep the expert pages streaming. Returns true for a shared
// unit; idx = the index in its kind (shared GU unit i = (tile i / nblk, block i % nblk), shared
// Down unit i = (page i % 112, block i / 112): block-major, so a block's shared Down units complete
// together). The Down phase's interleave with spacing K (>= 2): the first K m tickets (m = min(S,
// floor(R / (K - 1)))) are groups of one shared unit followed by K - 1 routed units, then the
// remaining shared units, then the remaining routed units (K = 2 is unit_of_ticket's alternation
// below). With K = kDnShK = 2 the NVFP4 instance's 28 four-page shared Down tickets per block
// (kShDnPagesPerTicket) alternate with routed tickets right behind the kGrid routed-first ones, so
// the compute-bound shared Down work lies in the phase's first part (FIN waits all of a block's
// pages); a wider spacing puts them too late. The same mapping in the producer and the consumers.
constexpr uint32_t kDnShK = 2u;
template <uint32_t K>
__device__ __forceinline__ bool unit_of_ticket_k(uint32_t u, uint32_t S, uint32_t R,
                                                 uint32_t &idx) {
  static_assert(K >= 2u, "one shared unit per group of K tickets");
  const uint32_t mr = R / (K - 1u);
  const uint32_t m = S < mr ? S : mr;
  if (u < K * m) {
    const uint32_t g = u / K, pos = u - g * K;
    if (pos == 0u) {
      idx = g;
      return true;
    }
    idx = g * (K - 1u) + pos - 1u;
    return false;
  }
  const uint32_t v = u - K * m, rs = S - m;
  if (v < rs) {
    idx = m + v;
    return true;
  }
  idx = m * (K - 1u) + (v - rs);
  return false;
}
// The Down phase's ticket mapping: the first W = min(R, kGrid) tickets are routed units 0 .. W - 1
// (every CTA's first Down ticket is claimed at the start of its GU phase, so each CTA's first Down
// task is a routed unit and takes the overlapped GU -> Down hand-over), then unit_of_ticket_k<K>
// over the remaining S shared and R - W routed units. The same mapping in the producer and the
// consumers.
template <uint32_t K>
__device__ __forceinline__ bool dn_unit_of_ticket(uint32_t u, uint32_t S, uint32_t R,
                                                  uint32_t &idx) {
  const uint32_t W = R < uint32_t(kGrid) ? R : uint32_t(kGrid);
  if (u < W) {
    idx = u;
    return false;
  }
  const bool sh = unit_of_ticket_k<K>(u - W, S, R - W, idx);
  if (!sh)
    idx += W;
  return sh;
}
__device__ __forceinline__ bool unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t &idx) {
  const uint32_t m = S < R ? S : R;
  if (u < 2u * m) {
    idx = u >> 1;
    return (u & 1u) == 0u;
  }
  idx = m + (u - 2u * m);
  return S > R;
}
// The routed GU units of the NVFP4 instance: eight slab units per group.
__device__ __forceinline__ uint32_t routed_gu_units(const uint8_t *smem) {
  return 8u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
}
// A layer has a shared expert unless its plan passes no shared pages (sh_gu_pages == sh_down_pages
// == nullptr, a property of the model's layer structure); without one the S shared units of both
// phases are 0.
__device__ __forceinline__ bool has_shared_expert(const Args &a) {
  return a.sh_gu_pages != nullptr;
}
__device__ __forceinline__ uint32_t shared_gu_units(int tokens, bool shared) {
  return shared ? uint32_t(kGuTilesPerExpert) * uint32_t((tokens + kRouterBlock - 1) / kRouterBlock)
                : 0u;
}
// The NVFP4 shared expert's ROUTER-phase slots: Ks tickets after the T router jobs,
// slot c carrying shared GU units c, c + Ks, .. and then shared Down pages c, c + Ks, .., when the
// slots fit beside the router jobs in the first wave (T + Ks <= kGrid: every ticket below kGrid is
// a CTA's first and only claim); 0: the dynamic ROUTER loop and the Down phase's shared tickets.
// A function of N and the layer only (the producer and the consumers agree).
constexpr uint32_t kShSlotUnits = 4u;
__device__ __forceinline__ uint32_t nv_sh_slots(int tokens, bool shared) {
  const uint32_t T = uint32_t(router_jobs(tokens)), Sg = shared_gu_units(tokens, shared);
  const uint32_t Ks = (Sg + kShSlotUnits - 1u) / kShSlotUnits;
  return (Sg != 0u && T + Ks <= uint32_t(kGrid)) ? Ks : 0u;
}
// With shared expert slots and less routed GU work per streaming CTA than a slot's shared
// work (8 G < kShSlotUnits (kGrid - Ks): concentrated routing, where the slots would set the end of
// the layer), every CTA helps with the shared GU units left on kCntShGuTicket after its TABLE, on
// the four-slot ring before the kRsN-slot switch. A function of the table (producer: after the
// table barrier; consumers: after build_table) and N.
__device__ __forceinline__ bool nv_sh_help(const uint8_t *smem, int tokens, bool shared) {
  const uint32_t Ks = nv_sh_slots(tokens, shared);
  return Ks != 0u && routed_gu_units(smem) < kShSlotUnits * (uint32_t(kGrid) - Ks);
}
static_assert(kRouterCtas * ((m3batch::seg::ThisRange::kNMax + kRouterBlock - 1) / kRouterBlock) +
                      (kGuTilesPerExpert *
                           ((m3batch::seg::ThisRange::kNMax + kRouterBlock - 1) / kRouterBlock) +
                       int(kShSlotUnits) - 1) /
                          int(kShSlotUnits) <=
                  kGrid,
              "the NVFP4 shared-expert slots exist for every N of the segment (nv_sh_slots != 0)");
// A shared Down ticket of kShDnPagesPerTicket consecutive pages of its block (one block-image
// staging, one task, one release of weight kShDnPagesPerTicket on the block word, whose FIN target
// stays kShDownUnitsPerBlock pages).
constexpr uint32_t kShDnPagesPerTicket = 4u;
static_assert(uint32_t(kDownPagesPerExpert) % kShDnPagesPerTicket == 0u,
              "a block's shared Down pages split into whole tickets");
__device__ __forceinline__ uint32_t shared_down_units(int tokens, bool shared) {
  return shared
             ? uint32_t(kDownPagesPerExpert) * uint32_t((tokens + kRouterBlock - 1) / kRouterBlock)
             : 0u;
}
// Routed NVFP4 Down units in halves. A (group, sibling) unit is the sibling's kDown4Items items =
// 14 page pairs, each pair's two K halves accumulated in its own accumulator and drained into its
// own 128 rows of the token partials: the pairs are independent, so the unit splits into a first
// half (pairs 0..6, items 0..13) and a second half (pairs 7..13, items 14..27) that any two CTAs
// run with the same MMAs, accumulators and drains (same values, same rows); dn_unit_of below splits
// the units of the phase's last round that way.
constexpr int kDnHalfItems = kDown4Items / 2; // 14 items = 7 page pairs
static_assert(kDown4Items % (2 * kDownKPages) == 0 && kDnHalfItems > kRingSlots &&
                  kDnHalfItems > kRsN && kDnHalfItems > kClaimAhead,
              "a half unit: whole page pairs, longer than the ring and the claim-ahead distance");
// NVFP4 routed Down units (this kernel's mapping): the 4 G
// (group, sibling) units in group order, the first W = 4 G - K2 - K3 whole (kDown4Items items),
// the next K2 split into two halves each (kDnHalfItems items, pairs 0..6 / 7..13 of the sibling)
// and the last K3 into three thirds each (pairs 0..4 / 5..9 / 10..13: 10 / 10 / 8 items), every
// part with the same MMAs, accumulators and drains as the whole unit (a unit runs whole page
// pairs from an even first item). Whole units keep the per-unit fixed costs (image copy, SFB
// staging, the unit's opening and closing barriers and drains) off most of the phase; the
// shorter parts give the phase's ragged end (the last groups, whose images are released last)
// shorter units. W + 2 K2 + 3 K3 tickets; a whole unit releases six Down pieces per token, a half
// three, a third two, so every token's FIN waits 6 kDownPiecesPerTok pieces. A function of the
// table only (the same in every CTA and in the producer and the consumers).
constexpr uint32_t kDnPiecesWhole =
    6u; // Down pieces per selection word (fin_sel_word) of a whole unit
constexpr uint32_t kDnPiecesHalf = 3u;  // ... of a half unit
constexpr uint32_t kDnPiecesThird = 2u; // ... of a third
constexpr uint32_t kDnHalfUnits = 55u;  // (group, sibling) units split in halves (K2, at most)
constexpr uint32_t kDnThirdUnits = 22u; // ... in thirds (K3, at most: the phase's last units)
constexpr int kDnThirdPairs = 5;        // pairs of the first two thirds (the last one: 14 - 10)
// FIN's per-token target: every (token, selection, sibling) contributes kDnPiecesWhole pieces,
// from one whole unit, its two halves or its three thirds (the same items either way).
constexpr uint32_t kDnFinPiecesPerTok = uint32_t(kDownPiecesPerTok) * kDnPiecesWhole; // 96
static_assert(kDown4Items == 2 * kDnHalfItems && kDnPiecesWhole == 2u * kDnPiecesHalf &&
                  kDnPiecesWhole == 3u * kDnPiecesThird && kDownPiecesPerTok == kTopExperts * 4,
              "Down piece weights: whole = two halves = three thirds; FIN target = selections x "
              "siblings x 6");
constexpr int kDnThirdItems = kDownKPages * kDnThirdPairs;         // 10: thirds 0 and 1
constexpr int kDnLastThirdItems = kDown4Items - 2 * kDnThirdItems; // 8: third 2 (4 pairs)
static_assert(kDnThirdItems % kDownKPages == 0 && kDnLastThirdItems % kDownKPages == 0 &&
                  kDnLastThirdItems > 0 && kDnLastThirdItems <= kDnThirdItems &&
                  kDnLastThirdItems > kRsN && kDnLastThirdItems > kClaimAhead &&
                  kDnLastThirdItems > kDnClaimAhead && kDnLastThirdItems > kRingSlots,
              "thirds: 5 + 5 + 4 whole page pairs; the shortest (8 items) is longer than the ring "
              "and the claim-ahead distances (the halves' image reuse / claim arguments hold for "
              "every part)");
struct DnUnit {
  int gid, sib, first, nitems;
  uint32_t pieces;
};
__device__ __forceinline__ uint32_t dn_k3(uint32_t G4) {
  return G4 < kDnThirdUnits ? G4 : kDnThirdUnits;
}
__device__ __forceinline__ uint32_t dn_k2(uint32_t G4) {
  const uint32_t rest = G4 - dn_k3(G4);
  return rest < kDnHalfUnits ? rest : kDnHalfUnits;
}
// The routed tickets beyond the 4 G units: K2 + 2 K3.
__device__ __forceinline__ uint32_t dn_split_k(const uint8_t *smem) {
  const uint32_t G4 = 4u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  return dn_k2(G4) + 2u * dn_k3(G4);
}
__device__ __forceinline__ DnUnit dn_unit_of(uint32_t r, uint32_t G4) {
  const uint32_t K3 = dn_k3(G4), K2 = dn_k2(G4), W = G4 - K2 - K3;
  DnUnit d;
  if (r < W) {
    d.gid = int(r >> 2);
    d.sib = int(r & 3u);
    d.first = 0;
    d.nitems = kDown4Items;
    d.pieces = kDnPiecesWhole;
  } else if (r < W + 2u * K2) {
    const uint32_t h = r - W, w = W + (h >> 1);
    d.gid = int(w >> 2);
    d.sib = int(w & 3u);
    d.first = int(h & 1u) * kDnHalfItems;
    d.nitems = kDnHalfItems;
    d.pieces = kDnPiecesHalf;
  } else {
    // The thirds longest first (LPT): the K3 units' 10-item thirds 0 / 1 (unit-major), then
    // their 8-item thirds 2, so the phase's last claims are its shortest parts.
    const uint32_t h = r - W - 2u * K2;
    const uint32_t w = W + K2 + (h < 2u * K3 ? h >> 1 : h - 2u * K3);
    const uint32_t part = h < 2u * K3 ? (h & 1u) : 2u;
    d.gid = int(w >> 2);
    d.sib = int(w & 3u);
    d.first = int(part) * kDnThirdItems;
    d.nitems = part < 2u ? kDnThirdItems : kDnLastThirdItems;
    d.pieces = kDnPiecesThird;
  }
  return d;
}
// The routed Down units of the NVFP4 instance: 4 G (group, sibling) units, plus one per split
// unit (dn_split_k).
__device__ __forceinline__ uint32_t routed_down_units(const uint8_t *smem) {
  return 4u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts] + dn_split_k(smem);
}

// Delay injection at a publish point (MoeArgsMx::delay_ns: 0 in every launch of the product API;
// the validation tests set it on one rank to make that rank's NORM and OWNER publishes late): hold
// the consumer threads back for ns nanoseconds of %globaltimer.
__device__ __forceinline__ void delay_consumers(int ns, int tid) {
  if (ns <= 0)
    return;
  if (tid == 0) {
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(200);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < uint64_t(uint32_t(ns)));
  }
  consumer_sync();
}

// The kernel's view of the launch arguments: MoeArgsMx and the step's token / request counts (the
// request table words, loaded by the caller ahead of its barrier set-up so that their round trip
// overlaps it).
__device__ __forceinline__ void load_args(Args &a, const MoeArgsMx &m, int tokens, int requests) {
  a.rank = m.rank;
  a.tokens = tokens;
  a.requests = requests;
  a.nvfp4 = m.nvfp4;
#pragma unroll
  for (int r = 0; r < kWorld; ++r)
    a.peers[r] = m.peers[r];
  a.ia_arena = m.ia_arena;
  a.attn_out = m.attn_out;
  a.residual_in = m.residual_in;
  a.norm_weight = m.norm_weight;
  a.bias = m.bias;
  a.router_pages = m.router_pages;
  a.gu_pages = m.gu_pages;
  a.down_pages = m.down_pages;
  a.sh_gu_pages = m.sh_gu_pages;
  a.sh_down_pages = m.sh_down_pages;
  a.g1 = m.g1;
  a.alpha2 = m.alpha2;
  a.down_input_global = m.down_input_global;
  a.hidden_states = m.hidden_states;
  a.residual_out = m.residual_out;
  a.output = m.output;
  a.aux_out = m.aux_out;
  a.route_ids = m.route_ids;
  a.trace = m.trace;
  a.delay_ns = m.delay_ns;
  a.reserved = m.reserved;
}

// NVFP4 Down-phase releases (a finished Down task's token pieces / shared block word): consumer
// thread kRelPostTid posts request r into slot r & 1 right after the task's closing consumer
// barrier (every partial / shared-partial store of the task precedes it) and arrives on gb_relf[r &
// 1] (release.cta); producer warp kRelWarp (the release warp) waits it (acquire.cta), lane t < n
// releases token t's pieces and lane 0 the block word (red.release.gpu, cumulative over the stores
// ordered before the post), then __syncwarp and lane 0's gb_rele[r & 1] arrival free the slot for
// request r + 2 (rel_post waits it first). A request with n < 0 (posted once, at the Down phase's
// end) ends the release loop: lane 0 then arrives on gb_reldone after the warp's last release, and
// kExitTid waits that before the CTA's kCntExit arrival. The releases follow the finished task at
// once instead of the consumers' next task.
constexpr int kRelPostTid = 128; // warp 4, lane 0 (a Down-loop thread; warps 1..3 run FIN)
constexpr int kRelWarp = kConsumerWarps + 2; // warp 10: lane 0 is the PDL thread (joins after it)
static_assert(kRelWarp * 32 == kConsumerThreads + 64 && kRelWarp * 32 + 32 <= kProducerTid &&
                  kGroupCap <= 32 && kRelPostTid < kConsumerThreads,
              "the releasing warp is warp 10 (PDL thread + idle lanes): one lane per group token");
__device__ __forceinline__ void rel_post(uint32_t &rq, const DnRel &q) {
  const uint32_t b = rq & 1u;
  if (rq >= 2u)
    mbar_wait(smem_u32(&gb_rele[b]), ((rq - 2u) >> 1) & 1u);
  gb_relq[b] = q;
  mbar_arrive(smem_u32(&gb_relf[b]));
  ++rq;
}
__device__ __forceinline__ void rel_agent(uint8_t *arena, const uint8_t *smem, int lane) {
#pragma unroll 1
  for (uint32_t r = 0;; ++r) {
    const uint32_t b = r & 1u;
    mbar_wait(smem_u32(&gb_relf[b]), (r >> 1) & 1u);
    const DnRel q = gb_relq[b];
    if (q.n < 0)
      break;
    if (lane < q.n) {
      const int ent =
          reinterpret_cast<const uint16_t *>(smem + kTabListOff)[q.list0 + uint32_t(lane)];
      // The token's selection word (FIN's per-part target), not the token word.
      red_release_gpu_add(fin_sel_word(arena, ent >> 2, ent & 3), q.pieces);
    }
    if (lane == 0 && q.blk >= 0)
      red_release_gpu_add(sh_blk_word(arena, q.blk), q.blkw);
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&gb_rele[b]));
  }
  __syncwarp();
  if (lane == 0)
    mbar_arrive(smem_u32(&gb_reldone));
}
// PACK on the producer warps kPackWarp0 .. + 1 (64 threads), concurrently with the consumers' GU
// phase: tickets of kPackBatchP entries on kCntPackTicket, kCntPackDone counts entries (target 4
// N); the threads wait the table mbarrier, thread 0 acquires NORM's xq4 rows and the named
// barrier kPackBarId orders that before every thread's ld.global.cg loads; per ticket the stores
// precede named barrier kPackBarId, then thread 0 releases the entries (red.release.gpu); thread
// 0's last counter access precedes its gb_packdone_bar arrival, waited by kExitTid before the exit
// arrival.
constexpr int kPackWarp0 = kConsumerWarps;
constexpr int kPackThreads = 64;
constexpr int kPackBarId = 9; // named barrier: the PACK warps (ids 1..8 are listed at kGatBarId)
constexpr int kPackBatchP = 2;
static_assert(
    kPackWarp0 * 32 == kConsumerThreads && kConsumerThreads + 64 < kProducerTid &&
        kPackWarp0 * 32 + kPackThreads <= kConsumerThreads + 64,
    "the PACK warps are producer warps 0 and 1 (thread kConsumerThreads + 32 publishes the "
    "epoch first); the PDL thread's and the producer's warps are not among them");
// Entry i's chunks t, t + 64, t + 128, t + 192 (< kPackChunks) of thread t: the entry's table
// lookups once, the four loads in flight together, then the four stores (the packed block layout:
// K32 code chunk ch < kH / 32 at K page ch / 8's plane position, the page's SFB chunks, then s_t).
__device__ __forceinline__ void pack_entry_lane(uint8_t *arena, const uint8_t *smem, int i, int t) {
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const int j = pos[i];
  const Group g = group_of(smem, ent[i]);
  const uint8_t *row =
      arena + m3moe::arena::kXq4 + size_t(i / kTopExperts) * m3moe::arena::kXq4Stride;
  uint8_t *blk = arena + g.packed;
  const size_t page_bytes = size_t(g.npad) * kBsfbRowBytes;
  constexpr int kCodeChunks = kH / 32, kSfbChunks = kG16 / 16;
  static_assert(kCodeChunks + kSfbChunks + 1 == kPackChunks && kPackChunks <= 4 * kPackThreads,
                "four chunks per PACK thread cover an entry");
  uint4 v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = t + k * kPackThreads;
    v[k] = make_uint4(0u, 0u, 0u, 0u);
    if (c < kCodeChunks)
      v[k] = __ldcg(reinterpret_cast<const uint4 *>(row + 16 * c));
    else if (c < kCodeChunks + kSfbChunks)
      v[k] = __ldcg(reinterpret_cast<const uint4 *>(row + m3moe::arena::kXq4ScaleOff +
                                                    16 * (c - kCodeChunks)));
    else if (c < kPackChunks)
      v[k].x = __ldcg(reinterpret_cast<const unsigned int *>(row + m3moe::arena::kXq4TokScaleOff));
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int c = t + k * kPackThreads;
    if (c < kCodeChunks) {
      const int kp = c >> 3, kc = c & 7, kcp = 4 * (kc & 1) + (kc >> 1);
      *reinterpret_cast<uint4 *>(blk + size_t(kp) * page_bytes + (size_t(kcp) * g.npad + j) * 16) =
          v[k];
    } else if (c < kCodeChunks + kSfbChunks) {
      const int kp = c - kCodeChunks;
      *reinterpret_cast<uint4 *>(blk + size_t(kp) * page_bytes + size_t(g.npad) * 128u +
                                 size_t(j) * 16) = v[k];
    } else if (c < kPackChunks) {
      *reinterpret_cast<uint32_t *>(blk + size_t(g.npad) * (kH / 2 + kG16) + 4 * j) = v[k].x;
    }
  }
}
__device__ __forceinline__ void pack_lane(const Args &a, uint8_t *arena, const uint8_t *smem,
                                          int t) {
  const int n = m3batch::seg::ThisRange::n(a.tokens);
  const int total = kTopExperts * n;
  // The table first (a local mbarrier: no global traffic), then ONE acquire of NORM's rows
  // for the PACK threads (thread 0: kAcqTid's acquire handed over by gb_normacq,
  // acquire.cta, instead of thread 0's own poll), handed to the other PACK threads by the named
  // barrier kPackBarId (the intra-CTA acquisition path of kAcqTid + consumer_sync): their xq4 loads
  // stay ld.global.cg behind it. Polling kCntNormDone in every PACK thread instead would put 64
  // pollers per CTA (about 9.5 K) on one L2 line through the whole NORM phase, beside NORM's
  // releases of it and the ROUTER phase's acquires.
  mbar_wait(smem_u32(&gb_table_bar), 0u);
  if (t == 0) // the CTA's NORM-done acquire, handed over by gb_normacq (acquire.cta)
    mbar_wait(smem_u32(&gb_normacq), 0u);
  named_sync(kPackBarId, kPackThreads);
#pragma unroll 1
  for (;;) {
    if (t == 0)
      gb_pack_word = atomicAdd(cnt(arena, kCntPackTicket), uint32_t(kPackBatchP));
    named_sync(kPackBarId, kPackThreads);
    const int i0 = int(gb_pack_word);
    if (i0 >= total)
      break;
    const int count = min(kPackBatchP, total - i0);
#pragma unroll 1
    for (int u = 0; u < count; ++u)
      pack_entry_lane(arena, smem, i0 + u, t);
    // Every thread's stores (and its read of gb_pack_word) precede the release and the next claim.
    named_sync(kPackBarId, kPackThreads);
    if (t == 0)
      count_release(arena, kCntPackDone, uint32_t(count));
  }
  if (t == 0)
    mbar_arrive(smem_u32(&gb_packdone_bar));
}

__device__ __forceinline__ void router_job_producer(Producer &prod, const Args &a, int ntok,
                                                    uint32_t job, uint32_t mma_s, uint32_t gsfull_s,
                                                    uint32_t sfa_s, uint32_t bfull_s) {
  const int blocks = (ntok + kRouterBlock - 1) / kRouterBlock;
  const int tj = int(job) / blocks, tile = tj >> 2, split = tj & 3;
  const uint8_t *rbase =
      a.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
  const uint32_t item0 = prod.item;
  mbar_wait(smem_u32(&gb_rtgo), 0u); // after the CTA's NORM loads (one phase per call)
#pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    if (use > 0u)
      mbar_wait(sfa_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kRouterPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, rbase + size_t(p) * kRouterPageBytes,
                  kRouterPageBytes, prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_s + slot * 8u, 0u);
  }
  prod.item += 2u;
}
__device__ __forceinline__ void sh_prefetch_l2(const Args &a, uint32_t Ks, uint32_t nblk,
                                               uint32_t i, uint32_t nidle) {
  constexpr uint32_t kTile = uint32_t(kGuPages) * kGuPageBytes, kChunk = 32768u;
  constexpr uint32_t kGb = uint32_t(kGuTilesPerExpert) * kTile;
  static_assert(size_t(kGb) < (size_t(1) << 32) / kGrid, "32-bit prefetch offsets (tot x i)");
  const uint32_t g0 = (2u * Ks / nblk) * kTile, tot = kGb - g0; // tiles 2 Ks / nblk .. 79
  const uint32_t lo = (tot * i / nidle) & ~127u,
                 hi = i + 1u == nidle ? tot : (tot * (i + 1u) / nidle) & ~127u;
#pragma unroll 1
  for (uint32_t off = lo; off < hi;) {
    const uint32_t end = off + kChunk < hi ? off + kChunk : hi;
    prefetch_l2_bulk(a.sh_gu_pages + g0 + off, end - off);
    off = end;
  }
  // Then this CTA's share of the shared expert's Down pages (the slots read them right after
  // their shared GU units, early in the routed stream): requested in the front's HBM slack too, so
  // that those bytes leave the HBM-bound main phase as the late GU pages do. A cache hint only.
  constexpr uint32_t kDb = uint32_t(kDownExpertBytes);
  static_assert(size_t(kDownExpertBytes) < (size_t(1) << 32) / kGrid,
                "32-bit prefetch offsets (kDb x i)");
  const uint32_t dlo = (kDb * i / nidle) & ~127u,
                 dhi = i + 1u == nidle ? kDb : (kDb * (i + 1u) / nidle) & ~127u;
#pragma unroll 1
  for (uint32_t off = dlo; off < dhi;) {
    const uint32_t end = off + kChunk < dhi ? off + kChunk : dhi;
    prefetch_l2_bulk(a.sh_down_pages + off, end - off);
    off = end;
  }
}
// NVFP4: the producer thread, after its Down phase (its FIN ticket claimed and sent), polls
// the FIN task's token: one 16-B relaxed load of its four selection words (and, with a shared
// expert, the block's shared word until complete); each newly complete part: fence.acquire.gpu,
// then one arrival (release.cta) on gb_finp[part]. A CTA without a FIN task (ticket >= N x P) polls
// nothing. Its last counter read precedes its last arrival, which every consumer thread acquires
// before the FIN task's closing barrier, ahead of the CTA's kCntExit arrival (the exit reset
// follows every counter access of the call).
constexpr uint32_t kFinSelTarget = kDnFinPiecesPerTok / uint32_t(kTopExperts); // 24 per selection
static_assert(kDnFinPiecesPerTok % uint32_t(kTopExperts) == 0u &&
                  kFinSelTarget == 4u * kDnPiecesWhole,
              "a selection's four sibling units of 6 pieces each, however they are split");
__device__ __forceinline__ void fin_part_poll(const Args &a, uint8_t *arena, uint32_t task,
                                              int ntok) {
  const int P = tail_parts_spare(ntok, kWorld);
  if (int(task) >= ntok * P)
    return;
  const int t = int(task) / P;
  const bool shared = has_shared_expert(a);
  const uint32_t *sw = fin_sel_word(arena, t, 0);
  const uint32_t *shw = sh_blk_word(arena, t / kRouterBlock);
  uint32_t pend = shared ? 0x1Fu : 0x0Fu;
  // Two polls in flight, the second issued 32 ns after the first: poll a's result is consumed and
  // a re-issued, then b's, so a completed part is seen within about one round trip after its last
  // release lands (the words are monotonic per call: an older value only delays the observation).
  const auto process = [&](const uint4 &v, uint32_t shv) {
    uint32_t got = 0u;
    got |= static_cast<int32_t>(v.x - kFinSelTarget) >= 0 ? 1u : 0u;
    got |= static_cast<int32_t>(v.y - kFinSelTarget) >= 0 ? 2u : 0u;
    got |= static_cast<int32_t>(v.z - kFinSelTarget) >= 0 ? 4u : 0u;
    got |= static_cast<int32_t>(v.w - kFinSelTarget) >= 0 ? 8u : 0u;
    got |= ((pend & 0x10u) && static_cast<int32_t>(shv - uint32_t(kShDownUnitsPerBlock)) >= 0)
               ? 0x10u
               : 0u;
    got &= pend;
    if (got != 0u) {
      fence_acquire_gpu();
#pragma unroll
      for (int part = 0; part <= kTopExperts; ++part)
        if ((got >> part) & 1u)
          mbar_arrive(smem_u32(&gb_finp[part]));
      pend &= ~got;
    }
  };
  uint4 va = ld_relaxed_gpu_v4(sw);
  uint32_t sa = (pend & 0x10u) ? ld_relaxed_gpu(shw) : 0u;
  __nanosleep(32);
  uint4 vb = ld_relaxed_gpu_v4(sw);
  uint32_t sb = (pend & 0x10u) ? ld_relaxed_gpu(shw) : 0u;
#pragma unroll 1
  for (;;) {
    process(va, sa);
    if (pend == 0u)
      break;
    va = ld_relaxed_gpu_v4(sw);
    sa = (pend & 0x10u) ? ld_relaxed_gpu(shw) : 0u;
    process(vb, sb);
    if (pend == 0u)
      break;
    vb = ld_relaxed_gpu_v4(sw);
    sb = (pend & 0x10u) ? ld_relaxed_gpu(shw) : 0u;
  }
}
// NVFP4: background FIN on consumer warps 1..3 (96 threads, idle in routed Down units)
// during the CTA's Down phase (bg_fin_loop's claims; numerics, records and discards: fin_token's).
__device__ __forceinline__ bool bg_tok_ready(uint8_t *arena, int t, bool shared) {
  const uint4 v = ld_relaxed_gpu_v4(fin_sel_word(arena, t, 0));
  bool ok = static_cast<int32_t>(v.x - kFinSelTarget) >= 0 &&
            static_cast<int32_t>(v.y - kFinSelTarget) >= 0 &&
            static_cast<int32_t>(v.z - kFinSelTarget) >= 0 &&
            static_cast<int32_t>(v.w - kFinSelTarget) >= 0;
  if (ok && shared)
    ok = static_cast<int32_t>(ld_relaxed_gpu(sh_blk_word(arena, t / kRouterBlock)) -
                              uint32_t(kShDownUnitsPerBlock)) >= 0;
  return ok;
}
constexpr int kBgBarId = kGuEpiBarId; // warps 1..3 (96 threads), as their pending epilogue
// The background FIN claims stop once the CTA's Down ticket is within kBgFinStopRounds x kGrid
// tickets of the Down phase's end (a scheduling rule: a claim is only taken for a complete token).
constexpr uint32_t kBgFinStopRounds = 1u;
__device__ __forceinline__ void bg_fin_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             int o0, int o1, int b, bool shared, uint8_t *smem) {
  const int lane = b & 31, w = b >> 5;
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0, hi0, lo1, hi1;
  ld_rec(rr, lo0, hi0);
  ld_rec(rr + 16, lo1, hi1);
  if (b == 0) {
    while (!bg_tok_ready(arena, t, shared))
      __nanosleep(32);
    fence_acquire_gpu();
  }
  named_sync(kBgBarId, 3 * 32);
  while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
    __nanosleep(32);
    ld_rec(rr, lo0, hi0);
    ld_rec(rr + 16, lo1, hi1);
  }
  const float w0 = __uint_as_float(uint32_t(hi0)), w1 = __uint_as_float(uint32_t(lo1)),
              w2 = __uint_as_float(uint32_t(lo1 >> 32)), w3 = __uint_as_float(uint32_t(hi1));
  const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
  // Row buffer of warp w: the GU phase's B ring (idle in the Down phase: the GU phase's MMAs
  // completed before it, no copy targets it after them).
  float *mrow = reinterpret_cast<float *>(smem + kBRingOff) + w * kFinBufFloats;
  const int S = o1 - o0;
  // Windows: 2 S full (slice wi / 2, half wi & 1: three 128-row chunks), then S short (the slice's
  // last 128 rows); warp w takes windows w, w + 3, ..: fin_token's loads, chain and records.
#pragma unroll 1
  for (int wi = w; wi < 3 * S; wi += 3) {
    const bool full = wi < 2 * S;
    const int o = o0 + (full ? wi >> 1 : wi - 2 * S);
    const int r0 = o * kOwnerRows + (full ? (wi & 1) * kFinWRows : 2 * kFinWRows) + 4 * lane;
    const int nc = full ? 3 : 1;
    float4 x[3][kTopExperts + 1];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      if (c < nc) {
#pragma unroll
        for (int part = 0; part < kTopExperts; ++part)
          x[c][part] = __ldcg(reinterpret_cast<const float4 *>(p + part * kH + r0 + 128 * c));
        x[c][kTopExperts] = shared ? __ldcg(reinterpret_cast<const float4 *>(sh + r0 + 128 * c))
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      if (c < nc) {
        float mm[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const auto comp = [e](const float4 &q) {
            return e == 0 ? q.x : (e == 1 ? q.y : (e == 2 ? q.z : q.w));
          };
          float routed = __fmul_rn(comp(x[c][0]), w0);
          routed = __fadd_rn(routed, __fmul_rn(comp(x[c][1]), w1));
          routed = __fadd_rn(routed, __fmul_rn(comp(x[c][2]), w2));
          routed = __fadd_rn(routed, __fmul_rn(comp(x[c][3]), w3));
          mm[e] = __fadd_rn(routed, comp(x[c][kTopExperts]));
        }
        *reinterpret_cast<float4 *>(mrow + 128 * c + 4 * lane) =
            make_float4(mm[0], mm[1], mm[2], mm[3]);
      }
    }
    if (!full && lane == 0)
      mrow[128] = 0.f; // row 896 (past the slice): the third value of the slice's last record
    __syncwarp();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int rw = 32 * q + lane,
                rec = (full ? (wi & 1) * (kFinWRows / 3) : 2 * (kFinWRows / 3)) + rw;
      if ((full || q < 2) && rec < kRsRecPerSlice)
        st_rec(a.peers[o] + arena::inbox1_off(epoch, a.rank, t, rec), __float_as_uint(mrow[3 * rw]),
               __float_as_uint(mrow[3 * rw + 1]), __float_as_uint(mrow[3 * rw + 2]), epoch);
    }
    __syncwarp();
  }
  named_sync(kBgBarId, 3 * 32);
  // Discards (fin_token's): slices o0 .. o1 - 1 of the token's partials (this task's rows, every
  // load above returned before the barrier), and (part 0 of a group's first token) the group's
  // Down image (every Down unit of the group completed: the parts' words acquired above).
  constexpr int kSliceLines = kOwnerRows * 4 / 128;
  const int lines = S * kSliceLines;
  const int parts = shared ? kTopExperts + 1 : kTopExperts;
  for (int i = b; i < parts * lines; i += 3 * 32) {
    const int part = i / lines, l = i - part * lines;
    const uint8_t *base = part < kTopExperts ? reinterpret_cast<const uint8_t *>(p + part * kH)
                                             : reinterpret_cast<const uint8_t *>(sh);
    l2_discard(base + size_t(o0) * (kOwnerRows * 4) + size_t(l) * 128u);
  }
  if (o0 == 0) {
    const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff); // group ids
    const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
    constexpr int kImgLines = int(arena::kDnImgBytes / 128u);
    for (int i = b; i < kTopExperts * kImgLines; i += 3 * 32) {
      const int sel = i / kImgLines, l = i - sel * kImgLines;
      const int ix = kTopExperts * t + sel;
      const uint32_t ps = uint32_t(pos[ix]);
      if (ps == 0u) {
        const int gid = int(ent[ix]);
        release_down_image_line(arena + arena::dn_img_off(gid) + size_t(l) * 128u);
      }
    }
    if (b < int(m3moe::arena::kXq4Stride / 128)) // the xq4-row discard, as in fin_token
      l2_discard(arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride +
                 size_t(b) * 128u);
  }
}
__device__ __forceinline__ void bg_fin_loop(const Args &a, uint8_t *arena, uint32_t epoch,
                                            uint8_t *smem, int b, int ntok, bool shared,
                                            uint32_t ndown) {
  const int P = tail_parts_spare(ntok, kWorld);
  const uint32_t nP = uint32_t(ntok * P);
  uint32_t f = 0u; // b == 0: the FIN ticket word as last seen
  if (b == 0)
    f = ld_relaxed_gpu(cnt(arena, kCntFinTicket));
#pragma unroll 1
  for (;;) {
    if (b == 0) {
      // Ticket f is taken only with a compare-and-swap from f to f + 1 once f's token is complete,
      // so a background claim never holds an incomplete token (a failed swap returns the current
      // ticket); no claim once this CTA's producer's Down ticket (gb_dn_claim, ~kGrid behind the
      // word) is within kBgFinStopRounds kGrid of the end (a later task could hold back the CTA's
      // end-of-Down FIN). Scheduling polls only (32 ns back-offs): the task's data are acquired in
      // bg_fin_token.
      uint32_t got = kNoTicket;
#pragma unroll 1
      while (*reinterpret_cast<volatile uint32_t *>(&gb_dn_end) == 0u &&
             *reinterpret_cast<volatile uint32_t *>(&gb_dn_claim) +
                     kBgFinStopRounds * uint32_t(kGrid) <
                 ndown &&
             f < nP) {
        if (bg_tok_ready(arena, int(f) / P, shared)) {
          const uint32_t old = atomicCAS(cnt(arena, kCntFinTicket), f, f + 1u);
          if (old == f) {
            got = f++;
            break;
          }
          f = old;
          __nanosleep(32);
          continue;
        }
        __nanosleep(32);
      }
      gb_bg_word = got;
    }
    named_sync(kBgBarId, 3 * 32);
    const uint32_t fb = gb_bg_word;
    if (fb == kNoTicket)
      break;
    const int t = int(fb) / P, part = int(fb) % P;
    bg_fin_token(a, arena, epoch, t, kWorld * part / P, kWorld * (part + 1) / P, b, shared, smem);
  }
}
template <bool kNvfp4>
__device__ __forceinline__ void producer_lane(Producer &prod, const Args &a, uint8_t *arena,
                                              uint32_t epoch, uint8_t *smem) {
  // the call's token count with the instance's request-count range as an assumption (segment.h)
  const int ntok = m3batch::seg::ThisRange::n(a.tokens);
  constexpr bool nv = kNvfp4;
  const uint32_t mma_s = smem_u32(gb_mma_bar), gsfull_s = smem_u32(gb_gsfull_bar),
                 sfa_s = smem_u32(gb_sfa_bar), bfull_s = smem_u32(gb_bfull_bar);
  const uint32_t tfull_s = smem_u32(gb_tfull_bar), tfree_s = smem_u32(gb_tfree_bar);
  uint32_t k = 0;
  const auto send = [&](uint32_t word, uint32_t aux) {
    const uint32_t b = k & 1u;
    if (k >= 2u)
      mbar_wait(tfree_s + 8u * b, ((k - 2u) >> 1) & 1u);
    gb_task[b].word = word;
    gb_task[b].aux = aux;
    mbar_arrive(tfull_s + 8u * b);
    ++k;
  };
  {
    const uint32_t T = uint32_t(router_jobs(ntok));
    const uint32_t Sg = shared_gu_units(ntok, has_shared_expert(a));
    const uint32_t nblk_r = uint32_t((ntok + kRouterBlock - 1) / kRouterBlock);
    const uint32_t depth = T <= uint32_t(kGrid) ? 1u : 2u;
    // Shared expert slots (NVFP4, nv_sh_slots): tickets T .. T + Ks - 1 are slots of kShSlotUnits
    // shared GU units each (slot c: units c, c + Ks, ..; task words T + unit), then the slot's
    // shared Down pages c, c + Ks, .. (task words T + Sg + page index), all sent back to back (the
    // next task's pages stream as ring slots return); since every ticket below kGrid is some CTA's
    // first and only claim (router-job and slot CTAs claim once), every slot is served; a ticket >=
    // T + Ks ends the phase at once.
    const uint32_t Ks = nv_sh_slots(ntok, has_shared_expert(a));
    if (Ks != 0u) {
      const uint32_t t0 = claim(arena, kCntRouterTicket);
      if (t0 >= T && t0 < T + Ks) {
#pragma unroll 1
        for (;;) {
          // The shared GU units are claimed on kCntShGuTicket (by the slots here and by the
          // helping CTAs after their table), so every unit is served exactly once by its claimer.
          const uint32_t u = claim(arena, kCntShGuTicket);
          if (u >= Sg)
            break;
          send(T + u, 0u);
          // The slot's page stream also starts after the CTA's NORM loads landed (gb_rtgo,
          // one phase per call: the wait returns at once after the first unit).
          mbar_wait(smem_u32(&gb_rtgo), 0u);
          shgu_unit_producer(prod, a, int(u / nblk_r), mma_s, gsfull_s, sfa_s, bfull_s);
        }
        const uint32_t Sd = shared_down_units(ntok, true);
#pragma unroll 1
        for (uint32_t pg = t0 - T; pg < Sd; pg += Ks) {
          send(T + Sg + pg, 0u);
          shdown_unit_producer<kRingSlots, kRingSlotBytes>(
              prod, a, int(pg % uint32_t(kDownPagesPerExpert)), mma_s, gsfull_s, sfa_s, bfull_s);
        }
      } else if (t0 < T) {
        send(t0, 0u);
        router_job_producer(prod, a, ntok, t0, mma_s, gsfull_s, sfa_s, bfull_s);
#pragma unroll 1
        for (uint32_t p = 0; p < 2u; ++p) {
          const uint32_t item = prod.item - 2u + p;
          mbar_wait(prod.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
                    (item / uint32_t(kRingSlots)) & 1u);
        }
        // The share is issued as soon as the job's own pages landed, with no pacing delay: every
        // router page is requested at the entry of the first kRouterTiles CTAs (moeb_body), so the
        // share is not held behind the other jobs' router page streams.
        sh_prefetch_l2(a, Ks, nblk_r, t0, T);
      }
      send(kTaskEnd, 0u);
    } else
      for (uint32_t j = 0;; ++j) {
        if (j >= depth) {
          const uint32_t m =
              k - depth; // task index of job j - depth (every task so far is a job of this phase)
          mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
        }
        const uint32_t job = claim(arena, kCntRouterTicket);
        if (job >= T + Sg) {
          send(kTaskEnd, 0u);
          break;
        }
        send(job, 0u);
        if (job >= T) {
          shgu_unit_producer(prod, a, int((job - T) / nblk_r), mma_s, gsfull_s, sfa_s, bfull_s);
          continue;
        }
        router_job_producer(prod, a, ntok, job, mma_s, gsfull_s, sfa_s, bfull_s);
        // Fewer router jobs than CTAs (T < kGrid: every router ticket is a distinct CTA's first
        // claim, since a CTA claims again only after a shared GU unit): a CTA that served a router
        // job leaves the phase, so the HMMA-bound shared GU units stay on the >= kGrid - T CTAs
        // whose first ticket was one (they keep claiming until the end word) and the router-job
        // CTAs reach the routed GU weight stream right after ROUTE / TABLE / PACK. Every ticket
        // below T + Sg is still served exactly once.
        if (T < uint32_t(kGrid)) {
          send(kTaskEnd, 0u);
          break;
        }
      }
  }
  // The expert table (built by the consumers). The packed rows (kCntPackDone = 4 N) are acquired
  // lazily by this thread inside the CTA's first routed NVFP4 GU unit that reads them (after its
  // first kFirstPrePages pages' A copies; a gather-mode first unit reads none, so then the next
  // routed unit): the producer's [B | SFB] copies are their only async-proxy readers in this call.
  // The NVFP4 shared-expert GU units ran in the ROUTER phase (NORM's rows only); the MXFP8
  // instance's shared and routed GU units never read packed rows. The CTA's first GU ticket is
  // claimed before the table barrier: the claim's round trip overlaps the ROUTE / TABLE phases (the
  // ticket's unit is resolved behind the barrier; every claimed ticket is served).
  const uint32_t gu_first = claim(arena, kCntGuTicket);
  // The CTA's first Down ticket, claimed now (its round trip overlaps the whole GU phase instead of
  // stalling the ring at the GU -> Down hand-over); served after the CTA's GU units, as every
  // claimed ticket. Each CTA's first Down ticket is thus one of the first kGrid (routed:
  // dn_unit_of_ticket).
  const uint32_t dn_first = claim(arena, kCntDownTicket);
  // NVFP4: the acquire of NORM's rows for this thread (kCntNormDone = N), for the gather-mode
  // unit's bulk copies of xq4 rows (gu_unit_producer; its fence.proxy.async.global follows this
  // acquire), before the table wait.
  // The CTA's NORM-done acquire (kAcqTid's, handed over by gb_normacq: acquire.cta after
  // its release.cta arrival, which follows its fence.acquire.gpu) instead of this thread's own
  // poll of the counter line; gu_unit_producer's fence.proxy.async.global still precedes every
  // bulk copy of NORM's rows by this thread.
  mbar_wait(smem_u32(&gb_normacq), 0u);
  // (The shared-page L2 prefetch runs in the router jobs, right after their pages.)
  // The norm stamp of the CTA's NORM token (the next layer's acquire point of its
  // residual_out row), published after the CTA's NORM-done acquire (kAcqTid's fence.acquire.gpu of
  // kCntNormDone = N, synchronising with every NORM token's release -- this CTA's among them,
  // cumulative over the token's stores -- handed over by gb_normacq, acquire.cta): cumulative over
  // those stores; off NORM thread 0's path (a second release sequence there would hold the CTA's
  // router job); within the call.
  if (gb_norm_pre < uint32_t(ntok))
    Stamp::at(arena, norm_token_stamp(int(gb_norm_pre))).publish(epoch);
  mbar_wait(smem_u32(&gb_table_bar), 0);
  // Help with the shared GU units left (four-slot ring; the consumers serve them after
  // TABLE), then the end word of the help phase.
  if (nv_sh_help(smem, ntok, has_shared_expert(a))) {
    const uint32_t Th = uint32_t(router_jobs(ntok)),
                   Sgh = shared_gu_units(ntok, has_shared_expert(a));
    const uint32_t nblk_h = uint32_t((ntok + kRouterBlock - 1) / kRouterBlock);
#pragma unroll 1
    for (;;) {
      const uint32_t u = claim(arena, kCntShGuTicket);
      if (u >= Sgh) {
        send(kTaskEnd, 0u);
        break;
      }
      send(Th + u, 0u);
      shgu_unit_producer(prod, a, int(u / nblk_h), mma_s, gsfull_s, sfa_s, bfull_s);
    }
    // The consumers' release of the end word (done_task after the help loop: every help unit's
    // four-slot items consumed, its generic smem accesses proxy-fenced) precedes this thread's
    // kRsN-slot ring, B ring and staging copies, as the table barrier does after ROUTER.
    const uint32_t m = k - 1u;
    mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
  }
  // NVFP4: the GU / Down phases stream through the kRsN-slot ring (kRsN) from item 0 on its own
  // barriers and its own bytes (kNvRingOff); the consumers switch at the same point. Requires (no
  // drain here): every four-slot item of this CTA was consumed before the table barrier (the
  // consumers leave the ROUTER loop only after every task's items; the help phase's items before
  // its end word's release, waited above), and every earlier generic store into the ring's bytes
  // (ROUTER / help folds, NORM / ROUTE / shared-GU scratch; the TABLE writes only its
  // own region behind the ring) is fenced (fence.proxy.async.shared::cta) by its writer before that
  // barrier (build_table, done_task).
  uint32_t gmma_s = mma_s, ggsfull_s = gsfull_s, gsfa_s = sfa_s, gbfull_s = bfull_s;
  prod.ring.ring_s = smem_u32(smem + kNvRingOff);
  prod.ring.full_s = smem_u32(gb_fullN);
  prod.item = 0u;
  gmma_s = smem_u32(gb_mmaN);
  ggsfull_s = smem_u32(gb_gsfullN);
  gsfa_s = smem_u32(gb_sfaN);
  gbfull_s = smem_u32(gb_bfullN);
  bool pack_seen = false;
  bool first_routed = true; // the CTA's first routed NVFP4 GU unit (gu_gather_unit)
  // The shared expert's slots still run (a hint, refreshed at each GU claim): NVFP4 with slots
  // only.
  bool sh_busy = nv_sh_slots(ntok, has_shared_expert(a)) != 0u;
  const int nblk = (ntok + kRouterBlock - 1) / kRouterBlock;
  {
    // No shared GU units here (they ran in the ROUTER phase; their 29568-B pages cannot enter the
    // kRsN-slot ring: static_assert at kRsN).
    const uint32_t S = 0u, R = routed_gu_units(smem), T = S + R;
    uint32_t u = gu_first;
    for (;;) {
      if (u >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      uint32_t r, next;
      const bool shared_unit = unit_of_ticket(u, S, R, r);
      send(u, 0u);
      if (!shared_unit) {
        const Group g = group_of(smem, r / 8u);
        // The packed rows (kCntPackDone = 4 N, PACK's entries) are acquired inside the CTA's
        // first routed unit, after its first pages' A copies are issued (gu_unit_producer). The
        // CTA's first routed unit of a small group gathers its B operand from the xq4 rows
        // (gu_gather_unit) and reads no packed row: the packed rows are then acquired by the next
        // routed unit's producer (pack_seen stays false).
        const bool gat = gu_gather_unit(first_routed, g);
        first_routed = false;
        gu_unit_producer(prod, a, g, int(r % 8u), gmma_s, ggsfull_s, gsfa_s, gbfull_s, smem, arena,
                         next, pack_seen ? 0u : uint32_t(kTopExperts) * uint32_t(ntok), gat,
                         smem_u32(&gb_gat_bar), sh_busy ? kRsN : kGuDepthLate, sh_busy);
        if (!gat)
          pack_seen = true;
      } else {
        next = claim(arena, kCntGuTicket);
        shgu_unit_producer(prod, a, int(r / uint32_t(nblk)), gmma_s, ggsfull_s, gsfa_s, gbfull_s);
      }
      u = next;
    }
  }
  {
    // No shared Down units (they run on the ROUTER-phase slots).
    const uint32_t S = 0u, R = routed_down_units(smem), T = S + R;
    const uint32_t dK = dn_split_k(smem), dG4 = R - dK; // G4 = R - K2 - 2 K3
    const uint32_t img_s = smem_u32(smem + kDnImgSmemOff), img_bar_s = smem_u32(&gb_dnimg_bar);
    // The second image buffer's barrier: gb_nin_bar[2] (the gamma copy's barrier, one phase at
    // entry, idle after NORM): its phase 1 + j is buffer 1's j-th image.
    const uint32_t img1_s = smem_u32(smem + kDnImgSmemOff1), img_bar1_s = smem_u32(&gb_nin_bar[2]);
    uint32_t pimg =
        0; // routed NVFP4 Down units of this CTA so far (the consumers' img_use sequence)
    bool gudone_seen = false;
    uint32_t u = dn_first;
    for (;;) {
      // this CTA's current Down ticket (the background FIN's stop hint)
      *reinterpret_cast<volatile uint32_t *>(&gb_dn_claim) = u;
      if (u >= T) {
        // The CTA's FIN ticket, claimed here (its round trip overlaps the consumers' last
        // Down items) and sent as the end task's aux word.
        const uint32_t fin = claim(arena, kCntFinTicket);
        send(kTaskEnd, fin);
        fin_part_poll(a, arena, fin, ntok);
        break;
      }
      send(u, 0u);
      uint32_t r, next;
      if (!dn_unit_of_ticket<kDnShK>(u, S, R, r)) {
        const DnUnit d = dn_unit_of(r, dG4);
        const int gid = d.gid;
        const Group g = group_of(smem, uint32_t(gid));
        const bool b1 = (pimg & 1u) == 0u; // the CTA's first routed unit: buffer 1
        down_unit_producer(prod, a, g, gid, d.sib, d.first, d.nitems, gmma_s, ggsfull_s, gsfa_s,
                           gbfull_s, arena, b1 ? img1_s : img_s, b1 ? img_bar1_s : img_bar_s,
                           smem_u32(&gb_gudone_bar), !b1, gudone_seen, next, kDnDepthCap,
                           smem_u32(&gb_dnfree[b1 ? 1 : 0]), pimg >> 1);
        ++pimg;
      } else {
        // A shared Down unit: none in this phase (S = 0).
        next = claim(arena, kCntDownTicket);
        __trap();
      }
      u = next;
    }
  }
}

// kNvfp4: the routed experts' page format; this segment builds the NVFP4 instances only (NVFP4
// pages on tcgen05 units; the shared expert is MXFP8). kLast is the instance
// of a call's last layer (chain_out == 0): it stores the other owners' attention-output slices into
// attn_out, runs the TAIL tasks that assemble the complete hidden / output rows and withholds the
// launch trigger; every other layer uses the plain instance, where those tests fold to false.
// Launch chain: the predecessor is the layer's receive call (the attention kernel on ranks 1..7,
// the index kernel on rank 0), which writes this call's epoch and use-count words in every CTA
// before that CTA's launch trigger and executes the grid wait before it exits. A producer thread
// executes the grid wait at entry and triggers the dependent launch; the consumers read only
// epoch-tagged records and released rows of the predecessor before their own wait, which precedes
// the first stores into hidden_states / output / aux (inside the OWNER task, after its
// all-gather publish; a CTA without an OWNER task waits right after its claim), and every consumer
// thread executes it before it exits.
template <bool kNvfp4, bool kLast>
__device__ __forceinline__ void moeb_body(const MoeArgsMx &margs, uint8_t *dyn, int chain_out) {
  static_assert(kNvfp4, "this segment builds the NVFP4 instances only");
  constexpr bool nv = kNvfp4;
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = margs.peers[margs.rank];
  if (tid == 0) {
    // 1 <= B <= kMaxB and N = 8 B (so 8 <= N <= kTokCap, a multiple of 8): the counter set, the
    // use-count words and every token-major region are indexed by B and N; then the instance's own
    // request-count range (segment.h: a segment's instance serves only the calls of its range, so
    // each count's counter set has one writer).
    // Table words loaded first; their checks follow the barrier set-up (load latency overlapped).
    const int tokens_in = m3batch::table_n_tokens(margs.requests),
              requests_in = m3batch::table_n_requests(margs.requests);
    // Issued with the table read (none needs the call's B): the arena's epoch, the
    // use-count word and the X-ready line of every request count of the segment's range (relaxed
    // loads of read-only / monotonic words; the call's own B's are selected below), and the CTA's
    // NORM ticket on the segment's ticket word.
    using SegR = m3batch::seg::ThisRange;
    static_assert(SegR::kBMax - SegR::kBMin == 3, "four request counts in the segment's range");
    const uint32_t e_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    uint32_t epb_s[4], xr_s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      epb_s[i] = ld_relaxed_gpu(
          reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(SegR::kBMin + i)) +
          cta);
      xr_s[i] = ld_relaxed_gpu(
          reinterpret_cast<const uint32_t *>(margs.ia_arena + ia::counter_set_off(SegR::kBMin + i) +
                                             size_t(ia::kCntXqAttnReady) * ia::kCounterLine));
    }
    const uint32_t pre = atomicAdd(norm_seg_word(arena), 1u);
#pragma unroll
    for (int b = 0; b < kRingSlots; ++b) {
      mbar_init(smem_u32(&gb_ring_bars[b]), 1);
      mbar_init(smem_u32(&gb_ring_bars[kRingSlots + b]), kConsumerThreads);
      mbar_init(smem_u32(&gb_gsfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_bfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_sfa_bar[b]), 4);
      mbar_init(smem_u32(&gb_mma_bar[b]), 1);
    }
#pragma unroll
    for (int b = 0; b < kRsN; ++b) {
      mbar_init(smem_u32(&gb_fullN[b]), 1);
      mbar_init(smem_u32(&gb_gsfullN[b]), 1);
      mbar_init(smem_u32(&gb_bfullN[b]), 1);
      mbar_init(smem_u32(&gb_sfaN[b]), 4);
      mbar_init(smem_u32(&gb_mmaN[b]), 1);
    }
    mbar_init(smem_u32(&gb_nin_bar[0]), 1);
    mbar_init(smem_u32(&gb_nin_bar[1]), 1);
    mbar_init(smem_u32(&gb_nin_bar[2]), 1);
    mbar_init(smem_u32(&gb_xq_bar), 1);
    mbar_init(smem_u32(&gb_packdone_bar), 1);
#pragma unroll
    for (int b = 0; b < kRtStage; ++b)
      mbar_init(smem_u32(&gb_rt_bar[b]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[1]), 1);
    mbar_init(smem_u32(&gb_table_bar), 1);
    mbar_init(smem_u32(&gb_normacq), 1);
    mbar_init(smem_u32(&gb_rtgo), 1);
    mbar_init(smem_u32(&gb_dnimg_bar), 1);
    mbar_init(smem_u32(&gb_gudone_bar), 1);
    mbar_init(smem_u32(&gb_gat_bar), 1);
    mbar_init(smem_u32(&gb_dacc[0]), 4);
    mbar_init(smem_u32(&gb_dacc[1]), 4);
    mbar_init(smem_u32(&gb_dnfree[0]), 1);
    mbar_init(smem_u32(&gb_dnfree[1]), 1);
#pragma unroll
    for (int i = 0; i <= kTopExperts; ++i)
      mbar_init(smem_u32(&gb_finp[i]), 1);
    mbar_init(smem_u32(&gb_relf[0]), 1);
    mbar_init(smem_u32(&gb_relf[1]), 1);
    mbar_init(smem_u32(&gb_rele[0]), 1);
    mbar_init(smem_u32(&gb_rele[1]), 1);
    mbar_init(smem_u32(&gb_reldone), 1);
    mbar_fence_init();
    // gamma once per CTA (nin_bar[2], waited as nin_bar + 16 by norm_token_n).
    mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), margs.norm_weight, kH * 2,
             smem_u32(&gb_nin_bar[2]));
    m3batch::check_table_shape(tokens_in, requests_in);
    m3batch::seg::ThisRange::check_call(tokens_in, requests_in);
    const int tokens = m3batch::seg::ThisRange::n(tokens_in),
              requests = m3batch::seg::ThisRange::b(requests_in);
    gb_counters = m3moe::arena::counter_set_off(requests);
    // L2 prefetch of the call's residual rows (NORM's one input that comes from HBM: the
    // attention rows are fresh all-gather records), this CTA's 16-B-aligned share of the N rows,
    // issued ahead of the router / shared-expert page streams. A cache hint only (no data, order or
    // synchronisation depends on it): NORM still bulk-copies its row after the X-ready acquire, and
    // L2 is the point of coherence for the rows' writers.
    {
      constexpr uint32_t kRowBytes = uint32_t(kH) * 2u;
      const uint32_t total = uint32_t(tokens) * kRowBytes;
      const uint32_t per = ((total + uint32_t(kGrid) - 1u) / uint32_t(kGrid) + 15u) & ~15u;
      const uint32_t lo = uint32_t(cta) * per;
      if (lo < total)
        prefetch_l2_bulk(reinterpret_cast<const uint8_t *>(margs.residual_in) + lo,
                         total - lo < per ? total - lo : per);
    }
    {
      static_assert(kRouterTiles < kGrid && kRouterPagesPerTile % 2 == 0,
                    "one router tile per prefetching CTA, two halves per plane");
      if (cta < kRouterTiles) {
        constexpr uint32_t kHalf = uint32_t(kRouterPagesPerTile / 2) * kRouterPageBytes; // 4 pages
        const uint8_t *rp =
            margs.router_pages + size_t(cta) * kRouterPagesPerTile * kRouterPageBytes;
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
          prefetch_l2_bulk(rp + size_t(h) * kHalf, kHalf);                     // hi plane, 4 pages
        }
      }
    }
    // The arena's epoch (the record tag), the call's use count (the counter targets'
    // multiplier; both advanced by the layer's receive call ahead of its launch trigger), the CTA's
    // single NORM ticket and the first read of the X-ready line, all in flight since the
    // table read; published to the CTA by the __syncthreads below (the epoch words before any
    // reader's epoch_get). The call's B (check_call: kBMin <= B <= kBMax) selects its use-count
    // word and X-ready value among the four loaded (register selects).
    const int bi = requests - SegR::kBMin;
    const uint32_t eb_in =
        bi == 0 ? epb_s[0] : (bi == 1 ? epb_s[1] : (bi == 2 ? epb_s[2] : epb_s[3]));
    const uint32_t xr = bi == 0 ? xr_s[0] : (bi == 1 ? xr_s[1] : (bi == 2 ? xr_s[2] : xr_s[3]));
    load_args(gb_args, margs, tokens, requests);
    gb_epoch = e_in;
    gb_epoch_b = eb_in;
    gb_norm_pre = pre;
    gb_xready = xr;
    gb_dn_end = 0u;
    gb_dn_claim = 0u;
    if (pre >= uint32_t(tokens))
      mbar_arrive(smem_u32(&gb_rtgo)); // no NORM task in this CTA: its page streams go at once
  }
  __syncthreads();
  const Args &args = gb_args;
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads + 64) {
      // Launch trigger at entry: the grid wait establishes that the IA kernel of this layer has
      // completed, and the trigger lets the next kernel's CTAs occupy the SMs this grid releases as
      // its CTAs finish. The release fence orders this thread's observations (the receive call's
      // stores, and through its own entry what preceded it) before the trigger; the next receive
      // call's reads of that call's words before its own grid wait (the attention NORM's epoch word
      // of this arena) rest on that call's completion (ia_m3_abi.h "Launch order"), not on this
      // fence: consumer thread 0's unfenced trigger may be the CTA's first.
      fused_pred_wait();
      if (!last_layer) {
        fence_acq_rel_gpu();
        pdl_launch_dependents();
      }
    }
    if (warp == kPackWarp0 || warp == kPackWarp0 + 1)
      pack_lane(args, arena, smem, tid - kPackWarp0 * 32);
    if (warp == kRelWarp)
      rel_agent(arena, smem, lane);
    if (tid == kProducerTid) {
      const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
      Producer prod = make_producer(ring);
      producer_lane<nv>(prod, args, arena, epoch_get(&gb_epoch), smem);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
  Consumer cons{ring, 0u};
  // TMEM (all 512 columns, one CTA per SM): the GU / Down units and the shared GU units' parked A
  // operand; allocated after the NORM phase (below), released at exit.
  const uint32_t epoch = epoch_get(&gb_epoch), epoch_b = epoch_get(&gb_epoch_b);
  const uint32_t mma_s = smem_u32(gb_mma_bar), gsfull_s = smem_u32(gb_gsfull_bar),
                 sfa_s = smem_u32(gb_sfa_bar), bfull_s = smem_u32(gb_bfull_bar);
  const uint32_t tfull_s = smem_u32(gb_tfull_bar), tfree_s = smem_u32(gb_tfree_bar);
  const int n = m3batch::seg::ThisRange::n(args.tokens); // the instance's range as an assumption
  const int nblk = (n + kRouterBlock - 1) / kRouterBlock;
  const bool shared = has_shared_expert(args);
  uint32_t k = 0; // task channel index
  // A task from the channel; kTaskEnd ends the phase.
  const auto recv = [&](uint32_t &word) {
    const uint32_t b = k & 1u;
    mbar_wait(tfull_s + 8u * b, (k >> 1) & 1u);
    word = gb_task[b].word;
  };
  const auto done_task = [&]() {
    consumer_sync();
    if (tid == 0)
      mbar_arrive(tfree_s + 8u * (k & 1u));
    ++k;
  };

  if (tid == 0)
    stamp(args, arena, cta, 0);
  // NORM
  delay_consumers(args.delay_ns, tid);
  const bool did_norm =
      phase_norm<!nv>(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gb_nin_bar),
                      last_layer, gb_norm_pre, gb_xready) != 0u;
  // TMEM (all 512 columns) is allocated here, after the CTA's NORM phase, instead of before
  // it: NORM uses no TMEM, so the allocation and its consumer barrier do not precede the CTA's NORM
  // task (on the NORM-done path of every call); the first TMEM users (the ROUTER phase's shared GU
  // units, the GU / Down units) follow this barrier and the fence pair. The epoch words read above
  // were published by the entry __syncthreads.
  if (warp == 0)
    moe::gu_tc_alloc(&gb_tmem);
  consumer_sync();
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gb_tmem);
  if (tid == 0)
    stamp(args, arena, cta, 1);
  uint32_t xq_use = 0; // gb_xq_bar phases: shared GU staging, then the shared Down units' block
                       // image copies
  // ROUTER (all tokens normalised: their n rows; NVFP4: then the shared-expert GU units).
  // NORM's rows (n_split, xq, xq4, residual_out: other CTAs' stores) are acquired by kAcqTid,
  // which also issues the consumers' other bulk copies of them (router / shared GU xq staging)
  // after its own proxy fence; every other consumer thread reads them only with ld.global.cg after
  // a consumer barrier that follows kAcqTid's acquire (norm_wait's below, or the router job's tile
  // barriers: the SwiGLU's s_t, OWNER / TAIL residual_out). PACK is not among them: it runs on the
  // producer warps kPackWarp0 .. + 1 (no consumer barrier), and its thread 0 takes kAcqTid's
  // acquire through gb_normacq (in pack_lane) before PACK's loads; so does the producer thread
  // (producer_lane) before its bulk copies of NORM's rows and the norm stamp.
  // The ROUTER phase's first task is received before the NORM-done wait: a router job (always a
  // router CTA's first and only task of the phase: T < kGrid, static_assert below) acquires NORM's
  // rows itself (router_block: kAcqTid, no consumer barrier before the job) and loads its four
  // pages' A fragments (router_load_a; the weights need nothing of NORM) while the counter is
  // incomplete; every other first task waits norm_wait (acquire, then the consumer barrier).
  const auto norm_wait = [&]() {
    if (tid == kAcqTid) {
      wait_count(arena, kCntNormDone, uint32_t(n));
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_arrive(smem_u32(&gb_normacq)); // the CTA's NORM-done acquire is complete
    }
    consumer_sync();
  };
  static_assert(kRouterCtas * ((m3batch::seg::ThisRange::kNMax + kRouterBlock - 1) / kRouterBlock) <
                    kGrid,
                "every router job is its CTA's first ROUTER-phase task (producer_lane, depth 1)");
  bool did_router = false; // this CTA ran a router job (uniform)
  uint32_t route_pre = 0u; // tid 0's ROUTE ticket, claimed with the ROUTER phase's end task
  {
    const uint32_t T = uint32_t(router_jobs(n));
    const uint32_t SgR = shared_gu_units(n, shared); // shared GU words T .. T + SgR - 1
    uint32_t nrow_use = 0;
    int rsh_img_blk = -1; // the block whose shared Down image the staging rows hold (this phase)
    bool first = true;    // the phase's first task (the NORM-done wait still to come)
    uint32_t job;
    recv(job);
    for (;;) {
      if (job < T) {
        // Router job (tile, split): the first task's NORM-done acquire and first staging copies by
        // kAcqTid inside router_block (before or after the A-fragment loads: did_norm), then the
        // token tiles.
        router_block<!nv>(args, arena, epoch, job, smem, tid, lane, warp, ring, cons.item, !first,
                          did_norm, smem_u32(gb_rt_bar), nrow_use);
        did_router = true;
        // The four pages' slots are read: their barriers advance (the slot protocol). No
        // barrier of its own here: router_block's last token tile ends with a consumer barrier that
        // follows every thread's reads of the slots (the A fragments, loaded at the job's start,
        // the token tiles staged in them, and the proxy fence each thread issues in the job's last
        // tile after them); what follows that barrier in router_block (the last tile's fold by
        // warps 0..3) reads only the fold bank.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const uint32_t slot = (cons.item + uint32_t(p)) % uint32_t(kRingSlots);
          if (warp >= 4 && lane == 0)
            mbar_arrive(sfa_s + slot * 8u);
          if (tid == 0)
            mbar_arrive(mma_s + slot * 8u);
        }
        cons.item += 2u;
        // The task slot's release without done_task's barrier: router_block's last consumer
        // barrier already follows every thread's read of the task word (recv, before router_block).
        if (tid == 0)
          mbar_arrive(tfree_s + 8u * (k & 1u));
        ++k;
      } else {
        if (first)
          norm_wait();
        if (job == kTaskEnd) {
          // The CTA's single ROUTE claim issued here, before the end task's barrier
          // (its round trip overlaps it); its value is published to the CTA after the ROUTER phase
          // through gb_word. Every CTA receives exactly one end task in this phase.
          if (tid == 0)
            route_pre = claim(arena, kCntRouteTicket);
          // The end task's slot is released after the ROUTE block's consumer barrier (which
          // follows every thread's read of this task word) instead of behind a barrier of its own.
          break;
        }
        if (job >= T + SgR) {
          // Shared Down page job - T - SgR of a slot (four-slot ring): it waits the block's image
          // (every shared GU unit of the block, then its quantisation), stores the shared partial
          // rows, then one release on the block word (FIN's target: kShDownUnitsPerBlock pages)
          // after the barrier that orders every thread's stores; the generic smem stores precede
          // the next job's async-proxy copies.
          const uint32_t r = job - T - SgR;
          const int blk = int(r / uint32_t(kDownPagesPerExpert));
          shdown_unit_consumer<kRingSlots, kRingSlotBytes>(
              cons, args, arena, int(r % uint32_t(kDownPagesPerExpert)), blk, smem, tid, lane, warp,
              mma_s, sfa_s, smem_u32(&gb_xq_bar), xq_use, rsh_img_blk);
          consumer_sync();
          if (tid == 0)
            red_release_gpu_add(sh_blk_word(arena, blk), 1u);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          done_task();
        } else {
          // Shared GU unit job - T (four-slot ring), then its arrival on the block word (the
          // block's last unit quantises and releases the block's Down image, as a shared GU unit
          // of the GU phase does).
          const uint32_t r = job - T;
          shgu_unit_consumer_tm(cons, args, arena, int(r / uint32_t(nblk)), int(r % uint32_t(nblk)),
                                smem, tid, lane, warp, mma_s, sfa_s, smem_u32(&gb_xq_bar), xq_use,
                                tmem);
          sh_block_arrive(args, arena, int(r % uint32_t(nblk)), tid, true); // NVFP4: discard_xq
          // Its generic smem stores (BF16 scale words, folds) precede the next job's async-proxy
          // staging copies into the big region (done_task's barrier orders the threads).
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          done_task();
        }
      }
      first = false;
      recv(job);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 2);
  // ROUTE. No completion counter: the TABLE reads nothing of this phase but the epoch-tagged route
  // records, which it polls on their tag (wait_rec), as FIN polls the weight records; kCntRouteDone
  // is not released or waited.
  {
    // One ROUTE claim per CTA (N < kGrid: the kGrid single claims cover every token).
    // The TABLE's per-expert token masks zeroed here, ordered before build_table's
    // atomics by this barrier (the table region has no other user before build_table).
    for (int e = tid; e < 2 * kExperts; e += kConsumerThreads)
      reinterpret_cast<uint32_t *>(smem + kTabMaskOff)[e] = 0u;
    if (tid == 0)
      gb_word = route_pre; // claimed with the ROUTER phase's end task
    consumer_sync();
    // The ROUTER phase's end task's slot (its done_task, folded into the barrier above).
    if (tid == 0)
      mbar_arrive(tfree_s + 8u * (k & 1u));
    ++k;
    const int t = int(gb_word);
    if (t < n)
      route_task(args, arena, epoch, t, smem, tid, lane, warp, nv);
  }
  if (tid == 0)
    stamp(args, arena, cta, 3);
  // TABLE (right behind this CTA's ROUTE loop: build_table polls every token's route record on its
  // epoch tag) (PACK runs on the producer warps kPackWarp0 .. + 1: pack_lane.) A CTA
  // without a router job reaches the TABLE early, while the router jobs still run; its tid 0 first
  // waits (relaxed polls 32 ns apart) until every ROUTE ticket is claimed (kCntRouteTicket
  // >= N: the router CTAs claim theirs as their jobs end), so the CTA's N route-record pollers stay
  // out of the router phase. A scheduling hint only: build_table still accepts each route record
  // only from a single 16-B load that carries the epoch, and the ticket count reaches N from the
  // resident CTAs' single claims (no wait on a later grid). The barrier only holds a
  // non-router CTA behind its tid 0's poll; a router CTA goes straight on (build_table's first
  // accesses -- route-record polls, the tmask[] atomicOr -- need no barrier here: tmask[]
  // was zeroed before the ROUTE phase's consumer barrier, and route_task's smem scratch at kBigOff
  // is disjoint from the table region, the only shared memory build_table writes).
  if (!did_router) {
    if (tid == 0) {
      while (static_cast<int32_t>(ld_relaxed_gpu(cnt(arena, kCntRouteTicket)) - uint32_t(n)) < 0)
        __nanosleep(32);
    }
    consumer_sync();
  }
  build_table(args, arena, epoch, smem, tid, lane, warp);
  if (tid == 0) {
    mbar_arrive(smem_u32(&gb_table_bar));
    stamp(args, arena, cta, 4);
  }
  if (tid == 0)
    stamp(args, arena, cta, 5);
  // Help with the shared GU units left (nv_sh_help: the producer's rule on the same table),
  // on the four-slot ring, until the help phase's end word.
  if (nv_sh_help(smem, n, shared)) {
    const uint32_t Th = uint32_t(router_jobs(n));
#pragma unroll 1
    for (;;) {
      uint32_t job;
      recv(job);
      if (job == kTaskEnd) {
        done_task();
        break;
      }
      const uint32_t r = job - Th;
      shgu_unit_consumer_tm(cons, args, arena, int(r / uint32_t(nblk)), int(r % uint32_t(nblk)),
                            smem, tid, lane, warp, mma_s, sfa_s, smem_u32(&gb_xq_bar), xq_use,
                            tmem);
      sh_block_arrive(args, arena, int(r % uint32_t(nblk)), tid, true); // NVFP4: discard_xq
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      done_task();
    }
  }

  // GU units. NVFP4: from here on the kRsN-slot ring (kRsN) from item 0 on its own barriers, as the
  // producer (every four-slot item was consumed in the ROUTER phase and the help phase).
  uint32_t gmma_s = mma_s, ggsfull_s = gsfull_s, gsfa_s = sfa_s, gbfull_s = bfull_s;
  cons.ring.ring_s = smem_u32(smem + kNvRingOff);
  cons.ring.full_s = smem_u32(gb_fullN);
  cons.item = 0u;
  gmma_s = smem_u32(gb_mmaN);
  ggsfull_s = smem_u32(gb_gsfullN);
  gsfa_s = smem_u32(gb_sfaN);
  gbfull_s = smem_u32(gb_bfullN);

  // The GU phase's last routed NVFP4 unit: its fold runs at the phase end (gu_pend_fold), its
  // SwiGLU and group arrival in the Down phase (gu_pend_epilogue; pend.valid until then).
  GuPend pend;
  pend.valid = false;
  pend.mma_done = false;
  pend.pack_wait = 0u;
  bool gu_first_routed = true; // the CTA's first routed NVFP4 GU unit (gu_gather_unit)
  {
    // No shared GU units here (they ran in the ROUTER phase; their 29568-B pages cannot enter the
    // kRsN-slot ring: static_assert at kRsN). Same S as producer_lane's.
    const uint32_t S = 0u, R = routed_gu_units(smem);
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        gu_pend_fold(pend, smem, tid, lane, warp, tmem, gmma_s);
        done_task();
        break;
      }
      uint32_t r;
      if (!unit_of_ticket(u, S, R, r)) {
        const Group g = group_of(smem, r / 8u);
        const bool gat = gu_gather_unit(gu_first_routed, g); // the producer's predicate
        gu_unit_consumer(cons, args, arena, epoch, g, int(r % 8u), smem, tid, lane, warp, tmem,
                         gmma_s, ggsfull_s, gsfa_s, gbfull_s, pend, gat, smem_u32(&gb_gat_bar));
        pend.g = g;
        pend.slab = int(r % 8u);
        pend.g1v = __ldg(args.g1 + g.e);
        pend.last = cons.item - 1u;
        pend.valid = true;
        pend.mma_done = false;
        pend.gid = int(r / 8u);
        pend.gs = __ldg(args.down_input_global + g.e);
        pend.pack_wait = gat ? uint32_t(kTopExperts) * uint32_t(n) : 0u;
        gu_first_routed = false;
      } else {
        gu_pend_quiesce(pend, tid, gmma_s);
        shgu_unit_consumer(cons, args, arena, int(r / uint32_t(nblk)), int(r % uint32_t(nblk)),
                           smem, tid, lane, warp, gmma_s, gsfa_s, smem_u32(&gb_xq_bar), xq_use);
        // Published per block (the shared Down units of the block wait its image): the unit's a_s
        // stores precede the bar.sync that ends the unit's consumer; the block's last unit
        // quantises and releases the block's image.
        sh_block_arrive(args, arena, int(r % uint32_t(nblk)), tid);
      }
      done_task();
    }
  }
  // The GU phase's smem (fold, B ring, shared-GU staging) is free: the Down image buffer 0, which
  // overlaps it, may now be filled by the producer's async-proxy copies (generic writes fenced);
  // The background FIN keeps its row buffers in the B ring (below buffer 0).
  // With a pending GU epilogue (pend.valid): the fold rows are still to be read; gu_pend_fold has
  // fenced every consumer thread's fold stores, and the epilogue's runner (gu_pend_epilogue)
  // fences its own accesses and arrives on gudone instead.
  bool gu_defer = pend.valid; // uniform
  if (!gu_defer) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
    if (tid == 0)
      mbar_arrive(smem_u32(&gb_gudone_bar));
  }
  if (tid == 0)
    stamp(args, arena, cta, 6);
  // DOWN units (NVFP4: whole routed units and the split units of the last round, dn_unit_of; FIN
  // waits kDnFinPiecesPerTok pieces per token)
  uint32_t fin_task = 0u; // the CTA's FIN ticket: the Down phase's end task's aux word
  // Warps 1..3 run the GU phase's pending epilogue (its SwiGLU and group arrival, then the
  // gudone arrival) and the background FIN loop; warps 0 and 4..7 run the routed Down units (no
  // shared units) on barrier kDnOpenBarId (160 threads); all rejoin below.
  if (warp >= 1 && warp < 4) {
    if (pend.valid)
      gu_pend_epilogue(pend, arena, epoch, smem, tid - 32, 3 * 32, smem_u32(&gb_gudone_bar),
                       [] { named_sync(kGuEpiBarId, 3 * 32); });
    bg_fin_loop(args, arena, epoch, smem, tid - 32, n, shared, routed_down_units(smem));
  } else {
    const uint32_t R = routed_down_units(smem);
    const uint32_t dG4 = R - dn_split_k(smem); // G4 = R - K2 - 2 K3
    uint32_t img_use = 0; // routed Down units staged by this CTA (gb_dnimg_bar phases)
    uint32_t dn_ev = 0;   // routed Down drain events so far (gb_dacc phases)
    // A finished unit's releases go to the release warp at once (rel_post by kRelPostTid after
    // the unit's closing barrier; rel_rq: the CTA's requests so far, that thread's count).
    DnRel rel;
    rel.list0 = 0u;
    rel.n = 0;
    rel.pieces = 0u;
    rel.blkw = 0u;
    rel.blk = -1;
    uint32_t rel_rq = 0u;
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        if (tid == kRelPostTid) { // the release loop's end (every request of the CTA was posted)
          rel.n = -1;
          rel_post(rel_rq, rel);
        }
        if (tid == 0) { // read before the slot is freed; the Down loop's end for warps 1..3
          gb_fin_word = gb_task[k & 1u].aux;
          *reinterpret_cast<volatile uint32_t *>(&gb_dn_end) = 1u;
        }
        named_sync(kDnOpenBarId, kDnOpenBarThreads);
        if (tid == 0)
          mbar_arrive(tfree_s + 8u * (k & 1u));
        ++k;
        break;
      }
      uint32_t r;
      dn_unit_of_ticket<kDnShK>(u, 0u, R, r); // routed (S = 0)
      const DnUnit d = dn_unit_of(r, dG4);
      const Group g = group_of(smem, uint32_t(d.gid));
      down_unit_consumer(cons, args, arena, g, d.sib, d.first, d.nitems, smem, tid, lane, warp,
                         tmem, gmma_s, smem_u32(gb_dacc), gsfa_s, dn_ev, smem_u32(&gb_dnimg_bar),
                         smem_u32(&gb_nin_bar[2]), img_use);
      ++img_use;
      dn_ev += uint32_t((d.nitems / kDownKPages + 1) / 2); // the unit's drain events
      // The unit's token pieces to the release warp (its closing barrier came first).
      if (tid == kRelPostTid) {
        rel.list0 = g.list0;
        rel.n = g.n;
        rel.pieces = d.pieces;
        rel.blk = -1;
        rel_post(rel_rq, rel);
      }
      named_sync(kDnOpenBarId, kDnOpenBarThreads);
      if (tid == 0)
        mbar_arrive(tfree_s + 8u * (k & 1u));
      ++k;
    }
  }
  consumer_sync(); // the rejoin (gb_fin_word written before it)
  fin_task = gb_fin_word;
  if (tid == 0)
    stamp(args, arena, cta, 7);
  // FIN / OWNER / TAIL: one claim per CTA and phase. tail_parts keeps N x P <= kGrid for N <= kGrid
  // (this segment: N <= kNMax), so the kGrid CTAs' single claims (tickets 0 .. kGrid - 1, in
  // arrival order) hand out every task of the phase exactly once; a CTA whose ticket is >= N x P
  // has no task there. (A second claim per CTA would only return the end of the phase: one more L2
  // round trip per phase and CTA, for OWNER right before the CTA's exit.)
  static_assert(m3batch::seg::ThisRange::kNMax <= kGrid,
                "N x tail_parts(N, p) <= kGrid: one ticket per CTA covers each tail phase");
  // FIN (tasks = N x P, P owner ranges per token). A CTA with a FIN task claims its OWNER ticket
  // inside it (tid 0: owner_pre, fin_token), the others below.
  uint32_t owner_pre = kNoTicket;
  {
    const int P = tail_parts_spare(n, kWorld);
    const int task = int(fin_task); // claimed by the producer thread at its Down phase end
    if (task < n * P) {
      const int t = task / P, p = task % P;
      fin_token<nv>(args, arena, epoch, t, kWorld * p / P, kWorld * (p + 1) / P, tid, shared, smem,
                    owner_pre);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 8);
  // The PDL grid wait (before the first stores into hidden_states / output / aux: the
  // predecessor's readers of those hand-over buffers are complete) is not here: OWNER polls its
  // inbox and publishes the all-gather packets first (owner_tok), then waits; a CTA without an
  // OWNER task waits right after its claim. The launch trigger follows each thread 0's wait. The
  // CTA's kCntExit arrival (thread kExitTid), issued right after its last counter access of the
  // call (tid 0's OWNER claim of a middle layer -- made inside the CTA's FIN task once its data
  // are complete (fin_token's owner_pre), or right below without one --, its TAIL claim of the
  // call's last layer, each followed by a consumer barrier before the arrival: the barrier after
  // tid 0's gb_owner_word store, which waits for the claim's value) as an acq_rel add, so its round
  // trip overlaps the CTA's remaining tasks; its result is read at the exit. From that arrival on
  // the CTA reads no counter word (owner_tok / tail_tok read only records, residual_out and the own
  // headers), so the last arrival's reset (the kCntExit scheme) never zeroes a word another CTA of
  // the call may still read.
  uint32_t exit_old = 0u;
  // OWNER (tasks = N x P, P page ranges of the slice per token)
  delay_consumers(args.delay_ns, tid);
  {
    const int P = tail_parts_spare(n, kDownPagesPerSlice / 2);
    if (tid == 0)
      gb_owner_word = owner_pre != kNoTicket ? owner_pre : claim(arena, kCntOwnerTicket);
    consumer_sync();
    // The exit arrival by thread kExitTid of the last warp, after the barrier that follows tid 0's
    // OWNER claim (bar.sync orders every earlier access of the CTA's threads, the claim included,
    // before it; the release is cumulative): its release fence does not delay tid 0, and with it
    // the whole CTA, before the OWNER task; warp 7 meets it while the other warps start polling.
    if (tid == kExitTid && !last_layer) {
      mbar_wait(smem_u32(&gb_packdone_bar), 0u); // the PACK warps' counter accesses came first
      mbar_wait(smem_u32(&gb_reldone), 0u);      // and the release warp's
      exit_old = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
    }
    const int task = int(gb_owner_word);
    if (task < n * P) {
      const int t = task / P, p = task % P;
      owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P, kDownPagesPerSlice * (p + 1) / P,
                smem, tid); // its grid wait follows the all-gather publish
    } else {
      pdl_wait(); // every consumer thread waits before TAIL / its exit
    }
    // The launch trigger after this thread's grid wait (inside owner_tok, or just above).
    if (!last_layer && tid == 0)
      pdl_launch_dependents();
  }
  if (tid == 0)
    stamp(args, arena, cta, 9);
  // TAIL (the call's last layer; tasks = N x P, P record ranges per token). gb_word: every thread's
  // last read of it (the ROUTE loop's ticket) precedes the OWNER claim's barrier above.
  if (last_layer) {
    const int P = tail_parts_spare(n, kDownPagesPerSlice / 2);
    if (tid == 0)
      gb_word = claim(arena, kCntTailTicket);
    consumer_sync();
    if (tid == kExitTid) {
      mbar_wait(smem_u32(&gb_packdone_bar), 0u); // the PACK warps' counter accesses came first
      mbar_wait(smem_u32(&gb_reldone), 0u);      // and the release warp's
      exit_old = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
    }
    const int task = int(gb_word);
    if (task < n * P) {
      const int t = task / P, p = task % P;
      tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 10);
  if (tid == kExitTid)
    gb_exit_word = exit_old;
  // Exit: the last CTA of the call (its kCntExit arrival completes a multiple of kGrid) resets the
  // per-call lines of the request count's counter set for the next call. Thread kExitTid's arrival
  // is acq_rel: it acquired every other CTA's arrival (each issued after that CTA's last counter
  // access); this consumer_sync orders that acquire before every consumer thread's reset stores.
  consumer_sync();
  {
    tc_fence_before();
    if (warp == 0) {
      tc_fence_after();
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                   "r"(moe::kTcCols)
                   : "memory");
    }
  }
  if ((gb_exit_word + 1u) % uint32_t(kGrid) == 0u) {
    fence_acq_rel_gpu();
    uint32_t *lines = cnt(arena, 0);
    for (int i = tid; i < kCntPerCall * int(m3moe::arena::kCounterLine / 4); i += kConsumerThreads)
      lines[i] = 0u;
    for (int i = tid; i < kTokCap; i += kConsumerThreads)
      down_tok_word(arena, i)[0] = 0u;
    for (int i = tid; i < kFinSelLines * int(m3moe::arena::kCounterLine / 4); i += kConsumerThreads)
      cnt(arena, kCntFinSel)[i] = 0u; // the per-selection words
    for (int i = tid; i < (kTokCap + kRouterBlock - 1) / kRouterBlock; i += kConsumerThreads)
      sh_blk_word(arena, i)[0] = 0u;
    for (int i = tid; i < arena::kDnImgGroupsCap; i += kConsumerThreads)
      group_done_word(arena, i)[0] = 0u;
    for (int i = tid; i < arena::kBlocksCap; i += kConsumerThreads)
      sh_q_word(arena, i)[0] = 0u;
    if (tid == 0)
      norm_seg_word(arena)[0] = 0u; // the segment's NORM ticket word
  }
}

} // namespace moeb
} // namespace m3moe
