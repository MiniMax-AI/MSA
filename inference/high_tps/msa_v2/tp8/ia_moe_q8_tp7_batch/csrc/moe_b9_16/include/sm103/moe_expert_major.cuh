#pragma once
// Expert-major MoE layer for N = 8 B tokens (B <= 64) on the TP8 node: the same weights, page
// formats, tcgen05 MMA tiles and record formats as the token-parallel layer of the single-request
// module (tp8/ia_moe_q8_tp7/csrc/include/sm103/moe_moe_mxfp8_ops.cuh, "the token-parallel layer"
// below; the operators and constants shared with it are in moe_moe_mxfp8_ops.cuh of this root),
// organised by expert instead of by token. One persistent kernel of kGrid CTAs x 384 threads; the
// phases below hand out their tasks through device-side tickets (moeb::Counter, the lines of the
// call's request count's counter set), so any CTA runs any task, and the per-call counters are
// reset by the last CTA to leave it. The call's token count N and request count B come from the
// step's request table (a table whose shape the layout cannot hold traps at entry); the epoch and
// use-count words of the arena were advanced by the layer's receive call (the attention kernel on
// ranks 1..7, the index kernel on rank 0) before its launch trigger (read at entry, never written
// here).
//
//   NORM    one task per token: the attention output row (the IA arena's all-gather records of the
//           token) plus the residual row -> residual_out, the MXFP8 image xq (shared expert), the
//           NVFP4 image xq4 (routed experts) and the BF16 row n (router).
//   ROUTER  one job per (expert tile of 16, K split of 1792, block of 64 tokens): the BF16 MMAs of
//           the token-parallel layer per token tile, partial logits as tagged records.
//   ROUTE   one task per token: the four splits summed, sigmoid, bias, top-4, the route record.
//   TABLE   every CTA: the (expert -> tokens) lists and groups of <= 32 tokens (no packed rows).
//   (no PACK phase: the routed GU units' B blocks are gathered from NORM's xq4 rows by the
//           producer warpgroup's gatherer warp, gather_lane, in the layout the B descriptor reads)
//   GU      one unit per (expert, slab, group): 28 K pages of the slab against the group's
//           gathered rows (N = the group's padded width), h records per (token, selection); the
//           shared expert's GU runs before it as kShgUnits front-time octet units on tcgen05 (its
//           MXFP8 pages against all N tokens, right after ROUTER).
//   DOWN    one unit per (expert, sibling slab, group): the 14 page pairs against the group's
//           h quantized to NVFP4 per (token, expert), FP32 partials into the token's slots; and
//           the shared expert's page-pair units on tcgen05 (kShdUnitsPerBlock per 64-token block).
//   FIN     one task per (token, owner slice): the four selections' partials weighted and summed
//           in selection order plus the shared expert's, as RS records to the owner rank (FIN
//           tickets in the tokens' Down completion order; the CTAs that claim the Down phase's
//           worker tickets leave it early and run FIN tasks while the rest streams Down).
//   OWNER   one task per (token, page pair of the owner slice): the eight ranks' records summed
//           in a fixed order, BF16, hidden / output rows, the all-gather packets.
//   TAIL    one task per (token, page pair of another owner's slice): the all-gather packets
//           into this rank's hidden / output rows.
// This segment builds the instances of NVFP4 routed experts only: the dense-FFN layers (MXFP8, no
// shared expert) run on the dense kernel of moe_dense_body.cuh, and the entry unit refuses an
// MXFP8 routed-expert call with a shared expert. A layer without a shared expert (sh_gu_pages ==
// sh_down_pages == nullptr) has no shared GU / Down units and FIN adds +0 in its place.
// Arithmetic of this segment copy (the whole-range root moe/ is its tolerance reference, not a
// bitwise one): ROUTE and every GU activation (routed and shared expert) use the root's
// sigmoid_f32 (moe_m3_quant.cuh: __fdiv_rn(1, 1 + expf(-x))) in the root's activation expression,
// bit for bit for equal gate / up sums. The router sums hi page 1 in two FP32 chains and each lo
// page in two (the root: seven and one). The shared expert runs on tcgen05 kind::mxf8f6f4 units:
// the GU as two chains of seven K32 MMAs per K448 stage, the Down as five chains of four K32 MMAs,
// the chains' FP32 partials added in order (the root: mma.sync per K32 group). The dense kernel
// (moe_dense_body.cuh) uses the exact sigmoid.
#include "moe_m3_pdl.cuh"
#include "moe_moe_mxfp8_ops.cuh"
#include "segment.h"

namespace m3moe {
namespace moeb {

using namespace moe; // the operators and constants shared with the token-parallel layer

// ---- shared memory: the token-parallel layer's layout, ring B, then the expert table ----------
// Ring B (the NVFP4 instance's GU / Down ring, see "ring B" below): kSlotsB slots of kSlotBytesB.
// Its GU-phase companions in the big region: the GU B ring (kSlotsB B slots of kBSlotBytes), the
// routed GU fold behind it, then the second Down image buffer (copied at the GU phase's end, so
// disjoint from both), then ring B itself, which therefore starts below the ABI's ring region and
// overlaps the fold region's top, the ROUTE / NORM scratch and ring A (all idle once the producer
// passes the scan barrier and waits ring A's last items: the switch at the GU phase start).
constexpr uint32_t kSlotsB = 6;
constexpr uint32_t kSlotBytesB = 23040;
constexpr uint32_t kBSlotBytes = uint32_t(kGroupCap) * 144u;       // npad x 144 B <= 4608
constexpr uint32_t kBRingOff = moe::kBigOff;                       // kSlotsB x 4608 B B slots
constexpr uint32_t kGuFoldOff = kBRingOff + kSlotsB * kBSlotBytes; // [256 rows][npad + 1] f32
constexpr uint32_t kGuFoldBytes = 256u * (uint32_t(kGroupCap) + 1u) * 4u;
constexpr uint32_t kDnImgSmemOff1 = (kGuFoldOff + kGuFoldBytes + 127u) & ~127u; // 61440
constexpr uint32_t kRingBOff = kDnImgSmemOff1 + uint32_t(arena::kDnImgBytes);   // 73344
constexpr uint32_t kRingBEnd = kRingBOff + kSlotsB * kSlotBytesB;               // 211584
static_assert(kRingBOff % 128u == 0u && kDnImgSmemOff1 % 128u == 0u &&
                  kRingBEnd >= moe::kRingOff + m3moe::kRingBytes,
              "ring B and the second Down image buffer are 128-B aligned; ring B covers ring A");
// The expert table after ring B (and ring A). Its entry arrays hold the call's 4 N (token,
// selection) entries: N <= the segment's kNMax (segment.h), not the arena's token capacity.
constexpr int kTabEntCap = kTopExperts * m3batch::seg::ThisRange::kNMax;
static_assert(kTabEntCap <= kGroupsCap, "the segment's entries fit the arena's entry bound");
constexpr uint32_t kTableOff = kRingBEnd;
constexpr uint32_t kTabCountOff = kTableOff;                        // [kExperts] u32
constexpr uint32_t kTabEoffOff = kTabCountOff + kExperts * 4;       // [kExperts + 1] u32
constexpr uint32_t kTabGbaseOff = kTabEoffOff + (kExperts + 1) * 4; // [kExperts + 1] u32
constexpr uint32_t kTabSbOff = kTabGbaseOff + (kExperts + 1) * 4;   // [kExperts + 1] u32
constexpr uint32_t kTabListOff = kTabSbOff + (kExperts + 1) * 4;    // [kTabEntCap] u16
constexpr uint32_t kTabPosOff = kTabListOff + kTabEntCap * 2;       // [kTabEntCap] u16
constexpr uint32_t kTabEntOff = kTabPosOff + kTabEntCap * 2;        // [kTabEntCap] u16
constexpr uint32_t kTabMiscOff = kTabEntOff + kTabEntCap * 2;       // [32] u32
// [kDnImgGroupsCap] u16: the expert of every global group id (TABLE; group_expert's O(1) lookup).
// Bounded by TABLE's trap: G = gbase[kExperts] <= arena::kDnImgGroupsCap.
constexpr uint32_t kTabGmapOff = kTabMiscOff + 128;
constexpr uint32_t kDynamicSmemBytes =
    kTabGmapOff + ((uint32_t(arena::kDnImgGroupsCap) * 2u + 15u) & ~15u);
static_assert(kDynamicSmemBytes <= 232448 - 4096,
              "expert-major smem fits beside the static arrays");
static_assert(kTopExperts * kTokCap == kGroupsCap, "entry tables");
// The consumer thread that acquires NORM's rows (kCntNormN -- residual_out and the n rows -- ahead
// of the ROUTER loop, then kCntNormDone -- every NORM output -- ahead of the front-time units or
// right before the consumer barrier ahead of TABLE; each followed by its own
// fence.proxy.async.global) and issues every bulk copy that reads them (ROUTER's token tiles, the
// octet front units' B stages): the reader-side ordering of the acquired generic writes before the
// async-proxy reads is that thread's own program order. The other reader of NORM's rows (the B
// gatherer warp's cp.async behind the table barrier and its first descriptor, gather_lane) reads
// through the generic proxy.
constexpr int kNormRowsTid = 0;
static_assert(kNormRowsTid >= 0 && kNormRowsTid < kConsumerThreads,
              "NORM's rows are acquired and bulk-copied by one consumer thread");
static_assert(uint32_t(kConsumerWarps) * kExperts * 4u <= m3moe::kRingBytes,
              "segment counts in the idle ring");

// ---- ring B: the GU / Down ring -----------------------------------------------------------------
// Ring A = the ABI's ring region (moe::kRingOff, m3moe::kRingBytes = 4 x 29568 B: ROUTER and the
// front-time shared GU units). Ring B = kSlotsB = six 23040-B slots at kRingBOff (the GU and Down
// phases; its own
// barrier set and item counter): an NVFP4 GU page (23040 B: its B block and SFB plane are gathered
// into the GU B ring), an NVFP4 Down item (23040 B) and a shared Down half page (21120 B) take one
// ring-B slot each. Six slots keep 6 x 23 KB of expert pages in flight per SM.
// The kernel switches from ring A to ring B once, at the GU phase start: the producer waits
// the release of ring A's last items (sfa / mma barriers) before its first ring-B copy; ring B's
// bytes below the ring region (the fold region's top, the ROUTE / NORM scratch) are idle by then
// (the scan barrier follows the consumers' ROUTE and TABLE's scan; TABLE's list fill after it
// writes only the table above ring B and reads the bitmaps below it). No shared GU unit runs on
// ring B (NVFP4 shared GU units are front-time units on ring A, static_assert at kShgUnits).
static_assert(kSlotBytesB % 128u == 0u && kGuPage4Bytes <= kSlotBytesB &&
                  kDownItem4Bytes <= kSlotBytesB && kDownPageBytes <= kSlotBytesB &&
                  kRingBEnd <= kTableOff,
              "ring B: an NVFP4 GU page, an NVFP4 Down item and a shared Down half page per slot");
// Ring geometry of the front-time shared GU units (ring A: one ring item per page).
template <uint32_t kS, uint32_t kSB> struct RingGeo {
  static constexpr uint32_t kSlots = kS;
  static constexpr uint32_t kSlotBytes = kSB;
  // A shared GU unit's ring items: one per page (ring A) or the whole ring (ring B).
  static constexpr uint32_t kShGuItems = kSB >= kGuPageBytes ? uint32_t(kGuPages) : kS;
};
using GeoA = RingGeo<uint32_t(kRingSlots), kRingSlotBytes>;
static_assert(GeoA::kShGuItems == uint32_t(kGuPages), "shared GU unit items: one per page");

// Task channel producer -> consumers: the producer's lane 0 claims a streamed task (router job,
// GU / Down unit), writes it to task[k % kTaskSlots] and arrives tfull[k % kTaskSlots] (four
// slots, see kTaskSlots); the consumers read it behind that barrier and arrive tfree[k %
// kTaskSlots] when they are done with the slot (count 1: tid 0 after the unit's closing consumer
// sync). A task word of ~0u ends the phase.
struct TaskSlot {
  uint32_t word;
  uint32_t aux;
};
// Non-blocking test of an mbarrier phase (acquire at CTA scope when it returns true).
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], "
               "%2;\n\tselp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}

// Profiling: %globaltimer stamp i of CTA cta into the layer's MoE trace table (Args::trace !=
// nullptr only).
__device__ __forceinline__ void stamp(const Args &a, uint8_t *, int cta, int i) {
  if (a.trace != nullptr) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    a.trace[cta * 32 + i] = t;
  }
}
// The counter lines of the call: line id of the request count's set.
__shared__ size_t gb_counters; // arena offset of the call's counter set (counter_set_off(B))
// The NORM-input barrier: the CTA's NORM inputs are in smem -- its first NORM task's all-gather
// records (behind the task's first consumer barrier) and residual row (nin_bar + 8) -- one phase
// per call, arrived by tid 0 of that task; the producer issues its first ROUTER job's pages behind
// it, so the job's 115-KB page fill does not share the SM's L2 -> SM bandwidth with the NORM loads
// on the critical path. gb_rw_wait: the CTA has a NORM task in this call (written by thread 0
// before the CTA barrier).
__shared__ __align__(8) uint64_t gb_rw_bar;
__shared__ uint32_t gb_rw_wait;
// The NORM-done barrier (NVFP4): the CTA's NORM task closed (its closing barrier passed; gb_nd_tok
// = its token): tid 0 arrives (count 1, one phase per call: at most one NORM task per CTA, asserted
// below), the gatherer warp waits it when gb_rw_wait and its lane 0 issues the task's stamp and
// kCntNormDone releases.
__shared__ __align__(8) uint64_t gb_nd_bar;
__shared__ uint32_t gb_nd_tok;
static_assert(m3batch::seg::ThisRange::kNMax <= kGrid, "at most one NORM task per CTA");
__device__ __forceinline__ uint32_t *cnt(uint8_t *arena, int id) {
  return reinterpret_cast<uint32_t *>(arena + gb_counters +
                                      size_t(id) * m3moe::arena::kCounterLine);
}
__device__ __forceinline__ uint32_t claim(uint8_t *arena, int id) {
  return atomicAdd(cnt(arena, id), 1u);
}
// Counter lines of this copy beyond the root's assignment (moe_m3_abi.h: 0..31 the per-call tickets
// and done counts, 64..95 the word arrays; this copy uses none of 32..63):
//   100     kCntNormN: the NORM n-row word (word 0)
// Lines 96..99 and 101..127 are not used. The call's last CTA zeroes kCntNormN at its exit, after
// the per-call lines 0..30.
// The NORM n-row word (counter line kCntNormN = kReservedLine0 + 4, word 0): each NORM task adds 1
// (the n-row release: lane 0 of warp kG / 32, idle in NORM, behind named barrier kNrBarId, on which
// the active threads arrive after their residual_out and n_split stores, the ROUTER's reads), ahead
// of its MXFP8 xq rows, xq4 rows and kCntNormDone release (every NORM output). kNormRowsTid
// acquires it at N ahead of the ROUTER loop, and kCntNormDone ahead of the front-time units and of
// TABLE. Reset by the call's last CTA.
constexpr int kCntNormN = m3moe::arena::kReservedLine0 + 4;
constexpr int kNrBarId = 14; // the n-row release barrier: the active NORM threads + warp kG / 32
static_assert(kG % 32 == 0 && kG + 32 <= kConsumerThreads, "an idle consumer warp in NORM");
// Ticket loops of the consumers (NORM, ROUTE, FIN, OWNER): while at least kGrid tickets remain
// behind the current one (ticket + kGrid < total: only when the phase has more tasks than CTAs),
// tid 0 claims the CTA's next ticket right after reading the current one, so the claim's round trip
// overlaps the task instead of following it; in the last wave every claim is made after the task
// (one held ticket per CTA there, the phase's end unchanged). A prefetched ticket is the next one
// processed by the CTA (kNoTicket: none held). Every loop that prefetches has a consumer barrier
// between all threads' reads of the broadcast word and tid 0's next write of it.
constexpr uint32_t kNoTicket = 0xffffffffu;
__device__ __forceinline__ void wait_count(uint8_t *arena, int id, uint32_t target) {
  while (static_cast<int32_t>(ld_relaxed_gpu(cnt(arena, id)) - target) < 0)
    __nanosleep(64);
  fence_acquire_gpu();
}
__device__ __forceinline__ uint32_t *down_tok_word(uint8_t *arena, int tok) {
  return cnt(arena, kCntDownTok + (tok >> 5)) + (tok & 31);
}
__device__ __forceinline__ uint32_t *sh_blk_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShBlk) + blk;
}
// The per-call word of expert group gid: its GU epilogues' arrivals, then the release of its Down B
// image.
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

// A Down partial value (routed or shared: written once per call by its unit's drain, read once
// by its token's FIN task) stored with an L2 cache hint (the value, the address and every ordering
// edge are those of a plain store). Both Down drains pass the keep policy l2_evict_last: a token's
// Down units are spread over the whole Down phase while the expert pages stream through L2 as
// evict_first, and kept, the partials stay in L2 until the token's FIN bulk read (no write-back to
// HBM and re-read). FIN then discards each of their lines (fin_token: the token's four routed
// partial slices and its shared one, after their copies completed), so no kept line outlives the
// call.
__device__ __forceinline__ void st_f32_hint(float *p, float v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(p), "f"(v), "l"(policy)
               : "memory");
}
// The evict_first hint on the call's read-once / write-once streams: NORM's poll of the token's
// attention all-gather records (ld_rec's single 16-B relaxed load), and the NVFP4 GU epilogue's h
// records (routed_act_store's single 16-B relaxed store; no reader in the call).
__device__ __forceinline__ void ld_rec_ef(const void *a, uint64_t &lo, uint64_t &hi,
                                          uint64_t policy) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.L2::cache_hint.b128 r, [%2], %3;\n\t"
               "mov.b128 {%0, %1}, r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(a), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void st_ef_v4(void *p, const uint4 &v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" ::"l"(p), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
               : "memory");
}
// st_rec (the record writer's single 16-B relaxed store) with the evict_first hint.
__device__ __forceinline__ void st_rec_ef(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                          uint32_t w3, uint64_t policy) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\t"
               "st.relaxed.sys.global.L2::cache_hint.b128 [%0], r, %3;\n\t}" ::"l"(a),
               "l"(lo), "l"(hi), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void st_ef_u16(void *p, uint16_t v, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(p), "h"(v), "l"(policy)
               : "memory");
}
// ROUTE's single 16-B relaxed load of two 8-B partial records, with the hint: ROUTE is the records'
// only reader in the call.
__device__ __forceinline__ void router_record_load_pair_ef(const uint64_t *src, uint64_t &r0,
                                                           uint64_t &r1, uint64_t policy) {
  asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.L2::cache_hint.b128 r, [%2], %3; "
               "mov.b128 {%0, %1}, r; }"
               : "=l"(r0), "=l"(r1)
               : "l"(src), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void routed_act_store_ef(void *dst, float x, float y, float z,
                                                    uint32_t epoch, uint64_t policy) {
  const uint64_t lo = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  const uint64_t hi = uint64_t(__float_as_uint(z)) | (uint64_t(epoch) << 32);
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1, %2}; st.relaxed.gpu.global.L2::cache_hint.b128 "
               "[%0], r, %3; }" ::"l"(dst),
               "l"(lo), "l"(hi), "l"(policy)
               : "memory");
}
// L2 prefetch of a weight range read later in this call (no cache hint: the lines stay until their
// reader's evict_first copy).
__device__ __forceinline__ void l2_prefetch(const void *p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
// The same prefetch with the weight streams' evict_first policy (an L2 cache hint, not a
// retention control): lines read within microseconds by the issuing unit's own copies leave no
// default-priority footprint in L2 behind them.
__device__ __forceinline__ void l2_prefetch_ef(const void *p, uint32_t bytes, uint64_t policy) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(p), "r"(bytes),
               "l"(policy)
               : "memory");
}

// The NVFP4 image of n (the token-parallel layer's norm_token_nvfp4 with the N-token row pitch).
__device__ __forceinline__ void norm_token_nvfp4_n(uint8_t *arena, int t, const float (&z)[32],
                                                   const float (&n_amax)[4], float *red, int tid,
                                                   int lane, int warp, bool active) {
  if (active) {
    float m = fmaxf(fmaxf(n_amax[0], n_amax[1]), fmaxf(n_amax[2], n_amax[3]));
    m = warp_max(m);
    if (lane == 0)
      red[8 + warp] = m;
    named_sync(3, kG);
    float amax = red[8];
#pragma unroll
    for (int w = 1; w < kG / 32; ++w)
      amax = fmaxf(amax, red[8 + w]);
    const float s = nvfp4_row_scale(amax), inv_s = nvfp4_inv_row_scale(s);
    uint8_t *row = arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float bmax = fmaxf(n_amax[i], __shfl_xor_sync(0xffffffffu, n_amax[i], 1));
      const uint32_t sf = nvfp4_block_scale(bmax, inv_s);
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint32_t *>(row + elem0 / 2) =
          nvfp4_codes8(z + 8 * i, nvfp4_code_mul(sf, s));
      if ((tid & 1) == 0)
        row[m3moe::arena::kXq4ScaleOff + elem0 / 16] = uint8_t(sf);
    }
    if (tid == 0)
      *reinterpret_cast<float *>(row + m3moe::arena::kXq4TokScaleOff) = s;
  }
}

// NORM of token t (into the N-token arena): z = x + r, residual_out = BF16(z), rs = torch's
// reciprocal-root statistic, n = BF16((z rs) (1 + gamma)) -> the BF16 row (router), the MXFP8 image
// xq / scales (shared expert), the NVFP4 image xq4 (routed experts); the rows x (kNormXOff), r
// (kNormResOff) and gamma (kNormGammaOff) are in smem (gamma behind nin_bar + 16; r landed: the
// caller waited the token's phase of nin_bar + 8). NORM's MXFP8 row xq of token t in the shared GU
// tc unit's B layout over all N tokens (shgu_tc_unit_consumer): byte (t, K quad Q of K32 group g)
// at K16 chunk 2 g + v / 4, word v % 4 of token t's 16 B in its 8-token group, v = kSigma^-1(Q)
// (the TMEM column order 0 4 1 5 2 6 3 7 of the A operand): [K16 chunk 448][token group N /
// 8][8][16 B] from xq_pitched_off(0), N x 7168 B (inside the N rows' 7184-B pitch range); the scale
// bytes as [stage 16][token N][14] from kXqScales (N x 224 B).
// kShgStageGroups K32 groups per stage (K448).
constexpr int kShgStageGroups = 14;
__device__ __forceinline__ uint32_t xq_tc_word_off(int t, int g, int quad, int n) {
  const int v = quad < 4 ? 2 * quad : 2 * quad - 7; // kSigma^-1
  return uint32_t(2 * g + (v >> 2)) * uint32_t(16 * n) + uint32_t(t >> 3) * 128u +
         uint32_t(t & 7) * 16u + uint32_t(v & 3) * 4u;
}
__device__ __forceinline__ uint32_t xq_tc_scale_off(int t, int g, int n) {
  return uint32_t(g / kShgStageGroups) * uint32_t(kShgStageGroups * n) +
         uint32_t(t * kShgStageGroups + g % kShgStageGroups);
}
__device__ __forceinline__ void norm_token_n(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t nin_bar_s, bool tc) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;
  float gamma_one[32];

  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  // Every active thread derives rs from the seven warp sums red[0..6] (behind named barrier 3
  // of the 224 active threads) with tid 0's operations in tid 0's order, so every thread holds the
  // same bits; tid 0 still publishes the rs records; no consumer barrier broadcasts it (red[0..6]
  // are rewritten only by a next task, behind this task's closing barrier; the NVFP4 step uses
  // red[8..14]).
  float rs = 0.f;
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + kNormResOff + elem0 * 2);
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; j += 2)
        norm_sum_sq_quad(xw[j], xw[j + 1], rw[j], rw[j + 1], z[8 * i + 2 * j], z[8 * i + 2 * j + 1],
                         z[8 * i + 2 * j + 2], z[8 * i + 2 * j + 3], zsq[j], zsq[j + 1]);
    }
  }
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

    // residual_out = BF16(z) straight from the registers (16-B stores, coalesced), published
    // with the token's other NORM outputs by the closing barrier and the stamp / counter releases
    // (the gatherer's lane 0 behind the NORM-done barrier; no smem staging, no bulk store and no
    // completion wait ahead of the release). Plain stores (default L2 priority, no cache hint):
    // the rows' readers -- this call's OWNER / TAIL and the next layer's attention NORM (its
    // residual input) -- come after the call's whole evict_first weight stream, whose lines L2
    // evicts first, so the rows are not pushed out ahead of them.
    uint8_t *ro = reinterpret_cast<uint8_t *>(a.residual_out) + size_t(t) * kH * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint4 *>(ro + size_t(elem0) * 2) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
    // This thread's generic reads of the x / r rows precede the next async-proxy writes of the
    // NORM region (a next token's residual copy, the ROUTER's staging).
    fence_proxy_async();
  }

  mbar_wait(nin_bar_s + 16, 0);
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 gv = *reinterpret_cast<const uint4 *>(smem + kNormGammaOff + elem0 * 2);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gamma_one[8 * i + 2 * j] = __fadd_rn(1.f, bf16_lo(gw[j]));
        gamma_one[8 * i + 2 * j + 1] = __fadd_rn(1.f, bf16_hi(gw[j]));
      }
    }
  }
  float n_amax[4] = {0.f, 0.f, 0.f, 0.f};
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float n0 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j], rs), gamma_one[8 * i + 2 * j]);
        const float n1 =
            __fmul_rn(__fmul_rn(z[8 * i + 2 * j + 1], rs), gamma_one[8 * i + 2 * j + 1]);
        nw[j] = pack_bf16x2(n0, n1);
        z[8 * i + 2 * j] = bf16_lo(nw[j]);
        z[8 * i + 2 * j + 1] = bf16_hi(nw[j]);
        n_amax[i] = fmaxf(n_amax[i], fmaxf(fabsf(z[8 * i + 2 * j]), fabsf(z[8 * i + 2 * j + 1])));
      }
      // The BF16 row n for the router (the router of the token-parallel layer recomputes these
      // values from x, r, rs and gamma; the same products and rounding), split-major: elements
      // 1792 i + 8 tid .. + 7 are K split i (the router stages a token tile of a split as one
      // copy).
      // Default L2 priority (no evict_first): 24 router jobs per split read each row.
      *reinterpret_cast<uint4 *>(arena + arena::n_split_off(i, t) + size_t(8 * tid) * 2) =
          make_uint4(nw[0], nw[1], nw[2], nw[3]);
    }
  }
  // The n-row release: kCntNormN (the residual_out and n rows, stored above) is released by lane 0
  // of warp kG / 32 (idle in NORM) behind named barrier kNrBarId: the active threads arrive
  // (bar.arrive: their prior stores performed relative to the participants when it completes), the
  // warp syncs; its release's fence stalls only that warp, ahead of the MXFP8 / NVFP4 steps of the
  // active ones.
  if (active)
    asm volatile("bar.arrive %0, %1;" ::"n"(kNrBarId), "n"(kG + 32) : "memory");
  else if (warp == kG / 32) {
    asm volatile("bar.sync %0, %1;" ::"n"(kNrBarId), "n"(kG + 32) : "memory");
    if (lane == 0)
      red_release_gpu_add(cnt(arena, kCntNormN), 1u);
  }

  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float amax = fmaxf(n_amax[i], __shfl_xor_sync(0xffffffffu, n_amax[i], 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const int e = mx_exponent_bf16_value(amax);
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t words[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int z0 = 8 * i + 4 * j;
        const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(z[z0], mul), __fmul_rn(z[z0 + 1], mul));
        const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(z[z0 + 2], mul), __fmul_rn(z[z0 + 3], mul));
        words[j] = (p01 | (p23 << 16)) & mask;
      }
      const int group = 56 * i + (tid >> 2), quarter = tid & 3;

      // The shared GU tc unit's B layout (xq_tc_word_off: quads 2 quarter, 2 quarter + 1; tc is
      // true at every call).
      uint8_t *xb = arena + arena::xq_pitched_off(0);
      *reinterpret_cast<uint32_t *>(xb + xq_tc_word_off(t, group, 2 * quarter, a.tokens)) =
          words[0];
      *reinterpret_cast<uint32_t *>(xb + xq_tc_word_off(t, group, 2 * quarter + 1, a.tokens)) =
          words[1];
      if (quarter == 0)
        arena[m3moe::arena::kXqScales + xq_tc_scale_off(t, group, a.tokens)] =
            uint8_t(mx_scale_byte(e));
    }
  }

  norm_token_nvfp4_n(arena, t, z, n_amax, red, tid, lane, warp, active);
  consumer_sync();
  if (tid == 0) {
    // Every thread's NORM stores of the token (residual_out, n, xq, xq4 rows: generic) precede
    // the barrier above; the releases cover them (async-proxy readers fence after their acquire).
    // The gatherer warp issues them behind gb_nd_bar, the NORM-done barrier (arrive: release.cta;
    // its wait: acquire.cta, then its release.gpu operations, cumulative), so their fences do not
    // stall warp 0 ahead of the CTA's next barrier.
    gb_nd_tok = uint32_t(t);
    mbar_arrive(smem_u32(&gb_nd_bar));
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
  const uint64_t pol = l2_evict_first(); // read once per call
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u)
      ld_rec_ef(addr[j], lo[j], hi[j], pol);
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
        ld_rec_ef(addr[j], lo[j], hi[j], pol);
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

// The NORM phase on the consumer warps: tokens claimed one at a time (kCntNormTicket); per token
// the residual row is bulk-copied by tid 0 (nin_bar + 8), the attention row decoded by all, then
// norm_token_n. The residual rows are released by the attention kernel's X-ready counter lines of
// the call's request count's set (ia::x_ready_arrivals(N) arrivals per call on each replica line;
// the IA arena carries the same use count as this arena).
// The X-ready line of the call (the IA arena's counter set of B, its first replica line).
__device__ __forceinline__ const uint32_t *x_ready_line(const uint8_t *ia_arena, int requests) {
  return reinterpret_cast<const uint32_t *>(ia_arena + ia::counter_set_off(requests) +
                                            size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
}
// pre0 / xr0 (tid 0): the CTA's first NORM ticket and the X-ready line's first poll value, both
// issued by thread 0 in the prologue (moeb_body, right after the call's checks) so that their round
// trips overlap the use-count load and the CTA barrier.
__device__ __forceinline__ void phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                           int warp, uint32_t nin_bar_s, uint32_t *task_word,
                                           bool last_layer, bool tc, uint32_t pre0, uint32_t xr0,
                                           bool pre_copied) {
  const int n = a.tokens;
  uint32_t pre = kNoTicket; // tid 0: the prefetched ticket
  if (tid == 0) {
    // The first ticket was claimed in the prologue, before the X-ready poll (its atomic round trip
    // overlaps the poll): an atomic on this grid's own per-call ticket line (pre-wait rule:
    // records, counters and smem of its own grid), whose reset by the slot's previous user
    // completed before this kernel started (its predecessor-but-one has completed at start).
    pre = pre0;
    // X rows released (every replica line; the first suffices): the counter is monotonic over the
    // calls of B, so the prologue's value, once at the target, stays there.
    const uint32_t *line = x_ready_line(a.ia_arena, a.requests);
    uint32_t xr = xr0;
    while (static_cast<int32_t>(xr - ia::x_ready_arrivals(n) * epoch_b) < 0) {
      __nanosleep(64);
      xr = ld_relaxed_gpu(line);
    }
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  // gamma (nin_bar + 16, phase 0, issued at entry) is waited where it is read (norm_token_n), so a
  // CTA's first token's residual copy and record loads are in flight while it lands, and after the
  // loop (below) by every CTA.
  uint32_t use = 0;
  // The first task without a broadcast barrier (its ticket in the task word), not in the call's
  // last layer (whose record decode also stores attn_out: those stores stay behind thread 0's
  // X-ready acquire and the broadcast barrier).
  bool first = !last_layer;
  for (;;) {
    if (first) {
      // The first ticket (pre0) is in the task word since the CTA barrier (the prologue's
      // single writer, thread 0), so the first task needs no broadcast barrier: the other threads
      // start its record polls (epoch-tagged records, stores only into this CTA's smem) while
      // thread 0 acquires X-ready above. Its residual copy, unless the prologue issued it
      // (pre_copied), is issued here, behind that acquire.
      if (tid == 0) {
        if (int(pre0) < n && !pre_copied) {
          mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
          bulk_g2s_hint(smem_u32(smem + kNormResOff), a.residual_in + size_t(pre0) * kH, kH * 2,
                        nin_bar_s + 8, l2_evict_first()); // read once
        }
        pre_copied = false;
        pre = kNoTicket;
      }
      first = false;
    } else {
      if (tid == 0) {
        const uint32_t tk = pre != kNoTicket ? pre : claim(arena, kCntNormTicket);
        *task_word = tk;
        pre = kNoTicket;
        // The token's residual row copy is issued before the task broadcast barrier (its
        // destination's previous readers finished before the previous task's closing barrier, each
        // behind its fence.proxy.async; its source is released by the X-ready acquire above). The
        // first ticket's copy may already have been issued by the prologue (pre_copied).
        if (int(tk) < n && !pre_copied) {
          mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
          bulk_g2s_hint(smem_u32(smem + kNormResOff), a.residual_in + size_t(tk) * kH, kH * 2,
                        nin_bar_s + 8, l2_evict_first()); // read once
        }
        pre_copied = false;
      }
      consumer_sync();
    }
    const int t = int(*task_word);
    if (t >= n)
      break;
    if (tid == 0 && t + kGrid < n)
      pre = claim(arena, kCntNormTicket);
    norm_row_n(a, epoch, t, smem, tid, last_layer);
    consumer_sync();
    mbar_wait(nin_bar_s + 8, use & 1u);
    // The NORM-input barrier: the task's inputs are in smem (every thread's record loads precede
    // the barrier above; the residual row landed): release the producer's first ROUTER page copies
    // (the CTA's first task).
    if (use == 0u && tid == 0)
      mbar_arrive(smem_u32(&gb_rw_bar));
    ++use;
    norm_token_n(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s, tc);
    consumer_sync();
    // One wave (N <= kGrid): the kGrid prologue claims (one per CTA) cover every token, so a
    // second claim (an atomic round trip ahead of the CTA's ROUTER job) would only return >= N.
    if (n <= kGrid)
      break;
  }
  // The gamma copy has landed in every CTA (one with no NORM token did not wait for it in
  // norm_token_n) before the ROUTER's staging copies overwrite its bytes (kNormGammaOff lies in the
  // first staging buffer): both are async-proxy writes, ordered by this wait and the caller's
  // barrier ahead of the copies' issue.
  mbar_wait(nin_bar_s + 16, 0);
  // Every consumer thread wrote x rows into the NORM region (norm_row_n's generic stores at
  // kNormXOff; norm_token_n's reads of the rows are fenced at their site), which the ROUTER's
  // staging bulk copies (async proxy, kBigOff..) overwrite after the caller's next barrier: each
  // writer orders its generic stores before that barrier.
  fence_proxy_async();
}

constexpr uint32_t kRtPitch = uint32_t(kRouterK) * 2u + 16u;    // 3600
constexpr uint32_t kRtBufBytes = uint32_t(kTokTile) * kRtPitch; // 28800
static_assert((kRtPitch / 4u) % 32u == 4u && kRtPitch % 16u == 0u && kRtBufBytes % 16u == 0u &&
                  moe::kBigOff + 2u * kRtBufBytes <= moe::kBigOff + moe::kBigBytes &&
                  2u * kConsumerWarps * kTokTile * kRouterTileExperts * 4u <= moe::kFoldBytes,
              "two router staging buffers fit the big region, bank-spread token rows; two fold "
              "buffers fit the fold region");
// Four staging buffers -- 0 / 1 in the big region, 2 / 3 over ring A, whose four slots hold the
// job's router pages only until every thread has loaded its A fragments (registers for the whole
// job); the producer refills ring A only behind the job's sfa / mma releases (after its last tile).
constexpr int kRtBufs = 4;
constexpr int kRtBigBufs = 2;
static_assert(kRtBufs > kRtBigBufs && kRtBufs <= 32 &&
                  uint32_t(kRtBufs - kRtBigBufs) * kRtBufBytes <= m3moe::kRingBytes &&
                  moe::kRingOff % 16u == 0u,
              "the ring-A staging buffers fit ring A, 16-B aligned");
__device__ __forceinline__ uint32_t rt_buf_off(int b) {
  return b < kRtBigBufs ? moe::kBigOff + uint32_t(b) * kRtBufBytes
                        : moe::kRingOff + uint32_t(b - kRtBigBufs) * kRtBufBytes;
}
static_assert(m3batch::seg::ThisRange::kNMax <= 2 * kRouterBlock,
              "this segment's router jobs cover all N tokens in one block");
__device__ __forceinline__ int router_blocks(int n) {
  if (n <= 2 * kRouterBlock)
    return 1;
  const int b = (n + kRouterBlock - 1) / kRouterBlock;
  return (b > 1 && n - (b - 1) * kRouterBlock <= kTokTile) ? b - 1 : b;
}
__device__ __forceinline__ int router_block_end(int n, int blk, int blocks) {
  return blk == blocks - 1 ? n : (blk + 1) * kRouterBlock;
}
__device__ __forceinline__ void router_block(const Args &a, uint8_t *arena, uint32_t epoch,
                                             uint32_t job, uint8_t *smem, int tid, int lane,
                                             int warp, const Ring &ring, uint32_t item0,
                                             uint32_t rt_bar_s, uint32_t &rt_par) {
  const int blocks = router_blocks(a.tokens);
  const int blk = int(job) % blocks, tj = int(job) / blocks; // (tile, split) job index 0..95
  const int tile = tj >> 2, split = tj & 3;
  // A block's tokens [t0, t1): all N tokens in this segment (router_blocks), whole token tiles.
  const int t0 = blk * kRouterBlock, t1 = router_block_end(a.tokens, blk, blocks);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  const uint32_t raw_s = smem_u32(smem);
  uint32_t page_s[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
    page_s[p] = ring.ring_s + slot * kRingSlotBytes;
  }
  // Stage the job's token tile i (tokens t0 + 8 i ..) into buffer i % kRtBufs on its barrier
  // (one phase per use; every consumer thread waits each phase, its parity bit in rt_par flips at
  // the wait). One bulk copy per tile (tid 0): the eight rows of split `split` are consecutive in
  // the split-major n rows at the staging pitch (kRtPitch == kNSplitPitch), written by NORM. Tiles
  // 0 .. kRtBufs - 1 are issued at the job's start (2 .. kRtBufs - 1 over ring A behind the barrier
  // that follows every thread's A-fragment loads, the pages' only reads); tile i + kRtBufs - 1 at
  // tile i >= 1's start, into the buffer of tile i - 1, read before the consumer barrier that ends
  // tile i - 1 (each waiter passed that buffer's previous phase before it).
  const int ntiles = (t1 - t0) / kTokTile;
  const auto stage = [&](int i) {
    if (tid == kNormRowsTid) {
      const uint32_t b = uint32_t(i % kRtBufs);
      mbar_arrive_expect_tx(rt_bar_s + 8u * b, kRtBufBytes);
      bulk_g2s(raw_s + rt_buf_off(int(b)), arena + arena::n_split_off(split, t0 + kTokTile * i),
               kRtBufBytes, rt_bar_s + 8u * b); // no evict_first (24 readers per row)
    }
  };
  static_assert(size_t(kRtPitch) == arena::kNSplitPitch && kRouterK * 4 == kH,
                "the split-major n rows are one bulk copy per token tile at the staging pitch");
  for (int i = 0; i < kRtBigBufs && i < ntiles; ++i)
    stage(i);
  // The A fragments of the four pages are the same for every token tile of the job: loaded once.
  uint4 af0[7], af1[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    af0[i] = router_a_frag(page_s[0], warp * 7 + i, lane);
    af1[i] = router_a_frag(page_s[1], warp * 7 + i, lane);
  }
  // Every thread's page reads (ld.shared, generic) precede this barrier; behind it tid 0's bulk
  // copies refill ring A's bytes with tiles 2 .. kRtBufs - 1 (the producer writes ring A again
  // only behind the job's sfa / mma releases, after its last tile).
  consumer_sync();
  for (int i = kRtBigBufs; i < kRtBufs && i < ntiles; ++i)
    stage(i);
#pragma unroll 1
  for (int it = 0; it < ntiles; ++it) {
    const int tt = t0 + kTokTile * it;
    if (it >= 1 && it + kRtBufs - 1 < ntiles)
      stage(it + kRtBufs - 1);
    const uint32_t buf = uint32_t(it % kRtBufs), gi = uint32_t(it);
    mbar_wait(rt_bar_s + 8u * buf, (rt_par >> buf) & 1u);
    rt_par ^= 1u << buf;
    // The B fragments by ldmatrix (8 x 8 b16 matrices: rows = the eight tokens at the staging
    // pitch, 8 K each; lane l gets row l / 4, K 2 (l % 4) + {0, 1}, the mma.sync B layout),
    // K-step pair (i, i + 1) of page p in one .x4 (b0 i, b1 i, b0 i + 1, b1 i + 1; step 6 alone in
    // an .x2), the next pair's load issued ahead of the current pair's MMAs. Each FP32 chain (accp,
    // accq, accl by i & 1) runs its MMAs in K order.
    float accp[2][4] = {};
    float accq[2][4] = {}; // hi page 1 in two FP32 chains like page 0
    {
      const uint32_t xrow = raw_s + rt_buf_off(int(buf)) + uint32_t(lane & 7) * kRtPitch;
      uint32_t b0[2][7], b1[2][7];
      const auto ldb = [&](int p, int i) {
        // lane l addresses row l % 8 of matrix l / 8 (an .x2 reads matrices 0, 1: lanes 0 .. 15)
        const int m = (lane >> 3) & (i + 1 < 7 ? 3 : 1);
        const uint32_t kk = uint32_t(p * kRouterPageK + (warp * 7 + i) * 16 + 8 * m);
        if (i + 1 < 7)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(b0[p][i]), "=r"(b1[p][i]), "=r"(b0[p][i + 1]), "=r"(b1[p][i + 1])
                       : "r"(xrow + kk * 2u));
        else
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                       : "=r"(b0[p][i]), "=r"(b1[p][i])
                       : "r"(xrow + kk * 2u));
      };
      static_assert(kRtPitch % 16u == 0u && kRtBufBytes % 16u == 0u && moe::kBigOff % 16u == 0u &&
                        kRouterPageK % 8 == 0,
                    "16-B aligned ldmatrix rows");
      ldb(0, 0);
#pragma unroll
      for (int q = 0; q < 8; ++q) { // pair q: page q / 4, steps 2 (q % 4) and 2 (q % 4) + 1
        const int p = q >> 2, i = 2 * (q & 3);
        if (q + 1 < 8)
          ldb((q + 1) >> 2, 2 * ((q + 1) & 3));
#pragma unroll
        for (int ii = i; ii < i + 2 && ii < 7; ++ii) {
          if (p == 0) {
            hmma_bf16(accp[ii & 1], af0[ii], b0[0][ii], b1[0][ii]);
          } else {
            hmma_bf16(accq[ii & 1], af1[ii], b0[1][ii], b1[1][ii]);
          }
        }
      }
    }
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float page1 = __fadd_rn(accq[0][r], accq[1][r]);
      acc[r] = __fadd_rn(__fadd_rn(accp[0][r], accp[1][r]), page1);
    }
    // Fold buffer gi & 1 (two buffers, gi = the job's tile index): the tile's only barrier orders
    // its partial stores before the fold; the fold of tile gi (threads < 128) precedes their
    // arrival at tile gi + 1's barrier, which every writer of the same buffer (tile gi + 2) passes
    // first (a job's first tile follows the previous job's closing barriers). Staging buffer gi %
    // kRtBufs is refilled (tile gi + kRtBufs, issued at tile gi + 1's start) only after this
    // barrier, behind every warp's B-fragment loads of tile gi.
    float *fb = fold + (gi & 1u) * uint32_t(kConsumerWarps * kTokTile * kRouterTileExperts);
    router_store_partial(fb, warp, lane, acc);
    consumer_sync();
    if (tid < kTokTile * kRouterTileExperts) {
      const int k = tid >> 4, e = tid & 15;
      const float v = router_fold_partial(fb, k, e);
      router_record_store(
          reinterpret_cast<uint64_t *>(arena + arena::router_part_off(split, tt + k)) +
              tile * kRouterTileExperts + e,
          v, epoch);
    }
  }
}

// ---- ROUTE task: token t's top-4 from the four split records -----------------------------------
// ROUTE of one token on the N-token planes; the route record {ids01, ids23, w0, epoch} {w1, w2, w3,
// epoch} and route_ids[t].
__device__ __forceinline__ void route_task(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                           uint8_t *smem, int tid, int lane, int warp) {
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
    const uint64_t pol = l2_evict_first(); // ROUTE is the records' only reader in the call
#pragma unroll
    for (int split = 0; split < 4; ++split)
      router_record_load_pair_ef(part + split * kPlane, records[0][split], records[1][split], pol);
    bool missing;
    do {
      missing = false;
#pragma unroll
      for (int split = 0; split < 4; ++split)
        if (uint32_t(records[0][split] >> 32) != epoch ||
            uint32_t(records[1][split] >> 32) != epoch) {
          router_record_load_pair_ef(part + split * kPlane, records[0][split], records[1][split],
                                     pol);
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
  }
  consumer_sync();
}
// A route record (written on this GPU by its token's ROUTE task: one 16-B st.relaxed.sys)
// polled on its epoch tag with ONE 16-B ld.relaxed.gpu per poll -- writer and reader are on the
// same device, so gpu scope suffices for the record's single-copy atomicity and the tag check.
__device__ __forceinline__ void wait_rec_gpu(const void *a, uint32_t epoch, uint32_t &w0,
                                             uint32_t &w1, uint32_t &w2) {
  uint64_t lo, hi;
  const auto load = [&] {
    asm volatile(
        "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
        : "=l"(lo), "=l"(hi)
        : "l"(a)
        : "memory");
  };
  load();
  while (uint32_t(hi >> 32) != epoch) {
    __nanosleep(32);
    load();
  }
  w0 = uint32_t(lo);
  w1 = uint32_t(lo >> 32);
  w2 = uint32_t(hi);
}
// ---- TABLE: the expert -> (token, selection) lists and groups -----------------------------------
// Built by every CTA from the N tokens' route records (polled on their epoch tags): entry i = 4 t +
// s has expert ent[i]; count[e], eoff[e] (list offsets), list[eoff[e] + j] = i in increasing i,
// pos[i] = j; groups of kGroupCap tokens: gbase[e] = first group id of e (gbase[kExperts] = G). No
// packed sub-blocks (no PACK phase; Group has no packed offset).
// The scan barrier: gb_scan_bar publishes the table's scan and group map to the producer
// ahead of the token lists (read by the consumers and the gatherer, which waits gb_table_bar); the
// bitmaps sit in the GU fold region (idle until the second GU unit's epilogue), outside ring B.
__shared__ __align__(8) uint64_t gb_scan_bar;
constexpr uint32_t kTbmOff = kGuFoldOff;
static_assert(kTbmOff + uint32_t(kExperts) * 16u <= kGuFoldOff + kGuFoldBytes &&
                  kTbmOff + uint32_t(kExperts) * 16u <= kRingBOff &&
                  kTbmOff >= moe::kRouteKeyOff + 64u * 4u,
              "the bitmaps lie in the GU fold region, below ring B, above ROUTE's scratch");
template <bool kNv>
__device__ __forceinline__ void build_table(const Args &a, uint8_t *arena, uint32_t epoch,
                                            uint8_t *smem, int tid, int lane, int warp) {
  uint32_t *eoff = reinterpret_cast<uint32_t *>(smem + kTabEoffOff);
  uint32_t *gbase = reinterpret_cast<uint32_t *>(smem + kTabGbaseOff);
  uint16_t *list = reinterpret_cast<uint16_t *>(smem + kTabListOff);
  uint16_t *pos = reinterpret_cast<uint16_t *>(smem + kTabPosOff);
  uint16_t *ent = reinterpret_cast<uint16_t *>(smem + kTabEntOff);
  const int n = a.tokens, entries = kTopExperts * n;
  // Per-expert token bitmaps tbm[e][4] (bit t: token t selected e; N <= 128 here) in the GU fold
  // region (kTbmOff: below ring B, above ROUTE's scratch): count[e] = popc(tbm[e]),
  // and the stable rank of entry 4 t + s of expert e is the number of e's tokens below t (a token's
  // four experts are distinct, so e's entries ordered by index are ordered by token): the list /
  // pos of a stable fill.
  uint32_t *tbm = reinterpret_cast<uint32_t *>(smem + kTbmOff); // in the GU fold region
  static_assert(m3batch::seg::ThisRange::kNMax <= 128,
                "four 32-bit bitmap words per expert cover the segment's tokens");
  // The bitmaps were zeroed by every consumer thread ahead of ROUTE (moeb_body), ordered before
  // the atomicOr below by ROUTE's barriers.
  for (int t = tid; t < n; t += kConsumerThreads) {
    // The token's first route record (ids), polled on its tag (written by the token's ROUTE task in
    // this call).
    uint32_t a0, a1, a2;
    wait_rec_gpu(arena + arena::route_off(t), epoch, a0, a1, a2);
    const int ids[4] = {int(a0 & 0xffffu), int(a0 >> 16), int(a1 & 0xffffu), int(a1 >> 16)};
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      ent[kTopExperts * t + s] = uint16_t(ids[s]);
      atomicOr(tbm + 4 * ids[s] + (t >> 5), 1u << (t & 31));
    }
  }
  consumer_sync();
  // Prefix sums over the 384 experts on four warps (three consecutive experts per thread): list
  // offsets and group ids. Each thread's three-expert sums are scanned inside its warp and the warp
  // totals (kTabMiscOff, [warp][2]: entries, groups) added after the next barrier; the sums are
  // integers, so every offset equals the sequential scan's.
  constexpr int kScanPer = 3, kScanThreads = kExperts / kScanPer; // 128
  static_assert(kScanThreads * kScanPer == kExperts && kScanThreads % 32 == 0 &&
                    kScanThreads <= kConsumerThreads && 2 * (kScanThreads / 32) * 4 <= 128,
                "the expert scan: whole warps, the warp totals fit kTabMisc");
  uint32_t *wtot = reinterpret_cast<uint32_t *>(smem + kTabMiscOff);
  uint32_t cc[kScanPer];
  uint32_t cl = 0, gl = 0, cp = 0, gp = 0;
  if (tid < kScanThreads) {
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const uint32_t *bm = tbm + 4 * (kScanPer * tid + i);
      const uint32_t c = uint32_t(__popc(bm[0]) + __popc(bm[1]) + __popc(bm[2]) + __popc(bm[3]));
      cc[i] = c;
      cl += c;
      gl += (c + kGroupCap - 1) / kGroupCap;
    }
    cp = cl;
    gp = gl;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t cx = __shfl_up_sync(0xffffffffu, cp, o),
                     gx = __shfl_up_sync(0xffffffffu, gp, o);
      if (lane >= o) {
        cp += cx;
        gp += gx;
      }
    }
    if (lane == 31) {
      wtot[2 * warp + 0] = cp;
      wtot[2 * warp + 1] = gp;
    }
  }
  consumer_sync();
  // The scan's second half on the same threads: the warp totals of the lower warps, then per expert
  // its list offset and group id.
  if (tid < kScanThreads) {
    uint32_t cr = cp - cl, gr = gp - gl;
#pragma unroll 1
    for (int w = 0; w < warp; ++w) {
      cr += wtot[2 * w + 0];
      gr += wtot[2 * w + 1];
    }
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const int e = kScanPer * tid + i;
      const uint32_t c = cc[i];
      eoff[e] = cr;
      gbase[e] = gr;
      cr += c;
      gr += (c + kGroupCap - 1) / kGroupCap;
    }
    if (tid == kScanThreads - 1) {
      eoff[kExperts] = cr;
      gbase[kExperts] = gr;
      // The per-call group words, the group map and the Down B images are laid out for the routing
      // bound of the token capacity (moe_m3_abi.h: sum_e ceil(n_e / 32) <= kDnImgGroupsCap).
      if (gr > uint32_t(arena::kDnImgGroupsCap))
        __trap();
    }
  }
  consumer_sync();
  // The group map (group_expert): every group id of expert e maps to e. G <= kDnImgGroupsCap (the
  // trap above); written before the closing barrier, which precedes every reader (the consumers'
  // phases after build_table, the producer behind the scan barrier, which follows this loop).
  {
    uint16_t *gmap = reinterpret_cast<uint16_t *>(smem + kTabGmapOff);
    for (int e = tid; e < kExperts; e += kConsumerThreads) {
      for (uint32_t gid = gbase[e]; gid < gbase[e + 1]; ++gid)
        gmap[gid] = uint16_t(e);
    }
  }
  // The scan barrier: the scan and the group map are final behind it; tid 0's arrival releases
  // them. Every thread's earlier generic smem writes (ring B's range) are proxy-fenced ahead of
  // the producer's copies.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    mbar_arrive(smem_u32(&gb_scan_bar));
  for (int i = tid; i < entries; i += kConsumerThreads) {
    const int t = i >> 2, w0 = t >> 5;
    const uint32_t e = uint32_t(ent[i]);
    const uint32_t *bm = tbm + 4 * e;
    uint32_t j = uint32_t(__popc(bm[w0] & ((1u << (t & 31)) - 1u)));
#pragma unroll
    for (int w = 0; w < 3; ++w)
      j += w < w0 ? uint32_t(__popc(bm[w])) : 0u;
    list[eoff[e] + j] = uint16_t(i);
    pos[i] = uint16_t(j);
  }
  // Every writer fences its generic table stores (the bitmaps in the GU fold region, list
  // / pos / ent / gmap) before this barrier: the GU / Down phases' later async-proxy copies into
  // the big region (staging and image buffers) follow it (ring B's copies, NVFP4, also the scan
  // barrier).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// Group q of expert e: its token count and padded width (a multiple of 8) and the list range.
struct Group {
  int e, q, n, npad;
  uint32_t list0;
};
__device__ __forceinline__ Group group_of(const uint8_t *smem, int e, int q) {
  const uint32_t *eoff = reinterpret_cast<const uint32_t *>(smem + kTabEoffOff);
  Group g;
  g.e = e;
  g.q = q;
  const int ne = int(eoff[e + 1] - eoff[e]);
  g.n = min(kGroupCap, ne - q * kGroupCap);
  g.npad = (g.n + 7) & ~7;
  g.list0 = eoff[e] + uint32_t(q * kGroupCap);
  return g;
}
// The expert of global group id gid (the TABLE's group map: gbase[e] <= gid < gbase[e + 1]) and
// its index within the expert.
__device__ __forceinline__ int group_expert(const uint8_t *smem, int gid, int &q) {
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  const int e = int(reinterpret_cast<const uint16_t *>(smem + kTabGmapOff)[gid]);
  q = gid - int(gbase[e]);
  return e;
}

// A GU page's B block (the layout the B gather writes, see gather_lane): kGuBPagePlanes = 9 planes
// of npad x 16 B per K page kp (8 code planes [c 2][grp 4]: K32 chunk kc = 2 grp + c of K page kp =
// bytes 128 kp + 16 kc of the token's xq4 row; then the page's SFB plane: the token's four K64
// scale words = its xq4 scale word kp).
constexpr int kGuBPagePlanes = 9;
static_assert(kGuBPagePlanes * 16 * (kH / 256) == kH / 2 + kG16 && kGuTcK == 256 &&
                  (kH / 32) == 8 * (kH / 256) && kG16 / 16 == kH / 256,
              "per page: 8 code planes + 1 SFB plane of 16 B per token; 28 pages = codes + scales");

// ---- GU unit: (expert e, slab s, group q) on NVFP4 pages, N = the group's padded width --------
// A = the slab's 28 K256 pages (ring items, the token-parallel layer's page format), B = the
// group's tokens' page blocks [c 2][grp 4][npad][16 B] + the page's SFB plane [npad][16 B]
// (kGuBPagePlanes: gathered per page by the gatherer warp into the kSlotsB-slot B ring at kBigOff,
// bfull): K64 group grp of the page is the descriptor start + grp npad 16 with LBO 64 npad (the two
// K32 planes), SBO 128, and the same planes read from the start with N = 4 npad are the "stacked" B
// whose row grp npad + j is token j's K64 group grp. Scale factors: SFA per page, SFB per page as
// well: the page's npad x 16-B SFB plane (gathered per K page, right behind the page's code planes)
// rides with the page's B codes into the B slot (bfull, waited by warps 4..7 too: the ring slot's
// tail is not used) and warps 4..7 store it with the SFA into the slot's SFB bank:
// columns + 0 .. + 7 the four K64 words of lane = token at two-column spacing (odd columns zero;
// the main MMAs), columns + 8 .. + 11 the stacked SFB (column c, lane l = N row 32 c + l = grp npad
// + j: token j's word of group grp, zero beyond 4 npad or for padding tokens). Per page five MMAs:
// K64 group g of tile 0 (rows 0..127) into acc (N = npad columns at kGuAccCol), and one remainder
// MMA of N = 4 npad: A = the remainder tile (rows 128..159 of the four groups stacked, virtual row
// 32 g' + r = page row 128 + r at group g'), B = the stacked rows, so that column block g (columns
// kGuRemCol + g npad .. + npad - 1) holds the right partial of group g in rows 32 g .. 32 g + 31
// (discarded products elsewhere): the same one-FP32-partial-per-group remainder arithmetic as the
// token-parallel layer, the epilogue adds the four partials in group order. TMEM: acc [0, 32), rem
// [32, 32 + 4 npad), SFA banks [160, 352) (one per ring-B slot), SFB banks [352, 448) (6 x 16);
// [448, 512) unused by the GU.
constexpr uint32_t kGuAccCol = 0;
constexpr uint32_t kGuRemCol = kGroupCap;                             // 32 + npad g
constexpr uint32_t kGuSfaCol = kGroupCap * 5;                         // 160
constexpr uint32_t kGuSfbCol = kGuSfaCol + kSlotsB * moe::kTcSfaBank; // 352
constexpr uint32_t kGuSfbBank = 16u;                                  // columns per ring slot
constexpr uint32_t kGuRemSfbOff = 2u * uint32_t(kGuTcGroups);         // 8: the stacked SFB columns
// kBRingOff / kBSlotBytes / kGuFoldOff: at the top of the file (the ring-B layout).
// Fold row pitch npad + 1 (odd): the drain's lanes (one row each) and the SwiGLU's tokens hit
// distinct banks (with a pitch of npad, a multiple of 8, the drain stores conflict up to 32-way).
__device__ __forceinline__ int gu_fold_pitch(int npad) { return npad + 1; }
static_assert(kGuSfbCol + kSlotsB * kGuSfbBank <= moe::kTcCols && kGuRemSfbOff + 4u <= kGuSfbBank &&
                  kGuRemCol + 4u * kGroupCap <= kGuSfaCol &&
                  (kGuSfbCol + kGuRemSfbOff) % 4u == 0u && kGuSfbBank % 4u == 0u,
              "GU TMEM: acc, the stacked remainder, SFA banks, SFB banks (stacked SFB 4-aligned)");
static_assert(kBSlotBytes == uint32_t(kGroupCap) * 16u * uint32_t(kGuBPagePlanes) &&
                  kBSlotBytes % 128u == 0u,
              "a GU B slot holds a page's B block and SFB plane");
// The GU fold ends past the big region, in the fold region's head [kFoldOff, kDnImgSmemOff1): the
// fold region's users are ROUTER (front) and OWNER (after the Down phase, behind the deferred
// epilogue's fold reads); neither runs in the GU phase.
static_assert(kGuFoldBytes == 256u * (uint32_t(kGroupCap) + 1u) * 4u &&
                  kGuFoldOff + kGuFoldBytes <= kDnImgSmemOff1 && kGuFoldOff % 16u == 0u,
              "GU fold fits below the second Down image buffer");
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
__device__ __forceinline__ void tc_mma_nvf4_n(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                              uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{ .reg .pred acc; setp.ne.b32 acc, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(d),
               "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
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
// Producer side of a GU unit: 28 ring items (the slab's pages) with the GU barrier set (codes and A
// scales in one copy on full, no gsfull arrival; refills behind sfa / mma of item - kSlotsB: ring
// B), and the B block of each page into B slot item % kSlotsB (bfull[slot]; refills behind mma of
// item - kSlotsB like the codes, since the page's MMAs read both). item0: the unit's first ring-B
// item. The producer claims its next ticket kClaimAhead items before the end of a routed unit (at
// the start of the other units), so the claim's round trip overlaps the unit's last copies instead
// of stalling the ring between units; the ticket is only used after the unit's copies are issued.
constexpr int kClaimAhead = 4;
__device__ __forceinline__ void gu_unit_producer(Producer &prod, const Args &a, const Group &g,
                                                 int slab, uint32_t mma_bar_s, uint32_t sfa_bar_s,
                                                 uint8_t *arena, uint32_t &next) {
  static_assert(
      kGuPage4Bytes % 16u == 0u && kGuPage4Bytes <= kSlotBytesB,
      "one bulk copy per GU page: codes and A scales, contiguous in the page and the slot");
  const uint8_t *ebase = a.gu_pages + size_t(g.e) * kGuExpert4Bytes;
  const uint32_t item0 = prod.item;
  // The pages' B blocks are gathered by the gatherer warp from NORM's xq4 rows (gather_lane, on
  // bfull); this thread streams the A pages only.
#pragma unroll 1
  for (int kp = 0; kp < kGuTcPages; ++kp) {
    if (kp == kGuTcPages - kClaimAhead)
      next = claim(arena, kCntGuTicket);
    const uint32_t item = item0 + uint32_t(kp);
    const uint32_t slot = item % kSlotsB;
    const uint32_t full = prod.ring.full_s + slot * 8u;
    const uint32_t dst = prod.ring.ring_s + slot * kSlotBytesB;
    const uint8_t *page = ebase + size_t(kGuTcSlabs * kp + slab) * kGuPage4Bytes;
    // Slot reuse: the previous occupant of ring slot `slot` (this unit's page kp - 5 or an earlier
    // unit's last pages) has been read once its sfa (warps 4..7: A scales, SFB plane) and mma
    // (the issuer's MMAs: codes, B) barriers completed the use before; a fresh slot's barriers pass
    // on the fresh parity. Both are waited before the page's single copy.
    const uint32_t use = item / kSlotsB;
    if (use > 0u) {
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    }
    // The whole page (codes, then its A scales: contiguous in the page and in the slot) in ONE bulk
    // copy on full (ring B's gsfull has no reader: routed items do not arrive on it).
    mbar_arrive_expect_tx(full, kGuPage4Bytes);
    bulk_g2s_hint(dst, page, kGuPage4Bytes, full, prod.policy);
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
// SwiGLU(gate, up) with the token's s_t g1, BF16, six records of three values. Eight lanes per
// chunk: both call sites pass a thread range that starts at a warp's lane 0 (t0 % 32 = lane:
// warps 1..3 with t0 = tid - 32, or all consumer threads with t0 = tid) and a multiple of 32
// threads, so the octet t0 / 8 (eight consecutive lanes of one warp) takes chunks t0 / 8,
// t0 / 8 + nthreads / 8, .. of the n x 5 with one trip count on its eight lanes. Lane q = t0 % 8
// computes channels 2 q, 2 q + 1 of the chunk (the FP32 SwiGLU below, then round_bf16) and stores
// their two BF16 bit patterns as 32-bit word q of the chunk's 32 compact-row bytes. Record r
// (channels 3 r .. 3 r + 2; record 5: channel 15, +0, +0) is written by the lane holding channel
// 3 r -- lanes 0, 1, 3, 4, 6, 7 for r = 0 .. 5 -- from its own two values and its successor's word
// (one width-8 shfl.down inside the octet): one 16-B tagged store per record.
__device__ __forceinline__ void gu_swiglu(uint8_t *arena, uint32_t epoch, const Group &g, int slab,
                                          float g1v, const uint8_t *smem, int t0, int nthreads) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float *fold = reinterpret_cast<const float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  const int q = t0 & 7;                           // the lane's channel pair in its chunk
  const unsigned octet_mask = 0xffu << (t0 & 24); // its octet's lanes (t0 % 32 = lane)
  const uint64_t pol = l2_evict_first();          // the h records: no reader in this kernel
  for (int task = t0 >> 3; task < g.n * 5; task += nthreads >> 3) {
    const int j = task / 5, c = task % 5;
    const int ent = list[g.list0 + j];
    const int tok = ent >> 2, sel = ent & 3;
    // s_t: the token's NVFP4 row scale in NORM's xq4 row (NORM's generic stores in other CTAs,
    // acquired by kNormRowsTid's kCntNormDone acquire ahead of TABLE), read L2-coherently
    // (ld.global.cg; the octet's lanes read the same word).
    const float sg =
        __fmul_rn(__ldcg(reinterpret_cast<const float *>(arena + m3moe::arena::kXq4 +
                                                         size_t(tok) * m3moe::arena::kXq4Stride +
                                                         m3moe::arena::kXq4TokScaleOff)),
                  g1v);
    float h[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int ch = 16 * c + 2 * q + m;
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
      h[m] = round_bf16(__fmul_rn(__fmul_rn(gg, sigmoid_f32(__fmul_rn(1.702f, gg))), t_u));
    }
    // channels 2 q (low half) and 2 q + 1 (high half): BF16-exact values (round_bf16), so
    // f32_to_bf16_bits is exact and bf16_lo / bf16_hi give the values back exactly
    const uint32_t word =
        uint32_t(f32_to_bf16_bits(h[0])) | (uint32_t(f32_to_bf16_bits(h[1])) << 16);
    // the compact row of list position list0 + j (the Down units' B source, arena kHBuf): word q
    // of the chunk's 32 bytes (the octet's eight words: one coalesced 32-B piece)
    reinterpret_cast<uint32_t *>(arena + arena::h_row_off(g.list0 + uint32_t(j)) +
                                 size_t(kGuTcSlabChannels * slab + 16 * c) * 2)[q] = word;
    const uint32_t succ = __shfl_down_sync(octet_mask, word, 1, 8); // lane q + 1's two channels
    // record writers: q % 3 == 0 (q = 0, 3, 6: records 0, 2, 4) own pair + the successor's low
    // channel; q % 3 == 1 (q = 1, 4, 7: records 1, 3, 5) own high channel + the successor's pair
    // (q = 7: channel 15, +0, +0); q % 3 == 2 writes no record
    const int k = q % 3;
    if (k != 2) {
      const int r = (2 * q + k) / 3;
      const bool last = q == 7;
      const float x = k == 0 ? h[0] : h[1];
      const float y = k == 0 ? h[1] : (last ? 0.f : bf16_lo(succ));
      const float z = k == 0 ? bf16_lo(succ) : (last ? 0.f : bf16_hi(succ));
      routed_act_store_ef(arena + arena::hrec_off(tok, sel) + size_t(6 * (5 * slab + c) + r) * 16,
                          x, y, z, epoch, pol);
    }
  }
}
__host__ __device__ constexpr uint32_t dn_img_scl_rel(int npad) { return 320u * uint32_t(npad); }
__host__ __device__ constexpr uint32_t dn_img_bytes(int npad) { return 360u * uint32_t(npad); }
static_assert(dn_img_bytes(kGroupCap) <= uint32_t(arena::kDnImgBytes) &&
                  dn_img_scl_rel(1) == uint32_t(kRoutedF / 32) * 16u &&
                  dn_img_bytes(8) % 16u == 0u && dn_img_scl_rel(8) % 16u == 0u,
              "the compact image fits the group's image slot; 16-B multiples for npad % 8 == 0");
static_assert(arena::kHBufRowBytes == 8u * 10u * 16u, "eight 160-B parts of a compact row");
// Task idx = it + t0 + b nthreads (b < kQBatch) of the npad x 80 (token j = idx / 80, 16-B half hb
// = idx % 80). The loop runs over `it` with one trip count for every thread of the range, so all
// 32 lanes of a warp execute every iteration and its shuffle. A 16-value block's two halves (hb,
// hb ^ 1) are the tasks of lanes l and l ^ 1 in the same iteration and batch: the range starts at
// a warp's lane 0 (t0 % 32 = lane; both call sites), and it, b nthreads and 80 are even, so idx ^ 1
// is lane l ^ 1's task -- the same token, below total exactly when idx is. Each lane loads only
// its own half (one 16-B L2-coherent load) and takes the other half's |max| from lane l ^ 1 (xor-1
// shuffle): the block max is fmaxf of the block's two half maxima (0 for a padding token's halves,
// whose loads are skipped and leave x zero).
__device__ __forceinline__ void group_img_quant(uint8_t *arena, const Group &g, int gid, float gs,
                                                int t0, int nthreads) {
  uint8_t *img = arena + arena::dn_img_off(gid);
  constexpr int kHalves = kRoutedF / 8; // 80
  constexpr int kQBatch = 4;            // tasks' loads in flight per thread
  static_assert(kHalves % 2 == 0, "a block's two halves belong to one token");
  const int total = g.npad * kHalves;
#pragma unroll 1
  for (int it = 0; it < total; it += kQBatch * nthreads) {
    uint4 x[kQBatch];
#pragma unroll
    for (int b = 0; b < kQBatch; ++b) {
      const int idx = it + t0 + b * nthreads, j = idx / kHalves, hb = idx % kHalves;
      x[b] = make_uint4(0u, 0u, 0u, 0u);
      if (idx < total && j < g.n)
        x[b] = __ldcg(
            reinterpret_cast<const uint4 *>(arena + arena::h_row_off(g.list0 + uint32_t(j))) + hb);
    }
#pragma unroll
    for (int b = 0; b < kQBatch; ++b) {
      const int idx = it + t0 + b * nthreads, j = idx / kHalves, hb = idx % kHalves;
      const uint32_t w[4] = {x[b].x, x[b].y, x[b].z, x[b].w};
      float v[8];
      float hmax = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        v[2 * m] = bf16_bits_to_f32(w[m] & 0xffffu);
        v[2 * m + 1] = bf16_bits_to_f32(w[m] >> 16);
        hmax = fmaxf(hmax, fmaxf(fabsf(v[2 * m]), fabsf(v[2 * m + 1])));
      }
      const float pmax = __shfl_xor_sync(0xffffffffu, hmax, 1); // the block's other half
      if (idx >= total)
        continue;
      const float bmax = fmaxf(hmax, pmax);
      float mul;
      const uint32_t sf = nvfp4_static_sf(bmax, gs, mul);
      // K32 column kc = hb / 4, 16-B chunk of token j: bytes 4 (hb % 4) .. + 3.
      *reinterpret_cast<uint32_t *>(img + (size_t(hb / 4) * g.npad + j) * 16 + 4 * (hb % 4)) =
          nvfp4_codes8(v, mul);
      if ((hb & 1) == 0)
        img[dn_img_scl_rel(g.npad) + size_t(j) * 40 + hb / 2] = uint8_t(sf);
    }
  }
}
__shared__ uint32_t gb_lastarr;       // the slab epilogue's group word arrival result
// A routed GU unit whose MMAs are issued and whose epilogue (fold + SwiGLU) is pending: it runs
// inside the next routed unit (gu_unit_consumer), or at the end of the GU phase as gu_pend_fold
// (fold) + gu_pend_finish (SwiGLU / group arrival, deferred to the Down phase's first task). No
// shared-expert GU unit runs in the NVFP4 GU phase (every one is a front-time head ticket), so
// nothing else follows a pending unit on ring B before its epilogue. `valid` is uniform over the
// consumer threads.
struct GuPend {
  Group g;
  int slab;
  float g1v;
  uint32_t last; // the unit's last ring-B item: mma[item % kSlotsB] phase item / kSlotsB retires it
  bool valid;
  bool mma_done; // its MMAs were observed retired: no further wait on its items (stays false: no
                 // ring-B item follows a pending unit before its epilogue)
  int gid;       // the group's global id (group word)
  float gs;      // Down input global scale for this expert
};
constexpr int kGuFoldBarId = 5;        // named barrier: the pending unit's fold rows are written
constexpr int kGuFoldBarThreads = 128; // warps 0..3 fold their quarters and sync
constexpr int kGuEpiBarId = 6;         // named barrier: warps 1..3 finished the pending epilogue
// Named barrier of warps 0 and 4..7 at the staging point of the CTA's first routed Down unit when
// warps 1..3 run the GU phase's deferred epilogue there (down_unit_consumer).
constexpr int kDnStageBarId = 8;
constexpr int kDnStageBarThreads = 5 * 32;
// One lane of the (converged, full) warp: elect.sync over all 32 lanes (the routed units' MMA
// issue: warp 0 runs the item loop warp-uniformly, so the MMA operands need no broadcast).
__device__ __forceinline__ bool elect_one_sync() {
  uint32_t pred;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.u32 %0, 1, 0, P;\n\t}"
               : "=r"(pred));
  return pred != 0u;
}
// smem (32 rows x 16 B, no-swizzle K-major descriptor) -> TMEM columns taddr .. taddr + 3,
// row l to lane l of every lane quarter; asynchronous, ordered before the thread's later MMAs.
__device__ __forceinline__ void tc_cp_sfa(uint32_t taddr, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(desc)
               : "memory");
}
// The slab epilogue's arrival on the group word after its compact rows are stored (the caller's
// barrier): the last of the group's eight slab epilogues (the arrival returning 7) quantises the
// group's Down image and releases it (9); t0 / nthreads = the calling thread range, lead = its
// first thread, sync = its barrier.
template <typename Sync>
__device__ __forceinline__ void gu_group_arrive(uint8_t *arena, const GuPend &pend, int t0,
                                                int nthreads, Sync sync) {
  if (t0 == 0)
    gb_lastarr = atom_add_acq_rel_gpu(group_done_word(arena, pend.gid), 1u);
  sync();
  if (gb_lastarr == kGroupDoneTarget - 1u) {
    group_img_quant(arena, pend.g, pend.gid, pend.gs, t0, nthreads);
    sync();
    if (t0 == 0)
      red_release_gpu_add(group_done_word(arena, pend.gid), 1u);
    // Dead after the group's last slab epilogue: the group's compact h rows, read only by the amax
    // / quantisation passes above (this thread range, complete before the barrier). (No packed
    // block in this instance: the B blocks are gathered from NORM's xq4 rows.)
    const int h_lines = pend.g.n * int(arena::kHBufRowBytes / 128);
    const uint8_t *hr = arena + arena::h_row_off(pend.g.list0);
    for (int i = t0; i < h_lines; i += nthreads)
      l2_discard(hr + size_t(i) * 128u);
  }
}
// The pending unit's MMAs retired, observed per item: the mma barrier of each of its last
// min(kGuTcPages, kSlotsB) ring-B items, waited by that item's parity (item / kSlotsB) & 1. Those
// items are the latest use of every ring-B slot (no later item is consumed before this wait), so
// each wait is for exactly that item's tcgen05.commit; the unit's earlier items were retired by
// the slot-reuse waits of its own later items (mma(item - kSlotsB) before item's SFA / SFB banks).
// Called by one thread (tid 0) before the barrier that hands the B slots, the SFA / SFB banks and
// the accumulators to their next writers / readers.
constexpr uint32_t kGuPendWaitItems =
    uint32_t(kGuTcPages) < kSlotsB ? uint32_t(kGuTcPages) : kSlotsB;
__device__ __forceinline__ void gu_pend_wait_mma(const GuPend &pend, uint32_t mma_bar_s) {
#pragma unroll 1
  for (uint32_t i = 0; i < kGuPendWaitItems; ++i) {
    const uint32_t item = pend.last - (kGuPendWaitItems - 1u) + i;
    mbar_wait(mma_bar_s + (item % kSlotsB) * 8u, (item / kSlotsB) & 1u);
  }
}
// The GU phase's end (NVFP4): the last pending unit's accumulators -> fold rows only (the Down
// units' TMEM accumulators overlap acc / rem); its SwiGLU and group arrival are deferred to
// gu_pend_finish (the first routed Down unit's idle warps 1..3, or all consumer threads before a
// first Down task of another kind), the fold rows staying at kGuFoldOff, which no Down task before
// that touches (the CTA's first routed Down unit uses image buffer 1, disjoint from the fold:
// static_assert at kDnImgSmemOff1). The fold's generic writes are fenced against the async proxy
// (Down image buffer 0, which overlaps the fold, is filled after gudone).
__device__ __forceinline__ void gu_pend_fold(const GuPend &pend, uint8_t *smem, int tid, int lane,
                                             int warp, uint32_t tmem, uint32_t mma_bar_s) {
  if (tid == 0) {
    if (!pend.mma_done)
      gu_pend_wait_mma(pend, mma_bar_s); // B slots, SFA / SFB banks (Down's TMEM) and accumulators
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
  tc_fence_before();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// The folded pending unit's SwiGLU on threads t0 = 0 .. nthreads - 1 of the calling range (sync:
// its barrier), its generic accesses of the fold fenced against the async proxy and gudone arrived
// (the consumers have left the GU phase's smem: Down image buffer 0 may be filled), then its
// group arrival.
template <typename Sync>
__device__ __forceinline__ void gu_pend_finish(const GuPend &pend, uint8_t *arena, uint32_t epoch,
                                               const uint8_t *smem, int t0, int nthreads, Sync sync,
                                               uint32_t gudone_bar_s) {
  gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, smem, t0, nthreads);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  sync();
  if (t0 == 0)
    mbar_arrive(gudone_bar_s);
  gu_group_arrive(arena, pend, t0, nthreads, sync);
}
// Consumer side of a GU unit (all 256 consumer threads; TMEM allocated by the kernel). Roles: warp
// 0's elected lane issues the MMAs (no wait for their completion: the next unit's warps 4..7 or
// gu_pend_fold observe it); warps 4..7 first drain the pending unit's accumulators into the fold
// (if any), then feed the SFA / SFB banks per page (lane quarter warp & 3); warps 1..3 run the
// pending unit's SwiGLU epilogue meanwhile. The caller makes this unit the pending one.
__device__ __forceinline__ void gu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                 uint32_t epoch, const Group &g, int slab,
                                                 uint8_t *smem, int tid, int lane, int warp,
                                                 uint32_t tmem, uint32_t mma_bar_s,
                                                 uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                                                 uint32_t bfull_bar_s, const GuPend &pend) {
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  tc_fence_after();
  if (pend.valid && warp < 4) {
    // The pending unit's accumulators (its last MMA retired) -> fold rows, lane quarter warp
    // (warps 0..3), while warps 4..7 stage this unit's page-0 scales; named barrier kGuFoldBarId of
    // warps 0..3 then orders every fold row (smem) and every tcgen05.ld before the SwiGLU (warps
    // 1..3) and before the issuer's first MMA of this unit (warp 0: it overwrites acc / rem).
    if (!pend.mma_done)
      mbar_wait(mma_bar_s + (pend.last % kSlotsB) * 8u, (pend.last / kSlotsB) & 1u);
    tc_fence_after();
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
    tc_fence_before();
    named_sync(kGuFoldBarId, kGuFoldBarThreads);
    tc_fence_after();
  }
  if (warp == 0) {
    // The MMA issuer: warp 0 runs the page loop warp-uniformly (every lane waits the page's sfa
    // phase), one elected lane issues the page's MMAs and commit (each exactly once).
    const uint32_t lbo_b = uint32_t(g.npad) * 64u;     // the two K32 planes of a B page
    const uint32_t grp_b = uint32_t(g.npad) * 16u;     // K64 group stride within a plane
    const uint32_t idesc_rem = idesc_nvf4(4 * g.npad); // the stacked remainder: N = 4 npad
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0 + uint32_t(kp);
      const uint32_t slot = item % kSlotsB, ph = (item / kSlotsB) & 1u;
      const uint32_t page = cons.ring.ring_s + slot * kSlotBytesB;
      const uint32_t sfa = tmem + kGuSfaCol + slot * kTcSfaBank;
      const uint32_t bslot = bring + slot * kBSlotBytes;
      const uint32_t sfb = tmem + kGuSfbCol + kGuSfbBank * slot;
      // The warp is converged here (__syncwarp below), so elect.sync picks the same lane every
      // item. That lane builds the page's descriptors first (addresses only, no read of the slot),
      // then waits sfa: warps 4..7 staged the item's banks, each after acquiring its full (A page)
      // and bfull (B page) phases, so this acquire orders the MMAs after both copies too. Only the
      // tensor ops follow the wait.
      if (elect_one_sync()) {
        uint64_t ad[kGuTcGroups + 1], bd[kGuTcGroups + 1];
#pragma unroll
        for (int grp = 0; grp < kGuTcGroups; ++grp) {
          ad[grp] = tc_desc(page + 2u * uint32_t(grp) * kGuT0Lbo, kGuT0Lbo, 128u);
          bd[grp] = tc_desc(bslot + uint32_t(grp) * grp_b, lbo_b, 128u);
        }
        // The remainder tile against the stacked B (column block grp = K64 group grp).
        ad[kGuTcGroups] = tc_desc(page + kGuRemOff, kGuT0Lbo, 128u);
        bd[kGuTcGroups] = tc_desc(bslot, lbo_b, 128u);
        mbar_wait(sfa_bar_s + slot * 8u, ph);
        tc_fence_after();
#pragma unroll
        for (int grp = 0; grp < kGuTcGroups; ++grp)
          tc_mma_nvf4_n(tmem + kGuAccCol, ad[grp], bd[grp], idesc, sfa + 4u * uint32_t(grp),
                        sfb + 2u * uint32_t(grp), uint32_t((kp | grp) != 0));
        tc_mma_nvf4_n(tmem + kGuRemCol, ad[kGuTcGroups], bd[kGuTcGroups], idesc_rem, sfa + 16u,
                      sfb + kGuRemSfbOff, uint32_t(kp != 0));
        tc_commit(mma_bar_s + slot * 8u);
      }
      __syncwarp();
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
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
      const uint32_t slot = item % kSlotsB, use = item / kSlotsB;
      // The page's SFB plane first (bfull: the B copy from L2, usually ahead of the A page), then
      // its A scales (full, with its codes). The slot's SFA / SFB banks are free: their last
      // reader, the MMA of item - kSlotsB, retired before the producer's arrivals on full and bfull
      // (it waits that item's mma barrier before the page's copies), which the bfull acquire
      // observes; the fences order the bank stores after the waits.
      mbar_wait(bfull_bar_s + slot * 8u, use & 1u);
      tc_fence_after();
      const uint32_t slot_s = cons.ring.ring_s + slot * kSlotBytesB;
      const uint32_t src = slot_s + kGuPage4PayloadBytes;
      // The page's SFB plane: B slot `slot` past its 8 code planes.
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
      mbar_wait(cons.ring.full_s + slot * 8u, use & 1u);
      tc_fence_after();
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
    // Warps 1..3: the pending unit's SwiGLU epilogue from the fold, next to this unit's MMAs,
    // then its arrival on the group word (the three warps' compact rows stored: barrier 6).
    if (pend.valid) {
      gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, smem, tid - 32, 3 * 32);
      named_sync(kGuEpiBarId, 3 * 32);
      gu_group_arrive(arena, pend, tid - 32, 3 * 32, [] { named_sync(kGuEpiBarId, 3 * 32); });
    }
  }
  cons.item += uint32_t(kGuTcPages);
}

// The shared Down units' image-copy thread and its early acquisition of the block images (defined
// with the shared Down unit below).
constexpr int kShImgTid = 32;
__device__ __forceinline__ void sh_blocks_try_acquire(uint8_t *arena, int nblk, uint32_t &acq_mask);
constexpr uint32_t kDnImgSmemOff =
    moe::kBigOff + ((uint32_t(kRouterBlock) * moe::kDownActStride +
                     uint32_t(kRoutedFGroups) * kRouterBlock * 2u + 127u) &
                    ~127u);       // 46592: after the shared Down staging (kShQOff / kShSclOff)
constexpr uint32_t kDnAccCol = 0; // 4 x npad columns
constexpr uint32_t kDnSfaCol = kGroupCap * 4;                         // 128
constexpr uint32_t kDnSfbCol = kDnSfaCol + kSlotsB * moe::kTcSfaBank; // 320
static_assert(kDnImgSmemOff + uint32_t(arena::kDnImgBytes) <= moe::kBigOff + moe::kBigBytes &&
                  kDnImgSmemOff % 128u == 0u,
              "the Down image buffer fits the big region");
// The second Down image buffer (routed NVFP4 Down units alternate buffers: unit u of the CTA uses
// buffer u & 1, so the next unit's image is copied while this unit's MMAs read the other one):
// kDnImgSmemOff1 (top of the file), right behind the routed GU fold, in the fold region, just
// below ring B.
static_assert(kDnImgSmemOff1 % 128u == 0u &&
                  kDnImgSmemOff1 >= kDnImgSmemOff + uint32_t(arena::kDnImgBytes) &&
                  kDnImgSmemOff1 + uint32_t(arena::kDnImgBytes) <= kRingBOff,
              "the second Down image buffer: 128-B aligned, past buffer 0, below ring B");
// Locks the CTA's first routed Down unit's buffer choice (down_unit_producer: buffer 1 is copied
// without gudone): buffer 1 lies past the routed GU fold and the ring-B B slots, the only
// big-region data of the consumers' final GU flush; its other GU-phase users (the shared GU
// units' scale staging and fold) end before the producer's send() of the unit returns.
static_assert(kDnImgSmemOff1 >= kGuFoldOff + 256u * (kGroupCap + 1u) * 4u &&
                  kDnImgSmemOff1 >= kBRingOff + kSlotsB * kBSlotBytes,
              "Down image buffer 1 is disjoint from the routed GU fold and the GU B ring");
static_assert(kDnSfbCol + 2u * (kRoutedF / 64) <= moe::kTcCols, "Down TMEM");
__shared__ float gb_alpha2;
// Releases of a finished Down task deferred past its closing barriers: the routed unit's tokens
// (list positions list0 .. list0 + n - 1: one piece each on down_tok_word) and / or a shared unit's
// block word (blk >= 0). Every store they publish (the unit's partial / sh_partial rows) precedes
// the unit's closing consumer barrier and done_task's.
// A shared Down unit of the NVFP4 instance covers kShdPages 64-row pages (shdown_tc_unit_*): its
// block-word release counts kShdPages pages (FIN's target stays kShDownUnitsPerBlock pages).
constexpr int kShdPages = 2;
struct DnRel {
  uint32_t list0;
  int n;   // routed tokens to release (0: none)
  int blk; // shared block word to release (-1: none)
};
// Thread t (0 <= t of the issuing range): t < n releases token t's piece; t == 32 the block word
// (another warp).
__device__ __forceinline__ void dn_rel_issue(uint8_t *arena, const uint8_t *smem, const DnRel &rel,
                                             int t) {
  if (t < rel.n) {
    const int ent = reinterpret_cast<const uint16_t *>(smem + kTabListOff)[rel.list0 + uint32_t(t)];
    red_release_gpu_add(down_tok_word(arena, ent >> 2), 1u);
  }
  if (t == 32 && rel.blk >= 0)
    red_release_gpu_add(sh_blk_word(arena, rel.blk), uint32_t(kShdPages));
}

__device__ __forceinline__ void
down_unit_producer(Producer &prod, const Args &a, const Group &g, int gid, int sib, int first,
                   int nitems, uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                   uint32_t bfull_bar_s, uint8_t *arena, uint32_t img_s, uint32_t img_bar_s,
                   uint32_t gudone_bar_s, bool &gudone_seen, uint32_t &next, bool need_gudone,
                   uint32_t gu_wait_s, uint32_t gu_wait_par) {
  static_assert(
      kDownItem4Bytes % 16u == 0u && kDownItem4Bytes <= kSlotBytesB,
      "one bulk copy per Down item: codes and A scales, contiguous in the item and the slot");
  const uint8_t *cursor = a.down_pages + size_t(g.e) * kDownExpert4Bytes +
                          (size_t(sib) * kDownItems4PerSlab + size_t(first)) * kDownItem4Bytes;
  const uint32_t item0 = prod.item;
  uint32_t *const gdw = group_done_word(arena, gid);
  // Consumed after item 2 at the earliest: two item issues (each behind a slot release) cover the
  // load's L2 round trip, so the producer does not stall on it with free slots ahead.
  uint32_t gd = ld_relaxed_gpu(gdw);
  bool img_issued = false;
#pragma unroll 1
  for (int i = 0; i < nitems; ++i) {
    if (i == nitems - kClaimAhead)
      next = claim(arena, kCntDownTicket);
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % kSlotsB, use = item / kSlotsB;
    const uint32_t dst = prod.ring.ring_s + slot * kSlotBytesB;
    // Slot reuse: the previous occupant's sfa (warps 4..7: its scale panels) and mma (its MMAs)
    // releases, both before the item's single copy (codes, then its A scales: contiguous in the
    // item and in the slot) on full. A Down item has no B page and arrives on neither gsfull nor
    // bfull: no ring-B reader waits gsfull, and no Down-phase reader waits bfull (the routed Down
    // consumers wait full / sfa only; the GU phase's bfull phases were all consumed before).
    // mma only -- every ring-B issuer waits its item's sfa before the MMAs it commits, so the
    // previous use's mma phase covers its sfa phase, and a routed Down item's own sfa phase may
    // complete before this wait (its warps 4..7 arrive ahead of the copy), which a parity wait on
    // the previous sfa phase would alias.
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kDownItem4Bytes);
    bulk_g2s_hint(dst, cursor, kDownItem4Bytes, prod.ring.full_s + slot * 8u, prod.policy);
    cursor += kDownItem4Bytes;
    // Buffer 0 (need_gudone) may also go early once gudone's phase is observed (mbar_test),
    // not only after the forced wait at item kSlotsB - 1 set gudone_seen.
    if (!img_issued && i >= 2 && need_gudone && !gudone_seen && mbar_test(gudone_bar_s, 0u))
      gudone_seen = true;
    if (!img_issued && i >= 2 && i <= int(kSlotsB) - 1 &&
        (i == int(kSlotsB) - 1 ||
         ((gudone_seen || !need_gudone) && static_cast<int32_t>(gd - kGroupImgTarget) >= 0 &&
          (gu_wait_s == 0u || mbar_test(gu_wait_s, gu_wait_par))))) {
      if (need_gudone && !gudone_seen) {
        mbar_wait(gudone_bar_s, 0u);
        gudone_seen = true;
      }
      // Buffer 1 at the CTA's first routed Down unit: the GU phase's last task released (tfree,
      // see the caller), so every shared GU unit's staging / fold access is complete and fenced.
      if (gu_wait_s != 0u)
        mbar_wait(gu_wait_s, gu_wait_par);
      while (static_cast<int32_t>(gd - kGroupImgTarget) < 0) {
        __nanosleep(8);
        gd = ld_relaxed_gpu(gdw);
      }
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_arrive_expect_tx(img_bar_s, dn_img_bytes(g.npad));
      bulk_g2s_hint(img_s, arena + arena::dn_img_off(gid), dn_img_bytes(g.npad), img_bar_s,
                    prod.policy); // the image's dn_img_bytes, evict_first
      img_issued = true;
    }
  }
  prod.item += uint32_t(nitems);
}
// down_spread_page(g, rank, k) = g + 4 ((k + rot) mod 28), rot = dn_spread_rot(g, rank): derived
// once per routed Down unit, one compare per drain.
constexpr int kDnSpreadPages = kDownPagesPerExpert / 4; // 28
__host__ __device__ constexpr int dn_spread_rot(int g, int rank) {
  return (down_spread_page(g, rank, 0) - g) / 4;
}
__host__ __device__ constexpr int dn_spread_page(int g, int k, int rot) {
  return g + 4 * (k + rot < kDnSpreadPages ? k + rot : k + rot - kDnSpreadPages);
}
constexpr bool dn_spread_rot_identity() {
  for (int g = 0; g < 4; ++g)
    for (int r = 0; r < kWorld; ++r)
      for (int k = 0; k < kDnSpreadPages; ++k)
        if (dn_spread_page(g, k, dn_spread_rot(g, r)) != down_spread_page(g, r, k) ||
            dn_spread_rot(g, r) < 0 || dn_spread_rot(g, r) >= kDnSpreadPages)
          return false;
  return true;
}
static_assert(dn_spread_rot_identity(), "the sibling page order is a rotation (every g, rank, k)");
constexpr int kDnPreTok = 4;
struct DnTok {
  uint32_t off[kDnPreTok];
};
static_assert(arena::kShPartial < (size_t(1) << 32), "partial offsets fit 32 bits");
__device__ __forceinline__ void down_unit_epilogue(uint8_t *arena, const Args &a, const Group &g,
                                                   int sib, int rot, uint8_t *smem, uint32_t tmem,
                                                   int p, int warp, int lane, const DnTok &pt) {
  const int q = warp & 3;
  const int spread = dn_spread_page(sib, 2 * p + (q >> 1), rot);
  const int row = spread * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float alpha2 = gb_alpha2;
  const uint32_t acc =
      tmem + (uint32_t(q * 32) << 16) + kDnAccCol + uint32_t(g.npad) * uint32_t(p & 3);
  const uint64_t pol = l2_evict_last(); // kept until FIN's read + discard (st_f32_hint)
#pragma unroll 1
  for (int c = 0; c < g.npad; c += 8) {
    float v[8];
    tc_ld8(acc + uint32_t(c), v);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const int j = c + m;
      if (j >= g.n)
        break;
      uint32_t off;
      float s;
      if (m < kDnPreTok && c == 0) {
        off = pt.off[m];
        s = alpha2;
      } else {
        const int ent = list[g.list0 + j];
        off = uint32_t(arena::partial_off(ent >> 2, ent & 3));
        s = alpha2;
      }
      st_f32_hint(reinterpret_cast<float *>(arena + off) + row, __fmul_rn(__fadd_rn(0.f, v[m]), s),
                  pol);
    }
  }
}
// The routed Down consumers' drain lag (warps 4..7 drain item i - kDnDrainLag after item i's sfa
// arrival): three items (their run-ahead of the issuer, kDnDrainLag + 1 items, stays below the
// ring: kDnDrainLag + 2 < kSlotsB).
constexpr int kDnDrainLag = 3;
static_assert(kDnDrainLag >= 1 && kDnDrainLag < int(kSlotsB) && 1 + kDnDrainLag < 8 &&
                  kDown4Items / 2 > kDnDrainLag,
              "drain lag: below the ring (mbarrier phases), pair p drained before pair p + 4's "
              "first sfa arrival");
// The unit's items: nitems items of the sibling from item `first` (even: whole page pairs); item
// first + i is K half (first + i) % 2 of pair (first + i) / 2, whose accumulator (column block pair
// & 3) and drain rows are the pair's, so a half unit runs exactly the MMAs and drains of its pairs
// in the whole unit.
__device__ __forceinline__ void
down_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, const Group &g, int sib,
                   int first, int nitems, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                   uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                   uint32_t bfull_bar_s, uint32_t img_bar0_s, uint32_t img_bar1_s, uint32_t img_use,
                   const DnRel &rel, const GuPend *defer, uint32_t epoch, uint32_t gudone_bar_s,
                   int sh_nblk, uint32_t &sh_acq_mask) {
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  // The unit's image buffer (unit img_use of the CTA: buffer (img_use + 1) & 1) and its phase:
  // buffer 0 on gb_dnimg_bar (phase j = its j-th image), buffer 1 on the gamma barrier (phase 1 +
  // j; phase 0 was the gamma copy).
  const bool b1 = (img_use & 1u) == 0u; // unit img_use: buffer (img_use + 1) & 1
  const uint32_t img_bar_s = b1 ? img_bar1_s : img_bar0_s;
  const uint32_t img_par = ((img_use >> 1) + (b1 ? 1u : 0u)) & 1u;
  const uint32_t img_off = b1 ? kDnImgSmemOff1 : kDnImgSmemOff;
  // Warps 4..7: item i's sfa arrival after their earlier drains (pair p - 4's block is free).
  // The issuer waits full itself (the slot's only reader: it copies the SFA panels too);
  // run-ahead <= kDnDrainLag + 1.
  const auto stage_sfa = [&](int i) {
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % kSlotsB;
    tc_fence_before(); // the warps' earlier drains (tcgen05.ld) precede the issuer's MMAs
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sfa_bar_s + slot * 8u);
  };
  if (warp >= 4)
    stage_sfa(0);
  // The GU phase's deferred epilogue (defer: SwiGLU + group arrival of the folded last GU unit,
  // then gudone) runs on warps 1..3 FIRST, before and independent of this unit's image: the
  // group arrival may be the one that releases this unit's (or another CTA's first unit's) group
  // image, which the producer's copy waits for, so it must not wait behind the image barrier.
  // Warps 0 and 4..7 meanwhile wait the image and stage, and meet on kDnStageBarId instead of the
  // consumer barrier (warps 1..3 join again at the unit's closing barrier).
  const bool dfr = defer != nullptr;
  const bool dfr_warp = dfr && warp >= 1 && warp < 4;
  if (dfr_warp)
    gu_pend_finish(
        *defer, arena, epoch, smem, tid - 32, 3 * 32, [] { named_sync(kGuEpiBarId, 3 * 32); },
        gudone_bar_s);
  if (!dfr_warp)
    mbar_wait(img_bar_s, img_par);
  if (tid == 0)
    gb_alpha2 = __ldg(a.alpha2 + g.e);
  if (warp >= 4) {
    // SFB: lane j's 10 scale words (40 B) in every lane quarter.
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    const uint8_t *scales = smem + img_off + dn_img_scl_rel(g.npad) + lane * 40;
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
  if (!dfr)
    consumer_sync();
  else if (!dfr_warp)
    named_sync(kDnStageBarId, kDnStageBarThreads); // warps 0, 4..7 (warps 1..3: the epilogue)
  tc_fence_after();
  if (warp == 0) {
    // The MMA issuer: warp 0 runs the item loop warp-uniformly, one elected lane issues the item's
    // MMAs and commit (each exactly once).
    const uint32_t h_s = smem_u32(smem + img_off);
    const uint32_t lbo_b = uint32_t(g.npad) * 16u;
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      const int pair = (first + i) / kDownKPages, h = (first + i) % kDownKPages;
      const uint32_t item = item0 + uint32_t(i);
      const uint32_t slot = item % kSlotsB, ph = (item / kSlotsB) & 1u;
      const uint32_t page = cons.ring.ring_s + slot * kSlotBytesB;
      const uint32_t sfa = tmem + kDnSfaCol + 32u * slot;
      const uint32_t acc = tmem + kDnAccCol + uint32_t(g.npad) * uint32_t(pair & 3);
      // full (the issuer's own wait, the slot's only reader); sfa: warps 4..7's earlier
      // drains (pair - 4's block is free). The elected lane copies the five SFA
      // panels into the slot's bank (lane l of every quarter = panel bytes 16 l .. 16 l + 15),
      // pipelined before its MMAs; the bank's last reader, the MMA of item - kSlotsB, retired
      // before the producer's copy. As in the GU issuer, the elected lane (the same one every
      // item, the warp being converged) builds the item's descriptors before its full / sfa waits;
      // only the tensor ops follow them.
      if (elect_one_sync()) {
        static_assert(kTcSfBlockBytes == 512u && kDownItem4ScaleOff % 16u == 0u &&
                          kSlotBytesB % 16u == 0u && kDownTcGroups * 4 <= 32,
                      "32 rows x 16 B per SFA panel, 16-B aligned, in the slot's bank");
        uint64_t cd[kDownTcGroups], ad[kDownTcGroups], bd[kDownTcGroups];
#pragma unroll
        for (int grp = 0; grp < kDownTcGroups; ++grp) {
          const int k = kDownTcGroups * h + grp; // K64 group of the slice
          cd[grp] =
              tc_desc(page + kDownItem4ScaleOff + kTcSfBlockBytes * uint32_t(grp), 128u, 128u);
          ad[grp] = tc_desc(page + 256u * uint32_t(grp), 128u, kDownTcSbo);
          // B: K32 columns 2 k, 2 k + 1 of the h codes.
          bd[grp] = tc_desc(h_s + 2u * uint32_t(k) * lbo_b, lbo_b, 128u);
        }
        mbar_wait(cons.ring.full_s + slot * 8u, ph);
        mbar_wait(sfa_bar_s + slot * 8u, ph);
        tc_fence_after();
#pragma unroll
        for (int grp = 0; grp < kDownTcGroups; ++grp)
          tc_cp_sfa(sfa + 4u * uint32_t(grp), cd[grp]);
#pragma unroll
        for (int grp = 0; grp < kDownTcGroups; ++grp) {
          const int k = kDownTcGroups * h + grp; // K64 group of the slice
          tc_mma_nvf4_n(acc, ad[grp], bd[grp], idesc, sfa + 4u * uint32_t(grp),
                        tmem + kDnSfbCol + 2u * uint32_t(k), uint32_t(k != 0));
        }
        tc_commit(mma_bar_s + slot * 8u);
      }
      __syncwarp();
    }
  } else if (warp >= 4) {
    int done = 0;
    const int rot = dn_spread_rot(sib, a.rank); // the unit's page rotation (one per unit)
    DnTok pt;                                   // group state is visible after the opening barrier
    {
      const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
#pragma unroll
      for (int m = 0; m < kDnPreTok; ++m) {
        const int ent = m < g.n ? int(list[g.list0 + uint32_t(m)]) : 0;
        pt.off[m] = uint32_t(arena::partial_off(ent >> 2, ent & 3));
      }
    }
    // Only a pair's second item (its drain) waits its mma barrier (a commit covers every earlier
    // MMA); units start on even items and kSlotsB is even: a slot keeps one item kind, each waited
    // slot is waited at every use in order.
    static_assert((kDown4Items / 2) % kDownKPages == 0 && int(kSlotsB) % kDownKPages == 0,
                  "units start on a pair, a slot keeps its item kind within a unit");
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      if (i != 0)
        stage_sfa(i); // item 0's sfa arrived at the unit start
      // Drain item i - kDnDrainLag (a pair's accumulator after its second item), one item per step:
      // the MMAs of items i - kDnDrainLag + 1 .. i stay in flight while it drains, instead of
      // waiting the MMA of item i - 1 before staging item i + 1. The accumulator ring of four keeps
      // pair p's drain (step 2 p + 1 + kDnDrainLag <= 2 p + 4) ahead of the sfa arrival of pair p +
      // 4's first item (step 2 p + 8), whose MMA overwrites the block; the drained item d's mma
      // barrier next completes for item d + kSlotsB, whose sfa these warps arrive only at step d +
      // kSlotsB > d + kDnDrainLag, so the parity wait never sees a later phase.
      if (i >= kDnDrainLag) {
        if ((first + done) % kDownKPages == kDownKPages - 1) {
          const uint32_t ditem = item0 + uint32_t(done);
          mbar_wait(mma_bar_s + (ditem % kSlotsB) * 8u, (ditem / kSlotsB) & 1u);
          tc_fence_after();
          down_unit_epilogue(arena, a, g, sib, rot, smem, tmem, (first + done) / kDownKPages, warp,
                             lane, pt);
        }
        ++done;
      }
    }
    for (; done < nitems; ++done) {
      if ((first + done) % kDownKPages == kDownKPages - 1) {
        const uint32_t ditem = item0 + uint32_t(done);
        mbar_wait(mma_bar_s + (ditem % kSlotsB) * 8u, (ditem / kSlotsB) & 1u);
        tc_fence_after();
        down_unit_epilogue(arena, a, g, sib, rot, smem, tmem, (first + done) / kDownKPages, warp,
                           lane, pt);
      }
    }
  } else if (warp >= 1) {
    // Warps 1..3 (idle in this unit; in the CTA's first routed Down unit they ran the GU phase's
    // deferred epilogue above): the previous task's deferred releases (dn_rel_issue; its stores
    // precede the consumer barriers since), their release fences overlapped with this unit's MMAs.
    dn_rel_issue(arena, smem, rel, tid - 32);
    // The shared Down block images' acquisition ahead of the shared units (no waiting).
    if (tid == kShImgTid && sh_acq_mask != (1u << sh_nblk) - 1u)
      sh_blocks_try_acquire(arena, sh_nblk, sh_acq_mask);
  }
  cons.item += uint32_t(nitems);
  tc_fence_before();
  // The unit's closing barrier. The caller (moeb_body's Down loop) relies on it: every thread read
  // the task word before it, so the task slot is released (tfree) without done_task's barrier.
  consumer_sync();
  // The group's tokens (one Down piece each; FIN's target per token is dn_tok_pieces)
  // are released by the caller: deferred to the next routed Down unit's warps 1..3, or issued
  // before the next shared Down unit / at the phase end.
}

// ---- Shared expert Down: a block's staged image -------------------------------------------------
// The shared Down units stage a 64-token block's MXFP8 image of a_s (arena::sh_q_off(blk)) in the
// big region: its code rows at kShQOff, its scale bytes at kShSclOff (two bulk copies).
constexpr uint32_t kShQOff = moe::kBigOff; // [64][kDownActStride]
constexpr uint32_t kShSclOff =
    kShQOff + uint32_t(kRouterBlock) * moe::kDownActStride; // [20][64] u16
static_assert(kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u <=
                  moe::kBigOff + moe::kBigBytes,
              "shared Down staging fits");
static_assert(kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u <= kDnImgSmemOff,
              "the shared Down staging ends before the routed Down image buffer");
// The block's image of a_s is quantised once per 64-token block into arena::kShQB (the reserved
// shared-Down image region) by the CTA of the block's last shared GU unit (sh_block_arrive,
// sh_block_quant_tc): the codes, then the scale bytes at kDnQmxSclRel, the staging's layout.
constexpr uint32_t kShQDoneTarget =
    uint32_t(kGuTilesPerExpert); // the block word: its shared GU units' arrivals
constexpr uint32_t kShQImgTarget = kShQDoneTarget + 1u; // then the release of its image
static_assert(arena::kDnQmxSclRel == size_t(kRouterBlock) * moe::kDownActStride &&
                  kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  arena::sh_q_off(1) - arena::sh_q_off(0) == arena::kDnQmxBytes &&
                  arena::kShQB % 16 == 0 && arena::kDnQmxBytes % 16 == 0 &&
                  (8u * moe::kDownActStride) % 16u == 0,
              "the block image is the shared Down staging layout, bulk-copyable");
// After a shared GU unit of block blk (its a_s stores precede the unit consumer's closing
// barrier): one acq_rel arrival on the block word (kCntShQ, reserved for this, reset at
// exit); the arrival returning kShQDoneTarget - 1 (the block's last unit; the RMW chain's release
// sequence orders every unit's a_s stores before it) quantises the block's image and releases it
// (kShQImgTarget). All consumer threads.
__device__ __forceinline__ void sh_block_quant_tc(const Args &a, uint8_t *arena, int blk, int tid);
// The image is the tcgen05 layout (sh_block_quant_tc, read by shdown_tc_unit_consumer; tc: true at
// every call). add: the arriving unit's GU tiles of the block (kShgTiles for a shared GU tc unit).
__device__ __forceinline__ void sh_block_arrive(const Args &a, uint8_t *arena, int blk, int tid,
                                                bool tc, uint32_t add = 1u) {
  if (tid == 0)
    gb_lastarr = atom_add_acq_rel_gpu(sh_q_word(arena, blk), add);
  consumer_sync();
  if (gb_lastarr != kShQDoneTarget - add)
    return;
  sh_block_quant_tc(a, arena, blk, tid);
  consumer_sync();
  if (tid == 0)
    red_release_gpu_add(sh_q_word(arena, blk), 1u);
  // Block 0's completing arrival follows every shared GU unit's
  // arrival on block 0 (acq_rel RMW chain, the barrier above), each made after its unit's closing
  // barrier, behind which all of its staging copies of NORM's xq tc rows (xq_pitched_off(0), 7168 N
  // B) and their scale bytes (kXqScales, 224 N B) completed: those are their only readers in this
  // instance, so the call's xq rows are dead (rewritten by the next call's NORM before any read).
  // Whole lines of the N-token layout only (N % 8 == 0).
  if (blk == 0) {
    const int n = m3batch::seg::ThisRange::n(a.tokens);
    const uint8_t *xq = arena + arena::xq_pitched_off(0);
    const uint8_t *xs = arena + m3moe::arena::kXqScales;
    const int xq_lines = n * (7168 / 128), xs_lines = n * 224 / 128;
    for (int i = tid; i < xq_lines + xs_lines; i += kConsumerThreads)
      l2_discard(i < xq_lines ? xq + size_t(i) * 128u : xs + size_t(i - xq_lines) * 128u);
  }
}
static_assert(arena::xq_pitched_off(0) % 128u == 0u && m3moe::arena::kXqScales % 128u == 0u &&
                  (8 * 224) % 128 == 0 && 7168 % 128 == 0,
              "the xq tc rows and scale bytes of N % 8 == 0 tokens are whole L2 lines");
// The shared Down block images are copied by thread kShImgTid, which acquires each block's release
// (block word >= kShQImgTarget, fence.acquire.gpu, then fence.proxy.async.global: the image was
// written with generic stores and is read by its bulk copies) once per call: acq_mask bit b = block
// b acquired by this thread (a block's image is written once per call, before its release). The
// acquisition is made early, without waiting, by warps 1..3 of a routed Down unit
// (sh_blocks_try_acquire), or at the latest by the first shared Down unit of the block.
__device__ __forceinline__ void sh_blocks_try_acquire(uint8_t *arena, int nblk,
                                                      uint32_t &acq_mask) {
  uint32_t ready = 0u;
#pragma unroll 1
  for (int b = 0; b < nblk; ++b)
    if (!((acq_mask >> b) & 1u) &&
        static_cast<int32_t>(ld_relaxed_gpu(sh_q_word(arena, b)) - kShQImgTarget) >= 0)
      ready |= 1u << b;
  if (ready != 0u) {
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    acq_mask |= ready;
  }
}

// ---- Shared expert Down on tcgen05 (NVFP4 instance), unit = (page pair, 64-token block) -------
// Unit (128-row page pair pp, 64-token block): D[128 rows x npad tokens] = A[128 x K640] x B[npad x
// K640]^T by tcgen05.mma.kind::mxf8f6f4 (E4M3 x E4M3, UE8M0 block32 scales applied by the tensor
// core, five TMEM accumulator chains of four K32 steps added in FP32 at the drain, kShdChains):
// A = the pair's two 64-row pages (rows 128 pp .. + 127 of the rank's 7168: page 2 pp + j is A rows
// 64 j .. 64 j + 63), four ring-B items (page j, K half h: item item0 + 2 j + h), moved from the
// packer's mma.sync fragment format into TMEM by the consumer warps (lds of a 16-B fragment chunk,
// tcgen05.st.16x256b of the same four words: thread t of the warp holds rows t / 4 and t / 4 + 8 of
// its 16-row tile at the K quads t % 4 and 4 + t % 4 of the K32 group, which the 16x256b shape
// stores at columns 2 (t % 4) and 2 (t % 4) + 1 of lanes t / 4 and t / 4 + 8: within each K32
// group the TMEM columns hold the K quads in the order kSigma = 0 4 1 5 2 6 3 7). B = the block's
// a_s image quantised to MXFP8 per (token, K32 group) by sh_block_quant_tc in the canonical no-
// swizzle K-major layout of the descriptor ([K16 chunk 40][8-token group n / 8][token 8][16 B],
// the same kSigma quad order inside each K32 group), its UE8M0 scale bytes [token][20] at
// kDnQmxSclRel; one bulk copy each into the staging rows (kShQOff / kShSclOff). The scale factors:
// SFA (rows) and SFB (tokens) in TMEM as 4-column sets of four K32 groups (byte b of a word = group
// 4 s + b, selected by the MMA's scale-factor ids s % 4), column c / lane l = row (token) 32 c + l,
// written in every lane quarter. The four page slots return right after their reads (the MMAs read
// TMEM and the staging rows only): sfa by warps 4..7, mma by tid 0 for items 0..2, and the
// tcgen05.commit of the unit's MMAs completes item 3's mma phase, which every thread waits before
// draining the chains' sums into the shared partial rows [tok][kH] (FP32).
constexpr uint32_t kShdItems = uint32_t(kShdPages * kDownKPages);                 // 4 ring-B items
constexpr uint32_t kShdUnitsPerBlock = uint32_t(kDownPagesPerExpert / kShdPages); // 56
constexpr int kShdGroups = kRoutedF / 32;                                         // 20 K32 groups
constexpr uint32_t kShdACol = 0; // A: 20 groups x 8 columns
// The NVFP4 shared Down's precision layout: its 20 K32 steps accumulate in kShdChains TMEM
// accumulators of 4 steps (step s into chain s / 4, columns kShdChainCol + 64 j), added in FP32 in
// chain order at the drain (a long FP8 accumulator chain loses precision against per-K32 FP32
// sums); SFA / SFB sets beyond them (SFB: two columns per set, npad <= 64).
constexpr int kShdChains = 5;
constexpr uint32_t kShdChainCol = 160;
constexpr uint32_t kShdCSfaCol = kShdChainCol + 64u * uint32_t(kShdChains); // 480
constexpr uint32_t kShdCSfbCol = kShdCSfaCol + 20u;                         // 500
static_assert(kShdUnitsPerBlock * uint32_t(kShdPages) == uint32_t(kShDownUnitsPerBlock) &&
                  kShdItems <= kSlotsB && kDownPageBytes <= kSlotBytesB &&
                  kDownRowsPerPage * kShdPages == 128 && kDownPageTiles == 4 &&
                  kDownPageGroups * kDownKPages == kShdGroups && kShdGroups % 4 == 0,
              "a shared Down tc unit: M = 128 rows of two pages, four ring-B items, 20 K32 groups");
static_assert(kShdGroups % kShdChains == 0 &&
                  kShdACol + 8u * uint32_t(kShdGroups) <= kShdChainCol &&
                  kShdCSfaCol + 4u * uint32_t(kShdGroups / 4) <= kShdCSfbCol &&
                  kShdCSfbCol + 2u * uint32_t(kShdGroups / 4) <= moe::kTcCols && kRouterBlock <= 64,
              "shared Down tc TMEM columns: A, five 64-column chains, SFA, two-column SFB sets");
static_assert(uint32_t(kRouterBlock) * uint32_t(kRoutedF) <= uint32_t(arena::kDnQmxSclRel) &&
                  arena::kDnQmxSclRel + size_t(kRouterBlock) * kShdGroups <= arena::kDnQmxBytes &&
                  (kShdGroups * 8) % 16 == 0,
              "the tc block image (B rows, then the scale bytes) fits the block's image region");
// The fragment chunk's four words (w0 = row g8 quad tig, w1 = row g8 + 8 quad tig, w2 = row g8 quad
// 4 + tig, w3 = row g8 + 8 quad 4 + tig) -> lanes g8 / g8 + 8, columns 2 tig / 2 tig + 1.
__device__ __forceinline__ void tc_st_frag16(uint32_t taddr, const uint4 &f) {
  asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr), "r"(f.x),
               "r"(f.z), "r"(f.y), "r"(f.w)
               : "memory");
}
// Instruction descriptor, kind::mxf8f6f4: A = B = E4M3 (types 0), K-major, N = npad (bits 17..22:
// N / 8), UE8M0 scales (bit 23), M = 128 (bits 27..28: M / 128), SFB id bits 4..5, SFA id
// bits 29..30.
__device__ __forceinline__ uint32_t idesc_mxf8(int npad, uint32_t sf_id) {
  return (sf_id << 4) | (uint32_t(npad >> 3) << 17) | (1u << 23) | (1u << 27) | (sf_id << 29);
}
// One K32 step with A from TMEM: D[128 x N] (+)= A[128 x 32] x B[N x 32]^T, block32 scales.
__device__ __forceinline__ void tc_mma_mxf8_ta(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc,
                                               uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{ .reg .pred acc; setp.ne.b32 acc, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 "
               "[%0], [%1], %2, %3, [%4], [%5], acc; }" ::"r"(d),
               "r"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
// Byte offset of (token k, K16 chunk kc) in the tc block image of n tokens (n % 8 == 0).
__device__ __forceinline__ uint32_t shd_img_off(int k, int kc, int n) {
  return uint32_t(kc) * uint32_t(16 * n) + uint32_t(k >> 3) * 128u + uint32_t(k & 7) * 16u;
}
// The block's tc image (sh_block_arrive's last arrival): token k, group q, half lane pair (i & 1):
// the 16 a_s values of the half quantised as the token-parallel layer's qmx_group32_bf16_pair does
// (the pair's amax, the same exponent, payload bytes and scale), then exchanged within the lane
// pair so that lane half 0 stores K16 chunk 2 q (quads 0 4 1 5) and lane half 1 chunk 2 q + 1
// (quads 2 6 3 7).
__device__ __forceinline__ void sh_block_quant_tc(const Args &a, uint8_t *arena, int blk, int tid) {
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  uint8_t *img = arena + arena::sh_q_off(blk);
  constexpr int kLanesPerTok = 2 * kShdGroups; // 40
  const int total = n * kLanesPerTok;          // a multiple of 320: whole warps
#pragma unroll 1
  for (int i = tid; i < total; i += kConsumerThreads) {
    const int k = i / kLanesPerTok, q = (i % kLanesPerTok) >> 1, half = i & 1;
    const uint4 *src = reinterpret_cast<const uint4 *>(arena + m3moe::arena::kAct +
                                                       (size_t(t0 + k) * kSharedF + q * 32) * 2);
    const uint4 v0 = __ldcg(src + 2 * half), v1 = __ldcg(src + 2 * half + 1);
    float f[16];
    float amax = 0.f;
    const uint32_t xw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      f[2 * j] = bf16_lo(xw[j]);
      f[2 * j + 1] = bf16_hi(xw[j]);
      amax = fmaxf(amax, fmaxf(fabsf(f[2 * j]), fabsf(f[2 * j + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const int e = mx_exponent_bf16_value(amax);
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * j], mul), __fmul_rn(f[4 * j + 1], mul));
      const uint32_t p23 =
          e4m3x2_from_f32(__fmul_rn(f[4 * j + 2], mul), __fmul_rn(f[4 * j + 3], mul));
      w[j] = (p01 | (p23 << 16)) & mask;
    }
    // half 0 holds quads 0..3, half 1 quads 4..7 of the group: half 0 sends quads 2, 3 and
    // receives 4, 5; half 1 sends 4, 5 and receives 2, 3.
    const uint32_t s0 = half ? w[0] : w[2], s1 = half ? w[1] : w[3];
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 1);
    const uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    const uint4 out = half ? make_uint4(r0, w[2], r1, w[3]) : make_uint4(w[0], r0, w[1], r1);
    *reinterpret_cast<uint4 *>(img + shd_img_off(k, 2 * q + half, n)) = out;
    if (half == 0)
      img[arena::kDnQmxSclRel + size_t(k) * kShdGroups + q] = uint8_t(mx_scale_byte(e));
  }
}
// Producer: the pair's four half pages (page 2 pp + j, K half h) on ring-B items item0 + 2 j + h,
// each behind its slot's previous use (sfa, then mma).
__device__ __forceinline__ void shdown_tc_unit_producer(Producer &prod, const Args &a, int pp,
                                                        uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                        uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
  const uint8_t *base =
      a.sh_down_pages + size_t(pp) * kShdPages * kDownKPages * size_t(kDownPageBytes);
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (uint32_t p = 0; p < kShdItems; ++p) {
    const uint32_t item = item0 + p;
    const uint32_t slot = item % kSlotsB, use = item / kSlotsB;
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u); // before full
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kDownPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kSlotBytesB, base + size_t(p) * kDownPageBytes,
                  kDownPageBytes, prod.ring.full_s + slot * 8u, prod.policy);
  }
  prod.item += kShdItems;
}
// Consumer (all 256 consumer threads; TMEM allocated). Warp w: lane quarter q = w & 3 (A rows 32 q
// .. + 31 = page q >> 1, tiles 2 (q & 1), + 1), K half h = w >> 2 (groups 10 h .. 10 h + 9); the
// scale-factor sets 0..2 by the warps h = 0, sets 3..4 by h = 1 (each in its own lane quarter); the
// drain: D columns of the token tiles c8 with c8 % 2 == h.
__device__ __forceinline__ void
shdown_tc_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, int pp, int blk,
                        uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                        uint32_t mma_bar_s, uint32_t sfa_bar_s, uint32_t img_bar_s,
                        uint32_t &img_use, int &img_blk, uint32_t &acq_mask) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0); // n % 8 == 0
  // The block's image into the staging rows (unless they hold it already: img_blk): B rows (n x
  // 640 B) and the scale bytes (n x 20 B), one copy each.
  const bool reuse = img_blk == blk;
  img_blk = blk;
  if (!reuse && tid == kShImgTid) {
    if (!((acq_mask >> blk) & 1u)) {
      uint32_t *const w = sh_q_word(arena, blk);
      while (static_cast<int32_t>(ld_relaxed_gpu(w) - kShQImgTarget) < 0)
        __nanosleep(16);
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      acq_mask |= 1u << blk;
    }
    const uint8_t *img = arena + arena::sh_q_off(blk);
    const uint32_t bbytes = uint32_t(n) * uint32_t(kRoutedF), sbytes = uint32_t(n * kShdGroups);
    mbar_arrive_expect_tx(img_bar_s, bbytes + sbytes);
    bulk_g2s(smem_u32(smem + kShQOff), img, bbytes, img_bar_s);
    bulk_g2s(smem_u32(smem + kShSclOff), img + arena::kDnQmxSclRel, sbytes, img_bar_s);
  }
  // Every earlier tcgen05 access of these columns (the previous task's MMAs / drains) completed
  // before the previous task's closing barrier.
  tc_fence_after();
  const int q = warp & 3, h = warp >> 2;
  const uint32_t lanes = uint32_t(32 * q) << 16;
  // A: this warp's two tiles of page q >> 1, K half h, from the fragment chunks into TMEM.
  {
    const uint32_t item = item0 + uint32_t(2 * (q >> 1) + h);
    mbar_wait(cons.ring.full_s + (item % kSlotsB) * 8u, (item / kSlotsB) & 1u);
    const uint32_t page = cons.ring.ring_s + (item % kSlotsB) * kSlotBytesB;
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      const int t = 2 * (q & 1) + tt;
      uint4 f[kDownPageGroups];
#pragma unroll
      for (int gl = 0; gl < kDownPageGroups; ++gl)
        f[gl] =
            lds_128(page + uint32_t(t * kDownPageGroups + gl) * kFragBytes + uint32_t(lane) * 16u);
#pragma unroll
      for (int gl = 0; gl < kDownPageGroups; ++gl)
        tc_st_frag16(tmem + lanes + (uint32_t(16 * tt) << 16) + kShdACol +
                         8u * uint32_t(kDownPageGroups * h + gl),
                     f[gl]);
    }
  }
  // SFA: set s (groups 4 s .. 4 s + 3), column c, lane = row 32 c + lane; byte b = the row's scale
  // of group 4 s + b (the page's scale block of (tile, group): byte 2 (r & 7) + (r >> 3)).
  {
    constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups);
#pragma unroll
    for (int j = 0; j < kShdPages; ++j)
#pragma unroll
      for (int hh = 0; hh < kDownKPages; ++hh) {
        const uint32_t item = item0 + uint32_t(2 * j + hh);
        mbar_wait(cons.ring.full_s + (item % kSlotsB) * 8u, (item / kSlotsB) & 1u);
      }
    // Page (j, hh)'s scale block address, computed from j / hh (row-dependent, i.e. per lane): an
    // array of the addresses indexed by them would live in local memory (an L2 round trip per
    // access: no L1 with this carve-out).
    const auto page_s = [&](int j, int hh) {
      const uint32_t item = item0 + uint32_t(2 * j + hh);
      return cons.ring.ring_s + (item % kSlotsB) * kSlotBytesB + kScaleOff;
    };
    const int s_lo = h == 0 ? 0 : 3, s_hi = h == 0 ? 3 : kShdGroups / 4;
#pragma unroll 1
    for (int s = s_lo; s < s_hi; ++s) {
      uint32_t wd[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int row = 32 * c + lane, j = row >> 6, t = (row >> 4) & 3, r = row & 15;
        uint32_t word = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int g = 4 * s + b, hh = g / kDownPageGroups, gl = g % kDownPageGroups;
          const uint32_t sb = lds_u8(page_s(j, hh) + uint32_t(t * kDownPageGroups + gl) * 16u +
                                     uint32_t(2 * (r & 7) + (r >> 3)));
          word |= sb << (8 * b);
        }
        wd[c] = word;
      }
      tc_st4(tmem + lanes + kShdCSfaCol + 4u * uint32_t(s), wd);
    }
  }
  // SFB: set s, column c, lane = token 32 c + lane: the token's four scale bytes of groups 4 s ..
  // 4 s + 3 (one word of the image's [token][20] bytes); zero past n.
  if (!reuse) {
    mbar_wait(img_bar_s, img_use & 1u);
    ++img_use;
  }
  {
    const uint32_t scl_s = smem_u32(smem + kShSclOff);
    const int s_lo = h == 0 ? 0 : 3, s_hi = h == 0 ? 3 : kShdGroups / 4;
#pragma unroll 1
    for (int s = s_lo; s < s_hi; ++s) {
      uint32_t wd[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int tok = 32 * c + lane;
        wd[c] = tok < n ? lds_u32(scl_s + uint32_t(tok * kShdGroups + 4 * s)) : 0u;
      }
      asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};" ::"r"(
                       tmem + lanes + kShdCSfbCol + 2u * uint32_t(s)),
                   "r"(wd[0]), "r"(wd[1])
                   : "memory");
    }
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  tc_fence_before();
  // Every warp's page reads and TMEM stores are done: the four slots return (item 3's mma phase is
  // completed by the MMAs' commit below instead).
  consumer_sync();
#pragma unroll
  for (uint32_t p = 0; p < kShdItems; ++p) {
    const uint32_t slot = (item0 + p) % kSlotsB;
    if (warp >= 4 && lane == 0)
      mbar_arrive(sfa_bar_s + slot * 8u);
    if (tid == 0 && p + 1u < kShdItems)
      mbar_arrive(mma_bar_s + slot * 8u);
  }
  const uint32_t last = item0 + kShdItems - 1u;
  if (tid == 0) {
    tc_fence_after();
    const uint32_t b_s = smem_u32(smem + kShQOff), lbo = uint32_t(16 * n);
#pragma unroll 1
    for (int s = 0; s < kShdGroups; ++s) {
      const uint64_t bd = tc_desc(b_s + 2u * uint32_t(s) * lbo, lbo, 128u);
      constexpr int kSteps = kShdGroups / kShdChains; // 4
      tc_mma_mxf8_ta(tmem + kShdChainCol + 64u * uint32_t(s / kSteps),
                     tmem + kShdACol + 8u * uint32_t(s), bd, idesc_mxf8(n, uint32_t(s & 3)),
                     tmem + kShdCSfaCol + 4u * uint32_t(s >> 2),
                     tmem + kShdCSfbCol + 2u * uint32_t(s >> 2), uint32_t(s % kSteps != 0));
    }
    tc_commit(mma_bar_s + (last % kSlotsB) * 8u);
  }
  mbar_wait(mma_bar_s + (last % kSlotsB) * 8u, (last / kSlotsB) & 1u);
  tc_fence_after();
  // D -> the shared partial rows: row 128 pp + 32 q + lane of tokens t0 + 8 c8 .. + 7.
  {
    const int row = 128 * pp + 32 * q + lane;
    const uint64_t pol = l2_evict_last(); // kept until FIN's read + discard (st_f32_hint)
#pragma unroll 1
    for (int c8 = h; c8 < n / 8; c8 += 2) {
      float v[8], w[kShdChains - 1][8];
      tc_ld8(tmem + lanes + kShdChainCol + 8u * uint32_t(c8), v);
#pragma unroll
      for (int j = 1; j < kShdChains; ++j)
        tc_ld8(tmem + lanes + kShdChainCol + 64u * uint32_t(j) + 8u * uint32_t(c8), w[j - 1]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 1; j < kShdChains; ++j)
          v[i] = __fadd_rn(v[i], w[j - 1][i]);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        st_f32_hint(reinterpret_cast<float *>(arena + arena::sh_partial_off(t0 + 8 * c8 + i)) + row,
                    v[i], pol);
    }
  }
  tc_fence_before();
  cons.item += kShdItems;
}

// ---- Shared expert GU on tcgen05 (NVFP4 instance), unit = octet o of 8 GU tiles x N tokens ----
// D[128 rows x N tokens] = A[128 x K7168] x B[N x K7168]^T by tcgen05.mma.kind::mxf8f6f4 (E4M3
// x E4M3, UE8M0 block32 scales, FP32 accumulation in TMEM) over 16 stages of K448 (14 K32 groups):
// A rows 16 T .. 16 T + 15 = tile 8 o + T (its rows 0..7 gate channels 8 (8 o + T) .. + 7,
// rows 8..15 the same up channels: packer mode 1). Stage s = page s / 4, quarter s % 4 of each
// tile's K1792 page; ring item (s, it) (ring A, 29568 B) holds tiles 4 it .. 4 it + 3: their
// quarter codes [tt][7168] then their quarter scale blocks [tt][224]; consumer warp w (lane quarter
// q = w & 3, h = w >> 2) moves octet tile T = 2 q + h of item q >> 1 into TMEM (tcgen05.st.16x256b
// of the fragment chunks, the kSigma quad order of shdown_tc_unit_consumer) at lanes 16 T;
// warps 4..7 write SFA columns 2 it, 2 it + 1 of their lane quarter from the item's scale blocks. B
// = NORM's xq rows in the canonical K-major layout over all N tokens (norm_token_n, tc: [K16 chunk
// 448] [token group N / 8][8][16 B], kSigma quad order; stage s = bytes [448 N s, 448 N (s + 1))),
// the scale bytes as [stage 16][token N][14]: both bulk-copied per stage by tid 0 into kShgBOff /
// kShgSOff (gb_xq_bar), after the previous stage's MMAs (single buffers: B, A, SFA, SFB). Only
// front-time units run this (every NVFP4 shared GU ticket is a head ticket: static_assert at
// kShgUnits); TMEM is otherwise unused there. Each stage's 14 MMAs run as two chains of 7 into
// their own TMEM accumulators (columns 128 .. and 256 .., from zero at the chain's first group),
// and the 32 chain partials of a (row, token) are added in FP32 in (stage, chain) order in
// registers (promote) -- longer FP8 accumulator chains lose precision against per-K32 FP32 sums.
// Epilogue: gate / up of a channel in lanes r and r + 8 (shuffle), rounded to BF16, SwiGLU, a_s
// BF16 into arena::kAct.
constexpr int kShgTiles = 8;
constexpr uint32_t kShgUnits = uint32_t(kGuTilesPerExpert / kShgTiles); // 10
constexpr int kShgStages = kG / kShgStageGroups;                        // 16
constexpr int kShgItemTiles = 4;
constexpr uint32_t kShgItems = uint32_t(kShgStages * (kShgTiles / kShgItemTiles)); // 32
constexpr uint32_t kShgQCodes = uint32_t(kShgStageGroups) * kFragBytes;            // 7168
constexpr uint32_t kShgQScales = uint32_t(kShgStageGroups) * 16u;                  // 224
constexpr uint32_t kShgItemScaleOff = uint32_t(kShgItemTiles) * kShgQCodes;        // 28672
constexpr uint32_t kShgACol = 0;     // A: 14 groups x 8 columns
constexpr uint32_t kShgDCol = 128;   // D: the stage's two chain accumulators of N <= 128 columns
constexpr uint32_t kShgSfaCol = 384; // SFA: 4 sets x 4 columns
constexpr uint32_t kShgSfbCol = 400; // SFB: 4 sets x 4 columns
constexpr int kShgNMax = m3batch::seg::ThisRange::kNMax;            // the segment's largest N (128)
constexpr uint32_t kShgBOff = moe::kBigOff;                         // B stage rows
constexpr uint32_t kShgSOff = kShgBOff + uint32_t(kShgNMax) * 448u; // stage scale bytes
static_assert(kShgUnits * uint32_t(kShgTiles) == uint32_t(kGuTilesPerExpert) &&
                  kShgStages * kShgStageGroups == kG && kGuPageGroups == 4 * kShgStageGroups &&
                  kShgItemScaleOff + uint32_t(kShgItemTiles) * kShgQScales == kRingSlotBytes &&
                  kGuPageBytes == 4u * (kShgQCodes + kShgQScales),
              "a shared GU tc item: four tiles' quarter pages fill one ring-A slot");
static_assert(kShgACol + 8u * uint32_t(kShgStageGroups) <= kShgDCol &&
                  kShgDCol + 2u * 128u <= kShgSfaCol && kShgSfaCol + 16u <= kShgSfbCol &&
                  kShgSfbCol + 16u <= moe::kTcCols && kShgNMax <= 128 && kShgNMax % 8 == 0,
              "shared GU tc TMEM columns");
static_assert(kShgSOff + uint32_t(kShgNMax) * uint32_t(kShgStageGroups) <= moe::kRingOff &&
                  kShgSOff % 16u == 0u,
              "the B stage rows and stage scales fit the scratch below the ring");
// Every NVFP4 shared GU unit is a front-time unit: kShgUnits <= the head kGuShHead and <= kGrid -
// N for every N of the segment (gu_early_units then returns E = S, so gu_unit_of_ticket's head is
// every shared unit and the GU phase holds none).
static_assert(kShgUnits <= uint32_t(kGrid) / 2u &&
                  kShgUnits <= uint32_t(kGrid - m3batch::seg::ThisRange::kNMax),
              "NVFP4 shared GU units are all front tickets");
template <typename Geo>
__device__ __forceinline__ void shgu_tc_unit_producer(Producer &prod, const Args &a, int oct,
                                                      uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                      uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
  static_assert(Geo::kSlotBytes >= kRingSlotBytes, "a shared GU tc item fills a ring-A slot");
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (uint32_t i = 0; i < kShgItems; ++i) {
    const uint32_t s = i >> 1, it = i & 1u;
    const uint32_t item = item0 + i;
    const uint32_t slot = item % Geo::kSlots, use = item / Geo::kSlots;
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    const uint32_t full = prod.ring.full_s + slot * 8u,
                   dst = prod.ring.ring_s + slot * Geo::kSlotBytes;
    // At the ring's first refill (NORM done, the front's HBM idle) the octet's K pages 1..
    // (items 8 .. 31) are prefetched into L2: their HBM reads leave the routed GU phase.
    if (i == Geo::kSlots) {
#pragma unroll 1
      for (int tt = 0; tt < kShgTiles; ++tt)
#pragma unroll 1
        for (int pg = 1; pg < kGuPages; ++pg)
          l2_prefetch_ef(a.sh_gu_pages +
                             (size_t(kShgTiles * oct + tt) * kGuPages + pg) * kGuPageBytes,
                         kGuPageBytes, prod.policy);
    }
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u); // before full
    mbar_arrive_expect_tx(full, kRingSlotBytes);
#pragma unroll 1
    for (int tt = 0; tt < kShgItemTiles; ++tt) {
      const int tile = kShgTiles * oct + kShgItemTiles * int(it) + tt;
      const uint8_t *page = a.sh_gu_pages + (size_t(tile) * kGuPages + (s >> 2)) * kGuPageBytes;
      bulk_g2s_hint(dst + uint32_t(tt) * kShgQCodes, page + (s & 3u) * kShgQCodes, kShgQCodes, full,
                    prod.policy);
      bulk_g2s_hint(dst + kShgItemScaleOff + uint32_t(tt) * kShgQScales,
                    page + uint32_t(kGuPageGroups) * kFragBytes + (s & 3u) * kShgQScales,
                    kShgQScales, full, prod.policy);
    }
  }
  prod.item += kShgItems;
}
template <typename Geo>
__device__ __forceinline__ void
shgu_tc_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, int oct, uint8_t *smem,
                      int tid, int lane, int warp, uint32_t tmem, uint32_t mma_bar_s,
                      uint32_t sfa_bar_s, uint32_t xq_bar_s, uint32_t &xq_use) {
  const uint32_t item0 = cons.item;
  const int n = m3batch::seg::ThisRange::n(a.tokens); // N % 8 == 0, N <= kShgNMax
  const uint8_t *xq = arena + arena::xq_pitched_off(0);
  const uint8_t *xs = arena + m3moe::arena::kXqScales;
  const uint32_t b_s = smem_u32(smem + kShgBOff), sc_s = smem_u32(smem + kShgSOff);
  const uint32_t bbytes = uint32_t(n) * 448u, sbytes = uint32_t(n * kShgStageGroups);
  // Stage s's B rows and scale bytes (kNormRowsTid: the thread that acquired NORM's rows,
  // kCntNormDone ahead of the front-time units / ahead of TABLE, and fenced them
  // against the async proxy right after; again before its first copy).
  const auto stage_b = [&](int s) {
    mbar_arrive_expect_tx(xq_bar_s, bbytes + sbytes);
    bulk_g2s(b_s, xq + size_t(s) * bbytes, bbytes, xq_bar_s);
    bulk_g2s(sc_s, xs + size_t(s) * sbytes, sbytes, xq_bar_s);
  };
  if (tid == kNormRowsTid) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    stage_b(0);
  }
  tc_fence_after();
  const int q = warp & 3, h = warp >> 2;
  const uint32_t lanes = uint32_t(32 * q) << 16;
  const int T = 2 * q + h; // this warp's octet tile (TMEM lanes 16 T .. 16 T + 15)
  // The (row 32 q + lane, token 8 c8 + i) sums for this warp's token tiles c8 = h + 2 j.
  float acc[kShgNMax / 16][8];
#pragma unroll
  for (int j = 0; j < kShgNMax / 16; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[j][i] = 0.f;
  // A stage's two chain partials (chains 0 / 1, its commit waited) added in (stage, chain) order;
  // retired (wait::ld, fence::before) before the item barriers that precede the next stage's MMAs
  // into the same chain accumulators.
  const auto promote = [&]() {
    const uint32_t d = tmem + lanes + kShgDCol;
#pragma unroll
    for (int j = 0; j < kShgNMax / 16; ++j) {
      const int c8 = h + 2 * j;
      if (c8 < n / 8) {
        float v[8], w[8];
        tc_ld8(d + 8u * uint32_t(c8), v);
        tc_ld8(d + 128u + 8u * uint32_t(c8), w);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[j][i] = __fadd_rn(__fadd_rn(acc[j][i], v[i]), w[i]);
      }
    }
    tc_fence_before();
  };
#pragma unroll 1
  for (int s = 0; s < kShgStages; ++s) {
    if (s > 0) {
      // Stage s - 1's MMAs (their commit on item (s - 1, 1)) read A / SFA / SFB / the B rows and
      // wrote the two chain accumulators.
      const uint32_t prev = item0 + uint32_t(2 * s - 1);
      mbar_wait(mma_bar_s + (prev % Geo::kSlots) * 8u, (prev / Geo::kSlots) & 1u);
      tc_fence_after();
      if (tid == kNormRowsTid)
        stage_b(s);
      promote();
    }
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      const uint32_t item = item0 + uint32_t(2 * s + it);
      const uint32_t slot_s = cons.ring.ring_s + (item % Geo::kSlots) * Geo::kSlotBytes;
      mbar_wait(cons.ring.full_s + (item % Geo::kSlots) * 8u, (item / Geo::kSlots) & 1u);
      if ((q >> 1) == it) {
        const uint32_t src =
            slot_s + uint32_t(T - kShgItemTiles * it) * kShgQCodes + uint32_t(lane) * 16u;
        uint4 f[kShgStageGroups];
#pragma unroll
        for (int g = 0; g < kShgStageGroups; ++g)
          f[g] = lds_128(src + uint32_t(g) * kFragBytes);
#pragma unroll
        for (int g = 0; g < kShgStageGroups; ++g)
          tc_st_frag16(tmem + lanes + (uint32_t(16 * h) << 16) + kShgACol + 8u * uint32_t(g), f[g]);
      }
      if (warp >= 4) {
        // SFA columns c = 2 it, 2 it + 1 of this lane quarter: lane = row 32 c + lane = octet
        // tile 2 c + lane / 16 (item tile tt), row r; set k byte b = group 4 k + b (zero past 13).
        const int r = lane & 15;
        const uint32_t boff = uint32_t(2 * (r & 7) + (r >> 3));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t wd[2];
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const int tt = 2 * cc + (lane >> 4); // item tile of column 2 it + cc
            uint32_t word = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const int g = 4 * k + b;
              if (g < kShgStageGroups)
                word |= lds_u8(slot_s + kShgItemScaleOff + uint32_t(tt) * kShgQScales +
                               uint32_t(g) * 16u + boff)
                        << (8 * b);
            }
            wd[cc] = word;
          }
          asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1,%2};" ::"r"(
                           tmem + lanes + kShgSfaCol + 4u * uint32_t(k) + 2u * uint32_t(it)),
                       "r"(wd[0]), "r"(wd[1])
                       : "memory");
        }
      } else if (it == 1) {
        // SFB of stage s (warps 0..3, own lane quarter): set k, column c, lane = token 32 c + lane.
        mbar_wait(xq_bar_s, xq_use & 1u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t wd[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 32 * c + lane;
            uint32_t word = 0u;
            if (tok < n) {
#pragma unroll
              for (int b = 0; b < 4; ++b) {
                const int g = 4 * k + b;
                if (g < kShgStageGroups)
                  word |= lds_u8(sc_s + uint32_t(tok * kShgStageGroups + g)) << (8 * b);
              }
            }
            wd[c] = word;
          }
          tc_st4(tmem + lanes + kShgSfbCol + 4u * uint32_t(k), wd);
        }
      }
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      tc_fence_before();
      consumer_sync();
      // The item's slot returns: its reads (codes, scales) precede the barrier above. Item (s, 1)'s
      // mma phase is completed by the stage's commit below.
      if (warp >= 4 && lane == 0)
        mbar_arrive(sfa_bar_s + (item % Geo::kSlots) * 8u);
      if (tid == 0 && it == 0)
        mbar_arrive(mma_bar_s + (item % Geo::kSlots) * 8u);
    }
    if (tid == 0) {
      mbar_wait(xq_bar_s, xq_use & 1u); // stage s's B rows (warp 0 waited it already)
      tc_fence_after();
      const uint32_t lbo = uint32_t(16 * n);
#pragma unroll 1
      for (int g = 0; g < kShgStageGroups; ++g) {
        const uint64_t bd = tc_desc(b_s + 2u * uint32_t(g) * lbo, lbo, 128u);
        constexpr int kHalf = kShgStageGroups / 2; // 7: two chains per stage
        tc_mma_mxf8_ta(tmem + kShgDCol + 128u * uint32_t(g / kHalf),
                       tmem + kShgACol + 8u * uint32_t(g), bd, idesc_mxf8(n, uint32_t(g & 3)),
                       tmem + kShgSfaCol + 4u * uint32_t(g >> 2),
                       tmem + kShgSfbCol + 4u * uint32_t(g >> 2), uint32_t(g % kHalf != 0));
      }
      const uint32_t last = item0 + uint32_t(2 * s + 1);
      tc_commit(mma_bar_s + (last % Geo::kSlots) * 8u);
    }
    ++xq_use;
  }
  {
    const uint32_t last = item0 + kShgItems - 1u;
    mbar_wait(mma_bar_s + (last % Geo::kSlots) * 8u, (last / Geo::kSlots) & 1u);
    tc_fence_after();
    promote();
  }
  // Sums -> a_s: lane l of warp w holds row 32 q + l (octet tile 2 q + l / 16, row r = l % 16):
  // gate channel 8 tile + r for r < 8, up of the same channel in lane l + 8. Both lanes of a (gate,
  // up) pair activate: of every token pair (i, i + 1) the gate lane takes token i (its own gate
  // sum, the partner's up sum) and the up lane token i + 1 (its own up sum, the partner's gate
  // sum); one xor-8 exchange per pair carries what each lacks -- the gate lane sends gate(i + 1),
  // the up lane up(i) -- and each lane applies the BF16 rounding and SwiGLU below to its token's
  // (gate, up) pair.
  {
    const int r = lane & 15;
    const bool gate_lane = r < 8;
    const int ch = 8 * (kShgTiles * oct + 2 * q + (lane >> 4)) + (r & 7);
#pragma unroll
    for (int j = 0; j < kShgNMax / 16; ++j) {
      const int c8 = h + 2 * j;
      if (c8 >= n / 8)
        continue;
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const float other = __shfl_xor_sync(0xffffffffu, gate_lane ? acc[j][i + 1] : acc[j][i], 8);
        const float gate = round_bf16(gate_lane ? acc[j][i] : other);
        const float up = round_bf16(gate_lane ? other : acc[j][i + 1]);
        const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
        const float t_u = __fadd_rn(u, 1.0f);
        const float act = __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
        const int tok = 8 * c8 + i + (gate_lane ? 0 : 1);
        reinterpret_cast<uint16_t *>(arena + m3moe::arena::kAct)[size_t(tok) * kSharedF + ch] =
            f32_to_bf16_bits(act);
      }
    }
  }
  tc_fence_before();
  // The a_s stores precede the caller's barrier (sh_block_arrive's) and the unit's closing one.
  consumer_sync();
  cons.item += kShgItems;
}

// ---- the shared Down staging of a block's Qmx image ---------------------------------------------
static_assert(kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u ==
                      kShQOff + uint32_t(arena::kDnQmxBytes) &&
                  uint32_t(moe::kDownActStride) == uint32_t(kMoeActQRowStride),
              "a block's Qmx image is the staging rows and scale words, contiguous");

// ---- tcgen05 helpers of the shared expert's units and the reserved K-split lines ----------------
// tcgen05.ld of 32 consecutive columns (this warp's 32 lanes) at taddr.
__device__ __forceinline__ void tc_ld32(uint32_t taddr, float (&v)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,"
               "%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "[%32];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]),
                 "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]),
                 "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]),
                 "=f"(v[31])
               : "r"(taddr)
               : "memory");
}
static_assert(kCntNormN >= m3moe::arena::kReservedLine0 && kCntNormN < m3moe::arena::kCounterLines,
              "the n-row word lies inside the reserved lines");

// ---- FIN task: token t, owner slices o0 .. o1 - 1 -> this rank's pre-merged RS records ----------
// m[r] = (((p0 w0 + p1 w1) + p2 w2) + p3 w3) + sh (FP32, the selections in order, the shared expert
// last; sh = +0 in a layer without a shared expert) for the rows of the token, as kRsRecPerSlice
// records of three values per owner slice o into owner o's inbox1 slot of this rank. Waits the
// token's down_pieces Down pieces and, with a shared expert, its block's kShDownUnitsPerBlock
// shared Down units (both counters polled together); then tid 0 (its acquire,
// fence.proxy.async.global) bulk-copies the task's rows of the four selections' partials and the
// shared partial into the smem staging at kFinStageOff (gb_fin_bar, waited by every thread). The
// rows are read from the staging in warp windows of 32 records (96 rows of one slice): lane l reads
// rows 96 v + l + 32 k (k < 3) of the five staged rows, computes each row's m with the chain above,
// and lane q assembles record q of the window (rows 3 q .. 3 q + 2: row 3 q + i is value (3 q + i)
// >> 5 of lane (3 q + i) & 31) with shuffles; rows past the slice end are 0, records past
// kRsRecPerSlice are not stored.
constexpr int kFinWinRecs = 32;              // records per warp window
constexpr int kFinWinRows = 3 * kFinWinRecs; // 96 rows
constexpr int kFinSliceWins =
    (kRsRecPerSlice + kFinWinRecs - 1) / kFinWinRecs; // 10 windows per owner slice
static_assert(kFinSliceWins * kFinWinRows >= kOwnerRows && kRsRecPerSlice * 3 >= kOwnerRows &&
                  (kRsRecPerSlice - 1) * 3 < kOwnerRows,
              "a slice's windows cover its rows; its last record holds its last rows");
// FIN's sources in shared memory (idle after the CTA's Down phase: every copy into it completed,
// its generic writers fenced at the Down loop's end; OWNER's scratch follows FIN's
// closing barrier): [5][rows] floats from kFinStageOff = the token's four partial rows and its
// shared partial over the task's owner slices, bulk-copied by tid 0 after its acquire.
constexpr uint32_t kFinStageOff = 0;
static_assert(
    kFinStageOff + 5u * uint32_t(kH) * 4u <= kTableOff && (kOwnerRows * 4) % 16 == 0 &&
        5u * uint32_t(kH) * 4u < (1u << 20),
    "FIN staging below the table; 16-B bulk granules; one barrier phase's transaction bytes");
__shared__ __align__(8) uint64_t gb_fin_bar; // FIN staging copies (one phase per FIN task)
__device__ __forceinline__ void fin_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int o0, int o1, int tid, uint32_t down_pieces,
                                          bool shared, uint8_t *smem, uint32_t fin_par,
                                          uint32_t bar2) {
  const uint32_t sh_units = shared ? uint32_t(kShDownUnitsPerBlock) : 0u;
  // The token's route weights (two epoch-tagged route records, written by ROUTE long before; data
  // and tag in one 16-B record, the tag checked below against this call's epoch) are loaded by
  // every thread before the piece wait, so their round trip overlaps it.
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0, hi0, lo1, hi1;
  ld_rec(rr, lo0, hi0);
  ld_rec(rr + 16, lo1, hi1);
  const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
  const int rows = (o1 - o0) * kOwnerRows, r0 = o0 * kOwnerRows;
  const float *qs = reinterpret_cast<const float *>(smem + kFinStageOff);
  // The task's owners split in two halves [o0, om) and [om, o1); each half's rows of the five
  // staged parts land on their own barrier: gb_fin_bar (one phase per FIN task) and gb_table_bar
  // (count 1; its phase 0 is the TABLE's, completed long before FIN by tid 0's arrival after
  // build_table and waited only by the producer before the GU phase; then one phase per FIN task:
  // FIN task k of the CTA completes phase 1 + k, parity fin_par ^ 1). The windows of the first half
  // are summed and sent while the second half's copies land. The staging layout: part s, row r at
  // qs[s rows + r].
  const uint32_t bar = smem_u32(&gb_fin_bar); // bar2: gb_table_bar's address (the caller's)
  const int om = o0 + (o1 - o0 + 1) / 2;
  if (tid == 0) {
    for (;;) {
      const uint32_t d = ld_relaxed_gpu(down_tok_word(arena, t));
      const uint32_t shw = ld_relaxed_gpu(sh_blk_word(arena, t / kRouterBlock));
      if (static_cast<int32_t>(d - down_pieces) >= 0 && static_cast<int32_t>(shw - sh_units) >= 0)
        break;
      __nanosleep(16);
    }
    // The partials' generic writers (other CTAs' Down drains) are acquired by this thread, which
    // then copies them through the async proxy: fence.proxy.async.global between.
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    const uint32_t bytes = uint32_t(rows) * 4u;
    const uint32_t ra = uint32_t(om - o0) * uint32_t(kOwnerRows) * 4u, rb = bytes - ra;
    const uint32_t q0 = smem_u32(smem + kFinStageOff);
    mbar_arrive_expect_tx(bar, (shared ? 5u : 4u) * ra);
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s)
      bulk_g2s(q0 + uint32_t(s) * bytes, p + s * kH + r0, ra, bar);
    if (shared)
      bulk_g2s(q0 + 4u * bytes, sh + r0, ra, bar);
    // The second half (no bytes when the task has one owner: the phase completes on the arrival).
    mbar_arrive_expect_tx(bar2, (shared ? 5u : 4u) * rb);
    if (rb != 0u) {
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s)
        bulk_g2s(q0 + uint32_t(s) * bytes + ra, p + s * kH + r0 + int(ra / 4u), rb, bar2);
      if (shared)
        bulk_g2s(q0 + 4u * bytes + ra, sh + r0 + int(ra / 4u), rb, bar2);
    }
  }
  // The route weights (the records loaded above; re-polled only if a tag is not this call's epoch).
  float w[4];
  {
    while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
      __nanosleep(8);
      ld_rec(rr, lo0, hi0);
      ld_rec(rr + 16, lo1, hi1);
    }
    w[0] = __uint_as_float(uint32_t(hi0));
    w[1] = __uint_as_float(uint32_t(lo1));
    w[2] = __uint_as_float(uint32_t(lo1 >> 32));
    w[3] = __uint_as_float(uint32_t(hi1));
  }
  mbar_wait(bar, fin_par); // the first half's staged rows (complete_tx: visible to every waiter)
  const uint64_t rs_pol = l2_evict_first(); // the RS records, read once by their OWNER task
  const int lane = tid & 31, warp = tid >> 5;
  const int wins = (o1 - o0) * kFinSliceWins;
  bool second = false; // this warp waited the second half's rows (windows in owner order)
#pragma unroll 1
  for (int v = warp; v < wins; v += kConsumerWarps) {
    const int o = o0 + v / kFinSliceWins, win = v % kFinSliceWins, rbase = win * kFinWinRows;
    if (!second && o >= om) {
      mbar_wait(bar2, fin_par ^ 1u); // gb_table_bar: phase 1 + k (warp-uniform: v is the warp's)
      second = true;
    }
    float m[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      m[k] = 0.f;
      const int row = rbase + 32 * k + lane;
      if (row < kOwnerRows) {
        const int r = (o - o0) * kOwnerRows + row;
        // The per-row sum, ((((p0 w0) + p1 w1) + p2 w2) + p3 w3) + shared (+0 without).
        float routed = __fmul_rn(qs[r], w[0]);
        routed = __fadd_rn(routed, __fmul_rn(qs[rows + r], w[1]));
        routed = __fadd_rn(routed, __fmul_rn(qs[2 * rows + r], w[2]));
        routed = __fadd_rn(routed, __fmul_rn(qs[3 * rows + r], w[3]));
        m[k] = __fadd_rn(routed, shared ? qs[4 * rows + r] : 0.f);
      }
    }
    uint32_t rv[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int q = 3 * lane + i; // row of the window
      const float x0 = __shfl_sync(0xffffffffu, m[0], q & 31),
                  x1 = __shfl_sync(0xffffffffu, m[1], q & 31),
                  x2 = __shfl_sync(0xffffffffu, m[2], q & 31);
      rv[i] = __float_as_uint((q >> 5) == 0 ? x0 : ((q >> 5) == 1 ? x1 : x2));
    }
    const int rec = win * kFinWinRecs + lane;
    if (rec < kRsRecPerSlice)
      st_rec_ef(a.peers[o] + arena::inbox1_off(epoch, a.rank, t, rec), rv[0], rv[1], rv[2], epoch,
                rs_pol);
  }
  consumer_sync();
  // The rows of slices o0 .. o1 - 1 of the token's four Down partials and its shared partial are
  // dead: the owner ranges of a token's FIN tasks are disjoint, so this task is their only reader,
  // and its copies completed before the barrier (their values are in stored records). Slice o of a
  // partial is 28 whole 128-B lines.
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
}

// Discard points (NVFP4 instance): when a FIN task of token t has acquired the token's Down
// pieces (fin_token: tid 0's relaxed polls + fence.acquire.gpu, ordered for every consumer thread
// by the task's staging barrier and closing consumer barrier), every routed Down unit of the
// token's four groups has completed -- each released its pieces after its closing barrier, behind
// which its image bulk copy had completed (img_bar) -- and so has every routed GU unit of those
// groups (their group-word acq_rel arrivals precede the image release the Down units acquired),
// whose B gathers (cp.async, completed before the gatherer's bfull arrivals) are the only readers
// of t's xq4 row. Discard that row (32 whole lines) and reset L2 eviction priority on whole
// lines of each group's compact Down image. Multiple tokens may reset the same image lines.
__device__ __forceinline__ void fin_dead_discard(uint8_t *arena, const uint8_t *smem, int t,
                                                 int tid) {
  static_assert(m3moe::arena::kXq4 % 128u == 0u && m3moe::arena::kXq4Stride % 128u == 0u &&
                    arena::kDnImg % 128u == 0u && arena::kDnImgBytes % 128u == 0u,
                "whole, aligned L2 lines");
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  const uint8_t *x4 = arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride;
  for (int i = tid; i < int(m3moe::arena::kXq4Stride / 128u); i += kConsumerThreads)
    l2_discard(x4 + size_t(i) * 128u);
#pragma unroll 1
  for (int s = 0; s < kTopExperts; ++s) {
    const int e = int(ent[kTopExperts * t + s]), q = int(pos[kTopExperts * t + s]) / kGroupCap;
    const uint8_t *img = arena + arena::dn_img_off(int(gbase[e]) + q);
    const int lines = int(dn_img_bytes(group_of(smem, e, q).npad) / 128u);
    for (int i = tid; i < lines; i += kConsumerThreads)
      release_down_image_line(img + size_t(i) * 128u);
  }
}

// The owner poll-sum for up to two records of a thread at once: the 2 x 8 source records are loaded
// together and re-polled until all carry the epoch; per record the arithmetic is the fixed 8 -> 4
// -> 2 -> 1 tree (f32x2 pairs for words 0 / 1, scalar word 2, one BF16 rounding).
__device__ __forceinline__ void owner_poll_sum_x2(const uint8_t *base0, const uint8_t *base1,
                                                  int nrec, size_t stride, uint32_t epoch,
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
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        ok &= (uint32_t(hi[q][src] >> 32) == epoch);
    if (ok)
      break;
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
constexpr int kOwnRowsPerThread = (kOwnerRows + kConsumerThreads - 1) / kConsumerThreads; // 4
constexpr int kOwnPubPerThread =
    (kWorld * kDownPagesPerSlice * kMoeAgPacketRecPerPage + kConsumerThreads - 1) /
    kConsumerThreads; // 4
static_assert(kRsRecPerSlice <= 2 * kConsumerThreads, "two OWNER records per thread at most");
__device__ __forceinline__ void owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int pg0, int pg1, uint8_t *smem, int tid,
                                          bool last_layer) {
  const int row0 = pg0 * kDownRowsPerPage, row1 = pg1 * kDownRowsPerPage, nrows = row1 - row0;
  const int rec0 = row0 / 3, rec1 = (row1 - 1) / 3;
  uint16_t *hidden = reinterpret_cast<uint16_t *>(smem + kFoldOff);                 // [<= 896]
  uint32_t *signs = reinterpret_cast<uint32_t *>(smem + kFoldOff + kOwnerRows * 2); // [<= 28]
  constexpr size_t kSrcStride = arena::inbox1_off(0u, 1, 0, 0) - arena::inbox1_off(0u, 0, 0, 0);
  // The publish items of this thread: idx = tid + 256 k over the 8 peers x (pages x 9 records); the
  // own copy's header of each item's page, loaded ahead (its generation, flipped, is the page's
  // next one).
  const int per_peer = (pg1 - pg0) * kMoeAgPacketRecPerPage;
  uint64_t own_lo[kOwnPubPerThread], own_hi[kOwnPubPerThread];
#pragma unroll
  for (int k = 0; k < kOwnPubPerThread; ++k) {
    const int idx = tid + k * kConsumerThreads;
    own_lo[k] = own_hi[k] = 0u;
    if (idx < kWorld * per_peer) {
      const int pl = (idx % per_peer) / kMoeAgPacketRecPerPage;
      ag_own_header_load(
          a.peers[a.rank] +
              arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl) + kMoeAgRecPerPage),
          own_lo[k], own_hi[k]);
    }
  }
  // The residual_out values of the thread's rows i = tid + 256 k (NORM's rows, acquired before
  // ROUTER), loaded before the record polls so that they are in flight together.
  uint16_t rw16[kOwnRowsPerThread];
  const size_t off0 = size_t(t) * kH + size_t(a.rank) * kOwnerRows + row0;
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    rw16[k] =
        i < nrows ? __ldcg(reinterpret_cast<const unsigned short *>(a.residual_out) + off0 + i) : 0;
  }
  // Records rec0 + tid and rec0 + tid + 256 (299 <= 2 x 256) polled together.
  {
    const int ra = rec0 + tid, rb = ra + kConsumerThreads;
    const int nrec = (ra <= rec1 ? 1 : 0) + (rb <= rec1 ? 1 : 0);
    if (nrec > 0) {
      float v[2][3];
      owner_poll_sum_x2(arena + arena::inbox1_off(epoch, 0, t, ra),
                        arena + arena::inbox1_off(epoch, 0, t, rb), nrec, kSrcStride, epoch, v);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (q < nrec) {
          const int r = 3 * (q ? rb : ra);
#pragma unroll
          for (int c = 0; c < 3; ++c)
            if (r + c >= row0 && r + c < row1)
              hidden[r + c - row0] = f32_to_bf16_bits(v[q][c]);
        }
      }
    }
  }
  consumer_sync();
  // The sign words of the pages' headers from rows i = tid + 256 k (whole warps: nrows is a
  // multiple of 64).
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    if (i < nrows) {
      const uint32_t m = __ballot_sync(0xffffffffu, (uint32_t(hidden[i]) >> 15) & 1u);
      if ((i & 31) == 0)
        signs[i >> 5] = ((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u);
    }
  }
  consumer_sync();
#pragma unroll
  for (int k = 0; k < kOwnPubPerThread; ++k) {
    const int idx = tid + k * kConsumerThreads;
    if (idx < kWorld * per_peer) {
      const int remote = idx / per_peer, r = idx - remote * per_peer;
      const int pl = r / kMoeAgPacketRecPerPage, rec = r - pl * kMoeAgPacketRecPerPage;
      // Every rank publishes to the destinations in the same order (rank 0 first), the order in
      // which FIN sends its RS records; the packets do not depend on the order.
      ag_page_publish(
          a.peers[remote] + arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)), rec,
          reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
          signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch, ag_header_generation(own_lo[k]) ^ 1u);
    }
  }
  // The grid wait (and the launch trigger behind this thread's own wait) only now, right
  // before the first stores into hidden_states / output / aux (the hand-over buffers the
  // predecessor may still read; at layer 0 x may alias hidden_states): the RS record polls, the
  // sums and the all-gather packets above touch none of them (records and packets are this arena's
  // and the peers' MoE inbox banks of this call's epoch parity, residual_out is this grid's NORM
  // output), so a rank whose predecessor still runs (rank 0 behind the index kernel's late CTAs)
  // publishes its packets without waiting for it.
  fused_pred_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  // The own slice's rows i = tid + 256 k (hidden[] is read-only since the barrier above).
  const uint64_t pol = l2_evict_first();
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    if (i < nrows) {
      const uint16_t hbits = hidden[i];
      const size_t off = off0 + i;
      st_ef_u16(reinterpret_cast<uint16_t *>(a.hidden_states) + off, hbits, pol);
      const uint16_t obits = f32_to_bf16_bits(__fadd_rn(__uint_as_float(uint32_t(hbits) << 16),
                                                        __uint_as_float(uint32_t(rw16[k]) << 16)));
      st_ef_u16(reinterpret_cast<uint16_t *>(a.output) + off, obits, pol);
      if (a.aux_out != nullptr)
        st_ef_u16(reinterpret_cast<uint16_t *>(a.aux_out) + off, obits, pol);
    }
  }
  consumer_sync();
}

// ---- TAIL task: token t, data records i0 .. i1 - 1 of the seven other owners' slices ---------
// Each thread takes up to four of the task's records (784 <= 4 x 256 per token) and polls them
// together: a record is complete when its page header carries the epoch and the record's bit 31
// equals the header's generation; then hidden / output / aux rows.
constexpr int kTailRecsPerOwner = kDownPagesPerSlice * kMoeAgRecPerPage; // 112
constexpr int kTailRecs = (kWorld - 1) * kTailRecsPerOwner;              // 784
constexpr int kTailBatch = (kTailRecs + kConsumerThreads - 1) / kConsumerThreads;
static_assert(kTailBatch == 4, "four TAIL records per thread");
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
    // residual_out: NORM's stores (other CTAs, this call), read L2-coherently (ld.global.cg).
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
      const uint64_t pol = l2_evict_first();
      st_ef_v4(hs + off[b], make_uint4(w[0], w[1], w[2], w[3]), pol);
      st_ef_v4(out + off[b], make_uint4(ow[0], ow[1], ow[2], ow[3]), pol);
      if (a.aux_out != nullptr)
        st_ef_v4(reinterpret_cast<uint8_t *>(a.aux_out) + size_t(t) * kH * 2 + off[b],
                 make_uint4(ow[0], ow[1], ow[2], ow[3]), pol);
    }
  }
}

// Parts per token of the FIN / OWNER / TAIL tasks: floor(kGrid / N) (at least 1), at most pmax, so
// that small N still spreads over the grid (FIN: owner ranges, OWNER: page ranges, TAIL: record
// ranges) while the N x P tasks fit one wave of the kGrid CTAs (ceil(kGrid / N) would put up to
// kGrid - 1 CTAs on a second task, e.g. 192 tasks at N = 64); 1 for N > kGrid / 2. Every phase
// handles any part count (P = 1 for N >= kGrid).
__device__ __forceinline__ int tail_parts(int n, int pmax) {
  const int p = kGrid / n > 1 ? kGrid / n : 1;
  return p < pmax ? p : pmax;
}

// ---- kernel body ----------------------------------------------------------------------------
constexpr uint32_t kTaskEnd = 0xffffffffu;
// The FIN workers (NVFP4 instance): the Down phase's task word that ends a CTA's Down units early;
// its consumers then run FIN tasks until the FIN tickets run out (moeb_body's FIN loop).
constexpr uint32_t kTaskFinWork = 0xfffffffeu;

__shared__ Args gb_args; // MoeArgsMx + the step's N / B, assembled by thread 0 at entry
__shared__ uint32_t gb_epoch;
__shared__ uint32_t gb_epoch_b;
__shared__ __align__(8) uint64_t gb_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t gb_gsfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_bfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_sfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_mma_bar[kRingSlots];
// Ring B's barrier set (the NVFP4 instance's GU / Down phases): full, gsfull, bfull (count 1:
// the producer), sfa (count 4: warps 4..7), mma (count 1: tcgen05.commit or tid 0).
__shared__ __align__(8) uint64_t gb_rb_full_bar[kSlotsB];
__shared__ __align__(8) uint64_t gb_rb_gsfull_bar[kSlotsB];
__shared__ __align__(8) uint64_t gb_rb_bfull_bar[kSlotsB];
__shared__ __align__(8) uint64_t gb_rb_sfa_bar[kSlotsB];
__shared__ __align__(8) uint64_t gb_rb_mma_bar[kSlotsB];
__shared__ __align__(8) uint64_t gb_nin_bar[3];
__shared__ __align__(8) uint64_t gb_xq_bar;
__shared__ __align__(8) uint64_t gb_rt_bar[kRtBufs]; // router staging buffers 0 .. kRtBufs - 1
// Task channel depth (slots): the producer may run kTaskSlots tasks ahead of the consumers, so a
// short task (a shared unit of two items) does not hold the next routed unit's copies behind the
// consumers' end of the routed unit before it. Every parity is (task / kTaskSlots) & 1. The only
// smem region a producer copy fills that is not released through the ring barriers (Down image
// buffer 1 at the CTA's first routed Down unit, which the shared GU units' staging overlaps) waits
// the tfree of the GU phase's last task explicitly (down_unit_producer's gu_wait).
constexpr uint32_t kTaskSlots = 4;
__shared__ __align__(8) uint64_t gb_tfull_bar[kTaskSlots];
__shared__ __align__(8) uint64_t gb_tfree_bar[kTaskSlots];
__shared__ __align__(8) uint64_t gb_table_bar;
__shared__ __align__(8) uint64_t gb_dnimg_bar;  // Down: the group's B image landed in shared memory
__shared__ __align__(8) uint64_t gb_gudone_bar; // consumers left the GU phase (image buffer free)
// Front-time shared GU unit (gu_early_units): the producer thread writes gb_early_task (its first
// GU ticket when that is a front-time unit, else kNoTicket) and arrives gb_early_bar (count 1, one
// phase per launch, initialised by thread 0 at entry) right after its router jobs; every consumer
// thread waits the phase (acquire.cta) after its ROUTER loop, then reads the word. One writer.
__shared__ __align__(8) uint64_t gb_early_bar;
__shared__ uint32_t gb_early_task;
// ---- B gather (NVFP4 GU phase): the routed GU units' B blocks straight from NORM's xq4 rows -----
// No PACK phase in the NVFP4 instance: the producer-warpgroup warp kGathWarp (idle otherwise) fills
// each routed GU item's B slot -- page kp's block [plane 9][npad][16 B]: code plane 4 (kc & 1) + kc
// / 2 = the token's 16-B K32 chunk 8 kp + kc of its xq4 row, plane 8 = its 16-B scale word kp
// (kGuBPagePlanes) -- with cp.async (16 B each, tokens j < n; padding rows keep stale codes, their
// SFB lanes are zero), then cp.async.wait_group, the writing lanes' fence.proxy.async.shared::cta
// (the MMAs read the slot through the async proxy), __syncwarp and lane 0's arrive on the item's
// bfull (count 1: one phase per GU item, as the B copy did). The slot's previous use (item -
// kSlotsB) is waited released first (its sfa: stagers' SFB reads; its mma: the MMAs' B reads),
// exactly as the producer waits before its A copy. Unit descriptors come from the producer through
// gb_gath[2] (gb_gath_full / gb_gath_free, count 1 each; descriptor u in entry u & 1, parities from
// u). Items are pipelined one deep inside a unit; the last item of a unit is completed before the
// next descriptor wait, so no arrival owed to the consumers waits behind the producer (whose next
// publication may wait for the consumers through the task channel). NORM's rows: acquired
// by kNormRowsTid (kCntNormDone) before the consumer barrier ahead of build_table, then ordered
// before this warp's reads through the table barrier (tid 0's arrival after build_table), which
// this warp waits before its first descriptor; cp.async is not the async proxy.
constexpr int kGathWarp = kConsumerWarps + 3; // warp 11 (warp 8: producer, 9: idle, 10: PDL)
constexpr uint32_t kGathEnd = 0xffffffffu;
struct GathDesc {
  uint32_t item0, list0, n, npad;
};
__shared__ GathDesc gb_gath[2];
__shared__ __align__(8) uint64_t gb_gath_full[2];
__shared__ __align__(8) uint64_t gb_gath_free[2];
// Producer side: descriptor u (a routed GU unit, or kGathEnd).
__device__ __forceinline__ void gath_publish(uint32_t u, uint32_t item0, uint32_t list0, uint32_t n,
                                             uint32_t npad) {
  const uint32_t b = u & 1u;
  if (u >= 2u)
    mbar_wait(smem_u32(&gb_gath_free[b]), ((u - 2u) >> 1) & 1u);
  volatile GathDesc *d = &gb_gath[b];
  d->item0 = item0;
  d->list0 = list0;
  d->n = n;
  d->npad = npad;
  mbar_arrive(smem_u32(&gb_gath_full[b]));
}
__device__ __forceinline__ void gather_lane(uint8_t *arena, uint8_t *smem, int lane) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  const uint32_t sfa_s = smem_u32(gb_rb_sfa_bar), mma_s = smem_u32(gb_rb_mma_bar),
                 bfull_s = smem_u32(gb_rb_bfull_bar);
  const uint8_t *xq4 = arena + m3moe::arena::kXq4;
  // The token lists are read below: the whole table (gb_table_bar phase 0; later phases:
  // FIN's).
  mbar_wait(smem_u32(&gb_table_bar), 0u);
#pragma unroll 1
  for (uint32_t u = 0;; ++u) {
    mbar_wait(smem_u32(&gb_gath_full[u & 1u]), (u >> 1) & 1u);
    const volatile GathDesc *dv = &gb_gath[u & 1u];
    const uint32_t item0 = dv->item0, list0 = dv->list0, n = dv->n, npad = dv->npad;
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&gb_gath_free[u & 1u]));
    if (n == kGathEnd)
      break;
    // NORM's xq4 rows: acquired by kNormRowsTid (kCntNormDone) before the consumer barrier ahead
    // of build_table; tid 0 arrives the table barrier after build_table, which this warp waits
    // (above) before its first descriptor and its first cp.async of the rows:
    // release / acquire at CTA scope behind that gpu-scope acquire (the pattern of the consumers'
    // ld.global.cg readers behind consumer barriers). No poll of the counter line by this warp.
    uint32_t prev = 0xffffffffu; // the slot whose copies are in flight (one item behind)
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0 + uint32_t(kp);
      const uint32_t slot = item % kSlotsB, use = item / kSlotsB;
      if (use > 0u) {
        mbar_wait(sfa_s + slot * 8u, (use - 1u) & 1u);
        mbar_wait(mma_s + slot * 8u, (use - 1u) & 1u);
      }
      const uint32_t bslot = bring + slot * kBSlotBytes;
#pragma unroll 1
      for (uint32_t c = uint32_t(lane); c < n * 9u; c += 32u) {
        const uint32_t j = c / 9u, part = c - 9u * j;
        const uint8_t *row = xq4 + size_t(list[list0 + j] >> 2) * size_t(m3moe::arena::kXq4Stride);
        const uint8_t *src = part < 8u ? row + 16u * (8u * uint32_t(kp) + part)
                                       : row + m3moe::arena::kXq4ScaleOff + 16u * uint32_t(kp);
        const uint32_t plane = part < 8u ? 4u * (part & 1u) + (part >> 1) : 8u;
        cp_async_16(bslot + (plane * npad + j) * 16u, src);
      }
      cp_async_commit();
      if (prev != 0xffffffffu) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0)
          mbar_arrive(bfull_s + prev * 8u);
      }
      prev = slot;
    }
    cp_async_wait_all();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0)
      mbar_arrive(bfull_s + prev * 8u);
  }
}
// The FIN tickets' order (NVFP4 instance). FIN ticket i (task i / P, owner part i % P) serves
// token perm[i / P]: the tokens in the order their routed Down pieces complete -- by the largest
// group id over their four selections (the Down units run in group order, dn_unit_of), ties by
// token id; a function of the table only, the same in every CTA and on every rank. Computed by the
// gatherer warp after its last GU unit (kGathEnd: the table is final since the table barrier, which
// preceded the warp's first descriptor) into kTabMiscOff (u8 per token: build_table's warp totals,
// dead after the table); lane 0 then arrives gb_perm_bar (count 1, one phase per call), which every
// consumer thread waits (parity 0) before its first read of perm in the FIN loop: __syncwarp orders
// the lanes' generic stores before lane 0's arrival (release, CTA scope), the wait acquires them.
// Nothing else writes kTabMiscOff after the table (FIN's staging and OWNER's scratch lie below the
// table, kFinStageOff + 5 kH 4 <= kTableOff).
__shared__ __align__(8) uint64_t gb_perm_bar;
static_assert(m3batch::seg::ThisRange::kNMax <= 128 && kTabGmapOff - kTabMiscOff >= 128u &&
                  kTabMiscOff > kTableOff,
              "one byte per token of the segment's range in the table's scratch words");
__device__ __forceinline__ void fin_perm_lane(uint8_t *smem, int n, int lane) {
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  uint8_t *perm = smem + kTabMiscOff;
  constexpr int kJ = 4; // tokens lane + 32 j (N <= 128)
  uint32_t key[kJ], rank[kJ];
#pragma unroll
  for (int j = 0; j < kJ; ++j) {
    const int t = lane + 32 * j;
    uint32_t k = 0xffffffffu; // past N: above every group id, never ranked below a token
    if (t < n) {
      k = 0u;
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s) {
        const int i = kTopExperts * t + s;
        const uint32_t g = gbase[ent[i]] + uint32_t(pos[i]) / uint32_t(kGroupCap);
        k = g > k ? g : k;
      }
    }
    key[j] = k;
    rank[j] = 0u;
  }
#pragma unroll
  for (int j2 = 0; j2 < kJ; ++j2) {
#pragma unroll 1
    for (int sl = 0; sl < 32; ++sl) {
      const uint32_t ok = __shfl_sync(0xffffffffu, key[j2], sl);
      const int t2 = sl + 32 * j2;
#pragma unroll
      for (int j = 0; j < kJ; ++j)
        rank[j] += (ok < key[j] || (ok == key[j] && t2 < lane + 32 * j)) ? 1u : 0u;
    }
  }
#pragma unroll
  for (int j = 0; j < kJ; ++j)
    if (lane + 32 * j < n)
      perm[rank[j]] = uint8_t(lane + 32 * j);
  __syncwarp();
  if (lane == 0)
    mbar_arrive(smem_u32(&gb_perm_bar));
}
static_assert(kGathWarp >= kConsumerWarps && kGathWarp < kConsumerWarps + kProducerWarps &&
                  kConsumerThreads + 64 < kGathWarp * 32,
              "the gatherer warp holds neither the producer nor the PDL thread");
__shared__ TaskSlot gb_task[kTaskSlots];
__shared__ uint32_t gb_tmem;
__shared__ uint32_t gb_word;
__shared__ uint32_t gb_exit; // tid 0's kCntExit arrival result (read by all after the exit barrier)
__shared__ uint32_t gb_dn_keep[5]; // the producer's Down loop invariants (FIN workers: 3, 4)

__device__ __forceinline__ int router_jobs(int tokens) {
  return kRouterCtas * router_blocks(tokens);
}
// Two unit spaces interleaved by unit_of_ticket (the Down phase's map when R < S (kDnShEvery - 1),
// dn_unit_of_ticket): R routed units and S shared-expert units; the first 2 min(S, R) tickets
// alternate shared (even) / routed (odd), the rest are the remaining units of the larger kind (the
// same mapping in the producer and the consumers), so the latency-bound shared units finish early
// while half of the claims keep the expert pages streaming. Returns true for a shared unit; idx =
// the index in its kind (shared Down unit i = (page pair i / nblk, block i % nblk): page-major, so
// the blocks' units of one page pair are claimed back to back and the pages' second read hits L2).
__device__ __forceinline__ bool unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t &idx) {
  const uint32_t m = S < R ? S : R;
  if (u < 2u * m) {
    idx = u >> 1;
    return (u & 1u) == 0u;
  }
  idx = m + (u - 2u * m);
  return S > R;
}
// The NVFP4 GU phase's ticket map: the first kGuShHead tickets are shared units (their CTAs stream
// the shared pages at the front, as unit_of_ticket's interleave does), then one shared unit every
// kGuShEvery tickets until all S are placed, the rest routed. A shared GU unit holds the whole ring
// B for all its token tiles (latency-bound, few bytes), so spreading the remaining ones thinly
// keeps most CTAs streaming routed pages at any time. A bijection of [0, S + R) onto the units
// whenever R >= (S - head) (kGuShEvery - 1); otherwise unit_of_ticket's interleave. The same map in
// the producer and the consumers (a function of S and R only). Returns true for a shared unit; idx
// = the index in its kind.
constexpr uint32_t kGuShHead = uint32_t(kGrid) / 2; // 74
// The shared units left after the head: one every kGuShEvery tickets.
constexpr uint32_t kGuShEvery = 16;
static_assert(kGuShEvery >= 2, "sparse shared GU tickets");
// head: the call's front-time unit count gu_early_units(N) (<= min(S, kGuShHead)), so the head is
// exactly the units the front takes and no ring-holding shared unit is queued at the GU start.
__device__ __forceinline__ bool gu_unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t head,
                                                  uint32_t &idx) {
  const uint32_t h = S < head ? S : head, rest = S - h;
  // The head is table-independent: tickets [0, h) are shared units [0, h) for every R (the early
  // front-time shared units rely on it, see kGuEarly); the remaining tickets map the rest shared
  // units and the R routed units sparsely, or with unit_of_ticket's interleave when R is small.
  if (u < h) {
    idx = u;
    return true;
  }
  const uint32_t v = u - h;
  if (R < rest * (kGuShEvery - 1u)) {
    const bool sh = unit_of_ticket(v, rest, R, idx);
    if (sh)
      idx += h;
    return sh;
  }
  const uint32_t j = v / kGuShEvery, pos = v % kGuShEvery;
  if (j < rest) {
    if (pos == kGuShEvery - 1u) {
      idx = h + j;
      return true;
    }
    idx = j * (kGuShEvery - 1u) + pos;
    return false;
  }
  idx = rest * (kGuShEvery - 1u) + (v - rest * kGuShEvery);
  return false;
}
// Routed GU units: 8 slab units per group (nv and halves: the NVFP4 instance's true and 0).
__device__ __forceinline__ uint32_t routed_gu_units(const uint8_t *smem, bool nv, uint32_t halves) {
  return 8u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
}
// A layer has a shared expert unless its plan passes no shared pages (sh_gu_pages == sh_down_pages
// == nullptr, a property of the model's layer structure); without one the S shared units of both
// phases are 0.
__device__ __forceinline__ bool has_shared_expert(const Args &a) {
  return a.sh_gu_pages != nullptr;
}
// The shared GU units: kShgUnits octet units over all N tokens (tcgen05, front-time).
__device__ __forceinline__ uint32_t shared_gu_units(int tokens, bool shared, bool nv) {
  return shared ? kShgUnits : 0u;
}
// The shared Down units: page-pair units on tcgen05 (kShdUnitsPerBlock per 64-token block).
__device__ __forceinline__ uint32_t shared_down_units(int tokens, bool shared, bool nv) {
  return shared ? kShdUnitsPerBlock * uint32_t((tokens + kRouterBlock - 1) / kRouterBlock) : 0u;
}
// The Down phase's ticket map: one shared Down unit (a 128-row page pair of a 64-token block on
// tcgen05, four ring items) every kDnShEvery tickets from the phase's start (the last of each run
// of kDnShEvery) instead of unit_of_ticket's 1:1 interleave of the first 2 S tickets, so that at
// any time about one CTA in kDnShEvery runs shared work while the others stream routed Down items;
// the rest routed. Shared unit i is page pair i / nblk of block i % nblk on tcgen05
// (shdown_tc_unit_consumer). A bijection of [0, S + R) whenever R >= S (kDnShEvery - 1); otherwise
// unit_of_ticket's interleave. The same map in the producer and the consumers (a function of S and
// R only, identical in every CTA): the shared units spread over the phase's first 10 S tickets when
// R >= 9 S (in this segment S = 112 and, with bias-0 routing, R >= 1324); otherwise
// unit_of_ticket's interleave.
constexpr uint32_t kDnShEvery = 10;
static_assert(kDnShEvery >= 2, "sparse shared Down tickets");
// The FIN workers (NVFP4 instance): the Down phase's ticket space holds W = fin_workers(N) extra
// tickets [p0, p0 + W) before its last unit tickets (p0 = U - kFinWorkSpan for the U = S + R unit
// tickets, but at least half a wave past the shared units' tickets; W = 0 when U < kFinWorkMinUnits
// or less than a wave of unit tickets follows p0: producer_lane). A CTA whose producer claims one
// of them leaves the Down phase there (the producer sends kTaskFinWork instead of a unit and stops)
// and its consumers run FIN tasks from then on, claiming FIN tickets until they run out; every
// other CTA claims one FIN ticket after its Down phase. FIN tickets are served in the tokens'
// completion order (fin_perm_lane), so the workers send the RS records of the tokens whose Down
// pieces are complete while the rest of the grid streams the phase's last unit tickets: FIN's
// NVLink egress overlaps the HBM-bound Down tail. Unit ticket of Down ticket u: u below p0, u - W
// from p0 + W on (the consumers receive unit tickets). A function of the table (S, R) only, the
// same in every CTA. The worker count scales with N -- FIN's NVLink egress grows with the token
// count while the workers' share of the HBM-bound Down stream is a fixed cost: W(N) = 4 + 3 (N -
// kNMin) / 8, at least kFinWorkersMin and at most kFinWorkersMax: 12 / 13 / 24 at N = 72 / 96 /
// 128.
constexpr uint32_t kFinWorkersMax = 24;
constexpr uint32_t kFinWorkersMin = 12; // W(N)'s lower bound (the formula alone: 4 at N = 72)
__device__ __forceinline__ uint32_t fin_workers(int ntok) {
  const int d = ntok - m3batch::seg::ThisRange::kNMin;
  uint32_t w = 4u + uint32_t(3 * d) / 8u;
  w = w > kFinWorkersMin ? w : kFinWorkersMin;
  return w < kFinWorkersMax ? w : kFinWorkersMax;
}
// The workers' tickets sit four waves of unit tickets before the end; with independent routing
// and N below about 100 the shared-unit bound above decides p0.
constexpr uint32_t kFinWorkSpan = 4u * uint32_t(kGrid);
constexpr uint32_t kFinWorkMinUnits = 5u * uint32_t(kGrid);
static_assert(
    kFinWorkSpan + uint32_t(kGrid) <= kFinWorkMinUnits && kFinWorkersMax < uint32_t(kGrid) / 4u,
    "the workers' tickets follow the phase's first wave; most of the grid keeps streaming");
__device__ __forceinline__ bool dn_unit_of_ticket(bool nv, uint32_t u, uint32_t S, uint32_t R,
                                                  uint32_t &idx) {
  if (R < S * (kDnShEvery - 1u))
    return unit_of_ticket(u, S, R, idx);
  const uint32_t j = u / kDnShEvery, pos = u % kDnShEvery;
  if (j < S) {
    if (pos == kDnShEvery - 1u) {
      idx = j;
      return true;
    }
    idx = j * (kDnShEvery - 1u) + pos;
    return false;
  }
  idx = S * (kDnShEvery - 1u) + (u - S * kDnShEvery);
  return false;
}
// Front-time shared GU units (NVFP4 instance): a CTA whose first GU ticket (claimed by its
// producer right after its router jobs) is one of the first gu_early_units(N) tickets -- head
// tickets, shared units whatever the table (gu_unit_of_ticket) -- runs that unit right after its
// ROUTER loop, before its ROUTE / TABLE, on ring A: front time in which ROUTE / TABLE wait
// for the slowest router job, and in which the CTAs without router jobs idle. Each early unit takes
// a shared octet unit (tcgen05, shgu_tc_unit_*, ring A) out of the GU phase. With min(h, kGrid - N)
// early CTAs, N CTAs remain for the N ROUTE tasks (one round); with more, ROUTE needs a second
// round on some CTAs. The second round (min(h, kGrid - ceil(N / 2)) early CTAs: every ROUTE task
// within two rounds) is taken only when it moves more than kGuEarlyRoundGain further units into
// the front (one extra ROUTE round costs about the GU-phase time of 32 shared units). In this
// segment E = S = kShgUnits = 10 at every N (h = 10 <= kGrid - N). A function of N only.
constexpr uint32_t kGuEarlyRoundGain = 32;
// Early Down workers (producer_lane's GU loop)
constexpr uint32_t kEwWorkers = 16;
constexpr uint32_t kEwAtNum = 3, kEwAtDen = 5;
__device__ __forceinline__ uint32_t gu_early_units(int ntok, bool shared, bool nv) {
  const uint32_t S = shared_gu_units(ntok, shared, nv), h = S < kGuShHead ? S : kGuShHead;
  const uint32_t n = uint32_t(ntok), g = uint32_t(kGrid);
  const uint32_t one = n < g ? g - n : 0u, two = (n + 1u) / 2u < g ? g - (n + 1u) / 2u : 0u;
  const uint32_t e1 = h < one ? h : one, e2 = h < two ? h : two;
  return e2 > e1 + kGuEarlyRoundGain ? e2 : e1;
}
// Routed NVFP4 Down units in halves. A (group, sibling) unit is the sibling's kDown4Items items =
// 14 page pairs, each pair's two K halves accumulated in its own accumulator and drained into its
// own 128 rows of the token partials: the pairs are independent, so the unit splits into a first
// half (pairs 0..6, items 0..13) and a second half (pairs 7..13, items 14..27) that any two CTAs
// run with the same MMAs, accumulators and drains (same values, same rows). With few routed Down
// units (G <= kGrid groups, i.e. at most four whole units per CTA of the grid, and 4 G + S <= 6
// kGrid with the S shared units) the whole units leave the phase's last round ragged and put a
// whole 28-item unit behind the last groups' images (the last GU tickets); halves give the grid
// twice the units at half the length (each copies its group's image once more). The unit space
// (whole groups first, then halves) is dn_whole_groups / dn_unit_of below; a token's FIN waits one
// piece per routed Down unit of each of its groups (dn_tok_pieces).
constexpr int kDnHalfItems = kDown4Items / 2; // 14 items = 7 page pairs
static_assert(kDown4Items % (2 * kDownKPages) == 0 && kDnHalfItems > int(kSlotsB) &&
                  kDnHalfItems > kClaimAhead,
              "a half unit: whole page pairs, longer than the ring and the claim-ahead distance");
// Segment b9_16: whole units for most groups, halves for the phase's last tickets. Groups [0, Gw)
// run whole routed Down units (4 per group: unit r = group r >> 2, sibling r & 3, items 0..27),
// groups [Gw, G) run halves (8 per group: unit 4 Gw + h = group Gw + (h >> 3), sibling (h >> 1) &
// 3, first item (h & 1) x kDnHalfItems), so the phase's last round (the tail FIN / OWNER wait
// behind) is about half a unit long, while the halves' extra fixed costs (each half copies its
// group's image once more) stay on the last kDnTailHalfGroups groups. Gw = 0 (all halves) when
// G <= kGrid and 4 G + S <= 6 kGrid, or when G <= kDnTailHalfGroups; otherwise the last
// kDnTailHalfGroups groups (8 kDnTailHalfGroups half units, about 14 per CTA) run halves. A
// function of the table and the task counts only (the same in every CTA), and numerics-neutral: a
// half runs the same MMAs and drains as the whole unit's pairs, so no token's partials depend on
// Gw (on B or on other tokens' routing). The token's Down-piece word (down_tok_word) counts one
// piece per routed Down unit of each of the token's groups; its FIN target is per token:
// dn_tok_pieces = the sum over the token's four groups of 4 (whole) or 8 (halves).
constexpr uint32_t kDnTailHalfGroups = 256; // 8 x 256 = 2048 half units (G <= 256: all halves)
static_assert(8u * kDnTailHalfGroups >= uint32_t(kGrid),
              "the halved tail is at least one wave of half units");
__device__ __forceinline__ uint32_t dn_whole_groups(const uint8_t *smem, bool nv, int tokens,
                                                    bool shared) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  if (G <= uint32_t(kGrid) &&
      4u * G + shared_down_units(tokens, shared, nv) <= 6u * uint32_t(kGrid))
    return 0u;
  return G > kDnTailHalfGroups ? G - kDnTailHalfGroups : 0u;
}
struct DnUnit {
  int gid, sib, first, nitems;
};
__device__ __forceinline__ DnUnit dn_unit_of(uint32_t r, uint32_t gw) {
  DnUnit d;
  if (r < 4u * gw) {
    d.gid = int(r >> 2);
    d.sib = int(r & 3u);
    d.first = 0;
    d.nitems = kDown4Items;
  } else {
    const uint32_t h = r - 4u * gw;
    d.gid = int(gw + (h >> 3));
    d.sib = int((h >> 1) & 3u);
    d.first = int(h & 1u) * kDnHalfItems;
    d.nitems = kDnHalfItems;
  }
  return d;
}
__device__ __forceinline__ uint32_t routed_down_units(const uint8_t *smem, bool nv, uint32_t gw) {
  return 4u * gw + 8u * (reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts] - gw);
}
// FIN's Down-piece target of token t: its four selections' groups (expert ent[4 t + s], index
// pos[4 t + s] / kGroupCap within the expert's list), 4 pieces for a whole-unit group, 8 for
// halves.
static_assert(kDownPiecesPerTok == kTopExperts * 4, "4 sibling units per (token, selection)");
__device__ __forceinline__ uint32_t dn_tok_pieces(const uint8_t *smem, int t, uint32_t gw) {
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  uint32_t pieces = 0u;
#pragma unroll
  for (int s = 0; s < kTopExperts; ++s) {
    const int i = kTopExperts * t + s;
    const uint32_t gid = gbase[ent[i]] + uint32_t(pos[i]) / uint32_t(kGroupCap);
    pieces += gid < gw ? 4u : 8u;
  }
  return pieces;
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

// The shared Down-page prefetch (NVFP4): the shared expert's Down pages (kDownExpertBytes,
// kDownPagesPerExpert x kDownKPages pages) in kSdpSlices slices of kSdpPages pages, prefetched by
// the CTAs idle at the front.
constexpr uint32_t kSdpTotalPages = uint32_t(kDownPagesPerExpert) * uint32_t(kDownKPages); // 224
constexpr uint32_t kSdpSlices = 32;
constexpr uint32_t kSdpPages = (kSdpTotalPages + kSdpSlices - 1u) / kSdpSlices; // 7
static_assert(size_t(kSdpTotalPages) * kDownPageBytes == kDownExpertBytes &&
                  kDownPageBytes % 16u == 0u &&
                  kSdpSlices + kShgUnits + uint32_t(kRouterCtas) <= uint32_t(kGrid),
              "whole 16-B-multiple pages; enough idle CTAs at the front for every slice");
// The early routed-page prefetch (NVFP4): the GU phase serves routed groups in expert-id order, so
// the lowest-id selected experts' units are its first wave at every N and routing. The producer of
// each CTA whose first GU ticket follows the front-time units by j = gu_first - E < kEpCtas
// (normally the CTAs with neither a router job nor a front-time unit: the shared Down-page slices,
// then the idle ones; a router CTA holding such a ticket runs it after its job) polls the route
// records of tokens 0 .. kEpToks - 1 (epoch-tagged, ONE 16-B relaxed load per poll) in batches of
// four tokens in token order and, right after each batch and before it polls the next one,
// L2-prefetches the GU pages 0 .. kEpPages - 1 (the first kEpItems items of every slab,
// contiguous) of every expert e < kEpExperts that the batch selects for the first time ("fresh":
// not selected by an earlier token of 0 .. kEpToks - 1): a hint on plan weights read later in
// this call, no completion wait, no value changed. The ROUTER finishes its token tiles in order,
// so the first tokens' records land several tiles before token kEpToks - 1's, and their experts'
// pages are issued without waiting for the last record. The batch's P = popc(fresh) x kEpPages
// pages (fresh experts in id order, each one's pages in page order) are split as [j P / kEpCtas,
// (j + 1) P / kEpCtas) over the kEpCtas CTAs: the same set and split in every CTA, no atomics.
// Over the kEpToks / 4 batches the fresh masks partition the union of the batches' masks, so the
// pages prefetched (each once, by one CTA) are exactly every page 0 .. kEpPages - 1 of every
// expert e < kEpExperts that tokens 0 .. kEpToks - 1 select. Depth: kEpItems = kGuTcPages, every
// item of every slab (GU pages 0 .. 223, each such expert's whole GU image, 5.16 MB; at most
// kEpExperts experts, 165 MB).
constexpr uint32_t kEpCtas = uint32_t(kGrid - kRouterCtas) - kShgUnits; // 42
constexpr int kEpToks = 32;
constexpr int kEpExperts = 32; // one 32-bit expert mask
constexpr int kEpItems = kGuTcPages; // every item of every slab: an expert's whole GU image
constexpr uint32_t kEpPages = uint32_t(kEpItems * kGuTcSlabs); // 224 pages, 5160960 B per expert
static_assert(kEpCtas >= kSdpSlices && kEpItems <= kGuTcPages && kGuPage4Bytes % 16u == 0u &&
                  kEpExperts <= 32 && m3batch::seg::ThisRange::kNMin >= kEpToks && kEpToks % 4 == 0,
              "the idle front CTAs, whole 16-B pages, one mask word, N >= kEpToks, whole batches");
__device__ __forceinline__ void ep_prefetch(const Args &a, const uint8_t *arena, uint32_t epoch,
                                            uint32_t j) {
  uint32_t seen = 0u; // experts selected by the tokens polled so far (their pages are issued)
#pragma unroll 1
  for (int t0 = 0; t0 < kEpToks; t0 += 4) {
    uint32_t m = 0u; // the batch's selected experts e < kEpExperts
    uint64_t lo[4], hi[4];
    const auto load = [&](int k) {
      asm volatile(
          "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
          : "=l"(lo[k]), "=l"(hi[k])
          : "l"(arena + arena::route_off(t0 + k))
          : "memory");
    };
#pragma unroll
    for (int k = 0; k < 4; ++k)
      load(k);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      while (uint32_t(hi[k] >> 32) != epoch) {
        __nanosleep(64);
        load(k);
      }
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s) {
        const uint32_t e = uint32_t(lo[k] >> (16 * s)) & 0xffffu;
        m |= e < uint32_t(kEpExperts) ? 1u << e : 0u;
      }
    }
    const uint32_t fresh = m & ~seen; // first selected in this batch
    seen |= m;
    const uint32_t P = uint32_t(__popc(fresh)) * kEpPages;
    const uint32_t q1 = (j + 1u) * P / kEpCtas;
#pragma unroll 1
    for (uint32_t q = j * P / kEpCtas; q < q1; ++q) {
      uint32_t mm = fresh;
#pragma unroll 1
      for (uint32_t r = q / kEpPages; r != 0u; --r)
        mm &= mm - 1u; // drop the lowest set bits: the (q / kEpPages)-th fresh expert
      const uint32_t e = uint32_t(__ffs(mm)) - 1u;
      l2_prefetch(a.gu_pages + size_t(e) * kGuExpert4Bytes + size_t(q % kEpPages) * kGuPage4Bytes,
                  kGuPage4Bytes);
    }
  }
}
// Producer lane: the streamed phases. Claims each phase's tickets, hands them to the consumers
// through the task channel and streams the task's pages.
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
    const uint32_t b = k % kTaskSlots;
    if (k >= kTaskSlots)
      mbar_wait(tfree_s + 8u * b, ((k - kTaskSlots) / kTaskSlots) & 1u);
    gb_task[b].word = word;
    gb_task[b].aux = aux;
    mbar_arrive(tfull_s + 8u * b);
    ++k;
  };
  uint32_t gu_pre = kNoTicket;
  {
    const uint32_t T = uint32_t(router_jobs(ntok));
    const uint32_t depth = T <= uint32_t(kGrid) ? 1u : 2u;
    for (uint32_t j = 0;; ++j) {
      if (j >= depth) {
        const uint32_t m =
            k - depth; // task index of job j - depth (every task so far is a router job)
        mbar_wait(tfree_s + 8u * (m % kTaskSlots), (m / kTaskSlots) & 1u);
      }
      const uint32_t job = claim(arena, kCntRouterTicket);
      // From the CTA's second router claim on (behind the release of its jobs so far), the
      // first GU ticket is claimed right with it, so the two atomics' round trips overlap: the
      // consumers' kTaskEnd and gb_early_bar do not wait two sequential round trips after the CTA's
      // last router job. A CTA's first router claim is made alone (a CTA without router jobs claims
      // its GU ticket after it), so the front-time shared units still go to the CTAs without router
      // jobs, which claim first.
      if (j >= 1 && gu_pre == kNoTicket)
        gu_pre = claim(arena, kCntGuTicket);
      if (job >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      send(job, 0u);
      const int blocks = router_blocks(ntok);
      const int tj = int(job) / blocks, tile = tj >> 2, split = tj & 3;
      const uint8_t *rbase =
          a.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
      // A CTA with a NORM task issues its first job's pages once that task's inputs are in smem
      // (gb_rw_bar, arrived by its consumers, which never wait for this thread before it).
      if (j == 0u && gb_rw_wait != 0u)
        mbar_wait(smem_u32(&gb_rw_bar), 0u);
      const uint32_t item0 = prod.item;
#pragma unroll 1
      for (int p = 0; p < 2; ++p) {
        const uint32_t item = item0 + uint32_t(p);
        const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
        if (use > 0u)
          mbar_wait(sfa_s + slot * 8u, (use - 1u) & 1u);
        mbar_arrive_expect_tx(gsfull_s + slot * 8u, 0u);
        if (use > 0u)
          mbar_wait(mma_s + slot * 8u, (use - 1u) & 1u);
        mbar_arrive_expect_tx(bfull_s + slot * 8u, 0u); // before full
        mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kRouterPageBytes);
        bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes,
                      rbase + size_t(p) * kRouterPageBytes, kRouterPageBytes,
                      prod.ring.full_s + slot * 8u, prod.policy);
      }
      prod.item += 2u;
    }
  }
  // The expert table (built by the consumers). No packed rows are read in this call: the routed GU
  // B blocks are gathered from NORM's xq4 rows by the gatherer warp (gather_lane). The CTA's first
  // GU ticket is claimed before the table barrier: the claim's round trip overlaps the ROUTE /
  // TABLE phases (the ticket's unit is resolved behind the scan barrier; every claimed ticket is
  // served).
  const uint32_t gu_first = gu_pre != kNoTicket ? gu_pre : claim(arena, kCntGuTicket);
  // Front-time shared GU units: the first ticket is one of the first E = gu_early_units(N)
  // head tickets, i.e. shared (octet) unit gu_first whatever the table: published to the consumers
  // (they run the front-time units right after their ROUTER loop), sent as the channel's next task
  // and streamed on ring A (the router's ring; its last router items' slots are waited released as
  // for any ring-A item). Every later claim below E is a front-time unit of this CTA as well (in
  // this segment E = S: every NVFP4 shared GU ticket is a head ticket, static_assert at kShgUnits),
  // so the GU loop starts at the first claimed ticket >= E; the run ends with kTaskEnd. The
  // publication is unconditional (one phase per launch).
  uint32_t gu_start = gu_first;
  {
    const uint32_t E = gu_early_units(ntok, has_shared_expert(a), true);
    const bool early = gu_first < E;
    gb_early_task = early ? gu_first : kNoTicket;
    mbar_arrive(smem_u32(&gb_early_bar));
    if (early) {
      // The front-time units' ring-A fills follow the CTA's NORM inputs as well (the units run
      // behind the CTA's NORM task in any case).
      if (gb_rw_wait != 0u)
        mbar_wait(smem_u32(&gb_rw_bar), 0u);
      uint32_t t = gu_first;
      do {
        send(t, 0u);
        shgu_tc_unit_producer<GeoA>(prod, a, int(t), mma_s, gsfull_s, sfa_s, bfull_s);
        t = claim(arena, kCntGuTicket);
      } while (t < E);
      send(kTaskEnd, 0u);
      gu_start = t;
    } else {
      if (has_shared_expert(a) && gu_first - E < kSdpSlices) {
        // Shared Down-page prefetch: a CTA idle at the front (no router job, no front-time unit:
        // its first GU ticket is a routed one, in [E, E + kSdpSlices)) prefetches slice gu_first -
        // E of the shared expert's Down pages into L2 (no cache hint) once NORM's n rows are out
        // (kCntNormN: the router pages and NORM's reads are issued), while the front's HBM is idle;
        // the shared Down units' copies then read them from L2. A hint only (plan weights, read
        // later in this call); with fewer idle CTAs some slices are not prefetched. The producer
        // waits only for NORM tasks, which never wait for it, before its scan barrier wait.
        wait_count(arena, kCntNormN, uint32_t(ntok));
        const uint32_t s0 = (gu_first - E) * kSdpPages;
#pragma unroll 1
        for (uint32_t pg = s0; pg < s0 + kSdpPages && pg < kSdpTotalPages; ++pg)
          l2_prefetch(a.sh_down_pages + size_t(pg) * kDownPageBytes, kDownPageBytes);
      }
      if (gu_first - E < kEpCtas) // routed-page prefetch: after the Down slice, before the scan
        ep_prefetch(a, arena, epoch, gu_first - E);
    }
  }
  // The producer needs only the table's scan and group map (gb_scan_bar).
  mbar_wait(smem_u32(&gb_scan_bar), 0);
  // The GU / Down phases switch to ring B here. Ring A's last items (this CTA's router pages: at
  // most one per ring-A slot among the last kRingSlots items) are waited released -- sfa (warps
  // 4..7) and mma (tid 0) arrivals of the consumers' ROUTER loop, behind their reads of the slots
  // -- before any ring-B copy overwrites the region; ring A is not used again in the call.
  Producer prodB = prod;
  uint32_t pmma_s = mma_s, pgsfull_s = gsfull_s, psfa_s = sfa_s, pbfull_s = bfull_s;
  {
    const uint32_t ia = prod.item;
#pragma unroll 1
    for (uint32_t j = ia > uint32_t(kRingSlots) ? ia - uint32_t(kRingSlots) : 0u; j < ia; ++j) {
      const uint32_t slot = j % uint32_t(kRingSlots), ph = (j / uint32_t(kRingSlots)) & 1u;
      mbar_wait(sfa_s + slot * 8u, ph);
      mbar_wait(mma_s + slot * 8u, ph);
    }
    prodB.ring = Ring{smem_u32(smem + kRingBOff), smem_u32(gb_rb_full_bar), 0u};
    prodB.item = 0u;
    pmma_s = smem_u32(gb_rb_mma_bar);
    pgsfull_s = smem_u32(gb_rb_gsfull_bar);
    psfa_s = smem_u32(gb_rb_sfa_bar);
    pbfull_s = smem_u32(gb_rb_bfull_bar);
  }
  const int nblk = (ntok + kRouterBlock - 1) / kRouterBlock;
  uint32_t gath_u = 0; // routed NVFP4 GU units of this CTA (the B gather channel's sequence)
  {
    const uint32_t S = shared_gu_units(ntok, has_shared_expert(a), nv),
                   R = routed_gu_units(smem, nv, 0u), T = S + R;
    const uint32_t gh = gu_early_units(ntok, has_shared_expert(a), nv); // the GU map's head
    // Early Down workers: kEwWorkers switch tickets [ew_q0, ew_q0 + ew_k) sit kEwAtNum /
    // kEwAtDen into the routed GU tickets; a CTA claiming one leaves the GU phase there (the GU
    // loop's normal end) and runs Down units from the front of the Down ticket space -- the oldest
    // groups, whose images were released long before -- while the rest of the grid streams the
    // remaining GU units. Later raw tickets map to ticket - ew_k (the consumers decode the adjusted
    // ticket with the same map). A function of the table only (same in every CTA); off unless a
    // wave of routed GU units lies on either side of the switch.
    uint32_t ew_q0 = 0u, ew_k = 0u;
    const uint32_t rq = (R * kEwAtNum) / kEwAtDen;
    if (rq >= uint32_t(kGrid) && R - rq >= uint32_t(kGrid)) {
      ew_q0 = gh + rq;
      ew_k = kEwWorkers;
    }
    uint32_t u = gu_start;
    for (;;) {
      if (u - ew_q0 < ew_k) { // an early Down worker's switch ticket ends this CTA's GU phase
        send(kTaskEnd, 0u);
        gath_publish(gath_u, 0u, 0u, kGathEnd, 0u);
        break;
      }
      if (ew_k != 0u && u >= ew_q0 + ew_k)
        u -= ew_k;
      if (u >= T) {
        send(kTaskEnd, 0u);
        gath_publish(gath_u, 0u, 0u, kGathEnd, 0u); // the gatherer's end marker
        break;
      }
      uint32_t r, next;
      const bool shared_unit = gu_unit_of_ticket(u, S, R, gh, r);
      send(u, 0u);
      if (!shared_unit) {
        int q;
        const int e = group_expert(smem, int(r / 8u), q);
        const Group g = group_of(smem, e, q);
        // The unit's B blocks: the gatherer warp (descriptor published before the A copies).
        gath_publish(gath_u++, prodB.item, g.list0, uint32_t(g.n), uint32_t(g.npad));
        gu_unit_producer(prodB, a, g, int(r % 8u), pmma_s, psfa_s, arena, next);
      } else {
        next = claim(arena, kCntGuTicket);
        __trap(); // invariant: every shared GU ticket is a front-time head ticket
      }
      u = next;
    }
  }
  // The GU phase's end marker (task k_gu_end) and its last task before it (k_gu_end - 1).
  const uint32_t k_gu_end = k - 1u;
  {
    const bool shared = has_shared_expert(a);
    // Groups [0, gw) in whole routed Down units, the rest in halves (dn_unit_of).
    // The Down loop's invariants (the whole-group bound, the shared and routed unit counts, the FIN
    // workers' first ticket and count) are kept in five words of static shared memory (gb_dn_keep:
    // written and read by this thread only) and re-read with volatile shared loads at each use
    // instead of living in registers: in the producer lane's 40 registers ptxas would keep a value
    // of the loop on the stack -- local memory is an L2 round trip of the single copy-issuing
    // thread at every such unit (no L1 with this carve-out).
    volatile uint32_t *const dn_keep = gb_dn_keep;
    {
      const uint32_t gw0 = dn_whole_groups(smem, nv, ntok, shared);
      dn_keep[0] = gw0;
      dn_keep[1] = shared_down_units(ntok, shared, nv);
      dn_keep[2] = routed_down_units(smem, nv, gw0);
      dn_keep[3] = 0xffffffffu;
      dn_keep[4] = 0u;
      // The FIN workers' tickets [p0, p0 + W): kFinWorkSpan unit tickets before the end, but not
      // before half a wave past the shared units' tickets (no token completes before its block's
      // shared Down units), and only with at least a wave of unit tickets after them.
      const uint32_t S = dn_keep[1], R = dn_keep[2], U = S + R;
      const uint32_t sh_end = R >= S * (kDnShEvery - 1u) ? kDnShEvery * S : 2u * S;
      const uint32_t lo = sh_end + uint32_t(kGrid) / 2u;
      const uint32_t p0 = U > kFinWorkSpan && U - kFinWorkSpan > lo ? U - kFinWorkSpan : lo;
      const uint32_t W = fin_workers(ntok);
      if (W != 0u && U >= kFinWorkMinUnits && p0 + uint32_t(kGrid) <= U) {
        dn_keep[3] = p0;
        dn_keep[4] = W;
      }
    }
    const uint32_t img_s = smem_u32(smem + kDnImgSmemOff), img_bar_s = smem_u32(&gb_dnimg_bar);
    // The second image buffer's barrier: gb_nin_bar[2] (the gamma copy's barrier, one phase at
    // entry, idle after NORM): its phase 1 + j is buffer 1's j-th image.
    const uint32_t img1_s = smem_u32(smem + kDnImgSmemOff1), img_bar1_s = smem_u32(&gb_nin_bar[2]);
    uint32_t pimg =
        0; // routed NVFP4 Down units of this CTA so far (the consumers' img_use sequence)
    bool gudone_seen = false;
    uint32_t u = claim(arena, kCntDownTicket);
    for (;;) {
      // A FIN worker ticket (p0 <= u < p0 + W) ends this CTA's Down units; past them, the unit
      // ticket is u - W.
      if (u - dn_keep[3] < dn_keep[4]) {
        send(kTaskFinWork, 0u);
        break;
      }
      if (u >= dn_keep[3])
        u -= dn_keep[4];
      if (u >= dn_keep[1] + dn_keep[2]) {
        send(kTaskEnd, 0u);
        break;
      }
      send(u, 0u);
      uint32_t r, next;
      if (!dn_unit_of_ticket(nv, u, dn_keep[1], dn_keep[2], r)) {
        const DnUnit d = dn_unit_of(r, dn_keep[0]);
        const int gid = d.gid;
        int q;
        const int e = group_expert(smem, gid, q);
        const Group g = group_of(smem, e, q);
        // Unit pimg of the CTA uses image buffer (pimg + 1) & 1: the first one buffer 1, which
        // the GU fold does not overlap (see down_unit_producer).
        const bool b1 = (pimg & 1u) == 0u;
        // The first unit's buffer-1 copy waits the tfree of the GU phase's last task (j =
        // k_gu_end - 1) unless this unit's send() (task k - 1) waited task k - 1 - kTaskSlots >=
        // j, which follows it (in-order consumers). Unambiguous parity: task j + kTaskSlots > k -
        // 1 is not sent yet.
        uint32_t gw_s = 0u, gw_par = 0u;
        if (pimg == 0u && k_gu_end >= 1u && k_gu_end - 1u + kTaskSlots > k - 1u) {
          const uint32_t j = k_gu_end - 1u;
          gw_s = tfree_s + 8u * (j % kTaskSlots);
          gw_par = (j / kTaskSlots) & 1u;
        }
        down_unit_producer(prodB, a, g, gid, d.sib, d.first, d.nitems, pmma_s, pgsfull_s, psfa_s,
                           pbfull_s, arena, b1 ? img1_s : img_s, b1 ? img_bar1_s : img_bar_s,
                           smem_u32(&gb_gudone_bar), gudone_seen, next, !b1, gw_s, gw_par);
        ++pimg;
      } else {
        next = claim(arena, kCntDownTicket);
        shdown_tc_unit_producer(prodB, a, int(r / uint32_t(nblk)), pmma_s, pgsfull_s, psfa_s,
                                pbfull_s);
      }
      u = next;
    }
  }
}

// kNvfp4: the routed experts' page format; this segment builds the NVFP4 instances only (routed
// NVFP4 pages on tcgen05 units, the shared expert's MXFP8 pages on tcgen05 units). kLast is the
// instance of a call's last layer (chain_out == 0): it stores the other owners' attention-output
// slices into attn_out, runs the TAIL tasks that assemble the complete hidden / output rows and
// withholds the launch trigger; every other layer uses the plain instance, where those tests fold
// to false.
// Launch chain: the predecessor is the layer's receive call (the attention kernel on ranks 1..7,
// the index kernel on rank 0), which writes this call's epoch and use-count words in every CTA
// before that CTA's launch trigger and executes the grid wait before it exits. A producer thread
// executes the grid wait at entry and triggers the dependent launch; the consumers read only
// epoch-tagged records and released rows of the predecessor before their own wait, which precedes
// their first stores into hidden_states / output / aux (inside owner_tok, after the task's
// all-gather packets; after the OWNER loop in a CTA without an OWNER task), and every consumer
// thread executes it before it exits.
// The consumer warp that allocates (at entry, before the CTA barrier) and releases (at the exit)
// the CTA's TMEM: not warp 0, whose thread 0 runs the prologue and then NORM's first task.
constexpr int kTmemWarp = 1;
static_assert(kTmemWarp > 0 && kTmemWarp < kConsumerWarps, "a consumer warp other than thread 0's");
template <bool kNvfp4, bool kLast>
__device__ __forceinline__ void moeb_body(const MoeArgsMx &margs, uint8_t *dyn, int chain_out) {
  static_assert(kNvfp4, "this segment builds the NVFP4 instances only");
  constexpr bool nv = kNvfp4;
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = margs.peers[margs.rank];
  // The arena's epoch (the record tag) and its use count of the call's request count (the counter
  // targets' multiplier): advanced by the layer's receive call ahead of its launch trigger.
  uint32_t norm_pre0 = kNoTicket, xready0 = 0u; // thread 0: NORM's first ticket, first X-ready poll
  bool norm_copied = false; // thread 0: the first ticket's residual copy was issued in the prologue
  if (tid == 0) {
    // 1 <= B <= kMaxB and N = 8 B (so 8 <= N <= kTokCap, a multiple of 8): the counter set, the
    // use-count words and every token-major region are indexed by B and N; then the instance's own
    // request-count range (segment.h: a segment's instance serves only the calls of its range, so
    // each count's counter set has one writer).
    // The request table words and this CTA's epoch word are loaded first: their L2 round trips
    // overlap the barrier set-up below (the epoch word precedes the checks); the checks (before any
    // access of the call's per-B arena state), the use-count word of B and the arguments follow it.
    const int tokens_in = m3batch::table_n_tokens(margs.requests),
              requests_in = m3batch::table_n_requests(margs.requests);
    const uint32_t e_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    gb_epoch = kEpochUnpublished;
    gb_epoch_b = kEpochUnpublished;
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
    for (int b = 0; b < int(kSlotsB); ++b) {
      mbar_init(smem_u32(&gb_rb_full_bar[b]), 1);
      mbar_init(smem_u32(&gb_rb_gsfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_rb_bfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_rb_sfa_bar[b]), 4);
      mbar_init(smem_u32(&gb_rb_mma_bar[b]), 1);
    }
    mbar_init(smem_u32(&gb_nin_bar[0]), 1);
    mbar_init(smem_u32(&gb_nin_bar[1]), 1);
    mbar_init(smem_u32(&gb_nin_bar[2]), 1);
    mbar_init(smem_u32(&gb_xq_bar), 1);
#pragma unroll
    for (int b = 0; b < kRtBufs; ++b)
      mbar_init(smem_u32(&gb_rt_bar[b]), 1);
#pragma unroll
    for (uint32_t b = 0; b < kTaskSlots; ++b) {
      mbar_init(smem_u32(&gb_tfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_tfree_bar[b]), 1);
    }
    mbar_init(smem_u32(&gb_table_bar), 1);
    mbar_init(smem_u32(&gb_scan_bar), 1); // the table's scan and group map (one phase per call)
    mbar_init(smem_u32(&gb_dnimg_bar), 1);
    mbar_init(smem_u32(&gb_gudone_bar), 1);
    mbar_init(smem_u32(&gb_early_bar), 1);
    mbar_init(smem_u32(&gb_gath_full[0]), 1);
    mbar_init(smem_u32(&gb_gath_full[1]), 1);
    mbar_init(smem_u32(&gb_gath_free[0]), 1);
    mbar_init(smem_u32(&gb_gath_free[1]), 1);
    mbar_init(smem_u32(&gb_fin_bar), 1);
    mbar_init(smem_u32(&gb_perm_bar), 1); // the FIN order (fin_perm_lane), one phase per call
    mbar_init(smem_u32(&gb_rw_bar), 1);   // the CTA's NORM inputs landed (one phase per call)
    mbar_init(smem_u32(&gb_nd_bar), 1);   // the CTA's NORM task closed (one phase per call)
    mbar_fence_init();
    // gamma once per CTA (nin_bar[2], waited as nin_bar + 16 by norm_token_n): a plan constant.
    mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), margs.norm_weight, kH * 2,
             smem_u32(&gb_nin_bar[2]));
    m3batch::check_table_shape(tokens_in, requests_in);
    m3batch::seg::ThisRange::check_call(tokens_in, requests_in);
    const int tokens = m3batch::seg::ThisRange::n(tokens_in),
              requests = m3batch::seg::ThisRange::b(requests_in);
    gb_counters = m3moe::arena::counter_set_off(requests);
    // NORM's first ticket and the first X-ready poll (after the checks: the call's arena state):
    // their round trips overlap the use-count load below and the CTA barrier (phase_norm).
    norm_pre0 = claim(arena, kCntNormTicket);
    // The X-ready and use-count loads (and load_args) are issued before the claim's result is
    // used, so the three round trips overlap.
    xready0 = ld_relaxed_gpu(x_ready_line(margs.ia_arena, requests));
    const uint32_t eb_in = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(requests)) + cta);
    load_args(gb_args, margs, tokens, requests);
    // The first NORM ticket is broadcast through the task word by the CTA barrier below (one
    // writer, this thread; the word's next write is phase_norm's, behind its first task's closing
    // consumer barrier), so phase_norm's first task starts without a broadcast barrier.
    gb_word = norm_pre0;
    gb_rw_wait = norm_pre0 < uint32_t(tokens) ? 1u : 0u; // the NORM-input barrier is armed
    // The epoch and the use count of B (one writer, this thread), published before the barrier.
    epoch_publish(&gb_epoch, e_in);
    epoch_publish(&gb_epoch_b, eb_in);
    // When the prologue's X-ready poll already shows the call's rows released (the predecessor
    // finished them before this grid started), this thread acquires them here (fence.acquire.gpu,
    // then fence.proxy.async.global: its bulk copy reads them through the async proxy) and issues
    // its first NORM ticket's residual row copy right away (phase 0 of nin_bar + 8, as phase_norm's
    // first copy; the destination kNormResOff is untouched before phase_norm, the gamma copy lands
    // at kNormGammaOff). Otherwise nothing is waited here: phase_norm polls X-ready and copies, so
    // the CTA barrier (and the producer's router page loads behind it) never waits on X-ready.
    if (norm_pre0 < uint32_t(tokens) &&
        static_cast<int32_t>(xready0 - ia::x_ready_arrivals(tokens) * eb_in) >= 0) {
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[1]), kH * 2);
      bulk_g2s_hint(smem_u32(smem + moe::kNormResOff), margs.residual_in + size_t(norm_pre0) * kH,
                    kH * 2, smem_u32(&gb_nin_bar[1]), l2_evict_first()); // read once
      norm_copied = true;
    }
  }
  // TMEM: the CTA's 512 columns are allocated by consumer warp kTmemWarp (1) here, concurrently
  // with thread 0's prologue above (warp 0, whose thread 0 then starts NORM without the allocation
  // on its path); the allocating warp's tcgen05.fence::before_thread_sync (gu_tc_alloc), the
  // barrier below and the consumers' fence::after_thread_sync order the address store before every
  // reader. The same warp releases the columns at the exit.
  if (warp == kTmemWarp)
    moe::gu_tc_alloc(&gb_tmem); // the NVFP4 GU / Down units and the shared expert's tcgen05 units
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
    if (tid == kConsumerThreads) {
      const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
      Producer prod = make_producer(ring);
      producer_lane<nv>(prod, args, arena, epoch_get(&gb_epoch), smem);
    }
    if (warp == kGathWarp) {
      // The CTA's NORM task's stamp and kCntNormDone releases (see gb_nd_bar).
      if (*reinterpret_cast<const volatile uint32_t *>(&gb_rw_wait) != 0u) {
        mbar_wait(smem_u32(&gb_nd_bar), 0u);
        if (lane == 0) {
          Stamp::at(arena, norm_token_stamp(int(gb_nd_tok))).publish(epoch_get(&gb_epoch));
          red_release_gpu_add(cnt(arena, kCntNormDone), 1u);
        }
        __syncwarp();
      }
      gather_lane(arena, smem, lane);
      fin_perm_lane(smem, m3batch::seg::ThisRange::n(args.tokens), lane); // the FIN order
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
  Consumer cons{ring, 0u};
  const uint32_t epoch = epoch_get(&gb_epoch), epoch_b = epoch_get(&gb_epoch_b);
  consumer_sync();
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gb_tmem);
  const uint32_t mma_s = smem_u32(gb_mma_bar), gsfull_s = smem_u32(gb_gsfull_bar),
                 sfa_s = smem_u32(gb_sfa_bar), bfull_s = smem_u32(gb_bfull_bar);
  const uint32_t tfull_s = smem_u32(gb_tfull_bar), tfree_s = smem_u32(gb_tfree_bar);
  const int n = m3batch::seg::ThisRange::n(args.tokens); // the instance's range as an assumption
  const int nblk = (n + kRouterBlock - 1) / kRouterBlock;
  const bool shared = has_shared_expert(args);
  uint32_t k = 0; // task channel index
  // A task from the channel; kTaskEnd ends the phase.
  const auto recv = [&](uint32_t &word) {
    const uint32_t b = k % kTaskSlots;
    mbar_wait(tfull_s + 8u * b, (k / kTaskSlots) & 1u);
    word = gb_task[b].word;
  };
  const auto done_task = [&]() {
    consumer_sync();
    if (tid == 0)
      mbar_arrive(tfree_s + 8u * (k % kTaskSlots));
    ++k;
  };

  if (tid == 0)
    stamp(args, arena, cta, 0);
  // NORM
  delay_consumers(args.delay_ns, tid);
  phase_norm(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gb_nin_bar), &gb_word,
             last_layer, nv, norm_pre0, xready0, norm_copied);
  if (tid == 0)
    stamp(args, arena, cta, 1);
  // ROUTER (all tokens' n rows stored). tid 0 (kNormRowsTid) acquires them (kCntNormN, the n-row
  // word: relaxed poll + fence.acquire.gpu) and, being the thread that issues every bulk copy
  // of NORM's rows in this call (ROUTER's staging, the shared GU units' xq staging), executes
  // fence.proxy.async.global itself: the acquired generic writes of the other CTAs are ordered
  // before its async-proxy reads. kCntNormN covers the n rows (and residual_out), all that the
  // ROUTER reads; NORM's other outputs (the MXFP8 xq rows / scale bytes of the front-time units,
  // xq4 rows, residual_out for GU, OWNER / TAIL) are acquired through kCntNormDone ahead of the
  // front-time units or of TABLE (below). The other consumer threads read NORM's
  // rows only with ld.global.cg behind later barriers.
  if (tid == kNormRowsTid) {
    wait_count(arena, kCntNormN, uint32_t(n));
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  consumer_sync();
  {
    uint32_t rt_par = 0; // the staging barriers' next parities (bit b: buffer b)
    for (;;) {
      uint32_t job;
      recv(job);
      if (job == kTaskEnd) {
        done_task();
        break;
      }
      router_block(args, arena, epoch, job, smem, tid, lane, warp, ring, cons.item,
                   smem_u32(gb_rt_bar), rt_par);
      // The four pages' slots are read: their barriers advance (the slot protocol).
      consumer_sync();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t slot = (cons.item + uint32_t(p)) % uint32_t(kRingSlots);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_s + slot * 8u);
      }
      cons.item += 2u;
      done_task();
    }
  }
  // All of NORM's rows (kCntNormDone): kNormRowsTid's first relaxed load of the word is issued
  // here, behind the ROUTER loop, and consumed (re-polled until N, then fence.acquire.gpu and
  // fence.proxy.async.global) right before the consumer barrier ahead of TABLE (norm_done_acquire)
  // -- every reader of NORM's rows in this CTA past that point (GU / Down / OWNER / TAIL threads)
  // follows that barrier. A CTA with front-time units
  // consumes it ahead of them instead (kCntNormN does not cover the xq rows). Its round
  // trip overlaps ROUTE instead of preceding this CTA's ROUTE claims.
  uint32_t nd_pre = 0u;
  bool nd_done = false; // kNormRowsTid: kCntNormDone acquired (uniform use only by that thread)
  if (tid == kNormRowsTid)
    nd_pre = ld_relaxed_gpu(cnt(arena, kCntNormDone));
  const auto norm_done_acquire = [&] {
    if (tid == kNormRowsTid && !nd_done) {
      while (static_cast<int32_t>(nd_pre - uint32_t(n)) < 0) {
        __nanosleep(64);
        nd_pre = ld_relaxed_gpu(cnt(arena, kCntNormDone));
      }
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      nd_done = true;
    }
  };
  if (tid == 0)
    stamp(args, arena, cta, 2);
  uint32_t xq_use = 0; // gb_xq_bar phases: shared GU staging (front-time and GU phase), then the
                       // shared Down units' block image copies
  // A front-time shared GU unit (gu_early_units): published by the producer right after its
  // router jobs; when there is one it is the channel's next task (head ticket u = shared unit u,
  // whatever the table) and runs here, on ring A, before this CTA's ROUTE / TABLE. It reads
  // NORM's xq rows (kCntNormDone, acquired by kNormRowsTid right ahead of it) and its
  // ring pages only -- no table, no packed row, no route record. The ROUTER loop's generic accesses
  // of the big region and the fold precede the proxy fence + barrier below, ahead of the unit's xq
  // staging bulk copies; the unit's own reads complete before its closing barrier (done_task),
  // ahead of ROUTE's scratch and TABLE's segment counts (the ring: the unit released its four
  // ring-A slots, ring A takes no further copy, and the producer's ring-B copies follow the scan
  // barrier).
  {
    mbar_wait(smem_u32(&gb_early_bar), 0u);
    const uint32_t et = *reinterpret_cast<const volatile uint32_t *>(&gb_early_task);
    if (et != kNoTicket) {
      // The units read only NORM's xq rows and scale bytes, stored by every NORM task
      // after its kCntNormN release and before the closing barrier its kCntNormDone release
      // follows: kNormRowsTid acquires kCntNormDone (+ proxy fence) here, ahead of the barrier
      // below and the units' staging copies (its acquire ahead of TABLE is then done).
      norm_done_acquire();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      consumer_sync();
      // The producer's run of front-time units (the first == et), ended by kTaskEnd.
      for (;;) {
        uint32_t u;
        recv(u);
        if (u == kTaskEnd) {
          done_task();
          break;
        }
        shgu_tc_unit_consumer<GeoA>(cons, args, arena, int(u), smem, tid, lane, warp, tmem, mma_s,
                                    sfa_s, smem_u32(&gb_xq_bar), xq_use);
        // The octet's a_s of every block are stored (the unit's closing barrier): one arrival of
        // kShgTiles tiles per block word (a barrier between the arrivals: gb_lastarr is rewritten).
        for (int b = 0; b < nblk; ++b) {
          sh_block_arrive(args, arena, b, tid, true, uint32_t(kShgTiles));
          consumer_sync();
        }
        done_task();
      }
    }
  }
  // TABLE's bitmap words (build_table; in the GU fold region kTbmOff of the big
  // region, below ring B and above ROUTE's scratch, static_assert) are zeroed here, ahead of ROUTE:
  // the bytes are idle -- their earlier users, the ROUTER's staging buffers and the front-time
  // units' staging, are done (every async-proxy copy into them was waited on its barrier, every
  // read precedes the barriers ahead of this point) and nothing else writes them before the GU
  // phase -- and ROUTE's first barrier (below) orders these stores before build_table's atomicOr.
  {
    uint32_t *tbm = reinterpret_cast<uint32_t *>(smem + kTbmOff); // GU fold region
    for (int i = tid; i < 4 * kExperts; i += kConsumerThreads)
      tbm[i] = 0u;
  }
  // ROUTE. No completion counter: the TABLE reads nothing of this phase but the epoch-tagged route
  // records, which it polls on their tag (wait_rec_gpu), as FIN polls the weight records;
  // kCntRouteDone is not released or waited.
  {
    uint32_t pre =
        kNoTicket; // tid 0: the prefetched ticket (route_task ends with a consumer barrier)
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : claim(arena, kCntRouteTicket);
        pre = kNoTicket;
      }
      consumer_sync();
      const int t = int(gb_word);
      if (t >= n)
        break;
      if (tid == 0 && t + kGrid < n)
        pre = claim(arena, kCntRouteTicket);
      route_task(args, arena, epoch, t, smem, tid, lane, warp);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 3);
  // TABLE (right behind this CTA's ROUTE loop: build_table polls every token's route record on its
  // epoch tag)
  // (No PACK phase: the routed GU B blocks are gathered from NORM's xq4 rows by the gatherer
  // warp.)
  norm_done_acquire(); // NORM's rows, ordered for every reader by the barrier below
  consumer_sync();
  build_table<nv>(args, arena, epoch, smem, tid, lane, warp);
  if (tid == 0) {
    mbar_arrive(smem_u32(&gb_table_bar));
    stamp(args, arena, cta, 4);
  }
  if (tid == 0)
    stamp(args, arena, cta, 5);
  // The GU / Down phases' ring B (its own barrier set and item count from 0; the producer switches
  // at the same point of its item sequence).
  Consumer consB = cons;
  uint32_t cmma_s = mma_s, cgsfull_s = gsfull_s, csfa_s = sfa_s, cbfull_s = bfull_s;
  {
    consB.ring = Ring{smem_u32(smem + kRingBOff), smem_u32(gb_rb_full_bar), 0u};
    consB.item = 0u;
    cmma_s = smem_u32(gb_rb_mma_bar);
    cgsfull_s = smem_u32(gb_rb_gsfull_bar);
    csfa_s = smem_u32(gb_rb_sfa_bar);
    cbfull_s = smem_u32(gb_rb_bfull_bar);
  }
  // GU units
  // The routed GU unit whose epilogue is pending; at the GU phase's end only its fold runs
  // (gu_pend_fold) and gu_deferred marks its SwiGLU / group arrival / gudone for the Down phase's
  // first task (uniform over the consumer threads).
  GuPend pend;
  pend.valid = false;
  pend.mma_done = false;
  bool gu_deferred = false;
  {
    const uint32_t S = shared_gu_units(n, shared, nv), R = routed_gu_units(smem, nv, 0u);
    const uint32_t gh = gu_early_units(n, shared, nv); // the GU map's head (the front-time units)
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        if (pend.valid) {
          gu_pend_fold(pend, smem, tid, lane, warp, tmem, cmma_s);
          gu_deferred = true;
        }
        done_task();
        break;
      }
      uint32_t r;
      if (!gu_unit_of_ticket(u, S, R, gh, r)) {
        int q;
        const int e = group_expert(smem, int(r / 8u), q);
        const Group g = group_of(smem, e, q);
        gu_unit_consumer(consB, args, arena, epoch, g, int(r % 8u), smem, tid, lane, warp, tmem,
                         cmma_s, cgsfull_s, csfa_s, cbfull_s, pend);
        pend.g = g;
        pend.slab = int(r % 8u);
        pend.g1v = __ldg(args.g1 + e);
        pend.last = consB.item - 1u;
        pend.valid = true;
        pend.mma_done = false;
        pend.gid = int(r / 8u);
        pend.gs = __ldg(args.down_input_global + e);
      } else {
        // Every shared GU ticket is a front-time head ticket (E = S, static_assert at kShgUnits)
        // and the producer's GU loop starts at a ticket >= E: a trap guards it.
        __trap();
      }
      done_task();
    }
  }
  // The GU phase's smem (fold, B ring, shared-GU staging) is free: the Down image buffer, which
  // overlaps it, may now be filled by the producer's async-proxy copies (generic writes fenced).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  // gudone: here, or after the deferred epilogue (gu_pend_finish) when the last GU unit's SwiGLU /
  // group arrival were deferred to the Down phase (exactly one arrival per call either way).
  if (tid == 0 && !gu_deferred)
    mbar_arrive(smem_u32(&gb_gudone_bar));
  if (tid == 0)
    stamp(args, arena, cta, 6);
  // DOWN units (groups [0, dn_gw) in whole routed units, the rest in halves; FIN waits
  // dn_tok_pieces(t) pieces per token)
  const uint32_t dn_gw = dn_whole_groups(smem, nv, n, shared);
  bool fin_worker = false; // this CTA left the Down phase on a FIN worker ticket (uniform)
  {
    const uint32_t S = shared_down_units(n, shared, nv), R = routed_down_units(smem, nv, dn_gw);
    uint32_t img_use = 0; // routed Down units staged by this CTA (gb_dnimg_bar phases)
    int sh_img_blk = -1;  // the block whose shared Down image the staging rows hold (-1: none)
    // kShImgTid: the shared blocks whose image release it acquired (sh_blocks_try_acquire)
    uint32_t sh_acq_mask = 0u;
    const int sh_nblk = shared ? nblk : 0;
    // The previous task's releases not yet issued (DnRel): a routed unit's token pieces and
    // / or a shared unit's block word are issued by the next routed unit's idle warps 1..3, or
    // right before the next shared unit / at the phase end (all threads have passed the finished
    // task's closing barriers by then).
    DnRel rel;
    rel.list0 = 0u;
    rel.n = 0;
    rel.blk = -1;
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskFinWork) { // the phase ends here for this CTA, which then runs FIN tasks
        fin_worker = true;
        u = kTaskEnd;
      }
      if (gu_deferred) {
        // The CTA's first Down task: a routed unit runs the deferred GU epilogue on its idle
        // warps 1..3 (down_unit_consumer); any other task (a shared unit, which stages into the
        // fold's region, or the phase end) runs it here on all consumer threads first.
        uint32_t r0;
        if (u == kTaskEnd || dn_unit_of_ticket(nv, u, S, R, r0)) {
          gu_pend_finish(
              pend, arena, epoch, smem, tid, kConsumerThreads, [] { consumer_sync(); },
              smem_u32(&gb_gudone_bar));
          gu_deferred = false;
        }
      }
      if (u == kTaskEnd) {
        dn_rel_issue(arena, smem, rel, tid);
        rel.n = 0;
        rel.blk = -1;
        done_task();
        break;
      }
      uint32_t r;
      if (!dn_unit_of_ticket(nv, u, S, R, r)) {
        const DnUnit d = dn_unit_of(r, dn_gw);
        int q;
        const int e = group_expert(smem, d.gid, q);
        const Group g = group_of(smem, e, q);
        down_unit_consumer(consB, args, arena, g, d.sib, d.first, d.nitems, smem, tid, lane, warp,
                           tmem, cmma_s, cgsfull_s, csfa_s, cbfull_s, smem_u32(&gb_dnimg_bar),
                           smem_u32(&gb_nin_bar[2]), img_use, rel, gu_deferred ? &pend : nullptr,
                           epoch, smem_u32(&gb_gudone_bar), sh_nblk, sh_acq_mask);
        gu_deferred = false;
        ++img_use;
        rel.list0 = g.list0;
        rel.n = g.n;
        rel.blk = -1;
        // The unit ended with a consumer barrier, after every thread's read of the task word:
        // the task slot is released without done_task's second barrier.
        if (tid == 0)
          mbar_arrive(tfree_s + 8u * (k % kTaskSlots));
        ++k;
        continue;
      } else {
        // The block's image (shdown_tc_unit_consumer waits its release: the block's shared GU
        // units are done). Page-major: unit r = page pair r / nblk of block r % nblk on tcgen05:
        // the blocks' units of one page pair are adjacent shared tickets, so the later block's page
        // copies find the pages in L2. FIN waits for every block's shared Down units after the
        // Down phase.
        const int page = int(r / uint32_t(nblk)), blk = int(r % uint32_t(nblk));
        dn_rel_issue(arena, smem, rel, tid);
        rel.n = 0;
        rel.blk = -1;
        shdown_tc_unit_consumer(consB, args, arena, page, blk, smem, tid, lane, warp, tmem, cmma_s,
                                csfa_s, smem_u32(&gb_xq_bar), xq_use, sh_img_blk, sh_acq_mask);
        consumer_sync();
        rel.blk = blk; // released after done_task's barrier (deferred, see above)
      }
      done_task();
    }
  }
  // Every consumer thread fences the Down phase's generic smem writes (staged rows, ...) before
  // FIN's staging bulk copies overwrite [0, 5 x rows x 4 B) (tid 0, after the FIN loop's barrier).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (tid == 0)
    stamp(args, arena, cta, 7);
  // FIN (tasks = N x P, P owner ranges per token; plus K half tasks, see below)
  {
    // One owner range per token at every N (P = 1), so the completion-order splits below
    // (halves, quarters, eighths) cover N = 72 too.
    const int P = 1;
    // Halves (one owner range per token: P == 1): the last K tokens of the FIN order (the
    // tokens whose routed Down pieces complete last, the FIN workers' order) run as two tasks of
    // half the owner slices each, so that the tasks fill the grid's wave (N + K = kGrid) and the
    // tail tokens' FIN (staging copies, sums, RS records) is split over two CTAs. Tickets [0, (N -
    // K) P) are the other tokens' tasks; ticket (N - K) P + j is half j & 1 (owners 4 (j & 1) .. +
    // 3) of order position N - K + j / 2. A function of N only (the same in every CTA).
    const int K = P == 1 ? (kGrid - n < n ? kGrid - n : n) : 0;
    // Quarters: the tail's latest K4 = K / 6 tokens of the order (the last Down completions) run as
    // four tasks of two owner slices each, the K2 = K - 3 K4 tokens before them as halves, the
    // rest whole: (N - K2 - K4) P + 2 K2 + 4 K4 = N + K tasks for P == 1, the halves' wave.
    const int K4 = K / 6;      // tokens in four parts (the last K4 of the order)
    const int K2 = K - 3 * K4; // tokens in halves, right before them
    // Eighths: the wave's spare tasks (kGrid - N - K: 4 at N = 72, none from N = 75 on, where N + K
    // = kGrid) split the latest K8 of the quartered tokens into eight one-owner tasks each (+4
    // tasks per token), still one wave: N + K + 4 K8 <= kGrid.
    static_assert(kWorld == 8, "a token's four quarter tasks become eight one-owner tasks");
    const int K8 = P == 1 ? min(K4, (kGrid - n * P - K) / 4) : 0;
    const int tasks = n * P + K + 4 * K8;
    uint32_t fin_k = 0u;      // FIN tasks of this CTA so far (gb_fin_bar's phase parity)
    uint32_t pre = kNoTicket; // tid 0: the prefetched ticket (fin_token has a consumer barrier
                              // after its loads)
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : claim(arena, kCntFinTicket);
        pre = kNoTicket;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= tasks)
        break;
      if (tid == 0 && task + kGrid < tasks)
        pre = claim(arena, kCntFinTicket);
      int t, o0, o1;
      // Tokens [0, n - K2 - K4) whole (P parts), [n - K2 - K4, n - K4) halves, [n - K4, n)
      // quarters (two owner slices each); n - K2 - K4 + 2 K2 + 4 K4 = n + K2 + 3 K4 = n + K tasks.
      const int head = (n - K2 - K4) * P;
      if (task < head) {
        t = task / P;
        const int p = task % P;
        o0 = kWorld * p / P;
        o1 = kWorld * (p + 1) / P;
      } else if (task < head + 2 * K2) { // halves: P == 1
        const int j = task - head;
        t = n - K2 - K4 + j / 2;
        o0 = (j & 1) * (kWorld / 2);
        o1 = o0 + kWorld / 2;
      } else if (task < head + 2 * K2 + 4 * (K4 - K8)) { // quarters: P == 1
        const int j = task - head - 2 * K2;
        t = n - K4 + j / 4;
        o0 = (j & 3) * (kWorld / 4);
        o1 = o0 + kWorld / 4;
      } else { // eighths (one owner slice each): P == 1, the order's last K8 tokens
        const int j = task - head - 2 * K2 - 4 * (K4 - K8);
        t = n - K8 + j / kWorld;
        o0 = j % kWorld;
        o1 = o0 + 1;
      }
      // FIN tickets in the tokens' completion order (gb_perm_bar: the gatherer's one phase).
      if (fin_k == 0u)
        mbar_wait(smem_u32(&gb_perm_bar), 0u);
      t = int(smem[kTabMiscOff + uint32_t(t)]);
      fin_token(args, arena, epoch, t, o0, o1, tid, dn_tok_pieces(smem, t, dn_gw), shared, smem,
                fin_k & 1u, smem_u32(&gb_table_bar));
      if (o0 == 0) // the discard: one task per token (the one holding owner 0)
        fin_dead_discard(arena, smem, t, tid);
      ++fin_k;
      // One wave (tasks <= kGrid, tail_parts and the halves): every CTA that is not a FIN worker
      // claims exactly one ticket and the workers claim until the tickets run out, so the claims
      // cover every task; no second claim of a non-worker (its round trip would sit between the
      // task and the OWNER phase).
      if (tasks <= kGrid && !fin_worker) // a FIN worker claims until the tickets run out
        break;
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 8);
  // The grid wait before the first stores into hidden_states / output (the predecessor's
  // readers of the hand-over buffers are complete), then the launch trigger: inside owner_tok,
  // after its all-gather packets; a CTA without an OWNER task waits after the OWNER loop (every
  // consumer thread waits before TAIL's stores and before it exits).
  bool pred_waited = false; // uniform over the consumer threads
  // OWNER (tasks = N x P, P page ranges of the slice per token)
  delay_consumers(args.delay_ns, tid);
  // Every thread's read of the FIN loop's last task word precedes tid 0's first OWNER ticket store.
  consumer_sync();
  // The CTA's kCntExit arrival (see the exit) is made right after its last access of a per-call
  // counter word: the barrier behind its single OWNER claim (one-wave OWNER phase, not the call's
  // last layer) or behind its single TAIL claim (one-wave TAIL phase, last layer); otherwise at the
  // exit. OWNER / TAIL tasks access no counter word (RS records, AG packets and headers,
  // residual_out, hidden / output / aux), so the deciding CTA's reset cannot meet them; the
  // arrival's round trip overlaps the task instead of following it.
  bool exit_arrived = false; // uniform over the consumer threads
  {
    const int P = 1;          // one OWNER task per token: the CTAs finishing FIN last take none
    uint32_t pre = kNoTicket; // tid 0: the prefetched ticket (owner_tok has a consumer barrier
                              // after its polls)
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : claim(arena, kCntOwnerTicket);
        pre = kNoTicket;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (!last_layer && n * P <= kGrid) {
        if (tid == 0)
          gb_exit = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
        exit_arrived = true;
      }
      if (task >= n * P)
        break;
      if (tid == 0 && task + kGrid < n * P)
        pre = claim(arena, kCntOwnerTicket);
      int t = task / P;
      const int p = task % P;
      // OWNER tickets in the FIN completion order (fin_perm_lane's bytes at kTabMiscOff,
      // gb_perm_bar's one phase; a CTA without a FIN task waits it here).
      mbar_wait(smem_u32(&gb_perm_bar), 0u);
      t = int(smem[kTabMiscOff + uint32_t(t)]);
      owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P, kDownPagesPerSlice * (p + 1) / P,
                smem, tid, last_layer);
      pred_waited = true;
      // One wave: one claim per CTA covers every task (as in FIN); a second claim's round trip
      // would follow the call's last OWNER task on its way to the exit.
      if (n * P <= kGrid)
        break;
    }
    if (!pred_waited) { // no OWNER task in this CTA: the grid wait here
      fused_pred_wait();
      if (!last_layer && tid == 0)
        pdl_launch_dependents();
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 9);
  // TAIL (the call's last layer; tasks = N x P, P record ranges per token)
  if (last_layer) {
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    // Every thread's read of the OWNER loop's last task word precedes tid 0's first TAIL ticket
    // store.
    consumer_sync();
    for (;;) {
      if (tid == 0)
        gb_word = claim(arena, kCntTailTicket);
      consumer_sync();
      const int task = int(gb_word);
      if (n * P <= kGrid && !exit_arrived) {
        if (tid == 0)
          gb_exit = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
        exit_arrived = true;
      }
      if (task >= n * P)
        break;
      const int t = task / P, p = task % P;
      tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
      consumer_sync();
      if (n * P <= kGrid) // one wave: one claim per CTA covers every task (as in FIN)
        break;
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 10);
  // Exit: the last CTA of the call (kCntExit completes a multiple of kGrid) resets the per-call
  // lines of the request count's counter set for the next call.
  tc_fence_before();
  consumer_sync();
  // The arrival is acq_rel (gpu scope) by tid 0 after a consumer barrier (here, or the one behind
  // the CTA's last ticket claim, see OWNER): it releases every consumer thread's earlier accesses
  // of the call's counter words (its counter arrivals, e.g. the deferred Down piece releases, its
  // ticket claims and piece polls), and the deciding arrival (the kGrid-th of the call) acquires
  // every other CTA's. The clearing threads are ordered after that acquire by the barrier below
  // (they do not rely on fences of their own). Here its round trip overlaps the TMEM release.
  if (!exit_arrived && tid == 0)
    gb_exit = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
  {
    // The CTA allocated its TMEM at entry (warp kTmemWarp): every tcgen05 access of
    // the consumers precedes the barrier above (each thread's tcgen05.fence::before_thread_sync,
    // then the barrier, then the allocating warp's fence::after_thread_sync).
    if (warp == kTmemWarp) {
      tc_fence_after();
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                   "r"(moe::kTcCols)
                   : "memory");
    }
  }
  consumer_sync();
  if ((*reinterpret_cast<const volatile uint32_t *>(&gb_exit) + 1u) % uint32_t(kGrid) == 0u) {
    uint32_t *lines = cnt(arena, 0);
    for (int i = tid; i < kCntPerCall * int(m3moe::arena::kCounterLine / 4); i += kConsumerThreads)
      lines[i] = 0u;
    for (int i = tid; i < kTokCap; i += kConsumerThreads)
      down_tok_word(arena, i)[0] = 0u;
    for (int i = tid; i < (kTokCap + kRouterBlock - 1) / kRouterBlock; i += kConsumerThreads)
      sh_blk_word(arena, i)[0] = 0u;
    for (int i = tid; i < arena::kDnImgGroupsCap; i += kConsumerThreads)
      group_done_word(arena, i)[0] = 0u;
    for (int i = tid; i < arena::kBlocksCap; i += kConsumerThreads)
      sh_q_word(arena, i)[0] = 0u;
    if (tid == 0)
      cnt(arena, kCntNormN)[0] = 0u; // the NORM n-row word
  }
}

} // namespace moeb
} // namespace m3moe
