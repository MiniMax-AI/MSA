#pragma once
// Expert-major MoE layer for N = 8 B tokens (B <= 64) on the TP8 node: the same weights, page
// formats, tcgen05 MMA tiles and record formats as the token-parallel layer of the single-request
// module (tp8/ia_moe_q8_tp7/csrc/include/sm103/moe_moe_mxfp8_ops.cuh, "the token-parallel layer"
// below; the operators and constants shared with it are in moe_moe_mxfp8_ops.cuh of this root),
// organised by expert, not by token. One persistent kernel of kGrid CTAs x 384 threads; the
// phases below hand out their tasks through device-side tickets (moeb::Counter, the lines of the
// call's request count's counter set), so any CTA runs any task, and the per-call counters are
// reset at the call's end (exit_arrive / per_call_reset; the OWNER / TAIL ticket lines by their
// last claims). The call's token count N and request count B come from the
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
//   TABLE   every CTA: the (expert -> tokens) lists, groups of <= 32 tokens, packed-row offsets.
//   (no PACK phase in this copy: each routed GU unit's producer gathers its group's rows of NORM's
//           xq4 images into the K-page-major layout the tcgen05 B descriptor reads, per K page.)
//   GU      one unit per (expert, slab, group): 28 K pages of the slab against the group's
//           xq4 rows (N = the group's padded width), h records per (token, selection); then
//           one unit per (shared-expert tile, 64-token block) on MXFP8 pages (mma.sync).
//   DOWN    one unit per (expert, sibling slab, group): the 14 page pairs against the group's
//           h quantized to NVFP4 per (token, expert), FP32 partials into the token's slots; then
//           one unit per (shared-expert page, 64-token block).
//   FIN     one task per (token, owner slice): the four selections' partials weighted and summed
//           in selection order plus the shared expert's, as RS records to the owner rank.
//   OWNER   one task per (token, page pair of the owner slice): the eight ranks' records summed
//           in a fixed order, BF16, hidden / output rows, the all-gather packets.
//   TAIL    one task per (token, page pair of another owner's slice): the all-gather packets
//           into this rank's hidden / output rows.
// This segment copy builds the NVFP4 instances only (moeb_q8_tp7<true, *>): MXFP8 routed experts
// with a shared expert run on the whole-range module, the dense-FFN layers on this copy's dense
// kernel (moe_dense_body.cuh). A layer without a shared expert (sh_gu_pages == sh_down_pages ==
// nullptr) has no shared GU / Down units and FIN adds +0 in its place.
// This segment copy (B = 33 .. 64) runs several phases on tcgen05 where the list above says
// mma.sync: ROUTER jobs are (64-token block, 64-expert group, K split) MMA chains with A in TMEM
// (router_tc_job); the shared-expert GU units are (128-row block, 64-token block) tcgen05 units
// (rgu_tc_unit_*<true>) and every shared Down unit runs on tcgen05 (rdown_tc_unit_*<true>).
// Arithmetic of this segment copy (the whole-range root, csrc/moe, is its tolerance reference, not
// a bitwise one): ROUTE and every routed and shared SwiGLU use the exact sigmoid_f32 of
// moe_m3_quant.cuh (__fdiv_rn(1, 1 + expf(-x)), out of line), and the dense-FFN kernel the same
// sigmoid (moe_dense_prims.cuh). The tcgen05 phases above accumulate in FP32 chains (K112 router,
// K448 GU, K320 Down) that are promoted into FP32 registers in K order, a different summation order
// from the root's mma.sync folds: the router logits (and so a top-4 choice between near-equal
// experts), h and the Down partials agree with the root within rounding, not bitwise.
#include "moe_m3_pdl.cuh"
#include "moe_moe_mxfp8_ops.cuh"
#include "segment.h"

namespace m3moe {
namespace moeb {

using namespace moe; // the operators and constants shared with the token-parallel layer

// ---- shared memory: the token-parallel layer's layout plus the expert table after the ring -----
constexpr uint32_t kTableOff = moe::kDynamicSmemBytes;
constexpr uint32_t kTabCountOff = kTableOff;                        // [kExperts] u32
constexpr uint32_t kTabEoffOff = kTabCountOff + kExperts * 4;       // [kExperts + 1] u32
constexpr uint32_t kTabGbaseOff = kTabEoffOff + (kExperts + 1) * 4; // [kExperts + 1] u32
constexpr uint32_t kTabSbOff = kTabGbaseOff + (kExperts + 1) * 4;   // [kExperts + 1] u32
constexpr uint32_t kTabListOff = kTabSbOff + (kExperts + 1) * 4;    // [kGroupsCap] u16
constexpr uint32_t kTabPosOff = kTabListOff + kGroupsCap * 2;       // [kGroupsCap] u16
constexpr uint32_t kTabEntOff = kTabPosOff + kGroupsCap * 2;        // [kGroupsCap] u16
constexpr uint32_t kTabMiscOff = kTabEntOff + kGroupsCap * 2;       // [32] u32
// NORM's shared-memory scratch in this kernel (its own placement, not the token-parallel layer's
// kNormXOff / kNormResOff / kNormGammaOff / kRedOff): the x row and the residual row in the third
// router B buffer's bytes (never staged: rt_nbb == 2) over the fold / route / reduction scratch,
// idle at the front; gamma at the table (the router readout's combine rows and the table come
// after this CTA's NORM); the reduction words in misc words 0 .. 15 (TABLE's scan words, unused
// until TABLE; the router's words 16 .. 23, 28, 30 are not touched). None of them overlaps the
// router's B buffers 0 and 1 [kBigOff, kBigOff + 2 x 28672), so the producer stages its first
// router job's n rows as soon as the job's 64-token block is normed, without waiting for this CTA's
// own NORM tokens (rt_job_producer; N % 64 == 8 calls, whose 32256-B B buffers reach the x row,
// still wait gb_norm_bar).
constexpr uint32_t kEmNormXOff = moe::kBigOff + 2u * 28672u;            // [kH] bf16
constexpr uint32_t kEmNormResOff = kEmNormXOff + uint32_t(kH) * 2u;     // [kH] bf16
constexpr uint32_t kEmNormGammaOff = kTableOff;                         // [kH] bf16
constexpr uint32_t kEmNormRedOff = kTabMiscOff;                         // [16] f32
static_assert(kEmNormXOff % 16u == 0u && kEmNormResOff % 16u == 0u && kEmNormGammaOff % 16u == 0u &&
                  kEmNormResOff + uint32_t(kH) * 2u <= moe::kRingOff &&
                  kEmNormGammaOff + uint32_t(kH) * 2u <= kTabMiscOff,
              "NORM scratch: x / residual rows below the ring past the router's two B buffers, "
              "gamma inside the table arrays, the reduction words in misc words 0 .. 15");
// The small ring geometry's barrier region (kSmSlots slots: the routed Down items, down_unit_*):
// kSmBarSets sets of kSmSlots mbarriers each (the GU geometry's set layout): set 0 full (per
// slot), set 3 drain and set 4 mma (per pair bank, see kDnAccBanks); sets 1 and 2 are not used.
constexpr int kSmSlots = 5;
// The routed Down pairs (kDownKPages items, the K halves, per pair) complete in kDnAccBanks banks:
// pair q (cumulative over the geometry's items, q = item / kDownKPages) commits once, after its
// second half, to mma[q % kDnAccBanks], and the four drain warps arrive on drain[q % kDnAccBanks]
// after their last read of its accumulator (column block pair & 3 of the unit: inside a unit, pair
// q - kDnAccBanks used the same block; a unit's first pairs follow the previous unit's closing
// barrier). The banks fit the sets' kSmSlots entries, and a slot's previous item lies at most
// kDnAccBanks pairs back.
constexpr uint32_t kDnAccBanks = 4;
static_assert(kDownKPages == 2 && kDnAccBanks <= kSmSlots &&
                  kSmSlots <= int(kDnAccBanks) * kDownKPages,
              "the half-item ring fits within the completion window");
constexpr uint32_t kSmBarOff = (kTabMiscOff + 128 + 7u) & ~7u;
constexpr uint32_t kSmBarSets = 5;
// The shared expert's tcgen05 GU units (rgu_tc_*, see there): the quarter-page ring geometry's
// barriers after the small sets: kTnSlots full barriers (one per slot), then per slice buffer
// (0 / 1) cfree (the eight consumer warps' release), mdone (the slice's tcgen05.commit) and bfull
// (the slice's token rows landed); then the tcgen05 Down units' pair geometry (rdown_tc_*): per
// pair slot (0 / 1) dfull (tx), dcfree (the eight consumer warps), dmdone (tcgen05.commit).
constexpr int kTnSlots = 16;
constexpr uint32_t kTnBarOff = kSmBarOff + kSmBarSets * uint32_t(kSmSlots) * 8u;
constexpr uint32_t kTnBarCount = uint32_t(kTnSlots) + 6u + 6u; // + the Down pair geometry's
                                                               // dfull / dcfree / dmdone x 2
// The token order of the FIN / OWNER / TAIL tickets (fin_order_build): a bitmap over the 4 N list
// positions marking each token's last entry, the bitmap words' exclusive prefix counts, the order.
constexpr uint32_t kFinWords = uint32_t(kGroupsCap) / 32u;
constexpr uint32_t kFinBitsOff = kTnBarOff + kTnBarCount * 8u; // [kFinWords] u32
constexpr uint32_t kFinPreOff = kFinBitsOff + kFinWords * 4u;  // [kFinWords] u32
constexpr uint32_t kFinOrderOff = kFinPreOff + kFinWords * 4u; // [kTokCap] u16
// The NVFP4 Down phase's group order (dn_order_build): kDnOrdOff [k] = the group scheduled k-th,
// kDnPosOff [gid] = the first position of group gid's entries in the Down-ordered entry list, in
// the table's count words (kTabCountOff: unused by build_table, whose counts come from its
// segment bitmaps; consumer warp 1 writes the order behind the table barrier). G =
// sum_e ceil(n_e / kGroupCap) <= kExperts + kTopExperts kTokCap / kGroupCap groups.
constexpr int kDnOrdCap = kExperts + kTopExperts * kTokCap / kGroupCap; // 448
constexpr uint32_t kDnOrdOff = kFinOrderOff + uint32_t(kTokCap) * 2u;   // [kDnOrdCap] u16
constexpr uint32_t kDnPosOff = kTabCountOff;                            // [kDnOrdCap] u16
static_assert(kTopExperts * kTokCap < 65536 && kDnOrdCap < 65536 &&
                  uint32_t(kDnOrdCap) * 2u <= uint32_t(kExperts) * 4u,
              "u16 group ids and positions; the positions fit the table's count words");
// The tcgen05 ROUTER's barrier set (rt_bar): 16 quarter-page full barriers, cfree / mdone per A
// buffer, bfull / bdone per B buffer.
constexpr uint32_t kRtBarOff = (kDnOrdOff + uint32_t(kDnOrdCap) * 2u + 7u) & ~7u;
constexpr uint32_t kRtBarCount = 26u;
// The expert of every group id ([kDnImgGroupsCap] u16), filled by build_table next to gbase:
// group_expert reads a group's expert with one shared load on every GU / Down unit's decode, in the
// producer and in the consumers (no search over the 385 prefix entries).
constexpr uint32_t kGrpExpOff = kRtBarOff + kRtBarCount * 8u;
// The routed GU units' ring geometry (kGuSlots slots: the small geometry's five in the ring
// region plus a sixth below it, see kGuSlot5Off): its five barrier sets (full / gsfull / bfull /
// sfa / mma, kGuSlots mbarriers each, in this order) after the group expert ids, at the end of the
// dynamic shared memory.
constexpr int kGuSlots = 6;
constexpr uint32_t kGuBarOff = (kGrpExpOff + uint32_t(arena::kDnImgGroupsCap) * 2u + 7u) & ~7u;
constexpr uint32_t kDynamicSmemBytes = kGuBarOff + kSmBarSets * uint32_t(kGuSlots) * 8u;
static_assert(kDynamicSmemBytes <= 232448 - 1024,
              "expert-major smem fits beside the static arrays (<= 896 B in every instance)");
static_assert(kGrpExpOff % 4u == 0u && arena::kDnImgGroupsCap <= kDnOrdCap &&
                  arena::kDnImgGroupsCap < 65536 && kExperts < 65536,
              "u16 expert ids per group id");
static_assert(kTopExperts * kTokCap == kGroupsCap, "entry tables");
static_assert(uint32_t(kConsumerWarps) * kExperts * 4u <= m3moe::kRingBytes,
              "segment counts in the idle ring");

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
// The counter lines of the call: line id of the request count's set.
__shared__ size_t gb_counters; // arena offset of the call's counter set (counter_set_off(B))
__device__ __forceinline__ uint32_t *cnt(uint8_t *arena, int id) {
  return reinterpret_cast<uint32_t *>(arena + gb_counters +
                                      size_t(id) * m3moe::arena::kCounterLine);
}
// Counter lines of this copy beyond the common assignment of moe_m3_abi.h (0..31 tickets and done
// counts, 64..95 word arrays), all in the reserved lines 96..127:
//   96         kCntNormBlk    NORM completions per 64-token block (words 0 .. 7)
//   97 .. 112  kCntFinClaim   FIN claim word of token t (word t & 31 of line 97 + t / 32)
//   113        kCntSelBits    the call's selected-expert bitmap (words 0 .. 11, a cache hint)
//   114        kCntNRowRead   ROUTER n-row read counts per (64-token block, K split)
// Each is 0 at a call's start and zeroed by per_call_reset (the producer warp of the CTA whose
// kCntExit arrival completes the call, while the grid runs OWNER / TAIL). Lines 32..63 and
// 115..127 stay free in this copy.
// Line kReservedLine0 (96) of the call's counter set, words 0 .. 7: the NORM completions of each
// 64-token block (target min(64, N - 64 b)); the ROUTER jobs of block b acquire only their block's
// word. Reset at the call's end with the other per-call lines.
constexpr int kCntNormBlk = m3moe::arena::kReservedLine0;
static_assert((kTokCap + kRouterBlock - 1) / kRouterBlock <= 32, "one word per block in the line");
// Lines kReservedLine0 + 1 .. + kTokCap / 32 of the call's counter set: the FIN claim word of token
// t (word t & 31 of line kCntFinClaim + t / 32). 0 at the call's start. Bit q claims the token's
// FIN part q (owner slice q, kFinTailParts = 8 parts): a whole-token FIN (an early FIN of a routed
// Down unit's warps 1..3, or a whole FIN-loop ticket) is run by the one thread whose atom.cas turns
// the word from 0 to kFinClaimAll; a FIN-loop part ticket (the FIN order's last fin_half_tail(N)
// tokens) runs part q when its atom.or finds bit q clear (so neither a whole claim nor another
// part's ticket can overlap it, and a whole claim never takes a token one of whose parts is
// claimed). Every (token, part) is run exactly once. Reset at the call's end with the other
// per-call lines.
constexpr int kCntFinClaim = m3moe::arena::kReservedLine0 + 1;
// Selected-expert bitmap of the call (counter line 113, words 0 .. kExperts / 32 - 1): ROUTE ORs
// each token's four experts in (relaxed RMW); read only as a cache hint (the front's L2 prefetch of
// the first GU wave, producer_lane); zeroed by per_call_reset (exit_arrive).
constexpr int kCntSelBits = m3moe::arena::kReservedLine0 + 1 + kTokCap / 32;
constexpr int kSelWords = kExperts / 32;
static_assert(kCntSelBits < m3moe::arena::kCounterLines && kExperts % 32 == 0 &&
                  kSelWords * 4 <= int(m3moe::arena::kCounterLine),
              "the bitmap is one reserved line past the FIN claim words");
static_assert(kCntFinClaim + kTokCap / 32 <= m3moe::arena::kCounterLines && kTokCap % 32 == 0,
              "one FIN claim word per token in the reserved lines");
// Line kReservedLine0 + 2 + kTokCap / 32 (114; line 113 holds the selected-expert bitmap,
// kCntSelBits) of the call's counter set, words blk x kRouterSplits + split: the ROUTER jobs that
// finished reading the n rows of (64-token block blk, K split split) (kRtGroups = 6 jobs, one
// per 64-expert group); the job whose arrival completes the count discards those rows
// (router_nrow_discard). 0 at the call's start, zeroed by per_call_reset (exit_arrive).
constexpr int kCntNRowRead = m3moe::arena::kReservedLine0 + 2 + kTokCap / 32;
static_assert(kCntNRowRead < m3moe::arena::kCounterLines && kCntNRowRead > kCntSelBits &&
                  ((kTokCap + kRouterBlock - 1) / kRouterBlock) * kRouterSplits <=
                      int(m3moe::arena::kCounterLine / 4),
              "one reserved line past the bitmap holds a word per (64-token block, K split)");
__device__ __forceinline__ uint32_t claim(uint8_t *arena, int id) {
  return atomicAdd(cnt(arena, id), 1u);
}
// The producer runs on all 32 lanes of its warp (warp-uniform control flow and values: ptxas then
// needs no per-instruction election loop for the bulk copies' uniform operands). Every side effect
// happens once: the mbarrier arrivals and bulk copies are issued by the elected lane (elect.sync,
// full mask: the same lane every time), the ticket claims by lane 0 and broadcast, and a value read
// from memory that steers the control flow is broadcast from lane 0 (p_bcast).
__device__ __forceinline__ uint32_t p_bcast(uint32_t v) { return __shfl_sync(0xffffffffu, v, 0); }
__device__ __forceinline__ uint32_t p_claim(uint8_t *arena, int id) {
  uint32_t v = 0u;
  if ((threadIdx.x & 31u) == 0u)
    v = claim(arena, id);
  return p_bcast(v);
}
// The claim's atomic by lane 0 without waiting for its value (lane 0's register): a shared unit's
// producer issues it before the unit's copies and broadcasts it (p_bcast) behind them.
__device__ __forceinline__ uint32_t p_claim_issue(uint8_t *arena, int id) {
  uint32_t v = 0u;
  if ((threadIdx.x & 31u) == 0u)
    v = claim(arena, id);
  return v;
}
// The producer's wait for its consumers' end of NORM (gb_norm_bar, one phase per call): a
// non-blocking test with a sleep between tests, so that the waiting producer warp (sub-partition 3)
// leaves the issue slots to NORM warp 3 (and warp 7) while the CTA norms its tokens.
__device__ __forceinline__ void p_wait_norm(uint32_t bar) {
  for (;;) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], 0;"
                 "\n\tselp.u32 %0, 1, 0, P1;\n\t}"
                 : "=r"(ok)
                 : "r"(bar)
                 : "memory");
    if (ok != 0u)
      return;
    __nanosleep(32);
  }
}
__device__ __forceinline__ void p_arrive(uint32_t bar) {
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; "
               "@e mbarrier.arrive.shared::cta.b64 _, [%0]; }" ::"r"(bar)
               : "memory");
}
__device__ __forceinline__ void p_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; "
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1; }" ::"r"(bar),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void p_bulk_g2s(uint32_t dst_smem, const void *src, uint32_t bytes,
                                           uint32_t bar) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, "
      "[%3]; }" ::"r"(dst_smem),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void p_bulk_g2s_hint(uint32_t dst_smem, const void *src, uint32_t bytes,
                                                uint32_t bar, uint64_t policy) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4; }" ::"r"(dst_smem),
      "l"(src), "r"(bytes), "r"(bar), "l"(policy)
      : "memory");
}
// A slot's copies between two of the producer's waits in ONE inline-PTX block with one elect.sync
// (the same elected lane as the per-copy helpers above): the same mbarrier arrivals and bulk
// copies, operands and order, without a separate election and operand moves per copy. Routed GU
// page, scale side (gsfull): expect_tx(scales + SFB), the page's A scales (L2 hint) at dst + kPay,
// the group's SFB block at dst + kSfb.
template <uint32_t kPay, uint32_t kScl, uint32_t kSfb>
__device__ __forceinline__ void p_gu_scales(uint32_t dst, const uint8_t *page, uint32_t bar,
                                            uint64_t policy, const uint8_t *sfb_src,
                                            uint32_t sfb_bytes) {
  asm volatile(
      "{ .reg .pred e; .reg .b32 tx, d1, d2; .reg .b64 s1; elect.sync _|e, 0xffffffff; "
      "add.u32 tx, %5, %6; add.u32 d1, %0, %7; add.s64 s1, %1, %7; add.u32 d2, %0, %8; "
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], tx; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[d1], [s1], %6, [%2], %3; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[d2], [%4], %5, [%2]; }" ::"r"(dst),
      "l"(page), "r"(bar), "l"(policy), "l"(sfb_src), "r"(sfb_bytes), "n"(kScl), "n"(kPay),
      "n"(kSfb)
      : "memory");
}
// Routed GU page, code side: expect_tx(full, codes), the page's codes (L2 hint) at dst;
// expect_tx(bfull, B bytes), the group's B page at bdst.
template <uint32_t kCode>
__device__ __forceinline__ void p_gu_codes(uint32_t dst, const uint8_t *page, uint32_t full,
                                           uint64_t policy, uint32_t bdst, const uint8_t *bsrc,
                                           uint32_t bbytes, uint32_t bfull) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; "
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %8; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %8, [%2], %3; "
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%7], %6; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%4], [%5], %6, [%7]; }" ::"r"(dst),
      "l"(page), "r"(full), "l"(policy), "r"(bdst), "l"(bsrc), "r"(bbytes), "r"(bfull), "n"(kCode)
      : "memory");
}
// L2 prefetch of [src, src + bytes) by the elected lane (no shared-memory destination, no
// barrier: a cache hint only; bytes a multiple of 16).
__device__ __forceinline__ void p_prefetch_l2(const void *src, uint32_t bytes) {
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; "
               "@e cp.async.bulk.prefetch.L2.global [%0], %1; }" ::"l"(src),
               "r"(bytes)
               : "memory");
}
// This CTA's share (kGrid equal 16-B aligned pieces, in pieces of at most 32 KB) of a region of
// `total` bytes, prefetched into L2.
__device__ __forceinline__ void p_prefetch_l2_share(const uint8_t *base, size_t total, int cta) {
  const size_t per = ((total + size_t(kGrid) - 1) / size_t(kGrid) + 15u) & ~size_t(15);
  size_t b0 = size_t(cta) * per;
  const size_t b1 = b0 + per < total ? b0 + per : total;
#pragma unroll 1
  for (; b0 < b1; b0 += 32768u) {
    const size_t len = b1 - b0 < 32768u ? b1 - b0 : 32768u;
    p_prefetch_l2(base + b0, uint32_t(len) & ~15u);
  }
}
// Ticket loops of the consumers: NORM and ROUTE (the latter only while kGrid tickets remain
// behind the current one) claim the CTA's next ticket while the current task runs (tid 0 holds one
// ticket; kNoTicket: none); FIN / OWNER / TAIL claim at the loop's top. Every loop that holds a
// ticket has a consumer barrier between the threads' reads of the broadcast word and its rewrite.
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
__device__ __forceinline__ uint32_t *sh_blk_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShBlk) + blk;
}
__device__ __forceinline__ uint32_t *fin_claim_word(uint8_t *arena, int tok) {
  return cnt(arena, kCntFinClaim + (tok >> 5)) + (tok & 31);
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
// Cache hint: the 128-B line at p (128-B aligned) of an arena scratch region is dead for the rest
// of the call -- L2 drops it without writing it back. Issued only after the line's last reader in
// the call completed (each discard point states its lines' last reader); the next call rewrites
// every byte before reading.
__device__ __forceinline__ void l2_discard(const void *p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}
// Keep completed FC2 image bytes readable until the next use of the workspace.
__device__ __forceinline__ void release_down_image_line(const void *p) {
  asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(p) : "memory");
}


// The NVFP4 image of n (the token-parallel layer's norm_token_nvfp4 with the N-token row pitch).
// The row amax's warp partial (red[8 + warp]) is stored by the caller (norm_token_nvfp4_part)
// ahead of its MXFP8 image work, so the shuffles and the barrier's wait overlap that work.
__device__ __forceinline__ void norm_token_nvfp4_part(const float (&n_amax)[4], float (&bmax)[4],
                                                      float *red, int lane, int warp, bool active) {
  if (active) {
    float m = fmaxf(fmaxf(n_amax[0], n_amax[1]), fmaxf(n_amax[2], n_amax[3]));
    m = warp_max(m);
    if (lane == 0)
      red[8 + warp] = m;
    // The 16-element blocks' maxima (lane pairs), which need no row value.
#pragma unroll
    for (int i = 0; i < 4; ++i)
      bmax[i] = fmaxf(n_amax[i], __shfl_xor_sync(0xffffffffu, n_amax[i], 1));
  }
}
__device__ __forceinline__ void norm_token_nvfp4_n(uint8_t *arena, int t, const float (&z)[32],
                                                   const float (&bmax)[4], float *red, int tid,
                                                   int lane, int warp, bool active) {
  if (active) {
    named_sync(3, kG);
    float amax = red[8];
#pragma unroll
    for (int w = 1; w < kG / 32; ++w)
      amax = fmaxf(amax, red[8 + w]);
    const float s = nvfp4_row_scale(amax), inv_s = nvfp4_inv_row_scale(s);
    uint8_t *row = arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t sf = nvfp4_block_scale(bmax[i], inv_s);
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

// NORM of token t (the token-parallel layer's norm_token with the N-token arena as destination):
// z = x + r, residual_out = BF16(z), rs = torch's reciprocal-root statistic, n = BF16((z rs)
// (1 + gamma)) -> the BF16 row (router), the MXFP8 image xq / scales (shared expert), the NVFP4
// image xq4 (routed experts); the rows x (kEmNormXOff), r (kEmNormResOff) and gamma
// (kEmNormGammaOff) are in smem (gamma behind nin_bar + 16; r landed: the caller waited the token's
// phase of nin_bar + 8).
// The tcgen05 B rows of the shared GU units (rgu_tc_*): every token's MXFP8 row, per K448 slice s
// (14 groups) and 8-token block one canonical K-major 64-byte-swizzle block of kTnBlkBytes =
// 3584 B: seven 512-B atoms [token 8][64 B], atom a = groups 2 a, 2 a + 1 of the slice (their 32
// elements each in natural K order), the blocks slice-major: block (s, t / 8) at
// kXq + (s N / 8 + t / 8) x 3584, so that a slice of a run of consecutive tokens starting at a
// multiple of 8 is one contiguous copy. 16 x N / 8 x 3584 = 7168 N bytes: the N-token footprint of
// arena::kXq (per-call scratch of this kernel, rewritten by NORM for t < N before the kCntNormDone
// acquire of every reader).
constexpr int kTnGroups = 14;
constexpr uint32_t kTnBlkBytes = 3584;
static_assert(
    kTnGroups * 16 == kG && kTnBlkBytes == 8u * 2u * kTnGroups * 16u &&
        m3moe::arena::kXqTok == size_t(kH),
    "16 slices of 14 groups; one block = 8 tokens x 448 B; the region's N-token footprint");
// The tcgen05 router's B rows (the BF16 n rows, arena::kNSplit), router-chunk-major per K split s:
// router chunk r (K chunks 28 r .. 28 r + 27 of 8 elements), 8-token block t / 8: one 3584-B block
// at n_split_off(s, 0) + (r N / 8 + t / 8) x 3584 in the canonical K-major 64-byte-swizzle layout:
// seven 512-B atoms [token 8][64 B] (K 32 a .. + 31), token r's K chunk c of an atom at
// 16 B x (c ^ ((r >> 1) & 3)) of its 64-B row, so NORM's row store touches 224 lines per split
// (the no-swizzle layout: 896). 3584 N <= 3600 N bytes per split (no byte past N); a router chunk
// of a run of 8-token blocks is one contiguous copy.
constexpr int kRtKChunks = kRouterK / 8; // 224 K chunks of 8 elements per split
constexpr int kRtChunkKChunks = 28;      // K chunks per router chunk (224 K)
constexpr uint32_t kRtNBlk = 3584u;      // a router chunk of one 8-token block
static_assert(kRtKChunks == 8 * kRtChunkKChunks && kRtNBlk == uint32_t(kRtChunkKChunks) * 128u &&
                  kRtNBlk <= 8u * uint32_t(arena::kNSplitPitch) / 8u,
              "eight router chunks per split; a split's N tokens fit its N-token footprint");
__device__ __forceinline__ size_t rt_nrow_off(int n, int split, int t, int kchunk) {
  const int kc = kchunk % kRtChunkKChunks, r = t & 7;
  return arena::n_split_off(split, 0) +
         (size_t(kchunk / kRtChunkKChunks) * size_t(n / 8) + size_t(t / 8)) * kRtNBlk +
         size_t(kc / 4) * 512u + size_t(r) * 64u + size_t(((kc & 3) ^ ((r >> 1) & 3)) * 16);
}
// The thread's per-call parts of its NORM store offsets (norm_token_n; functions of tid and N only,
// computed once per call): rt = rt_nrow_off(N, i, t, tid) - n_split_off(i, 0) -
// norm_rt_tok_off(t, tid); xq = the offset in the kXq layout above of the 16-B half (tid & 3) >> 1
// of token t's group 56 i + tid / 4, plus 8 (tid & 1), less kXq, 1792 N i and norm_xq_tok_off(t,
// tid) (group / 14 = 4 i + (tid / 4) / 14: 56 i is a multiple of 14).
__device__ __forceinline__ uint32_t norm_rt_off(int n, int tid) {
  return uint32_t(tid / kRtChunkKChunks) * uint32_t(n / 8) * kRtNBlk +
         uint32_t((tid % kRtChunkKChunks) / 4) * 512u;
}
// The token part of thread tid's n-row store (K chunk tid of the split, rt_nrow_off): the token's
// 8-token block, its 64-B row of the atom and the swizzled 16-B chunk (tid % 28 % 4 = tid & 3).
__device__ __forceinline__ uint32_t norm_rt_tok_off(int t, int tid) {
  const uint32_t r = uint32_t(t & 7);
  return uint32_t(t / 8) * kRtNBlk + r * 64u + ((uint32_t(tid & 3) ^ ((r >> 1) & 3u)) << 4);
}
__device__ __forceinline__ uint32_t norm_xq_off(int n, int tid) {
  const int q = tid >> 2;
  return uint32_t(q / kTnGroups) * uint32_t(n / 8) * kTnBlkBytes +
         uint32_t((q % kTnGroups) / 2) * 512u + 8u * uint32_t(tid & 1);
}
// The token part of thread tid's kXq store (the layout above): 8-token block, the token's 64-B
// atom row and the swizzled 16-B chunk c = 2 ((tid / 4) % 14 & 1) + ((tid >> 1) & 1).
__device__ __forceinline__ uint32_t norm_xq_tok_off(int t, int tid) {
  const uint32_t r = uint32_t(t & 7);
  const uint32_t c = 2u * (uint32_t((tid >> 2) % kTnGroups) & 1u) + (uint32_t(tid >> 1) & 1u);
  return uint32_t(t / 8) * kTnBlkBytes + r * 64u + ((c ^ ((r >> 1) & 3u)) << 4);
}
static_assert(kRtNBlk == kTnBlkBytes && 56 % kTnGroups == 0 && kG / 4 == 56 &&
                  size_t(kTokCap / 8) * kRtNBlk * 8u < (size_t(1) << 31),
              "the router and MXFP8 tcgen05 B rows share the 8-token block geometry; 32-bit parts");
// kNv: the instance's routed-expert format (NVFP4 in this segment; moeb_q8_tp7<true, ..>).
template <bool kNv>
__device__ __forceinline__ void
norm_token_n(const Args &a, uint8_t *arena, uint32_t epoch, int t, uint8_t *smem, int tid, int lane,
             int warp, uint32_t nin_bar_s, const void *next_res, uint32_t rt_off, uint32_t xq_off) {
  float *red = reinterpret_cast<float *>(smem + kEmNormRedOff);
  const bool active = tid < kG;
  const uint32_t rt_tok = norm_rt_tok_off(t, tid), xq_tok = norm_xq_tok_off(t, tid);

  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kEmNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + kEmNormResOff + elem0 * 2);
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; j += 2)
        norm_sum_sq_quad(xw[j], xw[j + 1], rw[j], rw[j + 1], z[8 * i + 2 * j], z[8 * i + 2 * j + 1],
                         z[8 * i + 2 * j + 2], z[8 * i + 2 * j + 3], zsq[j], zsq[j + 1]);
    }
  }
  // rs: every active thread forms it from the seven warp sums behind the reduction's barrier (the
  // same adds in the same order and the same rsqrt in every thread, so every thread holds the same
  // bits without a broadcast barrier); tid 0 publishes it.
  float factor = 0.f;
  // (1 + gamma) of the thread's 32 elements, RN(1 + gamma) from the BF16 gamma row (16-B smem
  // loads; gamma landed behind nin_bar + 16, waited before the NORM loop): no row value, so
  // formed ahead of the rs barrier below (the same values the n loop uses).
  float g1[32];
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    // residual_out = BF16(z), straight from the registers (16-B stores, coalesced per warp), ahead
    // of the rs barrier (z is final here); the closing consumer barrier and kNormPubTid's norm
    // stamp / counter releases publish them like the image stores below.
    uint16_t *yrow = reinterpret_cast<uint16_t *>(a.residual_out) + size_t(t) * kH;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint4 *>(yrow + elem0) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 gv =
          *reinterpret_cast<const uint4 *>(smem + kEmNormGammaOff + (8 * tid + 1792 * i) * 2);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        g1[8 * i + 2 * q] = __fadd_rn(1.f, bf16_lo(gw[q]));
        g1[8 * i + 2 * q + 1] = __fadd_rn(1.f, bf16_hi(gw[q]));
      }
    }
    // The residual row's readers (every active thread's loads above, before this barrier) order
    // their generic reads before the async-proxy copy that overwrites it (tid 0, behind the
    // barrier) by this proxy fence.
    fence_proxy_async();
    named_sync(3, kG);
    {
      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      factor = gemma_rs_mean(mean, kRmsNormEps);
    }
    if (tid == 0)
      publish_norm_factor(arena, t, factor, epoch);
  }
  // Pipelined NORM: the residual row of the CTA's next token (next_res, nullptr if none) is copied
  // into the residual buffer here, behind the reduction's barrier above (every reader's loads of
  // this token's residual row precede it, ordered before the copy by their proxy fences; no other
  // access of the row follows); it lands while this token's images are computed and is waited at
  // the next task's phase of nin_bar + 8. Warp 7 (no arithmetic, no access of the residual / x row
  // or red[] here) is in neither barrier; it meets the active warps again at the task's closing
  // barrier, which precedes every x-row store of the next token (norm_row_finish).
  if (tid == 0 && next_res != nullptr) {
    mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
    bulk_g2s(smem_u32(smem + kEmNormResOff), next_res, kH * 2, nin_bar_s + 8);
  }

  const float rs = factor;
  float n_amax[4] = {0.f, 0.f, 0.f, 0.f};
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // (1 + gamma) of the chunk's eight elements: g1 [8 i ..], formed ahead of the rs barrier.
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // RN(RN(z rs) (1 + gamma)) per element, two elements per paired multiply (mul2_rn).
        float n0, n1;
        mul2_rn(n0, n1, z[8 * i + 2 * j], z[8 * i + 2 * j + 1], rs, rs);
        mul2_rn(n0, n1, n0, n1, g1[8 * i + 2 * j], g1[8 * i + 2 * j + 1]);
        nw[j] = pack_bf16x2(n0, n1);
        z[8 * i + 2 * j] = bf16_lo(nw[j]);
        z[8 * i + 2 * j + 1] = bf16_hi(nw[j]);
        n_amax[i] = fmaxf(n_amax[i], fmaxf(fabsf(z[8 * i + 2 * j]), fabsf(z[8 * i + 2 * j + 1])));
      }
      // The BF16 row n for the router (the router of the token-parallel layer recomputes these
      // values from x, r, rs and gamma; the same products and rounding), split-major in the
      // tcgen05 router's B layout (rt_nrow_off): elements 1792 i + 8 tid .. + 7 of K split i are
      // K chunk tid of token t's row in its router chunk's 64-byte-swizzle K-major atoms.
      *reinterpret_cast<uint4 *>(arena + arena::n_split_off(i, 0) + size_t(rt_off + rt_tok)) =
          make_uint4(nw[0], nw[1], nw[2], nw[3]);
    }
  }

  // The NVFP4 row amax's warp partial first (the same values; read behind the barrier in
  // norm_token_nvfp4_n, after the MXFP8 image below).
  float bmax[4] = {0.f, 0.f, 0.f, 0.f};
  norm_token_nvfp4_part(n_amax, bmax, red, lane, warp, active);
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
        // RN(z mul) per element (paired), the four E4M3 codes in one word (e4m3x4_from_f32: the
        // bytes of e4m3x2(z0, z1) | e4m3x2(z2, z3) << 16).
        float q0, q1, q2, q3;
        mul2_rn(q0, q1, z[z0], z[z0 + 1], mul, mul);
        mul2_rn(q2, q3, z[z0 + 2], z[z0 + 3], mul, mul);
        words[j] = e4m3x4_from_f32(q0, q1, q2, q3) & mask;
      }
      const int group = 56 * i + (tid >> 2), quarter = tid & 3;

      // The MXFP8 row into the tcgen05 B rows of the shared GU units (arena::kXq) in natural K
      // order (elements 8 quarter .. + 7 of the group = bytes 8 (quarter & 1) .. + 7 of K chunk
      // quarter >> 1), the order of the GU pages' A fragments.
      *reinterpret_cast<uint2 *>(arena + m3moe::arena::kXq +
                                 size_t(uint32_t(i) * 1792u * uint32_t(a.tokens) + xq_off +
                                        xq_tok)) = make_uint2(words[0], words[1]);
      if (quarter == 0)
        arena[m3moe::arena::kXqScales + size_t(t) * m3moe::arena::kXqScalesTok + group] =
            uint8_t(mx_scale_byte(e));
    }
  }

  // The NVFP4 row image xq4 (the routed GU units' B / SFB source; the named barrier inside is
  // CTA-uniform).
  norm_token_nvfp4_n(arena, t, z, bmax, red, tid, lane, warp, active);
  // Every thread's stores of the token precede this barrier; the token's publications (its stamp
  // and the two counters) are issued by thread kNormPubTid behind it (norm_publish, deferred by
  // phase_norm, or behind the NORM phase's closing barrier for the CTA's last token).
  consumer_sync();
}
// Token t's NORM publications (kNormPubTid, after a consumer barrier that follows every store of
// the token's NORM): the proxy fence (consumers copy the rows through the async proxy behind their
// acquire), then ONE release fence for the three publications (the norm stamp, kCntNormDone, the
// token block's word): fence.acq_rel.gpu followed by relaxed writes is a release pattern of the PTX
// memory model, so every write is a release of the token's stores (cumulative over the barrier),
// and the three publications share one fence.
__device__ __forceinline__ void norm_publish(uint8_t *arena, uint32_t epoch, int t) {
  fence_proxy_async_global();
  fence_acq_rel_gpu();
  st_relaxed_gpu(Stamp::at(arena, norm_token_stamp(t)).word, epoch);
  red_relaxed_gpu_add(cnt(arena, kCntNormDone), 1u);
  red_relaxed_gpu_add(cnt(arena, kCntNormBlk) + t / kRouterBlock, 1u);
}

// ---- NORM task: the attention output row of token t from the IA arena's all-gather records ----
// The eight owners' records of the token (ia::inbox2_off) into the x row at kNormXOff (records are
// polled on the epoch tag); the call's last layer also stores the other owners' slices into
// attn_out (this rank's slice is the attention kernel's).
// Split in two so that tid 0's deferred publications of the previous token overlap this token's
// record round trip (phase_norm): norm_row_issue loads this thread's records (record i = tid + 256
// j of the token's kWorld x kNormRecs, one 16-B load each); norm_row_finish re-polls the ones whose
// tag is not this call's epoch (self-validating records: data and tag in one 16-B record, single
// 16-B loads) and stores the rows.
constexpr int kNormRecs = ia::kAgRecPerTok;
constexpr int kNormRecPer = (kWorld * kNormRecs + kConsumerThreads - 1) / kConsumerThreads;
// The thread that issues a normed token's publications (norm_publish): the first thread of warp 7,
// which takes no part in the token's NORM arithmetic (tid < kG).
constexpr int kNormPubTid = kG;
static_assert(kG % 32 == 0 && kNormPubTid < kConsumerThreads,
              "a consumer thread outside the active NORM warps");
// Record i = owner kNormRecs + r of token t: ia::inbox2_off is linear in i (owner-major records of
// 16 B), so the address is the token's first record plus 16 i.
static_assert(ia::inbox2_off(0u, 1, 0, 0) - ia::inbox2_off(0u, 0, 0, 0) ==
                      size_t(kNormRecs) * 16u &&
                  ia::inbox2_off(0u, 0, 0, 1) - ia::inbox2_off(0u, 0, 0, 0) == 16u &&
                  ia::inbox2_off(1u, kWorld - 1, 3, kNormRecs - 1) ==
                      ia::inbox2_off(1u, 0, 3, 0) + (size_t(kWorld) * kNormRecs - 1u) * 16u,
              "a token's records of one bank are consecutive 16-B records, owner-major");
__device__ __forceinline__ const uint8_t *norm_rec_addr(const Args &a, uint32_t epoch, int t,
                                                        int i) {
  return a.ia_arena + ia::inbox2_off(epoch, 0, t, 0) + size_t(i) * 16u;
}
// The x-row decode of this thread's records (record i = tid + 256 j of every token; a function of
// tid only, computed once per call): bits 0..14 the byte offset of the record's first element in
// the x row (2 elem, elem = owner kOwnerRows + 32 g + 6 (r - 6 g), g = r / 6), bit 15 a short
// record (r % 6 == 5: one bf16 pair), bits 16.. the owner; 0 for i past the token's records.
// Division-free: (owner, r) of record tid, then stepped by 256 = kNormRecs + 88 (one wrap at
// most); g = r / 6 as (171 r) >> 10 (exact for r < 168). Less cold code before the first token.
__device__ __forceinline__ void norm_rec_decode(int tid, uint32_t (&dec)[kNormRecPer]) {
  constexpr int kGrp = ia::kAgRecPerGroup;
  static_assert(kGrp == 6 && kNormRecs == 168 && kConsumerThreads == 256, "decode constants");
  int owner = tid >= kNormRecs ? 1 : 0, r = tid - owner * kNormRecs;
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int g = (r * 171) >> 10, rr = r - g * kGrp;
    const int elem = owner * ia::kOwnerRows + g * 32 + rr * 6;
    dec[j] = tid + j * kConsumerThreads < kWorld * kNormRecs
                 ? uint32_t(elem * 2) | (rr == kGrp - 1 ? 0x8000u : 0u) | (uint32_t(owner) << 16)
                 : 0u;
    r += kConsumerThreads - kNormRecs;
    ++owner;
    if (r >= kNormRecs) {
      r -= kNormRecs;
      ++owner;
    }
  }
}
static_assert(2 * kH <= 0x8000, "x-row byte offsets fit 15 bits");
// An all-gather record into a row (three bf16 pairs, or one for a short record), its shortness
// decoded (norm_rec_decode).
__device__ __forceinline__ void put_rec_d(uint32_t *dst, bool short_rec, uint64_t lo, uint64_t hi) {
  dst[0] = uint32_t(lo);
  if (!short_rec) {
    dst[1] = uint32_t(lo >> 32);
    dst[2] = uint32_t(hi);
  }
}
__device__ __forceinline__ void norm_row_issue(const Args &a, uint32_t epoch, int t, int tid,
                                               uint64_t (&lo)[kNormRecPer],
                                               uint64_t (&hi)[kNormRecPer]) {
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kWorld * kNormRecs)
      ld_rec(norm_rec_addr(a, epoch, t, i), lo[j], hi[j]);
  }
}
__device__ __forceinline__ void norm_row_finish(const Args &a, uint32_t epoch, int t, uint8_t *smem,
                                                int tid, bool out_slices,
                                                const uint32_t (&dec)[kNormRecPer],
                                                uint64_t (&lo)[kNormRecPer],
                                                uint64_t (&hi)[kNormRecPer]) {
  constexpr int kTotal = kWorld * kNormRecs;
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j)
    if (tid + j * kConsumerThreads < kTotal)
      pending |= 1u << j;
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 0; j < kNormRecPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
#pragma unroll
    for (int j = 0; j < kNormRecPer; ++j)
      if ((miss >> j) & 1u)
        ld_rec(norm_rec_addr(a, epoch, t, tid + j * kConsumerThreads), lo[j], hi[j]);
    pending = miss;
  }
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kTotal) {
      const uint32_t xb = dec[j] & 0x7fffu;
      const bool short_rec = (dec[j] & 0x8000u) != 0u;
      put_rec_d(reinterpret_cast<uint32_t *>(smem + kEmNormXOff + xb), short_rec, lo[j], hi[j]);
      if (out_slices && int(dec[j] >> 16) != a.rank)
        put_rec_d(reinterpret_cast<uint32_t *>(
                      reinterpret_cast<uint8_t *>(a.attn_out + size_t(t) * kH) + xb),
                  short_rec, lo[j], hi[j]);
    }
  }
}

// The NORM phase on the consumer warps: tokens claimed one at a time (kCntNormTicket); per token
// the residual row is bulk-copied by tid 0 (nin_bar + 8), the attention row decoded by all, then
// norm_token_n. The residual rows are released by the attention kernel's X-ready counter lines of
// the call's request count's set (ia::x_ready_arrivals(N) arrivals per call on each replica line;
// the IA arena carries the same use count as this arena).
template <bool kNv>
__device__ __forceinline__ int phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                          uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                          int warp, uint32_t nin_bar_s, uint32_t *task_word,
                                          bool last_layer, uint32_t xr0, int cap) {
  // cap (CTA-uniform): the most NORM tokens this CTA claims in the call (the front balance of
  // moeb_body: kNormEarlyCap for a CTA whose first ROUTER job is one of the first kRtEarlyJobs,
  // otherwise no cap). Every token is still normed once: the other CTAs claim on until a claim
  // returns past N.
  const int n = a.tokens;
  uint32_t pre = kNoTicket; // tid 0: the prefetched ticket
  uint32_t use = 0;
  // The last normed token, its publications not yet issued (norm_publish; the same value in every
  // thread, issued by thread kNormPubTid).
  int pub_t = -1;
  // Pipelined NORM: the records (registers lo / hi) and the residual row (the residual buffer) of
  // the CTA's next token are in flight while the current token is normed. The CTA's first token:
  // its ticket (claimed at the kernel's entry, an atomic on this grid's own per-call ticket line,
  // pre-wait rule: records, counters and smem of its own grid, whose reset by the slot's previous
  // user completed before this kernel started), stored to *task_word by tid 0 ahead of the caller's
  // barrier behind the TMEM allocation (moeb_body), which publishes it to every thread; then its
  // record loads (epoch-tagged records: issued before tid 0's X-ready acquire, which orders the
  // residual rows and, through the barrier below, every thread's x-row decode).
  int t = int(*task_word);
  uint64_t lo[kNormRecPer], hi[kNormRecPer];
  if (t < n)
    norm_row_issue(a, epoch, t, tid, lo, hi);
  // The thread's per-call record decode and store offsets (functions of tid and N only).
  uint32_t dec[kNormRecPer];
  norm_rec_decode(tid, dec);
  const uint32_t rt_off = norm_rt_off(n, tid), xq_off = norm_xq_off(n, tid);
  if (tid == 0) {
    // X rows released (every replica line; the first suffices): the value loaded at entry (xr0),
    // re-polled while short, then the acquire (before the first residual copy below).
    const uint32_t *line =
        reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(a.requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    uint32_t v = xr0;
    while (static_cast<int32_t>(v - ia::x_ready_arrivals(n) * epoch_b) < 0) {
      __nanosleep(32);
      v = ld_relaxed_gpu(line);
    }
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if (t < n) {
      // NORM claims its next ticket right after reading the current one in every round, the last
      // one included: there the prefetched claim usually returns past N, so the
      // CTA leaves NORM without a claim round trip after its last token.
      pre = cap <= 1 ? uint32_t(n) : claim(arena, kCntNormTicket);
      mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
      bulk_g2s(smem_u32(smem + kEmNormResOff), a.residual_in + size_t(t) * kH, kH * 2,
               nin_bar_s + 8);
    }
  }
  // Gamma landed (every thread observes the copy's phase, also a CTA without a NORM token: the
  // barrier is reused by the Down phase's second image buffer).
  mbar_wait(nin_bar_s + 16, 0);
  // Every thread's x-row decode and (last layer) attn_out slice stores stay behind tid 0's X-ready
  // acquire (the records' loads above are in flight meanwhile).
  consumer_sync();
  int done = 0; // tokens of this CTA started so far (cap: the claim cap of the front balance)
  while (t < n) {
    ++done;
    // Token t's records (issued one task earlier) into the x row; then the next ticket (tid 0's
    // prefetched claim) to every thread behind the barrier that also ends the x-row stores.
    norm_row_finish(a, epoch, t, smem, tid, last_layer, dec, lo, hi);
    if (tid == 0) {
      *task_word = pre != kNoTicket ? pre : (done >= cap ? uint32_t(n) : claim(arena, kCntNormTicket));
      pre = kNoTicket;
    }
    consumer_sync();
    const int t2 = int(*task_word);
    if (t2 < n && tid == 0 && done + 1 < cap)
      pre = claim(arena, kCntNormTicket);
    // The previous token's publications (its stores precede the barrier that ended its
    // norm_token_n), by thread kNormPubTid of warp 7 (no part in the token's NORM arithmetic, so
    // its release fence overlaps the active warps' work), before its own record loads of t2.
    if (tid == kNormPubTid && pub_t >= 0)
      norm_publish(arena, epoch, pub_t);
    // Token t2's records, in flight while token t is normed (lo / hi were consumed above).
    if (t2 < n)
      norm_row_issue(a, epoch, t2, tid, lo, hi);
    // The residual row's readers (the active threads) wait its phase; warp 7 neither reads it nor
    // meets the active warps between this task's first and closing barriers, so it must not test a
    // parity that tid 0's next copy (issued behind the active warps' barrier) may already have
    // flipped twice.
    if (tid < kG)
      mbar_wait(nin_bar_s + 8, use & 1u);
    ++use;
    // Ends with a consumer barrier behind every thread's reads of task_word, the x / residual rows
    // and the reduction words and behind every store of the token; issues t2's residual copy.
    norm_token_n<kNv>(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s,
                      t2 < n ? a.residual_in + size_t(t2) * kH : nullptr, rt_off, xq_off);
    pub_t = t;
    t = t2;
  }
  // The CTA's last token (-1: none) is published by the caller behind the barrier that ends the
  // NORM phase (moeb_body), so that the CTA's entry into ROUTER does not wait its release fence.
  return pub_t;
}

constexpr int kRtGroupTiles = 8;                        // expert tiles per job
constexpr int kRtGroups = kRouterTiles / kRtGroupTiles; // 3 groups of 128 experts
constexpr int kRouterBlockJobs =
    kRtGroups * kRouterSplits;                           // (group, split) jobs per 64-token block
constexpr int kRtChunks = 8;                             // K chunks of 224 per job
constexpr int kRtKSteps = 14;                            // K16 steps per chunk
constexpr uint32_t kRtSlotBytes = kRouterPageBytes / 4u; // 7168: a quarter page of one tile
constexpr uint32_t kRtNBlkBytes = 3584u;                 // a chunk of one 8-token block
constexpr uint32_t kRtBBufBytes = 8u * kRtNBlkBytes;     // 28672: a chunk of 64 tokens
constexpr uint32_t kRtBBufs = 3u; // B buffer space; chunk gs uses buffer gs % rt_nbb = gs & 1
// TMEM columns: A buffers [0, 224) (buffer b at 112 b, K16 step i at + 8 i), accumulators
// [224, 512) (accumulator 2 b + s2 at 224 + 72 (2 b + s2), 72 columns each: chunk gs's step half
// s2, gs & 1 = b).
constexpr uint32_t kRtACol = 0u, kRtABufCols = 112u, kRtDCol = 224u, kRtDCols = 72u;
// Tail rule (any N with N % 64 == 8, e.g. B = 33, 41, 49, 57): the last 8 tokens join the block
// before them (one 72-token job block: 9 eight-token blocks, N = 72 MMAs), so no router job wave
// serves 8 tokens alone (24 jobs streaming the whole gate for 8 tokens; at N = 392 a second wave).
// Such a call stages B in 32256-B buffers (other calls: 28672 B; two at every N: chunk gs & 1),
// accumulators 72 columns apart (4 x 72 = [224, 512)), the readout's combine rows 72 floats apart
// (64 x 72 x 4 B below the misc words); warp half 1 also holds the 72-token block's columns
// 64..71 (racc8).
constexpr uint32_t kRtTailBBufBytes = 9u * 3584u; // 32256: a chunk of 72 tokens
__device__ __forceinline__ bool rt_tail(int n) { return (n & 63) == 8; }
// Two B buffers at every N (B buffer gs & 1, the A slot set's index): the A slot sets bound the
// chunk pipeline at two chunks anyway, and a constant count keeps the per-chunk buffer index and
// parity (warp 0's issue path, the producer) to a mask and a shift.
__device__ __forceinline__ uint32_t rt_nbb(int) { return 2u; }
__device__ __forceinline__ uint32_t rt_bstride(int n) {
  return rt_tail(n) ? kRtTailBBufBytes : 8u * 3584u;
}
static_assert(2u * kRtTailBBufBytes <= moe::kRingOff, "tail buffers fit below the ring");
static_assert(kRtGroups * kRtGroupTiles == kRouterTiles && kRouterBlockJobs == 12 &&
                  kRtChunks * kRtKSteps * 16 == kRouterK && kRtSlotBytes == kRtKSteps * 512u &&
                  kRouterPagesPerTile == 8 && kRouterPageK == 4 * kRtKSteps * 16 &&
                  kRtNBlkBytes == uint32_t(kRtKSteps) * 2u * 128u &&
                  kRtKChunks == 2 * 8 * kRtKSteps,
              "a job: 8 expert tiles x 8 quarter pages; a chunk = 14 K16 steps = 28 K chunks");
static_assert(16u * kRtSlotBytes <= m3moe::kRingBytes && kRtBBufs * kRtBBufBytes <= moe::kRingOff,
              "router pages fit the ring and token buffers fit below it");
static_assert(kRtACol + 2u * kRtABufCols <= kRtDCol && kRtDCol + 4u * kRtDCols <= 512u &&
                  kRtABufCols == uint32_t(kRtKSteps) * 8u && kTokTile == 8 && kRtKSteps % 2 == 0,
              "TMEM: two A buffers (14 K16 steps x 8 columns) and four 72-column accumulators");
// The router's barriers (dynamic smem kRtBarOff): full slot i (i < 16; 1 arrival + tx), cfree 16 +
// b (the eight consumer warps) and mdone 18 + b (tcgen05.commit) of A buffer / slot set b = gs & 1,
// bfull 20 + b3 (1 arrival + tx) and bdone 23 + b3 (tcgen05.commit) of B buffer b3 = gs % rt_nbb
// (= gs & 1: two of the three buffers are used).
static_assert(kRtBarCount == 16u + 2u + 2u + 2u * kRtBBufs,
              "16 full, 2 cfree, 2 mdone, 3 bfull, 3 bdone");
// Router B descriptor: K-major, 64-B swizzle (mode 4), LBO unused (1), SBO 3584; blocks start on
// 512-B boundaries (base offset 0); K16 step i at atom i / 2, byte 32 (i & 1).
__device__ __forceinline__ uint64_t tc_desc_sw64(uint32_t addr, uint32_t sbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) |
         (uint64_t((sbo & 0x3FFFFu) >> 4) << 32) | (uint64_t(1) << 46) | (uint64_t(4) << 61);
}
static_assert(kRtNBlk % 512u == 0u && kRtBBufBytes % 512u == 0u && kRtTailBBufBytes % 512u == 0u &&
                  moe::kBigOff % 512u == 0u,
              "every 8-token block of a router B buffer starts on a 512-B swizzle boundary");
__device__ __forceinline__ uint32_t rt_bar(const uint8_t *smem, uint32_t i) {
  return smem_u32(smem + kRtBarOff) + 8u * i;
}
// Router job decode: job = blk x 24 + 4 g + split (block-major: the early blocks, which NORM
// finishes first, come first).
struct RtJob {
  int blk, g, split, t0, t1;
};
__device__ __forceinline__ RtJob rt_job(int job, int tokens) {
  RtJob r;
  r.blk = job / kRouterBlockJobs;
  const int tj = job % kRouterBlockJobs;
  r.g = tj >> 2;
  r.split = tj & 3;
  r.t0 = r.blk * kRouterBlock;
  r.t1 = rt_tail(tokens) && r.t0 + kRouterBlock == (tokens & ~63)
             ? tokens
             : min(r.t0 + kRouterBlock, tokens);
  return r;
}
// Warp w's quarter page of chunk c of job j: plane (w & 3) >> 1, tile 4 g + 2 (w & 1) + (w >> 2)
// (TMEM rows 32 (w & 3) + 16 (w >> 2) .. + 15), page 2 split + c / 4 of the tile, quarter c % 4.
__device__ __forceinline__ const uint8_t *rt_quarter(const Args &a, const RtJob &j, int w, int c) {
  const int tile = kRtGroupTiles * j.g + 2 * (w & 3) + (w >> 2);
  return a.router_pages +
         (size_t(tile) * kRouterPagesPerTile + size_t(2 * j.split + (c >> 2))) * kRouterPageBytes +
         size_t(c & 3) * kRtSlotBytes;
}
__device__ __forceinline__ void p_rt_chunk_copies(uint32_t dst0, const uint8_t *src0,
                                                  uint32_t full) {
  constexpr uint64_t kT = uint64_t(kRouterPagesPerTile) * uint64_t(kRouterPageBytes);
  static_assert(kRtSlotBytes == 7168u && kConsumerWarps == 8, "eight 7168-B quarter pages");
  asm volatile(
      "{ .reg .pred e; .reg .b32 d; .reg .b64 s; elect.sync _|e, 0xffffffff; "
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %3; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %4, [%2]; "
      "add.u32 d, %0, %4; add.s64 s, %1, %6; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "add.u32 d, %0, %5; add.s64 s, %1, %7; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "add.u32 d, %0, %13; add.s64 s, %1, %8; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "add.u32 d, %0, %14; add.s64 s, %1, %9; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "add.u32 d, %0, %15; add.s64 s, %1, %10; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "add.u32 d, %0, %16; add.s64 s, %1, %11; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "add.u32 d, %0, %17; add.s64 s, %1, %12; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [d], [s], %4, [%2]; "
      "}" ::"r"(dst0),
      "l"(src0), "r"(full), "n"(8u * kRtSlotBytes), "n"(kRtSlotBytes), "n"(2u * kRtSlotBytes),
      "n"(2u * kT), "n"(4u * kT), "n"(6u * kT), "n"(kT), "n"(3u * kT), "n"(5u * kT), "n"(7u * kT),
      "n"(3u * kRtSlotBytes), "n"(4u * kRtSlotBytes), "n"(5u * kRtSlotBytes),
      "n"(6u * kRtSlotBytes), "n"(7u * kRtSlotBytes)
      : "memory");
}
// The n-row read counts of this CTA's ROUTER jobs: one byte per (64-token block, K split) word of
// kCntNRowRead (u8 [32] at words 16 .. 23 of kTabMiscOff; idle until TABLE, whose scan uses words
// 0 .. 11; the router's combine buffer ends below kTabMiscOff), zeroed by tid 0 before the ROUTER
// loop's first barrier and incremented by tid 64 at the end of each job (it waited, with every
// consumer thread, mdone of the job's last chunk, whose commit tracks all of the job's MMAs, hence
// every staging copy of the job completed). Published once per CTA, by warp 1 behind TABLE
// (nrow_read_publish), so no router job's closing barrier waits for a release fence and an RMW
// round trip.
constexpr uint32_t kRtCountOff = kTabMiscOff + 16u * 4u;
// Word 28 of kTabMiscOff (idle until TABLE, whose scan uses words 0 .. 11; words 16 .. 23 and 30
// are the router's): the CTA's first ROUTER job, claimed by tid 0 at entry (its own grid's per-call
// ticket line, like the first NORM ticket) and published by the entry __syncthreads to the
// consumers (phase_norm's claim cap) and to the producer (its first router task).
constexpr int kRtFirstWord = 28;
// The front's NORM / ROUTER balance at N = kTokCap (B = 64: 8 blocks of 64 tokens, 512 NORM
// tokens and 192 router jobs on the kGrid CTAs: kGrid first jobs, then 44 second jobs taken by the
// producers that finish issuing their first job first). Every CTA's consumers norm their tokens
// before they run their router job, so a CTA holding one of the first kRtEarlyJobs jobs (blocks 0,
// 1 and 2, normed first) claims at most kNormEarlyCap NORM tokens (no fourth token, which in the
// ticket order would be one of the last blocks'): its job starts with its blocks' rows ready and it
// reaches a second-wave job earlier, while the CTAs holding later jobs take the remaining tokens.
// Which CTAs these are follows the entry claims (whichever CTAs are resident first), not their
// index. Any other N: no cap. Every token is still normed exactly once, by whichever CTA claims it.
constexpr int kRtEarlyJobs = 3 * kRouterBlockJobs;
constexpr int kNormEarlyCap = 3;
static_assert(kRtEarlyJobs <= kGrid, "the front balance's early router jobs");
constexpr int kRtFlagWord =
    30; // word of kTabMiscOff: the discard mask over the (block, split) words
static_assert(((kTokCap + kRouterBlock - 1) / kRouterBlock) * kRouterSplits <= 32 &&
                  kRtGroups < 256 && 16 + 8 <= kRtFlagWord,
              "one count byte per (block, split) word in words 16 .. 23 of kTabMiscOff");
// Warp 0 (all lanes): lane i publishes this CTA's count c_i of (block, split) word i (if any) with
// a release pattern (fence.acq_rel.gpu, then a relaxed RMW; the counts were written behind barriers
// that follow the completion of every counted job's copies), the 32 RMWs in flight together. The
// arrival that completes a word's count (prev + c_i == kRtGroups: every reader job of that block
// and split has published) acquires the other CTAs' releases (fence.acq_rel.gpu after the RMW) and
// sets bit i of the discard mask (word kRtFlagWord), read by every consumer thread behind the
// caller's next consumer barrier (router_nrow_discard).
__device__ __forceinline__ void nrow_read_publish(uint8_t *arena, uint8_t *smem, int lane) {
  const uint32_t c = uint32_t(smem[kRtCountOff + uint32_t(lane)]);
  bool last = false;
  if (c != 0u) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    uint32_t prev;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(cnt(arena, kCntNRowRead) + lane), "r"(c)
                 : "memory");
    last = prev + c == uint32_t(kRtGroups);
    if (last)
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }
  const uint32_t mask = __ballot_sync(0xffffffffu, last);
  if (lane == 0)
    reinterpret_cast<uint32_t *>(smem + kTabMiscOff)[kRtFlagWord] = mask;
}
// The n rows of every (block, split) word whose count this CTA's publication completed (bit i of
// the discard mask, written by lane 0 of warp 0 before the caller's consumer barrier): dead for the
// rest of the call (their only readers are the six group jobs' staging copies, all completed before
// their CTAs' release patterns, which the completing lane's acquire pattern synchronized with; the
// barrier orders that acquire before every thread's discards). The block's rows of the split are
// eight runs (one per router chunk) of (t1 - t0) / 8 whole 3584-B blocks (rt_nrow_off; the split's
// base and 3584 are line multiples), so no byte of another block or past N's footprint is touched;
// NORM rewrites every one of them before the next call's readers acquire it.
__device__ __forceinline__ void router_nrow_discard(const Args &a, uint8_t *arena,
                                                    const uint8_t *smem, int tid, int nthreads) {
  static_assert((size_t(kTokCap) * arena::kNSplitPitch) % 128u == 0u &&
                    arena::kNSplit % 128u == 0u && kRtNBlk % 128u == 0u,
                "a block's pieces of a router chunk are whole lines");
  uint32_t mask = reinterpret_cast<const uint32_t *>(smem + kTabMiscOff)[kRtFlagWord];
  while (mask != 0u) {
    const int wi = __ffs(mask) - 1;
    mask &= mask - 1u;
    const int blk = wi / kRouterSplits, split = wi % kRouterSplits;
    // The job block of blk (rt_job's tail rule: N % 64 == 8 joins the last 8 tokens to the block
    // before them, whose jobs read them too).
    const int t0 = blk * kRouterBlock;
    const int t1 = rt_tail(a.tokens) && t0 + kRouterBlock == (a.tokens & ~63)
                       ? a.tokens
                       : min(t0 + kRouterBlock, a.tokens);
    // Per router chunk r the block's (t1 - t0) / 8 consecutive 3584-B blocks (rt_nrow_off).
    const int per = int(size_t(t1 - t0) / 8u * kRtNBlk / 128u), lines = 8 * per;
    for (int i = tid; i < lines; i += nthreads)
      l2_discard(arena + rt_nrow_off(a.tokens, split, t0, kRtChunkKChunks * (i / per)) +
                 size_t(i % per) * 128u);
  }
}

// ---- ROUTE task: token t's top-4 from the four split records -----------------------------------
// The token-parallel layer's route_token on the N-token planes; the route record {ids01, ids23, w0,
// epoch} {w1, w2, w3, epoch} and route_ids[t].
// The split records of token t for this thread's expert pair e0, e0 + 1 (live threads): issued
// (route_load), then re-polled until every one carries the call's epoch (route_poll_w; the
// records are self-validating 8-B words, data and tag in one access).
__device__ __forceinline__ const uint64_t *route_part(uint8_t *arena, int t, int e0) {
  static_assert(m3moe::arena::router_part_off(1, 0) - m3moe::arena::router_part_off(0, 0) ==
                    size_t(kExperts) * 8,
                "split planes of one token");
  return reinterpret_cast<const uint64_t *>(arena + arena::router_part_off(0, t)) + e0;
}
__device__ __forceinline__ void route_load(const uint64_t *part, uint64_t (&records)[2][4]) {
  constexpr size_t kPlane = size_t(kExperts); // the token's four split planes follow each other
#pragma unroll
  for (int split = 0; split < 4; ++split)
    router_record_load_pair(part + split * kPlane, records[0][split], records[1][split]);
}
// The ticket's W tokens polled together (nt <= W valid, uniform): every pass re-issues the loads of
// every token's records that do not yet carry the epoch, then the next pass checks them, so a
// ticket is complete one round trip after its last record landed, whichever token it belongs to.
// The loads are self-validating (data and tag in one 16-B access), so the final values are the
// records their writers stored.
template <int W>
__device__ __forceinline__ void route_poll_w(const uint64_t *const (&parts)[W], int nt,
                                             uint32_t epoch, uint64_t (&records)[W][2][4]) {
  constexpr size_t kPlane = size_t(kExperts);
  bool missing;
  do {
    missing = false;
#pragma unroll
    for (int tk = 0; tk < W; ++tk) {
      if (tk < nt) {
#pragma unroll
        for (int split = 0; split < 4; ++split)
          if (uint32_t(records[tk][0][split] >> 32) != epoch ||
              uint32_t(records[tk][1][split] >> 32) != epoch) {
            router_record_load_pair(parts[tk] + split * kPlane, records[tk][0][split],
                                    records[tk][1][split]);
            missing = true;
          }
      }
    }
  } while (missing);
}
// ROUTE task of the W tokens t .. t + nt - 1 (nt <= W valid tokens, uniform) with one selection
// pass (live thread tid holds experts 2 tid, 2 tid + 1 of every token). Every valid token's record
// loads are issued before any poll (their round trips overlap), then per token the same logits
// (split order), p, keys, per-warp top four and merge (ties to the smaller id), the tokens'
// per-warp rounds back to back, one barrier, the merges by warps 0 .. nt - 1 in parallel (warp tk:
// token t + tk), one closing barrier: two barriers per ticket. The only ROUTE instance (W = 3;
// pair tickets run it with nt = 2): one copy of the ROUTE code.
template <int W>
__device__ __forceinline__ void route_multi_fused(const Args &a, uint8_t *arena, uint32_t epoch,
                                                  int t, int nt, uint8_t *smem, int tid, int lane,
                                                  int warp, const float (&bv)[2]) {
  static_assert(W >= 2 && W <= kConsumerWarps && W * kExperts * 4 <= int(kRouteKeyOff) &&
                    kRouteKeyOff + uint32_t(W) * 2u * uint32_t(kWarpRouteCandidates) * 4u <=
                        kRouterActBytes,
                "W tokens' p rows below the key words; W tokens' key / candidate words");
  const int e0 = 2 * tid;
  const bool live = tid < kExperts / 2;
  uint64_t rr[W][2][4] = {};
  if (live) {
#pragma unroll
    for (int tk = 0; tk < W; ++tk)
      if (tk < nt)
        route_load(route_part(arena, t + tk, e0), rr[tk]);
    const uint64_t *parts[W];
#pragma unroll
    for (int tk = 0; tk < W; ++tk)
      parts[tk] = route_part(arena, t + (tk < nt ? tk : 0), e0);
    route_poll_w<W>(parts, nt, epoch, rr);
  }
  // Per token (rolled: one copy of the selection code; the later tokens' polled records rotate down
  // into rr[0] after a pass, registers only).
#pragma unroll 1
  for (int tk = 0; tk < nt; ++tk) { // nt <= W, uniform
    float *p_sm = reinterpret_cast<float *>(smem + kBigOff) + tk * kExperts;
    uint32_t *key_sm =
        reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteKeyOff) + tk * 2 * kWarpRouteCandidates;
    uint32_t *candidate_sm = reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteKeyOff) +
                             tk * 2 * kWarpRouteCandidates + kWarpRouteCandidates;
    float logits[2] = {0.f, 0.f};
    if (live) {
#pragma unroll
      for (int it = 0; it < 2; ++it)
        logits[it] = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(uint32_t(rr[0][it][0])),
                                                   __uint_as_float(uint32_t(rr[0][it][1]))),
                                         __uint_as_float(uint32_t(rr[0][it][2]))),
                               __uint_as_float(uint32_t(rr[0][it][3])));
#pragma unroll
      for (int q = 0; q + 1 < W; ++q)
#pragma unroll
        for (int it = 0; it < 2; ++it)
#pragma unroll
          for (int sp = 0; sp < 4; ++sp)
            rr[q][it][sp] = rr[q + 1][it][sp];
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
#pragma unroll 1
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
  }
  consumer_sync();
  if (warp < nt) { // warp tk merges token t + tk
    const int tk = warp, tt = t + tk;
    const float *p_sm = reinterpret_cast<const float *>(smem + kBigOff) + tk * kExperts;
    const uint32_t *key_sm = reinterpret_cast<const uint32_t *>(smem + kBigOff + kRouteKeyOff) +
                             tk * 2 * kWarpRouteCandidates;
    const uint32_t *candidate_sm =
        reinterpret_cast<const uint32_t *>(smem + kBigOff + kRouteKeyOff) +
        tk * 2 * kWarpRouteCandidates + kWarpRouteCandidates;
    uint32_t key = key_sm[lane];
    const uint32_t candidate_expert = candidate_sm[lane];
    float mine = 0.f;
    // The four rounds rolled: lane k keeps round k's expert (my_id) and its p; the ids are gathered
    // by shuffles behind the loop (the same rounds, ties and values).
    int my_id = 0;
#pragma unroll 1
    for (int k = 0; k < kTopExperts; ++k) {
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, key);
      const uint32_t cand = key == wmax ? candidate_expert : 0xffffffffu;
      const int idx = int(__reduce_min_sync(0xffffffffu, cand));
      if (candidate_expert == uint32_t(idx))
        key = 0u;
      if (lane == k) {
        my_id = idx;
        mine = p_sm[idx];
      }
    }
    int ids[kTopExperts];
#pragma unroll
    for (int k = 0; k < kTopExperts; ++k)
      ids[k] = __shfl_sync(0xffffffffu, my_id, k);
    const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
    const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
    const float ssum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
    const float norm = ssum > 0.f ? ssum : 1.f;
    const float w = __fmul_rn(__fdiv_rn(mine, norm), 2.0f);
    const float w0 = __shfl_sync(0xffffffffu, w, 0), w1 = __shfl_sync(0xffffffffu, w, 1);
    const float w2 = __shfl_sync(0xffffffffu, w, 2), w3 = __shfl_sync(0xffffffffu, w, 3);
    // The selected-expert bitmap (a cache hint for the GU prefetch): lane k < 4 ORs in ids[k].
    if (lane < kTopExperts) {
      atomicOr(cnt(arena, kCntSelBits) + (my_id >> 5), 1u << (my_id & 31));
    }
    if (lane == 0) {
      uint8_t *rec = arena + arena::route_off(tt);
      st_rec(rec + 16, __float_as_uint(w1), __float_as_uint(w2), __float_as_uint(w3), epoch);
      st_rec(rec, uint32_t(ids[0]) | (uint32_t(ids[1]) << 16),
             uint32_t(ids[2]) | (uint32_t(ids[3]) << 16), __float_as_uint(w0), epoch);
      if (a.route_ids != nullptr) {
#pragma unroll
        for (int k = 0; k < kTopExperts; ++k)
          a.route_ids[tt * kTopExperts + k] = ids[k];
      }
    }
  }
  consumer_sync();
}
// ROUTE ticket width (tokens per ticket), a function of the call's token count: three-token tickets
// for 2 kGrid < N <= 3 kGrid, where two-token tickets (N / 2 > kGrid) would leave a partial second
// wave of ROUTE tickets behind the ROUTER phase on the front's critical path while three-token ones
// fit one wave (ceil(N / 3) <= kGrid); pairs otherwise (N <= 2 kGrid: one wave of pairs already;
// N > 3 kGrid: the ROUTER phase has a second wave, which the earlier blocks' pair tickets overlap).
__device__ __forceinline__ int route_width(int n) {
  return n > 2 * kGrid && n <= 3 * kGrid ? 3 : 2;
}
// ---- TABLE: the expert -> (token, selection) lists, groups and packed-row offsets --------------
// Built by every CTA from the N tokens' route records (polled on their epoch tags): entry i = 4 t +
// s has expert ent[i]; eoff[e] (list offsets), list[eoff[e] + j] = i in increasing i,
// pos[i] = j; groups of kGroupCap tokens: gbase[e] = first group id of e (gbase[kExperts] = G);
// packed sub-blocks of 8 rows: sb[e] = first sub-block of e (a full group = 4 sub-blocks, the last
// group of e ceil(n / 8)), sb[kExperts] = total.
__device__ __forceinline__ void build_table(const Args &a, uint8_t *arena, uint32_t epoch,
                                            uint8_t *smem, int tid, int lane, int warp) {
  uint32_t *eoff = reinterpret_cast<uint32_t *>(smem + kTabEoffOff);
  uint32_t *gbase = reinterpret_cast<uint32_t *>(smem + kTabGbaseOff);
  uint32_t *sb = reinterpret_cast<uint32_t *>(smem + kTabSbOff);
  uint16_t *list = reinterpret_cast<uint16_t *>(smem + kTabListOff);
  uint16_t *pos = reinterpret_cast<uint16_t *>(smem + kTabPosOff);
  uint16_t *ent = reinterpret_cast<uint16_t *>(smem + kTabEntOff);
  const int n = a.tokens;
  // Segment w = tokens [w B, (w + 1) B) (B = N / 8, entries in entry order), polled by warp w.
  // In the ring region (idle until the producer's copies behind the table barrier): bm[w][e], the
  // 64-bit bitmap of segment w's tokens that selected e (atomicOr while polling; a token selects
  // four distinct experts), and cur[w][e], e's entries in the segments below w. The rank of entry
  // (t, e) in its segment = the bits of bm[w][e] below t: the stable fill without match_any.
  static_assert(kTokCap / kConsumerWarps <= 64 && kConsumerThreads == 32 * kConsumerWarps &&
                    uint32_t(kConsumerWarps * kExperts) * 12u <= m3moe::kRingBytes,
                "two bitmap words per (segment, expert); bitmaps and cursors fit the ring");
  uint32_t *bm = reinterpret_cast<uint32_t *>(smem + moe::kRingOff);
  uint32_t *cur = bm + kConsumerWarps * kExperts * 2;
  const int B = n / kConsumerWarps, t0 = warp * B;
  uint32_t *bmw = bm + warp * kExperts * 2;
  for (int i = lane; i < kExperts / 2; i += 32)
    reinterpret_cast<uint4 *>(bmw)[i] = make_uint4(0u, 0u, 0u, 0u);
  __syncwarp();
  // Every token's first route record (ids), polled on its tag (written by the token's ROUTE task in
  // this call; one 16-B load of the record and its tag per poll). A lane's tokens t0 + lane and t0
  // + lane + 32 are loaded together and polled in the same passes.
  const auto table_token = [&](int t, uint64_t lo) {
    const uint32_t a0 = uint32_t(lo), a1 = uint32_t(lo >> 32);
    const int ids[4] = {int(a0 & 0xffffu), int(a0 >> 16), int(a1 & 0xffffu), int(a1 >> 16)};
    const uint32_t tl = uint32_t(t - t0);
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      ent[kTopExperts * t + s] = uint16_t(ids[s]);
      atomicOr(bmw + 2 * ids[s] + (tl >> 5), 1u << (tl & 31u));
    }
  };
  if (lane < B) {
    const int ta = t0 + lane, tb = ta + 32;
    const bool hb = lane + 32 < B;
    const uint8_t *r0 = arena + arena::route_off(ta);
    const uint8_t *r1 = arena + arena::route_off(hb ? tb : ta);
    uint64_t lo0, hi0, lo1 = 0u, hi1 = 0u;
    ld_rec(r0, lo0, hi0);
    if (hb)
      ld_rec(r1, lo1, hi1);
    for (;;) {
      const bool m0 = uint32_t(hi0 >> 32) != epoch, m1 = hb && uint32_t(hi1 >> 32) != epoch;
      if (!m0 && !m1)
        break;
      __nanosleep(32);
      if (m0)
        ld_rec(r0, lo0, hi0);
      if (m1)
        ld_rec(r1, lo1, hi1);
    }
    table_token(ta, lo0);
    if (hb)
      table_token(tb, lo1);
  }
  consumer_sync();
  // Prefix sums over the 384 experts on four warps (three consecutive experts per thread): list
  // offsets, group ids, packed sub-blocks. Pass 1 forms each expert's count from the segment
  // bitmaps (cur[w][e]: the exclusive sum over the segments), scans the thread sums in its warp and
  // stores the warp totals (kTabMiscOff, [warp][3]); pass 2 (behind the barrier) adds the lower
  // warps' totals. The sums are integers: every offset equals the sequential scan's.
  constexpr int kScanPer = 3, kScanThreads = kExperts / kScanPer; // 128
  static_assert(kScanThreads * kScanPer == kExperts && kScanThreads % 32 == 0 &&
                    kScanThreads <= kConsumerThreads && 3 * (kScanThreads / 32) * 4 <= 128,
                "the expert scan: whole warps, the warp totals fit kTabMisc");
  uint32_t *wtot = reinterpret_cast<uint32_t *>(smem + kTabMiscOff);
  const auto bm_count = [&](int w, int e) {
    const uint2 b = *reinterpret_cast<const uint2 *>(bm + (w * kExperts + e) * 2);
    return uint32_t(__popc(b.x) + __popc(b.y));
  };
  uint32_t cl = 0, gl = 0, sl = 0, cp = 0, gp = 0, sp = 0;
  if (tid < kScanThreads) {
#pragma unroll 1
    for (int i = 0; i < kScanPer; ++i) {
      const int e = kScanPer * tid + i;
      uint32_t c = 0u;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        cur[w * kExperts + e] = c;
        c += bm_count(w, e);
      }
      cl += c;
      gl += (c + kGroupCap - 1) / kGroupCap;
      sl += (c + 7u) / 8u;
    }
    cp = cl;
    gp = gl;
    sp = sl;
#pragma unroll 1
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t cx = __shfl_up_sync(0xffffffffu, cp, o),
                     gx = __shfl_up_sync(0xffffffffu, gp, o),
                     sx = __shfl_up_sync(0xffffffffu, sp, o);
      if (lane >= o) {
        cp += cx;
        gp += gx;
        sp += sx;
      }
    }
    if (lane == 31) {
      wtot[3 * warp + 0] = cp;
      wtot[3 * warp + 1] = gp;
      wtot[3 * warp + 2] = sp;
    }
  }
  consumer_sync();
  if (tid < kScanThreads) {
    uint32_t cr = cp - cl, gr = gp - gl, sr = sp - sl;
#pragma unroll 1
    for (int w = 0; w < warp; ++w) {
      cr += wtot[3 * w + 0];
      gr += wtot[3 * w + 1];
      sr += wtot[3 * w + 2];
    }
#pragma unroll 1
    for (int i = 0; i < kScanPer; ++i) {
      const int e = kScanPer * tid + i;
      const uint32_t c = cur[(kConsumerWarps - 1) * kExperts + e] + bm_count(kConsumerWarps - 1, e);
      eoff[e] = cr;
      gbase[e] = gr;
      sb[e] = sr;
      // The expert of each of its groups (ids gr .., in bounds of the cap the last scan thread
      // checks below).
      {
        uint16_t *gexp = reinterpret_cast<uint16_t *>(smem + kGrpExpOff);
        const uint32_t ng = (c + kGroupCap - 1) / kGroupCap;
#pragma unroll 1
        for (uint32_t q = 0; q < ng && gr + q < uint32_t(arena::kDnImgGroupsCap); ++q)
          gexp[gr + q] = uint16_t(e);
      }
      cr += c;
      gr += (c + kGroupCap - 1) / kGroupCap;
      sr += (c + 7u) / 8u;
    }
    if (tid == kScanThreads - 1) {
      eoff[kExperts] = cr;
      gbase[kExperts] = gr;
      sb[kExperts] = sr;
      // The per-call group words and the Down B images are laid out for the routing bound of the
      // token capacity (moe_m3_abi.h: sum_e ceil(n_e / 32) <= kDnImgGroupsCap).
      if (gr > uint32_t(arena::kDnImgGroupsCap) ||
          sr > uint32_t(arena::packed_subblocks_cap(kTokCap)))
        __trap();
    }
  }
  consumer_sync();
  // The stable fill of warp w's segment: entry i = (t, e) at eoff[e] + cur[w][e] + its rank.
#pragma unroll 1
  for (int i = kTopExperts * t0 + lane; i < kTopExperts * (t0 + B); i += 32) {
    const int e = ent[i];
    const uint32_t tl = uint32_t((i >> 2) - t0);
    const uint2 b = *reinterpret_cast<const uint2 *>(bmw + 2 * e);
    const uint32_t below = tl < 32u
                               ? uint32_t(__popc(b.x & ((1u << tl) - 1u)))
                               : uint32_t(__popc(b.x) + __popc(b.y & ((1u << (tl - 32u)) - 1u)));
    const uint32_t r = cur[warp * kExperts + e] + below;
    list[eoff[e] + r] = uint16_t(i);
    pos[i] = uint16_t(r);
  }
  // The bitmap / cursor ring bytes are refilled by the producer's bulk copies (async proxy) right
  // behind the table barrier: every writer fences its generic stores before the barrier.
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
// The expert of global group id gid (build_table's group table) and its index within the expert.
__device__ __forceinline__ int group_expert(const uint8_t *smem, int gid, int &q) {
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  const int e = int(reinterpret_cast<const uint16_t *>(smem + kGrpExpOff)[gid]);
  q = gid - int(gbase[e]);
  return e;
}
// A token range of a tcgen05 shared-expert unit: n tokens of a 64-token block (e, c and list0 are
// unused there).
struct Chunk {
  int e, c, n;
  uint32_t list0;
};

// ---- GU unit: (expert e, slab s, group q) on NVFP4 pages, N = the group's padded width --------
// A = the slab's 28 K256 pages (ring items, the token-parallel layer's page format), B = the
// group's token rows of the page in the layout [c 2][grp 4][npad][16 B] (npad x 128 B per page,
// gathered from NORM's xq4 rows by the producer lanes into a six-slot B ring at kBigOff,
// gu_unit_producer): K64 group grp of the page is the descriptor start + grp npad 16 with LBO
// 64 npad (the two K32 planes), SBO 128, and the same planes read from the start with N = 4 npad
// are the "stacked" B whose row grp npad + j is token j's K64 group grp. Scale factors: SFA per
// page as in the token-parallel layer's gate_up_slab4, SFB per page as well: the page's npad x
// 16-B SFB block (gathered from the tokens' xq4 rows by the producer lanes) rides with
// the page's A scales into the ring slot's tail (kGuSfbSlotOff, same gsfull barrier) and warps 4..7
// store it with the SFA into the slot's SFB bank: columns + 0 .. + 7 the four K64 words of lane =
// token at two-column spacing (odd columns zero; the main MMAs), columns + 8 .. + 11 the stacked
// SFB (column c, lane l = N row 32 c + l = grp npad + j: token j's word of group grp, zero beyond 4
// npad or for padding tokens). Per page five MMAs: K64 group g of tile 0 (rows 0..127) into acc (N
// = npad columns at kGuAccCol), and one remainder MMA of N = 4 npad: A = the remainder tile (rows
// 128..159 of the four groups stacked, virtual row 32 g' + r = page row 128 + r at group g'), B =
// the stacked rows, so that column block g (columns kGuRemCol + g npad .. + npad - 1) holds the
// right partial of group g in rows 32 g .. 32 g + 31 (discarded products elsewhere): the same
// one-FP32-partial-per-group remainder arithmetic as the token-parallel layer, the epilogue adds
// the four partials in group order.
// Ring geometries. The ring region (kRingSlots slots of kRingSlotBytes, sized for the MXFP8 pages)
// serves two item streams with their own barrier sets and item counters: the BIG geometry
// (kRingSlots x kRingSlotBytes) and the SMALL geometry (kSmSlots x kSmSlotBytes over the same
// bytes: the routed NVFP4 GU pages with their SFB tail, the routed NVFP4 Down items), so that five
// NVFP4 items are in flight (the big geometry holds kRingSlots = 4). The
// producer switches geometry only after every item of the other geometry was released (ring_drain:
// both release barriers of each slot's last use; in the small geometry those of its last
// kDnAccBanks Down pairs), so the two geometries never hold overlapping bytes at once; each
// geometry's barrier parities follow its own item counter.
constexpr uint32_t kSmSlotBytes = 23552u;
static_assert(uint32_t(kSmSlots) * kSmSlotBytes <= m3moe::kRingBytes && kSmSlotBytes % 128u == 0u &&
                  kGuPage4Bytes + uint32_t(kGroupCap) * 16u <= kSmSlotBytes &&
                  kDownItem4Bytes <= kSmSlotBytes && kDownPageBytes <= kSmSlotBytes,
              "five small slots in the ring region: a GU page with its SFB tail, a Down item, an "
              "MXFP8 Down half page");
// The routed NVFP4 GU units run in their own geometry of kGuSlots = 6 slots (the GU geometry: its
// own item counter and barrier sets at kGuBarOff): slots 0..4 are the small geometry's ring slots,
// slot 5 lies at kGuSlot5Off below the ring, in NORM / ROUTE scratch that is idle from TABLE on
// (gu_slot_s); the routed Down items keep the five-slot small geometry. Six GU pages are in flight
// per CTA.
// TMEM: acc [0, 32), rem [32, 32 + 4 npad), SFA banks [160, 352) (6 x 32), SFB banks [352, 448)
// (6 x 16); [448, 512) unused by the GU.
constexpr uint32_t kGuAccCol = 0;
constexpr uint32_t kGuRemCol = kGroupCap;                                        // 32 + npad g
constexpr uint32_t kGuSfaCol = kGroupCap * 5;                                    // 160
constexpr uint32_t kGuSfbCol = kGuSfaCol + uint32_t(kGuSlots) * moe::kTcSfaBank; // 352
constexpr uint32_t kGuSfbBank = 16u;                          // columns per ring slot
constexpr uint32_t kGuRemSfbOff = 2u * uint32_t(kGuTcGroups); // 8: the stacked SFB columns
constexpr uint32_t kGuSfbSlotOff = kGuPage4Bytes;             // SFB block in the slot tail
constexpr uint32_t kBRingOff = moe::kBigOff;                  // 6 x 4 KB B slots (GU)
constexpr uint32_t kBSlotBytes = uint32_t(kGroupCap) * 128u;  // npad x 128 B <= 4 KB
constexpr uint32_t kGuFoldOff =
    moe::kBigOff + uint32_t(kGuSlots) * kBSlotBytes; // [256 rows][npad + 1] f32
// GU slot 5: [kGuSlot5Off, + kSmSlotBytes) = the fold region and the route / reduction / raw-scale
// scratch below the ring, idle in the GU phase except for the NVFP4 shared-expert GU units' token
// scale rows, SF staging and h staging (rgu_tc_unit_consumer<true>), which run between routed units
// behind the geometry drains; the first copy into slot 5 after such a unit also waits that unit's
// task release (gu_unit_producer: slot5_task).
constexpr uint32_t kGuSlot5Off = moe::kFoldOff;
static_assert(kGuSlots == kSmSlots + 1 && kGuSlot5Off % 128u == 0u &&
                  kGuFoldOff + 256u * (kGroupCap + 1u) * 4u <= kGuSlot5Off &&
                  kGuSlot5Off + kSmSlotBytes <= moe::kRingOff,
              "GU slot 5 lies between the GU fold and the ring");
// The address of GU slot `slot`: the ring's slots 0..4, slot 5 below the ring.
__device__ __forceinline__ uint32_t gu_slot_s(uint32_t ring_s, uint32_t slot5_s, uint32_t slot) {
  return slot < uint32_t(kSmSlots) ? ring_s + slot * kSmSlotBytes : slot5_s;
}
// Fold row pitch npad + 1 (odd): the drain's lanes (one row each) and the SwiGLU's tokens hit
// distinct banks (with a pitch of npad, a multiple of 8, the drain stores conflict up to 32-way).
__device__ __forceinline__ int gu_fold_pitch(int npad) { return npad + 1; }
static_assert(kGuSfbCol + uint32_t(kGuSlots) * kGuSfbBank <= moe::kTcCols &&
                  kGuRemSfbOff + 4u <= kGuSfbBank && kGuRemCol + 4u * kGroupCap <= kGuSfaCol &&
                  (kGuSfbCol + kGuRemSfbOff) % 4u == 0u && kGuSfbBank % 4u == 0u,
              "GU TMEM: acc, the stacked remainder, SFA banks, SFB banks (stacked SFB 4-aligned)");
static_assert(kGuSfbSlotOff % 16u == 0u &&
                  kGuSfbSlotOff + uint32_t(kGroupCap) * 16u <= kSmSlotBytes,
              "the page's SFB block fits the ring slot's tail");
static_assert(kGuFoldOff + 256u * (kGroupCap + 1u) * 4u <= moe::kBigOff + moe::kBigBytes,
              "GU fold fits");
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
__device__ __forceinline__ void tc_commit_e(uint32_t bar) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; "
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0]; }" ::"r"(bar)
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
// Geometry switch of the producer: every item of the geometry left (its `items` items so far, kS
// slots) is released -- the sfa (scales / SFB read) and mma (codes / B read, or the shared units'
// manual arrivals after their last page read) barriers of each slot's last use completed -- before
// the first copy of the other geometry overwrites any of the ring bytes. The waits are the slot
// protocol's reuse waits (parity (j / kS) & 1 of item j), so a later return to this geometry
// passes the same waits at once (the barriers did not advance since). The small geometry drains
// its Down pairs: `items` = its pairs so far, kS = kDnAccBanks, sfa_bar_s = its drain banks.
template <int kS>
__device__ __forceinline__ void ring_drain(uint32_t items, uint32_t sfa_bar_s, uint32_t mma_bar_s) {
  const uint32_t j0 = items > uint32_t(kS) ? items - uint32_t(kS) : 0u;
#pragma unroll 1
  for (uint32_t j = j0; j < items; ++j) {
    const uint32_t slot = j % uint32_t(kS), ph = (j / uint32_t(kS)) & 1u;
    mbar_wait(sfa_bar_s + slot * 8u, ph);
    mbar_wait(mma_bar_s + slot * 8u, ph);
  }
}
// A warp-uniform copy of v (every lane of the calling, converged warp holds the same v): redux.sync
// returns it in the uniform register file, so the tcgen05 operands derived from it stay on the
// uniform datapath, with no per-instruction broadcast from a per-thread register.
// Same value, no memory access.
__device__ __forceinline__ uint32_t warp_uni(uint32_t v) {
  return __reduce_min_sync(0xffffffffu, v);
}
// One routed NVFP4 GU page's issue (warp-wide, one elected lane) in ONE inline-PTX block with one
// elect.sync: the four K64 group MMAs into acc (group g: A = ad0 + 256 g (2 g kGuT0Lbo bytes in the
// 16-B address field), B = bd0 + g npad (g grp_b bytes), SFA + 4 g, SFB + 2 g, accumulate unless kp
// == 0 and g == 0), the remainder MMA (A = ad0 + kGuRemOff / 16, B = bd0, its own accumulator,
// instruction descriptor, SFA + 16, SFB + kGuRemSfbOff, accumulate unless kp == 0), then the commit
// to the slot's mma barrier by the same elected lane.
__device__ __forceinline__ void nvf4_gu_page_issue(uint32_t d, uint32_t drem, uint64_t ad0,
                                                   uint64_t bd0, uint32_t npad, uint32_t idesc,
                                                   uint32_t idesc_rem, uint32_t sfa, uint32_t sfb,
                                                   uint32_t kp, uint32_t bar) {
  static_assert(kGuTcGroups == 4 && 2u * kGuT0Lbo / 16u == 256u && kGuRemOff / 16u == 1024u &&
                    kGuRemSfbOff == 8u,
                "the PTX block's group count and steps");
  asm volatile(
      "{ .reg .pred e, pk, pt; .reg .b64 a, bb, c; .reg .b32 sa, sb; setp.eq.u32 pt, 0, 0; "
      "setp.ne.u32 pk, %9, 0; elect.sync _|e, 0xffffffff; @e "
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %2, %3, %5, [%7], [%8], "
      "pk; mov.b64 bb, %3; add.s64 a, %2, 256; add.s64 bb, bb, %4; add.u32 sa, %7, 4; add.u32 sb, "
      "%8, 2; @e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, bb, %5, "
      "[sa], [sb], pt; add.s64 a, %2, 512; add.s64 bb, bb, %4; add.u32 sa, %7, 8; add.u32 sb, %8, "
      "4; @e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, bb, %5, [sa], "
      "[sb], pt; add.s64 a, %2, 768; add.s64 bb, bb, %4; add.u32 sa, %7, 12; add.u32 sb, %8, 6; @e "
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, bb, %5, [sa], [sb], "
      "pt; add.s64 a, %2, 1024; add.u32 sa, %7, 16; add.u32 sb, %8, 8; @e "
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%1], a, %3, %6, [sa], [sb], "
      "pk; @e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10]; }" ::"r"(
          d),
      "r"(drem), "l"(ad0), "l"(bd0), "l"(uint64_t(npad)), "r"(idesc), "r"(idesc_rem), "r"(sfa),
      "r"(sfb), "r"(kp), "r"(bar)
      : "memory");
}
// One routed NVFP4 Down item's issue (warp-wide, one elected lane) in ONE inline-PTX block with one
// elect.sync: the five SFA copies (group g's 512-B panel: cpd0 + 32 g in the descriptor's address
// field, into SFA + 4 g), the five K64 MMAs (A = ad0 + 16 g, B = bd0 + 2 g npad (2 g lbo_b bytes),
// SFA + 4 g, SFB sfb0 + 2 g, accumulate unless h == 0 and g == 0), then, for the pair's second
// half (h != 0), the pair's commit to bar by the same elected lane (it tracks both halves' SFA
// copies and MMAs).
__device__ __forceinline__ void nvf4_dn_item_issue(uint32_t acc, uint64_t ad0, uint64_t bd0,
                                                   uint32_t npad, uint32_t idesc, uint32_t sfa,
                                                   uint32_t sfb0, uint32_t h, uint64_t cpd0,
                                                   uint32_t bar) {
  static_assert(kDownTcGroups == 5 && kTcSfBlockBytes == 512u, "the PTX block's group count");
  asm volatile(
      "{ .reg .pred e, pk, pt; .reg .b64 a, bb, c; .reg .b32 sa, sb; setp.eq.u32 pt, 0, 0; "
      "setp.ne.u32 pk, %7, 0; elect.sync _|e, 0xffffffff; add.u32 sa, %5, 0; add.s64 c, %8, 0; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sa, %5, 4; add.s64 c, %8, 32; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sa, %5, 8; add.s64 c, %8, 64; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sa, %5, 12; add.s64 c, %8, 96; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sa, %5, 16; add.s64 c, %8, 128; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; mov.b64 bb, %2; mov.b64 a, %1; add.u32 sa, "
      "%5, 0; add.u32 sb, %6, 0; @e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
      "[%0], a, bb, %4, [sa], [sb], pk; add.s64 a, %1, 16; add.s64 bb, bb, %3; add.u32 sa, %5, 4; "
      "add.u32 sb, %6, 2; @e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, "
      "bb, %4, [sa], [sb], pt; add.s64 a, %1, 32; add.s64 bb, bb, %3; add.u32 sa, %5, 8; add.u32 "
      "sb, %6, 4; @e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, bb, %4, "
      "[sa], [sb], pt; add.s64 a, %1, 48; add.s64 bb, bb, %3; add.u32 sa, %5, 12; add.u32 sb, %6, "
      "6; @e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, bb, %4, [sa], "
      "[sb], pt; add.s64 a, %1, 64; add.s64 bb, bb, %3; add.u32 sa, %5, 16; add.u32 sb, %6, 8; @e "
      "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], a, bb, %4, [sa], [sb], "
      "pt; and.pred pk, pk, e; @pk "
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%9]; }" ::"r"(acc),
      "l"(ad0), "l"(bd0), "l"(uint64_t(2u * npad)), "r"(idesc), "r"(sfa), "r"(sfb0), "r"(h),
      "l"(cpd0), "r"(bar)
      : "memory");
}
// Producer side of a GU unit: 28 GU-geometry ring items (the slab's pages) with the
// token-parallel layer's GU barrier set (codes on full, scales on gsfull; refills behind sfa / mma
// of item - kGuSlots), and the B block of each page into B slot item % kGuSlots (bfull[slot];
// refills behind mma of item - kGuSlots like the codes, since the page's MMAs read both). item0:
// the unit's first ring item.
// The producer claims its next ticket kClaimAhead items before the end of a routed unit (at the
// start of the other units), so the claim's round trip overlaps the unit's last copies and the
// ring does not wait for it between units; the ticket is only used after the unit's copies are
// issued.
// 12: Down item 2 of a 14-item half (the routed GU units claim at kGuClaimAhead, the longer Down
// units at kDnClaimAhead).
constexpr int kClaimAhead = 12;
// The routed NVFP4 Down producer claims its next ticket kDnClaimAhead items before the end of a
// unit longer than that (whole / double / quad units), kClaimAhead before a half's end.
constexpr int kDnClaimAhead = 28;
// The routed NVFP4 GU producer's claim point: kGuClaimAhead pages before its unit's end.
constexpr int kGuClaimAhead = 24;
// Pages kGuPreL2 .. + kGuEarlyL2 - 1 of the CTA's first routed unit (past the pages 0 .. kGuPreL2 - 1
// the first wave's prefetches in the ROUTER window and at the end of ROUTE cover, producer_lane)
// are prefetched into L2 once that unit's first pages are issued (a cache hint): none in this
// copy, kGuPreL2 covers the whole unit.
constexpr int kGuEarlyL2 = 0;
// Pages of the predicted first-wave unit prefetched into L2 at the first-wave trigger
// (producer_lane): pages 0 .. 27, the whole first unit (less the pages 0 .. spec_gu_pages(N) - 1
// spec_prefetch already requested when its guess is the same unit).
constexpr int kGuPreL2 = 28;
// The bitmap count at which the prefetch starts before this CTA's ROUTE loop ends: kExperts (every
// expert seen selected), so in practice the end of this CTA's ROUTE loop. An earlier trigger would
// rank the CTA's expert among the experts seen so far only: the selected experts not yet seen
// below it shift the guess to a later expert.
constexpr int kSelEarly = kExperts;
// The ROUTER window's speculative L2 prefetch (producer_lane, once the CTA's first router job is
// done): K pages 0 .. kSpecGuPages - 1 of CTA c's first-wave unit under spread routing (expert c /
// 8, slab c % 8), while the routing is still unknown.
constexpr int kSpecGuPages = 4;
// N <= 2 kGrid: the ROUTER phase leaves kGrid - router_jobs(N) CTAs idle (52 at N = 264) and HBM
// idle longer, so the speculative prefetch covers 16 of the unit's 28 K pages (a cache hint; a
// function of N only).
constexpr int kSpecGuPagesSmallN = 16;
// More router jobs than CTAs (a second router wave, N >= 400): 8 pages, issued once the CTA's
// last router job's copies are issued.
constexpr int kSpecGuPages2W = 8;
__device__ __forceinline__ int router_jobs_n(int tokens);
__device__ __forceinline__ int spec_gu_pages(int tokens) {
  return tokens <= 2 * kGrid ? kSpecGuPagesSmallN
                             : (router_jobs_n(tokens) <= kGrid ? kSpecGuPages : kSpecGuPages2W);
}
static_assert(kSpecGuPages <= kGuTcPages && kSpecGuPagesSmallN <= kGuTcPages &&
                  kGrid / kGuTcSlabs < kExperts,
              "whole K pages of existing experts");
static_assert(kGuPreL2 + kGuEarlyL2 <= kGuTcPages && kGuSlots <= kGuPreL2,
              "the early pages are pages of the unit, past the A-first pages");
// GU geometry (kGuSlots slots, gu_slot_s; slot5_s = the address of slot 5). slot5_task !=
// kNoTicket: the previous task was an NVFP4 shared-expert GU unit, whose consumers' generic
// accesses of its token scale rows / SF staging / h staging overlap slot 5: the first copy into
// slot 5 waits that task's release (tfree: every consumer thread's proxy fence and barrier precede
// tid 0's arrival).
// The routed GU unit's B rows are gathered straight from NORM's NVFP4 row images: group row j
// (j < g.n) is token t_j = list[g.list0 + j] >> 2, whose xq4 row (arena::kXq4, NORM's generic
// stores, acquired by this thread's kCntNormDone wait in producer_lane before its first GU unit)
// holds K page kp's codes at bytes 128 kp .. + 127 (K32 chunk kc = 2 grp + c at + 16 kc) and its
// 16 K16 scale bytes at kXq4ScaleOff + 16 kp. Lane j of the producer warp copies its row's pieces
// with 16-B cp.async.cg copies (L2-coherent loads of this kernel's own rows) into the slot's B
// page and SFB tail: codes chunk kc at ((4 c + grp) npad + j) x 16 of the B slot (the
// K-page-major layout [c 2][grp 4][npad][16 B] the B descriptors read), the scales at
// kGuSfbSlotOff + 16 j of the ring slot. Completion: every lane's cp.async arrive-on (noinc) on
// gsfull (behind its SFB copy; the barrier counts the elected lane's expect_tx arrival for the A
// scales plus 32) and on bfull (behind its code copies; 32 arrivals).
// The copies are generic-proxy writes: the MMA issuer (gu_unit_consumer, warp 0) fences the proxy
// after its bfull wait before the MMAs read the B page; warps 4..7 read the SFB rows with generic
// loads. A slot is rewritten only behind its mma / sfa waits (its previous readers' completion
// observed: the tcgen05.commit of the MMAs that read its B page, the consumers' arrival after their
// SFB loads). The padding rows j >= n of a slot keep stale bytes: their D columns are never read
// and their SFB lanes are zero (gu_unit_consumer).
__device__ __forceinline__ void p_cp16(uint32_t dst_smem, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_smem), "l"(src) : "memory");
}
// The arrival of this lane on bar once all its earlier cp.async copies completed (no pending-count
// increment: the barrier's count includes the producer warp's 32 lanes).
__device__ __forceinline__ void p_cp_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
// Routed GU page, scale side (gsfull): expect_tx(the page's A scales), the A scales (L2 hint) at
// dst + kPay; the lanes' SFB rows follow (p_cp16, p_cp_arrive).
template <uint32_t kPay, uint32_t kScl>
__device__ __forceinline__ void p_gu_scales_g(uint32_t dst, const uint8_t *page, uint32_t bar,
                                              uint64_t policy) {
  asm volatile(
      "{ .reg .pred e; .reg .b32 d1; .reg .b64 s1; elect.sync _|e, 0xffffffff; "
      "add.u32 d1, %0, %5; add.s64 s1, %1, %5; "
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %4; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[d1], [s1], %4, [%2], %3; }" ::"r"(dst),
      "l"(page), "r"(bar), "l"(policy), "n"(kScl), "n"(kPay)
      : "memory");
}
// Routed GU page, code side: expect_tx(full, codes), the page's codes (L2 hint) at dst; the lanes'
// B rows follow (p_cp16, p_cp_arrive on bfull). Also a routed Down item whole (its codes and
// scales, kCode = kDownItem4Bytes: down_unit_producer).
template <uint32_t kCode>
__device__ __forceinline__ void p_gu_codes_g(uint32_t dst, const uint8_t *page, uint32_t full,
                                             uint64_t policy) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; "
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %4; "
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %4, [%2], %3; }" ::"r"(dst),
      "l"(page), "r"(full), "l"(policy), "n"(kCode)
      : "memory");
}
// GU geometry (kGuSlots slots, gu_slot_s; slot5_s = the address of slot 5). slot5_task !=
// kNoTicket: the previous task was an NVFP4 shared-expert GU unit, whose consumers' generic
// accesses of its token scale rows / SF staging / h staging overlap slot 5: the first copy into
// slot 5 waits that task's release (tfree: every consumer thread's proxy fence and barrier precede
// tid 0's arrival). first: the CTA's first routed unit (its early L2 pages at its first slot
// reuse).
__device__ __forceinline__ void
gu_unit_producer(Producer &prod, const Args &a, const Group &g, int slab, uint32_t mma_bar_s,
                 uint32_t gsfull_bar_s, uint32_t sfa_bar_s, uint32_t bfull_bar_s, uint8_t *smem,
                 uint8_t *arena, uint32_t &next, bool first, uint32_t slot5_s,
                 uint32_t tfree_s, uint32_t slot5_task) {
  constexpr uint32_t kCodes = kGuPage4PayloadBytes, kScales = kGuPage4Bytes - kGuPage4PayloadBytes;
  const uint8_t *ebase = a.gu_pages + size_t(g.e) * kGuExpert4Bytes;
  const uint32_t lane = threadIdx.x & 31u;
  const bool live = int(lane) < g.n;
  // Lane j < n: token j's xq4 row (the table's list, behind the table barrier).
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const uint8_t *xrow =
      arena + m3moe::arena::kXq4 +
      size_t(live ? uint32_t(list[g.list0 + lane]) >> 2 : 0u) * m3moe::arena::kXq4Stride;
  const uint32_t brow = smem_u32(smem + kBRingOff) + lane * 16u; // + slot B ring offset
  const uint32_t npad16 = uint32_t(g.npad) * 16u;
  const uint32_t item0 = prod.item;
  bool s5_wait = slot5_task != kNoTicket;
  const auto slot5_ready = [&](uint32_t slot) {
    if (s5_wait && slot == uint32_t(kSmSlots)) {
      mbar_wait(tfree_s + 8u * (slot5_task & 1u), (slot5_task >> 1) & 1u);
      s5_wait = false;
    }
  };
#pragma unroll 1
  for (int kp = 0; kp < kGuTcPages; ++kp) {
    if (kp == kGuTcPages - kGuClaimAhead)
      next = p_claim(arena, kCntGuTicket);
    if (first && kp == kGuSlots) {
#pragma unroll 1
      for (int kq = kGuPreL2; kq < kGuPreL2 + kGuEarlyL2; ++kq)
        p_prefetch_l2(ebase + size_t(kGuTcSlabs * kq + slab) * kGuPage4Bytes, kGuPage4Bytes);
    }
    const uint32_t item = item0 + uint32_t(kp);
    const uint32_t slot = item % uint32_t(kGuSlots);
    const uint32_t full = prod.ring.full_s + slot * 8u, sfull = gsfull_bar_s + slot * 8u;
    const uint32_t bfull = bfull_bar_s + slot * 8u;
    const uint32_t dst = gu_slot_s(prod.ring.ring_s, slot5_s, slot);
    const uint8_t *page = ebase + size_t(kGuTcSlabs * kp + slab) * kGuPage4Bytes;
    // Slot reuse: the previous occupant of GU slot `slot` (this unit's page kp - kGuSlots or an
    // earlier GU item) has been read once its sfa (scales, SFB tail) / mma (codes, B) barriers
    // completed the use before; a fresh slot's barriers pass on the fresh parity.
    const uint32_t use = item / uint32_t(kGuSlots);
    slot5_ready(slot);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    // The page's A scales on gsfull, then lane j's SFB row and every lane's arrive-on.
    p_gu_scales_g<kGuPage4PayloadBytes, kScales>(dst, page, sfull, prod.policy);
    if (live)
      p_cp16(dst + kGuSfbSlotOff + lane * 16u,
             xrow + m3moe::arena::kXq4ScaleOff + size_t(kp) * 16u);
    p_cp_arrive(sfull);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    // Behind the slot's MMA: its codes (full), then lane j's eight 16-B code chunks of K page kp
    // and every lane's arrive-on (bfull).
    p_gu_codes_g<kCodes>(dst, page, full, prod.policy);
    if (live) {
      const uint32_t bdst = brow + slot * kBSlotBytes;
      const uint8_t *src = xrow + size_t(kp) * 128u;
#pragma unroll
      for (uint32_t kc = 0; kc < 8u; ++kc)
        p_cp16(bdst + (4u * (kc & 1u) + (kc >> 1)) * npad16, src + 16u * kc);
    }
    p_cp_arrive(bfull);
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
  // Only live expert rows feed SwiGLU. A short group needs one x4
  // read from each accumulator tile even though its MMA has eight columns.
  if (g.n <= 4) {
    float v[4], r[4];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
                 : "r"(tmem + lanes + kGuAccCol)
                 : "memory");
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3])
                 : "r"(tmem + lanes + kGuRemCol + uint32_t(g.npad * q))
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      fold[(q * 32 + lane) * pitch + m] = v[m];
      fold[(128 + 32 * q + lane) * pitch + m] = r[m];
    }
    return;
  }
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
// The SwiGLU epilogue rounds each activation to BF16 before encoding its block.
// One channel ch of token j of the routed SwiGLU (gu_swiglu): gate row ch, up = row 80 + ch of tile
// 0 or, for ch >= 48, the four remainder group partials in group order, both scaled by sg; out of
// line (the epilogue warps 1..3 share their
// sub-partitions' instruction caches with the staging warps 5..7). Same operations in the same
// order as inline.
__device__ __noinline__ float gu_swiglu_ch(const float *fold, int pitch, int j, int ch, float sg) {
  const float gate = __fmul_rn(fold[ch * pitch + j], sg);
  float uraw;
  if (ch < 48) {
    uraw = fold[(80 + ch) * pitch + j];
  } else {
    const int ur = ch - 48;
    uraw =
        __fadd_rn(__fadd_rn(__fadd_rn(fold[(128 + ur) * pitch + j], fold[(160 + ur) * pitch + j]),
                            fold[(192 + ur) * pitch + j]),
                  fold[(224 + ur) * pitch + j]);
  }
  const float up = __fmul_rn(uraw, sg);
  const float gg = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
  const float t_u = __fadd_rn(u, 1.0f);
  return round_bf16(__fmul_rn(__fmul_rn(gg, sigmoid_f32(__fmul_rn(1.702f, gg))), t_u));
}
__device__ __forceinline__ void gu_swiglu(uint8_t *arena, uint32_t epoch, const Group &g, int slab,
                                          float g1v, float gs, int gid, const uint8_t *smem, int t0,
                                          int nthreads) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float *fold = reinterpret_cast<const float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  constexpr int kBlockChannels = 16;
  constexpr int kSlabBlocks = kGuTcSlabChannels / kBlockChannels;
  constexpr int kRowBlocks = kRoutedF / kBlockChannels;
  const int channel = t0 % kBlockChannels;
  const unsigned mask = 0xffffu << (t0 & 16);
  uint8_t *img = arena + arena::dn_img_off(gid);
  // A half warp holds the sixteen BF16 values governed by one E4M3 scale.
  for (int task = t0 / kBlockChannels; task < g.n * kSlabBlocks;
       task += nthreads / kBlockChannels) {
    const int j = task / kSlabBlocks, c = task % kSlabBlocks;
    const int block = slab * kSlabBlocks + c;
    const int ent = list[g.list0 + j], tok = ent >> 2, sel = ent & 3;
    const float st = __uint_as_float(__ldcg(reinterpret_cast<const unsigned int *>(
        arena + m3moe::arena::kXq4 + size_t(tok) * m3moe::arena::kXq4Stride +
        m3moe::arena::kXq4TokScaleOff)));
    const float sg = __fmul_rn(st, g1v);
    const float h = gu_swiglu_ch(fold, pitch, j, 16 * c + channel, sg);
    const float h1 = __shfl_down_sync(mask, h, 1, kBlockChannels);
    const float h2 = __shfl_down_sync(mask, h, 2, kBlockChannels);
    if (channel % 3 == 0) {
      uint8_t *rec = arena + arena::hrec_off(tok, sel) + size_t(6 * block + channel / 3) * 16;
      routed_act_store(rec, h, channel < 15 ? h1 : 0.f, channel < 15 ? h2 : 0.f, epoch);
    }
    const float bmax =
        __uint_as_float(__reduce_max_sync(mask, __float_as_uint(fmaxf(0.f, fabsf(h)))));
    float mul;
    const uint32_t sf = nvfp4_static_sf(bmax, gs, mul);
    if (channel == 0)
      img[arena::kDnImgScalesRel + size_t(j) * kRowBlocks + block] = uint8_t(sf);
    if ((channel & 1) == 0) {
      const size_t offset = (size_t(block / 2) * g.npad + j) * 16 + 8 * (block & 1);
      float lo, hi;
      mul2_rn(lo, hi, h, h1, mul, mul);
      uint32_t codes;
      asm("{ .reg .b8 byte; cvt.rn.satfinite.e2m1x2.f32 byte, %2, %1; "
          "mov.b32 %0, {byte,byte,byte,byte}; }"
          : "=r"(codes)
          : "f"(lo), "f"(hi));
      img[offset + channel / 2] = uint8_t(codes);
    }
  }
  // The Down bulk copies include padded columns of this group's MMA.
  for (int task = g.n * kSlabBlocks + t0; task < g.npad * kSlabBlocks; task += nthreads) {
    const int j = task / kSlabBlocks, block = slab * kSlabBlocks + task % kSlabBlocks;
    const size_t offset = (size_t(block / 2) * g.npad + j) * 16 + 8 * (block & 1);
    *reinterpret_cast<uint64_t *>(img + offset) = 0;
    img[arena::kDnImgScalesRel + size_t(j) * kRowBlocks + block] = 0;
  }
  // Publish generic image stores to the Down producers' async global loads.
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// A routed GU unit whose MMAs are issued and whose epilogue (fold + SwiGLU) is pending: it runs
// inside the next routed GU unit (gu_unit_consumer), inside the CTA's first routed Down unit
// (down_unit_consumer: the GU phase's last pending unit), or in gu_pend_flush (before the Down
// phase's first shared unit, or at its end when no routed Down unit ran). `valid` is uniform over
// the consumer threads.
struct GuPend {
  Group g;
  int slab;
  float g1v;
  uint32_t last; // the unit's last GU ring item: mma[last % 6] phase last / 6 retires its MMAs
  bool valid;
  bool mma_done; // its MMAs were observed retired (gu_pend_quiesce): no further wait on `last`
  int gid;       // the group's global id (group word)
  float gs;      // Down input global scale for this expert
};
constexpr int kGuFoldBarId = 5;        // named barrier: the pending unit's fold rows are written
constexpr int kGuFoldBarThreads = 224; // warps 4..7 arrive, warps 1..3 sync
constexpr int kGuEpiBarId = 6;         // named barrier: warps 1..3 finished the pending epilogue
// Named barrier of a routed Down unit hosting the deferred GU epilogue: warps 0 and 4..7 open the
// unit without warps 1..3 (down_unit_consumer).
constexpr int kDnOpenBarId = 4, kDnOpenBarThreads = 5 * 32;
__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// The caller's barrier joins all image writers before the slab arrival.
template <typename Sync>
__device__ __forceinline__ void gu_group_arrive(uint8_t *arena, const GuPend &pend, int t0,
                                                Sync sync) {
  if (t0 == 0) {
    uint32_t *done = group_done_word(arena, pend.gid);
    if (atom_add_acq_rel_gpu(done, 1u) == kGroupDoneTarget - 1u)
      red_release_gpu_add(done, 1u);
  }
  sync();
}
// The pending routed GU unit's slab epilogue (SwiGLU from the fold into its h records, the group
// image stores and the group release) on threads t0 .. t0 +
// nthreads - 1 with named barrier bar_id: out of line, one copy shared by the in-unit epilogue
// (warps 1..3, barrier kGuEpiBarId) and the flush (all consumer threads, barrier 1 =
// consumer_sync), which keeps the kernel's SASS footprint down. Same operations, stores and
// barriers in the same order as inline.
__device__ __noinline__ void gu_epilogue(uint8_t *arena, uint32_t epoch, GuPend pend,
                                         const uint8_t *smem, int t0, int nthreads, int bar_id) {
  gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, pend.gs, pend.gid, smem, t0, nthreads);
  named_sync(bar_id, nthreads);
  gu_group_arrive(arena, pend, t0, [=] { named_sync(bar_id, nthreads); });
}
// The pending unit's whole epilogue on all consumer threads.
__device__ __forceinline__ void gu_pend_flush(GuPend &pend, uint8_t *arena, uint32_t epoch,
                                              uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t tmem, uint32_t mma_bar_s) {
  if (!pend.valid)
    return;
  if (tid == 0) {
    if (!pend.mma_done)
      mbar_wait(mma_bar_s + (pend.last % uint32_t(kGuSlots)) * 8u,
                (pend.last / uint32_t(kGuSlots)) & 1u);
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
  tc_fence_before();
  consumer_sync();
  static_assert(kConsumerThreads == 256,
                "consumer_sync is named barrier 1 of the 256 consumer threads");
  gu_epilogue(arena, epoch, pend, smem, tid, kConsumerThreads, 1); // barrier 1 = consumer_sync
  pend.valid = false;
}
// Before a shared-expert GU unit (tcgen05 on TMEM columns 160 .. 351; its staging overwrites the B
// ring): the pending unit's MMAs are waited for (they read the B ring), its accumulators stay in
// TMEM and its epilogue stays pending. mma_done records the wait (the shared unit's items are
// big-geometry items and leave the small mma barriers alone; later small items advance them, so
// `last`'s phase is not waited on again).
__device__ __forceinline__ void gu_pend_quiesce(GuPend &pend, int tid, uint32_t mma_bar_s) {
  if (!pend.valid || pend.mma_done)
    return;
  if (tid == 0) {
    // The staging overwrites every B slot the unit's MMAs read: each slot's own mma barrier phase
    // of its last use is waited (the unit's last ring items, one per slot), not only the phase of
    // the unit's last item.
    static_assert(kGuTcPages >= kGuSlots, "a routed GU unit spans every slot of its ring");
    for (uint32_t it = pend.last + 1u - uint32_t(kGuSlots); it <= pend.last; ++it)
      mbar_wait(mma_bar_s + (it % uint32_t(kGuSlots)) * 8u, (it / uint32_t(kGuSlots)) & 1u);
    tc_fence_before();
  }
  consumer_sync();
  pend.mma_done = true;
}
// Consumer side of a GU unit (all 256 consumer threads; TMEM allocated by the kernel). Roles: tid
// 0 issues the MMAs (no wait for their completion: the next unit's warps 4..7 or gu_pend_flush
// observe it); warps 4..7 first drain the pending unit's accumulators into the fold (if any), then
// feed the SFA / SFB banks per page (lane quarter warp & 3); warps 1..3 run the pending unit's
// SwiGLU epilogue meanwhile. The caller makes this unit the pending one.
__device__ __forceinline__ void gu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                 uint32_t epoch, const Group &g, int slab,
                                                 uint8_t *smem, int tid, int lane, int warp,
                                                 uint32_t tmem, uint32_t mma_bar_s,
                                                 uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                                                 uint32_t bfull_bar_s, const GuPend &pend) {
  // The GU geometry (kGuSlots slots: gu_slot_s, slot 5 at kGuSlot5Off).
  const uint32_t slot5_s = smem_u32(smem + kGuSlot5Off);
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  tc_fence_after();
  if (warp == 0) { // warp-wide issue loop, one elected lane issues the MMAs
    // The unit's operand bases as warp-uniform values (warp_uni): same values.
    const uint32_t npad_u = warp_uni(uint32_t(g.npad)), item0_u = warp_uni(item0);
    const uint32_t tmem_u = warp_uni(tmem), ring_u = warp_uni(cons.ring.ring_s),
                   bring_u = warp_uni(bring), slot5_u = warp_uni(slot5_s);
    const uint32_t lbo_b = npad_u * 64u; // the two K32 planes of a B page
    const uint32_t grp_b = npad_u * 16u; // K64 group stride within a plane
    const uint32_t idesc_u = idesc_nvf4(int(npad_u));
    const uint32_t idesc_rem = idesc_nvf4(4 * int(npad_u)); // the stacked remainder: N = 4 npad
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0_u + uint32_t(kp);
      const uint32_t slot = item % uint32_t(kGuSlots), ph = (item / uint32_t(kGuSlots)) & 1u;
      const uint32_t page = gu_slot_s(ring_u, slot5_u, slot);
      const uint32_t sfa = tmem_u + kGuSfaCol + slot * kTcSfaBank;
      const uint32_t bslot = bring_u + slot * kBSlotBytes;
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      mbar_wait(cons.ring.full_s + slot * 8u, ph);
      mbar_wait(bfull_bar_s + slot * 8u, ph);
      // The B rows are the producer lanes' cp.async (generic-proxy) writes, complete behind the
      // bfull phase: ordered before the MMAs' async-proxy reads.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      tc_fence_after();
      const uint32_t sfb = tmem_u + kGuSfbCol + kGuSfbBank * slot;
      // The page's four K64 group MMAs, the remainder MMA (against the stacked B: column block grp
      // = K64 group grp) and the commit in one PTX block (nvf4_gu_page_issue): group grp's
      // descriptors are the group-0 descriptors plus 2 grp kGuT0Lbo (A) / grp grp_b (B) bytes in
      // the 16-B address field (smem addresses below 2^18: no carry into LBO).
      static_assert(kGuRemCol == kGuAccCol + 32u, "the remainder accumulator");
      nvf4_gu_page_issue(tmem_u + kGuAccCol, tmem_u + kGuRemCol, tc_desc(page, kGuT0Lbo, 128u),
                         tc_desc(bslot, lbo_b, 128u), grp_b >> 4, idesc_u, idesc_rem, sfa, sfb,
                         uint32_t(kp), mma_bar_s + slot * 8u);
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    if (pend.valid) {
      // The pending unit's accumulators (its last MMA retired) -> fold rows of lane quarter
      // warp & 3, then hand the fold to warps 1..3. Done before this unit's page-0 SFA arrive,
      // so the issuer's first MMA (overwriting acc / rem) follows these tcgen05.ld.
      if (!pend.mma_done)
        mbar_wait(mma_bar_s + (pend.last % uint32_t(kGuSlots)) * 8u,
                  (pend.last / uint32_t(kGuSlots)) & 1u);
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
      const uint32_t slot = item % uint32_t(kGuSlots), use = item / uint32_t(kGuSlots);
      mbar_wait(gsfull_bar_s + slot * 8u, use & 1u);
      if (use > 0u)
        mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u); // the slot's SFA / SFB banks are free
      tc_fence_after();
      const uint32_t slot_s = gu_slot_s(cons.ring.ring_s, slot5_s, slot);
      const uint32_t src = slot_s + kGuPage4PayloadBytes;
      // SFB: lane j < n = token j's four K64 scale words of this page (every lane quarter).
      uint4 sfb = make_uint4(0u, 0u, 0u, 0u);
      if (live)
        sfb = lds_128(slot_s + kGuSfbSlotOff + uint32_t(lane) * 16u);
      tc_st_sfb4(tmem + quarter + kGuSfbCol + kGuSfbBank * slot, sfb);
      uint32_t rw[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        rw[c] = rlive[c] ? lds_u32(slot_s + kGuSfbSlotOff + roff[c]) : 0u;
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
    // Warps 1..3: the pending unit's SwiGLU epilogue from the fold, next to this unit's MMAs,
    // then its arrival on the group word (the three warps' FC2 image stores complete: barrier 6).
    if (pend.valid) {
      named_sync(kGuFoldBarId, kGuFoldBarThreads);
      gu_epilogue(arena, epoch, pend, smem, tid - 32, 3 * 32, kGuEpiBarId);
    }
  }
  cons.item += uint32_t(kGuTcPages);
}

constexpr uint32_t kDnImgSmemOff =
    moe::kBigOff + ((uint32_t(kRouterBlock) * moe::kDownActStride +
                     uint32_t(kRoutedFGroups) * kRouterBlock * 2u + 127u) &
                    ~127u);       // 46592: past the shared Down block image at kBigOff
constexpr uint32_t kDnAccCol = 0; // 4 x npad columns
constexpr uint32_t kDnSfaCol = kGroupCap * 4;                                    // 128
constexpr uint32_t kDnSfbCol = kDnSfaCol + uint32_t(kSmSlots) * moe::kTcSfaBank; // 288
static_assert(kDnImgSmemOff + uint32_t(arena::kDnImgBytes) <= moe::kBigOff + moe::kBigBytes &&
                  kDnImgSmemOff % 128u == 0u,
              "the Down image buffer fits the big region");
// The second Down image buffer (routed Down units alternate buffers: unit u of the CTA uses buffer
// (u + 1) & 1, the first one buffer 1, so the next unit's image is copied while this unit's MMAs
// read the other one): right behind the first, across the end of the big region into the fold
// region.
constexpr uint32_t kDnImgSmemOff1 = kDnImgSmemOff + uint32_t(arena::kDnImgBytes);
static_assert(kDnImgSmemOff1 % 128u == 0u &&
                  kDnImgSmemOff1 + uint32_t(arena::kDnImgBytes) <= kFoldOff + kFoldBytes,
              "the second Down image buffer is 128-B aligned and ends inside the fold region");
static_assert(kDnSfbCol + 2u * (kRoutedF / 64) <= moe::kTcCols, "Down TMEM");
// Releases of a finished Down task deferred past its closing barriers: the routed unit's tokens
// (list positions list0 .. list0 + n - 1: one piece each on down_tok_word) and / or a shared unit's
// block word (blk >= 0). Every store they publish (the unit's partial / sh_partial rows) precedes
// the unit's closing consumer barrier and done_task's.
struct DnRel {
  uint32_t list0;
  int n;           // routed tokens to release (0: none)
  int blk;         // shared block word to release (-1: none)
  uint32_t amount; // the routed unit's pieces per token (its siblings, or 1 for a half)
};
// Thread t (0 <= t of the issuing range): t < n releases token t's piece; t == 32 the block word
// (another warp).
// Shared Down tickets cover kShDnRun consecutive 128-row blocks of one 64-token block (run r % 14
// of block r / 14): the consumer runs the per-block unit kShDnRun times (each ends with its own
// consumer barrier, the next starts behind it), staging the block's image once per ticket (the
// unit keeps it when the block repeats); the block word gets +2 kShDnRun (FIN's 112-page target).
constexpr int kShDnRun = 4;
static_assert((kDownPagesPerExpert / 2) % kShDnRun == 0,
              "whole runs of 128-row blocks per token block");
__device__ __forceinline__ void dn_rel_issue(uint8_t *arena, const uint8_t *smem, const DnRel &rel,
                                             int t) {
  if (t < rel.n) {
    const int ent = reinterpret_cast<const uint16_t *>(smem + kTabListOff)[rel.list0 + uint32_t(t)];
    red_release_gpu_add(down_tok_word(arena, ent >> 2), rel.amount);
  }
  if (t == 32 && rel.blk >= 0)
    red_release_gpu_add(sh_blk_word(arena, rel.blk), 2u * uint32_t(kShDnRun)); // 2 pages per block
}

__device__ __forceinline__ void down_unit_producer(Producer &prod, const Args &a, const Group &g,
                                                   int gid, int sib, int first, int nitems,
                                                   uint32_t mma_bar_s, uint8_t *arena,
                                                   uint32_t img_s, uint32_t img_bar_s,
                                                   uint32_t gudone_bar_s, bool &gudone_seen,
                                                   uint32_t &next, bool first_unit) {
  const uint8_t *cursor = a.down_pages + size_t(g.e) * kDownExpert4Bytes +
                          (size_t(sib) * kDownItems4PerSlab + size_t(first)) * kDownItem4Bytes;
  const uint32_t item0 = prod.item;
  uint32_t *const gdw = group_done_word(arena, gid);
  uint32_t gd = p_bcast(ld_relaxed_gpu(gdw)); // consumed after item 1 at the earliest (latency
  // overlapped); lane 0's value steers every lane (warp-wide producer)
  bool img_issued = false;
  const int claim_at = nitems - (nitems > kDnClaimAhead ? kDnClaimAhead : kClaimAhead);
#pragma unroll 1
  for (int i = 0; i < nitems; ++i) {
    if (i == claim_at)
      next = p_claim(arena, kCntDownTicket);
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % uint32_t(kSmSlots);
    // The slot's previous item (item - kSmSlots) is read only by its SFA tcgen05.cp and MMAs
    // (async proxy): the commit of its pair (after the pair's second half, covering both halves)
    // releases the slot. Then the item's codes and scales in one bulk copy on full[slot].
    if (item >= uint32_t(kSmSlots)) {
      const uint32_t old_pair = (item - uint32_t(kSmSlots)) / kDownKPages;
      mbar_wait(mma_bar_s + 8u * (old_pair % kDnAccBanks), (old_pair / kDnAccBanks) & 1u);
    }
    const uint32_t dst = prod.ring.ring_s + slot * kSmSlotBytes;
    p_gu_codes_g<kDownItem4Bytes>(dst, cursor, prod.ring.full_s + slot * 8u, prod.policy);
    cursor += kDownItem4Bytes;
    if (!img_issued && i >= 1 && i <= kSmSlots - 1 &&
        (i == kSmSlots - 1 ||
         ((gudone_seen || first_unit) && static_cast<int32_t>(gd - kGroupImgTarget) >= 0))) {
      // The CTA's first routed Down unit copies into buffer 1, which no GU-phase smem use but GU
      // slot 5 and the shared GU staging overlaps: slot 5's readers completed before this unit's
      // first item (to_small: ring_drain of every GU slot's sfa / mma), and every GU task (a shared
      // unit's staging accesses, fenced to the async proxy before its release) was released before
      // this task's send (task k - 2's tfree). Buffer 0 (the second unit's) overlaps the GU fold,
      // which the consumers' end-of-phase epilogue still reads: that copy waits gudone.
      if (!gudone_seen && !first_unit) {
        mbar_wait(gudone_bar_s, 0u);
        gudone_seen = true;
      }
      while (static_cast<int32_t>(gd - kGroupImgTarget) < 0) {
        __nanosleep(32);
        gd = p_bcast(ld_relaxed_gpu(gdw));
      }
      fence_acquire_gpu();
      // Lane 0's load observed the release (its value steers every lane); the warp barrier orders
      // lane 0's acquire before the elected lane's proxy fence and copy.
      __syncwarp();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      // Only the extents the GU epilogues rewrote this call (the only bytes the unit reads).
      const uint32_t np = uint32_t(g.npad);
      const uint8_t *isrc = arena + arena::dn_img_off(gid);
      p_arrive_expect_tx(img_bar_s, 360u * np);
      p_bulk_g2s(img_s, isrc, 320u * np, img_bar_s);
      p_bulk_g2s(img_s + uint32_t(arena::kDnImgScalesRel), isrc + arena::kDnImgScalesRel, 40u * np,
                 img_bar_s);
      img_issued = true;
    }
  }
  prod.item += uint32_t(nitems);
}
__device__ __forceinline__ void down_unit_epilogue(uint8_t *arena, const Args &a, const Group &g,
                                                   int sib, uint8_t *smem, uint32_t tmem, int p,
                                                   int warp, int lane, float alpha2) {
  const int q = warp & 3;
  // A double unit's pairs 14 .. 27 are pairs 0 .. 13 of the next sibling (its accumulator block
  // stays p & 3, the unit's pair count).
  const int spread = down_spread_page(sib + p / kDownPairs4PerSlab, a.rank,
                                      2 * (p % kDownPairs4PerSlab) + (q >> 1));
  const int row = spread * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const uint32_t acc =
      tmem + (uint32_t(q * 32) << 16) + kDnAccCol + uint32_t(g.npad) * uint32_t(p & 3);
  // The partial lines carry the evict_last policy until FIN reads and discards them (fin_rows:
  // every (token, half) of the call once, all four selections and the shared partial).
  const uint64_t keep = l2_evict_last();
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
        st_f32_hint(dst, __fmul_rn(__fadd_rn(__fadd_rn(0.f, v[m]), 0.f), alpha2), keep);
      }
    }
  }
}
// ---- FIN task: token t, owner slices o0 .. o1 - 1 -> this rank's pre-merged RS records ----------
// m[r] = (((p0 w0 + p1 w1) + p2 w2) + p3 w3) + sh (FP32, the selections in order, the shared
// expert last; sh = +0 in a layer without a shared expert) for the rows of the token, as
// kRsRecPerSlice records of three values per owner slice o into owner o's inbox1 slot of this rank.
// Waits the token's down_pieces Down pieces and, with a shared expert, its block's
// kShDownUnitsPerBlock shared Down units (both counters polled together). The rows are
// read in warp windows of 32 records (96 rows of one slice): lane l loads rows 96 v + l + 32 k (k <
// 3) of the four selections' partials and the shared partial (ld.global.cg, every load instruction
// one contiguous 128-B line, so each line is fetched once), computes each row's m with the chain
// above, and lane q assembles record q of the window (rows 3 q .. 3 q + 2: row 3 q + i is value
// (3 q + i) >> 5 of lane (3 q + i) & 31) with shuffles; rows past the slice end are 0, records past
// kRsRecPerSlice are not stored.
constexpr int kFinWinRecs = 32;              // records per warp window
constexpr int kFinWinRows = 3 * kFinWinRecs; // 96 rows
constexpr int kFinSliceWins =
    (kRsRecPerSlice + kFinWinRecs - 1) / kFinWinRecs; // 10 windows per owner slice
constexpr int kFinWinBatch = 5; // windows' loads in flight per warp (75 values per lane)
static_assert(kFinSliceWins * kFinWinRows >= kOwnerRows && kRsRecPerSlice * 3 >= kOwnerRows &&
                  (kRsRecPerSlice - 1) * 3 < kOwnerRows,
              "a slice's windows cover its rows; its last record holds its last rows");
// The rows of a FIN task on kW warps (ltid: the thread's index in the range, sync: the range's
// barrier), behind the caller's acquire of the token's pieces: the route weights (the two route
// records the caller loaded, re-polled until both carry this call's epoch), the windows of the
// slices o0 .. o1 - 1 (window v on the range's warp v % kW, kBatch windows' loads in flight per
// warp), the records, the range's barrier, then the discards. Every record has the same rows and
// summation chain at every kW; only the windows' warps differ.
template <int kW, int kBatch, typename Sync>
__device__ __forceinline__ void fin_rows(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                         int o0, int o1, int ltid, bool shared, uint64_t lo0,
                                         uint64_t hi0, uint64_t lo1, uint64_t hi1, Sync sync) {
  const uint8_t *rr = arena + arena::route_off(t);
  // The route weights (the records loaded by the caller; re-polled only if a tag is not this call's
  // epoch).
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
  const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
  // The range's warp index and window count as warp-uniform values (warp_uni: the same values),
  // so the window loop's control flow is uniform and its shuffles need no collective lowering.
  const int lane = ltid & 31, warp = int(warp_uni(uint32_t(ltid >> 5)));
  const int wins = int(warp_uni(uint32_t((o1 - o0) * kFinSliceWins)));
#pragma unroll 1
  for (int v0 = warp; v0 < wins; v0 += kBatch * kW) {
    float pv[kBatch][3][5];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int v = v0 + b * kW;
      const int o = o0 + v / kFinSliceWins, rbase = (v % kFinSliceWins) * kFinWinRows;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int row = rbase + 32 * k + lane;
        if (v < wins && row < kOwnerRows) {
          const int R = o * kOwnerRows + row;
#pragma unroll
          for (int sel = 0; sel < kTopExperts; ++sel)
            pv[b][k][sel] = __ldcg(p + sel * kH + R);
          pv[b][k][4] = shared ? __ldcg(sh + R) : 0.f;
        }
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int v = v0 + b * kW;
      if (v >= wins) // warp-uniform
        break;
      const int o = o0 + v / kFinSliceWins, win = v % kFinSliceWins, rbase = win * kFinWinRows;
      float m[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        m[k] = 0.f;
        if (rbase + 32 * k + lane < kOwnerRows) {
          float routed = __fmul_rn(pv[b][k][0], w[0]);
          routed = __fadd_rn(routed, __fmul_rn(pv[b][k][1], w[1]));
          routed = __fadd_rn(routed, __fmul_rn(pv[b][k][2], w[2]));
          routed = __fadd_rn(routed, __fmul_rn(pv[b][k][3], w[3]));
          m[k] = __fadd_rn(routed, pv[b][k][4]);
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
        st_rec(a.peers[o] + arena::inbox1_off(epoch, a.rank, t, rec), rv[0], rv[1], rv[2], epoch);
    }
  }
  sync();
  // The rows of slices o0 .. o1 - 1 of the token's four Down partials and its shared partial are
  // dead: the token's FIN runs once per call (its claim word) and the owner ranges of its FIN tasks
  // are disjoint, so this task is their only reader, and every load above returned before the
  // barrier (its value is in a stored record). Slice o of a partial is 28 whole 128-B lines.
  constexpr int kSliceLines = kOwnerRows * 4 / 128;
  static_assert(kOwnerRows * 4 % 128 == 0 && kH * 4 % 128 == 0 && arena::kPartial % 128 == 0 &&
                    arena::kShPartial % 128 == 0 && arena::kShPartialTok % 128 == 0,
                "partial slices are whole L2 lines");
  const int lines = (o1 - o0) * kSliceLines;
  const int parts = shared ? kTopExperts + 1 : kTopExperts;
  for (int i = ltid; i < parts * lines; i += 32 * kW) {
    const int part = i / lines, l = i - part * lines;
    const uint8_t *base = part < kTopExperts ? reinterpret_cast<const uint8_t *>(p + part * kH)
                                             : reinterpret_cast<const uint8_t *>(sh);
    l2_discard(base + size_t(o0) * (kOwnerRows * 4) + size_t(l) * 128u);
  }
}
// ---- Early FIN: warps 1..3 of a routed NVFP4 Down unit (idle there but for dn_rel_issue) run the
// FIN tasks of tokens already complete, so the RS records of most tokens cross NVLink while the
// Down phase still streams the expert pages (the FIN loop after the Down phase then finds their
// claim words taken). One FIN task per token (P = 1: N > kGrid / 2 in this segment) on all eight
// owner slices. Per attempt (at most `tasks` per unit): every token is scanned once (relaxed loads
// of its Down word, its block's shared Down word and its claim word; thread lt: tokens s0 + lt + 96
// i mod N), each warp proposes its lowest lane's ready and unclaimed token, thread 0 claims the
// first proposal its atom.cas (claim word 0 -> 3: both FIN halves) wins, re-reads the two counters
// of the claimed token (monotone, already seen complete by the scanning thread before the barrier:
// no waiting) and acquires them (fence.acquire.gpu) before the range barrier behind which all 96
// threads load the partials. Nothing here waits for another CTA: a token is taken only when
// complete, the attempt ends when no proposal is claimed, so the unit's closing barrier is never
// held by a dependency.
constexpr int kFinAgentBarId = 7; // warps 1..3
constexpr int kFinAgentThreads = 3 * 32;
constexpr int kFinScan = (kTokCap + kFinAgentThreads - 1) / kFinAgentThreads; // 6
constexpr int kFinAgentItems = 28; // routed Down items per early FIN task of a unit (budget)
constexpr int kFinAgentBatch = 3;  // windows' loads in flight per warp (compact early-FIN code)
// The FIN loop's part-task tail: the last kFinHalfTail = kGrid / 8 tokens of the FIN order
// (moeb_body; the latest-completing eighth of a wave, whose FIN after the stream gates their
// OWNER tasks) at every N of the segment (one constant, no N threshold): kFinHalfTail x
// kFinTailParts = 144 part tickets, one wave.
constexpr int kFinHalfTail = kGrid / 8;
// The tail tokens' FIN runs as kFinTailParts part tasks of kWorld / kFinTailParts owner slices each
// (part q claims bit q of the token's FIN claim word; a whole-token claim takes kFinClaimAll), so
// a late token's FIN after the stream is eight short tasks (one owner slice each) on eight CTAs.
constexpr int kFinTailParts = 8;
constexpr uint32_t kFinClaimAll = (1u << kFinTailParts) - 1u;
static_assert(kWorld % kFinTailParts == 0 && kFinTailParts <= 32, "whole owner slices per part");
__device__ __forceinline__ int fin_half_tail(int tokens) {
  return tokens < kFinHalfTail ? tokens : kFinHalfTail;
}
static_assert(
    kWorld % 2 == 0 && (kWorld / 2) * kFinSliceWins == kConsumerWarps * kFinWinBatch,
    "a half FIN task: four owner slices, one load round of kFinWinBatch windows per warp");
static_assert(m3batch::seg::ThisRange::kNMin * 2 > kGrid,
              "one FIN task per token in this segment (tail_parts(n, kWorld) == 1)");
__shared__ int gb_fin_pick[4]; // early FIN: the three warps' proposals, then the claimed token
// Drain progress: the CTA's small-geometry items whose pairs were drained (one writer: warp 4 lane
// 0, after each pair's drain arrival, kDownKPages items at a time; 0 at entry, monotone). The early
// FIN re-attempt's trigger only.
__shared__ uint32_t gb_dn_prog;
__device__ __forceinline__ uint32_t dn_prog_ld() {
  uint32_t v;
  asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];"
               : "=r"(v)
               : "r"(smem_u32(&gb_dn_prog))
               : "memory");
  return v;
}
__device__ __forceinline__ void dn_prog_st(uint32_t v) {
  asm volatile("st.relaxed.cta.shared.b32 [%0], %1;" ::"r"(smem_u32(&gb_dn_prog)), "r"(v)
               : "memory");
}
// Not inlined: its registers are allocated apart from the Down unit's (inlined, its FIN windows
// would raise the Down loop's register pressure until ptxas spills the thread / warp indices
// kernel-wide).
// Re-attempts (double units, N > 3 kGrid: fin_agent_retry_at): an attempt that finds no complete
// unclaimed token is repeated when the unit's drain progress reaches item0 + an eighth of its
// items, then every kDown4Items / 8 items after that, kFinRetries times in all (items 7, 10 and 13
// of a double unit's 56; protocol events, no sleep length), so a token completing while the unit
// streams can still take its FIN into the stream, and a FIN task started by the last re-attempt
// ends well inside the unit, ahead of its closing barrier. A function of N: above 3 kGrid more
// than three FIN / OWNER task waves per CTA follow the stream.
__device__ __forceinline__ uint32_t fin_agent_retry_at(int nitems, int tokens, uint32_t item0) {
  return nitems == 2 * kDown4Items && tokens > 3 * kGrid ? item0 + uint32_t(nitems / 8) : 0u;
}
constexpr int kFinRetries = 3; // re-attempts at items 7, 10 and 13 of a double unit's 56
static_assert(2 * kDown4Items / 8 + (kFinRetries - 1) * (kDown4Items / 8) < 2 * kDown4Items,
              "every trigger lies inside the double unit's items");
__device__ __noinline__ void fin_agent(const Args &a, uint8_t *arena, uint32_t epoch, int lt,
                                       int tasks, uint32_t down_pieces, uint32_t sh_units,
                                       uint32_t retry_at) {
  const int n = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t retry_step = uint32_t(kDown4Items / 8); // 3 items of a double unit
  int retries = retry_at != 0u ? kFinRetries : 0;
  const int lane = lt & 31, w = lt >> 5;
  const auto sync = [] { named_sync(kFinAgentBarId, kFinAgentThreads); };
#pragma unroll 1
  for (int k = 0; k < tasks; ++k) {
    const int s0 = int((uint32_t(blockIdx.x) * 61u + uint32_t(k) * 167u) % uint32_t(n));
    uint32_t dv[kFinScan], cv[kFinScan], sv[kFinScan];
#pragma unroll
    for (int i = 0; i < kFinScan; ++i) {
      const int j = lt + kFinAgentThreads * i;
      const int tok = s0 + j >= n ? s0 + j - n : s0 + j;
      dv[i] = 0u;
      cv[i] = 1u;
      sv[i] = 0u;
      if (j < n) {
        dv[i] = ld_relaxed_gpu(down_tok_word(arena, tok));
        cv[i] = ld_relaxed_gpu(fin_claim_word(arena, tok));
        sv[i] = ld_relaxed_gpu(sh_blk_word(arena, tok / kRouterBlock));
      }
    }
    int cand = -1;
#pragma unroll
    for (int i = kFinScan - 1; i >= 0; --i) {
      const int j = lt + kFinAgentThreads * i;
      const int tok = s0 + j >= n ? s0 + j - n : s0 + j;
      if (j < n && cv[i] == 0u && static_cast<int32_t>(dv[i] - down_pieces) >= 0 &&
          static_cast<int32_t>(sv[i] - sh_units) >= 0)
        cand = tok;
    }
    const uint32_t m = __ballot_sync(0xffffffffu, cand >= 0);
    const int wc = __shfl_sync(0xffffffffu, cand, m != 0u ? __ffs(m) - 1 : 0);
    if (lane == 0)
      gb_fin_pick[w] = m != 0u ? wc : -1;
    sync();
    if (lt == 0) {
      int got = -1;
#pragma unroll 1
      for (int q = 0; q < 3 && got < 0; ++q) {
        const int c = gb_fin_pick[q];
        if (c >= 0 && atomicCAS(fin_claim_word(arena, c), 0u, kFinClaimAll) == 0u)
          got = c;
      }
      if (got >= 0) {
        while (static_cast<int32_t>(ld_relaxed_gpu(down_tok_word(arena, got)) - down_pieces) < 0 ||
               static_cast<int32_t>(ld_relaxed_gpu(sh_blk_word(arena, got / kRouterBlock)) -
                                    sh_units) < 0)
          __nanosleep(32);
        fence_acquire_gpu();
      }
      gb_fin_pick[3] = got;
    }
    sync();
    const int t = gb_fin_pick[3];
    if (t < 0) { // uniform: no complete unclaimed token was proposed or won
      if (retries == 0)
        break;
      // A re-attempt (same budget slot k) once the drain progress reaches retry_at (warp 4
      // advances it through the unit without waiting for warps 1..3: the wait ends).
      while (static_cast<int32_t>(dn_prog_ld() - retry_at) < 0)
        __nanosleep(32);
      --retries;
      retry_at += retry_step;
      --k;
      continue;
    }
    const uint8_t *rr = arena + arena::route_off(t);
    uint64_t lo0, hi0, lo1, hi1;
    ld_rec(rr, lo0, hi0);
    ld_rec(rr + 16, lo1, hi1);
    fin_rows<3, kFinAgentBatch>(a, arena, epoch, t, 0, kWorld, lt, sh_units != 0u, lo0, hi0, lo1,
                                hi1, sync);
  }
}

// The unit's items: nitems items of the sibling from item `first` (even: whole page pairs); item
// first + i is K half (first + i) % 2 of pair (first + i) / 2, whose accumulator (column block pair
// & 3) and drain rows are the pair's, so a half unit runs exactly the MMAs and drains of its pairs
// in the whole unit.
// fin_order_in_down (defined with fin_order_build below): warps 1..3 of the CTA's first routed
// Down unit build the FIN / OWNER / TAIL token order (named barrier 10, a free id).
template <typename Sync>
__device__ __forceinline__ void fin_order_build_g(uint8_t *smem, int n, int lt, int nthr, int lane,
                                                  int lw, Sync &&sync);
constexpr int kFinOrdBarId = 10;
constexpr int kFinOrdThreads = 96;
__device__ __forceinline__ void
down_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, const Group &g, int sib,
                   int first, int nitems, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                   uint32_t mma_bar_s, uint32_t drain_bar_s, uint32_t img_bar0_s,
                   uint32_t img_bar1_s, uint32_t img_use, const DnRel &rel, uint32_t epoch,
                   uint32_t fin_pieces, uint32_t fin_sh_units, int gid, uint32_t amount,
                   uint32_t img_last, const GuPend &pend, uint32_t gu_mma_s, bool fin_build) {
  // Each drain warp loads the expert's scale once, ahead of the image and MMA waits.
  const float alpha2 = warp >= 4 ? __ldg(a.alpha2 + g.e) : 0.f;
  const uint32_t item0 = cons.item;
  const bool defer = pend.valid;
  const uint32_t idesc = idesc_nvf4(g.npad);
  // The unit's image buffer (unit img_use of the CTA: buffer img_use & 1) and its barrier phase:
  // buffer 0 on gb_dnimg_bar (phase j = its j-th image), buffer 1 on the gamma barrier (phase 1 +
  // j; phase 0 was the gamma copy).
  const bool b1 =
      (img_use & 1u) == 0u; // unit 0 (the CTA's first) in buffer 1 (see down_unit_producer)
  const uint32_t img_bar_s = b1 ? img_bar1_s : img_bar0_s;
  const uint32_t img_par = ((img_use >> 1) + (b1 ? 1u : 0u)) & 1u;
  const uint32_t img_off = b1 ? kDnImgSmemOff1 : kDnImgSmemOff;
  if (warp >= 4 && defer) {
    // The pending GU unit's accumulators [kGuAccCol, kGuRemCol + 4 npad) (its last MMA retired)
    // -> the fold rows of lane quarter warp & 3, before this unit's SFB / SFA / accumulator
    // writes of overlapping columns ([128, 160) for SFA slot 0, [0, 4 npad) accumulators): the
    // tcgen05.ld's retire (gu_fold_quarter's wait::ld) ahead of the barrier below, which precedes
    // warp 0's first tcgen05.cp / MMA. Then the fold to warps 1..3 (named barrier 5).
    if (!pend.mma_done)
      mbar_wait(gu_mma_s + (pend.last % uint32_t(kGuSlots)) * 8u,
                (pend.last / uint32_t(kGuSlots)) & 1u);
    tc_fence_after();
    gu_fold_quarter(pend.g, smem, tmem, warp & 3, lane);
    tc_fence_before();
    named_arrive(kGuFoldBarId, kGuFoldBarThreads);
  }
  if (!(defer && warp >= 1 && warp < 4))
    mbar_wait(img_bar_s, img_par);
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
  if (defer) {
    if (warp == 0 || warp >= 4)
      named_sync(kDnOpenBarId, kDnOpenBarThreads);
  } else {
    consumer_sync();
  }
  tc_fence_after();
  if (warp == 0) { // warp-wide issue loop, one elected lane issues the MMAs
    // Per item: its codes and scales (one bulk copy on full[slot]), the five SFA copies into SFA
    // bank `slot`, the five MMAs and, after the pair's second half, the pair's commit to
    // mma[bank]. The producer refills a slot only after the commit of the pair that last used it,
    // so that pair's SFA copies and MMAs (the readers of the slot and of SFA bank `slot`) have
    // completed. Before a pair's first half the issuer waits drain[bank] of pair sequence -
    // kDnAccBanks (the four drain warps' last reads of the accumulator block; see kDnAccBanks).
    // The unit's operand bases as warp-uniform values (warp_uni): same values.
    const uint32_t h_s = warp_uni(smem_u32(smem + img_off));
    const uint32_t npad_u = warp_uni(uint32_t(g.npad)), item0_u = warp_uni(item0),
                   first_u = warp_uni(uint32_t(first));
    const uint32_t tmem_u = warp_uni(tmem), ring_u = warp_uni(cons.ring.ring_s);
    const uint32_t idesc_u = idesc_nvf4(int(npad_u));
    const uint32_t lbo_b = npad_u * 16u;
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      const int pair = int(first_u + uint32_t(i)) / kDownKPages,
                h = int(first_u + uint32_t(i)) % kDownKPages;
      const uint32_t item = item0_u + uint32_t(i);
      const uint32_t slot = item % uint32_t(kSmSlots), ph = (item / uint32_t(kSmSlots)) & 1u;
      const uint32_t page = ring_u + slot * kSmSlotBytes;
      const uint32_t sfa = tmem_u + kDnSfaCol + 32u * slot;
      const uint32_t acc = tmem_u + kDnAccCol + npad_u * uint32_t(pair & 3);
      const uint32_t sequence = item / kDownKPages;
      const uint32_t bank = sequence % kDnAccBanks;
      if (h == 0 && sequence >= kDnAccBanks)
        mbar_wait(drain_bar_s + bank * 8u, ((sequence / kDnAccBanks) - 1u) & 1u);
      mbar_wait(cons.ring.full_s + slot * 8u, ph);
      __syncwarp();
      tc_fence_after();
      // The item's five SFA copies, five K64 MMAs (K64 group k = 5 h + grp of the slice; B: K32
      // columns 2 k, 2 k + 1 of the h codes) and, for h = 1, the pair's commit in one PTX block
      // (nvf4_dn_item_issue): group grp's descriptors are the group-0 descriptors plus 256 grp (A)
      // / 2 grp lbo_b (B) bytes in the 16-B address field (smem addresses below 2^18: no carry
      // into LBO).
      nvf4_dn_item_issue(acc, tc_desc(page, 128u, kDownTcSbo),
                         tc_desc(h_s + 2u * uint32_t(kDownTcGroups * h) * lbo_b, lbo_b, 128u),
                         npad_u, idesc_u, sfa,
                         tmem_u + kDnSfbCol + 2u * uint32_t(kDownTcGroups * h), uint32_t(h),
                         tc_desc(page + kDownItem4ScaleOff, 0u, 128u), mma_bar_s + bank * 8u);
    }
  } else if (warp >= 4) {
    // Warps 4..7, per pair: the pair's commit (its second half's: both halves' SFA copies and ten
    // MMAs), the pair's epilogue, then each warp's drain arrival once its last tcgen05.ld retired
    // (wait::ld, then fence::before_thread_sync). Slot refills do not wait for these warps; the
    // issuer waits the arrivals only before it reuses the accumulator block.
#pragma unroll 1
    for (int i = 0; i < nitems; i += kDownKPages) {
      const uint32_t item = item0 + uint32_t(i);
      const uint32_t sequence = item / kDownKPages, bank = sequence % kDnAccBanks;
      mbar_wait(mma_bar_s + bank * 8u, (sequence / kDnAccBanks) & 1u);
      tc_fence_after();
      down_unit_epilogue(arena, a, g, sib, smem, tmem, (first + i) / kDownKPages, warp, lane,
                         alpha2);
      tc_fence_before();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(drain_bar_s + bank * 8u);
        if (warp == 4) // drain progress (gb_dn_prog: the early FIN re-attempt's trigger only)
          dn_prog_st(item + kDownKPages);
      }
    }
  } else if (warp >= 1) {
    // Warps 1..3 (idle in this unit): the previous task's deferred releases (dn_rel_issue; its
    // stores precede the consumer barriers since), their release fences overlapped with this unit's
    // MMAs; then early FIN tasks of complete tokens (fin_agent: one per kFinAgentItems items of the
    // unit at most), next to this unit's MMAs and drains.
    dn_rel_issue(arena, smem, rel, tid - 32);
    if (defer) {
      // The deferred GU epilogue (SwiGLU from the fold into its h records, the group word arrival
      // and FC2 image stores); this unit runs no early FIN.
      named_sync(kGuFoldBarId, kGuFoldBarThreads);
      gu_epilogue(arena, epoch, pend, smem, tid - 32, 3 * 32, kGuEpiBarId);
      // This unit's image copy complete before warp 1's group-word add below (the discard's
      // last-reader proof: every thread of the unit has waited the image's mbarrier).
      mbar_wait(img_bar_s, img_par);
    } else {
      // Budget: one early FIN task at most per double / whole routed unit and none in a quad
      // unit (a further task on three warps costs more stream time than the FIN loop saves).
      fin_agent(a, arena, epoch, tid - 32,
                nitems > 2 * kDown4Items ? 0 : min(1, nitems / kFinAgentItems), fin_pieces,
                fin_sh_units,
                fin_agent_retry_at(nitems, m3batch::seg::ThisRange::n(a.tokens), item0));
    }
    // fin_order_in_down: the CTA's first routed Down unit builds the FIN / OWNER / TAIL token order
    // on these three warps (idle beside the unit's MMAs and drains; the early FIN warps do not
    // read it), off the GU -> DOWN transition. Its inputs (table, the Down group order) were
    // acquired before the DOWN phase (gb_dnord_bar); its readers (FIN / OWNER / TAIL loops) follow
    // this unit's closing barrier. fin_build is CTA-uniform (moeb_body's fin_built).
    if (fin_build)
      fin_order_build_g(smem, m3batch::seg::ThisRange::n(a.tokens), tid - 32, kFinOrdThreads, lane,
                        warp - 1, [] { named_sync(kFinOrdBarId, kFinOrdThreads); });
    // The group's Down image in the arena: its readers are the group's routed Down units' bulk
    // copies (amounts 4 << hs in all), each complete before its unit's acq_rel add on the group
    // word (every thread waited the image's mbarrier above); the add completing img_last acquires
    // them all and that unit's warp 1 resets the image cache priority (dead for the call; the next
    // call's GU rewrites, before its release, exactly the extents that call's copies read).
    if (warp == 1) {
      uint32_t old = 0u;
      if (lane == 0)
        old = atom_add_acq_rel_gpu(group_done_word(arena, gid), amount);
      if (__shfl_sync(0xffffffffu, old + amount, 0) == img_last) {
        static_assert(arena::kDnImgBytes % 128u == 0u, "the image is whole lines");
        const uint8_t *img = arena + arena::dn_img_off(gid);
        for (int l = lane; l < int(arena::kDnImgBytes / 128u); l += 32)
          release_down_image_line(img + size_t(l) * 128u);
      }
    }
  }
  cons.item += uint32_t(nitems);
  // Deferred GU epilogue: every thread's generic accesses of the fold / GU scratch before the
  // producer's async-proxy copy into image buffer 0 (behind gudone, arrived by the caller after
  // this barrier).
  if (defer)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  tc_fence_before();
  consumer_sync();
  // The group's tokens (one Down piece each, target kDownPiecesPerTok << dn_half_shift per token)
  // are released by the caller: deferred to the next routed Down unit's warps 1..3, or issued
  // before the next shared Down unit / at the phase end.
}

// ---- shared expert: the block images of a_s -----------------------------------------------------
// The block's MXFP8 image of a_s (the tcgen05 Down units' B operand, layout below), quantised ONCE
// per 64-token block into arena::kShQB (the reserved shared-Down image region) by the CTA of the
// block's last shared GU unit (sh_block_arrive) and read by every shared Down unit of the block:
// the token-parallel layer's qmx_group32_bf16_pair bytes. kShBatch tasks' loads (ld.global.cg: a_s
// acquired through the block word) in flight per thread; the task count n x 40 is a multiple of
// 320, so every pass runs whole warps (the pair shuffles).
constexpr uint32_t kShQDoneTarget =
    uint32_t(kGuTilesPerExpert); // the block word: its shared GU units' arrivals
constexpr uint32_t kShQImgTarget = kShQDoneTarget + 1u; // then the release of its image
static_assert(arena::sh_q_off(1) - arena::sh_q_off(0) == arena::kDnQmxBytes &&
                  arena::kShQB % 16 == 0 && arena::kDnQmxBytes % 16 == 0,
              "one bulk-copyable image slot per block");
// The tcgen05 Down units' image of a shared block (rdown_tc_*, in the block's sh_q slot,
// sh_block_quant): the MXFP8
// codes of the 64 token rows as the canonical K-major no-swizzle B operand [token block 8][K chunk
// 40][token 8][16 B] (natural K order, token block stride kDnTcBlkBytes = 5120, the descriptor's
// SBO; LBO 128), then the UE8M0 scales as five tcgen05.cp.32x128b blocks (step set q = K32 groups
// 4 q .. 4 q + 3: lane l, word c = token 32 c + l, byte = group % 4; words 2, 3 zero).
constexpr uint32_t kDnTcBlkBytes = 40u * 128u;              // 5120: 8 tokens x K640
constexpr uint32_t kDnTcSfbOff = 8u * kDnTcBlkBytes;        // 40960
constexpr uint32_t kDnTcImgBytes = kDnTcSfbOff + 5u * 512u; // 43520
static_assert(kDnTcImgBytes <= uint32_t(arena::kDnQmxBytes) && kDnTcImgBytes % 16u == 0u &&
                  kDnTcImgBytes <= moe::kBigBytes && kRoutedFGroups == 20,
              "the tcgen05 Down image fits the block's image slot and the big region");
// The token-parallel layer's qmx_group32_bf16_pair with the tcgen05 image's destinations: this
// thread's 16 codes at dst16, the scale byte (even thread of the pair) at sf_byte.
__device__ __forceinline__ void qmx_group32_bf16_pair_tc(const uint4 (&v)[2], uint8_t *dst16,
                                                         uint8_t *sf_byte, int lane,
                                                         uint32_t shfl_mask) {
  float f[16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t xw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[8 * i + 2 * q] = bf16_lo(xw[q]);
      f[8 * i + 2 * q + 1] = bf16_hi(xw[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f[8 * i + 2 * q]), fabsf(f[8 * i + 2 * q + 1])));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));
  const int e = mx_exponent_bf16_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] = (p01 | (p23 << 16)) & mask;
  }
  *reinterpret_cast<uint4 *>(dst16) = make_uint4(words[0], words[1], words[2], words[3]);
  if ((lane & 1) == 0)
    *sf_byte = uint8_t(mx_scale_byte(e));
}
__device__ __forceinline__ void sh_block_quant(const Args &a, uint8_t *arena, int blk, int tid) {
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  uint8_t *img = arena + arena::sh_q_off(blk);
  // Words 2, 3 of every lane of the five scale blocks (N rows 64..127 of the SFB atom) and the
  // words of tokens n .. 63 (a short last block): zero.
  for (int i = tid; i < 5 * 32; i += kConsumerThreads)
    *reinterpret_cast<uint2 *>(img + kDnTcSfbOff + uint32_t(i / 32) * 512u +
                               uint32_t(i % 32) * 16u + 8u) = make_uint2(0u, 0u);
  for (int i = tid; i < 5 * (64 - n); i += kConsumerThreads) {
    const int k = n + i % (64 - n), qs = i / (64 - n);
    *reinterpret_cast<uint32_t *>(img + kDnTcSfbOff + uint32_t(qs) * 512u + uint32_t(k % 32) * 16u +
                                  uint32_t(k / 32) * 4u) = 0u;
  }
  constexpr int kLanesPerTok = 2 * kRoutedFGroups; // 40 (pairs of half-groups)
  constexpr int kShBatch = 2;                      // tasks' loads in flight per thread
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
        const int k = i / kLanesPerTok, q = (i % kLanesPerTok) >> 1, half = i & 1;
        // The tcgen05 Down image (rdown_tc_*: kDnTcBlkBytes / kDnTcSfbOff): the 16 codes of this
        // thread = K chunk 2 q + half of token k; the scale byte into the group's cp block.
        qmx_group32_bf16_pair_tc(v[b],
                                 img + uint32_t(k / 8) * kDnTcBlkBytes +
                                     uint32_t(2 * q + half) * 128u + uint32_t(k % 8) * 16u,
                                 img + kDnTcSfbOff + uint32_t(q / 4) * 512u +
                                     uint32_t(k % 32) * 16u + uint32_t(k / 32) * 4u +
                                     uint32_t(q % 4),
                                 i, 0xffffffffu);
      }
    }
  }
}
__shared__ uint32_t gb_lastarr;
// After a shared GU unit of block blk (its a_s stores precede the unit consumer's closing
// barrier): one acq_rel arrival on the block word (kCntShQ, reserved for this, reset at
// exit); the arrival returning kShQDoneTarget - 1 (the block's last unit; the RMW chain's release
// sequence orders every unit's a_s stores before it) quantises the block's image and releases it
// (kShQImgTarget). All consumer threads.
__device__ __forceinline__ void sh_block_arrive(const Args &a, uint8_t *arena, int blk, int tid,
                                                uint32_t tiles) {
  // tiles: the unit's 16-row tiles (a 128-row block: 8). The word counts tiles, so the unit whose
  // arrival completes the block's kShQDoneTarget tiles quantises.
  if (tid == 0)
    gb_lastarr = atom_add_acq_rel_gpu(sh_q_word(arena, blk), tiles);
  consumer_sync();
  if (gb_lastarr != kShQDoneTarget - tiles)
    return;
  sh_block_quant(a, arena, blk, tid);
  // Each writer fences its image stores (read by the shared Down units' bulk copies) itself.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    red_release_gpu_add(sh_q_word(arena, blk), 1u);
  // tcgen05 shared GU units (tiles == 8): the block's tcgen05 token rows (arena::kXq, its 8-token
  // blocks of every K448 slice) and its MXFP8 scale rows (arena::kXqScales) are dead: their only
  // readers are the block's ten shared GU
  // units' bulk copies (B slices, token scale rows), each completed (bfull / gb_xq_bar waits before
  // the unit's MMAs) before that unit's acq_rel arrival above, which this (the last) arrival
  // acquired; the barrier above orders that acquire before every thread's discards. Whole lines
  // inside the N-token footprint (3584-B blocks; 64 x 224-B scale rows, or a multiple of 8 tokens);
  // NORM rewrites them for t < N before the next call's kCntNormDone acquire.
  if (tiles == 8u) {
    const int t0 = blk * kRouterBlock, nb = (min(kRouterBlock, a.tokens - t0) + 7) / 8;
    const int nb8 = a.tokens / 8;
    static_assert(kTnBlkBytes % 128u == 0u &&
                      (size_t(kTokTile) * m3moe::arena::kXqScalesTok) % 128u == 0u &&
                      m3moe::arena::kXq % 128u == 0u && m3moe::arena::kXqScales % 128u == 0u,
                  "the block's token rows and scale rows are whole lines");
    constexpr int kBlkLines = int(kTnBlkBytes / 128u); // 28
    const int row_lines = (kG / kTnGroups) * nb * kBlkLines;
    const int scl_lines = int(size_t(nb) * kTokTile * m3moe::arena::kXqScalesTok / 128u);
    for (int i = tid; i < row_lines + scl_lines; i += kConsumerThreads) {
      if (i < row_lines) {
        const int s = i / (nb * kBlkLines), r = i - s * (nb * kBlkLines);
        l2_discard(arena + m3moe::arena::kXq + (size_t(s) * nb8 + size_t(t0 / 8)) * kTnBlkBytes +
                   size_t(r) * 128u);
      } else {
        l2_discard(arena + m3moe::arena::kXqScales + size_t(t0) * m3moe::arena::kXqScalesTok +
                   size_t(i - row_lines) * 128u);
      }
    }
  }
}

// ---- shared-expert GU units: geometry -----------------------------------------------------------
// A unit is one 128-row block of the expert's 640-wide slice (four tile pairs: tile pair P =
// channels 16 P .. + 15 as 8 gate + 8 up rows per tile) against one 64-token block.
constexpr int kRguTilesPerUnit = 2;
constexpr int kRguPairs = kGuTilesPerExpert / kRguTilesPerUnit; // 40 tile pairs per expert
static_assert(kRguPairs * kRguTilesPerUnit == kGuTilesPerExpert && kRguTilesPerUnit * 8 == 16,
              "a GU unit's two tiles are one 16-channel record chunk");
constexpr int kRguBlocks = kRguPairs / 4; // 128-row blocks (four tile pairs) per expert: GU units
static_assert(kRguBlocks * 4 == kRguPairs, "a GU unit is four tile pairs (eight tiles, 128 rows)");

// ---- shared-expert GU on tcgen05 (kind::mxf8f6f4.block_scale, scale_vec::1X) ------------------
// Unit (64-token block, 128-row block blk): tiles 8 blk .. 8 blk + 7 of the shared expert (tile
// pairs 4 blk .. 4 blk + 3) as A (M = 128: tile j at rows 16 j .. 16 j + 15, its gate rows 0..7
// then its up rows 8..15), B = the block's npad = 8 ceil(n / 8) tokens (N = npad <= 64), K = 7168
// as 16 slices of K448 (14 K32 groups, one tcgen05.mma each), every MMA accumulating into one TMEM
// accumulator (D = 128 rows x npad columns, FP32).
// Weights: items of the quarter-page ring geometry over the ring region: item (slice s, tile j) =
// the 14 K32 fragments of page s / 4, quarter s % 4 of tile 8 blk + j (7168 B) in slot 8 (gs & 1)
// + j (kTnSlots = 16 slots of kTnSlotBytes = 7168 B for the CTA's slice gs) and their 224 scale
// bytes (scale panels 2 (s % 4), + 1) in the slot's scale block (kTnScaleOff + 224 slot). Consumer
// warp j re-lays its item out in place (all its fragment reads, __syncwarp, then its stores) into
// the canonical K-major no-swizzle layout: tile rows 0..7 at slot + 0, rows 8..15 at slot +
// kTnHalfOff, K chunk c (16 B) at + 128 c, row r at + 16 r; the slice's 16 8-row core-matrix groups
// are kTnHalfOff = 3584 B apart (SBO, every core matrix 128-B aligned), the K chunks 128 B (LBO),
// and K32 step k starts at + 256 k. The mma.sync A fragment of lane l (a0..a3 = rows l / 4, l / 4 +
// 8 at the K words l % 4 and 4 + l % 4 of the group) lands word for word at the natural K
// positions, and NORM writes the token rows of arena::kXq in natural K order, so A and B pair the
// same K elements.
// Scales (UE8M0, scale_vec::1X): SFA / SFB as tcgen05.cp.32x128b.warpx4 blocks staged in smem
// (the cp-format of the CUTLASS SM100 blockscaled atoms): step set q (K32 steps 4 q .. 4 q + 3 of
// the slice) = 4 columns, column c lane l = row 32 c + l (SFA) or token 32 c + l (SFB, N rounded
// up to the 128-row atom: columns 2, 3 zero; zero for tokens >= npad), byte i = step 4 q + i (the
// scale factor id, in the instruction descriptor and the address' top bits). TMEM (from tmem +
// kTnShCol): slice accumulators [0, 128) (2 x 64, slice buffer gs & 1), SFA [128, 160) (2 x 16),
// SFB [160, 192) (2 x 16). Each slice's 14 MMAs accumulate from zero; the
// partial is promoted into FP32 registers (round to nearest, slices in order) once its MMAs are
// complete, so the tensor core's accumulation chain is K448 long, not K7168.
// Synchronisation per slice gs (buffer b = gs & 1): slot full barriers (producer copies, tx);
// cfree[b] (count 8: each consumer warp after its fence.proxy.async.shared::cta that follows its
// last generic access of its slot and of the SF staging); mdone[b] (tcgen05.commit by tid 0 after
// the slice's tcgen05.cp and MMAs); bfull[b] (the slice's token rows, tx). Producer: slots and B
// buffer b of slice gs are rewritten only after cfree and mdone of slice gs - 2. Consumers: the
// SF staging buffer b is rewritten only after mdone of gs - 2 (the commit tracks the tcgen05.cp
// reads); warp 0 (its elected lane) issues the copies to TMEM and the MMAs after the CTA barrier
// that follows every warp's fence and release, after bfull and tcgen05.fence::after_thread_sync.
// The epilogue reads the accumulator after the unit's last mdone and fence::after_thread_sync, and
// ends with tcgen05.wait::ld, fence::before_thread_sync and a barrier before any later MMA.
constexpr uint32_t kTnSlotBytes = 7168u; // a quarter page's 14 fragments
constexpr uint32_t kTnFragBytes = 7168u;
constexpr uint32_t kTnScaleBytes = 224u; // its scale panels, in the slot's scale block
constexpr uint32_t kTnScaleOff = uint32_t(kTnSlots) * kTnSlotBytes; // the 16 scale blocks
constexpr uint32_t kTnHalfOff = 3584u; // rows 8..15 of a tile in its slot (= slot / 2)
constexpr int kTnSlices = 16;          // K448 slices per unit
constexpr uint32_t kTnPageScaleOff = page_scale_off(1, kGuPageGroups); // 28672
constexpr uint32_t kTnBBufBytes = 8u * kTnBlkBytes;                    // 28672: 64 tokens x 448 B
constexpr uint32_t kTnRowsOff = kFoldOff;                              // token scale rows [64][kG]
constexpr uint32_t kTnStageOff = kFoldOff + 64u * uint32_t(kG); // 2 x (SFA [4][512], SFB [4][512])
constexpr uint32_t kTnStageBytes = 4096u;
constexpr int kTnEpiPitch = 65; // epilogue h staging [64][65] f32 at kFoldOff
// The shared-expert tcgen05 GU units use TMEM columns kTnShCol + [0, 192) (beside the pending
// routed GU unit's accumulator and remainder [0, 160); the routed GU's SFA / SFB banks [160, 448)
// of its six slots are idle between its units).
constexpr uint32_t kTnShCol = 160u;
constexpr uint32_t kMxAccCol = 0u, kMxSfaCol = 128u, kMxSfbCol = 160u; // acc: 2 x 64 (gs & 1)
static_assert(kTnScaleOff + uint32_t(kTnSlots) * kTnScaleBytes == m3moe::kRingBytes &&
                  kTnSlots == 16 && 2u * kTnHalfOff == kTnSlotBytes && kTnHalfOff % 128u == 0u &&
                  28u * 128u == kTnHalfOff && kTnFragBytes == kTnSlotBytes &&
                  kTnSlotBytes % 128u == 0u && uint32_t(kTnGroups) * kFragBytes == kTnFragBytes &&
                  uint32_t(kTnSlices * kTnGroups) == uint32_t(kG) &&
                  4u * 224u == uint32_t(kGuPageGroups) * uint32_t(kTileScaleBytes),
              "16 quarter-page slots tile the ring; a tile's two 8-row halves fit its slot");
static_assert(2u * kTnBBufBytes <= moe::kBigBytes &&
                  kTnStageOff + 2u * kTnStageBytes <= moe::kRingOff &&
                  kFoldOff + 64u * uint32_t(kTnEpiPitch) * 4u <= kRedOff &&
                  kTnStageOff % 16u == 0u && kTnRowsOff % 16u == 0u,
              "two token slice buffers in the big region; scale rows, SF staging and the h staging "
              "below the ring (the route / reduction / raw-scale scratch is idle in the GU phase)");
static_assert(kMxAccCol + 128u <= kMxSfaCol && kMxSfaCol + 32u <= kMxSfbCol &&
                  kTnShCol + kMxSfbCol + 32u <= moe::kTcCols,
              "shared GU TMEM: two slice accumulators, two SFA banks, two SFB banks");
// Barriers of the quarter-page geometry: full slot i (i < 16), cfree 16 + b, mdone 18 + b, bfull
// 20 + b.
__device__ __forceinline__ uint32_t tn_bar(const uint8_t *smem, uint32_t i) {
  return smem_u32(smem + kTnBarOff) + 8u * i;
}
__device__ __forceinline__ void tc_cp_32x128b_e(uint32_t taddr, uint64_t desc) {
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; "
               "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1; }" ::"r"(taddr),
               "l"(desc)
               : "memory");
}
__device__ __forceinline__ void tc_mma_mxf8_e(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                              uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{ .reg .pred acc, e; setp.ne.b32 acc, %6, 0; elect.sync _|e, 0xffffffff; "
               "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
               "[%0], %1, %2, %3, [%4], [%5], acc; }" ::"r"(d),
               "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
// One MXFP8 tcgen05 GU slice's issue (warp-wide, one elected lane): the eight scale-factor copies
// (tcgen05.cp 32x128b.warpx4: SFA / SFB step set q from staging block q at cd0 + 32 q / + 128 + 32
// q in the descriptor's 16-B address field) and the 14 K32 MMAs (step k: A = a0 + step k, B = bd0 +
// 32 (k / 2) + 2 (k & 1) (the token rows' 64-B swizzle atoms, tc_desc_sw64), instruction descriptor
// idesc0 with scale-factor id k & 3 in bits 4..5 and 29..30, SFA / SFB addresses + 4 (k >> 2) with
// id k & 3 in bits 30..31, accumulate from k > 0) in ONE inline-PTX block with one elect.sync: the
// same instructions, operands and order as the per-instruction helpers (tc_cp_32x128b_e,
// tc_mma_mxf8_e), each step's operands formed by PTX adds / ors from the block's
// base operands. kShared: A from shared memory (a0 = its step-0 descriptor, + 16 k); otherwise A in
// TMEM (a0 = its step-0 column address, + 8 k).
__device__ __forceinline__ void mxf8_gu_slice_issue_sh(uint32_t d, uint64_t a0, uint64_t bd0,
                                                       uint32_t idesc0, uint32_t sfa, uint32_t sfb,
                                                       uint64_t cd0) {
  asm volatile(
      "{ .reg .pred e, pf, pt; .reg .b64 c, a, bb; .reg .b32 sa, sb, id; setp.ne.u32 pf, 0, 0; "
      "setp.eq.u32 pt, 0, 0; elect.sync _|e, 0xffffffff; add.u32 sa, %4, 0; add.s64 c, %6, 0; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sb, %5, 0; add.s64 c, %6, 128; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sb], c; add.u32 sa, %4, 4; add.s64 c, %6, 32; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sb, %5, 4; add.s64 c, %6, 160; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sb], c; add.u32 sa, %4, 8; add.s64 c, %6, 64; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sb, %5, 8; add.s64 c, %6, 192; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sb], c; add.u32 sa, %4, 12; add.s64 c, %6, 96; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sa], c; add.u32 sb, %5, 12; add.s64 c, %6, 224; @e "
      "tcgen05.cp.cta_group::1.32x128b.warpx4 [sb], c; or.b32 id, %3, 0; add.u32 sa, %4, 0; "
      "add.u32 sb, %5, 0; add.s64 bb, %2, 0; add.s64 a, %1, 0; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pf; or.b32 "
      "id, %3, 536870928; add.u32 sa, %4, 0; add.u32 sb, %5, 0; or.b32 sa, sa, 1073741824; or.b32 "
      "sb, sb, 1073741824; add.s64 bb, %2, 2; add.s64 a, %1, 16; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 1073741856; add.u32 sa, %4, 0; add.u32 sb, %5, 0; or.b32 sa, sa, 2147483648; or.b32 "
      "sb, sb, 2147483648; add.s64 bb, %2, 32; add.s64 a, %1, 32; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 1610612784; add.u32 sa, %4, 0; add.u32 sb, %5, 0; or.b32 sa, sa, 3221225472; or.b32 "
      "sb, sb, 3221225472; add.s64 bb, %2, 34; add.s64 a, %1, 48; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 0; add.u32 sa, %4, 4; add.u32 sb, %5, 4; add.s64 bb, %2, 64; add.s64 a, %1, 64; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 536870928; add.u32 sa, %4, 4; add.u32 sb, %5, 4; or.b32 sa, sa, 1073741824; or.b32 "
      "sb, sb, 1073741824; add.s64 bb, %2, 66; add.s64 a, %1, 80; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 1073741856; add.u32 sa, %4, 4; add.u32 sb, %5, 4; or.b32 sa, sa, 2147483648; or.b32 "
      "sb, sb, 2147483648; add.s64 bb, %2, 96; add.s64 a, %1, 96; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 1610612784; add.u32 sa, %4, 4; add.u32 sb, %5, 4; or.b32 sa, sa, 3221225472; or.b32 "
      "sb, sb, 3221225472; add.s64 bb, %2, 98; add.s64 a, %1, 112; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 0; add.u32 sa, %4, 8; add.u32 sb, %5, 8; add.s64 bb, %2, 128; add.s64 a, %1, 128; "
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; "
      "or.b32 id, %3, 536870928; add.u32 sa, %4, 8; add.u32 sb, %5, 8; or.b32 sa, sa, 1073741824; "
      "or.b32 sb, sb, 1073741824; add.s64 bb, %2, 130; add.s64 a, %1, 144; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 1073741856; add.u32 sa, %4, 8; add.u32 sb, %5, 8; or.b32 sa, sa, 2147483648; or.b32 "
      "sb, sb, 2147483648; add.s64 bb, %2, 160; add.s64 a, %1, 160; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 1610612784; add.u32 sa, %4, 8; add.u32 sb, %5, 8; or.b32 sa, sa, 3221225472; or.b32 "
      "sb, sb, 3221225472; add.s64 bb, %2, 162; add.s64 a, %1, 176; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; or.b32 "
      "id, %3, 0; add.u32 sa, %4, 12; add.u32 sb, %5, 12; add.s64 bb, %2, 192; add.s64 a, %1, 192; "
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; "
      "or.b32 id, %3, 536870928; add.u32 sa, %4, 12; add.u32 sb, %5, 12; or.b32 sa, sa, "
      "1073741824; or.b32 sb, sb, 1073741824; add.s64 bb, %2, 194; add.s64 a, %1, 208; @e "
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, bb, id, [sa], [sb], pt; }" ::
          "r"(d),
      "l"(a0), "l"(bd0), "r"(idesc0), "r"(sfa), "r"(sfb), "l"(cd0)
      : "memory");
}
// Instruction descriptor: A, B = E4M3 (types 0), K-major, N = npad (bits 17..22: N / 8), UE8M0
// scales (bit 23), M = 128 (bits 27..28: M / 128), SFB id bits 4..5, SFA id bits 29..30.
__device__ __forceinline__ uint32_t idesc_mxf8(int npad, int sf_id) {
  return (uint32_t(sf_id) << 4) | (uint32_t(npad >> 3) << 17) | (1u << 23) | (1u << 27) |
         (uint32_t(sf_id) << 29);
}
// Producer side of a tcgen05 GU unit: per slice gs of the CTA (pgs .. pgs + 15) the eight tile
// items into slots 8 (gs & 1) + j, and from the unit's third slice on the token slice into B buffer
// gs & 1 (the first two are copied by the consumers at the unit start). Slot / buffer reuse: slice
// gs - 2's explicit consumer release (cfree) and its MMAs' completion (mdone). The token rows are
// NORM's (this thread acquired kCntNormDone == N and fenced the async proxy before the first copy).
// kShared: the shared expert's pages (packer mode 1: tile t's page p at (4 t + p) pages), the only
// form this segment builds.
template <bool kShared>
__device__ __forceinline__ void rgu_tc_unit_producer(const Args &a, uint8_t *arena, uint8_t *smem,
                                                     uint32_t ring_s, const Chunk &ch, int blk,
                                                     int tok0, uint32_t &pgs) {
  static_assert(kShared, "the shared expert's GU units only");
  const uint8_t *ebase = a.sh_gu_pages;
  const int npad = (ch.n + 7) & ~7;
  const uint32_t bbytes = uint32_t(npad / 8) * kTnBlkBytes;
  const size_t nb8 = size_t(a.tokens / 8);
#pragma unroll 1
  for (int s = 0; s < kTnSlices; ++s) {
    const uint32_t gs = pgs + uint32_t(s), b = gs & 1u;
    const uint32_t ph = ((gs - 2u) >> 1) & 1u;
    if (gs >= 2u) {
      // The slots and scale blocks of slice gs - 2: the consumers' explicit release (cfree: every
      // warp's generic reads of its slot and scale block, behind its
      // fence.proxy.async.shared::cta).
      mbar_wait(tn_bar(smem, 16u + b), ph);
      // The slice's A is read by its MMAs straight from the slot (the in-place re-layout), so the
      // slot also waits their completion (mdone); so does the token slice's B buffer (an MMA
      // operand in smem), copied below.
      mbar_wait(tn_bar(smem, 18u + b), ph);
    }
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      const uint32_t slot = 8u * b + uint32_t(j);
      const uint8_t *page = ebase + (size_t(4 * (8 * blk + j)) + size_t(s / 4)) * kGuPageBytes;
      const uint32_t full = tn_bar(smem, slot), dst = ring_s + slot * kTnSlotBytes;
      p_arrive_expect_tx(full, kTnFragBytes + kTnScaleBytes);
      // Default L2 policy: the shared expert's pages are read again by its other token blocks.
      p_bulk_g2s(dst, page + size_t(s % 4) * kTnFragBytes, kTnFragBytes, full);
      p_bulk_g2s(ring_s + kTnScaleOff + slot * kTnScaleBytes,
                 page + kTnPageScaleOff + size_t(s % 4) * kTnScaleBytes, kTnScaleBytes, full);
    }
    if (s >= 2) {
      // B buffer b was last read by slice gs - 2's MMAs (s >= 2: a slice of this unit, gs >= 2,
      // whose mdone the slot wait above covered).
      const uint32_t bfull = tn_bar(smem, 20u + b);
      p_arrive_expect_tx(bfull, bbytes);
      p_bulk_g2s(smem_u32(smem + kBigOff) + b * kTnBBufBytes,
                 arena + m3moe::arena::kXq + (size_t(s) * nb8 + size_t(tok0 / 8)) * kTnBlkBytes,
                 bbytes, bfull);
    }
  }
  pgs += uint32_t(kTnSlices);
}
// tcgen05.ld of 32 consecutive columns (this warp's 32 lanes) at taddr.
__device__ __forceinline__ void tc_ld32(uint32_t taddr, float (&v)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]),
                 "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]),
                 "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]),
                 "=f"(v[31])
               : "r"(taddr)
               : "memory");
}
// Consumer side of a tcgen05 GU unit (all 256 consumer threads; warp 0's elected lane issues the
// copies to TMEM, the MMAs and the commits); gs_ctr = the CTA's slices so far (the barrier
// parities). Each slice's 14 MMAs accumulate into the slice buffer's TMEM accumulator from zero;
// the slice's partial is promoted into FP32 registers (racc, round to nearest, slices in order
// 0..15) by the warps once the slice's MMAs completed: warp w holds rows 32 (w & 3) + lane of token
// columns 32 (w >> 2) .. + 31.
// kShared (the only form this segment builds): the unit is (64-token block, 128-row block blk) of
// the shared expert: ch = the block's tokens (list0 unused, tokens tok0 .. tok0 + n - 1), the
// epilogue stores the BF16 a_s of the block's tokens, TMEM at tmem + kTnShCol (the pending routed
// GU unit's accumulators [0, 160) stay untouched).
template <bool kShared>
__device__ __forceinline__ void
rgu_tc_unit_consumer(const Args &a, uint8_t *arena, uint32_t epoch, const Chunk &ch, int blk,
                     int tok0, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem_base,
                     uint32_t ring_s, uint32_t &gs_ctr, uint32_t xq_bar_s, uint32_t &xq_use) {
  static_assert(kShared, "the shared expert's GU units only");
  const uint32_t tmem = tmem_base + kTnShCol;
  const int n = ch.n, npad = (n + 7) & ~7;
  const uint32_t bbytes = uint32_t(npad / 8) * kTnBlkBytes;
  const size_t nb8 = size_t(a.tokens / 8);
  const uint32_t gs0 = gs_ctr;
  const uint32_t rows_s = smem_u32(smem + kTnRowsOff), big_s = smem_u32(smem + kBigOff);
  const int q = warp & 3, ch0 = 32 * (warp >> 2); // this warp's lane quarter, first token column
  const bool drains = ch0 < npad;                 // warp-uniform
  const uint32_t acc_lanes = uint32_t(q * 32) << 16;
  float racc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    racc[i] = 0.f;
  // The partial of slice gs (its MMAs complete: mdone waited, fence::after_thread_sync) added to
  // racc; tcgen05.wait::ld before the values are used.
  const auto promote = [&](uint32_t gs) {
    if (drains) {
      float v[32];
      tc_ld32(tmem + acc_lanes + kMxAccCol + 64u * (gs & 1u) + uint32_t(ch0), v);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = 0; i < 32; i += 2) // racc + v per element, RN pairs (add2_rn)
        add2_rn(racc[i], racc[i + 1], racc[i], racc[i + 1], v[i], v[i + 1]);
    }
  };
  // Unit start: every consumer thread's earlier generic accesses of the scale-row region and of the
  // B buffers (the previous unit's SF staging and epilogue staging) are
  // ordered before the async-proxy copies below (proxy fence, barrier); the B buffers' previous
  // async readers (slices gs0 - 2, gs0 - 1 of the CTA's previous tcgen05 unit) completed before
  // that unit's epilogue (its last mdone waits). NORM's rows were acquired by tid 32 before ROUTE
  // (kCntNormDone == N) and fenced to the async proxy by tid 0 right after TABLE (build_table),
  // before the GU phase's barriers.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0) {
    mbar_arrive_expect_tx(xq_bar_s, uint32_t(npad) * uint32_t(kG));
    bulk_g2s(rows_s, arena + m3moe::arena::kXqScales + size_t(tok0) * m3moe::arena::kXqScalesTok,
             uint32_t(npad) * uint32_t(kG), xq_bar_s);
#pragma unroll 1
    for (int s = 0; s < 2; ++s) {
      const uint32_t b = (gs0 + uint32_t(s)) & 1u, bfull = tn_bar(smem, 20u + b);
      mbar_arrive_expect_tx(bfull, bbytes);
      bulk_g2s(big_s + b * kTnBBufBytes,
               arena + m3moe::arena::kXq + (size_t(s) * nb8 + size_t(tok0 / 8)) * kTnBlkBytes,
               bbytes, bfull);
    }
  }
  mbar_wait(xq_bar_s, xq_use & 1u);
  ++xq_use;
  // This warp's tile of every slice: tile w (its A is re-laid out in smem).
  const int j = warp;
#pragma unroll 1
  for (int s = 0; s < kTnSlices; ++s) {
    const uint32_t gs = gs0 + uint32_t(s), b = gs & 1u;
    const uint32_t slot = 8u * b + uint32_t(j);
    const uint32_t slot_s = ring_s + slot * kTnSlotBytes;
    const uint32_t stage_s = smem_u32(smem + kTnStageOff) + b * kTnStageBytes;
    mbar_wait(tn_bar(smem, slot), (gs >> 1) & 1u);
    {
      // This warp's item: every fragment read before any store (the re-layout is in place).
      uint4 f[kTnGroups];
#pragma unroll
      for (int g = 0; g < kTnGroups; ++g)
        f[g] = lds_128(slot_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      __syncwarp();
#pragma unroll
      for (int g = 0; g < kTnGroups; ++g) {
        const uint32_t o = slot_s + 256u * uint32_t(g) + 4u * uint32_t(lane);
        sts_u32(o, f[g].x);
        sts_u32(o + kTnHalfOff, f[g].y);
        sts_u32(o + 128u, f[g].z);
        sts_u32(o + kTnHalfOff + 128u, f[g].w);
      }
    }
    // Slice gs - 2 (same buffer): its MMAs and tcgen05.cp reads are complete (mdone), so its SF
    // staging may be rewritten and its accumulator (a slice of this unit) is promoted.
    if (gs >= 2u) {
      mbar_wait(tn_bar(smem, 18u + b), ((gs - 2u) >> 1) & 1u);
      tc_fence_after();
      if (s >= 2)
        promote(gs - 2u);
    }
    if (lane < 8) {
      // The shared expert's pages (packer mode 1): the scales of group g at + 16 g + 2 pair (row
      // pair, then row pair + 8); step set q = steps 4 q .. 4 q + 3 of the slice.
      const uint32_t ps = ring_s + kTnScaleOff + slot * kTnScaleBytes + 2u * uint32_t(lane);
      const uint32_t c = uint32_t(j >> 1), l0 = 16u * uint32_t(j & 1) + uint32_t(lane);
#pragma unroll
      for (int qq = 0; qq < 4; ++qq) {
        uint32_t wl = 0u, wh = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int st = 4 * qq + i;
          if (st < kTnGroups) {
            const uint32_t word = lds_u16(ps + 16u * uint32_t(st));
            wl |= (word & 0xffu) << (8 * i);
            wh |= ((word >> 8) & 0xffu) << (8 * i);
          }
        }
        sts_u32(stage_s + 512u * uint32_t(qq) + l0 * 16u + c * 4u, wl);
        sts_u32(stage_s + 512u * uint32_t(qq) + (l0 + 8u) * 16u + c * 4u, wh);
      }
    }
    {
      // SFB word of token k = tid % 64, step set qq = tid / 64 (zero for tokens >= npad); set qq's
      // block (one tcgen05.cp): lane k % 32, word k / 32; words 2, 3 (N rows 64..127 of the
      // 128-row SFB atom) zero.
      const int k = tid & 63, qq = tid >> 6;
      uint32_t w = 0u;
      if (k < npad) {
        const uint32_t src =
            rows_s + uint32_t(k) * uint32_t(kG) + 14u * uint32_t(s) + 4u * uint32_t(qq);
        w = lds_u16(src);
        if (qq < 3)
          w |= lds_u16(src + 2u) << 16;
      }
      const uint32_t dst =
          stage_s + 2048u + 512u * uint32_t(qq) + uint32_t(k & 31) * 16u + uint32_t(k >> 5) * 4u;
      sts_u32(dst, w);
      sts_u32(dst + 8u, 0u);
    }
    // Generic stores (the re-laid-out item, the SF staging) -> the async proxy (MMA, tcgen05.cp);
    // the promotion's tcgen05.ld (retired by wait::ld) before this warp's
    // fence::before_thread_sync; then this warp's arrival on cfree (gs): its
    // explicit release of its slot and staging to the producer, and its hand-over of the slice to
    // warp 0, which waits the same phase (all eight warps' arrivals); no CTA barrier, so
    // the other warps go on to the next slice (at most one ahead: slice gs + 1 waits mdone (gs -
    // 1), i.e. warp 0's issue of gs - 1). No phase of cfree b is skipped by warp 0: cfree (gs + 2)
    // needs every warp past mdone (gs), which follows warp 0's issue of gs.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(tn_bar(smem, 16u + b));
    if (warp == 0) { // warp-wide issue, one elected lane issues the cp / MMAs / commit
      mbar_wait(tn_bar(smem, 16u + b), (gs >> 1) & 1u); // every warp's slice preparation
      mbar_wait(tn_bar(smem, 20u + b), (gs >> 1) & 1u); // the slice's token rows landed
      __syncwarp();
      tc_fence_after();
      // The issue operands' bases as warp-uniform values (REDUX writes a uniform register; every
      // lane holds the same value), so the descriptors stay on the uniform datapath.
      const uint32_t tmem_u = __reduce_max_sync(0xffffffffu, tmem);
      const uint32_t b_u = __reduce_max_sync(0xffffffffu, b);
      const uint32_t npad_u = __reduce_max_sync(0xffffffffu, uint32_t(npad));
      const uint32_t ring_u = __reduce_max_sync(0xffffffffu, ring_s);
      const uint32_t stage_u = smem_u32(smem + kTnStageOff) + b_u * kTnStageBytes;
      const uint32_t sfa = tmem_u + kMxSfaCol + 16u * b_u, sfb = tmem_u + kMxSfbCol + 16u * b_u;
      const uint32_t a_s = ring_u + 8u * b_u * kTnSlotBytes,
                     b_s = smem_u32(smem + kBigOff) + b_u * kTnBBufBytes;
      // Step k's descriptors are the step-0 descriptors plus 256 k bytes (16 k in the 16-B address
      // field: every smem address is below 2^18, so the field never carries into LBO); the scale
      // factor id k & 3 goes into the instruction descriptor and, as the CUTLASS SM100 traits do,
      // into the top bits of the scale addresses (mxf8_gu_slice_issue_*).
      static_assert(kTnBBufBytes % 512u == 0u && kTnBlkBytes % 512u == 0u,
                    "MXFP8 B buffers and their 8-token blocks start on 512-B swizzle boundaries");
      // B: the token rows in the 64-B swizzle layout (tc_desc_sw64); step k at atom k / 2, byte
      // 32 (k & 1) (mxf8_gu_slice_issue_*).
      const uint64_t bd0 = tc_desc_sw64(b_s, kTnBlkBytes), cd0 = tc_desc(stage_u, 0u, 128u);
      const uint32_t idesc0 = idesc_mxf8(int(npad_u), 0);
      mxf8_gu_slice_issue_sh(tmem_u + kMxAccCol + 64u * b_u, tc_desc(a_s, 128u, kTnHalfOff), bd0,
                             idesc0, sfa, sfb, cd0);
      tc_commit_e(tn_bar(smem, 18u + b));
    }
  }
  gs_ctr = gs0 + uint32_t(kTnSlices);
  // The unit's last two slices: their MMAs complete (mdone), promoted in order.
#pragma unroll 1
  for (uint32_t gl = gs0 + uint32_t(kTnSlices) - 2u; gl < gs0 + uint32_t(kTnSlices); ++gl) {
    mbar_wait(tn_bar(smem, 18u + (gl & 1u)), (gl >> 1) & 1u);
    tc_fence_after();
    promote(gl);
  }
  tc_fence_before();
  // Epilogue from racc: gate rows are the lanes with bit 3 clear, the up row of the same channel is
  // lane ^ 8 (tile rows 0..7 gate, 8..15 up; lane quarter q = tile pair 4 blk + q).
  float *hs = reinterpret_cast<float *>(smem + kFoldOff);
  if (drains) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float up = __shfl_xor_sync(0xffffffffu, racc[i], 8);
      const int k = ch0 + i;
      if ((lane & 8) == 0 && k < n)
        hs[k * kTnEpiPitch + 16 * q + 8 * (lane >> 4) + (lane & 7)] = gu_activation(racc[i], up);
    }
  }
  consumer_sync();
  // a_s of token tok0 + k, channels 64 blk .. + 63 (BF16, the shared GU's stores): two channels per
  // thread task.
  for (int task = tid; task < n * 32; task += kConsumerThreads) {
    const int k = task >> 5, c = 2 * (task & 31);
    const uint32_t v = uint32_t(f32_to_bf16_bits(hs[k * kTnEpiPitch + c])) |
                       (uint32_t(f32_to_bf16_bits(hs[k * kTnEpiPitch + c + 1])) << 16);
    *reinterpret_cast<uint32_t *>(arena + m3moe::arena::kAct +
                                  (size_t(tok0 + k) * kSharedF + size_t(64 * blk + c)) * 2u) = v;
  }
  // The a_s stores precede the caller's block arrival (its barrier); the TMEM accesses above
  // precede the next routed unit's (fence pair across the barrier).
  consumer_sync();
  tc_fence_after();
}

// ---- shared-expert Down on tcgen05 (rdown_tc_*) -----------------------------------------------
// Unit (64-token block, 128-row block pb): Down rows 128 pb .. + 127 = pages 2 pb, 2 pb + 1 (64
// rows each) x the K640 slice (the B operand is the block's image of a_s, quantised by its last
// shared GU unit in the tcgen05 layout, sh_block_quant). Items of the Down pair geometry over the
// ring
// region (2 pair slots of kDpSlotBytes = 42240 B): item (unit, K half h) = the fragments of page (2
// pb, h) at slot + 0 and of page (2 pb + 1, h) at slot + 20480 (4 tiles x 10 K32 groups each,
// mma.sync A fragments), their scale panels at slot + 40960 / + 41600; item index dg = the CTA's
// pair items so far, slot dg & 1. Consumer warp j re-lays tile j of the item (page j / 4, tile j %
// 4: its 10 fragments at slot + 5120 j) out in place (all reads, __syncwarp, stores within the same
// 5120 B) into the canonical layout: rows 0..7 / 8..15 of tile j = core-matrix groups 2 j, 2 j + 1
// at slot + 2560 G, K chunk c at + 128 c (LBO 128, SBO 2560, K32 step k at + 256 k). A = the item's
// 128 rows, B = the image's npad tokens of K half h (steps 10 h .. 10 h + 9 of the image: + 256
// (10 h + k), LBO 128, SBO 5120), M = 128, N = npad, one TMEM accumulator per K half (columns 64 h,
// from zero); SFA staged per item (warp j lanes < 8: rows 16 j + lane, + 8) in cp format, SFB the
// image's five cp blocks (copied per unit). The unit's partial row of token k: (0 + p0) + p1 (the
// two K halves in order, FP32 round to nearest), stored to the token's shared partial; the caller
// releases the block word once per ticket.
// Synchronisation: dfull (tx) per item; dcfree (eight warps, after each warp's last generic access
// of its tile of the slot and of the SFA staging, behind fence.proxy.async.shared::cta) and dmdone
// (tcgen05.commit after the item's tcgen05.cp and MMAs): the producer rewrites slot b only after
// both of item dg - 2, the consumers rewrite SFA staging b after dmdone of item dg - 2, and the
// epilogue reads the accumulators after the unit's last dmdone (+ fence::after_thread_sync). The
// image buffer (kBigOff) is restaged only when the block changes, after the previous unit's
// epilogue waited its MMAs (they read the image and its scale blocks).
constexpr int kDnTcBlocks = kDownPagesPerExpert / 2; // 56 128-row Down units per block

constexpr uint32_t kDpSlotBytes = 42240u;
constexpr uint32_t kDpScaleOff = 40960u;
constexpr uint32_t kDpTileSbo = 2560u; // core-matrix group stride (20 K chunks x 128 B)
constexpr uint32_t kDnPageScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups); // 20480
static_assert(2u * kDpSlotBytes <= m3moe::kRingBytes && kDpSlotBytes % 128u == 0u &&
                  kDnPageScaleOff == 20480u && kDownPageBytes == kDnPageScaleOff + 640u &&
                  2u * kDnPageScaleOff == kDpScaleOff && kDpScaleOff + 1280u == kDpSlotBytes &&
                  16u * kDpTileSbo == kDpScaleOff,
              "two Down pair slots in the ring; a tile's two core-matrix groups fit its 5120 B");
__device__ __forceinline__ uint32_t idesc_mxf8_2(int npad, int sfa_id, int sfb_id) {
  return (uint32_t(sfb_id) << 4) | (uint32_t(npad >> 3) << 17) | (1u << 23) | (1u << 27) |
         (uint32_t(sfa_id) << 29);
}
// Producer side: the unit's two items (K halves 0, 1). kShared (the only form this segment builds):
// the shared expert's Down pages (packer mode 0: the same page geometry, the scales of (tile,
// group) as 16 B [pair][row pair, pair + 8] at + 20480 + 16 (10 tile + group)).
template <bool kShared>
__device__ __forceinline__ void rdown_tc_unit_producer(const Args &a, uint8_t *smem,
                                                       uint32_t ring_s, int e, int pb,
                                                       uint32_t &pdg) {
  static_assert(kShared, "the shared expert's Down units only");
  const uint8_t *eb = a.sh_down_pages;
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t dg = pdg + uint32_t(h), b = dg & 1u;
    if (dg >= 2u) {
      const uint32_t ph = ((dg - 2u) >> 1) & 1u;
      mbar_wait(tn_bar(smem, 24u + b), ph);
      mbar_wait(tn_bar(smem, 26u + b), ph);
    }
    const uint32_t full = tn_bar(smem, 22u + b), dst = ring_s + b * kDpSlotBytes;
    p_arrive_expect_tx(full, 2u * kDownPageBytes);
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      const uint8_t *page =
          eb + size_t(2 * pb + i) * kDownKPages * kDownPageBytes + size_t(h) * kDownPageBytes;
      // Default L2 policy: the shared expert's pages are read again by its other token blocks.
      p_bulk_g2s(dst + uint32_t(i) * kDnPageScaleOff, page, kDnPageScaleOff, full);
      p_bulk_g2s(dst + kDpScaleOff + uint32_t(i) * 640u, page + kDnPageScaleOff, 640u, full);
    }
  }
  pdg += uint32_t(kDownKPages);
}
// Consumer side (all 256 consumer threads; warp 0's elected lane issues the tcgen05.cp, MMAs and
// commits). kShared (the only form this segment builds): the unit is (128-row block pb of the
// shared expert, 64-token block key): B = the block's image (sh_block_quant, released at
// kShQImgTarget on its word), partial rows into sh_partial of tokens 64 key + k; the caller
// releases the block word once per ticket (+2 kShDnRun). tmem = the unit's TMEM base (accumulators
// + 0 / + 64, SFA + kMxSfaCol, SFB + kMxSfbCol).
template <bool kShared>
__device__ __forceinline__ void
rdown_tc_unit_consumer(const Args &a, uint8_t *arena, const Chunk &ch, int key, int pb,
                       uint32_t img_target, uint8_t *smem, int tid, int lane, int warp,
                       uint32_t tmem, uint32_t ring_s, uint32_t &dg_ctr, uint32_t qmx_bar_s,
                       uint32_t &qmx_use, int &last_key, uint32_t rel_pieces = 2u) {
  static_assert(kShared, "the shared expert's Down units only");
  const int t0 = key * kRouterBlock;
  const int n = min(kRouterBlock, a.tokens - t0), npad = (n + 7) & ~7;
  const uint32_t img_s = smem_u32(smem + kBigOff);
  if (key != last_key) {
    // The image buffer's earlier generic readers and async readers (the previous unit's MMAs and
    // tcgen05.cp, complete at its epilogue) are done.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
    if (tid == 0) {
      uint32_t *const w = sh_q_word(arena, key);
      while (static_cast<int32_t>(ld_relaxed_gpu(w) - img_target) < 0)
        __nanosleep(32);
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_arrive_expect_tx(qmx_bar_s, kDnTcImgBytes);
      bulk_g2s(img_s, arena + arena::sh_q_off(key), kDnTcImgBytes, qmx_bar_s);
    }
    mbar_wait(qmx_bar_s, qmx_use & 1u);
    ++qmx_use;
    last_key = key;
  }
  const uint32_t dg0 = dg_ctr;
  const int j = warp; // this warp's tile of every item
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t dg = dg0 + uint32_t(h), b = dg & 1u;
    const uint32_t slot_s = ring_s + b * kDpSlotBytes;
    const uint32_t tile_s = slot_s + uint32_t(j) * 5120u; // page j / 4, tile j % 4
    const uint32_t stage_s = smem_u32(smem + kTnStageOff) + b * kTnStageBytes;
    mbar_wait(tn_bar(smem, 22u + b), (dg >> 1) & 1u);
    {
      uint4 f[kDownPageGroups];
#pragma unroll
      for (int g = 0; g < kDownPageGroups; ++g)
        f[g] = lds_128(tile_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      __syncwarp();
#pragma unroll
      for (int g = 0; g < kDownPageGroups; ++g) {
        const uint32_t o = tile_s + 256u * uint32_t(g) + 4u * uint32_t(lane);
        sts_u32(o, f[g].x);
        sts_u32(o + kDpTileSbo, f[g].y);
        sts_u32(o + 128u, f[g].z);
        sts_u32(o + kDpTileSbo + 128u, f[g].w);
      }
    }
    // SFA staging b was last read by item dg - 2's tcgen05.cp (its commit completes dmdone).
    if (dg >= 2u) {
      mbar_wait(tn_bar(smem, 26u + b), ((dg - 2u) >> 1) & 1u);
      tc_fence_after();
    }
    if (lane < 8) {
      // Rows lane (lo bytes) and lane + 8 (hi bytes) of tile j: group g's scales at
      // + 16 (10 (j % 4) + g) + 2 pair of the page's 640-B scale block.
      const uint32_t ps = slot_s + kDpScaleOff + uint32_t(j >> 2) * 640u +
                          uint32_t(10 * (j & 3)) * 16u + 2u * uint32_t(lane);
      const uint32_t c = uint32_t(j >> 1), l0 = 16u * uint32_t(j & 1) + uint32_t(lane);
#pragma unroll
      for (int qq = 0; qq < 3; ++qq) {
        uint32_t wl = 0u, wh = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int st = 4 * qq + i;
          if (st < kDownPageGroups) {
            const uint32_t word = lds_u16(ps + 16u * uint32_t(st));
            wl |= (word & 0xffu) << (8 * i);
            wh |= ((word >> 8) & 0xffu) << (8 * i);
          }
        }
        sts_u32(stage_s + 512u * uint32_t(qq) + l0 * 16u + c * 4u, wl);
        sts_u32(stage_s + 512u * uint32_t(qq) + (l0 + 8u) * 16u + c * 4u, wh);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0)
      mbar_arrive(tn_bar(smem, 24u + b));
    consumer_sync();
    if (warp == 0) { // warp-wide issue, one elected lane issues the cp / MMAs / commit
      tc_fence_after();
      // The item's operand bases in the uniform datapath (warp_uni): same values.
      const uint32_t bu = warp_uni(b), tm_u = warp_uni(tmem), st_u = warp_uni(stage_s),
                     img_u = warp_uni(img_s), slot_u = warp_uni(slot_s),
                     npad_u = warp_uni(uint32_t(npad));
      const uint32_t sfa = tm_u + kMxSfaCol + 16u * bu, sfb = tm_u + kMxSfbCol;
      if (h == 0) {
#pragma unroll
        for (int qq = 0; qq < 5; ++qq)
          tc_cp_32x128b_e(sfb + 4u * uint32_t(qq),
                          tc_desc(img_u + kDnTcSfbOff + 512u * uint32_t(qq), 0u, 128u));
      }
#pragma unroll
      for (int qq = 0; qq < 3; ++qq)
        tc_cp_32x128b_e(sfa + 4u * uint32_t(qq), tc_desc(stage_s + 512u * uint32_t(qq), 0u, 128u));
      // Step k's descriptors: the step-0 descriptors plus 256 k bytes (16 k in the 16-B address
      // field; smem addresses are below 2^18, so the field never carries into LBO).
      const uint64_t ad0 = tc_desc(slot_s, 128u, kDpTileSbo),
                     bd0 =
                         tc_desc(img_s + 256u * uint32_t(kDownPageGroups * h), 128u, kDnTcBlkBytes);
#pragma unroll
      for (int k = 0; k < kDownPageGroups; ++k) {
        const int gk = kDownPageGroups * h + k; // the image's K32 group
        tc_mma_mxf8_e(tmem + kMxAccCol + 64u * uint32_t(h), ad0 + uint64_t(16 * k),
                      bd0 + uint64_t(16 * k), idesc_mxf8_2(npad, k & 3, gk & 3),
                      (sfa + 4u * uint32_t(k >> 2)) | (uint32_t(k & 3) << 30),
                      (sfb + 4u * uint32_t(gk >> 2)) | (uint32_t(gk & 3) << 30), uint32_t(k));
      }
      tc_commit_e(tn_bar(smem, 26u + b));
    }
  }
  dg_ctr = dg0 + uint32_t(kDownKPages);
  {
    // The unit's MMAs are complete (the last item's commit tracks every earlier one).
    const uint32_t dl = dg0 + uint32_t(kDownKPages) - 1u;
    mbar_wait(tn_bar(smem, 26u + (dl & 1u)), (dl >> 1) & 1u);
  }
  tc_fence_after();
  {
    const int q = warp & 3, ch0 = 32 * (warp >> 2);
    if (ch0 < npad) {
      const uint32_t lanes = uint32_t(q * 32) << 16;
      float p0[32], p1[32];
      tc_ld32(tmem + lanes + kMxAccCol + uint32_t(ch0), p0);
      tc_ld32(tmem + lanes + kMxAccCol + 64u + uint32_t(ch0), p1);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      const int row = 128 * pb + 32 * q + lane;
      // (the evict_last policy until FIN's discard, as the routed NVFP4 drain's partial rows)
      const uint64_t keep = l2_evict_last();
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int k = ch0 + i;
        if (k < n) {
          float *dst = reinterpret_cast<float *>(arena + arena::sh_partial_off(t0 + k));
          st_f32_hint(dst + row, __fadd_rn(__fadd_rn(0.f, p0[i]), p1[i]), keep);
        }
      }
    }
  }
  tc_fence_before();
  consumer_sync();
  // The next task's TMEM accesses (a routed Down unit) after this unit's (fence pair).
  tc_fence_after();
}

// The FIN loop's task (all consumer threads): the token's route records, its pieces acquired by tid
// 0, then fin_rows on the eight consumer warps.
__device__ __forceinline__ void fin_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int o0, int o1, int tid, uint32_t down_pieces,
                                          bool shared) {
  const uint32_t sh_units = shared ? uint32_t(kShDownUnitsPerBlock) : 0u;
  // The token's route weights (two epoch-tagged route records, written by ROUTE long before; data
  // and tag in one 16-B record, the tag checked against this call's epoch) are loaded by every
  // thread before the piece wait, so their round trip overlaps it; the partial loads follow the
  // acquire.
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0, hi0, lo1, hi1;
  ld_rec(rr, lo0, hi0);
  ld_rec(rr + 16, lo1, hi1);
  if (tid == 0) {
    for (;;) {
      const uint32_t d = ld_relaxed_gpu(down_tok_word(arena, t));
      const uint32_t sh = ld_relaxed_gpu(sh_blk_word(arena, t / kRouterBlock));
      if (static_cast<int32_t>(d - down_pieces) >= 0 && static_cast<int32_t>(sh - sh_units) >= 0)
        break;
      __nanosleep(32);
    }
    fence_acquire_gpu();
  }
  consumer_sync();
  fin_rows<kConsumerWarps, kFinWinBatch>(a, arena, epoch, t, o0, o1, tid, shared, lo0, hi0, lo1,
                                         hi1, [] { consumer_sync(); });
}

// The OWNER sum of up to two records of a thread at once: the 2 x 8 source records (one per rank)
// are loaded together and re-polled until all carry the epoch; per record the eight ranks' values
// are summed in the fixed 8 -> 4 -> 2 -> 1 tree (f32x2 pairs for words 0 / 1, scalar word 2) and
// rounded to BF16 once, the token-parallel layer's owner_poll_sum arithmetic.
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
constexpr uint32_t kOwnSignWords = uint32_t(kOwnerRows / 32); // 28 per buffer
constexpr uint32_t kOwnSignsOff = kFoldOff + uint32_t(kOwnerRows) * 2u;
constexpr uint32_t kOwnGensOff = kOwnSignsOff + 2u * kOwnSignWords * 4u;
static_assert(kOwnGensOff + uint32_t(kDownPagesPerSlice) * 4u <= kFoldOff + kFoldBytes &&
                  kOwnerRows % 64 == 0 && kDownPagesPerSlice <= kConsumerThreads,
              "OWNER smem: hidden rows, two sign buffers, page generations in the fold region");
__device__ __forceinline__ void owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int pg0, int pg1, uint8_t *smem, int tid, uint32_t sbuf) {
  const int row0 = pg0 * kDownRowsPerPage, row1 = pg1 * kDownRowsPerPage, nrows = row1 - row0;
  const int rec0 = row0 / 3, rec1 = (row1 - 1) / 3;
  uint16_t *hidden = reinterpret_cast<uint16_t *>(smem + kFoldOff); // [<= 896]
  // Sign words (two buffers of 28, task parity sbuf: this task ORs into buffer sbuf, zeroes the
  // other for the next task) and the pages' next generations [14].
  uint32_t *const sign_bufs = reinterpret_cast<uint32_t *>(smem + kOwnSignsOff);
  uint32_t *signs = sign_bufs + sbuf * kOwnSignWords;
  uint32_t *gens = reinterpret_cast<uint32_t *>(smem + kOwnGensOff);
  constexpr size_t kSrcStride = arena::inbox1_off(0u, 1, 0, 0) - arena::inbox1_off(0u, 0, 0, 0);
  // The own copy's header of page pg0 + tid (tid < pg1 - pg0), loaded ahead: its generation,
  // flipped, is the page's next one (read before any publish of the task).
  const int per_peer = (pg1 - pg0) * kMoeAgPacketRecPerPage;
  uint64_t own_lo = 0u, own_hi = 0u;
  if (tid < pg1 - pg0)
    ag_own_header_load(
        a.peers[a.rank] +
            arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + tid) + kMoeAgRecPerPage),
        own_lo, own_hi);
  // The residual_out values of the thread's rows i = tid + 256 k (NORM's rows: tid 0's kCntNormDone
  // acquire after TABLE, ordered before every consumer's later reads by the barriers that follow),
  // loaded before the record polls so that they are in flight together.
  uint16_t rw16[kOwnRowsPerThread];
  const size_t off0 = size_t(t) * kH + size_t(a.rank) * kOwnerRows + row0;
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    rw16[k] =
        i < nrows ? __ldcg(reinterpret_cast<const unsigned short *>(a.residual_out) + off0 + i) : 0;
  }
  // Records rec0 + tid and rec0 + tid + 256 (299 <= 2 x 256) polled together; the thread that
  // stores a row i = 8 j + 7 (relative) also sets its sign, bit j & 3 of sign word i >> 5 (the
  // header's sign of the record whose last word carries the generation), by atomicOr.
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
            if (r + c >= row0 && r + c < row1) {
              const int i = r + c - row0;
              const uint16_t hb = f32_to_bf16_bits(v[q][c]);
              hidden[i] = hb;
              if ((i & 7) == 7 && (hb >> 15) != 0)
                atomicOr(signs + (i >> 5), 1u << ((i >> 3) & 3));
            }
        }
      }
    }
  }
  if (tid < pg1 - pg0)
    gens[tid] = ag_header_generation(own_lo) ^ 1u;
  // The other sign buffer zeroed for the next task (its last reader, the previous task's publish,
  // preceded this task's top barrier; the next task's top barrier orders these stores first).
  if (tid < kOwnSignWords)
    sign_bufs[(sbuf ^ 1u) * kOwnSignWords + uint32_t(tid)] = 0u;
  consumer_sync();
#pragma unroll 1
  for (int k = 0; k < kOwnPubPerThread; ++k) {
    const int idx = tid + k * kConsumerThreads;
    if (idx < kWorld * per_peer) {
      const int remote = idx / per_peer, r = idx - remote * per_peer;
      const int pl = r / kMoeAgPacketRecPerPage, rec = r - pl * kMoeAgPacketRecPerPage;
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)),
                      rec, reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                      signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch, gens[pl]);
    }
  }
  // The own slice's rows i = tid + 256 k (hidden[] is read-only since the barrier above).
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    if (i < nrows) {
      const uint16_t hbits = hidden[i];
      const size_t off = off0 + i;
      reinterpret_cast<uint16_t *>(a.hidden_states)[off] = hbits;
      const uint16_t obits = f32_to_bf16_bits(__fadd_rn(__uint_as_float(uint32_t(hbits) << 16),
                                                        __uint_as_float(uint32_t(rw16[k]) << 16)));
      reinterpret_cast<uint16_t *>(a.output)[off] = obits;
      if (a.aux_out != nullptr)
        reinterpret_cast<uint16_t *>(a.aux_out)[off] = obits;
    }
  }
  // No closing barrier: the OWNER loop's top barrier orders the next task's smem writes.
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
    residual[b] = *reinterpret_cast<const uint4 *>(ro + off[b]);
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
// handles any part count, P = 1 included.
__device__ __forceinline__ int tail_parts(int n, int pmax) {
  const int p = kGrid / n > 1 ? kGrid / n : 1;
  return p < pmax ? p : pmax;
}

// The order of the FIN / OWNER / TAIL tokens: by the key of the token's last entry (its position in
// the Down-ordered entry list, dn_order_build), i.e. by the token's last group in the routed Down
// units' order: the tokens whose Down pieces are expected to complete first come first, so the CTAs
// leaving the Down phase start with tokens that are likely ready. A function of the table alone
// (deterministic, the same in every CTA): a bitmap of the n distinct keys, its word prefix counts,
// then each token's rank. Every ticket maps to exactly one token (a permutation of 0 .. n - 1)
// and every task keeps its waits.
static_assert(kFinWords == 64u && kTopExperts * kTokCap <= 32 * int(kFinWords),
              "two bitmap words per lane of one warp cover the list positions");
// The key of an entry is its position in the Down-ordered entry list (kDnPosOff of its group + its
// index in the group), the routed Down units' schedule (dn_order_build): the keys of the 4 N
// entries are a permutation of 0 .. 4 N - 1, so the token keys (the maximum over its entries) are
// distinct.
__device__ __forceinline__ int fin_last_pos(const uint8_t *smem, int t) {
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *dpos = reinterpret_cast<const uint16_t *>(smem + kDnPosOff);
  uint32_t jm = 0u;
#pragma unroll
  for (int s = 0; s < kTopExperts; ++s) {
    const int i = kTopExperts * t + s;
    const uint32_t e = ent[i], p = pos[i];
    jm = max(jm, uint32_t(dpos[gbase[e] + p / uint32_t(kGroupCap)]) + p % uint32_t(kGroupCap));
  }
  return int(jm);
}
// The NVFP4 Down phase's group order: the groups by token count, the largest first, counts of
// kDnClasses or more in one class (n >= 5, then 4, 3, 2, 1 tokens), each class in group id order
// (the GU phase's order). A Down ticket's pair index maps to group kDnOrdOff [pair / 4]
// (dn_unit_of's group index is a schedule index), so the phase's last rounds run the groups with
// the fewest tokens: few tokens complete only in the last rounds (a token completes with its last
// group's Down units), so the FIN tasks left after the stream shrink, while the early FIN and the
// FIN loop take the others as they complete. Every group keeps its GU well ahead of its Down units
// (the first class, in id order, runs first; the later classes start after it). Built by consumer
// warp 1 behind the table barrier (inside the CTA's first routed GU unit, or behind the GU loop
// when the CTA ran none), published by gb_dnord_bar (mbarrier arrive after a warp barrier behind
// every lane's stores; the producer and the consumers wait it before their Down phase). Lane l
// scans experts 12 l .. 12 l + 11 twice (class counts, then placements) around one warp scan of
// two packed 64-bit counters (kDnClsBits-bit fields per class: groups <= kDnOrdCap, entries <=
// 4 kTokCap, both below 4096, so no field carries into the next); the sums are integers, so the
// order is the same in every CTA.
constexpr int kDnClasses = 5;
constexpr int kDnClsBits = 12;
static_assert(kDnClasses * kDnClsBits <= 64 && kDnOrdCap < (1 << kDnClsBits) &&
                  kTopExperts * kTokCap < (1 << kDnClsBits),
              "packed per-class group / entry counters");
__device__ __forceinline__ uint32_t dn_class(uint32_t m) {
  return m >= uint32_t(kDnClasses) ? 0u : uint32_t(kDnClasses) - m; // m >= 1
}
__device__ __forceinline__ uint32_t dn_field(uint64_t v, uint32_t c) {
  return uint32_t(v >> (uint32_t(kDnClsBits) * c)) & ((1u << kDnClsBits) - 1u);
}
__device__ __forceinline__ uint64_t shfl_up_u64(uint64_t v, int o) {
  const uint32_t lo = __shfl_up_sync(0xffffffffu, uint32_t(v), o),
                 hi = __shfl_up_sync(0xffffffffu, uint32_t(v >> 32), o);
  return (uint64_t(hi) << 32) | lo;
}
__device__ __forceinline__ uint64_t shfl_u64(uint64_t v, int l) {
  const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(v), l),
                 hi = __shfl_sync(0xffffffffu, uint32_t(v >> 32), l);
  return (uint64_t(hi) << 32) | lo;
}
__device__ __forceinline__ void dn_order_build(uint8_t *smem, int lane) {
  const uint32_t *eoff = reinterpret_cast<const uint32_t *>(smem + kTabEoffOff);
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  uint16_t *ord = reinterpret_cast<uint16_t *>(smem + kDnOrdOff);
  uint16_t *dpos = reinterpret_cast<uint16_t *>(smem + kDnPosOff);
  constexpr int kPer = kExperts / 32;
  static_assert(kPer * 32 == kExperts, "whole experts per lane");
  uint64_t gp = 0u, ep = 0u; // the lane's groups / entries per class (packed fields)
#pragma unroll 1
  for (int i = 0; i < kPer; ++i) {
    const int e = lane * kPer + i;
    const uint32_t ne = eoff[e + 1] - eoff[e];
#pragma unroll 1
    for (uint32_t q0 = 0u; q0 < ne; q0 += uint32_t(kGroupCap)) {
      const uint32_t m = min(ne - q0, uint32_t(kGroupCap));
      const uint32_t sh = uint32_t(kDnClsBits) * dn_class(m);
      gp += uint64_t(1u) << sh;
      ep += uint64_t(m) << sh;
    }
  }
  uint64_t gi = gp, ei = ep; // inclusive prefix over the lanes
#pragma unroll 1
  for (int o = 1; o < 32; o <<= 1) {
    const uint64_t x = shfl_up_u64(gi, o), y = shfl_up_u64(ei, o);
    if (lane >= o) {
      gi += x;
      ei += y;
    }
  }
  const uint64_t tg = shfl_u64(gi, 31), te = shfl_u64(ei, 31);
  // The lane's running schedule index / entry position per class: the classes before c (their
  // totals), then the lower lanes' share of class c (the exclusive prefix).
  uint64_t gc = gi - gp, ec = ei - ep, cg = 0u, ce = 0u;
#pragma unroll 1
  for (uint32_t c = 1; c < uint32_t(kDnClasses); ++c) {
    cg += uint64_t(dn_field(tg, c - 1u) + dn_field(cg, c - 1u)) << (uint32_t(kDnClsBits) * c);
    ce += uint64_t(dn_field(te, c - 1u) + dn_field(ce, c - 1u)) << (uint32_t(kDnClsBits) * c);
  }
  gc += cg;
  ec += ce;
#pragma unroll 1
  for (int i = 0; i < kPer; ++i) {
    const int e = lane * kPer + i;
    const uint32_t ne = eoff[e + 1] - eoff[e];
#pragma unroll 1
    for (uint32_t q0 = 0u; q0 < ne; q0 += uint32_t(kGroupCap)) {
      const uint32_t m = min(ne - q0, uint32_t(kGroupCap));
      const uint32_t c = dn_class(m), sh = uint32_t(kDnClsBits) * c;
      const uint32_t gid = gbase[e] + q0 / uint32_t(kGroupCap);
      ord[dn_field(gc, c)] = uint16_t(gid);
      dpos[gid] = uint16_t(dn_field(ec, c));
      gc += uint64_t(1u) << sh;
      ec += uint64_t(m) << sh;
    }
  }
}
__device__ __forceinline__ int dn_group_of(const uint8_t *smem, int k) {
  return int(reinterpret_cast<const uint16_t *>(smem + kDnOrdOff)[k]);
}
// Built by nthr threads (thread lt, group warp lw, the group's barrier sync): every consumer, or
// warps 1..3 inside the CTA's first routed Down unit (fin_order_in_down).
template <typename Sync>
__device__ __forceinline__ void fin_order_build_g(uint8_t *smem, int n, int lt, int nthr, int lane,
                                                  int lw, Sync &&sync) {
  uint32_t *bits = reinterpret_cast<uint32_t *>(smem + kFinBitsOff);
  uint32_t *pre = reinterpret_cast<uint32_t *>(smem + kFinPreOff);
  uint16_t *order = reinterpret_cast<uint16_t *>(smem + kFinOrderOff);
#pragma unroll 1
  for (int w = lt; w < int(kFinWords); w += nthr)
    bits[w] = 0u;
  sync();
#pragma unroll 1
  for (int t = lt; t < n; t += nthr) {
    const int jm = fin_last_pos(smem, t);
    atomicOr(bits + (jm >> 5), 1u << (jm & 31));
  }
  sync();
  if (lw == 0) {
    const uint32_t c0 = __popc(bits[2 * lane]), c1 = __popc(bits[2 * lane + 1]);
    uint32_t s = c0 + c1;
#pragma unroll 1
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t x = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o)
        s += x;
    }
    pre[2 * lane] = s - c0 - c1;
    pre[2 * lane + 1] = s - c1;
  }
  sync();
#pragma unroll 1
  for (int t = lt; t < n; t += nthr) {
    const int jm = fin_last_pos(smem, t);
    const uint32_t r = pre[jm >> 5] + uint32_t(__popc(bits[jm >> 5] & ((1u << (jm & 31)) - 1u)));
    order[r] = uint16_t(t);
  }
  sync();
}
__device__ __forceinline__ void fin_order_build(uint8_t *smem, int n, int tid, int lane, int warp) {
  fin_order_build_g(smem, n, tid, kConsumerThreads, lane, warp, [] { consumer_sync(); });
}
__device__ __forceinline__ int fin_token_of(const uint8_t *smem, int i) {
  return int(reinterpret_cast<const uint16_t *>(smem + kFinOrderOff)[i]);
}

// ---- kernel body ----------------------------------------------------------------------------
constexpr uint32_t kTaskEnd = 0xffffffffu;

__shared__ Args gb_args; // MoeArgsMx + the step's N / B, assembled by thread 0 at entry
__shared__ uint32_t gb_epoch;
__shared__ uint32_t gb_epoch_b;
__shared__ __align__(8) uint64_t gb_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t gb_gsfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_bfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_sfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_mma_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_nin_bar[3];
__shared__ __align__(8) uint64_t gb_xq_bar;
__shared__ __align__(8) uint64_t gb_xq2_bar; // NVFP4 shared GU: the second staging buffer
__shared__ __align__(8) uint64_t gb_tfull_bar[2];
__shared__ __align__(8) uint64_t gb_tfree_bar[2];
__shared__ __align__(8) uint64_t gb_table_bar;
__shared__ __align__(8) uint64_t gb_route_bar; // this CTA's consumers left the ROUTE loop
__shared__ __align__(8) uint64_t gb_norm_bar;  // this CTA's consumers left the NORM phase
__shared__ __align__(8) uint64_t
    gb_dnimg_bar; // Down: the group's (chunk's) B image landed in shared memory
__shared__ __align__(8) uint64_t gb_gudone_bar;  // consumers left the GU phase (image buffer free)
__shared__ __align__(8) uint64_t gb_dnord_bar;   // the Down group order is built
__shared__ __align__(8) uint64_t gb_findone_bar; // the consumers left the FIN loop (exit arrival)
__shared__ TaskSlot gb_task[2];
__shared__ uint32_t gb_tmem;
__shared__ uint32_t gb_word;

__device__ __forceinline__ int router_jobs_n(int tokens) {
  return kRouterBlockJobs *
         ((tokens + kRouterBlock - 1) / kRouterBlock - (rt_tail(tokens) ? 1 : 0));
}
__device__ __forceinline__ int router_jobs(int tokens) {
  return kRouterBlockJobs *
         ((tokens + kRouterBlock - 1) / kRouterBlock - (rt_tail(tokens) ? 1 : 0));
}
// The GU / Down unit spaces: R routed units (8 / 4 per group) and S shared-expert units (kRguBlocks
// GU units / kDnTcBlocks / kShDnRun Down tickets per 64-token block). unit_of_ticket: the first 2
// min(S, R) tickets alternate shared (even) / routed (odd), the rest are the larger kind's (the
// same mapping in the producer and the consumers); returns true for a shared unit, idx = its index
// in its kind (shared GU unit i = (128-row block i / nblk, block i % nblk); shared Down ticket i =
// (run i % 14, block i / 14), block-major, so a block's shared Down units complete together).
__device__ __forceinline__ bool unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t &idx) {
  const uint32_t m = S < R ? S : R;
  if (u < 2u * m) {
    idx = u >> 1;
    return (u & 1u) == 0u;
  }
  idx = m + (u - 2u * m);
  return S > R;
}
// The GU phase's unit space: with R >= 2 S, the S shared units are spread in proportion over the
// first Ts = S + R - floor(R / 8) tickets (ticket u is shared unit floor(u S / Ts) when
// floor((u + 1) S / Ts) steps, otherwise routed unit u - floor((u + 1) S / Ts): a bijection), the
// last floor(R / 8) tickets are routed (shared units are L2-bound: a sparse spread keeps most CTAs
// on the routed pages; their images are ready before the Down phase). Otherwise unit_of_ticket.
__device__ __forceinline__ bool gu_unit_of_ticket(uint32_t u, uint32_t S, uint32_t R,
                                                  uint32_t &idx) {
  if (S == 0u || 2u * S > R)
    return unit_of_ticket(u, S, R, idx);
  // Proportional spread over Ts = S + R - floor(R / 8) tickets (the last floor(R / 8) routed only);
  // Ts per call from an opaque copy of R (kept out of the producer's 40-register loop state).
  uint32_t rr = R;
  asm volatile("" : "+r"(rr));
  const uint32_t Ts = S + rr - rr / 8u;
  if (u < Ts) {
    const uint32_t a = (u * S) / Ts, b = ((u + 1u) * S) / Ts;
    idx = b != a ? a : u - b;
    return b != a;
  }
  idx = u - S;
  return false;
}
__device__ __forceinline__ uint32_t routed_gu_units(const uint8_t *smem) {
  return 8u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
}
// A layer has a shared expert unless its plan passes no shared pages (sh_gu_pages == sh_down_pages
// == nullptr, a property of the model's layer structure); without one the S shared units of both
// phases are 0.
__device__ __forceinline__ bool has_shared_expert(const Args &a) {
  return a.sh_gu_pages != nullptr;
}
// One tcgen05 unit per (128-row block, 64-token block) (rgu_tc_unit_*<true>).
__device__ __forceinline__ uint32_t shared_gu_units(int tokens, bool shared) {
  return shared ? uint32_t(kRguBlocks) * uint32_t((tokens + kRouterBlock - 1) / kRouterBlock) : 0u;
}
__device__ __forceinline__ uint32_t shared_down_units(int tokens, bool shared) {
  return shared ? uint32_t(kDnTcBlocks / kShDnRun) *
                      uint32_t((tokens + kRouterBlock - 1) / kRouterBlock)
                : 0u;
}
// Routed NVFP4 Down units in halves. A (group, sibling) unit is the sibling's kDown4Items items =
// 14 page pairs, each pair's two K halves accumulated in its own accumulator and drained into its
// own 128 rows of the token partials: the pairs are independent, so the unit splits into a first
// half (pairs 0..6, items 0..13) and a second half (pairs 7..13, items 14..27) that any two CTAs
// run with the same MMAs, accumulators and drains (same values, same rows). With few routed Down
// units (G <= kGrid groups, i.e. at most four whole units per CTA of the grid, and 4 G + S <= 6
// kGrid with the S shared units) the whole units leave the phase's last round ragged and put a
// whole 28-item unit behind the last groups' images (the last GU tickets); halves give the grid
// twice the units at half the length (each copies its group's image once more). Returns the shift
// hs (0: whole units, 1: halves), a function of the table and the task counts only (the same in
// every CTA): routed unit r of the 4 G << hs is schedule index r >> (2 + hs) (group kDnOrdOff
// [index], dn_order_build), sibling (r >> hs) & 3, first item (r & hs) x kDnHalfItems,
// and a token's FIN waits kDownPiecesPerTok << hs pieces (one per routed Down unit of each of its
// groups).
constexpr int kDnHalfItems = kDown4Items / 2; // 14 items = 7 page pairs
static_assert(kDown4Items % (2 * kDownKPages) == 0 && kDnHalfItems > kRingSlots &&
                  kDnHalfItems > kSmSlots && kDnHalfItems > kClaimAhead,
              "a half unit: whole page pairs, longer than the ring and the claim-ahead distance");
__device__ __forceinline__ uint32_t dn_half_shift(const uint8_t *smem, int tokens, bool shared) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  return (G <= uint32_t(kGrid) &&
          4u * G + shared_down_units(tokens, shared) <= 6u * uint32_t(kGrid))
             ? 1u
             : 0u;
}
constexpr uint32_t kDnDoubleRounds = 5u;
// Rounds of whole units (one (group, sibling) pair each) kept at the phase's end, a function of the
// call's token count: none in this segment (their extra unit boundaries cost more than their
// early-FIN slots save); two above 4 kGrid tokens (outside this segment's range).
__device__ __forceinline__ uint32_t dn_whole_rounds(int tokens) {
  return tokens <= 4 * kGrid ? 0u : 2u;
}
__device__ __forceinline__ uint32_t dn_double_units(uint32_t P, int tokens) {
  const uint32_t W = dn_whole_rounds(tokens) * uint32_t(kGrid);
  const uint32_t rest = P > W ? P - W : 0u;
  return min(rest / 2u, kDnDoubleRounds * uint32_t(kGrid));
}
__device__ __forceinline__ uint32_t dn_quad_units(uint32_t P, int tokens) {
  const uint32_t W = dn_whole_rounds(tokens) * uint32_t(kGrid);
  const uint32_t rest = P > W ? P - W : 0u;
  return (rest - 2u * dn_double_units(P, tokens)) / 4u;
}
struct DnUnit {
  int gid, sib, first, nitems;
  uint32_t amount;
};
__device__ __forceinline__ DnUnit dn_unit_of(uint32_t r, uint32_t P, uint32_t hs, int tokens) {
  DnUnit d;
  if (hs != 0u) {
    const uint32_t pair = r >> 1;
    d.gid = int(pair >> 2);
    d.sib = int(pair & 3u);
    d.first = int(r & 1u) * kDnHalfItems;
    d.nitems = kDnHalfItems;
    d.amount = 1u;
    return d;
  }
  const uint32_t Qn = dn_quad_units(P, tokens), Dn = dn_double_units(P, tokens);
  uint32_t pair, sibs;
  if (r < Qn) {
    pair = 4u * r;
    sibs = 4u;
  } else if (r < Qn + Dn) {
    pair = 4u * Qn + 2u * (r - Qn);
    sibs = 2u;
  } else {
    pair = 4u * Qn + 2u * Dn + (r - Qn - Dn);
    sibs = 1u;
  }
  d.gid = int(pair >> 2);
  d.sib = int(pair & 3u);
  d.first = 0;
  d.nitems = int(sibs) * kDown4Items;
  d.amount = sibs;
  return d;
}
__device__ __forceinline__ uint32_t routed_down_units(const uint8_t *smem, uint32_t hs,
                                                      int tokens) {
  const uint32_t P = 4u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  return hs != 0u ? 2u * P : P - 3u * dn_quad_units(P, tokens) - dn_double_units(P, tokens);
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

// ---- tcgen05 ROUTER: the job's MMA issue, TMEM stores, consumer and producer sides ------------
// Instruction descriptor, kind::f16: D = F32 (bits 4..5 = 1), A = B = BF16 (bits 7..9 and 10..12 =
// 1), both K-major (bits 15, 16 clear), N = npad (bits 17..22: N / 8), M = 128 (bits 24..28: M /
// 16).
__device__ __forceinline__ uint32_t idesc_rt(int npad) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (uint32_t(npad >> 3) << 17) | (8u << 24);
}
// One router chunk's 14 K16 MMAs (warp-wide, one elected lane) in ONE inline-PTX block with one
// elect.sync: step i into accumulator d0 (steps 0..6) or d0 + kRtDCols (steps 7..13, the second
// K112 chain), A = a0 + 8 i (TMEM), B = bd0 + 32 (i / 2) + 2 (i & 1) (the 16-B address field:
// atom i / 2, byte 32 (i & 1) of the 64-B swizzled rows, tc_desc_sw64), accumulate except at
// steps 0 and 7. No disable-output-lane vector (an all-zero vector disables no lane of D: the same
// MMAs); the operands are warp-uniform (warp_uni at the call), so ptxas forms every step's TMEM
// addresses and descriptor in the uniform datapath, with no R2UR moves per MMA.
__device__ __forceinline__ void rt_chunk_issue(uint32_t d0, uint32_t a0, uint64_t bd0,
                                               uint32_t idesc) {
  static_assert(kRtDCols == 72u && kRtKSteps == 14, "the PTX block's accumulator step and count");
  asm volatile(
      "{ .reg .pred e, pf, pt; .reg .b64 c, a, bb; .reg .b32 sa, sb, id, dd, at; setp.ne.u32 pf, "
      "0, 0; setp.eq.u32 pt, 0, 0; elect.sync _|e, 0xffffffff; add.u32 dd, %0, 0; add.u32 at, %1, "
      "0; add.s64 bb, %2, 0; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pf; add.u32 "
      "dd, %0, 0; add.u32 at, %1, 8; add.s64 bb, %2, 2; @e tcgen05.mma.cta_group::1.kind::f16 "
      "[dd], [at], bb, %3, pt; add.u32 dd, %0, 0; add.u32 at, %1, 16; add.s64 bb, %2, 32; @e "
      "tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; add.u32 dd, %0, 0; add.u32 at, "
      "%1, 24; add.s64 bb, %2, 34; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; "
      "add.u32 dd, %0, 0; add.u32 at, %1, 32; add.s64 bb, %2, 64; @e "
      "tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; add.u32 dd, %0, 0; add.u32 at, "
      "%1, 40; add.s64 bb, %2, 66; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; "
      "add.u32 dd, %0, 0; add.u32 at, %1, 48; add.s64 bb, %2, 96; @e "
      "tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; add.u32 dd, %0, 72; add.u32 at, "
      "%1, 56; add.s64 bb, %2, 98; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pf; "
      "add.u32 dd, %0, 72; add.u32 at, %1, 64; add.s64 bb, %2, 128; @e "
      "tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; add.u32 dd, %0, 72; add.u32 at, "
      "%1, 72; add.s64 bb, %2, 130; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; "
      "add.u32 dd, %0, 72; add.u32 at, %1, 80; add.s64 bb, %2, 160; @e "
      "tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; add.u32 dd, %0, 72; add.u32 at, "
      "%1, 88; add.s64 bb, %2, 162; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; "
      "add.u32 dd, %0, 72; add.u32 at, %1, 96; add.s64 bb, %2, 192; @e "
      "tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; add.u32 dd, %0, 72; add.u32 at, "
      "%1, 104; add.s64 bb, %2, 194; @e tcgen05.mma.cta_group::1.kind::f16 [dd], [at], bb, %3, pt; "
      "}" ::"r"(d0),
      "r"(a0), "l"(bd0), "r"(idesc)
      : "memory");
}
// Two K16 steps of a 16-row tile: this warp's 16 lanes at taddr (lane field), 16 consecutive
// columns; f0 / f1 the lane's mma.sync A fragments of the two steps (16x128b, x4 repetitions along
// the columns: r0 / r1 lanes l / 4, l / 4 + 8 at column l % 4, r2 / r3 at column 4 + l % 4, then
// the second step's four words at + 8).
__device__ __forceinline__ void tc_st_rt2(uint32_t taddr, const uint4 &f0, const uint4 &f1) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x128b.x4.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(f0.x), "r"(f0.y), "r"(f0.z), "r"(f0.w), "r"(f1.x), "r"(f1.y), "r"(f1.z), "r"(f1.w)
      : "memory");
}
// Consumer side of a router job (all 256 consumer threads; warp 0's elected lane issues the MMAs
// and the commits). gs_ctr = the CTA's router chunks so far (the router barriers' parities; the
// producer's pc counts the same chunks: the same jobs in the task channel's order). The job's n-row
// read count is incremented at its end by tid 64 (kRtCountOff; published once behind TABLE).
// Accumulation: the tensor core's FP32 chain is K112 (7 MMAs): chunk gs's K16 steps 0..6 go to
// accumulator 2 (gs & 1), steps 7..13 to accumulator 2 (gs & 1) + 1 (each from zero); once the
// chunk's MMAs completed (mdone) every warp adds both partials of its rows and token columns into
// FP32 registers (racc, round to nearest, K order: chunk by chunk, step half 0 then 1) -- the
// promotion of chunk gs - 2 at the top of chunk gs, the job's last two at its end.
__device__ __forceinline__ void router_tc_job(const Args &a, uint8_t *arena, uint32_t epoch,
                                              int job, uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t tmem, uint32_t ring_s, uint32_t &gs_ctr) {
  const RtJob j = rt_job(job, a.tokens);
  const int ntok = j.t1 - j.t0, npad = ntok > kRouterBlock ? ntok : (ntok + 15) & ~15;
  const uint32_t idesc = idesc_rt(npad);
  const uint32_t nbb = rt_nbb(a.tokens), bstride = rt_bstride(a.tokens);
  const int q = warp & 3, h = warp >> 2;
  const uint32_t a_lanes = uint32_t(32 * q + 16 * h) << 16; // this warp's 16 TMEM rows (A)
  const uint32_t d_lanes = uint32_t(32 * q) << 16;          // this warp's 32 TMEM rows (D)
  const int col0 = 32 * h;                                  // its token columns col0 .. + 31
  const bool live = col0 < ntok;                            // warp-uniform
  const uint32_t big_s = smem_u32(smem + kBigOff);
  const uint32_t gs0 = gs_ctr;
  const bool extra = h == 1 && ntok > kRouterBlock; // warp-uniform: columns 64..71 as well
  float racc[32], racc8[8];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    racc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    racc8[i] = 0.f;
  // Chunk g's two partials (its MMAs complete: mdone waited, fence::after_thread_sync) into racc;
  // tcgen05.wait::ld before the values are used.
  // Both partials' tcgen05.ld are issued together, one wait::ld retires them, then racc + v0, then
  // + v1 per element (the same K order and RN adds as one partial at a time).
  const auto promote = [&](uint32_t g) {
    if (live) {
      const uint32_t acc0 = tmem + d_lanes + kRtDCol + kRtDCols * (2u * (g & 1u));
      float v0[32], v1[32];
      tc_ld32(acc0 + uint32_t(col0), v0);
      tc_ld32(acc0 + kRtDCols + uint32_t(col0), v1);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = 0; i < 32; i += 2) // racc + v per element, RN pairs (add2_rn)
        add2_rn(racc[i], racc[i + 1], racc[i], racc[i + 1], v0[i], v0[i + 1]);
#pragma unroll
      for (int i = 0; i < 32; i += 2)
        add2_rn(racc[i], racc[i + 1], racc[i], racc[i + 1], v1[i], v1[i + 1]);
      if (extra) {
        float w0[8], w1[8];
        tc_ld8(acc0 + 64u, w0);
        tc_ld8(acc0 + kRtDCols + 64u, w1);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < 8; i += 2)
          add2_rn(racc8[i], racc8[i + 1], racc8[i], racc8[i + 1], w0[i], w0[i + 1]);
#pragma unroll
        for (int i = 0; i < 8; i += 2)
          add2_rn(racc8[i], racc8[i + 1], racc8[i], racc8[i + 1], w1[i], w1[i + 1]);
      }
    }
  };
#pragma unroll 1
  for (int c = 0; c < kRtChunks; ++c) {
    const uint32_t gs = gs0 + uint32_t(c), b = gs & 1u;
    const uint32_t slot = 8u * b + uint32_t(warp);
    const uint32_t slot_s = ring_s + slot * kRtSlotBytes;
    // This warp's quarter page into registers as soon as it landed: the loads overlap the wait for
    // chunk gs - 2's MMAs below (the slot is released on cfree after the TMEM stores).
    mbar_wait(rt_bar(smem, 8u * b), (gs >> 1) & 1u); // the chunk's quarter pages landed
    uint4 f[kRtKSteps];
#pragma unroll
    for (int i = 0; i < kRtKSteps; ++i)
      f[i] = lds_128(slot_s + uint32_t(i) * 512u + uint32_t(lane) * 16u);
    // A buffer b and accumulators 2 b, 2 b + 1 were last used by chunk gs - 2 (its commit on mdone
    // b); that chunk's partials are promoted here (a previous job's: at its end).
    if (gs >= 2u) {
      mbar_wait(rt_bar(smem, 18u + b), ((gs - 2u) >> 1) & 1u);
      tc_fence_after();
      if (c >= 2)
        promote(gs - 2u);
    }
    {
      const uint32_t ta = tmem + a_lanes + kRtACol + kRtABufCols * b;
#pragma unroll
      for (int i = 0; i < kRtKSteps; i += 2)
        tc_st_rt2(ta + 8u * uint32_t(i), f[i], f[i + 1]);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    // cfree b (count 8, one arrival per warp) is both the slots' explicit release and the chunk's
    // A-ready signal: the slot's generic reads are ordered before the producer's next async-proxy
    // copy into it (proxy fence before the arrival), and this warp's TMEM stores (retired by
    // wait::st) and its promotion's loads (retired by wait::ld) before warp 0's MMAs of the chunk
    // (tcgen05.fence::before_thread_sync, arrival; warp 0 waits all eight arrivals, then
    // fence::after_thread_sync). No CTA-wide barrier per chunk: the other warps run on into the
    // next chunk's promotion and staging while warp 0 issues.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(rt_bar(smem, 16u + b));
    if (warp == 0) { // warp-wide issue, one elected lane issues the MMAs / commits
      const uint32_t b3 = gs % nbb;
      mbar_wait(rt_bar(smem, 16u + b), (gs >> 1) & 1u);   // every warp's rows stored
      mbar_wait(rt_bar(smem, 20u + b3), (gs / nbb) & 1u); // the chunk's n rows landed
      __syncwarp();
      tc_fence_after();
      // The chunk's 14 MMAs in one PTX block (rt_chunk_issue): step i's B descriptor is the step-0
      // descriptor plus 256 i bytes (16 i in the address field), its A columns a0 + 8 i; bases as
      // warp-uniform values (warp_uni: the same values in the uniform register file).
      const uint32_t tmem_u = warp_uni(tmem), b_u = warp_uni(b), idesc_u = warp_uni(idesc);
      const uint32_t b_s = warp_uni(big_s + b3 * bstride);
      rt_chunk_issue(tmem_u + kRtDCol + kRtDCols * (2u * b_u), tmem_u + kRtACol + kRtABufCols * b_u,
                     tc_desc_sw64(b_s, kRtNBlkBytes), idesc_u);
      tc_commit_e(rt_bar(smem, 18u + b));  // A buffer / accumulators b (and the slot set)
      tc_commit_e(rt_bar(smem, 23u + b3)); // B buffer b3
    }
  }
  gs_ctr = gs0 + uint32_t(kRtChunks);
  // The job's last two chunks: their MMAs complete (mdone), promoted in order.
#pragma unroll 1
  for (uint32_t gl = gs_ctr - 2u; gl < gs_ctr; ++gl) {
    mbar_wait(rt_bar(smem, 18u + (gl & 1u)), (gl >> 1) & 1u);
    tc_fence_after();
    promote(gl);
  }
  // Every tcgen05.ld of the accumulators retired (wait::ld) before the barriers after which the
  // next job's MMAs overwrite them.
  tc_fence_before();
  if (tid == 64)
    smem[kRtCountOff + uint32_t(j.blk * kRouterSplits + j.split)] += 1u;
  if (live) {
    const int e = kRtGroupTiles * kRouterTileExperts * j.g + 32 * q + lane;
    uint64_t *rec =
        reinterpret_cast<uint64_t *>(arena + arena::router_part_off(j.split, j.t0 + col0)) + e;
    constexpr size_t kTokRecs = size_t(kRouterSplits) * kExperts; // records per token
    static_assert(m3moe::arena::router_part_off(0, 1) - m3moe::arena::router_part_off(0, 0) ==
                      kTokRecs * 8u,
                  "a token's four split planes of 384 records");
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if (col0 + i < ntok)
        router_record_store(rec + size_t(i) * kTokRecs, racc[i], epoch);
    if (extra)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        router_record_store(rec + size_t(32 + i) * kTokRecs, racc8[i], epoch);
  }
}
// Producer side of a router job (all 32 producer lanes, warp-uniform; the elected lane issues the
// arrivals and copies): per chunk gs = pc .. pc + 7 the eight quarter pages into slots 8 (gs & 1) +
// w and the block's n rows of the chunk into B buffer gs & 1 (rt_nbb = 2): the slots' refill behind
// chunk gs - 2's explicit consumer release (cfree: the eight warps' slot reads, after their proxy
// fence), the B buffer's behind chunk gs - 2's MMA completion (bdone). The n rows are NORM's
// generic stores: every lane acquires the block's NORM word (relaxed poll, fence.acquire.gpu) and
// fences the async proxy before the first n-row copy. after_two() runs once the job's first two
// chunks are issued.
template <class F>
__device__ __forceinline__ void rt_job_producer(const Args &a, uint8_t *arena, uint8_t *smem,
                                                uint32_t ring_s, int job, int tokens, uint32_t &pc,
                                                F &&after_two) {
  const RtJob j = rt_job(job, tokens);
  const int nb = (j.t1 - j.t0) / 8;
  const uint32_t big_s = smem_u32(smem + kBigOff);
  const uint32_t nbb = rt_nbb(tokens), bstride = rt_bstride(tokens);
#pragma unroll 1
  for (int c = 0; c < kRtChunks; ++c) {
    const uint32_t gs = pc + uint32_t(c), b = gs & 1u, ph = ((gs - 2u) >> 1) & 1u;
    // Slots 8 b + w: chunk gs - 2's warps released them (their LDS reads; the TMEM copies are what
    // the MMAs read).
    if (gs >= 2u)
      mbar_wait(rt_bar(smem, 16u + b), ph);
    // The chunk's eight quarter pages on one barrier (full 8 b: one arrival, 8 x 7168 tx; one
    // PTX block). Default L2 policy: the pages are read again by the other blocks' jobs.
    p_rt_chunk_copies(ring_s + 8u * b * kRtSlotBytes, rt_quarter(a, j, 0, c), rt_bar(smem, 8u * b));
    if (c == 0) {
      // The B buffers (two of 28672 B at kBigOff) lie apart from this CTA's NORM scratch
      // (kEmNormXOff ..): the block's n rows are staged as soon as the block is normed, while
      // this CTA's consumers may still norm their tokens. The tail rule's 32256-B buffers reach
      // the x row: those calls wait for this CTA's consumers to leave NORM first (gb_norm_bar,
      // arrived behind every consumer thread's proxy fence and a barrier; one phase per call).
      if (rt_tail(tokens))
        p_wait_norm(smem_u32(&gb_norm_bar));
      // The block's n rows (NORM of its tokens, released on the words of the 64-token NORM blocks
      // it covers: two for the tail rule's 72-token block).
#pragma unroll 1
      for (int nbk = j.blk; nbk * kRouterBlock < j.t1; ++nbk) {
        const uint32_t *wd = cnt(arena, kCntNormBlk) + nbk;
        const uint32_t need = uint32_t(min(kRouterBlock, tokens - nbk * kRouterBlock));
        while (static_cast<int32_t>(ld_relaxed_gpu(wd) - need) < 0)
          __nanosleep(32);
      }
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    // B buffer b3 = gs % nbb = gs & 1: the MMAs of chunk gs - 2 read it (their commit on bdone b3).
    const uint32_t b3 = gs % nbb;
    if (gs >= nbb)
      mbar_wait(rt_bar(smem, 23u + b3), ((gs - nbb) / nbb) & 1u);
    // The job's nb 8-token blocks of router chunk c are consecutive: one copy.
    const uint32_t bfull = rt_bar(smem, 20u + b3);
    p_arrive_expect_tx(bfull, uint32_t(nb) * kRtNBlkBytes);
    p_bulk_g2s(big_s + b3 * bstride, arena + rt_nrow_off(tokens, j.split, j.t0, 2 * kRtKSteps * c),
               uint32_t(nb) * kRtNBlkBytes, bfull);
    if (c == 1)
      after_two();
  }
  pc += uint32_t(kRtChunks);
}

// Producer lane: the streamed phases. Claims each phase's tickets, hands them to the consumers
// through the task channel and streams the task's pages.
template <bool kNvfp4>
__device__ __forceinline__ void producer_lane(Producer &prod, const Args &a, uint8_t *arena,
                                              uint32_t epoch, uint8_t *smem) {
  static_assert(kNvfp4, "this segment builds the NVFP4 instances only");
  // the call's token count with the instance's request-count range as an assumption (segment.h)
  const int ntok = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t mma_s = smem_u32(gb_mma_bar), sfa_s = smem_u32(gb_sfa_bar);
  const uint32_t tfull_s = smem_u32(gb_tfull_bar), tfree_s = smem_u32(gb_tfree_bar);
  uint32_t k = 0;
  const auto send = [&](uint32_t word, uint32_t aux) {
    const uint32_t b = k & 1u;
    if (k >= 2u)
      mbar_wait(tfree_s + 8u * b, ((k - 2u) >> 1) & 1u);
    gb_task[b].word = word;
    gb_task[b].aux = aux;
    __syncwarp(); // every lane's gb_task stores before the elected lane's release on tfull
    p_arrive(tfull_s + 8u * b);
    ++k;
  };
  bool spec_done = false; // every call (two-wave calls: kSpecGuPages2W pages)
  const auto spec_prefetch = [&]() {
    // Behind this CTA's NORM (gb_norm_bar: its consumers left the NORM phase, whose reads of the
    // attention records and residual rows the prefetch would otherwise queue behind / delay).
    p_wait_norm(smem_u32(&gb_norm_bar));
    const uint8_t *ebase = a.gu_pages + size_t(int(blockIdx.x) / kGuTcSlabs) * kGuExpert4Bytes;
    const int slab = int(blockIdx.x) % kGuTcSlabs;
#pragma unroll 1
    for (int kp = 0; kp < spec_gu_pages(ntok); ++kp)
      p_prefetch_l2(ebase + size_t(kGuTcSlabs * kp + slab) * kGuPage4Bytes, kGuPage4Bytes);
    spec_done = true;
  };
  uint32_t rt_pc = 0u; // the CTA's router chunks (the router barriers' parities)
  {
    const uint32_t T = uint32_t(router_jobs(ntok));
    const uint32_t depth = T <= uint32_t(kGrid) ? 1u : 2u;
    uint32_t pre_job = kNoTicket; // the second job, claimed inside the first (two-wave calls)
    for (uint32_t j = 0;; ++j) {
      if (j >= depth) {
        const uint32_t m =
            k - depth; // task index of job j - depth (every task so far is a router job)
        if (!spec_done)
          spec_prefetch();
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
      }
      // The first job was claimed by tid 0 at entry (kRtFirstWord, published by __syncthreads);
      // the second (a two-wave call, depth 2) inside the first, right behind its chunk 1 copies
      // (rt_job_producer's after_two), so that its round trip hides behind the first job and the
      // second-wave jobs go to the CTAs that reach their first job first; the rest claimed here.
      uint32_t job;
      if (j == 0u) {
        job = p_bcast(reinterpret_cast<const uint32_t *>(smem + kTabMiscOff)[kRtFirstWord]);
      } else if (pre_job != kNoTicket) {
        job = pre_job;
        pre_job = kNoTicket;
      } else {
        job = p_claim(arena, kCntRouterTicket);
      }
      if (job >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      send(job, 0u);
      const bool pre_next = j == 0u && depth > 1u;
      rt_job_producer(a, arena, smem, prod.ring.ring_s, int(job), ntok, rt_pc, [&]() {
        if (pre_next)
          pre_job = p_claim(arena, kCntRouterTicket);
      });
    }
  }
  // The expert table (built by the consumers). Every GU unit reads only NORM's rows (the routed
  // units' B / SFB rows gathered from xq4, gu_unit_producer; the shared units' xq): this thread
  // acquires them itself (wait_count of kCntNormDone == N and fence.proxy.async.global) before the
  // table barrier, so the GU phase starts right behind the table. The CTA's first GU ticket is
  // claimed before the table barrier: the claim's round trip overlaps the ROUTE / TABLE phases
  // (the ticket's unit is resolved behind the barrier; every claimed ticket is served).
  // The shared expert's pages (read by every 64-token block's shared GU / Down units) into L2
  // while the routed experts are still unknown (ROUTE / TABLE: HBM otherwise idle): this
  // CTA's 1 / kGrid share of each region (a cache hint only).
  // The speculative first-wave pages first (NORM-gated), then the shared expert's (the shared
  // pages are first read by the GU phase's spread shared units).
  if (!spec_done)
    spec_prefetch();
  if (has_shared_expert(a)) {
    p_prefetch_l2_share(a.sh_gu_pages, kGuExpertBytes, int(blockIdx.x));
    p_prefetch_l2_share(a.sh_down_pages, kDownExpertBytes, int(blockIdx.x));
  }
  const uint32_t gu_first = p_claim(arena, kCntGuTicket);
  // The first GU wave's leading pages into L2 while TABLE runs (HBM otherwise idle there). Once
  // this CTA's consumers left their ROUTE loop (gb_route_bar: the call's ROUTE tickets are all
  // claimed, nearly every token is routed), the selected-expert bitmap gives the (cta /
  // kGuTcSlabs)-th selected expert, about the expert of routed GU unit cta (groups in expert order,
  // kGuTcSlabs slab units each), and pages 0 .. kGuPreL2 - 1 of its slab cta % kGuTcSlabs are
  // prefetched (less those spec_prefetch already requested, below). A cache hint only: the bitmap
  // is read with relaxed loads (a bit set later only shifts the guess to a neighbouring early unit;
  // no rank: no prefetch), the pages are this call's weights, nothing is ordered by or depends on
  // it.
  {
    const int lane = int(threadIdx.x) & 31;
    uint32_t w, c, incl;
    // Poll the bitmap until it shows kSelEarly experts (most of the call's selections are known:
    // the guess is close to the final rank) or this CTA's ROUTE loop ended (few experts selected),
    // or until experts 0 .. j (j = this CTA's rank, cta / kGuTcSlabs) are all seen selected: a
    // seen bit stays set, so the j-th selected expert is then expert j whatever the rest of the
    // call's ROUTE tasks select (the final guess, known before the ROUTE phase ends).
    const uint32_t j = uint32_t(blockIdx.x) / uint32_t(kGuTcSlabs);
    static_assert(kGrid / kGuTcSlabs < 32, "the first wave's ranks lie in bitmap word 0");
    const uint32_t jmask = (2u << j) - 1u; // experts 0 .. j
    for (;;) {
      w = lane < kSelWords ? ld_relaxed_gpu(cnt(arena, kCntSelBits) + lane) : 0u;
      c = uint32_t(__popc(w));
      incl = c; // inclusive prefix of the words' set bits over the lanes
#pragma unroll 1
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o)
          incl += v;
      }
      const bool done = mbar_try(smem_u32(&gb_route_bar), 0);
      if (__shfl_sync(0xffffffffu, incl, 31) >= uint32_t(kSelEarly) ||
          __shfl_sync(0xffffffffu, uint32_t(done), 0) != 0u ||
          (__shfl_sync(0xffffffffu, w, 0) & jmask) == jmask)
        break;
      __nanosleep(32);
    }
    const bool mine = j >= incl - c && j < incl;
    const uint32_t owner = __ballot_sync(0xffffffffu, mine);
    if (owner != 0u) {
      int e = 0;
      if (mine) {
        uint32_t m = w;
#pragma unroll 1
        for (uint32_t k = incl - c; k < j; ++k)
          m &= m - 1u;
        e = 32 * lane + __ffs(m) - 1;
      }
      e = __shfl_sync(0xffffffffu, e, __ffs(owner) - 1);
      const uint8_t *ebase = a.gu_pages + size_t(e) * kGuExpert4Bytes;
      const int slab = int(blockIdx.x) % kGuTcSlabs;
      // The pages some CTA's spec_prefetch already requested skipped: CTA 8 e + slab's guess is
      // (e, slab) whenever that CTA exists.
      const int kp0 = kGuTcSlabs * e + slab < kGrid ? spec_gu_pages(ntok) : 0;
#pragma unroll 1
      for (int kp = kp0; kp < kGuPreL2; ++kp)
        p_prefetch_l2(ebase + size_t(kGuTcSlabs * kp + slab) * kGuPage4Bytes, kGuPage4Bytes);
    }
  }
  // NORM's rows (xq4: the routed GU units' B / SFB gathers; xq: the shared GU units' copies), long
  // complete here (the ROUTE records this CTA's table waits for follow every token's NORM): acquire
  // every token's completion, then order them before this thread's async-proxy reads.
  wait_count(arena, kCntNormDone, uint32_t(ntok));
  asm volatile("fence.proxy.async.global;" ::: "memory");
  mbar_wait(smem_u32(&gb_table_bar), 0);
  // The Down phase's group order (dn_order_build) is built by consumer warp 1 in the CTA's first
  // routed GU unit (idle there: no pending epilogue) or behind the GU loop if the CTA ran none
  // (moeb_body), published on gb_dnord_bar; this thread waits it before its Down phase.
  // The router's quarter-page slots (ring region) and B buffers (kBigOff) are released before any
  // later copy into those bytes: the explicit consumer release (cfree) and the MMA completion
  // (mdone) of the CTA's last two router chunks, the MMA completion of its last three chunks' B
  // buffers (bdone; every earlier chunk's were waited before its slot's / buffer's refill).
#pragma unroll 1
  for (uint32_t gs = rt_pc > 2u ? rt_pc - 2u : 0u; gs < rt_pc; ++gs) {
    mbar_wait(rt_bar(smem, 16u + (gs & 1u)), (gs >> 1) & 1u);
    mbar_wait(rt_bar(smem, 18u + (gs & 1u)), (gs >> 1) & 1u);
  }
#pragma unroll 1
  for (uint32_t gs = rt_pc > rt_nbb(ntok) ? rt_pc - rt_nbb(ntok) : 0u; gs < rt_pc; ++gs)
    mbar_wait(rt_bar(smem, 23u + gs % rt_nbb(ntok)), (gs / rt_nbb(ntok)) & 1u);
  bool gu_seen = false; // the CTA's first routed GU unit issued
  const int nblk = (ntok + kRouterBlock - 1) / kRouterBlock;
  // The small ring geometry (the routed Down items) beside the big one (the start state, idle in
  // this instance's GU / Down phases): its own producer (item counter, full barriers) and barrier
  // set. A switch drains the other geometry first (ring_drain).
  Producer psm = prod;
  psm.ring.full_s = smem_u32(smem + kSmBarOff);
  psm.item = 0u;
  const uint32_t sm_drain_s = smem_u32(smem + kSmBarOff) + 3u * uint32_t(kSmSlots) * 8u,
                 sm_mma_s = smem_u32(smem + kSmBarOff) + 4u * uint32_t(kSmSlots) * 8u;
  // The GU geometry (routed GU units, kGuSlots slots: the ring's five plus slot 5 at kGuSlot5Off)
  // with its own item counter and barrier sets.
  Producer psg = prod;
  psg.ring.full_s = smem_u32(smem + kGuBarOff);
  psg.item = 0u;
  const uint32_t gu_gsfull_s = smem_u32(smem + kGuBarOff) + 1u * uint32_t(kGuSlots) * 8u,
                 gu_bfull_s = smem_u32(smem + kGuBarOff) + 2u * uint32_t(kGuSlots) * 8u,
                 gu_sfa_s = smem_u32(smem + kGuBarOff) + 3u * uint32_t(kGuSlots) * 8u,
                 gu_mma_s = smem_u32(smem + kGuBarOff) + 4u * uint32_t(kGuSlots) * 8u;
  const uint32_t gu_slot5_s = smem_u32(smem + kGuSlot5Off);
  // The producer's ring geometries over the ring region (one in use at a time): 0 big (the start
  // state: the router's quarter-page slots and rt_bar set were drained after the table barrier
  // above), 1 small (routed Down items), 2 quarter-page (tcgen05 shared GU units; pgs = the CTA's
  // slices), 3 Down pair (tcgen05 shared Down units; pdg = the CTA's pair items), 4 GU (routed GU
  // pages, kGuSlots slots, psg).
  // Switching drains the geometry left: every item handed to the consumers is released (the
  // sfa / mma waits of each slot's last use; for the small geometry the drain / mma waits of its
  // last kDnAccBanks Down pairs; for the tcgen05 geometries cfree / dcfree and
  // mdone / dmdone of the last two slices / items), so the geometries never hold overlapping bytes
  // at once; each geometry's barrier parities follow its own item counter.
  int geo = 0;
  uint32_t pgs = 0u, pdg = 0u;
  const auto go = [&](int to) {
    if (geo == to)
      return;
    if (geo == 0) {
      ring_drain<kRingSlots>(prod.item, sfa_s, mma_s);
    } else if (geo == 1) {
      ring_drain<kDnAccBanks>(psm.item / kDownKPages, sm_drain_s, sm_mma_s);
    } else if (geo == 4) {
      ring_drain<kGuSlots>(psg.item, gu_sfa_s, gu_mma_s);
    } else if (geo == 2) {
#pragma unroll 1
      for (uint32_t gs = pgs > 2u ? pgs - 2u : 0u; gs < pgs; ++gs) {
        mbar_wait(tn_bar(smem, 16u + (gs & 1u)), (gs >> 1) & 1u);
        mbar_wait(tn_bar(smem, 18u + (gs & 1u)), (gs >> 1) & 1u);
      }
    } else {
#pragma unroll 1
      for (uint32_t dg = pdg > 2u ? pdg - 2u : 0u; dg < pdg; ++dg) {
        mbar_wait(tn_bar(smem, 24u + (dg & 1u)), (dg >> 1) & 1u);
        mbar_wait(tn_bar(smem, 26u + (dg & 1u)), (dg >> 1) & 1u);
      }
    }
    geo = to;
  };
  const auto to_small = [&]() { go(1); };
  const auto to_tiny = [&]() { go(2); };
  const auto to_dpair = [&]() { go(3); };
  const auto to_gu = [&]() { go(4); };
  {
    const uint32_t S = shared_gu_units(ntok, has_shared_expert(a)), R = routed_gu_units(smem),
                   T = S + R;
    uint32_t u = gu_first;
    // The task index of the previous task when it was a shared-expert GU unit (its consumers'
    // staging overlaps GU slot 5), else kNoTicket.
    uint32_t sh_task = kNoTicket;
    for (;;) {
      if (u >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      uint32_t r, next;
      const bool shared_unit = gu_unit_of_ticket(u, S, R, r);
      send(u, 0u);
      if (!shared_unit) {
        int q;
        const int e = group_expert(smem, int(r / 8u), q);
        const Group g = group_of(smem, e, q);
        to_gu();
        gu_unit_producer(psg, a, g, int(r % 8u), gu_mma_s, gu_gsfull_s, gu_sfa_s, gu_bfull_s, smem,
                         arena, next, !gu_seen, gu_slot5_s, tfree_s, sh_task);
        gu_seen = true;
        sh_task = kNoTicket;
      } else {
        const uint32_t next_v = p_claim_issue(arena, kCntGuTicket);
        // Shared unit r: (128-row block r / nblk, 64-token block r % nblk) on tcgen05.
        const int sblk = int(r % uint32_t(nblk));
        Chunk sch;
        sch.e = 0;
        sch.c = 0;
        sch.n = min(kRouterBlock, ntok - kRouterBlock * sblk);
        sch.list0 = 0u;
        to_tiny();
        rgu_tc_unit_producer<true>(a, arena, smem, prod.ring.ring_s, sch, int(r / uint32_t(nblk)),
                                   kRouterBlock * sblk, pgs);
        next = p_bcast(next_v);
        sh_task = k - 1u; // this task (send advanced k)
      }
      u = next;
    }
  }
  mbar_wait(smem_u32(&gb_dnord_bar), 0u); // the Down group order (consumer warp 1)
  {
    const bool shared = has_shared_expert(a);
    // Routed Down units in halves (1) or whole (0).
    const uint32_t hs = dn_half_shift(smem, ntok, shared);
    const uint32_t S = shared_down_units(ntok, shared), R = routed_down_units(smem, hs, ntok),
                   T = S + R;
    const uint32_t Pdn = 4u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
    const uint32_t img_s = smem_u32(smem + kDnImgSmemOff), img_bar_s = smem_u32(&gb_dnimg_bar);
    // The second image buffer's barrier: gb_nin_bar[2] (the gamma copy's barrier, one phase at
    // entry, idle after NORM): its phase 1 + j is buffer 1's j-th image.
    const uint32_t img1_s = smem_u32(smem + kDnImgSmemOff1), img_bar1_s = smem_u32(&gb_nin_bar[2]);
    uint32_t pimg = 0; // routed Down units of this CTA so far (the consumers' img_use sequence)
    bool gudone_seen = false;
    uint32_t u = p_claim(arena, kCntDownTicket);
    // Routed Down items in the small geometry, the shared Down units' pair items in the Down pair
    // geometry.
    for (;;) {
      if (u >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      send(u, 0u);
      uint32_t r, next;
      if (!gu_unit_of_ticket(u, S, R, r)) {
        DnUnit d = dn_unit_of(r, Pdn, hs, ntok);
        d.gid = dn_group_of(smem, d.gid); // the schedule index's group (dn_order_build)
        int q;
        const int e = group_expert(smem, d.gid, q);
        const Group g = group_of(smem, e, q);
        const bool b1 = (pimg & 1u) == 0u; // the CTA's first routed Down unit in buffer 1
        to_small();
        down_unit_producer(psm, a, g, d.gid, d.sib, d.first, d.nitems, sm_mma_s, arena,
                           b1 ? img1_s : img_s, b1 ? img_bar1_s : img_bar_s,
                           smem_u32(&gb_gudone_bar), gudone_seen, next, pimg == 0u);
        ++pimg;
      } else {
        // Shared ticket r: 128-row blocks kShDnRun (r % 14) .. + kShDnRun - 1 of 64-token block
        // r / 14 on tcgen05 (pair items, block after block).
        const uint32_t next_v = p_claim_issue(arena, kCntDownTicket);
        to_dpair();
#pragma unroll 1
        for (int i = 0; i < kShDnRun; ++i)
          rdown_tc_unit_producer<true>(a, smem, prod.ring.ring_s, 0,
                                       kShDnRun * int(r % uint32_t(kDnTcBlocks / kShDnRun)) + i,
                                       pdg);
        next = p_bcast(next_v);
      }
      u = next;
    }
  }
}

// The call's per-call counter words (zero at every call's start and end), reset by the producer
// warp of the CTA whose arrival on kCntExit completes the call's kGrid arrivals (exit_arrive):
// lines 0 .. kCntPerCall - 1 except the OWNER / TAIL ticket lines (each reset by the claim that
// returns its call's last value: the OWNER / TAIL loops), the per-token Down / FIN claim words, the
// per-block shared Down words, the group words, the shared image words and the reserved lines' NORM
// block, selected-expert and n-row read words. `nt` threads from thread index `i0`.
static_assert(kCntTailTicket == kCntOwnerTicket + 1 && kCntTailTicket < kCntPerCall &&
                  kCntExit >= kCntPerCall,
              "the OWNER / TAIL ticket lines are two adjacent per-call lines; kCntExit is not one");
__device__ __forceinline__ void per_call_reset(uint8_t *arena, int i0, int nt) {
  constexpr int kWords = int(m3moe::arena::kCounterLine / 4);
  uint32_t *lines = cnt(arena, 0);
  for (int i = i0; i < kCntPerCall * kWords; i += nt)
    if (i < kCntOwnerTicket * kWords || i >= (kCntTailTicket + 1) * kWords)
      lines[i] = 0u;
  for (int i = i0; i < kTokCap; i += nt) {
    down_tok_word(arena, i)[0] = 0u;
    fin_claim_word(arena, i)[0] = 0u;
  }
  for (int i = i0; i < (kTokCap + kRouterBlock - 1) / kRouterBlock; i += nt) {
    sh_blk_word(arena, i)[0] = 0u;
    cnt(arena, kCntNormBlk)[i] = 0u;
  }
  for (int i = i0; i < arena::kDnImgGroupsCap; i += nt)
    group_done_word(arena, i)[0] = 0u;
  for (int i = i0; i < arena::kBlocksCap; i += nt)
    sh_q_word(arena, i)[0] = 0u;
  for (int i = i0; i < ((kTokCap + kRouterBlock - 1) / kRouterBlock) * kRouterSplits; i += nt)
    cnt(arena, kCntNRowRead)[i] = 0u;
  for (int i = i0; i < kSelWords; i += nt)
    cnt(arena, kCntSelBits)[i] = 0u;
}
// The CTA's arrival on kCntExit (kGrid per call, monotonic), made by the producer warp once the
// consumers left the FIN loop (gb_findone_bar: tid 0 arrives behind the loop's last barrier, after
// which no consumer thread accesses a per-call word but the OWNER / TAIL ticket claims). Lane 0's
// acq_rel RMW releases the CTA's per-call accesses (the consumers' through the mbarrier, then this
// warp's own claims); the arrival completing the call's kGrid arrivals acquires every CTA's, and
// its warp resets the per-call words (per_call_reset) while the grid runs OWNER / TAIL: every CTA
// left its FIN loop, so none reads them again in this call; the next call starts after this grid.
// The OWNER / TAIL loops: the CTAs holding the call's last kSkipClaims tickets end with that task,
// without a claim past the tickets (no round trip at the latest tasks' exit). Each such ticket
// is claimed only after every earlier one, each by a distinct CTA, and the other CTAs keep claiming
// until a claim fails, so every ticket is claimed; kSkipClaims < kGrid and <= every call's tickets.
constexpr int kSkipClaims = 128;
static_assert(kSkipClaims < kGrid && kSkipClaims <= m3batch::seg::ThisRange::kNMin,
              "fewer skipping CTAs than the grid; at most the call's OWNER / TAIL tickets (>= N)");
__device__ __forceinline__ void exit_arrive(uint8_t *arena) {
  const int lane = int(threadIdx.x & 31u);
  mbar_wait(smem_u32(&gb_findone_bar), 0u);
  uint32_t last = 0u;
  if (lane == 0)
    last = (atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u) + 1u) % uint32_t(kGrid) == 0u ? 1u : 0u;
  __syncwarp();
  if (__shfl_sync(0xffffffffu, last, 0) != 0u) {
    fence_acq_rel_gpu();
    per_call_reset(arena, lane, 32);
  }
}

// kNvfp4: the routed experts' page format; this segment builds the NVFP4 instances (routed experts
// on tcgen05 units, the MXFP8 shared expert on tcgen05 units) only. kLast is the instance of a
// call's last layer (chain_out == 0): it stores the other owners' attention-output slices into
// attn_out, runs the TAIL tasks that assemble the complete hidden / output rows and withholds the
// launch trigger; every other layer uses the plain instance, where those tests fold to false.
// Launch chain: the predecessor is the layer's receive call (the attention kernel on ranks 1..7,
// the index kernel on rank 0), which writes this call's epoch and use-count words in every CTA
// before that CTA's launch trigger and executes the grid wait before it exits. A producer thread
// executes the grid wait at entry and triggers the dependent launch; the consumers read only
// epoch-tagged records and released rows of the predecessor before their own wait, which precedes
// the OWNER tasks (the first stores into hidden_states / output), and every consumer thread
// executes it before it exits.
template <bool kNvfp4, bool kLast>
__device__ __forceinline__ void moeb_body(const MoeArgsMx &margs, uint8_t *dyn, int chain_out) {
  static_assert(kNvfp4, "this segment builds the NVFP4 instances only");
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = margs.peers[margs.rank];
  // The arena's epoch (the record tag) and its use count of the call's request count (the counter
  // targets' multiplier): advanced by the layer's receive call ahead of its launch trigger.
  uint32_t epoch_in = 0u, epoch_b_in = 0u;
  // tid 0: the CTA's first NORM ticket and the X-ready line's first value, issued at entry (their
  // round trips overlap the barrier set-up; phase_norm consumes them).
  uint32_t norm_pre = kNoTicket, xr_pre = 0u;
  if (tid == kConsumerThreads + 32) {
    // The arena's epoch words of this CTA, loaded at entry (their round trips overlap the barrier
    // set-up; published to the CTA behind __syncthreads below). The request count's use-count word
    // needs the call's B: this thread's own read of the request table (the values tid 0 checks).
    epoch_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    const int requests_e = m3batch::seg::ThisRange::b(m3batch::table_n_requests(margs.requests));
    epoch_b_in = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(requests_e)) + cta);
  }
  // Barrier set-up split over four threads of warps 0..3 (tid 0 the static sets, the gamma copy and
  // the arguments; tids 32 / 64 / 96 the router, small-ring and quarter-page sets), each followed
  // by its own fence.mbarrier_init; __syncthreads below publishes them all.
  if (tid == 32) {
    // The tcgen05 ROUTER's set (rt_bar): full x 16 (1 arrival + tx), cfree x 2 (the eight consumer
    // warps), mdone x 2 (tcgen05.commit), bfull x 3 (1 arrival + tx), bdone x 3 (tcgen05.commit).
#pragma unroll 1
    for (uint32_t i = 0; i < kRtBarCount; ++i)
      mbar_init(rt_bar(smem, i), (i == 16u || i == 17u) ? uint32_t(kConsumerWarps) : 1u);
    mbar_fence_init();
  } else if (tid == 64) {
    // The small ring geometry's sets (full: 1 arrival + tx; drain: warps 4..7; mma: the pair's
    // commit; see kSmSlots), then the GU geometry's (kGuSlots each).
#pragma unroll 1
    for (int b = 0; b < kSmSlots; ++b) {
      const uint32_t bar = smem_u32(smem + kSmBarOff) + uint32_t(b) * 8u;
      mbar_init(bar, 1);
      mbar_init(bar + 3u * uint32_t(kSmSlots) * 8u, 4);
      mbar_init(bar + 4u * uint32_t(kSmSlots) * 8u, 1);
    }
#pragma unroll 1
    for (int b = 0; b < kGuSlots; ++b) {
      const uint32_t bar = smem_u32(smem + kGuBarOff) + uint32_t(b) * 8u;
      // gsfull: the producer's expect_tx arrival plus its 32 lanes' cp.async arrive-on (the SFB
      // rows); bfull: the 32 lanes' cp.async arrive-on (the B rows) (gu_unit_producer).
      mbar_init(bar, 1);
      mbar_init(bar + 1u * uint32_t(kGuSlots) * 8u, 33);
      mbar_init(bar + 2u * uint32_t(kGuSlots) * 8u, 32);
      mbar_init(bar + 3u * uint32_t(kGuSlots) * 8u, 4);
      mbar_init(bar + 4u * uint32_t(kGuSlots) * 8u, 1);
    }
    mbar_fence_init();
  } else if (tid == 96) {
    // The quarter-page geometry's set (MXFP8 tcgen05 GU units): full x 16 (1 arrival + tx), cfree x
    // 2 (the eight consumer warps), mdone x 2 (tcgen05.commit), bfull x 2 (1 arrival + tx); the
    // Down pair geometry's dfull x 2 (tx), dcfree x 2 (eight warps), dmdone x 2 (commit).
#pragma unroll 1
    for (uint32_t i = 0; i < kTnBarCount; ++i)
      mbar_init(tn_bar(smem, i),
                (i == 16u || i == 17u || i == 24u || i == 25u) ? uint32_t(kConsumerWarps) : 1u);
    mbar_fence_init();
  }
  if (tid == 0) {
    // 1 <= B <= kMaxB and N = 8 B (so 8 <= N <= kTokCap, a multiple of 8): the counter set, the
    // use-count words and every token-major region are indexed by B and N; then the instance's own
    // request-count range (segment.h: a segment's instance serves only the calls of its range, so
    // each count's counter set has one writer).
    const int tokens_in = m3batch::table_n_tokens(margs.requests),
              requests_in = m3batch::table_n_requests(margs.requests);
    m3batch::check_table_shape(tokens_in, requests_in);
    m3batch::seg::ThisRange::check_call(tokens_in, requests_in);
    const int tokens = m3batch::seg::ThisRange::n(tokens_in),
              requests = m3batch::seg::ThisRange::b(requests_in);
    gb_counters = m3moe::arena::counter_set_off(requests);
    // The first NORM ticket (an atomic on this grid's own per-call ticket line: pre-wait rule, its
    // reset by the slot's previous user completed before this kernel started) and the X-ready
    // line's first value (relaxed; phase_norm re-polls it if short, then acquires).
    norm_pre = claim(arena, kCntNormTicket);
    reinterpret_cast<uint32_t *>(smem + kTabMiscOff)[kRtFirstWord] =
        claim(arena, kCntRouterTicket);
    xr_pre = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(margs.ia_arena + ia::counter_set_off(requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine));
    gb_epoch = kEpochUnpublished;
    gb_dn_prog = 0u;
    gb_epoch_b = kEpochUnpublished;
#pragma unroll 1
    for (int b = 0; b < kRingSlots; ++b) {
      mbar_init(smem_u32(&gb_ring_bars[b]), 1);
      mbar_init(smem_u32(&gb_ring_bars[kRingSlots + b]), kConsumerThreads);
      mbar_init(smem_u32(&gb_gsfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_bfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_sfa_bar[b]), 4);
      mbar_init(smem_u32(&gb_mma_bar[b]), 1);
    }
    mbar_init(smem_u32(&gb_nin_bar[0]), 1);
    mbar_init(smem_u32(&gb_nin_bar[1]), 1);
    mbar_init(smem_u32(&gb_nin_bar[2]), 1);
    mbar_init(smem_u32(&gb_xq_bar), 1);
    mbar_init(smem_u32(&gb_xq2_bar), 1);
    mbar_init(smem_u32(&gb_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[1]), 1);
    mbar_init(smem_u32(&gb_table_bar), 1);
    mbar_init(smem_u32(&gb_route_bar), 1);
    mbar_init(smem_u32(&gb_norm_bar), 1);
    mbar_init(smem_u32(&gb_dnimg_bar), 1);
    mbar_init(smem_u32(&gb_gudone_bar), 1);
    mbar_init(smem_u32(&gb_dnord_bar), 1);
    mbar_init(smem_u32(&gb_findone_bar), 1);
    mbar_fence_init();
    // gamma once per CTA (nin_bar[2], waited as nin_bar + 16 by norm_token_n).
    mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + kEmNormGammaOff), margs.norm_weight, kH * 2,
             smem_u32(&gb_nin_bar[2]));
    load_args(gb_args, margs, tokens, requests);
  }
  // The router pages' L2 prefetch (this CTA's 1 / kGrid share; a cache hint), by the producer warp.
  if (warp == kConsumerWarps + 3)
    p_prefetch_l2_share(margs.router_pages, kRouterPagesBytes, int(blockIdx.x));
  __syncthreads();
  const Args &args = gb_args;
  // The epoch words (loaded at entry) published behind the barrier above.
  if (tid == kConsumerThreads + 32) {
    epoch_publish(&gb_epoch, epoch_in);
    epoch_publish(&gb_epoch_b, epoch_b_in);
  }
  // The consumer path first in the code layout, the producer path behind it.
  if (warp < kConsumerWarps) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
    const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
    // The small ring geometry's consumer (the routed Down units; see kSmSlots).
    Consumer csm{Ring{ring.ring_s, smem_u32(smem + kSmBarOff), 0u}, 0u};
    const uint32_t sm_drain_s = smem_u32(smem + kSmBarOff) + 3u * uint32_t(kSmSlots) * 8u,
                   sm_mma_s = smem_u32(smem + kSmBarOff) + 4u * uint32_t(kSmSlots) * 8u;
    // The GU geometry's consumer (routed GU units: kGuSlots slots, its own barrier sets).
    Consumer cgu{Ring{ring.ring_s, smem_u32(smem + kGuBarOff), 0u}, 0u};
    const uint32_t gu_gsfull_s = smem_u32(smem + kGuBarOff) + 1u * uint32_t(kGuSlots) * 8u,
                   gu_bfull_s = smem_u32(smem + kGuBarOff) + 2u * uint32_t(kGuSlots) * 8u,
                   gu_sfa_s = smem_u32(smem + kGuBarOff) + 3u * uint32_t(kGuSlots) * 8u,
                   gu_mma_s = smem_u32(smem + kGuBarOff) + 4u * uint32_t(kGuSlots) * 8u;
    if (warp == 0)
      moe::gu_tc_alloc(&gb_tmem);
    const uint32_t epoch = epoch_get(&gb_epoch), epoch_b = epoch_get(&gb_epoch_b);
    // The CTA's first NORM ticket (claimed at entry) for phase_norm, published by this barrier (no
    // separate broadcast barrier at NORM's start).
    if (tid == 0)
      gb_word = norm_pre;
    consumer_sync();
    tc_fence_after();
    const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gb_tmem);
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
    const int norm_cap =
        n == kTokCap && reinterpret_cast<const uint32_t *>(smem + kTabMiscOff)[kRtFirstWord] <
                            uint32_t(kRtEarlyJobs)
            ? kNormEarlyCap
            : kTokCap;
    const int norm_last =
        phase_norm<kNvfp4>(args, arena, epoch, epoch_b, smem, tid, lane, warp,
                           smem_u32(gb_nin_bar), &gb_word, last_layer, xr_pre, norm_cap);
    if (tid == 0)
      stamp(args, arena, cta, 1);
    // ROUTER (the producer acquires each job's block NORM word before staging the block's n rows).
    // NORM's smem scratch (kEmNormXOff ..: the x / residual / gamma rows, its reduction words) lies
    // apart from the router's two B buffers; its later users (the fold / route scratch, the router
    // readout's combine rows, the table) follow this CTA's NORM through this barrier. Every consumer
    // thread's generic accesses of it are ordered before tid 0's release on gb_norm_bar (proxy
    // fence, barrier), which gates the speculative L2 prefetch and, for N % 64 == 8 calls (32256-B
    // B buffers over the x row), the producer's first B-buffer copy. The CTA's n-row read counts
    // (kRtCountOff): zeroed here (before the barrier below, which precedes every job's increment
    // by tid 64), read by warp 1 after TABLE (nrow_read_publish).
    if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      reinterpret_cast<uint32_t *>(smem + kRtCountOff)[i] = 0u;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    mbar_arrive(smem_u32(&gb_norm_bar));
  // The CTA's last NORM token's publications (norm_publish: proxy fence, ONE release fence, the
  // stamp and the two counters), by kNormPubTid behind the barrier above: its stores precede the
  // barriers that ended its norm_token_n (the release pattern stays cumulative over them); the
  // publication touches no shared memory and waits on nothing, so the CTA enters ROUTER (and its
  // producer's B copies on gb_norm_bar) without waiting its release fence.
  if (tid == kNormPubTid && norm_last >= 0)
    norm_publish(arena, epoch, norm_last);
  {
    uint32_t rt_gs = 0; // the CTA's router chunks (the producer's rt_pc counts the same chunks)
    for (;;) {
      uint32_t job;
      recv(job);
      if (job == kTaskEnd) {
        done_task();
        break;
      }
      // tcgen05 router job; its tid 64 counts the job's n-row reads (kRtCountOff) at its end.
      router_tc_job(args, arena, epoch, int(job), smem, tid, lane, warp, tmem, ring.ring_s, rt_gs);
      // The readout's combine-buffer reads precede the next job's writes (done_task's barrier).
      done_task();
    }
  }
  // The router's TMEM accesses (MMAs complete, tcgen05.ld retired, fence::before_thread_sync before
  // the barriers above) before any later tcgen05 access of this CTA's columns.
  tc_fence_after();
  if (tid == 0)
    stamp(args, arena, cta, 2);
  // ROUTE. No completion counter: the TABLE reads nothing of this phase but the epoch-tagged route
  // records, which it polls on their tag (16-B record loads), as FIN polls the weight records;
  // kCntRouteDone is neither released nor waited.
  {
    uint32_t pre =
        kNoTicket; // tid 0: the prefetched ticket (the ROUTE task ends with a consumer barrier)
    // Ticket c = tokens rw c .. rw c + rw - 1 (rw = route_width(N): pairs, or three tokens for
    // 2 kGrid < N <= 3 kGrid; the last three-token ticket may hold fewer tokens).
    const int rw = route_width(n), rtotal = (n + rw - 1) / rw;
    // The router bias of this thread's experts 2 tid, 2 tid + 1 (live threads tid < kExperts / 2),
    // loaded once per call ahead of the loop (a layer input, constant during the call): each
    // ticket's keys use it right behind its record polls, whose volatile loads would otherwise
    // order the bias loads (and their round trip) after the polls.
    float rbias[2] = {0.f, 0.f};
    if (tid < kExperts / 2) {
      rbias[0] = args.bias[2 * tid];
      rbias[1] = args.bias[2 * tid + 1];
    }
    // Every token's NORM rows (xq4: the routed GU epilogues' token scales; xq: the shared GU
    // staging copies), acquired by tid 32 (all N completions; long complete: NORM ended before the
    // ROUTER jobs) while tid 0's first ROUTE claim is in flight; the consumer barriers that follow
    // order every later reader.
    if (tid == 32) {
      while (static_cast<int32_t>(ld_relaxed_gpu(cnt(arena, kCntNormDone)) - uint32_t(n)) < 0)
        __nanosleep(32);
      fence_acquire_gpu();
    }
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : claim(arena, kCntRouteTicket);
        pre = kNoTicket;
      }
      consumer_sync();
      const int c = int(gb_word), t = rw * c;
      if (t >= n)
        break;
      if (tid == 0 && c + kGrid < rtotal)
        pre = claim(arena, kCntRouteTicket);
      route_multi_fused<3>(args, arena, epoch, t, min(rw, n - t), smem, tid, lane, warp, rbias);
    }
  }
  if (tid == 0) {
    mbar_arrive(smem_u32(&gb_route_bar)); // the producer's first-wave L2 prefetch (a hint)
    stamp(args, arena, cta, 3);
  }
  // TABLE (right behind this CTA's ROUTE loop: build_table polls every token's route record on its
  // epoch tag)
  consumer_sync();
  build_table(args, arena, epoch, smem, tid, lane, warp);
  if (tid == 0) {
    mbar_arrive(smem_u32(&gb_table_bar));
    stamp(args, arena, cta, 4);
    // NORM rows (acquired by tid 32 before ROUTE): the proxy fence before tid 0's
    // async-proxy reads of them (the shared GU staging copies).
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  // build_table ended with a consumer barrier (behind lane 0's mask store). The routed GU units
  // gather their B / SFB rows from NORM's xq4 rows (gu_unit_producer), so the GU phase follows the
  // table directly.
  // The dead router n rows of the (block, split) words this CTA's publication completed: warp 1
  // alone publishes the CTA's n-row read counts here, behind TABLE (off the TABLE path: warp 1
  // idles in the CTA's first routed GU unit; tid 64's count stores precede it behind the ROUTER
  // and ROUTE loops' barriers), and discards the rows of the words its publication completed (the
  // mask word is written and read by this warp, __syncwarp).
  if (warp == 1) {
    nrow_read_publish(arena, smem, lane);
    __syncwarp();
    router_nrow_discard(args, arena, smem, lane, 32);
  }
  if (tid == 0)
    stamp(args, arena, cta, 5);
  // GU units
  uint32_t xq_use =
      0; // gb_xq_bar phases: GU staging, then the shared Down units' block image copies
  uint32_t tn_gs = 0; // the CTA's tcgen05 shared GU slices so far (quarter-page barrier phases)
  // The routed GU unit whose epilogue is pending (gu_unit_consumer); the GU phase's last one is
  // carried into the Down phase (deferred to the CTA's first Down-phase task, see below).
  GuPend pend;
  pend.valid = false;
  pend.mma_done = false;
  {
    const uint32_t S = shared_gu_units(n, shared), R = routed_gu_units(smem);
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        // The pending epilogue stays pending (the Down phase runs it).
        done_task();
        break;
      }
      uint32_t r;
      if (!gu_unit_of_ticket(u, S, R, r)) {
        int q;
        const int e = group_expert(smem, int(r / 8u), q);
        const Group g = group_of(smem, e, q);
        // The Down phase's group order (dn_order_build: the table only, behind the barriers since
        // TABLE) by warp 1, idle in the CTA's first routed GU unit (no pending epilogue: warps
        // 1..3 have no part in it), published on gb_dnord_bar (one arrival after a warp barrier
        // behind every lane's stores); its readers (the Down phase, the producer's Down units) wait
        // it. Off the producer's GU issue path.
        if (warp == 1 && cgu.item == 0u) {
          dn_order_build(smem, lane);
          __syncwarp();
          if (lane == 0)
            mbar_arrive(smem_u32(&gb_dnord_bar));
        }
        gu_unit_consumer(cgu, args, arena, epoch, g, int(r % 8u), smem, tid, lane, warp, tmem,
                         gu_mma_s, gu_gsfull_s, gu_sfa_s, gu_bfull_s, pend);
        pend.g = g;
        pend.slab = int(r % 8u);
        pend.g1v = __ldg(args.g1 + e);
        pend.last = cgu.item - 1u;
        pend.valid = true;
        pend.mma_done = false;
        pend.gid = int(r / 8u);
        pend.gs = __ldg(args.down_input_global + e);
      } else {
        gu_pend_quiesce(pend, tid, gu_mma_s);
        // (128-row block r / nblk, 64-token block r % nblk) of the shared expert on tcgen05.
        const int sblk = int(r % uint32_t(nblk));
        Chunk sch;
        sch.e = 0;
        sch.c = 0;
        sch.n = min(kRouterBlock, n - kRouterBlock * sblk);
        sch.list0 = 0u;
        rgu_tc_unit_consumer<true>(args, arena, epoch, sch, int(r / uint32_t(nblk)),
                                   kRouterBlock * sblk, smem, tid, lane, warp, tmem, ring.ring_s,
                                   tn_gs, smem_u32(&gb_xq_bar), xq_use);
        // Published per block (the shared Down units of the block wait its image): the unit's a_s
        // stores precede the bar.sync that ends the unit's consumer; the block's last unit
        // quantises and releases the block's image.
        sh_block_arrive(args, arena, int(r % uint32_t(nblk)), tid, 8u);
        // The unit's generic accesses of its token scale rows, SF staging and h staging (GU slot
        // 5's bytes) before the task release, after which the producer's next copy into slot 5 may
        // follow (gu_unit_producer: slot5_task).
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
      done_task();
    }
  }
  // The GU phase's smem (fold, B ring, shared-GU staging) is free: the Down image buffer, which
  // overlaps it, may now be filled by the producer's async-proxy copies (generic writes fenced).
  // With a pending GU epilogue (pend.valid, uniform) the fold is still read by it, so gudone is
  // arrived once it ran (the CTA's first Down-phase task, or the phase end).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0 && !pend.valid)
    mbar_arrive(smem_u32(&gb_gudone_bar));
  // The pending GU epilogue on all consumer threads, then gudone: before a shared Down unit (its
  // block image staging overlaps the fold) or at the Down phase's end.
  const auto pend_flush_gudone = [&]() {
    if (pend.valid) {
      gu_pend_flush(pend, arena, epoch, smem, tid, lane, warp, tmem, gu_mma_s);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      consumer_sync();
      if (tid == 0)
        mbar_arrive(smem_u32(&gb_gudone_bar));
    }
  };
  // The FIN / OWNER / TAIL token order (the table's; ent / pos are read-only since TABLE), keyed on
  // the Down group order, acquired on gb_dnord_bar, which also precedes the Down units'
  // reads of that order. Built by warps 1..3 inside the CTA's first routed Down unit
  // (fin_order_in_down), or after the DOWN loop when the CTA ran none; CTA-uniform. A CTA that ran
  // no routed GU unit builds the Down group order here (warp 1; cgu.item is CTA-uniform).
  if (warp == 1 && cgu.item == 0u) {
    dn_order_build(smem, lane);
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&gb_dnord_bar));
  }
  mbar_wait(smem_u32(&gb_dnord_bar), 0u);
  bool fin_built = false;
  if (tid == 0)
    stamp(args, arena, cta, 6);
  // DOWN units (whole routed units or halves, dn_hs; FIN waits kDownPiecesPerTok << dn_hs pieces
  // per token)
  const uint32_t dn_hs = dn_half_shift(smem, n, shared);
  {
    const uint32_t Pdn = 4u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
    const uint32_t S = shared_down_units(n, shared), R = routed_down_units(smem, dn_hs, n);
    uint32_t img_use = 0; // routed Down units staged by this CTA (gb_dnimg_bar phases)
    uint32_t dn_dg = 0;   // the CTA's tcgen05 shared Down pair items so far (barrier phases)
    int sh_img_blk = -1;  // the block whose shared Down image the staging rows hold (-1: none)
    // The previous task's releases not yet issued (DnRel): a routed unit's token pieces and / or a
    // shared unit's block word are issued by the next routed unit's idle warps 1..3, or right
    // before the next shared unit / at the phase end (all threads have passed the finished task's
    // closing barriers by then).
    DnRel rel;
    rel.list0 = 0u;
    rel.n = 0;
    rel.blk = -1;
    rel.amount = 1u;
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        pend_flush_gudone(); // no Down-phase task ran on this CTA
        dn_rel_issue(arena, smem, rel, tid);
        rel.n = 0;
        rel.blk = -1;
        done_task();
        break;
      }
      uint32_t r;
      if (!gu_unit_of_ticket(u, S, R, r)) {
        DnUnit d = dn_unit_of(r, Pdn, dn_hs, n);
        d.gid = dn_group_of(smem, d.gid); // the schedule index's group (dn_order_build)
        int q;
        const int e = group_expert(smem, d.gid, q);
        const Group g = group_of(smem, e, q);
        down_unit_consumer(
            csm, args, arena, g, d.sib, d.first, d.nitems, smem, tid, lane, warp, tmem, sm_mma_s,
            sm_drain_s, smem_u32(&gb_dnimg_bar), smem_u32(&gb_nin_bar[2]), img_use, rel, epoch,
            uint32_t(kDownPiecesPerTok) << dn_hs, shared ? uint32_t(kShDownUnitsPerBlock) : 0u,
            d.gid, d.amount, kGroupImgTarget + (4u << dn_hs), pend, gu_mma_s, !fin_built);
        fin_built = true;
        if (pend.valid) {
          // The deferred GU epilogue ran in this unit (its closing barrier follows every thread's
          // fold accesses and proxy fence): the fold is free for image buffer 0.
          pend.valid = false;
          if (tid == 0)
            mbar_arrive(smem_u32(&gb_gudone_bar));
        }
        ++img_use;
        rel.list0 = g.list0;
        rel.n = g.n;
        rel.blk = -1;
        rel.amount = d.amount;
      } else {
        // The block's image (rdown_tc_unit_consumer<true> waits its release: the block's shared GU
        // units are done). Block-major (ticket r = run r % 14 of block r / 14): a block's 14
        // tickets complete together, so its tokens' FIN tasks (which wait for the block's shared
        // Down units) can start before the later blocks' units run. tcgen05 units: 128-row blocks
        // kShDnRun (r % 14) .. + kShDnRun - 1 of block r / 14, eight of the block's 112 page
        // pieces.
        const int pb0 = kShDnRun * int(r % uint32_t(kDnTcBlocks / kShDnRun)),
                  blk = int(r / uint32_t(kDnTcBlocks / kShDnRun));
        pend_flush_gudone(); // a shared unit first in the phase: its staging overlaps the fold
        dn_rel_issue(arena, smem, rel, tid);
        rel.n = 0;
        rel.blk = -1;
        Chunk none;
        none.e = 0;
        none.c = 0;
        none.n = 0;
        none.list0 = 0u;
        // TMEM columns 320 .. 499 (beside the routed Down units' [0, 320)).
        // The run's blocks in order: each call ends with its consumer barrier (the next one's
        // smem / TMEM use starts behind it); the image is staged by the first call only.
#pragma unroll 1
        for (int i = 0; i < kShDnRun; ++i)
          rdown_tc_unit_consumer<true>(args, arena, none, blk, pb0 + i, kShQImgTarget, smem, tid,
                                       lane, warp, tmem + 320u, ring.ring_s, dn_dg,
                                       smem_u32(&gb_xq_bar), xq_use, sh_img_blk);
        rel.blk = blk; // released (+2) after done_task's barrier (deferred, see above)
      }
      // The unit just run ended with a consumer barrier behind every thread's last access of the
      // task (its word was read at recv, before the unit) and of the unit's smem / TMEM
      // (down_unit_consumer, and every rdown_tc_unit_consumer<true> of a shared ticket), and only
      // registers changed since: the task slot is released without done_task's second barrier.
      if (tid == 0)
        mbar_arrive(tfree_s + 8u * (k & 1u));
      ++k;
    }
  }
  // A CTA that ran no routed Down unit builds the FIN order here (all consumers; the DOWN loop
  // ended with a consumer barrier).
  if (!fin_built)
    fin_order_build(smem, n, tid, lane, warp);
  // TMEM released behind the Down phase (FIN / OWNER / TAIL use none), off the exit path.
  tc_fence_before();
  consumer_sync();
  if (warp == 0) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                 "r"(moe::kTcCols)
                 : "memory");
  }
  if (tid == 0)
    stamp(args, arena, cta, 7);
  // FIN. Tickets 0 .. n - L - 1 are the first n - L tokens of the FIN order, one task each on all
  // eight owner slices; the last L = fin_half_tail(n) = kGrid / 8 tokens of the order (the ones
  // whose last Down group runs last, mostly left to this loop after the stream) run as
  // kFinTailParts part tasks each (owner slice q: ticket n - L + 8 i + q is part q of order
  // position n - L + i), so a late token's FIN after the stream is eight short tasks (one owner
  // slice each) on eight CTAs. Every record has the same rows, values and summation chain as in a
  // whole-token task (fin_rows).
  {
    const int L = fin_half_tail(n), nw = n - L, tasks = n + (kFinTailParts - 1) * L;
    // tid 0: the next FIN ticket whose (token, part) this CTA claims (claim word: atom.cas 0 ->
    // kFinClaimAll for a whole ticket, atom.or of bit q for part q); tickets whose token an early
    // FIN (fin_agent) took are passed over here, without a barrier. >= tasks: no ticket left.
    const auto next_ticket = [&]() {
      uint32_t tk;
      for (;;) {
        tk = claim(arena, kCntFinTicket);
        if (tk >= uint32_t(tasks))
          break;
        if (int(tk) < nw) {
          if (atomicCAS(fin_claim_word(arena, fin_token_of(smem, int(tk))), 0u, kFinClaimAll) ==
              0u)
            break;
        } else {
          const uint32_t q = (tk - uint32_t(nw)) % uint32_t(kFinTailParts);
          uint32_t *w = fin_claim_word(
              arena, fin_token_of(smem, nw + int((tk - uint32_t(nw)) / uint32_t(kFinTailParts))));
          if ((atomicOr(w, 1u << q) & (1u << q)) == 0u)
            break;
        }
      }
      return tk;
    };
    uint32_t pre = kNoTicket; // tid 0: the prefetched ticket (fin_token has a consumer barrier
                              // after its loads)
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : next_ticket();
        pre = kNoTicket;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= tasks)
        break;
      // No next-ticket prefetch here: a prefetched FIN ticket claims a token that this CTA serves
      // only after its current task, while the early FIN warps of the CTAs still in the Down phase
      // may take it first (and tid 0's claim loop, one claim plus one atomic per ticket of an
      // early-FINed token, would precede the current task's acquire). The claim is made at the
      // loop's top for the next task.
      int t, o0 = 0, o1 = kWorld;
      if (task < nw) {
        t = fin_token_of(smem, task);
      } else {
        const int q = (task - nw) % kFinTailParts;
        t = fin_token_of(smem, nw + (task - nw) / kFinTailParts);
        o0 = q * (kWorld / kFinTailParts);
        o1 = o0 + kWorld / kFinTailParts;
      }
      fin_token(args, arena, epoch, t, o0, o1, tid, uint32_t(kDownPiecesPerTok) << dn_hs, shared);
      if (task >= tasks - kSkipClaims) // no claim past the tickets, as in OWNER
        break;
    }
  }
  // Every consumer thread's per-call accesses but the OWNER / TAIL claims precede the FIN loop's
  // last barrier: the producer warp's exit arrival (exit_arrive) may follow.
  if (tid == 0)
    mbar_arrive(smem_u32(&gb_findone_bar));
  if (tid == 0)
    stamp(args, arena, cta, 8);
  // The grid wait before the first stores into hidden_states / output (the predecessor's readers of
  // the hand-over buffers are complete), then the launch trigger.
  fused_pred_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  // OWNER (tasks = N x P, P page ranges of the slice per token; P = 1 in this segment). Every task
  // is a whole token (OL = 0: tickets 0 .. n - 1 are whole tokens, pages 0 .. 13, in the FIN
  // order), so a B = 64 call (N = 512) runs 512 OWNER tasks on the grid, with no half-task tail (at
  // N = 512 the OWNER tasks mostly run beside the Down stream's last units). The half-task form
  // (ticket n - OL + 2 i + h = half h, pages 7 h .. 7 h + 6, of order position n - OL + i;
  // owner_tok's page ranges as for P = 2, a record straddling the halves' boundary polled by both,
  // each keeping its own rows) applies when OL > 0. Every page's packet is published by exactly
  // one task; a half task sums the same records with the same tree and rounding as a whole task,
  // so the rows and packets are bitwise the same.
  delay_consumers(args.delay_ns, tid);
  {
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    static_assert(kDownPagesPerSlice % 2 == 0, "two halves of whole pages");
    const int OL = 0, onw = n - OL, otasks = n * P + OL;
    // Every thread has read FIN's last ticket from gb_word (a CTA leaves the FIN loop right after
    // that read; delay_consumers has a barrier only when a delay is injected) before tid 0
    // overwrites it with the first OWNER ticket; the OWNER tasks' two sign buffers are zeroed
    // before it (owner_tok: each task zeroes the other buffer for the next).
    if (tid < int(2u * kOwnSignWords))
      reinterpret_cast<uint32_t *>(smem + kOwnSignsOff)[tid] = 0u;
    consumer_sync();
    uint32_t own_par = 0u; // the CTA's OWNER tasks so far, mod 2: the task's sign buffer
    for (;;) {
      if (tid == 0) {
        // A CTA whose ticket is one of the last kSkipClaims ends its loop with that task (every
        // other ticket is claimed by then; the others stay claimable by the kGrid - kSkipClaims
        // CTAs that keep claiming); every other CTA ends it with exactly one claim past the
        // tickets, so the claim returning otasks + kGrid - kSkipClaims - 1 is the call's last
        // access of the line: it resets it (per-call word).
        const uint32_t v = claim(arena, kCntOwnerTicket);
        if (v == uint32_t(otasks + kGrid - kSkipClaims - 1))
          atomicExch(cnt(arena, kCntOwnerTicket), 0u);
        gb_word = v;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= otasks)
        break;
      // No next-ticket prefetch (as in the FIN loop): a prefetched OWNER ticket would wait behind
      // this CTA's current task (which may wait for a late rank's RS records) while a free CTA
      // could run it. The claim is made at the loop's top for the next task.
      if (OL == 0 || task < onw) {
        const int t = fin_token_of(smem, task / P), p = task % P;
        owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P,
                  kDownPagesPerSlice * (p + 1) / P, smem, tid, own_par);
      } else {
        const int h = (task - onw) & 1;
        const int t = fin_token_of(smem, onw + ((task - onw) >> 1));
        owner_tok(args, arena, epoch, t, h * (kDownPagesPerSlice / 2),
                  (h + 1) * (kDownPagesPerSlice / 2), smem, tid, own_par);
      }
      own_par ^= 1u;
      // One of the last kSkipClaims tickets: no claim past the tickets (see above).
      if (task >= otasks - kSkipClaims)
        break;
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 9);
  // TAIL (the call's last layer; tasks = N x P, P record ranges per token)
  if (last_layer) {
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    // Every thread has read OWNER's last ticket from gb_word (the OWNER loop ends on that read)
    // before tid 0 overwrites it with the first TAIL ticket.
    consumer_sync();
    for (;;) {
      if (tid == 0) {
        // The call's last claim (n P + kGrid - kSkipClaims - 1: one claim past the tickets per CTA
        // but the last kSkipClaims tickets' CTAs) resets the line, as in the OWNER loop.
        const uint32_t v = claim(arena, kCntTailTicket);
        if (v == uint32_t(n * P + kGrid - kSkipClaims - 1))
          atomicExch(cnt(arena, kCntTailTicket), 0u);
        gb_word = v;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= n * P)
        break;
      const int t = fin_token_of(smem, task / P), p = task % P;
      tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
      consumer_sync();
      if (task >= n * P - kSkipClaims) // one of the last kSkipClaims tickets (see the claim above)
        break;
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 10);
  // Exit (the per-call words were reset behind the FIN phase by the producer warp of the CTA that
  // completed the call's kCntExit arrivals, exit_arrive, and the OWNER / TAIL ticket lines by their
  // last claims; the TMEM was released behind the Down phase): nothing left but the return.
  return;
  }
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
  if (tid == kConsumerThreads + 64) {
    // Launch trigger at entry: the grid wait establishes that the IA kernel of this layer has
    // completed, and the trigger lets the next kernel's CTAs occupy the SMs this grid releases as
    // its CTAs finish.
    fused_pred_wait();
    if (!last_layer)
      pdl_launch_dependents();
  }
  // The producer is the warpgroup's last warp: warp w runs on SM sub-partition w % 4, so it shares
  // sub-partition 3 (with consumer warps 3 and 7), not sub-partition 0, which hosts the
  // MMA-issuing warp 0 and the staging / drain warp 4.
  if (warp == kConsumerWarps + 3) { // the whole producer warp (warp-uniform; p_* side effects)
    const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
    Producer prod = make_producer(ring);
    producer_lane<kNvfp4>(prod, args, arena, epoch_get(&gb_epoch), smem);
    exit_arrive(arena);
  }
  return;
}

} // namespace moeb
} // namespace m3moe
