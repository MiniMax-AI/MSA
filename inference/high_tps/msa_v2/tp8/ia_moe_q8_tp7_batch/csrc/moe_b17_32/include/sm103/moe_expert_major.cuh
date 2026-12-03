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
//   ROUTER  one job per (expert tile of 16, K split of 1792, token chunk) of the rank's own
//           expert tiles: the BF16 MMAs of the token-parallel layer per token tile, the partial
//           logits as tagged records of two adjacent experts into every rank's router plane.
//   ROUTE   one task per token: the four splits summed, sigmoid, bias, top-4, the route record.
//   TABLE   every CTA: the (expert -> tokens) lists, groups of <= 32 tokens, packed-row offsets.
//   (no PACK phase: the routed GU units gather their B rows from the xq4 rows, gx_loop.)
//   GU      one unit per (expert, slab, group): 28 K pages of the slab against the group's
//           tokens' xq4 rows gathered per page (N = the group's padded width), h records per
//           (token, selection); then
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
// This segment copy builds the NVFP4 instances only (routed experts of NVFP4 pages, nvfp4 != 0;
// src/moeb_entry.cu runs the dense-FFN layers on the dense kernel, moe_dense_body.cuh, and refuses
// an MXFP8 routed-expert call with a shared expert). A layer without a shared expert (sh_gu_pages
// == sh_down_pages == nullptr) has no shared GU / Down units and FIN adds +0 in its place.
// Arithmetic of this segment copy (the whole-range kernel, csrc/moe, is its tolerance reference,
// not a bitwise one): ROUTE and the routed and shared SwiGLU use sigmoid_f32 = __frcp_rn(1 +
// expf(-x)) (moe_m3_quant.cuh; the same bits as the root's __fdiv_rn(1, 1 + expf(-x))); the
// restructured loops below state where they keep the root's products and summation order bitwise.
// The dense-FFN layers run on the dense kernel (moe_dense_body.cuh), whose activation is the root's
// as well (moe_dense_prims.cuh: __fdiv_rn(1, 1 + expf(-x))).
#include "moe_m3_pdl.cuh"
#include "moe_moe_mxfp8_ops.cuh"
#include "segment.h"

namespace m3moe {
namespace moeb {

using namespace moe; // the operators and constants shared with the token-parallel layer

// ---- shared memory: the token-parallel layer's layout, the six-slot ring view, the expert table
// The six-slot ring of the tcgen05 / Down units (routed GU, routed Down, shared Down): a slot
// holds the largest of their ring items (a GU page4, 23040 B: its A codes and A scales; a Down
// item4 23040 B; a shared Down half page 21120 B). Slots 0..4 lie in the bytes of
// the four MXFP8-page slots (kRingBytes) that the router and shared GU items (29568-B pages) keep
// using; slot 5 lies past them, over the expert table's LOW part (below). The two geometries are
// two views of the same bytes with their own barrier sets and item counters (Ring5 / item5 next to
// the four-slot ring / item): the producer drains the other view's outstanding items before the
// first copy of a view switch (producer_lane), so a slot byte is never written while the other view
// still reads it. Barriers: five arrays of kR5Slots after the table (make_ring5): full, gsfull, a
// reserved array (never initialised or used), sfa and mma -- the per-slot barrier set of the GU /
// Down units.
constexpr int kR5Slots = 6;
constexpr uint32_t kR5SlotBytes = kGuPage4Bytes;                               // 23040
constexpr uint32_t kR5End = moe::kRingOff + uint32_t(kR5Slots) * kR5SlotBytes; // 221824
// The expert table in two parts. LOW part, from the end of the four-slot ring (where the six-slot
// view's slot 5 lies): the arrays only TABLE uses -- count, pos / ent and the warp totals
// (build_table) -- dead in the GU / Down / FIN phases; slot 5's first fill follows the CTA's local
// TABLE end (kPackLocalBarOff). HIGH part, past the six-slot view: the arrays the producer's
// decoding, the GU / Down units and the FIN order read (eoff, gbase, sb, list), live from TABLE to
// the end of the call. The list holds this segment's 4 N <= 4 kNMax entries.
constexpr uint32_t kTableOff = moe::kDynamicSmemBytes;
constexpr uint32_t kTabCountOff = kTableOff;                  // [kExperts] u32
constexpr uint32_t kTabPosOff = kTabCountOff + kExperts * 4;  // [kGroupsCap] u16
constexpr uint32_t kTabEntOff = kTabPosOff + kGroupsCap * 2;  // [kGroupsCap] u16
constexpr uint32_t kTabMiscOff = kTabEntOff + kGroupsCap * 2; // [32] u32
constexpr uint32_t kTabLowEnd = kTabMiscOff + 128;
constexpr int kSegListCap = kTopExperts * m3batch::seg::ThisRange::kNMax; // 1024 entries
constexpr uint32_t kTabEoffOff = kR5End;                                  // [kExperts + 1] u32
constexpr uint32_t kTabGbaseOff = kTabEoffOff + (kExperts + 1) * 4;       // [kExperts + 1] u32
constexpr uint32_t kTabSbOff = kTabGbaseOff + (kExperts + 1) * 4;         // u16 expert maps
constexpr uint32_t kTabListOff = kTabSbOff + (kExperts + 1) * 4;          // [kSegListCap] u16
constexpr uint32_t kTabHighEnd = kTabListOff + uint32_t(kSegListCap) * 2u;
static_assert(
    kSegListCap <= kGroupsCap && (kTabPosOff % 16u) == 0u &&
        kTableOff == moe::kRingOff + m3moe::kRingBytes &&
        kTableOff >= moe::kRingOff + uint32_t(kR5Slots - 1) * kR5SlotBytes && kTabLowEnd <= kR5End,
    "the table's low part lies past the four-slot ring and the six-slot view's first five "
    "slots, inside its slot 5; the high part follows the six-slot view");
constexpr uint32_t kR5BarOff = (kTabHighEnd + 15u) & ~15u;
// The NVFP4 shared Down units' block image barrier (count 1): phase j = the j-th block image the
// producer copied into the shared Down staging rows (kShQOff / kShSclOff) in this call.
constexpr uint32_t kShDnImgBarOff = kR5BarOff + 5u * uint32_t(kR5Slots) * 8u;
// The carried GU epilogue's barrier (count 1, at most one phase per call): arrived by warps 1..3 of
// the CTA's first routed Down unit once the GU phase's last pending SwiGLU has read the fold rows
// (gu_pend_fold_only / down_unit_consumer); the producer waits it before a shared Down block image
// copy, whose staging rows overlap those fold rows.
constexpr uint32_t kGuEpiBarOff = kShDnImgBarOff + 8u;
// An 8-B word of this block that no phase reads or writes (the barriers behind it keep their
// offsets).
constexpr uint32_t kDgFlagOff = kGuEpiBarOff + 8u;
// The consumers' FIN tasks' staging barrier of buffer 0 (count 1, one phase per FIN task of the
// CTA staged in buffer 0: fin_stage / fin_records).
constexpr uint32_t kFinBarOff = kDgFlagOff + 8u;
// Pipelined FIN staging: the second staging buffer's barrier (count 1, one phase per
// FIN task of the CTA staged in buffer 1) and the staged tasks' route weights ([buffer 2][4] f32,
// written by tid 0 with the buffer's copies, read by warps 1..7 behind the next loop barrier;
// 16-B aligned: the six-slot ring view's five barrier arrays before it shift this block).
constexpr uint32_t kFinBar1Off = kFinBarOff + 8u;
constexpr uint32_t kFinWOff = (kFinBar1Off + 8u + 15u) & ~15u;
// The local TABLE end (count 1, one phase per call; named for the PACK phase,
// which the routed GU units' B gather replaces): tid 0 arrives behind the consumer barrier that
// follows build_table, before which every consumer thread fenced its generic accesses of the
// table's low part (fence.proxy.async.shared::cta: build_table's stores and loads); the producer
// waits it (parity 0) before the six-slot view's first slot-5 copy (item 5: in the CTA's first
// routed GU unit, else in its first Down unit).
constexpr uint32_t kPackLocalBarOff = kFinWOff + 32u;
// The routed GU units' B gather (gx_loop, warps 9 and 11). kGxFullOff: six
// barriers (count kGxThreads), one per B slot: phase j of slot s = the gather of the j-th routed GU
// page in that slot (every gather thread arrives once per page, behind its copies' completion and
// its proxy fence); kGxJobFullOff / kGxJobFreeOff: the two job slots' barriers (full: count 1, the
// producer lane; free: count kGxThreads); kGxJobOff: the two jobs, four u32 each (item0, list0 | n
// << 16, gate = 2 | tfree parity or 0, the gating tfree barrier's address).
constexpr uint32_t kGxFullOff = kPackLocalBarOff + 8u;
constexpr uint32_t kGxJobFullOff = kGxFullOff + uint32_t(kR5Slots) * 8u;
constexpr uint32_t kGxJobFreeOff = kGxJobFullOff + 16u;
constexpr uint32_t kGxJobOff = kGxJobFreeOff + 16u;
constexpr uint32_t kDynamicSmemBytes = kGxJobOff + 32u;
// The static arrays of the instances take 2432 B (ptxas): 232448 - 3072 leaves them room; the
// host's co-residency check (tp7b_moe_init) verifies the sum at init.
static_assert(kDynamicSmemBytes <= 232448 - 3072,
              "expert-major smem fits beside the static arrays");
static_assert(
    kR5SlotBytes % 128u == 0u && kDownItem4Bytes <= kR5SlotBytes &&
        kDownPageBytes <= kR5SlotBytes && kR5BarOff % 8u == 0u &&
        uint32_t(kR5Slots - 1) * kR5SlotBytes <= m3moe::kRingBytes,
    "six NVFP4 slots, 128-B aligned, the first five in the ring bytes; barriers 8-B aligned");
struct Ring5 {
  uint32_t ring_s, full_s, gsfull_s, sfa_s, mma_s;
  __device__ __forceinline__ uint32_t slot_addr(uint32_t slot) const {
    return ring_s + slot * kR5SlotBytes;
  }
};
__device__ __forceinline__ Ring5 make_ring5(uint8_t *smem) {
  const uint32_t b = smem_u32(smem + kR5BarOff);
  constexpr uint32_t kArr = 8u * uint32_t(kR5Slots);
  return Ring5{smem_u32(smem + moe::kRingOff), b, b + kArr, b + 3u * kArr, b + 4u * kArr};
}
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
  uint32_t x0, x1; // NVFP4 GU / Down units: the decoded unit's fields (task_x*), else 0
};
// The GU / Down units' decoded ticket in the task's aux word (the producer resolves the
// ticket -- unit_of_ticket's divisions, the group's binary search -- once, before the hand-over,
// instead of every consumer thread at the unit start): bit 31 set, bit 30 shared unit, bits 13..29
// the unit index r (shared or routed), bits 9..12 the group's index q within its expert, bits 0..8
// the expert e (routed units). A function of the ticket and the call's table only, which both sides
// read identically; aux 0 (router jobs) is never decoded.
constexpr uint32_t kAuxDecoded = 1u << 31;
__device__ __forceinline__ uint32_t task_aux(bool shared, uint32_t r, int q, int e) {
  return kAuxDecoded | (shared ? (1u << 30) : 0u) | (r << 13) | (uint32_t(q) << 9) | uint32_t(e);
}
__device__ __forceinline__ bool aux_shared(uint32_t aux) { return ((aux >> 30) & 1u) != 0u; }
__device__ __forceinline__ uint32_t aux_unit(uint32_t aux) { return (aux >> 13) & 0x1ffffu; }
__device__ __forceinline__ int aux_q(uint32_t aux) { return int((aux >> 9) & 0xfu); }
__device__ __forceinline__ int aux_e(uint32_t aux) { return int(aux & 0x1ffu); }
static_assert(kExperts <= 512 && kTokCap / kGroupCap <= 16 && 8 * kGroupsCap <= (1 << 17) &&
                  kGroupsCap <= (1 << 17),
              "the decoded ticket fits the aux word (expert 9 bits, group index 4, unit 17)");
// The rest of an NVFP4 unit's decoding travels in the slot's x0 / x1 words (the producer computes
// it anyway for its own copies; the consumers do not load the table for it at the unit start):
// routed GU unit: x0 = the group's list0 | n << 16, x1 = 0 (group_x1: the packed block is read by
// no NVFP4 path, group_of sets it to the region's base); routed Down unit: x0 as for GU, x1 = sib |
// first << 2 | nitems << 8 | amt << 16 (dn_unit_of); shared GU unit: x0 = tile, x1 = unit block
// (shgu_blocks: a 64-token block, the call's whole token range for N <= 144, shgu_unit_tokens);
// shared Down unit: x0 = page, x1 =
// token block. Written with word / aux before tfull's arrival, read behind its wait (the task
// channel's protocol).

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
__device__ __forceinline__ uint32_t claim(uint8_t *arena, int id) {
  return atomicAdd(cnt(arena, id), 1u);
}
// Ticket loops of the consumers (NORM): while at least kGrid tickets remain behind the current one
// (ticket + kGrid < total: only when the phase has more tasks than CTAs), tid 0 claims the CTA's
// next ticket right after reading the current one, so the claim's round trip overlaps the task
// instead of following it; in the last wave every claim is made after the task (one held ticket per
// CTA there). ROUTE (one wave in this segment): the next claim is made inside the task, behind its
// route record store. FIN and OWNER at N <= kGrid claim the next ticket inside every task, the last
// wave included, once the task's waits are over (its token complete / its records arrived): no
// ticket is held while waiting, and a claimed ticket >= total ends the CTA's loop without a round
// trip after its last task. A prefetched ticket is the next one processed by the CTA (kNoTicket:
// none held). Every loop that prefetches has a consumer barrier between all threads' reads of the
// broadcast word and tid 0's next write of it.
constexpr uint32_t kNoTicket = 0xffffffffu;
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

// L2 keep hint of the Down units' FP32 partial rows (partial[t][sel][kH] of the routed drains,
// sh_partial[t][kH] of the shared Down fold): per-call scratch of this kernel whose only reader is
// FIN of the same call (the bulk copies of fin_stage). The FIN task that reads a slice discards
// its 128-B lines right behind its closing barrier (fin_discard: all owner slices of every token
// t < N, the four partials and the shared partial of a layer that has one), so every kept line is
// discarded within the call. The rows are stored with an evict_last policy so the routed weight
// stream (evict_first pages) does not push them to HBM before FIN reads them; no successor kernel
// reads these rows. The policy sets only the lines' L2 eviction priority: the stored values and
// addresses are the drains' FP32 results at their partial-row addresses.
__device__ __forceinline__ uint64_t partial_keep_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void st_partial_f32(float *p, float v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(p), "f"(v), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_partial_f32x2(float *p, float2 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(p), "f"(v.x), "f"(v.y),
               "l"(pol)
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

// The per-call counts of the call's tokens whose BF16 n rows are stored and released, one word per
// eight-token router input tile (word t / kTokTile, target kTokTile; the router jobs wait the words
// of their own tiles, not kCntNormDone: the n row is the router's only NORM input).
// Counter lines of this copy outside the root's assignment (moe_m3_abi.h reserves 96..127 for the
// MoE kernel; this copy arrives on none of 32..63):
//   96       kCntNRows      word i: the released n rows of router input tile i (target kTokTile)
//   97, 98   kCntHintClaim  one claim word per expert of the ROUTE L2 hint (the expert's first
//                           claimer issues its pages)
//   99..127  unused
// Like the per-call lines 0 .. kCntPerCall - 1, the call's last CTA zeroes lines 96..98 at exit
// (line 96: words 0 .. N / kTokTile - 1, the only words a call writes there: a counter set serves
// one B). The words of line 96 are written (NORM's adds) and polled (the router jobs) before the
// consumers' grid wait: per-call words of this grid's own counter set, zero at call start (the
// previous call's reset) and at call end, that no other kernel accesses.
constexpr int kCntNRows = m3moe::arena::kReservedLine0;
static_assert(m3batch::seg::ThisRange::kNMax / kTokTile <= int(m3moe::arena::kCounterLine / 4),
              "every router input tile's n-row count fits the reserved line 96");
constexpr int kNormNBarId = 2; // named barrier: the active NORM threads' n rows are stored (256)
static_assert(kG == 7 * 32 && kConsumerThreads == 8 * 32, "warp 7 is idle in NORM");
// NORM of token t (the token-parallel layer's norm_token with the N-token arena as destination):
// z = x + r, residual_out = BF16(z), rs = torch's reciprocal-root statistic, n = BF16((z rs)
// (1 + gamma)) -> the BF16 row (router), the MXFP8 image xq / scales (shared expert), the NVFP4
// image xq4 (routed experts); the rows x (x_off: kNormXOff, or kNormX2Off for a token loaded with
// the previous one), r (res_off: kNormResOff / kNormRes2Off) and gamma (kNormGammaOff)
// are in smem (gamma behind nin_bar + 16; r landed: the caller waited the token's phase of its
// residual barrier, nin_bar + 8 / nin_bar + 0).
__device__ __forceinline__ void norm_token_n(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t nin_bar_s, uint32_t x_off, uint32_t res_off) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;
  float gamma_one[32];

  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + x_off + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + res_off + elem0 * 2);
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
    if (tid == 0) {
      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      const float factor = gemma_rs_mean(mean, kRmsNormEps);
      red[32] = factor;
      publish_norm_factor(arena, t, factor, epoch);
    }

    // residual_out = BF16(z) straight from the registers (16-B stores of the thread's four
    // 8-element groups; no smem staging, no bulk store and no wait on it): the closing consumer
    // barrier and tid 0's release of kCntNormDone / the norm stamp publish these rows like the n /
    // xq / xq4 rows (their readers in the call -- OWNER, TAIL -- load them with ld.global.cg behind
    // an acquire of kCntNormDone; the next call reads them behind its X-ready acquire and proxy
    // fence).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint4 *>(a.residual_out + size_t(t) * kH + elem0) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
  }
  // Every thread's generic shared-memory accesses of the token (the x row of norm_row_n, written by
  // all 256 threads; the residual row, read by the active threads) precede the async-proxy writes
  // of these bytes (the next token's residual copy, the router's staging copies into the big
  // region): every thread fences before the barrier (which also publishes rs = red[32]).
  fence_proxy_async();
  consumer_sync();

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
  const float rs = red[32];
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
      *reinterpret_cast<uint4 *>(arena + arena::n_split_off(i, t) + size_t(8 * tid) * 2) =
          make_uint4(nw[0], nw[1], nw[2], nw[3]);
    }
  }
  // The token's n row -- the router's only NORM input -- is released on its router input tile's
  // count (word t / kTokTile of kCntNRows) as soon as it is stored: every active thread orders its
  // own n-row stores before the router's async-proxy bulk copies (fence.proxy.async.global by the
  // writer), then arrives on named barrier kNormNBarId (bar.arrive: they go on with the MXFP8 /
  // NVFP4 images); warp 7 (idle in NORM) waits it and its lane 0 releases (proxy fence,
  // fence.acq_rel.gpu, relaxed add), off the active threads' path.
  if (active) {
    fence_proxy_async_global();
    asm volatile("bar.arrive %0, %1;" ::"n"(kNormNBarId), "n"(kConsumerThreads) : "memory");
  } else {
    asm volatile("bar.sync %0, %1;" ::"n"(kNormNBarId), "n"(kConsumerThreads) : "memory");
    if (tid == kG) {
      fence_proxy_async_global();
      fence_acq_rel_gpu();
      red_relaxed_gpu_add(cnt(arena, kCntNRows) + t / kTokTile, 1u);
    }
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

  // The NVFP4 image xq4 is read only by the routed GU units (the B gather gx_loop and the
  // epilogue's s_t loads).
  norm_token_nvfp4_n(arena, t, z, n_amax, red, tid, lane, warp, active);
  consumer_sync();
  // The token's publication (proxy fence, stamp, kCntNormDone) is tid 0's, in phase_norm behind
  // this barrier (deferred behind the CTA's next token when it holds one).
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
// The eight owners' records of the token (ia::inbox2_off) into the x row at kNormXOff (records are
// polled on the epoch tag); the call's last layer also stores the other owners' slices into
// attn_out (this rank's slice is the attention kernel's).
// With t2 >= 0 the records of token t2 (the CTA's next token) are loaded in the same
// pass into the second x row kNormX2Off -- every thread's six records of each token in flight
// together before any is polled -- so the second token's L2 round trips overlap the first's. The
// same single 16-B record loads, epoch polls, row bytes and attn_out slices per token (a token's
// records lie kInbox2Tok apart: inbox2_off is linear in the token).
static_assert(moe::kNormEnd % 16u == 0u, "the second token's rows are 16-B aligned");
constexpr uint32_t kNormX2Off = moe::kNormEnd;                   // 43008: second x row
constexpr uint32_t kNormRes2Off = kNormX2Off + uint32_t(kH) * 2; // 57344: second residual row
static_assert(kNormRes2Off + uint32_t(kH) * 2u <= moe::kRouteOff,
              "the second rows lie in the big / fold regions (idle in NORM), below the route / red "
              "scratch and the ring");
constexpr size_t kNormRecTok = ia::inbox2_off(0u, 0, 1, 0) - ia::inbox2_off(0u, 0, 0, 0);
static_assert(ia::inbox2_off(0u, 3, 5, 7) - ia::inbox2_off(0u, 3, 2, 7) == 3 * kNormRecTok,
              "the all-gather records of a token are linear in the token");
__device__ __forceinline__ void norm_row_n(const Args &a, uint32_t epoch, int t, int t2,
                                           uint8_t *smem, int tid, bool out_slices) {
  constexpr int kRecs = ia::kAgRecPerTok, kGrp = ia::kAgRecPerGroup;
  constexpr int kTotal = kWorld * kRecs;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  static_assert(2 * kPer <= 32, "both tokens' records in one mask");
  const uint8_t *addr[kPer];
  int elem[kPer], rec[kPer];
  uint32_t valid = 0u, remote = 0u;
  const ptrdiff_t d2 = ptrdiff_t(t2 - t) * ptrdiff_t(kNormRecTok);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int owner = i / kRecs, r = i - owner * kRecs;
    const int g = r / kGrp;
    addr[j] = a.ia_arena + ia::inbox2_off(epoch, owner, t, r);
    elem[j] = owner * ia::kOwnerRows + g * 32 + (r - g * kGrp) * 6;
    rec[j] = r;
    if (i < kTotal)
      valid |= (1u << j) | (t2 >= 0 ? 1u << (kPer + j) : 0u);
    if (owner != a.rank)
      remote |= (1u << j) | (1u << (kPer + j));
  }
  uint64_t lo[2 * kPer], hi[2 * kPer];
#pragma unroll
  for (int j = 0; j < 2 * kPer; ++j)
    if ((valid >> j) & 1u)
      ld_rec(j < kPer ? addr[j] : addr[j - kPer] + d2, lo[j], hi[j]);
  uint32_t pending = valid;
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 0; j < 2 * kPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
#pragma unroll
    for (int j = 0; j < 2 * kPer; ++j)
      if ((miss >> j) & 1u)
        ld_rec(j < kPer ? addr[j] : addr[j - kPer] + d2, lo[j], hi[j]);
    pending = miss;
  }
#pragma unroll
  for (int j = 0; j < 2 * kPer; ++j)
    if ((valid >> j) & 1u) {
      const int jj = j < kPer ? j : j - kPer;
      put_rec(reinterpret_cast<uint32_t *>(smem + (j < kPer ? moe::kNormXOff : kNormX2Off) +
                                           elem[jj] * 2),
              rec[jj], lo[j], hi[j]);
      if (out_slices && ((remote >> j) & 1u))
        put_rec(
            reinterpret_cast<uint32_t *>(a.attn_out + size_t(j < kPer ? t : t2) * kH + elem[jj]),
            rec[jj], lo[j], hi[j]);
    }
}

// The NORM phase on the consumer warps: tokens claimed one at a time (kCntNormTicket); per token
// the residual row is bulk-copied by tid 0 (nin_bar + 8), the attention row decoded by all, then
// norm_token_n. The residual rows are released by the attention kernel's X-ready counter lines of
// the call's request count's set (ia::x_ready_arrivals(N) arrivals per call on each replica line;
// the IA arena carries the same use count as this arena).
__device__ __forceinline__ void
phase_norm(const Args &a, uint8_t *arena, uint32_t epoch, uint32_t epoch_b, uint8_t *smem, int tid,
           int lane, int warp, uint32_t nin_bar_s, uint32_t *task_word, bool last_layer,
           uint32_t norm_t0, uint32_t norm_t1, uint32_t xr0) {
  const int n = a.tokens;
  uint32_t pre = kNoTicket; // tid 0: the prefetched ticket
  uint32_t pf2 = norm_t1;   // tid 0: the second entry ticket of a token pair (kNoTicket: none)
  if (tid == 0) {
    // The first ticket was claimed in the kernel's init block, before the CTA barrier (norm_t0:
    // an atomic on this grid's own per-call ticket line, pre-wait rule: records, counters and smem
    // of its own grid, whose reset by the slot's previous user completed before this kernel
    // started -- its predecessor-but-one has completed at start), so its round trip overlapped the
    // init and the epoch loads.
    pre = norm_t0;
    // X rows released (every replica line; the first suffices). xr0: the line's first sample,
    // loaded in the init block; re-polled until it reaches the target.
    const uint32_t *line =
        reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(a.requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    uint32_t xr = xr0;
    while (static_cast<int32_t>(xr - ia::x_ready_arrivals(n) * epoch_b) < 0) {
      __nanosleep(32);
      xr = ld_relaxed_gpu(line);
    }
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  mbar_wait(nin_bar_s + 16, 0); // gamma landed
  uint32_t use = 0, use2 = 0;
  int dtok = -1; // tid 0: a finished token whose publication is deferred
  // A token whose rows were loaded with the previous one (pf, uniform): the CTA's
  // second entry ticket (N > kGrid), its residual row in kNormRes2Off (nin_bar + 0) and its x row
  // in kNormX2Off, loaded by the previous iteration.
  uint32_t *const nxt = reinterpret_cast<uint32_t *>(smem + kRedOff) + 40; // tid 0 -> all
  bool pf = false;
  uint32_t ahead = kNoTicket; // tid 0: the ticket claimed ahead during the previous pass
  for (;;) {
    if (tid == 0) {
      *task_word =
          pre != kNoTicket ? pre : (ahead != kNoTicket ? ahead : claim(arena, kCntNormTicket));
      pre = kNoTicket;
      ahead = kNoTicket;
      *nxt = pf ? kNoTicket : pf2; // the token loaded along with this one (if any)
    }
    consumer_sync();
    const int t = int(*task_word);
    if (t >= n)
      break;
    const bool two = *nxt < uint32_t(n); // uniform
    if (tid == 0 && two) {
      // The next token: its rows are loaded with this one's. (The pair's first pass claims no
      // ticket ahead -- for N > kGrid the 2 kGrid entry claims cover every token -- so a deferred
      // publication covers exactly this pair; every other pass claims its next ticket ahead.)
      pre = pf2;
      pf2 = kNoTicket;
    }
    if (tid == 0) {
      if (!pf) {
        mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
        bulk_g2s(smem_u32(smem + kNormResOff), a.residual_in + size_t(t) * kH, kH * 2,
                 nin_bar_s + 8);
      }
      if (two) {
        mbar_arrive_expect_tx(nin_bar_s, kH * 2);
        bulk_g2s(smem_u32(smem + kNormRes2Off), a.residual_in + size_t(*nxt) * kH, kH * 2,
                 nin_bar_s);
      }
      // With no token of a pair held for the next pass, the next ticket is claimed now
      // (its round trip overlaps this pass instead of following it at the loop top); a ticket left
      // by CTAs that have not arrived is still taken by this resident CTA.
      if (pre == kNoTicket)
        ahead = claim(arena, kCntNormTicket);
    }
    if (!pf)
      norm_row_n(a, epoch, t, two ? int(*nxt) : -1, smem, tid, last_layer);
    consumer_sync();
    if (pf) {
      mbar_wait(nin_bar_s, use2 & 1u);
      ++use2;
    } else {
      mbar_wait(nin_bar_s + 8, use & 1u);
      ++use;
    }
    norm_token_n(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s, pf ? kNormX2Off : kNormXOff,
                 pf ? kNormRes2Off : kNormResOff);
    pf = two;
    // tid 0 publishes the token behind norm_token_n's closing barrier (every thread's
    // row stores precede it). When the CTA already holds its next token (pre < N: N > kGrid), the
    // publication waits for that token, so the CTA's tokens follow each other without a release
    // stall between them; then one publication covers both (two stamps, + 2).
    if (tid == 0) {
      if (pre != kNoTicket && int(pre) < n) {
        dtok = t;
      } else {
        fence_proxy_async_global(); // the release follows the row stores across the barrier
        // ONE release fence (fence.acq_rel.gpu) then the stamp(s) and the count as relaxed strong
        // writes -- the release pattern of each (a fence followed by a strong write) -- rather than
        // st.release / red.release one behind the other, whose second fence would wait for the
        // first one's store: the count goes out right behind the rows' acknowledgement.
        fence_acq_rel_gpu();
        if (dtok >= 0)
          st_relaxed_gpu(Stamp::at(arena, norm_token_stamp(dtok)).word, epoch);
        st_relaxed_gpu(Stamp::at(arena, norm_token_stamp(t)).word, epoch);
        red_relaxed_gpu_add(cnt(arena, kCntNormDone), dtok >= 0 ? 2u : 1u);
        dtok = -1;
      }
    }
    consumer_sync();
  }
}

// Packed FP32 pairs (low word = first element): add.rn.f32x2 / mul.rn.f32x2 are two
// independent round-to-nearest FP32 operations (as owner_poll_sum_xn's add2).
__device__ __forceinline__ uint64_t f32x2_pack(float lo, float hi) {
  return uint64_t(__float_as_uint(lo)) | (uint64_t(__float_as_uint(hi)) << 32);
}
__device__ __forceinline__ uint64_t f32x2_add(uint64_t x, uint64_t y) {
  uint64_t d;
  asm("{ .reg .b64 a, b;\n mov.b64 a, %1;\n mov.b64 b, %2;\n add.rn.f32x2 a, a, b;\n mov.b64 %0, "
      "a; }"
      : "=l"(d)
      : "l"(x), "l"(y));
  return d;
}
constexpr uint32_t kRtPitch = uint32_t(kRouterK) * 2u + 16u;    // 3600
constexpr uint32_t kRtBufBytes = uint32_t(kTokTile) * kRtPitch; // 28800
static_assert((kRtPitch / 4u) % 32u == 4u && kRtPitch % 16u == 0u && kRtBufBytes % 16u == 0u &&
                  moe::kBigOff + 2u * kRtBufBytes <= moe::kBigOff + moe::kBigBytes,
              "two router staging buffers fit the big region, bank-spread token rows");
constexpr int kRouterFoldFloats = kConsumerWarps * kTokTile * kRouterTileExperts; // 1024 per buffer
static_assert(2u * uint32_t(kRouterFoldFloats) * 4u <= moe::kFoldBytes,
              "two router fold buffers fit");
// The router work split. Rank r computes the kRouterSplits K splits of its kRouterTiles / kWorld
// contiguous expert tiles (kRouterRankJobs (tile, split) pairs) for every token of the call and
// stores them into every rank's router plane. The call's token tiles are cut into router_chunks(N)
// balanced chunks (router_chunk), one job per (pair, chunk): as many chunks as keep the rank's jobs
// within one wave of the grid (kGrid / kRouterRankJobs), at most one per token tile. The split
// only places work: a token's partial logits are the same MMA chains and warp folds over its own
// n row whichever chunk, job or CTA computes them, so no token's result depends on N or on the
// other tokens.
static_assert(kRouterTiles % kWorld == 0 && kWorld % 2 == 0,
              "balanced expert tiles and peer pairs");
constexpr int kRouterRankJobs = (kRouterTiles / kWorld) * kRouterSplits;
__device__ __forceinline__ int router_chunks(int tokens) {
  return min(tokens / kTokTile, kGrid / kRouterRankJobs);
}
__device__ __forceinline__ void router_chunk(int tokens, int chunks, int c, int &t0, int &t1) {
  const int tiles = tokens / kTokTile, base = tiles / chunks, rem = tiles % chunks;
  t0 = (c * base + (c < rem ? c : rem)) * kTokTile;
  t1 = t0 + (base + (c < rem ? 1 : 0)) * kTokTile;
}
// The most token tiles of one router chunk at any token count up to the instance's kNMax
// (router_chunks / router_chunk's balanced split): the size of router_block's job-start sample
// batch (tid 0's registers: 3 at N = 256, at most 4 by the static_assert below). A larger chunk
// would still be correct (an unsampled tile is polled at its own tile); the bit masks of
// router_block hold 32 tiles.
constexpr int router_chunk_tiles_max() {
  int m = 1;
  for (int n = kTokTile; n <= m3batch::seg::ThisRange::kNMax; n += kTokTile) {
    const int tiles = n / kTokTile,
              ch = tiles < kGrid / kRouterRankJobs ? tiles : kGrid / kRouterRankJobs;
    const int t = (tiles + ch - 1) / ch;
    m = t > m ? t : m;
  }
  return m;
}
constexpr int kRouterChunkTilesMax = router_chunk_tiles_max();
static_assert(kRouterChunkTilesMax >= 1 && kRouterChunkTilesMax <= 4 &&
                  m3batch::seg::ThisRange::kNMax / kTokTile <= 32 * (kGrid / kRouterRankJobs),
              "a router chunk's tiles fit the job-start sample batch and the 32-bit tile masks");
// Router job j of rank r, handed over as r T + j (T = kRouterRankJobs x chunks jobs per rank):
// token chunk j / kRouterRankJobs and the rank's (expert tile, K split) pair j % kRouterRankJobs,
// so consecutive tickets serve one token chunk -- the order in which NORM's tickets release the
// router input tiles -- with all kRouterRankJobs (tile, split) pairs of the rank. The same decode
// in the producer lane (the job's router pages) and the consumers (router_block).
__device__ __forceinline__ void router_job_decode(uint32_t global_job, int chunks, int &tile,
                                                  int &split, int &chunk) {
  const int T = kRouterRankJobs * chunks;
  const int r = int(global_job) / T, j = int(global_job) - r * T;
  chunk = j / kRouterRankJobs;
  const int tj = r * kRouterRankJobs + j % kRouterRankJobs; // (tile, split) of the global order
  tile = tj / kRouterSplits;
  split = tj % kRouterSplits;
}
static_assert(kRouterRankJobs % kRouterSplits == 0, "a rank's jobs cover whole expert tiles");
__device__ __forceinline__ void router_block(const Args &a, uint8_t *arena, uint32_t epoch,
                                             uint32_t job, uint8_t *smem, int tid, int lane,
                                             int warp, const Ring &ring, uint32_t item0,
                                             uint32_t rt_bar_s, uint32_t &nrow_use, uint32_t sfa_s,
                                             uint32_t mma_s) {
  const int chunks = router_chunks(a.tokens);
  int tile, split, chunk;
  router_job_decode(job, chunks, tile, split, chunk);
  int t0, t1;
  router_chunk(a.tokens, chunks, chunk, t0, t1);
  // The job's input tiles (NORM's per-tile n-row release: word t0 / kTokTile + i of kCntNRows =
  // tile i of the chunk, ready[i], target kTokTile; a chunk holds 1 .. kRouterChunkTilesMax
  // tiles): tid 0, the issuer of every staging copy of the job, acquires each tile right before
  // its own copy -- the relaxed load that observed the word at its target, then fence.acquire.gpu,
  // then fence.proxy.async.global before the async-proxy bulk copy of the tile's rows
  // (stage_tile) -- so each tile is staged and computed as soon as NORM released it, without
  // waiting for the chunk's later tiles. A later tile is staged ahead (into its free buffer) only
  // when a sample already observed it released; otherwise tid 0 polls it right before its tile's
  // buffer wait. The other threads read the rows only from shared memory behind the staging
  // mbarrier.
  const int ntiles = (t1 - t0) / kTokTile;
  const uint32_t *const ready = cnt(arena, kCntNRows) + t0 / kTokTile;
  uint32_t staged = 0u; // tid 0: bit i = tile i's staging copy issued
  uint32_t seen = 0u;   // tid 0: bit i = a relaxed load of tile i's word observed kTokTile
  const uint32_t raw_s = smem_u32(smem);
  uint32_t page_s[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
    page_s[p] = ring.ring_s + slot * kRingSlotBytes;
  }
  // Stage token tile tt (the CTA's staged tile g = nrow_use + (tt - t0) / 8) into buffer g & 1.
  // Its previous occupant (tile g - 2) was read before the consumer barriers that end tile g - 2.
  // One bulk copy per tile (tid 0): the eight rows of split `split` are consecutive in the
  // split-major n rows at the staging pitch (kRtPitch == kNSplitPitch), written by NORM.
  const auto stage = [&](int tt) {
    if (tid == 0) {
      const uint32_t gi = nrow_use + uint32_t((tt - t0) / kTokTile), b = gi & 1u;
      mbar_arrive_expect_tx(rt_bar_s + 8u * b, kRtBufBytes);
      bulk_g2s(raw_s + moe::kBigOff + b * kRtBufBytes, arena + arena::n_split_off(split, tt),
               kRtBufBytes, rt_bar_s + 8u * b);
    }
  };
  static_assert(size_t(kRtPitch) == arena::kNSplitPitch && kRouterK * 4 == kH,
                "the split-major n rows are one bulk copy per token tile at the staging pitch");
  // tid 0 only. Tile i of the chunk, its word observed at the target (bit i of seen; the observing
  // relaxed load precedes this fence in tid 0's program order): the acquire, the proxy fence that
  // orders it before the async-proxy reads, then the tile's copy.
  const auto stage_tile = [&](int i) {
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    stage(t0 + i * kTokTile);
    staged |= 1u << i;
  };
  // tid 0 only: tile i's word polled until it reaches the target (unless already observed).
  const auto poll_tile = [&](int i) {
    if (((seen >> i) & 1u) == 0u) {
      while (ld_relaxed_gpu(ready + i) < uint32_t(kTokTile))
        __nanosleep(32);
      seen |= 1u << i;
    }
  };
  // The job start: one sample of every tile's word (independent loads, one round trip), then the
  // first tile (polled if its sample was short) and, if its sample already shows it released, the
  // second -- both staging buffers' previous occupants (the CTA's previous job's last two tiles, or
  // NORM's scratch) were read before the barriers that precede this job. A later tile i + 2 is
  // staged right behind tile i's post-MMA barrier (its buffer's previous occupant, tile i, was read
  // before it) when released by then, so a 28.8-KB L2 copy keeps up to two tiles of lead.
  if (tid == 0) {
    uint32_t smp[kRouterChunkTilesMax];
#pragma unroll
    for (int i = 0; i < kRouterChunkTilesMax; ++i)
      smp[i] = i < ntiles ? ld_relaxed_gpu(ready + i) : 0u;
#pragma unroll
    for (int i = 0; i < kRouterChunkTilesMax; ++i)
      if (smp[i] >= uint32_t(kTokTile))
        seen |= 1u << i;
    poll_tile(0);
    stage_tile(0);
    if (ntiles > 1 && ((seen >> 1) & 1u) != 0u)
      stage_tile(1);
  }
  // The A fragments of the four pages are the same for every token tile of the job: loaded once.
  uint4 af0[7], af1[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    af0[i] = router_a_frag(page_s[0], warp * 7 + i, lane);
    af1[i] = router_a_frag(page_s[1], warp * 7 + i, lane);
  }
  // Every warp's fragment loads are done: the four slots return to the producer.
  consumer_sync();
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint32_t slot = (item0 + uint32_t(p)) % uint32_t(kRingSlots);
    if (warp >= 4 && lane == 0)
      mbar_arrive(sfa_s + slot * 8u);
    if (tid == 0)
      mbar_arrive(mma_s + slot * 8u);
  }
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    const int ti = (tt - t0) / kTokTile; // tile index in the chunk
    const uint32_t gi = nrow_use + uint32_t(ti), buf = gi & 1u;
    // tid 0: this tile, if not staged ahead, polled and staged now (its buffer's previous
    // occupant, tile ti - 2, was read before tile ti - 2's post-MMA barrier); then fresh samples
    // of the next two unstaged tiles, issued here and compared only behind this tile's post-MMA
    // barrier (their round trip overlaps the tile's MMAs).
    uint32_t ahead[2] = {0u, 0u}; // tid 0: the samples of tiles ti + 1, ti + 2 (0: none)
    if (tid == 0) {
      if (((staged >> ti) & 1u) == 0u) {
        poll_tile(ti);
        stage_tile(ti);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int tn = ti + 1 + j;
        if (tn < ntiles && ((staged >> tn) & 1u) == 0u && ((seen >> tn) & 1u) == 0u)
          ahead[j] = ld_relaxed_gpu(ready + tn);
      }
    }
    __syncwarp(); // warp 0 reconverged before the ldmatrix.sync.aligned loads below
    mbar_wait(rt_bar_s + 8u * buf, (gi >> 1) & 1u);
    // B fragments: the eight tokens' BF16 pairs of the split's K range (token lane / 4, elements
    // k0 + 2 (lane & 3) .. + 1 and + 8: b0 / b1 of k16 step i), as ldmatrix 8x8 b16 tiles (rows =
    // the eight tokens at the staging pitch, 16 B of K each; the pitch's 4-bank spread keeps the
    // eight rows of a tile on distinct banks): one x4 load gives b0 / b1 of two k16 steps (lane l
    // addresses row l & 7 of tile l >> 3 = (step + (l >> 4), half (l >> 3) & 1)), the seventh step
    // an x2 load. The same words as the per-lane 32-bit loads: bitwise.
    uint32_t b0[2][7], b1[2][7];
    {
      const uint32_t xbuf = raw_s + moe::kBigOff + buf * kRtBufBytes +
                            uint32_t(lane & 7) * kRtPitch + uint32_t((lane >> 3) & 1) * 16u;
      const uint32_t step_hi = uint32_t(lane >> 4); // x4: the second step of the pair
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t k0 = uint32_t(p * kRouterPageK + warp * 7 * 16) * 2u; // byte offset, step 0
#pragma unroll
        for (int i = 0; i < 6; i += 2)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(b0[p][i]), "=r"(b1[p][i]), "=r"(b0[p][i + 1]), "=r"(b1[p][i + 1])
                       : "r"(xbuf + k0 + (uint32_t(i) + step_hi) * 32u));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0[p][6]), "=r"(b1[p][6])
                     : "r"(xbuf + k0 + 6u * 32u));
      }
    }
    float accp[2][4] = {};
    float accq[7][4] = {};
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      hmma_bf16(accp[i & 1], af0[i], b0[0][i], b1[0][i]);
      hmma_bf16(accq[i], af1[i], b0[1][i], b1[1][i]);
    }
    float acc[4];
    // The chain sums on accumulator register pairs (r = 0, 1 and 2, 3) as packed
    // add.rn.f32x2 / mul.rn.f32x2: per element the same round-to-nearest additions and product in
    // the same order as the scalar form (bitwise), half the instructions in the tile loop.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = 2 * h;
      const auto pk = [&](const float (&v)[4]) { return f32x2_pack(v[r], v[r + 1]); };
      const uint64_t page1 = f32x2_add(
          f32x2_add(f32x2_add(pk(accq[0]), pk(accq[1])), f32x2_add(pk(accq[2]), pk(accq[3]))),
          f32x2_add(f32x2_add(pk(accq[4]), pk(accq[5])), pk(accq[6])));
      const uint64_t v = f32x2_add(f32x2_add(pk(accp[0]), pk(accp[1])), page1);
      acc[r] = __uint_as_float(uint32_t(v));
      acc[r + 1] = __uint_as_float(uint32_t(v >> 32));
    }
    float *fold = reinterpret_cast<float *>(smem + kFoldOff) + buf * uint32_t(kRouterFoldFloats);
    router_store_partial(fold, warp, lane, acc);
    consumer_sync();
    // Every warp's B fragments of tile tt (ldmatrix from buffer gi & 1) precede the
    // barrier above, so tid 0 may refill that buffer with tile ti + 2 (staged tile gi + 2: the same
    // buffer, the barrier's next phase; tile gi's phase was waited by every thread before it); the
    // other buffer (tile ti + 1) was free since tile ti - 1's barrier. Each is staged here only if
    // observed released (seen, or this tile's sample); an unreleased one is polled at its own tile.
    if (tid == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int tn = ti + 1 + j;
        if (tn < ntiles && ((staged >> tn) & 1u) == 0u) {
          if (ahead[j] >= uint32_t(kTokTile))
            seen |= 1u << tn;
          if (((seen >> tn) & 1u) != 0u)
            stage_tile(tn);
        }
      }
    }
    if (tid < kTokTile * kRouterTileExperts) {
      const int k = tid >> 4, e = tid & 15;
      const float v = router_fold_partial(fold, k, e);
      // Adjacent lanes own adjacent expert logits for the same token. Both lanes form the
      // same aligned pair. Each publishes to its half of the ranks as a single tagged record.
      // A peer's plane has one bank and is written before this kernel's grid wait: these logits
      // need this call's n rows, which exist only after every rank's previous MoE call produced
      // its output, so on every rank that call has started and, by the launch order
      // (ia_m3_abi.h) with pool >= kPoolMin, the slot's previous call has completed and read its
      // plane; ROUTE accepts only records tagged with this call's epoch.
      const uint32_t mine = __float_as_uint(v);
      const uint32_t mate = __shfl_xor_sync(0xffffffffu, mine, 1);
      const int odd = e & 1;
      const uint32_t low = odd ? mate : mine, high = odd ? mine : mate;
      const size_t off = arena::router_part_off(split, tt + k) +
                         size_t(tile * kRouterTileExperts + e - odd) * sizeof(uint64_t);
#pragma unroll 1
      for (int peer_pair = 0; peer_pair < kWorld / 2; ++peer_pair) {
        const int peer = (a.rank + 2 * peer_pair + odd) % kWorld;
        st_rec(a.peers[peer] + off, low, epoch, high, epoch);
      }
    }
  }
  nrow_use += uint32_t((t1 - t0) / kTokTile);
}

// ---- ROUTE task: the top-4 of tokens t0 .. t0 + NT - 1 from their four split records -----------
// The ROUTE task on the N-token planes; the route record {ids01, ids23, w0, epoch} {w1, w2, w3,
// epoch} and route_ids[t]. NT = 2 (N > kGrid: ROUTE tickets of two tokens, one wave): every thread
// loads and polls both tokens' records together, the per-warp candidates of token k go to their own
// smem arrays (+ k kRouteTokP / kRouteTokK), and warp k runs token k's final selection; per token
// the same arithmetic and order as NT = 1: bitwise.
// After a token's route record, its final warp claims the L2 prefetch of K pages (pages 1, 4, ..,
// the early hint's page pattern below) of all eight slabs of the token's selection j (claimed by
// lane j) when that expert's id is in [kEhX, kPfExp): kEhExperts .. kRoutePfExperts - 1 with
// kRoutePfPages pages for NT = 2, kEhExperts1 .. kRoutePfExperts1 - 1 with kRoutePfPages1 pages for
// NT = 1; the eight consumer warps then issue the claimed experts' pages as 128-B L2 prefetch lines
// at the end of the task. GU tickets run in expert order, so those experts' units form the GU
// phase's next waves; the early hint's experts are skipped. Layer weights, never written in a call;
// their copies after TABLE then read L2 for those pages. A hint only: no write, acquire or data
// dependency on the hinted bytes (the claimed list passes through smem behind a consumer barrier).
// With no PACK phase the GU phase starts right behind the TABLE, so the hint covers the first
// waves.
constexpr int kRoutePfExperts = 64;                             // hinted experts (NT = 2)
constexpr int kCntHintClaim = m3moe::arena::kReservedLine0 + 1; // reserved lines 97, 98
constexpr int kHintClaimLines = 2;
constexpr int kRoutePfPages = 5; // K pages per hinted expert (NT = 2)
// With one token per ROUTE task (NT = 1, i.e. N <= kGrid: B 17, 18) fewer of the low
// experts are selected per call, so the first GU wave's ~kGrid routed units reach higher expert
// ids: the hint covers the experts below kRoutePfExperts1, kRoutePfPages1 K pages each. The two
// constant pairs switch with the ROUTE task form (NT = 1 for N <= kGrid, NT = 2 above: the task
// shape the hint is issued from), a function of N only. A hint only: outputs are bitwise the same
// for any constants.
constexpr int kRoutePfExperts1 = 60; // hinted experts (NT = 1)
constexpr int kRoutePfPages1 = 7;    // K pages per hinted expert (NT = 1)
static_assert((size_t(kRoutePfPages1) * kGuTcSlabs * kGuPage4Bytes) % 16u == 0u &&
                  kRoutePfPages1 <= kGuTcPages,
              "the prefetched pages' rows are whole 16-B multiples, within the expert");
static_assert(kRoutePfExperts <= kHintClaimLines * int(m3moe::arena::kCounterLine / 4) &&
                  kRoutePfExperts1 <= kHintClaimLines * int(m3moe::arena::kCounterLine / 4) &&
                  kCntHintClaim + kHintClaimLines <= m3moe::arena::kReservedLine0 + 32,
              "one claim word per hinted expert in the reserved lines 97, 98");
static_assert((size_t(kRoutePfPages) * kGuTcSlabs * kGuPage4Bytes) % 16u == 0u &&
                  kRoutePfPages <= kGuTcPages,
              "the prefetched pages' rows are whole 16-B multiples, within the expert");
constexpr uint32_t kRouteTokP = uint32_t(kExperts) * 4u; // p_sm of token k at kBigOff + k 1536
constexpr uint32_t kRouteTokK = 2u * uint32_t(kWarpRouteCandidates) * 4u; // key / candidate arrays
constexpr uint32_t kRouteHintOff = kWarpRouteIdOff + 2u * kRouteTokK;     // [NT][4] claimed experts
static_assert(2u * kRouteTokP <= kRouteKeyOff && kWarpRouteIdOff + kRouteTokK + 128u <= kBigBytes &&
                  kRouteHintOff + 32u <= kBigBytes,
              "two tokens' ROUTE arrays fit the big region");
// tid 0 (warp 0's lane 0) claims the CTA's next ROUTE ticket right behind its token's route record
// store and writes it to *next_word before the task's closing barrier (the caller's loop reads it
// behind that barrier): the re-claim's round trip overlaps the L2 hints and the barrier instead of
// following them. The early first-wave L2 hint ("the early hint", early_wave_hint, constants kEh*):
// the producer warpgroup's trigger warp (warp 10, idle once lane 0 made the entry's grid wait and
// launch trigger) hints K pages kEhPage0 + kEhPageStride j, j < kEhPages (all eight slabs; the page
// pattern below; the same pages at every N) of the experts below kEhExperts (N > kGrid) or
// kEhExperts1 (N <= kGrid) -- the first GU wave when they are selected (GU tickets run in expert
// order) -- while NORM / ROUTER leave HBM mostly idle. The range is cut K-page-major into pieces of
// 1 / kEhRowParts of a (K page, expert) row; CTA c takes pieces c, c + kGrid, .., so the grid's
// first pass covers the lower K pages of all the experts first (a unit streams its K pages in
// order). Pacing (an event, no timed delay) and issue path: early_wave_hint below. Layer weights of
// this call (never written in a call): no acquire, write or data dependency; unselected experts'
// bytes are wasted bandwidth. The page pattern: K pages kEhPage0 + kEhPageStride j, j < kEhPages
// (1, 4, .., 22): a first-wave GU unit (its 28 K pages in order) takes two HBM pages per L2 page,
// so its ring keeps HBM copies in flight from its first item (with pages 0 .. 11 hinted, all
// first-wave CTAs would first drain L2 while HBM idles). kEhPages x kEhExperts1 = 216 page rows at
// N <= kGrid, kEhPages x kEhExperts = 352 above. The early hint's experts are 0 .. 43 for N >
// kGrid, 0 .. 26 for N <= kGrid (the ROUTE task shape's switch: at N <= kGrid fewer of the low
// experts are selected per call).
constexpr int kEhExperts = 44, kEhExperts1 = 27;
constexpr int kEhPage0 = 1, kEhPageStride = 3, kEhPages = 8;
constexpr uint32_t kEhRowParts = 12; // pieces per (K page, expert) row: 15360 B (120 lines) each
static_assert(kEhPage0 + kEhPageStride * (kEhPages - 1) < kGuTcPages &&
                  kEhPages * kEhExperts1 == 216 && kEhExperts1 < kEhExperts,
              "hinted pages exist; 216 / 352 page rows (N <= / > kGrid)");
// The early hint's boost barrier (count 1, parity 0, one phase per call; NVFP4 only).
__device__ __forceinline__ uint32_t eh_boost_bar() {
  __shared__ __align__(8) uint64_t gb_eh_boost_bar;
  return smem_u32(&gb_eh_boost_bar);
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(r)
               : "r"(bar), "r"(parity)
               : "memory");
  return r != 0u;
}
constexpr int kEhBoostWindow = 8; // pieces in flight once the boost barrier completed
__device__ __forceinline__ void early_wave_hint(const Args &a, int cta, int lane,
                                                uint32_t boost_bar) {
  // Warp 10's 32 lanes (behind lane 0's grid wait / trigger and a __syncwarp) issue
  // each piece as 128-B prefetch.global.L2 lines (the LSU path: the SM's TMA unit, which carries
  // the router page and n-row staging copies, sees no hint and no probe); lane 0 probes the piece's
  // last word with an L2-coherent load and, before piece i + 1, stores piece i's probe value to its
  // sink word (the store waits for that load: piece i's last line landed), __syncwarp holding the
  // other lanes behind it: one piece per CTA in flight, no timed delay. Liveness: every CTA
  // runs its whole static slice (cta = blockIdx.x; 17 or 18 pieces at N <= kGrid, 28 or 29 above)
  // whatever its entry time; the CTA's exit -- so the grid's end and the PDL successor's
  // griddepcontrol.wait -- follows warp 10's last piece (far inside its layer work), and a late CTA
  // hints late (its lines may land after the hinted experts' units: wasted default-priority L2
  // lines, never a correctness matter).
  __shared__ uint32_t gb_eh_sink; // lane 0's probe values (never read)
  constexpr size_t kPageRow = size_t(kGuTcSlabs) * kGuPage4Bytes; // one K page of all slabs
  // The range in K-page-major pieces: piece g = (hinted page j, expert e, part q) with g = (j
  // kEhExperts + e) kEhRowParts + q (K page kp = kEhPage0 + kEhPageStride j), kEhRowParts pieces
  // of kPageRow / kEhRowParts bytes per (kp, e) row; the CTA's i-th piece is g = i kGrid + cta, so
  // round i of every CTA covers pieces [i kGrid, (i + 1) kGrid): the lower K pages of all the
  // experts first (a unit streams its K pages in order).
  constexpr uint32_t kPiece = uint32_t(kPageRow / kEhRowParts);
  const uint32_t ehx = a.tokens > kGrid ? uint32_t(kEhExperts) : uint32_t(kEhExperts1); // by N
  const uint32_t pieces = uint32_t(kEhPages) * ehx * kEhRowParts;
  static_assert(kPageRow % kEhRowParts == 0u && kPiece % 128u == 0u, "whole 128-B lines per piece");
  const uint32_t sink = smem_u32(&gb_eh_sink);
  // Piece g's lines, then lane 0's probe load of its last word into pv.
  const auto issue = [&](uint32_t g, uint32_t &pv) {
    const uint32_t row = g / uint32_t(kEhRowParts), q = g - row * uint32_t(kEhRowParts);
    const uint32_t kp = uint32_t(kEhPage0) + uint32_t(kEhPageStride) * (row / ehx),
                   e = row - (row / ehx) * ehx;
    const uint8_t *src =
        a.gu_pages + size_t(e) * kGuExpert4Bytes + size_t(kp) * kPageRow + size_t(q) * kPiece;
#pragma unroll 1
    for (uint32_t o = uint32_t(lane) * 128u; o < kPiece; o += 32u * 128u)
      prefetch_l2_line(src + o);
    if (lane == 0)
      pv = ld_cg_u32(src + (kPiece - 4u));
  };
  // Lane 0 consumes the probe of the previous piece (the store waits for its load), the other lanes
  // wait at __syncwarp: one piece per CTA in flight.
  const auto wait = [&](uint32_t pv) {
    if (lane == 0)
      st_shared_sink(sink, pv);
    __syncwarp();
  };
  // One piece per CTA in flight: piece i waits for piece i - 1's probe; once the boost barrier
  // completed, piece i waits for piece i - kEhBoostWindow's probe.
  uint32_t pa[kEhBoostWindow] = {}; // lane 0: the probes of pieces i - 1, .., i - kEhBoostWindow
#pragma unroll 1
  for (uint32_t g = uint32_t(cta), i = 0; g < pieces; g += uint32_t(kGrid), ++i) {
    if (i >= 1u)
      wait(lane == 0 && mbar_test(boost_bar, 0u) ? pa[kEhBoostWindow - 1] : pa[0]);
    uint32_t pv = 0u;
    issue(g, pv);
#pragma unroll
    for (int w = kEhBoostWindow - 1; w > 0; --w)
      pa[w] = pa[w - 1];
    pa[0] = pv;
  }
}
template <int NT>
__device__ __forceinline__ void route_task(const Args &a, uint8_t *arena, uint32_t epoch, int t0,
                                           uint8_t *smem, int tid, int lane, int warp,
                                           uint32_t *next_word) {
  const int e0 = 2 * tid;
  const bool live = tid < kExperts / 2;
  float bv[2] = {0.f, 0.f};
  if (live) {
    bv[0] = a.bias[e0];
    bv[1] = a.bias[e0 + 1];
  }
  float logits[NT][2];
#pragma unroll
  for (int k = 0; k < NT; ++k)
    logits[k][0] = logits[k][1] = 0.f;
  if (live) {
    constexpr size_t kPlane = size_t(kExperts); // the token's four split planes follow each other
    static_assert(m3moe::arena::router_part_off(1, 0) - m3moe::arena::router_part_off(0, 0) ==
                      kPlane * 8,
                  "split planes of one token");
    const uint64_t *part[NT];
    uint64_t records[NT][2][4];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
      part[k] = reinterpret_cast<const uint64_t *>(arena + arena::router_part_off(0, t0 + k)) + e0;
#pragma unroll
      for (int split = 0; split < 4; ++split)
        ld_rec(part[k] + split * kPlane, records[k][0][split], records[k][1][split]);
    }
    bool missing;
    do {
      missing = false;
#pragma unroll
      for (int k = 0; k < NT; ++k)
#pragma unroll
        for (int split = 0; split < 4; ++split)
          if (uint32_t(records[k][0][split] >> 32) != epoch ||
              uint32_t(records[k][1][split] >> 32) != epoch) {
            ld_rec(part[k] + split * kPlane, records[k][0][split], records[k][1][split]);
            missing = true;
          }
    } while (missing);
    // All split pairs have supplied both tagged FP32 fields. One acquire covers this lane's
    // system-scope polls before it consumes the set of records.
    asm volatile("fence.acquire.sys;" ::: "memory");
#pragma unroll
    for (int k = 0; k < NT; ++k)
#pragma unroll
      for (int it = 0; it < 2; ++it)
        logits[k][it] = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(uint32_t(records[k][it][0])),
                                                      __uint_as_float(uint32_t(records[k][it][1]))),
                                            __uint_as_float(uint32_t(records[k][it][2]))),
                                  __uint_as_float(uint32_t(records[k][it][3])));
  }
#pragma unroll
  for (int k = 0; k < NT; ++k) {
    float *p_sm = reinterpret_cast<float *>(smem + kBigOff + uint32_t(k) * kRouteTokP);
    uint32_t *key_sm =
        reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteKeyOff + uint32_t(k) * kRouteTokK);
    uint32_t *candidate_sm =
        reinterpret_cast<uint32_t *>(smem + kBigOff + kWarpRouteIdOff + uint32_t(k) * kRouteTokK);
    uint32_t local_key[2] = {0u, 0u};
    if (live) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const float p = sigmoid_f32(logits[k][it]);
        p_sm[e0 + it] = p;
        local_key[it] = mono_key(__fadd_rn(p, bv[it]));
      }
    }
    const bool second0 = local_key[1] > local_key[0];
    uint32_t hi_key = second0 ? local_key[1] : local_key[0],
             lo_key = second0 ? local_key[0] : local_key[1];
    uint32_t hi_id = uint32_t(e0 + (second0 ? 1 : 0)), lo_id = uint32_t(e0 + (second0 ? 0 : 1));
#pragma unroll
    for (int kk = 0; kk < kTopExperts; ++kk) {
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, hi_key);
      const uint32_t winner = __reduce_min_sync(0xffffffffu, hi_key == wmax ? hi_id : 0xffffffffu);
      if (lane == kk) {
        key_sm[warp * kTopExperts + kk] = wmax;
        candidate_sm[warp * kTopExperts + kk] = winner;
      }
      if (winner == hi_id) {
        hi_key = lo_key;
        hi_id = lo_id;
        lo_key = 0u;
      }
    }
  }
  consumer_sync();
  if (warp < NT) {
    const int t = t0 + warp;
    const float *p_sm =
        reinterpret_cast<const float *>(smem + kBigOff + uint32_t(warp) * kRouteTokP);
    const uint32_t *key_sm = reinterpret_cast<const uint32_t *>(smem + kBigOff + kRouteKeyOff +
                                                                uint32_t(warp) * kRouteTokK);
    const uint32_t *candidate_sm = reinterpret_cast<const uint32_t *>(
        smem + kBigOff + kWarpRouteIdOff + uint32_t(warp) * kRouteTokK);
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
    uint32_t next = kNoTicket; // tid 0: the re-claimed ROUTE ticket
    if (lane == 0) {
      uint8_t *rec = arena + arena::route_off(t);
      st_rec(rec + 16, __float_as_uint(w1), __float_as_uint(w2), __float_as_uint(w3), epoch);
      st_rec(rec, uint32_t(ids[0]) | (uint32_t(ids[1]) << 16),
             uint32_t(ids[2]) | (uint32_t(ids[3]) << 16), __float_as_uint(w0), epoch);
      if (warp == 0)
        next = claim(arena, kCntRouteTicket);
      if (a.route_ids != nullptr) {
#pragma unroll
        for (int k = 0; k < kTopExperts; ++k)
          a.route_ids[t * kTopExperts + k] = ids[k];
      }
    }
    // The early L2 prefetch of the GU phase's first wave (see above): lane j claims selection j.
    const int e = lane == 0 ? ids[0] : (lane == 1 ? ids[1] : (lane == 2 ? ids[2] : ids[3]));
    constexpr int kPfExp = NT == 1 ? kRoutePfExperts1 : kRoutePfExperts;
    constexpr int kEhX = NT == 1 ? kEhExperts1 : kEhExperts; // NT == 1 iff N <= kGrid
    constexpr int kPfPg = NT == 1 ? kRoutePfPages1 : kRoutePfPages;
    // The experts below kEhExperts are the early hint's (hinted during NORM / ROUTER), so they
    // are skipped here (no claim); a selected expert kEhExperts .. kPfExp - 1 gets K pages 1, 4,
    // .. (every third, kPfPg of them), so its units keep two HBM pages per L2 page. Issued once
    // per call, by the first ROUTE task selecting the expert (atomic claim word on reserved
    // counter lines 97 / 98, zeroed by the call's last CTA).
    const bool claimed = lane < kTopExperts && e >= kEhX && e < kPfExp &&
                         atomicAdd(cnt(arena, kCntHintClaim) + e, 1u) == 0u;
    // The claimed ranges as 128-B prefetch.global.L2 lines (LSU path, default L2 priority: the
    // SM's TMA unit, next carrying the CTA's first GU copies, sees none), issued by all eight
    // consumer warps below, the claims passed through kRouteHintOff.
    static_assert(3 * kPfPg - 2 < kGuTcPages && kEhX < kPfExp,
                  "every third K page exists; the claimed experts follow the early-hint ones");
    if (lane < kTopExperts)
      reinterpret_cast<uint32_t *>(smem + kBigOff + kRouteHintOff)[warp * kTopExperts + lane] =
          claimed ? uint32_t(e) : 0xffffffffu;
    if (tid == 0)
      *next_word = next; // every thread read the current ticket before the barrier above
  }
  // The claimed experts' lines on all eight consumer warps (the list: written before
  // this barrier, read behind it, rewritten behind the closing barrier).
  consumer_sync();
  constexpr int kPfPg = NT == 1 ? kRoutePfPages1 : kRoutePfPages;
  constexpr uint32_t kPageRow = uint32_t(kGuTcSlabs) * kGuPage4Bytes; // one K page, all slabs
  static_assert(kPageRow % 128u == 0u, "whole lines");
#pragma unroll 1
  for (int k = 0; k < NT * kTopExperts; ++k) {
    const uint32_t ej = reinterpret_cast<const uint32_t *>(smem + kBigOff + kRouteHintOff)[k];
#pragma unroll 1
    for (int p = 0; ej != 0xffffffffu && p < kPfPg; ++p) { // pages 1, 4, .. (every third)
      const uint8_t *row = a.gu_pages + size_t(ej) * kGuExpert4Bytes + size_t(3 * p + 1) * kPageRow;
#pragma unroll 1
      for (uint32_t off = 128u * uint32_t(tid); off < kPageRow; off += 128u * kConsumerThreads)
        prefetch_l2_line(row + off);
    }
  }
  consumer_sync();
}
// ---- TABLE: the expert -> (token, selection) lists, groups and packed-row offsets --------------
// Built by every CTA from the N tokens' route records (polled on their epoch tags): entry i = 4 t +
// s (token t, selection s); eoff[e] (list offsets), list[eoff[e] + j] = i in increasing i; groups
// of kGroupCap tokens: gbase[e] = first group id of e (gbase[kExperts] = G); the sb bytes hold the
// group -> expert map as u16 words (group_expert). Built from per-expert token bitmasks rather than
// a counting sort (count / ent / pos arrays, segment counts by match_any, a cursor fill): bit t &
// 31 of mask word [e][t >> 5] = token t selected e (a token's four ids are distinct: ROUTE's top-4
// of distinct experts). Expert e's count is the popcount of its words and the list position of
// entry 4 t + s with expert e is the number of tokens t' < t that selected e: the entries of e in
// increasing i, the counting sort's stable order -- the same list, offsets and bases (bitwise). The
// masks (kExperts x kTabMaskWords words) occupy the ring bytes, idle from the router's last
// fragment loads to the table barrier; table_mask_zero clears them ahead of the barrier in front of
// build_table. One token per thread (N <= kConsumerThreads): its ids stay in registers from the
// polls to the fill.
constexpr int kTabMaskWords = 8;
constexpr uint32_t kTabMaskBytes = uint32_t(kExperts) * uint32_t(kTabMaskWords) * 4u; // 12288
static_assert(
    m3batch::seg::ThisRange::kNMax <= 32 * kTabMaskWords &&
        m3batch::seg::ThisRange::kNMax <= kConsumerThreads && kTabMaskBytes <= m3moe::kRingBytes &&
        (moe::kRingOff % 16u) == 0u,
    "one token per consumer thread, one mask bit per token, the masks fit the ring bytes");
__device__ __forceinline__ void table_mask_zero(uint8_t *smem, int tid) {
  uint4 *m = reinterpret_cast<uint4 *>(smem + moe::kRingOff);
  for (int i = tid; i < int(kTabMaskBytes / 16u); i += kConsumerThreads)
    m[i] = make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ uint32_t tab_popc8(const uint32_t *mask, int e) {
  const uint4 *m = reinterpret_cast<const uint4 *>(mask + e * kTabMaskWords);
  const uint4 x = m[0], y = m[1];
  return uint32_t(__popc(x.x) + __popc(x.y) + __popc(x.z) + __popc(x.w) + __popc(y.x) +
                  __popc(y.y) + __popc(y.z) + __popc(y.w));
}
__device__ __forceinline__ void build_table(const Args &a, uint8_t *arena, uint32_t epoch,
                                            uint8_t *smem, int tid, int lane, int warp) {
  uint32_t *eoff = reinterpret_cast<uint32_t *>(smem + kTabEoffOff);
  uint32_t *gbase = reinterpret_cast<uint32_t *>(smem + kTabGbaseOff);
  uint32_t *sb = reinterpret_cast<uint32_t *>(smem + kTabSbOff);
  uint16_t *list = reinterpret_cast<uint16_t *>(smem + kTabListOff);
  uint32_t *mask = reinterpret_cast<uint32_t *>(smem + moe::kRingOff);
  const int n = a.tokens, t = tid;
  int ids[kTopExperts] = {0, 0, 0, 0};
  if (t < n) {
    // The token's first route record (ids), polled on its tag (written by the token's ROUTE task in
    // this call).
    uint32_t a0, a1, a2;
    wait_rec(arena + arena::route_off(t), epoch, a0, a1, a2);
    ids[0] = int(a0 & 0xffffu);
    ids[1] = int(a0 >> 16);
    ids[2] = int(a1 & 0xffffu);
    ids[3] = int(a1 >> 16);
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s)
      atomicOr(mask + ids[s] * kTabMaskWords + (t >> 5), 1u << (t & 31));
  }
  consumer_sync();
  // Prefix sums over the 384 experts on four warps (three consecutive experts per thread): list
  // offsets, group ids, packed sub-blocks. Each thread's three-expert sums are scanned inside its
  // warp and the warp totals (kTabMiscOff, [warp][3]) added after a barrier; the sums are integers,
  // so every offset equals the sequential scan's.
  constexpr int kScanPer = 3, kScanThreads = kExperts / kScanPer; // 128
  static_assert(kScanThreads * kScanPer == kExperts && kScanThreads % 32 == 0 &&
                    kScanThreads <= kConsumerThreads && 3 * (kScanThreads / 32) * 4 <= 128,
                "the expert scan: whole warps, the warp totals fit kTabMisc");
  uint32_t *wtot = reinterpret_cast<uint32_t *>(smem + kTabMiscOff);
  uint32_t cc[kScanPer];
  uint32_t cl = 0, gl = 0, sl = 0, cp = 0, gp = 0, sp = 0;
  if (tid < kScanThreads) {
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const uint32_t c = tab_popc8(mask, kScanPer * tid + i);
      cc[i] = c;
      cl += c;
      gl += (c + kGroupCap - 1) / kGroupCap;
      sl += (c + 7u) / 8u;
    }
    cp = cl;
    gp = gl;
    sp = sl;
#pragma unroll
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
  // The scan's second half on the same threads: the warp totals of the lower warps, then per expert
  // its list offset, first group id and group -> expert words (the sub-block sum only feeds the
  // bound check below).
  if (tid < kScanThreads) {
    uint32_t cr = cp - cl, gr = gp - gl, sr = sp - sl;
#pragma unroll 1
    for (int w = 0; w < warp; ++w) {
      cr += wtot[3 * w + 0];
      gr += wtot[3 * w + 1];
      sr += wtot[3 * w + 2];
    }
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const int e = kScanPer * tid + i;
      const uint32_t c = cc[i];
      eoff[e] = cr;
      gbase[e] = gr;
      // The expert's groups in the group -> expert map (the sb bytes; group ids stay
      // below kDnImgGroupsCap or the trap below fires before any reader).
      uint16_t *gexp = reinterpret_cast<uint16_t *>(smem + kTabSbOff);
      const uint32_t ng = (c + kGroupCap - 1) / kGroupCap;
      for (uint32_t q = 0; q < ng && gr + q < uint32_t(arena::kDnImgGroupsCap); ++q)
        gexp[gr + q] = uint16_t(e);
      cr += c;
      gr += (c + kGroupCap - 1) / kGroupCap;
      sr += (c + 7u) / 8u;
    }
    if (tid == kScanThreads - 1) {
      eoff[kExperts] = cr;
      gbase[kExperts] = gr;
      // The per-call group words, the Down B images and the packed-row offsets are laid out for the
      // routing bounds of the token capacity (moe_m3_abi.h: sum_e ceil(n_e / 32) <=
      // kDnImgGroupsCap, sum_e ceil(n_e / 8) <= packed_subblocks_cap(kTokCap)).
      if (gr > uint32_t(arena::kDnImgGroupsCap) ||
          sr > uint32_t(arena::packed_subblocks_cap(kTokCap)))
        __trap();
    }
  }
  consumer_sync();
  // The fill: entry 4 t + s at eoff[e] + (tokens below t in e's mask).
  if (t < n) {
    const int w = t >> 5;
    const uint32_t lt = (1u << (t & 31)) - 1u;
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      const uint4 *m = reinterpret_cast<const uint4 *>(mask + ids[s] * kTabMaskWords);
      const uint4 x = m[0], y = m[1];
      const uint32_t wd[kTabMaskWords] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
      uint32_t p = 0u;
#pragma unroll
      for (int k = 0; k < kTabMaskWords; ++k)
        p += uint32_t(__popc(k < w ? wd[k] : (k == w ? (wd[k] & lt) : 0u)));
      list[eoff[ids[s]] + p] = uint16_t(kTopExperts * t + s);
    }
  }
  // The masks' ring bytes are refilled by the producer's bulk copies (async proxy) right behind the
  // table barrier: every writer fences its generic stores before the barrier.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// Group q of expert e: its token count and padded width (a multiple of 8), its packed block
// (byte offset into arena::kPacked; read by no NVFP4 path: the B gather reads the xq4 rows) and the
// list range.
struct Group {
  int e, q, n, npad;
  uint32_t list0;
  size_t packed;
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
  // The packed block is read by no NVFP4 path (the B gather reads the xq4 rows) and the sb array's
  // bytes hold the group -> expert map (group_expert): the field is the region's base.
  g.packed = arena::kPacked;
  return g;
}
// The expert of global group id gid (binary search over gbase) and its index within the expert.
// The group -> expert map (u16 [G] in the sb array's bytes, written by
// build_table<true>'s scan threads: entry gbase[e] + q = e for every group q of expert e), so the
// producer's ticket decode reads two words instead of a nine-step dependent binary search over
// gbase (the same e and q).
static_assert(
    (kExperts + 1) * 4 / 2 >= arena::kDnImgGroupsCap,
    "the group -> expert map (u16, at most kDnImgGroupsCap groups: build_table traps past it) "
    "fits the sb array's bytes");
__device__ __forceinline__ int group_expert(const uint8_t *smem, int gid, int &q) {
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  const int e = int(reinterpret_cast<const uint16_t *>(smem + kTabSbOff)[gid]);
  q = gid - int(gbase[e]);
  return e;
}
// Group g travelling in a task slot (TaskSlot x0 / x1, see task_aux): list0 | n << 16 and the
// packed sub-block index; group_unpack rebuilds group_of's fields from them and (e, q).
static_assert(kGroupsCap <= 0x10000 && kGroupCap < 0x10000, "list0 and n fit 16 bits each");
__device__ __forceinline__ uint32_t group_x0(const Group &g) {
  return g.list0 | (uint32_t(g.n) << 16);
}
__device__ __forceinline__ uint32_t group_x1(const Group &g) {
  return uint32_t((g.packed - arena::kPacked) / (size_t(8) * kPackRowBytes));
}
__device__ __forceinline__ Group group_unpack(int e, int q, uint32_t x0, uint32_t x1) {
  Group g;
  g.e = e;
  g.q = q;
  g.n = int(x0 >> 16);
  g.npad = (g.n + 7) & ~7;
  g.list0 = x0 & 0xffffu;
  g.packed = arena::kPacked + size_t(x1) * 8u * kPackRowBytes;
  return g;
}

// (No PACK task: a row's B codes and SFB of K page kp are bytes 128 kp .. + 127 and
// kXq4ScaleOff + 16 kp .. + 15 of its xq4 row, gathered per page by gx_loop.)
static_assert(kGuTcPages * 144 == kH / 2 + kG16 && kH / 32 == 8 * kGuTcPages &&
                  kG16 / 16 == kGuTcPages,
              "28 pages of 144 B per row: 128 B of codes and 16 B of scales per K page");
// ---- GU unit: (expert e, slab s, group q) on NVFP4 pages, N = the group's padded width --------
// A = the slab's 28 K256 pages (ring items, the token-parallel layer's page format), B = the
// group's rows of K page kp in the layout [c 2][grp 4][npad][16 B] (with the page's SFB block
// behind its codes: npad x 144 B per page, gathered from the tokens' xq4 rows by warps 9 and 11 on
// the slot's gx-full barrier into a six-slot B ring at kBigOff, gx_loop): K64 group grp of the page
// is the descriptor start + grp npad 16 with LBO 64 npad (the two K32 planes), SBO 128, and the
// same planes read from the start with N = 4 npad are the "stacked" B whose row grp npad + j is
// token j's K64 group grp. Scale factors: SFA per page (the page's scale panels, behind gsfull),
// SFB per page as well: the page's npad x 16-B SFB block (gathered behind the page's codes) lands
// in the B slot at + npad 128 (gx-full) and warps 4..7 (after gsfull and gx-full) store it with the
// SFA into the slot's SFB bank: columns + 0 .. + 7 the four K64 words of lane = token at two-column
// spacing (odd columns zero; the main MMAs), columns + 8 .. + 11 the stacked SFB (column c, lane l
// = N row 32 c + l = grp npad + j: token j's word of group grp, zero beyond 4 npad or for padding
// tokens). Per page five MMAs: K64 group g of tile 0 (rows 0..127) into acc (N = npad columns at
// kGuAccCol), and one remainder MMA of N = 4 npad: A = the remainder tile (rows 128..159 of the
// four groups stacked, virtual row 32 g' + r = page row 128 + r at group g'), B = the stacked rows,
// so that column block g (columns kGuRemCol + g npad .. + npad - 1) holds the right partial of
// group g in rows 32 g .. 32 g + 31 (discarded products elsewhere): the same
// one-FP32-partial-per-group remainder arithmetic as the token-parallel layer, the epilogue adds
// the four partials in group order. TMEM: acc [0, 32), rem [32, 32 + 4 npad), SFA banks [160, 352)
// (6 x 32), SFB banks [352, 448) (6 x 16), one bank per slot of the six-slot ring; [448, 512)
// unused by the GU.
constexpr uint32_t kGuAccCol = 0;
constexpr uint32_t kGuRemCol = kGroupCap;                                        // 32 + npad g
constexpr uint32_t kGuSfaCol = kGroupCap * 5;                                    // 160
constexpr uint32_t kGuSfbCol = kGuSfaCol + uint32_t(kR5Slots) * moe::kTcSfaBank; // 352
constexpr uint32_t kGuSfbBank = 16u;                          // columns per ring slot
constexpr uint32_t kGuRemSfbOff = 2u * uint32_t(kGuTcGroups); // 8: the stacked SFB columns
constexpr uint32_t kBRingOff = moe::kBigOff;                  // kR5Slots x 4.5 KB B slots
constexpr uint32_t kBSlotBytes = uint32_t(kGroupCap) * 144u;  // npad x 144 B (codes + SFB)
constexpr uint32_t kGuFoldOff =
    moe::kBigOff + uint32_t(kR5Slots) * kBSlotBytes; // [256 rows][npad + 1] f32
// Fold row pitch npad + 1 (odd): the drain's lanes (one row each) and the SwiGLU's tokens hit
// distinct banks (with a pitch of npad, a multiple of 8, the drain stores conflict up to 32-way).
__device__ __forceinline__ int gu_fold_pitch(int npad) { return npad + 1; }
static_assert(kGuSfbCol + uint32_t(kR5Slots) * kGuSfbBank <= moe::kTcCols &&
                  kGuRemSfbOff + 4u <= kGuSfbBank && kGuRemCol + 4u * kGroupCap <= kGuSfaCol &&
                  (kGuSfbCol + kGuRemSfbOff) % 4u == 0u && kGuSfbBank % 4u == 0u,
              "GU TMEM: acc, the stacked remainder, SFA banks, SFB banks (stacked SFB 4-aligned)");
// With six B slots the fold rows of an npad-32 unit end 384 B into the fold region
// (moe::kFoldOff): its users in the NVFP4 GU phase -- the shared GU units' fold / scale buffers --
// run only while no routed unit's fold rows are live (a pending unit's fold is deferred past a
// shared unit into the next routed unit, whose warps 1..3 read the rows before that unit's closing
// barrier), and the Down image buffers that overlap the rows are filled only behind the GU phase
// end (gudone; a carried epilogue's rows, npad <= 16, end below them).
static_assert(kGuFoldOff + 256u * (kGroupCap + 1u) * 4u <= moe::kFoldOff + 384u,
              "GU fold fits (up to 384 B into the fold region)");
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
// A matrix descriptor from its two words (tc_desc's layout): the issuers below keep the low word
// (start address >> 4, LBO >> 4 << 16) per unit and advance only its address field per slot /
// group (16-B multiples; shared addresses < 2^18, so no carry leaves the field); the high word
// (SBO >> 4, version bit 46) is a constant of the operand.
__device__ __forceinline__ uint64_t desc64(uint32_t lo, uint32_t hi) {
  return (uint64_t(hi) << 32) | uint64_t(lo);
}
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr, uint32_t lbo) {
  return uint32_t(tc_desc(addr, lbo, 0u));
}
__device__ __forceinline__ uint32_t desc_hi(uint32_t sbo) {
  return uint32_t(tc_desc(0u, 0u, sbo) >> 32);
}
// The MMA issuers run on the whole of warp 0 (its other lanes are idle in the routed units) so that
// the operand arithmetic is warp-uniform; the MMAs and their commit are issued by the elected lane
// (elect.sync: the lowest active lane, lane 0 with the full warp, i.e. tid 0).
__device__ __forceinline__ bool elect_one() {
  uint32_t p;
  asm volatile("{ .reg .pred P; elect.sync _|P, 0xffffffff; selp.b32 %0, 1, 0, P; }" : "=r"(p));
  return p != 0u;
}
// tcgen05.ld of 8 consecutive columns (this warp's 32 lanes) at taddr.
__device__ __forceinline__ void tc_ld8(uint32_t taddr, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7])
               : "r"(taddr)
               : "memory");
}
// Producer side of a GU unit: 28 ring items (the slab's pages) with the GU barrier set (codes on
// full, scales on gsfull; refills behind sfa / mma of the slot's previous item); the B block of
// each page goes into B slot item % kR5Slots by the gather (gx_loop: the slot's gx-full barrier;
// refilled behind the sfa and mma phases of item - kR5Slots, the same waits as the slot's codes:
// the page's MMAs read both and warps 4..7's SFB staging reads the block), to which the producer
// hands the unit's job (gx_push). item0: the unit's first ring item. The producer claims its next
// ticket kGuClaimAhead (routed GU units) / kClaimAhead (routed Down units) items before
// the end of a routed unit (at the start of the other units), so the claim's round trip overlaps
// the unit's last copies instead of stalling the ring between units; the ticket is only used after
// the unit's copies are issued. 12: the claim's atomic round trip, under the stream's load, leaves
// more items of the unit to overlap. Bounds: kGuTcPages - kGuClaimAhead >= kR5Slots (below) and
// kDnHalfItems > kClaimAhead (the Down units' static_assert), so every routed unit makes its claim
// exactly once.
constexpr int kClaimAhead = 12;
// Whole routed Down units (>= kDown4Items items) claim their successor kClaimAheadWhole1 (N <=
// kGrid) / kClaimAheadWhole (N > kGrid) items ahead -- a function of N only, switching where the
// ROUTE task shape and the early hint's range switch; halves keep kClaimAhead.
constexpr int kClaimAheadWhole1 = 16, kClaimAheadWhole = 27; // N <= kGrid / N > kGrid
static_assert(kClaimAheadWhole < kDown4Items && kClaimAheadWhole1 < kDown4Items,
              "every whole routed Down unit claims its successor exactly once");
// The routed GU units' claim distance (kGuTcPages - kGuClaimAhead >= kR5Slots); the Down units keep
// kClaimAhead (their halves of kDnHalfItems = 14 items bound it). 12 items: the claim returns long
// before the unit's last copy (12 pages of stream), and a later claim leaves the GU phase's last
// tickets to the CTAs that reach them first.
constexpr int kGuClaimAhead = 12;
// Ring items of the six-slot view (Ring5): item5 is the view's own item count; slot item5 %
// kR5Slots, barrier parity (item5 / kR5Slots) & 1, the four-slot ring's protocol with kR5Slots
// slots.
static_assert(kGuTcPages >= kR5Slots && kGuTcPages - kClaimAhead >= kR5Slots &&
                  kGuTcPages - kGuClaimAhead >= kR5Slots,
              "a unit issues its first kR5Slots weight parts before it claims its successor");
// ---- the routed GU units' B operand gathered by warps 9 and 11 ----------------------------------
// No PACK phase: the B operand of a routed GU page -- the group's tokens' K page kp in the layout
// [c 2][grp 4][npad][16 B] (K32 chunk kc = 2 grp + c of the page = bytes 128 kp + 16 kc of the
// token's xq4 row) with the page's SFB block [npad][16 B] at + npad 128 (the 16 K16 scales of K
// page kp: bytes kXq4ScaleOff + 16 kp of the row), the bytes a packed block would hold -- is
// gathered straight from the tokens' xq4 rows (NORM's output) into the page's B slot by kGxThreads
// = 64 threads (warps 9 and 11; warp 10's lane 0 keeps the grid-dependency wait,
// which can block for the predecessor's whole tail) with 16-B cp.async.cg (L2): thread gt takes
// chunks idx = gt, gt + 64, .. of the page's n x 9 (token j = idx / 9: chunk c = idx % 9 < 8 a code
// chunk, 8 the SFB chunk; padding rows j >= n are not written: their accumulator columns are never
// read and their SFB words are zero in TMEM, see gu_unit_consumer). Per page, behind the B slot's
// previous use (its mma phase: that use's MMAs; and its sfa phase: warps 4..7's lds of its SFB
// block), each thread issues its copies as one cp.async group; behind the issue of the page
// kGxDepth later it waits the group (cp.async.wait_group kGxDepth), orders its smem writes before
// the MMAs' async-proxy reads (fence.proxy.async.shared::cta, by the writer) and arrives on the
// slot's gx-full barrier (count kGxThreads). Warps 4..7 wait for the gather and publish the staged
// scales to the MMA issuer. The jobs (one per routed GU unit: its first six-slot item,
// list0 | n << 16 and its tfree gate) come from the producer lane through two job slots (gx_push);
// kGxEnd ends the loop (the producer's GU phase end).
constexpr uint32_t kGxThreads = 64;
constexpr uint32_t kGxEnd = 0xffffffffu;
constexpr int kGxDepth = 2; // pages behind the newest whose gather is waited (< kR5Slots)
static_assert(kGxDepth >= 1 && kGxDepth < kR5Slots && kGxDepth < kGuTcPages, "gather depth");
static_assert(kBlock == 384 && kConsumerWarps == 8, "warps 9 and 11 are producer warps");
__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
// The producer lane's job hand-over: job slot jn & 1, behind the gather's release of job jn - 2
// (its free barrier: every gather thread read that job's words before arriving).
__device__ __forceinline__ void gx_push(uint8_t *smem, uint32_t &jn, uint32_t item0, uint32_t x0,
                                        uint32_t gate, uint32_t tfree_s) {
  const uint32_t b = jn & 1u;
  if (jn >= 2u)
    mbar_wait(smem_u32(smem + kGxJobFreeOff) + 8u * b, ((jn - 2u) >> 1) & 1u);
  volatile uint32_t *job = reinterpret_cast<volatile uint32_t *>(smem + kGxJobOff) + 4u * b;
  job[0] = item0;
  job[1] = x0;
  job[2] = gate;
  job[3] = tfree_s;
  mbar_arrive(smem_u32(smem + kGxJobFullOff) + 8u * b);
  ++jn;
}
// Warps 9 and 11 (gt = 0 .. 63): the gather loop (see above).
__device__ __forceinline__ void gx_loop(const Args &a, uint8_t *arena, uint8_t *smem, int gt) {
  const Ring5 r5 = make_ring5(smem);
  const uint32_t gfull_s = smem_u32(smem + kGxFullOff), jfull_s = smem_u32(smem + kGxJobFullOff),
                 jfree_s = smem_u32(smem + kGxJobFreeOff), bring = smem_u32(smem + kBRingOff);
  const volatile uint32_t *jobs = reinterpret_cast<const volatile uint32_t *>(smem + kGxJobOff);
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const uint8_t *xq4 = arena + m3moe::arena::kXq4;
  for (uint32_t j = 0;; ++j) {
    const uint32_t b = j & 1u;
    mbar_wait(jfull_s + 8u * b, (j >> 1) & 1u);
    const uint32_t item0 = jobs[4u * b], x0 = jobs[4u * b + 1u], gate = jobs[4u * b + 2u],
                   tfree_s = jobs[4u * b + 3u];
    mbar_arrive(jfree_s + 8u * b);
    if (item0 == kGxEnd)
      break;
    // The xq4 rows are NORM's generic stores of this call, released by kCntNormDone: this thread's
    // own acquire (relaxed polls + fence.acquire.gpu) before its first copy; the rows have no
    // writer later in the call. Made behind the first job (pushed after the TABLE, i.e. after the
    // consumers' TABLE-entry acquire of the same count): one poll, no polling from the
    // kernel's entry on the line NORM releases.
    if (j == 0u)
      wait_count(arena, kCntNormDone, uint32_t(a.tokens));
    const int n = int(x0 >> 16), npad = (n + 7) & ~7, nch = 9 * n;
    const uint32_t list0 = x0 & 0xffffu;
    // Behind a shared GU unit (which releases its ring slots early: its four pages are cached in
    // TMEM, swa_addr4), the B slots' bytes (its token tile staging in the big region) are written
    // only after that task's consumers are done (its tfree phase).
    if (gate != 0u)
      mbar_wait(tfree_s, gate & 1u);
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0 + uint32_t(kp);
      const uint32_t slot = item % uint32_t(kR5Slots), use = item / uint32_t(kR5Slots);
      if (use > 0u) {
        mbar_wait(r5.mma_s + slot * 8u, (use - 1u) & 1u);
        mbar_wait(r5.sfa_s + slot * 8u, (use - 1u) & 1u);
      }
      const uint32_t dst0 = bring + slot * kBSlotBytes;
#pragma unroll 1
      for (int idx = gt; idx < nch; idx += int(kGxThreads)) {
        const int jj = idx / 9, c = idx - 9 * jj;
        const uint8_t *row =
            xq4 + size_t(list[list0 + uint32_t(jj)] >> 2) * m3moe::arena::kXq4Stride;
        if (c < 8)
          cp_async16(dst0 + uint32_t(((4 * (c & 1) + (c >> 1)) * npad + jj) * 16),
                     row + 128 * kp + 16 * c);
        else
          cp_async16(dst0 + uint32_t(npad * 128 + jj * 16),
                     row + m3moe::arena::kXq4ScaleOff + 16 * kp);
      }
      cp_async_commit();
      // kGxDepth + 1 pages' groups in flight: page kp - kGxDepth's group waited,
      // fenced and arrived behind page kp's issue.
      if (kp >= kGxDepth) {
        cp_async_wait<kGxDepth>();
        fence_proxy_async();
        mbar_arrive(gfull_s + ((item - uint32_t(kGxDepth)) % uint32_t(kR5Slots)) * 8u);
      }
    }
    cp_async_wait<0>();
    fence_proxy_async();
#pragma unroll
    for (int p = kGuTcPages - kGxDepth; p < kGuTcPages; ++p)
      mbar_arrive(gfull_s + ((item0 + uint32_t(p)) % uint32_t(kR5Slots)) * 8u);
  }
}
// b_gate: nonzero when the CTA's previous task was a shared GU unit, whose token tile staging
// occupies the big region (the B ring's bytes) until that task's consumers are done: the gather of
// this unit's B pages waits that task's tfree phase (b_tfree_s, parity b_par; the job's gate
// word). The producer lane issues the job and the two weight transfers per page. The GU gather
// publishes B through gx-full, the routed Down image has its own completion barrier, and shared
// Down obtains B from its block image.
// The six-slot view's slot 5 overlaps the table's low part: its first use (item 5, in
// the CTA's first routed unit, whose first item is 0) waits the local TABLE end (pack_local_s).
__device__ __forceinline__ void gu_unit_producer(Producer &prod, uint32_t &item5, const Ring5 &r5,
                                                 const Args &a, const Group &g, int slab,
                                                 uint8_t *smem, uint8_t *arena, uint32_t &next,
                                                 uint32_t &jn, bool b_gate = false,
                                                 uint32_t b_tfree_s = 0u, uint32_t b_par = 0u) {
  const uint32_t pack_local_s = smem_u32(smem + kPackLocalBarOff);
  constexpr uint32_t kCodes = kGuPage4PayloadBytes, kScales = kGuPage4Bytes - kGuPage4PayloadBytes;
  const uint8_t *ebase = a.gu_pages + size_t(g.e) * kGuExpert4Bytes;
  const uint32_t item0 = item5;
  gx_push(smem, jn, item0, group_x0(g), b_gate ? (2u | b_par) : 0u, b_tfree_s);
  uint32_t slot = item0 % uint32_t(kR5Slots);
  uint32_t previous_phase = 1u ^ ((item0 / uint32_t(kR5Slots)) & 1u);
  size_t page_offset = size_t(slab) * kGuPage4Bytes;
  // The page's weight part: its page4 (A codes, then its A scales: contiguous in the packer's page,
  // 23040 B) as TWO copies: the A-scale tail (2560 B) on gsfull, behind the slot's previous sfa
  // phase only (its sole readers are warps 4..7's SFA staging, which arrive sfa), then the codes
  // (20480 B) on full, behind the slot's previous mma phase (the codes' readers are that use's
  // MMAs). Slot reuse: the previous occupant of ring slot `slot` (this unit's page kp - 6 or an
  // earlier unit's last pages) has been read once its sfa (scales / SFB) and mma (codes, B)
  // barriers completed the use before; a fresh slot's barriers pass on the fresh parity.
#pragma unroll 1
  for (int kp = 0; kp < kGuTcPages; ++kp) {
    if (kp == kGuTcPages - kGuClaimAhead)
      next = claim(arena, kCntGuTicket);
    const uint32_t full = r5.full_s + slot * 8u;
    const uint8_t *page = ebase + page_offset;
    if (item0 + uint32_t(kp) == uint32_t(kR5Slots - 1))
      mbar_wait(pack_local_s, 0u); // slot 5's first use: behind the local TABLE end
    mbar_wait(r5.sfa_s + slot * 8u, previous_phase);
    // The page's A scales first, on gsfull, as soon as the slot's scale bytes are dead (their
    // previous readers, warps 4..7's SFA staging, arrived sfa), so warps 4..7 stage the SFA bank
    // while the codes are still landing; then the codes on full behind the slot's MMAs (their only
    // readers). The same bytes as the one copy of codes + scales.
    mbar_arrive_expect_tx(r5.gsfull_s + slot * 8u, kScales);
    bulk_g2s_hint(r5.slot_addr(slot) + kCodes, page + kCodes, kScales, r5.gsfull_s + slot * 8u,
                  prod.policy);
    mbar_wait(r5.mma_s + slot * 8u, previous_phase);
    mbar_arrive_expect_tx(full, kCodes);
    bulk_g2s_hint(r5.slot_addr(slot), page, kCodes, full, prod.policy);
    page_offset += size_t(kGuTcSlabs) * kGuPage4Bytes;
    if (++slot == uint32_t(kR5Slots)) {
      slot = 0u;
      previous_phase ^= 1u;
    }
  }
  item5 += uint32_t(kGuTcPages);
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
__device__ __forceinline__ void gu_swiglu(uint8_t *arena, uint32_t epoch, const Group &g, int slab,
                                          float g1v, float gs, int gid, const uint8_t *smem, int t0,
                                          int nthreads) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float *fold = reinterpret_cast<const float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  // s_t of the group's token j: from its xq4 row (no packed block; NORM's store, acquired by tid
  // 0's TABLE-entry acquire of kCntNormDone and ordered for every consumer thread by the barrier in
  // front of build_table), L2-coherent.
  const auto st_of = [&](int j) -> float {
    const int tok = int(list[g.list0 + uint32_t(j)]) >> 2;
    return __ldcg(reinterpret_cast<const float *>(arena + m3moe::arena::kXq4 +
                                                  size_t(tok) * m3moe::arena::kXq4Stride +
                                                  m3moe::arena::kXq4TokScaleOff));
  };
  // h of channel ch (of the slab's 80) for token j, scale sg = s_t g1.
  const auto hval = [&](int ch, int j, float sg) -> float {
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
  };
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
    const float sg = __fmul_rn(st_of(j), g1v);
    const float h = hval(16 * c + channel, j, sg);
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
      img[offset + channel / 2] =
          uint8_t(e2m1x2_from_f32_rne(__fmul_rn(h, mul), __fmul_rn(h1, mul)));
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
// inside the next routed unit (gu_unit_consumer) or in gu_pend_flush (before a shared-expert unit
// and at the end of the GU phase). `valid` is uniform over the consumer threads.
struct GuPend {
  Group g;
  int slab;
  float g1v;
  uint32_t last; // the unit's last six-slot item (its items last - 27 .. last; the last kR5Slots of
                 // them hold every B slot and SFA / SFB bank, see gu_pend_mma_wait)
  bool valid;
  bool mma_done; // its last kR5Slots items' MMAs were observed retired (gu_pend_quiesce): no
                 // further wait on their mma5 phases (later six-slot items advance those barriers)
  int gid;       // the group's global id (group word)
  float gs;      // Down input global scale for this expert
};
constexpr int kGuFoldBarId = 5;        // named barrier: the pending unit's fold rows are written
constexpr int kGuFoldBarThreads = 128; // warps 0..3 (the folding warps) sync
constexpr int kGuEpiBarId = 6;         // named barrier: warps 1..3 finished the pending epilogue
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
// tid 0: the mma barriers of the pending unit's last kR5Slots items, each by its own parity (item
// it: barrier it % kR5Slots, phase it / kR5Slots). These items are the latest users of the six B
// slots and the six SFA / SFB banks (kGuTcPages >= kR5Slots: all six belong to the unit), and no
// later six-slot item has committed on these barriers yet (the caller runs before the next routed
// unit's MMAs), so each parity names that item's phase.
static_assert(kGuTcPages >= kR5Slots,
              "the pending unit's last kR5Slots items cover every slot / bank");
__device__ __forceinline__ void gu_pend_mma_wait(const GuPend &pend, uint32_t mma_bar_s) {
#pragma unroll 1
  for (uint32_t k = 0; k < uint32_t(kR5Slots); ++k) {
    const uint32_t it = pend.last - k;
    mbar_wait(mma_bar_s + (it % uint32_t(kR5Slots)) * 8u, (it / uint32_t(kR5Slots)) & 1u);
  }
}
// The pending unit's whole epilogue on all consumer threads.
// At the end of the GU phase (the only caller): gudone_s is arrived by tid 0 as soon as the fold
// rows are consumed (behind the SwiGLU's barrier, every consumer thread's proxy fence before it),
// so the producer's Down image copies can overlap the group-word arrival.
__device__ __forceinline__ bool gu_pend_flush(GuPend &pend, uint8_t *arena, uint32_t epoch,
                                              uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t tmem, uint32_t mma_bar_s,
                                              uint32_t gudone_s) {
  if (!pend.valid)
    return false;
  if (tid == 0) {
    if (!pend.mma_done)
      gu_pend_mma_wait(pend, mma_bar_s); // every B slot / SFA-SFB bank's last MMA, not only last's
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
  tc_fence_before();
  consumer_sync();
  gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, pend.gs, pend.gid, smem, tid,
            kConsumerThreads);
  fence_proxy_async();
  consumer_sync();
  if (tid == 0)
    mbar_arrive(gudone_s);
  gu_group_arrive(arena, pend, tid, [] { consumer_sync(); });
  pend.valid = false;
  return true;
}
// Before a shared-expert GU unit (mma.sync on its four resident pages; its xq staging overwrites
// the B ring at kBigOff and its widened A cache overwrites the TMEM
// columns [160, 496) = the six SFA / SFB banks): the MMAs of the pending unit's last kR5Slots items
// -- the last readers of the six B slots and of the six SFA / SFB banks -- are each waited by their
// own parity (gu_pend_mma_wait), then fence::before_thread_sync and the consumer barrier; the
// pending unit's accumulators stay in TMEM [0, 160) and its epilogue stays pending. mma_done
// records the wait: later six-slot items advance the mma5 barriers, so these phases must not be
// waited on again. mma_bar_s: the six-slot mma barriers. Every consumer thread fences the async
// proxy before the barrier: the fold rows at kGuFoldOff and the B slots (generic accesses) lie
// under the shared unit's xq staging rows, which tid 0's bulk copies overwrite behind it.
__device__ __forceinline__ void gu_pend_quiesce(GuPend &pend, int tid, uint32_t mma_bar_s) {
  if (!pend.valid || pend.mma_done)
    return;
  if (tid == 0) {
    gu_pend_mma_wait(pend, mma_bar_s);
    tc_fence_before();
  }
  fence_proxy_async();
  consumer_sync();
  pend.mma_done = true;
}
// Consumer side of a GU unit (all 256 consumer threads; TMEM allocated by the kernel). Roles: tid
// 0 issues the MMAs (no wait for their completion: the next routed unit's warps 0..3 or
// gu_pend_flush observe it); warps 0..3 first drain the pending unit's accumulators into the fold
// (if any; lane quarter = warp, behind the pending unit's last MMA), then tid 0 issues this unit's
// MMAs behind their barrier; warps 4..7 feed the SFA / SFB banks per page (lane quarter warp & 3)
// right away; warps 1..3 run the pending unit's SwiGLU epilogue after the fold barrier. The caller
// makes this unit the pending one.
__device__ __forceinline__ void gu_unit_consumer(uint32_t &item5, const Ring5 &r5, const Args &a,
                                                 uint8_t *arena, uint32_t epoch, const Group &g,
                                                 int slab, uint8_t *smem, int tid, int lane,
                                                 int warp, uint32_t tmem, const GuPend &pend) {
  const uint32_t item0 = item5;
  const uint32_t mma_bar_s = r5.mma_s, gsfull_bar_s = r5.gsfull_s, sfa_bar_s = r5.sfa_s,
                 gxfull_bar_s = smem_u32(smem + kGxFullOff); // the B gather's gx-full barriers
  const uint32_t idesc = idesc_nvf4(g.npad);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  tc_fence_after();
  if (warp < 4 && pend.valid) {
    // The pending unit's accumulators (its last MMA retired) -> fold rows, by warps 0..3 (lane
    // quarter = warp), while warps 4..7 already stage this unit's first SFA / SFB banks (columns
    // [160, 400), disjoint from acc / rem [0, 160)). The loads are retired (wait::ld) and fenced
    // before the barrier among warps 0..3, behind which tid 0 issues this unit's first MMA (which
    // overwrites acc / rem, after its fence::after_thread_sync) and warps 1..3 run the pending
    // unit's SwiGLU on the fold rows.
    if (!pend.mma_done)
      mbar_wait(mma_bar_s + (pend.last % uint32_t(kR5Slots)) * 8u,
                (pend.last / uint32_t(kR5Slots)) & 1u);
    tc_fence_after();
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
    tc_fence_before();
    named_sync(kGuFoldBarId, kGuFoldBarThreads);
    tc_fence_after();
  }
  if (warp == 0) {
    const uint32_t lbo_b = uint32_t(g.npad) * 64u;     // the two K32 planes of a B page
    const uint32_t idesc_rem = idesc_nvf4(4 * g.npad); // the stacked remainder: N = 4 npad
    // The same descriptors as tc_desc(page + .., kGuT0Lbo, 128) / tc_desc(bslot + .., lbo_b, 128),
    // from per-unit low words advanced by the slot and group offsets (desc64), and the slot / phase
    // stepped per page instead of item % kR5Slots and item / kR5Slots.
    const uint32_t hi = desc_hi(128u);
    const uint32_t a_lo0 = desc_lo(r5.slot_addr(0u), kGuT0Lbo), b_lo0 = desc_lo(bring, lbo_b);
    uint32_t slot = item0 % uint32_t(kR5Slots), ph = (item0 / uint32_t(kR5Slots)) & 1u;
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t a_lo = a_lo0 + slot * (kR5SlotBytes >> 4),
                     b_lo = b_lo0 + slot * (kBSlotBytes >> 4);
      const uint32_t sfa = tmem + kGuSfaCol + slot * kTcSfaBank;
      const uint32_t sfb = tmem + kGuSfbCol + kGuSfbBank * slot;
      // All four SFA arrivals follow the gather acquire, the SFB stores and their wait::st.
      // Acquiring their common phase covers the page's B codes as well as both scale banks.
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      mbar_wait(r5.full_s + slot * 8u, ph);
      tc_fence_after();
      if (elect_one()) {
#pragma unroll
        for (int grp = 0; grp < kGuTcGroups; ++grp)
          tc_mma_nvf4_n(tmem + kGuAccCol, desc64(a_lo + uint32_t(grp) * (2u * kGuT0Lbo >> 4), hi),
                        desc64(b_lo + uint32_t(grp * g.npad), hi), idesc, sfa + 4u * uint32_t(grp),
                        sfb + 2u * uint32_t(grp), uint32_t((kp | grp) != 0));
        // The remainder tile against the stacked B (column block grp = K64 group grp).
        tc_mma_nvf4_n(tmem + kGuRemCol, desc64(a_lo + (kGuRemOff >> 4), hi), desc64(b_lo, hi),
                      idesc_rem, sfa + 16u, sfb + kGuRemSfbOff, uint32_t(kp != 0));
        tc_commit(mma_bar_s + slot * 8u);
      }
      __syncwarp();
      if (++slot == uint32_t(kR5Slots)) {
        slot = 0u;
        ph ^= 1u;
      }
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    // (The pending unit's fold is warps 0..3's, above: these warps stage the banks right away.)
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
    // The SFB block lands with the page's B codes (gx-full: small L2 gathers, usually
    // well ahead of the page's 23-KB A copy). The gather observed the prior MMA before publishing
    // gx-full. The A-scale tail arrives independently on gsfull. The ring slot and phase are
    // stepped per page (item % kR5Slots and item / kR5Slots).
    const uint32_t sfb0_s = smem_u32(smem + kBRingOff) + uint32_t(g.npad) * 128u; // B slot 0's SFB
    uint32_t slot = item0 % uint32_t(kR5Slots), use = item0 / uint32_t(kR5Slots);
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      mbar_wait(gxfull_bar_s + slot * 8u, use & 1u);
      // Each gather thread acquired the previous use's MMA before releasing this phase.
      tc_fence_after();
      // SFB (lane j < n = token j's four K64 scale words of this page, every lane quarter) and the
      // stacked SFB words, loaded together, then their two TMEM stores.
      const uint32_t sfb_s = sfb0_s + slot * kBSlotBytes;
      uint4 sfb = make_uint4(0u, 0u, 0u, 0u);
      if (live)
        sfb = lds_128(sfb_s + uint32_t(lane) * 16u);
      uint32_t rw[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        rw[c] = rlive[c] ? lds_u32(sfb_s + roff[c]) : 0u;
      tc_st_sfb4(tmem + quarter + kGuSfbCol + kGuSfbBank * slot, sfb);
      tc_st4(tmem + quarter + kGuSfbCol + kGuSfbBank * slot + kGuRemSfbOff, rw);
      // The A scales land on gsfull (their own copy, ahead of the codes).
      mbar_wait(gsfull_bar_s + slot * 8u, use & 1u);
      const uint32_t src = r5.slot_addr(slot) + kGuPage4PayloadBytes;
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
      if (++slot == uint32_t(kR5Slots)) {
        slot = 0u;
        ++use;
      }
    }
  } else if (warp >= 1) {
    // Warps 1..3: the pending unit's SwiGLU epilogue from the fold (written by warps 0..3 before
    // the fold barrier above), next to this unit's MMAs, then its arrival on the group word (the
    // three warps' FC2 image stores complete: barrier 6).
    if (pend.valid) {
      gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, pend.gs, pend.gid, smem, tid - 32,
                3 * 32);
      named_sync(kGuEpiBarId, 3 * 32);
      gu_group_arrive(arena, pend, tid - 32, [] { named_sync(kGuEpiBarId, 3 * 32); });
    }
  }
  item5 += uint32_t(kGuTcPages);
}

constexpr uint32_t kDnImgSmemOff =
    moe::kBigOff + ((uint32_t(kRouterBlock) * moe::kDownActStride +
                     uint32_t(kRoutedFGroups) * kRouterBlock * 2u + 127u) &
                    ~127u);       // 46592: after the shared Down staging (kShQOff / kShSclOff)
constexpr uint32_t kDnAccCol = 0; // 4 x npad columns
constexpr uint32_t kDnSfaCol = kGroupCap * 4; // 128
constexpr uint32_t kDnSfbCol =
    kDnSfaCol + uint32_t(kR5Slots) * moe::kTcSfaBank; // 320 = 128 + 6 x 32
static_assert(kDnImgSmemOff + uint32_t(arena::kDnImgBytes) <= moe::kBigOff + moe::kBigBytes &&
                  kDnImgSmemOff % 128u == 0u,
              "the Down image buffer fits the big region");
// The second Down image buffer (routed NVFP4 Down units alternate buffers: unit u of the CTA uses
// buffer u & 1, so the next unit's image is copied while this unit's MMAs read the other one):
// right behind the first, across the end of the big region into the fold region, below the Down
// fold banks (kDnFoldOff, the fold region's top).
constexpr uint32_t kDnImgSmemOff1 = kDnImgSmemOff + uint32_t(arena::kDnImgBytes);
// The image codes of one row (token): 20 K32 columns of 16 B.
constexpr uint32_t kDnImgCodeBytesPerRow = uint32_t(kRoutedF / 32) * 16u; // 320
static_assert(kDnImgCodeBytesPerRow * kGroupCap <= arena::kDnImgScalesRel &&
                  arena::kDnImgScalesRel + 40u * kGroupCap <= arena::kDnImgBytes &&
                  arena::kDnImgScalesRel % 16u == 0u,
              "the image holds FP4 codes and E4M3 block scales for npad <= 32, 16-B aligned");
static_assert(kDnImgSmemOff1 % 128u == 0u, "the second Down image buffer is 128-B aligned");
static_assert(kDnSfbCol + 2u * (kRoutedF / 64) <= moe::kTcCols, "Down TMEM");
// Releases of a finished Down task deferred past its closing barriers: the routed unit's tokens
// (list positions list0 .. list0 + n - 1: one piece each on down_tok_word) and / or a shared unit's
// block word (blk >= 0). Every store they publish (the unit's partial / sh_partial rows) precedes
// the unit's closing consumer barrier and done_task's.
struct DnRel {
  uint32_t list0;
  int n;        // routed tokens to release (0: none)
  int blk;      // shared block word to release (-1: none)
  uint32_t amt; // pieces per routed token: the unit's sibling slabs (2 for a two-sibling unit)
  // The call's token count and Down halves shift, for the FIN order that routed Down units build
  // (fin_in_down).
  int ntok;
  uint32_t hs;
};
// The FIN order build inside a routed Down unit of at least kFinDnItems ring items (fin_in_down),
// defined with the FIN tasks below.
constexpr int kFinDnItems = 2 * kDown4Items; // 56
__device__ __forceinline__ void fin_in_down(const uint8_t *smem, const DnRel &rel, int htid,
                                            int units);
// Thread t (0 <= t of the issuing range): t < n releases token t's pieces; t == 32 the block word
// (another warp).
__device__ __forceinline__ void dn_rel_issue(uint8_t *arena, const uint8_t *smem, const DnRel &rel,
                                             int t) {
  if (t < rel.n) {
    const int ent = reinterpret_cast<const uint16_t *>(smem + kTabListOff)[rel.list0 + uint32_t(t)];
    red_release_gpu_add(down_tok_word(arena, ent >> 2), rel.amt);
  }
  if (t == 32 && rel.blk >= 0)
    red_release_gpu_add(sh_blk_word(arena, rel.blk), 1u);
}

__device__ __forceinline__ void
down_unit_producer(Producer &prod, uint32_t &item5, const Ring5 &r5, const Args &a, const Group &g,
                   int gid, int sib, int first, int nitems, uint8_t *arena, uint32_t img_s,
                   uint32_t img_bar_s, uint32_t gudone_bar_s, bool &gudone_seen, uint32_t &next) {
  constexpr uint32_t kCodes = kDownItem4ScaleOff, kScales = kDownItem4Bytes - kDownItem4ScaleOff;
  const uint32_t mma_bar_s = r5.mma_s, gsfull_bar_s = r5.gsfull_s, sfa_bar_s = r5.sfa_s;
  const uint8_t *cursor = a.down_pages + size_t(g.e) * kDownExpert4Bytes +
                          (size_t(sib) * kDownItems4PerSlab + size_t(first)) * kDownItem4Bytes;
  const uint32_t item0 = item5;
  uint32_t slot = item0 % uint32_t(kR5Slots);
  uint32_t previous_phase = 1u ^ ((item0 / uint32_t(kR5Slots)) & 1u);
  uint32_t *const gdw = group_done_word(arena, gid);
  uint32_t gd = ld_relaxed_gpu(gdw); // consumed after item 1 at the earliest (latency overlapped)
  bool img_issued = false;
#pragma unroll 1
  for (int i = 0; i < nitems; ++i) {
    if (i == nitems - (nitems < kDown4Items
                           ? kClaimAhead
                           : (a.tokens > kGrid ? kClaimAheadWhole : kClaimAheadWhole1)))
      next = claim(arena, kCntDownTicket);
    const uint32_t dst = r5.slot_addr(slot);
    mbar_wait(sfa_bar_s + slot * 8u, previous_phase);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, kScales);
    bulk_g2s_hint(dst + kDownItem4ScaleOff, cursor + kDownItem4ScaleOff, kScales,
                  gsfull_bar_s + slot * 8u, prod.policy);
    mbar_wait(mma_bar_s + slot * 8u, previous_phase);
    mbar_arrive_expect_tx(r5.full_s + slot * 8u, kCodes);
    bulk_g2s_hint(dst, cursor, kCodes, r5.full_s + slot * 8u, prod.policy);
    cursor += kDownItem4Bytes;
    if (++slot == uint32_t(kR5Slots)) {
      slot = 0u;
      previous_phase ^= 1u;
    }
    if (!img_issued && i >= 1 && i <= kR5Slots - 1 &&
        (i == kR5Slots - 1 || (gudone_seen && static_cast<int32_t>(gd - kGroupImgTarget) >= 0))) {
      if (!gudone_seen) {
        mbar_wait(gudone_bar_s, 0u);
        gudone_seen = true;
      }
      while (static_cast<int32_t>(gd - kGroupImgTarget) < 0) {
        __nanosleep(32);
        gd = ld_relaxed_gpu(gdw);
      }
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      const uint32_t np = uint32_t(g.npad);
      const uint8_t *img_g = arena + arena::dn_img_off(gid);
      mbar_arrive_expect_tx(img_bar_s, kDnImgCodeBytesPerRow * np + 40u * np);
      // evict_first: the group's (at most four, adjacent-ticket) routed Down units read the image.
      bulk_g2s_hint(img_s, img_g, kDnImgCodeBytesPerRow * np, img_bar_s, prod.policy);
      bulk_g2s_hint(img_s + uint32_t(arena::kDnImgScalesRel), img_g + arena::kDnImgScalesRel,
                    40u * np, img_bar_s, prod.policy);
      img_issued = true;
    }
  }
  item5 += uint32_t(nitems);
}
__device__ __forceinline__ void down_unit_epilogue(uint8_t *arena, const Args &a, const Group &g,
                                                   int sib, uint8_t *smem, uint32_t tmem, int p,
                                                   int acc_blk, int warp, int lane, float alpha2) {
  const int q = warp & 3;
  const int spread = down_spread_page(sib, a.rank, 2 * p + (q >> 1));
  const int row = spread * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const uint32_t acc =
      tmem + (uint32_t(q * 32) << 16) + kDnAccCol + uint32_t(g.npad) * uint32_t(acc_blk & 3);
  const uint64_t keep = partial_keep_policy(); // FIN reads, then discards, these rows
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
        st_partial_f32(dst, __fmul_rn(__fadd_rn(__fadd_rn(0.f, v[m]), 0.f), alpha2), keep);
      }
    }
  }
}
__device__ __forceinline__ void down_unit_epilogue8(const Args &a, int sib, uint32_t tmem, int p,
                                                    int acc_blk, int warp, int lane,
                                                    float *const (&pbase)[8], float alpha2) {
  const int q = warp & 3;
  const int spread = down_spread_page(sib, a.rank, 2 * p + (q >> 1));
  const int row = spread * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint32_t acc = tmem + (uint32_t(q * 32) << 16) + kDnAccCol + 8u * uint32_t(acc_blk & 3);
  const uint64_t keep = partial_keep_policy(); // FIN reads, then discards, these rows
  float v[8];
  tc_ld8(acc, v);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int m = 0; m < 8; ++m)
    if (pbase[m] != nullptr)
      st_partial_f32(pbase[m] + row, __fmul_rn(__fadd_rn(__fadd_rn(0.f, v[m]), 0.f), alpha2), keep);
}
// The routed Down consumers' drain lag (warps 4..7 drain item i - kDnDrainLag after staging item
// i's SFA bank).
constexpr int kDnPairsPerSib = kDown4Items / kDownKPages; // 14 page pairs per sibling slab
static_assert(
    kDnPairsPerSib * kDownKPages == kDown4Items && 2 * kDown4Items > kClaimAhead,
    "a two-sibling Down unit is two whole siblings (pair p: sibling p / 14, pair p % 14)");
constexpr int kDnDrainLag = 1;
static_assert(kDnDrainLag + 2 <= kR5Slots && kDownKPages == 2,
              "staging item i >= kR5Slots follows the drain of a pair end p >= i - kR5Slots");
static_assert(kDnDrainLag >= 1 && kDnDrainLag < kR5Slots && 1 + kDnDrainLag < 8 &&
                  kDown4Items / 2 > kDnDrainLag,
              "drain lag: below the ring (mbarrier phases), pair p drained before pair p + 4's "
              "first bank is staged");
// The GU phase end with a pending routed unit whose epilogue is carried into the CTA's first Down
// task, a routed Down unit (both sides decide it alike: the pending unit's npad <= kGuEpiCarryNpad
// and the first Down task is a routed unit; the consumers read it from the task slot, the producer
// issued it). Only the accumulators -> fold rows here (warps 0..3 behind the pending unit's last
// five MMAs, as gu_pend_flush); every consumer thread then fences the async proxy and, behind the
// barrier, tid 0 arrives gudone: the fold rows [kGuFoldOff, + 256 (npad + 1) 4) lie below both
// routed Down image buffers (static_assert), so the producer's Down image copies may start while
// warps 1..3 of the first Down unit run the SwiGLU and the group arrival (down_unit_consumer, epi);
// the shared Down staging rows, which do overlap the fold rows, are copied only behind the carried
// epilogue's own barrier (kGuEpiBarOff).
constexpr int kGuEpiCarryNpad = 16;
static_assert(kGuFoldOff + 256u * uint32_t(kGuEpiCarryNpad + 1) * 4u <= kDnImgSmemOff &&
                  kDnImgSmemOff < kDnImgSmemOff1,
              "a carried epilogue's fold rows lie below both routed Down image buffers");
__device__ __forceinline__ void gu_pend_fold_only(GuPend &pend, uint8_t *smem, int tid, int lane,
                                                  int warp, uint32_t tmem, uint32_t mma_bar_s,
                                                  uint32_t gudone_s) {
  if (tid == 0) {
    if (!pend.mma_done)
      gu_pend_mma_wait(pend, mma_bar_s); // every B slot / SFA-SFB bank's last MMA, not only last's
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
  tc_fence_before();
  fence_proxy_async();
  consumer_sync();
  if (tid == 0)
    mbar_arrive(gudone_s);
  pend.mma_done = true;
}
// The unit's items: nitems items of the sibling from item `first` (even: whole page pairs); item
// first + i is K half (first + i) % 2 of pair (first + i) / 2, whose accumulator (column block pair
// & 3) and drain rows are the pair's, so a half unit runs exactly the MMAs and drains of its pairs
// in the whole unit.
// epi (the CTA's first Down unit only, nullptr otherwise): the GU phase's pending unit, folded by
// gu_pend_fold_only, whose SwiGLU epilogue and group-word arrival warps 1..3 run here, next to this
// unit's MMAs; the unit then opens on warps 0 and 4..7 alone (named barrier kDnOpenBarId), warps
// 4..7 staging the SFB bank as well.
constexpr int kDnOpenBarId = 4; // named barrier: warps 0, 4..7 (a unit carrying epi)
constexpr int kDnOpenBarThreads = 5 * 32;
__device__ __forceinline__ void
down_unit_consumer(uint32_t &item5, const Ring5 &r5, const Args &a, uint8_t *arena, const Group &g,
                   int sib, int first, int nitems, uint8_t *smem, int tid, int lane, int warp,
                   uint32_t tmem, uint32_t img_bar0_s, uint32_t img_bar1_s, uint32_t img_use,
                   const DnRel &rel, int gid, uint32_t img_units, const GuPend *epi, uint32_t epoch,
                   uint32_t epi_bar_s) {
  // Each drain warp loads the expert's scale once, ahead of the image and MMA waits.
  const float alpha2 = warp >= 4 ? __ldg(a.alpha2 + g.e) : 0.f;
  const uint32_t item0 = item5;
  const uint32_t mma_bar_s = r5.mma_s, gsfull_bar_s = r5.gsfull_s, sfa_bar_s = r5.sfa_s;
  const uint32_t idesc = idesc_nvf4(g.npad);
  // The unit's image buffer (unit img_use of the CTA: buffer img_use & 1) and its barrier phase:
  // buffer 0 on gb_dnimg_bar (phase j = its j-th image), buffer 1 on the gamma barrier (phase 1 +
  // j; phase 0 was the gamma copy).
  const bool b1 = (img_use & 1u) != 0u;
  const uint32_t img_bar_s = b1 ? img_bar1_s : img_bar0_s;
  const uint32_t img_par = ((img_use >> 1) + (b1 ? 1u : 0u)) & 1u;
  const uint32_t img_off = b1 ? kDnImgSmemOff1 : kDnImgSmemOff;
  // Warps 4..7: the SFA bank of item i (its ring slot's scale panels -> TMEM), then its sfa
  // arrival, behind the retirement of the bank's last reader (the MMA of item i - kR5Slots, below).
  const auto stage_sfa = [&](int i) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % uint32_t(kR5Slots), use = item / uint32_t(kR5Slots);
    mbar_wait(gsfull_bar_s + slot * 8u, use & 1u);
    // The bank's last reader is the MMA of item i - kR5Slots. From the unit's item kR5Slots on,
    // that item is this unit's own: before staging item i these warps drained items 0 .. i - 2,
    // whose pair-end mma waits include an item p with i - kR5Slots <= p <= i - 2 (pair ends are
    // every second item; kDnDrainLag = 1), and that commit tracks every earlier MMA of the issuer,
    // item i - kR5Slots's included (the fence below follows that wait in program order as well).
    // Items 0 .. kR5Slots - 1 wait the slot's previous use, as it may belong to an earlier unit.
    if (use > 0u && i < kR5Slots)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u); // the bank's last reader retired
    tc_fence_after();
    const uint32_t src = r5.slot_addr(slot) + kDownItem4ScaleOff + uint32_t(lane) * 16u;
    uint32_t v[4 * kDownTcGroups];
#pragma unroll
    for (int grp = 0; grp < kDownTcGroups; ++grp) {
      const uint4 x = lds_128(src + kTcSfBlockBytes * uint32_t(grp));
      v[4 * grp] = x.x;
      v[4 * grp + 1] = x.y;
      v[4 * grp + 2] = x.z;
      v[4 * grp + 3] = x.w;
    }
    tc_st_sfa20(tmem + quarter + kDnSfaCol + 32u * slot, v);
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sfa_bar_s + slot * 8u);
  };
  // Item 0's SFA bank is staged before the image wait (it needs only the item's scale panels and
  // the slot's previous MMA; this unit starts behind the GU phase's flush and the previous Down
  // unit's drains, so no earlier MMA or tcgen05.ld touches the bank's columns), so the issuer's
  // first MMA follows the unit's opening barrier directly.
  if (warp >= 4)
    stage_sfa(0);
  // Warps 1..3 carrying the GU epilogue take no part in the opening (they wait the image only
  // after their group arrival: the image of this unit's group may be the one that arrival
  // completes).
  const bool epi_warp = epi != nullptr && warp >= 1 && warp < 4;
  if (!epi_warp) {
    mbar_wait(img_bar_s, img_par);
    if (epi != nullptr ? warp >= 4 : warp < 4) {
      // SFB: lane j's 10 scale words (40 B) in every lane quarter -- by warps 0..3 (the same lane
      // quarters), while warps 4..7 stage item 0's SFA bank (with epi by warps 4..7, behind it):
      // the bank's previous readers (the previous routed Down unit's MMAs) completed before that
      // unit's closing barrier (its drains waited them), and these stores are retired (wait::st)
      // and fenced before the opening barrier below, behind which tid 0 issues the MMAs.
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
      // The SFB words were generic reads of the image buffer: fenced against its async-proxy
      // refill for unit u + 2 (released through the done_task barrier and the next unit's sfa
      // arrivals, which the producer waits before that copy).
      fence_proxy_async();
    }
    if (epi != nullptr)
      named_sync(kDnOpenBarId, kDnOpenBarThreads);
    else
      consumer_sync();
    tc_fence_after();
  }
  if (warp == 0) {
    const uint32_t h_s = smem_u32(smem + img_off);
    const uint32_t lbo_b = uint32_t(g.npad) * 16u;
    // tc_desc(page + 256 grp, 128, kDownTcSbo) / tc_desc(h_s + 2 k lbo_b, lbo_b, 128) from per-unit
    // low words (desc64; lbo_b >> 4 = npad), the slot / phase stepped per item.
    const uint32_t a_hi = desc_hi(kDownTcSbo), b_hi = desc_hi(128u);
    const uint32_t a_lo0 = desc_lo(r5.slot_addr(0u), 128u), b_lo0 = desc_lo(h_s, lbo_b);
    uint32_t slot = item0 % uint32_t(kR5Slots), ph = (item0 / uint32_t(kR5Slots)) & 1u;
    static_assert(kDownKPages == 2, "an item's K half h = (first + i) & 1");
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      const int pair = (first + i) >> 1, h = (first + i) & 1;
      const uint32_t a_lo = a_lo0 + slot * (kR5SlotBytes >> 4);
      const uint32_t sfa = tmem + kDnSfaCol + 32u * slot;
      const uint32_t acc = tmem + kDnAccCol + uint32_t(g.npad) * uint32_t(pair & 3);
      // The opening acquired the group's B image. Only this item's SFA and codes are pending.
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      mbar_wait(r5.full_s + slot * 8u, ph);
      tc_fence_after();
      if (elect_one()) {
#pragma unroll
        for (int grp = 0; grp < kDownTcGroups; ++grp) {
          const int k = kDownTcGroups * h + grp; // K64 group of the slice
          // B: K32 columns 2 k, 2 k + 1 of the h codes.
          tc_mma_nvf4_n(acc, desc64(a_lo + uint32_t(grp) * (256u >> 4), a_hi),
                        desc64(b_lo0 + uint32_t(2 * k * g.npad), b_hi), idesc,
                        sfa + 4u * uint32_t(grp), tmem + kDnSfbCol + 2u * uint32_t(k),
                        uint32_t(k != 0));
        }
        tc_commit(mma_bar_s + slot * 8u);
      }
      __syncwarp();
      if (++slot == uint32_t(kR5Slots)) {
        slot = 0u;
        ph ^= 1u;
      }
    }
  } else if (warp >= 4) {
    float *pbase[8];
    {
      const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        pbase[m] = nullptr;
        if (g.npad == 8 && m < g.n) {
          const int ent = list[g.list0 + m];
          pbase[m] = reinterpret_cast<float *>(arena + arena::partial_off(ent >> 2, ent & 3));
        }
      }
    }
    int done = 0;
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      if (i != 0)
        stage_sfa(i); // item 0's bank was staged at the unit start
      // Item i - kDnDrainLag, one item per step: when it ends a pair (its second K half), its mma
      // phase is waited and the pair's accumulator drained; the MMAs of items i - kDnDrainLag + 1
      // .. i (item i alone with kDnDrainLag = 1) stay in flight while it drains. The accumulator
      // ring of four keeps pair p's drain (step 2 p + 1 + kDnDrainLag = 2 p + 2 < 2 p + 8, the
      // static_assert's 1 + kDnDrainLag < 8) ahead of the staging of pair p + 4's first item (step
      // 2 p + 8), whose MMA overwrites the block; the drained item d's mma barrier next completes
      // for item d + kR5Slots, whose bank these warps stage only at step d + kR5Slots > d +
      // kDnDrainLag, so the parity wait never sees a later phase.
      if (i >= kDnDrainLag) {
        if ((first + done) % kDownKPages == kDownKPages - 1) {
          const uint32_t ditem = item0 + uint32_t(done);
          mbar_wait(mma_bar_s + (ditem % uint32_t(kR5Slots)) * 8u,
                    (ditem / uint32_t(kR5Slots)) & 1u);
          tc_fence_after();
          const int pp = (first + done) / kDownKPages; // pair of the unit (k siblings: 0..14 k - 1)
          if (g.npad == 8)
            down_unit_epilogue8(a, sib + pp / kDnPairsPerSib, tmem, pp % kDnPairsPerSib, pp, warp,
                                lane, pbase, alpha2);
          else
            down_unit_epilogue(arena, a, g, sib + pp / kDnPairsPerSib, smem, tmem,
                               pp % kDnPairsPerSib, pp, warp, lane, alpha2);
        }
        ++done;
      }
    }
    for (; done < nitems; ++done) {
      if ((first + done) % kDownKPages == kDownKPages - 1) {
        const uint32_t ditem = item0 + uint32_t(done);
        mbar_wait(mma_bar_s + (ditem % uint32_t(kR5Slots)) * 8u, (ditem / uint32_t(kR5Slots)) & 1u);
        tc_fence_after();
        const int pp = (first + done) / kDownKPages;
        if (g.npad == 8)
          down_unit_epilogue8(a, sib + pp / kDnPairsPerSib, tmem, pp % kDnPairsPerSib, pp, warp,
                              lane, pbase, alpha2);
        else
          down_unit_epilogue(arena, a, g, sib + pp / kDnPairsPerSib, smem, tmem,
                             pp % kDnPairsPerSib, pp, warp, lane, alpha2);
      }
    }
  } else if (warp >= 1) {
    if (epi != nullptr) {
      // The GU phase's pending unit (folded by gu_pend_fold_only: its fold rows are written behind
      // that barrier): its SwiGLU epilogue and its group-word arrival (the last slab
      // releases the group's Down image), as in gu_unit_consumer, on warps 1..3 while warp 0 issues
      // this unit's MMAs. No wait before the arrival depends on it (the image of this unit's group
      // is waited only below). Then every thread of warps 1..3 fences its generic accesses of the
      // fold rows, and tid 32 arrives the carried epilogue's barrier behind their barrier: the
      // producer's first shared Down block image copy (staging rows over the fold rows) waits it.
      gu_swiglu(arena, epoch, epi->g, epi->slab, epi->g1v, epi->gs, epi->gid, smem, tid - 32,
                3 * 32);
      named_sync(kGuEpiBarId, 3 * 32);
      gu_group_arrive(arena, *epi, tid - 32, [] { named_sync(kGuEpiBarId, 3 * 32); });
      fence_proxy_async();
      named_sync(kGuEpiBarId, 3 * 32);
      if (tid == 32)
        mbar_arrive(epi_bar_s);
      mbar_wait(img_bar_s, img_par); // the image count below (tid 32) follows the copy
    }
    // Warps 1..3 (idle in this unit): the previous task's deferred releases (dn_rel_issue; its
    // stores precede the consumer barriers since), their release fences overlapped with this unit's
    // MMAs.
    dn_rel_issue(arena, smem, rel, tid - 32);
    // This unit's copy of the group's Down image completed (img_bar: waited by every thread before
    // the opening barrier, or -- a unit carrying the GU epilogue -- by warps 1..3 right after their
    // group arrival above): it is counted on the group word (past its release value
    // kGroupImgTarget); the arrival returning kGroupImgTarget + img_units - 1 is the group's last
    // reader. It resets L2 eviction priority on the image's 92 lines of 128 B.
    if (tid == 32) {
      uint32_t *const gw = group_done_word(arena, gid);
      if (atom_add_acq_rel_gpu(gw, 1u) == kGroupImgTarget + img_units - 1u) {
        const uint8_t *img = arena + arena::dn_img_off(gid);
#pragma unroll 1
        for (int i = 0; i < int(arena::kDnImgBytes / 128); ++i)
          release_down_image_line(img + size_t(i) * 128u);
      }
    }
    // The FIN order (fin_in_down) while warps 0 and 4..7 run this unit, in a unit of at least
    // kFinDnItems items, so the build ends well inside the unit's stream.
    fin_in_down(smem, rel, tid - 32, nitems / kFinDnItems);
  }
  item5 += uint32_t(nitems);
  // Every thread's TMEM accesses of the unit (the drains' loads retired by their wait::ld, the
  // staging stores by wait::st) are fenced here; the CTA barrier that closes the unit is the
  // caller's done_task barrier, right behind (the caller only records the unit's releases in
  // registers in between), before the next unit's TMEM writers and the deferred releases.
  tc_fence_before();
  // The group's tokens (one Down piece each, target kDownPiecesPerTok << dn_half_shift per token)
  // are released by the caller: deferred to the next routed Down unit's warps 1..3, or issued
  // before the next shared Down unit / at the phase end.
}

// ---- Shared expert (MXFP8, mma.sync), unit = (16-row GU tile, 64-token block) ----------------
// A = the tile's four K1792 pages, resident in the four ring slots for the unit (the token-parallel
// layer's gu_page<true> arithmetic per token tile of eight); B = the block's xq rows staged per
// token tile at kBigOff (eight rows, the MXFP8 scales as BF16 words at kActScaleOff); the fold
// over the eight warps and the SwiGLU as in its gate_up_slab<true>; a_s BF16 into arena::kAct.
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
// The widened qmma_zero: qmma_zero (mma.sync m16n8k32 e4m3 from a zero accumulator) as the
// expansion ptxas emits for it on sm_103a -- twelve cvt e4m3x2 -> f16x2 (the low / high code pairs
// of each register), the low halves' f16 HMMA from zero, the high halves' chained -- without its
// closing FADD of the zero accumulator (0 + c == c: the result differs at most in the sign of a
// zero, which the callers' FMA accumulation from +0 does not see): bitwise the same accumulations.
__device__ __forceinline__ uint32_t f16x2_of_e4m3x2_h(uint32_t w, int half) {
  uint32_t r;
  const uint16_t v = uint16_t(half ? (w >> 16) : (w & 0xffffu));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}
// The token tile's B fragments of this warp's groups 56 p + 7 warp + i (the token-parallel layer's
// shared-GU B fragment loads, without the scale words).
__device__ __forceinline__ void shgu_b_cache(uint32_t act_s, int warp, int lane,
                                             uint32_t (&b0)[kGuPages][7],
                                             uint32_t (&b1)[kGuPages][7]) {
#pragma unroll
  for (int p = 0; p < kGuPages; ++p)
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int ag = p * kGuPageGroups + warp * 7 + i;
      const uint2 pair = lds_64(act_s + uint32_t(lane >> 2) * kActStride + uint32_t(ag) * 32u +
                                uint32_t(lane & 3) * 8u);
      b0[p][i] = pair.x;
      b1[p][i] = pair.y;
    }
}
// The A scales of this warp's seven groups of a resident MXFP8 GU page as the FP32 factors the page
// loop multiplies by (UE8M0 pair -> BF16x2 -> FP32 rows g / g + 8), once per unit.
__device__ __forceinline__ void shgu_page_scales(uint32_t page_s, int warp, int lane,
                                                 float (&sal)[7], float (&sah)[7]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const uint32_t scale = ue8m0_pair_to_bf16x2(
        lds_u16(page_s + kScaleOff + uint32_t(warp * 7 + i) * 16u + uint32_t(lane >> 2) * 2u));
    sal[i] = __uint_as_float(scale << 16);
    sah[i] = __uint_as_float(scale & 0xffff0000u);
  }
}
// Groups [i0, i0 + N) of a resident MXFP8 GU page (shgu_page): the widened qmma_zero's two HMMAs
// per group issued interleaved over the groups (every group's low-half HMMA from zero, then every
// group's chained high-half one), then the scaled accumulations into run in group order: the same
// products, HMMAs, scales and FMA order as the per-group loop (bitwise), without the warp stalling
// on each HMMA's predecessor (the interleaved form of shdown_groups).
template <int N>
__device__ __forceinline__ void shgu_groups(const uint4 (&af)[7], const uint32_t (&b0)[7],
                                            const uint32_t (&b1)[7], const uint2 (&sb)[7],
                                            const float (&sal)[7], const float (&sah)[7], int i0,
                                            float (&run)[4]) {
  const float z = 0.f;
  float d[N][4];
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int i = i0 + k;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                 : "=f"(d[k][0]), "=f"(d[k][1]), "=f"(d[k][2]), "=f"(d[k][3])
                 : "r"(f16x2_of_e4m3x2_h(af[i].x, 0)), "r"(f16x2_of_e4m3x2_h(af[i].y, 0)),
                   "r"(f16x2_of_e4m3x2_h(af[i].z, 0)), "r"(f16x2_of_e4m3x2_h(af[i].w, 0)),
                   "r"(f16x2_of_e4m3x2_h(b0[i], 0)), "r"(f16x2_of_e4m3x2_h(b1[i], 0)), "f"(z));
  }
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int i = i0 + k;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[k][0]), "+f"(d[k][1]), "+f"(d[k][2]), "+f"(d[k][3])
                 : "r"(f16x2_of_e4m3x2_h(af[i].x, 1)), "r"(f16x2_of_e4m3x2_h(af[i].y, 1)),
                   "r"(f16x2_of_e4m3x2_h(af[i].z, 1)), "r"(f16x2_of_e4m3x2_h(af[i].w, 1)),
                   "r"(f16x2_of_e4m3x2_h(b0[i], 1)), "r"(f16x2_of_e4m3x2_h(b1[i], 1)));
  }
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int i = i0 + k;
    scaled_accumulate_quad(run, d[k], sal[i], sah[i], __uint_as_float(sb[i].x),
                           __uint_as_float(sb[i].y));
  }
}
// One MXFP8 GU page of a token tile (the token-parallel layer's gu_page<true> without the slot
// release), on the page's A scales of this warp's seven groups as the FP32 factors of rows g / g +
// 8 (sal / sah), converted once per unit by shgu_page_scales (the page is resident for the unit's
// token tiles); the token tile's B fragments come from registers (shgu_b_cache), its B scale
// factors from the warp's own entries of the FP32 scale table (scl_s, mx_scales_warp_f32). The k32
// MMA is qmma_zero's
// own expansion without its closing add of the zero accumulator (the widened qmma_zero above),
// issued over the groups interleaved by shgu_groups.
__device__ __forceinline__ void shgu_page(uint32_t page_s, const uint32_t (&b0)[7],
                                          const uint32_t (&b1)[7], uint32_t scl_s, int p,
                                          const float (&sal)[7], const float (&sah)[7], int warp,
                                          int lane, float (&run)[4]) {
  uint4 af[7];
  uint2 sb[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    af[i] = lds_128(page_s + uint32_t(warp * 7 + i) * kFragBytes + uint32_t(lane) * 16u);
    // the token tile's FP32 B scale pair of group 56 p + 7 warp + i for this lane's token pair
    // (scl_s = the FP32 table at kSbF32Off: this warp's own entries, rewritten only by this warp's
    // next mx_scales_warp_f32 behind its leading __syncwarp)
    sb[i] =
        lds_64(scl_s + (uint32_t(p * kGuPageGroups + warp * 7 + i) * 4u + uint32_t(lane & 3)) * 8u);
  }
  // Groups 0..3, then 4..6, with their HMMA chains interleaved (shgu_groups): bitwise the per-group
  // loop.
  shgu_groups<4>(af, b0, b1, sb, sal, sah, 0, run);
  shgu_groups<3>(af, b0, b1, sb, sal, sah, 4, run);
}
// ---- TMEM cache of widened A fragments for the shared GU units --------------------------------
// The widened qmma_zero widens the A words' low / high code halves to f16x2 (eight F2FP per group)
// for EVERY token tile, although a shared GU unit's pages are the same for all its token tiles. The
// unit widens this warp's A fragments of pages 0..2 ONCE into TMEM (the columns past the pending
// routed unit's accumulators, which stay in TMEM), and its token tiles load the widened words back
// (tcgen05.ld) for those pages; page 3 (no room left) keeps the per-tile path. Pages stay resident
// (the slot release is unchanged). Same operands into the same two f16 HMMAs, same scaled
// accumulation in the same group order: bitwise shgu_page. Column map: TMEM [kSwCol0, kSwCol0 +
// 336) of the GU phase (past acc / remainder [0, 160), over the SFA / SFB banks, whose only readers
// -- the pending unit's MMAs -- the caller retired with gu_pend_quiesce): warp w (lane quarter w &
// 3) page p < 3 group i at kSwCol0 + 168 (w >> 2) + 56 p + 8 i: lo[0..3] then hi[0..3] (widen_a's
// words).
constexpr int kSwPages = 3;
constexpr uint32_t kSwCol0 = kGuRemCol + 4u * uint32_t(kGroupCap); // 160
constexpr uint32_t kSwWarpCols = uint32_t(kSwPages) * 56u;         // 168
static_assert(kSwCol0 + 2u * kSwWarpCols <= moe::kTcCols && kSwPages < kGuPages,
              "the widened A cache lies past the accumulators, within TMEM");
constexpr uint32_t kSw4Col0 = kGuRemCol + 32u; // 64: past a pending npad-8 unit's acc / remainder
static_assert(kSw4Col0 + 2u * uint32_t(kGuPages) * 56u <= moe::kTcCols,
              "the four-page widened cache fits [64, 512)");
__device__ __forceinline__ uint32_t swa_addr4(uint32_t tmem, int warp, int p) {
  return tmem + (uint32_t((warp & 3) * 32) << 16) + kSw4Col0 +
         uint32_t(warp >> 2) * (uint32_t(kGuPages) * 56u) + uint32_t(p) * 56u;
}
__device__ __forceinline__ uint32_t swa_addr(uint32_t tmem, int warp, int p) {
  return tmem + (uint32_t((warp & 3) * 32) << 16) + kSwCol0 + uint32_t(warp >> 2) * kSwWarpCols +
         uint32_t(p) * 56u;
}
__device__ __forceinline__ void tc_st8(uint32_t taddr, const uint32_t (&v)[8]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
      : "memory");
}
__device__ __forceinline__ void tc_ld8u(uint32_t taddr, uint32_t &v0, uint32_t &v1, uint32_t &v2,
                                        uint32_t &v3, uint32_t &v4, uint32_t &v5, uint32_t &v6,
                                        uint32_t &v7) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3), "=r"(v4), "=r"(v5), "=r"(v6), "=r"(v7)
               : "r"(taddr)
               : "memory");
}
__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// Widen this warp's seven A fragments of a resident page into its TMEM columns of the page
// (taddr = swa_addr); the caller retires the stores (wait::st) before its first load.
__device__ __forceinline__ void swa_store_page(uint32_t taddr, uint32_t page_s, int warp,
                                               int lane) {
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const uint4 a = lds_128(page_s + uint32_t(warp * 7 + i) * kFragBytes + uint32_t(lane) * 16u);
    const uint32_t v[8] = {f16x2_of_e4m3x2_h(a.x, 0), f16x2_of_e4m3x2_h(a.y, 0),
                           f16x2_of_e4m3x2_h(a.z, 0), f16x2_of_e4m3x2_h(a.w, 0),
                           f16x2_of_e4m3x2_h(a.x, 1), f16x2_of_e4m3x2_h(a.y, 1),
                           f16x2_of_e4m3x2_h(a.z, 1), f16x2_of_e4m3x2_h(a.w, 1)};
    tc_st8(taddr + 8u * uint32_t(i), v);
  }
}
// Groups [g0, g0 + ng) of a cached page into w (8 words per group; issued, the caller waits).
template <int ng>
__device__ __forceinline__ void swa_load(uint32_t taddr, int g0, uint32_t (&w)[32]) {
#pragma unroll
  for (int i = 0; i < ng; ++i)
    tc_ld8u(taddr + 8u * uint32_t(g0 + i), w[8 * i + 0], w[8 * i + 1], w[8 * i + 2], w[8 * i + 3],
            w[8 * i + 4], w[8 * i + 5], w[8 * i + 6], w[8 * i + 7]);
}
// Groups [g0, g0 + ng) of page p of a token tile on the cached widened words w (loaded and waited
// by the caller): shgu_page's products, scales and accumulation order. The groups' HMMA chains are
// issued interleaved (as in shdown_groups): every group's first (low-half) HMMA from zero, then
// every group's chained second one, then the scaled accumulations into run in group order. Each
// group's d is the same two HMMAs and run sees the same FMAs in the same order (bitwise the
// per-group loop), but the warp does not stall on each HMMA's predecessor and on the previous
// group's accumulation before the next group's first HMMA issues.
template <int ng>
__device__ __forceinline__ void swa_mma(const uint32_t (&w)[32], int g0, const uint32_t (&b0)[7],
                                        const uint32_t (&b1)[7], uint32_t scl_s, int p,
                                        const float (&sal)[7], const float (&sah)[7], int warp,
                                        int lane, float (&run)[4]) {
  const float z = 0.f;
  float d[ng][4];
#pragma unroll
  for (int i = 0; i < ng; ++i) {
    const int g = g0 + i;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                 : "=f"(d[i][0]), "=f"(d[i][1]), "=f"(d[i][2]), "=f"(d[i][3])
                 : "r"(w[8 * i + 0]), "r"(w[8 * i + 1]), "r"(w[8 * i + 2]), "r"(w[8 * i + 3]),
                   "r"(f16x2_of_e4m3x2_h(b0[g], 0)), "r"(f16x2_of_e4m3x2_h(b1[g], 0)), "f"(z));
  }
#pragma unroll
  for (int i = 0; i < ng; ++i) {
    const int g = g0 + i;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                 : "r"(w[8 * i + 4]), "r"(w[8 * i + 5]), "r"(w[8 * i + 6]), "r"(w[8 * i + 7]),
                   "r"(f16x2_of_e4m3x2_h(b0[g], 1)), "r"(f16x2_of_e4m3x2_h(b1[g], 1)));
  }
#pragma unroll
  for (int i = 0; i < ng; ++i) {
    const int g = g0 + i;
    // the FP32 B scale pair of group 56 p + 7 warp + g for this lane's token pair (kSbF32Off)
    const uint2 sb =
        lds_64(scl_s + (uint32_t(p * kGuPageGroups + warp * 7 + g) * 4u + uint32_t(lane & 3)) * 8u);
    scaled_accumulate_quad(run, d[i], sal[g], sah[g], __uint_as_float(sb.x), __uint_as_float(sb.y));
  }
}
// The shared GU units' second fold buffer: the fold region's tail past the FP32 B scale table
// (kSbF32Off). Token tiles alternate between the two buffers, so a tile's fold
// reduction (warps 0..1) needs no closing CTA barrier: buffer b is rewritten only by the tile after
// next, whose stores follow the next tile's post-MMA barrier, which the reducing warps pass after
// their reduction.
constexpr uint32_t kMxFoldBytes =
    uint32_t(kConsumerWarps) * kTokTile * 20u * 4u; // [8 warps][8 tokens][20 rows]
constexpr uint32_t kMxFold1Off = kFoldOff + kMxFoldBytes + 64u * 32u * 4u; // + 13312
static_assert(kMxFold1Off + kMxFoldBytes <= kFoldOff + kFoldBytes,
              "two shared GU fold buffers beside the FP32 B scale table");
__device__ __forceinline__ float *mx_fold(uint8_t *smem, int tile_idx) {
  return reinterpret_cast<float *>(smem + ((tile_idx & 1) ? kMxFold1Off : kFoldOff));
}
// The shared GU unit's FP32 B scale table (mx_scales_warp_f32): [group kG][token pair 4] FP32 pairs
// (32 B per group) in the fold region between the two fold buffers. Its later overlapping users
// (the Down fold banks; the second Down image buffer's async copies) follow the GU phase end's
// consumer barrier and proxy fence.
constexpr uint32_t kSbF32Off = kFoldOff + kMxFoldBytes;
static_assert(kSbF32Off + uint32_t(kG) * 32u <= kMxFold1Off && kSbF32Off % 16u == 0u,
              "the FP32 B scale table fits between the two fold buffers");
// The token tile's B scale table for the shared GU page loops (swa_mma, shgu_page): lane l < 28
// writes group 56 (l / 7) + 7 warp + l % 7's eight token scales as FP32 words (the UE8M0 scale's
// BF16 bits << 16: its exact value; zero for tokens k >= m) at kSbF32Off + 32 g, so token pair t's
// (2 t, 2 t + 1) factors are one 8-B load and the page loops need no per-group unpacking. A leading
// and a trailing __syncwarp: the warp's other lanes' reads of the previous tile's entries precede
// the rewrite; the rewrite precedes this tile's reads.
__device__ __forceinline__ void mx_scales_warp_f32(uint8_t *smem, int warp, int lane, int m,
                                                   uint32_t table_off = kSbF32Off) {
  static_assert(kGuPageGroups == 7 * kConsumerWarps && kGuPages * kGuPageGroups == kG &&
                    kGuPages * 7 <= 32 && kTokTile == 8,
                "warp w's groups: 56 p + 7 w + i, one per lane, eight tokens per 32-B row");
  __syncwarp();
  if (lane < kGuPages * 7) {
    const int g = (lane / 7) * kGuPageGroups + warp * 7 + lane % 7;
    const uint32_t raw_s = smem_u32(smem + kXsRawOff) + uint32_t(g);
    uint32_t w[kTokTile];
#pragma unroll
    for (int k = 0; k < kTokTile; ++k)
      w[k] = k < m ? ue8m0_byte_to_bf16_bits(lds_u8(raw_s + uint32_t(k) * uint32_t(kG))) << 16 : 0u;
    const uint32_t dst = smem_u32(smem + table_off) + uint32_t(g) * 32u;
    sts_128(dst, make_uint4(w[0], w[1], w[2], w[3]));
    sts_128(dst + 16u, make_uint4(w[4], w[5], w[6], w[7]));
  }
  __syncwarp();
}
// One CTA barrier per token tile, the fold reduction of a token tile deferred behind the next
// tile's barrier (below).
template <bool kAll4 = false>
__device__ __forceinline__ void
shgu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, int tile, int blk, uint8_t *smem,
                   int tid, int lane, int warp, uint32_t mma_bar_s, uint32_t sfa_bar_s,
                   uint32_t xq_bar_s, uint32_t &xq_use, int t1, uint32_t tmem) {
  // Token tiles t0 .. t1 - 1 of the unit: the router blocks from blk up to t1 -- one block, a
  // block and a merged tail block (shgu_blocks, t1 = N), or, with whole-range units (N <= 144,
  // shgu_unit_tokens), every router block of the call (three at N = 136 .. 144, t1 = N).
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock;
  // Stage token tile tt on xq_bar (tid 0, two copies): the eight pitched xq rows, consecutive at
  // the staging pitch (kActStride == kXqPitch, written by NORM), then the eight tokens' scales.
  // Tile tt + 8 is staged as soon as every warp holds tile tt's B fragments in registers
  // (shgu_b_cache, then the consumer barrier), so its copies land while tile tt's MMAs, fold and
  // SwiGLU run.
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
  // The four pages (full barriers of ring items item0 .. item0 + 3), then this warp's A scales of
  // the four pages as FP32 factors, held for the unit's token tiles.
  float sal[kGuPages][7], sah[kGuPages][7];
  // Pages 0..kSwPages - 1 also widened into this warp's TMEM columns (swa_*). The
  // tcgen05.st follow the columns' previous accesses: the pending routed unit's MMAs (SFA / SFB
  // banks; retired by the caller's gu_pend_quiesce: mbarrier wait, fence::before_thread_sync,
  // consumer barrier) or a previous shared unit's loads (its fence::before_thread_sync and
  // closing barrier), and this thread's fence::after_thread_sync here.
  tc_fence_after();
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    mbar_wait(cons.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
              (item / uint32_t(kRingSlots)) & 1u);
    const uint32_t page_s = cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes;
    shgu_page_scales(page_s, warp, lane, sal[p], sah[p]);
    if constexpr (kAll4)
      swa_store_page(swa_addr4(tmem, warp, p), page_s, warp, lane);
    else if (p < kSwPages)
      swa_store_page(swa_addr(tmem, warp, p), page_s, warp, lane);
  }
  tc_wait_st(); // the cache is complete for this thread's cells (it alone reads them back)
  if constexpr (kAll4) {
    // Every page is cached (TMEM) and its A scales are in registers: the four slots are
    // dead once every thread's generic reads of them are done (this barrier), so they are released
    // now (warps 4..7 lane 0: sfa; tid 0: mma; the slots' only readers were these loads) and the
    // producer refills the ring for the next task while this unit's token tiles run.
    consumer_sync();
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t slot = (item0 + uint32_t(p)) % uint32_t(kRingSlots);
      if (warp >= 4 && lane == 0)
        mbar_arrive(sfa_bar_s + slot * 8u);
      if (tid == 0)
        mbar_arrive(mma_bar_s + slot * 8u);
    }
  }
  constexpr int kFoldRows = 16 + 4;
  // The fold reduction of token tile tt (warps 0..1: the gate / up sums over the eight warps in
  // warp order, SwiGLU, the a_s stores of its eight tokens) from fold buffer fold_tt.
  const auto reduce = [&](int tt, const float *fold_tt) {
    if (tid < kTokTile * 8) {
      const int tok = tid / 8, ch = tid % 8;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int off = (w * kTokTile + tok) * kFoldRows + ch;
        gate = __fadd_rn(gate, fold_tt[off]);
        up = __fadd_rn(up, fold_tt[off + 8]);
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
  };
  // One CTA barrier per token tile: the barrier after the B fragments' loads (every warp's B
  // fragments of tile tt in registers, so tile tt + 8 may be staged) also orders every warp's fold
  // stores of tile tt - 8 (they precede it in each warp's program order) before the reduction of
  // tile tt - 8, which runs right behind it. Fold buffers alternate (mx_fold): buffer b is
  // rewritten by tile tt + 8's store_partial, after the barrier of tile tt + 8, which the reducing
  // warps pass only after their reduction of tile tt - 8 (program order). The last tile closes with
  // two barriers: its page reads before the slot release (and its fold stores before its
  // reduction), then its a_s stores before the caller's block-word arrival.
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    const bool last = tt + kTokTile >= t1;
    const int ti = (tt - t0) / kTokTile;
    float *fold = mx_fold(smem, ti);
    mbar_wait(xq_bar_s, xq_use & 1u);
    ++xq_use;
    uint32_t b0[kGuPages][7], b1[kGuPages][7];
    // The B fragments' loads first (independent of the scale table), then this warp's FP32 scale
    // conversion while they are in flight.
    shgu_b_cache(smem_u32(smem + kBigOff), warp, lane, b0, b1);
    mx_scales_warp_f32(smem, warp, lane, kTokTile);
    // Every warp's B fragments are in registers: the rows and raw scales of this tile are dead, so
    // the next tile's copies may overwrite them (the FP32 scale table at kSbF32Off lies past the
    // staging rows and is rewritten only by each warp's own next mx_scales_warp_f32).
    consumer_sync();
    if (tt + kTokTile < t1)
      stage(tt + kTokTile);
    if (ti > 0)
      reduce(tt - kTokTile, mx_fold(smem, ti - 1)); // the previous tile's fold (see above)
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    // Pages 0..2 on the widened cache in half pages (groups 0..3, then 4..6): the next half's
    // words load while the current half's MMAs run (two register buffers; wait::ld retires
    // every earlier load of this thread). Page 3 from the resident ring slot.
    static_assert(kSwPages == 3, "the three-page widened loop");
    constexpr int kNp = kAll4 ? kGuPages : kSwPages; // pages on the widened cache (swa_addr4: 4)
    const auto sw_at = [&](int p) {
      return kAll4 ? swa_addr4(tmem, warp, p) : swa_addr(tmem, warp, p);
    };
    const uint32_t scl_s = smem_u32(smem + kSbF32Off); // the FP32 B scale table
    uint32_t wa[32], wb[32];
    swa_load<4>(sw_at(0), 0, wa);
    tc_wait_ld();
#pragma unroll
    for (int p = 0; p < kNp; ++p) {
      swa_load<3>(sw_at(p), 4, wb);
      swa_mma<4>(wa, 0, b0[p], b1[p], scl_s, p, sal[p], sah[p], warp, lane, run);
      tc_wait_ld();
      if (p + 1 < kNp)
        swa_load<4>(sw_at(p + 1), 0, wa);
      swa_mma<3>(wb, 4, b0[p], b1[p], scl_s, p, sal[p], sah[p], warp, lane, run);
      if (p + 1 < kNp)
        tc_wait_ld();
    }
    if constexpr (!kAll4) {
      const uint32_t item = item0 + uint32_t(kSwPages);
      shgu_page(cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes, b0[kSwPages],
                b1[kSwPages], scl_s, kSwPages, sal[kSwPages], sah[kSwPages], warp, lane, run);
    }
    store_partial(fold, kFoldRows, warp, 0, lane, run);
    if (last) {
      // Every widened-cache load of this thread is retired (its wait::ld above): the fence orders
      // them before the barrier, behind which the next TMEM users (the next routed unit's SFA / SFB
      // stores and MMAs, after their fence::after_thread_sync) overwrite the columns.
      tc_fence_before();
      consumer_sync();
      // Release the four slots as soon as the last tile's MMAs are done (every warp passed the
      // barrier above after its page reads): the producer refills them while the last fold
      // reduction runs (with the four-page cache: already released behind the widening).
      if constexpr (!kAll4) {
#pragma unroll
        for (int p = 0; p < kGuPages; ++p) {
          const uint32_t slot = (item0 + uint32_t(p)) % uint32_t(kRingSlots);
          if (warp >= 4 && lane == 0)
            mbar_arrive(sfa_bar_s + slot * 8u);
          if (tid == 0)
            mbar_arrive(mma_bar_s + slot * 8u);
        }
      }
      reduce(tt, fold);
      // The last tile's reduction (warps 0..1: its a_s stores, published by the caller's tid 0
      // after this barrier) and the fold are closed by a CTA barrier.
      consumer_sync();
    }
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
// The banks sit at the top of the fold region (the Down phase's only use of it besides the second
// routed Down image buffer below them; the GU phase's fold users are done before either is written:
// gudone / the task order).
constexpr uint32_t kDnFoldOff = kFoldOff + kFoldBytes - 2u * kDnFoldBankBytes;
static_assert(kDnImgSmemOff1 + uint32_t(arena::kDnImgBytes) <= kDnFoldOff &&
                  kDnFoldOff >= kFoldOff && kDnFoldOff % 16u == 0u,
              "the second Down image buffer ends below the Down fold banks");
__device__ __forceinline__ float *dn_fold(uint8_t *smem, int tile_idx) {
  return reinterpret_cast<float *>(smem + kDnFoldOff + uint32_t(tile_idx & 1) * kDnFoldBankBytes);
}
// kSlots / kPitch: the ring view the unit's items use (the six-slot view, item count pitem =
// item5), ring_s / full_s its slots and full barriers.
template <int kSlots, uint32_t kPitch>
__device__ __forceinline__ void shdown_unit_producer(Producer &prod, uint32_t &pitem,
                                                     uint32_t ring_s, uint32_t full_s,
                                                     const Args &a, int page, uint32_t mma_bar_s,
                                                     uint32_t gsfull_bar_s, uint32_t sfa_bar_s) {
  const uint8_t *base = a.sh_down_pages + size_t(page) * kDownKPages * kDownPageBytes;
  const uint32_t item0 = pitem;
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    const uint32_t slot = item % uint32_t(kSlots), use = item / uint32_t(kSlots);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(full_s + slot * 8u, kDownPageBytes);
    bulk_g2s_hint(ring_s + slot * kPitch, base + size_t(h) * kDownPageBytes, kDownPageBytes,
                  full_s + slot * 8u, prod.policy);
  }
  pitem += uint32_t(kDownKPages);
}
// One MXFP8 Down half page (64 rows x K320) of eight tokens without the slot release
// (down_page<true> otherwise): warp (tile = warp / 2, groups g0 .. g0 + 4). The page's A fragments
// and scale words do not depend on the token tile: shdown_page_frags loads them once per unit,
// shdown_page_mma runs one token tile on them (down_page's arithmetic and order). The e4m3 k32 MMA
// from zero as its own sm_103a expansion on A widened ONCE per unit (the f16 mirror of the
// instruction): ptxas expands mma.sync.m16n8k32 e4m3 into the f16x2 widening (F2FP) of the LOW and
// HIGH 16-bit halves of every 32-bit operand word, HMMA.16816.F32 of the low halves from zero,
// HMMA.16816.F32 of the high halves chained on it, and the accumulator (here zero) added last. The
// shared Down unit's A fragments (the warp's 5 groups of each half page) and scale words are the
// same for every token tile of the unit, so their halves are widened once per unit (AWide) instead
// of once per token tile; per token tile only the B words' halves are widened. Same operands, same
// grouping and the same HMMA chain as the instruction (its final add of the zero accumulator is an
// identity here: the chain started from +0 never yields -0, so 0 + c == c bit for bit; see
// shdown_groups): bitwise qmma_zero.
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
// unit). Groups i0 .. i0 + N - 1 of a half page: the e4m3 k32 product of each group as its two f16
// HMMAs on the unit's widened A (the low code halves' HMMA from zero, the high halves' HMMA chained
// onto it, without the closing add of the zero accumulator: the chain started from +0 never yields
// -0, so 0 + c == c bit for bit) issued interleaved -- every group's low HMMA, then every group's
// high HMMA -- so a group's high HMMA waits its low result behind the other groups' issue instead
// of stalling the warp (the HMMAs are asm volatile: issued in program order); then the scaled
// accumulations in group order. Bitwise the per-group loop (same HMMAs, operands, chains and FP32
// accumulation order).
template <int N>
__device__ __forceinline__ void shdown_groups(const AWide (&aw)[5], const float (&sal)[5],
                                              const float (&sah)[5], const uint32_t (&b0)[5],
                                              const uint32_t (&b1)[5], const uint32_t (&sb)[5],
                                              int i0, float (&run)[4]) {
  const float z = 0.f;
  float d[N][4];
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int i = i0 + k;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                 : "=f"(d[k][0]), "=f"(d[k][1]), "=f"(d[k][2]), "=f"(d[k][3])
                 : "r"(aw[i].lo[0]), "r"(aw[i].lo[1]), "r"(aw[i].lo[2]), "r"(aw[i].lo[3]),
                   "r"(f16x2_of_e4m3x2(b0[i], 0)), "r"(f16x2_of_e4m3x2(b1[i], 0)), "f"(z));
  }
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int i = i0 + k;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[k][0]), "+f"(d[k][1]), "+f"(d[k][2]), "+f"(d[k][3])
                 : "r"(aw[i].hi[0]), "r"(aw[i].hi[1]), "r"(aw[i].hi[2]), "r"(aw[i].hi[3]),
                   "r"(f16x2_of_e4m3x2(b0[i], 1)), "r"(f16x2_of_e4m3x2(b1[i], 1)));
  }
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const int i = i0 + k;
    scaled_accumulate_quad(run, d[k], sal[i], sah[i], __uint_as_float(sb[i] << 16),
                           __uint_as_float(sb[i] & 0xffff0000u));
  }
}
__device__ __forceinline__ void shdown_page_mma(const AWide (&aw)[5], const float (&sal)[5],
                                                const float (&sah)[5], const uint32_t (&b0)[5],
                                                const uint32_t (&b1)[5], const uint32_t (&sb)[5],
                                                float (&run)[4]) {
  // Groups 0..2, then 3..4, interleaved (shdown_groups): bitwise the per-group loop.
  shdown_groups<3>(aw, sal, sah, b0, b1, sb, 0, run);
  shdown_groups<2>(aw, sal, sah, b0, b1, sb, 3, run);
}
// The A scale pairs of a Down unit's groups as the FP32 row factors (rows g / g + 8), once per
// unit.
__device__ __forceinline__ void dn_scale_rows(const uint32_t (&sc)[kDownKPages][5],
                                              float (&sal)[kDownKPages][5],
                                              float (&sah)[kDownKPages][5]) {
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      sal[h][i] = __uint_as_float(sc[h][i] << 16);
      sah[h][i] = __uint_as_float(sc[h][i] & 0xffff0000u);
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
__shared__ uint32_t gb_lastarr;
// After a shared GU unit of block blk (its a_s stores precede the unit consumer's closing
// barrier): one acq_rel arrival on the block word (kCntShQ, reserved for this, reset at
// exit); the arrival returning kShQDoneTarget - 1 (the block's last unit; the RMW chain's release
// sequence orders every unit's a_s stores before it) quantises the block's image and releases it
// (kShQImgTarget). All consumer threads.
__device__ __forceinline__ void sh_block_arrive(const Args &a, uint8_t *arena, int blk, int tid) {
  if (tid == 0)
    gb_lastarr = atom_add_acq_rel_gpu(sh_q_word(arena, blk), 1u);
  consumer_sync();
  if (gb_lastarr != kShQDoneTarget - 1u)
    return;
  sh_block_quant(a, arena, blk, tid);
  consumer_sync();
  if (tid == 0)
    red_release_gpu_add(sh_q_word(arena, blk), 1u);
  // The block's pitched MXFP8 input rows are dead -- their only
  // readers, the shared GU units' staging copies, completed before each unit's arrival on this word
  // (this thread's acq_rel arrival observed all 80) -- so the 128-B lines wholly inside each
  // token's kH code bytes (NORM rewrites them all before any read next call; pad / boundary lines
  // kept) are dropped from L2 instead of written back.
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  constexpr int kLpt = kH / 128; // 56
#pragma unroll 1
  for (int i = tid; i < n * kLpt; i += kConsumerThreads) {
    const size_t xs = arena::xq_pitched_off(t0 + i / kLpt);
    const size_t ln = ((xs + 127u) & ~size_t(127)) + size_t(i % kLpt) * 128u;
    if (ln + 128u <= xs + size_t(kH))
      l2_discard(arena + ln);
  }
  // ... and the block's kXqScales rows (same readers), whole lines.
  const size_t s0 = (m3moe::arena::kXqScales + size_t(t0) * kG + 127u) & ~size_t(127),
               s1 = (m3moe::arena::kXqScales + size_t(t0 + n) * kG) & ~size_t(127);
  for (size_t l = s0 + size_t(tid) * 128u; l < s1; l += size_t(kConsumerThreads) * 128u)
    l2_discard(arena + l);
}
// The NVFP4 shared Down unit's block image, issued by the PRODUCER (producer_lane) so that its copy
// overlaps the CTA's previous task instead of opening the unit: the block word's release acquired
// (relaxed poll + fence.acquire.gpu), the acquired generic writes ordered before the copies'
// async-proxy reads (fence.proxy.async.global), then rows 0 .. n - 1 and the scale block on the
// image barrier (kShDnImgBarOff, one phase per copied image). The caller orders the staging rows'
// previous readers before it (the GU phase's end, gudone; the CTA's previous shared Down unit, its
// task release when it was the task right before; any earlier one, send()'s wait for task k - 2).
__device__ __forceinline__ void shdn_img_issue(const Args &a, uint8_t *arena, uint8_t *smem,
                                               int blk) {
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  uint32_t *const w = sh_q_word(arena, blk);
  while (static_cast<int32_t>(ld_relaxed_gpu(w) - kShQImgTarget) < 0)
    __nanosleep(32);
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  const uint8_t *img = arena + arena::sh_q_off(blk);
  constexpr uint32_t kSclBytes = uint32_t(kRoutedFGroups) * kRouterBlock * 2u;
  const uint32_t bar = smem_u32(smem + kShDnImgBarOff);
  mbar_arrive_expect_tx(bar, uint32_t(n) * moe::kDownActStride + kSclBytes);
  bulk_g2s(smem_u32(smem + kShQOff), img, uint32_t(n) * moe::kDownActStride, bar);
  bulk_g2s(smem_u32(smem + kShSclOff), img + arena::kDnQmxSclRel, kSclBytes, bar);
}
template <int kSlots, uint32_t kPitch>
__device__ __forceinline__ void
shdown_unit_consumer(uint32_t &citem, uint32_t ring_s, uint32_t full_s, const Args &a,
                     uint8_t *arena, int page, int blk, uint8_t *smem, int tid, int lane, int warp,
                     uint32_t mma_bar_s, uint32_t sfa_bar_s, uint32_t img_bar_s, uint32_t &img_use,
                     int &img_blk) {
  const uint32_t item0 = citem;
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  // The block's image (released on its word: every shared GU unit of the block done, then
  // quantised) in the staging rows / scale words: the producer issues its copy (shdn_img_issue) on
  // img_bar unless the staging rows already hold it (img_blk == blk: this CTA's previous shared
  // Down unit, the same rule and unit order in the producer); the consumer waits its phase below.
  const bool reuse = img_blk == blk;
  img_blk = blk;
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    mbar_wait(full_s + (item % uint32_t(kSlots)) * 8u, (item / uint32_t(kSlots)) & 1u);
  }
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint4 af[kDownKPages][5];
  uint32_t sw[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
    shdown_page_frags(ring_s + ((item0 + uint32_t(h)) % uint32_t(kSlots)) * kPitch, tile, g0, lane,
                      af[h], sw[h]);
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
  float sal[kDownKPages][5], sah[kDownKPages][5];
  dn_scale_rows(sc, sal, sah);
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
      shdown_page_mma(aw[h], sal[h], sah[h], b0[h], b1[h], sb[h], run);
    const int tok0 = 2 * (lane & 3), row0 = tile * 16 + (lane >> 2);
    float *dst = fold + (warp & 1) * kSharedDownHalfFloats + tok0 * kSharedDownFoldStride + row0;
    dst[0] = run[0];
    dst[kSharedDownFoldStride] = run[1];
    dst[8] = run[2];
    dst[kSharedDownFoldStride + 8] = run[3];
    // The first token tile closes with a CTA barrier (every warp's page reads precede it: the two
    // slots are released below); the others with their warp pair's barrier (ids 8 + tile, 64
    // threads): tile t's fold rows are written and reduced by warps 2 t, 2 t + 1 only.
    if (k0 == 0)
      consumer_sync();
    else
      named_sync(8 + tile, 64);
    // The last token tile: every thread's generic reads of the staging rows (the block image's B
    // fragments and scale words, all tiles) are done (their values went into the MMAs above): proxy
    // fence here, behind the barrier (its earlier stores have long retired) and ahead of the
    // closing barriers and task release, behind which a later image copy (async proxy) overwrites
    // the rows.
    if (k0 + kTokTile >= n)
      fence_proxy_async();
    if (k0 == 0) {
      // The two half pages' slots return after the first token tile: the page reads of every warp
      // (its A fragments and scale words, shdown_page_frags, kept in registers for the unit)
      // precede the barrier above, so the producer streams the next unit's pages while the
      // remaining token tiles run.
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h) {
        const uint32_t slot = (item0 + uint32_t(h)) % uint32_t(kSlots);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_bar_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_bar_s + slot * 8u);
      }
    }
    {
      // One token k and row pair r, r + 1 per thread (8 x 32 = 256): the same (0 + p0) + p1 per
      // row, two adjacent rows per 8-B load / store.
      static_assert(kTokTile * kDownRowsPerPage == 2 * kConsumerThreads && kDownRowsPerPage == 64 &&
                        kSharedDownFoldStride % 2 == 0 && kSharedDownHalfFloats % 2 == 0,
                    "a row pair per consumer thread");
      // The warp pair's tile: thread i = tid & 63 of the pair -> token i / 8, rows tile 16 + 2 (i %
      // 8),
      // + 1 (the same sums, rows and addresses as one row pair per consumer thread).
      const int k = (tid & 63) >> 3, r = tile * 16 + (tid & 7) * 2;
      if (k0 + k < n) {
        const float2 p0 = *reinterpret_cast<const float2 *>(fold + k * kSharedDownFoldStride + r);
        const float2 p1 = *reinterpret_cast<const float2 *>(fold + kSharedDownHalfFloats +
                                                            k * kSharedDownFoldStride + r);
        // FIN reads, then discards, these rows (partial_keep_policy).
        st_partial_f32x2(reinterpret_cast<float *>(arena + arena::sh_partial_off(t0 + k0 + k)) +
                             page * kDownRowsPerPage + r,
                         make_float2(__fadd_rn(__fadd_rn(0.f, p0.x), p1.x),
                                     __fadd_rn(__fadd_rn(0.f, p0.y), p1.y)),
                         partial_keep_policy());
      }
    }
    // No closing barrier: the next token tile folds into the other bank; bank b is rewritten two
    // tiles later by the same warp pair, behind the next tile's post-fold (pair or CTA) barrier,
    // which both warps reach after their reads of bank b. The unit's sh_partial stores are ordered
    // before the block word's release by the caller's barrier.
  }
  citem += uint32_t(kDownKPages);
}

// A shared Down unit takes its block's image whole into the staging rows and scale words: the
// rows [64][kDownActStride], then the BF16 scale words at kDnQmxSclRel.
static_assert(kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u ==
                      kShQOff + uint32_t(arena::kDnQmxBytes) &&
                  uint32_t(moe::kDownActStride) == uint32_t(kMoeActQRowStride),
              "a block image is the staging rows and scale words, contiguous");

// ---- FIN task: token t, owner slices o0 .. o1 - 1 -> this rank's pre-merged RS records ----------
// m[r] = (((p0 w0 + p1 w1) + p2 w2) + p3 w3) + sh (FP32, the selections in order, the shared
// expert last; sh = +0 in a layer without a shared expert) for the rows of the token, as
// kRsRecPerSlice records of three values per owner slice o into owner o's inbox1 slot of this rank.
// A task waits the token's Down pieces and, with a shared expert, its block's kShDownUnitsPerBlock
// shared Down units (both counters polled together).
// The consumers' FIN tasks stage their rows by bulk copy, pipelined over two staging buffers. The
// owner range o0 .. o1 -
// 1 of a task is the contiguous row range [o0 kOwnerRows, o1 kOwnerRows) of each 7168-row partial
// (fin_parts = 2: four owner slices, 3584 rows). Task k of the CTA's FIN loop is staged in buffer
// b = k & 1: selection s of its four Down partials at kFinStageOff + b kFinStageBufBytes + s x rows
// x 4 (ring region), its shared partial at kFinShStageOff + b kFinShBufBytes (big region), on the
// buffer's barrier (b = 0: kFinBarOff, b = 1: kFinBar1Off; phase (k >> 1) & 1), its route weights
// at kFinWOff + 16 b. tid 0 (fin_stage) stages task k + 1 while warps 1..7 form task k's RS records
// from shared memory (fin_records: the chain above per row, one 16-B st_rec per record, a single
// writer per record), so a task's acquire
// round trip and copy latency overlap the previous task's records instead of preceding its own.
constexpr uint32_t kFinStageOff = moe::kRingOff;
constexpr uint32_t kFinShStageOff = moe::kBigOff;
constexpr uint32_t kFinStageBufBytes = uint32_t(kTopExperts) * uint32_t(kH / 2) * 4u; // 57344
constexpr uint32_t kFinShBufBytes = uint32_t(kH / 2) * 4u;                            // 14336
static_assert(2u * kFinStageBufBytes <= m3moe::kRingBytes &&
                  2u * kFinShBufBytes <= moe::kBigBytes && kFinStageOff % 128u == 0u &&
                  kFinShStageOff % 128u == 0u && kFinStageBufBytes % 128u == 0u &&
                  kFinShBufBytes % 128u == 0u && (uint32_t(kOwnerRows) * 4u) % 16u == 0u &&
                  kWorld % 2 == 0,
              "two staging buffers of a half-token FIN task fit the ring and big regions");
// tid 0: the staging of FIN task (t, o0 .. o1 - 1) into buffer buf. The token's route records (two
// epoch-tagged 16-B records written by ROUTE, each read with one 16-B load and checked against the
// call's epoch) and its piece / shared-block words are loaded together; the words are polled
// (relaxed) to their targets, then fence.acquire.gpu (the acquire of the Down units' releases,
// which cover the partial rows) and fence.proxy.async.global (the acquired generic writes before
// this thread's async-proxy reads), then the buffer's expect_tx and bulk copies; the weights go to
// kFinWOff + 16 buf (read by warps 1..7 behind the caller's next barrier).
__device__ __forceinline__ void fin_stage(uint8_t *arena, uint32_t epoch, int t, int o0, int o1,
                                          uint32_t down_pieces, bool shared, uint8_t *smem,
                                          uint32_t buf) {
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0, hi0, lo1, hi1;
  ld_rec(rr, lo0, hi0);
  ld_rec(rr + 16, lo1, hi1);
  const uint32_t sh_units = shared ? uint32_t(kShDownUnitsPerBlock) : 0u;
  for (;;) {
    const uint32_t d = ld_relaxed_gpu(down_tok_word(arena, t));
    const uint32_t sh = ld_relaxed_gpu(sh_blk_word(arena, t / kRouterBlock));
    if (static_cast<int32_t>(d - down_pieces) >= 0 && static_cast<int32_t>(sh - sh_units) >= 0)
      break;
    __nanosleep(32);
  }
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  const uint32_t rb = uint32_t((o1 - o0) * kOwnerRows) * 4u;
  const uint32_t bar = smem_u32(smem + (buf != 0u ? kFinBar1Off : kFinBarOff));
  mbar_arrive_expect_tx(bar, (shared ? 5u : 4u) * rb);
  const float *pp = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const uint32_t st = smem_u32(smem + kFinStageOff) + buf * kFinStageBufBytes;
#pragma unroll
  for (int sel = 0; sel < kTopExperts; ++sel)
    bulk_g2s(st + uint32_t(sel) * rb, pp + size_t(sel) * kH + size_t(o0) * kOwnerRows, rb, bar);
  if (shared)
    bulk_g2s(smem_u32(smem + kFinShStageOff) + buf * kFinShBufBytes,
             reinterpret_cast<const float *>(arena + arena::sh_partial_off(t)) +
                 size_t(o0) * kOwnerRows,
             rb, bar);
  while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
    __nanosleep(32);
    ld_rec(rr, lo0, hi0);
    ld_rec(rr + 16, lo1, hi1);
  }
  float *w = reinterpret_cast<float *>(smem + kFinWOff) + 4u * buf;
  w[0] = __uint_as_float(uint32_t(hi0));
  w[1] = __uint_as_float(uint32_t(lo1));
  w[2] = __uint_as_float(uint32_t(lo1 >> 32));
  w[3] = __uint_as_float(uint32_t(hi1));
}
// The loads fin_stage starts with (the two route records, the piece word and the shared-block word)
// are a FinSample: tid 0 takes the sample of a claimed-ahead task's token right behind its claim
// (fin_sample), one loop iteration before the task is staged, so the sample's round trip overlaps
// the CTA's barrier and a token that is already complete is staged without a poll round trip
// (fin_stage_sampled). The piece / shared-block words only grow within the call (the call's last
// leaver resets them after every FIN task of the call), so a sampled value at its target stays at
// it; fence.acquire.gpu follows the relaxed load that observed the target in this thread's program
// order (sample or re-poll alike), and the route records are re-loaded until both carry the call's
// epoch, as in fin_stage.
struct FinSample {
  uint64_t lo0, hi0, lo1, hi1;
  uint32_t d, sh;
};
__device__ __forceinline__ void fin_sample(uint8_t *arena, int t, FinSample &f) {
  const uint8_t *rr = arena + arena::route_off(t);
  ld_rec(rr, f.lo0, f.hi0);
  ld_rec(rr + 16, f.lo1, f.hi1);
  f.d = ld_relaxed_gpu(down_tok_word(arena, t));
  f.sh = ld_relaxed_gpu(sh_blk_word(arena, t / kRouterBlock));
}
__device__ __forceinline__ void fin_stage_sampled(uint8_t *arena, uint32_t epoch, int t, int o0,
                                                  int o1, uint32_t down_pieces, bool shared,
                                                  uint8_t *smem, uint32_t buf, const FinSample &f) {
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0 = f.lo0, hi0 = f.hi0, lo1 = f.lo1, hi1 = f.hi1;
  const uint32_t sh_units = shared ? uint32_t(kShDownUnitsPerBlock) : 0u;
  uint32_t d = f.d, sh = f.sh;
  while (static_cast<int32_t>(d - down_pieces) < 0 || static_cast<int32_t>(sh - sh_units) < 0) {
    __nanosleep(32);
    d = ld_relaxed_gpu(down_tok_word(arena, t));
    sh = ld_relaxed_gpu(sh_blk_word(arena, t / kRouterBlock));
  }
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  const uint32_t rb = uint32_t((o1 - o0) * kOwnerRows) * 4u;
  const uint32_t bar = smem_u32(smem + (buf != 0u ? kFinBar1Off : kFinBarOff));
  mbar_arrive_expect_tx(bar, (shared ? 5u : 4u) * rb);
  const float *pp = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const uint32_t st = smem_u32(smem + kFinStageOff) + buf * kFinStageBufBytes;
#pragma unroll
  for (int sel = 0; sel < kTopExperts; ++sel)
    bulk_g2s(st + uint32_t(sel) * rb, pp + size_t(sel) * kH + size_t(o0) * kOwnerRows, rb, bar);
  if (shared)
    bulk_g2s(smem_u32(smem + kFinShStageOff) + buf * kFinShBufBytes,
             reinterpret_cast<const float *>(arena + arena::sh_partial_off(t)) +
                 size_t(o0) * kOwnerRows,
             rb, bar);
  while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
    __nanosleep(32);
    ld_rec(rr, lo0, hi0);
    ld_rec(rr + 16, lo1, hi1);
  }
  float *w = reinterpret_cast<float *>(smem + kFinWOff) + 4u * buf;
  w[0] = __uint_as_float(uint32_t(hi0));
  w[1] = __uint_as_float(uint32_t(lo1));
  w[2] = __uint_as_float(uint32_t(lo1 >> 32));
  w[3] = __uint_as_float(uint32_t(hi1));
}
// Warps 1..7 (rt = tid - 32, nthreads = 224): FIN task (t, o0 .. o1 - 1)'s RS records from staging
// buffer buf (its barrier's phase `parity`), with the route weights tid 0 staged at kFinWOff + 16
// buf.
__device__ __forceinline__ void fin_records(const Args &a, uint32_t epoch, int t, int o0, int o1,
                                            int rt, int nthreads, bool shared, const uint8_t *smem,
                                            uint32_t buf, uint32_t parity) {
  const float *wv = reinterpret_cast<const float *>(smem + kFinWOff) + 4u * buf;
  const float w[4] = {wv[0], wv[1], wv[2], wv[3]};
  const int rows = (o1 - o0) * kOwnerRows;
  const float *ps = reinterpret_cast<const float *>(smem + kFinStageOff + buf * kFinStageBufBytes);
  const float *shs = reinterpret_cast<const float *>(smem + kFinShStageOff + buf * kFinShBufBytes);
  mbar_wait(smem_u32(smem + (buf != 0u ? kFinBar1Off : kFinBarOff)), parity);
  const int nrec = (o1 - o0) * kRsRecPerSlice;
#pragma unroll 1
  for (int r = rt; r < nrec; r += nthreads) {
    const int ol = r / kRsRecPerSlice, rec = r - ol * kRsRecPerSlice;
    float m[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int row = 3 * rec + i;
      m[i] = 0.f;
      if (row < kOwnerRows) {
        const int R = ol * kOwnerRows + row;
        float routed = __fmul_rn(ps[R], w[0]);
        routed = __fadd_rn(routed, __fmul_rn(ps[rows + R], w[1]));
        routed = __fadd_rn(routed, __fmul_rn(ps[2 * rows + R], w[2]));
        routed = __fadd_rn(routed, __fmul_rn(ps[3 * rows + R], w[3]));
        m[i] = __fadd_rn(routed, shared ? shs[R] : 0.f);
      }
    }
    st_rec(a.peers[o0 + ol] + arena::inbox1_off(epoch, a.rank, t, rec), __float_as_uint(m[0]),
           __float_as_uint(m[1]), __float_as_uint(m[2]), epoch);
  }
}
// Every consumer thread, behind the task's closing barrier: the rows of slices o0 .. o1 - 1 of the
// token's four Down partials and its shared partial are dead -- the owner ranges of a token's FIN
// tasks are disjoint and every slice is finalised once, so this task is their only reader, and its
// copies completed before that barrier (warps 1..7 waited the buffer's phase before arriving).
// Slice o of a partial is 28 whole 128-B lines.
__device__ __forceinline__ void fin_discard(uint8_t *arena, int t, int o0, int o1, bool shared,
                                            int tid) {
  constexpr int kSliceLines = kOwnerRows * 4 / 128;
  const int lines = (o1 - o0) * kSliceLines;
  const int parts = shared ? kTopExperts + 1 : kTopExperts;
  const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
  for (int i = tid; i < parts * lines; i += kConsumerThreads) {
    const int part = i / lines, l = i - part * lines;
    const uint8_t *base = part < kTopExperts ? reinterpret_cast<const uint8_t *>(p + part * kH)
                                             : reinterpret_cast<const uint8_t *>(sh);
    l2_discard(base + size_t(o0) * (kOwnerRows * 4) + size_t(l) * 128u);
  }
}

// The eight ranks' RS records of up to two records of a thread at once: the 2 x 8 source records
// are loaded together and re-polled until all carry the epoch; per record the fixed
// 8 -> 4 -> 2 -> 1 tree (f32x2 pairs for words 0 / 1, scalar word 2), one BF16 rounding.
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
                                          uint32_t *next = nullptr) {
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
  // The CTA's next OWNER ticket (the caller's prefetch), claimed only now that every record of this
  // token has arrived (the polls above, behind the barrier): no ticket is held while waiting.
  if (tid == 0 && next != nullptr)
    *next = claim(arena, kCntOwnerTicket);
  // (The token's inbox1 RS records are epoch-polled records, so they are not discarded from L2.)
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
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)),
                      rec, reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                      signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch,
                      ag_header_generation(own_lo[k]) ^ 1u);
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
  consumer_sync();
}

// ---- OWNER pair task (N > kGrid): tokens 2 u, 2 u + 1 on the CTA's two halves ----
// Each half (warps 4 h .. 4 h + 3, 128 threads, named barrier kOwnHalfBar0 + h) runs owner_tok's
// task for the whole slice of its token: the same records polled and summed (owner_poll_sum_x2's
// arithmetic per record, up to three records per thread in flight together), the same packets,
// headers, discards and rows; the half's hidden / sign rows at kFoldOff + h kOwnHalfSmem. N / 2 <=
// kGrid pair tickets: one claim per CTA, one wave (the single-token tasks took 1 + (N - 1) / kGrid
// waves). Bitwise owner_tok.
constexpr int kOwnHalfThreads = kConsumerThreads / 2;
constexpr int kOwnHalfBar0 = 13; // named barriers 13 / 14 (unused elsewhere)
constexpr int kOwnHalfRecs = (kRsRecPerSlice + kOwnHalfThreads - 1) / kOwnHalfThreads; // 3
constexpr int kOwnHalfRows = (kOwnerRows + kOwnHalfThreads - 1) / kOwnHalfThreads;     // 7
constexpr int kOwnHalfPub =
    (kWorld * kDownPagesPerSlice * kMoeAgPacketRecPerPage + kOwnHalfThreads - 1) /
    kOwnHalfThreads;                                                    // 8
constexpr uint32_t kOwnHalfSmem = uint32_t(kOwnerRows) * 2u + 32u * 4u; // hidden rows + sign words
static_assert(kOwnHalfRecs == 3 && kOwnHalfRows * kOwnHalfThreads == kOwnerRows &&
                  kOwnerRows % 64 == 0 && 2u * kOwnHalfSmem <= moe::kFoldBytes &&
                  kDownPagesPerSlice * 2 <= 32,
              "OWNER pair tasks: three records, seven whole-warp rows per thread; two halves' "
              "hidden / sign rows fit the fold region");
// owner_poll_sum_x2's poll and sum for up to NR records of a thread at once.
template <int NR>
__device__ __forceinline__ void owner_poll_sum_xn(const uint8_t *const (&base)[NR], int nrec,
                                                  size_t stride, uint32_t epoch,
                                                  float (&v)[NR][3]) {
  uint64_t lo[NR][kWorld], hi[NR][kWorld];
#pragma unroll
  for (int q = 0; q < NR; ++q)
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (q < nrec)
        ld_rec(base[q] + src * stride, lo[q][src], hi[q][src]);
      else
        hi[q][src] = uint64_t(epoch) << 32, lo[q][src] = 0u;
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int q = 0; q < NR; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        ok &= (uint32_t(hi[q][src] >> 32) == epoch);
    if (ok)
      break;
#pragma unroll
    for (int q = 0; q < NR; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        if (uint32_t(hi[q][src] >> 32) != epoch)
          ld_rec(base[q] + src * stride, lo[q][src], hi[q][src]);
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
  for (int q = 0; q < NR; ++q) {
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
// The half's task: token t, the whole owner slice (pages 0 .. kDownPagesPerSlice - 1), threads ht
// = tid & 127 of half h = tid >> 7.
__device__ __forceinline__ void owner_tok_half(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                               uint8_t *smem, int tid) {
  const int h = tid / kOwnHalfThreads, ht = tid % kOwnHalfThreads;
  const int bar = kOwnHalfBar0 + h;
  constexpr int nrows = kOwnerRows; // pages 0 .. kDownPagesPerSlice - 1: rows 0 .. 895
  uint16_t *hidden = reinterpret_cast<uint16_t *>(smem + kFoldOff + uint32_t(h) * kOwnHalfSmem);
  uint32_t *signs = reinterpret_cast<uint32_t *>(smem + kFoldOff + uint32_t(h) * kOwnHalfSmem +
                                                 uint32_t(kOwnerRows) * 2u);
  constexpr size_t kSrcStride = arena::inbox1_off(0u, 1, 0, 0) - arena::inbox1_off(0u, 0, 0, 0);
  constexpr int per_peer = kDownPagesPerSlice * kMoeAgPacketRecPerPage;
  uint64_t own_lo[kOwnHalfPub], own_hi[kOwnHalfPub];
#pragma unroll
  for (int k = 0; k < kOwnHalfPub; ++k) {
    const int idx = ht + k * kOwnHalfThreads;
    own_lo[k] = own_hi[k] = 0u;
    if (idx < kWorld * per_peer) {
      const int pl = (idx % per_peer) / kMoeAgPacketRecPerPage;
      ag_own_header_load(
          a.peers[a.rank] +
              arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pl) + kMoeAgRecPerPage),
          own_lo[k], own_hi[k]);
    }
  }
  // residual_out of the thread's rows i = ht + 128 k (NORM's rows, acquired before TABLE: the
  // kCntNormDone acquire and the barrier in front of build_table).
  uint16_t rw16[kOwnHalfRows];
  const size_t off0 = size_t(t) * kH + size_t(a.rank) * kOwnerRows;
#pragma unroll
  for (int k = 0; k < kOwnHalfRows; ++k)
    rw16[k] = __ldcg(reinterpret_cast<const unsigned short *>(a.residual_out) + off0 + ht +
                     k * kOwnHalfThreads);
  // Records ht + 128 q (q < 3, below kRsRecPerSlice) polled together.
  {
    const int nrec = ht + 2 * kOwnHalfThreads < kRsRecPerSlice ? 3 : 2;
    const uint8_t *const base[kOwnHalfRecs] = {
        arena + arena::inbox1_off(epoch, 0, t, ht),
        arena + arena::inbox1_off(epoch, 0, t, ht + kOwnHalfThreads),
        arena + arena::inbox1_off(epoch, 0, t, min(ht + 2 * kOwnHalfThreads, kRsRecPerSlice - 1))};
    float v[kOwnHalfRecs][3];
    owner_poll_sum_xn<kOwnHalfRecs>(base, nrec, kSrcStride, epoch, v);
#pragma unroll
    for (int q = 0; q < kOwnHalfRecs; ++q) {
      if (q < nrec) {
        const int r = 3 * (ht + q * kOwnHalfThreads);
#pragma unroll
        for (int c = 0; c < 3; ++c)
          if (r + c < nrows)
            hidden[r + c] = f32_to_bf16_bits(v[q][c]);
      }
    }
  }
  named_sync(bar, kOwnHalfThreads);
  // (No L2 discard of the token's epoch-polled RS records, as in owner_tok.) The sign words of the
  // pages' headers from rows i = ht + 128 k (whole warps).
#pragma unroll
  for (int k = 0; k < kOwnHalfRows; ++k) {
    const int i = ht + k * kOwnHalfThreads;
    const uint32_t m = __ballot_sync(0xffffffffu, (uint32_t(hidden[i]) >> 15) & 1u);
    if ((i & 31) == 0)
      signs[i >> 5] = ((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u);
  }
  named_sync(bar, kOwnHalfThreads);
#pragma unroll
  for (int k = 0; k < kOwnHalfPub; ++k) {
    const int idx = ht + k * kOwnHalfThreads;
    if (idx < kWorld * per_peer) {
      const int remote = idx / per_peer, r = idx - remote * per_peer;
      const int pl = r / kMoeAgPacketRecPerPage, rec = r - pl * kMoeAgPacketRecPerPage;
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pl)),
                      rec, reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                      signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch,
                      ag_header_generation(own_lo[k]) ^ 1u);
    }
  }
  // The own slice's rows i = ht + 128 k (hidden[] is read-only since the barrier above).
#pragma unroll
  for (int k = 0; k < kOwnHalfRows; ++k) {
    const int i = ht + k * kOwnHalfThreads;
    const uint16_t hbits = hidden[i];
    const size_t off = off0 + i;
    reinterpret_cast<uint16_t *>(a.hidden_states)[off] = hbits;
    const uint16_t obits = f32_to_bf16_bits(__fadd_rn(__uint_as_float(uint32_t(hbits) << 16),
                                                      __uint_as_float(uint32_t(rw16[k]) << 16)));
    reinterpret_cast<uint16_t *>(a.output)[off] = obits;
    if (a.aux_out != nullptr)
      reinterpret_cast<uint16_t *>(a.aux_out)[off] = obits;
  }
  named_sync(bar, kOwnHalfThreads);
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
    // residual_out: NORM's rows of this call (other CTAs; acquired before TABLE through
    // kCntNormDone): an L2-coherent load.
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
// handles any part count (P = 1 for N >= kGrid).
__device__ __forceinline__ int tail_parts(int n, int pmax) {
  const int p = kGrid / n > 1 ? kGrid / n : 1;
  return p < pmax ? p : pmax;
}

// ---- kernel body ----------------------------------------------------------------------------
constexpr uint32_t kTaskEnd = 0xffffffffu;
// Register split of the warp roles (setmaxnreg): the producer warps give up what the consumer warps
// take, within the CTA's launch allocation (168 per thread at kBlock threads): the producer
// warpgroup 72, the consumers 216 (the producer lane's loop state spills at 56, the consumers at
// 208). setmaxnreg acts per warpgroup: warps 8..11 share one value, warps 0..7 another.
constexpr int kRoleConsumerRegs = 216;
constexpr int kRoleProducerRegs = 72;
static_assert(kConsumerThreads * kRoleConsumerRegs + kProducerThreads * kRoleProducerRegs <=
                      168 * kBlock &&
                  kRoleConsumerRegs % 8 == 0 && kRoleProducerRegs % 8 == 0 &&
                  kRoleProducerRegs >= 24 && kRoleConsumerRegs <= 256,
              "the role split fits the launch allocation (setmaxnreg: multiples of 8)");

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
__shared__ __align__(8) uint64_t gb_rt_bar[2]; // router staging buffers 0 / 1
__shared__ __align__(8) uint64_t gb_tfull_bar[2];
__shared__ __align__(8) uint64_t gb_tfree_bar[2];
__shared__ __align__(8) uint64_t gb_table_bar;
__shared__ __align__(8) uint64_t gb_dnimg_bar;  // Down: the group's B image landed in shared memory
__shared__ __align__(8) uint64_t gb_gudone_bar; // consumers left the GU phase (image buffer free)
__shared__ TaskSlot gb_task[2];
__shared__ uint32_t gb_tmem;
__shared__ uint32_t gb_word;
// The FIN loop's task words: task k of the CTA's FIN loop is in gb_fin_task[k & 1]. tid 0 writes
// task k + 1's word in iteration k before that iteration's barrier; every consumer thread reads
// task k's word behind iteration k - 1's barrier and before iteration k's, so the word's next write
// (task k + 2's, in iteration k + 1, behind iteration k's barrier) follows every read of it.
__shared__ uint32_t gb_fin_task[2];

// The GU / Down unit spaces: R routed units (8 / 4 per group) and S shared-expert units
// (kGuTilesPerExpert / kDownPagesPerExpert per 64-token block), interleaved by unit_of_ticket (the
// same mapping in the producer and the consumers). The phase's first tickets alternate shared
// (even) / routed (odd) for m = min(S, R, head) pairs, then the remaining S - m shared units are
// spread evenly (Bresenham) over the first span8 / 8 of the remaining tickets: a shared GU unit
// parks its CTA's page stream (its pages stay resident for the unit), so instead of half the grid
// streaming no expert pages through a long alternating head, a few CTAs at a time run a shared unit
// and the rest keep the expert pages streaming; the shared units still end before the phase's last
// tickets (the shared Down units wait for their block's shared GU units, FIN for its block's shared
// Down units). GU phase: no alternating head (kGuHeadPairs = 0: the first routed units' weight
// pages stream right behind the TABLE (no PACK wait); the spread alone gives the first wave its
// share), span 8/8 (the shared units spread over the whole phase; 5/8 with whole-range shared GU
// units, N <= 144: shgu_unit_tokens, kGuSpan8Whole). Down phase: no alternating head; a routed-only
// lead (kDnLead below), then the shared units spread over kDnSpan8 / 8 = 7/8 of the remaining
// tickets, then the routed tail. Returns true for a shared unit; idx = the index in its kind
// (shared GU unit i = (tile i / ublk, block i % ublk), shared Down unit i = (page i / nblk, block i
// % nblk): both page-major, so a page's units are adjacent tickets and its bytes come from HBM
// once); routed and shared indices both increase with the ticket. A bijection of [0, S + R) onto
// [0, S) x {shared} + [0, R) x {routed} for every head and span8 in 1..8 (p2 >= s2 below).
constexpr uint32_t kGuHeadPairs = 0;
constexpr uint32_t kGuSpan8 = 8;
// 5/8 applies to every whole-range unit (N <= 144, B 17, 18); its reason (every block
// image waits for the last whole-range unit, so they must not reach the phase end) does not depend
// on B. Performance only.
constexpr uint32_t kGuSpan8Whole = 5; // whole-range shared GU units (N <= 144)
// With 64-token shared GU units (N > 144, B 19 .. 32) the NVFP4 GU phase opens with kGuLead64
// routed-only tickets (unit_of_ticket's lead, as the Down phase's dlead: routed units 0 .. L - 1
// first, then the same spread on (S, R - L); a bijection, routed units still in expert order), so
// the first waves' routed units read the pages the early hint and the ROUTE-time hints put into L2
// instead of sharing those waves with HMMA-bound shared units. Whole-range units (N <= 144) keep no
// lead (a lead moves their 5/8 spread later). A function of N (the unit form) and the ticket counts
// only, the same in every CTA / rank; a ticket order only, bitwise outputs. The lead follows
// shgu_unit_tokens' unit form.
constexpr uint32_t kGuLead64 = 3u * uint32_t(kGrid);
constexpr uint32_t kDnHeadPairs = 0u;
constexpr uint32_t kDnSpan8 = 7;
// Down phase lead: L = max(min(kDnLead, R / 4), g4) routed-only tickets first, g4 = the
// four-sibling units of dn_tiers' first tier, so every long unit
// is handed out before the first shared Down unit (every CTA arriving from the GU phase starts on a
// routed unit: a weight stream, and the carried GU epilogue's unit), then the S shared units spread
// over kDnSpan8 / 8 of the remaining tickets, then the routed tail. The lead takes routed units 0
// .. L - 1; the rest is the mapping above on (S, R - L) with routed indices shifted by L: still a
// bijection, both kinds' indices increasing with the ticket.
constexpr uint32_t kDnLead = 2u * uint32_t(kGrid);
__device__ __forceinline__ bool unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t &idx,
                                               uint32_t head, uint32_t span8, uint32_t lead = 0u) {
  lead = lead < R ? lead : R;
  if (u < lead) {
    idx = u;
    return false;
  }
  u -= lead;
  R -= lead;
  uint32_t m = S < R ? S : R;
  m = m < head ? m : head;
  if (u < 2u * m) {
    idx = u >> 1;
    if ((u & 1u) == 0u)
      return true;
    idx += lead;
    return false;
  }
  const uint32_t s2 = S - m, v = u - 2u * m;
  uint32_t p2 = (span8 * (s2 + (R - m))) / 8u; // the span of the spread shared units: p2 >= s2
  p2 = p2 > s2 ? p2 : s2;
  if (v < p2) {
    const uint32_t b0 = v * s2 / p2, b1 = (v + 1u) * s2 / p2; // shared tickets before v / v + 1
    if (b1 > b0) {
      idx = m + b0;
      return true;
    }
    idx = lead + m + (v - b0);
    return false;
  }
  idx = lead + m + (v - s2);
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
__device__ __forceinline__ uint32_t shared_down_units(int tokens, bool shared) {
  return shared
             ? uint32_t(kDownPagesPerExpert) * uint32_t((tokens + kRouterBlock - 1) / kRouterBlock)
             : 0u;
}
// Token blocks of the shared GU units: a last 64-token block of at most
// kShGuTailMerge tokens (N mod 64 in 1 .. 16: one or two token tiles) is merged into the previous
// block's units (one unit of tile i covers both blocks' token tiles, 9 or 10 of them), so the layer
// runs no shared GU unit whose ring switch, four page loads and staging serve one or two token
// tiles; such a unit arrives on both block words (each block word still counts one arrival per
// tile: kShQDoneTarget). Unit block b covers tokens [64 b, 64 (b + 1)), the last one up to N. A
// function of N only (the same in every CTA).
constexpr int kShGuTailMerge = 2 * kTokTile;
// When one unit covers every token (N <= 2 kRouterBlock +
// kShGuTailMerge = 144, i.e. B = 17, 18 of the segment), a shared GU unit covers all N tokens (one
// unit per tile, 17 or 18 token tiles): each tile's four pages are loaded, widened into TMEM and
// framed by the ring view switches once per call instead of once per 64 tokens. Unit block b then
// starts at router block 4 b (here b = 0) and arrives on every router block word it covers (one
// arrival per tile and block). Larger N keeps the 64-token units (the last one merged when it holds
// <= 16 tokens).
__device__ __forceinline__ int shgu_unit_tokens(int tokens) {
  // Whole-range units up to N = 2 kRouterBlock + kShGuTailMerge (one unit per tile
  // covers all N tokens; at most 18 token tiles); 64-token units above (a longer whole-range unit
  // parks its CTA's page stream too long). Performance only: every N gives the same outputs bit for
  // bit either way.
  return tokens <= 2 * kRouterBlock + kShGuTailMerge ? 4 * kRouterBlock : kRouterBlock;
}
__device__ __forceinline__ int shgu_blocks(int tokens) {
  const int ut = shgu_unit_tokens(tokens);
  const int nu = (tokens + ut - 1) / ut;
  return (nu >= 2 && tokens - (nu - 1) * ut <= kShGuTailMerge) ? nu - 1 : nu;
}
__device__ __forceinline__ uint32_t shared_gu_tickets(int tokens, bool shared) {
  return shared ? uint32_t(kGuTilesPerExpert) * uint32_t(shgu_blocks(tokens)) : 0u;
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
// every CTA): routed unit r of the 4 G << hs is group r >> (2 + hs), sibling (r >> hs) & 3, first
// item (r & hs) x kDnHalfItems, and a token's FIN waits kDownPiecesPerTok << hs pieces (one per
// routed Down unit of each of its groups).
constexpr int kDnHalfItems = kDown4Items / 2; // 14 items = 7 page pairs
static_assert(kDown4Items % (2 * kDownKPages) == 0 && kDnHalfItems > kR5Slots &&
                  kDnHalfItems > kClaimAhead,
              "a half unit: whole page pairs, longer than the ring and the claim-ahead distance");
__device__ __forceinline__ uint32_t dn_half_shift(const uint8_t *smem, int tokens, bool shared) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  return (G <= uint32_t(kGrid) &&
          4u * G + shared_down_units(tokens, shared) <= 6u * uint32_t(kGrid))
             ? 1u
             : 0u;
}
// Routed NVFP4 Down units with whole units (hs == 0), graduated, largest first (Down tickets run in
// group order): the first G4 groups run ONE unit of all four sibling slabs (112 consecutive items),
// the next G2 = min(G - Gt, kDnPairGroups) groups two units of two siblings (siblings 2 m, 2 m + 1:
// 56 items), the last Gt = min(G, kDnTailGroups) groups (the phase's last tickets) four
// single-sibling units, so the phase's last rounds stay short. A group's siblings are contiguous in
// the expert's Down image; the pair accumulators continue their ring of four across sibling
// boundaries and the drains take the sibling of each pair; a multi-sibling unit pays the per-unit
// fixed costs (image copy, SFB staging, opening / closing barriers, drain tail) once. A unit
// releases one piece per sibling slab per token (amt), so a token's FIN target stays
// kDownPiecesPerTok << hs. hs == 1: halves.
constexpr uint32_t kDnTailGroups = 48;  // at most 48 groups: 192 single-sibling tail units
constexpr uint32_t kDnPairGroups = 160; // at most 160 two-sibling groups
struct DnUnit {
  int gid, sib, first, nitems;
  uint32_t amt;
};
static_assert(4 * kDown4Items < 256 && kDnHalfItems < 64 && kGroupsCap <= (1 << 13) &&
                  arena::kDnImgBytes % 128 == 0 && arena::kDnImg % 128 == 0,
              "a routed Down unit's first item and item count fit TaskSlot x1 (6 and 8 bits)");
// The tiers of the whole-unit mapping: g4 four-sibling groups, then g2 two-sibling groups (the
// rest single-sibling); both 0 for hs != 0.
__device__ __forceinline__ void dn_tiers(const uint8_t *smem, uint32_t hs, uint32_t &g4,
                                         uint32_t &g2) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  if (hs != 0u) {
    g4 = 0u;
    g2 = 0u;
    return;
  }
  const uint32_t gt = G < kDnTailGroups ? G : kDnTailGroups;
  g2 = (G - gt) < kDnPairGroups ? (G - gt) : kDnPairGroups;
  g4 = G - gt - g2;
}
__device__ __forceinline__ DnUnit dn_unit_of(const uint8_t *smem, uint32_t r, uint32_t hs) {
  DnUnit d;
  if (hs != 0u) { // halves: group r >> 3, sibling (r >> 1) & 3, half r & 1
    d.gid = int(r >> 3);
    d.sib = int((r >> 1) & 3u);
    d.first = int(r & 1u) * kDnHalfItems;
    d.nitems = kDnHalfItems;
    d.amt = 1u;
    return d;
  }
  uint32_t g4, g2;
  dn_tiers(smem, 0u, g4, g2);
  d.first = 0;
  if (r < g4) {
    d.gid = int(r);
    d.sib = 0;
    d.nitems = 4 * kDown4Items;
    d.amt = 4u;
  } else if (r < g4 + 2u * g2) {
    const uint32_t r2 = r - g4;
    d.gid = int(g4 + (r2 >> 1));
    d.sib = int(r2 & 1u) * 2;
    d.nitems = 2 * kDown4Items;
    d.amt = 2u;
  } else {
    const uint32_t r3 = r - g4 - 2u * g2;
    d.gid = int(g4 + g2 + (r3 >> 2));
    d.sib = int(r3 & 3u);
    d.nitems = kDown4Items;
    d.amt = 1u;
  }
  return d;
}
__device__ __forceinline__ uint32_t routed_down_units(const uint8_t *smem, uint32_t hs) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  if (hs != 0u)
    return 8u * G;
  uint32_t g4, g2;
  dn_tiers(smem, 0u, g4, g2);
  return g4 + 2u * g2 + 4u * (G - g4 - g2);
}

// ---- FIN order (built by routed Down units' idle warps) -----------------------------------------
// FIN ticket i serves the token of slot i / P of the FIN order: the tokens sorted by the estimated
// finish of their routed Down work (ties by token id), so that tokens complete roughly in ticket
// order. The estimate of routed Down group gid is its last unit's position in the Down stream (in
// ring items: 112 per group = 4 sibling slabs x 28, the routed units run in group order) plus kGrid
// x that unit's length (whole units: 112 / 56 / 28 items for the four- / two- / single-sibling
// tiers of dn_tiers; halves: 14), i.e. kGrid x its finish time when the grid streams the units in
// order; a token's key is the maximum over its four groups. A function of the call's expert table
// alone, built by every CTA (identical in every CTA and on every rank); a permutation of the tokens
// whatever the routing.
constexpr int kFinDnBarId = 7; // named barrier of warps 1..3 (96 threads)
__shared__ uint16_t gb_finord[m3batch::seg::ThisRange::kNMax]; // FIN order slot -> token
__shared__ uint32_t gb_fkey[m3batch::seg::ThisRange::kNMax];   // per token: its finish key
__shared__ uint32_t gb_finord_ok; // nonzero once this CTA built gb_finord (this call)
__device__ __forceinline__ uint32_t dn_finish_key(uint32_t gid, uint32_t g4, uint32_t g2,
                                                  uint32_t hs) {
  constexpr uint32_t kGItems = 4u * uint32_t(kDown4Items); // 112 items per group
  if (hs != 0u)
    return kGItems * gid + (kGItems - uint32_t(kDnHalfItems)) + uint32_t(kGrid) * kDnHalfItems;
  if (gid < g4)
    return kGItems * gid + uint32_t(kGrid) * kGItems;
  if (gid < g4 + g2)
    return kGItems * gid + kGItems / 2u + uint32_t(kGrid) * (kGItems / 2u);
  return kGItems * gid + 3u * kGItems / 4u + uint32_t(kGrid) * (kGItems / 4u);
}
// Thread i of nthr (sync: the threads' barrier) builds gb_finord for n tokens.
template <typename Sync>
__device__ __forceinline__ void fin_order_build(const uint8_t *smem, int n, uint32_t hs, int i,
                                                int nthr, Sync sync) {
  uint32_t g4, g2;
  dn_tiers(smem, hs, g4, g2);
  const uint32_t *eoff = reinterpret_cast<const uint32_t *>(smem + kTabEoffOff);
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  for (int t = i; t < n; t += nthr)
    gb_fkey[t] = 0u;
  sync();
#pragma unroll 1
  for (int e = i; e < kExperts; e += nthr) {
    const int j0 = int(eoff[e]), j1 = int(eoff[e + 1]);
#pragma unroll 1
    for (int j = j0; j < j1; ++j)
      atomicMax(&gb_fkey[int(list[j]) >> 2],
                dn_finish_key(gbase[e] + uint32_t((j - j0) / kGroupCap), g4, g2, hs));
  }
  sync();
#pragma unroll 1
  for (int t = i; t < n; t += nthr) {
    const uint32_t k = gb_fkey[t];
    int r = 0;
#pragma unroll 4
    for (int u = 0; u < n; ++u) {
      const uint32_t ku = gb_fkey[u];
      r += (ku < k || (ku == k && u < t)) ? 1 : 0;
    }
    gb_finord[r] = uint16_t(t);
  }
  sync();
}
// FIN tasks per token: two owner halves (owner slices 0..3 / 4..7) at every N of this segment (N >=
// 136): with the staged FIN a task's cost is its token's staged partial rows, so N <=
// kGrid (B 17, 18) also runs 2 N half tasks over the grid instead of N whole ones on N of the 148
// CTAs. A function of N only.
__host__ __device__ constexpr int fin_parts(int) { return 2; }
static_assert(fin_parts(m3batch::seg::ThisRange::kNMin) == 2 &&
                  fin_parts(m3batch::seg::ThisRange::kNMax) == 2,
              "the FIN staging buffers hold half-token FIN tasks");
// Warps 1..3 (htid 0 .. 95) inside a routed Down unit of at least kFinDnItems items (units >= 1),
// idle between its opening (behind the deferred releases and the image count) and its closing
// barrier: build the FIN order once per call (named barrier kFinDnBarId), off the consumers' path.
__device__ __forceinline__ void fin_in_down(const uint8_t *smem, const DnRel &rel, int htid,
                                            int units) {
  if (units <= 0)
    return;
  const auto hsync = [] { named_sync(kFinDnBarId, 3 * 32); };
  if (gb_finord_ok == 0u) { // uniform: written behind earlier barriers of these warps
    fin_order_build(smem, rel.ntok, rel.hs, htid, 3 * 32, hsync);
    if (htid == 0)
      gb_finord_ok = 1u;
  }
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
      __nanosleep(32); // generic poll back-off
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

// Producer lane: the streamed phases. Claims each phase's tickets, hands them to the consumers
// through the task channel and streams the task's pages. The shared expert's page images into L2
// during the front. Its GU / Down units stream the same bytes in every call whatever the routing
// (sh_gu_pages: 80 tiles x 4 pages = kGuExpertBytes; sh_down_pages: 112 pages x 2 halves =
// kDownExpertBytes; layer weights, never written in a call), but only inside the GU / Down phases,
// where the routed experts' pages already keep HBM busy, while ROUTE / TABLE leave it nearly idle.
// Each CTA's producer lane prefetches its 1/kGrid slice of both images right after its ROUTER loop
// (its router pages issued): bulk L2 prefetches in pieces of at most 32 KB (16-B multiples: both
// image sizes and the slice size are), no shared memory, no barrier, nothing written; the units'
// bulk copies are unchanged and read whatever L2 holds. Values unchanged.
constexpr uint32_t kShPrefetchPiece = 32768u;
static_assert(kGuExpertBytes % 16 == 0 && kDownExpertBytes % 16 == 0 && kShPrefetchPiece % 16 == 0,
              "bulk L2 prefetch pieces are 16-B multiples");
__device__ __forceinline__ void prefetch_l2_slice(const uint8_t *base, size_t total, int part) {
  const size_t per = ((total + size_t(kGrid) - 1) / size_t(kGrid) + 15) & ~size_t(15);
  size_t lo = size_t(part) * per;
  const size_t hi = total < lo + per ? total : lo + per;
#pragma unroll 1
  for (; lo < hi; lo += kShPrefetchPiece)
    prefetch_l2_bulk(base + lo, uint32_t(hi - lo < kShPrefetchPiece ? hi - lo : kShPrefetchPiece));
}
__device__ __forceinline__ void prefetch_shared_expert(const Args &a, int cta) {
  if (!has_shared_expert(a))
    return;
  prefetch_l2_slice(a.sh_gu_pages, kGuExpertBytes, cta);
  prefetch_l2_slice(a.sh_down_pages, kDownExpertBytes, cta);
}

__device__ __forceinline__ void producer_lane(Producer &prod, const Args &a, uint8_t *arena,
                                              uint32_t epoch, uint8_t *smem) {
  // the call's token count with the instance's request-count range as an assumption (segment.h)
  const int ntok = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t mma_s = smem_u32(gb_mma_bar), gsfull_s = smem_u32(gb_gsfull_bar),
                 sfa_s = smem_u32(gb_sfa_bar), bfull_s = smem_u32(gb_bfull_bar);
  const uint32_t tfull_s = smem_u32(gb_tfull_bar), tfree_s = smem_u32(gb_tfree_bar);
  // The six-slot view of the ring bytes (routed GU, routed Down, shared Down units) beside the
  // four-slot ring (router, shared GU units). View switch: before
  // the first copy of a view, every outstanding item of the other view is drained -- its sfa and
  // mma barriers (the consumers' last reads of the item's scales / codes / B block and its MMAs)
  // completed for each of its last min(slots, count) items -- so the bytes the new view's copies
  // overwrite are dead. The other view's own slot-reuse waits stay valid: its barriers only advance
  // with its own items.
  const Ring5 r5 = make_ring5(smem);
  uint32_t item5 = 0;
  bool view5 = false;
  const auto to_view5 = [&]() {
    if (view5)
      return;
    for (uint32_t j = prod.item > uint32_t(kRingSlots) ? prod.item - uint32_t(kRingSlots) : 0u;
         j < prod.item; ++j) {
      const uint32_t slot = j % uint32_t(kRingSlots), ph = (j / uint32_t(kRingSlots)) & 1u;
      mbar_wait(sfa_s + slot * 8u, ph);
      mbar_wait(mma_s + slot * 8u, ph);
    }
    view5 = true;
  };
  const auto to_view4 = [&]() {
    if (!view5)
      return;
    for (uint32_t j = item5 > uint32_t(kR5Slots) ? item5 - uint32_t(kR5Slots) : 0u; j < item5;
         ++j) {
      const uint32_t slot = j % uint32_t(kR5Slots), ph = (j / uint32_t(kR5Slots)) & 1u;
      mbar_wait(r5.sfa_s + slot * 8u, ph);
      mbar_wait(r5.mma_s + slot * 8u, ph);
    }
    view5 = false;
  };
  uint32_t k = 0;
  const auto send = [&](uint32_t word, uint32_t aux, uint32_t x0 = 0u, uint32_t x1 = 0u) {
    const uint32_t b = k & 1u;
    if (k >= 2u)
      mbar_wait(tfree_s + 8u * b, ((k - 2u) >> 1) & 1u);
    gb_task[b].word = word;
    gb_task[b].aux = aux;
    gb_task[b].x0 = x0;
    gb_task[b].x1 = x1;
    mbar_arrive(tfull_s + 8u * b);
    ++k;
  };
  {
    const int chunks = router_chunks(ntok);
    const uint32_t T = uint32_t(kRouterRankJobs * chunks);
    for (uint32_t j = 0;; ++j) {
      if (j >= 1u) {
        const uint32_t m = k - 1u; // task index of job j - 1 (every task so far is a router job)
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
      }
      if (j >= 1u) {
        // A later job is claimed only once the CTA's previous job has started (its first ring item
        // released by warps 4..7: every consumer warp holds that job's A fragments), not at entry:
        // the second tickets go to the CTAs that start the router first, so a CTA that starts late
        // (the last NORM rows' CTAs) finds fewer jobs left.
        const uint32_t pi = prod.item - 2u; // the previous job's first ring item
        mbar_wait(sfa_s + (pi % uint32_t(kRingSlots)) * 8u, (pi / uint32_t(kRingSlots)) & 1u);
      }
      const uint32_t job = claim(arena, kCntRouterTicket);
      if (job >= T) {
        // No more router jobs: the CTA's first ROUTE ticket, claimed now -- its last router job (if
        // any) is still in flight -- and handed over in the end task's aux word, so the ROUTE phase
        // starts without the claim's round trip. The claims still follow the CTAs' router progress
        // (each is made when its CTA's router tickets run out, i.e. at its last job's start), so
        // the ROUTE tickets go to the CTAs that finish the router first.
        send(kTaskEnd, claim(arena, kCntRouteTicket));
        break;
      }
      const uint32_t global_job = uint32_t(a.rank) * T + job;
      send(global_job, 0u);
      int tile, split, chunk;
      router_job_decode(global_job, chunks, tile, split, chunk);
      (void)chunk; // the consumers' staging range only
      const uint8_t *rbase =
          a.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
      const uint32_t item0 = prod.item;
#pragma unroll 1
      for (int p = 0; p < 2; ++p) {
        const uint32_t item = item0 + uint32_t(p);
        const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
        const uint8_t *src = rbase + size_t(p) * kRouterPageBytes;
        if (use > 0u)
          mbar_wait(sfa_s + slot * 8u, (use - 1u) & 1u);
        mbar_arrive_expect_tx(gsfull_s + slot * 8u, 0u);
        if (use > 0u)
          mbar_wait(mma_s + slot * 8u, (use - 1u) & 1u);
        mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kRouterPageBytes);
        bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, src, kRouterPageBytes,
                      prod.ring.full_s + slot * 8u, prod.policy);
        mbar_arrive_expect_tx(bfull_s + slot * 8u, 0u);
      }
      prod.item += 2u;
    }
  }
  // The CTA's router pages all landed (its last job started): the early hint's boost window opens.
  mbar_arrive(eh_boost_bar());
  // The shared expert's pages into L2 while ROUTE / TABLE run (prefetch_shared_expert).
  prefetch_shared_expert(a, int(blockIdx.x));
  // The expert table (built by the consumers). The routed GU units' B operand is
  // gathered by warps 9 and 11 from NORM's xq4 rows (gx_loop: their own acquire of kCntNormDone),
  // one job per routed unit pushed below; the shared-expert units read only NORM's rows (acquired
  // by the consumers' TABLE-entry acquire of kCntNormDone, behind the table barrier for
  // this thread). The CTA's first GU ticket is claimed
  // before the table barrier: the claim's round trip overlaps the ROUTE / TABLE phases (the
  // ticket's unit is resolved behind the barrier; every claimed ticket is served).
  const uint32_t gu_first = claim(arena, kCntGuTicket);
  mbar_wait(smem_u32(&gb_table_bar), 0);
  uint32_t jn = 0;       // jobs pushed to the gather warps
  int last_rgu_npad = 0; // npad of the last routed GU unit issued (0: none)
  const int nblk = (ntok + kRouterBlock - 1) / kRouterBlock;
  {
    const int ublk = shgu_blocks(ntok); // the shared GU units' token blocks
    const uint32_t S = shared_gu_tickets(ntok, has_shared_expert(a)), R = routed_gu_units(smem),
                   T = S + R;
    uint32_t u = gu_first;
    bool sh_prev = false; // NVFP4: the previous task was a shared GU unit
    for (;;) {
      if (u >= T) {
        // The gather warps' end.
        gx_push(smem, jn, kGxEnd, 0u, 0u, 0u);
        send(kTaskEnd, 0u);
        break;
      }
      uint32_t r, next;
      // Whole-range shared GU units (N <= 144): every block image waits for the last of
      // them, so they are spread over the first kGuSpan8Whole / 8 = 5/8 of the tickets (8/8 would
      // leave the last ones at the phase end, holding the shared Down units' images back; at 7/8
      // the late units delay the shared Down / FIN).
      const bool shared_unit =
          unit_of_ticket(u, S, R, r, kGuHeadPairs,
                         shgu_unit_tokens(ntok) > kRouterBlock ? kGuSpan8Whole : kGuSpan8,
                         shgu_unit_tokens(ntok) == kRouterBlock ? kGuLead64 : 0u); // routed lead
      // The ticket resolved before the hand-over (task_aux, x0 / x1): routed -- the group (expert,
      // index, list range, packed block); shared -- tile and unit block.
      int q = 0, e = 0;
      Group g{};
      uint32_t x0 = 0u, x1 = 0u;
      if (!shared_unit) {
        e = group_expert(smem, int(r / 8u), q);
        g = group_of(smem, e, q);
        x0 = group_x0(g);
        x1 = group_x1(g);
      } else {
        x0 = r / uint32_t(ublk);
        x1 = r % uint32_t(ublk);
      }
      send(u, task_aux(shared_unit, r, q, e), x0, x1);
      if (!shared_unit) {
        to_view5();
        // k counts the tasks sent (this one included): the shared task is k - 2.
        const uint32_t sk = k - 2u;
        gu_unit_producer(prod, item5, r5, a, g, int(r % 8u), smem, arena, next, jn, sh_prev,
                         tfree_s + 8u * (sk & 1u), (sk >> 1) & 1u);
        sh_prev = false;
        last_rgu_npad = g.npad;
      } else {
        to_view4();
        shgu_unit_producer(prod, a, int(x0), mma_s, gsfull_s, sfa_s, bfull_s);
        // The successor's claim behind the shared unit's page copies. Its round trip overlaps the
        // pages' landing and widening, which the next routed unit's copies wait for in any case
        // (the four-page cache's slot release), and the ticket is taken later, by the CTA that is
        // nearer to running it.
        next = claim(arena, kCntGuTicket);
        sh_prev = true;
      }
      u = next;
    }
  }
  {
    const bool shared = has_shared_expert(a);
    // Routed Down units in halves (hs = 1) or whole (0).
    const uint32_t hs = dn_half_shift(smem, ntok, shared);
    const uint32_t S = shared_down_units(ntok, shared), R = routed_down_units(smem, hs), T = S + R;
    // unit_of_ticket's routed lead: min(kDnLead, R / 4) tickets, and at least every four-sibling
    // unit of dn_tiers' first tier (routed units 0 .. g4 - 1), so the shared Down units begin only
    // after the long units have been handed out.
    uint32_t dg4 = 0u, dg2 = 0u;
    dn_tiers(smem, hs, dg4, dg2);
    const uint32_t dlead0 = R / 4u < kDnLead ? R / 4u : kDnLead;
    const uint32_t dlead = dg4 > dlead0 ? dg4 : dlead0;
    const uint32_t img_s = smem_u32(smem + kDnImgSmemOff), img_bar_s = smem_u32(&gb_dnimg_bar);
    // The second image buffer's barrier: gb_nin_bar[2] (the gamma copy's barrier, one phase at
    // entry, idle after NORM): its phase 1 + j is buffer 1's j-th image.
    const uint32_t img1_s = smem_u32(smem + kDnImgSmemOff1), img_bar1_s = smem_u32(&gb_nin_bar[2]);
    uint32_t pimg =
        0; // routed NVFP4 Down units of this CTA so far (the consumers' img_use sequence)
    bool gudone_seen = false;
    // NVFP4: the block whose image the shared Down staging rows hold (the consumers' sh_img_blk:
    // same units in the same order, same rule) and whether the task sent before this one was a
    // shared Down unit.
    int pimg_blk = -1;
    bool prev_shdn = false;
    // NVFP4: the consumers carry the GU phase's pending epilogue into the first Down task when it
    // is a routed Down unit and the last routed GU unit's npad <= kGuEpiCarryNpad (the consumers'
    // rule, gu_pend_fold_only); its warps 1..3 still read the fold rows then, which a shared Down
    // block image overwrites: such a copy waits the carried epilogue's barrier (one phase).
    const uint32_t kfirst = k;
    bool epi_carry = false;
    // A CTA without routed GU units fills the six-slot view's slot 5 first here: behind
    // its local TABLE end, as the first routed GU unit (a completed phase 0: no wait otherwise).
    mbar_wait(smem_u32(smem + kPackLocalBarOff), 0u);
    uint32_t u = claim(arena, kCntDownTicket);
    for (;;) {
      if (u >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      uint32_t r, next;
      const bool shared_dn = unit_of_ticket(u, S, R, r, kDnHeadPairs, kDnSpan8, dlead);
      if (k == kfirst)
        epi_carry = !shared_dn && last_rgu_npad > 0 && last_rgu_npad <= kGuEpiCarryNpad;
      // The ticket resolved before the hand-over (task_aux, x0 / x1): routed -- the group and its
      // Down unit (siblings, items, pieces); shared -- page and token block.
      int q = 0, e = 0;
      DnUnit du{};
      Group g{};
      uint32_t x0 = 0u, x1 = 0u;
      if (!shared_dn) {
        du = dn_unit_of(smem, r, hs);
        e = group_expert(smem, du.gid, q);
        g = group_of(smem, e, q);
        x0 = group_x0(g);
        x1 = uint32_t(du.sib) | (uint32_t(du.first) << 2) | (uint32_t(du.nitems) << 8) |
             (du.amt << 16) | (uint32_t(du.gid) << 19);
      } else {
        x0 = r / uint32_t(nblk);
        x1 = r % uint32_t(nblk);
      }
      send(u, task_aux(shared_dn, r, q, e), x0, x1);
      if (!shared_dn) {
        const bool b1 = (pimg & 1u) != 0u;
        to_view5();
        down_unit_producer(prod, item5, r5, a, g, du.gid, du.sib, du.first, du.nitems, arena,
                           b1 ? img1_s : img_s, b1 ? img_bar1_s : img_bar_s,
                           smem_u32(&gb_gudone_bar), gudone_seen, next);
        ++pimg;
        prev_shdn = false;
      } else {
        to_view5();
        shdown_unit_producer<kR5Slots, kR5SlotBytes>(prod, item5, r5.ring_s, r5.full_s, a, int(x0),
                                                     r5.mma_s, r5.gsfull_s, r5.sfa_s);
        // The successor's claim behind the unit's two page copies, before the block
        // image's waits, which its round trip overlaps.
        next = claim(arena, kCntDownTicket);
        // The unit's block image (unless the staging rows already hold it), behind its two half
        // pages: the staging rows' previous readers are done -- the GU phase's (gudone: the
        // consumers' GU-end proxy fence and barrier precede it), and the CTA's previous shared
        // Down unit: when it was the task right before this one, its release (tfree of task k -
        // 2: k counts the tasks sent, this one included; its closing barrier precedes the
        // arrival), otherwise send()'s wait for task k - 2 already covered it.
        const int blk = int(x1);
        if (blk != pimg_blk) {
          if (!gudone_seen) {
            mbar_wait(smem_u32(&gb_gudone_bar), 0u);
            gudone_seen = true;
          }
          if (epi_carry) {
            mbar_wait(smem_u32(smem + kGuEpiBarOff), 0u);
            epi_carry = false;
          }
          if (prev_shdn) {
            const uint32_t m = k - 2u;
            mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
          }
          shdn_img_issue(a, arena, smem, blk);
        }
        pimg_blk = blk;
        prev_shdn = true;
      }
      u = next;
    }
  }
}

// kNvfp4: the routed experts' NVFP4 pages on tcgen05 units, the only format of this segment (the
// shared expert is MXFP8). kLast is the instance
// of a call's last layer (chain_out == 0): it stores the other owners' attention-output slices into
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
  // tid 0: the call's first NORM ticket of this CTA and the first sample of the X-ready line,
  // issued in the init block below (phase_norm consumes them).
  uint32_t norm_t0 = 0u, norm_t1 = kNoTicket, xr0 = 0u;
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
    gb_finord_ok = 0u;
    // Three independent round trips, issued here so that they overlap the barrier inits below
    // instead of following the CTA barrier one behind the other (the epoch words were loaded by a
    // producer thread behind the barrier, then the consumers waited their publication before the
    // NORM claim and the X-ready poll): the arena's epoch (the record tag) and the use count of the
    // call's request count (the counter targets' multiplier), both advanced by the layer's receive
    // call ahead of its launch trigger; this CTA's first NORM ticket (an atomic on this grid's own
    // per-call ticket line, reset by the slot's previous user before this kernel started); and the
    // first sample of the X-ready replica line (a relaxed load of the predecessor's counter; the
    // acquire is phase_norm's fence after a sample that reaches the target). All are reads of words
    // a thread may read before its grid dependency wait, and every result is used.
    {
      const size_t cset = m3moe::arena::counter_set_off(requests);
      uint32_t *const nticket = reinterpret_cast<uint32_t *>(
          arena + cset + size_t(kCntNormTicket) * m3moe::arena::kCounterLine);
      norm_t0 = atomicAdd(nticket, 1u);
      // For N > kGrid a second ticket right behind the first (independent of its
      // result), whose rows phase_norm loads together with the first token's.
      if (tokens > kGrid)
        norm_t1 = atomicAdd(nticket, 1u);
      xr0 = ld_relaxed_gpu(
          reinterpret_cast<const uint32_t *>(margs.ia_arena + ia::counter_set_off(requests) +
                                             size_t(ia::kCntXqAttnReady) * ia::kCounterLine));
    }
    const uint32_t epoch_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    const uint32_t epoch_b_in = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(requests)) + cta);
#pragma unroll
    for (int b = 0; b < kRingSlots; ++b) {
      mbar_init(smem_u32(&gb_ring_bars[b]), 1);
      mbar_init(smem_u32(&gb_ring_bars[kRingSlots + b]), kConsumerThreads);
      mbar_init(smem_u32(&gb_gsfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_bfull_bar[b]), 1);
      mbar_init(smem_u32(&gb_sfa_bar[b]), 4);
      mbar_init(smem_u32(&gb_mma_bar[b]), 1);
    }
    {
      // The six-slot view's barriers (dynamic smem, kR5BarOff): the same counts per slot.
      const Ring5 r5 = make_ring5(smem);
#pragma unroll
      for (int b = 0; b < kR5Slots; ++b) {
        mbar_init(r5.full_s + 8u * uint32_t(b), 1);
        mbar_init(r5.gsfull_s + 8u * uint32_t(b), 1);
        mbar_init(r5.sfa_s + 8u * uint32_t(b), 4);
        mbar_init(r5.mma_s + 8u * uint32_t(b), 1);
      }
      mbar_init(smem_u32(smem + kShDnImgBarOff), 1);   // the shared Down block image barrier
      mbar_init(smem_u32(smem + kGuEpiBarOff), 1);     // the carried GU epilogue's barrier
      mbar_init(smem_u32(smem + kFinBarOff), 1);       // the FIN tasks' staging barrier
      mbar_init(smem_u32(smem + kFinBar1Off), 1);      // the second staging buffer's
      mbar_init(smem_u32(smem + kPackLocalBarOff), 1); // the local TABLE end
      // The six gx-full barriers (every gather thread per page) and the two job slots'
      // full (the producer lane) / free (every gather thread) barriers.
#pragma unroll
      for (int b = 0; b < kR5Slots; ++b)
        mbar_init(smem_u32(smem + kGxFullOff) + 8u * uint32_t(b), kGxThreads);
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        mbar_init(smem_u32(smem + kGxJobFullOff) + 8u * uint32_t(b), 1);
        mbar_init(smem_u32(smem + kGxJobFreeOff) + 8u * uint32_t(b), kGxThreads);
      }
    }
    mbar_init(smem_u32(&gb_nin_bar[0]), 1);
    mbar_init(smem_u32(&gb_nin_bar[1]), 1);
    mbar_init(smem_u32(&gb_nin_bar[2]), 1);
    mbar_init(smem_u32(&gb_xq_bar), 1);
    mbar_init(smem_u32(&gb_rt_bar[0]), 1);
    mbar_init(smem_u32(&gb_rt_bar[1]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[1]), 1);
    mbar_init(smem_u32(&gb_table_bar), 1);
    mbar_init(smem_u32(&gb_dnimg_bar), 1);
    mbar_init(smem_u32(&gb_gudone_bar), 1);
    mbar_init(eh_boost_bar(), 1); // the early hint's boost barrier
    mbar_fence_init();
    // gamma once per CTA (nin_bar[2], waited as nin_bar + 16 by norm_token_n).
    mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), margs.norm_weight, kH * 2,
             smem_u32(&gb_nin_bar[2]));
    load_args(gb_args, margs, tokens, requests);
    gb_counters = m3moe::arena::counter_set_off(requests);
    // The epoch words, published before the CTA barrier (epoch_get then returns at once).
    gb_epoch = epoch_in;
    gb_epoch_b = epoch_b_in;
  }
  __syncthreads();
  const Args &args = gb_args;
  // The consumers' code first in the instruction stream, the producer warpgroup's branch (producer
  // lane, gather warps) behind it: a code placement for the instruction cache that depends on the
  // code layout of CUDA 13.4 and must be re-checked after a compiler upgrade.
  if (warp < kConsumerWarps) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kRoleConsumerRegs));
    const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
    Consumer cons{ring, 0u};
    const Ring5 r5 = make_ring5(smem); // the six-slot view; item5: its items
    uint32_t item5 = 0;
    // TMEM (all 512 columns, once per CTA): the routed GU / Down units and the shared GU units'
    // widened page cache.
    if (warp == 0)
      moe::gu_tc_alloc(&gb_tmem);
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
    uint32_t aux = 0u;           // the task's decoded ticket (task_aux; NVFP4 GU / Down units)
    uint32_t tx0 = 0u, tx1 = 0u; // and the rest of its decoding (TaskSlot x0 / x1)
    const auto recv = [&](uint32_t &word) {
      const uint32_t b = k & 1u;
      mbar_wait(tfull_s + 8u * b, (k >> 1) & 1u);
      word = gb_task[b].word;
      aux = gb_task[b].aux;
      tx0 = gb_task[b].x0;
      tx1 = gb_task[b].x1;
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
    phase_norm(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gb_nin_bar), &gb_word,
               last_layer, norm_t0, norm_t1, xr0);
    if (tid == 0)
      stamp(args, arena, cta, 1);
    // ROUTER. No call-wide n-row wait: every router job acquires the input tiles it stages
    // (router_block: word t / kTokTile of kCntNRows per tile, then tid 0's proxy fence before its
    // bulk copies of the rows), so a job starts once its own token chunk is normalised. The shared
    // GU staging copies of NORM's rows are ordered by the TABLE entry's kCntNormDone acquire and
    // proxy fence below. NORM's smem scratch is free behind this barrier.
    consumer_sync();
    {
      uint32_t nrow_use = 0;
      for (;;) {
        uint32_t job;
        recv(job);
        if (job == kTaskEnd) {
          done_task();
          break;
        }
        // The four pages' slots are released inside router_block once the A fragments are in
        // registers (their barriers advance: the slot protocol).
        router_block(args, arena, epoch, job, smem, tid, lane, warp, ring, cons.item,
                     smem_u32(gb_rt_bar), nrow_use, sfa_s, mma_s);
        cons.item += 2u;
        done_task();
      }
    }
    // The CTA's first ROUTE ticket: the producer's claim, carried by the router end task's aux word
    // (read by every thread in recv, before done_task's barrier).
    const uint32_t route_t0 = aux;
    // tid 0's first sample of kCntNormDone for the acquire before TABLE, loaded here (relaxed, the
    // pre-wait rule's counter read) so that its L2 round trip overlaps the ROUTE loop (every NORM
    // ticket was claimed before this CTA entered the router, so NORM has usually completed by now;
    // a short sample falls back to the poll).
    uint32_t nd_sample = 0u;
    if (tid == 0) {
      nd_sample = ld_relaxed_gpu(cnt(arena, kCntNormDone));
      stamp(args, arena, cta, 2);
    }
    // ROUTE. No completion counter: the TABLE reads nothing of this phase but the epoch-tagged
    // route records, which it polls on their tag (wait_rec), as FIN polls the weight records;
    // kCntRouteDone is not released or waited. Tickets: one token each for N <= kGrid, two tokens
    // (2 u, 2 u + 1) for N > kGrid, so the phase has at most kGrid tickets (N / 2 <= 128 here: one
    // wave). Every CTA loops until a claim returns a ticket past the last one -- the
    // first claim is the producer's (route_t0), each later one is made by tid 0 inside the task,
    // right behind its route record (route_task's next_word, read behind the task's closing
    // barrier) -- so the tickets of CTAs that have not arrived (TP7 rank 0's late CTAs, the
    // predecessor's tail) are absorbed by resident CTAs at every N of the segment. A claim made
    // that late takes a ticket only if no other CTA had claimed it by the end of this CTA's task.
    static_assert(m3batch::seg::ThisRange::kNMax <= 2 * kGrid, "N / 2 <= kGrid pair tickets");
    {
      const bool pairs = n > kGrid; // uniform
      const uint32_t tickets = uint32_t(pairs ? n / 2 : n);
      uint32_t cur = route_t0; // every thread: the CTA's current ticket (uniform)
      while (cur < tickets) {
        if (pairs)
          route_task<2>(args, arena, epoch, 2 * int(cur), smem, tid, lane, warp, &gb_word);
        else
          route_task<1>(args, arena, epoch, int(cur), smem, tid, lane, warp, &gb_word);
        cur = gb_word; // written by tid 0 before route_task's closing barrier
      }
    }
    if (tid == 0)
      stamp(args, arena, cta, 3);
    // TABLE (right behind this CTA's ROUTE loop: build_table polls every token's route record on
    // its epoch tag) (No PACK phase, so no PACK claim; the barrier stays: every thread's read of
    // the ROUTE loop's last ticket word precedes it.) tid 0 acquires every NORM row (kCntNormDone =
    // N; the router jobs acquired only their own tiles' n rows) and orders it before the
    // async-proxy reads of its later bulk copies (the shared GU xq staging); the barrier orders
    // every consumer thread's later reads of NORM's rows (the GU epilogue's s_t, OWNER / TAIL's
    // residual_out) behind it. The sample taken behind the router loop, when it already reached N,
    // is the acquire's observing load (relaxed load, then fence.acquire.gpu: the same acquire
    // pattern as wait_count's).
    if (tid == 0) {
      if (static_cast<int32_t>(nd_sample - uint32_t(n)) >= 0)
        fence_acquire_gpu();
      else
        wait_count(arena, kCntNormDone, uint32_t(n));
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    table_mask_zero(smem, tid); // the ring bytes are idle since the router's last job
    consumer_sync();
    build_table(args, arena, epoch, smem, tid, lane, warp);
    // The table barrier right behind build_table's closing consumer barrier (every table store
    // and the masks' proxy fence precede it), ahead of the n-row discard loop below, which touches
    // no shared memory: the producer's GU phase does not wait for the discards.
    if (tid == 0) {
      mbar_arrive(smem_u32(&gb_table_bar));
      stamp(args, arena, cta, 4);
    }
    // The call's split-major n rows (arena::kNSplit, rows < N of every split: NORM's BF16 router
    // rows) are dead once this CTA's build_table observed every token's route record of this call
    // -- their only readers, the router jobs' staging bulk copies, each completed (its mbarrier
    // phase waited by the job's consumers) before that job stored the token tile's partial records,
    // and a token's route record follows its ROUTE task's observation of all of its partial records
    // -- so their dirty lines are dropped from L2 instead of written back to HBM during the GU /
    // Down stream. Every byte is rewritten by the next call's NORM before its n-row release
    // (kCntNRows) and the router's staging; rows >= N are not touched. The grid's CTAs take the
    // lines in turn (at most one per consumer thread at N <= 256).
    {
      static_assert(
          (8u * uint32_t(arena::kNSplitPitch)) % 128u == 0u && arena::kNSplit % 128u == 0u &&
              (size_t(kTokCap) * arena::kNSplitPitch) % 128u == 0u &&
              arena::kNSplitPitch == 3600u && (3584u % 128u) == 0u,
          "rows < N of a split (N a multiple of 8) are whole 128-B lines; a pad in one line");
      const uint32_t lps = uint32_t(n) * uint32_t(arena::kNSplitPitch) / 128u; // lines per split
      const uint32_t total = uint32_t(kRouterSplits) * lps;
#pragma unroll 1
      for (uint32_t g = uint32_t(cta) * uint32_t(kConsumerThreads) + uint32_t(tid); g < total;
           g += uint32_t(kGrid) * uint32_t(kConsumerThreads)) {
        const uint32_t sp = g / lps, l = g - sp * lps;
        // A row's 16-B pad (bytes 3584 .. 3599, never written by NORM) lies inside one line (its
        // offset in the line, 16 r mod 128, is 16-B aligned): that line is kept, so every discarded
        // byte is rewritten by the next call's NORM before any read.
        const uint32_t r = (128u * l) / uint32_t(arena::kNSplitPitch); // the row of its first byte
        const uint32_t pad = r * uint32_t(arena::kNSplitPitch) + 3584u;
        if (pad + 16u <= 128u * l || pad >= 128u * l + 128u)
          l2_discard(arena + arena::n_split_off(int(sp), 0) + size_t(l) * 128u);
      }
    }
    // No PACK phase -- the routed GU units' B operand is gathered from the xq4 rows by
    // warps 9 and 11 (gx_loop); kCntPackTicket / kCntPackDone are not claimed or released (their
    // lines are reset at the call's end). Every consumer thread's generic accesses of the table's
    // low part (build_table's stores and loads) are ordered before the producer's async-proxy
    // copies into the six-slot view's slot 5 that overlaps it: proxy fence, the barrier, then tid
    // 0's arrival on kPackLocalBarOff (one phase per call), which the producer waits before item 5
    // (gu_unit_producer, or the Down phase's first unit).
    fence_proxy_async();
    consumer_sync();
    if (tid == 0)
      mbar_arrive(smem_u32(smem + kPackLocalBarOff));
    if (tid == 0)
      stamp(args, arena, cta, 5);
    // GU units
    bool gudone_early = false; // NVFP4: gu_pend_flush arrived on gb_gudone_bar (GU phase end)
    // NVFP4: the GU phase's pending routed unit (its epilogue runs inside the next routed GU unit,
    // in gu_pend_flush at the phase end, or -- epi_carry -- in the CTA's first Down unit).
    GuPend pend;
    pend.valid = false;
    pend.mma_done = false;
    bool epi_carry = false;
    uint32_t xq_use =
        0; // gb_xq_bar phases: GU staging, then the shared Down units' block image copies
    {
      const int ublk = shgu_blocks(n); // the shared GU units' token blocks
      for (;;) {
        uint32_t u;
        recv(u);
        if (u == kTaskEnd) {
          // The pending unit's epilogue moves into the first Down task when that task is a routed
          // Down unit and the unit's fold rows end below the Down image buffers (npad <=
          // kGuEpiCarryNpad): the producer sent the task right behind this one (the slot of task k
          // + 1; read here, again by recv); it applies the same rule to its own last routed GU unit
          // and first Down task. Uniform: every thread reads the same slot.
          if (pend.valid && pend.g.npad <= kGuEpiCarryNpad) {
            const uint32_t nb = (k + 1u) & 1u;
            mbar_wait(tfull_s + 8u * nb, ((k + 1u) >> 1) & 1u);
            epi_carry = gb_task[nb].word != kTaskEnd && !aux_shared(gb_task[nb].aux);
          }
          if (epi_carry) {
            gu_pend_fold_only(pend, smem, tid, lane, warp, tmem, r5.mma_s,
                              smem_u32(&gb_gudone_bar));
            gudone_early = true;
          } else {
            gudone_early = gu_pend_flush(pend, arena, epoch, smem, tid, lane, warp, tmem, r5.mma_s,
                                         smem_u32(&gb_gudone_bar));
          }
          done_task();
          break;
        }
        // The producer's decoded ticket (task_aux, TaskSlot x0 / x1).
        const uint32_t r = aux_unit(aux);
        const bool shared_unit = aux_shared(aux);
        if (!shared_unit) {
          const int q = aux_q(aux), e = aux_e(aux);
          const Group g = group_unpack(e, q, tx0, tx1); // group_of(e, q), decoded by the producer
          gu_unit_consumer(item5, r5, args, arena, epoch, g, int(r % 8u), smem, tid, lane, warp,
                           tmem, pend);
          pend.g = g;
          pend.slab = int(r % 8u);
          pend.g1v = __ldg(args.g1 + e);
          pend.last = item5 - 1u;
          pend.valid = true;
          pend.mma_done = false;
          pend.gid = int(r / 8u);
          pend.gs = __ldg(args.down_input_global + e);
        } else {
          gu_pend_quiesce(pend, tid, r5.mma_s);
          // Tile and unit block decoded by the producer (x0 / x1); unit block ub starts at router
          // block b (shgu_unit_tokens / kRouterBlock router blocks per unit).
          const int ub = int(tx1);
          const int tile = int(tx0);
          const int ut = shgu_unit_tokens(n);
          const int b = ub * (ut / kRouterBlock);
          const int t1 = ub + 1 == ublk ? n : b * kRouterBlock + ut;
          if (!pend.valid || pend.g.npad <= 8)
            shgu_unit_consumer<true>(cons, args, arena, tile, b, smem, tid, lane, warp, mma_s,
                                     sfa_s, smem_u32(&gb_xq_bar), xq_use, t1, tmem);
          else
            shgu_unit_consumer<false>(cons, args, arena, tile, b, smem, tid, lane, warp, mma_s,
                                      sfa_s, smem_u32(&gb_xq_bar), xq_use, t1, tmem);
          // Published per block (the shared Down units of the block wait its image): the unit's a_s
          // stores precede the bar.sync that ends the unit's consumer; the block's last unit
          // quantises and releases the block's image. A merged tail block: one arrival on each
          // block word, separated by a CTA barrier (sh_block_arrive's tid 0 rewrites gb_lastarr,
          // which every consumer thread of the previous call reads: the barrier orders those reads
          // before it).
          for (int bb = b; bb < nblk && bb * kRouterBlock < t1; ++bb) {
            if (bb > b)
              consumer_sync();
            sh_block_arrive(args, arena, bb, tid);
          }
        }
        done_task();
      }
    }
    // The GU phase's smem (fold, B ring, shared-GU staging) is free: the Down image buffer, which
    // overlaps it, may now be filled by the producer's async-proxy copies (generic writes fenced),
    // unless gu_pend_flush already arrived (gudone_early, uniform: its pend.valid is uniform).
    if (!gudone_early) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      consumer_sync();
      if (tid == 0)
        mbar_arrive(smem_u32(&gb_gudone_bar));
    }
    if (tid == 0)
      stamp(args, arena, cta, 6);
    // DOWN units (NVFP4: whole routed units or halves, dn_hs; FIN waits kDownPiecesPerTok << dn_hs
    // pieces per token)
    const uint32_t dn_hs = dn_half_shift(smem, n, shared);
    // tid 0: the CTA's first FIN ticket, claimed as its Down tasks end: behind its own deferred
    // piece releases (a release waits for the thread's earlier memory operations, so the claim must
    // not precede it), so that the claim's round trip overlaps the Down phase's closing barrier and
    // stamp instead of opening the FIN phase.
    uint32_t fin_first = kNoTicket;
    {
      uint32_t img_use = 0;   // routed Down units staged by this CTA (gb_dnimg_bar phases)
      int sh_img_blk = -1;    // the block whose shared Down image the staging rows hold (-1: none)
      uint32_t shimg_use = 0; // NVFP4: block images the producer copied (kShDnImgBarOff phases)
      // NVFP4: the previous task's releases not yet issued (DnRel): a routed unit's token pieces
      // and / or a shared unit's block word are issued by the next routed unit's idle warps 1..3,
      // or right before the next shared unit / at the phase end (all threads have passed the
      // finished task's closing barriers by then).
      DnRel rel;
      rel.list0 = 0u;
      rel.n = 0;
      rel.blk = -1;
      rel.amt = 0u;
      rel.ntok = n;
      rel.hs = dn_hs;
      for (;;) {
        uint32_t u;
        recv(u);
        if (u == kTaskEnd) {
          dn_rel_issue(arena, smem, rel, tid);
          rel.n = 0;
          rel.blk = -1;
          if (tid == 0)
            fin_first = claim(arena, kCntFinTicket);
          done_task();
          break;
        }
        // The producer's decoded ticket (task_aux, TaskSlot x0 / x1).
        const bool shared_dn = aux_shared(aux);
        if (!shared_dn) {
          // dn_unit_of(r) and group_of(e, q), decoded by the producer (x0: the group's list
          // range, x1: sib | first << 2 | nitems << 8 | amt << 16; the Down units read no packed
          // rows).
          const int q = aux_q(aux), e = aux_e(aux);
          const Group g = group_unpack(e, q, tx0, 0u);
          const int dsib = int(tx1 & 3u), dfirst = int((tx1 >> 2) & 0x3fu),
                    dnitems = int((tx1 >> 8) & 0xffu);
          const uint32_t damt = (tx1 >> 16) & 7u;
          // The group (x1 bits 19..) and the number of routed Down units that copy its image:
          // 4 / amt whole units (one per sibling slab otherwise), times two with halves.
          const int dgid = int(tx1 >> 19);
          const uint32_t dimg_units = (4u / damt) << dn_hs;
          down_unit_consumer(item5, r5, args, arena, g, dsib, dfirst, dnitems, smem, tid, lane,
                             warp, tmem, smem_u32(&gb_dnimg_bar), smem_u32(&gb_nin_bar[2]), img_use,
                             rel, dgid, dimg_units, epi_carry ? &pend : nullptr, epoch,
                             smem_u32(smem + kGuEpiBarOff));
          if (epi_carry) {
            epi_carry = false;
            pend.valid = false;
          }
          ++img_use;
          rel.list0 = g.list0;
          rel.n = g.n;
          rel.blk = -1;
          rel.amt = damt;
        } else {
          // The block's image (shdown_unit_consumer waits its release: the block's shared GU units
          // are done). Page-major (unit r = page r / nblk of block r % nblk): a page's nblk units
          // are adjacent tickets, so its two half pages are streamed from HBM once and the other
          // blocks' copies hit L2 (block-major order re-read every page once per block, 112 units
          // apart); the spread shared units all end well before the phase's last tickets, so the
          // FIN tasks (which wait for their block's 112 units) are not held back.
          // Page and token block decoded by the producer (x0 / x1).
          const int page = int(tx0), blk = int(tx1);
          dn_rel_issue(arena, smem, rel, tid);
          rel.n = 0;
          rel.blk = -1;
          shdown_unit_consumer<kR5Slots, kR5SlotBytes>(
              item5, r5.ring_s, r5.full_s, args, arena, page, blk, smem, tid, lane, warp, r5.mma_s,
              r5.sfa_s, smem_u32(smem + kShDnImgBarOff), shimg_use, sh_img_blk);
          // Released after done_task's barrier (deferred, see above), which also closes the unit
          // (its sh_partial stores before that release).
          rel.blk = blk;
        }
        done_task();
      }
    }
    if (tid == 0)
      stamp(args, arena, cta, 7);
    // FIN (tasks = N x P, P owner ranges per token)
    {
      // Two owner halves per token at every N of the segment (fin_parts; a function of N only).
      const int P = fin_parts(n);
      // Ticket i serves the token of FIN order slot i / P; a CTA whose routed Down units did not
      // build the order (fin_in_down) builds it here (gb_finord_ok is uniform: written behind the
      // Down phase's barriers).
      if (gb_finord_ok == 0u)
        fin_order_build(smem, n, dn_hs, tid, kConsumerThreads, [] { consumer_sync(); });
      const uint32_t total = uint32_t(n * P);
      const uint32_t pieces = uint32_t(kDownPiecesPerTok) << dn_hs;
      const auto tok_of = [&](uint32_t task) { return int(gb_finord[task / uint32_t(P)]); };
      // Every consumer thread's GU / Down-phase generic accesses of the ring and big
      // regions precede the staging copies of the CTA's first FIN task (issued behind the barrier
      // below).
      fence_proxy_async();
      consumer_sync();
      // tid 0 stages the CTA's first task (the ticket claimed at the Down end) into buffer 0; the
      // loop's task k is staged in buffer k & 1. The next ticket is
      // claimed ahead in every wave (the last one included), but only once the staged task's token
      // is complete (its staging acquired it): a CTA waiting on a token holds no second ticket
      // another CTA could serve, and a ticket that remains in the last wave (e.g. one a late CTA
      // has not claimed) is taken by this resident CTA. A claimed-ahead task (< total) is staged by
      // tid 0 while warps 1..7 form the current task's records; a claimed-ahead ticket >= total
      // ends the CTA's FIN loop right behind the current task, without a claim round trip after it.
      uint32_t nxt = kNoTicket; // tid 0: the ticket of the CTA's next task, claimed ahead
      FinSample smp;            // tid 0: the sample of nxt's token (fin_sample), when nxt < total
      if (tid == 0) {
        const uint32_t c0 = fin_first != kNoTicket ? fin_first : claim(arena, kCntFinTicket);
        if (c0 < total) {
          const int p0 = int(c0 % uint32_t(P));
          fin_stage(arena, epoch, tok_of(c0), kWorld * p0 / P, kWorld * (p0 + 1) / P, pieces,
                    shared, smem, 0u);
          nxt = claim(arena, kCntFinTicket);
          if (nxt < total)
            fin_sample(arena, tok_of(nxt), smp);
        }
        gb_fin_task[0] = c0;
      }
      consumer_sync();
      // One barrier per task: tid 0 writes task k + 1's word (gb_fin_task) before iteration k's
      // barrier, and every thread reads task k's word behind iteration k - 1's barrier.
#pragma unroll 1
      for (uint32_t k = 0;; ++k) {
        const uint32_t task = gb_fin_task[k & 1u];
        if (task >= total)
          break;
        const int t = tok_of(task), p = int(task % uint32_t(P));
        const int o0 = kWorld * p / P, o1 = kWorld * (p + 1) / P;
        if (tid == 0) {
          // Task k + 1 into buffer (k + 1) & 1: its previous readers (task k - 1's records) fenced
          // their generic reads and passed the barrier of iteration k - 1, which this thread passed
          // too. nxt is always claimed here (a staged task claims its successor), and the claimed
          // ticket's token is sampled right behind the claim for the next iteration's staging.
          uint32_t nn = kNoTicket; // the ticket claimed ahead after nxt
          if (nxt < total) {
            const int pn = int(nxt % uint32_t(P));
            fin_stage_sampled(arena, epoch, tok_of(nxt), kWorld * pn / P, kWorld * (pn + 1) / P,
                              pieces, shared, smem, (k + 1u) & 1u, smp);
            nn = claim(arena, kCntFinTicket);
            if (nn < total)
              fin_sample(arena, tok_of(nn), smp);
          }
          // Task k + 1 (claimed ahead, staged above when < total; >= total ends the loop), read by
          // every thread behind the barrier below.
          gb_fin_task[(k + 1u) & 1u] = nxt;
          nxt = nn;
        } else if (warp >= 1) {
          fin_records(args, epoch, t, o0, o1, tid - 32, kConsumerThreads - 32, shared, smem, k & 1u,
                      (k >> 1) & 1u);
        }
        // Every thread's generic reads of buffer k & 1 precede the copies of task k + 2 into it
        // (issued by tid 0 behind this barrier) and the later phases' async writes; tid 0's task
        // word for iteration k + 1 precedes every thread's read of it.
        fence_proxy_async();
        consumer_sync();
        fin_discard(arena, t, o0, o1, shared, tid);
      }
    }
    if (tid == 0)
      stamp(args, arena, cta, 8);
    // The grid wait before the first stores into hidden_states / output (the predecessor's readers
    // of the hand-over buffers are complete), then the launch trigger.
    fused_pred_wait();
    if (!last_layer && tid == 0)
      pdl_launch_dependents();
    // OWNER (tasks = N x P, P page ranges of the slice per token)
    delay_consumers(args.delay_ns, tid);
    // Every thread's reads of gb_word before this point precede tid 0's OWNER rewrite of it (FIN's
    // task words are gb_fin_task; delay_consumers has no barrier when delay_ns <= 0).
    consumer_sync();
    // Middle layers (!last_layer): tid 0 makes the CTA's kCntExit arrival right behind
    // its last OWNER claim (the claim that ends its OWNER claims), not at the CTA's exit, so the
    // arrival's round trip overlaps the CTA's OWNER task(s) and the exit only reads its result. Its
    // release covers every counter-line access of the CTA in the call: all of them precede it in
    // tid 0's program order or behind the consumer barriers before it (the OWNER claims are tid 0's
    // own; the producer lane's last claims precede its kTaskEnd tasks, received before FIN). After
    // the arrival the CTA touches no per-call counter word (owner_tok / owner_tok_half read only
    // their inbox records, residual_out and the own packet headers; they write hidden_states /
    // output / aux and the packets), so the last arriver's reset of the per-call counters clears no
    // word a CTA of the call may still read. The call's last layer keeps the arrival at the exit
    // (TAIL claims follow).
    bool exit_early = false; // tid 0: the arrival was made at the last OWNER claim
    uint32_t exit_old = 0u;  // tid 0: its result (kCntExit before the arrival)
    if (n > kGrid) {
      // N > kGrid: tickets of two tokens (2 u, 2 u + 1), N / 2 <= kGrid tickets, one claim per
      // CTA (a ticket >= N / 2 ends the phase for its CTA); half h of the CTA runs token 2 u + h
      // (owner_tok_half). Every thread reads the ticket word before the next barrier, behind which
      // tid 0 may rewrite it (TAIL's claim follows the barrier behind the OWNER loop).
      static_assert(m3batch::seg::ThisRange::kNMax <= 2 * kGrid, "N / 2 <= kGrid pair tickets");
      if (tid == 0) {
        gb_word = claim(arena, kCntOwnerTicket);
        if (!last_layer) {
          exit_old = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
          exit_early = true;
        }
      }
      consumer_sync();
      const int t = 2 * int(gb_word) + tid / kOwnHalfThreads;
      if (2 * int(gb_word) < n)
        owner_tok_half(args, arena, epoch, t, smem, tid);
    } else {
      const int P = tail_parts(n, kDownPagesPerSlice / 2);
      // tid 0 claims the CTA's next OWNER ticket inside every task (owner_tok, behind
      // the barrier that follows the task's record polls: no ticket is held while waiting), the
      // last wave included, so a CTA learns that the phase has no task left without a claim round
      // trip after its last task, and a ticket that remains in the last wave (one a late CTA has
      // not claimed) is taken by this resident CTA.
      uint32_t pre = kNoTicket; // tid 0: the prefetched ticket (owner_tok has a consumer barrier
                                // after its polls)
      for (;;) {
        if (tid == 0) {
          gb_word = pre != kNoTicket ? pre : claim(arena, kCntOwnerTicket);
          pre = kNoTicket;
          if (!last_layer && gb_word >= uint32_t(n * P)) {
            // The claim that ends the CTA's OWNER claims: the early kCntExit arrival.
            exit_old = atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
            exit_early = true;
          }
        }
        consumer_sync();
        const int task = int(gb_word);
        if (task >= n * P)
          break;
        const int t = task / P, p = task % P;
        owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P,
                  kDownPagesPerSlice * (p + 1) / P, smem, tid, tid == 0 ? &pre : nullptr);
      }
    }
    if (tid == 0)
      stamp(args, arena, cta, 9);
    // TAIL (the call's last layer; tasks = N x P, P record ranges per token)
    if (last_layer) {
      // Every thread read OWNER's last ticket word before tid 0 rewrites gb_word for TAIL.
      consumer_sync();
      const int P = tail_parts(n, kDownPagesPerSlice / 2);
      for (;;) {
        if (tid == 0)
          gb_word = claim(arena, kCntTailTicket);
        consumer_sync();
        const int task = int(gb_word);
        if (task >= n * P)
          break;
        const int t = task / P, p = task % P;
        tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
        consumer_sync();
      }
    }
    if (tid == 0)
      stamp(args, arena, cta, 10);
    // Exit: the last CTA of the call (kCntExit completes a multiple of kGrid) resets the per-call
    // lines of the request count's counter set for the next call.
    // Every thread's TMEM accesses (each ended by its wait::ld / wait::st) are ordered before the
    // deallocation: fence::before_thread_sync, the barrier, fence::after_thread_sync in warp 0.
    tc_fence_before();
    consumer_sync();
    if (warp == 0) {
      tc_fence_after();
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                   "r"(moe::kTcCols)
                   : "memory");
    }
    // The exit arrival is acq_rel on the deciding thread: its release covers every
    // counter-line access of this CTA's call (on the call's last layer every write of the call,
    // ordered before tid 0 by the barrier above; on a middle layer the arrival was made at the
    // CTA's last OWNER claim, and only its result is read here); its acquire (the last
    // CTA's arrival reads every earlier CTA's release) precedes the barrier below, which orders
    // every clearing thread after it. The clearing threads' own fence is kept (not relied upon).
    if (tid == 0)
      gb_word = exit_early ? exit_old : atom_add_acq_rel_gpu(cnt(arena, kCntExit), 1u);
    consumer_sync();
    if ((gb_word + 1u) % uint32_t(kGrid) == 0u) {
      fence_acq_rel_gpu();
      uint32_t *lines = cnt(arena, 0);
      for (int i = tid; i < kCntPerCall * int(m3moe::arena::kCounterLine / 4);
           i += kConsumerThreads)
        lines[i] = 0u;
      if (tid == 0)
        cnt(arena, kCntNRows)[0] = 0u; // the n-row count of router input tile 0 (reserved line 96)
      for (int i = 1 + tid; i < n / kTokTile; i += kConsumerThreads)
        cnt(arena, kCntNRows)[i] = 0u; // and of the call's other tiles 1 .. N / kTokTile - 1
      for (int i = tid; i < kHintClaimLines * int(m3moe::arena::kCounterLine / 4);
           i += kConsumerThreads)
        cnt(arena, kCntHintClaim)[i] = 0u; // the L2 hint's claim words (reserved lines 97, 98)
      for (int i = tid; i < kTokCap; i += kConsumerThreads)
        down_tok_word(arena, i)[0] = 0u;
      for (int i = tid; i < (kTokCap + kRouterBlock - 1) / kRouterBlock; i += kConsumerThreads)
        sh_blk_word(arena, i)[0] = 0u;
      for (int i = tid; i < arena::kDnImgGroupsCap; i += kConsumerThreads)
        group_done_word(arena, i)[0] = 0u;
      for (int i = tid; i < arena::kBlocksCap; i += kConsumerThreads)
        sh_q_word(arena, i)[0] = 0u;
    }
    return;
  }
  {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kRoleProducerRegs));
    if (warp == kConsumerWarps + 2) {
      // Launch trigger at entry (lane 0): the grid wait establishes that the IA kernel of this
      // layer has completed, and the trigger lets the next kernel's CTAs occupy the SMs this grid
      // releases as its CTAs finish. The release fence orders lane 0's observations (the receive
      // call's stores, and through its own entry what preceded it) before the trigger; the next
      // receive call's reads of that call's words before its own grid wait (the attention NORM's
      // epoch word of this arena) rest on that call's completion (ia_m3_abi.h "Launch order"), not
      // on this fence: consumer thread 0's unfenced trigger may be the CTA's first.
      if (lane == 0) {
        fused_pred_wait();
        if (!last_layer) {
          fence_acq_rel_gpu();
          pdl_launch_dependents();
        }
      }
      // The early hint (all 32 lanes, behind lane 0's grid wait), then the warp leaves.
      __syncwarp();
      early_wave_hint(args, cta, lane, eh_boost_bar());
      return;
    }
    // Warps 9 and 11 gather the routed GU units' B operand (gx_loop; whole warps, no lane of them
    // takes the grid-dependency wait above).
    if (warp == kConsumerWarps + 1 || warp == kConsumerWarps + 3) {
      gx_loop(args, arena, smem, (warp == kConsumerWarps + 1 ? 0 : 32) + lane);
      return;
    }
    // Every other producer-warp thread but the producer lane leaves here, before the producer
    // lane's loop: no lane of its warp stays parked at a reconvergence point behind a divergent
    // single-thread loop for the whole call (the producer path has no warp-collective operation).
    if (tid != kConsumerThreads)
      return;
    {
      const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
      Producer prod = make_producer(ring);
      producer_lane(prod, args, arena, epoch_get(&gb_epoch), smem);
    }
    return;
  }
}

} // namespace moeb
} // namespace m3moe
