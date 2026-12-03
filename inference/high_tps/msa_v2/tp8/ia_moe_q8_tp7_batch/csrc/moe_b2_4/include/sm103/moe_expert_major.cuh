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
//   TABLE   every CTA: the (expert -> tokens) lists, groups of <= 32 tokens, packed-row offsets.
//   PACK    one task per (token, selection): the token's xq4 row into its group's packed block in
//           the K-page-major layout the tcgen05 B descriptor reads (8-row core matrices).
//   GU      one unit per (expert, slab, group): 28 K pages of the slab against the group's
//           packed rows (N = the group's padded width), h records per (token, selection); then
//           one unit per (shared-expert tile, 64-token block) on MXFP8 pages (mma.sync).
//   DOWN    one unit per (expert, unit index of 4 / 8, group): 14 / 7 page pairs interleaved over
//           the four sibling slabs against the group's h quantized to NVFP4 per (token, expert),
//           FP32 partials into the token's slots; then one unit per (shared-expert page, 64-token
//           block).
//   FIN     one task per (token, owner slice): the four selections' partials weighted and summed
//           in selection order plus the shared expert's, as RS records to the owner rank.
//   OWNER   one task per (token, page pair of the owner slice): the eight ranks' records summed
//           in a fixed order, BF16, hidden / output rows, the all-gather packets.
//   TAIL    one task per (token, page pair of another owner's slice): the all-gather packets
//           into this rank's hidden / output rows.
// This segment builds the NVFP4 instances only (routed experts of NVFP4 pages, nvfp4 != 0); the
// dense-FFN layers run on the dense kernel (moe_dense_body.cuh). A layer without a shared expert
// (sh_gu_pages == sh_down_pages == nullptr) has no shared GU / Down units and FIN adds +0 in its
// place.
// Arithmetic of this segment copy (B = 2 .. 4, N = 16 .. 32): the page formats, record formats and
// rounding steps of the whole-range kernel (csrc/moe, the tolerance reference, not a bitwise one);
// every sigmoid is the root's sigmoid_f32 (__fdiv_rn(1, 1 + expf(-x))): ROUTE, the routed and
// shared SwiGLU and the dense kernel's (moe_dense_prims.cuh). The phases split their work into
// other units than the root's (e.g. the Down unit pairs of dn_unit) with the same per-row sums.
#include "moe_m3_pdl.cuh"
#include "moe_moe_mxfp8_ops.cuh"
#include "segment.h"

namespace m3moe {
namespace moeb {

using namespace moe; // the operators and constants shared with the token-parallel layer

// ---- shared memory: the token-parallel layer's layout plus the expert table after the ring -----
// The ring region (kRingOff ..): the 4-slot ring of kRingSlotBytes (ROUTER / early shared GU
// phases) and the GU / DOWN ring of kRSlots slots of kRBytes
// (below), sized for six NVFP4 pages (the ring uses kRSlots = 5 of them; the sixth keeps the
// region's size and the table's offset); the expert table follows it.
constexpr uint32_t kRingRegionBytes =
    6u * kGuPage4Bytes > m3moe::kRingBytes ? 6u * kGuPage4Bytes : m3moe::kRingBytes; // 138240
constexpr uint32_t kTableOff = moe::kRingOff + kRingRegionBytes;
// The entry tables (list / pos / ent) hold the call's 4 N entries: N <= this segment's kNMax.
constexpr uint32_t kSegEntCap = uint32_t(kTopExperts) * uint32_t(m3batch::seg::ThisRange::kNMax);
constexpr uint32_t kTabCountOff = kTableOff;                        // [kExperts] u32
constexpr uint32_t kTabEoffOff = kTabCountOff + kExperts * 4;       // [kExperts + 1] u32
constexpr uint32_t kTabGbaseOff = kTabEoffOff + (kExperts + 1) * 4; // [kExperts + 1] u32
constexpr uint32_t kTabSbOff = kTabGbaseOff + (kExperts + 1) * 4;   // [kExperts + 1] u32
constexpr uint32_t kTabListOff = kTabSbOff + (kExperts + 1) * 4;    // [kSegEntCap] u16
constexpr uint32_t kTabPosOff = kTabListOff + kSegEntCap * 2;       // [kSegEntCap] u16
constexpr uint32_t kTabEntOff = kTabPosOff + kSegEntCap * 2;        // [kSegEntCap] u16
constexpr uint32_t kTabMiscOff = kTabEntOff + kSegEntCap * 2;       // [32] u32
// kTabMiscOff words: [0, 4) build_table's packed warp totals ([warp]), [16, 20) its warp maxima of
// the expert counts, kTabMaxCntWord the table's largest expert count.
constexpr int kTabMaxCntWord = 20;
// Tokens per shared GU token group (two token tiles; shgu_unit_consumer).
constexpr int kRgUnitTok = 2 * kTokTile;
// [kSegEntCap] u16: the expert of global group id gid. In this segment an expert holds at most
// N <= kNMax tokens (its four selections per token are distinct), so each selected expert is
// exactly one group (kNMax <= kGroupCap): the ids enumerate the selected experts in expert order.
constexpr uint32_t kTabGexpOff = kTabMiscOff + 128;
constexpr uint32_t kDynamicSmemBytes = kTabGexpOff + kSegEntCap * 2;
static_assert(m3batch::seg::ThisRange::kNMax <= kGroupCap && kTabGexpOff % 4u == 0u,
              "one group per selected expert: gid = the expert's rank");
static_assert(kDynamicSmemBytes + 1536u <= 232448u && kTableOff % 16u == 0u &&
                  kSegEntCap * 2u % 16u == 0u,
              "expert-major smem fits beside the static arrays");
static_assert(kSegEntCap <= uint32_t(kGroupsCap) && kSegEntCap % 32u == 0u,
              "entry tables: the segment's 4 N entries");
static_assert(uint32_t(kConsumerWarps) * kExperts * 4u <= m3moe::kRingBytes,
              "segment counts in the idle ring");
// setmaxnreg gives the producer warps 56 registers and the consumer warps 224, the same 64,512 per
// CTA: the producer path (per-item copy address and phase arithmetic) needs more than 40.
constexpr int kProducerRegsRs = 56, kConsumerRegsRs = 224;
static_assert(kProducerRegsRs % 8 == 0 && kConsumerRegsRs % 8 == 0 &&
                  kConsumerThreads * kConsumerRegsRs + kProducerThreads * kProducerRegsRs ==
                      kConsumerThreads * kConsumerRegs + kProducerThreads * kProducerRegs,
              "the register split keeps the CTA's register total");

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
__device__ __forceinline__ uint32_t claim(uint8_t *arena, int id) {
  return atomicAdd(cnt(arena, id), 1u);
}
// The reserved counter lines 96 .. 127 of moe_m3_abi.h that this copy uses (none of 32 .. 63);
// every one is zeroed by the call's last CTA at exit, with the per-call lines 0 .. 30:
//   line 96         kCntShGuEarly  the early shared GU tickets (word 0)
//   line 97         kCntNormN      NORM's n-row releases per token tile (words 1 .. 4)
//   line 98         kCntShSlice    the shared Down units done per owner slice (word per block,
//                                  eight 4-bit fields)
//   lines 99 .. 126 kCntRouteRep   seven replicas of every token's first route record
//   line 127        kNormTickLine  NORM's ticket word, on the counter set of kBMin only (one word
//                                  for every call of the segment's range)
// Route record replicas: reserved lines 99 .. 126 hold seven copies of every token's
// first route record's ids and epoch tag (weight word 0), replica r of token t at line 99 + 4
// r, byte 16 t; each written by one lane (1 .. 7) of the token's ROUTE task with one 16-B store
// ahead of lane 0's primary store, polled by TABLE of CTA c on replica c % 7, zeroed by the
// call's last CTA with the other reserved lines.
constexpr int kCntRouteRep = m3moe::arena::kReservedLine0 + 3;
constexpr int kRouteReps = 7, kRouteRepLines = 4;
static_assert(kCntRouteRep + kRouteReps * kRouteRepLines <= m3moe::arena::kCounterLines &&
                  m3batch::seg::ThisRange::kNMax * 16 <=
                      kRouteRepLines * int(m3moe::arena::kCounterLine),
              "seven route record replicas of kNMax tokens fit reserved lines 99 .. 126");
__device__ __forceinline__ uint8_t *route_rep(uint8_t *arena, int r, int t) {
  return reinterpret_cast<uint8_t *>(cnt(arena, kCntRouteRep + kRouteRepLines * r)) + 16 * t;
}
// NORM's ticket line: reserved line 127 of the counter set of the segment's smallest
// request count (segment.h kBMin), the same word for every call of the segment's range, so that the
// CTA's NORM claim needs no request-table load and goes out at entry, beside that load. Word 0 is a
// per-call ticket counter (one atomicAdd per CTA per call, tickets 0 .. kGrid - 1), zeroed by the
// call's last CTA with the other per-call lines (it is no line of another kernel: lines 96 .. 127
// are this kernel's, and only this segment's instances, whose calls never overlap on one arena, use
// the sets of B in [kBMin, kBMax]); kCntNormTicket (line 0 of the call's set) is not claimed.
constexpr int kNormTickLine = m3moe::arena::kCounterLines - 1;
static_assert(kCntRouteRep + kRouteReps * kRouteRepLines <= kNormTickLine,
              "the NORM ticket line lies past the route record replicas");
__device__ __forceinline__ uint32_t *norm_tick_word(uint8_t *arena) {
  return reinterpret_cast<uint32_t *>(
      arena + m3moe::arena::counter_set_off(m3batch::seg::ThisRange::kBMin) +
      size_t(kNormTickLine) * m3moe::arena::kCounterLine);
}
// A record poll at gpu scope (one 16-B load of the data and its epoch tag), re-polled at once:
// TABLE's polls spread over the seven replicas of each record (a seventh of the pollers per line).
__device__ __forceinline__ void wait_rec_short(const void *a, uint32_t epoch, uint32_t &w0,
                                               uint32_t &w1, uint32_t &w2) {
  uint64_t lo, hi;
  ld_rec_gpu(a, lo, hi);
  while (uint32_t(hi >> 32) != epoch) // re-polled at once
    ld_rec_gpu(a, lo, hi);
  w0 = uint32_t(lo);
  w1 = uint32_t(lo >> 32);
  w2 = uint32_t(hi);
}
// Ticket loops of the consumers (NORM, ROUTE, PACK, FIN, OWNER): while at least kGrid tickets
// remain behind the current one (ticket + kGrid < total: only when the phase has more tasks than
// CTAs), tid 0 claims the CTA's next ticket right after reading the current one, so the claim's
// round trip overlaps the task instead of following it; in the last wave every claim is made after
// the task (one held ticket per CTA there, the phase's end unchanged). A prefetched ticket is the
// next one processed by the CTA (kNoTicket: none held). Every loop that prefetches has a consumer
// barrier between all threads' reads of the broadcast word and tid 0's next write of it.
constexpr uint32_t kNoTicket = 0xffffffffu;
// The shared expert's GU tickets (early shared GU, see producer_lane): reserved line 96 of the
// request count's set (kReservedLine0, free for this kernel), zeroed by the last CTA of a call.
constexpr int kCntShGuEarly = m3moe::arena::kReservedLine0;
// NORM's BF16 rows n (the ROUTER's only input) are released on a line of their own, ahead of the
// MXFP8 / NVFP4 images and residual_out (kCntNormDone): reserved line 97 of the request count's set
// (free for this kernel). Word 1 + i counts token tile i's n rows (one arrival per
// token, target 8 = kTokTile; word 0 unused), zeroed by the last CTA of a call with line
// 96. Its only waiter is the router job's tid 0, per tile before that tile's staging copy.
constexpr int kCntNormN = m3moe::arena::kReservedLine0 + 1;
static_assert(kCntNormN < m3moe::arena::kCounterLines && kCntNormN != kCntShGuEarly &&
                  m3batch::seg::ThisRange::kNMax / kTokTile + 1 <= 5,
              "the n rows' line is a reserved line; its tile words 1 .. 4 are zeroed at exit");
// The shared expert's FIN readiness per owner slice: reserved line 98 of the request count's set
// (free for this kernel), word blk = eight 4-bit fields, field o = the block's shared Down units
// done whose page lies in owner slice o (sh_unit_slice_inc). Released by every shared Down unit
// next to its arrival on line 80 (kCntShBlk: completed shared Down units of the block, +1 per
// unit); polled by FIN (only its own slices' fields); zeroed by the last CTA of a call together
// with lines 96 / 97.
constexpr int kCntShSlice = m3moe::arena::kReservedLine0 + 2;
static_assert(kCntShSlice < m3moe::arena::kCounterLines && kCntShSlice != kCntShGuEarly &&
                  kCntShSlice != kCntNormN,
              "the shared slice line is a reserved line of the request count's counter set");
__device__ __forceinline__ void count_release(uint8_t *arena, int id, uint32_t v) {
  red_release_gpu_add(cnt(arena, id), v);
}
__device__ __forceinline__ void wait_count(uint8_t *arena, int id, uint32_t target) {
  while (static_cast<int32_t>(ld_relaxed_gpu(cnt(arena, id)) - target) < 0)
    ; // one polling thread: spin on the relaxed load, no back-off
  fence_acquire_gpu();
}
__device__ __forceinline__ uint32_t *down_tok_word(uint8_t *arena, int tok) {
  return cnt(arena, kCntDownTok + (tok >> 5)) + (tok & 31);
}
__device__ __forceinline__ uint32_t *sh_blk_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShBlk) + blk;
}
__device__ __forceinline__ uint32_t *sh_slice_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShSlice) + blk;
}
// The per-call word of expert group gid: its GU epilogues' arrivals, then the release of its Down
// B image.
__device__ __forceinline__ uint32_t *group_done_word(uint8_t *arena, int g) {
  return cnt(arena, kCntGroupDone + (g >> 5)) + (g & 31);
}
__device__ __forceinline__ uint32_t *sh_q_word(uint8_t *arena, int blk) {
  return cnt(arena, kCntShQ) + blk;
}
// Each slab publishes its portion of the static FC2 image. The last arrival makes the entire image
// ready.
constexpr uint32_t kGroupImgTarget = uint32_t(kGuTcSlabs);
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(a), "r"(v)
               : "memory");
  return old;
}
// A claim of the call's last ticket loop (OWNER on a middle layer, TAIL on the call's last layer),
// whose failing / single claim elects the CTA that resets the per-call lines (see the exit): an
// acq_rel RMW. Release: the CTA's earlier accesses of the per-call lines (every thread's, ordered
// before tid 0 by the consumer barriers since, and the producer thread's claims, ordered by the
// task channel's mbarriers; the release is cumulative) precede it. Acquire: the electing claim
// reads the end of the line's release sequence (every CTA's claim); the electee's tid 0 also fences
// (fence.acq_rel) before the barrier its clearing threads pass (see the exit).
__device__ __forceinline__ uint32_t claim_acq_rel(uint8_t *arena, int id) {
  return atom_add_acq_rel_gpu(cnt(arena, id), 1u);
}
// Cache hint: the 128-B line at p (128-B aligned) of an arena scratch region is dead for the rest
// of the call -- L2 drops it without writing it back. Issued only after the line's last reader in
// the call completed (each discard point states its lines' last reader); the next call rewrites
// every byte before reading.
__device__ __forceinline__ void l2_discard(const void *p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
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

// NORM of token t (the token-parallel layer's norm_token with the N-token arena as destination):
// z = x + r, residual_out = BF16(z), rs = torch's reciprocal-root statistic, n = BF16((z rs)
// (1 + gamma)) -> the BF16 row (router), the MXFP8 image xq / scales (shared expert), the NVFP4
// image xq4 (routed experts); the rows x (kNormXOff), r (kNormResOff) and gamma (kNormGammaOff)
// are in smem (gamma behind nin_bar + 16; r landed: the caller waited the token's phase of
// nin_bar + 8).
template <bool kNv>
__device__ __forceinline__ void norm_token_n(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t nin_bar_s) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;
  float gamma_one[32];

  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  float rs_mine = 0.f; // the statistic (active threads)
  uint4 res_w[4];      // residual_out = BF16(z), stored behind the kCntNormN release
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
    // gamma (landed: phase_norm waited nin_bar + 16 before the task) read here, with the x / r
    // rows, so that every generic access of the NORM region precedes the one proxy fence below.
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
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG);
    {
      // Every active thread forms the statistic itself from the seven warp sums, in the same fixed
      // order (bitwise the value tid 0 alone formed and broadcast through red[32]
      // behind a consumer barrier); tid 0 publishes it.
      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      rs_mine = gemma_rs_mean(mean, kRmsNormEps);
      if (tid == 0)
        publish_norm_factor(arena, t, rs_mine, epoch);
    }

    // residual_out = BF16(z), packed here from the registers (z is overwritten by n below) and
    // stored with 16-B stores only behind the kCntNormN release: that release then
    // drains only the n rows; residual_out is published with the images by the closing consumer
    // barrier and the norm stamp / kCntNormDone releases (tid 0 fences the generic stores for
    // async-proxy readers first).
#pragma unroll
    for (int i = 0; i < 4; ++i)
      res_w[i] = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
  }
  // (The NORM region's proxy fence follows the n rows, ahead of the next barrier.)
  const float rs = rs_mine;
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
  // The n rows are the ROUTER's only input: every thread's n stores (above; its residual_out stores
  // follow the release below) precede this barrier, then thread kG (warp 7, idle in
  // the NORM arithmetic) fences them for the router's async-proxy staging copies and releases the
  // token on kCntNormN; the images below (xq, xq4), the norm factor record and the norm stamp
  // follow on kCntNormDone. Nothing but the n rows is read behind a kCntNormN acquire (ROUTER's
  // staging copies).
  static_assert(kG < kConsumerThreads && kG % 32 == 0,
                "the releasing thread is outside NORM's warps");
  // Every consumer thread (norm_row_n's x-row writers include threads >= kG): its generic accesses
  // of the NORM region (the x-row writes, the x / r / gamma reads, all above) precede the next
  // task's async-proxy copy into the residual staging row (issued by tid 0 behind the barriers that
  // follow) and the router staging copies into the region (buffer 1 covers gamma); red[] (kRedOff,
  // past the fold region) is never an async-proxy destination. The red[] warp sums read above by
  // every active thread are rewritten (amax at red[8..]) only behind named barrier 3 below.
  fence_proxy_async();
  consumer_sync();
  if (tid == kG) {
    fence_proxy_async_global();
    red_release_gpu_add(cnt(arena, kCntNormN) + 1 + (t / kTokTile), 1u); // the tile's n-row word
  }

  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<uint4 *>(a.residual_out + size_t(t) * kH + 8 * tid + 1792 * i) = res_w[i];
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

  // The NVFP4 image xq4: its readers are the NVFP4 GU producer's B / SFB copies, PACK and the NVFP4
  // GU epilogue's s_t loads.
  norm_token_nvfp4_n(arena, t, z, n_amax, red, tid, lane, warp, active);
  consumer_sync();
  if (tid == 0) {
    fence_proxy_async_global(); // the release follows the Y stores across the barrier
    // One release fence for both publications (a release pattern each: fence.acq_rel, then a strong
    // relaxed write): the kCntNormDone arrival first, then the token's stamp (the next layer's
    // readers). Two release operations would each wait for the other's write.
    fence_acq_rel_gpu();
    red_relaxed_gpu_add(cnt(arena, kCntNormDone), 1u);
    st_relaxed_gpu(Stamp::at(arena, norm_token_stamp(t)).word, epoch);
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
// The owners' records of the token in the instance's owner geometry (ia::AttnOwners: the
// attention ranks 1..7, 1024 rows each; AttnOwnersOfCall::inbox2_off) into the x row at kNormXOff
// (records are polled on the epoch tag); the call's last layer
// also stores the other owners' slices into attn_out (this rank's slice is the attention kernel's;
// rank 0 owns none, so it stores every slice).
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

// The NORM phase on the consumer warps: one token per CTA at most (N <= kNMax <= kGrid: the grid's
// kGrid claims of the NORM ticket word cover the N tokens). The ticket t was claimed by tid 0 at
// entry (norm_tick_word; broadcast through gb_norm_tick behind the entry barrier),
// and tid 0 read the X-ready lines of every request count of the range there too (xr_seen: the
// call's one), so neither round trip waits for the request-table load. Per token the residual row
// is bulk-copied by tid 0 (nin_bar + 8) behind the X-ready acquire, the attention row decoded by
// all (epoch-tagged records: no acquire needed), then norm_token_n. The residual rows are released
// by the attention kernel's X-ready counter lines of the call's request count's set
// (ia::x_ready_arrivals(N) arrivals per call on each replica line; the IA arena carries the same
// use count as this arena). A CTA without a NORM ticket (t >= N) skips the phase (its later readers
// of NORM's rows acquire kCntNormN / kCntNormDone themselves).
template <bool kNv>
__device__ __forceinline__ void phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                           int warp, uint32_t nin_bar_s, int t, uint32_t xr_seen,
                                           bool res_issued, bool last_layer) {
  const int n = a.tokens;
  static_assert(m3batch::seg::ThisRange::kNMax <= kGrid,
                "one NORM ticket per CTA covers the segment's N tokens");
  if (t >= n) { // uniform (gb_norm_tick)
    // The entry's gamma copy (nin_bar + 16, phase 0) has landed before any later async write of the
    // region: tid 0, whose table barrier arrival precedes the producer's use of the barrier's later
    // phases (the Down phase's second image buffer), waits it, as every thread of a NORM CTA does
    // below; the producer lane, which issues the router staging copies (buffers 0 / 1 cover
    // gamma's bytes), waits it itself before them.
    if (tid == 0)
      mbar_wait(nin_bar_s + 16, 0);
    return;
  }
  if (tid == 0 && !res_issued) { // (else issued before the entry barrier)
    // X rows released (every replica line; the first suffices): the value read at entry, re-polled
    // only while it is short of this call's target.
    const uint32_t *line =
        reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(a.requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    uint32_t v = xr_seen;
    while (static_cast<int32_t>(v - ia::x_ready_arrivals(n) * epoch_b) < 0) {
      __nanosleep(64);
      v = ld_relaxed_gpu(line);
    }
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
    bulk_g2s(smem_u32(smem + kNormResOff), a.residual_in + size_t(t) * kH, kH * 2, nin_bar_s + 8);
  }
  norm_row_n(a, epoch, t, smem, tid, last_layer);
  mbar_wait(nin_bar_s + 16, 0); // gamma landed
  consumer_sync();
  mbar_wait(nin_bar_s + 8, 0u); // the residual row (one NORM task per CTA per call: phase 0)
  norm_token_n<kNv>(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s);
  consumer_sync();
}

constexpr uint32_t kRtPitch = uint32_t(kRouterK) * 2u + 16u;    // 3600
constexpr uint32_t kRtBufBytes = uint32_t(kTokTile) * kRtPitch; // 28800
static_assert((kRtPitch / 4u) % 32u == 4u && kRtPitch % 16u == 0u && kRtBufBytes % 16u == 0u &&
                  moe::kBigOff + 2u * kRtBufBytes <= moe::kBigOff + moe::kBigBytes,
              "two router staging buffers fit the big region, bank-spread token rows");
__device__ __forceinline__ void router_block(const Args &a, uint8_t *arena, uint32_t epoch,
                                             uint32_t job, uint8_t *smem, int tid, int lane,
                                             int warp, const Ring &ring, uint32_t item0,
                                             uint32_t rt_bar_s, uint32_t sfa_bar_s,
                                             uint32_t mma_bar_s) {
  const int blocks = (a.tokens + kRouterBlock - 1) / kRouterBlock;
  const int blk = int(job) % blocks, tj = int(job) / blocks; // (tile, split) job index 0..95
  const int tile = tj >> 2, split = tj & 3;
  const int t0 = blk * kRouterBlock, t1 = min(t0 + kRouterBlock, a.tokens);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  const uint32_t raw_s = smem_u32(smem);
  // Every token tile of the job is staged by one bulk copy (the producer lane): tile k into buffer
  // k on gb_rt_bar[k] (phase 0: this segment's CTAs run at most one router job per call, N <= 32
  // gives at most four tiles), each issued as soon as its n rows are released, from the job's
  // start: tiles 0 / 1 in the big region, tiles 2 / 3 (N > 16) into ring slots 2 / 3 (free: the lo
  // plane's pages are not ring items). Those two slots are no ring items of this call before the
  // table barrier when N > 16: the job is the CTA's first use of the ring (item0 == 0, one router
  // job per CTA: items 0 / 1, slots 0 / 1) and a router CTA runs no early shared GU unit at N >= 16
  // (producer_lane), so the producer's next ring items follow the table barrier (the five-slot
  // ring), which every consumer passes after the job's last read of the tiles (fenced for those
  // async-proxy writes, below and in TABLE). At N <= 16 the job has two tiles and slots 2 / 3 take
  // the CTA's next ring items at once. The eight rows of split `split` are consecutive in the
  // split-major n rows at the staging pitch (kRtPitch == kNSplitPitch), written by NORM.
  static_assert(m3batch::seg::ThisRange::kNMax <= 4 * kTokTile && kRingSlots >= 4 &&
                    kRtBufBytes <= kRingSlotBytes,
                "a router job's tiles fit two big-region buffers and ring slots 2 / 3");
  const int ntiles = (t1 - t0) / kTokTile;
  const auto buf_s = [&](int k) {
    return k < 2 ? raw_s + moe::kBigOff + uint32_t(k) * kRtBufBytes
                 : ring.ring_s + uint32_t(k) * kRingSlotBytes;
  };
  // Tiles 2 / 3 in ring slots 2 / 3 rely on the job being the CTA's first ring use (see above).
  if (ntiles > 2 && item0 != 0u)
    __trap();
  static_assert(size_t(kRtPitch) == arena::kNSplitPitch && kRouterK * 4 == kH,
                "the split-major n rows are one bulk copy per token tile at the staging pitch");
  uint32_t page_s[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots);
    mbar_wait(ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
    page_s[p] = ring.ring_s + slot * kRingSlotBytes;
  }
  // The A fragments of the hi pages are the same for every token tile of the job: loaded once.
  uint4 af0[7], af1[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    af0[i] = router_a_frag(page_s[0], warp * 7 + i, lane);
    af1[i] = router_a_frag(page_s[1], warp * 7 + i, lane);
  }
  // The pages are read (every warp's A fragments are in registers; nothing else reads them): the
  // hi pages' slots are released here, behind this barrier, instead of after the job (the slot
  // protocol: sfa by lane 0 of warps 4..7, mma by tid 0), so that the CTA's next ring items in
  // those slots stream while the job runs. Every reading thread fences its generic reads of the
  // slots for the async-proxy writes (refills) first.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
#pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    const uint32_t slot = (item0 + uint32_t(p)) % uint32_t(kRingSlots);
    if (warp >= 4 && lane == 0)
      mbar_arrive(sfa_bar_s + slot * 8u);
    if (tid == 0)
      mbar_arrive(mma_bar_s + slot * 8u);
  }
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    const int kt = (tt - t0) / kTokTile;
    mbar_wait(rt_bar_s + 8u * uint32_t(kt), 0u);
    // B fragments: the eight tokens' BF16 pairs of the split's K range (token tk = lane / 4).
    uint32_t b0[2][7], b1[2][7];
    {
      const int tk = lane >> 2;
      const uint32_t xrow = buf_s(kt) + uint32_t(tk) * kRtPitch;
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < 7; ++i) {
          const uint32_t kk = uint32_t(p * kRouterPageK + (warp * 7 + i) * 16 + 2 * (lane & 3));
          b0[p][i] = lds_u32(xrow + kk * 2u);
          b1[p][i] = lds_u32(xrow + kk * 2u + 16u);
        }
    }
    float accp[2][4] = {};
    float accq[7][4] = {};
#pragma unroll
    for (int i = 0; i < 7; ++i)
      hmma_bf16(accp[i & 1], af0[i], b0[0][i], b1[0][i]);
#pragma unroll
    for (int i = 0; i < 7; ++i)
      hmma_bf16(accq[i], af1[i], b0[1][i], b1[1][i]);
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float page1 =
          __fadd_rn(__fadd_rn(__fadd_rn(accq[0][r], accq[1][r]), __fadd_rn(accq[2][r], accq[3][r])),
                    __fadd_rn(__fadd_rn(accq[4][r], accq[5][r]), accq[6][r]));
      acc[r] = __fadd_rn(__fadd_rn(accp[0][r], accp[1][r]), page1);
    }
    // Tile kt's partials in a fold buffer of its own (tile k at fold + 1024 k floats,
    // four 4-KB buffers in the fold region, idle during the job), so the fold readers of tile kt
    // need no second barrier before tile kt + 1's partial stores; the job's done_task barrier
    // closes the last tile.
    static_assert(4u * uint32_t(kConsumerWarps) * 128u * 4u <= moe::kFoldBytes,
                  "four token tiles' router folds fit the fold region");
    float *const tfold = fold + kt * (kConsumerWarps * 128);
    router_store_partial(tfold, warp, lane, acc);
    consumer_sync();
    if (tid < kTokTile * kRouterTileExperts) {
      const int k = tid >> 4, e = tid & 15;
      const float v = router_fold_partial(tfold, k, e);
      router_record_store(
          reinterpret_cast<uint64_t *>(arena + arena::router_part_off(split, tt + k)) +
              tile * kRouterTileExperts + e,
          v, epoch);
    }
  }
  if (ntiles > 2) {
    // Token tiles 2 / 3 sat in ring slots 2 / 3: every thread's B fragment reads of them are done
    // (the last tile's fold barrier); fenced for the async-proxy writes into the slots behind the
    // table barrier (no ring item of the call occupied them: nothing to release).
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
  }
}

// ---- ROUTE task: token t's top-4 from the four split records -----------------------------------
// The token-parallel layer's route_token on the N-token planes; the route record {ids01, ids23, w0,
// epoch} {w1, w2, w3, epoch} and route_ids[t]. With route_parts(N) == 2 (N <= 24) each
// token has two ROUTE tasks on two CTAs (tickets t and N + t): both compute the same selection (the
// same records and arithmetic), part 0 stores the records, and each part issues half of the
// selected experts' L2 hint.
__host__ __device__ constexpr int route_parts(int n) { return n <= 24 ? 2 : 1; }
// ROUTE's L2 hint (NVFP4 layers): lane k < 4 hints a byte range of expert ids[k]'s GU image
// (K-page-major, page 8 kp + slab, kGuPage4Bytes each) given by the constants below; with two
// parts (N <= 24) part 0 hints ids[0] / ids[1] and part j range j of ids[2] / ids[3]; at N = 24
// ids[3] is not hinted. At N = 32 the fourth selection (lane 3) takes the third's range (K pages
// 7..10). A cache hint only (weak; the GU units' own bulk copies read the pages, L2 hits or not);
// the duplicate experts of other tokens repeat it. A function of N only (this segment's range).
// Every range is ONE prefetch below 2^20 bytes (a larger size acts as if wrapped modulo 2^20).
constexpr uint32_t kHb16A = 483328u;              // N <= 16, lanes 0 / 1, part 0: pages [0, 20.98)
constexpr uint32_t kHb16B = 241664u;              // lanes 2 / 3: 10.49 pages per part,
constexpr uint32_t kHb16O1 = 56u * kGuPage4Bytes; // part 1's from K page 7 (part 0's from 0)
constexpr uint32_t kHb24A = 32u * kGuPage4Bytes;  // N = 24, lanes 0 / 1, part 0: K pages 0..3
constexpr uint32_t kHb24B = 16u * kGuPage4Bytes; // lane 2: part 0 K pages 0..1, part 1 K pages 7..8
constexpr uint32_t kHb32A = 32u * kGuPage4Bytes; // N = 32, lanes 0 / 1: K pages 0..3
constexpr uint32_t kHb32C = 32u * kGuPage4Bytes; // lanes 2 / 3: K pages 7..10
constexpr uint32_t kHb32CO = 56u * kGuPage4Bytes;
static_assert(kHb16A < (1u << 20) && kHb16B < (1u << 20) && kHb24A < (1u << 20) &&
                  kHb24B < (1u << 20) && kHb32A < (1u << 20) && kHb32C < (1u << 20) &&
                  kHb16A % 16u == 0u && kHb16B % 16u == 0u,
              "each hint range is one prefetch below 2^20 bytes, a multiple of 16");
__device__ __forceinline__ void route_hint(const Args &a, const int (&ids)[kTopExperts], int t,
                                           int part, int lane) {
  if (lane < kTopExperts) {
    int mine_id = ids[0];
#pragma unroll
    for (int k = 1; k < kTopExperts; ++k)
      mine_id = lane == k ? ids[k] : mine_id;
    // The ranges of the constants above: lanes 0 / 1 (experts ids[0] / ids[1]) on part 0 only,
    // lanes 2 / 3 one range per part (two parts at N <= 24); at N = 24 the fourth selection is
    // not hinted; at N = 32 (one part) every lane one range (lanes 0 / 1 K pages 0..3, lanes 2 / 3
    // K pages 7..10).
    static_assert(route_parts(24) == 2 && route_parts(32) == 1, "two parts at N <= 24 only");
    uint32_t off, bytes;
    if (a.tokens <= 16) {
      off = lane < 2 || part == 0 ? 0u : kHb16O1;
      bytes = lane < 2 ? (part == 0 ? kHb16A : 0u) : kHb16B;
    } else if (a.tokens <= 24) {
      off = lane < 2 || part == 0 ? 0u : kHb16O1; // N = 24: part 1 from K page 7
      bytes = lane == 3 ? 0u : (lane < 2 ? (part == 0 ? kHb24A : 0u) : kHb24B);
    } else {
      off = lane < 2 ? 0u : kHb32CO;
      bytes = lane < 2 ? kHb32A : kHb32C;
    }
    if (bytes != 0u)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                       a.gu_pages + size_t(mine_id) * kGuExpert4Bytes + off),
                   "r"(bytes)
                   : "memory");
  }
}
__device__ __forceinline__ void route_task(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                           int part, uint8_t *smem, int tid, int lane, int warp) {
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
    bool missing = false;
#pragma unroll
    for (int split = 0; split < 4; ++split)
      missing = missing || uint32_t(records[0][split] >> 32) != epoch ||
                uint32_t(records[1][split] >> 32) != epoch;
    while (missing) {
      // Re-poll at once (spin): a sleep between these polls only adds its length to the task.
      missing = false;
#pragma unroll
      for (int split = 0; split < 4; ++split)
        if (uint32_t(records[0][split] >> 32) != epoch ||
            uint32_t(records[1][split] >> 32) != epoch) {
          router_record_load_pair(part + split * kPlane, records[0][split], records[1][split]);
          missing = true;
        }
    }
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
    // Lanes 1..7: the replicas of the ids record (TABLE's only poll target), stored as soon as the
    // ids are known, ahead of the weight math below: one 16-B store each of the ids
    // and the tag; TABLE reads only those, so a replica's weight word carries 0 (FIN reads the
    // weights from the primary record). gpu scope: the route records' readers are
    // threads of this GPU.
    if (part == 0 && lane >= 1 && lane <= kRouteReps)
      st_rec_gpu(route_rep(arena, lane - 1, t), uint32_t(ids[0]) | (uint32_t(ids[1]) << 16),
                 uint32_t(ids[2]) | (uint32_t(ids[3]) << 16), 0u, epoch);
    // The L2 hint right behind the replicas, ahead of the weight math and the primary record:
    // the GU phase streams these pages first; the HBM is mostly idle between ROUTE and the
    // GU copies.
    route_hint(a, ids, t, part, lane);
    const float s0 = __shfl_sync(0xffffffffu, mine, 0), s1 = __shfl_sync(0xffffffffu, mine, 1);
    const float s2 = __shfl_sync(0xffffffffu, mine, 2), s3 = __shfl_sync(0xffffffffu, mine, 3);
    const float ssum = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
    const float norm = ssum > 0.f ? ssum : 1.f;
    const float w = __fmul_rn(__fdiv_rn(mine, norm), 2.0f);
    const float w0 = __shfl_sync(0xffffffffu, w, 0), w1 = __shfl_sync(0xffffffffu, w, 1);
    const float w2 = __shfl_sync(0xffffffffu, w, 2), w3 = __shfl_sync(0xffffffffu, w, 3);
    if (part == 0 && lane == 0) {
      uint8_t *rec = arena + arena::route_off(t);
      // The ids record first (TABLE polls it; FIN reads both behind its piece acquire, re-polling a
      // record whose tag is not this call's).
      st_rec_gpu(rec, uint32_t(ids[0]) | (uint32_t(ids[1]) << 16),
                 uint32_t(ids[2]) | (uint32_t(ids[3]) << 16), __float_as_uint(w0), epoch);
      st_rec_gpu(rec + 16, __float_as_uint(w1), __float_as_uint(w2), __float_as_uint(w3), epoch);
      if (a.route_ids != nullptr) {
#pragma unroll
        for (int k = 0; k < kTopExperts; ++k)
          a.route_ids[t * kTopExperts + k] = ids[k];
      }
    }
  }
  // Every thread's generic smem accesses of the task (the big-region scratch) precede later
  // async-proxy copies into the region (the early shared GU staging) across this barrier (the
  // router CTA's caller adds no fence + barrier of its own).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// ---- TABLE: the expert -> (token, selection) lists, groups and packed-row offsets --------------
// Built by every CTA from the N tokens' route records (polled on their epoch tags): entry i = 4 t +
// s has expert ent[i]; count[e], eoff[e] (list offsets), list[eoff[e] + j] = i in increasing i,
// pos[i] = j; groups of kGroupCap tokens: gbase[e] = first group id of e (gbase[kExperts] = G);
// packed sub-blocks of 8 rows: sb[e] = first sub-block of e (a full group = 4 sub-blocks, the last
// group of e ceil(n / 8)), sb[kExperts] = total.
__device__ __forceinline__ void build_table(const Args &a, uint8_t *arena, uint32_t epoch,
                                            uint8_t *smem, int tid, int lane, int warp) {
  uint32_t *mask = reinterpret_cast<uint32_t *>(smem + kTabCountOff);
  uint32_t *eoff = reinterpret_cast<uint32_t *>(smem + kTabEoffOff);
  uint32_t *gbase = reinterpret_cast<uint32_t *>(smem + kTabGbaseOff);
  uint32_t *sb = reinterpret_cast<uint32_t *>(smem + kTabSbOff);
  uint16_t *list = reinterpret_cast<uint16_t *>(smem + kTabListOff);
  uint16_t *pos = reinterpret_cast<uint16_t *>(smem + kTabPosOff);
  uint16_t *ent = reinterpret_cast<uint16_t *>(smem + kTabEntOff);
  const int n = a.tokens;
  // With N <= kNMax = 32 (static_assert) token t is lane t of warp 0 and each expert's
  // selecting tokens are one 32-bit mask (the count array, zeroed at kernel entry, holds the masks:
  // nothing reads it after TABLE): count(e) = popc(mask[e]), and the stable position of entry
  // i = 4 t + s of expert e (a token selects an expert at most once, so increasing i is increasing
  // t) is eoff[e] + popc(mask[e] & ((1 << t) - 1)) -- no per-segment counts, cursors or match_any.
  static_assert(m3batch::seg::ThisRange::kNMax <= 32 && kSegEntCap <= 4u * 32u,
                "one route record per lane of warp 0; token masks fit 32 bits");
  int ids[kTopExperts] = {0, 0, 0, 0};
  if (tid < n) {
    // The token's first route record (ids), polled on its tag (written by the token's ROUTE task in
    // this call): replica c % 7 (not the primary, stored behind the weight math), the
    // same 16-B ids record (weight word 0, tag) written by one thread with one store.
    uint32_t a0, a1, a2;
    wait_rec_short(route_rep(arena, int(blockIdx.x) % kRouteReps, tid), epoch, a0, a1, a2);
    ids[0] = int(a0 & 0xffffu);
    ids[1] = int(a0 >> 16);
    ids[2] = int(a1 & 0xffffu);
    ids[3] = int(a1 >> 16);
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      ent[kTopExperts * tid + s] = uint16_t(ids[s]);
      atomicOr(mask + ids[s], 1u << tid);
    }
  }
  // NORM's images and rows (xq / xq4 / residual_out, released by kCntNormDone: the ROUTER waited
  // only for the n rows on kCntNormN) are acquired here for this CTA's GENERIC readers, by a thread
  // that polls no route record (n <= kNMax < 255), so the round trip overlaps the route-record
  // polls. The intra-CTA path -- this acquire, then the consumer barrier below (the acquiring
  // thread pinned by the static_assert), then the readers -- serves PACK's xq4 loads, the GU
  // epilogues' s_t loads and OWNER / TAIL's residual_out loads (ld.global.cg). The async-proxy
  // readers of NORM's rows acquire them themselves: the NVFP4 GU producer
  // (producer_lane, ahead of the table barrier); the early shared GU staging lanes and the ROUTER
  // staging (tid 0, kCntNormN) did so before.
  static_assert(m3batch::seg::ThisRange::kNMax < kConsumerThreads - 1,
                "the NORM acquire thread polls no route record");
  if (tid == kConsumerThreads - 1)
    wait_count(arena, kCntNormDone, uint32_t(n));
  consumer_sync();
  // Prefix sums over the 384 experts on four warps (three consecutive experts per thread): list
  // offsets, group ids, packed sub-blocks. The three integer sums share one 32-bit word (field 0:
  // bits 0 .. 9 the entries, field 1: bits 10 .. 19 the groups, field 2: bits 20 .. 31 the
  // sub-blocks), so each warp-scan step is one shuffle and one add and each warp total is one word
  // (kTabMiscOff word w). No field can carry into the next: over the whole table a field's sum is
  // at most the entry count 4 N <= kSegEntCap < 2^10 (an expert's groups ceil(c / 32) and
  // sub-blocks ceil(c / 8) never exceed its entry count c), so every partial sum of a field stays
  // below 2^10 and each unpacked field is its own integer scan: every offset equals the sequential
  // scan's.
  constexpr int kScanPer = 3, kScanThreads = kExperts / kScanPer; // 128
  constexpr uint32_t kFieldBits = 10u, kFieldMask = (1u << kFieldBits) - 1u;
  static_assert(kScanThreads * kScanPer == kExperts && kScanThreads % 32 == 0 &&
                    kScanThreads <= kConsumerThreads && kScanThreads / 32 <= 16 &&
                    kSegEntCap <= kFieldMask,
                "the expert scan: whole warps, the warp totals below the warp maxima, every packed "
                "field's whole-table sum below 2^10");
  uint32_t *wtot = reinterpret_cast<uint32_t *>(smem + kTabMiscOff);
  uint32_t cc[kScanPer];
  uint32_t own = 0, incl = 0; // the thread's packed three-expert sums, their inclusive warp scan
  if (tid < kScanThreads) {
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const uint32_t c = uint32_t(__popc(mask[kScanPer * tid + i]));
      cc[i] = c;
      own += c | (((c + kGroupCap - 1) / kGroupCap) << kFieldBits) |
             (((c + 7u) / 8u) << (2u * kFieldBits));
    }
    incl = own;
    // The largest expert count of the warp (kTabMiscOff word 16 + warp), then of the table (word
    // kTabMaxCntWord, below).
    const uint32_t wmax = __reduce_max_sync(0xffffffffu, max(cc[0], max(cc[1], cc[2])));
    if (lane == 31)
      wtot[16 + warp] = wmax;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t x = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o)
        incl += x;
    }
    if (lane == 31)
      wtot[warp] = incl;
  }
  consumer_sync();
  // The scan's second half on the same threads: the warp totals of the lower warps, then per expert
  // its three offsets (the fields unpacked).
  if (tid < kScanThreads) {
    uint32_t ex = incl - own;
#pragma unroll 1
    for (int w = 0; w < warp; ++w)
      ex += wtot[w];
    uint32_t cr = ex & kFieldMask, gr = (ex >> kFieldBits) & kFieldMask,
             sr = ex >> (2u * kFieldBits);
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const int e = kScanPer * tid + i;
      const uint32_t c = cc[i];
      eoff[e] = cr;
      gbase[e] = gr;
      sb[e] = sr;
      if (c != 0u) // the selected expert's one group (kTabGexpOff): its id gr
        reinterpret_cast<uint16_t *>(smem + kTabGexpOff)[gr] = uint16_t(e);
      cr += c;
      gr += (c + kGroupCap - 1) / kGroupCap;
      sr += (c + 7u) / 8u;
    }
    if (tid == kScanThreads - 1) {
      static_assert(kScanThreads / 32 == 4, "four warp maxima");
      wtot[kTabMaxCntWord] = max(max(wtot[16], wtot[17]), max(wtot[18], wtot[19]));
      eoff[kExperts] = cr;
      gbase[kExperts] = gr;
      sb[kExperts] = sr;
      // The per-call group words, the Down B images and the packed rows are laid out for the
      // routing bounds of the token capacity (moe_m3_abi.h: sum_e ceil(n_e / 32) <=
      // kDnImgGroupsCap, sum_e ceil(n_e / 8) <= packed_subblocks_cap(kTokCap)).
      if (gr > uint32_t(arena::kDnImgGroupsCap) ||
          sr > uint32_t(arena::packed_subblocks_cap(kTokCap)))
        __trap();
    }
  }
  consumer_sync();
  // Stable fill (lanes t < n of warp 0, their ids still in registers): entry 4 t + s at position
  // eoff[e] + (the tokens below t that selected e).
  if (tid < n) {
    const uint32_t lt = (1u << tid) - 1u;
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      const int e = ids[s];
      const uint32_t r = uint32_t(__popc(mask[e] & lt));
      list[eoff[e] + r] = uint16_t(kTopExperts * tid + s);
      pos[kTopExperts * tid + s] = uint16_t(r);
    }
  }
  // Every thread fences its generic shared-memory accesses before the table barrier, behind which
  // the producer's bulk copies (async proxy) refill the ring and the B slots (this makes the
  // producer's switch to the GU / Down ring behind this barrier safe; TABLE itself does not write
  // the ring region).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}
// Group q of expert e: its token count and padded width (a multiple of 8), its packed block
// (byte offset into arena::kPacked) and the list range.
struct Group {
  int e, q, n, npad;
  uint32_t list0;
  size_t packed;
};
__device__ __forceinline__ Group group_of(const uint8_t *smem, int e, int q) {
  const uint32_t *eoff = reinterpret_cast<const uint32_t *>(smem + kTabEoffOff);
  const uint32_t *sb = reinterpret_cast<const uint32_t *>(smem + kTabSbOff);
  Group g;
  g.e = e;
  g.q = q;
  const int ne = int(eoff[e + 1] - eoff[e]);
  g.n = min(kGroupCap, ne - q * kGroupCap);
  g.npad = (g.n + 7) & ~7;
  g.list0 = eoff[e] + uint32_t(q * kGroupCap);
  g.packed = arena::kPacked + (size_t(sb[e]) + size_t(q) * (kGroupCap / 8)) * 8u * kPackRowBytes;
  return g;
}
// The expert of global group id gid (the table's id -> expert list, kTabGexpOff) and its index
// within the expert (0: one group per selected expert in this segment).
__device__ __forceinline__ int group_expert(const uint8_t *smem, int gid, int &q) {
  q = 0;
  return int(reinterpret_cast<const uint16_t *>(smem + kTabGexpOff)[gid]);
}

// ---- PACK task: (token t, selection s) -> its group's packed block ------------------------------
// Row j = pos[4 t + s] of the group: codes in the K-page-major B layout [kp 28][c 2][grp 4][npad]
// [16 B] (K32 chunk kc = 2 grp + c of K page kp = bytes 128 kp + 16 kc of the xq4 row), then the
// scale bytes K-page-major [kp 28][npad][16 B] at + npad x 3584 (the 16 K16 scales of K page kp of
// row j at + 16 (kp npad + j): one contiguous npad x 16-B SFB block per K page, which the GU
// producer streams with the page) and s_t at + npad x 4032 + 4 j.
// Chunk ch of an entry (one thread each): ch < 224 code chunk, 224 <= ch < 252 scale chunk kp =
// ch - 224, ch = 252 the 4-B s_t; kPackChunks threads per entry.
constexpr int kPackChunks = kH / 32 + kG16 / 16 + 1; // 253
constexpr int kPackBatch = 4; // entries per PACK ticket (their loads in flight together)
static_assert(kPackChunks <= kConsumerThreads, "one PACK chunk per consumer thread");
// Returns false for an entry of a single-token group (n == 1): its GU units read the token's xq4
// row directly (gu_unit_producer_w / gu_swiglu), so the entry has no packed block to write.
__device__ __forceinline__ bool pack_chunk_addr(uint8_t *arena, const uint8_t *smem, int i, int ch,
                                                const uint8_t *&src, uint8_t *&dst) {
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const int t = i / kTopExperts;
  const int e = ent[i], j_all = pos[i];
  const int q = j_all / kGroupCap, j = j_all % kGroupCap;
  const Group g = group_of(smem, e, q);
  if (g.n == 1)
    return false;
  const uint8_t *row = arena + m3moe::arena::kXq4 + size_t(t) * m3moe::arena::kXq4Stride;
  uint8_t *blk = arena + g.packed;
  if (ch < kH / 32) {
    // K32 chunk kc of K page kp at plane position 4 (kc & 1) + kc / 2: the page's B block is
    // [c 2][grp 4][npad][16 B] (K32 half c of K64 group grp), see the GU unit.
    const int kp = ch >> 3, kc = ch & 7;
    const int kcp = 4 * (kc & 1) + (kc >> 1);
    src = row + 16 * ch;
    dst = blk + (size_t(8 * kp + kcp) * g.npad + j) * 16;
  } else if (ch < kH / 32 + kG16 / 16) {
    const int kp = ch - kH / 32;
    src = row + m3moe::arena::kXq4ScaleOff + 16 * kp;
    dst = blk + size_t(g.npad) * (kH / 2) + (size_t(kp) * g.npad + j) * 16;
  } else {
    src = row + m3moe::arena::kXq4TokScaleOff;
    dst = blk + size_t(g.npad) * (kH / 2 + kG16) + 4 * j;
  }
  return true;
}
// The entries i0 .. i0 + count - 1 (count <= kPackBatch) of one PACK ticket: every thread's chunk
// of every entry is loaded (ld.global.cg: the xq4 rows were released by kCntNormDone, acquired
// in TABLE, build_table) before any is stored.
__device__ __forceinline__ void pack_batch(uint8_t *arena, const uint8_t *smem, int i0, int count,
                                           int tid) {
  uint4 v[kPackBatch];
  uint8_t *dst[kPackBatch];
#pragma unroll
  for (int u = 0; u < kPackBatch; ++u) {
    dst[u] = nullptr;
    if (u < count && tid < kPackChunks) {
      const uint8_t *src;
      if (!pack_chunk_addr(arena, smem, i0 + u, tid, src, dst[u]))
        dst[u] = nullptr; // single-token group: no packed block
      else if (tid < kPackChunks - 1)
        v[u] = __ldcg(reinterpret_cast<const uint4 *>(src));
      else
        v[u].x = __ldcg(reinterpret_cast<const unsigned int *>(src));
    }
  }
#pragma unroll
  for (int u = 0; u < kPackBatch; ++u) {
    if (dst[u] != nullptr) {
      if (tid < kPackChunks - 1)
        *reinterpret_cast<uint4 *>(dst[u]) = v[u];
      else
        *reinterpret_cast<uint32_t *>(dst[u]) = v[u].x;
    }
  }
}

// ---- GU unit: (expert e, slab s, group q) on NVFP4 pages, N = the group's padded width --------
// A = the slab's 28 K256 pages (ring items, the token-parallel layer's page format), B = the
// group's packed rows in the K-page-major layout [kp][c 2][grp 4][npad][16 B] (one bulk copy of
// npad x 128 B per page into the five-slot B ring at kBigOff, slot = the ring slot): K64 group grp
// of the page is the descriptor start + grp npad 16 with LBO 64 npad (the two K32 planes), SBO 128,
// and the same planes read from the start with N = 4 npad are the "stacked" B whose row grp npad +
// j is token j's K64 group grp. Scale factors: SFA per page as in the token-parallel layer's
// gate_up_slab4, SFB per page as well: the page's npad x 16-B SFB block (packed K-page-major by
// PACK) is bulk-copied with the page's A scales on the slot's gsfull barrier (the codes and B block
// land on full, which only the MMA issuer waits) into its B slot behind the codes (kGuSfbBOff), and
// warps 4..7, behind gsfull, store it with the SFA into the slot's 32-column SFA bank
// (tc_st_gu_bank32): columns 0 .. 19 the SFA, columns 20 .. 27 the four K64 words of lane = token
// at two-column spacing (odd columns zero; the main MMAs), columns 28 .. 31 the stacked SFB (column
// c, lane l = N row 32 c + l = grp npad + j: token j's word of group grp, zero beyond 4 npad or for
// padding tokens). Per page five MMAs: K64 group g of tile 0 (rows 0..127) into acc (N = npad
// columns at kGuAccCol), and one remainder MMA of N = 4 npad: A = the remainder tile (rows 128..159
// of the four groups stacked, virtual row 32 g' + r = page row 128 + r at group g'), B = the
// stacked rows, so that column block g (columns kGuRemCol + g npad .. + npad - 1) holds the right
// partial of group g in rows 32 g .. 32 g + 31 (discarded products elsewhere): the same
// one-FP32-partial-per-group remainder arithmetic as the token-parallel layer, the epilogue adds
// the four partials in group order. TMEM: acc [0, 32), rem [32, 32 + 4 npad), the five 32-column
// scale banks (SFA, SFB, stacked SFB) [160, 320); a CTA's odd GU units' acc / rem at + kGuSet1
// ([320, 480)). The ring of the GU and DOWN phases: kRSlots = 5 slots of kRBytes in the ring
// region (kRingRegionBytes; the ROUTER / early shared GU phases use its first kRingSlots x
// kRingSlotBytes): every item of those phases -- an NVFP4 GU page (its
// SFB block rides in the page's B slot), an NVFP4 Down item, a shared Down page -- fits a slot, so
// the region holds five items in flight instead of four. Its own mbarrier set (gbr_*), item
// sequence from 0 at the table barrier (the ring is idle there: TABLE's segment counts, then the
// producer's first GU copy). Five slots: one page fewer in flight per SM than the region holds.
constexpr int kRSlots = 5;
constexpr uint32_t kRBytes = kGuPage4Bytes; // 23040
static_assert(uint32_t(kRSlots) * kRBytes <= kRingRegionBytes && kRBytes % 128u == 0u &&
                  kDownItem4Bytes <= kRBytes && kDownPageBytes <= kRBytes &&
                  m3moe::kRingBytes <= kRingRegionBytes,
              "the NVFP4 GU / Down slots fit the ring region");
constexpr uint32_t kGuAccCol = 0;
constexpr uint32_t kGuRemCol = kGroupCap; // 32 + npad g
// Consecutive GU units of a CTA alternate two accumulator sets (acc + rem): set 0 at columns 0 ..,
// set 1 kGuSet1 columns further, past the scale banks, so a unit's MMAs need not wait for the drain
// of the previous unit's accumulators.
constexpr uint32_t kGuSet1 = 320u;
constexpr uint32_t kGuSfaCol = kGroupCap * 5; // 160
constexpr uint32_t kBRingOff =
    moe::kBigOff; // kRSlots B slots: npad x 128 B of codes, then the SFB block
constexpr uint32_t kGuSfbBOff = uint32_t(kGroupCap) * 128u;              // 4096: SFB in the B slot
constexpr uint32_t kBSlotBytes = kGuSfbBOff + uint32_t(kGroupCap) * 16u; // 4608
// [256 rows][npad + 1] f32 behind the B slots: [23040, 56832) at npad 32, past the big region's end
// into the fold region, which no GU-phase reader or writer uses (the router / shared GU folds
// belong to the earlier phases, the Down fold banks / image buffers are written only after gudone).
constexpr uint32_t kGuFoldOff = moe::kBigOff + uint32_t(kRSlots) * kBSlotBytes;
// Fold row pitch npad + 1 (odd): the drain's lanes (one row each) and the SwiGLU's tokens hit
// distinct banks (with a pitch of npad, a multiple of 8, the drain stores conflict up to 32-way).
__device__ __forceinline__ int gu_fold_pitch(int npad) { return npad + 1; }
static_assert(kGuSfaCol + uint32_t(kRSlots) * moe::kTcSfaBank <= moe::kTcCols &&
                  kGuRemCol + 4u * kGroupCap <= kGuSfaCol,
              "GU TMEM: acc, the stacked remainder, the kRSlots scale banks");
static_assert(kGuSfbBOff % 16u == 0u && kBSlotBytes % 128u == 0u &&
                  kGuSfbBOff + uint32_t(kGroupCap) * 16u <= kBSlotBytes,
              "the page's SFB block fits its B slot");
static_assert(kGuFoldOff + 256u * (kGroupCap + 1u) * 4u <= moe::kFoldOff + moe::kFoldBytes &&
                  moe::kFoldOff == moe::kBigOff + moe::kBigBytes,
              "GU fold fits the big region and the head of the fold region");
// A GU page's scale banks in one store (this lane quarter, 32 columns at the slot's SFA bank): the
// SFA words a[0..19] at columns 0..19 (the Down banks' layout), the SFB words b at the even columns
// 20, 22, 24, 26 (odd columns zero: tc_st_sfb16's layout restricted to one K page) and the stacked
// remainder SFB r[0..3] at columns 28..31; retired by wait::st.
constexpr uint32_t kGuBankSfbOff = 20u;    // the page's SFB in its SFA bank
constexpr uint32_t kGuBankRemSfbOff = 28u; // the stacked remainder SFB (4-aligned)
static_assert(kGuBankSfbOff + 8u <= kGuBankRemSfbOff && kGuBankRemSfbOff + 4u <= moe::kTcSfaBank &&
                  (kGuSfaCol + kGuBankRemSfbOff) % 4u == 0u && kGuBankSfbOff % 2u == 0u &&
                  moe::kTcSfaBank % 4u == 0u,
              "SFA [0, 20), SFB [20, 28), stacked SFB [28, 32) of a 32-column bank");
__device__ __forceinline__ void tc_st_gu_bank32(uint32_t taddr, const uint32_t (&a)[20],
                                                const uint4 &b, const uint32_t (&r)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,"
               "%21,%29,%22,%29,%23,%29,%24,%29,%25,%26,%27,%28};" ::"r"(taddr),
               "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]),
               "r"(a[7]), "r"(a[8]), "r"(a[9]), "r"(a[10]), "r"(a[11]), "r"(a[12]), "r"(a[13]),
               "r"(a[14]), "r"(a[15]), "r"(a[16]), "r"(a[17]), "r"(a[18]), "r"(a[19]), "r"(b.x),
               "r"(b.y), "r"(b.z), "r"(b.w), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(0u)
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// A smem matrix descriptor as its two 32-bit words (tc_desc's layout): the low word holds the start
// address (bits 0..13, 16-B units) and the LBO, the high word the SBO and the version bit. The
// routed Down issuer steps the start address of a slot's / K group's descriptor with 32-bit adds on
// the low word (every smem address < 2^18: the 14-bit field never carries into the LBO); the GU
// issuer builds its descriptors per page with tc_desc.
struct TcDesc {
  uint32_t lo, hi;
};
__device__ __forceinline__ TcDesc tc_desc_w(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  const uint64_t d = tc_desc(addr, lbo, sbo);
  return TcDesc{uint32_t(d), uint32_t(d >> 32)};
}
__device__ __forceinline__ uint64_t tc_desc_at(const TcDesc &d, uint32_t add16) {
  return (uint64_t(d.hi) << 32) | uint64_t(d.lo + add16);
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
// One lane of the (converged) warp: elect.sync's leader (the MMA issuers).
__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.b32 %0, 1, 0, P;\n\t}"
               : "=r"(pred));
  return pred != 0u;
}
// tcgen05.ld of 8 consecutive columns (this warp's 32 lanes) at taddr.
__device__ __forceinline__ void tc_ld8(uint32_t taddr, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7])
               : "r"(taddr)
               : "memory");
}
// Producer side of a GU unit: 28 ring items (the slab's pages). Per page (the page
// split): its A scales (kGuPage4PayloadBytes .. kGuPage4Bytes of the page) and its B scale block
// (SFB, into B slot item % kRSlots + kGuSfbBOff) on gsfull[slot] with arrive.expect_tx of both
// bytes, issued first (warps 4..7, their only readers, wait gsfull), then its codes and its B block
// (into B slot item % kRSlots) on full[slot] with arrive.expect_tx (the MMA issuer waits full);
// every copy of item i is issued behind the sfa (warps 4..7: A scales, SFB) and mma (the MMAs:
// codes, B) barriers of item i - kRSlots (kRSlots = 5), the slot's previous occupant. The NVFP4 GU
// / Down items do not use bfull; gsfull carries the A scales + SFB of every GU page (with
// bytes) and one plain producer arrival (no bytes) per routed Down item (its codes and A scales in
// one copy on full) and per shared Down page. item0: the unit's first ring item. The producer
// claims its next ticket kClaimAhead items before the end of a routed unit (at the start of the
// other units), so the claim's round trip overlaps the unit's last copies instead of stalling the
// ring between units; the ticket is only used after the unit's copies are issued.
constexpr int kClaimAhead = 6;
// The GU producer claims its next ticket kGuClaimAhead items before a routed GU unit's end (later
// than kClaimAhead: with the alternating accumulator sets a unit boundary is cheap, and a later
// claim balances the GU phase's last round); the Down units keep kClaimAhead + 1.
constexpr int kGuClaimAhead = 3;
static_assert(kGuClaimAhead < kGuTcPages, "the GU claim lies inside the unit");
// Epilogue pieces of a GU unit. The accumulators of lane quarter q (warp q or warp 4 + q) ->
// fold [row 256][npad + 1]: rows 0..127 tile 0, rows 128 + 32 grp + r = the remainder's group-grp
// partial; lane quarter q holds tile-0 rows 32 q + lane and, of the stacked remainder, column
// block q (group q's rows 32 q .. 32 q + 31): two loads per 8 columns, one wait.
__device__ __forceinline__ void gu_fold_quarter(const Group &g, uint8_t *smem, uint32_t tmem, int q,
                                                int lane) {
  float *fold = reinterpret_cast<float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  const uint32_t lanes = uint32_t(q * 32) << 16;
  if (g.n == 1) { // warp-uniform
    // A single-token group's fold has one live column (gu_swiglu reads columns j < n
    // only): one 32x32b.x1 TMEM load of acc and of the remainder's column block q, two stores,
    // instead of eight columns each. Same values in the columns that are read.
    float v0, r0;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(v0)
                 : "r"(tmem + lanes + kGuAccCol)
                 : "memory");
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(r0)
                 : "r"(tmem + lanes + kGuRemCol + uint32_t(g.npad * q))
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    fold[(q * 32 + lane) * pitch] = v0;
    fold[(128 + 32 * q + lane) * pitch] = r0;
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
// A single-token group's s_t: the token's xq4 row scale (NORM's store, acquired by the consumers'
// kCntNormDone wait in TABLE, build_table; L2-coherent load); 0 for a packed group. Loaded by
// gu_swiglu's callers ahead of their fold wait where they can, so that its round trip overlaps the
// fold.
__device__ __forceinline__ float gu_st0(const uint8_t *arena, const uint8_t *smem, const Group &g) {
  return g.n == 1
             ? __ldcg(reinterpret_cast<const float *>(
                   arena + m3moe::arena::kXq4 +
                   size_t(reinterpret_cast<const uint16_t *>(smem + kTabListOff)[g.list0] >> 2) *
                       m3moe::arena::kXq4Stride +
                   m3moe::arena::kXq4TokScaleOff))
             : 0.f;
}
// The SwiGLU epilogue rounds each activation to BF16 before encoding its block.
__device__ __forceinline__ float gu_swiglu_val(const float *fold, int pitch, int j, int c, int m,
                                               float sg) {
  const int ch = 16 * c + m;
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
                                          float g1v, float st0, float gs, int gid,
                                          const uint8_t *smem, int t0, int nthreads) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  const float *fold = reinterpret_cast<const float *>(smem + kGuFoldOff);
  const int pitch = gu_fold_pitch(g.npad);
  const float *st =
      reinterpret_cast<const float *>(arena + g.packed + size_t(g.npad) * (kH / 2 + kG16));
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
    const float sg = __fmul_rn(g.n == 1 ? st0 : __ldcg(st + j), g1v);
    const float h = gu_swiglu_val(fold, pitch, j, c, channel, sg);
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
  // The Down consumer explicitly zeroes SFB for padded MMA columns.
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
__shared__ uint32_t gb_lastarr;       // the slab epilogue's group word arrival result
// A routed GU unit whose MMAs are issued and whose epilogue (fold + SwiGLU) is pending: it runs
// inside the next routed unit (gu_unit_consumer) or in gu_pend_flush (before a shared-expert unit
// and at the end of the GU phase). `valid` is uniform over the consumer threads.
struct GuPend {
  Group g;
  uint32_t acc; // its accumulator set's column offset (0 or kGuSet1)
  int slab;
  float g1v;
  uint32_t last; // the unit's last ring item: mma[last % kRSlots] phase (last / kRSlots) & 1
                 // retires all its MMAs
  bool valid;
  bool mma_done;    // its MMAs were observed retired (gu_pend_flush): no further wait on `last`
  int gid;          // the group's global id (group word)
  float gs;         // Down input global scale for this expert
  bool arrive_only; // its fold + SwiGLU ran (gu_pend_flush with the arrival deferred): only the
                    // group arrival is pending
};
constexpr int kGuFoldBarId = 5;        // named barrier: the pending unit's fold rows are written
constexpr int kGuFoldBarThreads = 224; // warps 4..7 arrive, warps 1..3 sync
constexpr int kGuEpiBarId = 6;         // named barrier: warps 1..3 finished the pending epilogue
__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// The last of the eight slab arrivals publishes the completed Down image.
template <typename Sync>
__device__ __forceinline__ void gu_group_arrive(uint8_t *arena, const GuPend &pend, int t0,
                                                int nthreads, Sync sync) {
  if (t0 == 0) {
    const uint32_t previous = atom_add_acq_rel_gpu(group_done_word(arena, pend.gid), 1u);
    if (pend.g.n > 1)
      gb_lastarr = previous;
  }
  if (pend.g.n > 1) {
    sync();
    if (gb_lastarr == kGroupImgTarget - 1u) {
      // The last slab has acquired all GU reads of the packed input.
      const int lines = pend.g.npad * (kPackRowBytes / 128);
      for (int i = t0; i < lines; i += nthreads)
        l2_discard(arena + pend.g.packed + size_t(i) * 128u);
    }
  }
}
// Quiesce of the CTA's last GU unit (the pending one) before the GU phase's smem / TMEM is reused
// by the Down phase (B slots by a shared Down unit's staging copy, the SFA / SFB banks by the Down
// SFA / SFB stores, the accumulators by the fold reads): the MMAs of each of its last kRSlots ring
// items (last - 5 .. last, every one the latest item of its slot: no later item of the ring was
// committed yet, so no parity wait can see a later phase) are waited on their own mma barriers by
// parity, not only those of `last`.
__device__ __forceinline__ void gu_wait_tail(uint32_t mma_bar_s, uint32_t last) {
  const uint32_t lo = last + 1u >= uint32_t(kRSlots) ? last + 1u - uint32_t(kRSlots) : 0u;
#pragma unroll 1
  for (uint32_t j = lo; j <= last; ++j)
    mbar_wait(mma_bar_s + (j % uint32_t(kRSlots)) * 8u, (j / uint32_t(kRSlots)) & 1u);
}
// The pending unit's whole epilogue on all consumer threads.
__device__ __forceinline__ void gu_pend_flush(GuPend &pend, uint8_t *arena, uint32_t epoch,
                                              uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t tmem, uint32_t mma_bar_s,
                                              bool defer_arrive = false) {
  if (!pend.valid)
    return;
  if (tid == 0) {
    if (!pend.mma_done)
      gu_wait_tail(mma_bar_s, pend.last);
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem + pend.acc, warp, lane);
  tc_fence_before();
  consumer_sync();
  gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, gu_st0(arena, smem, pend.g), pend.gs,
            pend.gid, smem, tid, kConsumerThreads);
  // Every thread fences its generic fold accesses (warps 0..3's fold stores, every
  // thread's SwiGLU reads) for the later async-proxy writes of the region (a shared Down unit's
  // image copy, the routed Down image buffers), ahead of the barrier below and of every barrier its
  // callers pass before such a copy is issued.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (defer_arrive) {
    // The group arrival is left to the caller (the Down phase's first task, see moeb_body): the
    // unit's fold reads are complete and its FC2 image stores complete (the barrier above); pend
    // stays valid until the arrival is made.
    pend.mma_done = true;
    pend.arrive_only = true;
    return;
  }
  gu_group_arrive(arena, pend, tid, kConsumerThreads, [] { consumer_sync(); });
  pend.valid = false;
}
// The page behind whose bank warps 4..7 fold the pending unit (< kRSlots - 1).
constexpr int kGuFoldPage = 3;
static_assert(kGuFoldPage < kRSlots - 1 && kGuFoldPage < kGuTcPages &&
                  kGuSet1 >= kGuSfaCol + uint32_t(kRSlots) * moe::kTcSfaBank &&
                  kGuSet1 + kGuRemCol + 4u * kGroupCap <= moe::kTcCols,
              "the fold's mma wait precedes the slot's next use; set 1 past the scale banks");
// Consumer side of a GU unit (all 256 consumer threads; TMEM allocated by the kernel). Roles: tid
// 0 issues the MMAs (no wait for their completion: the next unit's warps 4..7 or gu_pend_flush
// observe it); warps 4..7 feed the SFA / SFB banks per page (lane quarter warp & 3) and, behind
// page kGuFoldPage's bank, drain the pending unit's accumulators (the other set) into
// the fold; warps 1..3 run the pending unit's SwiGLU epilogue from it. The caller makes this unit
// the pending one.
// The early shared GU unit's block arrival on a thread range (defined with the shared GU units).
template <typename Sync>
__device__ __forceinline__ void sh_block_arrive_r(const Args &a, uint8_t *arena, int blk, int t0,
                                                  int nthreads, Sync sync, bool bf16img);
// No operand is pre-scaled in BF16 -- an MXFP8 weight code times a UE8M0 scale above 2^119 (byte >
// 246, which the packer accepts) overflows BF16 while the FP32 d (sa sb) stays finite. The shared
// Down runs BF16 HMMAs on a BF16 B image of the UNSCALED codes (exact, at most 448) and applies the
// scales in FP32 (scaled_accumulate_row: r = RN(d (sa sb) + r), sa from the page's scale pairs, sb
// from the block's Qmx scale block, copied with the image); kShDownBf16 selects that path.
constexpr bool kShDownBf16 = true;
__device__ __forceinline__ void
gu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, uint32_t epoch, const Group &g,
                 int slab, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                 uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                 uint32_t bfull_bar_s, const GuPend &pend, int sh_arr_blk, uint32_t acc_off) {
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  tc_fence_after();
  if (warp == 0) {
    // The issuer loop runs on all of warp 0 (lanes 1..31 are idle in a GU unit
    // otherwise) on inputs broadcast from lane 0, so every descriptor and address below is computed
    // warp-uniformly in converged code; one elect.sync lane issues the page's MMAs and its commit
    // (the tcgen05.mma operands then need no per-lane uniformisation loop around each MMA). Same
    // MMAs, operands and order as a single-thread issuer.
    const uint32_t ring_s = __shfl_sync(0xffffffffu, cons.ring.ring_s, 0);
    const uint32_t full_s = __shfl_sync(0xffffffffu, cons.ring.full_s, 0);
    const uint32_t it0 = __shfl_sync(0xffffffffu, item0, 0);
    const uint32_t tm = __shfl_sync(0xffffffffu, tmem, 0);
    const uint32_t tacc = tm + __shfl_sync(0xffffffffu, acc_off, 0); // this unit's acc set
    const uint32_t br = __shfl_sync(0xffffffffu, bring, 0);
    const int gn = __shfl_sync(0xffffffffu, g.n, 0), gnpad = __shfl_sync(0xffffffffu, g.npad, 0);
    const uint32_t idw = idesc_nvf4(gnpad);
    // Packed B (npad x 128 B per page, [c 2][grp 4][npad][16 B]): K32 planes LBO 64 npad apart,
    // K64 group grp at grp npad 16, 8-row core matrices SBO 128 apart (the stacked rows grp npad +
    // j). Raw B of a single-token group (the token's 128 page bytes, K32 chunk kc at 16 kc): row 0
    // of the core matrix (K64 group grp, half c) at 32 grp + 16 c, i.e. start + 32 grp, LBO 16, and
    // the stacked remainder's 8-row group grp (row 0 = the token's K64 group grp) SBO 32 apart. The
    // other rows of those core matrices (padding rows 1..7, zero SFB) read neighbouring bytes of
    // the B slot (at most 240 B from its start) and only feed padding columns, as in a packed
    // block.
    const bool single = gn == 1;
    const uint32_t lbo_b = single ? 16u : uint32_t(gnpad) * 64u; // the two K32 halves
    const uint32_t grp_b = single ? 32u : uint32_t(gnpad) * 16u; // K64 group stride
    const uint32_t sbo_rem = single ? 32u : 128u;                // stacked 8-row groups
    const uint32_t idesc_rem = idesc_nvf4(4 * gnpad); // the stacked remainder: N = 4 npad
    // The ring slot and phase step once per page (no division in the loop): the same (slot,
    // phase) as item % kRSlots and (item / kRSlots) & 1 of item = it0 + kp.
    uint32_t slot = it0 % uint32_t(kRSlots), ph = (it0 / uint32_t(kRSlots)) & 1u;
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t page = ring_s + slot * kRBytes;
      const uint32_t sfa = tm + kGuSfaCol + slot * kTcSfaBank;
      const uint32_t bslot = br + slot * kBSlotBytes;
      // The page's descriptors depend only on the loop state: formed before the slot's
      // waits, so the MMAs follow the waits directly (same MMAs and operands).
      const uint32_t sfb = sfa + kGuBankSfbOff; // the page's SFB in its SFA bank
      uint64_t ad[kGuTcGroups], bd[kGuTcGroups];
#pragma unroll
      for (int grp = 0; grp < kGuTcGroups; ++grp) {
        ad[grp] = tc_desc(page + 2u * uint32_t(grp) * kGuT0Lbo, kGuT0Lbo, 128u);
        bd[grp] = tc_desc(bslot + uint32_t(grp) * grp_b, lbo_b, 128u);
      }
      const uint64_t ar = tc_desc(page + kGuRemOff, kGuT0Lbo, 128u),
                     brd = tc_desc(bslot, lbo_b, sbo_rem);
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      mbar_wait(full_s + slot * 8u, ph); // codes and B block landed (scales: gsfull)
      __syncwarp(); // warp 0 converged for elect.sync (each lane leaves the polls on its own)
      tc_fence_after();
      if (elect_one()) {
#pragma unroll
        for (int grp = 0; grp < kGuTcGroups; ++grp)
          tc_mma_nvf4_n(tacc + kGuAccCol, ad[grp], bd[grp], idw, sfa + 4u * uint32_t(grp),
                        sfb + 2u * uint32_t(grp), uint32_t((kp | grp) != 0));
        // The remainder tile against the stacked B (column block grp = K64 group grp).
        tc_mma_nvf4_n(tacc + kGuRemCol, ar, brd, idesc_rem, sfa + 16u, sfa + kGuBankRemSfbOff,
                      uint32_t(kp != 0));
        tc_commit(mma_bar_s + slot * 8u);
      }
      __syncwarp();
      if (++slot == uint32_t(kRSlots)) {
        slot = 0u;
        ph ^= 1u;
      }
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    const bool live = lane < g.n; // SFB lanes of padding tokens are zero
    // Stacked SFB: column c, lane l = N row 32 c + l = grp npad + j -> the 4-B word grp of token
    // j's 16-B block (byte 16 j + 4 grp of the slot's SFB tail), zero if grp >= 4 or j >= n.
    // Computed ahead of the pending unit's fold (it needs neither TMEM nor the ring); grp = nrow /
    // npad as (nrow / 8) / (npad / 8) with npad / 8 in 1..4 ((x * 11) >> 5 == x / 3 for x < 16).
    uint32_t roff[4];
    bool rlive[4];
    const int k8 = g.npad >> 3;
    static_assert(4 * 32 / 8 <= 16 && kGroupCap / 8 <= 4, "nrow / 8 < 16, npad / 8 in 1..4");
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int nrow = 32 * c + lane, x = nrow >> 3;
      const int grp = k8 == 1 ? x : (k8 == 2 ? x >> 1 : (k8 == 4 ? x >> 2 : (x * 11) >> 5));
      const int j = nrow - grp * g.npad;
      rlive[c] = grp < kGuTcGroups && j < g.n;
      roff[c] = uint32_t(16 * j + 4 * grp);
    }
    // The pending unit's accumulators (the other set: this unit's MMAs do not touch
    // them) -> fold rows of lane quarter warp & 3, then the fold to warps 1..3, behind this unit's
    // page kGuFoldPage's bank (the pages landed ahead of the unit boundary go first). Its last
    // MMA's mma phase is waited before page kRSlots - 1 (the next use of that slot) can issue: no
    // later phase of the barrier can complete first. The next reuse of its set is the next unit's
    // first MMA, behind this unit's closing barrier.
    const auto pend_fold = [&]() {
      if (!pend.mma_done)
        mbar_wait(mma_bar_s + (pend.last % uint32_t(kRSlots)) * 8u,
                  (pend.last / uint32_t(kRSlots)) & 1u);
      tc_fence_after();
      gu_fold_quarter(pend.g, smem, tmem + pend.acc, warp & 3, lane);
      tc_fence_before();
      named_arrive(kGuFoldBarId, kGuFoldBarThreads);
    };
    // (slot, use) of item = item0 + kp, stepped once per page (no division in the loop).
    uint32_t slot = item0 % uint32_t(kRSlots), use = item0 / uint32_t(kRSlots);
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      // The page's A scales and SFB block (on gsfull; its codes and B block land on
      // full, which only the issuer waits).
      // (The bank's last reader, the slot's previous MMA, retired before gsfull was armed.)
      mbar_wait(gsfull_bar_s + slot * 8u, use & 1u);
      tc_fence_after();
      const uint32_t slot_s = cons.ring.ring_s + slot * kRBytes;
      const uint32_t src = slot_s + kGuPage4PayloadBytes;
      // SFB: lane j < n = token j's four K64 scale words of this page (every lane quarter).
      const uint32_t sfb_s = bring + slot * kBSlotBytes + kGuSfbBOff;
      uint4 sfb = make_uint4(0u, 0u, 0u, 0u);
      if (live)
        sfb = lds_128(sfb_s + uint32_t(lane) * 16u);
      uint32_t rw[4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
        rw[c] = rlive[c] ? lds_u32(sfb_s + roff[c]) : 0u;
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
      // SFA, SFB and the stacked SFB of the page into its bank in one store, retired by wait::st.
      tc_st_gu_bank32(tmem + quarter + kGuSfaCol + slot * kTcSfaBank, v, sfb, rw);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sfa_bar_s + slot * 8u);
      if (kp == kGuFoldPage && pend.valid)
        pend_fold();
      if (++slot == uint32_t(kRSlots)) {
        slot = 0u;
        ++use;
      }
    }
  } else if (warp >= 1) {
    // Warps 1..3: the pending unit's SwiGLU epilogue from the fold, next to this unit's MMAs,
    // then its arrival on the group word (the three warps' FC2 image stores complete: barrier 6).
    if (pend.valid) {
      const float st0 = gu_st0(arena, smem, pend.g); // in flight while warps 4..7 fold
      named_sync(kGuFoldBarId, kGuFoldBarThreads);
      gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, st0, pend.gs, pend.gid, smem, tid - 32,
                3 * 32);
      named_sync(kGuEpiBarId, 3 * 32);
      gu_group_arrive(arena, pend, tid - 32, 3 * 32, [] { named_sync(kGuEpiBarId, 3 * 32); });
    } else if (sh_arr_blk >= 0) {
      // The CTA's first GU unit (no pending unit, warps 1..3 idle): the deferred block arrival of
      // its early shared GU unit (moeb_body), off the CTA's path from the early unit to TABLE.
      sh_block_arrive_r(
          a, arena, sh_arr_blk, tid - 32, 3 * 32, [] { named_sync(kGuEpiBarId, 3 * 32); },
          kShDownBf16);
    }
  }
  cons.item += uint32_t(kGuTcPages);
}

constexpr uint32_t kDnImgSmemOff =
    moe::kBigOff + ((uint32_t(kRouterBlock) * moe::kDownActStride +
                     uint32_t(kRoutedFGroups) * kRouterBlock * 2u + 127u) &
                    ~127u);       // 46592: after the shared Down staging (kShQOff / kShSclOff)
constexpr uint32_t kDnAccCol = 0; // 4 x npad columns
constexpr uint32_t kDnSfaCol = kGroupCap * 4;                                   // 128
constexpr uint32_t kDnSfbCol = kDnSfaCol + uint32_t(kRSlots) * moe::kTcSfaBank; // 288
static_assert(kDnImgSmemOff + uint32_t(arena::kDnImgBytes) <= moe::kBigOff + moe::kBigBytes &&
                  kDnImgSmemOff % 128u == 0u,
              "the Down image buffer fits the big region");
// The second Down image buffer (routed NVFP4 Down units alternate buffers: unit u of the CTA uses
// buffer u & 1, so the next unit's image is copied while this unit's MMAs read the other one):
// right behind the first, across the end of the big region into the fold region, below the Down
// fold banks (kDnFoldOff, the fold region's top).
constexpr uint32_t kDnImgSmemOff1 = kDnImgSmemOff + uint32_t(arena::kDnImgBytes);
static_assert(kDnImgSmemOff1 % 128u == 0u, "the second Down image buffer is 128-B aligned");
// The GU fold of a unit of padded width npad spans [kGuFoldOff, gu_fold_end(npad)) (256 rows of
// gu_fold_pitch(npad) = npad + 1 floats). For npad <= kGuFoldClearNpad it ends below both routed
// Down image buffers, which the GU phase then never touches (its other smem: the B slots below
// kGuFoldOff, the ring, the table, static arrays). The pending-epilogue mechanism relies on this
// (keep the assert with it): a CTA's last GU unit with npad <= kGuFoldClearNpad keeps its whole
// epilogue pending into the CTA's first Down task (down_unit_consumer): its fold stays live while
// the producer fills the image buffers.
__host__ __device__ constexpr uint32_t gu_fold_end(int npad) {
  return kGuFoldOff + 256u * uint32_t(npad + 1) * 4u;
}
constexpr int kGuFoldClearNpad = 16;
static_assert(gu_fold_end(kGuFoldClearNpad) <= kDnImgSmemOff && kDnImgSmemOff < kDnImgSmemOff1 &&
                  kGuFoldOff >= kBRingOff + uint32_t(kRSlots) * kBSlotBytes,
              "a fold of npad <= kGuFoldClearNpad ends below both Down image buffers");
static_assert(kDnSfbCol + 2u * (kRoutedF / 64) <= moe::kTcCols, "Down TMEM");
static_assert(
    kDnSfaCol == 128u && kDnSfbCol == 288u && kRSlots == 5,
    "Down TMEM columns as documented: SFA banks [128, 288) (five ring slots), SFB from 288");
// Named barriers 8 .. 11: the warp pair of row tile t (warps 2 t, 2 t + 1) of a shared Down unit;
// ids 1, 3, 5, 6, 7, 12 and 13 are the kernel's other barriers.
constexpr int kDnPairBarId0 = 8;
// Releases of a finished Down task deferred past its closing barriers: the routed unit's tokens
// (list positions list0 .. list0 + n - 1: one piece each on down_tok_word) and / or a shared unit's
// block word (blk >= 0). Every store they publish (the unit's partial / sh_partial rows) precedes
// the unit's closing consumer barrier and done_task's.
struct DnRel {
  uint32_t list0;
  int n;           // routed tokens to release (0: none)
  int blk;         // shared block word to release (-1: none)
  uint32_t sh_inc; // the shared unit's increment of the block word (sh_unit_slice_inc)
};
// FIN readiness of the shared expert per owner slice: the block's slice word (sh_slice_word,
// reserved line 98) holds eight 4-bit fields, field o = the block's shared Down units done whose
// page lies in owner slice o (page p: rows 64 p .. 64 p + 63, slice p / 14; 14 pages per slice, so
// a field never carries), and a FIN task waits only its own slices' fields. The block word on line
// 80 (sh_blk_word) keeps the count of completed units (+1 per unit).
__device__ __forceinline__ uint32_t sh_unit_slice_inc(int page) {
  return 1u << (4 * (page / kDownPagesPerSlice));
}
// Shared Down unit index i of a block -> its page on this rank: the pages from the slice past the
// rank's own owner slice onward, wrapping, so the own slice (whose FIN records stay local) comes
// last and the eight ranks finish different slices last (the routed spread order's rule).
__device__ __forceinline__ int sh_down_page(int i, int rank) {
  const int p = i + kDownPagesPerSlice * (rank + 1);
  return p < kDownPagesPerExpert ? p : p - kDownPagesPerExpert;
}
static_assert(kDownPagesPerSlice == 14 && kDownPagesPerExpert == 8 * kDownPagesPerSlice &&
                  kWorld == 8,
              "eight owner slices of 14 shared Down pages: eight 4-bit fields, none reaching 16");
// A finished shared Down unit's two counter words, by one thread: the block word (line 80, the
// count of the block's completed units; no reader in this kernel) first, then one fence.acq_rel and
// the slice word (line 98) that FIN polls -- a release pattern (fence.acq_rel, then a strong
// relaxed write) that covers the unit's sh_partial stores (ordered before this thread by the
// caller's barrier / mailbox) and the block-word red before it. FIN's acquire of the slice word
// therefore also orders every block-word red before the FIN CTA's later OWNER / TAIL claims, i.e.
// before the exit's reset of line 80 (no block-word red can land after that reset).
__device__ __forceinline__ void sh_rel_words(uint8_t *arena, int blk, uint32_t sh_inc) {
  red_relaxed_gpu_add(sh_blk_word(arena, blk), 1u);
  fence_acq_rel_gpu();
  red_relaxed_gpu_add(sh_slice_word(arena, blk), sh_inc);
}
// Thread t (0 <= t of the issuing range): t < n releases token t's piece; t == 32 the block's
// block word and slice word (another warp; sh_rel_words).
__device__ __forceinline__ void dn_rel_issue(uint8_t *arena, const uint8_t *smem, const DnRel &rel,
                                             int t) {
  if (t < rel.n) {
    const int ent = reinterpret_cast<const uint16_t *>(smem + kTabListOff)[rel.list0 + uint32_t(t)];
    red_release_gpu_add(down_tok_word(arena, ent >> 2), 1u);
  }
  if (t == 32 && rel.blk >= 0)
    sh_rel_words(arena, rel.blk, rel.sh_inc);
}

// The NVFP4 Down phase's release warp (warp 9): the deferred releases (DnRel) the consumers would
// issue themselves before a shared Down unit and at the phase end are posted by tid 0 into a
// one-slot mailbox (gb_relmsg, gb_rel_last) on gb_rel_bar[0] (full, count 1; message k completes
// phase k) and issued by warp 9, which frees the slot on gb_rel_bar[1] (empty, count 1) after every
// lane read it. Every store a release covers (the finished task's partial / sh_partial rows)
// precedes the task's closing consumer barrier, which precedes tid 0's post (mbarrier arrive,
// release at CTA scope); the release warp's wait acquires it, so its releases (red.release.gpu on
// the token words; sh_rel_words: the block word's relaxed red, then fence.acq_rel and the slice
// word's relaxed red, cumulative) order those stores before the counter arrivals, as the consumers'
// own releases would. The phase-end message (last) ends the release warp's loop; every NVFP4 CTA
// posts exactly one. The release warp's per-call counter accesses end the CTA's accesses of those
// lines without a barrier to tid 0's OWNER / TAIL claims: each of them is ordered before some FIN
// CTA's claims through FIN's acquires instead -- the token reds (release) are read by the token's
// FIN poll, the slice red's release pattern by its slice's FIN poll, and the block red precedes the
// slice red's fence (sh_rel_words) -- so the exit's reset follows all of them.
__shared__ DnRel gb_relmsg;
__shared__ uint32_t gb_rel_last;
__shared__ __align__(8) uint64_t gb_rel_bar[2];
__device__ __forceinline__ void rel_post(const DnRel &rel, bool last, uint32_t k) {
  if (k > 0u)
    mbar_wait(smem_u32(&gb_rel_bar[1]), (k - 1u) & 1u); // message k - 1 read by warp 9
  gb_relmsg = rel;
  gb_rel_last = last ? 1u : 0u;
  mbar_arrive(smem_u32(&gb_rel_bar[0]));
}
__device__ __forceinline__ void rel_agent(uint8_t *arena, const uint8_t *smem, int lane) {
  for (uint32_t k = 0;; ++k) {
    mbar_wait(smem_u32(&gb_rel_bar[0]), k & 1u);
    const DnRel rel = gb_relmsg;
    const bool last = gb_rel_last != 0u;
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&gb_rel_bar[1]));
    // dn_rel_issue's releases on the release warp's lanes: lane t < n token t's piece, lane 0 the
    // block's
    // block word and slice word (sh_rel_words).
    if (lane < rel.n) {
      const int ent =
          reinterpret_cast<const uint16_t *>(smem + kTabListOff)[rel.list0 + uint32_t(lane)];
      red_release_gpu_add(down_tok_word(arena, ent >> 2), 1u);
    }
    if (lane == 0 && rel.blk >= 0)
      sh_rel_words(arena, rel.blk, rel.sh_inc);
    if (last)
      break;
  }
}

__shared__ uint32_t gb_dnoff[kGroupCap];
// down_spread_page(sib, rank, k) with the sibling's split hoisted out of the drains (the formula of
// moe_m3_abi.h: the sibling group's 28 pages from the rank's split point i1, wrapping after
// nfront).
struct DnSpread {
  int i1, nfront;
};
__device__ __forceinline__ DnSpread dn_spread_of(int sib, int rank) {
  constexpr int kPages = kDownPagesPerExpert / 4;
  const int first = (kDownPagesPerSlice * (rank + 1) - sib + 3) / 4;
  const int i1 = first < kPages ? first : kPages;
  return DnSpread{i1, kPages - i1};
}
__device__ __forceinline__ uint32_t warp_bcast(uint32_t v) {
  return __shfl_sync(0xffffffffu, v, 0);
}
struct DnTok {
  uint32_t off0, off1; // arena::partial_off of list entries 0 / 1 (off1: n >= 2 only)
};
__device__ __forceinline__ void down_unit_epilogue(uint8_t *arena, const Group &g, int sib,
                                                   const DnSpread &sp, uint32_t tmem, int p,
                                                   int ablk, int warp, int lane, const DnTok &tk,
                                                   float alpha2) {
  const int q = warp & 3;
  const int k = 2 * p + (q >> 1);
  const int spread = sib + 4 * (k < sp.nfront ? sp.i1 + k : k - sp.nfront);
  const int row = spread * kDownRowsPerPage + 32 * (q & 1) + lane;
  const uint32_t off_s = warp_bcast(smem_u32(gb_dnoff));
  const uint32_t acc =
      tmem + (uint32_t(q * 32) << 16) + kDnAccCol + uint32_t(g.npad) * uint32_t(ablk);
  if (g.n == 1) { // warp-uniform
    float *dst = reinterpret_cast<float *>(arena + tk.off0) + row;
    float v0;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(v0)
                 : "r"(acc)
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    *dst = __fmul_rn(__fadd_rn(0.f, v0), alpha2);
    return;
  }
  if (g.n == 2) { // warp-uniform (two live columns: one 32x32b.x2 load; operands in registers)
    float *dst0 = reinterpret_cast<float *>(arena + tk.off0) + row;
    float *dst1 = reinterpret_cast<float *>(arena + tk.off1) + row;
    float v0, v1;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0, %1}, [%2];"
                 : "=f"(v0), "=f"(v1)
                 : "r"(acc)
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    *dst0 = __fmul_rn(__fadd_rn(0.f, v0), alpha2);
    *dst1 = __fmul_rn(__fadd_rn(0.f, v1), alpha2);
    return;
  }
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
      float *dst = reinterpret_cast<float *>(arena + lds_u32(off_s + 4u * uint32_t(j))) + row;
      // 0 + v maps -0 to +0 (and is v otherwise).
      *dst = __fmul_rn(__fadd_rn(0.f, v[m]), alpha2);
    }
  }
}
// Drain of unit pair k (accumulator block k & 3) = the expert's page pair P = uj +
// ustride k, i.e. pair P % 14 of sibling P / 14 (its rows).
__device__ __forceinline__ void dn_drain_pair(uint8_t *arena, const Group &g, int uj, int ustride,
                                              int rank, uint32_t tmem, int k, int warp, int lane,
                                              const DnTok &tk, float alpha2) {
  constexpr int kPairs = kDownItems4PerSlab / kDownKPages; // 14 page pairs per sibling
  const int P = uj + ustride * k, sib = P / kPairs;
  down_unit_epilogue(arena, g, sib, dn_spread_of(sib, rank), tmem, P - sib * kPairs, k & 3, warp,
                     lane, tk, alpha2);
}
// The routed Down consumers' drain lag (warps 4..7 drain item i - kDnDrainLag after staging item
// i's SFA bank). 1: the sfa arrival of item i waits only its gsfull phase (the
// producer's plain arrival behind its copy), so the drain of item i - 1 (its MMA issued
// an item earlier) costs the issuer little, and a unit ends with one drain behind its last MMA.
constexpr int kDnDrainLag = 1;
static_assert(kDnDrainLag >= 1 && kDnDrainLag < kRSlots && 1 + kDnDrainLag < 8 &&
                  kDown4Items / 2 > kDnDrainLag,
              "drain lag: below the ring (mbarrier phases), pair p drained before pair p + 4's "
              "first bank is staged");
constexpr int kDnOpenBarId = 7;
constexpr int kDnOpenBarThreads = 5 * 32;
static_assert(kGroupCap <= 32 && kConsumerWarps == 8,
              "warp 0 publishes the token offsets, the opening's other warps are 4..7");
// The shared Down block image copy (one thread): defined with the shared Down units below.
__device__ __forceinline__ void sh_img_copy(const Args &a, uint8_t *arena, uint8_t *smem, int blk,
                                            uint32_t img_bar_s, bool bf16img);
__device__ __forceinline__ void
down_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, const Group &g, int uj,
                   int ustride, int nitems, uint8_t *smem, int tid, int lane, int warp,
                   uint32_t tmem, uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                   uint32_t bfull_bar_s, uint32_t img_bar0_s, uint32_t img_bar1_s, uint32_t img_use,
                   const DnRel &rel, GuPend &gpend, uint32_t epoch, int sh_pf_blk,
                   uint32_t xq_bar_s) {
  // Each drain warp loads the expert's scale once, ahead of the image and MMA waits.
  const float alpha2 = warp >= 4 ? __ldg(a.alpha2 + g.e) : 0.f;
  const uint32_t item0 = cons.item;
  // gpend.valid (uniform; the CTA's first Down task only): the CTA's last GU unit. With
  // gpend.arrive_only its fold + SwiGLU ran in the GU phase's flush and only its group arrival is
  // pending; otherwise (npad <= kGuFoldClearNpad, its fold clear of the image buffers) its whole
  // epilogue is: warps 4..7 drain its accumulators into the fold first (its last MMA waited; before
  // this unit's SFA banks and MMAs touch TMEM), then warps 1..3 run its SwiGLU (named barriers 5 /
  // 6, gu_unit_consumer's split) while this unit's MMAs run.
  const bool pend_epi = gpend.valid && !gpend.arrive_only;
  if (warp >= 1 && warp < 4) {
    // Warps 1..3 (idle in this unit) skip its opening and run right away, next to the opening and
    // the MMAs: the CTA's last GU unit's group arrival if the GU phase's flush deferred it (its
    // FC2 image was stored before the consumer barriers since; the arrival returning 7
    // releases the group's image and waits for no image of this unit, so nothing
    // here waits for this unit's image), then the previous task's deferred releases (dn_rel_issue;
    // its stores precede the consumer barriers since). They join the unit's closing barrier.
    if (pend_epi) {
      const float st0 = gu_st0(arena, smem, gpend.g); // in flight while warps 4..7 fold
      named_sync(kGuFoldBarId, kGuFoldBarThreads);    // warps 4..7 wrote the fold
      gu_swiglu(arena, epoch, gpend.g, gpend.slab, gpend.g1v, st0, gpend.gs, gpend.gid, smem,
                tid - 32, 3 * 32);
      named_sync(kGuEpiBarId, 3 * 32);
    }
    if (gpend.valid)
      gu_group_arrive(arena, gpend, tid - 32, 3 * 32, [] { named_sync(kGuEpiBarId, 3 * 32); });
    // The fold reads (generic) precede later async-proxy writes of the region (a shared Down unit's
    // staging copy) across this unit's closing barrier.
    if (pend_epi)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    dn_rel_issue(arena, smem, rel, tid - 32);
    // Shared Down image prefetch (sh_pf_blk >= 0, only without any pending GU work): block
    // sh_pf_blk's image into the shared Down staging rows (kShQOff / kShSclOff) on xq_bar -- the
    // copy shdown_unit_consumer would issue at the CTA's first shared unit -- so that the shared
    // units, the phase's last tickets, find it landed. Warps 1..3 start this unit after the
    // previous task's closing barrier and done_task's barrier: every earlier generic accessor of
    // the staging region fenced (fence.proxy.async.shared::cta) before one of those -- the GU
    // phase's units and folds at the GU phase end (every consumer thread), a wide unit's fold
    // flushed there (gu_pend_flush: every thread at its end), a carried GU fold
    // (warps 4..7 / 1..3 above, in the CTA's first Down unit); routed units never touch the region.
    // Its xq_bar phase is waited by the first shared unit or at the phase end.
    if (sh_pf_blk >= 0 && tid == 32)
      sh_img_copy(a, arena, smem, sh_pf_blk, xq_bar_s, kShDownBf16);
  } else {
    const uint32_t idesc = idesc_nvf4(g.npad);
    // The unit's image buffer (unit img_use of the CTA: buffer img_use & 1) and its barrier phase:
    // buffer 0 on gb_dnimg_bar (phase j = its j-th image), buffer 1 on the gamma barrier (phase 1 +
    // j; phase 0 was the gamma copy).
    const bool b1 = (img_use & 1u) != 0u;
    const uint32_t img_bar_s = b1 ? img_bar1_s : img_bar0_s;
    const uint32_t img_par = ((img_use >> 1) + (b1 ? 1u : 0u)) & 1u;
    const uint32_t img_off = b1 ? kDnImgSmemOff1 : kDnImgSmemOff;
    // The MMA issuer copies item i's SFA bank itself (tcgen05.cp, below); warps 4..7
    // only arrive on the item's sfa barrier (count 4, one arrival per warp per item, in item
    // order): the flow control that keeps the issuer at most one pair ahead of their drains (the
    // accumulator ring of four). Each arrival waits the item's gsfull phase first and follows the
    // warp's earlier drains / fold (tcgen05.fence::before_thread_sync, __syncwarp, lane 0's
    // arrival). The bank's write-after-read order holds: mma(i) completes behind sfa(i) (the issuer
    // waits sfa before the copies, MMAs and commit), and the commit covers the copies' smem reads.
    // The per-item bases are warp broadcasts (warp_bcast).
    const uint32_t gsfull_w = warp_bcast(gsfull_bar_s), mma_w = warp_bcast(mma_bar_s),
                   sfa_w = warp_bcast(sfa_bar_s), tmem_w = warp_bcast(tmem),
                   item0_w = warp_bcast(item0);
    // An item's (slot, use) passed in, stepped once per item by the caller.
    const auto stage_sfa = [&](uint32_t slot, uint32_t use) {
      mbar_wait(gsfull_w + slot * 8u, use & 1u); // the item's copies were issued
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sfa_w + slot * 8u);
    };
    // Item 0's sfa arrival goes out before the image wait (behind the pending GU fold, whose
    // accumulator / bank columns the issuer's first copies and MMAs overwrite), so the issuer's
    // first copies and MMAs follow the unit's opening barrier directly.
    if (warp >= 4) {
      if (pend_epi) {
        // The pending GU unit's last kRSlots items' MMAs, each on its own mma barrier
        // (gu_wait_tail: the readers of the accumulators the fold reads and of the SFA / SFB
        // columns this unit's banks overwrite). Their ring slots are next used by this unit's items
        // 0 .. kRSlots - 1 (item0 = gpend.last + 1), whose MMAs follow the opening barrier, which
        // these warps reach after the fold: no mma barrier's next phase can complete before these
        // waits.
        if (!gpend.mma_done)
          gu_wait_tail(mma_bar_s, gpend.last);
        tc_fence_after();
        gu_fold_quarter(gpend.g, smem, tmem + gpend.acc, warp & 3, lane);
        tc_fence_before();
        // The fold rows (generic stores) precede later async-proxy writes of the region (a shared
        // Down unit's staging copy) across this unit's closing barrier.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_arrive(kGuFoldBarId, kGuFoldBarThreads);
      }
      stage_sfa(item0_w % uint32_t(kRSlots), item0_w / uint32_t(kRSlots));
    }
    mbar_wait(img_bar_s, img_par);
    if (tid < g.n) {
      const int ent = reinterpret_cast<const uint16_t *>(smem + kTabListOff)[g.list0 + tid];
      gb_dnoff[tid] = uint32_t(arena::partial_off(ent >> 2, ent & 3));
    }
    if (warp >= 4) {
      // SFB: lane j's 10 scale words (40 B) in every lane quarter.
      const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
      const uint8_t *scales = smem + img_off + uint32_t(arena::kDnImgScalesRel) + lane * 40;
      uint32_t sf[16];
#pragma unroll
      for (int m = 0; m < 16; ++m)
        sf[m] = (m < kRoutedF / 64 && lane < g.n) // padding lanes: zero SFB (their image bytes are
                                                  // not written by GU)
                    ? *reinterpret_cast<const uint32_t *>(scales + 4 * m)
                    : 0u;
      tc_fence_after();
      tc_st_sfb16(tmem + quarter + kDnSfbCol, sf);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      tc_fence_before();
    }
    named_sync(kDnOpenBarId, kDnOpenBarThreads);
    tc_fence_after();
    if (warp == 0) {
      // As in the GU issuer, all of warp 0 runs the issuer loop on lane-0-broadcast
      // inputs (warp-uniform descriptors and addresses), one elect.sync lane issues each item's
      // MMAs and its commit. Same MMAs, operands and order as a single-thread issuer.
      const uint32_t h_s = __shfl_sync(0xffffffffu, smem_u32(smem + img_off), 0);
      const int gnpad = __shfl_sync(0xffffffffu, g.npad, 0);
      const uint32_t tm = __shfl_sync(0xffffffffu, tmem, 0);
      const uint32_t ring_s = __shfl_sync(0xffffffffu, cons.ring.ring_s, 0);
      const uint32_t full_s = __shfl_sync(0xffffffffu, cons.ring.full_s, 0);
      const uint32_t it0 = __shfl_sync(0xffffffffu, item0, 0);
      const int nit = __shfl_sync(0xffffffffu, nitems, 0);
      const uint32_t idw = idesc_nvf4(gnpad);
      const uint32_t lbo_b = uint32_t(gnpad) * 16u;
      // The issuer's per-item work (see the GU issuer): incremental slot / parity / addresses,
      // descriptors stepped on their low word. Item i is K half h = i % 2 of unit pair i / 2
      // (dn_unit). Same MMAs, operands and order per pair.
      static_assert((kDown4Items / 2) % 2 == 0 && kDownKPages == 2,
                    "Down units start at a pair boundary");
      const TcDesc da = tc_desc_w(ring_s, 128u, kDownTcSbo);
      const TcDesc db = tc_desc_w(h_s, lbo_b, 128u);
      // An SFA block (32 rows x 16 B: four 8-row core matrices 128 B apart) of the
      // slot's scale panels, the source of tcgen05.cp.32x128b.warpx4.
      const TcDesc ds = tc_desc_w(ring_s + kDownItem4ScaleOff, 128u, 128u);
      const uint32_t kb16 = (2u * lbo_b) >> 4; // one K64 group of the h codes
      uint32_t slot = it0 % uint32_t(kRSlots), ph = (it0 / uint32_t(kRSlots)) & 1u;
      uint32_t a16 = slot * (kRBytes >> 4), bar8 = slot * 8u, sfa = tm + kDnSfaCol + 32u * slot;
      uint32_t acc = tm + kDnAccCol; // unit pair 0 in block 0 (every unit starts a pair)
#pragma unroll 1
      for (int i = 0; i < nit; ++i) {
        const uint32_t h = uint32_t(i) & 1u; // i % kDownKPages (every unit starts a pair)
        // The item's descriptors depend only on the loop state: formed before the
        // slot's waits, so the MMAs follow the waits directly (same MMAs and operands).
        const uint32_t k0 = uint32_t(kDownTcGroups) * h; // K64 group of the slice of grp 0
        uint64_t adv[kDownTcGroups], bdv[kDownTcGroups];
#pragma unroll
        for (int grp = 0; grp < kDownTcGroups; ++grp) {
          // B: K32 columns 2 k, 2 k + 1 of the h codes (k = k0 + grp).
          adv[grp] = tc_desc_at(da, a16 + uint32_t(grp) * (256u >> 4));
          bdv[grp] = tc_desc_at(db, (k0 + uint32_t(grp)) * kb16);
        }
        mbar_wait(sfa_bar_s + bar8, ph); // warps 4..7 reached item i
        mbar_wait(full_s + bar8, ph);    // the item's codes and A scales landed
        __syncwarp(); // warp 0 converged for elect.sync (each lane leaves the polls on its own)
        tc_fence_after();
        if (elect_one()) {
          // The item's five SFA blocks into the slot's bank, ahead of its MMAs
          // (tcgen05.cp and tcgen05.mma of one thread execute in issue order).
#pragma unroll
          for (int grp = 0; grp < kDownTcGroups; ++grp)
            asm volatile(
                "tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(sfa + 4u * uint32_t(grp)),
                "l"(tc_desc_at(ds, a16 + uint32_t(grp) * (kTcSfBlockBytes >> 4)))
                : "memory");
#pragma unroll
          for (int grp = 0; grp < kDownTcGroups; ++grp)
            tc_mma_nvf4_n(acc, adv[grp], bdv[grp], idw, sfa + 4u * uint32_t(grp),
                          tm + kDnSfbCol + 2u * (k0 + uint32_t(grp)), grp == 0 ? h : 1u);
          tc_commit(mma_bar_s + bar8);
        }
        __syncwarp();
        if (h != 0u) // the pair's second K half: the next item opens the next pair's block
          acc = (acc - tm - kDnAccCol) == 3u * uint32_t(gnpad) ? tm + kDnAccCol
                                                               : acc + uint32_t(gnpad);
        if (++slot == uint32_t(kRSlots)) {
          slot = 0u;
          ph ^= 1u;
          a16 = 0u;
          bar8 = 0u;
          sfa = tm + kDnSfaCol;
        } else {
          a16 += kRBytes >> 4;
          bar8 += 8u;
          sfa += 32u;
        }
      }
    } else if (warp >= 4) {
      // List entries 0 / 1's drain operands in registers (written by warp 0 before the
      // opening barrier these warps passed; constant for the unit).
      DnTok tk;
      tk.off0 = gb_dnoff[0];
      tk.off1 = g.n >= 2 ? gb_dnoff[1] : 0u;
      int done = 0;
      // Item i's (slot, use) and item i - 1's (pslot, puse), stepped once per item.
      uint32_t slot = item0_w % uint32_t(kRSlots), use = item0_w / uint32_t(kRSlots);
      uint32_t pslot = 0u, puse = 0u;
#pragma unroll 1
      for (int i = 0; i < nitems; ++i) {
        if (i != 0)
          stage_sfa(slot, use); // item 0's bank was staged at the unit start
        // Drain item i - kDnDrainLag (a pair's accumulator after its second item), one item per
        // step: the MMAs of items i - kDnDrainLag + 1 .. i stay in flight while it drains. The
        // accumulator ring of four keeps pair p's drain (step 2 p + 1 + kDnDrainLag <= 2 p + 3)
        // ahead of the staging of pair p + 4's first item (step 2 p + 8), whose MMA overwrites the
        // block; the drained item d's mma barrier next completes for item d + kRSlots, whose bank
        // these warps stage only at step d + kRSlots > d + kDnDrainLag, so the parity wait never
        // sees a later phase. Only a pair's second K half is waited (its tcgen05.commit retires the
        // pair's first half too, an earlier MMA of the same issuer) and drained.
        static_assert(kDnDrainLag == 1, "the drained item is the previous step's (pslot, puse)");
        if (i >= kDnDrainLag) {
          if (done % kDownKPages == kDownKPages - 1) {
            mbar_wait(mma_w + pslot * 8u, puse & 1u);
            tc_fence_after();
            dn_drain_pair(arena, g, uj, ustride, a.rank, tmem_w, done / kDownKPages, warp, lane, tk,
                          alpha2);
          }
          ++done;
        }
        pslot = slot;
        puse = use;
        if (++slot == uint32_t(kRSlots)) {
          slot = 0u;
          ++use;
        }
      }
      // The unit's last item (done == nitems - 1, a pair's second K half: every unit is whole
      // pairs): its (slot, use) is the last step's.
      for (; done < nitems; ++done) {
        if (done % kDownKPages == kDownKPages - 1) {
          mbar_wait(mma_w + pslot * 8u, puse & 1u);
          tc_fence_after();
          dn_drain_pair(arena, g, uj, ustride, a.rank, tmem_w, done / kDownKPages, warp, lane, tk,
                        alpha2);
        }
      }
    }
  } // warps 0, 4..7
  gpend.valid = false; // the deferred group arrival (if any) was made by warps 1..3
  cons.item += uint32_t(nitems);
  // The unit closes with the caller's done_task barrier (the caller only updates registers in
  // between): every thread's TMEM accesses (fenced here), drains and smem reads of the unit precede
  // it.
  tc_fence_before();
  // The group's tokens (one Down piece each per routed Down unit; FIN's target per token is
  // dn_tok_pieces: 4 per whole-unit group, 8 per group in halves) are released by the caller:
  // deferred to the next routed Down unit's warps 1..3, or issued before the next shared Down unit
  // / at the phase end.
}

// ---- Shared expert (MXFP8, mma.sync), unit = (16-row GU tile, 64-token block) ----------------
// A = the tile's four K1792 pages, resident in the four ring slots for the unit (the token-parallel
// layer's gu_page<true> arithmetic); B = the block's xq rows staged page by page per token group
// (shgu_unit_consumer: each operand widened once); the fold over the eight warps and
// the SwiGLU as in its gate_up_slab<true>; a_s BF16 into arena::kAct.
__device__ __forceinline__ void shgu_unit_producer(Producer &prod, const Args &a, int tile,
                                                   uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                   uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
  const uint8_t *base = a.sh_gu_pages + size_t(tile) * kGuPages * size_t(kGuPageBytes);
  const uint32_t item0 = prod.item;
  // A page whose ring slot is reused (a router job's pages, a previous early unit) can
  // be copied only once that slot's readers released it; it is requested into L2 first, right here
  // (the unit's claim, the front: the HBM mostly idle), so the copy behind the slot waits is an L2
  // hit (a cache hint only: the same planned bytes read once from HBM, earlier; no ordering role).
#pragma unroll 1
  for (int p = 0; p < kGuPages; ++p)
    if ((item0 + uint32_t(p)) >= uint32_t(kRingSlots))
      prefetch_l2_bulk(base + size_t(p) * kGuPageBytes, kGuPageBytes);
#pragma unroll 1
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t item = item0 + uint32_t(p);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kGuPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, base + size_t(p) * kGuPageBytes,
                  kGuPageBytes, prod.ring.full_s + slot * 8u, prod.policy);
  }
  prod.item += uint32_t(kGuPages);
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
// One MXFP8 Down half page (64 rows x K320) of eight tokens without the slot release
// (down_page<true> otherwise): warp (tile = warp / 2, groups g0 .. g0 + 4). The page's A fragments
// and scale words do not depend on the token tile: shdown_page_frags loads them once per unit,
// shdown_page_mma runs one token tile on them (down_page's arithmetic and order). The e4m3 k32 MMA
// from zero as its own sm_103a expansion on A widened ONCE per unit (the f16 mirror of the
// instruction): ptxas expands mma.sync.m16n8k32 e4m3 into the f16x2 widening (F2FP) of the LOW and
// HIGH 16-bit halves of every 32-bit operand word, HMMA.16816.F32 of the low halves from zero,
// HMMA.16816.F32 of the high halves chained on it, and the accumulator (here zero) added last;
// qmma_zero_w keeps the two HMMAs and drops that last zero add (it only changes the
// sign of an exact-zero product, and every consumer adds the product into an accumulator that
// starts at +0 and every fold starts with 0 + x, so the outputs are bitwise those of the
// instruction). The shared Down unit's A fragments (the warp's 5 groups of each half page) and
// scale words are the same for every token tile of the unit, so their halves are widened once per
// unit (AWide) instead of once per token tile; per token tile only the B words' halves are widened.
// Same operands, same grouping and the same HMMA chain as the instruction.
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
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
               : "r"(a.lo[0]), "r"(a.lo[1]), "r"(a.lo[2]), "r"(a.lo[3]), "r"(b0l), "r"(b1l),
                 "f"(z));
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a.hi[0]), "r"(a.hi[1]), "r"(a.hi[2]), "r"(a.hi[3]), "r"(b0h), "r"(b1h));
  // The instruction's expansion adds the zero accumulator last (0 + c: identical to c except that
  // it turns -0 into +0). Every caller only feeds d into scaled_accumulate_row (r = d (sa sb) + r,
  // one FMA, accumulators starting at +0), where a -0 or +0 product leaves r unchanged unless r is
  // itself a zero, so the four FADDs are dropped: the same values, at most the sign
  // of an exact-zero accumulator differs.
  d[0] = c0;
  d[1] = c1;
  d[2] = c2;
  d[3] = c3;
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
    scaled_accumulate_row(run[0], run[1], d[0], d[1], sa_lo, sb_lo, sb_hi);
    scaled_accumulate_row(run[2], run[3], d[2], d[3], sa_hi, sb_lo, sb_hi);
  }
}
// The shared Down units on BF16 operands (unscaled codes). An e4m3 code is a BF16
// value exactly, so two BF16 HMMAs from zero on the codes give qmma_zero_w's d (the f16 chain of
// the same exact products), and scaled_accumulate_row applies sa sb: per group and token tile one
// 16-B shared load of the B codes, one scale-pair load, two HMMAs and the two scaled FMAs (the f16
// path needs two B loads and four F2FP more). (Operands pre-scaled by their scales would overflow
// BF16 for weight scale bytes > 246, see kShDownBf16.) B (the block's a_s codes as BF16) is
// produced ONCE per block, by the CTA that quantises the block's image (sh_block_quant,
// qmx_group32_bf16_pair_img), as a BF16 fragment image in the arena; each shared Down unit
// bulk-copies it with the block's Qmx scale block. Image layout (n = the block's tokens, a multiple
// of 8): item (group g < 20, token k, lane quarter t) = 16 B at ((g n + k) 4 + t) 16 holding the
// BF16 pairs {4t, 4t + 1}, {16 + 4t, 17 + 4t}, {4t + 2, 4t + 3}, {18 + 4t, 19 + 4t} of the group's
// K32 codes -- the two HMMAs' B fragments of token column k (qmma_zero_w's b0l, b1l, b0h, b1h), so
// a lane's two HMMAs read one 16-B word and a warp's 32 lanes 512 contiguous bytes. It lives in the
// arena at the block's first pitched xq row (arena::xq_pitched_off(t0), n x 1280 B < n x kXqPitch:
// inside the block's own n rows): the xq rows' only readers are the shared GU units' staging
// copies, which all precede the block's image quantisation (the last shared GU
// unit's arrival triggers it).
constexpr uint32_t kShBfBlockBytesPerTok = uint32_t(2 * kDownPageGroups) * 64u; // 1280
static_assert(kShBfBlockBytesPerTok <= uint32_t(arena::kXqPitch) &&
                  uint32_t(m3batch::seg::ThisRange::kNMax) * kShBfBlockBytesPerTok <=
                      uint32_t(kRouterBlock) * moe::kDownActStride +
                          uint32_t(kRoutedFGroups) * kRouterBlock * 2u &&
                  m3batch::seg::ThisRange::kNMax <= kRouterBlock &&
                  (kShBfBlockBytesPerTok % 16u) == 0u,
              "the BF16 B image fits the block's xq rows and the shared Down staging region");
__device__ __forceinline__ uint32_t bf16x2_of_e4m3x2(uint32_t v) {
  uint32_t r;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(uint16_t(v & 0xffffu)));
  return r;
}
// widen_a's fragment registers as BF16 codes, unscaled (exact; at most 448, no overflow).
__device__ __forceinline__ void widen_a_bf16(AWide &w, const uint4 &a) {
  w.lo[0] = bf16x2_of_e4m3x2(a.x);
  w.lo[1] = bf16x2_of_e4m3x2(a.y);
  w.lo[2] = bf16x2_of_e4m3x2(a.z);
  w.lo[3] = bf16x2_of_e4m3x2(a.w);
  w.hi[0] = bf16x2_of_e4m3x2(a.x >> 16);
  w.hi[1] = bf16x2_of_e4m3x2(a.y >> 16);
  w.hi[2] = bf16x2_of_e4m3x2(a.z >> 16);
  w.hi[3] = bf16x2_of_e4m3x2(a.w >> 16);
}
// The K32 group's product from zero: the low pairs' HMMA with a zero accumulator, the high pairs'
// HMMA chained on it (qmma_zero_w's chain on BF16 operands).
__device__ __forceinline__ void hmma_bf16_z(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                            uint32_t b1) {
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}
__device__ __forceinline__ void hmma_bf16_c(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                            uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// qmx_group32_bf16_pair (the same codes, mask and scale word, stored the same way) plus the BF16
// image items of its K32 group g for token k (lane pair i, i ^ 1: the even lane holds K 0..15, the
// odd lane K 16..31 as words[t] = K 4t .. 4t + 3 of its half): every code as BF16 (exact,
// unscaled), the pairs exchanged with the partner lane so the even lane stores items t = 0, 1 and
// the odd lane items t = 2, 3, one 16-B store each, at bf_item + 16 t (image byte ((g n + k) 4 +
// t) 16).
__device__ __forceinline__ void qmx_group32_bf16_pair_img(const uint4 (&v)[2], uint8_t *payload,
                                                          uint16_t *scale_bf16, int lane,
                                                          uint32_t shfl_mask, uint8_t *bf_item) {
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
  *reinterpret_cast<uint4 *>(payload + (lane & 1) * 16) =
      make_uint4(words[0], words[1], words[2], words[3]);
  const uint32_t sbits = ue8m0_byte_to_bf16_bits(mx_scale_byte(e));
  if ((lane & 1) == 0)
    *scale_bf16 = uint16_t(sbits);
  // The BF16 image: lo[t] = codes 4t, 4t + 1 of this lane's half, hi[t] = 4t + 2, 4t + 3, the e4m3
  // codes as BF16 (exact), unscaled (the group's scale stays in the Qmx scale block, applied in
  // FP32 by the shared Down units).
  uint32_t lo[4], hi[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    lo[q] = bf16x2_of_e4m3x2(words[q]);
    hi[q] = bf16x2_of_e4m3x2(words[q] >> 16);
  }
  const bool odd = (lane & 1) != 0;
  // The even lane needs the odd lane's items 0, 1 pairs, the odd lane the even lane's items 2, 3.
  const uint32_t rl0 = __shfl_xor_sync(shfl_mask, odd ? lo[0] : lo[2], 1);
  const uint32_t rh0 = __shfl_xor_sync(shfl_mask, odd ? hi[0] : hi[2], 1);
  const uint32_t rl1 = __shfl_xor_sync(shfl_mask, odd ? lo[1] : lo[3], 1);
  const uint32_t rh1 = __shfl_xor_sync(shfl_mask, odd ? hi[1] : hi[3], 1);
  uint4 *dst = reinterpret_cast<uint4 *>(bf_item);
  if (!odd) {
    dst[0] = make_uint4(lo[0], rl0, hi[0], rh0); // item 0: K {0,1}, {16,17}, {2,3}, {18,19}
    dst[1] = make_uint4(lo[1], rl1, hi[1], rh1); // item 1
  } else {
    dst[2] = make_uint4(rl0, lo[2], rh0, hi[2]); // item 2: the even lane's K 8.. / this lane's 24..
    dst[3] = make_uint4(rl1, lo[3], rh1, hi[3]); // item 3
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
// tid / nthreads: the calling thread range (whole warps: lanes i, i ^ 1 pair up in
// qmx_group32_bf16_pair; total = n x 40 is a multiple of 32 for n a multiple of 8).
// With bf16img (kShDownBf16) also the block's BF16 code image at its first
// pitched xq row (qmx_group32_bf16_pair_img), published by the same release.
__device__ __forceinline__ void sh_block_quant(const Args &a, uint8_t *arena, int blk, int tid,
                                               int nthreads, bool bf16img) {
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  uint8_t *img = arena + arena::sh_q_off(blk);
  uint8_t *bf = arena + arena::xq_pitched_off(t0);
  constexpr int kLanesPerTok = 2 * kRoutedFGroups; // 40 (pairs of half-groups)
  constexpr int kShBatch = 2;                      // once per block
  const int total = n * kLanesPerTok;
#pragma unroll 1
  for (int i0 = tid; i0 < total; i0 += kShBatch * nthreads) {
    uint4 v[kShBatch][2];
#pragma unroll
    for (int b = 0; b < kShBatch; ++b) {
      const int i = i0 + b * nthreads;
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
      const int i = i0 + b * nthreads;
      if (i < total) {
        const int k = i / kLanesPerTok, q = (i % kLanesPerTok) >> 1;
        if (bf16img) // uniform
          qmx_group32_bf16_pair_img(v[b], img + k * kDownActStride + q * 32,
                                    reinterpret_cast<uint16_t *>(img + arena::kDnQmxSclRel) +
                                        q * kRouterBlock + k,
                                    i, 0xffffffffu, bf + (size_t(q) * n + k) * 64);
        else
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
                                                bool bf16img) {
  if (tid == 0)
    gb_lastarr = atom_add_acq_rel_gpu(sh_q_word(arena, blk), 1u);
  consumer_sync();
  if (gb_lastarr != kShQDoneTarget - 1u)
    return;
  sh_block_quant(a, arena, blk, tid, kConsumerThreads, bf16img);
  consumer_sync();
  if (tid == 0)
    red_release_gpu_add(sh_q_word(arena, blk), 1u);
}
// The same arrival on a thread range t0 = 0 .. nthreads - 1 (whole warps) with its own barrier
// `sync`: the early shared GU unit's arrival deferred to the idle warps 1..3 of the CTA's first
// routed GU unit (gu_unit_consumer). Its unit's a_s stores precede that unit's closing barriers and
// every consumer barrier since, so the acq_rel arrival (thread t0 == 0) still releases them.
template <typename Sync>
__device__ __forceinline__ void sh_block_arrive_r(const Args &a, uint8_t *arena, int blk, int t0,
                                                  int nthreads, Sync sync, bool bf16img) {
  if (t0 == 0)
    gb_lastarr = atom_add_acq_rel_gpu(sh_q_word(arena, blk), 1u);
  sync();
  if (gb_lastarr != kShQDoneTarget - 1u)
    return;
  sh_block_quant(a, arena, blk, t0, nthreads, bf16img);
  sync();
  if (t0 == 0)
    red_release_gpu_add(sh_q_word(arena, blk), 1u);
}
// The block's image (released on its word: every shared GU unit of the block done, then quantised)
// into the staging rows / scale words: rows 0 .. n - 1 and the scale block, one bulk copy each on
// img_bar (acquire of the word, then the generic -> async proxy fence for the copy's reads). Used
// by shdown_unit_consumer and by the routed Down unit's prefetch (one thread).
__device__ __forceinline__ void sh_img_copy(const Args &a, uint8_t *arena, uint8_t *smem, int blk,
                                            uint32_t img_bar_s, bool bf16img) {
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  uint32_t *const w = sh_q_word(arena, blk);
  while (static_cast<int32_t>(ld_relaxed_gpu(w) - kShQImgTarget) < 0)
    ; // one polling thread: spin on the relaxed load, no back-off
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  const uint8_t *img = arena + arena::sh_q_off(blk);
  constexpr uint32_t kSclBytes = uint32_t(kRoutedFGroups) * kRouterBlock * 2u;
  if (bf16img) { // the block's BF16 code image of unscaled codes (n x 1280 B) into kShQOff and its
    // scale block into kShSclOff ([41984, 44544): above the image's at most 40960 B)
    const uint32_t bytes = uint32_t(n) * kShBfBlockBytesPerTok;
    mbar_arrive_expect_tx(img_bar_s, bytes + kSclBytes);
    bulk_g2s(smem_u32(smem + kShQOff), arena + arena::xq_pitched_off(t0), bytes, img_bar_s);
    bulk_g2s(smem_u32(smem + kShSclOff), img + arena::kDnQmxSclRel, kSclBytes, img_bar_s);
    return;
  }
  mbar_arrive_expect_tx(img_bar_s, uint32_t(n) * moe::kDownActStride + kSclBytes);
  bulk_g2s(smem_u32(smem + kShQOff), img, uint32_t(n) * moe::kDownActStride, img_bar_s);
  bulk_g2s(smem_u32(smem + kShSclOff), img + arena::kDnQmxSclRel, kSclBytes, img_bar_s);
}
template <int kSl, uint32_t kSb, bool kBf>
__device__ __forceinline__ void
shdown_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, int page, int blk,
                     uint8_t *smem, int tid, int lane, int warp, uint32_t mma_bar_s,
                     uint32_t sfa_bar_s, uint32_t img_bar_s, uint32_t &img_use, int &img_blk,
                     bool &img_pending) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  // The block's image (released on its word: every shared GU unit of the block done, then
  // quantised) into the staging rows / scale words: rows 0 .. n - 1 and the scale block, one bulk
  // copy each on img_bar (this CTA's earlier readers of the staging region passed the previous
  // task's closing barrier; its generic writers fenced at the GU phase end). img_blk = the block
  // whose image the staging rows already hold (this CTA's previous shared Down unit: the shared
  // Down units are the region's only writers in the Down phase, and the caller resets it to -1 at
  // the phase start): then neither the copy nor its wait is needed (the image of a block is written
  // once per call, before its word's release, which that earlier unit acquired).
  // A prefetched image copy (down_unit_consumer, block img_blk) not yet waited: its phase is waited
  // first (once), before this unit reads the rows or copies another block over them.
  if (img_pending) {
    mbar_wait(img_bar_s, img_use & 1u);
    ++img_use;
    img_pending = false;
  }
  const bool reuse = img_blk == blk;
  img_blk = blk;
  if (!reuse && tid == 0)
    sh_img_copy(a, arena, smem, blk, img_bar_s, kBf);
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  // A widened and the scale pairs converted once per unit (registers), each half page as soon as it
  // landed.
  AWide aw[kDownKPages][5];
  uint32_t sc[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    mbar_wait(cons.ring.full_s + (item % uint32_t(kSl)) * 8u, (item / uint32_t(kSl)) & 1u);
    uint4 af[5];
    uint32_t sw[5];
    shdown_page_frags(cons.ring.ring_s + (item % uint32_t(kSl)) * kSb, tile, g0, lane, af, sw);
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      if constexpr (kBf) { // BF16 codes, unscaled; the scale pairs kept
        widen_a_bf16(aw[h][i], af[i]);
        sc[h][i] = ue8m0_pair_to_bf16x2(sw[i]);
      } else {
        widen_a(aw[h][i], af[i]);
        sc[h][i] = ue8m0_pair_to_bf16x2(sw[i]);
      }
    }
  }
  // The ring slots' reads are done (widened above), fenced here for the async refills behind
  // the first token tile's barrier.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  // The image is waited only now: the page fragments above (ring slots, not the staging region) are
  // read while its copy is in flight.
  if (!reuse) {
    mbar_wait(img_bar_s, img_use & 1u);
    ++img_use;
  }
#pragma unroll 1
  for (int k0 = 0; k0 < n; k0 += kTokTile) {
    float *fold = dn_fold(smem, k0 / kTokTile); // [2 halves][8 tok][68], alternating banks
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (kBf) {
      // The staged BF16 code image (item (g, k, t) at ((g n + k) 4 + t) 16), the groups
      // in order (half 0's g0 .. g0 + 4, then half 1's).
      const uint32_t bf_s =
          smem_u32(smem + kShQOff) +
          ((uint32_t(g0) * uint32_t(n) + uint32_t(k0) + uint32_t(lane >> 2)) * 4u +
           uint32_t(lane & 3)) *
              16u;
      // Per half page the five groups' B code fragments (16-B loads) and the tokens'
      // scale pairs (the Qmx scale block), the group's exact product from zero (two BF16 HMMAs on
      // unscaled codes = qmma_zero_w's d) and the scaled accumulation r = RN(d (sa sb) + r).
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h) {
        uint4 bv[5];
        uint32_t sbw[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
          bv[i] = lds_128(bf_s + uint32_t(kDownPageGroups * h + i) * uint32_t(n) * 64u);
          sbw[i] =
              lds_u32(smem_u32(smem + kShSclOff) +
                      (uint32_t(kDownPageGroups * h + g0 + i) * kRouterBlock + uint32_t(k0)) * 2u +
                      uint32_t(lane & 3) * 4u);
        }
#pragma unroll
        for (int i = 0; i < 5; ++i) {
          float d[4];
          hmma_bf16_z(d, aw[h][i].lo, bv[i].x, bv[i].y);
          hmma_bf16_c(d, aw[h][i].hi, bv[i].z, bv[i].w);
          const uint32_t scale = sc[h][i];
          const float sa_lo = __uint_as_float(scale << 16),
                      sa_hi = __uint_as_float(scale & 0xffff0000u);
          const float sb_lo = __uint_as_float(sbw[i] << 16),
                      sb_hi = __uint_as_float(sbw[i] & 0xffff0000u);
          scaled_accumulate_row(run[0], run[1], d[0], d[1], sa_lo, sb_lo, sb_hi);
          scaled_accumulate_row(run[2], run[3], d[2], d[3], sa_hi, sb_lo, sb_hi);
        }
      }
    } else {
      uint32_t b0[kDownKPages][5], b1[kDownKPages][5], sb[kDownKPages][5];
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h)
#pragma unroll
        for (int i = 0; i < 5; ++i) {
          const int g = kDownPageGroups * h + g0 + i;
          act_frag(smem_u32(smem + kShQOff + k0 * kDownActStride), kDownActStride,
                   uint32_t(g) * 32u, lane, b0[h][i], b1[h][i]);
          sb[h][i] =
              lds_u32(smem_u32(smem + kShSclOff) +
                      (uint32_t(g) * kRouterBlock + uint32_t(k0)) * 2u + uint32_t(lane & 3) * 4u);
        }
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h)
        shdown_page_mma(aw[h], sc[h], b0[h], b1[h], sb[h], run);
    }
    const int tok0 = 2 * (lane & 3), row0 = tile * 16 + (lane >> 2);
    float *dst = fold + (warp & 1) * kSharedDownHalfFloats + tok0 * kSharedDownFoldStride + row0;
    dst[0] = run[0];
    dst[kSharedDownFoldStride] = run[1];
    dst[8] = run[2];
    dst[kSharedDownFoldStride + 8] = run[3];
    if (k0 == 0) {
      consumer_sync();
      // The two half pages' slots return after the first token tile: the page reads of every warp
      // (its A fragments and scale words, shdown_page_frags, kept in registers for the unit)
      // precede the barrier above, so the producer streams the next unit's pages while the
      // remaining token tiles run.
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h) {
        const uint32_t slot = (item0 + uint32_t(h)) % uint32_t(kSl);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_bar_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_bar_s + slot * 8u);
      }
    } else {
      // A later token tile's fold rows (row tile `tile`, both K halves) are written
      // and read only by the tile's warp pair (warps 2 tile, 2 tile + 1): its 64 threads sync on
      // their own named barrier instead of the CTA barrier.
      named_sync(kDnPairBarId0 + tile, 64);
    }
    // The pair's 64 threads store the tile's rows (16 rows x 8 tokens: two values each) in the
    // fixed order ((0 + p0) + p1).
#pragma unroll
    for (int i = tid & 63; i < kTokTile * 16; i += 64) {
      const int k = i >> 4, r = tile * 16 + (i & 15);
      if (k0 + k < n) {
        const float p0 = fold[k * kSharedDownFoldStride + r];
        const float p1 = fold[kSharedDownHalfFloats + k * kSharedDownFoldStride + r];
        reinterpret_cast<float *>(arena +
                                  arena::sh_partial_off(t0 + k0 + k))[page * kDownRowsPerPage + r] =
            __fadd_rn(__fadd_rn(0.f, p0), p1);
      }
    }
    // No closing barrier: the next token tile folds into the other bank; bank b is rewritten two
    // tiles later by the same warp pair, behind that pair's barrier of the next tile, which both
    // its warps reach after their reads of bank b. The unit's sh_partial stores are ordered before
    // the block word's release by the caller's barrier.
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // slot reads before async refills
  cons.item += uint32_t(kDownKPages);
}

// ---- Shared expert GU on token groups: page stagings and token-scale tables ---------------------
// Shared memory of the shared GU units: the big region holds two page stagings (a token group's
// rows of one K1792 range at a bank-spreading pitch); the ring region's tail past the 4-slot ring
// the group's raw UE8M0 token scales [16][224] and its gate / up sums [16][32].
constexpr uint32_t kRgStgPitch = uint32_t(kGuPageK) + 16u;                     // 1808
constexpr uint32_t kRgStgBytes = uint32_t(kRgUnitTok) * kRgStgPitch;           // 28928
constexpr uint32_t kRgSclOff = moe::kRingOff + m3moe::kRingBytes;              // [16][kG] UE8M0
constexpr uint32_t kRgGuOff = kRgSclOff + uint32_t(kRgUnitTok) * uint32_t(kG); // [16][32] f32
static_assert(2u * kRgStgBytes <= moe::kBigBytes && (kRgStgPitch / 4u) % 32u == 4u &&
                  kRgStgPitch % 16u == 0u && kRgStgBytes % 16u == 0u,
              "two page stagings fit the big region, 16-B rows, bank-spread token rows");
static_assert(kRgGuOff + uint32_t(kRgUnitTok) * 32u * 4u <= moe::kRingOff + kRingRegionBytes &&
                  kRgSclOff % 16u == 0u && uint32_t(kG) % 16u == 0u,
              "the raw token scales and the gate / up sums fit the ring region's tail");
// Warp w's FP32 token scales [page 4][group 7][token 16] at kRgTsOff + 1,792 w (the
// 4-slot ring geometry's tail; written and read with generic accesses only), converted behind the
// page-0 staging wait of a shared token group: bitwise the values of a per-page conversion (+0 for
// k >= n). Async-proxy writers of the region: the five-slot ring ends at kRingOff + 5 kRBytes =
// + 115,200, below kRgTsOff = kRingOff + 123,904 (static_assert below), a one-group unit's raw
// scales take kRgSclOff rows 0 .. 15, and a two-group unit's second group writes the raw-scale rows
// kRgUnitTok .. (see below, fenced there). The early shared GU units' table writers / readers
// fence
// (fence.proxy.async.shared::cta) before the consumer barrier that ends each page, and TABLE closes
// with that fence + the table barrier.
constexpr uint32_t kRgTsOff = kRgGuOff + uint32_t(kRgUnitTok) * 32u * 4u;
constexpr int kRgTsWarpFloats = kGuPages * 7 * kRgUnitTok; // 448
static_assert(kRgTsOff + uint32_t(kConsumerWarps * kRgTsWarpFloats) * 4u <=
                      moe::kRingOff + kRingRegionBytes &&
                  kRgTsOff % 16u == 0u && kGuPageGroups == 7 * kConsumerWarps,
              "the warps' FP32 token scales fit the ring region's tail");
static_assert(uint32_t(kRSlots) * kRBytes <= kRgTsOff - moe::kRingOff &&
                  kRgSclOff + uint32_t(kRgUnitTok) * uint32_t(kG) <= kRgTsOff,
              "the NVFP4 ring and a shared GU group's raw scales end below the FP32 token tables");
__device__ __forceinline__ void ts_convert_warp(uint8_t *smem, int n, int warp, int lane) {
  const uint8_t *scl = smem + kRgSclOff;
  float *ts = reinterpret_cast<float *>(smem + kRgTsOff) + warp * kRgTsWarpFloats;
  uint32_t e[kRgTsWarpFloats / 32];
#pragma unroll
  for (int r = 0; r < kRgTsWarpFloats / 32; ++r) {
    const int v = lane + 32 * r, k = v & (kRgUnitTok - 1), pi = v / kRgUnitTok;
    const int p = pi / 7, ga = p * kGuPageGroups + warp * 7 + (pi - 7 * p);
    e[r] = k < n ? uint32_t(scl[k * kG + ga]) : 256u;
  }
#pragma unroll
  for (int r = 0; r < kRgTsWarpFloats / 32; ++r)
    ts[lane + 32 * r] = __uint_as_float(e[r] < 256u ? ue8m0_byte_to_bf16_bits(e[r]) << 16 : 0u);
  __syncwarp();
}
// The tables of a shared GU unit of more than kRgUnitTok tokens (two token groups,
// shgu_unit_consumer). Its raw UE8M0 token scales take rows 0 .. 2 kRgUnitTok - 1 of kRgSclOff
// (group s at row kRgUnitTok s); warp w's FP32 token scales of ONE (page, group) pass at kRgTs2Off
// + 448 w ([group 7][token 16], converted per pass by ts_convert_slice: per-unit tables of both
// groups do not fit the ring tail). Raw-scale rows kRgUnitTok .. (bulk copies, async proxy) overlap
// the one-group unit's gate / up sums and FP32 table at kRgGuOff / kRgTsOff (generic accesses):
// such a unit opens with fence.proxy.async.shared::cta and the consumer barrier ahead of its first
// staging copies.
constexpr uint32_t kRgTs2Off = kRgSclOff + uint32_t(2 * kRgUnitTok) * uint32_t(kG);
constexpr int kRgTs2WarpFloats = 7 * kRgUnitTok; // 112
// Warp w's FP32 scales of page p's groups 7 w + i for the token group's tokens k < n (raw rows srow
// + k; +0 for k >= n), at [i][k] of its pass table: the values ts_convert_warp forms for (p, i, k).
__device__ __forceinline__ void ts_convert_slice(uint8_t *smem, int srow, int n, int p, int warp,
                                                 int lane) {
  const uint8_t *scl = smem + kRgSclOff + uint32_t(srow) * uint32_t(kG);
  float *ts = reinterpret_cast<float *>(smem + kRgTs2Off) + warp * kRgTs2WarpFloats;
  constexpr int kR = (kRgTs2WarpFloats + 31) / 32;
  uint32_t e[kR];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const int v = lane + 32 * r, k = v & (kRgUnitTok - 1), i = v / kRgUnitTok;
    e[r] = (v < kRgTs2WarpFloats && k < n)
               ? uint32_t(scl[k * kG + p * kGuPageGroups + warp * 7 + i])
               : 256u;
  }
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const int v = lane + 32 * r;
    if (v < kRgTs2WarpFloats)
      ts[v] = __uint_as_float(e[r] < 256u ? ue8m0_byte_to_bf16_bits(e[r]) << 16 : 0u);
  }
  __syncwarp();
}
static_assert(kGuPages * kGuPageK == kH && kGuPageGroups == 7 * kConsumerWarps &&
                  m3moe::arena::kXqScalesTok == size_t(kG) &&
                  size_t(kActStride) == arena::kXqPitch && uint32_t(kGuPageK) % 16u == 0u,
              "page p of a token's pitched xq row is bytes kGuPageK p .. of the row");
static_assert(kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u ==
                      kShQOff + uint32_t(arena::kDnQmxBytes) &&
                  uint32_t(moe::kDownActStride) == uint32_t(kMoeActQRowStride),
              "a block's Qmx image is the staging rows and scale words, contiguous");
static_assert(kTabMaxCntWord >= 16 + 4 && kTabMaxCntWord < 32,
              "past build_table's packed warp totals [4] and its four warp maxima [16..19]");
static_assert(
    m3batch::seg::ThisRange::kNMax <= kRouterBlock &&
        m3batch::seg::ThisRange::kNMax <= 2 * kRgUnitTok,
    "the segment's tokens are one router block; a shared GU unit holds at most two token groups "
    "of kRgUnitTok tokens");
// A token fragment's e4m3 words widened to f16x2 once (the low and the high 16-bit halves of b0 /
// b1, the operands of the expansion's two HMMAs), shared by the unit's two tiles.
struct BWide {
  uint32_t l0, l1, h0, h1;
};
__device__ __forceinline__ void widen_b(BWide &w, uint32_t b0, uint32_t b1) {
  w.l0 = f16x2_of_e4m3x2(b0, 0);
  w.l1 = f16x2_of_e4m3x2(b1, 0);
  w.h0 = f16x2_of_e4m3x2(b0, 1);
  w.h1 = f16x2_of_e4m3x2(b1, 1);
}
// qmma_zero_w on a pre-widened B: the same two HMMAs (low halves from zero, high halves chained);
// like qmma_zero_w it does not add the zero accumulator last.
__device__ __forceinline__ void qmma_zero_ww(float (&d)[4], const AWide &a, const BWide &b) {
  const float z = 0.f;
  float c0, c1, c2, c3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
               : "r"(a.lo[0]), "r"(a.lo[1]), "r"(a.lo[2]), "r"(a.lo[3]), "r"(b.l0), "r"(b.l1),
                 "f"(z));
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a.hi[0]), "r"(a.hi[1]), "r"(a.hi[2]), "r"(a.hi[3]), "r"(b.h0), "r"(b.h1));
  // No zero-accumulator FADD (see qmma_zero_w).
  d[0] = c0;
  d[1] = c1;
  d[2] = c2;
  d[3] = c3;
}
// A token group's staging copies are issued by lanes 0 / 1 of the consumer warps (token 2 w + l on
// lane l of warp w), so no warp issues more than two copies per page (one warp issuing all of them
// would stall behind the bulk-copy issue while the others wait at the page barrier).
static_assert(2 * kConsumerWarps >= kRgUnitTok,
              "lanes 0 / 1 of the consumer warps cover a unit's tokens");
// Shared expert GU unit (16-row tile `tile`, 64-token block blk), page-major over token groups of
// at most kRgUnitTok tokens: the tile's four pages are resident for the unit (ring items item0 .. +
// 3, returned after the last group); per group, page p's K range of the group's token rows is
// staged (sh_stage_issue, the routed GU units' double-buffered staging and barriers) and every warp
// runs its seven groups 7 w + i of page p with the A fragments widened ONCE per group (AWide) and
// each token tile's B fragment widened once (BWide): the same products (qmma_zero_ww: qmma_zero's
// values up to the sign of an exact zero; a_s bitwise), scales (gu_page<true>'s
// panel: the row pair's UE8M0 bytes at + 16 g of the page's panel; the tokens' UE8M0 bytes via the
// warp's FP32 table) and per-element order (pages 0..3, groups i = 0..6) as a per-token-tile page
// loop, so a_s is the same. The warp partials [8][16 tokens][20] are folded in warp order into the
// gate / up sums of the token's eight channels, rounded to BF16 and activated into the a_s rows.
__device__ __forceinline__ void shgu_page2(uint32_t page_s, uint32_t stg_s, uint32_t ts_s, int p,
                                           int tu, int warp, int lane, float (&run)[2][4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  const int q2 = 2 * (lane & 3);
  // One register batch of the warp's seven groups (in group order).
#pragma unroll
  for (int bt = 0; bt < 2; ++bt) {
    constexpr int kB = 7;
    const int i0 = bt * kB, ni = bt == 0 ? kB : 7 - kB;
    AWide aw[kB];
    float sal[kB], sah[kB];
#pragma unroll
    for (int ii = 0; ii < kB; ++ii)
      if (ii < ni) {
        const int g = warp * 7 + i0 + ii;
        widen_a(aw[ii], lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u));
        const uint32_t scale = ue8m0_pair_to_bf16x2(
            lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u));
        sal[ii] = __uint_as_float(scale << 16);
        sah[ii] = __uint_as_float(scale & 0xffff0000u);
      }
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      if (tt < tu) {
        const int k0 = tt * kTokTile + q2; // the lane's two token columns (whole token tiles)
        const uint32_t brow =
            stg_s + uint32_t(tt * kTokTile + (lane >> 2)) * kRgStgPitch + uint32_t(lane & 3) * 8u;
#pragma unroll
        for (int ii = 0; ii < kB; ++ii)
          if (ii < ni) {
            const int g = warp * 7 + i0 + ii;
            const uint2 bb = lds_64(brow + uint32_t(g) * 32u);
            BWide bw;
            widen_b(bw, bb.x, bb.y);
            // The group's token scales from the warp's FP32 table.
            const uint2 sbw = lds_64(ts_s + uint32_t((p * 7 + i0 + ii) * kRgUnitTok + k0) * 4u);
            const float sbl = __uint_as_float(sbw.x), sbh = __uint_as_float(sbw.y);
            float d[4];
            qmma_zero_ww(d, aw[ii], bw);
            scaled_accumulate_row(run[tt][0], run[tt][1], d[0], d[1], sal[ii], sbl, sbh);
            scaled_accumulate_row(run[tt][2], run[tt][3], d[2], d[3], sah[ii], sbl, sbh);
          }
      }
    }
  }
}
// Stage page p of the n consecutive tokens tok0 .. tok0 + n - 1 (n <= kRgUnitTok): token k's xq
// bytes kGuPageK p .. + kGuPageK - 1 (its pitched row, written by NORM) into staging buffer buf
// (default p & 1) at + k kRgStgPitch, and with page 0 its 224 raw scale bytes into kRgSclOff +
// (srow + k) kG (srow: the tokens' first raw-scale row, kRgUnitTok for a unit's second token
// group); one transaction phase of the buffer's barrier. Called by every consumer thread: tid 0
// arms the barrier (arrive.expect_tx of the phase's bytes; the phase completes only with that
// arrival, and copies landing before it leave the tx-count transiently negative, which the
// mbarrier admits), lane l < 2 of warp w copies token 2 w + l (k < n); each issuing lane acquired
// NORM's rows itself ahead of the CTA's first shared GU unit.
__device__ __forceinline__ void sh_stage_issue(uint8_t *arena, uint8_t *smem, int tok0, int n,
                                               int p, uint32_t bar_s, int tid, int lane, int warp,
                                               int buf = -1, int srow = 0) {
  if (tid == 0)
    mbar_arrive_expect_tx(bar_s, uint32_t(n) * (uint32_t(kGuPageK) + (p == 0 ? uint32_t(kG) : 0u)));
  const int k = 2 * warp + lane;
  if (lane < 2 && k < n) {
    const int tok = tok0 + k;
    const uint32_t b = buf < 0 ? uint32_t(p & 1) : uint32_t(buf);
    bulk_g2s(smem_u32(smem + kBigOff + b * kRgStgBytes + uint32_t(k) * kRgStgPitch),
             arena + arena::xq_pitched_off(tok) + size_t(p) * kGuPageK, uint32_t(kGuPageK), bar_s);
    if (p == 0)
      bulk_g2s(smem_u32(smem + kRgSclOff + uint32_t(srow + k) * uint32_t(kG)),
               arena + m3moe::arena::kXqScales + size_t(tok) * m3moe::arena::kXqScalesTok,
               uint32_t(kG), bar_s);
  }
}
// A shared GU unit of more than kRgUnitTok tokens widens page p's A fragments ONCE
// (shgu_widen7) for its two token groups' passes (shgu_pass: shgu_page2's token-tile loop): a_s
// bitwise.
__device__ __forceinline__ void shgu_widen7(uint32_t page_s, int warp, int lane, AWide (&aw)[7],
                                            float (&sal)[7], float (&sah)[7]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    const int g = warp * 7 + i;
    widen_a(aw[i], lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u));
    const uint32_t scale = ue8m0_pair_to_bf16x2(
        lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u));
    sal[i] = __uint_as_float(scale << 16);
    sah[i] = __uint_as_float(scale & 0xffff0000u);
  }
}
template <int kTu>
__device__ __forceinline__ void shgu_pass(const AWide (&aw)[7], const float (&sal)[7],
                                          const float (&sah)[7], uint32_t stg_s, uint32_t ts_s,
                                          int warp, int lane, float (&run)[2][4]) {
  const int q2 = 2 * (lane & 3);
#pragma unroll
  for (int tt = 0; tt < kTu; ++tt) {
    const int k0 = tt * kTokTile + q2;
    const uint32_t brow =
        stg_s + uint32_t(tt * kTokTile + (lane >> 2)) * kRgStgPitch + uint32_t(lane & 3) * 8u;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const uint2 bb = lds_64(brow + uint32_t(warp * 7 + i) * 32u);
      BWide bw;
      widen_b(bw, bb.x, bb.y);
      const uint2 sbw = lds_64(ts_s + uint32_t(i * kRgUnitTok + k0) * 4u);
      const float sbl = __uint_as_float(sbw.x), sbh = __uint_as_float(sbw.y);
      float d[4];
      qmma_zero_ww(d, aw[i], bw);
      scaled_accumulate_row(run[tt][0], run[tt][1], d[0], d[1], sal[i], sbl, sbh);
      scaled_accumulate_row(run[tt][2], run[tt][3], d[2], d[3], sah[i], sbl, sbh);
    }
  }
}
constexpr int kShFoldPitch = 16 + 4; // floats per (warp, token) of the shared GU fold
static_assert(uint32_t(kConsumerWarps) * kRgUnitTok * kShFoldPitch * 4u <= moe::kFoldBytes,
              "the shared GU group's warp partials fit the fold region");
__device__ __forceinline__ void shgu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                   int tile, int blk, uint8_t *smem, int tid,
                                                   int lane, int warp, uint32_t mma_bar_s,
                                                   uint32_t sfa_bar_s, uint32_t stg_bar_s) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, t1 = min(t0 + kRouterBlock, a.tokens);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  static_assert(kRouterBlock % kRgUnitTok == 0 && kTokCap % kTokTile == 0,
                "token groups of whole token tiles");
  // Every thread's earlier generic accesses of the big region and the ring tail (a router job's
  // staged rows, ROUTE / TABLE scratch, a previous unit's reads) precede the staging copies below.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  // A token group's epilogue (fold in warp order, BF16 gate / up, SwiGLU, a_s rows).
  const auto epilogue = [&](int g0, int n, int tu, const float (&run)[2][4]) {
    {
      const int g8 = lane >> 2, t2 = 2 * (lane & 3);
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
        if (tt < tu) {
          float *w = fold + (warp * kRgUnitTok + tt * kTokTile + t2) * kShFoldPitch + g8;
          w[0] = run[tt][0];
          w[kShFoldPitch] = run[tt][1];
          w[8] = run[tt][2];
          w[kShFoldPitch + 8] = run[tt][3];
        }
    }
    consumer_sync();
    if (tid < n * 8) {
      const int tok = tid / 8, ch = tid % 8;
      float gate = 0.f, up = 0.f;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int off = (w * kRgUnitTok + tok) * kShFoldPitch + ch;
        gate = __fadd_rn(gate, fold[off]);
        up = __fadd_rn(up, fold[off + 8]);
      }
      gate = round_bf16(gate);
      up = round_bf16(up);
      const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
      const float t_u = __fadd_rn(u, 1.0f);
      const float act = __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
      reinterpret_cast<uint16_t *>(
          arena + m3moe::arena::kAct)[size_t(g0 + tok) * kSharedF + tile * 8 + ch] =
          f32_to_bf16_bits(act);
    }
    consumer_sync(); // fold readers / a_s stores before the next group's partials (tid 0 publishes)
  };
  if (t1 - t0 > kRgUnitTok) {
    // Two token groups: buffer s = group s's page p (pass (p, s) waits parity p & 1), group 1's
    // raw scales at rows kRgUnitTok .. (behind the opening fence + barrier), pass tables kRgTs2Off;
    // group s's page p + 1 staged behind pass (p, s)'s barrier, page p's slot returned behind
    // (p, 1)'s.
    const int g1 = t0 + kRgUnitTok, n1 = t1 - g1, tu1 = (n1 + kTokTile - 1) / kTokTile;
    sh_stage_issue(arena, smem, t0, kRgUnitTok, 0, stg_bar_s, tid, lane, warp, 0, 0);
    sh_stage_issue(arena, smem, g1, n1, 0, stg_bar_s + 8u, tid, lane, warp, 1, kRgUnitTok);
    const uint32_t ts2_s = smem_u32(smem + kRgTs2Off) + uint32_t(warp * kRgTs2WarpFloats) * 4u;
    float run0[2][4], run1[2][4];
#pragma unroll
    for (int tt = 0; tt < 2; ++tt)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        run0[tt][r] = 0.f;
        run1[tt][r] = 0.f;
      }
#pragma unroll 1
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t item = item0 + uint32_t(p), slot = item % uint32_t(kRingSlots);
      mbar_wait(cons.ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
      AWide aw[7];
      float sal[7], sah[7];
      shgu_widen7(cons.ring.ring_s + slot * kRingSlotBytes, warp, lane, aw, sal, sah);
      mbar_wait(stg_bar_s, uint32_t(p) & 1u);
      ts_convert_slice(smem, 0, kRgUnitTok, p, warp, lane);
      shgu_pass<2>(aw, sal, sah, smem_u32(smem + kBigOff), ts2_s, warp, lane, run0);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      consumer_sync();
      if (p + 1 < kGuPages)
        sh_stage_issue(arena, smem, t0, kRgUnitTok, p + 1, stg_bar_s, tid, lane, warp, 0, 0);
      mbar_wait(stg_bar_s + 8u, uint32_t(p) & 1u);
      ts_convert_slice(smem, kRgUnitTok, n1, p, warp, lane);
      if (tu1 > 1)
        shgu_pass<2>(aw, sal, sah, smem_u32(smem + kBigOff + kRgStgBytes), ts2_s, warp, lane, run1);
      else
        shgu_pass<1>(aw, sal, sah, smem_u32(smem + kBigOff + kRgStgBytes), ts2_s, warp, lane, run1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      consumer_sync();
      if (warp >= 4 && lane == 0)
        mbar_arrive(sfa_bar_s + slot * 8u);
      if (tid == 0)
        mbar_arrive(mma_bar_s + slot * 8u);
      if (p + 1 < kGuPages)
        sh_stage_issue(arena, smem, g1, n1, p + 1, stg_bar_s + 8u, tid, lane, warp, 1, kRgUnitTok);
    }
    epilogue(t0, kRgUnitTok, 2, run0);
    epilogue(g1, n1, tu1, run1);
    cons.item += uint32_t(kGuPages);
    return;
  }
  bool first = true;
#pragma unroll 1
  for (int g0 = t0; g0 < t1; g0 += kRgUnitTok) {
    const int n = min(kRgUnitTok, t1 - g0), tu = (n + kTokTile - 1) / kTokTile;
    sh_stage_issue(arena, smem, g0, n, 0, stg_bar_s, tid, lane, warp);
    sh_stage_issue(arena, smem, g0, n, 1, stg_bar_s + 8u, tid, lane, warp);
    float run[2][4];
#pragma unroll
    for (int tt = 0; tt < 2; ++tt)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        run[tt][r] = 0.f;
    const bool last_group = g0 + kRgUnitTok >= t1;
#pragma unroll 1
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t item = item0 + uint32_t(p);
      if (first) // the page landed (the four pages stay resident for the unit)
        mbar_wait(cons.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
                  (item / uint32_t(kRingSlots)) & 1u);
      mbar_wait(stg_bar_s + 8u * uint32_t(p & 1), uint32_t(p >> 1) & 1u);
      if (p == 0) // the group's raw token scales landed with page 0
        ts_convert_warp(smem, n, warp, lane);
      // The token-tile count as a constant per inlined copy.
      if (tu > 1)
        shgu_page2(cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes,
                   smem_u32(smem + kBigOff + uint32_t(p & 1) * kRgStgBytes),
                   smem_u32(smem + kRgTsOff) + uint32_t(warp * kRgTsWarpFloats) * 4u, p, 2, warp,
                   lane, run);
      else
        shgu_page2(cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes,
                   smem_u32(smem + kBigOff + uint32_t(p & 1) * kRgStgBytes),
                   smem_u32(smem + kRgTsOff) + uint32_t(warp * kRgTsWarpFloats) * 4u, p, 1, warp,
                   lane, run);
      // The page's staging buffer (and, in the last group, its ring slot) is read: fenced for the
      // async-proxy refills, then the barrier; the buffer takes page p + 2.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      consumer_sync();
      if (last_group) {
        // The unit's last group returns page p's slot right behind its barrier (every warp's reads
        // of the page are done and fenced), not all four after the group, so the producer's next
        // copies into it (a second early unit's pages, L2 hits behind the claim's L2 request) land
        // while this group's later pages and epilogue run.
        const uint32_t slot = item % uint32_t(kRingSlots);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_bar_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_bar_s + slot * 8u);
      }
      if (p + 2 < kGuPages)
        sh_stage_issue(arena, smem, g0, n, p + 2, stg_bar_s + 8u * uint32_t(p & 1), tid, lane,
                       warp);
    }
    first = false;
    epilogue(g0, n, tu, run);
  }
  cons.item += uint32_t(kGuPages);
}

// The CTA's OWNER ticket, claimed by the release warp's lane 0 (NVFP4): own[0] (count 1) = tid 0's
// FIN poll done (or no FIN task), own[1] (count 1) = the claim's value stored in gb_own_pre; one
// phase each per call.
__shared__ __align__(8) uint64_t gb_own_bar[2];
__shared__ uint32_t gb_own_pre;
// ---- FIN task: token t, owner slices o0 .. o1 - 1 -> this rank's pre-merged RS records ----------
// m[r] = (((p0 w0 + p1 w1) + p2 w2) + p3 w3) + sh (FP32, the selections in order, the shared
// expert last; sh = +0 in a layer without a shared expert) for the rows of the token, as
// kRsRecPerSlice records of three values per owner slice o into owner o's inbox1 slot of this rank.
// Waits the token's down_pieces Down pieces and, with a shared expert, only the shared Down units
// of its block whose pages lie in the task's owner slices o0 .. o1 - 1 (14 per slice: those slices'
// 4-bit fields of the block's slice word, sh_slice_word; both words polled together). The rows are
// read in warp windows of 32 records (96 rows of one slice): lane l loads rows 96 v + l + 32 k (k <
// 3) of the four selections' partials and the shared partial (ld.global.cg, every load instruction
// one contiguous 128-B line), computes each row's m with the chain above, and lane q assembles
// record q of the window (rows 3 q .. 3 q + 2: row 3 q + i is value (3 q + i) >> 5 of lane (3 q +
// i) & 31) with shuffles; rows past the slice end are 0, records past kRsRecPerSlice are not
// stored.
constexpr int kFinWinRecs = 32;              // records per warp window
constexpr int kFinWinRows = 3 * kFinWinRecs; // 96 rows
constexpr int kFinSliceWins =
    (kRsRecPerSlice + kFinWinRecs - 1) / kFinWinRecs; // 10 windows per owner slice
constexpr int kFinWinBatch = 5; // windows' loads in flight per warp (75 values per lane)
static_assert(kFinSliceWins * kFinWinRows >= kOwnerRows && kRsRecPerSlice * 3 >= kOwnerRows &&
                  (kRsRecPerSlice - 1) * 3 < kOwnerRows,
              "a slice's windows cover its rows; its last record holds its last rows");
// kNs: the task's slice count o1 - o0 when known at the call site (1 or 2: every N of this
// segment's range, see the FIN loop), 0: read from o0 / o1. A compile-time count fixes the window
// count, so the batch loads of windows past the task's last one are dropped at compile time instead
// of being predicated at run time (same loads, arithmetic, records and discards). A two-slice FIN
// task runs as two halves (named barriers 12 / 13, free in the FIN phase: 1 consumer, 2 producer, 3
// NORM, 5 / 6 GU fold / epilogue, 7 Down opening, 8..11 Down warp pairs).
constexpr int kFinHalfWarps = kConsumerWarps / 2;
constexpr int kFinHalfThreads = kFinHalfWarps * 32;
constexpr int kFinHalfBarId0 = 12;
static_assert(kFinHalfThreads == 128 && (kFinHalfThreads & (kFinHalfThreads - 1)) == 0,
              "two power-of-two halves of the consumer warps");
__shared__ uint32_t gb_fin_polls; // the halves of the CTA's two-slice FIN task whose poll completed
template <int kNs>
__device__ __forceinline__ void fin_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int o0, int o1, int tid, uint32_t down_pieces,
                                          bool shared, bool owner_early) {
  // The token's route weights (two epoch-tagged route records, written by ROUTE long before; data
  // and tag in one 16-B record, the tag checked below against this call's epoch) are loaded by
  // every thread before the piece wait, so their round trip overlaps it instead of following the
  // barrier; the partial loads still follow the acquire.
  const uint8_t *rr = arena + arena::route_off(t);
  uint64_t lo0, hi0, lo1, hi1;
  ld_rec_gpu(rr, lo0, hi0); // this GPU's route records (ROUTE's gpu-scope stores)
  ld_rec_gpu(rr + 16, lo1, hi1);
  if constexpr (kNs == 2) {
    // A task of two owner slices (N = 32: n P <= kGrid allows four parts per token; N =
    // 24: some tasks) runs as two independent halves of the CTA: warps 0..3 take slice o0, warps
    // 4..7 slice o0 + 1. Each half's first thread polls the token's routed pieces and its own
    // slice's shared-unit field (one fence.acquire.gpu behind those relaxed loads), the half passes
    // its own named barrier (kFinHalfBarId0 + h, 128 threads) and runs its slice's ten windows on
    // its four warps, so a slice's records leave as soon as that slice is complete (as with one
    // slice per task at N = 16). Same loads, arithmetic, records and discards per slice (bitwise).
    // The later of the two polls is the CTA's last access of the per-call counter lines: that
    // poller arrives own[0], counted through gb_fin_polls.
    const int warp = tid >> 5, lane = tid & 31;
    const int h = warp >> 2, wv = warp & 3, htid = tid & (kFinHalfThreads - 1);
    const int o = o0 + h;
    if (htid == 0) {
      for (;;) {
        const uint32_t d = ld_relaxed_gpu(down_tok_word(arena, t));
        const uint32_t sh = ld_relaxed_gpu(sh_slice_word(arena, t / kRouterBlock));
        bool ok = static_cast<int32_t>(d - down_pieces) >= 0;
        if (shared)
          ok = ok && ((sh >> (4 * o)) & 0xfu) >= uint32_t(kDownPagesPerSlice);
        if (ok)
          break;
        ; // one polling thread per half: spin on the relaxed loads
      }
      fence_acquire_gpu();
      if (owner_early) {
        __threadfence_block();
        if (atomicAdd(&gb_fin_polls, 1u) == 1u) {
          gb_fin_polls = 0u; // both halves counted (one FIN task per CTA per call)
          __threadfence_block();
          mbar_arrive(smem_u32(&gb_own_bar[0]));
        }
      }
    }
    named_sync(kFinHalfBarId0 + h, kFinHalfThreads);
    float w[4];
    {
      while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
        __nanosleep(32);
        ld_rec_gpu(rr, lo0, hi0);
        ld_rec_gpu(rr + 16, lo1, hi1);
      }
      w[0] = __uint_as_float(uint32_t(hi0));
      w[1] = __uint_as_float(uint32_t(lo1));
      w[2] = __uint_as_float(uint32_t(lo1 >> 32));
      w[3] = __uint_as_float(uint32_t(hi1));
    }
    const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
    const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
    constexpr int wins = kFinSliceWins;
#pragma unroll 1
    for (int v0 = wv; v0 < wins; v0 += kFinWinBatch * kFinHalfWarps) {
      float pv[kFinWinBatch][3][5];
#pragma unroll
      for (int b = 0; b < kFinWinBatch; ++b) {
        const int v = v0 + b * kFinHalfWarps;
        const int rbase = v * kFinWinRows;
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
      for (int b = 0; b < kFinWinBatch; ++b) {
        const int win = v0 + b * kFinHalfWarps;
        if (win >= wins) // warp-uniform
          break;
        const int rbase = win * kFinWinRows;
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
    named_sync(kFinHalfBarId0 + h, kFinHalfThreads);
    // Slice o's rows of the token's four Down partials and its shared partial are dead (this half's
    // loads returned before the barrier above; see the one-slice path below).
    constexpr int kSliceLines = kOwnerRows * 4 / 128;
    const int parts = shared ? kTopExperts + 1 : kTopExperts;
    for (int i = htid; i < parts * kSliceLines; i += kFinHalfThreads) {
      const int part = i / kSliceLines, l = i - part * kSliceLines;
      const uint8_t *base = part < kTopExperts ? reinterpret_cast<const uint8_t *>(p + part * kH)
                                               : reinterpret_cast<const uint8_t *>(sh);
      l2_discard(base + size_t(o) * (kOwnerRows * 4) + size_t(l) * 128u);
    }
    // Every thread's read of the FIN ticket (gb_word) and of the task's smem precedes tid 0's next
    // write of gb_word (the OWNER loop).
    consumer_sync();
  } else {
    if (tid == 0) {
      for (;;) {
        const uint32_t d = ld_relaxed_gpu(down_tok_word(arena, t));
        const uint32_t sh = ld_relaxed_gpu(sh_slice_word(arena, t / kRouterBlock));
        // The token's routed pieces (all of them) and, of the block's shared Down units, only those
        // of this task's slices o0 .. o1 - 1 (their 4-bit fields at 14).
        bool ok = static_cast<int32_t>(d - down_pieces) >= 0;
        if (shared)
          for (int o = o0; o < o1; ++o)
            ok = ok && ((sh >> (4 * o)) & 0xfu) >= uint32_t(kDownPagesPerSlice);
        if (ok)
          break;
        ; // one polling thread: spin on the relaxed load, no back-off
      }
      fence_acquire_gpu();
      // The poll that observed every piece / slice release this task waits for was the CTA's last
      // access of the per-call counter lines: hand over to the release warp, which claims the
      // CTA's OWNER ticket while this task runs (mbarrier arrive: release at CTA scope).
      if (owner_early)
        mbar_arrive(smem_u32(&gb_own_bar[0]));
    }
    consumer_sync();
    // The route weights (the records loaded above; re-polled only if a tag is not this call's
    // epoch).
    float w[4];
    {
      while (uint32_t(hi0 >> 32) != epoch || uint32_t(hi1 >> 32) != epoch) {
        __nanosleep(32);
        ld_rec_gpu(rr, lo0, hi0);
        ld_rec_gpu(rr + 16, lo1, hi1);
      }
      w[0] = __uint_as_float(uint32_t(hi0));
      w[1] = __uint_as_float(uint32_t(lo1));
      w[2] = __uint_as_float(uint32_t(lo1 >> 32));
      w[3] = __uint_as_float(uint32_t(hi1));
    }
    const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
    const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
    const int lane = tid & 31, warp = tid >> 5;
    const int ns = kNs > 0 ? kNs : o1 - o0;
    const int wins = ns * kFinSliceWins;
#pragma unroll 1
    for (int v0 = warp; v0 < wins; v0 += kFinWinBatch * kConsumerWarps) {
      float pv[kFinWinBatch][3][5];
#pragma unroll
      for (int b = 0; b < kFinWinBatch; ++b) {
        const int v = v0 + b * kConsumerWarps;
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
      for (int b = 0; b < kFinWinBatch; ++b) {
        const int v = v0 + b * kConsumerWarps;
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
    consumer_sync();
    // The rows of slices o0 .. o1 - 1 of the token's four Down partials and its shared partial are
    // dead: the owner ranges of a token's FIN tasks are disjoint, so this task is their only
    // reader, and every load above returned before the barrier (its value is in a stored record).
    // Slice o of a partial is 28 whole 128-B lines.
    constexpr int kSliceLines = kOwnerRows * 4 / 128;
    static_assert(kOwnerRows * 4 % 128 == 0 && kH * 4 % 128 == 0 && arena::kPartial % 128 == 0 &&
                      arena::kShPartial % 128 == 0 && arena::kShPartialTok % 128 == 0,
                  "partial slices are whole L2 lines");
    const int lines = ns * kSliceLines;
    const int parts = shared ? kTopExperts + 1 : kTopExperts;
    for (int i = tid; i < parts * lines; i += kConsumerThreads) {
      const int part = i / lines, l = i - part * lines;
      const uint8_t *base = part < kTopExperts ? reinterpret_cast<const uint8_t *>(p + part * kH)
                                               : reinterpret_cast<const uint8_t *>(sh);
      l2_discard(base + size_t(o0) * (kOwnerRows * 4) + size_t(l) * 128u);
    }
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
    // Re-poll at once (spin, as for ROUTE's re-poll of the router plane).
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
// INVARIANT (exit election with single claims): owner_tok and tail_tok touch no line of the call's
// counter set (no cnt() / claim / wait_count / count_release / *_word access): with one claim per
// CTA in the OWNER / TAIL loops the electee may reset the counter set while other CTAs still run
// these tasks. An edit that adds a counter access here must restore the failing-claim election
// (fail_total + kGrid - 1) for that loop. kNp: the task's page count pg1 - pg0 when known at the
// call site (7: two page ranges per token at every N of this segment's range, see the OWNER loop),
// 0: read from pg0 / pg1. A compile-time count fixes the row, record and publish-item counts (the
// publish items' peer / page split becomes a constant division and the per-thread predicates past
// the task's items fold away); same polls, sums, records, rows.
template <int kNp>
__device__ __forceinline__ void owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int pg0, int pg1, uint8_t *smem, int tid) {
  const int np = kNp > 0 ? kNp : pg1 - pg0;
  const int row0 = pg0 * kDownRowsPerPage, row1 = row0 + np * kDownRowsPerPage,
            nrows = np * kDownRowsPerPage;
  const int rec0 = row0 / 3, rec1 = (row1 - 1) / 3;
  uint16_t *hidden = reinterpret_cast<uint16_t *>(smem + kFoldOff);                 // [<= 896]
  uint32_t *signs = reinterpret_cast<uint32_t *>(smem + kFoldOff + kOwnerRows * 2); // [<= 28]
  constexpr size_t kSrcStride = arena::inbox1_off(0u, 1, 0, 0) - arena::inbox1_off(0u, 0, 0, 0);
  // The publish items of this thread: idx = tid + 256 k over the 8 peers x (pages x 9 records); the
  // own copy's header of each item's page, loaded ahead (its generation, flipped, is the page's
  // next one).
  const int per_peer = np * kMoeAgPacketRecPerPage;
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
  // The residual_out values of the thread's rows i = tid + 256 k (NORM's rows, acquired in TABLE by
  // build_table's kCntNormDone acquire, ahead of every later phase of the CTA), loaded before the
  // record polls so that they are in flight together.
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
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)),
                      rec, reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                      signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch,
                      ag_header_generation(own_lo[k]) ^ 1u);
    }
  }
  // The grid wait only here, behind the all-gather packets (their slots, this call's
  // bank of the MoE inboxes, are no buffer of the predecessor grid: the next layer's NORM on every
  // rank does not wait for the predecessor's tail, e.g. rank 0's index kernel), ahead of the first
  // store into hidden_states / output / aux (which may alias the predecessor's buffers: at layer 0
  // x may alias hidden_states). Every consumer thread runs it (owner_tok is CTA-uniform).
  fused_pred_wait();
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

// ---- TAIL task: token t, data records i0 .. i1 - 1 of the seven other owners' slices ---------
// Each thread takes up to four of the task's records (784 <= 4 x 256 per token) and polls them
// together: a record is complete when its page header carries the epoch and the record's bit 31
// equals the header's generation; then hidden / output / aux rows.
constexpr int kTailRecsPerOwner = kDownPagesPerSlice * kMoeAgRecPerPage; // 112
constexpr int kTailRecs = (kWorld - 1) * kTailRecsPerOwner;              // 784
constexpr int kTailBatch = (kTailRecs + kConsumerThreads - 1) / kConsumerThreads;
static_assert(kTailBatch == 4, "four TAIL records per thread");
// INVARIANT: no access of the call's counter set (see owner_tok; the exit election relies on it).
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
    // residual_out: NORM's rows (other CTAs' generic stores, released by kCntNormDone and acquired
    // in TABLE, ordered by the consumer barriers since): an L2-coherent load.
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
// The OWNER loop's page ranges per token, at most: two (seven of the slice's 14 pages per task; N =
// 16 / 24 / 32: 32 / 48 / 64 OWNER tasks). Few CTAs hold an OWNER task at the call's end, so most
// of them leave right behind their FIN task and the next
// layer's receive kernel (the chained attention / the index kernel) lands on more SMs while this
// grid's OWNER tasks still run (its entry, NORM tasks and PROJ ring prefill start there). The same
// polls, sums, packets and rows per page (owner_tok; a task's records and stores depend only on its
// pages); one claim per CTA (n P <= kGrid at every N of this segment). TAIL takes four.
constexpr int kOwnerPartsMax = 2;

// ---- kernel body ----------------------------------------------------------------------------
constexpr uint32_t kTaskEnd = 0xffffffffu;
// The GU -> DOWN hand-over on the task channel: the producer sends no kTaskEnd for the GU phase;
// its first Down task carries kDownFirst (a ticket < 2^30), which ends the consumers' GU loop and
// is carried into their Down loop as its first task (a kTaskEnd there ends both phases). The
// channel's two slots then hold the CTA's last GU unit and its first Down unit, so the Down unit's
// items are issued right behind the GU unit's (a kTaskEnd task of its own would make the first Down
// send wait for the consumers' release of the last GU unit, draining the ring at the hand-over).
constexpr uint32_t kDownFirst = 0x40000000u;

__shared__ Args gb_args; // MoeArgsMx + the step's N / B, assembled by thread 0 at entry
__shared__ uint32_t gb_epoch;
__shared__ uint32_t gb_epoch_b;
__shared__ __align__(8) uint64_t gb_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t gb_gsfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_bfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_sfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t gb_mma_bar[kRingSlots];
// The GU / DOWN ring (kRSlots slots of kRBytes): full, gsfull, bfull, sfa, mma.
// gsfull (count 1, one phase per item of the slot): a GU page's A scales + SFB block (the
// producer's arrive.expect_tx + their bulk copies; waited by warps 4..7, their only readers, before
// staging the SFA / SFB banks), a plain producer arrival (no bytes) for every routed Down item
// (waited by warps 4..7 ahead of their sfa arrival) and shared Down page; bfull is unused.
__shared__ __align__(8) uint64_t gbr_full_bar[kRSlots];
__shared__ __align__(8) uint64_t gbr_gsfull_bar[kRSlots];
__shared__ __align__(8) uint64_t gbr_bfull_bar[kRSlots];
__shared__ __align__(8) uint64_t gbr_sfa_bar[kRSlots];
__shared__ __align__(8) uint64_t gbr_mma_bar[kRSlots];
__shared__ __align__(8) uint64_t gb_nin_bar[3];
__shared__ __align__(8) uint64_t gb_xq_bar;
// The shared GU units' two page-staging buffers (sh_stage_issue; buffer b's phases: pages b and
// b + 2 of every token group of the CTA's units).
__shared__ __align__(8) uint64_t gb_stg_bar[2];
__shared__ __align__(8) uint64_t gb_rt_bar[4]; // router staging buffers 0..3 (one phase per call)
__shared__ __align__(8) uint64_t gb_tfull_bar[2];
__shared__ __align__(8) uint64_t gb_tfree_bar[2];
__shared__ __align__(8) uint64_t gb_table_bar;
__shared__ __align__(8) uint64_t gb_dnimg_bar;  // Down: the group's B image landed in shared memory
__shared__ __align__(8) uint64_t gb_gudone_bar; // consumers left the GU phase (image buffer free)
// One phase per call, one arrival by tid 0 on every CTA: on a router CTA when the consumers begin
// its router job acquired its n rows (router_block; the producer claims its early shared GU
// ticket only then), on a CTA holding a NORM token right behind its NORM task (the
// producer copies its early unit's pages only then); a CTA with neither arrives nowhere and nothing
// waits.
__shared__ __align__(8) uint64_t gb_jobstart_bar;
__shared__ TaskSlot gb_task[2];
__shared__ uint32_t gb_tmem;
__shared__ uint32_t gb_word;
// The router CTA's ROUTE ticket: kNoTicket at entry (tid 0, before the entry
// __syncthreads), then written by the producer thread (its router job, which is its ROUTE ticket;
// kNoTicket without a router job) before it sends the ROUTER phase's kTaskEnd; read
// by every consumer thread after the ROUTER loop, i.e. behind that task's tfull mbarrier.
__shared__ uint32_t gb_route_pre;
__shared__ uint32_t gb_norm_tick; // the CTA's NORM ticket, claimed by tid 0 at entry
// The CTA's first GU ticket (its PACK admission ordinal): taken by tid 0 at the start of TABLE,
// written before its table-barrier arrival, read by the producer thread behind its wait of that
// barrier.
__shared__ uint32_t gb_gu_first;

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
// together). The Down phase's ticket order (producer and consumers, the same mapping on both
// sides): the R routed units in group order (whole units first, then the halves), the S shared Down
// units last (idx = u - R): the short shared units fill the phase's last wave behind the long
// routed units. When the routed tickets leave room for it, the first S - kDnShEndUnits shared units
// instead follow the first P routed tickets: P = W (the whole units) when W >= kGrid, else 2 kGrid:
// (a) at least one grid round of routed tickets precedes them, so every CTA claims
// them behind a routed Down unit of its own (whose warps 1..3 already prefetched the block's shared
// image and whose first task carried the GU phase's pending epilogue), and (b) at least one grid
// round of routed tickets follows them, so the routed units still fill the phase's late rounds; the
// last kDnShEndUnits shared units stay last. Otherwise (P + kGrid > R: N = 16 at independent
// routing) all S shared units stay last. A function of the table and the task counts only (the same
// in every CTA). A FIN task waits its token's routed pieces and, of its block's shared units, those
// of its own owner slices (the slice fields of sh_slice_word).
constexpr uint32_t kDnShEndUnits = 56;
__device__ __forceinline__ uint32_t dn_shared_mid_start(uint32_t R, uint32_t W) {
  const uint32_t P = W >= uint32_t(kGrid) ? W : 2u * uint32_t(kGrid);
  // No room for P and R > 2 kGrid (N = 16): the middle shared units (Sm) start at R - kGrid.
  return P + uint32_t(kGrid) <= R ? P : (R > 2u * uint32_t(kGrid) ? R - uint32_t(kGrid) : R);
}
// The case above (P + kGrid > R > 2 kGrid), which keeps 98 shared units last (14 in the middle).
__device__ __forceinline__ bool dn_pm_case(uint32_t R, uint32_t W) {
  const uint32_t P = W >= uint32_t(kGrid) ? W : 2u * uint32_t(kGrid);
  return P + uint32_t(kGrid) > R && R > 2u * uint32_t(kGrid);
}
__device__ __forceinline__ bool down_unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t W,
                                                    uint32_t &idx) {
  const uint32_t P = dn_shared_mid_start(R, W);
  // A shorter routed Down phase (R < 480 routed units: N <= 24 at independent
  // routing) keeps 84 shared units for its last round, a longer one kDnShEndUnits (a function of
  // the table).
  const uint32_t end = R < 480u ? (dn_pm_case(R, W) ? 98u : 84u) : kDnShEndUnits;
  const uint32_t Sm = P < R ? (S > end ? S - end : 0u) : 0u;
  if (u < P) {
    idx = u;
    return false;
  }
  if (u < P + Sm) {
    idx = u - P;
    return true;
  }
  if (u < R + Sm) {
    idx = u - Sm;
    return false;
  }
  idx = u - R;
  return true;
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
// The routed GU units: eight per group (one per slab).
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
__device__ __forceinline__ uint32_t shared_down_units(int tokens, bool shared) {
  return shared
             ? uint32_t(kDownPagesPerExpert) * uint32_t((tokens + kRouterBlock - 1) / kRouterBlock)
             : 0u;
}
// Routed NVFP4 Down units in halves. A group's 56 page pairs (14 per sibling) each accumulate their
// two K halves in an accumulator of their own and drain into their own 128 rows of the token
// partials: the pairs are independent, so they split into four whole units of 14 pairs or eight
// halves of 7 pairs (dn_unit: unit uj takes pairs uj + 4 k / uj + 8 k) that any CTAs run with
// the same MMAs, accumulators and drains per pair (same values, same rows). With few routed Down
// units (G <= kGrid groups, i.e. at most four whole units per CTA of the grid, and 4 G + S <= 6
// kGrid with the S shared units) the whole units leave the phase's last round ragged and put a
// whole 28-item unit behind the last groups' images (the last GU tickets); halves give the grid
// twice the units at half the length (each copies its group's image once more). Returns the shift
// hs (0: whole units, 1: halves), a function of the table and the task counts only (the same in
// every CTA). With hs = 1 only the last G - Gw groups run in halves (dn_whole_groups, dn_unit:
// groups 0 .. Gw - 1 whole, Gw = G - min(G, kDnHalfTailGroups = 24)), and a token's FIN waits
// dn_tok_pieces pieces (one per routed Down unit of each of its groups: 4 for a whole-unit group, 8
// for a group in halves).
constexpr int kDnHalfItems = kDown4Items / 2; // 14 items = 7 page pairs
static_assert(kDown4Items % (2 * kDownKPages) == 0 && kDnHalfItems > kRingSlots &&
                  kDnHalfItems > kClaimAhead,
              "a half unit: whole page pairs, longer than the ring and the claim-ahead distance");
__device__ __forceinline__ uint32_t dn_half_shift(const uint8_t *smem, int tokens, bool shared) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  return (G <= uint32_t(kGrid) &&
          4u * G + shared_down_units(tokens, shared) <= 6u * uint32_t(kGrid))
             ? 1u
             : 0u;
}
// With halves (hs = 1) only the last groups are split: groups 0 .. Gw - 1 (Gw = G - min(G, 24)) run
// as whole units (four per group, 28 items each), groups Gw .. G - 1 in halves (eight per group, 14
// items each; dn_unit: a unit's pairs interleave the expert's four siblings). The routed Down
// tickets come in group order, so the whole units are the phase's early
// tickets (fewer unit boundaries, each of which costs the CTA a pipeline drain) and the halves its
// last ones (a short last round). Gw = G with hs = 0 (whole units only). A function of the table
// only (the same in every CTA).
constexpr uint32_t kDnHalfTailGroups = 24u; // 192 half units: about 1.3 rounds of the grid
// A table of fewer than kDnHalfShortG groups (a short routed Down phase, e.g. N = 16 at independent
// routing) takes kDnHalfTailGroupsShort groups in halves instead.
constexpr uint32_t kDnHalfShortG = 72u, kDnHalfTailGroupsShort = 48u;
__device__ __forceinline__ uint32_t dn_whole_groups(const uint8_t *smem, uint32_t hs) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  const uint32_t H = G < kDnHalfShortG ? kDnHalfTailGroupsShort : kDnHalfTailGroups;
  // The halves part is the table's last min(G, H) groups (H = 24: 192 half units, about 1.3 rounds
  // of the grid; H = 48 for a table of fewer than 72 groups), the rest whole units. A
  // function of the table only (the same in every CTA).
  return hs != 0u ? (G > H ? G - H : 0u) : G;
}
__device__ __forceinline__ uint32_t routed_down_units(const uint8_t *smem, uint32_t hs) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  const uint32_t Gw = dn_whole_groups(smem, hs);
  return 4u * Gw + 8u * (G - Gw);
}
// Routed NVFP4 Down unit r: its group gid, its index uj among the group's units and their pair
// stride ustride (whole units uj < 4, stride 4, 28 items; halves uj < 8, stride 8, 14
// items). Unit uj takes the expert's page pairs P = uj + ustride k (pair P % 14 of sibling P / 14,
// items 2 P and 2 P + 1 of the expert's Down image), so the group's units, consecutive tickets,
// read adjacent pairs at each step (one 184 / 368 KB range) instead of four / eight separate 645 /
// 322 KB ranges.
__device__ __forceinline__ void dn_unit(uint32_t r, uint32_t Gw, int &gid, int &uj, int &ustride,
                                        int &nitems) {
  static_assert(4 * kDown4Items == 4 * kDownItems4PerSlab &&
                    8 * kDnHalfItems == 4 * kDownItems4PerSlab,
                "four whole units / eight halves of a group cover its 56 page pairs once");
  if (r < 4u * Gw) {
    gid = int(r >> 2);
    uj = int(r & 3u);
    ustride = 4;
    nitems = kDown4Items;
  } else {
    const uint32_t r2 = r - 4u * Gw;
    gid = int(Gw + (r2 >> 3));
    uj = int(r2 & 7u);
    ustride = 8;
    nitems = kDnHalfItems;
  }
}
// Token t's Down pieces in this call: one per routed Down unit of each of its four groups (4 for a
// whole-unit group, 8 for a group in halves).
__device__ __forceinline__ uint32_t dn_tok_pieces(const uint8_t *smem, int t, uint32_t Gw) {
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  uint32_t p = 0u;
#pragma unroll
  for (int s = 0; s < kTopExperts; ++s) {
    const int i = kTopExperts * t + s;
    const uint32_t gid = gbase[ent[i]] + uint32_t(pos[i]) / uint32_t(kGroupCap);
    p += gid < Gw ? 4u : 8u;
  }
  return p;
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

// Producer lane: the streamed phases. Claims each phase's tickets, hands them to the consumers
// through the task channel and streams the task's pages.
// ---- The NVFP4 GU / Down producer on all of warp 11 ------------------------------------------
// The producer's GU and Down phases run on the 32 lanes of the producer warp
// (lanes 1..31 idle otherwise): every input of a unit is broadcast from lane 0 (warp-uniform
// registers, so the bulk copies' operands need no per-lane uniformisation loop, which a
// single-thread producer wraps around each cp.async.bulk), every lane waits the slot barriers, one
// elect.sync lane arms the barriers and issues the copies, and the ticket claims are lane 0's
// atomics broadcast to the warp. Same copies, bytes, barriers and order as the single-thread
// producers of the shared GU units, which the front phases use.
__device__ __forceinline__ uint32_t bcast_u32(uint32_t v) { return __shfl_sync(0xffffffffu, v, 0); }
__device__ __forceinline__ uint64_t bcast_u64(uint64_t v) {
  const uint32_t lo = __shfl_sync(0xffffffffu, uint32_t(v), 0),
                 hi = __shfl_sync(0xffffffffu, uint32_t(v >> 32), 0);
  return (uint64_t(hi) << 32) | uint64_t(lo);
}
template <typename T> __device__ __forceinline__ const T *bcast_ptr(const T *p) {
  return reinterpret_cast<const T *>(bcast_u64(reinterpret_cast<uint64_t>(p)));
}
// lane 0's claim of line id, broadcast (the warp is converged at every call site).
__device__ __forceinline__ uint32_t claim_w(uint8_t *arena, int id, int lane) {
  uint32_t v = 0u;
  if (lane == 0)
    v = claim(arena, id);
  return bcast_u32(v);
}
// Lane 0's claim of line id, not broadcast (valid in lane 0 only): the caller
// broadcasts it where the ticket is used, so the warp keeps issuing copies during the atomic's
// round trip.
__device__ __forceinline__ uint32_t claim_lane0(uint8_t *arena, int id, int lane) {
  uint32_t v = 0u;
  if (lane == 0)
    v = claim(arena, id);
  return v;
}
__device__ __forceinline__ void gu_unit_producer_w(Producer &prod, const Args &a, const Group &g,
                                                   int slab, uint32_t mma_bar_s,
                                                   uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                                                   uint8_t *smem, uint8_t *arena, uint32_t &next,
                                                   int lane) {
  constexpr uint32_t kCodes = kGuPage4PayloadBytes, kScales = kGuPage4Bytes - kGuPage4PayloadBytes;
  const bool single = g.n == 1;
  const uint8_t *ebase = bcast_ptr(a.gu_pages + size_t(g.e) * kGuExpert4Bytes);
  const uint8_t *bbase = bcast_ptr(
      single ? arena + m3moe::arena::kXq4 +
                   size_t(reinterpret_cast<const uint16_t *>(smem + kTabListOff)[g.list0] >> 2) *
                       m3moe::arena::kXq4Stride
             : arena + g.packed);
  const uint32_t bbytes = bcast_u32(single ? 128u : uint32_t(g.npad) * 128u);
  const uint32_t sfbbytes = bcast_u32(single ? 16u : uint32_t(g.npad) * 16u);
  const uint8_t *sfbbase =
      bcast_ptr(bbase + (single ? m3moe::arena::kXq4ScaleOff : size_t(g.npad) * (kH / 2)));
  const uint32_t item0 = bcast_u32(prod.item), ring_s = bcast_u32(prod.ring.ring_s),
                 full_s = bcast_u32(prod.ring.full_s);
  const uint32_t bring_s = bcast_u32(smem_u32(smem + kBRingOff));
  const uint64_t policy = bcast_u64(prod.policy);
  const uint32_t sl = bcast_u32(uint32_t(slab));
  uint32_t next_raw = 0u; // lane 0's claim, broadcast behind the loop
#pragma unroll 1
  for (int kp = 0; kp < kGuTcPages; ++kp) {
    // GU tickets 0 .. kGrid - 1 are the CTAs' PACK admission ordinals (TABLE, moeb_body): claim c
    // of kCntGuTicket is ticket kGrid + c.
    if (kp == kGuTcPages - kGuClaimAhead)
      next_raw = claim_lane0(arena, kCntGuTicket, lane) + uint32_t(kGrid);
    const uint32_t item = item0 + uint32_t(kp);
    const uint32_t slot = item % uint32_t(kRSlots);
    const uint32_t full = full_s + slot * 8u;
    const uint32_t dst = ring_s + slot * kRBytes;
    const uint8_t *page = ebase + size_t(kGuTcSlabs * uint32_t(kp) + sl) * kGuPage4Bytes;
    const uint32_t use = item / uint32_t(kRSlots);
    // The mma phase alone: the issuer waited the item's sfa phase before its MMAs.
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    const uint32_t gsfull = gsfull_bar_s + slot * 8u;
    const uint32_t bslot = bring_s + slot * kBSlotBytes;
    const uint8_t *sfb_src = sfbbase + size_t(kp) * sfbbytes;
    const uint8_t *b_src = bbase + size_t(kp) * bbytes;
    __syncwarp();
    if (elect_one()) { // scales + SFB on gsfull first, then codes + B on full
      mbar_arrive_expect_tx(gsfull, kScales + sfbbytes);
      bulk_g2s_hint(dst + kCodes, page + kCodes, kScales, gsfull, policy);
      bulk_g2s(bslot + kGuSfbBOff, sfb_src, sfbbytes, gsfull);
      mbar_arrive_expect_tx(full, kCodes + bbytes);
      bulk_g2s_hint(dst, page, kCodes, full, policy);
      bulk_g2s(bslot, b_src, bbytes, full);
    }
    __syncwarp();
  }
  next = bcast_u32(next_raw);
  prod.item = item0 + uint32_t(kGuTcPages);
}
__device__ __forceinline__ void
down_unit_producer_w(Producer &prod, const Args &a, const Group &g, int gid, int uj, int ustride,
                     int nitems, uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                     uint8_t *arena, uint32_t img_s, uint32_t img_bar_s, uint32_t gudone_bar_s,
                     bool &gudone_seen, uint32_t &next, int lane) {
  constexpr uint32_t kCodes = kDownItem4ScaleOff, kScales = kDownItem4Bytes - kDownItem4ScaleOff;
  // Item i = K half i % 2 of the expert's page pair P = uj + ustride (i / 2) (expert item 2 P + i %
  // 2): the group's units read adjacent pairs at each step.
  const uint8_t *ebase = bcast_ptr(a.down_pages + size_t(g.e) * kDownExpert4Bytes);
  const uint32_t ujw = bcast_u32(uint32_t(uj)), usw = bcast_u32(uint32_t(ustride));
  const uint32_t item0 = bcast_u32(prod.item), ring_s = bcast_u32(prod.ring.ring_s),
                 full_s = bcast_u32(prod.ring.full_s);
  const uint64_t policy = bcast_u64(prod.policy);
  const int nit = int(bcast_u32(uint32_t(nitems)));
  uint32_t *const gdw = group_done_word(arena, gid);
  const uint8_t *img_src = bcast_ptr(arena + arena::dn_img_off(gid));
  // The copied byte counts of the group's image (16-B multiples; npad = 8 k).
  const uint32_t imc = bcast_u32(uint32_t(kRoutedF / 32) * 16u * uint32_t(g.npad)),
                 ims = bcast_u32((uint32_t(g.n) * 40u + 15u) & ~15u);
  uint32_t gd = ld_relaxed_gpu(gdw); // lane 0's value, broadcast where tested (item 1 on)
  bool img_issued = false;
  uint32_t next_raw = 0u; // lane 0's claim, broadcast behind the loop
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    // The next Down ticket kClaimAhead + 1 = 7 items before the unit's end.
    if (i == nit - (kClaimAhead + 1))
      next_raw = claim_lane0(arena, kCntDownTicket, lane);
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % uint32_t(kRSlots), use = item / uint32_t(kRSlots);
    const uint32_t dst = ring_s + slot * kRBytes;
    const uint8_t *cursor =
        ebase + size_t(2u * (ujw + usw * uint32_t(i >> 1)) + uint32_t(i & 1)) * kDownItem4Bytes;
    if (use > 0u) // the mma phase alone
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    __syncwarp();
    if (elect_one()) { // a plain gsfull arrival, then the whole item (codes + A scales) on full
      mbar_arrive(gsfull_bar_s + slot * 8u);
      mbar_arrive_expect_tx(full_s + slot * 8u, kCodes + kScales);
      bulk_g2s_hint(dst, cursor, kCodes + kScales, full_s + slot * 8u, policy);
    }
    __syncwarp();
    if (!img_issued && i >= 1 && i <= kRSlots - 1)
      gd = bcast_u32(gd); // lane 0's latest load
    if (!img_issued && i >= 1 && i <= kRSlots - 1 &&
        (i == kRSlots - 1 || (gudone_seen && static_cast<int32_t>(gd - kGroupImgTarget) >= 0))) {
      if (!gudone_seen) {
        mbar_wait(gudone_bar_s, 0u);
        gudone_seen = true;
      }
      // (every lane polls: the same word, lane 0's value, broadcast, decides for the warp)
      while (static_cast<int32_t>(gd - kGroupImgTarget) < 0)
        gd = bcast_u32(ld_relaxed_gpu(gdw));
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        mbar_arrive_expect_tx(img_bar_s, imc + ims);
        bulk_g2s(img_s, img_src, imc, img_bar_s);
        bulk_g2s(img_s + uint32_t(arena::kDnImgScalesRel), img_src + arena::kDnImgScalesRel, ims,
                 img_bar_s);
      }
      __syncwarp();
      img_issued = true;
    }
    // Not yet released at the last look: re-loaded here, tested (broadcast) behind the next item's
    // copy (no broadcast at the load).
    if (!img_issued && i + 1 < kRSlots - 1)
      gd = ld_relaxed_gpu(gdw);
  }
  next = bcast_u32(next_raw);
  prod.item = item0 + uint32_t(nit);
}
__device__ __forceinline__ void shdown_unit_producer_w(Producer &prod, const Args &a, int page,
                                                       uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                       uint32_t sfa_bar_s) {
  const uint8_t *base = bcast_ptr(a.sh_down_pages + size_t(page) * kDownKPages * kDownPageBytes);
  const uint32_t item0 = bcast_u32(prod.item), ring_s = bcast_u32(prod.ring.ring_s),
                 full_s = bcast_u32(prod.ring.full_s);
  const uint64_t policy = bcast_u64(prod.policy);
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    const uint32_t slot = item % uint32_t(kRSlots), use = item / uint32_t(kRSlots);
    if (use > 0u) // the mma phase alone (behind every reader)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    __syncwarp();
    if (elect_one()) { // a plain gsfull arrival (no scale bytes), then the page
      mbar_arrive(gsfull_bar_s + slot * 8u);
      mbar_arrive_expect_tx(full_s + slot * 8u, kDownPageBytes);
      bulk_g2s_hint(ring_s + slot * kRBytes, base + size_t(h) * kDownPageBytes, kDownPageBytes,
                    full_s + slot * 8u, policy);
    }
    __syncwarp();
  }
  prod.item = item0 + uint32_t(kDownKPages);
}
template <bool kNvfp4>
__device__ __forceinline__ void producer_lane(Producer &prod, const Args &a, uint8_t *arena,
                                              uint32_t epoch, uint8_t *smem, int lane) {
  // the call's token count with the instance's request-count range as an assumption (segment.h)
  const int ntok = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t mma_s = smem_u32(gb_mma_bar), gsfull_s = smem_u32(gb_gsfull_bar),
                 sfa_s = smem_u32(gb_sfa_bar), bfull_s = smem_u32(gb_bfull_bar);
  const uint32_t tfull_s = smem_u32(gb_tfull_bar), tfree_s = smem_u32(gb_tfree_bar);
  // Every lane of the producer warp enters; lane 0 runs the front phases alone (ROUTER,
  // early shared GU), the NVFP4 GU / Down phases run on the whole warp (lane 0's claims broadcast,
  // lane 0's task messages, the unit producers' copies by an elect.sync lane).
  const bool lead = lane == 0;
  uint32_t k = 0;
  const auto send = [&](uint32_t word, uint32_t aux) {
    const uint32_t b = k & 1u;
    if (k >= 2u)
      mbar_wait(tfree_s + 8u * b, ((k - 2u) >> 1) & 1u);
    if (lead) {
      gb_task[b].word = word;
      gb_task[b].aux = aux;
      mbar_arrive(tfull_s + 8u * b);
    }
    ++k;
  };
  // A ticket claim: lane 0's atomic, broadcast to the warp in the NVFP4 GU / Down phases.
  const auto claimx = [&](int id) -> uint32_t { return claim_w(arena, id, lane); };
  if (lead) { // the front phases: lane 0 alone
    bool router_cta = false;
    uint32_t route_tick = kNoTicket; // the router CTA's ROUTE ticket
    static_assert(
        kRouterCtas * ((m3batch::seg::ThisRange::kNMax + kRouterBlock - 1) / kRouterBlock) <= kGrid,
        "every call of this segment's range takes the single-claim ROUTER branch (T <= kGrid)");
    {
    }
    {
      const uint32_t T = uint32_t(router_jobs(ntok));
      const uint32_t depth = T <= uint32_t(kGrid) ? 1u : 2u;
      if (T <= uint32_t(kGrid)) {
        // The router job is read off the CTA's NORM ticket (gb_norm_tick: tid 0's one entry claim
        // of norm_tick_word, published before the entry barrier); the phase makes no claim of its
        // own. The grid's kGrid entry claims hand out 0 .. kGrid - 1, one per resident CTA:
        // tickets 0 .. N - 1 are the NORM tasks, ticket N + j is router job j, so job = ticket - N
        // (unsigned: a NORM ticket wraps past every job). A CTA holding a NORM token thus takes no
        // router job (its consumers reach the router phase only behind NORM's image quantisation
        // and kCntNormDone release, and the ROUTE tasks wait for every router job), and the T jobs
        // go to the first T CTAs past the NORM tickets: kGrid - N >= T of them. No global round
        // trip precedes the job's hi-page copies.
        static_assert(kGrid - m3batch::seg::ThisRange::kNMax >=
                          kRouterCtas *
                              ((m3batch::seg::ThisRange::kNMax + kRouterBlock - 1) / kRouterBlock),
                      "the CTAs past the NORM tickets cover the router jobs, one job each");
        const uint32_t job = gb_norm_tick - uint32_t(ntok);
        if (job < T) {
          router_cta = true;
          // The CTA's ROUTE ticket (single-claim ROUTE, n <= kGrid) is its router job: the T jobs
          // sit on T distinct CTAs and T >= route_parts(N) N at every N of the range, so jobs 0 ..
          // route_parts(N) N - 1 hold every ROUTE ticket exactly once (ticket w = part w / N of
          // token w % N), with no global round trip.
          static_assert(kRouterCtas >= route_parts(m3batch::seg::ThisRange::kNMin) *
                                           m3batch::seg::ThisRange::kNMax,
                        "the router jobs hold every ROUTE ticket at every N of the range");
          if (ntok <= kGrid)
            route_tick = job;
          const int blocks = (ntok + kRouterBlock - 1) / kRouterBlock;
          const int tj = int(job) / blocks, tile = tj >> 2, split = tj & 3;
          const uint8_t *rbase =
              a.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
          const uint32_t item0 = prod.item;
#pragma unroll 1
          for (int p = 0; p < 2; ++p) { // two BF16 gate K pages per split
            const uint32_t item = item0 + uint32_t(p);
            const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
            if (use > 0u)
              mbar_wait(sfa_s + slot * 8u, (use - 1u) & 1u);
            if (use > 0u)
              mbar_wait(mma_s + slot * 8u, (use - 1u) & 1u);
            mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kRouterPageBytes);
            bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes,
                          rbase + size_t(p) * kRouterPageBytes, kRouterPageBytes,
                          prod.ring.full_s + slot * 8u, prod.policy);
          }
          prod.item += 2u;
          send(job, route_tick);
          // The job's token tiles (router_block's buffers: tiles 0 / 1 in the big region, tiles
          // 2 / 3 in ring slots 2 / 3), each staged by this lane as soon as its kCntNormN word
          // shows its eight n rows: this lane's relaxed poll, fence.acquire.gpu and
          // fence.proxy.async.global precede its bulk copies, behind the entry
          // gamma copy, whose bytes tiles 0 / 1 overlap (nin_bar[2] phase 0).
          {
            static_assert(m3batch::seg::ThisRange::kNMax <= kRouterBlock,
                          "one 64-token block: the job's tiles start at token 0");
            const int ntiles = min(kRouterBlock, ntok) / kTokTile;
            const uint32_t raw_s = smem_u32(smem), rt_s = smem_u32(gb_rt_bar);
            const uint32_t *nw = cnt(arena, kCntNormN) + 1;
            mbar_wait(smem_u32(&gb_nin_bar[2]), 0u);
            const uint32_t all = (1u << ntiles) - 1u;
            uint32_t issued = 0u;
            while (issued != all) {
              uint32_t ready = 0u;
#pragma unroll
              for (int k = 0; k < 4; ++k)
                if (k < ntiles && !((issued >> k) & 1u) &&
                    static_cast<int32_t>(ld_relaxed_gpu(nw + k) - uint32_t(kTokTile)) >= 0)
                  ready |= 1u << k;
              if (ready == 0u)
                continue; // spin on the relaxed loads
              fence_acquire_gpu();
              asm volatile("fence.proxy.async.global;" ::: "memory");
#pragma unroll 1
              for (int k = 0; k < ntiles; ++k)
                if ((ready >> k) & 1u) {
                  const uint32_t buf = k < 2 ? raw_s + moe::kBigOff + uint32_t(k) * kRtBufBytes
                                             : prod.ring.ring_s + uint32_t(k) * kRingSlotBytes;
                  mbar_arrive_expect_tx(rt_s + 8u * uint32_t(k), kRtBufBytes);
                  bulk_g2s(buf, arena + arena::n_split_off(split, kTokTile * k), kRtBufBytes,
                           rt_s + 8u * uint32_t(k));
                }
              issued |= ready;
            }
            mbar_arrive(smem_u32(&gb_jobstart_bar));
          }
        }
        // The ROUTE ticket for the consumers (kNoTicket without a router job), written before the
        // phase's kTaskEnd, which they receive (task-channel mbarrier) before reading it.
        gb_route_pre = route_tick;
        send(kTaskEnd, 0u);
      } else
        for (uint32_t j = 0;; ++j) {
          if (j >= depth) {
            const uint32_t m =
                k - depth; // task index of job j - depth (every task so far is a router job)
            mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
          }
          const uint32_t job = claim(arena, kCntRouterTicket);
          if (job >= T) {
            send(kTaskEnd, 0u);
            break;
          }
          send(job, 0u);
          const int blocks = (ntok + kRouterBlock - 1) / kRouterBlock;
          const int tj = int(job) / blocks, tile = tj >> 2, split = tj & 3;
          const uint8_t *rbase =
              a.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
          const uint32_t item0 = prod.item;
#pragma unroll 1
          for (int p = 0; p < 2; ++p) { // two BF16 gate K pages per split
            const uint32_t item = item0 + uint32_t(p);
            const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
            if (use > 0u)
              mbar_wait(sfa_s + slot * 8u, (use - 1u) & 1u);
            if (use > 0u)
              mbar_wait(mma_s + slot * 8u, (use - 1u) & 1u);
            mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kRouterPageBytes);
            bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes,
                          rbase + size_t(p) * kRouterPageBytes, kRouterPageBytes,
                          prod.ring.full_s + slot * 8u, prod.policy);
          }
          prod.item += 2u;
        }
    }
    // Early shared GU: the shared expert's GU units read only planned pages and NORM's xq rows (the
    // consumers acquire kCntNormDone before their first early unit), so they run right behind this
    // CTA's ROUTER jobs, before ROUTE / TABLE, on tickets of their own (kCntShGuEarly; unit u =
    // (tile u / nblk, block u % nblk) as in the GU phase): a CTA without a router job streams its
    // unit's pages while NORM runs, and the GU phase below streams only routed units. Every CTA
    // claims until the tickets are exhausted, so all S units are run here (the consumers' early
    // loop mirrors this one).
    if (has_shared_expert(a)) {
      const uint32_t nb = uint32_t((ntok + kRouterBlock - 1) / kRouterBlock);
      const uint32_t S = shared_gu_units(ntok, true);
      // Single claim (N < 16): a router CTA without a ROUTE task claims its unit once its consumers
      // have started the job (gb_jobstart_bar, arrived behind the job's n-row acquires): by then
      // the CTAs without a router job, which claim at entry, and the ROUTE CTAs (no wait) hold the
      // units, so the other router CTAs go from their job straight to TABLE. S <= kGrid: one claim
      // per CTA covers the S units (see the single-claim phases above); the unit's pages are issued
      // before the task word is sent, so they stream while the consumers still run the router job.
      // Blocks of two to four token tiles (N >= 16; without an L2 prefetch of the next unit's
      // pages): with at least S / 2 CTAs without a router job (F = kGrid - router_jobs = 52 for S =
      // 80), every early unit runs on those CTAs, at most two each (they are idle until TABLE): a
      // CTA claims again right behind each unit's page copies (the next unit's pages follow once
      // the ring's four slots are released); the router CTAs claim no early unit and go from their
      // router job / ROUTE task straight to TABLE. Shorter blocks (N < 16, outside this segment)
      // keep the single claim below. A function of N only (the same in every CTA).
      const uint32_t F = uint32_t(kGrid) - uint32_t(router_jobs(ntok));
      if (S <= uint32_t(kGrid) && 2u * F >= S && nb == 1u && ntok >= 2 * kTokTile) {
        if (!router_cta) {
          // When the CTAs holding a NORM token are more than half of the job-less CTAs (2 N > F: N
          // = 32 here), such a CTA takes at most one early unit: its consumers reach
          // the units only behind NORM, so a second unit it claimed would wait there while the
          // other job-less CTAs' loops could run it; they claim until the units are exhausted. A
          // function of N only (the same in every CTA). Also at N = 24 (2 N <= F
          // there): a NORM CTA's second early unit would wait behind NORM while a job-less CTA
          // without a NORM token could run it.
          const bool one_unit = gb_norm_tick < uint32_t(ntok);
          int nunits = 0; // a NORM CTA's units so far
          uint32_t u = claim(arena, kCntShGuEarly);
          // The unit's page copies wait for this CTA's entry gamma copy (nin_bar + 16,
          // phase 0), so that the NORM CTAs' residual / gamma reads go ahead of the job-less CTAs'
          // early page burst (the consumers run the unit only behind kCntNormDone).
          if (u < S)
            mbar_wait(smem_u32(&gb_nin_bar[2]), 0u);
          // A NORM CTA copies its unit's pages only behind its own NORM task
          // (gb_jobstart_bar, arrived by tid 0 after phase_norm), so the 118 KB of page copies do
          // not share the SM's L2 -> SM bandwidth with NORM's reads and stores (no L2 hint).
          if (u < S && one_unit) {
            mbar_wait(smem_u32(&gb_jobstart_bar), 0u);
          }
          while (u < S) {
            shgu_unit_producer(prod, a, int(u / nb), mma_s, gsfull_s, sfa_s, bfull_s);
            send(u, 0u);
            // A NORM CTA takes at most TWO units: its second claim comes only behind NORM, by
            // when the other job-less CTAs claimed their second units, so it takes the units that
            // would have been their third (N = 32: 20 such CTAs for 48 units); the second unit's
            // pages are L2 hits (the claim's L2 request) copied as the first unit's slots return
            // (page by page in its last group).
            if (one_unit && ++nunits == 2)
              break;
            u = claim(arena, kCntShGuEarly);
          }
        }
        send(kTaskEnd, 0u);
      } else if (S <= uint32_t(kGrid)) {
        // A CTA holding a ROUTE task claims its early unit without the job-start wait (its
        // consumers run the unit behind ROUTE), so the units left after the job-less CTAs' claims
        // go to the ROUTE CTAs; the other router CTAs claim behind gb_jobstart_bar.
        if (router_cta && route_tick >= uint32_t(route_parts(ntok) * ntok))
          mbar_wait(smem_u32(&gb_jobstart_bar), 0u);
        const uint32_t u = claim(arena, kCntShGuEarly);
        if (u < S) {
          // A router job of more than two token tiles stages tiles 2 / 3 in ring slots 2 / 3
          // (N > 16, where this branch is not taken: router CTAs run no early unit
          // there): its pages are issued only once the consumers released the job's task slot (task
          // 0, tfree[0] phase 0: behind the job's closing barrier, after every read of its staging
          // buffers).
          if (router_cta && ntok > 2 * kTokTile)
            mbar_wait(tfree_s, 0u);
          // A job-less CTA's page copies wait for its entry gamma copy (see above).
          if (!router_cta)
            mbar_wait(smem_u32(&gb_nin_bar[2]), 0u);
          // A NORM CTA's copies wait for its own NORM task (see above; no hint).
          if (gb_norm_tick < uint32_t(ntok)) {
            mbar_wait(smem_u32(&gb_jobstart_bar), 0u);
          }
          shgu_unit_producer(prod, a, int(u / nb), mma_s, gsfull_s, sfa_s, bfull_s);
          send(u, 0u);
        }
        send(kTaskEnd, 0u);
      } else
        for (uint32_t u = claim(arena, kCntShGuEarly);; u = claim(arena, kCntShGuEarly)) {
          if (u >= S) {
            send(kTaskEnd, 0u);
            break;
          }
          send(u, 0u);
          shgu_unit_producer(prod, a, int(u / nb), mma_s, gsfull_s, sfa_s, bfull_s);
        }
    }
  } // lane 0's front phases
  // The warp joins lane 0 for the GU / Down phases (its task-channel index and ring item).
  __syncwarp();
  k = bcast_u32(k);
  prod.item = bcast_u32(prod.item);
  // The expert table (built by the consumers). The packed rows (kCntPackDone = 4 N) are acquired
  // lazily, before the first routed NVFP4 GU unit is handed to the consumers (its producer's B /
  // SFB copies and its epilogue's s_t loads are their only readers in this call): the shared-expert
  // units ran earlier (the early shared GU phase behind ROUTER, reading NORM's rows acquired by the
  // consumers before their first early unit). The CTA's first GU ticket (its PACK admission
  // ordinal) is taken by tid 0 at the start of TABLE and read behind the table barrier below (the
  // ticket's unit is resolved there; every ticket is served).
  // NORM's xq4 rows (other CTAs' generic stores, released on kCntNormDone) are read below by this
  // thread's B / SFB bulk copies of the single-token groups (async proxy): this thread acquires
  // them itself -- relaxed poll + fence.acquire.gpu, then fence.proxy.async.global -- ahead of
  // the table barrier (NORM ends long before TABLE, which waits for ROUTER and ROUTE, so the
  // round trip overlaps them). The packed rows of PACK keep their own acquire below.
  wait_count(arena, kCntNormDone, uint32_t(ntok));
  asm volatile("fence.proxy.async.global;" ::: "memory");
  mbar_wait(smem_u32(&gb_table_bar), 0);
  // The CTA's first GU ticket: its PACK admission ordinal, claimed by tid 0 at the start of the
  // CTA's TABLE, so the GU tickets go out in the order the CTAs reach TABLE -- the lowest groups
  // (whose images the Down phase's first units wait for) to the CTAs that start their GU phase
  // first -- with the claim's round trip overlapping the table build; written to gb_gu_first ahead
  // of tid 0's table-barrier arrival, which this thread waited.
  const uint32_t gu_first = bcast_u32(gb_gu_first);
  // The GU / DOWN phases run on the five-slot ring (its own barriers, items from 0; the region is
  // idle behind the table barrier).
  prod.ring.full_s = smem_u32(gbr_full_bar);
  prod.item = 0u;
  const uint32_t mma_g = smem_u32(gbr_mma_bar), gsfull_g = smem_u32(gbr_gsfull_bar),
                 sfa_g = smem_u32(gbr_sfa_bar);
  bool pack_seen = false;
  // Some GU unit of this CTA had npad > kGuFoldClearNpad (its fold reaches the Down image buffers):
  // only then do the first two image copies wait for gudone (see the Down phase below).
  bool gu_wide = false;
  const int nblk = (ntok + kRouterBlock - 1) / kRouterBlock;
  {
    // The shared GU units ran in the early shared GU phase: the GU tickets are the R routed units.
    const uint32_t S = 0u, R = routed_gu_units(smem), T = S + R;
    uint32_t u = gu_first;
    for (;;) {
      if (u >= T) // the GU phase's end is carried by the first Down task (kDownFirst) / kTaskEnd
        break;
      uint32_t r, next;
      const bool shared_unit = unit_of_ticket(u, S, R, r);
      if (!shared_unit) {
        int q;
        const int e = group_expert(smem, int(r / 8u), q);
        const Group g = group_of(smem, e, q);
        // A group of more than one token reads its packed block: acquired before its first unit
        // is sent (single-token groups read only NORM's xq4 rows, see above).
        if (g.n > 1 && !pack_seen) {
          wait_count(arena, kCntPackDone, uint32_t(kTopExperts) * uint32_t(ntok));
          // PACK wrote the packed rows with generic stores; this thread's B / SFB bulk copies
          // read them through the async proxy, which the acquire alone does not order: the proxy
          // fence orders the acquired writes before those reads.
          asm volatile("fence.proxy.async.global;" ::: "memory");
          pack_seen = true;
        }
        send(u, 0u);
        gu_wide = gu_wide || g.npad > kGuFoldClearNpad;
        gu_unit_producer_w(prod, a, g, int(r % 8u), mma_g, gsfull_g, sfa_g, smem, arena, next,
                           lane);
      }
      // (S = 0: no shared unit in this phase.)
      u = next;
    }
  }
  {
    const bool shared = has_shared_expert(a);
    // The routed Down units in halves (hs = 1) or whole (0).
    const uint32_t hs = dn_half_shift(smem, ntok, shared);
    const uint32_t Gw = dn_whole_groups(smem, hs);
    const uint32_t S = shared_down_units(ntok, shared), R = routed_down_units(smem, hs), T = S + R;
    const uint32_t img_s = smem_u32(smem + kDnImgSmemOff), img_bar_s = smem_u32(&gb_dnimg_bar);
    // The second image buffer's barrier: gb_nin_bar[2] (the gamma copy's barrier, one phase at
    // entry, idle after NORM): its phase 1 + j is buffer 1's j-th image.
    const uint32_t img1_s = smem_u32(smem + kDnImgSmemOff1), img_bar1_s = smem_u32(&gb_nin_bar[2]);
    uint32_t pimg =
        0; // routed NVFP4 Down units of this CTA so far (the consumers' img_use sequence)
    // The first two image copies wait for gudone (down_unit_producer_w): the consumers arrive it
    // right at the GU phase end (a narrow last unit's epilogue is carried into the Down phase).
    // Only when a GU unit of this CTA was wide: with every GU fold of npad <=
    // kGuFoldClearNpad the GU phase never touches the image buffers (gu_fold_end's static_assert:
    // the folds end below them; the B slots, ring, table and static arrays lie elsewhere; the
    // deferred shared block arrival writes global memory only), and every generic access of the
    // region by the earlier phases (NORM, ROUTER, ROUTE, the early shared GU staging / folds)
    // precedes TABLE's closing fence.proxy.async.shared::cta and the table barrier this thread
    // waited, so the image copies may go out right away (gudone then completes unwaited: one phase
    // per call).
    bool gudone_seen = !gu_wide;
    uint32_t u = claimx(kCntDownTicket);
    // T = R + S: at most eight routed units per group (halves) of at most kDnImgGroupsCap groups
    // (TABLE traps beyond), and kDownPagesPerExpert shared units per 64-token block of the call.
    static_assert(
        uint64_t(arena::kDnImgGroupsCap) * 8u +
                uint64_t(kDownPagesPerExpert) *
                    uint64_t((m3batch::seg::ThisRange::kNMax + kRouterBlock - 1) / kRouterBlock) <
            uint64_t(kDownFirst),
        "Down tickets stay below the hand-over flag");
    uint32_t first = kDownFirst; // the first Down task ends the consumers' GU loop
    for (;;) {
      if (u >= T) {
        // The end of the Down phase on this CTA (and, as the first task, of the GU phase): the
        // CTA's FIN ticket is claimed here and carried in the message's aux word, so
        // its round trip overlaps the consumers' last Down unit instead of following it (FIN is a
        // single-claim phase at every N of this segment: n P <= kGrid, each CTA claims once; with
        // more tasks than CTAs the consumers claim, aux = kNoTicket). This claim is the producer's
        // last access of the call's counter set, made before the kTaskEnd its consumers receive
        // ahead of their OWNER / TAIL claims (the exit's point (iii)).
        const uint32_t fin =
            ntok * tail_parts(ntok, kWorld) <= kGrid ? claimx(kCntFinTicket) : kNoTicket;
        send(kTaskEnd, fin); // first task: the end of both phases
        break;
      }
      send(u | first, 0u);
      first = 0u;
      uint32_t r, next;
      if (!down_unit_of_ticket(u, S, R, 4u * Gw, r)) {
        int gid, uj, ustride, nitems;
        dn_unit(r, Gw, gid, uj, ustride, nitems);
        int q;
        const int e = group_expert(smem, gid, q);
        const Group g = group_of(smem, e, q);
        const bool b1 = (pimg & 1u) != 0u;
        down_unit_producer_w(prod, a, g, gid, uj, ustride, nitems, mma_g, gsfull_g, sfa_g, arena,
                             b1 ? img1_s : img_s, b1 ? img_bar1_s : img_bar_s,
                             smem_u32(&gb_gudone_bar), gudone_seen, next, lane);
        ++pimg;
      } else {
        // Lane 0's claim, broadcast behind the unit's copies.
        const uint32_t next_raw = claim_lane0(arena, kCntDownTicket, lane);
        shdown_unit_producer_w(prod, a,
                               sh_down_page(int(r % uint32_t(kDownPagesPerExpert)), a.rank), mma_g,
                               gsfull_g, sfa_g);
        next = bcast_u32(next_raw);
      }
      u = next;
    }
  }
}

// kNvfp4: the routed experts' page format; this segment builds the NVFP4 instances only (NVFP4
// pages on tcgen05 units; the shared expert's pages are MXFP8, on mma.sync units). kLast is the
// instance of a call's last layer (chain_out == 0): it stores the other owners' attention-output
// slices into attn_out, runs the TAIL tasks that assemble the complete hidden / output rows and
// withholds the launch trigger; every other layer uses the plain instance, where those tests fold
// to false.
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
  constexpr bool nv = kNvfp4;
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = margs.peers[margs.rank];
  // The arena's epoch (the record tag) and its use count of the call's request count (the counter
  // targets' multiplier): advanced by the layer's receive call ahead of its launch trigger.
  uint32_t epoch_in = 0u, epoch_b_in = 0u;
  // The arena's epoch word and the use-count words of every request count of the instance's range
  // (segment.h), loaded by the epoch thread ahead of the entry barrier so that their round trip
  // overlaps the request table's; the call's count selects its word behind the barrier.
  using Range = m3batch::seg::ThisRange;
  // Three scalars, not an array: a dynamically indexed array of these words would go to the local
  // stack (an L2 round trip on the epoch thread's path behind the entry barrier, which every
  // consumer waits for). Selected by sel_b below.
  static_assert(Range::kBMax - Range::kBMin + 1 <= 3, "at most three request counts in the range");
  uint32_t eb0 = 0u, eb1 = 0u, eb2 = 0u;
  if (tid == kConsumerThreads + 32) {
    epoch_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    eb0 = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(Range::kBMin)) + cta);
    if (Range::kBMin + 1 <= Range::kBMax)
      eb1 = ld_relaxed_gpu(
          reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(Range::kBMin + 1)) +
          cta);
    if (Range::kBMin + 2 <= Range::kBMax)
      eb2 = ld_relaxed_gpu(
          reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(Range::kBMin + 2)) +
          cta);
  }
  // tid 0: the CTA's NORM ticket and the X-ready lines of every request count of the range, both
  // issued at entry beside the request-table load; the call's line is selected
  // behind the barrier.
  uint32_t xr0 = 0u, xr1 = 0u, xr2 = 0u; // scalars (see eb0 .. eb2)
  bool res_issued = false; // tid 0: NORM's residual-row copy issued before the entry barrier
  if (tid == 0) {
    // The NORM claim: an atomic on this grid's own per-call ticket word (pre-wait rule: records,
    // counters and smem of its own grid), whose reset by the previous call's last CTA completed
    // before this kernel started (its predecessor-but-one has completed at start). Its round trip
    // and the X-ready loads' overlap the table load's; the ticket reaches the consumers through
    // gb_norm_tick behind the entry barrier.
    const uint32_t norm_tick = atomicAdd(norm_tick_word(arena), 1u);
    const auto xr_line = [&](int b) {
      return reinterpret_cast<const uint32_t *>(margs.ia_arena + ia::counter_set_off(b) +
                                                size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    };
    xr0 = ld_relaxed_gpu(xr_line(Range::kBMin));
    if (Range::kBMin + 1 <= Range::kBMax)
      xr1 = ld_relaxed_gpu(xr_line(Range::kBMin + 1));
    if (Range::kBMin + 2 <= Range::kBMax)
      xr2 = ld_relaxed_gpu(xr_line(Range::kBMin + 2));
    // This CTA's use-count words of the range (the X-ready target's multiplier; the same words the
    // epoch thread loads), for the residual-row copy below.
    const auto eb_word = [&](int b) {
      return ld_relaxed_gpu(
          reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(b)) + cta);
    };
    const uint32_t teb0 = eb_word(Range::kBMin);
    const uint32_t teb1 = Range::kBMin + 1 <= Range::kBMax ? eb_word(Range::kBMin + 1) : 0u;
    const uint32_t teb2 = Range::kBMin + 2 <= Range::kBMax ? eb_word(Range::kBMin + 2) : 0u;
    // 1 <= B <= kMaxB and N = 8 B (so 8 <= N <= kTokCap, a multiple of 8): the counter set, the
    // use-count words and every token-major region are indexed by B and N; then the instance's own
    // request-count range (segment.h: a segment's instance serves only the calls of its range, so
    // each count's counter set has one writer). The two table words are checked after the CTA's
    // barrier set-up and the gamma copy (their round trip overlaps those; nothing of the call is
    // read or written before the checks but the NORM ticket word and the X-ready lines above).
    const int tokens_in = m3batch::table_n_tokens(margs.requests),
              requests_in = m3batch::table_n_requests(margs.requests);
    gb_epoch = kEpochUnpublished;
    gb_epoch_b = kEpochUnpublished;
    gb_route_pre = kNoTicket;
    gb_fin_polls = 0u;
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
    for (int b = 0; b < kRSlots; ++b) {
      mbar_init(smem_u32(&gbr_full_bar[b]), 1);
      mbar_init(smem_u32(&gbr_gsfull_bar[b]), 1);
      mbar_init(smem_u32(&gbr_bfull_bar[b]), 1);
      mbar_init(smem_u32(&gbr_sfa_bar[b]), 4);
      mbar_init(smem_u32(&gbr_mma_bar[b]), 1);
    }
    mbar_init(smem_u32(&gb_nin_bar[0]), 1);
    mbar_init(smem_u32(&gb_nin_bar[1]), 1);
    mbar_init(smem_u32(&gb_nin_bar[2]), 1);
    mbar_init(smem_u32(&gb_xq_bar), 1);
    mbar_init(smem_u32(&gb_stg_bar[0]), 1);
    mbar_init(smem_u32(&gb_stg_bar[1]), 1);
    mbar_init(smem_u32(&gb_rt_bar[0]), 1);
    mbar_init(smem_u32(&gb_rt_bar[1]), 1);
    mbar_init(smem_u32(&gb_rt_bar[2]), 1);
    mbar_init(smem_u32(&gb_rt_bar[3]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[0]), 1);
    mbar_init(smem_u32(&gb_tfree_bar[1]), 1);
    mbar_init(smem_u32(&gb_table_bar), 1);
    mbar_init(smem_u32(&gb_dnimg_bar), 1);
    mbar_init(smem_u32(&gb_gudone_bar), 1);
    mbar_init(smem_u32(&gb_jobstart_bar), 1);
    mbar_init(smem_u32(&gb_rel_bar[0]), 1);
    mbar_init(smem_u32(&gb_rel_bar[1]), 1);
    mbar_init(smem_u32(&gb_own_bar[0]), 1);
    mbar_init(smem_u32(&gb_own_bar[1]), 1);
    mbar_fence_init();
    // gamma once per CTA (nin_bar[2], waited as nin_bar + 16 by norm_token_n).
    mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), margs.norm_weight, kH * 2,
             smem_u32(&gb_nin_bar[2]));
    m3batch::check_table_shape(tokens_in, requests_in);
    Range::check_call(tokens_in, requests_in);
    const int tokens = Range::n(tokens_in), requests = Range::b(requests_in);
    load_args(gb_args, margs, tokens, requests);
    gb_counters = m3moe::arena::counter_set_off(requests);
    // NORM's residual row is bulk-copied here, before the entry barrier, when this
    // CTA's NORM ticket is a task and the call's X-ready line as read at entry already carries the
    // call's arrivals: this thread's own acquire (fence.acquire.gpu behind that relaxed
    // observation) and proxy fence precede the copy, as in phase_norm, which otherwise issues it
    // (nin_bar[1], phase 0, initialised above by this thread).
    {
      const uint32_t xr =
          requests == Range::kBMin ? xr0 : (requests == Range::kBMin + 1 ? xr1 : xr2);
      const uint32_t eb =
          requests == Range::kBMin ? teb0 : (requests == Range::kBMin + 1 ? teb1 : teb2);
      if (int(norm_tick) < tokens &&
          static_cast<int32_t>(xr - ia::x_ready_arrivals(tokens) * eb) >= 0) {
        fence_acquire_gpu();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[1]), kH * 2);
        bulk_g2s(smem_u32(smem + moe::kNormResOff), margs.residual_in + size_t(norm_tick) * kH,
                 kH * 2, smem_u32(&gb_nin_bar[1]));
        res_issued = true;
      }
    }
    gb_norm_tick = norm_tick; // last: the claim's round trip overlaps the set-up above
  }
  __syncthreads();
  const Args &args = gb_args;
  // The word of the call's request count among the range's (register selects).
  const auto sel_b = [&](uint32_t v0, uint32_t v1, uint32_t v2) {
    return args.requests == Range::kBMin ? v0 : (args.requests == Range::kBMin + 1 ? v1 : v2);
  };
  if (tid == kConsumerThreads + 32)
    epoch_b_in = sel_b(eb0, eb1, eb2);
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegsRs));
    if (tid == kConsumerThreads + 32) {
      epoch_publish(&gb_epoch, epoch_in);
      epoch_publish(&gb_epoch_b, epoch_b_in);
    }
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
    // The producer thread on warp 11 (SMSP 3): warp 8 shares SMSP 0 with the MMA issuer (tid 0),
    // whose barrier waits and tcgen05 issue then compete with the producer's polls.
    if (warp == kConsumerWarps + 3) { // the producer warp (lane 0 = the producer lane)
      const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
      Producer prod = make_producer(ring);
      producer_lane<nv>(prod, args, arena, epoch_get(&gb_epoch), smem, lane);
    }
    // The Down phase's release warp (warp 9, after its lane 0's epoch publication).
    if (warp == kConsumerWarps + 1) {
      rel_agent(arena, smem, lane);
      // Lane 0 makes the CTA's one OWNER claim (single-claim FIN and OWNER: every N of the segment)
      // once tid 0 reports its FIN poll done (own[0]), so that neither the claim's release fence
      // (MEMBAR, which would wait for the FIN task's remote RS stores) nor its round trip sits
      // between the CTA's FIN and OWNER tasks. Release pattern: fence.acq_rel.gpu (cumulative: this
      // warp's reds, tid 0's poll and everything ordered before it, through the mbarrier), then the
      // relaxed RMW; acquire pattern: the RMW, then fence.acq_rel.gpu; the value reaches tid 0
      // through own[1].
      const int nn = m3batch::seg::ThisRange::n(args.tokens);
      if (lane == 0 && nn * tail_parts(nn, kWorld) <= kGrid &&
          nn * tail_parts(nn, kOwnerPartsMax) <= kGrid) {
        mbar_wait(smem_u32(&gb_own_bar[0]), 0u);
        fence_acq_rel_gpu();
        const uint32_t v = claim(arena, kCntOwnerTicket);
        fence_acq_rel_gpu();
        gb_own_pre = v;
        mbar_arrive(smem_u32(&gb_own_bar[1]));
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegsRs));
  const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
  Consumer cons{ring, 0u};
  // (The TMEM is allocated in TABLE by warp 1: no phase before the
  // GU phase uses it.) The expert table's counts (build_table's atomics), zeroed here: the table
  // region is not touched before TABLE, whose first atomics follow this barrier and every phase
  // barrier since.
  for (int e = tid; e < kExperts; e += kConsumerThreads)
    reinterpret_cast<uint32_t *>(smem + kTabCountOff)[e] = 0u;
  const uint32_t epoch = epoch_get(&gb_epoch), epoch_b = epoch_get(&gb_epoch_b);
  consumer_sync();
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
  {
    // tid 0: the X-ready line of the call's request count, read at entry (xr0 .. xr2).
    const uint32_t xr_seen = tid == 0 ? sel_b(xr0, xr1, xr2) : 0u;
    phase_norm<nv>(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gb_nin_bar),
                   int(gb_norm_tick), xr_seen, res_issued, last_layer);
    // A NORM CTA (no router job, so gb_jobstart_bar is otherwise unused on it: one
    // arrival per call either way) tells its producer that its NORM task is done (phase_norm closed
    // with a consumer barrier); the producer copies its early shared GU unit's pages only then.
    if (tid == 0 && int(gb_norm_tick) < n)
      mbar_arrive(smem_u32(&gb_jobstart_bar));
  }
  if (tid == 0)
    stamp(args, arena, cta, 1);
  // ROUTER (all tokens' n rows)
  // ROUTER reads only NORM's n rows, acquired per token tile by the job's tid 0; the rest of
  // NORM's rows (xq / xq4 / residual_out, kCntNormDone) are acquired before the first early shared
  // GU unit and in TABLE (build_table), ahead of every reader.
  consumer_sync();
  // Single-claim ROUTE (n <= kGrid: the router CTAs' jobs cover the tickets). A router CTA's
  // producer takes its router job as its ROUTE ticket (no claim) and passes it through
  // gb_route_pre; the consumers run the task right behind the job, before their early
  // shared GU unit; with fewer router jobs than tickets the other CTAs would claim the rest behind
  // their early shared GU loop (below). The ROUTE tasks (they wait for every router job's records)
  // thus start as the last router job ends.
  const bool route_single = n <= kGrid;
  {
    for (;;) {
      uint32_t job;
      recv(job);
      if (job == kTaskEnd) {
        done_task();
        break;
      }
      router_block(args, arena, epoch, job, smem, tid, lane, warp, ring, cons.item,
                   smem_u32(gb_rt_bar), sfa_s, mma_s);
      // (The CTA's ROUTE ticket, its router job, is written to gb_route_pre by the producer thread
      // before it sends this phase's kTaskEnd; the consumers read it after the loop, behind that
      // task's tfull wait.)
      // The job's two ring items (its hi pages) were released inside router_block behind the A
      // fragment loads; the job's staging buffers (and ring slots 2 / 3 at N > 16) and
      // fold are read by every thread before done_task's barrier.
      cons.item += 2u;
      done_task();
    }
  }
  // The router CTA's ROUTE task (single-claim ROUTE, ticket = the CTA's router job, passed by the
  // producer thread).
  bool route_claimed = false;
  if (route_single) {
    // Written by tid 0 at entry (kNoTicket, before the entry barrier) and, on a router CTA, by the
    // producer thread (its router job) before it sends the ROUTER phase's kTaskEnd,
    // which every consumer thread received (the task channel's tfull mbarrier) before this read; no
    // broadcast barrier pair on the router CTA's path to ROUTE; never written again
    // in the call.
    const uint32_t w = gb_route_pre;
    if (w != kNoTicket) {
      route_claimed = true;
      if (int(w) < route_parts(n) * n) {
        // (route_task closes with every thread's proxy fence and a consumer barrier: its generic
        // smem writes precede the early shared GU unit's bulk staging copies into the region.)
        route_task(args, arena, epoch, int(w) % n, int(w) / n, smem, tid, lane, warp);
      }
    }
  }
  // Early shared GU units (producer_lane): the shared expert's GU units on this CTA right behind
  // its ROUTER jobs; their a_s rows and the block word protocol (sh_block_arrive) as in the GU
  // phase.
  uint32_t xq_use = 0; // gb_xq_bar phases: the shared Down units' block image copies (the GU units
                       // stage on gb_stg_bar)
  int sh_arr_blk = -1; // NVFP4: the early shared GU unit whose block arrival is deferred (uniform)
  if (shared) {
    bool norm_seen =
        false; // kCntNormDone acquired by this CTA (NORM's xq rows: the staging copies)
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        done_task();
        break;
      }
      if (!norm_seen) {
        // NORM's xq rows and scales (generic stores released by kCntNormDone) are read by this
        // unit's staging bulk copies (lanes 0 / 1 of every consumer warp, sh_stage_issue): each
        // issuing lane acquires them itself and orders them before its async-proxy reads, once per
        // CTA.
        if (lane < 2) {
          wait_count(arena, kCntNormDone, uint32_t(n));
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        consumer_sync();
        norm_seen = true;
      }
      shgu_unit_consumer(cons, args, arena, int(u / uint32_t(nblk)), int(u % uint32_t(nblk)), smem,
                         tid, lane, warp, mma_s, sfa_s, smem_u32(gb_stg_bar));
      // The unit's block arrival is deferred to the idle warps 1..3 of the CTA's first GU unit (or
      // the GU phase end): its acq_rel round trip (and, for the block's last unit, the block
      // image's quantisation) leaves the CTA's path to TABLE / the routed GU phase; its only
      // waiters are the shared Down units (and their image prefetch) of the Down phase. A second
      // early unit on the CTA (N >= 16: the CTAs without a router job run up to two units each,
      // producer_lane; or more than kGrid shared units) makes the previous unit's arrival now.
      if (sh_arr_blk >= 0)
        sh_block_arrive(args, arena, sh_arr_blk, tid, kShDownBf16);
      sh_arr_blk = int(u % uint32_t(nblk));
      done_task();
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 2);
  // ROUTE. No completion counter: the TABLE reads nothing of this phase but the epoch-tagged route
  // records, which it polls on their tag (16-B record loads), as FIN polls the weight records;
  // kCntRouteDone is not released or waited.
  if (route_single) {
    // The CTAs without a router job: their one claim, unless the router CTAs' tickets already
    // cover every ticket: each of the router_jobs(n) jobs is held by a distinct CTA whose ROUTE
    // ticket is its job, so with router_jobs(n) >= route_parts(n) n (every N of this segment: the
    // producer's static_assert) the tickets 0 .. route_parts(n) n - 1 are all held and no claim is
    // made (no global round trip on the path to TABLE). Otherwise claim c of kCntRouteTicket is
    // ticket router_jobs(n) + c, past the router CTAs' tickets. Ticket w is part w / n of token w %
    // n's task.
    if (!route_claimed && router_jobs(n) < route_parts(n) * n) {
      if (tid == 0)
        gb_word = claim(arena, kCntRouteTicket);
      consumer_sync();
      const int t = int(gb_word) + router_jobs(n);
      consumer_sync(); // every thread read gb_word before tid 0 writes it again
      if (t < route_parts(n) * n)
        route_task(args, arena, epoch, t % n, t / n, smem, tid, lane, warp);
    }
  } else {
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
      route_task(args, arena, epoch, t, 0, smem, tid, lane, warp);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 3);
  // TABLE (right behind this CTA's ROUTE loop: build_table polls every token's route record on its
  // epoch tag)
  uint32_t pack_first = 0u; // tid 0: the CTA's first PACK ticket, claimed here so that its round
                            // trip overlaps the table
  uint32_t gu_first = 0u;   // tid 0: the CTA's first GU ticket, for the producer
  // Single-claim PACK at every N of the segment (4 N <= kGrid kPackBatch): every CTA claims
  // kCntPackTicket exactly once, here, so the grid's kGrid claims return kPackBatch o for the
  // admission ordinals o = 0 .. kGrid - 1, one per CTA, in the order the CTAs reach TABLE. That
  // ordinal is the CTA's first GU ticket (TABLE makes no kCntGuTicket claim): the GU tickets go
  // out in the order the CTAs reach TABLE, and the GU units' own claims continue at ticket kGrid
  // (gu_unit_producer_w), so every ticket below the routed unit count is served exactly once.
  static_assert(uint32_t(kTopExperts) * uint32_t(m3batch::seg::ThisRange::kNMax) <=
                    uint32_t(kGrid) * uint32_t(kPackBatch),
                "single-claim PACK: one claim per CTA, the claims are the admission ordinals");
  if (tid == 0) {
    pack_first = atomicAdd(cnt(arena, kCntPackTicket), uint32_t(kPackBatch));
    gu_first = pack_first / uint32_t(kPackBatch);
  }
  consumer_sync();
  // The CTA's one TMEM allocation (all 512 columns, the permit relinquished), by warp 1,
  // which polls no route record in TABLE (threads 0 .. n - 1 <= 31 do) and acquires nothing there,
  // so its round trip overlaps the route-record polls. gu_tc_alloc's
  // tcgen05.fence::before_thread_sync, build_table's closing consumer barrier and the
  // fence::after_thread_sync below order the slot's read after it; warp 1 also deallocates it,
  // right behind the Down loop.
  static_assert(m3batch::seg::ThisRange::kNMax <= 32,
                "TABLE's route-record pollers are warp 0's lanes; warp 1 allocates the TMEM");
  if (warp == 1)
    moe::gu_tc_alloc(&gb_tmem);
  build_table(args, arena, epoch, smem, tid, lane, warp);
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gb_tmem);
  if (tid == 0) {
    gb_gu_first = gu_first; // read by the producer behind the table barrier
    mbar_arrive(smem_u32(&gb_table_bar));
    stamp(args, arena, cta, 4);
  }
  // PACK (tickets of kPackBatch entries; kCntPackDone counts entries, target 4 N): the packed
  // rows' readers are the NVFP4 GU producer's B / SFB copies and the NVFP4 GU epilogue.
  {
    uint32_t mine = 0;
    const int total = kTopExperts * n;
    bool first = true;
    uint32_t pre = kNoTicket; // tid 0: the prefetched ticket
    for (;;) {
      if (tid == 0) {
        gb_word = first ? pack_first
                        : (pre != kNoTicket
                               ? pre
                               : atomicAdd(cnt(arena, kCntPackTicket), uint32_t(kPackBatch)));
        pre = kNoTicket;
      }
      first = false;
      consumer_sync();
      const int i0 = int(gb_word);
      if (i0 >= total)
        break;
      const bool prefetch = i0 + kGrid * kPackBatch < total; // uniform
      if (tid == 0 && prefetch)
        pre = atomicAdd(cnt(arena, kCntPackTicket), uint32_t(kPackBatch));
      const int count = min(kPackBatch, total - i0);
      pack_batch(arena, smem, i0, count, tid);
      mine += uint32_t(count);
      if (prefetch)
        consumer_sync(); // every thread read gb_word before tid 0 writes the prefetched ticket into
                         // it
      // A ticket of the last wave (i0 >= total - kGrid kPackBatch) is most likely this CTA's last:
      // its entries and the ones held back are released behind a barrier now, not after the claim
      // that ends the loop (the routed GU units' lazy acquire waits kCntPackDone). The count
      // released over the call is the same. Released by thread 32 (warp 1, idle at the GU phase
      // start), not tid 0 (the MMA issuer): the release's MEMBAR then stalls no thread on the path
      // to the first GU MMAs (no barrier follows it on this path). The barrier above orders every
      // thread's PACK stores before it (cumulative release).
      if (i0 + kGrid * kPackBatch >= total) {
        consumer_sync();
        if (tid == 32)
          count_release(arena, kCntPackDone, mine);
        mine = 0;
      }
      // total <= kGrid kPackBatch: every CTA claims exactly once (pack_first), the grid's kGrid
      // claims cover every ticket, so the CTA leaves without a failing claim.
      if (total <= kGrid * kPackBatch)
        break;
    }
    // Entries still held (multi-claim PACK only; mine is uniform): their barrier and release. The
    // next write of gb_word (the FIN loop) follows many barriers and pack_batch writes no shared
    // memory, so no barrier is needed otherwise.
    if (mine != 0u) {
      consumer_sync();
      if (tid == 32)
        count_release(arena, kCntPackDone, mine);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 5);
  // GU units (routed only: the shared GU units ran in the early shared GU phase). The GU / DOWN
  // phases run on the five-slot ring (the producer switched behind the table barrier, which every
  // consumer thread passed: the earlier phases' items are consumed).
  cons.ring.full_s = smem_u32(gbr_full_bar);
  cons.item = 0u;
  const uint32_t mma_g = smem_u32(gbr_mma_bar), gsfull_g = smem_u32(gbr_gsfull_bar),
                 sfa_g = smem_u32(gbr_sfa_bar), bfull_g = smem_u32(gbr_bfull_bar);
  // The GU phase's pending unit; the flush at the phase end leaves its group arrival pending
  // (pend.valid stays true) for the Down phase's first task: the warps 1..3 of a routed Down unit
  // (down_unit_consumer), or all consumer threads before a shared Down unit / at the Down phase
  // end.
  GuPend pend;
  pend.valid = false;
  pend.mma_done = false;
  pend.arrive_only = false;
  uint32_t dn_carry = kTaskEnd; // the Down loop's first task, received by the GU loop
  uint32_t gu_cnt = 0u;         // the CTA's routed GU units so far (accumulator set parity)
  {
    const uint32_t S = 0u, R = routed_gu_units(smem);
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd || (u & kDownFirst) != 0u) {
        // The GU phase's end: the first Down task (kDownFirst) or kTaskEnd (no Down task on this
        // CTA either), carried into the Down loop below as its first task (its done_task is the
        // Down loop's).
        if (sh_arr_blk >= 0) { // no GU unit on this CTA: the deferred shared block arrival now
          sh_block_arrive(args, arena, sh_arr_blk, tid, kShDownBf16);
          sh_arr_blk = -1;
        }
        if (pend.valid && pend.g.npad > kGuFoldClearNpad)
          gu_pend_flush(pend, arena, epoch, smem, tid, lane, warp, tmem, mma_g, true);
        dn_carry = u == kTaskEnd ? kTaskEnd : (u & ~kDownFirst);
        break;
      }
      uint32_t r;
      if (!unit_of_ticket(u, S, R, r)) {
        int q;
        const int e = group_expert(smem, int(r / 8u), q);
        const Group g = group_of(smem, e, q);
        const uint32_t acc_off = (gu_cnt++ & 1u) != 0u ? kGuSet1 : 0u; // alternating sets
        gu_unit_consumer(cons, args, arena, epoch, g, int(r % 8u), smem, tid, lane, warp, tmem,
                         mma_g, gsfull_g, sfa_g, bfull_g, pend, sh_arr_blk, acc_off);
        sh_arr_blk = -1; // made by its warps 1..3 (pend was not valid)
        pend.g = g;
        pend.acc = acc_off;
        pend.slab = int(r % 8u);
        pend.g1v = __ldg(args.g1 + e);
        pend.last = cons.item - 1u;
        pend.valid = true;
        pend.mma_done = false;
        pend.arrive_only = false;
        pend.gid = int(r / 8u);
        pend.gs = __ldg(args.down_input_global + e);
      }
      // (S = 0: no shared unit in this phase.)
      done_task();
    }
  }
  // The GU phase's smem (fold, B ring, shared-GU staging) is free: the Down image buffer, which
  // overlaps it, may now be filled by the producer's async-proxy copies (generic writes fenced).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    mbar_arrive(smem_u32(&gb_gudone_bar));
  if (tid == 0)
    stamp(args, arena, cta, 6);
  uint32_t fin_pre =
      kNoTicket; // tid 0: the FIN ticket the producer carries with the Down phase's kTaskEnd
  // DOWN units (whole routed units for groups 0 .. dn_gw - 1, halves for the rest when dn_hs == 1;
  // FIN waits dn_tok_pieces(smem, t, dn_gw) pieces per token)
  const uint32_t dn_hs = dn_half_shift(smem, n, shared);
  const uint32_t dn_gw = dn_whole_groups(smem, dn_hs);
  {
    const uint32_t S = shared_down_units(n, shared), R = routed_down_units(smem, dn_hs);
    uint32_t img_use = 0; // routed Down units staged by this CTA (gb_dnimg_bar phases)
    int sh_img_blk = -1; // the block whose shared Down image the staging rows hold (-1: none)
    bool sh_pending = false; // sh_img_blk's image was prefetched, its xq_bar phase not waited
    // The previous task's releases not yet issued (DnRel): a routed unit's token pieces and
    // / or a shared unit's block / slice words are issued by the next routed unit's idle warps 1..3
    // (dn_rel_issue), or posted by tid 0 to the release warp (warp 9, rel_post / rel_agent) right
    // before the next shared unit and at the phase end (all threads have passed the finished task's
    // closing barriers by then).
    DnRel rel;
    rel.list0 = 0u;
    rel.n = 0;
    rel.blk = -1;
    rel.sh_inc = 0u;
    uint32_t rel_k = 0u; // messages posted to the release warp (uniform; tid 0 posts)
    bool carried = true; // the first task came with the GU loop's end (task index k unchanged)
    for (;;) {
      uint32_t u;
      if (carried) {
        u = dn_carry;
        carried = false;
      } else {
        recv(u);
      }
      if (u == kTaskEnd) {
        if (pend.valid) { // no routed Down unit took the GU phase's pending epilogue / arrival
          if (pend.arrive_only) {
            gu_group_arrive(arena, pend, tid, kConsumerThreads, [] { consumer_sync(); });
            pend.valid = false;
          } else {
            gu_pend_flush(pend, arena, epoch, smem, tid, lane, warp, tmem, mma_g);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          }
        }
        // A prefetched shared image no shared unit consumed: its copy lands before the later
        // phases reuse the region (its xq_bar phase waited once).
        if (sh_pending) {
          mbar_wait(smem_u32(&gb_xq_bar), xq_use & 1u);
          ++xq_use;
          sh_pending = false;
        }
        // The pending releases (possibly none) and the end message, posted to the release warp
        // (every thread passed the finished task's closing barriers: done_task's).
        if (tid == 0)
          rel_post(rel, true, rel_k);
        ++rel_k;
        rel.n = 0;
        rel.blk = -1;
        // The CTA's FIN ticket, claimed by the producer with this kTaskEnd: read
        // from the task slot (written ahead of its tfull arrival, which this thread waited) before
        // the slot's release below.
        if (tid == 0)
          fin_pre = gb_task[k & 1u].aux;
        done_task();
        break;
      }
      uint32_t r;
      if (!down_unit_of_ticket(u, S, R, 4u * dn_gw, r)) {
        int gid, uj, ustride, nitems;
        dn_unit(r, dn_gw, gid, uj, ustride, nitems);
        int q;
        const int e = group_expert(smem, gid, q);
        const Group g = group_of(smem, e, q);
        // The shared Down image (one 64-token block: nblk == 1) is prefetched in the CTA's first
        // routed unit that carries no pending GU work, while no image is staged.
        const int sh_pf = (shared && nblk == 1 && !pend.valid && sh_img_blk < 0) ? 0 : -1;
        down_unit_consumer(cons, args, arena, g, uj, ustride, nitems, smem, tid, lane, warp, tmem,
                           mma_g, gsfull_g, sfa_g, bfull_g, smem_u32(&gb_dnimg_bar),
                           smem_u32(&gb_nin_bar[2]), img_use, rel, pend, epoch, sh_pf,
                           smem_u32(&gb_xq_bar));
        if (sh_pf >= 0) {
          sh_img_blk = sh_pf;
          sh_pending = true;
        }
        ++img_use;
        rel.list0 = g.list0;
        rel.n = g.n;
        rel.blk = -1;
      } else {
        // The block's image (shdown_unit_consumer waits its release: the block's shared GU units
        // are done). Block-major (unit r = page r % 112 of block r / 112): a block's 112 units
        // complete together, so its tokens' FIN tasks (which wait for the block's shared Down
        // units) can start before the later blocks' units run.
        const int page = sh_down_page(int(r % uint32_t(kDownPagesPerExpert)), args.rank),
                  blk = int(r / uint32_t(kDownPagesPerExpert));
        if (pend.valid) { // the GU phase's pending epilogue / arrival, before a shared unit
          if (pend.arrive_only) {
            gu_group_arrive(arena, pend, tid, kConsumerThreads, [] { consumer_sync(); });
            pend.valid = false;
          } else {
            // The shared unit's staging copy (async proxy, kShQOff) overwrites the fold: the
            // epilogue runs first and its generic fold accesses are fenced for that copy.
            gu_pend_flush(pend, arena, epoch, smem, tid, lane, warp, tmem, mma_g);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            consumer_sync();
          }
        }
        // The previous task's releases, posted to the release warp (warp 9) instead of being
        // issued on the consumers' path into the shared unit.
        if (rel.n > 0 || rel.blk >= 0) {
          if (tid == 0)
            rel_post(rel, false, rel_k);
          ++rel_k;
        }
        rel.n = 0;
        rel.blk = -1;
        shdown_unit_consumer<kRSlots, kRBytes, kShDownBf16>(
            cons, args, arena, page, blk, smem, tid, lane, warp, mma_g, sfa_g, smem_u32(&gb_xq_bar),
            xq_use, sh_img_blk, sh_pending);
        // Released by the next task after done_task's barrier (deferred, see above), which
        // follows every thread's sh_partial stores of this unit.
        rel.blk = blk;
        rel.sh_inc = sh_unit_slice_inc(page); // its page's slice field
      }
      done_task();
    }
  }
  // TMEM released here, behind the Down loop's last done_task barrier (every TMEM
  // access -- MMAs waited, drains / folds fenced by fence::before_thread_sync -- precedes it).
  if (warp == 1) { // the allocating warp (TABLE)
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                 "r"(moe::kTcCols)
                 : "memory");
  }
  if (tid == 0)
    stamp(args, arena, cta, 7);
  // FIN (tasks = N x P, P owner ranges per token) Single-claim FIN and OWNER phases (every N of
  // this segment): the CTA's OWNER ticket is claimed by warp 9's lane 0 (the release warp after its
  // last message) behind tid 0's FIN poll (fin_token) or, for a CTA without a FIN task, behind the
  // FIN loop (own[0]); tid 0 takes it from gb_own_pre (own[1]) before the OWNER loop. owner_early
  // is true at every N of this segment, so tid 0 makes no OWNER claim here (single claim per CTA:
  // warp 9's); the OWNER loop's own claims serve only a range without owner_early.
  const bool owner_early =
      n * tail_parts(n, kWorld) <= kGrid && n * tail_parts(n, kOwnerPartsMax) <= kGrid; // uniform
  bool fin_task = false;                                                   // uniform
  {
    const int P = tail_parts(n, kWorld);
    // tid 0: the prefetched ticket (fin_token has a consumer barrier after its loads); the first
    // one is the producer's claim carried with the Down phase's kTaskEnd (kNoTicket:
    // claimed here).
    uint32_t pre = fin_pre;
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : claim(arena, kCntFinTicket);
        pre = kNoTicket;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= n * P)
        break;
      if (tid == 0 && task + kGrid < n * P)
        pre = claim(arena, kCntFinTicket);
      const int t = task / P, p = task % P;
      // The task's owner slices o0 .. o1 - 1: one or two (kWorld = 8 over P = 4 .. 8 parts for
      // this segment's N), dispatched to fin_token's fixed-count instances (block-uniform branch:
      // every consumer thread takes the same instance and its barriers); any other count (other
      // P) runs the run-time instance.
      const int o0 = kWorld * p / P, o1 = kWorld * (p + 1) / P;
      const uint32_t pieces = dn_tok_pieces(smem, t, dn_gw);
      fin_task = true;
      if (o1 - o0 == 1)
        fin_token<1>(args, arena, epoch, t, o0, o1, tid, pieces, shared, owner_early);
      else if (o1 - o0 == 2)
        fin_token<2>(args, arena, epoch, t, o0, o1, tid, pieces, shared, owner_early);
      else
        fin_token<0>(args, arena, epoch, t, o0, o1, tid, pieces, shared, owner_early);
      // n P <= kGrid: one claim per CTA covers the tickets (no failing claim behind the task).
      if (n * P <= kGrid)
        break;
    }
  }
  // A CTA without a FIN task: its FIN loop's end is its last per-call access (the producer's FIN
  // claim preceded the kTaskEnd these threads received), so warp 9's claim follows it.
  if (tid == 0 && owner_early && !fin_task)
    mbar_arrive(smem_u32(&gb_own_bar[0]));
  if (tid == 0)
    stamp(args, arena, cta, 8);
  // (The consumers' grid wait is in owner_tok, behind the all-gather packets and ahead of the
  // hidden / output / aux stores, and behind the OWNER loop below for TAIL and the CTAs without an
  // OWNER task; the CTA's launch trigger is warp 10's at entry, behind its own wait.) OWNER (tasks
  // = N x P, P page ranges of the slice per token)
  delay_consumers(args.delay_ns, tid);
  // The CTA's failing claim of its last ticket loop of the call (OWNER, or TAIL on the call's last
  // layer) and that loop's task count: every CTA makes exactly one failing claim per loop (the
  // claim that ends it), so the failing claims of a loop return total .. total + kGrid - 1 and the
  // claim returning total + kGrid - 1 is the loop's last access of the call's counter set (see the
  // exit).
  int fail_word = 0, fail_total = 0;
  // Every thread's read of FIN's last broadcast ticket (gb_word) precedes tid 0's first OWNER
  // write of it.
  consumer_sync();
  {
    // At most kOwnerPartsMax = 2 page ranges per token (N = 16 / 24 / 32: 32 / 48 / 64 OWNER tasks
    // of seven pages): fewer CTAs hold an OWNER task at the call's end, so more of them leave right
    // behind their FIN task and the next receive kernel's CTAs land there early.
    const int P = tail_parts(n, kOwnerPartsMax);
    // tid 0: the prefetched ticket (owner_tok has a consumer barrier after its polls); the first
    // one is warp 9's claim (kNoTicket: claimed here).
    uint32_t pre = kNoTicket;
    if (owner_early && tid == 0) {
      mbar_wait(smem_u32(&gb_own_bar[1]), 0u);
      pre = gb_own_pre;
    }
    // The OWNER claims of a middle layer elect the resetting CTA (claim_acq_rel); on the call's
    // last layer TAIL's claims do (claim_acq_rel), and OWNER's are relaxed.
    const auto owner_claim = [&]() {
      return last_layer ? claim(arena, kCntOwnerTicket) : claim_acq_rel(arena, kCntOwnerTicket);
    };
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : owner_claim();
        pre = kNoTicket;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= n * P) {
        fail_word = task;
        fail_total = n * P;
        break;
      }
      if (tid == 0 && task + kGrid < n * P)
        pre = owner_claim();
      const int t = task / P, p = task % P;
      // The task's pages pg0 .. pg1 - 1: seven (14 pages over P = 2 parts at every N of this
      // segment), dispatched to owner_tok's fixed-count instances (block-uniform branch: every
      // consumer thread takes the same instance and its barriers); any other count runs the
      // run-time instance.
      const int pg0 = kDownPagesPerSlice * p / P, pg1 = kDownPagesPerSlice * (p + 1) / P;
      if (pg1 - pg0 == 7)
        owner_tok<7>(args, arena, epoch, t, pg0, pg1, smem, tid);
      else
        owner_tok<0>(args, arena, epoch, t, pg0, pg1, smem, tid);
      // n P <= kGrid: one claim per CTA covers the tickets; the CTA's claim is then its last
      // access of the line (see the exit: the claim returning kGrid - 1 elects the resetting CTA).
      if (n * P <= kGrid) {
        fail_word = task;
        fail_total = n * P;
        break;
      }
    }
  }
  // Every consumer thread's grid wait (a second one, returning at once, behind an
  // OWNER task's), ahead of TAIL's hidden / output / aux stores and of the CTA's exit; then the
  // launch trigger behind it (warp 10 triggered at entry already).
  fused_pred_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  if (tid == 0)
    stamp(args, arena, cta, 9);
  // TAIL (the call's last layer; tasks = N x P, P record ranges per token)
  if (last_layer) {
    // At most four record ranges per token (OWNER takes two): fewer TAIL tasks hold CTAs at the
    // call's end.
    const int P = tail_parts(n, 4);
    // Every thread's read of OWNER's last broadcast ticket (gb_word) precedes tid 0's first
    // TAIL write of it.
    consumer_sync();
    for (;;) {
      if (tid == 0)
        gb_word = claim_acq_rel(arena, kCntTailTicket);
      consumer_sync();
      const int task = int(gb_word);
      if (task >= n * P) {
        fail_word = task;
        fail_total = n * P;
        break;
      }
      const int t = task / P, p = task % P;
      tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
      consumer_sync();
      if (n * P <= kGrid) { // single claim per CTA (see OWNER)
        fail_word = task;
        fail_total = n * P;
        break;
      }
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 10);
  // Exit: the last CTA of the call resets the per-call lines of the request count's counter set for
  // the next call. Every CTA's last access of the per-call lines is its failing claim of the call's
  // last ticket loop (OWNER, or TAIL on the call's last layer; all of its FIN / Down / GU / front
  // counter accesses precede it in program order across the CTA's barriers, its producer thread
  // left after its Down claims and its FIN claim, and its release warp's (warp 9)
  // token / slice / block word reds are ordered before FIN acquires that precede FIN CTAs' claims,
  // see rel_agent / sh_rel_words), so the CTA whose failing claim returned total + kGrid - 1 -- the
  // last claim on that line, after every other CTA's failing claim -- is the call's last CTA to
  // touch the per-call lines: it resets them (a kCntExit-style scheme with the loop's own claim as
  // the arrival). Every CTA's claims of that loop are acq_rel: tid 0's claim_acq_rel RMWs, or
  // (the CTA's first OWNER claim on a middle layer) warp 9 lane 0's equivalent fence.acq_rel.gpu +
  // relaxed RMW + fence.acq_rel.gpu behind tid 0's FIN poll (own[0]), handed to tid 0 through
  // own[1] (the release covers the CTA's earlier accesses, the electing claim reads the end of the
  // line's release sequence), the electee's tid 0 fences (fence.acq_rel) once more and the clearing
  // threads are ordered after it by the consumer barrier behind that fence; they rely on no fence
  // of their own. kCntExit keeps its meaning (kGrid arrivals per call, monotonic): one arrival per
  // CTA, without a round trip on the exit path.
  consumer_sync();
  if (tid == 0)
    red_relaxed_gpu_add(cnt(arena, kCntExit), 1u);
  // INVARIANT: the reset below is correct only because the last loop's remaining work (owner_tok /
  // tail_tok, possibly still running in other CTAs when the electee resets) reads epoch-tagged
  // records (and NORM's acquired rows) and never touches the per-call counter rows; see the
  // INVARIANT at owner_tok.
  // Single-claim loop (fail_total <= kGrid): the CTAs' one claims return 0 .. kGrid - 1, the claim
  // returning kGrid - 1 is the line's last; otherwise every CTA's failing claim returns total ..
  // total + kGrid - 1 and the last one returns total + kGrid - 1. Relies on (i) every CTA running
  // the last loop and claiming its line exactly once (single-claim) or failing exactly once, (ii)
  // owner_tok / tail_tok touching no per-call counter line (the INVARIANT at owner_tok), (iii) the
  // producer thread's last per-call access (its Down claims, then its FIN claim)
  // preceding the kTaskEnd its consumers
  // received before their FIN / OWNER claims, (iv) the release warp's (warp 9) per-call accesses
  // -- the token words' red.release, the block word's red and the slice word's release pattern
  // (sh_rel_words: block red, fence.acq_rel, slice red) -- each preceding a FIN acquire (the
  // token's piece poll, its slice's field poll) that precedes the FIN CTA's OWNER / TAIL claims;
  // the release warp has no barrier to its own CTA's tid 0 and needs none.
  if (fail_word == (fail_total <= kGrid ? kGrid - 1 : fail_total + kGrid - 1)) { // uniform
    if (tid == 0)
      fence_acq_rel_gpu();
    consumer_sync();
    uint32_t *lines = cnt(arena, 0);
    for (int i = tid; i < kCntPerCall * int(m3moe::arena::kCounterLine / 4); i += kConsumerThreads)
      lines[i] = 0u;
    for (int i = tid; i < kTokCap; i += kConsumerThreads)
      down_tok_word(arena, i)[0] = 0u;
    for (int i = tid; i < (kTokCap + kRouterBlock - 1) / kRouterBlock; i += kConsumerThreads) {
      sh_blk_word(arena, i)[0] = 0u;
      sh_slice_word(arena, i)[0] = 0u;
    }
    for (int i = tid; i < arena::kDnImgGroupsCap; i += kConsumerThreads)
      group_done_word(arena, i)[0] = 0u;
    for (int i = tid; i < arena::kBlocksCap; i += kConsumerThreads)
      sh_q_word(arena, i)[0] = 0u;
    if (tid == 0)
      cnt(arena, kCntShGuEarly)[0] = 0u;
    if (tid < 5)
      cnt(arena, kCntNormN)[tid] = 0u; // words 0 .. 4 (per-tile n-row words)
    if (tid == 2)
      norm_tick_word(arena)[0] = 0u; // NORM's ticket word
    for (int i = tid; i < kRouteReps * kRouteRepLines * int(m3moe::arena::kCounterLine / 4);
         i += kConsumerThreads)
      cnt(arena, kCntRouteRep)[i] = 0u; // the route record replicas (lines 99 .. 126)
  }
}

} // namespace moeb
} // namespace m3moe
