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
//   DOWN    one unit per (expert, sibling slab, group): the 14 page pairs against the group's
//           h quantized to NVFP4 per (token, expert), FP32 partials into the token's slots; then
//           one unit per (shared-expert page, 64-token block).
//   FIN     one task per (token, owner slice): the four selections' partials weighted and summed
//           in selection order plus the shared expert's, as RS records to the owner rank.
//   OWNER   one task per (token, page pair of the owner slice): the eight ranks' records summed
//           in a fixed order, BF16, hidden / output rows, the all-gather packets.
//   TAIL    one task per (token, page pair of another owner's slice): the all-gather packets
//           into this rank's hidden / output rows.
// MXFP8 routed experts (nvfp4 == 0: the dense-FFN layers, E experts of MXFP8 pages, and the layers
// with MXFP8 routed experts and a shared expert, a form only this whole-range kernel serves) run
// the GU / DOWN phases as units over chunks of 64 tokens of the expert's list with the shared
// expert's page loops and the token-parallel layer's routed scale panels (rgu_unit_* /
// rdown_unit_*); every other phase is the same. A layer without a shared expert (sh_gu_pages ==
// sh_down_pages == nullptr: the dense-FFN layers of the served model, whose shared expert is zero)
// has no shared GU / Down units and FIN adds +0 in its place.
// Arithmetic: every SwiGLU and ROUTE sigmoid is sigmoid_f32 (moe_m3_quant.cuh: __fdiv_rn(1, 1 +
// expf(-x))). This root is the whole-range instance and the tolerance reference of the five
// request-count segment copies (moe_b*): each copy keeps the page formats and the record formats,
// but may order its sums and evaluate its activations differently (its file header says how), so
// a copy's results agree with this root within the MoE tolerance, not bitwise. The dense-FFN
// layers run the MXFP8 expert-major path here; the copies run them on a dense kernel of their own
// (moe_b2_4/include/sm103/moe_dense_body.cuh and its siblings), another algorithm for the layer.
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
constexpr uint32_t kTabCbaseOff = kTabMiscOff + 128; // [kExperts + 1] u32: 64-token chunks (MXFP8)
constexpr uint32_t kDynamicSmemBytes = kTabCbaseOff + (kExperts + 1) * 4;
static_assert(kDynamicSmemBytes <= 232448 - 4096,
              "expert-major smem fits beside the static arrays");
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
__device__ __forceinline__ uint32_t claim(uint8_t *arena, int id) {
  return atomicAdd(cnt(arena, id), 1u);
}
// Ticket loops of the consumers (NORM, ROUTE, PACK, FIN, OWNER): while at least kGrid tickets
// remain behind the current one (ticket + kGrid < total: only when the phase has more tasks than
// CTAs), tid 0 claims the CTA's next ticket right after reading the current one, so the claim's
// round trip overlaps the task instead of following it; in the last wave every claim is made after
// the task (one held ticket per CTA there, the phase's end unchanged). A prefetched ticket is the
// next one processed by the CTA (kNoTicket: none held). Every loop that prefetches has a consumer
// barrier between all threads' reads of the broadcast word and tid 0's next write of it.
constexpr uint32_t kNoTicket = 0xffffffffu;
__device__ __forceinline__ void count_release(uint8_t *arena, int id, uint32_t v) {
  red_release_gpu_add(cnt(arena, id), v);
}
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
// The per-call word of expert group gid (NVFP4) or 64-token chunk cid (MXFP8): its GU epilogues'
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
__device__ __forceinline__ void norm_token_n(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             uint8_t *smem, int tid, int lane, int warp,
                                             uint32_t nin_bar_s) {
  float *red = reinterpret_cast<float *>(smem + kRedOff);
  const bool active = tid < kG;
  float gamma_one[32];

  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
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

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint4 *>(smem + kNormResOff + elem0 * 2) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }

    fence_proxy_async();
  }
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

  if (tid == kG) {
    fence_proxy_async();
    bulk_s2g(a.residual_out + size_t(t) * kH, smem_u32(smem + kNormResOff), kH * 2);
    bulk_s2g_wait();
    // The Y bulk store is complete and visible to the async proxy before the norm stamp release.
    fence_proxy_async_global();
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

  norm_token_nvfp4_n(arena, t, z, n_amax, red, tid, lane, warp, active);
  consumer_sync();
  if (tid == 0) {
    fence_proxy_async_global(); // the release follows the Y store across the barrier
    Stamp::at(arena, norm_token_stamp(t)).publish(epoch);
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
// The eight owners' records of the token (ia::inbox2_off) into the x row at kNormXOff (records are
// polled on the epoch tag); the call's last layer also stores the other owners' slices into
// attn_out (this rank's slice is the attention kernel's).
__device__ __forceinline__ void norm_row_n(const Args &a, uint32_t epoch, int t, uint8_t *smem,
                                           int tid, bool out_slices) {
  constexpr int kRecs = ia::kAgRecPerTok, kGrp = ia::kAgRecPerGroup;
  constexpr int kTotal = kWorld * kRecs;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  const uint8_t *addr[kPer];
  int elem[kPer], rec[kPer];
  uint32_t valid = 0u, remote = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int owner = i / kRecs, r = i - owner * kRecs;
    const int g = r / kGrp;
    addr[j] = a.ia_arena + ia::inbox2_off(epoch, owner, t, r);
    elem[j] = owner * ia::kOwnerRows + g * 32 + (r - g * kGrp) * 6;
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

// The NORM phase on the consumer warps: tokens claimed one at a time (kCntNormTicket); per token
// the residual row is bulk-copied by tid 0 (nin_bar + 8), the attention row decoded by all, then
// norm_token_n. The residual rows are released by the attention kernel's X-ready counter lines of
// the call's request count's set (ia::x_ready_arrivals(N) arrivals per call on each replica line;
// the IA arena carries the same use count as this arena).
__device__ __forceinline__ void phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                           int warp, uint32_t nin_bar_s, uint32_t *task_word,
                                           bool last_layer) {
  const int n = a.tokens;
  uint32_t pre = kNoTicket; // tid 0: the prefetched ticket
  if (tid == 0) {
    // The first ticket is claimed before the X-ready poll (its atomic round trip overlaps the
    // poll): an atomic on this grid's own per-call ticket line (pre-wait rule: records, counters
    // and smem of its own grid), whose reset by the slot's previous user completed before this
    // kernel started (its predecessor-but-one has completed at start).
    pre = claim(arena, kCntNormTicket);
    // X rows released (every replica line; the first suffices).
    const uint32_t *line =
        reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(a.requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    while (static_cast<int32_t>(ld_relaxed_gpu(line) - ia::x_ready_arrivals(n) * epoch_b) < 0)
      __nanosleep(64);
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  mbar_wait(nin_bar_s + 16, 0); // gamma landed
  uint32_t use = 0;
  for (;;) {
    if (tid == 0) {
      *task_word = pre != kNoTicket ? pre : claim(arena, kCntNormTicket);
      pre = kNoTicket;
    }
    consumer_sync();
    const int t = int(*task_word);
    if (t >= n)
      break;
    if (tid == 0 && t + kGrid < n)
      pre = claim(arena, kCntNormTicket);
    if (tid == 0) {
      mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
      bulk_g2s(smem_u32(smem + kNormResOff), a.residual_in + size_t(t) * kH, kH * 2, nin_bar_s + 8);
    }
    norm_row_n(a, epoch, t, smem, tid, last_layer);
    consumer_sync();
    mbar_wait(nin_bar_s + 8, use & 1u);
    ++use;
    norm_token_n(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s);
    consumer_sync();
  }
}

// ---- ROUTER job: expert tile, K split, block of 64 tokens -------------------------------------
// The token-parallel layer's router_split per token tile: the two router pages of (tile, split) sit
// in ring slots 0 / 1 (loaded by the producer for the job), the eight tokens' BF16 n rows of the
// split's K range are staged into one of two buffers at kBigOff (pitch kRtPitch per token: 900
// words, 4 banks apart like the pair pitch of router_b_frags), tile k + 1's copies in flight while
// tile k computes (buffer / barrier g & 1 for the CTA's g-th staged tile, parity (g >> 1) & 1), and
// the per-(token, expert) partial logits go to the tagged record plane [token][split][expert].
constexpr uint32_t kRtPitch = uint32_t(kRouterK) * 2u + 16u;    // 3600
constexpr uint32_t kRtBufBytes = uint32_t(kTokTile) * kRtPitch; // 28800
static_assert((kRtPitch / 4u) % 32u == 4u && kRtPitch % 16u == 0u && kRtBufBytes % 16u == 0u &&
                  moe::kBigOff + 2u * kRtBufBytes <= moe::kBigOff + moe::kBigBytes,
              "two router staging buffers fit the big region, bank-spread token rows");
__device__ __forceinline__ void router_block(const Args &a, uint8_t *arena, uint32_t epoch,
                                             uint32_t job, uint8_t *smem, int tid, int lane,
                                             int warp, const Ring &ring, uint32_t item0,
                                             uint32_t rt_bar_s, uint32_t &nrow_use) {
  const int blocks = (a.tokens + kRouterBlock - 1) / kRouterBlock;
  const int blk = int(job) % blocks, tj = int(job) / blocks; // (tile, split) job index 0..95
  const int tile = tj >> 2, split = tj & 3;
  const int t0 = blk * kRouterBlock, t1 = min(t0 + kRouterBlock, a.tokens);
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
  stage(t0);
  // The A fragments of the four pages are the same for every token tile of the job: loaded once.
  uint4 af0[7], af1[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    af0[i] = router_a_frag(page_s[0], warp * 7 + i, lane);
    af1[i] = router_a_frag(page_s[1], warp * 7 + i, lane);
  }
#pragma unroll 1
  for (int tt = t0; tt < t1; tt += kTokTile) {
    if (tt + kTokTile < t1)
      stage(tt + kTokTile);
    const uint32_t gi = nrow_use + uint32_t((tt - t0) / kTokTile), buf = gi & 1u;
    mbar_wait(rt_bar_s + 8u * buf, (gi >> 1) & 1u);
    // B fragments: the eight tokens' BF16 pairs of the split's K range (token tk = lane / 4).
    uint32_t b0[2][7], b1[2][7];
    {
      const int tk = lane >> 2;
      const uint32_t xrow = raw_s + moe::kBigOff + buf * kRtBufBytes + uint32_t(tk) * kRtPitch;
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
    router_store_partial(fold, warp, lane, acc);
    consumer_sync();
    if (tid < kTokTile * kRouterTileExperts) {
      const int k = tid >> 4, e = tid & 15;
      const float v = router_fold_partial(fold, k, e);
      router_record_store(
          reinterpret_cast<uint64_t *>(arena + arena::router_part_off(split, tt + k)) +
              tile * kRouterTileExperts + e,
          v, epoch);
    }
    consumer_sync();
  }
  nrow_use += uint32_t((t1 - t0) / kTokTile);
}

// ---- ROUTE task: token t's top-4 from the four split records -----------------------------------
// The token-parallel layer's route_token on the N-token planes; the route record {ids01, ids23, w0,
// epoch} {w1, w2, w3, epoch} and route_ids[t].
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
  }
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
  uint32_t *count = reinterpret_cast<uint32_t *>(smem + kTabCountOff);
  uint32_t *eoff = reinterpret_cast<uint32_t *>(smem + kTabEoffOff);
  uint32_t *gbase = reinterpret_cast<uint32_t *>(smem + kTabGbaseOff);
  uint32_t *sb = reinterpret_cast<uint32_t *>(smem + kTabSbOff);
  uint32_t *cbase = reinterpret_cast<uint32_t *>(smem + kTabCbaseOff);
  uint16_t *list = reinterpret_cast<uint16_t *>(smem + kTabListOff);
  uint16_t *pos = reinterpret_cast<uint16_t *>(smem + kTabPosOff);
  uint16_t *ent = reinterpret_cast<uint16_t *>(smem + kTabEntOff);
  const int n = a.tokens, entries = kTopExperts * n;
  for (int e = tid; e < kExperts; e += kConsumerThreads)
    count[e] = 0u;
  consumer_sync();
  for (int t = tid; t < n; t += kConsumerThreads) {
    // The token's first route record (ids), polled on its tag (written by the token's ROUTE task in
    // this call).
    uint32_t a0, a1, a2;
    wait_rec(arena + arena::route_off(t), epoch, a0, a1, a2);
    const int ids[4] = {int(a0 & 0xffffu), int(a0 >> 16), int(a1 & 0xffffu), int(a1 >> 16)};
#pragma unroll
    for (int s = 0; s < kTopExperts; ++s) {
      ent[kTopExperts * t + s] = uint16_t(ids[s]);
      atomicAdd(count + ids[s], 1u);
    }
  }
  consumer_sync();
  // Prefix sums over the 384 experts on four warps (three consecutive experts per thread): list
  // offsets, group ids, packed sub-blocks, 64-token chunks. Each thread's three-expert sums are
  // scanned inside its warp and the warp totals (kTabMiscOff, [warp][4]) added after the barrier
  // that also closes the segment counts below; the sums are integers, so every offset equals the
  // sequential scan's.
  constexpr int kScanPer = 3, kScanThreads = kExperts / kScanPer; // 128
  static_assert(kScanThreads * kScanPer == kExperts && kScanThreads % 32 == 0 &&
                    kScanThreads <= kConsumerThreads && 4 * (kScanThreads / 32) * 4 <= 128,
                "the expert scan: whole warps, the warp totals fit kTabMisc");
  uint32_t *wtot = reinterpret_cast<uint32_t *>(smem + kTabMiscOff);
  uint32_t cc[kScanPer];
  uint32_t cl = 0, gl = 0, sl = 0, kl = 0, cp = 0, gp = 0, sp = 0, kp = 0;
  if (tid < kScanThreads) {
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const uint32_t c = count[kScanPer * tid + i];
      cc[i] = c;
      cl += c;
      gl += (c + kGroupCap - 1) / kGroupCap;
      sl += (c + 7u) / 8u;
      kl += (c + kRouterBlock - 1) / kRouterBlock;
    }
    cp = cl;
    gp = gl;
    sp = sl;
    kp = kl;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t cx = __shfl_up_sync(0xffffffffu, cp, o),
                     gx = __shfl_up_sync(0xffffffffu, gp, o),
                     sx = __shfl_up_sync(0xffffffffu, sp, o),
                     kx = __shfl_up_sync(0xffffffffu, kp, o);
      if (lane >= o) {
        cp += cx;
        gp += gx;
        sp += sx;
        kp += kx;
      }
    }
    if (lane == 31) {
      wtot[4 * warp + 0] = cp;
      wtot[4 * warp + 1] = gp;
      wtot[4 * warp + 2] = sp;
      wtot[4 * warp + 3] = kp;
    }
  }
  // Stable fill in two passes over kConsumerWarps segments of the entries (one warp each, the
  // ring is idle here and holds the per-segment expert counts): the counts, their exclusive
  // prefix over the segments behind eoff[e], then each entry's position = its segment's running
  // cursor + its rank among the lanes of its chunk with the same expert. The segment counts depend
  // on ent[] only, so they share the scan's barrier.
  uint32_t *seg = reinterpret_cast<uint32_t *>(smem + moe::kRingOff) + warp * kExperts;
  const int seg_len = (entries + kConsumerWarps - 1) / kConsumerWarps;
  const int i0 = warp * seg_len, i1 = min(entries, i0 + seg_len);
  const uint32_t lt = (1u << lane) - 1u;
  for (int e = lane; e < kExperts; e += 32)
    seg[e] = 0u;
  __syncwarp();
  for (int c = i0; c < i1; c += 32) {
    const int i = c + lane;
    const uint32_t e = i < i1 ? uint32_t(ent[i]) : 0xffffffffu;
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
    if (i < i1 && (peers & lt) == 0u)
      seg[e] += uint32_t(__popc(peers));
    __syncwarp();
  }
  consumer_sync();
  // The scan's second half on the same threads: the warp totals of the lower warps, then per expert
  // its four offsets and its segment cursors (eoff[e] + the counts of the lower segments).
  if (tid < kScanThreads) {
    uint32_t cr = cp - cl, gr = gp - gl, sr = sp - sl, kr = kp - kl;
#pragma unroll 1
    for (int w = 0; w < warp; ++w) {
      cr += wtot[4 * w + 0];
      gr += wtot[4 * w + 1];
      sr += wtot[4 * w + 2];
      kr += wtot[4 * w + 3];
    }
#pragma unroll
    for (int i = 0; i < kScanPer; ++i) {
      const int e = kScanPer * tid + i;
      const uint32_t c = cc[i];
      eoff[e] = cr;
      gbase[e] = gr;
      sb[e] = sr;
      cbase[e] = kr;
      uint32_t running = cr;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        uint32_t *cell = reinterpret_cast<uint32_t *>(smem + moe::kRingOff) + w * kExperts + e;
        const uint32_t sc = *cell;
        *cell = running;
        running += sc;
      }
      cr += c;
      gr += (c + kGroupCap - 1) / kGroupCap;
      sr += (c + 7u) / 8u;
      kr += (c + kRouterBlock - 1) / kRouterBlock;
    }
    if (tid == kScanThreads - 1) {
      eoff[kExperts] = cr;
      gbase[kExperts] = gr;
      sb[kExperts] = sr;
      cbase[kExperts] = kr;
      // The per-call group / chunk words and the Down B images are laid out for the routing bounds
      // of the token capacity (moe_m3_abi.h: sum_e ceil(n_e / 32) <= kDnImgGroupsCap, sum_e
      // ceil(n_e / 64) <= kDnChunksCap).
      if (gr > uint32_t(arena::kDnImgGroupsCap) || kr > uint32_t(arena::kDnChunksCap) ||
          sr > uint32_t(arena::packed_subblocks_cap(kTokCap)))
        __trap();
    }
  }
  consumer_sync();
  for (int c = i0; c < i1; c += 32) {
    const int i = c + lane;
    const uint32_t e = i < i1 ? uint32_t(ent[i]) : 0xffffffffu;
    const uint32_t peers = __match_any_sync(0xffffffffu, e);
    if (i < i1) {
      const uint32_t j = seg[e] + uint32_t(__popc(peers & lt));
      list[j] = uint16_t(i);
      pos[i] = uint16_t(j - eoff[e]);
    }
    __syncwarp();
    if (i < i1 && (peers & lt) == 0u)
      seg[e] += uint32_t(__popc(peers));
    __syncwarp();
  }
  // The segment cursors' ring bytes are refilled by the producer's bulk copies (async proxy) right
  // behind the table barrier (the GU phase does not wait for PACK first): every writer fences its
  // generic stores before the barrier.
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
// The expert of global group id gid (binary search over gbase) and its index within the expert.
__device__ __forceinline__ int group_expert(const uint8_t *smem, int gid, int &q) {
  const uint32_t *gbase = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff);
  int lo = 0, hi = kExperts; // gbase[lo] <= gid < gbase[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (gbase[mid] <= uint32_t(gid))
      lo = mid;
    else
      hi = mid;
  }
  q = gid - int(gbase[lo]);
  return lo;
}
// Chunk c of expert e (MXFP8 units): up to kRouterBlock tokens of the expert's list.
struct Chunk {
  int e, c, n;
  uint32_t list0;
};
__device__ __forceinline__ Chunk chunk_of(const uint8_t *smem, int e, int c) {
  const uint32_t *eoff = reinterpret_cast<const uint32_t *>(smem + kTabEoffOff);
  Chunk ch;
  ch.e = e;
  ch.c = c;
  ch.n = min(kRouterBlock, int(eoff[e + 1] - eoff[e]) - c * kRouterBlock);
  ch.list0 = eoff[e] + uint32_t(c * kRouterBlock);
  return ch;
}
__device__ __forceinline__ int chunk_expert(const uint8_t *smem, int cid, int &c) {
  const uint32_t *cbase = reinterpret_cast<const uint32_t *>(smem + kTabCbaseOff);
  int lo = 0, hi = kExperts; // cbase[lo] <= cid < cbase[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (cbase[mid] <= uint32_t(cid))
      lo = mid;
    else
      hi = mid;
  }
  c = cid - int(cbase[lo]);
  return lo;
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
__device__ __forceinline__ void pack_chunk_addr(uint8_t *arena, const uint8_t *smem, int i, int ch,
                                                const uint8_t *&src, uint8_t *&dst) {
  const uint16_t *ent = reinterpret_cast<const uint16_t *>(smem + kTabEntOff);
  const uint16_t *pos = reinterpret_cast<const uint16_t *>(smem + kTabPosOff);
  const int t = i / kTopExperts;
  const int e = ent[i], j_all = pos[i];
  const int q = j_all / kGroupCap, j = j_all % kGroupCap;
  const Group g = group_of(smem, e, q);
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
}
// The entries i0 .. i0 + count - 1 (count <= kPackBatch) of one PACK ticket: every thread's chunk
// of every entry is loaded (ld.global.cg: the xq4 rows were released by kCntNormDone, acquired
// before ROUTER) before any is stored.
__device__ __forceinline__ void pack_batch(uint8_t *arena, const uint8_t *smem, int i0, int count,
                                           int tid) {
  uint4 v[kPackBatch];
  uint8_t *dst[kPackBatch];
#pragma unroll
  for (int u = 0; u < kPackBatch; ++u) {
    dst[u] = nullptr;
    if (u < count && tid < kPackChunks) {
      const uint8_t *src;
      pack_chunk_addr(arena, smem, i0 + u, tid, src, dst[u]);
      if (tid < kPackChunks - 1)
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
// npad x 128 B per page into a four-slot B ring at kBigOff): K64 group grp of the page is the
// descriptor start + grp npad 16 with LBO 64 npad (the two K32 planes), SBO 128, and the same
// planes read from the start with N = 4 npad are the "stacked" B whose row grp npad + j is token
// j's K64 group grp. Scale factors: SFA per page as in the token-parallel layer's gate_up_slab4,
// SFB per page as well: the page's npad x 16-B SFB block (packed K-page-major by PACK) rides with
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
// TMEM: acc [0, 32), rem [32, 32 + 4 npad), SFA banks [160, 288), SFB banks [288, 352) (4 x 16);
// [352, 512) unused by the GU.
constexpr uint32_t kGuAccCol = 0;
constexpr uint32_t kGuRemCol = kGroupCap;                                          // 32 + npad g
constexpr uint32_t kGuSfaCol = kGroupCap * 5;                                      // 160
constexpr uint32_t kGuSfbCol = kGuSfaCol + uint32_t(kRingSlots) * moe::kTcSfaBank; // 288
constexpr uint32_t kGuSfbBank = 16u;                             // columns per ring slot
constexpr uint32_t kGuRemSfbOff = 2u * uint32_t(kGuTcGroups);    // 8: the stacked SFB columns
constexpr uint32_t kGuSfbSlotOff = kGuPage4Bytes;                // SFB block in the slot tail
constexpr uint32_t kBRingOff = moe::kBigOff;                     // 4 x 4 KB B slots
constexpr uint32_t kBSlotBytes = uint32_t(kGroupCap) * 128u;     // npad x 128 B <= 4 KB
constexpr uint32_t kGuFoldOff = moe::kBigOff + 4u * kBSlotBytes; // [256 rows][npad + 1] f32
// Fold row pitch npad + 1 (odd): the drain's lanes (one row each) and the SwiGLU's tokens hit
// distinct banks (with a pitch of npad, a multiple of 8, the drain stores conflict up to 32-way).
__device__ __forceinline__ int gu_fold_pitch(int npad) { return npad + 1; }
static_assert(kGuSfbCol + uint32_t(kRingSlots) * kGuSfbBank <= moe::kTcCols &&
                  kGuRemSfbOff + 4u <= kGuSfbBank && kGuRemCol + 4u * kGroupCap <= kGuSfaCol &&
                  (kGuSfbCol + kGuRemSfbOff) % 4u == 0u && kGuSfbBank % 4u == 0u,
              "GU TMEM: acc, the stacked remainder, SFA banks, SFB banks (stacked SFB 4-aligned)");
static_assert(kGuSfbSlotOff % 16u == 0u &&
                  kGuSfbSlotOff + uint32_t(kGroupCap) * 16u <= kRingSlotBytes,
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
// Producer side of a GU unit: 28 ring items (the slab's pages) with the token-parallel layer's GU
// barrier set (codes on full, scales on gsfull; refills behind sfa / mma of item - 4), and the
// B block of each page into B slot kp % 4 (bfull[slot]; refills behind mma of item - 4 like the
// codes, since the page's MMAs read both). item0: the unit's first ring item.
// The producer claims its next ticket kClaimAhead items before the end of a routed unit (at the
// start of the other units), so the claim's round trip overlaps the unit's last copies instead of
// stalling the ring between units; the ticket is only used after the unit's copies are issued.
constexpr int kClaimAhead = 6;
__device__ __forceinline__ void gu_unit_producer(Producer &prod, const Args &a, const Group &g,
                                                 int slab, uint32_t mma_bar_s,
                                                 uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                                                 uint32_t bfull_bar_s, uint8_t *smem,
                                                 uint8_t *arena, uint32_t &next) {
  constexpr uint32_t kCodes = kGuPage4PayloadBytes, kScales = kGuPage4Bytes - kGuPage4PayloadBytes;
  const uint8_t *ebase = a.gu_pages + size_t(g.e) * kGuExpert4Bytes;
  const uint8_t *bbase = arena + g.packed;
  const uint32_t bbytes = uint32_t(g.npad) * 128u;
  const uint32_t sfbbytes = uint32_t(g.npad) * 16u;
  const uint8_t *sfbbase = bbase + size_t(g.npad) * (kH / 2);
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (int kp = 0; kp < kGuTcPages; ++kp) {
    if (kp == kGuTcPages - kClaimAhead)
      next = claim(arena, kCntGuTicket);
    const uint32_t item = item0 + uint32_t(kp);
    const uint32_t slot = item % uint32_t(kRingSlots);
    const uint32_t full = prod.ring.full_s + slot * 8u, sfull = gsfull_bar_s + slot * 8u;
    const uint32_t bfull = bfull_bar_s + slot * 8u;
    const uint32_t dst = prod.ring.ring_s + slot * kRingSlotBytes;
    const uint8_t *page = ebase + size_t(kGuTcSlabs * kp + slab) * kGuPage4Bytes;
    // Slot reuse: the previous occupant of ring slot `slot` (this unit's page kp - 4 or an earlier
    // unit's last pages) has been read once its sfa (scales, SFB tail) / mma (codes, B) barriers
    // completed the use before; a fresh slot's barriers pass on the fresh parity.
    const uint32_t use = item / uint32_t(kRingSlots);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    // The page's A scales and its B scale block (the group's K page kp SFB) on gsfull.
    mbar_arrive_expect_tx(sfull, kScales + sfbbytes);
    bulk_g2s_hint(dst + kGuPage4PayloadBytes, page + kGuPage4PayloadBytes, kScales, sfull,
                  prod.policy);
    bulk_g2s(dst + kGuSfbSlotOff, sfbbase + size_t(kp) * sfbbytes, sfbbytes, sfull);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(full, kCodes);
    bulk_g2s_hint(dst, page, kCodes, full, prod.policy);
    mbar_arrive_expect_tx(bfull, bbytes);
    bulk_g2s(smem_u32(smem + kBRingOff) + slot * kBSlotBytes, bbase + size_t(kp) * bbytes, bbytes,
             bfull);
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
  const float *st =
      reinterpret_cast<const float *>(arena + g.packed + size_t(g.npad) * (kH / 2 + kG16));
  for (int task = t0; task < g.n * 5; task += nthreads) {
    const int j = task / 5, c = task % 5;
    const float sg = __fmul_rn(st[j], g1v);
    const int ent = list[g.list0 + j];
    const int tok = ent >> 2, sel = ent & 3;
    float h[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int ch = 16 * c + m;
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
    uint8_t *recs = arena + arena::hrec_off(tok, sel) + size_t(5 * slab + c) * 6 * 16;
#pragma unroll
    for (int r = 0; r < 6; ++r)
      routed_act_store(recs + r * 16, h[3 * r], r < 5 ? h[3 * r + 1] : 0.f,
                       r < 5 ? h[3 * r + 2] : 0.f, epoch);
    // The same 16 values (BF16-exact) into the compact row of list position list0 + j (the Down
    // units' B source, arena kHBuf).
    uint32_t hb[8];
#pragma unroll
    for (int m = 0; m < 8; ++m)
      hb[m] =
          uint32_t(f32_to_bf16_bits(h[2 * m])) | (uint32_t(f32_to_bf16_bits(h[2 * m + 1])) << 16);
    uint4 *hrow = reinterpret_cast<uint4 *>(arena + arena::h_row_off(g.list0 + uint32_t(j)) +
                                            size_t(kGuTcSlabChannels * slab + 16 * c) * 2);
    hrow[0] = make_uint4(hb[0], hb[1], hb[2], hb[3]);
    hrow[1] = make_uint4(hb[4], hb[5], hb[6], hb[7]);
  }
}
static_assert(arena::kHBufRowBytes == 8u * 10u * 16u, "eight 160-B parts of a compact row");
__device__ __forceinline__ void group_img_quant(uint8_t *arena, const Group &g, int gid, float gs,
                                                int t0, int nthreads) {
  uint8_t *img = arena + arena::dn_img_off(gid);
  constexpr int kHalves = kRoutedF / 8; // 80
  constexpr int kQBatch = 4;            // tasks' loads in flight per thread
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
// inside the next routed unit (gu_unit_consumer) or in gu_pend_flush (before a shared-expert unit
// and at the end of the GU phase). `valid` is uniform over the consumer threads.
struct GuPend {
  Group g;
  int slab;
  float g1v;
  uint32_t last; // the unit's last ring item: mma[last % 4] phase last / 4 retires all its MMAs
  bool valid;
  bool mma_done; // its MMAs were observed retired (gu_pend_quiesce): no further wait on `last`
  int gid;       // the group's global id (group word)
  float gs;      // Down input global scale for this expert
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
  if (t0 == 0)
    gb_lastarr = atom_add_acq_rel_gpu(group_done_word(arena, pend.gid), 1u);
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
    // passes above (this thread range, complete before the barrier).
    const int pk_lines = pend.g.npad * (kPackRowBytes / 128),
              h_lines = pend.g.n * int(arena::kHBufRowBytes / 128);
    const uint8_t *pk = arena + pend.g.packed, *hr = arena + arena::h_row_off(pend.g.list0);
    for (int i = t0; i < pk_lines + h_lines; i += nthreads)
      l2_discard(i < pk_lines ? pk + size_t(i) * 128u : hr + size_t(i - pk_lines) * 128u);
  }
}
// The pending unit's whole epilogue on all consumer threads.
__device__ __forceinline__ void gu_pend_flush(GuPend &pend, uint8_t *arena, uint32_t epoch,
                                              uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t tmem, uint32_t mma_bar_s) {
  if (!pend.valid)
    return;
  if (tid == 0) {
    if (!pend.mma_done)
      mbar_wait(mma_bar_s + (pend.last % uint32_t(kRingSlots)) * 8u,
                (pend.last / uint32_t(kRingSlots)) & 1u);
    tc_fence_before();
  }
  consumer_sync();
  tc_fence_after();
  if (warp < 4)
    gu_fold_quarter(pend.g, smem, tmem, warp, lane);
  tc_fence_before();
  consumer_sync();
  gu_swiglu(arena, epoch, pend.g, pend.slab, pend.g1v, smem, tid, kConsumerThreads);
  consumer_sync();
  gu_group_arrive(arena, pend, tid, kConsumerThreads, [] { consumer_sync(); });
  pend.valid = false;
}
// Before a shared-expert GU unit (mma.sync, no TMEM; its xq rows overwrite the B ring at kBigOff):
// the pending unit's MMAs are waited for (they read the B ring), its accumulators stay in TMEM and
// its epilogue stays pending. mma_done records the wait: the shared unit's ring items advance the
// mma barriers, so `last`'s phase must not be waited on again.
__device__ __forceinline__ void gu_pend_quiesce(GuPend &pend, int tid, uint32_t mma_bar_s) {
  if (!pend.valid || pend.mma_done)
    return;
  if (tid == 0) {
    mbar_wait(mma_bar_s + (pend.last % uint32_t(kRingSlots)) * 8u,
              (pend.last / uint32_t(kRingSlots)) & 1u);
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
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  const uint32_t bring = smem_u32(smem + kBRingOff);
  tc_fence_after();
  if (tid == 0) {
    const uint32_t lbo_b = uint32_t(g.npad) * 64u;     // the two K32 planes of a B page
    const uint32_t grp_b = uint32_t(g.npad) * 16u;     // K64 group stride within a plane
    const uint32_t idesc_rem = idesc_nvf4(4 * g.npad); // the stacked remainder: N = 4 npad
#pragma unroll 1
    for (int kp = 0; kp < kGuTcPages; ++kp) {
      const uint32_t item = item0 + uint32_t(kp);
      const uint32_t slot = item % uint32_t(kRingSlots), ph = (item / uint32_t(kRingSlots)) & 1u;
      const uint32_t page = cons.ring.ring_s + slot * kRingSlotBytes;
      const uint32_t sfa = tmem + kGuSfaCol + slot * kTcSfaBank;
      const uint32_t bslot = bring + slot * kBSlotBytes;
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      mbar_wait(cons.ring.full_s + slot * 8u, ph);
      mbar_wait(bfull_bar_s + slot * 8u, ph);
      tc_fence_after();
      const uint32_t sfb = tmem + kGuSfbCol + kGuSfbBank * slot;
#pragma unroll
      for (int grp = 0; grp < kGuTcGroups; ++grp) {
        const uint64_t ad = tc_desc(page + 2u * uint32_t(grp) * kGuT0Lbo, kGuT0Lbo, 128u);
        const uint64_t bd = tc_desc(bslot + uint32_t(grp) * grp_b, lbo_b, 128u);
        tc_mma_nvf4_n(tmem + kGuAccCol, ad, bd, idesc, sfa + 4u * uint32_t(grp),
                      sfb + 2u * uint32_t(grp), uint32_t((kp | grp) != 0));
      }
      // The remainder tile against the stacked B (column block grp = K64 group grp).
      tc_mma_nvf4_n(tmem + kGuRemCol, tc_desc(page + kGuRemOff, kGuT0Lbo, 128u),
                    tc_desc(bslot, lbo_b, 128u), idesc_rem, sfa + 16u, sfb + kGuRemSfbOff,
                    uint32_t(kp != 0));
      tc_commit(mma_bar_s + slot * 8u);
    }
    tc_fence_before();
  } else if (warp >= 4) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    if (pend.valid) {
      // The pending unit's accumulators (its last MMA retired) -> fold rows of lane quarter
      // warp & 3, then hand the fold to warps 1..3. Done before this unit's page-0 SFA arrive,
      // so the issuer's first MMA (overwriting acc / rem) follows these tcgen05.ld.
      if (!pend.mma_done)
        mbar_wait(mma_bar_s + (pend.last % uint32_t(kRingSlots)) * 8u,
                  (pend.last / uint32_t(kRingSlots)) & 1u);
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
      const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
      mbar_wait(gsfull_bar_s + slot * 8u, use & 1u);
      if (use > 0u)
        mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u); // the slot's SFA / SFB banks are free
      tc_fence_after();
      const uint32_t slot_s = cons.ring.ring_s + slot * kRingSlotBytes;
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
    // then its arrival on the group word (the three warps' compact rows stored: barrier 6).
    if (pend.valid) {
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
constexpr uint32_t kDnSfaCol = kGroupCap * 4;                                      // 128
constexpr uint32_t kDnSfbCol = kDnSfaCol + uint32_t(kRingSlots) * moe::kTcSfaBank; // 256
static_assert(kDnImgSmemOff + uint32_t(arena::kDnImgBytes) <= moe::kBigOff + moe::kBigBytes &&
                  kDnImgSmemOff % 128u == 0u,
              "the Down image buffer fits the big region");
// The second Down image buffer (routed NVFP4 Down units alternate buffers: unit u of the CTA uses
// buffer u & 1, so the next unit's image is copied while this unit's MMAs read the other one):
// right behind the first, across the end of the big region into the fold region, below the Down
// fold banks (kDnFoldOff, the fold region's top).
constexpr uint32_t kDnImgSmemOff1 = kDnImgSmemOff + uint32_t(arena::kDnImgBytes);
static_assert(kDnImgSmemOff1 % 128u == 0u, "the second Down image buffer is 128-B aligned");
static_assert(kDnSfbCol + 2u * (kRoutedF / 64) <= moe::kTcCols, "Down TMEM");
__shared__ float gb_alpha2;
// Releases of a finished Down task deferred past its closing barriers: the routed unit's tokens
// (list positions list0 .. list0 + n - 1: one piece each on down_tok_word) and / or a shared unit's
// block word (blk >= 0). Every store they publish (the unit's partial / sh_partial rows) precedes
// the unit's closing consumer barrier and done_task's.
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
    red_release_gpu_add(sh_blk_word(arena, rel.blk), 1u);
}

__device__ __forceinline__ void
down_unit_producer(Producer &prod, const Args &a, const Group &g, int gid, int sib, int first,
                   int nitems, uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                   uint32_t bfull_bar_s, uint8_t *arena, uint32_t img_s, uint32_t img_bar_s,
                   uint32_t gudone_bar_s, bool &gudone_seen, uint32_t &next) {
  constexpr uint32_t kCodes = kDownItem4ScaleOff, kScales = kDownItem4Bytes - kDownItem4ScaleOff;
  const uint8_t *cursor = a.down_pages + size_t(g.e) * kDownExpert4Bytes +
                          (size_t(sib) * kDownItems4PerSlab + size_t(first)) * kDownItem4Bytes;
  const uint32_t item0 = prod.item;
  uint32_t *const gdw = group_done_word(arena, gid);
  uint32_t gd = ld_relaxed_gpu(gdw); // consumed after item 1 at the earliest (latency overlapped)
  bool img_issued = false;
#pragma unroll 1
  for (int i = 0; i < nitems; ++i) {
    if (i == nitems - kClaimAhead)
      next = claim(arena, kCntDownTicket);
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    const uint32_t dst = prod.ring.ring_s + slot * kRingSlotBytes;
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, kScales);
    bulk_g2s_hint(dst + kDownItem4ScaleOff, cursor + kDownItem4ScaleOff, kScales,
                  gsfull_bar_s + slot * 8u, prod.policy);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kCodes);
    bulk_g2s_hint(dst, cursor, kCodes, prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u); // no B page: the phase advances
    cursor += kDownItem4Bytes;
    if (!img_issued && i >= 1 && i <= kRingSlots - 1 &&
        (i == kRingSlots - 1 || (gudone_seen && static_cast<int32_t>(gd - kGroupImgTarget) >= 0))) {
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
      mbar_arrive_expect_tx(img_bar_s, uint32_t(arena::kDnImgBytes));
      bulk_g2s(img_s, arena + arena::dn_img_off(gid), uint32_t(arena::kDnImgBytes), img_bar_s);
      img_issued = true;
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
// The routed Down consumers' drain lag (warps 4..7 drain item i - kDnDrainLag after staging item
// i's SFA bank).
constexpr int kDnDrainLag = kRingSlots - 1;
static_assert(kDnDrainLag >= 1 && kDnDrainLag < kRingSlots && 1 + kDnDrainLag < 8 &&
                  kDown4Items / 2 > kDnDrainLag,
              "drain lag: below the ring (mbarrier phases), pair p drained before pair p + 4's "
              "first bank is staged");
// The unit's items: nitems items of the sibling from item `first` (even: whole page pairs); item
// first + i is K half (first + i) % 2 of pair (first + i) / 2, whose accumulator (column block pair
// & 3) and drain rows are the pair's, so a half unit runs exactly the MMAs and drains of its pairs
// in the whole unit.
__device__ __forceinline__ void
down_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena, const Group &g, int sib,
                   int first, int nitems, uint8_t *smem, int tid, int lane, int warp, uint32_t tmem,
                   uint32_t mma_bar_s, uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                   uint32_t bfull_bar_s, uint32_t img_bar0_s, uint32_t img_bar1_s, uint32_t img_use,
                   const DnRel &rel) {
  const uint32_t item0 = cons.item;
  const uint32_t idesc = idesc_nvf4(g.npad);
  // The unit's image buffer (unit img_use of the CTA: buffer img_use & 1) and its barrier phase:
  // buffer 0 on gb_dnimg_bar (phase j = its j-th image), buffer 1 on the gamma barrier (phase 1 +
  // j; phase 0 was the gamma copy).
  const bool b1 = (img_use & 1u) != 0u;
  const uint32_t img_bar_s = b1 ? img_bar1_s : img_bar0_s;
  const uint32_t img_par = ((img_use >> 1) + (b1 ? 1u : 0u)) & 1u;
  const uint32_t img_off = b1 ? kDnImgSmemOff1 : kDnImgSmemOff;
  // Warps 4..7: the SFA bank of item i (its ring slot's scale panels -> TMEM), then its sfa
  // arrival. The bank's last reader (the MMA of item i - 4) is waited first (mma barrier of the
  // slot's previous use).
  const auto stage_sfa = [&](int i) {
    const uint32_t quarter = uint32_t((warp & 3) * 32) << 16;
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    mbar_wait(gsfull_bar_s + slot * 8u, use & 1u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u); // the bank's last reader retired
    tc_fence_after();
    const uint32_t src =
        cons.ring.ring_s + slot * kRingSlotBytes + kDownItem4ScaleOff + uint32_t(lane) * 16u;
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
  consumer_sync();
  tc_fence_after();
  if (tid == 0) {
    const uint32_t h_s = smem_u32(smem + img_off);
    const uint32_t lbo_b = uint32_t(g.npad) * 16u;
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      const int pair = (first + i) / kDownKPages, h = (first + i) % kDownKPages;
      const uint32_t item = item0 + uint32_t(i);
      const uint32_t slot = item % uint32_t(kRingSlots), ph = (item / uint32_t(kRingSlots)) & 1u;
      const uint32_t page = cons.ring.ring_s + slot * kRingSlotBytes;
      const uint32_t sfa = tmem + kDnSfaCol + 32u * slot;
      const uint32_t acc = tmem + kDnAccCol + uint32_t(g.npad) * uint32_t(pair & 3);
      mbar_wait(sfa_bar_s + slot * 8u, ph);
      mbar_wait(cons.ring.full_s + slot * 8u, ph);
      mbar_wait(bfull_bar_s + slot * 8u, ph);
      tc_fence_after();
#pragma unroll
      for (int grp = 0; grp < kDownTcGroups; ++grp) {
        const int k = kDownTcGroups * h + grp; // K64 group of the slice
        // B: K32 columns 2 k, 2 k + 1 of the h codes.
        tc_mma_nvf4_n(acc, tc_desc(page + 256u * uint32_t(grp), 128u, kDownTcSbo),
                      tc_desc(h_s + 2u * uint32_t(k) * lbo_b, lbo_b, 128u), idesc,
                      sfa + 4u * uint32_t(grp), tmem + kDnSfbCol + 2u * uint32_t(k),
                      uint32_t(k != 0));
      }
      tc_commit(mma_bar_s + slot * 8u);
    }
  } else if (warp >= 4) {
    int done = 0;
#pragma unroll 1
    for (int i = 0; i < nitems; ++i) {
      if (i != 0)
        stage_sfa(i); // item 0's bank was staged at the unit start
      // Drain item i - kDnDrainLag (a pair's accumulator after its second item), one item per step:
      // the MMAs of items i - 2 .. i stay in flight while it drains, instead of waiting the MMA of
      // item i - 1 before staging item i + 1. The accumulator ring of four keeps pair p's drain
      // (step 2 p + 1 + kDnDrainLag <= 2 p + 4) ahead of the staging of pair p + 4's first item
      // (step 2 p + 8), whose MMA overwrites the block; the drained item d's mma barrier next
      // completes for item d + kRingSlots, whose bank these warps stage only at step d + kRingSlots
      // > d + kDnDrainLag, so the parity wait never sees a later phase.
      if (i >= kDnDrainLag) {
        const uint32_t ditem = item0 + uint32_t(done);
        mbar_wait(mma_bar_s + (ditem % uint32_t(kRingSlots)) * 8u,
                  (ditem / uint32_t(kRingSlots)) & 1u);
        tc_fence_after();
        if ((first + done) % kDownKPages == kDownKPages - 1)
          down_unit_epilogue(arena, a, g, sib, smem, tmem, (first + done) / kDownKPages, warp,
                             lane);
        ++done;
      }
    }
    for (; done < nitems; ++done) {
      const uint32_t ditem = item0 + uint32_t(done);
      mbar_wait(mma_bar_s + (ditem % uint32_t(kRingSlots)) * 8u,
                (ditem / uint32_t(kRingSlots)) & 1u);
      tc_fence_after();
      if ((first + done) % kDownKPages == kDownKPages - 1)
        down_unit_epilogue(arena, a, g, sib, smem, tmem, (first + done) / kDownKPages, warp, lane);
    }
  } else if (warp >= 1) {
    // Warps 1..3 (idle in this unit): the previous task's deferred releases (dn_rel_issue; its
    // stores precede the consumer barriers since), their release fences overlapped with this unit's
    // MMAs.
    dn_rel_issue(arena, smem, rel, tid - 32);
  }
  cons.item += uint32_t(nitems);
  tc_fence_before();
  consumer_sync();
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
// One MXFP8 GU page of a token tile without the slot release (gu_page<true> otherwise).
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
    qmma_zero(d, af[i], b0[i], b1[i]);
    const uint32_t scale = ue8m0_pair_to_bf16x2(sw[i]);
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    const float sb_lo = __uint_as_float(sb[i] << 16), sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
    scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
    scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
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
__device__ __forceinline__ void mx_scales_warp(uint8_t *smem, int warp, int lane, int m) {
  static_assert(kGuPageGroups == 7 * kConsumerWarps && kGuPages * kGuPageGroups == kG,
                "warp w's groups: 56 p + 7 w + i");
  const uint8_t *raw = smem + kXsRawOff;
  uint16_t *scales = reinterpret_cast<uint16_t *>(smem + kActScaleOff);
#pragma unroll
  for (int i = lane; i < kGuPages * 7 * kTokTile; i += 32) {
    const int gl = i / kTokTile, k = i % kTokTile;
    const int g = (gl / 7) * kGuPageGroups + warp * 7 + gl % 7;
    scales[g * kTokTile + k] =
        k < m ? uint16_t(ue8m0_byte_to_bf16_bits(raw[k * kG + g])) : uint16_t(0);
  }
  __syncwarp();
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
  // previous task's closing barrier, and its earlier generic writers (a routed unit's fold rows)
  // fenced the async proxy ahead of a consumer barrier (the caller's fence before
  // gu_pend_quiesce).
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
    }
    store_partial(fold, kFoldRows, warp, 0, lane, run);
    consumer_sync();
    if (last) {
      // Release the four slots as soon as the last tile's MMAs are done (every warp passed the
      // barrier above after its page reads): the producer refills them while the last fold
      // reduction runs.
#pragma unroll
      for (int p = 0; p < kGuPages; ++p) {
        const uint32_t slot = (item0 + uint32_t(p)) % uint32_t(kRingSlots);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_bar_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_bar_s + slot * 8u);
      }
    }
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
// The Down units' (shared and MXFP8 routed) token-tile fold in two banks of kSharedDownFoldFloats:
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
__device__ __forceinline__ void shdown_unit_producer(Producer &prod, const Args &a, int page,
                                                     uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                     uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
  const uint8_t *base = a.sh_down_pages + size_t(page) * kDownKPages * kDownPageBytes;
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kDownPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, base + size_t(h) * kDownPageBytes,
                  kDownPageBytes, prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u);
  }
  prod.item += uint32_t(kDownKPages);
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
// grouping, same HMMA chain and the same final FADD as the instruction: bitwise qmma_zero.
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
  d[0] = __fadd_rn(z, c0);
  d[1] = __fadd_rn(z, c1);
  d[2] = __fadd_rn(z, c2);
  d[3] = __fadd_rn(z, c3);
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
    scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
    scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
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
}
__device__ __forceinline__ void shdown_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                     int page, int blk, uint8_t *smem, int tid,
                                                     int lane, int warp, uint32_t mma_bar_s,
                                                     uint32_t sfa_bar_s, uint32_t img_bar_s,
                                                     uint32_t &img_use, int &img_blk) {
  const uint32_t item0 = cons.item;
  const int t0 = blk * kRouterBlock, n = min(kRouterBlock, a.tokens - t0);
  // The block's image (released on its word: every shared GU unit of the block done, then
  // quantised) into the staging rows / scale words: rows 0 .. n - 1 and the scale block, one bulk
  // copy each on img_bar (this CTA's earlier readers of the staging region passed the previous
  // task's closing barrier; its generic writers fenced at the GU phase end). img_blk = the block
  // whose image the staging rows already hold (this CTA's previous shared Down unit, nothing
  // written to the staging region since: the caller resets it to -1 at the phase start and after
  // every MXFP8 routed Down unit, the only other writer of the region in the Down phase): then
  // neither the copy nor its wait is needed (the image of a block is written once per call, before
  // its word's release, which that earlier unit acquired).
  const bool reuse = img_blk == blk;
  img_blk = blk;
  if (!reuse && tid == 0) {
    uint32_t *const w = sh_q_word(arena, blk);
    while (static_cast<int32_t>(ld_relaxed_gpu(w) - kShQImgTarget) < 0)
      __nanosleep(64);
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
    mbar_wait(cons.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
              (item / uint32_t(kRingSlots)) & 1u);
  }
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  uint4 af[kDownKPages][5];
  uint32_t sw[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h)
    shdown_page_frags(cons.ring.ring_s +
                          ((item0 + uint32_t(h)) % uint32_t(kRingSlots)) * kRingSlotBytes,
                      tile, g0, lane, af[h], sw[h]);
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
        const uint32_t slot = (item0 + uint32_t(h)) % uint32_t(kRingSlots);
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

// ---- MXFP8 routed experts (nvfp4 == 0): units over chunks of the expert's token list ----------
// GU unit (expert e, tile pair P, chunk c): the pair's two 16-row tiles (channels 16 P .. + 15 of
// the rank slice as 8 gate + 8 up rows each; tile t's page p lies at page index t / 20 + 4 (4 (t %
// 20) + p) of the expert image, the slab-interleaved order of packer mode 7), four K1792 pages per
// tile resident in the ring in turn (the slots return after a tile's token tiles so the producer
// can bring the second tile's pages); per token tile of eight the xq rows are staged as the shared
// GU does and the page loop is the token-parallel kernel's routed GU (its scale panels, the same K
// order per element: groups warp x 7 + i of pages 0..3, the warps' partials folded in warp order),
// so the FP32 h of a token equals that kernel's; h records (six per 16-channel chunk) per (token,
// selection).
constexpr int kRguTilesPerUnit = 2;
constexpr int kRguPairs = kGuTilesPerExpert / kRguTilesPerUnit; // 40 tile pairs per expert
static_assert(kRguPairs * kRguTilesPerUnit == kGuTilesPerExpert && kRguTilesPerUnit * 8 == 16,
              "a GU unit's two tiles are one 16-channel record chunk");
// Shared memory of the MXFP8 units beside the shared-expert layouts: the fold region holds the
// token tile's warp partials ([8 warps][8 tokens][20 rows]) and, past them, the unit's gate / up
// sums [64 tokens][32]; the big region holds the Qmx rows and scales of the Down unit's chunk
// (kShQOff / kShSclOff), the chunk's image bulk-copied from the arena (arena::dn_qmx_off: the Qmx
// rows [64][kDownActStride], then the BF16 scale words [20][64], one copy).
constexpr uint32_t kRguFoldRows = 16 + 4;
constexpr uint32_t kRguGuOff =
    moe::kFoldOff + uint32_t(kConsumerWarps) * kTokTile * kRguFoldRows * 4u;
static_assert(kRguGuOff + 64u * 32u * 4u <= moe::kFoldOff + moe::kFoldBytes,
              "the tile pair's gate / up sums fit the fold");
static_assert(kRguGuOff == kFoldOff + kMxFoldBytes && kRguGuOff + 64u * 32u * 4u <= kMxFold1Off,
              "the second fold buffer lies past the gate / up sums");
static_assert(kShSclOff == kShQOff + uint32_t(arena::kDnQmxSclRel) &&
                  kShSclOff + uint32_t(kRoutedFGroups) * kRouterBlock * 2u ==
                      kShQOff + uint32_t(arena::kDnQmxBytes) &&
                  uint32_t(moe::kDownActStride) == uint32_t(kMoeActQRowStride),
              "the chunk's Qmx image is the staging rows and scale words, contiguous");
// GU tile-pair units per chunk (the chunk word's first target: every unit's h records are stored);
// the chunk's Qmx image is released by one more arrival.
constexpr uint32_t kChunkDoneTarget = uint32_t(kRguPairs);
// MXFP8 routed GU units in token halves. A (chunk, tile pair) unit runs the pair's eight pages
// against the chunk's T token tiles one tile at a time; the token tiles are independent (per tile:
// its own staging, MMAs from zero, fold, gate / up sums and SwiGLU records), so the unit splits
// into a first half over the chunk's first ceil(T / 2) token tiles and a second half over the rest,
// run by any two CTAs with exactly the whole unit's arithmetic per token (every h record is the
// whole unit's). Each half runs as the unit of a chunk of its own (list0 / n of its token range,
// rgu_half_chunk); only the chunk's quantiser (its last unit) takes the whole chunk. With few pair
// units (kRguPairs x C < 3 kGrid, C = the table's chunk total: the dense-FFN layer at N = 64 / 128
// has 160 / 320 pair units of eight token tiles for 148 CTAs, whose last round of whole units sets
// the end of the GU phase) and chunks of at least four token tiles on average (the table's entries
// kTopExperts N >= 4 kTokTile C), the halves give the grid twice the units at half the length; both
// halves stream the pair's pages (consecutive tickets: the second stream is an L2 hit). The second
// half of a one-tile chunk is empty (it consumes its pages and arrives). Returns the shift hs (0:
// whole units, 1: halves), a function of the table only (the same in every CTA): unit r is the
// (chunk, pair) unit r >> hs, token half r & hs; the chunk word counts kRguPairs << hs unit
// arrivals before the quantiser and (kRguPairs << hs) + 1 once the chunk's Qmx image is released.
__device__ __forceinline__ uint32_t rgu_half_shift(const uint8_t *smem, int tokens) {
  const uint32_t C = reinterpret_cast<const uint32_t *>(smem + kTabCbaseOff)[kExperts];
  return (uint32_t(kRguPairs) * C < 3u * uint32_t(kGrid) &&
          uint32_t(kTopExperts) * uint32_t(tokens) >= 4u * uint32_t(kTokTile) * C)
             ? 1u
             : 0u;
}
// Token half h of chunk ch (whole token tiles: the first ceil(T / 2) tiles, then the rest; n == 0:
// an empty half).
__device__ __forceinline__ Chunk rgu_half_chunk(Chunk ch, uint32_t h) {
  const int mid = min(ch.n, ((ch.n + kTokTile - 1) / kTokTile + 1) / 2 * kTokTile);
  if (h == 0u) {
    ch.n = mid;
  } else {
    ch.list0 += uint32_t(mid);
    ch.n -= mid;
  }
  return ch;
}
__device__ __forceinline__ void gu_tile_producer(Producer &prod, const uint8_t *base, size_t stride,
                                                 uint32_t mma_bar_s, uint32_t gsfull_bar_s,
                                                 uint32_t sfa_bar_s, uint32_t bfull_bar_s) {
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
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, base + size_t(p) * stride, kGuPageBytes,
                  prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u);
  }
  prod.item += uint32_t(kGuPages);
}
// Page p of routed GU tile t of an expert image (packer mode 7: slab t / 20, page 4 (4 (t % 20) +
// p) + slab).
__device__ __forceinline__ const uint8_t *rgu_tile_pages(const uint8_t *ebase, int t) {
  static_assert(kRoutedGuPackMode == 7 && kGuSlabTiles * 4 == kGuTilesPerExpert,
                "slab-interleaved routed GU pages");
  return ebase + (size_t(t / kGuSlabTiles) + size_t(4) * (size_t(t % kGuSlabTiles) * kGuPages)) *
                     kGuPageBytes;
}
constexpr size_t kRguPageStride = size_t(4) * kGuPageBytes;
__device__ __forceinline__ void rgu_unit_producer(Producer &prod, const Args &a, const Chunk &ch,
                                                  int pair, uint32_t mma_bar_s,
                                                  uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                                                  uint32_t bfull_bar_s) {
  const uint8_t *ebase = a.gu_pages + size_t(ch.e) * kGuExpertBytes;
#pragma unroll 1
  for (int j = 0; j < kRguTilesPerUnit; ++j)
    gu_tile_producer(prod, rgu_tile_pages(ebase, kRguTilesPerUnit * pair + j), kRguPageStride,
                     mma_bar_s, gsfull_bar_s, sfa_bar_s, bfull_bar_s);
}
// One routed MXFP8 GU page of a token tile without the slot release: the token-parallel kernel's
// gu_page<false> scale panels for A, the shared GU's per-token B fragments and scales.
__device__ __forceinline__ void rgu_page(uint32_t page_s, const uint32_t (&b0)[7],
                                         const uint32_t (&b1)[7], const uint32_t (&sb)[7], int warp,
                                         int lane, float (&run)[4]) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint4 af[7];
#pragma unroll
  for (int i = 0; i < 7; ++i)
    af[i] = lds_128(page_s + uint32_t(warp * 7 + i) * kFragBytes + uint32_t(lane) * 16u);
  uint32_t sw[4];
  {
    const uint32_t ss = page_s + kScaleOff + uint32_t(warp) * 112u;
    const uint32_t pair = uint32_t(lane >> 2);
    const uint2 four = lds_64(ss + pair * 8u);
    sw[0] = four.x;
    sw[1] = four.y;
    sw[2] = lds_u32(ss + 64u + pair * 4u);
    sw[3] = lds_u16(ss + 96u + pair * 2u);
  }
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    float d[4];
    qmma_zero(d, af[i], b0[i], b1[i]);
    const uint32_t scale = ue8m0_pair_to_bf16x2(sw[i / 2] >> (16 * (i & 1)));
    const float sa_lo = __uint_as_float(scale << 16), sa_hi = __uint_as_float(scale & 0xffff0000u);
    const float sb_lo = __uint_as_float(sb[i] << 16), sb_hi = __uint_as_float(sb[i] & 0xffff0000u);
    scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
    scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
  }
}
// Stage the eight tokens list[list0 + k0 .. + 7] (those < n) of a chunk: their xq rows and the
// MXFP8 scales as BF16 words [group][token] (the shared GU's staging with gathered rows). Issued by
// tid 0 (the copies only; the caller waits xq_bar). Tokens consecutive in the token index (every
// chunk of a dense-FFN layer, whose experts take every token in order; any such run of a routed
// list) are one pitched-row copy (the rows are consecutive at the staging pitch, kActStride ==
// kXqPitch, as the shared GU stages them) and one scale copy; any other list keeps one row copy and
// one scale copy per token.
__device__ __forceinline__ void stage_xq_issue(uint8_t *arena, uint8_t *smem, const uint16_t *list,
                                               uint32_t list0, int k0, int n, uint32_t xq_bar_s) {
  static_assert(
      size_t(kActStride) == arena::kXqPitch && m3moe::arena::kXqScalesTok == size_t(kG),
      "consecutive tokens' pitched rows / scale bytes are contiguous at the staging strides");
  const int m = min(kTokTile, n - k0);
  const int tok0 = int(list[list0 + k0]) >> 2;
  bool run = true;
#pragma unroll 1
  for (int k = 1; k < m; ++k)
    run = run && (int(list[list0 + k0 + k]) >> 2) == tok0 + k;
  if (run) {
    mbar_arrive_expect_tx(xq_bar_s, uint32_t(m) * uint32_t(kActStride + kG));
    bulk_g2s(smem_u32(smem + kBigOff), arena + arena::xq_pitched_off(tok0),
             uint32_t(m) * kActStride, xq_bar_s);
    bulk_g2s(smem_u32(smem + kXsRawOff),
             arena + m3moe::arena::kXqScales + size_t(tok0) * m3moe::arena::kXqScalesTok,
             uint32_t(m) * kG, xq_bar_s);
  } else {
    mbar_arrive_expect_tx(xq_bar_s, uint32_t(m) * (kH + kG));
#pragma unroll 1
    for (int k = 0; k < m; ++k) {
      const int tok = int(list[list0 + k0 + k]) >> 2;
      bulk_g2s(smem_u32(smem + kBigOff + k * kActStride), arena + arena::xq_pitched_off(tok), kH,
               xq_bar_s);
      bulk_g2s(smem_u32(smem + kXsRawOff + k * kG),
               arena + m3moe::arena::kXqScales + size_t(tok) * m3moe::arena::kXqScalesTok, kG,
               xq_bar_s);
    }
  }
}
// The chunk's Qmx image, quantised once from its h records (the FP32 activations of the chunk's
// tokens, the same values and the same per-(token, 32-group) qmx32_group32_f32_quad arithmetic as a
// per-unit quantisation) into arena::dn_qmx_off(cid): the Qmx rows [64][kDownActStride] (tokens
// beyond the chunk's count quantise zero rows), then the BF16 scale words [20][64]. Task (token k,
// group g, quad q): the eight channels 32 g + 8 q .. + 7 of token k from the records 6 (2 g + q /
// 2) + .. of its (token, selection); the records were released on the chunk word before this call's
// acquire, so their loads (two tasks' eight records per thread, issued together) complete at once
// and the tag check below re-polls only a record that does not carry the epoch (never, in that
// chain). The task count 64 x 20 x 4 is a multiple of twice the thread count, so every pass runs
// whole warps (the quad shuffles).
__device__ __forceinline__ void chunk_img_quant(uint8_t *arena, uint32_t epoch, const Chunk &ch,
                                                int cid, const uint16_t *list, int tid) {
  uint8_t *img = arena + arena::dn_qmx_off(cid);
  uint16_t *scl = reinterpret_cast<uint16_t *>(img + arena::kDnQmxSclRel);
  constexpr int kQuads = kRouterBlock * kRoutedFGroups * 4;
  constexpr int kBatch = 4; // tasks per pass (their record loads in flight together)
  static_assert(kQuads % (kBatch * kConsumerThreads) == 0, "whole quantiser warps");
#pragma unroll 1
  for (int idx0 = tid; idx0 < kQuads; idx0 += kBatch * kConsumerThreads) {
    uint4 r[kBatch][4];
    const uint8_t *recs[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int idx = idx0 + b * kConsumerThreads;
      const int q = idx & 3, g = (idx >> 2) % kRoutedFGroups, k = (idx >> 2) / kRoutedFGroups;
      recs[b] = nullptr;
      if (k < ch.n) {
        // The records of 16-channel chunk 2 g + q / 2: quad half 0 takes channels 0..7 (records 0,
        // 1, 2: values 0..7), half 1 channels 8..15 (records 2..5: values 2..9 of those four).
        const int ent = list[ch.list0 + k];
        recs[b] = arena + arena::hrec_off(ent >> 2, ent & 3) +
                  size_t(6 * (2 * g + (q >> 1)) + 2 * (q & 1)) * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          r[b][j] = __ldcg(reinterpret_cast<const uint4 *>(recs[b]) + j);
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int idx = idx0 + b * kConsumerThreads;
      const int q = idx & 3, g = (idx >> 2) % kRoutedFGroups, k = (idx >> 2) / kRoutedFGroups;
      float f[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        f[i] = 0.f;
      if (recs[b] != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (r[b][j].w != epoch) {
            float x, y, z;
            routed_act_load(recs[b] + j * 16, epoch, x, y, z);
            r[b][j] = make_uint4(__float_as_uint(x), __float_as_uint(y), __float_as_uint(z), epoch);
          }
        const float v[12] = {
            __uint_as_float(r[b][0].x), __uint_as_float(r[b][0].y), __uint_as_float(r[b][0].z),
            __uint_as_float(r[b][1].x), __uint_as_float(r[b][1].y), __uint_as_float(r[b][1].z),
            __uint_as_float(r[b][2].x), __uint_as_float(r[b][2].y), __uint_as_float(r[b][2].z),
            __uint_as_float(r[b][3].x), __uint_as_float(r[b][3].y), __uint_as_float(r[b][3].z)};
#pragma unroll
        for (int i = 0; i < 8; ++i)
          f[i] = (q & 1) ? v[2 + i] : v[i];
      }
      const float4 vv[2] = {make_float4(f[0], f[1], f[2], f[3]),
                            make_float4(f[4], f[5], f[6], f[7])};
      qmx32_group32_f32_quad(vv, img + k * kDownActStride + g * 32, scl + g * kRouterBlock + k, idx,
                             0xffffffffu);
    }
  }
}

__device__ __forceinline__ void rgu_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                  uint32_t epoch, const Chunk &ch, int cid,
                                                  int pair, uint8_t *smem, int tid, int lane,
                                                  int warp, uint32_t mma_bar_s, uint32_t sfa_bar_s,
                                                  uint32_t xq_bar_s, uint32_t &xq_use) {
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  float *gu = reinterpret_cast<float *>(
      smem + kRguGuOff); // [64][32]: gate 0..15, up 16..31 of the pair's channels
  constexpr int kFoldRows = int(kRguFoldRows);
  // Per token tile two CTA barriers: after gu_cache (the next token tile's staging copies, tid 0,
  // follow it) and after the fold stores; the scale words are warp-local, and the fold buffers
  // alternate (mx_fold), so the reduction of warps 0..1 needs no closing barrier; the gate / up
  // sums are closed by one barrier before the epilogue.
  int ti = 0; // token tiles of the unit so far (fold buffer parity)
  // The chunk's first token tile is staged at the unit start (the staging rows' earlier readers
  // passed the previous task's closing barrier); every later token tile (the pair tile's next, or
  // the second pair tile's first) is staged as soon as every warp holds the current token tile's B
  // fragments (the barrier after gu_cache), so its copies land while the current token tile's MMAs,
  // fold and reduction run.
  if (tid == 0 && ch.n > 0)
    stage_xq_issue(arena, smem, list, ch.list0, 0, ch.n, xq_bar_s);
#pragma unroll 1
  for (int j = 0; j < kRguTilesPerUnit; ++j) {
    const uint32_t item0 = cons.item;
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t item = item0 + uint32_t(p);
      mbar_wait(cons.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
                (item / uint32_t(kRingSlots)) & 1u);
    }
#pragma unroll 1
    for (int k0 = 0; k0 < ch.n; k0 += kTokTile, ++ti) {
      float *fold = mx_fold(smem, ti);
      mbar_wait(xq_bar_s, xq_use & 1u);
      ++xq_use;
      // The scale words of the groups this warp's gu_cache reads (warp-local: no CTA barrier).
      mx_scales_warp(smem, warp, lane, min(kTokTile, ch.n - k0));
      uint32_t b0[kGuPages][7], b1[kGuPages][7], bs[kGuPages][7];
      gu_cache<true>(smem_u32(smem + kBigOff), smem_u32(smem + kActScaleOff), warp, lane, b0, b1,
                     bs);
      // Every warp's B fragments are in registers: the staging rows and scale bytes are free for
      // the next token tile.
      consumer_sync();
      if (tid == 0) {
        if (k0 + kTokTile < ch.n)
          stage_xq_issue(arena, smem, list, ch.list0, k0 + kTokTile, ch.n, xq_bar_s);
        else if (j + 1 < kRguTilesPerUnit)
          stage_xq_issue(arena, smem, list, ch.list0, 0, ch.n, xq_bar_s);
      }
      float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int p = 0; p < kGuPages; ++p) {
        const uint32_t item = item0 + uint32_t(p);
        rgu_page(cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes, b0[p], b1[p],
                 bs[p], warp, lane, run);
      }
      store_partial(fold, kFoldRows, warp, 0, lane, run);
      consumer_sync();
      if (k0 + kTokTile >= ch.n) {
        // The tile's four slots return as soon as its last token tile's MMAs are done (every warp
        // passed the barrier above after its page reads): the producer brings the next tile's pages
        // while the fold is reduced.
#pragma unroll
        for (int p = 0; p < kGuPages; ++p) {
          const uint32_t slot = (item0 + uint32_t(p)) % uint32_t(kRingSlots);
          if (warp >= 4 && lane == 0)
            mbar_arrive(sfa_bar_s + slot * 8u);
          if (tid == 0)
            mbar_arrive(mma_bar_s + slot * 8u);
        }
      }
      if (tid < kTokTile * 8) {
        const int tok = tid / 8, c = tid % 8;
        float gate = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < kConsumerWarps; ++w) {
          const int off = (w * kTokTile + tok) * kFoldRows + c;
          gate = __fadd_rn(gate, fold[off]);
          up = __fadd_rn(up, fold[off + 8]);
        }
        gu[(k0 + tok) * 32 + 8 * j + c] = gate;
        gu[(k0 + tok) * 32 + 16 + 8 * j + c] = up;
      }
    }
    if (ch.n == 0) {
      // An empty token half (rgu_half_chunk): the tile's pages landed (every thread waited their
      // full barriers above; the barrier keeps every thread's wait ahead of the slot's next fill)
      // and nothing reads them: the slots return.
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
    cons.item += uint32_t(kGuPages);
  }
  consumer_sync(); // the gate / up sums of the last token tile (warps 0..1)
  // Epilogue: (token k, record r of the pair's chunk): three channels 3 r .. + 2 (one for r = 5),
  // the FP32 activations.
  for (int task = tid; task < ch.n * 6; task += kConsumerThreads) {
    const int k = task / 6, r = task % 6;
    const int ent = list[ch.list0 + k];
    const int tok = ent >> 2, sel = ent & 3;
    float h[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int c = 3 * r + i;
      if (c < 16)
        h[i] = gu_activation(gu[k * 32 + c], gu[k * 32 + 16 + c]);
    }
    routed_act_store(arena + arena::hrec_off(tok, sel) + size_t(pair * 6 + r) * 16, h[0], h[1],
                     h[2], epoch);
  }
  consumer_sync();
  // The unit's h records are stored (the barrier above): one acq_rel arrival on the chunk's word;
  // the chunk's last GU unit (the arrival returning (kChunkDoneTarget << hs) - 1: every unit's
  // records, both token halves included) quantises the WHOLE chunk's Qmx image (re-derived from the
  // table: ch may be a token half) and releases it.
  if (tid == 0)
    gb_lastarr = atom_add_acq_rel_gpu(group_done_word(arena, cid), 1u);
  consumer_sync();
  if (gb_lastarr == (kChunkDoneTarget << rgu_half_shift(smem, a.tokens)) - 1u) {
    int c;
    const int e = chunk_expert(smem, cid, c);
    chunk_img_quant(arena, epoch, chunk_of(smem, e, c), cid, list, tid);
    consumer_sync();
    if (tid == 0)
      red_release_gpu_add(group_done_word(arena, cid), 1u);
  }
}

// Down unit (expert e, page p of 64 rows, chunk c): the page's two K320 half pages resident (the
// shared Down's page loop with the token-parallel kernel's routed scale panels), B = the chunk's
// Qmx image (quantised once per chunk by its last GU unit, chunk_img_quant) bulk-copied into the
// staging rows at kShQOff / kShSclOff; the two K-half partials of a row added in the fixed order (0
// + p0) + p1 into the token's partial slot.
__device__ __forceinline__ void rdown_unit_producer(Producer &prod, const Args &a, const Chunk &ch,
                                                    int page, uint32_t mma_bar_s,
                                                    uint32_t gsfull_bar_s, uint32_t sfa_bar_s,
                                                    uint32_t bfull_bar_s) {
  const uint8_t *base =
      a.down_pages + size_t(ch.e) * kDownExpertBytes + size_t(page) * kDownKPages * kDownPageBytes;
  const uint32_t item0 = prod.item;
#pragma unroll 1
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    const uint32_t slot = item % uint32_t(kRingSlots), use = item / uint32_t(kRingSlots);
    if (use > 0u)
      mbar_wait(sfa_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(gsfull_bar_s + slot * 8u, 0u);
    if (use > 0u)
      mbar_wait(mma_bar_s + slot * 8u, (use - 1u) & 1u);
    mbar_arrive_expect_tx(prod.ring.full_s + slot * 8u, kDownPageBytes);
    bulk_g2s_hint(prod.ring.ring_s + slot * kRingSlotBytes, base + size_t(h) * kDownPageBytes,
                  kDownPageBytes, prod.ring.full_s + slot * 8u, prod.policy);
    mbar_arrive_expect_tx(bfull_bar_s + slot * 8u, 0u);
  }
  prod.item += uint32_t(kDownKPages);
}
// One routed MXFP8 Down half page (down_page<false>'s scale panels for A): the unit's A fragments
// of this warp's 5 groups of row tile `tile` widened once (AWide) and its five scale pairs as
// BF16x2 words -- the loads and conversions made once per unit instead of per token tile; each
// token tile then runs shdown_page_mma on them with the shared Down's per-token B fragments and
// scales (the same arithmetic, operands and order).
__device__ __forceinline__ void rdown_page_frags(uint32_t page, int tile, int g0, int lane,
                                                 AWide (&aw)[5], uint32_t (&sc)[5]) {
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups);
#pragma unroll
  for (int i = 0; i < 5; ++i)
    widen_a(aw[i], lds_128(page + uint32_t(tile * kDownPageGroups + g0 + i) * kFragBytes +
                           uint32_t(lane) * 16u));
  uint32_t sw[3];
  {
    const uint32_t ss = page + kScaleOff + uint32_t(2 * tile + g0 / 5) * 80u;
    const uint32_t pair = uint32_t(lane >> 2);
    const uint2 four = lds_64(ss + pair * 8u);
    sw[0] = four.x;
    sw[1] = four.y;
    sw[2] = lds_u16(ss + 64u + pair * 2u);
  }
#pragma unroll
  for (int i = 0; i < 5; ++i)
    sc[i] = ue8m0_pair_to_bf16x2(sw[i / 2] >> (16 * (i & 1)));
}
// The chunk's image is staged once per run of Down units of the same chunk on this CTA (last_cid; a
// shared Down unit in between rewrites the rows and resets it): the rows' earlier generic accesses
// (the shared Down units' staging stores, the previous units' fragment loads) are ordered before
// the async-proxy copy by fence.proxy.async.shared::cta and the consumer barrier; tid 0 waits for
// the image's release on the chunk word (acquire), orders its generic global stores before the
// copy's async-proxy reads (fence.proxy.async.global) and issues the copy on qmx_bar (one phase per
// staged image of this CTA).
__device__ __forceinline__ void rdown_unit_consumer(Consumer &cons, const Args &a, uint8_t *arena,
                                                    const Chunk &ch, int cid, int page,
                                                    uint32_t img_target, uint8_t *smem, int tid,
                                                    int lane, int warp, uint32_t mma_bar_s,
                                                    uint32_t sfa_bar_s, uint32_t qmx_bar_s,
                                                    uint32_t &qmx_use, int &last_cid) {
  const uint32_t item0 = cons.item;
  const uint16_t *list = reinterpret_cast<const uint16_t *>(smem + kTabListOff);
  if (cid != last_cid) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
    if (tid == 0) {
      uint32_t *const w = group_done_word(arena, cid);
      while (static_cast<int32_t>(ld_relaxed_gpu(w) - img_target) < 0)
        __nanosleep(64);
      fence_acquire_gpu();
      asm volatile("fence.proxy.async.global;" ::: "memory");
      mbar_arrive_expect_tx(qmx_bar_s, uint32_t(arena::kDnQmxBytes));
      bulk_g2s(smem_u32(smem + kShQOff), arena + arena::dn_qmx_off(cid),
               uint32_t(arena::kDnQmxBytes), qmx_bar_s);
    }
    mbar_wait(qmx_bar_s, qmx_use & 1u);
    ++qmx_use;
    last_cid = cid;
  }
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    mbar_wait(cons.ring.full_s + (item % uint32_t(kRingSlots)) * 8u,
              (item / uint32_t(kRingSlots)) & 1u);
  }
  const int tile = warp >> 1, g0 = (warp & 1) * 5;
  // The unit's A fragments and scale pairs (both half pages) read once and widened once: registers
  // for the unit.
  AWide aw[kDownKPages][5];
  uint32_t sc[kDownKPages][5];
#pragma unroll
  for (int h = 0; h < kDownKPages; ++h) {
    const uint32_t item = item0 + uint32_t(h);
    rdown_page_frags(cons.ring.ring_s + (item % uint32_t(kRingSlots)) * kRingSlotBytes, tile, g0,
                     lane, aw[h], sc[h]);
  }
#pragma unroll 1
  for (int k0 = 0; k0 < ch.n; k0 += kTokTile) {
    float *fold = dn_fold(smem, k0 / kTokTile); // [2 halves][8 tok][68], alternating banks
    const bool last = k0 + kTokTile >= ch.n;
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
      // The two half pages' slots return after the FIRST token tile: every warp's page reads
      // (rdown_page_frags, before the token loop, kept in registers for the unit) precede the
      // barrier above, so the producer streams the next unit's pages while the remaining token
      // tiles run.
#pragma unroll
      for (int h = 0; h < kDownKPages; ++h) {
        const uint32_t slot = (item0 + uint32_t(h)) % uint32_t(kRingSlots);
        if (warp >= 4 && lane == 0)
          mbar_arrive(sfa_bar_s + slot * 8u);
        if (tid == 0)
          mbar_arrive(mma_bar_s + slot * 8u);
      }
    }
    for (int i = tid; i < kTokTile * kDownRowsPerPage; i += kConsumerThreads) {
      const int k = i / kDownRowsPerPage, r = i % kDownRowsPerPage;
      if (k0 + k < ch.n) {
        const int ent = list[ch.list0 + k0 + k];
        const float p0 = fold[k * kSharedDownFoldStride + r];
        const float p1 = fold[kSharedDownHalfFloats + k * kSharedDownFoldStride + r];
        reinterpret_cast<float *>(
            arena + arena::partial_off(ent >> 2, ent & 3))[page * kDownRowsPerPage + r] =
            __fadd_rn(__fadd_rn(0.f, p0), p1);
      }
    }
    // The last token tile's barrier orders every partial store of the unit before the per-token
    // releases below; earlier tiles alternate fold banks instead.
    if (last)
      consumer_sync();
  }
  cons.item += uint32_t(kDownKPages);
  // The chunk's tokens: one Down piece each (kDownPagesPerExpert pages per selection ->
  // kRdownPiecesPerTok).
  if (tid < ch.n) {
    const int ent = list[ch.list0 + tid];
    red_release_gpu_add(down_tok_word(arena, ent >> 2), 1u);
  }
}
// Down pieces a token waits for in FIN: NVFP4 4 selections x 4 sibling units, MXFP8 4 selections x
// 112 page units.
constexpr int kRdownPiecesPerTok = kTopExperts * kDownPagesPerExpert;

// ---- FIN task: token t, owner slices o0 .. o1 - 1 -> this rank's pre-merged RS records ----------
// m[r] = (((p0 w0 + p1 w1) + p2 w2) + p3 w3) + sh (FP32, the selections in order, the shared
// expert last; sh = +0 in a layer without a shared expert) for the rows of the token, as
// kRsRecPerSlice records of three values per owner slice o into owner o's inbox1 slot of this rank.
// Waits the token's down_pieces Down pieces and, with a shared expert, its block's
// kShDownUnitsPerBlock shared Down units (both counters polled together). The rows are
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
__device__ __forceinline__ void fin_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int o0, int o1, int tid, uint32_t down_pieces,
                                          bool shared) {
  const uint32_t sh_units = shared ? uint32_t(kShDownUnitsPerBlock) : 0u;
  // The token's route weights (two epoch-tagged route records, written by ROUTE long before; data
  // and tag in one 16-B record, the tag checked below against this call's epoch) are loaded by
  // every thread before the piece wait, so their round trip overlaps it instead of following the
  // barrier; the partial loads still follow the acquire.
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
      __nanosleep(64);
    }
    fence_acquire_gpu();
  }
  consumer_sync();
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
  const float *p = reinterpret_cast<const float *>(arena + arena::partial_off(t, 0));
  const float *sh = reinterpret_cast<const float *>(arena + arena::sh_partial_off(t));
  const int lane = tid & 31, warp = tid >> 5;
  const int wins = (o1 - o0) * kFinSliceWins;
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
__device__ __forceinline__ void owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                          int pg0, int pg1, uint8_t *smem, int tid) {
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
// handles any part count (P = 1 for N >= kGrid).
__device__ __forceinline__ int tail_parts(int n, int pmax) {
  const int p = kGrid / n > 1 ? kGrid / n : 1;
  return p < pmax ? p : pmax;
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
__shared__ __align__(8) uint64_t gb_rt_bar[2]; // router staging buffers 0 / 1
__shared__ __align__(8) uint64_t gb_tfull_bar[2];
__shared__ __align__(8) uint64_t gb_tfree_bar[2];
__shared__ __align__(8) uint64_t gb_table_bar;
__shared__ __align__(8) uint64_t
    gb_dnimg_bar; // Down: the group's (chunk's) B image landed in shared memory
__shared__ __align__(8) uint64_t gb_gudone_bar; // consumers left the GU phase (image buffer free)
__shared__ TaskSlot gb_task[2];
__shared__ uint32_t gb_tmem;
__shared__ uint32_t gb_word;

__device__ __forceinline__ int router_jobs(int tokens) {
  return kRouterCtas * ((tokens + kRouterBlock - 1) / kRouterBlock);
}
// The GU / Down unit spaces: R routed units (NVFP4: 8 / 4 per group; MXFP8: kRguPairs /
// kDownPagesPerExpert per 64-token chunk) and S shared-expert units (kGuTilesPerExpert /
// kDownPagesPerExpert per 64-token block), interleaved by unit_of_ticket: the first 2 min(S, R)
// tickets alternate shared (even) / routed (odd), the rest are the remaining units of the larger
// kind (the same mapping in the producer and the consumers), so the latency-bound shared units
// finish early while half of the claims keep the expert pages streaming. Returns true for a shared
// unit; idx = the index in its kind (shared GU unit i = (tile i / nblk, block i % nblk), shared
// Down unit i = (page i % 112, block i / 112): block-major, so a block's shared Down units complete
// together).
__device__ __forceinline__ bool unit_of_ticket(uint32_t u, uint32_t S, uint32_t R, uint32_t &idx) {
  const uint32_t m = S < R ? S : R;
  if (u < 2u * m) {
    idx = u >> 1;
    return (u & 1u) == 0u;
  }
  idx = m + (u - 2u * m);
  return S > R;
}
__device__ __forceinline__ uint32_t routed_gu_units(const uint8_t *smem, bool nv, uint32_t ghs) {
  return nv ? 8u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts]
            : (uint32_t(kRguPairs) *
               reinterpret_cast<const uint32_t *>(smem + kTabCbaseOff)[kExperts])
                  << ghs;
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
static_assert(kDown4Items % (2 * kDownKPages) == 0 && kDnHalfItems > kRingSlots &&
                  kDnHalfItems > kClaimAhead,
              "a half unit: whole page pairs, longer than the ring and the claim-ahead distance");
__device__ __forceinline__ uint32_t dn_half_shift(const uint8_t *smem, bool nv, int tokens,
                                                  bool shared) {
  const uint32_t G = reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts];
  return (nv && G <= uint32_t(kGrid) &&
          4u * G + shared_down_units(tokens, shared) <= 6u * uint32_t(kGrid))
             ? 1u
             : 0u;
}
__device__ __forceinline__ uint32_t routed_down_units(const uint8_t *smem, bool nv, uint32_t hs) {
  return nv ? (4u * reinterpret_cast<const uint32_t *>(smem + kTabGbaseOff)[kExperts]) << hs
            : uint32_t(kDownPagesPerExpert) *
                  reinterpret_cast<const uint32_t *>(smem + kTabCbaseOff)[kExperts];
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
    const uint32_t depth = T <= uint32_t(kGrid) ? 1u : 2u;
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
  // The expert table (built by the consumers). The packed rows (kCntPackDone = 4 N) are acquired
  // lazily, before the first routed NVFP4 GU unit is handed to the consumers (its producer's B /
  // SFB copies and its epilogue's s_t loads are their only readers in this call): the shared-expert
  // units read only NORM's rows (acquired before ROUTER by the consumers, behind the table barrier
  // for this thread) and stream from the start of the GU phase, overlapping the PACK tail of the
  // grid; the MXFP8 routed units never read packed rows. The CTA's first GU ticket is claimed
  // before the table barrier: the claim's round trip overlaps the ROUTE / TABLE phases (the
  // ticket's unit is resolved behind the barrier; every claimed ticket is served).
  const uint32_t gu_first = claim(arena, kCntGuTicket);
  mbar_wait(smem_u32(&gb_table_bar), 0);
  bool pack_seen = !nv;
  const int nblk = (ntok + kRouterBlock - 1) / kRouterBlock;
  {
    const uint32_t ghs =
        nv ? 0u : rgu_half_shift(smem, ntok); // MXFP8: routed GU units in token halves (1)
    const uint32_t S = shared_gu_units(ntok, has_shared_expert(a)),
                   R = routed_gu_units(smem, nv, ghs), T = S + R;
    uint32_t u = gu_first;
    for (;;) {
      if (u >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      uint32_t r, next;
      const bool shared_unit = unit_of_ticket(u, S, R, r);
      if (!shared_unit && !pack_seen) {
        wait_count(arena, kCntPackDone, uint32_t(kTopExperts) * uint32_t(ntok));
        // PACK wrote the packed rows with generic stores; this thread's B / SFB bulk copies read
        // them through the async proxy, which the acquire alone does not order: the proxy fence
        // orders the acquired writes before those reads.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        pack_seen = true;
      }
      send(u, 0u);
      if (!shared_unit) {
        if constexpr (nv) {
          int q;
          const int e = group_expert(smem, int(r / 8u), q);
          const Group g = group_of(smem, e, q);
          gu_unit_producer(prod, a, g, int(r % 8u), mma_s, gsfull_s, sfa_s, bfull_s, smem, arena,
                           next);
        } else {
          // Unit r: the (chunk, pair) unit r >> ghs (either token half streams the pair's eight
          // pages).
          int c;
          const int e = chunk_expert(smem, int((r >> ghs) / uint32_t(kRguPairs)), c);
          next = claim(arena, kCntGuTicket);
          rgu_unit_producer(prod, a, chunk_of(smem, e, c), int((r >> ghs) % uint32_t(kRguPairs)),
                            mma_s, gsfull_s, sfa_s, bfull_s);
        }
      } else {
        next = claim(arena, kCntGuTicket);
        shgu_unit_producer(prod, a, int(r / uint32_t(nblk)), mma_s, gsfull_s, sfa_s, bfull_s);
      }
      u = next;
    }
  }
  {
    const bool shared = has_shared_expert(a);
    const uint32_t hs = dn_half_shift(
        smem, nv, ntok, shared); // NVFP4: routed Down units in halves (1) or whole (0)
    const int nitems = kDown4Items >> hs;
    const uint32_t S = shared_down_units(ntok, shared), R = routed_down_units(smem, nv, hs),
                   T = S + R;
    const uint32_t img_s = smem_u32(smem + kDnImgSmemOff), img_bar_s = smem_u32(&gb_dnimg_bar);
    // The second image buffer's barrier: gb_nin_bar[2] (the gamma copy's barrier, one phase at
    // entry, idle after NORM): its phase 1 + j is buffer 1's j-th image.
    const uint32_t img1_s = smem_u32(smem + kDnImgSmemOff1), img_bar1_s = smem_u32(&gb_nin_bar[2]);
    uint32_t pimg =
        0; // routed NVFP4 Down units of this CTA so far (the consumers' img_use sequence)
    bool gudone_seen = false;
    uint32_t u = claim(arena, kCntDownTicket);
    for (;;) {
      if (u >= T) {
        send(kTaskEnd, 0u);
        break;
      }
      send(u, 0u);
      uint32_t r, next;
      if (!unit_of_ticket(u, S, R, r)) {
        if constexpr (nv) {
          const int gid = int(r >> (2u + hs));
          int q;
          const int e = group_expert(smem, gid, q);
          const Group g = group_of(smem, e, q);
          const bool b1 = (pimg & 1u) != 0u;
          down_unit_producer(prod, a, g, gid, int((r >> hs) & 3u), int(r & hs) * kDnHalfItems,
                             nitems, mma_s, gsfull_s, sfa_s, bfull_s, arena, b1 ? img1_s : img_s,
                             b1 ? img_bar1_s : img_bar_s, smem_u32(&gb_gudone_bar), gudone_seen,
                             next);
          ++pimg;
        } else {
          int c;
          const int e = chunk_expert(smem, int(r / uint32_t(kDownPagesPerExpert)), c);
          next = claim(arena, kCntDownTicket);
          rdown_unit_producer(prod, a, chunk_of(smem, e, c), int(r % uint32_t(kDownPagesPerExpert)),
                              mma_s, gsfull_s, sfa_s, bfull_s);
        }
      } else {
        next = claim(arena, kCntDownTicket);
        shdown_unit_producer(prod, a, int(r % uint32_t(kDownPagesPerExpert)), mma_s, gsfull_s,
                             sfa_s, bfull_s);
      }
      u = next;
    }
  }
}

// kNvfp4 selects the routed experts' page format (NVFP4 pages on tcgen05 units, or MXFP8 pages on
// mma.sync units: the dense-FFN layers); the shared expert is MXFP8 in both. kLast is the instance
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
  constexpr bool nv = kNvfp4;
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = margs.peers[margs.rank];
  // The arena's epoch (the record tag) and its use count of the call's request count (the counter
  // targets' multiplier): advanced by the layer's receive call ahead of its launch trigger.
  uint32_t epoch_in = 0u, epoch_b_in = 0u;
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
    mbar_fence_init();
    // gamma once per CTA (nin_bar[2], waited as nin_bar + 16 by norm_token_n).
    mbar_arrive_expect_tx(smem_u32(&gb_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), margs.norm_weight, kH * 2,
             smem_u32(&gb_nin_bar[2]));
    load_args(gb_args, margs, tokens, requests);
    gb_counters = m3moe::arena::counter_set_off(requests);
  }
  __syncthreads();
  const Args &args = gb_args;
  if (tid == kConsumerThreads + 32) {
    epoch_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    epoch_b_in = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(args.requests)) + cta);
  }
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads + 32) {
      epoch_publish(&gb_epoch, epoch_in);
      epoch_publish(&gb_epoch_b, epoch_b_in);
    }
    if (tid == kConsumerThreads + 64) {
      // Launch trigger at entry: the grid wait establishes that the IA kernel of this layer has
      // completed, and the trigger lets the next kernel's CTAs occupy the SMs this grid releases as
      // its CTAs finish.
      fused_pred_wait();
      if (!last_layer)
        pdl_launch_dependents();
    }
    if (tid == kConsumerThreads) {
      const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
      Producer prod = make_producer(ring);
      producer_lane<nv>(prod, args, arena, epoch_get(&gb_epoch), smem);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  const Ring ring = make_ring(smem + moe::kRingOff, gb_ring_bars);
  Consumer cons{ring, 0u};
  if (nv && warp == 0)
    moe::gu_tc_alloc(&gb_tmem);
  const uint32_t epoch = epoch_get(&gb_epoch), epoch_b = epoch_get(&gb_epoch_b);
  consumer_sync();
  tc_fence_after();
  const uint32_t tmem = nv ? *reinterpret_cast<const volatile uint32_t *>(&gb_tmem) : 0u;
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
  phase_norm(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gb_nin_bar), &gb_word,
             last_layer);
  if (tid == 0)
    stamp(args, arena, cta, 1);
  // ROUTER (all tokens normalised: their n rows)
  if (tid == 0)
    wait_count(arena, kCntNormDone, uint32_t(n));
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
      router_block(args, arena, epoch, job, smem, tid, lane, warp, ring, cons.item,
                   smem_u32(gb_rt_bar), nrow_use);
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
  if (tid == 0)
    stamp(args, arena, cta, 2);
  // ROUTE. No completion counter: the TABLE reads nothing of this phase but the epoch-tagged route
  // records, which it polls on their tag (wait_rec), as FIN polls the weight records; kCntRouteDone
  // is not released or waited.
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
  uint32_t pack_first = 0u; // tid 0: the CTA's first PACK ticket, claimed here so that its round
                            // trip overlaps the table
  if (tid == 0)
    pack_first = atomicAdd(cnt(arena, kCntPackTicket), uint32_t(kPackBatch));
  consumer_sync();
  build_table(args, arena, epoch, smem, tid, lane, warp);
  if (tid == 0) {
    mbar_arrive(smem_u32(&gb_table_bar));
    stamp(args, arena, cta, 4);
  }
  // PACK (tickets of kPackBatch entries; kCntPackDone counts entries, target 4 N)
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
      // released over the call is the same.
      if (i0 + kGrid * kPackBatch >= total) {
        consumer_sync();
        if (tid == 0)
          count_release(arena, kCntPackDone, mine);
        mine = 0;
      }
    }
    consumer_sync();
    if (tid == 0 && mine)
      count_release(arena, kCntPackDone, mine);
  }
  if (tid == 0)
    stamp(args, arena, cta, 5);
  // GU units
  uint32_t xq_use =
      0; // gb_xq_bar phases: GU staging, then the shared Down units' block image copies
  {
    const uint32_t ghs =
        nv ? 0u : rgu_half_shift(smem, n); // MXFP8: routed GU units in token halves (1)
    const uint32_t S = shared_gu_units(n, shared), R = routed_gu_units(smem, nv, ghs);
    GuPend pend;
    pend.valid = false;
    pend.mma_done = false;
    for (;;) {
      uint32_t u;
      recv(u);
      if (u == kTaskEnd) {
        if constexpr (nv)
          gu_pend_flush(pend, arena, epoch, smem, tid, lane, warp, tmem, mma_s);
        done_task();
        break;
      }
      uint32_t r;
      if (!unit_of_ticket(u, S, R, r)) {
        if constexpr (nv) {
          int q;
          const int e = group_expert(smem, int(r / 8u), q);
          const Group g = group_of(smem, e, q);
          gu_unit_consumer(cons, args, arena, epoch, g, int(r % 8u), smem, tid, lane, warp, tmem,
                           mma_s, gsfull_s, sfa_s, bfull_s, pend);
          pend.g = g;
          pend.slab = int(r % 8u);
          pend.g1v = __ldg(args.g1 + e);
          pend.last = cons.item - 1u;
          pend.valid = true;
          pend.mma_done = false;
          pend.gid = int(r / 8u);
          pend.gs = __ldg(args.down_input_global + e);
        } else {
          // Unit r: the (chunk, pair) unit r >> ghs; with halves its token half r & 1 as a chunk of
          // its own.
          int c;
          const uint32_t pu = r >> ghs;
          const int e = chunk_expert(smem, int(pu / uint32_t(kRguPairs)), c);
          Chunk ch = chunk_of(smem, e, c);
          if (ghs != 0u)
            ch = rgu_half_chunk(ch, r & 1u);
          rgu_unit_consumer(cons, args, arena, epoch, ch, int(pu / uint32_t(kRguPairs)),
                            int(pu % uint32_t(kRguPairs)), smem, tid, lane, warp, mma_s, sfa_s,
                            smem_u32(&gb_xq_bar), xq_use);
        }
      } else {
        if constexpr (nv) {
          // The staging copies (async proxy) overwrite bytes that a routed unit's warps 4..7 wrote
          // with generic stores (the pending unit's fold rows at kGuFoldOff): every consumer
          // thread's generic accesses are fenced here, ahead of the consumer barrier that
          // gu_pend_quiesce runs after a routed unit (a shared unit writes no staging bytes).
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          gu_pend_quiesce(pend, tid, mma_s);
        }
        shgu_unit_consumer(cons, args, arena, int(r / uint32_t(nblk)), int(r % uint32_t(nblk)),
                           smem, tid, lane, warp, mma_s, sfa_s, smem_u32(&gb_xq_bar), xq_use);
        // Published per block (the shared Down units of the block wait its image): the unit's a_s
        // stores precede the bar.sync that ends the unit's consumer; the block's last unit
        // quantises and releases the block's image.
        sh_block_arrive(args, arena, int(r % uint32_t(nblk)), tid);
      }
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
  // DOWN units (NVFP4: whole routed units or halves, dn_hs; FIN waits kDownPiecesPerTok << dn_hs
  // pieces per token)
  const uint32_t dn_hs = dn_half_shift(smem, nv, n, shared);
  {
    const int nitems = kDown4Items >> dn_hs;
    // MXFP8: a chunk's Qmx image is released at (kRguPairs << hs) + 1 on its word (hs: the GU
    // phase's token halves).
    const uint32_t chunk_img_target =
        (kChunkDoneTarget << (nv ? 0u : rgu_half_shift(smem, n))) + 1u;
    const uint32_t S = shared_down_units(n, shared), R = routed_down_units(smem, nv, dn_hs);
    uint32_t img_use = 0; // routed Down units staged by this CTA (gb_dnimg_bar phases)
    int last_cid = -1;    // MXFP8: the chunk whose Qmx image the staging rows hold
    int sh_img_blk = -1;  // the block whose shared Down image the staging rows hold (-1: none)
    // NVFP4: the previous task's releases not yet issued (DnRel): a routed unit's token pieces and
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
      if (u == kTaskEnd) {
        if constexpr (nv) {
          dn_rel_issue(arena, smem, rel, tid);
          rel.n = 0;
          rel.blk = -1;
        }
        done_task();
        break;
      }
      uint32_t r;
      if (!unit_of_ticket(u, S, R, r)) {
        if constexpr (nv) {
          int q;
          const int e = group_expert(smem, int(r >> (2u + dn_hs)), q);
          const Group g = group_of(smem, e, q);
          down_unit_consumer(cons, args, arena, g, int((r >> dn_hs) & 3u),
                             int(r & dn_hs) * kDnHalfItems, nitems, smem, tid, lane, warp, tmem,
                             mma_s, gsfull_s, sfa_s, bfull_s, smem_u32(&gb_dnimg_bar),
                             smem_u32(&gb_nin_bar[2]), img_use, rel);
          ++img_use;
          rel.list0 = g.list0;
          rel.n = g.n;
          rel.blk = -1;
        } else {
          int c;
          const int e = chunk_expert(smem, int(r / uint32_t(kDownPagesPerExpert)), c);
          rdown_unit_consumer(cons, args, arena, chunk_of(smem, e, c),
                              int(r / uint32_t(kDownPagesPerExpert)),
                              int(r % uint32_t(kDownPagesPerExpert)), chunk_img_target, smem, tid,
                              lane, warp, mma_s, sfa_s, smem_u32(&gb_dnimg_bar), img_use, last_cid);
          sh_img_blk = -1; // the staging rows hold the chunk's Qmx image
        }
      } else {
        // The block's image (shdown_unit_consumer waits its release: the block's shared GU units
        // are done). Block-major (unit r = page r % 112 of block r / 112): a block's 112 units
        // complete together, so its tokens' FIN tasks (which wait for the block's shared Down
        // units) can start before the later blocks' units run.
        const int page = int(r % uint32_t(kDownPagesPerExpert)),
                  blk = int(r / uint32_t(kDownPagesPerExpert));
        if constexpr (nv) {
          dn_rel_issue(arena, smem, rel, tid);
          rel.n = 0;
          rel.blk = -1;
        }
        shdown_unit_consumer(cons, args, arena, page, blk, smem, tid, lane, warp, mma_s, sfa_s,
                             smem_u32(&gb_xq_bar), xq_use, sh_img_blk);
        consumer_sync();
        if constexpr (nv) {
          rel.blk = blk; // released after done_task's barrier (deferred, see above)
        } else {
          if (tid == 0)
            red_release_gpu_add(sh_blk_word(arena, blk), 1u);
        }
        last_cid = -1; // the staging rows now hold the block's a_s image
      }
      done_task();
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 7);
  // FIN (tasks = N x P, P owner ranges per token)
  {
    const int P = tail_parts(n, kWorld);
    uint32_t pre = kNoTicket; // tid 0: the prefetched ticket (fin_token has a consumer barrier
                              // after its loads)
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
      fin_token(args, arena, epoch, t, kWorld * p / P, kWorld * (p + 1) / P, tid,
                nv ? uint32_t(kDownPiecesPerTok) << dn_hs : uint32_t(kRdownPiecesPerTok), shared);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 8);
  // The grid wait before the first stores into hidden_states / output (the predecessor's readers of
  // the hand-over buffers are complete), then the launch trigger.
  fused_pred_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  // OWNER (tasks = N x P, P page ranges of the slice per token)
  delay_consumers(args.delay_ns, tid);
  {
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    uint32_t pre = kNoTicket; // tid 0: the prefetched ticket (owner_tok has a consumer barrier
                              // after its polls)
    for (;;) {
      if (tid == 0) {
        gb_word = pre != kNoTicket ? pre : claim(arena, kCntOwnerTicket);
        pre = kNoTicket;
      }
      consumer_sync();
      const int task = int(gb_word);
      if (task >= n * P)
        break;
      if (tid == 0 && task + kGrid < n * P)
        pre = claim(arena, kCntOwnerTicket);
      const int t = task / P, p = task % P;
      owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P, kDownPagesPerSlice * (p + 1) / P,
                smem, tid);
    }
  }
  if (tid == 0)
    stamp(args, arena, cta, 9);
  // TAIL (the call's last layer; tasks = N x P, P record ranges per token)
  if (last_layer) {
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
  consumer_sync();
  if constexpr (nv) {
    tc_fence_before();
    if (warp == 0) {
      tc_fence_after();
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                   "r"(moe::kTcCols)
                   : "memory");
    }
  }
  if (tid == 0)
    gb_word = atomicAdd(cnt(arena, kCntExit), 1u);
  consumer_sync();
  if ((gb_word + 1u) % uint32_t(kGrid) == 0u) {
    fence_acq_rel_gpu();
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
  }
}

} // namespace moeb
} // namespace m3moe
