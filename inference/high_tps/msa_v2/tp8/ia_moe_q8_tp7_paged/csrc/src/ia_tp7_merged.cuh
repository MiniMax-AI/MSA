#pragma once
// Single-pass TP7 attention: the main sixteen-head panel and the tail panel's active heads in one
// schedule. The tail heads ride along the main phases instead of a second padded panel pass:
//   PROJ    the tail heads' tile pairs on CTAs 136..147 (no main PROJ, item, COMBINE or OPROJ
//   part),
//           from the main NORM's packed xq pages (the tail NORM is the same function of the same
//           rows); the tail K head is the main K head (same rows of the same packed Wk).
//   QKFIN   the tail heads on CTAs 147, 146, .. after their PROJ pairs.
//   ATTN    every (token, split) item runs twice on its item CTA: the main heads, then (positions
//           n .. 2n - 1) the tail heads, with the step's K8 rows of the main arena.
//   COMBINE the tail (token, head) tasks on CTAs 128..147.
//   OPROJ   each main OPROJ CTA folds its chunk's tail rows (the tail Wo half pages of the active
//           heads) after its main tiles and publishes main + tail as the one BF16 RS record.
// Per head every value uses the same arithmetic and operands as the two-panel formulation:
// a tile's PROJ accumulation stays on one CTA, items and COMBINE are per head, and the tail OPROJ
// fold sums the active warps' partials in warp order (the inactive heads' warps contribute exact
// zeros there, which never change an IEEE sum that starts from +0). The selection ACK is sent by
// the last CTA to finish its plan (every selection read precedes it), so no grid rendezvous holds
// the SMs at the end.
#include "ia_dcp8_attn.cuh"

namespace m3ia {
namespace tp7 {

constexpr int kTailCta0 = attn::kProjCtas;           // 136
constexpr int kTailCtas = kGrid - kTailCta0;         // 12
constexpr int kTailMaxHeads = 4;                     // the merged schedule's tail bound
constexpr int kTailCombCta0 = kQ * kMaxHeads;        // 128
constexpr int kTailCombCtas = kGrid - kTailCombCta0; // 20
constexpr int kTailWoBar = 5;                        // g_xq_bar of the tail Wo images (phase 1)
constexpr uint32_t kTailWoScaleOff = page_scale_off(1, attn::kOprojGroupsHalf);
constexpr uint32_t kTailWoFragBytesPerHead = 6u * kFragBytes;
constexpr uint32_t kTailWoScaleBytesPerHead = 6u * kTileScaleBytesBf;
// The tail Wo images land in the TMEM tiles' smem pages once the producers' TMEM fill has read
// them: image j (tile j's active-head groups) at half page j of tiles kOTmemTile0.., fragments
// first and its scales at kTailImgScaleOff, all below the half page's own scale block (which the
// TMEM-tile OPROJ still reads); so the images do not wait for the smem tiles 0 and 1.
constexpr uint32_t kTailImgBase =
    attn::kOResPagesOff + uint32_t(attn::kOTmemTile0) * attn::kWoTileBytes;
constexpr uint32_t kTailImgScaleOff = uint32_t(kTailMaxHeads) * kTailWoFragBytesPerHead;
// The tail heads' fold partials (slot h = tail head h, the main fold's layout) in the rest of the
// first TMEM tile half page's freed fragment area, after tail image 0 and its scales: the tail fold
// runs right behind each warp's TMEM tiles, without waiting for the main fold sum.
constexpr uint32_t kTailFoldOff =
    kTailImgBase + kTailImgScaleOff + uint32_t(kTailMaxHeads) * kTailWoScaleBytesPerHead;
// First-ring stagger: the main PROJ CTAs other than the attention NORM CTAs hold their first ring
// of weight pages this long after entry, so the NORM's row and gamma copies (which every PROJ
// waits for through the packed xq pages) are not queued behind ~20 MB of first-ring weight
// traffic. The NORM CTAs, the K-head PROJ CTAs (the step's K8 rows every item injects) and the
// tail PROJ CTAs (the longest PROJ chains) issue at once.
constexpr uint32_t kFirstRingStaggerNs = 4000u;
// The blocks the scheduler places after the predecessor MoE's routed roles have left (on the SMs
// of its OWNER roles, which exit behind the all-gather packets the NORM decodes): no stagger, and
// their PROJ tail pages go to L2 at entry. A placement heuristic only (hints and timing).
constexpr int kLateLandCta0 = kGrid - 56;
static_assert(kLateLandCta0 > 16 && kLateLandCta0 <= attn::kProjLateCta0,
              "late-landing blocks lie above the NORM CTAs and include the late PROJ CTAs");
__device__ __forceinline__ void first_ring_stagger() {
  uint64_t t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < kFirstRingStaggerNs);
}
static_assert(kTailCtas == 12 && kTailMaxHeads * attn::kQkPairs <= 3 * kTailCtas &&
                  2 * kTailMaxHeads <= kTailCtas && kQ * kTailMaxHeads <= 2 * kTailCombCtas &&
                  kTailMaxHeads <= kConsumerWarps && kTailCombCta0 >= kOprojCtas &&
                  kTailCombCta0 + kTailCombCtas == kGrid,
              "tail roles: PROJ pairs on CTAs 136..147 (at most three each), QKFIN on 2 x heads of "
              "them, COMBINE on CTAs 128..147 (at most two each), no OPROJ CTA among them");
static_assert(kTailWoBar > attn::kAPreBar && kTailWoBar < attn::kQkMaxItems &&
                  kTailWoBar >= kOprojTilesPerCta,
              "the tail Wo barrier is a PROJ xq barrier no item prefetch or OPROJ tile uses");
static_assert(attn::kOTmemTiles * 2 >= kOprojTilesPerCta &&
                  kTailImgScaleOff + uint32_t(kTailMaxHeads) * kTailWoScaleBytesPerHead <=
                      kTailWoScaleOff,
              "the four tail Wo images fit the TMEM tiles' half pages below their scale blocks");
static_assert(kTailFoldOff % 16u == 0u &&
                  kTailFoldOff + uint32_t(kTailMaxHeads) * kQ * attn::kOResFoldPitch * 4u <=
                      kTailImgBase + kTailWoScaleOff,
              "the tail fold partials fit below the first TMEM tile half page's scale block");
static_assert(kOprojTilesPerCta * attn::kWoHalfPageBytes <= 2u * attn::kWoTileBytes &&
                  kTailWoScaleOff + kTailMaxHeads * kTailWoScaleBytesPerHead <=
                      attn::kWoHalfPageBytes &&
                  kTailMaxHeads * kTailWoFragBytesPerHead <= kTailWoScaleOff,
              "the four tail Wo images (half-page layout) fit the smem tiles 0 and 1");

// Block -> role (a bijection of the kGrid CTAs): the K head's PROJ pairs (roles kKHeadRole0 ..
// + kQkPairs - 1), whose K8 records every attention item injects, run on the blocks kKRoleBlock0
// .. (dispatched early, as the predecessor MoE's shared-expert roles leave) in exchange for the
// roles kKRoleBlock0 .. (head 2's PROJ pairs), which run on the K head's former blocks. Every role
// keeps its work, operands and records; only the SM / landing time of these 16 roles changes.
constexpr int kKHeadRole0 = attn::kProjCtas - attn::kQkPairs; // 128
constexpr int kKRoleBlock0 = 16;
// The tail roles kTailCta0 .. kGrid - 1 run on blocks kTailRoleBlock0 .. (dispatched at the end of
// the predecessor MoE's routed stream, ahead of its OWNER CTAs' SMs) in exchange for the roles
// there (main PROJ pairs of heads 10 and 11), which take the tail roles' last blocks.
constexpr int kTailRoleBlock0 = 80;
__device__ __forceinline__ int role_of_block(int b) {
  return b >= kKRoleBlock0 && b < kKRoleBlock0 + attn::kQkPairs    ? b - kKRoleBlock0 + kKHeadRole0
         : b >= kKHeadRole0 && b < kKHeadRole0 + attn::kQkPairs    ? b - kKHeadRole0 + kKRoleBlock0
         : b >= kTailRoleBlock0 && b < kTailRoleBlock0 + kTailCtas ? b - kTailRoleBlock0 + kTailCta0
         : b >= kTailCta0                                          ? b - kTailCta0 + kTailRoleBlock0
                                                                   : b;
}
static_assert(kTailRoleBlock0 >= 80 &&
                  kTailRoleBlock0 + kTailCtas <= kKHeadRole0 - 2 * attn::kQkPairs,
              "the tail roles' blocks hold plain main PROJ roles above the QKFIN CTAs");
static_assert(kKRoleBlock0 >= kQ * proj::kNormAttnSlices &&
                  kKRoleBlock0 + attn::kQkPairs <= kKHeadRole0 &&
                  kKHeadRole0 == 16 * attn::kQkPairs,
              "the swapped role ranges are disjoint PROJ pair ranges above the NORM CTAs");

// OPROJ gate of a call with a third item round: its last tokens' O records land about one item
// later than the others', so the gate releases with up to this many tokens behind (their records
// are then polled record by record, o_operands_rec_pair); two rounds keep kOprojLateTokens.
constexpr int kOprojLateTokens3 = 4;

// Pair q of the tail PROJ (q = 8 h + p, h < tail heads) runs on CTA kTailCta0 + q % kTailCtas.
__device__ __forceinline__ int tail_pairs_of(int cta, int ta) {
  const int c = cta - kTailCta0, n = attn::kQkPairs * ta;
  return c < 0 || c >= n ? 0 : (n - 1 - c) / kTailCtas + 1;
}
// QKFIN task i = 2 h + half of the tail runs on CTA kGrid - 1 - i (the CTAs with the fewest pairs).
__device__ __forceinline__ int tail_qkfin_task(int cta, int ta) {
  const int i = kGrid - 1 - cta;
  return i >= 0 && i < 2 * ta ? i : -1;
}

// The 7 K pages ks0 .. ks1 - 1 of PROJ pair `pair` of head h (tiles 16 h + 2 pair, + 1): the page
// stream of attn::produce_qk_pages for that pair.
__device__ __forceinline__ void produce_qk_pair_pages(Producer &prod, const uint8_t *qk_pages,
                                                      int h, int pair, uint32_t wsc_s, int ks0,
                                                      int ks1) {
  const int tile0 = 16 * h + 2 * pair;
#pragma unroll 1
  for (int ks = ks0; ks < ks1; ++ks) {
    const int page0 = tile0 * kProjPages + ks;
    const int page1 = page0 + kProjPages;
    prod.wait_empty();
    const uint32_t slot = prod.item & (kRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    if (prod.ptid == 0) {
      mbar_arrive_expect_tx(full, 2 * kQkPageBytes);
      const uint32_t dst = prod.ring.ring_s + slot * kRingSlotBytes;
      const uint8_t *src1 = qk_pages + size_t(page1) * kQkPageBytes;
      bulk_g2s_hint(dst, qk_pages + size_t(page0) * kQkPageBytes, kQkPageBytes, full, prod.policy);
      bulk_g2s_hint(dst + kQkPageBytes, src1, kQkFragBytes, full, prod.policy);
      bulk_g2s_hint(wsc_s + uint32_t(ks) * attn::kQkScaleBytes, src1 + kQkFragBytes,
                    attn::kQkScaleBytes, full, prod.policy);
    } else if ((prod.ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++prod.item;
  }
}

// L2 prefetch of the CTA's tail PROJ pages (pairs after the first ring), one 128-B line per
// consumer thread and step. A hint only.
__device__ __forceinline__ void tail_proj_prefetch_l2(const uint8_t *qk_pages, int cta, int ta,
                                                      int tid) {
  constexpr int kLinesPerPage = int(kQkPageBytes / 128u);
  const int np = tail_pairs_of(cta, ta);
#pragma unroll 1
  for (int k = 0; k < np; ++k) {
    const int q = cta - kTailCta0 + k * kTailCtas, h = q / attn::kQkPairs,
              pair = q - h * attn::kQkPairs;
    const int first = k == 0 ? attn::kQkFirstPages : 0;
    const int lines = (kProjPages - first) * 2 * kLinesPerPage;
#pragma unroll 1
    for (int l = tid; l < lines; l += kConsumerThreads) {
      const int i = l / (2 * kLinesPerPage), r = l - i * (2 * kLinesPerPage);
      const int ks = first + i;
      const int page = (16 * h + 2 * pair + (r >= kLinesPerPage ? 1 : 0)) * kProjPages + ks;
      const uint8_t *p = qk_pages + size_t(page) * kQkPageBytes +
                         size_t(r >= kLinesPerPage ? r - kLinesPerPage : r) * 128u;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
    }
  }
}

// tail_proj_prefetch_l2 issued by the producer threads (stride kProducerThreads) right after the
// tail CTA's first ring, at launch: the tail CTAs stream twice the PROJ bytes of a main PROJ CTA,
// so their later pages go to L2 alongside every CTA's first ring instead of after the NORM. A hint
// only: no data changes.
__device__ __forceinline__ void tail_proj_prefetch_l2_entry(const uint8_t *qk_pages, int cta,
                                                            int ta, int ptid) {
  constexpr int kLinesPerPage = int(kQkPageBytes / 128u);
  const int np = tail_pairs_of(cta, ta);
#pragma unroll 1
  for (int k = 0; k < np; ++k) {
    const int q = cta - kTailCta0 + k * kTailCtas, h = q / attn::kQkPairs,
              pair = q - h * attn::kQkPairs;
    const int first = k == 0 ? attn::kQkFirstPages : 0;
    const int lines = (kProjPages - first) * 2 * kLinesPerPage;
#pragma unroll 1
    for (int l = ptid; l < lines; l += kProducerThreads) {
      const int i = l / (2 * kLinesPerPage), r = l - i * (2 * kLinesPerPage);
      const int ks = first + i;
      const int page = (16 * h + 2 * pair + (r >= kLinesPerPage ? 1 : 0)) * kProjPages + ks;
      const uint8_t *p = qk_pages + size_t(page) * kQkPageBytes +
                         size_t(r >= kLinesPerPage ? r - kLinesPerPage : r) * 128u;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
    }
  }
}

// attn::op_proj for pair `pair` of head h: the same steps in the same order; the partial records
// go to `arena` (the tail arena) with its epoch.
__device__ __forceinline__ void op_proj_pair(Consumer &cons, uint8_t *smem, uint8_t *arena,
                                             uint32_t xq_bar, uint32_t epoch, int h, int pair,
                                             int tid, int lane, int warp) {
  const uint32_t act_s = smem_u32(smem + proj::kActOff);
  constexpr uint32_t kScaleOff = page_scale_off(1, attn::kQkGroups);
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i = 0; i < kProjPages; ++i) {
    mbar_wait(xq_bar + 8u * uint32_t(i), 0);
    const uint32_t slot_s = cons.acquire();
    const uint32_t page_s = act_s + uint32_t(i) * arena::kXqPkPage;
    const uint32_t wsc1_s = smem_u32(smem + attn::kQkWscOff) + uint32_t(i) * attn::kQkScaleBytes;
    uint4 wa0[4], wa1[4];
    float sa0_lo[4], sa0_hi[4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const int g = warp * 4 + g4;
      const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
      wa0[g4] = lds_128(slot_s + off);
      wa1[g4] = lds_128(slot_s + kQkPageBytes + off);
      wt_scale_pair_bf(slot_s, kScaleOff, g, lane, sa0_lo[g4], sa0_hi[g4]);
    }
    cons.release(lane);
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const int g = warp * 4 + g4;
      const uint2 bw = lds_64(page_s + uint32_t(lane >> 2) * arena::kXqPkRow + uint32_t(g) * 32u +
                              uint32_t(lane & 3) * 8u);
      uint32_t bh[4];
      attn::b_f16_from_e4m3(bw.x, bw.y, bh);
      float sa1_lo, sa1_hi, sb_lo, sb_hi;
      wt_scale_pair_bf(wsc1_s, 0u, g, lane, sa1_lo, sa1_hi);
      act_scale_pair_bf(page_s + arena::kXqPkScaleOff, g, lane, sb_lo, sb_hi);
      float d0[4], d1[4];
      attn::qmma_zero_f16b(d0, wa0[g4], bh);
      attn::qmma_zero_f16b(d1, wa1[g4], bh);
      ia_scaled_accumulate_quad(run0, d0, sa0_lo[g4], sa0_hi[g4], sb_lo, sb_hi);
      ia_scaled_accumulate_quad(run1, d1, sa1_lo, sa1_hi, sb_lo, sb_hi);
    }
  }
  cp_async_wait_all();
  const int tile0 = 16 * h + 2 * pair;
  attn::qk_flush2(smem, arena, tile0, 0, tile0 + 1, 0, tid, lane, warp, run0, run1, epoch);
}

// attn::op_qkfin of query head h (< 16) on token half `half` (warps 4 half .. 4 half + 3 real, the
// other four a warm pass): the same records, arithmetic and stores. early: the whole CTA runs the
// pass warm (no record wait, every store predicated off, its operands read from the fold region
// as op_qkfin's early pass does) while the tail CTA waits for the NORM, so the real pass after its
// PROJ pairs runs from a warm instruction cache.
__device__ __forceinline__ void op_qkfin_half(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                              uint32_t epoch, int half, int h, int lane, int warp,
                                              bool early = false) {
  const __nv_bfloat16 *gamma_s = reinterpret_cast<const __nv_bfloat16 *>(
      smem + (early ? attn::kQfEarlyGammaOff : attn::kQfPreGammaOff));
  const bool warm = early || (warp >> 2) != half;
  const int tok = warp;
  const uint64_t *part = attn::qk_part_base(arena, h, 0, tok) + 4 * lane;
  const float *rope_s = reinterpret_cast<const float *>(
                            smem + (early ? attn::kQfEarlyRopeOff : attn::kQfPreRopeOff)) +
                        tok * kR;
  uint64_t lo[4], hi[4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
    ld_rec_gpu(part + (q >> 1) * 128 + (q & 1) * 2, lo[q], hi[q]);
  uint32_t pending = 0xfu;
#pragma unroll 1
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if (((pending >> q) & 1u) &&
          (uint32_t(lo[q] >> 32) != epoch || uint32_t(hi[q] >> 32) != epoch))
        miss |= 1u << q;
    if (warm || __all_sync(0xffffffffu, miss == 0u))
      break;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if ((miss >> q) & 1u)
        ld_rec_gpu(part + (q >> 1) * 128 + (q & 1) * 2, lo[q], hi[q]);
    pending = miss;
  }
  uint4 raw;
  {
    const float4 v0 = make_float4(attn::qk_rec_val(lo[0]), attn::qk_rec_val(hi[0]),
                                  attn::qk_rec_val(lo[1]), attn::qk_rec_val(hi[1]));
    const float4 v1 = make_float4(attn::qk_rec_val(lo[2]), attn::qk_rec_val(hi[2]),
                                  attn::qk_rec_val(lo[3]), attn::qk_rec_val(hi[3]));
    raw.x = pack_bf16x2(v0.x, v0.y);
    raw.y = pack_bf16x2(v0.z, v0.w);
    raw.z = pack_bf16x2(v1.x, v1.y);
    raw.w = pack_bf16x2(v1.z, v1.w);
  }
  const float mean = attn::qk_torch_mean(raw, false, lane);
  const float rs = gemma_rs_mean(mean, kRmsNormEps);
  float v[8], n[8];
  {
    const uint4 gg = *reinterpret_cast<const uint4 *>(gamma_s + lane * 8);
    const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      n[2 * j] = gemma_apply(bf16_lo(rw[j]), rs, bf16_lo(gw[j]));
      n[2 * j + 1] = gemma_apply(bf16_hi(rw[j]), rs, bf16_hi(gw[j]));
    }
  }
  if (lane < 8) {
    const bool lo4 = lane < 4;
    const int partner = lo4 ? lane + 4 : lane - 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
      const int d = (lo4 ? lane : lane - 4) * 8 + i;
      const float c = rope_s[d], sn = rope_s[32 + d];
      float oa, ob;
      if (lo4) {
        rope_pair(n[i], other, c, sn, oa, ob);
        v[i] = oa;
      } else {
        rope_pair(other, n[i], c, sn, oa, ob);
        v[i] = ob;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = n[i];
  }
  const uint32_t qlo = e4m3x2_from_f32(v[0], v[1]) | (e4m3x2_from_f32(v[2], v[3]) << 16);
  const uint32_t qhi = e4m3x2_from_f32(v[4], v[5]) | (e4m3x2_from_f32(v[6], v[7]) << 16);
  asm volatile("" ::"r"(qlo), "r"(qhi));
  const int gh = head_base_of_rank(a.rank) + h;
  coll::st_rec_gpu_if(!warm, arena + arena::qag_off(tok, gh, lane), qlo, qhi, 0u, epoch);
}

// attn::op_attn_item with the item's Q records read from qarena (heads >= qactive: zero rows, never
// waited for), its PV records stored to parena (heads < qactive), the step's K8 rows from karena
// (epoch kepoch), and the next item's Q records prefetched from nqarena. The same instructions
// otherwise.
__device__ __forceinline__ void op_attn_item_x(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                               uint8_t *karena, const uint8_t *qarena,
                                               uint8_t *parena, const uint8_t *nqarena,
                                               uint32_t epoch, uint32_t kepoch, int qactive, int t,
                                               int s, int g, int gslot, int tid, int lane, int warp,
                                               const attn::AttnPlan &pl, int pre, int next,
                                               uint64_t *xq_bars, int P, bool mid_arrive) {
  using namespace attn;
  float *score = reinterpret_cast<float *>(smem + kAScoreOff);
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);
  const uint32_t q16_s = smem_u32(smem + kAQ16Off);
  const uint32_t p16_s = smem_u32(smem + kAP16Off);
  const int gh0 = head_base_of_rank(g);
  const int hq0 = tid >> 5, hq1 = (tid + kConsumerThreads) >> 5;
  const bool qv0 = hq0 < qactive, qv1 = hq1 < qactive;
  const uint8_t *qa0 = qarena + arena::qag_off(t, gh0 + hq0, lane);
  const uint8_t *qa1 = qarena + arena::qag_off(t, gh0 + hq1, lane);
  uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0, klo = 0, khi = 0;
  if (pre < 1) {
    if (qv0)
      ld_attention_rec(qa0, lo0, hi0);
    if (qv1)
      ld_attention_rec(qa1, lo1, hi1);
  }
  int ids[kBlocksPerSplit];
  int idmax = -1;
#pragma unroll
  for (int p = 0; p < kBlocksPerSplit; ++p) {
    ids[p] = split_block(pl, a.rank, t, s, p);
    idmax = max(idmax, ids[p]);
  }
  const bool needk = idmax * kBlockTokens + kBlockTokens - 1 >= P;
  const uint8_t *ka = karena + arena::k8_rec_off(tid >> 5, lane);
  const bool vk = needk && tid < (t + 1) * 32;
  if (pre >= 1) {
    mbar_wait(smem_u32(xq_bars + kAPreBar), uint32_t(pre) & 1u);
    const uint32_t qp = smem_u32(smem + kAQPreOff) + uint32_t(tid) * 16u;
    const uint4 r0 = lds_128(qp), r1 = lds_128(qp + uint32_t(kConsumerThreads) * 16u);
    lo0 = uint64_t(r0.x) | (uint64_t(r0.y) << 32);
    hi0 = uint64_t(r0.z) | (uint64_t(r0.w) << 32);
    lo1 = uint64_t(r1.x) | (uint64_t(r1.y) << 32);
    hi1 = uint64_t(r1.z) | (uint64_t(r1.w) << 32);
    if (vk) {
      const uint4 rk = lds_128(smem_u32(smem + kAK8PreOff) + uint32_t(tid) * 16u);
      klo = uint64_t(rk.x) | (uint64_t(rk.y) << 32);
      khi = uint64_t(rk.z) | (uint64_t(rk.w) << 32);
    }
  } else if (vk) {
    ld_rec_gpu(ka, klo, khi);
  }
  if (!qv0) {
    lo0 = 0u;
    hi0 = uint64_t(epoch) << 32;
  }
  if (!qv1) {
    lo1 = 0u;
    hi1 = uint64_t(epoch) << 32;
  }
  for (;;) {
    const bool m0 = uint32_t(hi0 >> 32) != epoch, m1 = uint32_t(hi1 >> 32) != epoch,
               mk = vk && uint32_t(khi >> 32) != kepoch;
    if (!(m0 || m1 || mk))
      break;
    if (m0)
      ld_attention_rec(qa0, lo0, hi0);
    if (m1)
      ld_attention_rec(qa1, lo1, hi1);
    if (mk)
      ld_rec_gpu(ka, klo, khi);
  }
  const uint32_t item0 = cons.item;
  const uint32_t kv_s = cons.acquire();
  cons.skip_release();
  if (vk) {
    const int kj = tid >> 5;
    const uint2 kq = make_uint2(uint32_t(klo), uint32_t(klo >> 32));
#pragma unroll
    for (int p = 0; p < kBlocksPerSplit; ++p) {
      const int b = ids[p];
      const int r = P + kj - (b < 0 ? 0 : b) * kBlockTokens;
      if (b >= 0 && r >= 0 && r < kBlockTokens)
        sts_64(kv_s + uint32_t(p) * kKvPanelStride + uint32_t(r) * kD + uint32_t(lane) * 8u, kq);
    }
  }
  {
    const uint32_t grp = q16_s + uint32_t(lane >> 2) * 1024u;
    const uint32_t words[2][2] = {{uint32_t(lo0), uint32_t(lo0 >> 32)},
                                  {uint32_t(lo1), uint32_t(lo1 >> 32)}};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t chunk = grp + uint32_t(warp * 4 + ((2 * (lane & 3) + w) & 3)) * 16u +
                             uint32_t((lane & 3) >> 1) * 8u;
      sts_64(chunk, make_uint2(f16x2_from_e4m3x2(words[0][w]), f16x2_from_e4m3x2(words[1][w])));
      sts_64(chunk + 512u, make_uint2(f16x2_from_e4m3x2(words[0][w] >> 16),
                                      f16x2_from_e4m3x2(words[1][w] >> 16)));
    }
  }
  consumer_sync();
  if (mid_arrive)
    asm volatile("bar.arrive %0, %1;" ::"n"(kOMidBarrier), "n"(kBlock) : "memory");
  if (next >= 0 && tid == 0) {
    const uint32_t bar = smem_u32(xq_bars + kAPreBar);
    const bool next_k = ((next >> 6) & 1) != 0;
    fence_proxy_async();
    mbar_arrive_expect_tx(bar, kAQPreBytes + (next_k ? kAK8PreBytes : 0u));
    bulk_g2s(smem_u32(smem + kAQPreOff),
             nqarena + arena::qag_off(next & 7, head_base_of_rank((next >> 3) & 7), 0), kAQPreBytes,
             bar);
    if (next_k)
      bulk_g2s(smem_u32(smem + kAK8PreOff), karena + arena::k8_rec_off(0, 0), kAK8PreBytes, bar);
  }
  uint4 aq[kD / 32][2];
#pragma unroll
  for (int gg = 0; gg < kD / 32; ++gg) {
    aq[gg][0] = lds_128(q16_s + uint32_t(gg) * 1024u + uint32_t(lane) * 16u);
    aq[gg][1] = lds_128(q16_s + uint32_t(gg) * 1024u + 512u + uint32_t(lane) * 16u);
  }
  const uint32_t kmat = kv_s + uint32_t(lane & 7) * kKvPanelStride +
                        uint32_t(2 * warp + (lane >> 4)) * kD + uint32_t((lane >> 3) & 1) * 16u;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int gg = 0; gg < kD / 32; ++gg) {
    const uint4 b = ldsm_x4_b16(kmat + uint32_t(gg) * 32u);
    qmma_f16a(acc[0], aq[gg][0], aq[gg][1], b.x, b.y);
    qmma_f16a(acc[1], aq[gg][0], aq[gg][1], b.z, b.w);
  }
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int key = warp * 16 + nt * 8 + t2;
    const int quad = key >> 2, in_quad = key & 3;
    float *lo = score + quad * kAScoreKeyStride + 4 * g8 + in_quad;
    lo[0] = acc[nt][0];
    lo[1] = acc[nt][1];
    float *hi = lo + 4 * 8;
    hi[0] = acc[nt][2];
    hi[1] = acc[nt][3];
  }
  consumer_sync();
  const float c = __fmul_rn(a.softmax_scale, 1.4426950408889634f);
  const int qpos = P + t;
  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = (lane & 1) ? ids[4 + i] : ids[i];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  softmax_prod_heads2(score, p16_s, stat_s, sv, warp, lane, c);
  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  pv16_compute_store(kv_s, p16_s, stat_s, parena + arena::pvin_off(t, gslot, 0), warp, lane, epoch,
                     qactive);
  // barrier 13: the producer warps' PV (value dims 128..191) has read the item's KV panels too
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");
  const uint32_t slot0 = item0 & (kRingSlots - 1);
  __syncwarp();
  if (lane == 0)
    mbar_arrive_count(cons.ring.empty_s + slot0 * 8, 32);
}

// attn::op_combine_dcp8 of (token t, head h) (an active head): the same polls and arithmetic.
__device__ __forceinline__ void op_combine_task(const attn::AttnPlan &pl, uint8_t *arena,
                                                uint32_t epoch, int t, int h, int lane, int warp) {
  using namespace attn;
  if (warp >= 6)
    return;
  const int S = pl.stot[t];
  constexpr size_t kSlotStride = size_t(kMaxHeads) * arena::kAttnRecPerHead * 16;
  const int d = warp * 32 + lane;
  const uint8_t *rb = arena + arena::pvin_off(t, 0, h) + size_t(arena::pv_record_of(d)) * 16;
  uint64_t lo[arena::kMaxGlobalSplits], hi[arena::kMaxGlobalSplits];
#pragma unroll
  for (int s = 0; s < arena::kMaxGlobalSplits; ++s) {
    lo[s] = 0u;
    hi[s] = (uint64_t(epoch) << 32) | __float_as_uint(-INFINITY);
    if (s < S)
      ld_attention_rec(rb + s * kSlotStride, lo[s], hi[s]);
  }
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int s = 0; s < arena::kMaxGlobalSplits; ++s)
      miss |= uint32_t(uint32_t(hi[s] >> 32) != epoch) << s;
    if (!miss)
      break;
#pragma unroll
    for (int s = 0; s < arena::kMaxGlobalSplits; ++s)
      if ((miss >> s) & 1u)
        ld_attention_rec(rb + s * kSlotStride, lo[s], hi[s]);
  }
  float lse_rec = -INFINITY;
#pragma unroll
  for (int s = 0; s < arena::kMaxGlobalSplits; ++s)
    if (lane == s)
      lse_rec = __uint_as_float(uint32_t(hi[s]));
  float wl;
  {
    const float M = warp_max(lse_rec);
    float w = 0.f;
    if (lane < arena::kMaxGlobalSplits && lse_rec != -INFINITY)
      w = a4_exp2(__fsub_rn(lse_rec, M));
    const float W = warp_sum(w);
    wl = W > 0.f ? __fdiv_rn(w, W) : 0.f;
  }
  float acc = 0.f;
#pragma unroll
  for (int s = 0; s < arena::kMaxGlobalSplits; ++s) {
    const uint32_t w = (d & 8) ? uint32_t(lo[s] >> 32) : uint32_t(lo[s]);
    const float part = bf16_bits_to_f32((d & 1) ? (w >> 16) : (w & 0xffffu));
    acc = fmaf(__shfl_sync(0xffffffffu, wl, s), part, acc);
  }
  const float v = round_bf16(acc);
  const float amax = warp_max(fabsf(v));
  const int e = mx_exponent_bf16_value(amax);
  const uint32_t pb = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);
  const int gq = h * 6 + warp;
  const uint32_t se = uint32_t(mx_scale_byte(e)), s16 = se ? se << 7 : 0x0040u;
  uint32_t wq = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    wq |= (__shfl_sync(0xffffffffu, pb, (lane & ~3) + j) & 0xffu) << (8 * j);
  const uint32_t whi = __shfl_sync(0xffffffffu, wq, (lane + 16) & 31);
  if (lane < 16 && (lane & 3) == 0)
    st_rec_gpu(arena + arena::orec_off(gq, t, lane >> 2), wq, whi, s16, epoch);
}

// attn::op_oproj_dcp8 of the main panel followed by the chunk's tail rows: the tail Wo half pages
// (half 0, the active heads' groups and scales) land on g_xq_bar[kTailWoBar] (phase 1) in the smem
// tiles 0 and 1 once those tiles are consumed; warp w < ta folds tail head w over the four tiles
// in tail-panel order (warps w >= ta and the second K half fold +0 products), and
// the record is BF16(P0 + P1) with P0 / P1 the main / tail sums over the warps in warp order.
__device__ __forceinline__ void op_oproj_merged(const MegaArgs &a, const MegaArgs &at,
                                                uint8_t *smem, uint8_t *arena, uint8_t *tarena,
                                                uint32_t epoch, uint32_t tepoch, int ta, int cta,
                                                int lane, int warp, uint64_t *xq_bars,
                                                uint32_t tmem, uint32_t tmem_bar, int tile_first,
                                                int late_tokens) {
  using namespace attn;
  constexpr uint32_t kScaleOff = page_scale_off(1, kOprojGroupsHalf);
  // Tail fold units (head h < ta, tile j): head h on warps h wph .. h wph + wph - 1 (wph = the
  // warps per head), tiles j = warp % wph, + wph, ...; every unit of a head on one warp's operands,
  // each unit into fold slot h (tail-panel warp h), preserving the per-unit accumulation order.
  const int wph = ta > 0 ? kConsumerWarps / ta : kConsumerWarps;
  const int th = ta > 0 ? warp / wph : 0;
  const bool tail_warp = ta > 0 && th < ta && (warp - th * wph) < kOprojTilesPerCta;
  uint32_t b0[2][7], b1[2][7];
  float sb_lo[2][7], sb_hi[2][7];
  {
    const bool gate = (lane & 3) == 0;
    const uint8_t *rb = arena + arena::orec_off(0, lane >> 2, 0);
    const uint8_t *p0 = rb + size_t(warp * 6) * kORecGroupStride;
    const uint8_t *p1 = rb + size_t(kOprojGroupsHalf + warp * 6) * kORecGroupStride;
    uint64_t l0 = 0u, h0 = uint64_t(epoch) << 32, l1 = 0u, h1 = uint64_t(epoch) << 32;
    if (gate) {
      ld_rec_gpu(p0, l0, h0);
      ld_rec_gpu(p1, l1, h1);
    }
    for (;;) {
      const bool behind = uint32_t(h0 >> 32) != epoch || uint32_t(h1 >> 32) != epoch;
      if (__popc(__ballot_sync(0xffffffffu, behind)) <= late_tokens)
        break;
      if (uint32_t(h0 >> 32) != epoch)
        ld_rec_gpu(p0, l0, h0);
      if (uint32_t(h1 >> 32) != epoch)
        ld_rec_gpu(p1, l1, h1);
    }
  }
  {
    uint64_t olo[2][7], ohi[2][7];
#pragma unroll
    for (int half = 0; half < 2; ++half)
      o_rec_issue(arena, half * kOprojGroupsHalf + warp * 6, false, lane, olo[half], ohi[half]);
    o_operands_rec_pair(arena, epoch, warp * 6, kOprojGroupsHalf + warp * 6, lane, olo, ohi, b0, b1,
                        sb_lo, sb_hi);
  }
  uint32_t bh[2][6][4];
#pragma unroll
  for (int half = 0; half < 2; ++half)
#pragma unroll
    for (int i = 0; i < 6; ++i)
      b_f16_from_e4m3(b0[half][i], b1[half][i], bh[half][i]);
  float *fold = reinterpret_cast<float *>(smem + kOResFoldOff);
#pragma unroll 1
  for (int jj = 0; jj < kOTmemTile0; ++jj) {
    const int j = jj ^ tile_first;
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    mbar_wait(smem_u32(xq_bars + j), kOResParity);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t page_s = smem_u32(smem + kOResPagesOff) + uint32_t(j) * kWoTileBytes +
                              uint32_t(half) * kWoHalfPageBytes;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int g = warp * 6 + i;
        const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
        float sa_lo, sa_hi;
        wt_scale_pair_bf(page_s, kScaleOff, g, lane, sa_lo, sa_hi);
        float d[4];
        qmma_zero_f16b(d, aw, bh[half][i]);
        ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, sb_lo[half][i], sb_hi[half][i]);
      }
    }
    store_partial(fold, kOResFoldPitch, warp, j, lane, run);
  }
  // the tail warp's head's O records, issued ahead of the TMEM tiles so that their round trip
  // overlaps them (o_operands_rec below re-polls any record still behind the tail epoch)
  uint64_t tolo[7], tohi[7];
  if (tail_warp)
    o_rec_issue(tarena, th * 6, false, lane, tolo, tohi);
  mbar_wait(tmem_bar, 0u);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
  for (int t = 0; t < kOTmemTiles; ++t) {
    const int j = kOTmemTile0 + t;
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t page_s = smem_u32(smem + kOResPagesOff) + uint32_t(j) * kWoTileBytes +
                              uint32_t(half) * kWoHalfPageBytes;
      uint4 alo[6], ahi[6];
#pragma unroll
      for (int i = 0; i < 6; ++i)
        oproj_tmem_ld8(oproj_tmem_addr(tmem, warp, t, half * 6 + i), alo[i], ahi[i]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        asm volatile(""
                     : "+r"(alo[i].x), "+r"(alo[i].y), "+r"(alo[i].z), "+r"(alo[i].w),
                       "+r"(ahi[i].x), "+r"(ahi[i].y), "+r"(ahi[i].z), "+r"(ahi[i].w));
        const int g = warp * 6 + i;
        float sa_lo, sa_hi;
        wt_scale_pair_bf(page_s, kScaleOff, g, lane, sa_lo, sa_hi);
        float d[4];
        qmma_zero_f16ab(d, alo[i], ahi[i], bh[half][i]);
        ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, sb_lo[half][i], sb_hi[half][i]);
      }
    }
    store_partial(fold, kOResFoldPitch, warp, j, lane, run);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  // the tail units, right behind the warp's TMEM tiles, into their own partial slots
  float *tfold = reinterpret_cast<float *>(smem + tp7::kTailFoldOff);
  if (tail_warp) {
    uint32_t tb0[7], tb1[7];
    float tsb_lo[7], tsb_hi[7];
    o_operands_rec(tarena, tepoch, th * 6, false, lane, tolo, tohi, tb0, tb1, tsb_lo, tsb_hi);
    uint32_t tbh[6][4];
#pragma unroll
    for (int i = 0; i < 6; ++i)
      b_f16_from_e4m3(tb0[i], tb1[i], tbh[i]);
    mbar_wait(smem_u32(xq_bars + tp7::kTailWoBar), 1u);
#pragma unroll 1
    for (int j = warp - th * wph; j < kOprojTilesPerCta; j += wph) {
      float run[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t page_s = smem_u32(smem + tp7::kTailImgBase) + uint32_t(j) * kWoHalfPageBytes;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int g = th * 6 + i;
        const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
        float sa_lo, sa_hi;
        wt_scale_pair_bf(page_s, tp7::kTailImgScaleOff, g, lane, sa_lo, sa_hi);
        float d[4];
        qmma_zero_f16b(d, aw, tbh[i]);
        ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, tsb_lo[i], tsb_hi[i]);
      }
      store_partial(tfold, kOResFoldPitch, th, j, lane, run);
    }
  }
  consumer_sync();
  static_assert(kQ == kConsumerWarps && kAttnRsRecPerTok <= 32, "one warp per token's RS records");
  const int t = warp;
  const int chunk = lane < kAttnRsRecPerTok ? cta : -1, rec = lane, r = kAttnRsRecElems * rec,
            row_end = 64;
  constexpr uint32_t kFoldWarpStride = kQ * kOResFoldPitch * sizeof(float);
  float sum[kAttnRsRecElems] = {};
  if (chunk >= 0) {
    uint32_t fw_s = smem_u32(fold + size_t(t) * kOResFoldPitch + r);
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      uint2 v = lds_64(fw_s);
      ia_add_pair(sum[0], sum[1], __uint_as_float(v.x), __uint_as_float(v.y));
      v = lds_64(fw_s + 8u);
      ia_add_pair(sum[2], sum[3], __uint_as_float(v.x), __uint_as_float(v.y));
      if (r + 4 < row_end) {
        v = lds_64(fw_s + 16u);
        ia_add_pair(sum[4], sum[5], __uint_as_float(v.x), __uint_as_float(v.y));
      }
      fw_s += kFoldWarpStride;
    }
  }
  if (ta > 0 && chunk >= 0) {
    float s1[kAttnRsRecElems] = {};
    uint32_t fw_s = smem_u32(tfold + size_t(t) * kOResFoldPitch + r);
#pragma unroll 1
    for (int w = 0; w < ta; ++w) {
      uint2 v = lds_64(fw_s);
      ia_add_pair(s1[0], s1[1], __uint_as_float(v.x), __uint_as_float(v.y));
      v = lds_64(fw_s + 8u);
      ia_add_pair(s1[2], s1[3], __uint_as_float(v.x), __uint_as_float(v.y));
      if (r + 4 < row_end) {
        v = lds_64(fw_s + 16u);
        ia_add_pair(s1[4], s1[5], __uint_as_float(v.x), __uint_as_float(v.y));
      }
      fw_s += kFoldWarpStride;
    }
#pragma unroll
    for (int j = 0; j < kAttnRsRecElems; ++j)
      if (r + j < 64)
        sum[j] = __fadd_rn(sum[j], s1[j]);
  }
  if (chunk >= 0) {
    const int owner = chunk / kChunksPerOwner, cprime = chunk - owner * kChunksPerOwner;
    st_rec(a.result_peers[owner] + arena::inbox1_off(epoch, a.rank, cprime, t, rec),
           pack_bf16x2(sum[0], sum[1]), pack_bf16x2(sum[2], sum[3]), pack_bf16x2(sum[4], sum[5]),
           epoch);
  }
  if (warp == 0) {
    __syncwarp();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                 "r"(kOTmemCols)
                 : "memory");
  }
}

__shared__ uint32_t g_epoch_t;  // the tail arena's epoch
__shared__ uint32_t g_epoch_tb; // the tail arena's use count

// OWNER placement: the (token, chunk) pairs of coll::owner_chunk_pair_producer on the kOwnCtas CTAs
// kOwnCta0.. (no OPROJ part), three pairs per CTA at once (the producer warps and two 128-thread
// consumer groups), instead of one pair on each of the first 56 CTAs. The OWNER waits for every
// rank's OPROJ records, so the CTAs that run it hold their SMs until the all-gather is published;
// with it on 20 CTAs only the last 20 blocks of the MoE grid (its dynamically claimed shared-expert
// roles) wait for them, and the OPROJ CTAs release their SMs to the routed roles at once.
constexpr int kOwnCta0 = kTailCombCta0;    // 128
constexpr int kOwnCtas = kGrid - kOwnCta0; // 20
constexpr int kOwnGroups = 3;              // producer warps, consumer warps 0..3, 4..7
constexpr int kOwnBar = 4;                 // CTA barrier: every smem user retired before the OWNER
constexpr uint32_t kOwnGroupBytes = 2u * (coll::kOwnerPairStageBytes + coll::kOwnerPairStreamBytes);
static_assert(kOwnCta0 >= kOprojCtas && kOwnCtas * kOwnGroups >= 56 &&
                  coll::kOwnerPairOff >= (kOwnGroups - 1) * kOwnGroupBytes + kOpScratchBytes,
              "OWNER CTAs run no OPROJ; their pair slices lie in the ring above the op scratch");

// coll::owner_chunk_pair_producer on a 128-thread group with named barrier bar_id and its stage /
// stream slice at scratch + off: the same polls, sums, stores and records.
__device__ __forceinline__ void owner_pair_group(uint8_t *const *peers, int rank, uint32_t epoch,
                                                 int tok0, int cp0, int tok1, int cp1, bool has1,
                                                 __nv_bfloat16 *attn_out, uint8_t *scratch,
                                                 uint32_t off, int ptid, int bar_id, bool dry) {
  using namespace coll;
  uint8_t *arena = peers[rank];
  const uint32_t stage_s = smem_u32(scratch + off);
  const uint32_t stream_off = off + 2u * kOwnerPairStageBytes;
  if (ptid < kWorld * kAttnRsRecPerTok) {
    const int src = ptid / kAttnRsRecPerTok, rec = ptid - src * kAttnRsRecPerTok;
    const uint8_t *p0 = arena + arena::inbox1_off(epoch, src, cp0, tok0, rec);
    const uint8_t *p1 = arena + arena::inbox1_off(epoch, src, cp1, tok1, rec);
    uint64_t lo0 = 0u, hi0 = 0u, lo1 = 0u, hi1 = 0u;
    bool w0 = true, w1 = has1;
    do {
      if (src == 0) {
        lo0 = lo1 = 0u;
        hi0 = hi1 = uint64_t(epoch) << 32;
      } else {
        if (w0)
          ld_rec(p0, lo0, hi0);
        if (w1)
          ld_rec(p1, lo1, hi1);
      }
      w0 = !dry && uint32_t(hi0 >> 32) != epoch;
      w1 = !dry && has1 && uint32_t(hi1 >> 32) != epoch;
    } while (w0 || w1);
    const uint32_t o =
        stage_s + uint32_t(src) * kOwnerPairSourceBytes + uint32_t(rec) * kOwnerPairRecBytes;
    sts_u32(o, uint32_t(lo0));
    sts_u32(o + 4u, uint32_t(lo0 >> 32));
    sts_u32(o + 8u, uint32_t(hi0));
    sts_u32(o + kOwnerPairStageBytes, uint32_t(lo1));
    sts_u32(o + kOwnerPairStageBytes + 4u, uint32_t(lo1 >> 32));
    sts_u32(o + kOwnerPairStageBytes + 8u, uint32_t(hi1));
  }
  named_sync(bar_id, 128);
  constexpr int kStreamHalfs = kAgGroupStreamBytes / 2;
  {
    const int task = ptid >> 6, row = ptid & 63, rec = row / kAttnRsRecElems,
              j = row - rec * kAttnRsRecElems;
    const uint32_t base = stage_s + uint32_t(task) * kOwnerPairStageBytes +
                          uint32_t(rec) * kOwnerPairRecBytes + uint32_t(j >> 1) * 4u;
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld; ++src) {
      const uint32_t w = lds_u32(base + uint32_t(src) * kOwnerPairSourceBytes);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
    }
    const uint16_t b = f32_to_bf16_bits(acc);
    uint16_t *stream =
        reinterpret_cast<uint16_t *>(scratch + stream_off + uint32_t(task) * kOwnerPairStreamBytes);
    const int grp = row >> 5, l = row & 31;
    stream[grp * kStreamHalfs + l] = b;
    if (l < kStreamHalfs - 32)
      stream[grp * kStreamHalfs + 32 + l] = 0;
    const int tok = task != 0 ? tok1 : tok0, cp = task != 0 ? cp1 : cp0;
    st_u16_if(!dry && (task == 0 || has1),
              reinterpret_cast<uint16_t *>(attn_out) + size_t(tok) * kH +
                  size_t(rank) * kOwnerRows + cp * 64 + row,
              b);
  }
  named_sync(bar_id, 128);
  if (ptid < 2 * kWorld * kAgRecPerGroup) {
    const int grp = ptid / (kWorld * kAgRecPerGroup), i = ptid - grp * (kWorld * kAgRecPerGroup);
    const uint16_t *s0 =
        reinterpret_cast<const uint16_t *>(scratch + stream_off) + grp * kStreamHalfs;
    const uint16_t *s1 =
        reinterpret_cast<const uint16_t *>(scratch + stream_off + kOwnerPairStreamBytes) +
        grp * kStreamHalfs;
    ag_publish_group_if(!dry, peers, rank, epoch, tok0, cp0 * 2 + grp, s0, i);
    ag_publish_group_if(!dry && has1, peers, rank, epoch, tok1, cp1 * 2 + grp, s1, i);
  }
}

// Group g (0: producer warps, 1, 2: consumer warp halves) of OWNER CTA cta: pair q = (cta -
// kOwnCta0)
// + g kOwnCtas, corresponding to OWNER tasks q and q + owner_pair_ctas, dry pass
// first (instruction fetch only, no global store), then the real pass. Every thread of the CTA
// passes the kOwnBar barrier first.
template <class Shape>
__device__ __forceinline__ void owner_group_run(const MegaArgs &am, const Shape &shape,
                                                uint32_t epoch, uint8_t *smem, int cta, int g,
                                                int ptid) {
  asm volatile("bar.sync %0, %1;" ::"n"(kOwnBar), "n"(kBlock) : "memory");
  const int q = cta - kOwnCta0 + g * kOwnCtas;
  if (q >= owner_pair_ctas(shape))
    return;
  const int n_task = owner_ctas(shape), i0 = q, i1 = q + owner_pair_ctas(shape);
  const bool has1 = i1 < n_task;
  const int tok0 = i0 / kOwnerChunks, cp0 = i0 - tok0 * kOwnerChunks;
  const int tok1 = has1 ? i1 / kOwnerChunks : tok0, cp1 = has1 ? i1 - tok1 * kOwnerChunks : cp0;
  const uint32_t off = coll::kOwnerPairOff - uint32_t(g) * kOwnGroupBytes;
  const int bar_id = g == 0 ? 2 : 4 + g;
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass)
    owner_pair_group(am.result_peers, am.rank, epoch, tok0, cp0, tok1, cp1, has1, am.attn_out, smem,
                     off, ptid, bar_id, pass == 0);
}

// Item positions of a CTA (positions in attn_item_decode order: the nmain main items, then the
// tail items). When every position from kAttnItemCtas on is a tail item (nmain <= kAttnItemCtas),
// positions kAttnItemCtas .. kGrid - 1 run on the tail-role CTAs kAttnItemCtas .. (one each; they
// otherwise run no item, and the tail items wait for the tail QKFIN, which those CTAs run, anyway)
// and the item CTAs' later rounds follow from kGrid (kGrid + slot, kGrid + kAttnItemCtas + slot,
// ..). Otherwise the item CTAs' rounds stay as they are (position slot + r kAttnItemCtas): the
// tail-role CTAs, behind their two-pair PROJ, would delay the main items they took. A bijection of
// the positions either way: every item runs exactly once, on the same data, into the same PV slot;
// only which CTA / round runs it changes.
constexpr int kNoItem = 0x7fffffff;
__device__ __forceinline__ int item_pos_first(int cta, int nmain) {
  return cta < attn::kAttnItemCtas      ? attn::attn_item_slot(cta)
         : nmain <= attn::kAttnItemCtas ? cta
                                        : kNoItem;
}
__device__ __forceinline__ int item_pos_next(int cta, int k, int nmain) {
  return cta >= attn::kAttnItemCtas                                ? kNoItem
         : nmain <= attn::kAttnItemCtas && k < attn::kAttnItemCtas ? k + kGrid
                                                                   : k + attn::kAttnItemCtas;
}
__device__ __forceinline__ int item_pos_count(int cta, int nmain, int nitems) {
  int n = 0;
#pragma unroll 1
  for (int k = item_pos_first(cta, nmain); k < nitems; k = item_pos_next(cta, k, nmain))
    ++n;
  return n;
}
static_assert(attn::kAttnItemCtas < kGrid && kTailCta0 == attn::kAttnItemCtas,
              "the tail-role CTAs follow the item CTAs");

// The merged layer call: am = the main panel's arguments (16 heads), at = the tail panel's
// (ta = at.active_heads <= kTailMaxHeads active heads; the rest of its sixteen rows are padding).
template <class Shape, bool kMayChain = true>
__device__ __forceinline__ void attn_tp7_merged_body(const MegaArgs &am, const MegaArgs &at,
                                                     int flags, uint8_t *dyn) {
  using namespace attn;
  uint8_t *smem = dyn;
  uint8_t *ring_mem = dyn + kOpScratchBytes;
  // blk: the hardware block (its landing order); cta: its role (role_of_block)
  const int blk = blockIdx.x;
  const int cta = role_of_block(blk), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  Shape shape;
  shape.load(am);
  // kMayChain = false: the standalone instance (launched only without kIaChained), whose chained
  // paths fold away at compile time.
  const bool chained = kMayChain && (flags & kIaChained) != 0;
  if (flags & kIaEntryWait)
    pdl_wait();
  uint8_t *arena = am.peers[am.rank];  // the main panel's arena
  uint8_t *tarena = at.peers[at.rank]; // the tail panel's arena
  const int ta = at.active_heads;
  const int H = kMaxHeads;
  const int norm_cta = cta - resid_base(H);
  const bool is_norm = norm_cta >= 0 && norm_cta < norm_attn_ctas(shape, proj::kNormAttnSlices);
  const bool is_proj = cta < proj_ctas(H);
  const int tail_pairs = tail_pairs_of(cta, ta);
  const int tail_qf = tail_qkfin_task(cta, ta);
  constexpr int kEpochTid = 64;
  const size_t eb_off = arena::epoch_b_off(shape.counter_b());
  const size_t meb_off = m3moe::arena::epoch_b_off(shape.counter_b());
  // The previous call's epoch words, loaded here and advanced behind the CTA barrier below: no
  // use of a loaded value precedes the barrier, so the barrier (and every warp's start) does not
  // wait for these loads' round trip.
  uint32_t epoch_r = 0u, epoch_rb = 0u, epoch_tr = 0u, epoch_trb = 0u, epoch_ag = 0u;
  if (tid == kEpochTid) {
    epoch_r = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::kEpochAttn) + cta);
    epoch_rb = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + eb_off) + cta);
    epoch_tr = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(tarena + arena::kEpochAttn) + cta);
    epoch_trb = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(tarena + eb_off) + cta);
    const uint8_t *ag = am.moe_ag;
    if (ag != nullptr)
      epoch_ag =
          ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(ag + m3moe::arena::kEpochMoe) + cta);
  }
  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&g_norm_bar[0]), 1);
    mbar_init(smem_u32(&g_norm_bar[1]), 1);
    mbar_fence_init();
  }
  if (tid == 0) {
    g_epoch = 0u;
    g_epoch_x = 0u;
    g_epoch_b = 0u;
    g_epoch_xb = 0u;
    g_epoch_ag = 0u;
    g_epoch_t = 0u;
    g_epoch_tb = 0u;
    g_xq_issued = 0u;
#pragma unroll
    for (int i = 0; i < kQkMaxItems; ++i)
      mbar_init(smem_u32(&g_xq_bar[i]), 1);
    mbar_init(smem_u32(&g_otmem_bar), kProducerWarps);
    mbar_fence_init();
  }
  ring_init_barriers(g_ring_bars);
  if (warp == 0 && oproj_dcp_tiles(cta) > 0) {
    __syncwarp();
    oproj_tmem_alloc(smem_u32(&g_otmem));
  }
  const bool early_pages = is_proj && cta >= kProjLateCta0;
  if ((early_pages || tail_pairs > 0) && warp >= kConsumerWarps) {
    producer_sync();
    Producer early = make_producer(make_ring(ring_mem, g_ring_bars));
    if (early_pages)
      produce_qk_pages(early, am.qk_pages, cta, smem_u32(smem + kQkWscOff), 0, kQkFirstPages);
    else {
      produce_qk_pair_pages(early, at.qk_pages, (cta - kTailCta0) / kQkPairs,
                            (cta - kTailCta0) % kQkPairs, smem_u32(smem + kQkWscOff), 0,
                            kQkFirstPages);
    }
  }
  __syncthreads();
  if (tid == kEpochTid) {
    epoch_r += 1u;
    epoch_rb += 1u;
    epoch_tr += 1u;
    epoch_trb += 1u;
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta, epoch_r);
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(arena + eb_off) + cta, epoch_rb);
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(tarena + arena::kEpochAttn) + cta, epoch_tr);
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(tarena + eb_off) + cta, epoch_trb);
    if (am.moe_arena != nullptr) {
      st_relaxed_gpu(reinterpret_cast<uint32_t *>(am.moe_arena + m3moe::arena::kEpochMoe) + cta,
                     epoch_r);
      st_relaxed_gpu(reinterpret_cast<uint32_t *>(am.moe_arena + meb_off) + cta, epoch_rb);
    }
    epoch_publish(&g_epoch, epoch_r);
    epoch_publish(&g_epoch_b, epoch_rb);
    epoch_publish(&g_epoch_t, epoch_tr);
    epoch_publish(&g_epoch_tb, epoch_trb);
    if (am.moe_ag != nullptr)
      epoch_publish(&g_epoch_ag, epoch_ag);
  }

  uint32_t epoch = 0u;
  const Ring ring = make_ring(ring_mem, g_ring_bars);

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    Producer prod = make_producer(ring);
    const int P = past_of(am);
    // the request id (a request-table word, written before the call like past): read at entry, so
    // each KV panel's pool slot below is one block-table load
    const int rid = request_id(am);
    if (early_pages)
      prod.item = uint32_t(kQkFirstPages);
    else if (is_proj) {
      // the K head's two QKFIN CTAs (their PROJ pair precedes the K8 rows every item injects)
      // issue at once as well
      if (!is_norm && blk < kLateLandCta0 && qk_head_of_cta(cta) != kMaxHeads &&
          qkfin_cta_head(cta, H) != H)
        first_ring_stagger();
      produce_qk_pages(prod, am.qk_pages, cta, smem_u32(smem + kQkWscOff), 0, kQkFirstPages);
    }
    if (is_proj)
      produce_qk_pages(prod, am.qk_pages, cta, smem_u32(smem + kQkWscOff), kQkFirstPages,
                       kQkMaxItems);
    if (tail_pairs > 0) {
      prod.item = uint32_t(kQkFirstPages);
#pragma unroll 1
      for (int k = 0; k < tail_pairs; ++k) {
        const int q = cta - kTailCta0 + k * kTailCtas;
        produce_qk_pair_pages(prod, at.qk_pages, q / kQkPairs, q % kQkPairs,
                              smem_u32(smem + kQkWscOff), k == 0 ? kQkFirstPages : 0, kProjPages);
      }
    }
    epoch = epoch_get(&g_epoch);
    const uint32_t tepoch = epoch_get(&g_epoch_t);
    if (prod.ptid == 0)
      g_past = P;
    // the request's block-table entries of its history pages into L1 while the plan is built: the
    // KV gathers' one load per panel (produce_attn_item) then hits L1 (a hint only)
    block_table_prefetch_l1(am, rid, (P + kPageTokens - 1) / kPageTokens, prod.ptid,
                            kProducerThreads);
    attn_plan_lids_build(am, arena, epoch, g_plan, prod.ptid >> 5, prod.ptid & 31);
    producer_sync();
    asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kBlock) : "memory");
    if (prod.ptid == 0) {
      // Selection ACK: every selection read of this CTA precedes the arrival (its plan is in smem);
      // the last of the kGrid arrivals of this call releases the records to the indexer rank.
      __threadfence();
      const uint32_t before = atomicAdd(am.panel_barrier, 1u);
      if (before == uint32_t(kGrid) * epoch - 1u) {
        // acquire every CTA's fenced arrival (their selection reads precede it), then the system
        // scope release of the ACK word to the indexer rank
        fence_acq_rel_gpu();
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(am.selection_ack), "r"(epoch)
                     : "memory");
      }
    }
    const int nmain = attn_items(g_plan);
    const int nitems = ta > 0 ? 2 * nmain : nmain;
    // the selected-KV L2 prefetch while no CTA runs a third item (with three-item CTAs the item
    // gathers fetch on demand)
    (void)nitems;
    pdl_wait();
    if (prod.ptid == 0)
      pdl_launch_dependents();
    const int islot = item_pos_first(cta, nmain);
    const bool has_items = islot < nitems;
    const int n_cta_items = has_items ? item_pos_count(cta, nmain, nitems) : 0;
    const uint32_t wo_early0 =
        oproj_dcp_tiles(cta) > 0 && has_items ? oproj_early_half_mask(n_cta_items) : 0u;
    // Resident Wo pages during the items: the first item's early pages (ring slots no item touches)
    // and, while no CTA runs a third item, the second item's; with three-item CTAs (and for the
    // mid-item copies) they would share the copy engine and the HBM with the items' KV gathers, so
    // those half pages follow the item loop.
    const uint32_t wo_early1 = oproj_dcp_tiles(cta) > 0 && n_cta_items == 2
                                   ? oproj_early_half_mask(n_cta_items, 1) & ~wo_early0
                                   : 0u;
    const uint32_t wo_early = wo_early0 | wo_early1;
    constexpr uint32_t wo_mid = 0u;
    const uint32_t wo_after =
        oproj_dcp_tiles(cta) > 0 && has_items ? kWoAfterItemsMask & ~(wo_early | wo_mid) : 0u;
    if (has_items) {
      int s, g;
      const int k0 = islot >= nmain ? islot - nmain : islot;
      const int t = attn_item_decode(g_plan, am.rank, k0, s, g);
      produce_attn_item(am, prod, arena, g_plan, t, s, prod.item, P, rid);
    }
#pragma unroll 1
    for (int k = islot, j = 0; has_items && k < nitems; k = item_pos_next(cta, k, nmain), ++j) {
      const int kn = item_pos_next(cta, k, nmain);
      if (kn < nitems) {
        int s1, g1;
        const int k1 = kn >= nmain ? kn - nmain : kn;
        const int t1 = attn_item_decode(g_plan, am.rank, k1, s1, g1);
        produce_attn_item(am, prod, arena, g_plan, t1, s1, prod.item + uint32_t(j) + 1u, P, rid);
      }
      if (j == 0 && wo_early0 != 0u && prod.ptid == 0)
        oproj_resident_issue_early(am, prod, cta, dyn, g_xq_bar, wo_early0);
      if (j == 0 && wo_mid != 0u) {
        asm volatile("bar.sync %0, %1;" ::"n"(kOMidBarrier), "n"(kBlock) : "memory");
        if (prod.ptid == 0)
          oproj_resident_issue_early(am, prod, cta, dyn, g_xq_bar, wo_mid, wo_early0);
      }
      if (j == 1 && wo_early1 != 0u && prod.ptid == 0)
        oproj_resident_issue_early(am, prod, cta, dyn, g_xq_bar, wo_early1, wo_early0 | wo_mid);
      int s, g;
      const bool tl = k >= nmain;
      const int t = attn_item_decode(g_plan, am.rank, tl ? k - nmain : k, s, g);
      produce_pv_item(prod, smem, (tl ? tarena : arena) + arena::pvin_off(t, s, 0),
                      tl ? ta : kMaxHeads, prod.ptid & 31, prod.ptid >> 5, tl ? tepoch : epoch,
                      prod.item + uint32_t(j));
      if (kn >= nitems && wo_after != 0u && prod.ptid == 0)
        oproj_resident_issue_after_items(am, prod, cta, dyn, g_xq_bar, wo_after, wo_early | wo_mid);
    }
    if (has_items)
      prod.item += uint32_t(n_cta_items);
    if (oproj_dcp_tiles(cta) > 0) {
      asm volatile("bar.sync %0, %1;" ::"n"(kOResBarrier), "n"(kBlock) : "memory");
      if (prod.ptid == 0)
        oproj_resident_issue(am, cta, dyn, g_xq_bar, prod.policy, wo_early | wo_mid | wo_after);
      oproj_tmem_fill(dyn, g_xq_bar, oproj_tmem_base(&g_otmem), smem_u32(&g_otmem_bar), prod.ptid,
                      oproj_tmem_fill_reversed(wo_early));
      if (ta > 0 && prod.ptid == 0) {
        // every producer warp's TMEM fill has read the TMEM tiles' fragments (tmem_bar): the tail
        // Wo images land in that fragment area now, on kTailWoBar (phase 1; phase 0 completed with
        // the PROJ's xq page)
        mbar_wait(smem_u32(&g_otmem_bar), 0u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        const uint32_t bar = smem_u32(&g_xq_bar[kTailWoBar]);
        const uint32_t fb = uint32_t(ta) * kTailWoFragBytesPerHead,
                       sb = uint32_t(ta) * kTailWoScaleBytesPerHead;
        mbar_wait(bar, 0u);
        mbar_arrive_expect_tx(bar, uint32_t(kOprojTilesPerCta) * (fb + sb));
#pragma unroll 1
        for (int j = 0; j < kOprojTilesPerCta; ++j) {
          const uint32_t dst = smem_u32(dyn + kTailImgBase) + uint32_t(j) * kWoHalfPageBytes;
          const uint8_t *src = at.wo_pages + size_t(cta * kOprojTilesPerCta + j) * kWoTileBytes;
          bulk_g2s(dst, src, fb, bar);
          bulk_g2s(dst + kTailImgScaleOff, src + kTailWoScaleOff, sb, bar);
        }
      }
    }
    if (cta >= kOwnCta0)
      owner_group_run(am, shape, epoch, smem, cta, 0, prod.ptid);
    return;
  }
  setmaxnreg_consumer();
  // late PROJ CTAs (dispatched last, after the predecessor MoE): the PROJ tail's weight pages into
  // L2 at entry (a hint only); the others after the NORM (below)
  if (is_proj && blk >= kLateLandCta0)
    proj_tail_prefetch_l2(am.qk_pages, cta, tid);

  if (is_norm && tid == 32)
    proj::norm_attn_gamma_issue(am.input_gamma, slice_of_task(norm_cta, shape.n()), smem,
                                smem_u32(&g_norm_bar[1]));
  if (!chained)
    pdl_wait();
  if (is_norm && tid == 32) {
    const int tok = tok_of_task(norm_cta, shape.n());
    if (chained)
      wait_y_ready(am.moe_ag, tok, &g_epoch_ag);
    proj::norm_rows_issue(am.x, am.residual, tok, smem, smem_u32(&g_norm_bar[0]),
                          smem_u32(&g_norm_bar[1]), !chained);
  }
  Consumer cons{ring, 0};
  const int qk_fin_h = qkfin_cta_head(cta, H);
  int64_t qf_pos = 0;
  if ((qk_fin_h >= 0 || tail_qf >= 0) && tid < 128)
    qf_pos = am.positions[tid >> 4];
  if (is_norm) {
    const int tok = tok_of_task(norm_cta, shape.n()), slice = slice_of_task(norm_cta, shape.n());
#pragma unroll 1
    for (int pass = chained ? 0 : 1; pass < 2; ++pass) {
      const bool warm = pass == 0;
      if (!warm && chained)
        norm_x_from_ag(am, epoch_get(&g_epoch_ag), tok, smem, tid);
      proj::norm_attn_publish(kRmsNormEps, tok, slice, arena, am.attn_residual_out, smem,
                              smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]), tid, lane, warp,
                              warm);
    }
    rep_arrive(arena, kCntXqAttnReady, tid);
  }
  epoch = epoch_get(&g_epoch);
  const uint32_t epoch_b = epoch_get(&g_epoch_b);
  const uint32_t tepoch = epoch_get(&g_epoch_t);
  if (qk_fin_h >= 0)
    qkfin_operands_issue(am, smem, qk_fin_h, qf_pos, tid, H);
  if (tail_qf >= 0)
    qkfin_operands_issue(at, smem, tail_qf >> 1, qf_pos, tid, H);
#pragma unroll 1
  for (int pass = qk_fin_h >= 0 ? 0 : 1; pass < 2; ++pass) {
    if (pass == 1 && is_proj) {
      // op_proj takes items 0..2 into registers and frees their slots before the packed xq pages
      // are awaited (the producers stream items 4..6 into them during the NORM)
      op_proj(am, cons, smem, arena, smem_u32(&g_xq_bar[0]), epoch, cta, tid, lane, warp, [&] {
        if (lane == 0 && warp < 2)
          proj_xq_issue_first_ready(
              smem, arena, smem_u32(&g_xq_bar[0]), cta, warp,
              uint32_t(norm_attn_ctas(shape, proj::kNormAttnSlices)) * epoch_b, &g_xq_issued);
        consumer_sync();
      });
    }
    if (qk_fin_h >= 0)
      op_qkfin(am, smem, arena, epoch, cta, qk_fin_h, tid, lane, warp, H, pass == 0);
  }
  if (tail_pairs > 0 || tail_qf >= 0) {
    // the tail QKFIN task's early warm pass while the NORM is still running, then the tail PROJ
    // pairs of this CTA (the main NORM's packed xq pages), then its tail QKFIN task
    if (tail_pairs > 0) {
      if (lane == 0 && warp < 2)
        proj_xq_issue_first_ready(smem, arena, smem_u32(&g_xq_bar[0]), cta, warp,
                                  uint32_t(norm_attn_ctas(shape, proj::kNormAttnSlices)) * epoch_b,
                                  &g_xq_issued);
      consumer_sync();
#pragma unroll 1
      for (int k = 0; k < tail_pairs; ++k) {
        const int q = cta - kTailCta0 + k * kTailCtas;
        op_proj_pair(cons, smem, tarena, smem_u32(&g_xq_bar[0]), tepoch, q / kQkPairs, q % kQkPairs,
                     tid, lane, warp);
      }
    }
    if (tail_qf >= 0) {
      cp_async_wait_all();
      consumer_sync();
      op_qkfin_half(at, smem, tarena, tepoch, tail_qf & 1, tail_qf >> 1, lane, warp);
    }
  }
  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kBlock) : "memory");
  const int nmain = attn_items(g_plan);
  const int nitems = ta > 0 ? 2 * nmain : nmain;
  const int islot = item_pos_first(cta, nmain);
  const int P = g_past;
  int it = 0, is = 0, ig = 0;
  bool itl = false;
  if (islot < nitems) {
    itl = islot >= nmain;
    it = attn_item_decode(g_plan, am.rank, itl ? islot - nmain : islot, is, ig);
  }
#pragma unroll 1
  for (int k = islot, j = 0; k < nitems; k = item_pos_next(cta, k, nmain), ++j) {
    const int t = it, s = is, g = ig;
    const bool tl = itl;
    int next = -1;
    bool ntl = false;
    const int kn = item_pos_next(cta, k, nmain);
    if (kn < nitems) {
      ntl = kn >= nmain;
      it = attn_item_decode(g_plan, am.rank, ntl ? kn - nmain : kn, is, ig);
      itl = ntl;
      next = it | (ig << 3) | (1 << 6);
    }
    op_attn_item_x(am, cons, smem, arena, tl ? tarena : arena, tl ? tarena : arena,
                   ntl ? tarena : arena, tl ? tepoch : epoch, epoch, tl ? ta : kMaxHeads, t, s, g,
                   s, tid, lane, warp, g_plan, j, next, g_xq_bar, P, false);
  }
  if (cta < combine_ctas(shape))
    op_combine_dcp8(g_plan, arena, epoch, cta, lane, warp, am.active_heads);
  // tail (token, head) COMBINE tasks on CTAs kTailCombCta0 .. kGrid - 1 (no main COMBINE part):
  // task i < kTailCombCtas on CTA kGrid - 1 - i (the tail-role CTAs take the first tokens' tasks,
  // the last item CTAs the later tokens' after their own items); a task i >= kTailCombCtas (the
  // last tokens' with four tail heads, or three) as the second task of CTA kGrid - 1 - (i -
  // kTailCombCtas), a tail-role CTA whose first task (an early token's, complete a round earlier)
  // precedes it, instead of behind a main COMBINE of an item CTA below kTailCombCta0
  if (ta > 0 && cta >= kTailCombCta0) {
    const int n = kQ * ta;
#pragma unroll 1
    for (int task = kGrid - 1 - cta; task < n; task += kTailCombCtas) {
      const int t = task / ta, h = task - t * ta;
      op_combine_task(g_plan, tarena, tepoch, t, h, lane, warp);
    }
  }
  // the item scratch retired and the CTA's COMBINE done: the producers' remaining Wo half pages,
  // the TMEM fill and the tail Wo images follow, after the COMBINE window that gates every OPROJ
  if (oproj_dcp_tiles(cta) > 0)
    asm volatile("bar.arrive %0, %1;" ::"n"(kOResBarrier), "n"(kBlock) : "memory");
  if (oproj_dcp_tiles(cta) > 0)
    consumer_sync();
  if (oproj_dcp_tiles(cta) > 0)
    op_oproj_merged(am, at, smem, arena, tarena, epoch, tepoch, ta, cta, lane, warp, g_xq_bar,
                    oproj_tmem_base(&g_otmem), smem_u32(&g_otmem_bar),
                    cta < kAttnItemCtas && islot < nitems ? 1 : 0,
                    nitems > 2 * kAttnItemCtas ? kOprojLateTokens3 : kOprojLateTokens);
  if (cta >= kOwnCta0)
    owner_group_run(am, shape, epoch, smem, cta, 1 + (warp >> 2), tid & 127);
  if (chained)
    pdl_wait();
  if (tid == 0)
    pdl_launch_dependents();
}

} // namespace tp7
} // namespace m3ia
