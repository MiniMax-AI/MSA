#pragma once
// PROJ phase of the layer kernel (ranks 1..7): the Q / K projections of the call's tokens as
// tcgen05 units (ia_attn_unit.cuh geometry) over the xq image, FP32 sums per K split (FP32
// partials; QKFIN sums them in FP32 and rounds once) into the PROJ partial blocks
// (ia_tp7m_regions.h), one release arrival per (unit, 128-token pass) on the pass's kCntProjUnit
// line, word = head.
// Units (ia_tp7m_policy.h placement):
//   main  u < 136: tile u / 4 of the main table (MegaArgs::qk_unit_pages of the main arguments:
//         tiles 2 h, 2 h + 1 = Q head h < 16, tiles 32, 33 = the K head), K split u % 4 = pages 7
//         (u % 4) .. + 6 (7 pages = 56 K32 steps per split, at every N); partial at the main arena
//         qk_part_unit_off(tok, tile / 2, u % 4, tile % 2), arrival on the main arena (8 per head
//         and pass);
//   tail  tu < 28 ta (ta = the tail arguments' active_heads): tile tu / 14 of the tail table (tiles
//         2 t, 2 t + 1 = tail head t), K split tu % 14 = pages 2 (tu % 14), + 1 (2 pages = 16 K32
//         steps per split, at every N); partial at the tail arena qk_part_tail_off(tok, tile / 2,
//         tu % 14, tile % 2), arrival on the tail arena (28 per head and pass).
// The layer kernel runs PROJ in passes of at most 256 tokens (phase_proj at the end of this file):
// the first pass covers 128 tokens when 256 < N < 384, else min(N, 256), each later pass the next
// 256 (the last one shorter), so every pass starts a 128-token counter line and covers one or two
// of them. A pass's tokens are the MMA N (N = mma_n(ntok) <= 256 per K32 step; the columns beyond
// the tokens are not stored); one 256-column accumulator, four half-page slots of (A half page, B
// half stage), the scale banks big / small (see phase_proj). A CTA runs, per pass, its tail units
// and then its main unit; every role walks the same list. The B gate of every pass: the X-ready
// line (one of the replicas, by CTA) >= 2 N x use, then the operand fence (the image was stored by
// other CTAs' generic stores), waited once by the B lane before its first B copy and once by the
// preload lane before its first token-scale copy. The A pages (weights only) stream through the
// half slots without waiting for the image. Register epilogue on consumer warps 0..3 one unit pass
// behind the MMAs (the CTA's last unit pass after the PROJ phase boundary: proj_final_epilogue):
// their rows' FP32 partials, named barrier kProjEpiBar, then thread 0's asynchronous release add
// (red.async.release.gpu: the thread does not wait for the stores to be performed) on the (pass,
// head) word of each 128-token line the pass covers.
#include "ia_tp7m_body.cuh"

namespace m3ia {
namespace tp7m {
namespace proj {

namespace un = attn::unit;
namespace ug = unit_geom;
namespace pol = tp7m_policy;

static_assert(
    pol::kProjTailKSplits == ug::kQkTailKSplits && pol::kProjMainUnits == ug::kQkMainUnits &&
        ug::kQkMainTiles == 2 * (kMaxHeads + 1) && ug::kQkTailTiles == 2 * kTailMaxHeads &&
        arena::kQkPartTok % 4 == 0 && kCntProjUnitLines * ug::kPassTokens == kNCap,
    "PROJ tables: two tiles per head (main: 16 Q heads + the K head), one counter line per pass");

// The CTA's units of every pass: the tail units tail0 .. tail0 + tail_n - 1, then its main unit
// (-1: none) (a CTA with both runs its tail unit first).
struct CtaUnits {
  int main;
  int tail0, tail_n;
  __device__ __forceinline__ int count() const { return (main >= 0 ? 1 : 0) + tail_n; }
};
__device__ __forceinline__ CtaUnits cta_units(int cta, int ta) {
  const int tail_units = ug::qk_tail_units(ta);
  CtaUnits u{-1, 0, 0};
  if (cta < pol::kProjMainUnits) {
    u.main = cta;
    const int tu = pol::kProjTailOnTailCtas + cta;
    if (tu < tail_units) {
      u.tail0 = tu;
      u.tail_n = 1;
    }
  } else {
    const int t0 = (cta - pol::kProjTailCta0) * pol::kProjTailPerCta;
    const int n = tail_units - t0;
    u.tail0 = t0;
    u.tail_n = n < 0 ? 0 : (n > pol::kProjTailPerCta ? pol::kProjTailPerCta : n);
  }
  return u;
}

// Unit i of the CTA's list in pass `pass`: its pages, the partial block of the pass's first token
// and its counter word.
struct Unit {
  const uint8_t *pages;
  int page0, npages;
  float *out;     // (pass token 0, head, K split, half, row 0) of the unit's arena
  uint32_t *word; // the (pass, head) word of the unit's arena (a pass of more than 128 tokens also
                  // releases the next line's, word2)
};
// The (pass + 1, head) word: the same head's word on the next counter line (the second 128 tokens
// of a 256-token pass).
__device__ __forceinline__ uint32_t *word2(uint32_t *word) {
  return word + arena::kCounterLine / 4;
}
// unit i: the tail units first (i < tail_n), the main unit last, so that on the CTAs with both (the
// main CTAs 0 .. S - 1 of the tail placement) a pass's tail partials -- whose QKFIN tasks the claim
// order (g_tp7m_qk_perm) takes first -- are released before the main unit's pages stream, and the
// CTA's deferred last epilogue (proj_final_epilogue) is its main unit's. A placement only: the
// units, pages, MMAs and stores per (pass, unit), and so the partials, do not depend on the order.
template <class Ctx_>
__device__ __forceinline__ Unit unit_at(const Ctx_ &c, const CtaUnits &cu, int i, int pass) {
  const int tok0 = pass * ug::kPassTokens, b = c.shape.n_requests;
  if (cu.main >= 0 && i == cu.tail_n) {
    const ug::UnitPages up = ug::qk_main_unit(cu.main);
    const int head = up.tile / 2, half = up.tile % 2, ks = cu.main % ug::kQkMainKSplits;
    return Unit{c.ix->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
                up.npages,
                reinterpret_cast<float *>(c.arena + arena::qk_part_unit_off(tok0, head, ks, half)),
                Counter::at(c.arena, b, kCntProjUnit + pass).word + head};
  }
  const int tu = cu.tail0 + i;
  const ug::UnitPages up = ug::qk_tail_unit(tu);
  const int head = up.tile / 2, half = up.tile % 2, ks = tu % ug::kQkTailKSplits;
  return Unit{
      c.ir->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
      up.npages,
      reinterpret_cast<float *>(c.tail_arena + arena::qk_part_tail_off(tok0, head, ks, half)),
      Counter::at(c.tail_arena, b, kCntProjUnit + pass).word + head};
}

} // namespace proj

// The scale preload of a PROJ unit pass holds every page of the unit: the preload area
// (projw::kPreA + 1,024 j, projw::kPreB + 2,048 j) and a TMEM scale bank (projw::kSfaBig / kSfbBig
// or kSfaSmall / kSfbSmall) for j < npages <= kPreMaxPages.
static_assert(proj::ug::kQkMainUnitPages <= proj::un::kPreMaxPages &&
                  proj::ug::kQkTailUnitPages <= proj::un::kPreMaxPages,
              "a PROJ unit's pages fit the preloaded scale banks (npages <= kPreMaxPages)");
// No PROJ A page enters the ring during NORM: NORM's pair buffer 3 lies above ring slots 0 and 1
// (ia_tp7m_norm.cuh kZPair3Off), and its chain exchange, its residual stage and the producer warps'
// residual_out pass are not ordered against a ring copy; the PROJ phase's first ring copy follows
// the CTA barrier that ends NORM.
constexpr int kProjEpiBar = 10; // named barrier of consumer warps 0..3 (the PROJ epilogue)
template <class Ctx_> __device__ void proj_pages_l2(const Ctx_ &c) {
  asm volatile("bar.sync %0, %1;" ::"r"(kNormLoadedBar),
               "r"(norm_loaded_threads(c.shape.n_tokens, c.ncta))
               : "memory");
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads);
  if (cu.count() == 0)
    return;
  // one lane per page: pass-0 weight pages into L2 -- the CTA's main unit's when it has one (also
  // when a tail unit runs first), else its first tail unit's; the other units' pages are not
  // prefetched, so that no more L2 traffic falls into NORM, whose end every CTA's PROJ gate waits
  // for
  const bool tail_first = cu.main >= 0 && cu.tail_n > 0;
  const proj::Unit w = proj::unit_at(c, cu, tail_first ? cu.tail_n : 0, 0);
  // pages 2 .. npages - 1 of that unit (the four half slots hold two pages)
  const int pf0 = w.npages < 2 ? w.npages : 2;
  if (c.lane < w.npages - pf0)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(
                     w.pages + size_t(pf0 + c.lane) * attn::unit::kPageBytes),
                 "r"(uint32_t(attn::unit::kPageBytes))
                 : "memory");
}

// The layout, tensor memory, barriers and MMA helpers of the 256-token passes (namespace projw).
namespace projw {
namespace un = attn::unit;
constexpr int kWidePassTokens =
    2 * unit_geom::kPassTokens; // tokens of a pass: two 128-token counter lines, one MMA N <= 256
// op scratch map of the PROJ phase (offsets from the dynamic shared memory base; NORM's buffers
// are dead after the entry CTA barrier, ITEM rewrites every byte after the PROJ boundary):
//   B stage 0 [0, 65,536): K block q at 32,768 q, [256 tokens][128 B] each (the image's swizzle
//     phase: tok0 % 8 == 0);
//   SFA preload [65,536, 73,728): page j's weight scale rows [row 128][8 B] at + 1,024 j (j <
//     kPreMaxPages);
//   SFB preload [73,728, 90,112): page j's token scales [token 256][8 B] at + 2,048 j;
//   A slot 0 [90,112, 122,880), A slot 1 [122,880, 155,648): the page codes [K block 2][row
//     128][128 B];
//   B stage 1 [155,648, 221,184); [221,184, ..) the selection stash (ia_tp7m_body.cuh
//     kSelStashOff), not written here.
constexpr uint32_t kBStage0 = 0u;
constexpr uint32_t kPreA = 65536u;
constexpr uint32_t kPreB = kPreA + uint32_t(un::kPreMaxPages) * 1024u;
constexpr uint32_t kASlot0 = kPreB + uint32_t(un::kPreMaxPages) * 2048u;
constexpr uint32_t kASlot1 = kASlot0 + unit_geom::kPageCodeBytes;
constexpr uint32_t kBStage1 = kASlot1 + unit_geom::kPageCodeBytes;
constexpr uint32_t kBKblk = uint32_t(kWidePassTokens) * 128u; // 32,768: one K block of a B stage
constexpr uint32_t kEnd = kBStage1 + 2u * kBKblk;   // 221,184
static_assert(kPreB == 73728u && kASlot0 == 90112u && kASlot1 == 122880u && kBStage1 == 155648u &&
                  kEnd == 221184u && kASlot0 % 1024u == 0 && kASlot1 % 1024u == 0 &&
                  kBStage1 % 1024u == 0 && kEnd <= kDynamicSmemBytes,
              "two slots of (A page, 256-token B stage) and the scale preload inside the dynamic "
              "shared memory");
// tensor memory: the accumulator [0, 256) (lane = weight row, column = token of the pass); scale
// banks: big (any unit, <= 7 pages): SFA of page j at 256 + 8 j, SFB at 320 + 16 j (N = 256: token
// group g of a K32 group at column g, the second K32 group of the page 8 columns on); small (the
// first unit of a CTA with two units per pass: a 2-page tail unit): SFA at 432 + 8 j, SFB at 448 +
// 16 j
constexpr uint32_t kAcc = 0u;
constexpr uint32_t kSfaBig = 256u, kSfbBig = 320u, kSfaSmall = 432u, kSfbSmall = 448u;
static_assert(kAcc + uint32_t(kWidePassTokens) <= kSfaBig &&
                  kSfaBig + 8u * uint32_t(unit_geom::kQkMainUnitPages) <= kSfbBig &&
                  kSfbBig + 16u * uint32_t(unit_geom::kQkMainUnitPages) <= kSfaSmall &&
                  kSfaSmall + 8u * uint32_t(unit_geom::kQkTailUnitPages) <= kSfbSmall &&
                  kSfbSmall + 16u * uint32_t(unit_geom::kQkTailUnitPages) <= attn::kTcTmemCols &&
                  unit_geom::kQkMainUnitPages <= un::kPreMaxPages &&
                  tp7m_policy::kProjTailPerCta <= 3,
              "the 256-column accumulator and the two scale banks fit the CTA's 512 columns");
// mbarriers (the unit engine's static set, whose following members no executed code of the later
// phases uses):
//   acc_full  = bempty[2] (count 1): the commit of a unit pass's MMAs
//   acc_free  = sfa[0] (count 4): lane 0 of consumer warps 0..3 after their epilogue loads of the
//             unit pass
//   pre_full (count 1 + tx), pre_free (count 4), pre_ready (small bank, count 4), pre_ready2 (big
//     bank, count 4)
__device__ __forceinline__ uint32_t acc_full_bar(const un::BarAddrs &b) { return b.bempty(2u); }
__device__ __forceinline__ uint32_t acc_free_bar(const un::BarAddrs &b) { return b.sfa(0u); }
// the passes stream half pages -- one K block: A [row 128][128 B] 16 KiB, B [ntok][128 B] <= 32 KiB
// -- through four half slots in the same bytes as the two page slots: half slot s's A at kASlot0 +
// 16 KiB s (both page slots' bytes), its B in B stage s / 2's K block s % 2 (kBStage0, kBStage0 +
// kBKblk, kBStage1, kBStage1 + kBKblk), every one 1-KiB aligned (the image rows' 128-B swizzle
// phase); three half pages of lookahead. Barriers: hfull[s] = sfb[0], sfb[1], sfb[2], sfa[1] (count
// 4: the A and B lanes' expect_tx + count-2 arrivals), hempty[s] = bempty[0], bempty[1], bfull[0],
// bfull[1] (count 1: the half page's MMA commit); none of them has an arrival or a waiter in the
// executed code of the later phases (OPROJ: ring full, mma[], acc_full[], acc_free[], g_tp7m_osp).
constexpr uint32_t kAHalf = unit_geom::kPageCodeBytes / 2u; // 16,384: one K block of a page's codes
static_assert(kAHalf == uint32_t(un::kKblkBytes) && kASlot1 == kASlot0 + 2u * kAHalf &&
                  kBStage1 == kASlot0 + 4u * kAHalf && kBKblk % 1024u == 0 && kAHalf % 1024u == 0,
              "four half slots in the two page slots' bytes");
__host__ __device__ constexpr uint32_t a_half(uint32_t s) { return kASlot0 + s * kAHalf; }
__host__ __device__ constexpr uint32_t b_half(uint32_t s) {
  return (s < 2u ? kBStage0 : kBStage1) + (s & 1u) * kBKblk;
}
__device__ __forceinline__ uint32_t hfull_bar(const un::BarAddrs &b, uint32_t s) {
  return s < 3u ? b.sfb(s) : b.sfa(1u);
}
__device__ __forceinline__ uint32_t hempty_bar(const un::BarAddrs &b, uint32_t s) {
  return s < 2u ? b.bempty(s) : b.bfull(s - 2u);
}
// One half page's 4 MMAs, K32 steps 4 h .. 4 h + 3 of the page (h = its K block): accumulator d, A
// = the half slot's codes, B = its ntok token rows, instruction descriptors i0..i3 (K32 step k & 3,
// N = mma_n(ntok)), SFA columns sfa, SFB columns sfb (the caller adds + 4 h to the SFA and + 8 h to
// the SFB columns: N = 256 takes 8 token-group columns per K32 group); acc0 = 0 at the unit pass's
// first half page (its first MMA overwrites the accumulator). The descriptors as mma_mx_page8_w's
// (SBO 1,024 B, 128-B swizzle, K-major; a K32 step adds 2 to the lo word).
__device__ __forceinline__ void mma_half4(uint32_t d, uint32_t alo, uint32_t blo, uint32_t i0,
                                          uint32_t i1, uint32_t i2, uint32_t i3, uint32_t sfa,
                                          uint32_t sfb, uint32_t acc0) {
  constexpr uint32_t kHi = (1024u >> 4) | (1u << 14) | (2u << 29);
  asm volatile(
      "{\n\t.reg .pred p;\n\t.reg .b64 da, db;\n\t"
      "mov.b64 da, {%1, %10};\n\tmov.b64 db, {%2, %10};\n\tsetp.ne.b32 p, %9, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %3, [%7], [%8], p;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %4, [%7], [%8], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %5, [%7], [%8], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %6, [%7], [%8], 1;\n\t}" ::
          "r"(d),
      "r"(alo), "r"(blo), "r"(i0), "r"(i1), "r"(i2), "r"(i3), "r"(sfa), "r"(sfb), "r"(acc0),
      "r"(kHi)
      : "memory");
}
static_assert(kEnd <= ::m3ia::tp7m::kSelStashOff,
              "the PROJ buffers end below the selection stash (kSelStashOff)");
} // namespace projw

// The register part of the deferred last epilogue (warps 0..3, the whole warp: tq = tmem + the
// warp's lane quarter): the last unit pass's acc_full (parity), then its ntok (<= 256) token
// columns as FP32 partials. Inline, so that its code lies inside the kernel body's first 128 KB of
// code rather than after the kernel body: every CTA runs it at the start of the QKFIN / ITEM phase
// ahead of proj_epi (the ITEM issuer's first MMA). The placement depends on the code layout of CUDA
// 13.4 and must be re-checked after a rename or a compiler upgrade.
__device__ __forceinline__ void proj_final_epi_out(uint32_t acc_full, uint32_t parity, uint32_t tq,
                                                   uint32_t acc, float *out, int ntok, int row) {
  namespace un = attn::unit;
  attn::tc_bar_wait(acc_full, parity);
  attn::tc_fence_after();
  const uint32_t acc_s = tq + acc;
  const un::EpiStoreF32 st{out, int(arena::kQkPartTok / 4)}; // FP32 partials
#pragma unroll 1
  for (int cc = 0; cc < projw::kWidePassTokens / 32; ++cc) {
    const int t0 = 32 * cc;
    if (t0 < ntok) { // warp-uniform
      float v[32];
      attn::tmem_ld_x32(acc_s + uint32_t(t0), v);
      attn::tc_ld_wait();
      st(row, t0, ntok - t0 < 32 ? ntok - t0 : 32, v);
    }
  }
}
// Warps 0..3, once, after the PROJ phase boundary: the CTA's last unit pass's epilogue (its
// acc_full -- every PROJ MMA completed before the boundary, waited by the MMA lane -- and its FP32
// partials), then each warp's lane 0 arrives on the CTA's proj_epi mbarrier once its tensor memory
// loads are complete (the ITEM issuer's first MMA, which overwrites those columns, waits for
// proj_epi), then the barrier of the four warps and thread 0's release adds on the pass's word and,
// when the pass held more than 128 tokens, the next 128-token pass's word (word2). A CTA without
// PROJ units arrives on proj_epi too. No acc_free arrival: no unit pass follows the last one.
template <class Ctx_>
__device__ void proj_final_epilogue(const Ctx_ &c, UnitState &u, const ProjFinal &f,
                                    uint32_t proj_epi) {
  if (f.valid)
    proj_final_epi_out(projw::acc_full_bar(u.bars), f.q & 1u,
                       c.tmem + (uint32_t(c.warp & 3) * 32u << 16), f.acc, f.out, f.ntok,
                       32 * (c.warp & 3) + c.lane);
  attn::tc_fence_before();
  __syncwarp();
  if (c.lane == 0)
    mbar_arrive(proj_epi);
  if (f.valid) {
    named_sync(kProjEpiBar, 128); // every partial store of the four warps precedes the release
    if (c.tid == 0) {             // asynchronous release adds (red.async.release.gpu)
      red_async_release_gpu_add(f.word, 1u);
      if (f.ntok > unit_geom::kPassTokens)
        red_async_release_gpu_add(proj::word2(f.word), 1u);
    }
  }
}

// The PROJ phase in passes of at most 256 tokens: the first pass covers tokens 0 .. first - 1
// (first = 128 when 256 < N < 384, else min(N, 256)), each later pass the next 256 (the last one
// shorter), i.e. whole 128-token passes (one when the pass holds at most 128 tokens), with one MMA
// of N = mma_n(ntok) <= 256 per K32 step, so a CTA streams each weight page once per 256 tokens and
// each MMA reads its A operand once for up to 256 token columns (the PROJ MMAs are shared-memory
// bound: a page's TMA writes and the MMAs' operand reads). Per (unit, token) the E4M3 x E4M3
// products with their UE8M0 scales accumulate in K32 order into one FP32 accumulator column (column
// n of an MMA depends on token row n alone, whatever N), so a partial does not depend on the pass
// split; every (128-token pass, head) word gets one arrival per unit of the head. Roles (the CTA's
// units per pass U = cu.count() <= 2, its unit passes k = p U + i, i < U the units of unit_at):
//   warp 8 lane 0 (A lane): every page's two half pages (K block h) of codes into half slot g & 3
//     (g = the CTA's half-page count), after the commit of half page g - 4's MMAs (hempty[g & 3]);
//     expect_tx + a count-2 arrival on hfull[g & 3]; the last pass's copies evict_first. Never
//     waits for the image.
//   warp 9 lane 0 (B lane): the gate (X-ready replica of the CTA >= 2 N x use, then the operand
//     fence) once, then every half page's ntok image rows (K block h) into half slot g & 3 after
//     hempty[g & 3]; expect_tx + a count-2 arrival on hfull[g & 3].
//   warp 11 lane 0 (preload lane): unit pass k's scale rows (the weight scale rows of its pages,
//     then -- after its own gate at k = 0 -- the image's token scales of its tokens) into the
//     preload area after pre_free of k - 1.
//   warp 10, one elected lane (MMA lane): unit pass k waits pre_ready of its bank (parity: the
//     bank's earlier uses) and acc_free of k - 1, then per half page hfull[g & 3], its four MMAs
//     into [0, 256) and the commit on hempty[g & 3]; the commit on acc_full after the pass; after
//     the CTA's last pass it waits that acc_full (every PROJ MMA, and so every read of this phase's
//     shared memory and scale columns, completes before the PROJ boundary).
//   warps 0..3: unit pass k: pre_full, (U == 1: acc_full of k - 1, the big bank's previous readers)
//     the bank's scale columns (lane quarter = warp), pre_free, then wait::st + pre_ready of the
//     bank; then the epilogue of k - 1 (acc_full, tcgen05.ld of its ntok columns, FP32 partials),
//     acc_free, named barrier kProjEpiBar, thread 0's release adds; the last unit pass's epilogue
//     after the PROJ boundary (proj_final_epilogue, ProjFinal).
//   warps 4..7: the QKFIN unit table and claim order (qkfin_proj_worker).
// Banks: U == 2 (a 2-page tail unit first, then the main unit or a second tail unit): unit 0
// the small bank, unit 1 the big one, so the scale columns of pass k are written while the MMAs of
// pass k - 1 run (the bank's previous readers, the MMAs of k - 2, completed: acc_full of k - 2 was
// waited in the epilogue of k - 2, earlier in program order); U == 1: the big bank, written after
// acc_full of k - 1. A bank's pre_ready phase is arrived only after the MMA lane waited its
// previous phase (that wait precedes the MMAs of the acc_full the arriving warps waited), so no
// phase aliases. The ring, the unit engine's other barriers and every UnitState count are left as
// at entry: no later phase reads a value of this phase's barriers, and ITEM / OPROJ start from the
// initial ring and unit-pass counts.
template <class Ctx_> __device__ ProjFinal phase_proj(const Ctx_ &c, UnitState &u) {
  namespace un = attn::unit;
  const int n = c.shape.n_tokens;
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads);
  const int units = cu.count();
  const int wpasses = (n + projw::kWidePassTokens - 1) / projw::kWidePassTokens;
  const int kpasses = wpasses * units; // the CTA's unit passes
  const ProjFinal none{nullptr, nullptr, 0, 0u, 0u, false};
  // roles: the QKFIN unit table on consumer warps 4..7, the MMA lane on warp 10, the preload lane
  // on warp 11: one serial lane per SM sub-partition beside its epilogue warp
  if (c.warp >= 4 && c.warp < kConsumerWarps) {
    qkfin_proj_worker(c);
    return none;
  }
  if (units == 0) // (every CTA has a PROJ unit when the tail arguments' active_heads >= 2, as at
                  // every rank here)
    return none;
  const uint32_t sbase = smem_u32(c.smem);
  const un::BarAddrs &bars = u.bars;
  // unit pass k: its unit (pages, partial block, word) and tokens the first pass's tokens: 128 when
  // the call's second 256-token pass would hold fewer than 128 tokens (256 < N < 384: the passes
  // are then 128 and N - 128 <= 248 tokens, so no pass re-streams the unit's weight pages for a few
  // tokens), else min(N, 256); a function of N alone, a multiple of the 128-token pass
  // (every pass starts a counter line; a pass of more than 128 tokens also completes the next line,
  // word2)
  const int first =
      (n > projw::kWidePassTokens && n < projw::kWidePassTokens + unit_geom::kPassTokens)
          ? unit_geom::kPassTokens
          : (n < projw::kWidePassTokens ? n : projw::kWidePassTokens);
  const auto unit_k = [&](int k, int &tok0, int &ntok) {
    const int p = k / units, i = k % units;
    tok0 = p == 0 ? 0 : first + (p - 1) * projw::kWidePassTokens;
    ntok = p == 0 ? first : (n - tok0 < projw::kWidePassTokens ? n - tok0 : projw::kWidePassTokens);
    return proj::unit_at(c, cu, i, tok0 / unit_geom::kPassTokens);
  };
  // a CTA with two units alternates the banks by unit pass (k even: small); every unit that takes
  // the small bank has 2 pages: a main CTA's tail unit (i = 0, run first; its main unit i = 1 is
  // always odd) or a tail CTA's first unit
  const auto small_bank = [&](int k) { return units >= 2 && (k & 1) == 0; };
  // the uses of unit pass k's bank before k (the parity of its pre_ready phase)
  const auto bank_use = [&](int k) { return units >= 2 ? uint32_t(k / 2) : uint32_t(k); };
  if (c.warp == kConsumerWarps || c.warp == kConsumerWarps + 1) {
    // warp 8 lane 0: A pages; warp 9 lane 0: B stages (after the gate)
    if (c.lane == 0) {
      const bool a_lane = c.warp == kConsumerWarps;
      const uint64_t policy = l2_evict_first();
      if (!a_lane) {
        const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
        const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
        while (!counter_reached(ld_relaxed_gpu(ready.word), target))
          __nanosleep(32); // a short generic poll back-off
        un::operand_fence();
      }
      uint32_t g = 0u;
#pragma unroll 1
      for (int k = 0; k < kpasses; ++k) {
        int tok0, ntok;
        const proj::Unit w = unit_k(k, tok0, ntok);
        const bool last = k / units == wpasses - 1;
        // the pages' half pages (page j = jh / 2, K block h = jh % 2), g counting half pages
#pragma unroll 1
        for (int jh = 0; jh < 2 * w.npages; ++jh, ++g) {
          const int j = jh >> 1, h = jh & 1;
          {
            const uint32_t sl = g & 3u, full = projw::hfull_bar(bars, sl);
            if (g >= 4u)
              mbar_wait(projw::hempty_bar(bars, sl),
                        ((g >> 2) & 1u) ^ 1u); // half page g - 4's MMAs completed
            if (a_lane) {
              mbar_expect_tx(full, projw::kAHalf);
              mbar_arrive_count(full, 2u);
              const uint8_t *src = w.pages + size_t(j) * un::kPageBytes + size_t(h) * projw::kAHalf;
              if (last)
                bulk_g2s_hint(sbase + projw::a_half(sl), src, projw::kAHalf, full, policy);
              else
                bulk_g2s(sbase + projw::a_half(sl), src, projw::kAHalf, full);
            } else {
              const uint32_t rows = uint32_t(ntok);
              mbar_expect_tx(full, rows * 128u);
              mbar_arrive_count(full, 2u);
              const int page = w.page0 + j;
              const uint8_t *codes = c.arena + arena::kXqTc;
              bulk_g2s(sbase + projw::b_half(sl),
                       codes + (size_t(2 * page + h) * size_t(kNCap) + size_t(tok0)) * 128,
                       rows * 128u, full);
            }
          }
        }
      }
    }
    __syncwarp();
    return none;
  }
  if (c.warp == kConsumerWarps + 3) { // the preload lane: warp 11
    // the preload lane: unit pass k's weight scale rows, then its token scales (after this lane's
    // own gate at k = 0)
    if (c.lane == 0) {
#pragma unroll 1
      for (int k = 0; k < kpasses; ++k) {
        int tok0, ntok;
        const proj::Unit w = unit_k(k, tok0, ntok);
        if (k > 0)
          mbar_wait(bars.pre_free(), uint32_t(k - 1) & 1u); // warps 0..3 read preload k - 1
        mbar_arrive_expect_tx(bars.pre_full(),
                              uint32_t(w.npages) * (un::kPageSfBytesU + uint32_t(ntok) * 8u));
#pragma unroll 1
        for (int j = 0; j < w.npages; ++j)
          bulk_g2s(sbase + projw::kPreA + uint32_t(j) * 1024u,
                   w.pages + size_t(j) * un::kPageBytes + un::kPageSfOff, un::kPageSfBytesU,
                   bars.pre_full());
        if (k == 0) {
          const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
          const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
          while (!counter_reached(ld_relaxed_gpu(ready.word), target))
            __nanosleep(32); // a short generic poll back-off
          un::operand_fence();
        }
        const uint8_t *sf = c.arena + arena::kXqTcSf;
#pragma unroll 1
        for (int j = 0; j < w.npages; ++j)
          bulk_g2s(sbase + projw::kPreB + uint32_t(j) * 2048u,
                   sf + (size_t(w.page0 + j) * size_t(kNCap) + size_t(tok0)) * 8,
                   uint32_t(ntok) * 8u, bars.pre_full());
      }
    }
    __syncwarp();
    return none;
  }
  if (c.warp == kConsumerWarps + 2) { // the MMA lane: warp 10
    if (un::unit_elect_one()) {
      uint32_t g = 0u;
#pragma unroll 1
      for (int k = 0; k < kpasses; ++k) {
        int tok0, ntok;
        const proj::Unit w = unit_k(k, tok0, ntok);
        const bool sm = small_bank(k);
        const uint32_t sfa0 = sm ? projw::kSfaSmall : projw::kSfaBig,
                       sfb0 = sm ? projw::kSfbSmall : projw::kSfbBig;
        mbar_wait(sm ? bars.pre_ready() : bars.pre_ready2(), bank_use(k) & 1u);
        if (k > 0)
          mbar_wait(projw::acc_free_bar(bars),
                    uint32_t(k - 1) & 1u); // the epilogue of k - 1 read the accumulator
        attn::tc_fence_after();
        const int nmma = un::mma_n(ntok);
        const uint32_t i0 = un::idesc_kn(0, nmma), i1 = un::idesc_kn(1, nmma),
                       i2 = un::idesc_kn(2, nmma), i3 = un::idesc_kn(3, nmma);
        // per half page (page j = jh / 2, h = jh % 2): its four MMAs (K32 steps 4 h .. 4 h +
        // 3, SFA + 4 h, SFB + 8 h)
#pragma unroll 1
        for (int jh = 0; jh < 2 * w.npages; ++jh, ++g) {
          const int j = jh >> 1, h = jh & 1;
          {
            const uint32_t sl = g & 3u;
            mbar_wait(projw::hfull_bar(bars, sl), (g >> 2) & 1u);
            attn::tc_fence_after();
            const uint32_t as = sbase + projw::a_half(sl), bs = sbase + projw::b_half(sl);
            projw::mma_half4(c.tmem + projw::kAcc, ((as & 0x3FFFFu) >> 4) | (1u << 16),
                             ((bs & 0x3FFFFu) >> 4) | (1u << 16), i0, i1, i2, i3,
                             c.tmem + sfa0 + 8u * uint32_t(j) + 4u * uint32_t(h),
                             c.tmem + sfb0 + 16u * uint32_t(j) + 8u * uint32_t(h),
                             uint32_t(jh != 0));
            attn::tc_commit(projw::hempty_bar(bars, sl));
          }
        }
        attn::tc_commit(projw::acc_full_bar(bars));
      }
      // every PROJ MMA completed before the boundary (the slots, B stages, preload area and scale
      // columns are free)
      attn::tc_bar_wait(projw::acc_full_bar(bars), uint32_t(kpasses - 1) & 1u);
      attn::tc_fence_after();
    }
    __syncwarp();
    return none;
  }
  // warps 0..3
  const uint32_t quarter = uint32_t(c.warp * 32) << 16;
  const int row = 32 * c.warp + c.lane;
  ProjFinal prev = none;
#pragma unroll 1
  for (int k = 0; k < kpasses; ++k) {
    int tok0, ntok;
    const proj::Unit w = unit_k(k, tok0, ntok);
    const bool sm = small_bank(k);
    const uint32_t sfa0 = sm ? projw::kSfaSmall : projw::kSfaBig,
                   sfb0 = sm ? projw::kSfbSmall : projw::kSfbBig;
    mbar_wait(bars.pre_full(), uint32_t(k) & 1u);
    bool waited = false;
    if (units == 1 && k > 0) { // (U = 1) the big bank's previous readers: the MMAs of k - 1
      attn::tc_bar_wait(projw::acc_full_bar(bars), uint32_t(k - 1) & 1u);
      attn::tc_fence_after();
      waited = true;
    }
#pragma unroll 1
    for (int j = 0; j < w.npages; ++j) {
      uint32_t va[8], vb0[8], vb1[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint2 xa =
            lds_64(sbase + projw::kPreA + uint32_t(j) * 1024u + uint32_t(32 * q + c.lane) * 8u);
        va[q] = xa.x;
        va[4 + q] = xa.y;
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const uint2 xb =
            lds_64(sbase + projw::kPreB + uint32_t(j) * 2048u + uint32_t(32 * q + c.lane) * 8u);
        vb0[q] = xb.x;
        vb1[q] = xb.y;
      }
      attn::tmem_st_x8(c.tmem + quarter + sfa0 + 8u * uint32_t(j), va);
      attn::tmem_st_x8(c.tmem + quarter + sfb0 + 16u * uint32_t(j), vb0);
      attn::tmem_st_x8(c.tmem + quarter + sfb0 + 16u * uint32_t(j) + 8u, vb1);
    }
    __syncwarp();
    if (c.lane == 0)
      mbar_arrive(bars.pre_free()); // this warp's reads of the preload area are done
    attn::tc_st_wait();
    attn::tc_fence_before();
    __syncwarp();
    if (c.lane == 0)
      mbar_arrive(sm ? bars.pre_ready() : bars.pre_ready2());
    if (prev.valid) {
      // the epilogue of unit pass k - 1 (its MMAs completed: acc_full), overlapping nothing of pass
      // k's MMAs (they wait acc_free of k - 1 below)
      if (!waited) {
        attn::tc_bar_wait(projw::acc_full_bar(bars), prev.q & 1u);
        attn::tc_fence_after();
      }
      const uint32_t acc_s = c.tmem + quarter + projw::kAcc;
      const un::EpiStoreF32 st{prev.out, int(arena::kQkPartTok / 4)}; // FP32 partials
#pragma unroll 1
      for (int cc = 0; cc < projw::kWidePassTokens / 32; ++cc) {
        const int t0 = 32 * cc;
        if (t0 < prev.ntok) { // warp-uniform
          float v[32];
          attn::tmem_ld_x32(acc_s + uint32_t(t0), v);
          attn::tc_ld_wait();
          st(row, t0, prev.ntok - t0 < 32 ? prev.ntok - t0 : 32, v);
        }
      }
      attn::tc_fence_before();
      __syncwarp();
      if (c.lane == 0)
        mbar_arrive(projw::acc_free_bar(bars));
      named_sync(kProjEpiBar, 128); // every partial store of the four warps precedes the release
      if (c.tid == 0) {             // asynchronous release adds (red.async.release.gpu)
        red_async_release_gpu_add(prev.word, 1u);
        if (prev.ntok > unit_geom::kPassTokens)
          red_async_release_gpu_add(proj::word2(prev.word), 1u);
      }
    }
    prev = ProjFinal{w.out, w.word, ntok, projw::kAcc, uint32_t(k), true};
  }
  return prev; // the last unit pass's epilogue after the phase boundary (proj_final_epilogue)
}

} // namespace tp7m
} // namespace m3ia
