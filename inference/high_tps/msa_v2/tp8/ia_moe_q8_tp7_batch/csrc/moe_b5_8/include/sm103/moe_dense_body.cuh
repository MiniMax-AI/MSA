#pragma once
// Dense-FFN layer of the MoE launch slot: the MXFP8 instance for the dense form (four MXFP8 experts
// of the rank's 640-channel slices, every token on all four with route weight 0.5, no shared
// expert, router zero). Same launch, grid, arguments, arena, counter set and weight pages as the
// expert-major kernel; the work is organised as two dense GEMMs instead of expert units:
//
//   NORM   one task per token (the expert-major NORM: X-ready, the attention all-gather records,
//          residual_out, the norm factor records), the MXFP8 row written once in the GU operand
//          layout (kDsXq) and its UE8M0 scales in tcgen05.cp format (kDsSfbGu), the token's route
//          records (experts 0..3, weight 0.5) and route_ids.
//   GU     units (N tile j, 128-row tile mt of the 40 GU tiles, K split ks): A = the eight 16-row
//          GU tiles of the packed MXFP8 pages (gate rows 0..7, up rows 8..15 of eight channels
//          each) moved fragment by fragment into TMEM (tcgen05.st), B = the tile's tokens (N <= 256
//          columns), tcgen05.mma kind::mxf8f6f4.block_scale (UE8M0 per 32, FP32 accumulation in
//          TMEM) over the split's K stages of 224. Every split stores its FP32 tile partial and
//          waits for the tile's other splits (split word); the tile's epilogue units (32 channels x
//          32 tokens) are served round robin by the splits: partials summed in split order, gate /
//          up BF16, the gated activation h (FP32), the FP32 h records (an output for the validation
//          of the MoE numerics; no phase of this kernel reads them), MXFP8(h) per 32 channels
//          straight into the Down operand layout (kDsHb, scales kDsSfbDn); every split then adds +1
//          on the N tile's GU word.
//   DOWN   units (N tile j, 128-row block pb of 56, K split ksd): A = the packed Down pages of the
//          four experts, re-laid in place in shared memory into the canonical K-major layout, K
//          stages of 160 (half a page), B = the h image (behind the N tile's GU word =
//          kDsGuDoneTarget; the unit's first weight stages are copied before), FP32 partial rows
//          into partial slot ksd, +1 on the tile's Down word.
//   FIN    one task per (token, owner range): the token's slots summed in slot order with weight
//          0.5 each, the RS records (moe_m3_abi.h format) to the owners.
//   OWNER / TAIL / exit: the expert-major kernel's tasks (the same arithmetic and record formats).
//
// Arithmetic: the gated activation is gu_activation_i (moe_dense_prims.cuh): the BF16 gate / up
// clamped, g x sigmoid(1.702 g) x (u + 1) with the exact sigmoid __fdiv_rn(1, 1 + expf(-x)) of the
// expert-major kernel. The GEMMs accumulate in FP32 in TMEM over their own K order (the K splits'
// partials summed in split order), so h and the output agree with the whole-range root's MXFP8
// expert-major path for this layer within the MoE tolerance, not bitwise.
//
// Pipeline (one buffer pool, kDsBufs buffers of kDsBufBytes, one stage counter gs over the CTA's GU
// and Down stages): the producer warp claims the units (tickets kCntGuTicket / kCntDownTicket),
// hands each one to the consumers on the task channel and copies its stages (bulk copies, full[b]
// with tx); the consumers prepare A (TMEM stores or in-place re-layout) and the A scale factors (cp
// format, sfa staging gs % kDsTa), release the generic reads of buffer b (cfree[b], one arrival per
// warp behind fence.proxy.async.shared::cta) and their part of TMEM A / sfa staging buffer gs %
// kDsTa (ready[]), and the issuing warp's elected lane runs the scale-factor copies, the stage's
// MMAs and the commits (mdone[b], mdt[gs % kDsTa]). The producer refills buffer b after cfree[b]
// and mdone[b] of stage gs - kDsBufs; the consumers rewrite TMEM A / sfa staging buffer gs % kDsTa
// after mdt of stage gs - kDsTa.
#include "moe_dense_prims.cuh"

namespace m3moe {
namespace dense {

namespace mab = m3moe::moeb::arena;
using moeb::kCntNormTicket;

using moeb::kCntNormDone;

using moeb::kCntGuTicket;

using moeb::kCntDownTicket;
using moeb::kCntFinTicket;
using moeb::kCntOwnerTicket;
using moeb::kCntTailTicket;

using moeb::kCntPerCall;

using moeb::kCntExit;
using moeb::kCntGroupDone;

// ---- geometry -----------------------------------------------------------------------------------
constexpr int kDsNMax = m3batch::seg::ThisRange::kNMax;
constexpr int kDsNTiles = kDsNMax > 256 ? 2 : 1; // N tiles (each at most 256 tokens)
__host__ __device__ constexpr int ds_round(int x, int m) { return (x + m - 1) / m * m; }
// Tokens of an N tile (a multiple of 8): N in one tile, or N / 2 rounded up to 8.
__host__ __device__ constexpr int ds_tile_tokens(int n) {
  return kDsNTiles == 1 ? n : ds_round((n + kDsNTiles - 1) / kDsNTiles, 8);
}
constexpr int kDsWCap = ds_round(ds_tile_tokens(kDsNMax), 16); // MMA N of the widest tile
static_assert(kDsWCap <= 256 && kDsWCap % 16 == 0, "one tcgen05 MMA covers an N tile");

constexpr int kDsGuStageK = 224; // K of a GU stage = one 112-B scale panel of a packed page
constexpr int kDsGuSteps = kDsGuStageK / 32;               // 7 K32 steps
constexpr int kDsGuStages = kH / kDsGuStageK;              // 32
constexpr int kDsGuStagesPerPage = kGuPageK / kDsGuStageK; // 8
constexpr int kDsGuTiles = 4 * kGuTilesPerExpert / 8; // 40 tiles of 128 rows (8 x 16-row tiles)
constexpr int kDsGuKs = 3;                            // K splits of a GU tile
constexpr int kDsGuUnits = kDsNTiles * kDsGuTiles * kDsGuKs;
constexpr uint32_t kDsGuFragBytes =
    uint32_t(kDsGuSteps) * kFragBytes;                     // 3584: a 16-row tile's stage
constexpr uint32_t kDsGuPanelBytes = 112;                  // its scale panel
constexpr uint32_t kDsGuBBlk = 8u * uint32_t(kDsGuStageK); // 1792: 8 tokens x 224 B
// Shared epilogue: the splits of a tile wait for each other (the producer holds one GU ticket at a
// time, so a waiting split never holds a ticket its tile needs) and serve the tile's epilogue units
// round robin; every split then releases +1 on its N tile's GU word (target kDsGuDoneTarget).
static_assert(kDsGuKs > 1, "K-split GU units");
constexpr uint32_t kDsGuDoneTarget = uint32_t(kDsGuTiles) * uint32_t(kDsGuKs);

constexpr int kDsDnStageK = 160;                        // K of a Down stage = half a K320 page
constexpr int kDsDnSteps = kDsDnStageK / 32;            // 5
constexpr int kDsDnStages = 4 * kRoutedF / kDsDnStageK; // 16 (four experts x 640)
constexpr int kDsDnTiles = kDownPagesPerExpert / 2;     // 56 blocks of 128 rows
constexpr int kDsDnKs = kDsNTiles == 2 ? 1 : 2; // K splits of a Down block (= partial slots)
constexpr int kDsDnUnits = kDsNTiles * kDsDnTiles * kDsDnKs;
constexpr uint32_t kDsDnFragBytes =
    uint32_t(kDsDnSteps) * kFragBytes; // 2560: a 16-row tile's stage
constexpr uint32_t kDsDnPanelBytes = 80;
constexpr uint32_t kDsDnBBlk = 8u * uint32_t(kDsDnStageK); // 1280
constexpr uint32_t kDsDnHalf = kDsDnFragBytes / 2;         // 1280: rows 8..15 of a re-laid tile
static_assert(kDsGuSteps == 7 && kDsGuStages == 32 && kDsGuStagesPerPage == 8 && kDsGuTiles == 40 &&
                  kDsDnSteps == 5 && kDsDnStages == 16 && kDsDnTiles == 56 && kTopExperts == 4 &&
                  kGuPageGroups == 56 && kDownPageGroups == 10 && kDsDnKs <= kTopExperts,
              "dense geometry of the packed MXFP8 pages");
static_assert(kDsGuStages % 1 == 0 && kDsDnStages % kDsDnKs == 0, "whole stages per split");

// ---- shared memory: kDsBufs stage buffers, the sfa staging, the epilogue staging ----------------
constexpr uint32_t kDsOffA = 0;                                  // 8 x 3584 (GU) / 8 x 2560 (Down)
constexpr uint32_t kDsOffPanel = 8u * kDsGuFragBytes;            // 28672: 8 x 112 / 8 x 80
constexpr uint32_t kDsOffB = kDsOffPanel + 8u * kDsGuPanelBytes; // 29568: B rows
constexpr uint32_t kDsBBytesMax = uint32_t(kDsWCap / 8) * kDsGuBBlk;
constexpr uint32_t kDsOffSfb = kDsOffB + kDsBBytesMax; // [atom 2][set 2][512]
constexpr uint32_t kDsSfbBlk = 2u * 512u;              // one 128-token atom, two step sets
constexpr uint32_t kDsBufBytes = (kDsOffSfb + 2u * kDsSfbBlk + 127u) & ~127u;
constexpr uint32_t kDsSfaStageBytes = 2u * 512u; // [set 2][512] per TMEM buffer
constexpr int kDsEpiTok = 32;                    // epilogue unit: 32 tokens x 32 channels
constexpr int kDsEpiPitch = 33;
// TMEM A / scale-factor / sfa staging ring: kDsTa stage buffers, so the consumers' preparation runs
// that many stages ahead of the MMAs' completion (the TMEM columns beside the widest accumulator
// decide the depth).
constexpr int kDsTa = kDsWCap <= 128 ? 4 : 3;
constexpr uint32_t kDsTailBytes =
    uint32_t(kDsTa) * kDsSfaStageBytes + uint32_t(kDsEpiTok * kDsEpiPitch) * 4u;
// The entry sets one dynamic-smem attribute for every instance (moeb::kDynamicSmemBytes); the
// dense instance uses at most kDsSmemCap of it (the entry asserts kDsSmemBytes <= that
// attribute).
constexpr uint32_t kDsSmemCap = 204800u;
constexpr int kDsBufsFit = int((kDsSmemCap - kDsTailBytes) / kDsBufBytes);
constexpr int kDsBufs = kDsBufsFit < kDsBufMax ? kDsBufsFit : kDsBufMax;
constexpr uint32_t kDsSfaOff = uint32_t(kDsBufs) * kDsBufBytes;
constexpr uint32_t kDsHsOff = kDsSfaOff + uint32_t(kDsTa) * kDsSfaStageBytes;
constexpr uint32_t kDsSmemBytes = kDsHsOff + uint32_t(kDsEpiTok * kDsEpiPitch) * 4u;
static_assert(kDsBufs >= 2 && kDsSmemBytes <= kDsSmemCap,
              "at least two stage buffers beside the staging regions");
static_assert(kDsOffPanel % 128u == 0u && kDsOffB % 128u == 0u && kDsOffSfb % 128u == 0u &&
                  8u * kDsDnFragBytes <= kDsOffPanel &&
                  8u * kDsDnPanelBytes <= 8u * kDsGuPanelBytes &&
                  uint32_t(kDsWCap / 8) * kDsDnBBlk <= kDsBBytesMax,
              "the Down stage fits the GU stage's regions");
// NORM's scratch (x / residual / gamma rows, the reduction words) and OWNER's staging lie inside
// the pool: NORM ends before the producer's first copy (gd_norm_bar), OWNER starts after the CTA's
// last stage (its staging at offset 0).
static_assert(kNormEnd <= kDsSfaOff && uint32_t(kOwnerRows) * 2u + 128u <= kDsSfaOff,
              "NORM / OWNER scratch inside the stage pool");

// ---- TMEM (512 columns, allocated at entry) -----------------------------------------------------
constexpr uint32_t kDsAccCol = 0;               // [0, kDsWCap): the unit's accumulator
constexpr uint32_t kDsACol = uint32_t(kDsWCap); // GU A: kDsTa buffers of 7 steps x 8 columns
constexpr uint32_t kDsABuf = 56;
constexpr uint32_t kDsSfaCol =
    kDsACol + uint32_t(kDsTa) * kDsABuf; // kDsTa x (2 step sets x 4 columns)
constexpr uint32_t kDsSfbCol =
    kDsSfaCol + uint32_t(kDsTa) * 8u; // kDsTa x (2 step sets x 2 atoms x 4 columns)
static_assert(kDsSfbCol + uint32_t(kDsTa) * 16u <= 512u && kDsACol % 8u == 0u &&
                  kDsSfaCol % 8u == 0u,
              "dense TMEM columns");

// ---- arena scratch: inside the expert-major scratch past kPacked, written and read in a call ---
constexpr size_t kDsXq =
    m3moe::arena::kXq; // GU B rows [stage 32][N / 8][14 K16 chunks][8 tokens][16 B]
constexpr size_t kDsSfbGu = mab::kPacked; // [tile][stage 32][atom 2][set 2][512]
constexpr size_t kDsSfbGuBytes = size_t(kDsNTiles) * kDsGuStages * 2 * kDsSfbBlk;
constexpr size_t kDsHb =
    kDsSfbGu + kDsSfbGuBytes; // Down B rows [tile][stage 16][kDsWCap / 8][10 chunks][8][16 B]
constexpr size_t kDsHbTile = size_t(kDsDnStages) * size_t(kDsWCap / 8) * kDsDnBBlk;
constexpr size_t kDsSfbDn =
    kDsHb + size_t(kDsNTiles) * kDsHbTile; // [tile][stage 16][atom 2][set 2][512]
constexpr size_t kDsSfbDnBytes = size_t(kDsNTiles) * kDsDnStages * 2 * kDsSfbBlk;
// GU split partials of N tile j ([40][ks][128][kDsWCap] f32): tile 0 past the Down images in the
// packed-row region, tile 1 in the Down-image region; neither is a token-major region whose bytes
// past N a call must keep.
constexpr size_t kDsGuPartTile = size_t(kDsGuTiles) * kDsGuKs * 128u * size_t(kDsWCap) * 4u;
constexpr size_t kDsGuPart0 = (kDsSfbDn + kDsSfbDnBytes + 127u) & ~size_t(127);
__host__ __device__ constexpr size_t ds_gu_part_off(int j) {
  return j == 0 ? kDsGuPart0 : mab::kDnImg;
}
static_assert(kDsGuPart0 + kDsGuPartTile <= mab::kEnd &&
                  (kDsNTiles == 1 || mab::kDnImg + kDsGuPartTile <= mab::kShQB),
              "the dense scratch lies inside the expert-major staging regions");
static_assert(size_t(m3moe::kNCap) * kH <= m3moe::arena::kXqScales - m3moe::arena::kXq,
              "the GU rows of N tokens inside kXq's N-token footprint");

// Per-call words: word i of the expert-major kernel's group lines (kCntGroupDone + i / 32), the
// first kDsWords of them zeroed by the call's last CTA (the lines 0 .. kCntPerCall - 1 as well);
// every other word of the counter set is left untouched (zero, as the previous user of the set left
// it).
constexpr int kDsWords = 192;
__device__ __forceinline__ uint32_t *ds_word(uint8_t *arena, int i) {
  return dz_cnt(arena, kCntGroupDone + (i >> 5)) + (i & 31);
}
__device__ __forceinline__ uint32_t *ds_split_word(uint8_t *arena, int j, int mt) {
  return ds_word(arena, j * kDsGuTiles + mt);
}
__device__ __forceinline__ uint32_t *ds_gu_word(uint8_t *arena, int j) {
  return ds_word(arena, 128 + j);
}
__device__ __forceinline__ uint32_t *ds_dn_word(uint8_t *arena, int j) {
  return ds_word(arena, 160 + j);
}
static_assert(kDsNTiles * kDsGuTiles <= 128 && 160 + kDsNTiles <= kDsWords &&
                  kDsWords <= mab::kDnImgGroupsCap &&
                  int(kCntGroupDone) + kDsWords / 32 <= int(moeb::kCntShQ),
              "the dense words lie inside the group lines");

// Unit decoders (the same functions in the producer and the consumers).
struct DsTile {
  int j, t0, cnt, w; // N tile, first token, tokens, MMA N (cnt rounded up to 16)
};
__device__ __forceinline__ DsTile ds_tile(int n, int j) {
  const int tt = ds_tile_tokens(n);
  DsTile t;
  t.j = j;
  t.t0 = j * tt;
  t.cnt = min(n, t.t0 + tt) - t.t0;
  t.w = ds_round(t.cnt, 16);
  return t;
}
struct DsGu {
  int j, mt, ks, s0, s1;
};
__device__ __forceinline__ DsGu ds_gu_of(uint32_t u) {
  DsGu g;
  g.j = int(u / uint32_t(kDsGuTiles * kDsGuKs));
  const int r = int(u % uint32_t(kDsGuTiles * kDsGuKs));
  g.mt = r / kDsGuKs;
  g.ks = r % kDsGuKs;
  g.s0 = g.ks * kDsGuStages / kDsGuKs;
  g.s1 = (g.ks + 1) * kDsGuStages / kDsGuKs;
  return g;
}
struct DsDn {
  int j, pb, ksd, s0, s1;
};
__device__ __forceinline__ DsDn ds_dn_of(uint32_t u) {
  DsDn d;
  d.j = int(u / uint32_t(kDsDnTiles * kDsDnKs));
  const int r = int(u % uint32_t(kDsDnTiles * kDsDnKs));
  d.pb = r / kDsDnKs;
  d.ksd = r % kDsDnKs;
  d.s0 = d.ksd * kDsDnStages / kDsDnKs;
  d.s1 = (d.ksd + 1) * kDsDnStages / kDsDnKs;
  return d;
}
// GU page of 16-row tile i (0..7) of 128-row tile mt, K page kp (packer mode 7 pages).
// Mode 7 (slab-interleaved): page p of routed GU tile t of an expert image at slab t / 20, page 4
// (4 (t % 20) + p) + slab.
constexpr int kDsGuSlabTiles = kGuTilesPerExpert / 4;
static_assert(kRoutedGuPackMode == 7 && kDsGuSlabTiles == 20, "slab-interleaved routed GU pages");
constexpr uint32_t kDsGuPageScaleOff = page_scale_off(1, kGuPageGroups);                // 28672
constexpr uint32_t kDsDnPageScaleOff = page_scale_off(kDownPageTiles, kDownPageGroups); // 20480
__device__ __forceinline__ const uint8_t *ds_gu_page(const Args &a, int mt, int i, int kp) {
  const int e = mt / (kDsGuTiles / 4), t = 8 * (mt % (kDsGuTiles / 4)) + i;
  return a.gu_pages + size_t(e) * kGuExpertBytes +
         (size_t(t / kDsGuSlabTiles) +
          size_t(4) * (size_t(t % kDsGuSlabTiles) * kGuPages + size_t(kp))) *
             kGuPageBytes;
}
// Down page of 64-row page 2 pb + i of Down stage sd (expert sd / 4, K half (sd % 4) / 2).
__device__ __forceinline__ const uint8_t *ds_dn_page(const Args &a, int pb, int i, int sd) {
  const int e = sd / 4, h = (sd % 4) / 2;
  return a.down_pages + size_t(e) * kDownExpertBytes +
         (size_t(2 * pb + i) * kDownKPages + size_t(h)) * kDownPageBytes;
}
__device__ __forceinline__ uint32_t ds_sfb_bytes(int w) {
  return w > 128 ? 2u * kDsSfbBlk : kDsSfbBlk;
}

// ---- NORM (dense rows) --------------------------------------------------------------------------
// norm_token_n of the expert-major kernel with the dense row images: residual_out, the norm factor
// records, the MXFP8 row in the GU operand layout and its scales in cp format, the route records
// and route_ids (experts 0..3, 0.5).
__device__ __forceinline__ void ds_norm_token(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                              uint8_t *smem, int tid, int lane, int warp,
                                              uint32_t nin_bar_s) {
  float *red = reinterpret_cast<float *>(smem + kNormRedOff);
  const bool active = tid < kG;
  const int n = a.tokens;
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
    uint16_t *yrow = reinterpret_cast<uint16_t *>(a.residual_out) + size_t(t) * kH;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      *reinterpret_cast<uint4 *>(yrow + elem0) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
  }
  if (tid == kConsumerThreads - 1) {
    // The route records (ids 0, 1, 2, 3 and weight 0.5 = RN(RN(sigmoid(0) / 2) x 2), the dense
    // form's selection) and route_ids.
    const uint32_t half = __float_as_uint(0.5f);
    uint8_t *rr = arena + mab::route_off(t);
    st_rec(rr, 0u | (1u << 16), 2u | (3u << 16), half, epoch);
    st_rec(rr + 16, half, half, half, epoch);
    *reinterpret_cast<int4 *>(a.route_ids + size_t(t) * kTopExperts) = make_int4(0, 1, 2, 3);
  }
  // Every thread's generic accesses of the x / residual rows precede the next token's async-proxy
  // copies.
  fence_proxy_async_smem();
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
    }
    const int tt = ds_tile_tokens(n), j = t / tt, u = t - j * tt;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float amax = fmaxf(n_amax[i], __shfl_xor_sync(0xffffffffu, n_amax[i], 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const int e = mx_exponent_bf16_value(amax);
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t words[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int z0 = 8 * i + 4 * q;
        const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(z[z0], mul), __fmul_rn(z[z0 + 1], mul));
        const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(z[z0 + 2], mul), __fmul_rn(z[z0 + 3], mul));
        words[q] = (p01 | (p23 << 16)) & mask;
      }
      // Group g (elements 32 g .. + 31), quarter qu: elements 32 g + 8 qu .. + 7 = bytes 8 (qu & 1)
      // .. + 7 of K16 chunk (k % 224) / 16 of GU stage s = g / 7, in the token's 8-token block of
      // the stage.
      const int g = 56 * i + (tid >> 2), qu = tid & 3;
      const int s = g / kDsGuSteps, k = 32 * (g - s * kDsGuSteps) + 8 * qu;
      *reinterpret_cast<uint2 *>(arena + kDsXq +
                                 (size_t(s) * size_t(n / 8) + size_t(t / 8)) * kDsGuBBlk +
                                 size_t(k / 16) * 128u + size_t(t & 7) * 16u +
                                 8u * uint32_t(qu & 1)) = make_uint2(words[0], words[1]);
      if (qu == 0) {
        const int step = g - s * kDsGuSteps;
        arena[kDsSfbGu +
              ((size_t(j * kDsGuStages + s) * 2 + size_t(u >> 7)) * 2 + size_t(step >> 2)) * 512u +
              size_t(u & 31) * 16u + size_t((u >> 5) & 3) * 4u + size_t(step & 3)] =
            uint8_t(mx_scale_byte(e));
      }
    }
  }
  // Every thread's stores of the token precede this barrier (norm_publish by tid 0 behind it).
  consumer_sync();
}

// The expert-major phase_norm with the dense token body.
__device__ __forceinline__ void ds_phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                              uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                              int warp, uint32_t nin_bar_s, uint32_t *task_word,
                                              bool last_layer, uint32_t pre0, uint32_t xr0) {
  const int n = a.tokens;
  uint32_t pre = kNoTicket;
  if (tid == 0) {
    pre = pre0;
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
  }
  mbar_wait(nin_bar_s + 16, 0);
  uint32_t use = 0;
  int pub_t = -1;
  for (;;) {
    if (tid == 0) {
      if (pre == kNoTicket && pub_t >= 0) {
        norm_publish(arena, epoch, pub_t);
        pub_t = -1;
      }
      *task_word = pre != kNoTicket ? pre : dz_claim(arena, kCntNormTicket);
      pre = kNoTicket;
    }
    consumer_sync();
    const int t = int(*task_word);
    if (t >= n)
      break;
    if (tid == 0)
      pre = dz_claim(arena, kCntNormTicket);
    if (tid == 0) {
      mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
      bulk_g2s(smem_u32(smem + kNormResOff), a.residual_in + size_t(t) * kH, kH * 2, nin_bar_s + 8);
    }
    uint64_t lo[kNormRecPer], hi[kNormRecPer];
    dz_norm_row_issue(a, epoch, t, tid, lo, hi);
    if (tid == 0 && pub_t >= 0)
      norm_publish(arena, epoch, pub_t);
    dz_norm_row_finish(a, epoch, t, smem, tid, last_layer, lo, hi);
    consumer_sync();
    mbar_wait(nin_bar_s + 8, use & 1u);
    ++use;
    ds_norm_token(a, arena, epoch, t, smem, tid, lane, warp, nin_bar_s);
    pub_t = t;
  }
  if (tid == 0 && pub_t >= 0)
    norm_publish(arena, epoch, pub_t);
}

// ---- tcgen05 helpers ----------------------------------------------------------------------------
// One stage's issue (warp-wide, one elected lane): the A / B scale-factor copies (tcgen05.cp
// 32x128b.warpx4 from the cp-format blocks), then the stage's MMAs. kSteps K32 steps; a_tmem != 0:
// A in TMEM at column a_col + 8 k, else A from shared memory (descriptor a_desc + 16 k); B
// descriptor b_desc + 16 k; SFA at sfa + 4 (k >> 2), SFB at sfb + sstride (k >> 2), scale-factor id
// k & 3 (instruction descriptor and the addresses' top bits); acc0: the first step accumulates.
template <int kSteps>
__device__ __forceinline__ void ds_issue(uint32_t d, bool a_tmem, uint32_t a_col, uint64_t a_desc,
                                         uint64_t b_desc, int npad, uint32_t sfa, uint32_t sfb,
                                         uint32_t sstride, uint64_t sfa_src, uint64_t sfb_src,
                                         int atoms, bool acc0) {
  // scale factors: SFA sets 0, 1 (the staging block at sfa_src + 32 set), SFB sets x atoms
  tc_cp_32x128b_e(sfa, sfa_src);
  tc_cp_32x128b_e(sfa + 4u, sfa_src + 32u);
#pragma unroll
  for (int set = 0; set < 2; ++set)
#pragma unroll
    for (int at = 0; at < 2; ++at)
      if (at < atoms)
        tc_cp_32x128b_e(sfb + sstride * uint32_t(set) + 4u * uint32_t(at),
                        sfb_src + uint64_t(32 * set + 64 * at));
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    const uint32_t id = uint32_t(k & 3);
    const uint32_t idesc = idesc_mxf8(npad, id);
    const uint32_t sa = (sfa + 4u * uint32_t(k >> 2)) | (id << 30);
    const uint32_t sb = (sfb + sstride * uint32_t(k >> 2)) | (id << 30);
    const uint32_t acc = (acc0 || k > 0) ? 1u : 0u;
    if (a_tmem)
      tc_mma_mxf8_ta_e(d, a_col + 8u * uint32_t(k), b_desc + uint64_t(16 * k), idesc, sa, sb, acc);
    else
      tc_mma_mxf8_e(d, a_desc + uint64_t(16 * k), b_desc + uint64_t(16 * k), idesc, sa, sb, acc);
  }
}

// ---- producer (the whole warp kConsumerWarps + 3; elected lane issues) --------------------------
__device__ __forceinline__ void ds_producer(const Args &a, uint8_t *arena, uint8_t *smem) {
  const int n = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t pool = smem_u32(smem);
  const uint32_t full_s = smem_u32(gd_bar), cfree_s = full_s + kDsBarStride,
                 mdone_s = full_s + 2u * kDsBarStride;
  const uint32_t tfull_s = smem_u32(gd_tfull_bar), tfree_s = smem_u32(gd_tfree_bar);
  uint32_t k = 0, gs = 0;
  const auto send = [&](uint32_t word) {
    const uint32_t b = k & 1u;
    if (k >= 2u)
      mbar_wait(tfree_s + 8u * b, ((k - 2u) >> 1) & 1u);
    gd_task[b].word = word;
    gd_task[b].aux = 0u;
    __syncwarp();
    p_arrive(tfull_s + 8u * b);
    ++k;
  };
  // Buffer gs % kDsBufs: the generic reads (cfree) and the MMAs / scale copies (mdone) of stage gs
  // - kDsBufs done.
  const auto slot = [&](uint32_t g) {
    const uint32_t b = g % uint32_t(kDsBufs);
    if (g >= uint32_t(kDsBufs)) {
      const uint32_t ph = ((g - uint32_t(kDsBufs)) / uint32_t(kDsBufs)) & 1u;
      mbar_wait(cfree_s + 8u * b, ph);
      mbar_wait(mdone_s + 8u * b, ph);
    }
    return b;
  };
  // The pool covers NORM's scratch: the consumers left NORM (generic accesses fenced to the async
  // proxy).
  mbar_wait(smem_u32(&gd_norm_bar), 0u);
  bool norm_acq = false;
  {
    const uint32_t R = uint32_t(kDsGuUnits),
                   depth = 1u; // one GU ticket at a time (shared epilogue)
    for (uint32_t i = 0;; ++i) {
      if (i >= depth) {
        const uint32_t m = k - depth;
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
      }
      const uint32_t u = dz_p_claim(arena, kCntGuTicket);
      if (u >= R) {
        send(kTaskEnd);
        break;
      }
      send(u);
      const DsGu g = ds_gu_of(u);
      const DsTile tl = ds_tile(n, g.j);
      const uint32_t bbytes = uint32_t(tl.w / 8) * kDsGuBBlk, sfbb = ds_sfb_bytes(tl.w);
      // The unit's weight bytes (8 tiles x the split's K range, fragments and scale panels) into L2
      // at once: the stage copies below then read L2, so the HBM stream does not wait on the stage
      // ring's depth (a hint only).
#pragma unroll 1
      for (int kp = g.s0 / kDsGuStagesPerPage; kp <= (g.s1 - 1) / kDsGuStagesPerPage; ++kp) {
        const int q0 = max(g.s0, kp * kDsGuStagesPerPage) - kp * kDsGuStagesPerPage;
        const int q1 = min(g.s1, (kp + 1) * kDsGuStagesPerPage) - kp * kDsGuStagesPerPage;
        const int ln = int(threadIdx.x & 31u);
        if (ln < 16) {
          const uint8_t *page = ds_gu_page(a, g.mt, ln & 7, kp);
          if (ln < 8)
            l_prefetch_l2(page + size_t(q0) * kDsGuFragBytes, uint32_t(q1 - q0) * kDsGuFragBytes);
          else
            l_prefetch_l2(page + kDsGuPageScaleOff + size_t(q0) * kDsGuPanelBytes,
                          uint32_t(q1 - q0) * kDsGuPanelBytes);
        }
      }
      // Stage s into buffer b: the descriptor, the expected bytes and the weight copies (lanes
      // 0..15: tile ln & 7's fragments / scale panel); then (gu_rows) the token rows of NORM's
      // image (lane 16) and their scales (lane 17).
      const int ln = int(threadIdx.x & 31u);
      const auto gu_weights = [&](int s, uint32_t b) {
        const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
        if (ln == 0)
          gd_stage[b] = StageInfo{kStageGu, uint32_t(tl.w), s > g.s0 ? 1u : 0u, 0u};
        __syncwarp();
        p_arrive_expect_tx(full, 8u * (kDsGuFragBytes + kDsGuPanelBytes) + bbytes + sfbb);
        const int kp = s / kDsGuStagesPerPage, q = s % kDsGuStagesPerPage, i8 = ln & 7;
        __syncwarp(); // the expect_tx above precedes every lane's copy
        if (ln < 16) {
          const uint8_t *page = ds_gu_page(a, g.mt, i8, kp);
          if (ln < 8)
            l_bulk_g2s(dst + kDsOffA + uint32_t(i8) * kDsGuFragBytes,
                       page + size_t(q) * kDsGuFragBytes, kDsGuFragBytes, full);
          else
            l_bulk_g2s(dst + kDsOffPanel + uint32_t(i8) * kDsGuPanelBytes,
                       page + kDsGuPageScaleOff + size_t(q) * kDsGuPanelBytes, kDsGuPanelBytes,
                       full);
        }
      };
      const auto gu_rows = [&](int s, uint32_t b) {
        const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
        if (ln == 16)
          l_bulk_g2s(dst + kDsOffB,
                     arena + kDsXq + (size_t(s) * size_t(n / 8) + size_t(tl.t0 / 8)) * kDsGuBBlk,
                     bbytes, full);
        else if (ln == 17)
          l_bulk_g2s(dst + kDsOffSfb,
                     arena + kDsSfbGu + size_t(tl.j * kDsGuStages + s) * 2 * kDsSfbBlk, sfbb, full);
      };
      int s = g.s0;
      if (!norm_acq) {
        // The CTA's first unit (every buffer free): the weights of its first stages go out before
        // NORM's rows are acquired (lanes 16 / 17 acquire them themselves, then the generic ->
        // async proxy fence).
        const int pre = min(kDsBufs, g.s1 - g.s0);
#pragma unroll 1
        for (int i = 0; i < pre; ++i)
          gu_weights(g.s0 + i, slot(gs + uint32_t(i)));
        if (ln == 16 || ln == 17) {
          while (static_cast<int32_t>(ld_relaxed_gpu(dz_cnt(arena, kCntNormDone)) - uint32_t(n)) <
                 0)
            __nanosleep(32);
          fence_acquire_gpu();
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        __syncwarp();
        norm_acq = true;
#pragma unroll 1
        for (int i = 0; i < pre; ++i)
          gu_rows(g.s0 + i, (gs + uint32_t(i)) % uint32_t(kDsBufs));
        gs += uint32_t(pre);
        s += pre;
      }
#pragma unroll 1
      for (; s < g.s1; ++s) {
        const uint32_t b = slot(gs);
        gu_weights(s, b);
        gu_rows(s, b);
        ++gs;
      }
    }
  }
  {
    const uint32_t R = uint32_t(kDsDnUnits), depth = R <= uint32_t(kGrid) ? 1u : 2u;
    for (uint32_t i = 0;; ++i) {
      if (i >= depth) {
        const uint32_t m = k - depth;
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
      }
      const uint32_t u = dz_p_claim(arena, kCntDownTicket);
      if (u >= R) {
        send(kTaskEnd);
        break;
      }
      send(u);
      const DsDn d = ds_dn_of(u);
      const DsTile tl = ds_tile(n, d.j);
      const uint32_t bbytes = uint32_t(tl.w / 8) * kDsDnBBlk, sfbb = ds_sfb_bytes(tl.w);
      // The unit's Down pages (two 64-row pages per K half of each expert in the split's range)
      // into L2 (a hint).
      {
        const int ln = int(threadIdx.x & 31u), np = (d.s1 - d.s0) / 2;
        if (ln < 2 * np)
          l_prefetch_l2(ds_dn_page(a, d.pb, ln & 1, d.s0 + 2 * (ln >> 1)), kDownPageBytes);
      }
      const int ln = int(threadIdx.x & 31u);
      // Stage sd into buffer b: descriptor, expected bytes, weight copies (lanes 0..15: 16-row tile
      // jt = ln & 7 = page jt / 4, tile jt % 4, fragments / scale panel); then (dn_rows) the h
      // image rows (lane 16) and scales (lane 17).
      const auto dn_weights = [&](int sd, uint32_t b) {
        const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
        if (ln == 0)
          gd_stage[b] = StageInfo{kStageDn, uint32_t(tl.w), sd > d.s0 ? 1u : 0u, 0u};
        __syncwarp();
        p_arrive_expect_tx(full, 8u * (kDsDnFragBytes + kDsDnPanelBytes) + bbytes + sfbb);
        const int p = sd % 2, jt = ln & 7, i = jt >> 2, t4 = jt & 3;
        __syncwarp(); // the expect_tx above precedes every lane's copy
        if (ln < 16) {
          const uint8_t *page = ds_dn_page(a, d.pb, i, sd);
          if (ln < 8)
            l_bulk_g2s(dst + kDsOffA + uint32_t(jt) * kDsDnFragBytes,
                       page + size_t(t4) * (2u * kDsDnFragBytes) + size_t(p) * kDsDnFragBytes,
                       kDsDnFragBytes, full);
          else
            l_bulk_g2s(dst + kDsOffPanel + uint32_t(jt) * kDsDnPanelBytes,
                       page + kDsDnPageScaleOff + size_t(2 * t4 + p) * kDsDnPanelBytes,
                       kDsDnPanelBytes, full);
        }
      };
      const auto dn_rows = [&](int sd, uint32_t b) {
        const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
        if (ln == 16)
          l_bulk_g2s(dst + kDsOffB,
                     arena + kDsHb + size_t(tl.j) * kDsHbTile +
                         size_t(sd) * size_t(kDsWCap / 8) * kDsDnBBlk,
                     bbytes, full);
        else if (ln == 17)
          l_bulk_g2s(dst + kDsOffSfb,
                     arena + kDsSfbDn + size_t(tl.j * kDsDnStages + sd) * 2 * kDsSfbBlk, sfbb,
                     full);
      };
      // The weights of the unit's first stages go out before the N tile's h image is acquired (all
      // 40 GU tiles' epilogues: kDsGuDoneTarget releases; lanes 16 / 17 acquire it themselves, then
      // the async-proxy fence).
      const int pre = min(kDsBufs, d.s1 - d.s0);
#pragma unroll 1
      for (int i = 0; i < pre; ++i)
        dn_weights(d.s0 + i, slot(gs + uint32_t(i)));
      if (ln == 16 || ln == 17) {
        while (static_cast<int32_t>(ld_relaxed_gpu(ds_gu_word(arena, tl.j)) - kDsGuDoneTarget) < 0)
          __nanosleep(32);
        fence_acquire_gpu();
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      __syncwarp();
#pragma unroll 1
      for (int i = 0; i < pre; ++i)
        dn_rows(d.s0 + i, (gs + uint32_t(i)) % uint32_t(kDsBufs));
      gs += uint32_t(pre);
#pragma unroll 1
      for (int sd = d.s0 + pre; sd < d.s1; ++sd) {
        const uint32_t b = slot(gs);
        dn_weights(sd, b);
        dn_rows(sd, b);
        ++gs;
      }
    }
  }
  // The issuer's end: a stage descriptor with no data (one plain arrival completes the buffer's
  // phase).
  {
    const uint32_t b = slot(gs);
    if ((threadIdx.x & 31u) == 0u)
      gd_stage[b] = StageInfo{kStageEnd, 0u, 0u, 0u};
    __syncwarp();
    p_arrive(full_s + 8u * b);
  }
}

// ---- MMA-issuing warp (warp kConsumerWarps + 2, the elected lane issues): per stage, the data
// (full[b]) and the consumers' preparation of TMEM A / sfa staging buffer gs % kDsTa (ready), then
// the scale-factor copies, the stage's MMAs and the commit (mdone[b]); ends on the producer's
// kStageEnd descriptor.
__device__ __forceinline__ void ds_issuer(uint8_t *smem) {
  mbar_wait(smem_u32(&gd_norm_bar), 0u); // TMEM allocated (before NORM) and the pool free
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gd_tmem);
  const uint32_t pool = smem_u32(smem);
  const uint32_t full_s = smem_u32(gd_bar), mdone_s = full_s + 2u * kDsBarStride,
                 ready_s = smem_u32(gd_ready), mdt_s = smem_u32(gd_mdt);
#pragma unroll 1
  for (uint32_t gs = 0;; ++gs) {
    const uint32_t b = gs % uint32_t(kDsBufs), ta = gs % uint32_t(kDsTa);
    mbar_wait(full_s + 8u * b, (gs / uint32_t(kDsBufs)) & 1u);
    const uint32_t kind = __shfl_sync(
        0xffffffffu, *reinterpret_cast<const volatile uint32_t *>(&gd_stage[b].kind), 0);
    if (kind == kStageEnd)
      break;
    const int w = int(
        __shfl_sync(0xffffffffu, *reinterpret_cast<const volatile uint32_t *>(&gd_stage[b].w), 0));
    const bool acc0 =
        __shfl_sync(0xffffffffu, *reinterpret_cast<const volatile uint32_t *>(&gd_stage[b].acc0),
                    0) != 0u;
    mbar_wait(ready_s + 8u * ta, (gs / uint32_t(kDsTa)) & 1u);
    tc_fence_after();
    const uint32_t slot_s = pool + b * kDsBufBytes;
    const uint32_t sfa_stage = smem_u32(smem + kDsSfaOff) + ta * kDsSfaStageBytes;
    const int atoms = w > 128 ? 2 : 1;
    const uint32_t sstride = w > 128 ? 8u : 4u;
    if (kind == kStageGu)
      ds_issue<kDsGuSteps>(tmem + kDsAccCol, true, tmem + kDsACol + kDsABuf * ta, 0ull,
                           tc_desc(slot_s + kDsOffB, 128u, kDsGuBBlk), w,
                           tmem + kDsSfaCol + 8u * ta, tmem + kDsSfbCol + 16u * ta, sstride,
                           tc_desc(sfa_stage, 0u, 128u), tc_desc(slot_s + kDsOffSfb, 0u, 128u),
                           atoms, acc0);
    else
      ds_issue<kDsDnSteps>(tmem + kDsAccCol, false, 0u, tc_desc(slot_s + kDsOffA, 128u, kDsDnHalf),
                           tc_desc(slot_s + kDsOffB, 128u, kDsDnBBlk), w,
                           tmem + kDsSfaCol + 8u * ta, tmem + kDsSfbCol + 16u * ta, sstride,
                           tc_desc(sfa_stage, 0u, 128u), tc_desc(slot_s + kDsOffSfb, 0u, 128u),
                           atoms, acc0);
    tc_commit_e(mdone_s + 8u * b);
    tc_commit_e(mdt_s + 8u * ta);
  }
}

// ---- GU unit (all consumer threads) -------------------------------------------------------------
__device__ __forceinline__ void ds_gu_unit(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t u, uint8_t *smem, int tid, int lane, int warp,
                                           uint32_t tmem, uint32_t &gs) {
  const int n = a.tokens;
  const DsGu g = ds_gu_of(u);
  const DsTile tl = ds_tile(n, g.j);
  const uint32_t pool = smem_u32(smem);
  const uint32_t full_s = smem_u32(gd_bar), cfree_s = full_s + kDsBarStride,
                 mdone_s = full_s + 2u * kDsBarStride;
  const uint32_t ready_s = smem_u32(gd_ready), mdt_s = smem_u32(gd_mdt);
  const int q4 = warp & 3, sub = warp >> 2;
  const int jt =
      2 * q4 + sub; // this warp's 16-row tile: TMEM lanes 16 jt .. + 15 (its lane quarter q4)
#pragma unroll 1
  for (int s = g.s0; s < g.s1; ++s) {
    const uint32_t b = gs % uint32_t(kDsBufs), ta = gs % uint32_t(kDsTa);
    const uint32_t slot_s = pool + b * kDsBufBytes;
    const uint32_t sfa_stage = smem_u32(smem + kDsSfaOff) + ta * kDsSfaStageBytes;
    mbar_wait(full_s + 8u * b, (gs / uint32_t(kDsBufs)) & 1u);
    if (gs >= uint32_t(kDsTa)) {
      // Stage gs - kDsTa's MMAs and scale copies are complete: TMEM A / SF buffer ta and sfa
      // staging ta are free.
      mbar_wait(mdt_s + 8u * ta, ((gs / uint32_t(kDsTa)) - 1u) & 1u);
      tc_fence_after();
    }
    {
      const uint32_t frag = slot_s + kDsOffA + uint32_t(jt) * kDsGuFragBytes + uint32_t(lane) * 16u;
      const uint32_t taddr = tmem + (uint32_t(16 * jt) << 16) + kDsACol + kDsABuf * ta;
      uint4 f[kDsGuSteps];
#pragma unroll
      for (int st = 0; st < kDsGuSteps; ++st)
        f[st] = lds_128(frag + uint32_t(st) * kFragBytes);
      tc_st_mx2(taddr + 0u, f[0], f[1]);
      tc_st_mx2(taddr + 16u, f[2], f[3]);
      tc_st_mx2(taddr + 32u, f[4], f[5]);
      tc_st_mx1(taddr + 48u, f[6]);
      tc_wait_st();
    }
    if (lane < 8) {
      // SFA of tile jt's rows lane (low bytes) and lane + 8 (high bytes) from its panel (group i <
      // 4 at + 8 pair + 2 i, 4..5 at + 64 + 4 pair, 6 at + 96 + 2 pair); set qq = steps 4 qq .. 4
      // qq + 3 (step 7 zero).
      const uint32_t ps = slot_s + kDsOffPanel + uint32_t(jt) * kDsGuPanelBytes;
      const uint2 x = lds_64(ps + uint32_t(lane) * 8u);
      const uint32_t pw[4] = {x.x, x.y, lds_u32(ps + 64u + uint32_t(lane) * 4u),
                              lds_u16(ps + 96u + uint32_t(lane) * 2u)};
      const uint32_t c = uint32_t(jt >> 1), l0 = 16u * uint32_t(jt & 1) + uint32_t(lane);
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        uint32_t wl = 0u, wh = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int st = 4 * qq + i;
          if (st < kDsGuSteps) {
            const uint32_t word = pw[st / 2] >> (16 * (st & 1));
            wl |= (word & 0xffu) << (8 * i);
            wh |= ((word >> 8) & 0xffu) << (8 * i);
          }
        }
        sts_u32(sfa_stage + 512u * uint32_t(qq) + l0 * 16u + c * 4u, wl);
        sts_u32(sfa_stage + 512u * uint32_t(qq) + (l0 + 8u) * 16u + c * 4u, wh);
      }
    }
    // Generic smem stores (sfa staging) -> async proxy; TMEM stores retired; this warp's release of
    // buffer b's generic reads (fragments, panel) and its part of TMEM A / sfa staging buffer ta
    // (the issuer waits all 8).
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    tc_fence_before();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(cfree_s + 8u * b);
      mbar_arrive(ready_s + 8u * ta);
    }
    ++gs;
  }
  {
    const uint32_t gl = gs - 1u;
    mbar_wait(mdone_s + 8u * (gl % uint32_t(kDsBufs)), (gl / uint32_t(kDsBufs)) & 1u);
    tc_fence_after();
  }
  const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
  const int row = 32 * q4 + lane;
  float *part = reinterpret_cast<float *>(arena + ds_gu_part_off(g.j)) +
                size_t(g.mt * kDsGuKs) * 128u * size_t(kDsWCap);
  const int ng = (tl.w + 31) / 32; // 32-token column groups of the tile
  {
    // This split's FP32 partial [row][column] (columns < w, 32 per tcgen05.ld), then the tile's
    // split word.
    float *mine = part + size_t(g.ks) * 128u * size_t(kDsWCap) + size_t(row) * size_t(kDsWCap);
#pragma unroll 1
    for (int c = sub; c < ng; c += 2) {
      float v[32];
      tc_ld32(acc_lane + uint32_t(32 * c), v);
      tc_wait_ld();
#pragma unroll
      for (int i = 0; i < 32; i += 4)
        __stcg(reinterpret_cast<float4 *>(mine + 32 * c + i),
               make_float4(v[i], v[i + 1], v[i + 2], v[i + 3]));
    }
    tc_fence_before();
    consumer_sync();
    if (tid == 0) {
      // Every thread's partial stores precede the acq_rel arrival (the barrier above); then the
      // tile's other splits (their tickets are claimed by CTAs that never wait on this one before
      // arriving).
      atom_add_acq_rel_gpu(ds_split_word(arena, g.j, g.mt), 1u);
      while (static_cast<int32_t>(ld_relaxed_gpu(ds_split_word(arena, g.j, g.mt)) -
                                  uint32_t(kDsGuKs)) < 0)
        __nanosleep(32);
      fence_acquire_gpu();
    }
    consumer_sync();
  }
  // Epilogue units (quant group qg = 32 channels = row blocks 2 qg, 2 qg + 1; 32-token group tg),
  // unit u = 2 tg + qg, served by split u % kDsGuKs. All eight warps serve a unit: warp w takes row
  // block 2 qg + (w & 1) (lane = row) and tokens 32 tg + 8 (w >> 1) .. + 7; the splits' partials
  // summed in split order.
  float *hs = reinterpret_cast<float *>(
      smem + kDsHsOff); // [32 tokens][kDsEpiPitch]: h of the unit's 32 channels
  const int e = g.mt / (kDsGuTiles / 4), mte = g.mt % (kDsGuTiles / 4);
  // The unit's partials for this thread (row 32 rb + lane, columns 32 tg + 8 (warp >> 1) .. + 7 of
  // each split): loaded one unit ahead, so the next unit's loads are in flight during this unit's
  // activation, quant and records.
  float4 x[kDsGuKs][2];
  const auto load_unit = [&](int uu) {
    const int r = 32 * (2 * (uu & 1) + (warp & 1)) + lane, col0 = 32 * (uu >> 1) + 8 * (warp >> 1);
#pragma unroll
    for (int sp = 0; sp < kDsGuKs; ++sp)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        x[sp][i] =
            __ldcg(reinterpret_cast<const float4 *>(part + size_t(sp) * 128u * size_t(kDsWCap) +
                                                    size_t(r) * size_t(kDsWCap) + col0) +
                   i);
  };
  if (g.ks < 2 * ng)
    load_unit(g.ks);
#pragma unroll 1
  for (int u = g.ks; u < 2 * ng; u += kDsGuKs) {
    const int qg = u & 1, tg = u >> 1;
    {
      const int rb = 2 * qg + (warp & 1), t8 = 8 * (warp >> 1);
      float v[8];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float4 acc = x[0][i];
#pragma unroll
        for (int sp = 1; sp < kDsGuKs; ++sp) {
          acc.x = __fadd_rn(acc.x, x[sp][i].x);
          acc.y = __fadd_rn(acc.y, x[sp][i].y);
          acc.z = __fadd_rn(acc.z, x[sp][i].z);
          acc.w = __fadd_rn(acc.w, x[sp][i].w);
        }
        v[4 * i] = acc.x;
        v[4 * i + 1] = acc.y;
        v[4 * i + 2] = acc.z;
        v[4 * i + 3] = acc.w;
      }
      if (u + kDsGuKs < 2 * ng)
        load_unit(u + kDsGuKs);
      // Gate rows: lanes with bit 3 clear; the up row of the same channel is lane ^ 8. Channel of
      // the quant group: 16-row tile 2 (rb & 1) + (lane >> 4), channel 16 (rb & 1) + 8 (lane >> 4)
      // + (lane & 7). The pair splits the warp's 8 tokens: the gate lane evaluates tokens 0..3, the
      // up lane tokens 4..7.
      const int chl = 16 * (rb & 1) + 8 * (lane >> 4) + (lane & 7);
      const bool up_lane = (lane & 8) != 0;
      float o[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        o[i] = __shfl_xor_sync(0xffffffffu, v[i], 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gate = up_lane ? o[4 + i] : v[i], up = up_lane ? v[4 + i] : o[i];
        hs[(t8 + (up_lane ? 4 + i : i)) * kDsEpiPitch + chl] = gu_activation_i(gate, up);
      }
    }
    consumer_sync();
    // MXFP8(h) of (token kk, quant group qg): codes into the Down B rows, the scale byte in cp
    // format.
    if (tid < kDsEpiTok) {
      const int kk = tid, uu = 32 * tg + kk;
      if (uu < tl.cnt) {
        float f[32];
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          f[i] = hs[kk * kDsEpiPitch + i];
          amax = fmaxf(amax, fabsf(f[i]));
        }
        const int ex = mx_exponent_f32_value(amax);
        const float mul = mx_scale_mul(ex);
        const uint32_t mask = qmx_payload_mask(ex);
        uint32_t w8[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t p01 =
              e4m3x2_from_f32(__fmul_rn(f[4 * i], mul), __fmul_rn(f[4 * i + 1], mul));
          const uint32_t p23 =
              e4m3x2_from_f32(__fmul_rn(f[4 * i + 2], mul), __fmul_rn(f[4 * i + 3], mul));
          w8[i] = (p01 | (p23 << 16)) & mask;
        }
        const int kd =
            kRoutedF * e + 64 * mte + 32 * qg; // Down K index of the group's first channel
        const int sd = kd / kDsDnStageK, kin = kd - sd * kDsDnStageK;
        uint8_t *dst = arena + kDsHb + size_t(tl.j) * kDsHbTile +
                       (size_t(sd) * size_t(kDsWCap / 8) + size_t(uu / 8)) * kDsDnBBlk +
                       size_t(kin / 16) * 128u + size_t(uu & 7) * 16u;
        *reinterpret_cast<uint4 *>(dst) = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *reinterpret_cast<uint4 *>(dst + 128) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
        const int gk = kin / 32;
        arena[kDsSfbDn +
              ((size_t(tl.j * kDsDnStages + sd) * 2 + size_t(uu >> 7)) * 2 + size_t(gk >> 2)) *
                  512u +
              size_t(uu & 31) * 16u + size_t((uu >> 5) & 3) * 4u + size_t(gk & 3)] =
            uint8_t(mx_scale_byte(ex));
      }
    }
    // h records of the group's two 16-channel chunks (record r of chunk P: channels 3 r .. + 2, one
    // for r = 5), FP32.
    for (int task = tid; task < kDsEpiTok * 12; task += kConsumerThreads) {
      const int kk = task / 12, rec = task % 12, P = rec / 6, r = rec % 6, uu = 32 * tg + kk;
      if (uu < tl.cnt) {
        float h[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
          const int c = 3 * r + i;
          h[i] = c < 16 ? hs[kk * kDsEpiPitch + 16 * P + c] : 0.f;
        }
        routed_act_store(arena + mab::hrec_off(tl.t0 + uu, e) +
                             size_t((4 * mte + 2 * qg + P) * 6 + r) * 16,
                         h[0], h[1], h[2], epoch);
      }
    }
    consumer_sync();
  }
  // Every thread's image / record stores precede tid 0's release (the barrier above, or the split
  // barrier when this split serves no unit).
  if (tid == 0) {
    red_release_gpu_add(ds_gu_word(arena, g.j), 1u);
  }
  tc_fence_before();
}

// ---- Down unit (all consumer threads) -----------------------------------------------------------
__device__ __forceinline__ void ds_dn_unit(const Args &a, uint8_t *arena, uint32_t u, uint8_t *smem,
                                           int tid, int lane, int warp, uint32_t tmem,
                                           uint32_t &gs) {
  const int n = a.tokens;
  const DsDn d = ds_dn_of(u);
  const DsTile tl = ds_tile(n, d.j);
  const uint32_t pool = smem_u32(smem);
  const uint32_t full_s = smem_u32(gd_bar), cfree_s = full_s + kDsBarStride,
                 mdone_s = full_s + 2u * kDsBarStride;
  const uint32_t ready_s = smem_u32(gd_ready), mdt_s = smem_u32(gd_mdt);
#pragma unroll 1
  for (int sd = d.s0; sd < d.s1; ++sd) {
    const uint32_t b = gs % uint32_t(kDsBufs), ta = gs % uint32_t(kDsTa);
    const uint32_t slot_s = pool + b * kDsBufBytes;
    const uint32_t sfa_stage = smem_u32(smem + kDsSfaOff) + ta * kDsSfaStageBytes;
    mbar_wait(full_s + 8u * b, (gs / uint32_t(kDsBufs)) & 1u);
    if (gs >= uint32_t(kDsTa)) {
      // Stage gs - kDsTa's MMAs and scale copies are complete: TMEM A / SF buffer ta and sfa
      // staging ta are free.
      mbar_wait(mdt_s + 8u * ta, ((gs / uint32_t(kDsTa)) - 1u) & 1u);
      tc_fence_after();
    }
    {
      // Warp w re-lays 16-row tile w (its 5 fragments at + 2560 w) in place into the canonical
      // K-major layout: rows 0..7 at + 0, rows 8..15 at + 1280, K16 chunk c at + 128 c (LBO 128,
      // SBO 1280; K32 step k at + 256 k).
      const uint32_t base = slot_s + kDsOffA + uint32_t(warp) * kDsDnFragBytes;
      uint4 f[kDsDnSteps];
#pragma unroll
      for (int st = 0; st < kDsDnSteps; ++st)
        f[st] = lds_128(base + uint32_t(st) * kFragBytes + uint32_t(lane) * 16u);
      __syncwarp();
#pragma unroll
      for (int st = 0; st < kDsDnSteps; ++st) {
        const uint32_t o = base + 256u * uint32_t(st) + 4u * uint32_t(lane);
        sts_u32(o, f[st].x);
        sts_u32(o + kDsDnHalf, f[st].y);
        sts_u32(o + 128u, f[st].z);
        sts_u32(o + kDsDnHalf + 128u, f[st].w);
      }
    }
    if (lane < 8) {
      // SFA of tile w's rows lane / lane + 8 from its 80-B panel (group i < 4 at + 8 pair + 2 i, 4
      // at + 64 + 2 pair): set 0 = steps 0..3, set 1 = step 4.
      const uint32_t ps = slot_s + kDsOffPanel + uint32_t(warp) * kDsDnPanelBytes;
      const uint2 x = lds_64(ps + uint32_t(lane) * 8u);
      const uint32_t g4 = lds_u16(ps + 64u + uint32_t(lane) * 2u);
      const uint32_t pw[2] = {x.x, x.y};
      uint32_t wl = 0u, wh = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t word = pw[i / 2] >> (16 * (i & 1));
        wl |= (word & 0xffu) << (8 * i);
        wh |= ((word >> 8) & 0xffu) << (8 * i);
      }
      const uint32_t c = uint32_t(warp >> 1), l0 = 16u * uint32_t(warp & 1) + uint32_t(lane);
      sts_u32(sfa_stage + l0 * 16u + c * 4u, wl);
      sts_u32(sfa_stage + (l0 + 8u) * 16u + c * 4u, wh);
      sts_u32(sfa_stage + 512u + l0 * 16u + c * 4u, g4 & 0xffu);
      sts_u32(sfa_stage + 512u + (l0 + 8u) * 16u + c * 4u, (g4 >> 8) & 0xffu);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    tc_fence_before();
    __syncwarp();
    if (lane == 0) {
      mbar_arrive(cfree_s + 8u * b);
      mbar_arrive(ready_s + 8u * ta);
    }
    ++gs;
  }
  {
    const uint32_t gl = gs - 1u;
    mbar_wait(mdone_s + 8u * (gl % uint32_t(kDsBufs)), (gl / uint32_t(kDsBufs)) & 1u);
    tc_fence_after();
  }
  // The partial rows 128 pb + 32 q4 + lane of the tile's tokens into slot ksd.
  const int q4 = warp & 3, sub = warp >> 2;
  const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
  const int row = 128 * d.pb + 32 * q4 + lane;
#pragma unroll 1
  for (int c = sub; 32 * c < tl.cnt; c += 2) {
    float v[32];
    tc_ld32(acc_lane + uint32_t(32 * c), v);
    tc_wait_ld();
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int uu = 32 * c + i;
      if (uu < tl.cnt)
        __stcg(reinterpret_cast<float *>(arena + mab::partial_off(tl.t0 + uu, d.ksd)) + row, v[i]);
    }
  }
  tc_fence_before();
  consumer_sync();
  if (tid == 0) {
    red_release_gpu_add(ds_dn_word(arena, d.j), 1u);
  }
}

constexpr int kFinWinRecs = 32;              // records per warp window
constexpr int kFinWinRows = 3 * kFinWinRecs; // 96 rows
constexpr int kFinSliceWins =
    (moeb::kRsRecPerSlice + kFinWinRecs - 1) / kFinWinRecs; // 10 windows per slice
constexpr int kFinWinBatch = 5;                             // windows' loads in flight per warp
// ---- FIN (token t, owner slices o0 .. o1 - 1; all consumer threads) -----------------------------
// The expert-major kernel's FIN (fin_token) with the dense weights: m = the sum of 0.5 p over the
// kDsDnKs partial slots in slot order (each product exact), the windows' records as there.
__device__ __forceinline__ void ds_fin_task(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                            int o0, int o1, int tid) {
  const int n = a.tokens;
  if (tid == 0) {
    const int j = t / ds_tile_tokens(n);
    while (static_cast<int32_t>(ld_relaxed_gpu(ds_dn_word(arena, j)) -
                                uint32_t(kDsDnTiles * kDsDnKs)) < 0)
      __nanosleep(32);
    fence_acquire_gpu();
  }
  consumer_sync();
  const float *p = reinterpret_cast<const float *>(arena + mab::partial_off(t, 0));
  const int lane = tid & 31, warp = int(warp_uni(uint32_t(tid >> 5)));
  const int wins = int(warp_uni(uint32_t((o1 - o0) * kFinSliceWins)));
#pragma unroll 1
  for (int v0 = warp; v0 < wins; v0 += kFinWinBatch * kConsumerWarps) {
    float pv[kFinWinBatch][3][kDsDnKs];
#pragma unroll
    for (int bb = 0; bb < kFinWinBatch; ++bb) {
      const int v = v0 + bb * kConsumerWarps;
      const int o = o0 + v / kFinSliceWins, rbase = (v % kFinSliceWins) * kFinWinRows;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int r = rbase + 32 * k + lane;
        if (v < wins && r < kOwnerRows) {
          const int R = o * kOwnerRows + r;
#pragma unroll
          for (int s = 0; s < kDsDnKs; ++s)
            pv[bb][k][s] = __ldcg(p + s * kH + R);
        }
      }
    }
#pragma unroll
    for (int bb = 0; bb < kFinWinBatch; ++bb) {
      const int v = v0 + bb * kConsumerWarps;
      if (v >= wins)
        break;
      const int o = o0 + v / kFinSliceWins, win = v % kFinSliceWins, rbase = win * kFinWinRows;
      float m[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        m[k] = 0.f;
        if (rbase + 32 * k + lane < kOwnerRows) {
          float acc = __fmul_rn(pv[bb][k][0], 0.5f);
#pragma unroll
          for (int s = 1; s < kDsDnKs; ++s)
            acc = __fadd_rn(acc, __fmul_rn(pv[bb][k][s], 0.5f));
          m[k] = acc;
        }
      }
      uint32_t rv[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int q = 3 * lane + i;
        const float x0 = __shfl_sync(0xffffffffu, m[0], q & 31),
                    x1 = __shfl_sync(0xffffffffu, m[1], q & 31),
                    x2 = __shfl_sync(0xffffffffu, m[2], q & 31);
        rv[i] = __float_as_uint((q >> 5) == 0 ? x0 : ((q >> 5) == 1 ? x1 : x2));
      }
      const int rec = win * kFinWinRecs + lane;
      if (rec < moeb::kRsRecPerSlice)
        st_rec(a.peers[o] + mab::inbox1_off(epoch, a.rank, t, rec), rv[0], rv[1], rv[2], epoch);
    }
  }
  consumer_sync();
}

// ---- kernel body --------------------------------------------------------------------------------
template <bool kLast>
__device__ __forceinline__ void dense_body(const MoeArgsMx &margs, uint8_t *dyn, int chain_out) {
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = margs.peers[margs.rank];
  uint32_t epoch_in = 0u, epoch_b_in = 0u;
  uint32_t norm_pre = kNoTicket, xr_pre = 0u;
  if (tid == kConsumerThreads + 32) {
    epoch_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
    const int requests_e = m3batch::seg::ThisRange::b(m3batch::table_n_requests(margs.requests));
    epoch_b_in = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(arena + m3moe::arena::epoch_b_off(requests_e)) + cta);
  }
  if (tid == 32) {
#pragma unroll
    for (int b = 0; b < kDsBufs; ++b) {
      mbar_init(smem_u32(&gd_bar[b]), 1);
      mbar_init(smem_u32(&gd_bar[kDsBufMax + b]), uint32_t(kConsumerWarps));
      mbar_init(smem_u32(&gd_bar[2 * kDsBufMax + b]), 1);
    }
#pragma unroll
    for (int b = 0; b < kDsTa; ++b) {
      mbar_init(smem_u32(&gd_ready[b]), uint32_t(kConsumerWarps));
      mbar_init(smem_u32(&gd_mdt[b]), 1);
    }
    mbar_fence_init();
  }
  if (tid == 0) {
    const int tokens_in = m3batch::table_n_tokens(margs.requests),
              requests_in = m3batch::table_n_requests(margs.requests);
    m3batch::check_table_shape(tokens_in, requests_in);
    m3batch::seg::ThisRange::check_call(tokens_in, requests_in);
    const int tokens = m3batch::seg::ThisRange::n(tokens_in),
              requests = m3batch::seg::ThisRange::b(requests_in);
    gd_counters = m3moe::arena::counter_set_off(requests);
    norm_pre = dz_claim(arena, kCntNormTicket);
    xr_pre = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(margs.ia_arena + ia::counter_set_off(requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine));
    gd_epoch = kEpochUnpublished;
    gd_epoch_b = kEpochUnpublished;
    mbar_init(smem_u32(&gd_nin_bar[0]), 1);
    mbar_init(smem_u32(&gd_nin_bar[1]), 1);
    mbar_init(smem_u32(&gd_nin_bar[2]), 1);
    mbar_init(smem_u32(&gd_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gd_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gd_tfree_bar[0]), 1);
    mbar_init(smem_u32(&gd_tfree_bar[1]), 1);
    mbar_init(smem_u32(&gd_norm_bar), 1);
    mbar_fence_init();
    mbar_arrive_expect_tx(smem_u32(&gd_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + kNormGammaOff), margs.norm_weight, kH * 2, smem_u32(&gd_nin_bar[2]));
    dz_load_args(gd_args, margs, tokens, requests);
  }
  __syncthreads();
  const Args &args = gd_args;
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads + 32) {
      epoch_publish(&gd_epoch, epoch_in);
      epoch_publish(&gd_epoch_b, epoch_b_in);
    }
    if (tid == kConsumerThreads + 64) {
      // the release fence (as in the expert-major body): it orders this thread's observations
      // before the trigger; the next receive call's early reads of this layer's receive call's
      // words rest on that call's completion (ia_m3_abi.h "Launch order"), not on this fence
      fused_pred_wait();
      if (!last_layer) {
        fence_acq_rel_gpu();
        pdl_launch_dependents();
      }
    }
    if (warp == kConsumerWarps + 3)
      ds_producer(args, arena, smem);
    else if (warp == kConsumerWarps + 2)
      ds_issuer(smem);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  if (warp == 0)
    tc_alloc512(&gd_tmem);
  const uint32_t epoch = epoch_get(&gd_epoch), epoch_b = epoch_get(&gd_epoch_b);
  consumer_sync();
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gd_tmem);
  const uint32_t tfull_s = smem_u32(gd_tfull_bar), tfree_s = smem_u32(gd_tfree_bar);
  const int n = m3batch::seg::ThisRange::n(args.tokens);
  uint32_t k = 0;
  const auto recv = [&](uint32_t &word) {
    const uint32_t b = k & 1u;
    mbar_wait(tfull_s + 8u * b, (k >> 1) & 1u);
    word = gd_task[b].word;
  };
  const auto done_task = [&]() {
    consumer_sync();
    if (tid == 0)
      mbar_arrive(tfree_s + 8u * (k & 1u));
    ++k;
  };
  if (tid == 0)
    dz_stamp(args, cta, 0);
  delay_consumers(args.delay_ns, tid);
  ds_phase_norm(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gd_nin_bar), &gd_word,
                last_layer, norm_pre, xr_pre);
  if (tid == 0) {
#pragma unroll
    for (int i = 1; i <= 5; ++i)
      dz_stamp(args, cta, i);
  }
  // The pool covers NORM's scratch: every thread's generic accesses of it before the producer's
  // first copy.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    mbar_arrive(smem_u32(&gd_norm_bar));
  uint32_t gs = 0;
  for (;;) {
    uint32_t u;
    recv(u);
    if (u == kTaskEnd) {
      done_task();
      break;
    }
    ds_gu_unit(args, arena, epoch, u, smem, tid, lane, warp, tmem, gs);
    done_task();
  }
  if (tid == 0)
    dz_stamp(args, cta, 6);
  for (;;) {
    uint32_t u;
    recv(u);
    if (u == kTaskEnd) {
      done_task();
      break;
    }
    ds_dn_unit(args, arena, u, smem, tid, lane, warp, tmem, gs);
    done_task();
  }
  if (tid == 0)
    dz_stamp(args, cta, 7);
  // FIN (tasks = N x P, P owner ranges per token)
  {
    const int P = tail_parts(n, kWorld);
    for (;;) {
      if (tid == 0)
        gd_word = dz_claim(arena, kCntFinTicket);
      consumer_sync();
      const int task = int(gd_word);
      if (task >= n * P)
        break;
      const int t = task / P, p = task % P;
      ds_fin_task(args, arena, epoch, t, kWorld * p / P, kWorld * (p + 1) / P, tid);
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 8);
  fused_pred_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  delay_consumers(args.delay_ns, tid);
  {
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    consumer_sync();
    for (;;) {
      if (tid == 0)
        gd_word = dz_claim(arena, kCntOwnerTicket);
      consumer_sync();
      const int task = int(gd_word);
      if (task >= n * P)
        break;
      const int t = task / P, p = task % P;
      dz_owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P,
                   kDownPagesPerSlice * (p + 1) / P, smem, tid);
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 9);
  if (last_layer) {
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    consumer_sync();
    for (;;) {
      if (tid == 0)
        gd_word = dz_claim(arena, kCntTailTicket);
      consumer_sync();
      const int task = int(gd_word);
      if (task >= n * P)
        break;
      const int t = task / P, p = task % P;
      dz_tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
      consumer_sync();
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 10);
  // Exit: the last CTA of the call resets the per-call lines 0 .. kCntPerCall - 1 and the dense
  // words.
  consumer_sync();
  tc_fence_before();
  if (warp == 0) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(512)
                 : "memory");
  }
  if (tid == 0)
    gd_word = atom_add_acq_rel_gpu(dz_cnt(arena, kCntExit), 1u);
  consumer_sync();
  if ((gd_word + 1u) % uint32_t(kGrid) == 0u) {
    fence_acq_rel_gpu();
    uint32_t *lines = dz_cnt(arena, 0);
    for (int i = tid; i < kCntPerCall * int(m3moe::arena::kCounterLine / 4); i += kConsumerThreads)
      lines[i] = 0u;
    for (int i = tid; i < kDsWords; i += kConsumerThreads)
      ds_word(arena, i)[0] = 0u;
  }
}

} // namespace dense
} // namespace m3moe
