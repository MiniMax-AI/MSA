#pragma once
// Dense-FFN layer of the MoE launch slot: the MXFP8 instance for the dense form (four MXFP8 experts
// of the rank's 640-channel slices, every token on all four with route weight 0.5, no shared
// expert, router zero). Same launch, grid, arguments, arena, counter set and weight pages as the
// expert-major kernel; the work is organised as two dense GEMMs (one N tile: N <= 256 tokens in
// this segment):
//
//   NORM   one task per token (ticket kCntNormTicket; the next ticket claimed one token ahead):
//          X-ready, the attention all-gather records, residual_out, the norm factor records, the
//          MXFP8 row written once in the GU operand layout (kDsXq) and its UE8M0 scales in
//          tcgen05.cp format (kDsSfbGu), the token's route records (experts 0..3, weight 0.5) and
//          route_ids; the token's publication (release fence, NORM stamp, +1 on kCntNormDone) runs
//          on a release warp, behind the consumer barrier before which every NORM thread fenced
//          its generic global stores to the async proxy; the GU producers fence again after their
//          acquire.
//   GU     units u = (128-row tile mt of the 40 GU tiles, K split ks of 3: K stages 0..10 / 11..21
//          / 22..31 of 224): A = the eight 16-row GU tiles of the packed MXFP8 pages (gate rows
//          0..7, up rows 8..15 of eight channels each), loaded by the consumer warps into registers
//          three stages ahead and stored into TMEM (tcgen05.st), B = the N tokens' rows (bulk
//          copies), tcgen05.mma kind::mxf8f6f4.block_scale (UE8M0 per 32, FP32 accumulation in
//          TMEM). Every split stores the FP32 partial of the 32-token column groups the other
//          splits serve, meets them at the tile's split word, then serves its own groups: partials
//          summed in split order, gate / up BF16, the gated activation h (FP32, smem staging),
//          MXFP8(h) per 32 channels into the Down operand layout (kDsHb, scales kDsSfbDn), +1 on
//          the GU tile's tile word (release warp); the FP32 h records (an output for the
//          validation of the MoE numerics; no phase of this kernel reads them) are written from the
//          staging after the CTA's FIN tasks.
//   DOWN   units (128-row block pb of 56 = 7 per owner slice; part A = blocks 0..2 of every slice
//          in 3 K splits of 7 / 5 / 4 stages, part B = blocks 3..6 in 2 K splits of 12 / 4 stages,
//          tickets K-split-major; K stages of 160): A = the packed Down pages, through registers
//          into TMEM as in GU; B = the h image, each stage behind the tile words of the GU tiles
//          its channels overlap. FP32 partial rows into the compact per-token partial layout,
//          released per Down -> FIN token group on the part's group words.
//   FIN    one task per (token, part A) and per (token, part B[, owner half]) (ticket
//          kCntFinTicket): the part's partial rows bulk-copied into smem behind the group word,
//          summed in slot order with weight 0.5 each, the RS records to the owners.
//   OWNER / TAIL / exit: the expert-major kernel's tasks (fixed-tree sum, all-gather packets,
//          hidden / output / aux, TAIL on the call's last layer), one task per token; the call's
//          last CTA resets the per-call words.
//
// Pipeline (one buffer pool, kDsBufs buffers of kDsBufBytes holding a stage's B rows and SFB, one
// stage counter gs over the CTA's GU and Down stages): the producer warp claims the units from one
// ticket sequence (kCntGuTicket: the 120 GU units, then the 136 Down units), hands each one to the
// consumers on the task channel and copies its stages' B rows and SFB (bulk copies completing on
// ready[b] with tx); the consumers load each stage's A fragments and scale panels from the packed
// pages into registers (three stages ahead), store A into TMEM A buffer gs % kDsTa and the A scale
// factors into the TMEM SFA columns of buffer gs % kDsTa (tcgen05.st), then arrive on ready[gs %
// kDsTa]; the issuing warp's one lane (elected once) waits ready[b] alone (eight consumer arrivals
// plus the producer's expect_tx arrival and the stage's bytes), runs the SFB copies, the stage's
// MMAs and one commit, to mdone[b] (b = gs % kDsBufs = gs % kDsTa: kDsBufs == kDsTa; a unit's
// split tail adds one half-barrier commit, see ds_half_bar). The producer refills buffer b, and the
// consumers rewrite TMEM A / SFA buffer b, after mdone[b] of stage gs - kDsBufs.
//
// Arithmetic: this kernel is another algorithm for the dense-FFN layer than the whole-range root's
// MXFP8 expert-major path (its reference within the MoE tolerance, not bitwise): GU and Down are
// block-scaled tcgen05 GEMMs whose K splits are summed in split / slot order; the gated activation
// is the root's (gu_activation_f2 in moe_dense_prims.cuh: the exact sigmoid, RN products), bit for
// bit for equal gate / up sums.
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
constexpr int kDsNMin = m3batch::seg::ThisRange::kNMin;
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
// round robin; every split then releases +1 on its GU tile's tile word (target kDsGuKs).
static_assert(kDsGuKs > 1, "K-split GU units");

constexpr int kDsDnStageK = 160;                        // K of a Down stage = half a K320 page
constexpr int kDsDnSteps = kDsDnStageK / 32;            // 5
constexpr int kDsDnStages = 4 * kRoutedF / kDsDnStageK; // 16 (four experts x 640)
constexpr int kDsDnTiles = kDownPagesPerExpert / 2;     // 56 blocks of 128 rows
constexpr int kDsDnKs = kDsNTiles == 2 ? 1 : 2; // K splits of a Down block (= partial slots)
// Down parts (Down -> FIN overlap, every owner's ingress loaded evenly): in every owner slice,
// blocks 0 .. kDsDnLbA - 1 (rows 0 .. 383 = RS records 0 .. 127: part A) are split 3 ways in K (7 /
// 5 / 4 stages: Down stages 0..6 / 7..11 / 12..15), the slice's other blocks (part B) 2 ways (12 /
// 4 stages: 0..11 / 12..15); the Down tickets are K-split-major (ds_dn_of): part A's rows complete
// before part B's, so their FIN (3/7 of the RS records, to all eight owners) streams over NVLink
// while part B still runs. Compact partial layout per token: part A in the slot-2/3 region as [slot
// 3][slice 8][384 rows], part B in slots 0 / 1 as [slice 8][512 rows], so each FIN part copies one
// (A) or two (B) contiguous ranges.
constexpr int kDsDnLbA = 3;                        // blocks of a slice in part A
constexpr int kDsDnSliceBlocks = kOwnerRows / 128; // 7
constexpr int kDsDnKsA = 3;
constexpr int kDsDnUnitsA = kWorld * kDsDnLbA * kDsDnKsA;                     // 72
constexpr int kDsDnUnitsB = kWorld * (kDsDnSliceBlocks - kDsDnLbA) * kDsDnKs; // 64
constexpr int kDsDnUnits = kDsDnUnitsA + kDsDnUnitsB;                         // 136
constexpr int kDsFinRowsA = kDsDnLbA * 128;                                   // 384
constexpr int kDsFinRowsB = kOwnerRows - kDsFinRowsA;                         // 512
static_assert(
    kDsNTiles == 1 && kOwnerRows % 128 == 0 && kDsDnUnits <= kGrid && kDsFinRowsA % 96 == 0 &&
        kDsDnKsA * kWorld * kDsFinRowsA <= 2 * kH &&
        kWorld * kDsFinRowsB == kH - kWorld * kDsFinRowsA,
    "one N tile; part A = whole FIN windows; part A's compact rows fit the slot-2/3 region");
constexpr uint32_t kDsDnFragBytes =
    uint32_t(kDsDnSteps) * kFragBytes; // 2560: a 16-row tile's stage
constexpr uint32_t kDsDnPanelBytes = 80;
constexpr uint32_t kDsDnBBlk = 8u * uint32_t(kDsDnStageK); // 1280
static_assert(kDsGuSteps == 7 && kDsGuStages == 32 && kDsGuStagesPerPage == 8 && kDsGuTiles == 40 &&
                  kDsDnSteps == 5 && kDsDnStages == 16 && kDsDnTiles == 56 && kTopExperts == 4 &&
                  kGuPageGroups == 56 && kDownPageGroups == 10 && kDsDnKs <= kTopExperts,
              "dense geometry of the packed MXFP8 pages");
static_assert(kDsGuStages % 1 == 0 && kDsDnStages % kDsDnKs == 0, "whole stages per split");

// ---- shared memory: kDsBufs stage buffers, the sfa staging (unused), the epilogue staging -------
// A stage buffer holds the stage's B rows and SFB only: the A fragments and their scale panels go
// from the packed pages straight into the consumers' registers (three stages ahead) and from there
// into TMEM.
constexpr uint32_t kDsOffB = 0; // B rows
constexpr uint32_t kDsBBytesMax = uint32_t(kDsWCap / 8) * kDsGuBBlk;
constexpr uint32_t kDsOffSfb = kDsOffB + kDsBBytesMax; // [atom 2][set 2][512]
constexpr uint32_t kDsSfbBlk = 2u * 512u;              // one 128-token atom, two step sets
constexpr uint32_t kDsBufBytes = (kDsOffSfb + 2u * kDsSfbBlk + 127u) & ~127u;
constexpr uint32_t kDsSfaStageBytes = 2u * 512u; // [set 2][512] per TMEM buffer
constexpr int kDsEpiTok = 32;                    // epilogue group: 32 tokens x 64 channels
constexpr int kDsEpiPitch = 68;
// h staging [token 32][kDsEpiPitch] f32 with 16-B aligned rows; channel c of token t at column c ^
// ds_hs_swz(t) (the 16-channel halves swapped for tokens 8..15 / 24..31: pass 1's lanes 4 i + j
// (token 2 j (+ 1) of an eight-token block, channel i of an eight-channel block) store to 32
// distinct banks; pass 2 reads a lane's eight channels as two 16-B loads).
static_assert(kDsEpiPitch % 4 == 0, "16-B aligned staging rows");
__device__ __forceinline__ int ds_hs_swz(int t) { return 16 * ((t >> 3) & 1); }
// TMEM A / scale-factor / sfa staging ring: kDsTa stage buffers, so the consumers' preparation runs
// that many stages ahead of the MMAs' completion (the TMEM columns beside the widest accumulator
// decide the depth).
constexpr int kDsTa = kDsWCap <= 128 ? 4 : 3;
// h staging of the GU epilogue: group ig of a split (at most kDsHsBufs groups) stages its h in
// stage buffer ig of the pool, past the largest Down B rows (kDsHsPoolOff): during a GU unit's
// epilogue the pool holds no live stage (the unit's MMAs are complete and the producer issues no
// copy before the unit's task slot is freed), and the later Down stages write only their B rows
// (below kDsHsPoolOff) and SFB (at kDsOffSfb, past the staging).
constexpr uint32_t kDsHsBufBytes = uint32_t(kDsEpiTok * kDsEpiPitch) * 4u;
constexpr int kDsHsBufs = (kDsWCap / kDsEpiTok + 2) / 3;
constexpr uint32_t kDsHsPoolOff = (uint32_t(kDsWCap / 8) * 8u * 160u + 127u) & ~127u;
constexpr uint32_t kDsHsBytes = 0u;
constexpr uint32_t kDsTailBytes = uint32_t(kDsTa) * kDsSfaStageBytes + kDsHsBytes;
// The dense instance's dynamic shared memory (kDsSmemBytes, the size moeb_entry.cu sets and
// launches with) stays within kDsSmemCap.
constexpr uint32_t kDsSmemCap = 204800u;
constexpr int kDsBufsFit = int((kDsSmemCap - kDsTailBytes) / kDsBufBytes);
constexpr int kDsBufs = kDsBufsFit < kDsBufMax ? kDsBufsFit : kDsBufMax;
constexpr uint32_t kDsSfaOff = uint32_t(kDsBufs) * kDsBufBytes;
constexpr uint32_t kDsHsOff = kDsSfaOff + uint32_t(kDsTa) * kDsSfaStageBytes;
constexpr uint32_t kDsSmemBytes = kDsHsOff + kDsHsBytes;
static_assert(kDsBufs == kDsTa, "one commit per stage: mdone[b] also frees TMEM A / SFA ta = b");
static_assert(kDsBufs >= 2 && kDsSmemBytes <= kDsSmemCap,
              "at least two stage buffers beside the staging regions");
static_assert(kDsHsBufs <= kDsBufs && kDsHsBufs * 3 >= kDsWCap / kDsEpiTok &&
                  kDsHsPoolOff >= uint32_t(kDsWCap / 8) * kDsDnBBlk &&
                  kDsHsPoolOff + kDsHsBufBytes <= kDsOffSfb,
              "one h staging buffer per group of a split, inside a stage buffer between the Down B "
              "rows and SFB");
static_assert(kDsOffB % 128u == 0u && kDsOffSfb % 128u == 0u &&
                  uint32_t(kDsWCap / 8) * kDsDnBBlk <= kDsBBytesMax && kDsDnSteps * 8 <= int(56),
              "the Down stage fits the GU stage's regions (B rows, SFB; A in the TMEM A buffer)");
// NORM's scratch (x / residual / gamma rows, the reduction words) and OWNER's staging lie inside
// the pool: NORM ends before the producer's first copy (gd_norm_bar), OWNER starts after the CTA's
// last stage (its staging at offset 0).
static_assert(kNormEnd + uint32_t(kH) * 2u <= kDsSfaOff &&
                  uint32_t(kOwnerRows) * 2u + 128u <= kDsSfaOff,
              "NORM (two residual row buffers) / OWNER scratch inside the stage pool");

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
// GU split partials of N tile j ([40][ks][kDsWCap / 32][2][4][2][32][8] f32: per 32-column group,
// 16-column half, lane quarter, 16-lane half and lane, the eight values of a 16x256b.x2 fragment):
// tile 0 past the Down images in the packed-row region, tile 1 in the Down-image region; neither is
// a token-major region whose bytes past N a call must keep.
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
// GU tile words (dense words 40 .. 79, one N tile): each of tile mt's three splits adds +1
// (release) after its image / scale stores (target kDsGuKs). A Down stage sd reads the image /
// scales of the tiles whose 64-channel blocks its 160 K channels overlap (expert sd / 4, channels
// 160 (sd % 4) .. + 159): tiles ds_dn_tile_lo(sd) .. ds_dn_tile_hi(sd).
__device__ __forceinline__ uint32_t *ds_tile_word(uint8_t *arena, int mt) {
  return ds_word(arena, 40 + mt);
}
__host__ __device__ constexpr int ds_dn_tile_lo(int sd) {
  return 10 * (sd / 4) + (160 * (sd % 4)) / 64;
}
__host__ __device__ constexpr int ds_dn_tile_hi(int sd) {
  return 10 * (sd / 4) + (160 * (sd % 4) + 159) / 64;
}
static_assert(kDsNTiles == 1 && 40 + kDsGuTiles <= 128 && kDsGuTiles / 4 == 10 && kRoutedF == 640 &&
                  kDsDnStageK == 160 && ds_dn_tile_hi(kDsDnStages - 1) - ds_dn_tile_lo(0) < 64,
              "tile words beside the split words; Down stage sd covers expert sd / 4, channels 160 "
              "(sd % 4) .. + 159");
// Down -> FIN readiness per token group and Down part: group 0 = tokens 0..31 (released first, so
// FIN starts early), group 1 = tokens 32..95, group 2 = tokens 96..N - 1 (three groups at every N
// of the segment: each group costs the Down epilogue one round of writer-side proxy fences, and a
// barrier); word 160 + kDsDnGroups x part + p. Every Down unit of the part adds +1 after its
// partial stores of the group (targets kDsDnUnitsA = 72 / kDsDnUnitsB = 64).
__host__ __device__ constexpr int ds_dn_group(int t) { return t < 32 ? 0 : (t < 96 ? 1 : 2); }
constexpr int kDsDnGroups = 3;
__device__ __forceinline__ uint32_t *ds_dn_word(uint8_t *arena, int part, int p) {
  return ds_word(arena, 160 + kDsDnGroups * part + p);
}
static_assert(kDsNTiles == 1 && kDsWCap % 32 == 0 && ds_dn_group(kDsWCap - 1) < kDsDnGroups &&
                  kDsDnGroups <= 8,
              "one N tile: the group words cover its tokens (dn_acq bits)");
static_assert(kDsNTiles * kDsGuTiles <= 128 && 160 + 2 * kDsDnGroups <= kDsWords &&
                  kDsWords <= mab::kDnImgGroupsCap &&
                  int(kCntGroupDone) + kDsWords / 32 <= int(moeb::kCntShQ),
              "the dense words lie inside the group lines");

// The split tail's mbarrier (the unit's tokens 0..127 final, one tcgen05.commit per GEMM unit): the
// first "full" slot past the stage ring in the CTA's gd_bar array (slots kDsBufs .. kDsBufMax - 1
// of the full[] row are otherwise unused), count 1.
static_assert(kDsBufs < kDsBufMax, "a free gd_bar slot for the half barrier");
__device__ __forceinline__ uint32_t ds_half_bar() { return smem_u32(&gd_bar[kDsBufs]); }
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
  g.s0 = (g.ks * kDsGuStages + kDsGuKs - 1) /
         kDsGuKs; // 0, 11, 22: the last split (most partial stores) shortest
  g.s1 = ((g.ks + 1) * kDsGuStages + kDsGuKs - 1) / kDsGuKs;
  return g;
}
struct DsDn {
  int j, pb, ksd, s0, s1, part;
};
__device__ __forceinline__ DsDn ds_dn_of(uint32_t u) {
  DsDn d;
  // Part A's tickets first (its units complete first), each part K-split-major.
  d.j = 0;
  if (u < uint32_t(kDsDnUnitsA)) {
    // K-split-major, the longest split first (with its later 7 / 5 / 4 split): units 0 .. 23 are
    // split 0 (stages 0..6, over GU tiles 0 .. 17) of the 24 part-A blocks, then split 1 (stages
    // 7..11), then split 2 (stages 12..15), so the seven-stage splits go to the CTAs that start
    // Down first (the GU-less CTAs hold the first Down tickets) and the GU CTAs, which start Down
    // after their GU epilogue, take the shorter ones.
    constexpr int kPer = kDsDnUnitsA / kDsDnKsA;
    static_assert(kDsDnKsA == 3 && kDsDnStages == 16, "three part-A splits of the 16 Down stages");
    const int idx = int(u) % kPer; // slice idx / kDsDnLbA, block idx % kDsDnLbA of the slice
    d.part = 0;
    d.pb = kDsDnSliceBlocks * (idx / kDsDnLbA) + idx % kDsDnLbA;
    d.ksd = int(u) / kPer;
    static_assert(ds_dn_tile_hi(6) - ds_dn_tile_lo(0) < 32 &&
                      ds_dn_tile_hi(11) - ds_dn_tile_lo(7) < 32 &&
                      ds_dn_tile_hi(15) - ds_dn_tile_lo(12) < 32,
                  "a part-A unit's GU tiles fit the 32-lane tile poll");
    d.s0 = d.ksd == 0 ? 0 : (d.ksd == 1 ? 7 : 12);
    d.s1 = d.ksd == 0 ? 7 : (d.ksd == 1 ? 12 : kDsDnStages);
  } else {
    // K-split-major as well: the twelve-stage splits (stages 0..11) of the 32 part-B blocks first,
    // then the four-stage ones (stages 12..15, over GU tiles 30 .. 39).
    constexpr int kPer = kDsDnUnitsB / kDsDnKs;
    const int r = int(u) - kDsDnUnitsA, idx = r % kPer, nb = kDsDnSliceBlocks - kDsDnLbA;
    d.part = 1;
    d.pb = kDsDnSliceBlocks * (idx / nb) + kDsDnLbA + idx % nb;
    d.ksd = r / kPer;
    // Stages 0..11 / 12..15: the long split is claimed first and its last stage needs GU tiles 27
    // .. 29; the short one waits for tiles 30 .. 39 only. A unit spans at most 30 GU tiles (stages
    // 0..11: tiles 0 .. 29), within the producer's 32-lane tile poll and its 64-bit ready mask.
    static_assert(kDsDnKs == 2 && kDsDnStages == 16, "two part-B splits of the 16 Down stages");
    static_assert(ds_dn_tile_hi(11) - ds_dn_tile_lo(0) < 32,
                  "a part-B unit's GU tiles fit the 32-lane tile poll");
    d.s0 = d.ksd == 0 ? 0 : 12;
    d.s1 = d.ksd == 0 ? 12 : kDsDnStages;
  }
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
                                              uint32_t res_off, const float (&gamma_one)[32]) {
  float *red = reinterpret_cast<float *>(smem + kNormRedOff);
  const bool active = tid < kG;
  const int n = a.tokens;
  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  float rs = 0.f;
  uint16_t *yrow = reinterpret_cast<uint16_t *>(a.residual_out) + size_t(t) * kH;
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + kNormXOff + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + res_off + elem0 * 2);
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; j += 2)
        norm_sum_sq_quad(xw[j], xw[j + 1], rw[j], rw[j + 1], z[8 * i + 2 * j], z[8 * i + 2 * j + 1],
                         z[8 * i + 2 * j + 2], z[8 * i + 2 * j + 3], zsq[j], zsq[j + 1]);
      // residual_out (BF16(z)) right away: the stores leave before the row reduction, so they are
      // performed by the time this thread's proxy fence at the end of the token body waits for its
      // stores.
      *reinterpret_cast<uint4 *>(yrow + elem0) = make_uint4(
          pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
  }
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG);
    {
      // Every active thread forms the norm factor from the seven warp sums itself (the same
      // expression in the same order: the same bits in every thread), so no further barrier hands
      // it over; red[0..6] are rewritten only by the next token, after the barrier that ends this
      // body.
      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      rs = gemma_rs_mean(mean, kRmsNormEps);
    }
    if (tid == 0)
      publish_norm_factor(arena, t, rs, epoch);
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
  if (active) {
    // n = BF16((z x rs) x (1 + gamma)) per element (two RN products, as f32x2 pairs: the same
    // roundings), the group's amax as the max of |n| over the packed BF16 pairs (exact), then the
    // MXFP8 codes and the UE8M0 byte. The thread's four groups g = 56 i + tid / 4 share step = (tid
    // / 4) % 7 and stage s = (tid / 4) / 7 + 8 i, so the row-image and scale offsets are a
    // per-thread base plus i x a constant stride (32-bit offsets inside the arena).
    uint32_t amaxw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t am = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float n0, n1;
        asm("{ .reg .b64 vz, vr, vg;\n"
            "  mov.b64 vz, {%2, %3};\n"
            "  mov.b64 vr, {%4, %4};\n"
            "  mov.b64 vg, {%5, %6};\n"
            "  mul.rn.f32x2 vz, vz, vr;\n"
            "  mul.rn.f32x2 vz, vz, vg;\n"
            "  mov.b64 {%0, %1}, vz; }"
            : "=f"(n0), "=f"(n1)
            : "f"(z[8 * i + 2 * j]), "f"(z[8 * i + 2 * j + 1]), "f"(rs),
              "f"(gamma_one[8 * i + 2 * j]), "f"(gamma_one[8 * i + 2 * j + 1]));
        const uint32_t nw = pack_bf16x2(n0, n1);
        z[8 * i + 2 * j] = bf16_lo(nw);
        z[8 * i + 2 * j + 1] = bf16_hi(nw);
        asm("max.bf16x2 %0, %0, %1;" : "+r"(am) : "r"(nw & 0x7fff7fffu));
      }
      amaxw[i] = am;
    }
    // One N tile (kDsNTiles == 1, static_assert at the tile words): every token t < N is token u =
    // t of tile jt = 0, so the row-image / scale addressing needs no runtime division by the tile
    // width.
    static_assert(kDsNTiles == 1, "one N tile: jt = 0, u = t");
    const int jt = 0, u = t;
    const int qu = tid & 3, gq = tid >> 2, s0 = gq / kDsGuSteps, step = gq - s0 * kDsGuSteps;
    const int k16 = 2 * step + (qu >> 1); // K16 chunk of the thread's 8 elements inside its stage
    // Row image: stage s = s0 + 8 i, block t / 8: kDsXq + (s (n / 8) + t / 8) 1792 + k16 128 + (t &
    // 7) 16 + 8 (qu & 1).
    const uint32_t xq_off = uint32_t(kDsXq) +
                            (uint32_t(s0) * uint32_t(n / 8) + uint32_t(t / 8)) * kDsGuBBlk +
                            uint32_t(k16) * 128u + uint32_t(t & 7) * 16u + 8u * uint32_t(qu & 1);
    const uint32_t xq_stride = 8u * uint32_t(n / 8) * kDsGuBBlk;
    // Scale byte: kDsSfbGu + (((jt 32 + s) 2 + (u >> 7)) 2 + (step >> 2)) 512 + (u & 31) 16 + ((u
    // >> 5) & 3) 4 + (step & 3); stage + 8 per i adds 8 x 2 x 2 x 512 bytes.
    const uint32_t sf_off =
        uint32_t(kDsSfbGu) +
        (((uint32_t(jt) * uint32_t(kDsGuStages) + uint32_t(s0)) * 2u + uint32_t(u >> 7)) * 2u +
         uint32_t(step >> 2)) *
            512u +
        uint32_t(u & 31) * 16u + uint32_t((u >> 5) & 3) * 4u + uint32_t(step & 3);
    static_assert(kDsGuStages % 8 == 0 && 56 == 8 * kDsGuSteps,
                  "four groups per thread, eight stages apart");
    static_assert(kDsXq + size_t(kDsGuStages) * size_t(m3moe::kNCap / 8) * kDsGuBBlk <
                          (size_t(1) << 32) &&
                      kDsSfbGu + kDsSfbGuBytes < (size_t(1) << 32),
                  "32-bit arena offsets of the row image and its scales");
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      // amax of the group (four threads): the larger BF16 half, then the quad's max (fmaxf of exact
      // values).
      const uint32_t am = amaxw[i];
      float amax = fmaxf(bf16_lo(am), bf16_hi(am));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const int e = mx_exponent_bf16_value(amax);
      const float mul = mx_scale_mul(e);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t words[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int z0 = 8 * i + 4 * q;
        float m0, m1, m2, m3;
        asm("{ .reg .b64 va, vb, vm;\n"
            "  mov.b64 va, {%4, %5};\n"
            "  mov.b64 vb, {%6, %7};\n"
            "  mov.b64 vm, {%8, %8};\n"
            "  mul.rn.f32x2 va, va, vm;\n"
            "  mul.rn.f32x2 vb, vb, vm;\n"
            "  mov.b64 {%0, %1}, va;\n"
            "  mov.b64 {%2, %3}, vb; }"
            : "=f"(m0), "=f"(m1), "=f"(m2), "=f"(m3)
            : "f"(z[z0]), "f"(z[z0 + 1]), "f"(z[z0 + 2]), "f"(z[z0 + 3]), "f"(mul));
        const uint32_t p01 = e4m3x2_from_f32(m0, m1);
        const uint32_t p23 = e4m3x2_from_f32(m2, m3);
        words[q] = (p01 | (p23 << 16)) & mask;
      }
      *reinterpret_cast<uint2 *>(arena + xq_off + uint32_t(i) * xq_stride) =
          make_uint2(words[0], words[1]);
      if (qu == 0)
        arena[sf_off + uint32_t(i) * (8u * 2u * 2u * 512u)] = uint8_t(mx_scale_byte(e));
    }
  }
  // Every thread's stores of the token precede this barrier (the token's publication behind it).
  // Each thread first fences its generic global stores of the token (the MXFP8 row image and scales
  // the GU producers bulk-copy, residual_out, which a later layer's NORM bulk-copies, the records)
  // to the async proxy itself. The generic reads of the x / residual rows are fenced to the async
  // proxy at the top of the CTA's next NORM iteration (before the barrier that precedes the next
  // residual copy into this token's buffer) or, after the CTA's last token, before gd_norm_bar: off
  // this token's publication path.
  fence_proxy_async_global();
  consumer_sync();
}

// ---- release warps (lane 0 of warps kConsumerWarps and kConsumerWarps + 1) ----------------------
// The CTA's GPU-scope publications of per-call data run on two otherwise idle warps instead of a
// consumer thread, so no consumer warp stalls on a release fence: NORM's token publications
// (norm_publish: release fence, stamp, kCntNormDone; the generic -> async proxy fence is the
// writing threads', before the consumer barrier that precedes the post, plus the readers' proxy
// fence after their acquire), the GU tile words and the Down group words (red.release.gpu.add; the
// same writer- and reader-side proxy fences). Two release warps, so that two releases (e.g.
// consecutive Down group words) are in flight at once; the requests are independent (distinct
// tokens or words). Protocol: request k goes to release warp g = k & 1, its request kg = k >> 1 to
// ring slot r = kg % kDsRelR of that warp. Consumer tid 0 (the only poster) waits free[g][r] for
// the warp's request kg - kDsRelR (the warp read that slot), writes the slot's descriptor, then
// mbarrier.arrive (release, CTA scope) on req[g][r]; it posts only behind a consumer barrier that
// follows every consumer thread's stores the publication covers. The release warp waits req[g][r]
// (acquire, CTA scope), reads the descriptor, arrives on free[g][r] and executes the request; its
// release operations are cumulative over the consumers' stores ordered before the post. kRelEnd
// (posted once to each release warp, after the CTA's last Down unit) ends a release warp.
constexpr uint32_t kDsRelR = 4;
constexpr uint32_t kRelNorm = 1u, kRelAdd = 2u, kRelEnd = 3u;
__device__ __forceinline__ void ds_post(uint32_t &kreq, uint32_t kind, uint64_t arg) {
  const uint32_t g = kreq & 1u, kg = kreq >> 1, r = g * kDsRelR + kg % kDsRelR;
  if (kg >= kDsRelR)
    mbar_wait(smem_u32(&gd_rel_free[r]), ((kg / kDsRelR) - 1u) & 1u);
  gd_rel_desc[r].kind = kind;
  gd_rel_desc[r].arg = arg;
  mbar_arrive(smem_u32(&gd_rel_req[r]));
  ++kreq;
}
__device__ __forceinline__ void ds_post_add(uint32_t &kreq, uint32_t *word) {
  ds_post(kreq, kRelAdd, reinterpret_cast<uint64_t>(word));
}
__device__ __forceinline__ void ds_release_agent(uint8_t *arena, uint32_t g) {
  const uint32_t epoch = epoch_get(&gd_epoch);
#pragma unroll 1
  for (uint32_t k = 0;; ++k) {
    const uint32_t r = g * kDsRelR + k % kDsRelR;
    mbar_wait(smem_u32(&gd_rel_req[r]), (k / kDsRelR) & 1u);
    const uint32_t kind = *reinterpret_cast<volatile uint32_t *>(&gd_rel_desc[r].kind);
    const uint64_t arg = *reinterpret_cast<volatile uint64_t *>(&gd_rel_desc[r].arg);
    mbar_arrive(smem_u32(&gd_rel_free[r]));
    if (kind == kRelEnd)
      break;
    if (kind == kRelNorm)
      norm_publish(arena, epoch, int(arg));
    else
      red_release_gpu_add(reinterpret_cast<uint32_t *>(arg), 1u);
  }
}

// The expert-major phase_norm with the dense token body; the next token's attention records
// (registers) and residual row (the other of two smem row buffers, its own mbarrier) are issued
// before the current token's body, so their latency overlaps it.
constexpr uint32_t kNormResOff2 = kNormEnd; // the second residual row buffer
__device__ __forceinline__ void ds_phase_norm(const Args &a, uint8_t *arena, uint32_t epoch,
                                              uint32_t epoch_b, uint8_t *smem, int tid, int lane,
                                              int warp, uint32_t nin_bar_s, uint32_t *task_word,
                                              bool last_layer, uint32_t pre0, uint32_t xr0,
                                              uint32_t &kreq) {
  const int n = a.tokens;
  if (tid == 0) {
    const uint32_t *line =
        reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(a.requests) +
                                           size_t(ia::kCntXqAttnReady) * ia::kCounterLine);
    uint32_t v = xr0;
    while (static_cast<int32_t>(v - ia::x_ready_arrivals(n) * epoch_b) < 0) {
      ;
      v = ld_relaxed_gpu(line);
    }
    (void)ld_acquire_gpu(line);
    // The reader-side proxy fence between the X-ready acquire and the residual-row copies (within
    // this kernel family the rows are an earlier layer's residual_out, whose NORM writers also
    // fence them themselves).
    asm volatile("fence.proxy.async.global;" ::: "memory");
    const uint32_t t0 = pre0 != kNoTicket ? pre0 : dz_claim(arena, kCntNormTicket);
    *task_word = t0;
    if (int(t0) < n) {
      // The first token's residual row right behind the X-ready acquire (token i = 0: buffer
      // kNormResOff, mbarrier nin_bar[1]), before the CTA barrier and the gamma wait.
      mbar_arrive_expect_tx(nin_bar_s + 8, kH * 2);
      bulk_g2s_ef(smem_u32(smem + kNormResOff), a.residual_in + size_t(t0) * kH, kH * 2,
                  nin_bar_s + 8, l2_evict_first_policy());
    }
    // The producer's GU weight prefetch (bulk L2 prefetches from HBM, queued in this SM's bulk-copy
    // unit) follows the CTA's last residual-row copy, so no residual row waits behind it: here when
    // NORM is one wave (N <= kGrid: at most one token per CTA) or the CTA has no token; otherwise
    // in the loop below, once tid 0 knows the current token is the CTA's last one.
    if (n <= kGrid || int(t0) >= n)
      mbar_arrive(smem_u32(&gd_pf_bar));
  }
  consumer_sync();
  // Token i of this CTA (i = 0, 1, ...) uses residual buffer i & 1 (mbarrier nin_bar[1] /
  // nin_bar[0], phase (i >> 1) & 1); its buffer's previous reader (token i - 2's body) fenced its
  // generic reads to the async proxy and passed the barrier that ends it before token i's copy is
  // issued (during token i - 1).
  const auto issue = [&](int t, uint32_t i, uint64_t (&lo)[kNormRecPer],
                         uint64_t (&hi)[kNormRecPer]) {
    if (tid == 0) {
      const uint32_t bar = (i & 1u) ? nin_bar_s : nin_bar_s + 8;
      mbar_arrive_expect_tx(bar, kH * 2);
      // The residual row is read once per call: evict-first in L2.
      bulk_g2s_ef(smem_u32(smem + ((i & 1u) ? kNormResOff2 : kNormResOff)),
                  a.residual_in + size_t(t) * kH, kH * 2, bar, l2_evict_first_policy());
    }
    dz_norm_row_issue(a, epoch, t, tid, lo, hi);
  };
  int t = int(*task_word);
  uint64_t lo[kNormRecPer], hi[kNormRecPer];
  uint32_t i = 0;
  if (t < n)
    dz_norm_row_issue(a, epoch, t, tid, lo, hi); // its residual row was issued by tid 0 above
  // 1 + gamma of the thread's 32 elements, once per CTA (every token's body uses it), after the
  // first token's loads are in flight (the gamma copy was issued at the start of the prologue).
  mbar_wait(nin_bar_s + 16, 0);
  float gamma_one[32];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int elem0 = 8 * (tid < kG ? tid : 0) + 1792 * i;
    const uint4 gv = *reinterpret_cast<const uint4 *>(smem + kNormGammaOff + elem0 * 2);
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      gamma_one[8 * i + 2 * j] = __fadd_rn(1.f, bf16_lo(gw[j]));
      gamma_one[8 * i + 2 * j + 1] = __fadd_rn(1.f, bf16_hi(gw[j]));
    }
  }
  // tid 0: q1 = the CTA's ticket after the current token, claimed one token ahead (its atomic
  // overlaps a token body).
  uint32_t q1 = kNoTicket;
  if (tid == 0 && t < n)
    q1 = dz_claim(arena, kCntNormTicket);
  bool pf_pending = n > kGrid; // tid 0 (N > kGrid, the CTA has a token): gd_pf_bar not yet arrived
  while (t < n) {
    // q1 >= N: token t is the CTA's last one, its residual-row copy was issued (above or by the
    // previous iteration): the prefetch may go (one arrival per launch).
    if (tid == 0 && pf_pending && int(q1) >= n) {
      mbar_arrive(smem_u32(&gd_pf_bar));
      pf_pending = false;
    }
    // The previous token's generic reads of its residual buffer (rewritten by the copy issued
    // below, after the barrier that follows) and of the x row, fenced to the async proxy (no-op
    // work for the CTA's first token).
    fence_proxy_async_smem();
    dz_norm_row_finish(a, epoch, t, smem, tid, last_layer, lo, hi);
    // The next ticket through NORM's reduction scratch word 48 (ds_norm_token uses words 0..6 and
    // 32): rewritten only after the barriers of this token's body, which every thread passes after
    // reading it.
    if (tid == 0)
      reinterpret_cast<volatile uint32_t *>(smem + kNormRedOff)[48] = q1;
    consumer_sync();
    const int t_next = int(reinterpret_cast<volatile uint32_t *>(smem + kNormRedOff)[48]);
    if (tid == 0)
      q1 = t_next < n ? dz_claim(arena, kCntNormTicket) : kNoTicket;
    if (t_next < n)
      issue(t_next, i + 1u, lo, hi);
    mbar_wait((i & 1u) ? nin_bar_s : nin_bar_s + 8, (i >> 1) & 1u);
    ds_norm_token(a, arena, epoch, t, smem, tid, lane, warp, (i & 1u) ? kNormResOff2 : kNormResOff,
                  gamma_one);
    // Every thread's stores of token t precede the barrier ending ds_norm_token: tid 0 posts its
    // publication to the release warp (mbarrier arrive = release at CTA scope; the warp's fences
    // then publish them at GPU scope).
    if (tid == 0)
      ds_post(kreq, kRelNorm, uint64_t(uint32_t(t)));
    t = t_next;
    ++i;
  }
}

// ---- tcgen05 helpers ----------------------------------------------------------------------------
// One stage's issue (by the issuing warp's one elected lane): the B scale-factor copies (tcgen05.cp
// 32x128b.warpx4 from the cp-format blocks; the A scale factors are written into TMEM by the
// consumers, tcgen05.st), then the stage's MMAs. kSteps K32 steps; A in TMEM at column a_col + 8 k,
// B descriptor b_desc + 16 k; SFA at sfa + 4 (k >> 2), SFB at sfb + sstride (k >> 2), scale-factor
// id k & 3 (instruction descriptor and the addresses' top bits); acc0: the first step accumulates.
template <int kSteps>
__device__ __forceinline__ void
ds_issue(uint32_t d, uint32_t a_col, uint64_t b_desc, int npad, uint32_t sfa, uint32_t sfb,
         uint32_t sstride, uint64_t sfb_src, int atoms, bool acc0, bool copy_sfb = true) {
  // scale factors: SFB sets x atoms (SFA: already in TMEM); a token-half MMA of item 61 reads SFB
  // atom 1 at sfb + 4 (copied with the stage's half-0 MMAs, copy_sfb false)
  if (copy_sfb) {
#pragma unroll
    for (int set = 0; set < 2; ++set)
#pragma unroll
      for (int at = 0; at < 2; ++at)
        if (at < atoms)
          tc_cp_32x128b_1(sfb + sstride * uint32_t(set) + 4u * uint32_t(at),
                          sfb_src + uint64_t(32 * set + 64 * at));
  }
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    const uint32_t id = uint32_t(k & 3);
    const uint32_t idesc = idesc_mxf8(npad, id);
    const uint32_t sa = (sfa + 4u * uint32_t(k >> 2)) | (id << 30);
    const uint32_t sb = (sfb + sstride * uint32_t(k >> 2)) | (id << 30);
    const uint32_t acc = (acc0 || k > 0) ? 1u : 0u;
    tc_mma_mxf8_ta_1(d, a_col + 8u * uint32_t(k), b_desc + uint64_t(16 * k), idesc, sa, sb, acc);
  }
}

// ---- producer (warp kConsumerWarps + 3: lane 0 claims the tickets and broadcasts them, an elected
// lane arrives on the task channel, lane 16 alone waits the buffers and issues the stage copies,
// the lanes poll the Down tile words) ----
__device__ __forceinline__ void ds_producer(const Args &a, uint8_t *arena, uint8_t *smem) {
  const int n = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t pool = smem_u32(smem);
  // The stage copies complete on ready[b] (the consumers' barrier, one more arrival: the producer's
  // expect_tx), so the issuer waits one mbarrier per stage.
  const uint32_t full_s = smem_u32(gd_ready), mdone_s = smem_u32(gd_bar) + 2u * kDsBarStride;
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
  // Buffer gs % kDsBufs: the MMAs / scale copies (mdone) of stage gs - kDsBufs done (their B rows
  // and SFB are the buffer's only readers; the consumers read no stage buffer).
  const auto slot = [&](uint32_t g) {
    const uint32_t b = g % uint32_t(kDsBufs);
    if (g >= uint32_t(kDsBufs)) {
      const uint32_t ph = ((g - uint32_t(kDsBufs)) / uint32_t(kDsBufs)) & 1u;
      mbar_wait(mdone_s + 8u * b, ph);
    }
    return b;
  };
  // The CTA's first ticket is claimed at entry and, if it is a GU unit, the unit's first stages of
  // weights (every 16-row tile's fragment block and scale panel) are prefetched into L2 once NORM's
  // first (N <= kGrid, or the CTA has no token) or last (N > kGrid) residual-row copy is issued
  // (that HBM read goes first), while HBM is otherwise idle during NORM; the consumers' register
  // loads after NORM then hit L2. Four stages when NORM is one wave (N <= kGrid: at most one token
  // per CTA), two with a second wave (its residual-row reads compete with the prefetched lines).
  const int pre_stages = n <= kGrid ? 4 : 2;
  uint32_t u_first = dz_p_claim(arena, kCntGuTicket);
  mbar_wait(smem_u32(&gd_pf_bar), 0u);
  if (u_first < uint32_t(kDsGuUnits)) {
    const int ln = int(threadIdx.x & 31u);
    const DsGu g0 = ds_gu_of(u_first);
    if (ln < 8 * pre_stages) {
      const int jt = ln & 7, s = g0.s0 + (ln >> 3);
      if (s < g0.s1) {
        const int kp = s / kDsGuStagesPerPage, q = s - kp * kDsGuStagesPerPage;
        const uint8_t *page = ds_gu_page(a, g0.mt, jt, kp);
        const uint64_t pol = l2_evict_first_policy();
        prefetch_l2_ef(page + size_t(q) * kDsGuFragBytes, kDsGuFragBytes, pol);
        prefetch_l2_ef(page + kDsGuPageScaleOff + size_t(q) * kDsGuPanelBytes, kDsGuPanelBytes,
                       pol);
      }
    }
  }
  // The pool covers NORM's scratch: the consumers left NORM (generic accesses fenced to the async
  // proxy).
  mbar_wait(smem_u32(&gd_norm_bar), 0u);
  bool norm_acq = false;
  // One ticket sequence for both GEMMs (kCntGuTicket): tickets 0 .. kDsGuUnits - 1 are the GU
  // units, the next kDsDnUnits the Down units, so the claim that ends a CTA's GU units already
  // hands it its first Down unit (one atomic round trip less between a CTA's GU epilogue and its
  // Down unit). kCntDownTicket stays zero.
  uint32_t carry = kNoTicket;
  {
    // One GU ticket at a time until the held unit passed its split barrier (shared epilogue: a
    // split waiting for its tile never holds a ticket its tile needs); the next claim then overlaps
    // the unit's epilogue (gd_gu_next, one phase per GU unit). A further GU unit's copies overwrite
    // the previous unit's h staging, so they also wait until the consumers flushed it (gd_hs_free,
    // one phase per further GU unit); a Down unit's copies follow the GU unit's task slot (send)
    // and stay below kDsHsPoolOff / at kDsOffSfb.
    const uint32_t R = uint32_t(kDsGuUnits);
    for (uint32_t i = 0;; ++i) {
      if (i >= 1u)
        mbar_wait(smem_u32(&gd_gu_next), (i - 1u) & 1u);
      const uint32_t u =
          (i == 0u && u_first != kNoTicket) ? u_first : dz_p_claim(arena, kCntGuTicket);
      if (u >= R) {
        send(kTaskEnd);
        carry = u - R;
        break;
      }
      send(u);
      if (i >= 1u)
        mbar_wait(smem_u32(&gd_hs_free), (i - 1u) & 1u);
      const DsGu g = ds_gu_of(u);
      const DsTile tl = ds_tile(n, g.j);
      const uint32_t bbytes = uint32_t(tl.w / 8) * kDsGuBBlk, sfbb = ds_sfb_bytes(tl.w);
      // (No unit-wide L2 prefetch of the GU weights: the consumers' loads three stages ahead stream
      // them.) Stage s into buffer b (lane 16 alone): the expected bytes, the token rows of NORM's
      // image and their scales.
      const int ln = int(threadIdx.x & 31u);
      const auto gu_stage = [&](int s, uint32_t b) {
        const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
        mbar_arrive_expect_tx(full, bbytes + sfbb);
        l_bulk_g2s(dst + kDsOffB,
                   arena + kDsXq + (size_t(s) * size_t(n / 8) + size_t(tl.t0 / 8)) * kDsGuBBlk,
                   bbytes, full);
        l_bulk_g2s(dst + kDsOffSfb,
                   arena + kDsSfbGu + size_t(tl.j * kDsGuStages + s) * 2 * kDsSfbBlk, sfbb, full);
      };
      int s = g.s0;
      if (!norm_acq) {
        // NORM's rows of all N tokens (the copying lane 16 acquires them itself, then the generic
        // -> async proxy fence between the acquire and its copies; the NORM writers fenced their
        // stores too, before their barrier and post).
        if (ln == 16) {
          while (static_cast<int32_t>(ld_relaxed_gpu(dz_cnt(arena, kCntNormDone)) - uint32_t(n)) <
                 0)
            ;
          (void)ld_acquire_gpu(dz_cnt(arena, kCntNormDone));
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        __syncwarp();
        norm_acq = true;
      }
      // The stages' buffer waits and copies by lane 16 alone (no warp-wide step per stage); the
      // other lanes only keep gs and rejoin at the next claim (whose shuffle converges the warp).
#pragma unroll 1
      for (; s < g.s1; ++s) {
        if (ln == 16)
          gu_stage(s, slot(gs));
        ++gs;
      }
    }
  }
  {
    // Down tickets one unit ahead (task-channel depth 2): the next claim is made while the current
    // unit's last stages run, so the claim that finds no further Down unit returns before the unit
    // ends and the consumers go on to FIN without waiting for that round trip.
    const uint32_t R = uint32_t(kDsDnUnits), depth = 2u;
    for (uint32_t i = 0;; ++i) {
      if (i >= depth) {
        const uint32_t m = k - depth;
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
      }
      const uint32_t u = (i == 0u && carry != kNoTicket)
                             ? carry
                             : dz_p_claim(arena, kCntGuTicket) - uint32_t(kDsGuUnits);
      if (u >= R) {
        send(kTaskEnd);
        break;
      }
      send(u);
      const DsDn d = ds_dn_of(u);
      const DsTile tl = ds_tile(n, d.j);
      const uint32_t bbytes = uint32_t(tl.w / 8) * kDsDnBBlk, sfbb = ds_sfb_bytes(tl.w);
      // (No unit-wide L2 prefetch of the Down pages: the consumers' loads three stages ahead fetch
      // them.)
      const int ln = int(threadIdx.x & 31u);
      // Stage sd into buffer b (lane 16 alone): the expected bytes, the h image rows and scales,
      // behind the tile words of the stage's GU tiles (below). The unit's weights go straight to
      // the consumers' registers.
      const auto dn_stage = [&](int sd, uint32_t b) {
        const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
        mbar_arrive_expect_tx(full, bbytes + sfbb);
        l_bulk_g2s(dst + kDsOffB,
                   arena + kDsHb + size_t(tl.j) * kDsHbTile +
                       size_t(sd) * size_t(kDsWCap / 8) * kDsDnBBlk,
                   bbytes, full);
        l_bulk_g2s(dst + kDsOffSfb,
                   arena + kDsSfbDn + size_t(tl.j * kDsDnStages + sd) * 2 * kDsSfbBlk, sfbb, full);
      };
      // The unit's GU tiles (contiguous: lo .. hi, at most 30: part B's first split, tiles 0 .. 29;
      // static_asserts in ds_dn_of): lane l polls tile lo + l in parallel with ld.acquire.gpu loads
      // (the load that shows the tile's three releases is the lane's acquire of them), the ballot
      // collects them (warp-uniform mask); a stage waits only for its own tiles, and the syncwarp
      // orders the observers' acquires before the copying lane's proxy fence and copies (the GU
      // epilogue writers fence their stores too).
      const int tlo = ds_dn_tile_lo(d.s0), thi = ds_dn_tile_hi(d.s1 - 1);
      uint64_t ready = 0ull;
      // Tiles whose acquire precedes the copying lane's latest fence.proxy.async.global
      // (warp-uniform): a stage whose tiles are all in it needs no further fence (the earlier fence
      // lies between their acquires and this stage's copies in program order); a stage with a newly
      // acquired tile fences once more before its copies.
      uint64_t fenced = 0ull;
      const auto refresh = [&]() {
        const int mt = tlo + ln;
        bool ok = false;
        if (mt <= thi && !((ready >> mt) & 1ull))
          // The poll load is itself the acquire (it reads the value it compares: once it shows the
          // tile's three releases it synchronizes with them), so the stage's copies follow one load
          // round trip after the last release.
          ok = static_cast<int32_t>(ld_acquire_gpu(ds_tile_word(arena, mt)) - uint32_t(kDsGuKs)) >=
               0;
        ready |= uint64_t(__ballot_sync(0xffffffffu, ok)) << tlo;
      };
      refresh();
#pragma unroll 1
      for (int sd = d.s0; sd < d.s1; ++sd) {
        const uint64_t need =
            ((2ull << ds_dn_tile_hi(sd)) - 1ull) & ~((1ull << ds_dn_tile_lo(sd)) - 1ull);
        while ((ready & need) != need) {
          ;
          refresh();
        }
        __syncwarp(); // the observing lanes' acquires precede the copying lane's proxy fence and
                      // copies (the GU epilogue writers fenced their stores too, before their
                      // barrier and post)
        const bool fence_now = (fenced & need) != need; // warp-uniform
        if (fence_now)
          fenced = ready; // every tile acquired so far precedes the fence below
        if (ln == 16) {
          if (fence_now)
            asm volatile("fence.proxy.async.global;" ::: "memory");
          dn_stage(sd, slot(gs));
        }
        ++gs;
      }
    }
  }
}

// ---- MMA-issuing warp (warp kConsumerWarps + 2, the elected lane issues) ------------------------
// The issuer follows the producer's task channel itself (the same units in the same order as the
// consumers: GU units up to the first kTaskEnd, then Down units up to the second): per unit it
// waits the slot's tfull, reads the task word, arrives on the slot's tfree (count 2: the consumers'
// tid 0 at the unit's end and this warp after its read, so the producer rewrites the slot only
// behind both readers' explicit release) and derives the unit's stages from the ticket
// (ds_gu_of / ds_dn_of; the MMA N is the call's tile width). Per stage: one wait, ready[b] (the
// data and the consumers' preparation of TMEM A / SFA buffer gs % kDsTa), then the SFB copies, the
// stage's MMAs and one commit to mdone[b] (b == ta). No producer-written word is read per stage.
// Only the leader lane issues; the other lanes wait the same barriers and skip the issue
// (continue), and the warp reconverges at every unit's task-channel wait and the __syncwarp before
// its tfree arrival.
__device__ __forceinline__ void ds_issuer(const Args &a, uint8_t *arena, uint8_t *smem) {
  mbar_wait(smem_u32(&gd_norm_bar), 0u); // TMEM allocated (after the CTA's NORM) and the pool free
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gd_tmem);
  const uint32_t pool = smem_u32(smem);
  const uint32_t mdone_s = smem_u32(gd_bar) + 2u * kDsBarStride, ready_s = smem_u32(gd_ready);
  const uint32_t tfull_s = smem_u32(gd_tfull_bar), tfree_s = smem_u32(gd_tfree_bar);
  // One lane issues every tcgen05 operation of the warp (elected once; the other lanes only wait
  // the barriers).
  const bool leader = elect_one();
  const int w =
      ds_tile(m3batch::seg::ThisRange::n(a.tokens), 0).w; // one N tile: every stage's MMA N
  const int atoms = w > 128 ? 2 : 1;
  const uint32_t sstride = w > 128 ? 8u : 4u;
  uint32_t gs = 0, k = 0;
#pragma unroll 1
  // Per-call issue constants: the stage-buffer descriptors of buffer 0 (buffer b's are these plus b
  // times the buffer pitch in 16-B units: the descriptor's address field is (address >> 4) in its
  // low 14 bits and every buffer lies below 256 KB, so the addition never carries out of the
  // field), and the buffer index / phase kept incrementally instead of gs % kDsBufs and gs /
  // kDsBufs (kDsBufs == kDsTa: b == ta).
  static_assert(kDsBufs == kDsTa && (kDsBufBytes & 15u) == 0u && kDsSmemBytes + 4096u < (1u << 18),
                "descriptor bases plus buffer offsets stay inside the 14-bit address field");
  const uint64_t bd_gu0 = tc_desc(pool + kDsOffB, 128u, kDsGuBBlk),
                 bd_dn0 = tc_desc(pool + kDsOffB, 128u, kDsDnBBlk);
  const uint64_t sfbd0 = tc_desc(pool + kDsOffSfb, 0u, 128u);
  uint32_t bcur = 0, bph = 0;      // gs % kDsBufs and (gs / kDsBufs) & 1 for the next stage
  for (int ph = 0; ph < 2; ++ph) { // ph 0: GU units, ph 1: Down units
#pragma unroll 1
    for (;;) {
      const uint32_t tb = k & 1u;
      mbar_wait(tfull_s + 8u * tb, (k >> 1) & 1u);
      const uint32_t u = *reinterpret_cast<const volatile uint32_t *>(&gd_task[tb].word);
      __syncwarp(); // every lane's read of the task word precedes the arrival
      p_arrive(tfree_s + 8u * tb);
      ++k;
      if (u == kTaskEnd)
        break;
      int s0, s1;
      if (ph == 0) {
        const DsGu g = ds_gu_of(u);
        s0 = g.s0;
        s1 = g.s1;
      } else {
        const DsDn d = ds_dn_of(u);
        s0 = d.s0;
        s1 = d.s1;
      }
      // Split tail (tiles of at least 192 tokens: B >= 24): the unit's last kDsTail = kDsBufs
      // stages issue their MMAs for tokens 0..127 first (N = 128: accumulator columns 0..127, B
      // rows 0..127, SFB atom 0), then one commit to the half barrier ds_half_bar() (those columns
      // final: the consumers start the unit's epilogue on them), then the MMAs for tokens 128..w -
      // 1 of the same stages (N = w - 128: columns 128.., B rows from token block 16 on, SFB atom 1
      // at + 4) and the stages' mdone commits (their buffers and TMEM A / SFA buffers stay in use
      // until then). Every other stage is issued as one N = w MMA per K step; a unit without the
      // split commits the half barrier after its last stage. One half-barrier phase per GEMM unit
      // (the consumers wait it at unit u with parity u & 1).
      constexpr int kDsTail = kDsBufs;
      const bool split = w >= 192 && s1 - s0 > kDsTail;
#pragma unroll 1
      for (int s = s0; s < s1; ++s, ++gs) {
        const uint32_t b = bcur, par = bph; // b == ta == gs % kDsBufs, par == (gs / kDsBufs) & 1
        if (++bcur == uint32_t(kDsBufs)) {
          bcur = 0;
          bph ^= 1u;
        }
        // ready[b] completes with the eight consumer warps' arrivals (TMEM A / SFA buffer b
        // written) and the producer's expect_tx arrival plus the stage's copied bytes: one wait per
        // stage.
        mbar_wait(ready_s + 8u * b, par);
        tc_fence_after();
        const bool acc0 = s > s0;
        if (!leader)
          continue;
        const uint64_t boff =
            uint64_t(b * (kDsBufBytes >> 4)); // buffer b's offset in descriptor units
        const uint64_t sfbd = sfbd0 + boff;
        const uint32_t acol = tmem + kDsACol + kDsABuf * b, sfac = tmem + kDsSfaCol + 8u * b,
                       sfbc = tmem + kDsSfbCol + 16u * b;
        const int nw = (split && s >= s1 - kDsTail) ? 128 : w;
        if (ph == 0)
          ds_issue<kDsGuSteps>(tmem + kDsAccCol, acol, bd_gu0 + boff, nw, sfac, sfbc, sstride, sfbd,
                               atoms, acc0);
        else
          ds_issue<kDsDnSteps>(tmem + kDsAccCol, acol, bd_dn0 + boff, nw, sfac, sfbc, sstride, sfbd,
                               atoms, acc0);
        if (nw == w) {
          // One commit: mdone[b] tells the producer that buffer b and the consumers that TMEM A /
          // SFA ta = b are free (kDsBufs == kDsTa, so b == ta for every stage).
          tc_commit_1(mdone_s + 8u * b);
          if (s == s1 - 1)
            tc_commit_1(ds_half_bar());
        } else if (s == s1 - 1) {
          tc_commit_1(ds_half_bar());
          // The tail stages' second token half, oldest first: stage s1 - kDsTail + j sits in buffer
          // (b + 1 + j) % 3 (consecutive stages take consecutive buffers; kDsTail == kDsBufs == 3).
          static_assert(kDsTail == 3 && kDsBufs == 3, "three tail stages in the three buffers");
#pragma unroll 1
          for (int j = 0; j < kDsTail; ++j) {
            const uint32_t bj = (b + 1u + uint32_t(j)) % 3u;
            const uint64_t bofj = uint64_t(bj * (kDsBufBytes >> 4));
            const uint32_t acj = tmem + kDsACol + kDsABuf * bj, sfaj = tmem + kDsSfaCol + 8u * bj,
                           sfbj = tmem + kDsSfbCol + 16u * bj + 4u;
            if (ph == 0)
              ds_issue<kDsGuSteps>(tmem + kDsAccCol + 128u, acj,
                                   bd_gu0 + bofj + uint64_t(16u * kDsGuBBlk >> 4), w - 128, sfaj,
                                   sfbj, sstride, 0ull, atoms, true, false);
            else
              ds_issue<kDsDnSteps>(tmem + kDsAccCol + 128u, acj,
                                   bd_dn0 + bofj + uint64_t(16u * kDsDnBBlk >> 4), w - 128, sfaj,
                                   sfbj, sstride, 0ull, atoms, true, false);
            tc_commit_1(mdone_s + 8u * bj);
          }
        }
      }
    }
  }
  // The CTA's kCntExit arrival (requested once per CTA by consumer tid 0 after the CTA's last
  // per-call word access): the mbarrier wait is a CTA-scope acquire of every access ordered before
  // the request, the acq_rel atomic carries them to GPU scope (cumulative) and, for the call's last
  // arrival, acquires every other CTA's; its value goes back through gd_exit_old and gd_exit_done
  // (mbarrier arrive = CTA-scope release; the consumers' wait acquires it). The issuing warp has no
  // further work at that point.
  if (leader) {
    mbar_wait(smem_u32(&gd_exit_req), 0u);
    gd_exit_old = atom_add_acq_rel_gpu(dz_cnt(arena, kCntExit), 1u);
    mbar_arrive(smem_u32(&gd_exit_done));
  }
}

// h records of a GU unit, written later (after the CTA's FIN tasks, or before its next GU unit):
// the unit's epilogue leaves its groups' h staging in the pool (group jg of the split in stage
// buffer jg at kDsHsPoolOff, untouched by the Down stages -- B rows below kDsHsPoolOff, SFB at
// kDsOffSfb -- and by FIN's copies, which stay below kDsHsPoolOff).
struct DsHPend {
  int t0, cnt, ks, nig, e, mte;
};
__device__ __forceinline__ void ds_h_flush(uint8_t *arena, uint32_t epoch, uint8_t *smem, int tid,
                                           DsHPend &hp) {
  if (hp.nig > 0) {
    // Token kk = tid / 8 of each group, records q8 + 8 i (i < 3): quant group rec / 12, chunk (rec
    // % 12) / 6, record r = rec % 6 (channels 3 r .. + 2 of the 16-channel chunk; channel 15 alone
    // for r = 5), FP32.
    const int kk = tid >> 3, q8 = tid & 7;
#pragma unroll 1
    for (int jg = 0; jg < hp.nig; ++jg) {
      const int uu = 32 * (hp.ks + kDsGuKs * jg) + kk;
      if (uu < hp.cnt) {
        const float *hsj =
            reinterpret_cast<const float *>(smem + uint32_t(jg) * kDsBufBytes + kDsHsPoolOff);
        uint8_t *hr = arena + mab::hrec_off(hp.t0 + uu, hp.e);
#pragma unroll
        for (int i = 0; i < 3; ++i) {
          const int rec = q8 + 8 * i, qg = rec / 12, P = (rec % 12) / 6, r = rec % 6;
          const int ho = kk * kDsEpiPitch + ((32 * qg + 16 * P) ^ ds_hs_swz(kk)) +
                         3 * r; // within one 16-channel half
          float h0 = hsj[ho], h1 = 0.f, h2 = 0.f;
          if (r != 5) {
            h1 = hsj[ho + 1];
            h2 = hsj[ho + 2];
          }
          routed_act_store(hr + ((4 * hp.mte + 2 * qg + P) * 6 + r) * 16, h0, h1, h2, epoch);
        }
      }
    }
    hp.nig = 0;
  }
  // The staging's generic reads precede any later async-proxy copy into the pool (a later GU unit's
  // B rows).
  fence_proxy_async_smem();
  consumer_sync();
}

// ---- GU unit (all consumer threads) -------------------------------------------------------------
__device__ __forceinline__ void ds_gu_unit(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t u, uint8_t *smem, DsHPend &hp, int tid,
                                           int lane, int warp, uint32_t tmem, uint32_t &gs,
                                           uint32_t &kreq, uint32_t &nu) {
  const int n = a.tokens;
  const DsGu g = ds_gu_of(u);
  const DsTile tl = ds_tile(n, g.j);
  const uint32_t pool = smem_u32(smem);
  const uint32_t mdone_s = smem_u32(gd_bar) + 2u * kDsBarStride;
  const uint32_t ready_s = smem_u32(gd_ready), mdt_s = mdone_s; // mdone[ta]: kDsBufs == kDsTa
  const int q4 = warp & 3, sub = warp >> 2;
  const int jt =
      2 * q4 + sub; // this warp's 16-row tile: TMEM lanes 16 jt .. + 15 (its lane quarter q4)
  const uint64_t wpol = l2_evict_first_policy(); // the weight pages are read once per call
  // Stage s's A fragments of tile jt (7 K32 steps, the lane's 16 B of each: the fragment layout is
  // the register layout of tcgen05.st.16x128b) and its scale panel (all lanes, see below) from the
  // packed page into registers; loaded three stages ahead of their TMEM stores (three register sets
  // fa / fb / fc, the stage loop unrolled by 3).
  const auto load_a = [&](int s, uint4(&f)[kDsGuSteps], uint32_t (&pw)[2]) {
    const int kp = s / kDsGuStagesPerPage, q = s - kp * kDsGuStagesPerPage;
    const uint8_t *page = ds_gu_page(a, g.mt, jt, kp);
    const uint8_t *frag = page + size_t(q) * kDsGuFragBytes + size_t(lane) * 16u;
#pragma unroll
    for (int st = 0; st < kDsGuSteps; ++st)
      f[st] = ldg_nc_128_ef(frag + size_t(st) * kFragBytes, wpol);
    // Scale panel: thread t takes pair p = t & 7 (rows p / p + 8 of the tile, one byte each per
    // step) of step set t >> 4: set 0 = steps 0..3 (8 B at + 8 p), set 1 = steps 4, 5 (4 B at + 64
    // + 4 p) and 6 (2 B at + 96 + 2 p; the zero-extended u16 gives step 7's zero bytes).
    static_assert(kDsGuSteps == 7, "steps 0..6: the u16 load holds step 6 alone");
    const uint8_t *ps = page + kDsGuPageScaleOff + size_t(q) * kDsGuPanelBytes;
    if (lane < 16) {
      const uint2 x = ldg_nc_64_ef(ps + size_t(lane & 7) * 8u, wpol);
      pw[0] = x.x;
      pw[1] = x.y;
    } else {
      pw[0] = ldg_nc_32_ef(ps + 64u + size_t(lane & 7) * 4u, wpol);
      pw[1] = ldg_nc_u16_ef(ps + 96u + size_t(lane & 7) * 2u, wpol);
    }
  };
  // Thread t's SFA word: row t & 15 of tile jt (byte t >> 3 & 1 of each step's pair), steps 4 (t >>
  // 4) .. + 3.
  const uint32_t sfa_sel = (lane & 8) ? 0x7531u : 0x6420u;
  // Stage gs: TMEM A / SF buffer ta free (the MMAs of stage gs - kDsTa complete), A and SFA into
  // TMEM, then this warp's part of ready[ta] (the issuer waits all 8 and the stage's copied bytes,
  // both on ready[ta]).
  const auto stage = [&](const uint4(&f)[kDsGuSteps], const uint32_t (&pw)[2]) {
    const uint32_t ta = gs % uint32_t(kDsTa);
    // SFA: tcgen05.mma reads row R's four scale bytes of step set k / 4 from TMEM lane R, column
    // kDsSfaCol + 8 ta + 4 set + R / 32 (the layout a 32x128b.warpx4 copy produces in every lane
    // quarter); this warp's rows 16 jt .. + 15 lie in its own quarter q4 = R / 32: threads 0..15
    // write set 0, threads 16..31 set 1 (+ 4).
    const uint32_t sw = __byte_perm(pw[0], pw[1], sfa_sel);
    if (gs >= uint32_t(kDsTa)) {
      mbar_wait(mdt_s + 8u * ta, ((gs / uint32_t(kDsTa)) - 1u) & 1u);
      tc_fence_after();
    }
    {
      const uint32_t taddr = tmem + (uint32_t(16 * jt) << 16) + kDsACol + kDsABuf * ta;
      tc_st_mx2(taddr + 0u, f[0], f[1]);
      tc_st_mx2(taddr + 16u, f[2], f[3]);
      tc_st_mx2(taddr + 32u, f[4], f[5]);
      tc_st_mx1(taddr + 48u, f[6]);
      tc_st_16x32bx2_h4(tmem + (uint32_t(16 * jt) << 16) + kDsSfaCol + 8u * ta + uint32_t(q4), sw);
      tc_wait_st();
    }
    // TMEM stores retired; this warp's part of TMEM A / SF buffer ta.
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(ready_s + 8u * ta);
    ++gs;
  };
  uint4 fa[kDsGuSteps], fb[kDsGuSteps], fc[kDsGuSteps];
  uint32_t pa[2] = {0u, 0u}, pb[2] = {0u, 0u}, pc[2] = {0u, 0u};
  load_a(g.s0, fa, pa);
  if (g.s0 + 1 < g.s1)
    load_a(g.s0 + 1, fb, pb);
  if (g.s0 + 2 < g.s1)
    load_a(g.s0 + 2, fc, pc);
#pragma unroll 1
  for (int s = g.s0; s < g.s1; s += 3) {
    stage(fa, pa);
    if (s + 3 < g.s1)
      load_a(s + 3, fa, pa);
    if (s + 1 < g.s1) {
      stage(fb, pb);
      if (s + 4 < g.s1)
        load_a(s + 4, fb, pb);
    }
    if (s + 2 < g.s1) {
      stage(fc, pc);
      if (s + 5 < g.s1)
        load_a(s + 5, fc, pc);
    }
  }
  // Split tail: tokens 0..127 of the accumulator are final at the half barrier ds_half_bar() (this
  // unit's phase nu & 1); the rest at the last stage's mdone, which the exchange below waits before
  // its first group past column 127.
  mbar_wait(ds_half_bar(), nu & 1u);
  tc_fence_after();
  ++nu;
  const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
  float *part = reinterpret_cast<float *>(arena + ds_gu_part_off(g.j)) +
                size_t(g.mt * kDsGuKs) * 128u * size_t(kDsWCap);
  const int ng = (tl.w + 31) / 32; // 32-token column groups of the tile
  {
    // This split's FP32 partial of the 32-column groups the other splits serve (group c is served
    // by split c % kDsGuKs, which reads its own part from TMEM), then the tile's split word: the
    // group's two 16x256b.x4 fragments (16-lane halves lh = 0 / 1 of the warp's quarter) as one
    // 256-bit st.global.cg.v8.f32 per lane, 16-column half s and lane half:
    // [c][s][q4][lh][lane][8], the eight values the serving warp (q4, s) loads from TMEM for its
    // own part (a warp instruction writes a 1-KB run).
    float *mine =
        part + size_t(g.ks) * 128u * size_t(kDsWCap) + size_t(q4) * 512u + size_t(lane) * 8u;
    bool tail_done = false; // this thread waited the last stage's mdone (columns 128.. final)
#pragma unroll 1
    for (int c = sub; c < ng; c += 2) {
      if (c % kDsGuKs == g.ks)
        continue;
      if (c >= 4 && !tail_done) {
        const uint32_t gl = gs - 1u;
        mbar_wait(mdone_s + 8u * (gl % uint32_t(kDsBufs)), (gl / uint32_t(kDsBufs)) & 1u);
        tc_fence_after();
        tail_done = true;
      }
      float v0[16], v1[16];
      tc_ld16x256_x4(acc_lane + uint32_t(32 * c), v0);
      tc_ld16x256_x4(acc_lane + (16u << 16) + uint32_t(32 * c), v1);
      tc_wait_ld();
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        // A 16-column half past the tile's tokens (only in its last group, N mod 32 = 8 or 16) is
        // never read (its serving warp skips it too): not stored.
        if (32 * c + 16 * s >= tl.cnt)
          continue;
        asm volatile("st.global.cg.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(
                         mine + size_t(c) * 4096u + size_t(s) * 2048u),
                     "f"(v0[8 * s]), "f"(v0[8 * s + 1]), "f"(v0[8 * s + 2]), "f"(v0[8 * s + 3]),
                     "f"(v0[8 * s + 4]), "f"(v0[8 * s + 5]), "f"(v0[8 * s + 6]), "f"(v0[8 * s + 7])
                     : "memory");
        asm volatile("st.global.cg.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(
                         mine + size_t(c) * 4096u + size_t(s) * 2048u + 256u),
                     "f"(v1[8 * s]), "f"(v1[8 * s + 1]), "f"(v1[8 * s + 2]), "f"(v1[8 * s + 3]),
                     "f"(v1[8 * s + 4]), "f"(v1[8 * s + 5]), "f"(v1[8 * s + 6]), "f"(v1[8 * s + 7])
                     : "memory");
      }
    }
    if (!tail_done) {
      // Every column final before the epilogue reads its own part (a group past column 127 this
      // warp did not store).
      const uint32_t gl = gs - 1u;
      mbar_wait(mdone_s + 8u * (gl % uint32_t(kDsBufs)), (gl / uint32_t(kDsBufs)) & 1u);
      tc_fence_after();
    }
    tc_fence_before();
    consumer_sync();
    if (tid == 0) {
      // Every thread's partial stores precede the acq_rel arrival (the barrier above); then the
      // tile's other splits (their tickets are claimed by CTAs that never wait on this one before
      // arriving). The last split to arrive (old == kDsGuKs - 1) read the other splits' acq_rel
      // arrivals with its own acq_rel atomic: their partial stores are visible to it without a
      // further poll.
      const uint32_t old = atom_add_acq_rel_gpu(ds_split_word(arena, g.j, g.mt), 1u);
      // (The last arrival's acq_rel RMW is itself the acquire; the others acquire with one
      // ld.acquire after the poll.)
      if (old != uint32_t(kDsGuKs - 1)) {
        while (static_cast<int32_t>(ld_relaxed_gpu(ds_split_word(arena, g.j, g.mt)) -
                                    uint32_t(kDsGuKs)) < 0)
          ;
        (void)ld_acquire_gpu(ds_split_word(arena, g.j, g.mt));
      }
      // Every split of the tile arrived: the rest of this unit waits on no other ticket, so the
      // producer may claim the CTA's next ticket now (gd_gu_next; its latency overlaps the
      // epilogue).
      mbar_arrive(smem_u32(&gd_gu_next));
    }
    consumer_sync();
  }
  // Epilogue groups: 32-token column group tg (all 128 rows = the tile's 64 channels, quant groups
  // 0 / 1) served by split tg % kDsGuKs. Warp w takes TMEM lane quarter q4 = w & 3 and tokens 32 tg
  // + 16 (w >> 2) .. + 15: its own split's part straight from the accumulator as 16x256b fragments
  // (lane 4 i + j holds rows 32 q4 + 16 lh + i (gate) and + 8 (up) at four of the tokens), the
  // other splits' parts from their partials stored in the same fragment order
  // ([c][s][q4][lh][lane][8]); the three summed in split order p0 + p1 + p2 in FP32 (the 11 / 11 /
  // 10 K split fixes how the products are grouped).
  const int e = g.mt / (kDsGuTiles / 4), mte = g.mt % (kDsGuTiles / 4);
  const int t16 = 16 * (warp >> 2);
  float xo[kDsGuKs - 1][16]; // the other splits' parts of the next group (loaded one group ahead)
  // The thread's partial fragments of the other two splits (split sp = o < ks ? o : o + 1):
  // 16-column half sub, lane quarter q4 and lane of group 0; group tg adds tg x 4096 floats,
  // 16-lane half lh adds lh x 256.
  const float *const xbase[2] = {part + size_t(g.ks == 0 ? 1 : 0) * 128u * size_t(kDsWCap) +
                                     size_t(sub) * 2048u + size_t(q4) * 512u + size_t(lane) * 8u,
                                 part + size_t(g.ks == 2 ? 1 : 2) * 128u * size_t(kDsWCap) +
                                     size_t(sub) * 2048u + size_t(q4) * 512u + size_t(lane) * 8u};
  // The L2 discard below: lane i drops the line of split o = i >> 4, 16-lane half (i >> 3) & 1,
  // lanes 4 (i & 7) .. + 3 of the warp's fragments of each served group (group tg: + tg x 4096
  // floats).
  const float *const dbase =
      part + size_t((lane >> 4) < g.ks ? (lane >> 4) : (lane >> 4) + 1) * 128u * size_t(kDsWCap) +
      size_t(sub) * 2048u + size_t(q4) * 512u + size_t((lane >> 3) & 1) * 256u +
      size_t(lane & 7) * 32u;
  const auto load_group = [&](int tg) {
    if (32 * tg + t16 >= tl.cnt) // this warp's 16 tokens of the group are past the tile's tokens
      return;
#pragma unroll
    for (int o = 0; o < kDsGuKs - 1; ++o) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float *src = xbase[o] + size_t(tg) * 4096u + size_t(k) * 256u;
        asm volatile("ld.global.cg.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                     : "=f"(xo[o][8 * k]), "=f"(xo[o][8 * k + 1]), "=f"(xo[o][8 * k + 2]),
                       "=f"(xo[o][8 * k + 3]), "=f"(xo[o][8 * k + 4]), "=f"(xo[o][8 * k + 5]),
                       "=f"(xo[o][8 * k + 6]), "=f"(xo[o][8 * k + 7])
                     : "l"(src)
                     : "memory");
      }
    }
  };
  if (g.ks < ng)
    load_group(g.ks);
  // Per-thread constants of the MXFP8(h) pass: warp w takes quant group qg = w >> 2 of tokens kk =
  // 8 (w & 3) .. + 7 of a group, four lanes per token (lane q4 = lane & 3: channels 8 q4 .. + 7 of
  // the quant group), so a warp's 8-B code stores fill two whole 128-B core-matrix lines (8 tokens
  // x 16 B of K16 chunks kin / 16 and kin / 16 + 1).
  const int kk = 8 * (warp & 3) + (lane >> 2), qgw = warp >> 2, q4c = lane & 3;
  size_t img_off, sfb_off;
  {
    const int kd =
        kRoutedF * e + 64 * mte + 32 * qgw; // Down K index of the quant group's first channel
    const int sd = kd / kDsDnStageK, kin = kd - sd * kDsDnStageK, gk = kin / 32;
    img_off = kDsHb + size_t(tl.j) * kDsHbTile +
              (size_t(sd) * size_t(kDsWCap / 8) + size_t(kk >> 3)) * kDsDnBBlk +
              size_t(kin / 16 + (q4c >> 1)) * 128u + size_t(kk & 7) * 16u + 8u * uint32_t(q4c & 1);
    sfb_off = kDsSfbDn + (size_t(tl.j * kDsDnStages + sd) * 2 * 2 + size_t(gk >> 2)) * 512u +
              size_t(kk) * 16u + size_t(gk & 3);
  }
  // Per served group: pass 1 (the three parts summed, the gated activation into the group's
  // staging: group ig of the split in stage buffer ig of the pool; no buffer is reused within the
  // unit), one barrier, then pass 2 (MXFP8(h) of the group): the next group's partial loads (issued
  // inside pass 1) are in flight during this group's pass 2.
  int nig = 0;
#pragma unroll 1
  for (int tg = g.ks, ig = 0; tg < ng; tg += kDsGuKs, ++ig) {
    float *hs = reinterpret_cast<float *>(smem + uint32_t(ig) * kDsBufBytes + kDsHsPoolOff);
    if (32 * tg + t16 >= tl.cnt) {
      // This warp's 16 tokens of the group are past the tile's tokens (only in the last group): no
      // partial loads (load_group skipped them), sums, discards or staging; pass 2 stores no token
      // past the tile's tokens.
      if (tg + kDsGuKs < ng)
        load_group(tg + kDsGuKs);
    } else {
      // The own part as two 16x256b.x2 fragments (16-lane halves lh = 0 / 1 of the quarter: own[8
      // lh ..]); lane 4 i + j holds TMEM lanes 32 q4 + 16 lh + i (gate) and + 8 (up) at tokens t16
      // + 8 kc + 2 j, + 1 in own[8 lh + 4 kc ..] (gate, gate, up, up), the order of the other
      // splits' partial fragments.
      float own[16];
      {
        float a0[8], a1[8];
        tc_ld16x256_x2(acc_lane + uint32_t(32 * tg + t16), a0);
        tc_ld16x256_x2(acc_lane + (16u << 16) + uint32_t(32 * tg + t16), a1);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          own[i] = a0[i], own[8 + i] = a1[i];
      }
      tc_wait_ld();
      // The three parts summed in split order p0 + p1 + p2 (FP32 addition is commutative: for ks <
      // 2 the own part can lead, (own + xo0) + xo1 = (p0 + p1) + p2; for ks = 2, (xo0 + xo1) +
      // own): a CTA-uniform branch instead of per-element selects on ks; the same bits as the
      // selected form.
      static_assert(kDsGuKs == 3, "three-split sums");
      float v[16];
      if (g.ks < 2) {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          add_f32x2(v[i], v[i + 1], own[i], own[i + 1], xo[0][i], xo[0][i + 1]);
          add_f32x2(v[i], v[i + 1], v[i], v[i + 1], xo[1][i], xo[1][i + 1]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          add_f32x2(v[i], v[i + 1], xo[0][i], xo[0][i + 1], xo[1][i], xo[1][i + 1]);
          add_f32x2(v[i], v[i + 1], v[i], v[i + 1], own[i], own[i + 1]);
        }
      }
      // Every lane's sums above consumed its loads of the lines dropped below (the warp barrier
      // orders them before any lane's discard; lane i drops lines that lanes 4 (i & 7) .. + 3
      // loaded).
      __syncwarp();
      {
        // This warp was the only reader of the other splits' partial lines of group tg (its
        // fragments [tg][sub][q4]; their values are summed above): lane i drops the line of split o
        // = i >> 4, 16-lane half (i >> 3) & 1, lanes 4 (i & 7) .. + 3 (rewritten by the next call's
        // split stores).
        discard_l2_line(dbase +
                        size_t(tg) * 4096u); // [c][s][q4][lh][lane][8] lines: four lanes' fragments
      }
      if (tg + kDsGuKs < ng)
        load_group(tg + kDsGuKs);
      // Lane 4 i + j: channel 8 lh + i of the warp's 16 (quant group qg = q4 >> 1: channel 16 (q4 &
      // 1) + 8 lh + i), tokens t16 + 8 kc + 2 j, + 1: the gate and up rows of each pair are the
      // lane's own (no exchange).
      const int chb = 32 * (q4 >> 1) + 16 * (q4 & 1) + (lane >> 2);
      const int tkb = t16 + 2 * (lane & 3);
#pragma unroll
      for (int lh = 0; lh < 2; ++lh) {
#pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
          // Two tokens' activations per call (f32x2 products / sums, per element the operations of
          // the scalar expression). ds_hs_swz of tokens tkb + 8 kc (+ 1) is 16 kc (t16 is a
          // multiple of 16, 2 j + 1 < 8).
          float h0, h1;
          gu_activation_f2(v[8 * lh + 4 * kc], v[8 * lh + 4 * kc + 1], v[8 * lh + 4 * kc + 2],
                           v[8 * lh + 4 * kc + 3], h0, h1);
          const int col = (chb + 8 * lh) ^ (16 * kc);
          hs[(tkb + 8 * kc) * kDsEpiPitch + col] = h0;
          hs[(tkb + 8 * kc + 1) * kDsEpiPitch + col] = h1;
        }
      }
    }
    // One barrier orders the group's staging stores before every thread's reads (pass 2 below).
    consumer_sync();
    // Pass 2: MXFP8(h) of (token kk, quant group qgw) of the group, all eight warps: four lanes per
    // (token, quant group), lane q4c takes channels 8 q4c .. + 7 (code words w8[2 q4c], w8[2 q4c +
    // 1]); the group's amax over the four lanes (fmaxf: exact and order-free). Codes into the Down
    // B rows (K16 chunk q4c / 2, bytes 8 (q4c & 1) .. + 7: a warp's eight tokens fill two whole
    // 128-B lines), the scale byte in cp format.
    nig = ig + 1;
    {
      const int uu = 32 * tg + kk;
      float f[8];
      float amax = 0.f;
      {
        // The lane's eight channels as two 16-B loads (their 8-channel run lies inside one
        // 16-channel half, so the swizzle keeps it contiguous).
        const float *hp8 = hs + kk * kDsEpiPitch + ((32 * qgw + 8 * q4c) ^ ds_hs_swz(kk));
        const float4 x0 = *reinterpret_cast<const float4 *>(hp8),
                     x1 = *reinterpret_cast<const float4 *>(hp8 + 4);
        f[0] = x0.x;
        f[1] = x0.y;
        f[2] = x0.z;
        f[3] = x0.w;
        f[4] = x1.x;
        f[5] = x1.y;
        f[6] = x1.z;
        f[7] = x1.w;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        amax = fmaxf(amax, fabsf(f[i]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      if (uu < tl.cnt) {
        const int ex = mx_exponent_f32_value(amax);
        const float mul = mx_scale_mul(ex);
        const uint32_t mask = qmx_payload_mask(ex);
        float m[8]; // the eight RN products as four f32x2 pairs
#pragma unroll
        for (int i = 0; i < 8; i += 2)
          mul_f32x2(m[i], m[i + 1], f[i], f[i + 1], mul, mul);
        const uint32_t w0 =
            (e4m3x2_from_f32(m[0], m[1]) | (e4m3x2_from_f32(m[2], m[3]) << 16)) & mask;
        const uint32_t w1 =
            (e4m3x2_from_f32(m[4], m[5]) | (e4m3x2_from_f32(m[6], m[7]) << 16)) & mask;
        // Token uu = 32 tg + kk: image block uu / 8 = 4 tg + kk / 8 (kk / 8, kk & 7 in img_off);
        // scale atom uu >> 7, row uu & 31 = kk, column (uu >> 5) & 3.
        *reinterpret_cast<uint2 *>(arena + img_off + size_t(4 * tg) * kDsDnBBlk) =
            make_uint2(w0, w1);
        if (q4c == 0)
          arena[sfb_off + size_t(tg >> 2) * 1024u + size_t(tg & 3) * 4u] =
              uint8_t(mx_scale_byte(ex));
      }
    }
  }
  if (nig > 0) {
    // Every thread's image / scale stores of all the split's groups (and its TMEM reads) precede
    // tid 0's post of the tile word release to a release warp (this barrier); the Down units read
    // only the image and scales, by bulk copy: each thread fences its generic image / scale stores
    // to the async proxy itself before the barrier. The h records (read by no unit of the call)
    // follow.
    fence_proxy_async_global();
    tc_fence_before();
    consumer_sync();
    if (tid == 0)
      ds_post_add(kreq, ds_tile_word(arena, g.mt));
    // The h records of every group of the split (read by no unit of the call) are written later
    // from the staging (ds_h_flush: after the CTA's FIN tasks, or before its next GU unit).
    hp = DsHPend{tl.t0, tl.cnt, g.ks, nig, e, mte};
  }
  // The staging's generic accesses (inside the stage pool) precede the CTA's next async-proxy
  // copies into the pool and its next use of the staging (this barrier); a split that serves no
  // group releases here (the split barrier above ordered its partial stores). (done_task's barrier
  // right after this unit orders these fences before the CTA's next pool copies and its next use of
  // the staging.)
  fence_proxy_async_smem();
  tc_fence_before();
  if (tid == 0 && g.ks >= ng)
    ds_post_add(kreq, ds_tile_word(arena, g.mt));
  tc_fence_before();
}

// ---- Down unit (all consumer threads) -----------------------------------------------------------
__device__ __forceinline__ void ds_dn_unit(const Args &a, uint8_t *arena, uint32_t u, uint8_t *smem,
                                           int tid, int lane, int warp, uint32_t tmem, uint32_t &gs,
                                           uint32_t &kreq, uint32_t &fin_pre, uint32_t &nu) {
  const int n = a.tokens;
  const DsDn d = ds_dn_of(u);
  const DsTile tl = ds_tile(n, d.j);
  const uint32_t pool = smem_u32(smem);
  const uint32_t mdone_s = smem_u32(gd_bar) + 2u * kDsBarStride;
  const uint32_t ready_s = smem_u32(gd_ready), mdt_s = mdone_s; // mdone[ta]: kDsBufs == kDsTa
  // Warp w stages 16-row tile jt = 2 (w & 3) + (w >> 2) of the 128-row block (page jt / 4, tile jt
  // % 4 of the page): TMEM lanes 16 jt .. + 15 lie in its lane quarter w & 3. Stage sd's 5 A
  // fragments (the lane's 16 B of each) and the tile's 80-B scale panel (all lanes) from the packed
  // Down page into registers, three stages ahead (three register sets).
  const int jt = 2 * (warp & 3) + (warp >> 2);
  const uint64_t wpol = l2_evict_first_policy(); // the weight pages are read once per call
  const auto load_a = [&](int sd, uint4(&f)[kDsDnSteps], uint32_t (&pw)[2]) {
    const int p = sd % 2, i = jt >> 2, t4 = jt & 3;
    const uint8_t *page = ds_dn_page(a, d.pb, i, sd);
    const uint8_t *frag =
        page + size_t(t4) * (2u * kDsDnFragBytes) + size_t(p) * kDsDnFragBytes + size_t(lane) * 16u;
#pragma unroll
    for (int st = 0; st < kDsDnSteps; ++st)
      f[st] = ldg_nc_128_ef(frag + size_t(st) * kFragBytes, wpol);
    // Scale panel: thread t takes pair p = t & 7 of step set t >> 4: set 0 = steps 0..3 (8 B at + 8
    // pair), set 1 = step 4 (2 B at + 64 + 2 pair, zero-extended; steps 5..7 zero).
    const uint8_t *ps = page + kDsDnPageScaleOff + size_t(2 * t4 + p) * kDsDnPanelBytes;
    if (lane < 16) {
      const uint2 x = ldg_nc_64_ef(ps + size_t(lane & 7) * 8u, wpol);
      pw[0] = x.x;
      pw[1] = x.y;
    } else {
      pw[0] = ldg_nc_u16_ef(ps + 64u + size_t(lane & 7) * 2u, wpol);
      pw[1] = 0u;
    }
  };
  // Thread t's SFA word: row t & 15 of tile jt (byte t >> 3 & 1 of each step's pair), step set t >>
  // 4.
  const uint32_t sfa_sel = (lane & 8) ? 0x7531u : 0x6420u;
  const auto stage = [&](const uint4(&f)[kDsDnSteps], const uint32_t (&pw)[2]) {
    const uint32_t ta = gs % uint32_t(kDsTa);
    // SFA into TMEM lane R (rows 16 jt .. + 15, this warp's quarter), column kDsSfaCol + 8 ta + 4
    // set + R / 32.
    const uint32_t sw = __byte_perm(pw[0], pw[1], sfa_sel);
    if (gs >= uint32_t(kDsTa)) {
      // Stage gs - kDsTa's MMAs are complete: TMEM A / SF buffer ta is free.
      mbar_wait(mdt_s + 8u * ta, ((gs / uint32_t(kDsTa)) - 1u) & 1u);
      tc_fence_after();
    }
    {
      const uint32_t taddr = tmem + (uint32_t(16 * jt) << 16) + kDsACol + kDsABuf * ta;
      tc_st_mx2(taddr + 0u, f[0], f[1]);
      tc_st_mx2(taddr + 16u, f[2], f[3]);
      tc_st_mx1(taddr + 32u, f[4]);
      tc_st_16x32bx2_h4(tmem + (uint32_t(16 * jt) << 16) + kDsSfaCol + 8u * ta + uint32_t(warp & 3),
                        sw);
      tc_wait_st();
    }
    // TMEM stores retired; this warp's part of TMEM A / SF buffer ta.
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(ready_s + 8u * ta);
    ++gs;
  };
  uint4 fa[kDsDnSteps], fb[kDsDnSteps], fc[kDsDnSteps];
  uint32_t pa[2] = {0u, 0u}, pb[2] = {0u, 0u}, pc[2] = {0u, 0u};
  load_a(d.s0, fa, pa);
  if (d.s0 + 1 < d.s1)
    load_a(d.s0 + 1, fb, pb);
  if (d.s0 + 2 < d.s1)
    load_a(d.s0 + 2, fc, pc);
#pragma unroll 1
  for (int sd = d.s0; sd < d.s1; sd += 3) {
    stage(fa, pa);
    if (sd + 3 < d.s1)
      load_a(sd + 3, fa, pa);
    if (sd + 1 < d.s1) {
      stage(fb, pb);
      if (sd + 4 < d.s1)
        load_a(sd + 4, fb, pb);
    }
    if (sd + 2 < d.s1) {
      stage(fc, pc);
      if (sd + 5 < d.s1)
        load_a(sd + 5, fc, pc);
    }
  }
  // Split tail: tokens 0..127 final at the half barrier ds_half_bar() (phase nu & 1); the rest at
  // the last stage's mdone (waited below before the first column past 127 and, by every thread,
  // before the last group's barrier).
  mbar_wait(ds_half_bar(), nu & 1u);
  tc_fence_after();
  ++nu;
  bool tail_done = false;
  const auto wait_tail = [&]() {
    if (!tail_done) {
      const uint32_t gl = gs - 1u;
      mbar_wait(mdone_s + 8u * (gl % uint32_t(kDsBufs)), (gl / uint32_t(kDsBufs)) & 1u);
      tc_fence_after();
      tail_done = true;
    }
  };
  if (tid == 0) {
    // The CTA's first FIN ticket, claimed as the unit's epilogue starts (its atomic overlaps the
    // epilogue; claimed once: a CTA's later Down units keep it).
    if (fin_pre == kNoTicket)
      fin_pre = dz_claim(arena, kCntFinTicket);
  }
  // The block's partial rows (rows 32 q4 + lane of the block) of the tile's tokens into the compact
  // layout below, one Down -> FIN group at a time, each released on the part's group word: group 0
  // = tokens 0..31 (warps with sub = 0 / 1 take its columns 0..15 / 16..31), group 1 = tokens
  // 32..95 and group 2 = tokens 96..N - 1 (warps with sub = 0 / 1 take the group's 32-column blocks
  // 32 sub + 64 k past its first column).
  const int q4 = warp & 3, sub = warp >> 2;
  const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
  // Lane l holds row 32 q4 + l of the block for each of the warp's token columns: per token one 4-B
  // store per lane (a warp instruction writes the token's 32 consecutive rows: one 128-B run of its
  // compact partial row). The block's rows in the compact layout: part A in the token's slot-2/3
  // region at row (ksd x 8 + slice) x 384 + 128 lb, part B in slot ksd at row slice x 512 + 128 (lb
  // - 3).
  const int sl = d.pb / kDsDnSliceBlocks, lb = d.pb - sl * kDsDnSliceBlocks;
  const int pslot = d.part == 0 ? 2 : d.ksd;
  const int rowl = (d.part == 0 ? (d.ksd * kWorld + sl) * kDsFinRowsA + 128 * lb
                                : sl * kDsFinRowsB + 128 * (lb - kDsDnLbA)) +
                   32 * q4 + lane;
  float *const pbase = reinterpret_cast<float *>(arena + mab::partial_off(tl.t0, pslot)) + rowl;
  constexpr size_t kTokStride =
      size_t(kTopExperts) * size_t(kH); // floats between two tokens' partial rows
  static_assert(mab::partial_off(1, 0) - mab::partial_off(0, 0) == kTokStride * 4u,
                "token-linear partial rows");
  const int ngd = ds_dn_group(tl.cnt - 1) + 1;
#pragma unroll 1
  for (int p = 0; p < ngd; ++p) {
    if (p == 0) {
      float v[16];
      tc_ld16(acc_lane + uint32_t(16 * sub), v);
      tc_wait_ld();
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int uu = 16 * sub + c;
        if (uu < tl.cnt)
          __stcg(pbase + size_t(uu) * kTokStride, v[c]);
      }
    } else {
      // Group 1 = columns 32 .. 95, group 2 = columns 96 .. N - 1: this warp's 32-column blocks c0
      // = 32 (2 p - 1) + 32 sub
      // + 64 k of the group (warp-uniform; columns past the tile's tokens are never read).
      const int cend = p == 1 ? 96 : tl.cnt;
#pragma unroll 1
      for (int c0 = 32 + 64 * (p - 1) + 32 * sub; c0 < cend && c0 < tl.cnt; c0 += 64) {
        if (c0 >= 128)
          wait_tail();
        float v[32];
        tc_ld32(acc_lane + uint32_t(c0), v);
        tc_wait_ld();
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const int uu = c0 + c;
          if (uu < tl.cnt)
            __stcg(pbase + size_t(uu) * kTokStride, v[c]);
        }
      }
    }
    if (p == ngd - 1)
      wait_tail(); // every thread observed every MMA of the unit before its last barrier (the next
                   // unit reuses TMEM)
    // Every thread's partial stores of group p (and, at the last group, its TMEM reads) precede tid
    // 0's post of the part's group word release to a release warp (this barrier); FIN reads them
    // by bulk copy, so each thread first fences its generic partial stores to the async proxy
    // itself.
    fence_proxy_async_global();
    tc_fence_before();
    consumer_sync();
    if (tid == 0)
      ds_post_add(kreq, ds_dn_word(arena, d.part, p));
  }
}

constexpr int kFinWinRecs = 32;              // records per warp window
constexpr int kFinWinRows = 3 * kFinWinRecs; // 96 rows
// ---- FIN (token t, one Down part, owner slices o0 .. o0 + kOwn - 1; all consumer threads) -------
// The part's records of the token: m = sum_s 0.5 p_s over the part's K-split slots in slot order
// (each product exact). Part A = records 0 .. 127 of every slice (rows 0 .. 383) from the compact
// [slot 3][slice 8][384] rows; part B = records 128 .. 298 (rows 384 .. 895) from slots 0 / 1 as
// [slice 8][512]. kOwn = 8: all eight slices; kOwn = 4: one owner half (every part-B task, see the
// FIN ticket map in dense_body; part A always covers whole tokens). dn_acq (tid 0's state across
// the CTA's FIN tasks): bit 8 part + group set once tid 0 acquired that part's group word; a later
// task of the same part and group is ordered after that acquire by program order and the task
// barrier, so it skips the poll. The task's rows are bulk-copied (two-slice chunks, one mbarrier
// each) into stage buffer 0 of the pool (free in FIN: the CTA's last Down unit's MMAs completed
// before its epilogue, the previous FIN task's generic reads are fenced to the async proxy before
// the barrier that ends it, and the GU h staging at kDsHsPoolOff lies past the FIN rows), behind
// tid 0's acquire of the group word and its fence.proxy.async.global (the Down units' writers also
// fenced their generic partial stores to the async proxy before the barrier that precedes each
// group-word post); every warp waits its window's chunk mbarrier, then reads smem.
constexpr uint32_t kDsFinOff = 0;
static_assert(kDsFinOff + uint32_t(kDsDnKsA * kWorld * kDsFinRowsA) * 4u <= kDsHsPoolOff &&
                  kDsFinOff + uint32_t(kDsDnKs * kWorld * kDsFinRowsB) * 4u <= kDsHsPoolOff,
              "FIN's partial rows in stage buffer 0, below the GU h staging");
template <int kPart, int kOwn>
__device__ __forceinline__ void ds_fin_task(const Args &a, uint8_t *arena, uint8_t *smem,
                                            uint32_t epoch, int t, int o0, int tid,
                                            uint32_t &dn_acq, uint32_t &fin_k) {
  constexpr int kSlots = kPart == 0 ? kDsDnKsA : kDsDnKs;
  constexpr int kNR = kPart == 0 ? kDsFinRowsA : kDsFinRowsB, kR0 = kPart == 0 ? 0 : kDsFinRowsA;
  constexpr uint32_t kTarget = uint32_t(kPart == 0 ? kDsDnUnitsA : kDsDnUnitsB);
  constexpr uint32_t kSlotBytes = uint32_t(kOwn * kNR) * 4u, kBytes = uint32_t(kSlots) * kSlotBytes;
  constexpr int kRec0 = kR0 / 3,
                kNRec = kPart == 0 ? kDsFinRowsA / 3 : moeb::kRsRecPerSlice - kDsFinRowsA / 3;
  constexpr int kWinAl =
      (kNRec + 7 + kFinWinRecs - 1) / kFinWinRecs; // windows per slice (line shift up to 7)
  static_assert(kDsFinRowsA % 3 == 0 && kRec0 % 8 == 0,
                "FIN parts start on a record, 8-record aligned");
  static_assert(kSlotBytes % 128u == 0u && kBytes <= kDsBufBytes && kR0 % kFinWinRows == 0,
                "FIN part rows");
  const float *p0 =
      reinterpret_cast<const float *>(arena + mab::partial_off(t, kPart == 0 ? 2 : 0)) +
      size_t(o0) * kNR; // slices o0 .. of the compact [slice][kNR] slot layout
  // Chunk c of the task (slices o0 + 2 c, + 1 of every slot) has its own mbarrier, so the windows
  // of the first slices start while the later chunks are still in flight. fin_k holds one phase bit
  // per chunk barrier: a task waits barrier c with bit c and flips the bits of the kChunks barriers
  // it uses (each completes one phase per task that uses it), so tasks of either size may follow
  // each other in any ticket order.
  constexpr int kChunks = kOwn / 2;
  constexpr uint32_t kChunkBytes = 2u * uint32_t(kNR) * 4u;
  static_assert(kOwn % 2 == 0 && kChunks <= 4, "two-slice chunks");
  const uint32_t bar0 = smem_u32(&gd_fin_bar[0]);
  if (tid == 0) {
    const int c = ds_dn_group(t); // one N tile (t0 = 0): the token's Down -> FIN group
    const int bit = 8 * kPart + c;
    if (!((dn_acq >> bit) & 1u)) {
      while (static_cast<int32_t>(ld_relaxed_gpu(ds_dn_word(arena, kPart, c)) - kTarget) < 0)
        ;
      (void)ld_acquire_gpu(ds_dn_word(arena, kPart, c));
      dn_acq |= 1u << bit;
      // The generic -> async proxy fence between the acquire and the copies (the Down writers
      // fenced their stores too, before their barrier and post). A task whose group word this
      // thread acquired in an earlier task needs none: that acquire's fence precedes these copies
      // in program order.
      fence_proxy_async_global();
    }
    // Slot s2 of the global rows: part A at the compact [slot 3][slice 8][384] offset s2 x 8 x 384,
    // part B at s2 x kH.
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      mbar_arrive_expect_tx(bar0 + 8u * uint32_t(c), uint32_t(kSlots) * kChunkBytes);
#pragma unroll
      for (int s2 = 0; s2 < kSlots; ++s2)
        bulk_g2s(smem_u32(smem + kDsFinOff + uint32_t(s2) * kSlotBytes + uint32_t(c) * kChunkBytes),
                 p0 + size_t(s2) * (kPart == 0 ? size_t(kWorld * kNR) : size_t(kH)) +
                     size_t(2 * c) * kNR,
                 kChunkBytes, bar0 + 8u * uint32_t(c));
    }
  }
  const uint32_t phs = fin_k; // bit c: the phase of chunk barrier c (each task flips the bits of
                              // the barriers it uses)
  fin_k ^= (1u << kChunks) - 1u;
  const float *ps = reinterpret_cast<const float *>(smem + kDsFinOff);
  const int lane = tid & 31, warp = int(warp_uni(uint32_t(tid >> 5)));
  // Record windows aligned to the destination's 128-B lines: this rank's records of token t start
  // at byte offset ((epoch & 1) x kWorld + rank) x 299 x 16 of the token's 128-B-aligned RS block
  // (the same offset in every owner's arena), i.e. ksh records past a line boundary. Window j of
  // the part covers records kRec0 + 32 j - ksh .. + 31 (those inside the part), so a warp's 32 16-B
  // stores fill whole 128-B lines of the owner's inbox except at the part's edges.
  static_assert(mab::kInbox1 % 128 == 0 && mab::kInbox1Tok % 128 == 0,
                "128-B aligned RS token blocks");
  const int ksh = int(((((epoch & 1u) * uint32_t(kWorld) + uint32_t(a.rank)) *
                        uint32_t(moeb::kRsRecPerSlice) * 16u) &
                       127u) >>
                      4);
  constexpr int wins = kOwn * kWinAl;
  // Window v: slice o = v / kWinAl, window j = v % kWinAl; lane l forms record rec = kRec0 + 32 j +
  // l - ksh (if inside the part) from its three rows 3 rec .. + 2 (row 896 of the last record is
  // zero) read straight from smem, m = 0.5 x slot 0 + 0.5 x slot 1 (+ 0.5 x slot 2) in slot order
  // (each product exact).
#pragma unroll 1
  for (int v = warp; v < wins; v += kConsumerWarps) {
    const int o = v / kWinAl, j = v - o * kWinAl;
    mbar_wait(bar0 + 8u * uint32_t(o >> 1),
              (phs >> (o >> 1)) & 1u); // the window's chunk is in smem
    const int rec = kRec0 + j * kFinWinRecs + lane - ksh;
    if (rec >= kRec0 && rec < kRec0 + kNRec) {
      uint32_t rv[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int r = 3 * rec + i;
        float m = 0.f;
        if (r < kOwnerRows) {
          const int R = o * kNR + (r - kR0);
          m = __fmul_rn(ps[R], 0.5f);
#pragma unroll
          for (int s2 = 1; s2 < kSlots; ++s2)
            m = __fadd_rn(m, __fmul_rn(ps[s2 * kOwn * kNR + R], 0.5f));
        }
        rv[i] = __float_as_uint(m);
      }
      st_rec(a.peers[o0 + o] + mab::inbox1_off(epoch, a.rank, t, rec), rv[0], rv[1], rv[2], epoch);
    }
  }
  // This task is the only reader of these rows (one task per token and part): the copies above read
  // them (complete: every chunk's mbarrier phase completed), so their lines are dropped (rewritten
  // by the next call's Down epilogues before FIN reads them, behind the group words).
#pragma unroll
  for (int c = 0; c < kChunks; ++c)
    mbar_wait(bar0 + 8u * uint32_t(c), (phs >> c) & 1u);
  for (int l = tid; l < int(kBytes / 128u); l += kConsumerThreads) {
    const int s2 = l / int(kSlotBytes / 128u), j = l - s2 * int(kSlotBytes / 128u);
    discard_l2_line(reinterpret_cast<const uint8_t *>(
                        p0 + size_t(s2) * (kPart == 0 ? size_t(kWorld * kNR) : size_t(kH))) +
                    size_t(j) * 128u);
  }
  // Every thread's generic reads of the smem rows precede the next task's bulk copies into them
  // (this barrier).
  fence_proxy_async_smem();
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
      mbar_init(smem_u32(&gd_ready[b]),
                uint32_t(kConsumerWarps) + 1u); // + the producer's expect_tx arrival
    }
    mbar_fence_init();
  }
  if (tid == 0) {
    // The norm weight (a plan constant) first: its copy overlaps the request-table read and the
    // ticket claim.
    mbar_init(smem_u32(&gd_nin_bar[2]), 1);
    mbar_fence_init();
    mbar_arrive_expect_tx(smem_u32(&gd_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + kNormGammaOff), margs.norm_weight, kH * 2, smem_u32(&gd_nin_bar[2]));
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
    gd_args.tokens = tokens;
    gd_args.requests = requests;
  }
  // The CTA's other mbarriers (thread 64) and the argument copy (thread 96: every field of gd_args
  // but tokens / requests, which tid 0 writes after its request-table read) run beside tid 0's
  // request-table read and claim instead of after them; all of them precede the CTA barrier below.
  if (tid == 64) {
    mbar_init(smem_u32(&gd_nin_bar[0]), 1);
    mbar_init(smem_u32(&gd_nin_bar[1]), 1);
#pragma unroll
    for (int c = 0; c < 4; ++c)
      mbar_init(smem_u32(&gd_fin_bar[c]), 1);
    mbar_init(smem_u32(&gd_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gd_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gd_tfree_bar[0]), 2); // the consumers' tid 0 and the issuer
    mbar_init(smem_u32(&gd_tfree_bar[1]), 2);
    mbar_init(smem_u32(&gd_norm_bar), 1);
    mbar_init(smem_u32(&gd_pf_bar), 1);
    mbar_init(smem_u32(&gd_gu_next), 1);
    mbar_init(smem_u32(&gd_hs_free), 1);
    mbar_init(smem_u32(&gd_exit_req), 1);
    mbar_init(smem_u32(&gd_exit_done), 1);
    mbar_init(ds_half_bar(), 1); // split tail: the unit's tokens 0..127 final
    static_assert(kDsRelR == 4, "release ring slots");
#pragma unroll
    for (int b = 0; b < int(2 * kDsRelR); ++b) {
      mbar_init(smem_u32(&gd_rel_req[b]), 1);
      mbar_init(smem_u32(&gd_rel_free[b]), 1);
    }
    mbar_fence_init();
  }
  if (tid == 96)
    dz_load_args(gd_args, margs);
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
      ds_issuer(args, arena, smem);
    else if ((warp == kConsumerWarps || warp == kConsumerWarps + 1) && lane == 0)
      ds_release_agent(arena, uint32_t(warp - kConsumerWarps));
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  const uint32_t epoch = epoch_get(&gd_epoch), epoch_b = epoch_get(&gd_epoch_b);
  consumer_sync();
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
  // After a Down unit: the unit ends with a consumer barrier (its last group's) that follows every
  // thread's read of the task word (at recv), so tid 0 releases the slot without a further barrier.
  const auto done_unit = [&]() {
    if (tid == 0)
      mbar_arrive(tfree_s + 8u * (k & 1u));
    ++k;
  };
  if (tid == 0)
    dz_stamp(args, cta, 0);
  delay_consumers(args.delay_ns, tid);
  uint32_t kreq = 0; // tid 0: requests posted to the release warps
  ds_phase_norm(args, arena, epoch, epoch_b, smem, tid, lane, warp, smem_u32(gd_nin_bar), &gd_word,
                last_layer, norm_pre, xr_pre, kreq);
  if (tid == 0) {
#pragma unroll
    for (int i = 1; i <= 5; ++i)
      dz_stamp(args, cta, i);
  }
  // TMEM (512 columns, once per CTA lifetime) is allocated after NORM, off its critical path (NORM
  // uses no TMEM): warp 0 allocates, the barrier below hands the address to every consumer thread,
  // and gd_norm_bar to the issuing warp.
  if (warp == 0)
    tc_alloc512(&gd_tmem);
  // The pool covers NORM's scratch: every thread's generic accesses of it before the producer's
  // first copy.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gd_tmem);
  if (tid == 0)
    mbar_arrive(smem_u32(&gd_norm_bar));
  uint32_t gs = 0;
  DsHPend hpend{0, 0, 0, 0, 0, 0};
  uint32_t ngu = 0;   // GU units of this CTA so far
  uint32_t nunit = 0; // GEMM units of this CTA so far (the half barrier's parity)
  for (;;) {
    uint32_t u;
    recv(u);
    if (u == kTaskEnd) {
      done_task();
      break;
    }
    ds_h_flush(arena, epoch, smem, tid,
               hpend); // a previous GU unit's h records (rare: two GU units per CTA)
    // A further GU unit: its stage copies wait for this (every thread's staging reads precede the
    // flush's barrier).
    if (tid == 0 && ngu > 0u)
      mbar_arrive(smem_u32(&gd_hs_free));
    ++ngu;
    ds_gu_unit(args, arena, epoch, u, smem, hpend, tid, lane, warp, tmem, gs, kreq, nunit);
    done_task();
  }
  if (tid == 0)
    dz_stamp(args, cta, 6);
  // A CTA that ran a GU unit already holds NORM's completion (kCntNormDone = N): its producer's
  // copying lane acquired it before that unit's first B copies (relaxed poll + ld.acquire.gpu, then
  // __syncwarp), and every later task word the producer sends (the next GU unit or kTaskEnd,
  // received above by every consumer thread through the task channel's mbarrier: arrive = CTA-scope
  // release by the producer, wait = acquire) is ordered after that acquire, so every consumer
  // thread's later residual_out reads (OWNER / TAIL) are ordered after NORM's releases (through the
  // producer's acquire). A CTA without a GU unit acquires it itself before OWNER / TAIL (below).
  const bool nd_held = ngu > 0u;
  uint32_t fin_pre = kNoTicket; // tid 0: the CTA's first FIN ticket, claimed in its Down epilogue
  for (;;) {
    uint32_t u;
    recv(u);
    if (u == kTaskEnd) {
      done_task();
      break;
    }
    if (ngu == 0u) {
      // A CTA whose first unit is a Down unit (it held no GU unit) starts the unit's weight stream
      // once a split of the unit's first GU tile has arrived (that tile's GU MMAs are done; its
      // tile word, which the unit's first stage needs, follows the split exchange and epilogue),
      // instead of streaming Down weights against the GU weight stream. Every GU unit is held by a
      // resident CTA (this CTA's ticket is past them), so the arrival comes.
      if (tid == 0) {
        const uint32_t *w = ds_split_word(arena, 0, ds_dn_tile_lo(ds_dn_of(u).s0));
        while (ld_relaxed_gpu(w) == 0u)
          ;
      }
      consumer_sync();
      ngu = 1u; // once per CTA
    }
    ds_dn_unit(args, arena, u, smem, tid, lane, warp, tmem, gs, kreq, fin_pre, nunit);
    done_unit();
  }
  if (tid == 0) {
    ds_post(kreq, kRelEnd, 0u); // the CTA's last publication was posted: both release warps leave
    ds_post(kreq, kRelEnd, 0u);
    dz_stamp(args, cta, 7);
  }
  // FIN, OWNER and TAIL tasks cover whole tokens or owner halves of a token (N > kGrid / 2 in this
  // segment: the expert-major kernel's per-token parts are always one, so no task splits a token's
  // rows further).
  static_assert(2 * kDsNMin > kGrid, "one part per token for every N of the segment");
  // OWNER / TAIL read residual_out rows that other CTAs' NORM wrote: every CTA is ordered after
  // NORM's completion (kCntNormDone = N) before them. A CTA that ran a GU unit is through its
  // producer's acquire and the task channel (nd_held, above); a CTA without one has tid 0 load the
  // counter now (its latency overlaps FIN) and, after FIN, poll only if this value was short, then
  // one ld.acquire.gpu of the counter; the consumer barrier at OWNER's start orders every consumer
  // thread's residual_out reads after that acquire.
  uint32_t nd0 = 0u, exit_old = 0u, own_first = 0u;
  bool exit_done = false;
  if (tid == 0 && !nd_held)
    nd0 = ld_relaxed_gpu(dz_cnt(arena, kCntNormDone));
  {
    // FIN tickets (kCntFinTicket): part A (records 0 .. 127 of every slice) first -- q < na = N:
    // token q, all eight slices (whole-token part-A tasks at every N: fewer tasks, claims and task
    // barriers than owner halves) -- then part B (records 128 .. 298): two tasks per token (owner
    // halves, slices 0..3 / 4..7) at every N (n1 = 0: no whole-token part-B task). Every (token,
    // slice, part) range of records is written by exactly one task, and every partial line has one
    // reader (the task of its slice range).
    uint32_t dn_acq = 0u, fin_k = 0u;
    const int n1 = 0;
    const int na = n, nt = na + n1 + 2 * (n - n1);
    for (;;) {
      if (tid == 0) {
        gd_word = fin_pre != kNoTicket ? fin_pre : dz_claim(arena, kCntFinTicket);
        fin_pre = kNoTicket;
      }
      consumer_sync();
      const int q = int(gd_word);
      if (q >= nt) {
        // No FIN ticket left: the CTA's first OWNER ticket now (its atomic overlaps the h records
        // and the waits below).
        if (tid == 0)
          own_first = dz_claim(arena, kCntOwnerTicket);
        break;
      }
      if (q < na)
        ds_fin_task<0, kWorld>(args, arena, smem, epoch, q, 0, tid, dn_acq, fin_k);
      else
        ds_fin_task<1, kWorld / 2>(args, arena, smem, epoch, n1 + ((q - na - n1) >> 1),
                                   (kWorld / 2) * ((q - na - n1) & 1), tid, dn_acq, fin_k);
    }
  }
  ds_h_flush(arena, epoch, smem, tid, hpend); // the CTA's GU unit's h records, after its FIN tasks
  if (tid == 0)
    dz_stamp(args, cta, 8);
  fused_pred_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  delay_consumers(args.delay_ns, tid);
  if (tid == 0 && !nd_held) {
    uint32_t v = nd0;
    while (static_cast<int32_t>(v - uint32_t(n)) < 0) {
      ;
      v = ld_relaxed_gpu(dz_cnt(arena, kCntNormDone));
    }
    (void)ld_acquire_gpu(dz_cnt(arena, kCntNormDone));
  }
  {
    consumer_sync();
    // tid 0 claims the CTA's next OWNER ticket at the start of the current task (dz_owner_tok; its
    // latency overlaps the task's RS polls).
    uint32_t own_next = own_first; // tid 0: claimed when the FIN tickets ran out
    // A middle layer (no TAIL) requests its kCntExit arrival inside its last OWNER task: once the
    // claim made at that task's start found no further OWNER ticket, the CTA accesses no per-call
    // word again, and the issuing warp makes the arrival (see the exit below). Every task's first
    // reads are issued one task ahead (dz_owner_issue: by the loop for the CTA's first task, then
    // by each task for the next one).
    DzOwnPre pre;
    for (bool first = true;; first = false) {
      if (tid == 0)
        gd_word = own_next;
      consumer_sync();
      const int t = int(gd_word);
      if (t >= n)
        break;
      if (first)
        dz_owner_issue(args, arena, epoch, t, tid, pre);
      dz_owner_tok(args, arena, epoch, t, smem, tid, own_next, !last_layer, n, exit_old, exit_done,
                   pre); // the token's whole slice
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 9);
  if (last_layer) {
    consumer_sync();
    for (;;) {
      if (tid == 0)
        gd_word = dz_claim(arena, kCntTailTicket);
      consumer_sync();
      const int t = int(gd_word);
      if (t >= n)
        break;
      dz_tail_tok(args, arena, epoch, t, 0, kTailRecs, tid); // P = 1: all of the token's records
      consumer_sync();
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 10);
  // Exit: the last CTA of the call resets the per-call lines 0 .. kCntPerCall - 1 and the dense
  // words. The CTA's arrival (atom.add.acq_rel on kCntExit by the issuing warp's leader lane on tid
  // 0's mbarrier request: requested inside the CTA's last OWNER task on a middle layer -- after
  // that task's RS sums and consumer barrier, once the claim made at the task's start found no
  // further ticket -- otherwise below) follows every per-call word access of the CTA; the last
  // arrival's acq_rel RMW read every other CTA's arrival, its value returns through gd_exit_old /
  // gd_exit_done (CTA-scope release / acquire), and the barrier after tid 0's copy of it into
  // gd_word orders every thread's reset stores after it (no per-thread fence needed).
  consumer_sync();
  tc_fence_before();
  if (warp == 0) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(512)
                 : "memory");
  }
  {
    // The CTA's kCntExit arrival runs on the issuing warp: requested here unless the last OWNER
    // task requested it (middle layers); every consumer thread waits for its value (gd_exit_done:
    // the issuer's arrive is a CTA-scope release, the wait an acquire), so the barrier below orders
    // the last CTA's reset stores after its acq_rel RMW.
    if (tid == 0 && !exit_done)
      mbar_arrive(smem_u32(&gd_exit_req));
    mbar_wait(smem_u32(&gd_exit_done), 0u);
    if (tid == 0)
      gd_word = *reinterpret_cast<volatile uint32_t *>(&gd_exit_old);
  }
  consumer_sync();
  if ((gd_word + 1u) % uint32_t(kGrid) == 0u) {
    uint32_t *lines = dz_cnt(arena, 0);
    for (int i = tid; i < kCntPerCall * int(m3moe::arena::kCounterLine / 4); i += kConsumerThreads)
      lines[i] = 0u;
    for (int i = tid; i < kDsWords; i += kConsumerThreads)
      ds_word(arena, i)[0] = 0u;
  }
}

} // namespace dense
} // namespace m3moe
