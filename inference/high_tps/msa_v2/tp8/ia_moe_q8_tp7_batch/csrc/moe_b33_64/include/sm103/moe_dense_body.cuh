#pragma once
// Dense-FFN layer of the MoE launch slot: the MXFP8 instance for the dense form (four MXFP8 experts
// of the rank's 640-channel slices, every token on all four with route weight 0.5, no shared
// expert, router zero). Same launch, grid, arguments, arena, counter set and weight pages as the
// expert-major kernel; the work is organised as two dense GEMMs over two N tiles of tokens (tile 0
// = N / 2 rounded up to 16 tokens, tile 1 = the rest):
//
//   NORM   one task per token (the expert-major NORM: X-ready, the attention all-gather records,
//          residual_out, the norm factor records), the MXFP8 row written once in the GU operand
//          layout (kDsXq) and its UE8M0 scales in tcgen05.cp format (kDsSfbGu), the token's route
//          records (experts 0..3, weight 0.5) and route_ids; the publisher thread (warp 8, lane 0)
//          publishes each normed token (kCntNormDone, the tile-0 NORM word).
//   GU     units (N tile j, 128-row tile mt of the 40 GU tiles, K split ks of 3 with fixed
//          per-N-tile K ranges in stages of 224: tile 0 8 / 8 / 16, tile 1 6 / 13 / 13): A = the
//          eight 16-row GU tiles of the packed MXFP8 pages (gate rows 0..7, up rows 8..15 of eight
//          channels each) loaded by the consumer warps global -> registers (three register sets,
//          three stages ahead) -> TMEM (tcgen05.st), B = the tile's tokens (N <= 256 columns)
//          through the GU smem ring, tcgen05.mma kind::mxf8f6f4.block_scale (UE8M0 per 32, FP32
//          accumulation in TMEM). Each split takes its arrival rank on the tile's split word; the
//          first two store their FP32 partials, release them on the tile's data word and leave; the
//          last one acquires them and runs the whole tile's epilogue: partials summed in split
//          order (its own from TMEM), gate / up BF16, the gated activation h (FP32), MXFP8(h) per
//          32 channels straight into the Down operand layout (kDsHb, scales kDsSfbDn), +1 on its
//          expert word (ds_hx_word: the N tile's h image of the tile's expert e = mt / 10), then
//          the FP32 h records (an output for the validation of the MoE numerics; no phase of this
//          kernel reads them).
//   DOWN   K-complete units (N tile j, 128-row block pb of 56): A = the packed Down pages of the
//          four experts loaded global -> registers (four register sets, four stages ahead) -> TMEM
//          (tcgen05.st; the Down TMEM ring of kDnTa buffers), K stages of 160 (half a page), B =
//          the h image through the Down smem ring (each expert's four stages behind its expert word
//          at kDsHxTarget = its 10 GU tiles; the unit's first four weight stages are loaded while
//          the producer waits for the first expert word). N tile 0: m = RN(0.5 x block) staged in
//          smem and the RS records of every tile-0 token written straight to the owner (the
//          records that take rows of two blocks through the boundary words). N tile 1: FP32 block
//          rows into partial slot 0, +1 on the slice word of the block's owner slice.
//   FIN    N tile 1 only: one task per (token, half of the owner slices); each warp reads a slice's
//          rows behind that slice's word (its 7 blocks): m = 0.5 x the slot-0 rows, the RS
//          records to the owners in 128-B line-aligned 32-record warp windows.
//   OWNER  per token (N tile 1's tokens first): the eight ranks' records summed in the fixed tree,
//          BF16, the all-gather packets (header-generation rule), the own slice's hidden / output /
//          aux rows.
//   TAIL   (the call's last layer) per token (tile 1 first): the other owners' packets into hidden
//          / output / aux; its tasks come from OWNER's ticket sequence, interleaved with the OWNER
//          tasks after the first kGrid of them.
//   exit   each CTA's producer warp arrives on kCntExit once the CTA's FIN and its publisher
//          are done; the CTA whose arrival completes the call's kGrid arrivals (the last to leave
//          FIN) resets the per-call counter lines except kCntOwnerTicket's, and the dense words;
//          kCntOwnerTicket is reset by the CTA whose failing OWNER / TAIL claim takes the call's
//          last value of that counter.
//
// Arithmetic (the whole-range root's MXFP8 expert-major path, csrc/moe, is the tolerance reference
// of this kernel, not a bitwise one): the gated activation is the root's (gu_activation_x2p,
// moe_dense_prims.cuh: BF16 gate / up, the clamps, the exact sigmoid 1 / (1 + exp(-1.702 g)), RN
// products), bit for bit for equal gate / up sums; a GU tile's three K-split partials are summed
// in split order and a Down block accumulates its whole K in one TMEM chain, so the gate / up sums
// and the Down rows agree with the root within the MoE tolerance.
//
// Pipeline: one smem pool holds either the GU ring (kDsBufs = 3 buffers of kDsBufBytes: a stage's B
// rows and SFB) or, after the CTA's last GU stage, the Down ring (kDnBufs = 4 buffers of
// kDnBufBytes); one TMEM A / sfa staging counter gs runs over the CTA's GU and Down stages. The
// producer warp claims the units (one ticket counter, kCntGuTicket: GU units first, then Down
// units), hands each one to the consumers on the task channel and copies its stages' B rows and SFB
// (bulk copies, full[b] with tx); the consumers stage A (tcgen05.st) and the A scale factors (sfa
// staging gs % kDsTa, generic stores + fence.proxy.async.shared::cta) and arrive on ready[gs %
// kDsTa]; the issuing warp's elected lane runs the scale-factor copies (tcgen05.cp), the stage's
// MMAs and its one commit (mdone[b]). A stage's ring buffer and its TMEM A / sfa buffer share the
// index (GU: kDsBufs == kDsTa; the Down stages have their own TMEM ring of kDnTa == kDnBufs
// buffers), so only the async proxy reads a ring buffer and the producer refills buffer b after
// mdone[b] of the stage kDsBufs (GU) / kDnBufs (Down) earlier, and the consumers rewrite the TMEM A
// / sfa staging buffer of the same index after that same mdone.
#include "moe_dense_prims.cuh"

namespace m3moe {
namespace dense {

namespace mab = m3moe::moeb::arena;
using moeb::kCntNormTicket;

using moeb::kCntNormDone;

using moeb::kCntGuTicket;

using moeb::kCntFinTicket;
using moeb::kCntOwnerTicket;
using moeb::kCntPerCall;

using moeb::kCntExit;
using moeb::kCntGroupDone;

// ---- geometry -----------------------------------------------------------------------------------
constexpr int kDsNMax = m3batch::seg::ThisRange::kNMax;
constexpr int kDsNTiles = kDsNMax > 256 ? 2 : 1; // N tiles (each at most 256 tokens)
__host__ __device__ constexpr int ds_round(int x, int m) { return (x + m - 1) / m * m; }
// Tokens of N tile 0: N in one tile, or N / 2 rounded up to 16, so tile 0 is exactly its MMA width
// (no padding rows: its GU units copy only tile 0's B rows, which the tile-0 NORM word covers);
// tile 1 holds the rest.
__host__ __device__ constexpr int ds_tile_tokens(int n) {
  return kDsNTiles == 1 ? n : ds_round((n + kDsNTiles - 1) / kDsNTiles, 16);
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
// Last-arriver epilogue: a split takes its arrival rank on the tile's split word; the first kDsGuKs
// - 1 splits store their FP32 partials, release them on the tile's data word and leave (no wait);
// the last split acquires the data word, sums the three partials in split order (its own from TMEM)
// and runs the whole tile's epilogue, then releases +1 on the expert word of its N tile
// (ds_hx_word: one release per GU tile, target 10 per expert).
static_assert(kDsGuKs > 1, "K-split GU units");

constexpr int kDsDnStageK = 160;                        // K of a Down stage = half a K320 page
constexpr int kDsDnSteps = kDsDnStageK / 32;            // 5
constexpr int kDsDnStages = 4 * kRoutedF / kDsDnStageK; // 16 (four experts x 640)
constexpr int kDsDnTiles = kDownPagesPerExpert / 2;     // 56 blocks of 128 rows
constexpr int kDsDnKs = 1; // K splits of a Down block (= partial slots)
constexpr int kDsDnUnits = kDsNTiles * kDsDnTiles * kDsDnKs;
constexpr uint32_t kDsDnFragBytes =
    uint32_t(kDsDnSteps) * kFragBytes; // 2560: a 16-row tile's stage
constexpr uint32_t kDsDnPanelBytes = 80;
constexpr uint32_t kDsDnBBlk = 8u * uint32_t(kDsDnStageK); // 1280
static_assert(kDsGuSteps == 7 && kDsGuStages == 32 && kDsGuStagesPerPage == 8 && kDsGuTiles == 40 &&
                  kDsDnSteps == 5 && kDsDnStages == 16 && kDsDnTiles == 56 && kTopExperts == 4 &&
                  kGuPageGroups == 56 && kDownPageGroups == 10 && kDsDnKs <= kTopExperts,
              "dense geometry of the packed MXFP8 pages");
static_assert(kDsGuStages % 1 == 0 && kDsDnStages % kDsDnKs == 0, "whole stages per split");

// ---- shared memory: kDsBufs stage buffers, the sfa staging, the epilogue staging ----------------
// A stage buffer holds the stage's B rows and their cp-format scales only: the weights (A) go from
// global memory through the consumers' registers into TMEM (tcgen05.st), so the ring is deeper.
constexpr uint32_t kDsOffB = 0; // B rows
constexpr uint32_t kDsBBytesMax = uint32_t(kDsWCap / 8) * kDsGuBBlk;
constexpr uint32_t kDsOffSfb = kDsOffB + kDsBBytesMax; // [atom 2][set 2][512]
constexpr uint32_t kDsSfbBlk = 2u * 512u;              // one 128-token atom, two step sets
constexpr uint32_t kDsBufBytes = (kDsOffSfb + 2u * kDsSfbBlk + 127u) & ~127u;
constexpr uint32_t kDsSfaStageBytes = 2u * 512u; // [set 2][512] per TMEM buffer
constexpr int kDsHsPitch =
    65; // the last split's epilogue staging hs[token][65] (64 channels + 1) in the pool
// TMEM A / scale-factor / sfa staging ring: kDsTa stage buffers, so the consumers' preparation runs
// that many stages ahead of the MMAs' completion (the TMEM columns beside the widest accumulator
// decide the depth).
constexpr int kDsTa = kDsWCap <= 128 ? 4 : 3;
// The Down stages use their own TMEM A / scale-factor ring of kDnTa buffers (a Down stage's A is 5
// K32 steps = 40 columns, so four buffers fit beside the accumulator); its sfa staging slots are
// the first kDnTa of the tail.
constexpr int kDnTa = 4;
constexpr int kDsSfaSlots = kDsTa > kDnTa ? kDsTa : kDnTa;
constexpr uint32_t kDsTailBytes = uint32_t(kDsSfaSlots) * kDsSfaStageBytes;
// The entry sets one dynamic-smem attribute for every instance (moeb::kDynamicSmemBytes); the
// dense instance uses at most kDsSmemCap of it (the entry asserts kDsSmemBytes <= that
// attribute).
constexpr uint32_t kDsSmemCap = 204800u;
constexpr int kDsBufsFit = int((kDsSmemCap - kDsTailBytes) / kDsBufBytes);
constexpr int kDsBufs = kDsBufsFit < kDsBufMax ? kDsBufsFit : kDsBufMax;
constexpr uint32_t kDsSfaOff = uint32_t(kDsBufs) * kDsBufBytes;
constexpr uint32_t kDsSmemBytes = kDsSfaOff + uint32_t(kDsSfaSlots) * kDsSfaStageBytes;
static_assert(kDsBufs >= 2 && kDsSmemBytes <= kDsSmemCap,
              "at least two stage buffers beside the staging regions");
static_assert(kDsOffB % 128u == 0u && kDsOffSfb % 128u == 0u &&
                  uint32_t(kDsWCap / 8) * kDsDnBBlk <= kDsBBytesMax,
              "the Down stage fits the GU stage's regions");
// NORM's scratch (x / residual / gamma rows, the reduction words) and OWNER's staging lie inside
// the pool: NORM ends before the producer's first copy (gd_norm_bar), OWNER starts after the CTA's
// last stage (its staging at offset 0).
static_assert(kNormEnd <= kDsSfaOff && uint32_t(kOwnerRows) * 2u + 128u <= kDsSfaOff &&
                  uint32_t(kDsWCap) * uint32_t(kDsHsPitch) * 4u <= kDsSfaOff,
              "NORM / OWNER scratch and the GU epilogue staging inside the stage pool");

// The Down stages' own ring: a Down stage needs only its B rows (kDsWCap / 8 x 1280 B) and SFB
// blocks, so the pool holds kDnBufs of them (vs kDsBufs GU stages). Its barriers: full =
// gd_bar[3..5], gd_bar[kDsBufMax] (the slots of a cfree range; this kernel has no cfree barriers),
// mdone = gd_bar[2 kDsBufMax + 3 ..], gd_bar[kDsBufMax + 1]; its descriptors are packed 32-bit
// words in gd_stage[3] (kind | w << 8 | acc0 << 20 | stage count << 24), which the GU ring
// (gd_stage[0 .. kDsBufs - 1]) never touches.
constexpr int kDnBufs = 4;
constexpr uint32_t kDnOffSfb = uint32_t(kDsWCap / 8) * kDsDnBBlk;
constexpr uint32_t kDnBufBytes = (kDnOffSfb + 2u * kDsSfbBlk + 127u) & ~127u;
static_assert(kDsBufs == 3 && kDnBufs == 4 && uint32_t(kDnBufs) * kDnBufBytes <= kDsSfaOff &&
                  kDnOffSfb % 128u == 0u,
              "four Down buffers in the stage pool; three GU buffers (slots 0..2 of the barriers "
              "and descriptors)");
constexpr uint32_t kStageSwitch =
    4u; // GU ring descriptor: the stages that follow are on the Down ring
__device__ __forceinline__ uint32_t ds_dn_full_bar(uint32_t i) {
  return smem_u32(&gd_bar[i < 3u ? 3u + i : uint32_t(kDsBufMax)]);
}
__device__ __forceinline__ uint32_t ds_dn_mdone_bar(uint32_t i) {
  return smem_u32(&gd_bar[i < 3u ? uint32_t(2 * kDsBufMax) + 3u + i : uint32_t(kDsBufMax) + 1u]);
}
__device__ __forceinline__ uint32_t *ds_dn_desc(uint32_t i) {
  return reinterpret_cast<uint32_t *>(&gd_stage[3]) + i;
}
// The consumers started their last NORM token (or have none): one arrival by tid 0 on
// gd_bar[kDsBufMax + 2] (count 1, otherwise unused); the producer claims the CTA's first unit
// behind it, so the first GU tickets (N tile 0's units) go to the CTAs whose NORM work ends first.
__device__ __forceinline__ uint32_t ds_claim_bar() { return smem_u32(&gd_bar[kDsBufMax + 2]); }
// A GU unit's early end (count 1, otherwise unused slot gd_bar[kDsBufMax + 3]): consumer tid 0
// arrives once per GU unit, the last split right after its expert-word release (before the h
// records), a non-last split after its data-word post. The producer claims its next ticket behind
// it (the claim's round trip overlaps the h records); it still copies into the pool only after the
// unit's task was freed (tfree). It orders nothing but the claim's timing.
__device__ __forceinline__ uint32_t ds_early_bar() { return smem_u32(&gd_bar[kDsBufMax + 3]); }
static_assert(kDsBufMax + 3 < 2 * kDsBufMax, "a free barrier slot of the second slot group");
// The exit arrival by the producer warp: two one-phase barriers in otherwise unused slots.
// pub_done: the publisher thread arrives after it took the consumers' end mark (after its last word
// release and NORM publication). fin_done: consumer tid 0 arrives behind the barrier that follows
// the CTA's FIN loop (its last access to a per-call word other than kCntOwnerTicket). The producer
// warp waits for both, then makes the CTA's kCntExit arrival.
__device__ __forceinline__ uint32_t ds_pub_done_bar() { return smem_u32(&gd_bar[kDsBufMax + 4]); }
__device__ __forceinline__ uint32_t ds_fin_done_bar() { return smem_u32(&gd_bar[kDsBufMax + 5]); }
static_assert(kDsBufMax + 5 < 2 * kDsBufMax, "two free barrier slots of the second slot group");

// ---- TMEM (512 columns, allocated by warp 0 after the CTA's NORM work) --------------------------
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
// The Down ring's TMEM columns (the GU ring's region, reused once every GU stage of the CTA
// completed): A kDnTa x 40, SFA kDnTa x 8, SFB kDnTa x 16.
constexpr uint32_t kDnABuf = 40;
constexpr uint32_t kDnACol = kDsACol;
constexpr uint32_t kDnSfaCol = kDnACol + uint32_t(kDnTa) * kDnABuf;
constexpr uint32_t kDnSfbCol = kDnSfaCol + uint32_t(kDnTa) * 8u;
static_assert(kDnSfbCol + uint32_t(kDnTa) * 16u <= 512u && kDnABuf == 8u * 5u &&
                  kDnSfaCol % 8u == 0u,
              "the Down ring's TMEM columns");
static_assert(kDsBufs == kDsTa && kDnBufs == kDnTa,
              "one commit per stage: a stage's ring buffer and its TMEM A / sfa buffer share the "
              "index (GU and Down)");
// Uses of TMEM / sfa buffer ta by the CTA's gn GU stages (GU stage gs used buffer gs % kDsTa): the
// Down ring's use number U of buffer ta continues the mbarrier phases of ready[ta] from there.
__device__ __forceinline__ uint32_t ds_gu_uses(uint32_t gn, uint32_t ta) {
  return ta < uint32_t(kDsTa) && gn > ta ? (gn - ta + uint32_t(kDsTa) - 1u) / uint32_t(kDsTa) : 0u;
}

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
// GU split partials of N tile j ([40][ks][kDsWCap / 4 column quads][128 rows][4] f32, so that a
// warp's rows of one column quad are one 512-B run): tile 0 past the Down images in the packed-row
// region, tile 1 in the Down-image region; neither is a token-major region whose bytes past N a
// call must keep.
constexpr size_t kDsGuPartSplit = 128u * size_t(kDsWCap); // floats of one split's partial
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
// first kDsWords of them zeroed by the call's last CTA to leave FIN (the lines 0 .. kCntPerCall - 1
// as well, except kCntOwnerTicket's, which the CTA taking its last value zeroes); every other
// word of the counter set is left untouched (zero, as the previous user of the set left it).
constexpr int kDsWords = 384;
__device__ __forceinline__ uint32_t *ds_word(uint8_t *arena, int i) {
  return dz_cnt(arena, kCntGroupDone + (i >> 5)) + (i & 31);
}
// Split word of tile (j, mt): the arrival rank of its splits (atomic add, relaxed: it orders
// nothing).
__device__ __forceinline__ uint32_t *ds_split_word(uint8_t *arena, int j, int mt) {
  return ds_word(arena, j * kDsGuTiles + mt);
}
// Data word of tile (j, mt): +1 (release) by each non-last split after its partial stores; the last
// split acquires kDsGuKs - 1 before it reads them.
__device__ __forceinline__ uint32_t *ds_data_word(uint8_t *arena, int j, int mt) {
  return ds_word(arena, 192 + j * kDsGuTiles + mt);
}
// Expert e's part of N tile j's h image (Down stages 4 e .. 4 e + 3: the channels of GU tiles 10 e
// .. 10 e + 9): +1 (release, by the last split's tid 0) per GU tile of the expert after its
// Down-image / SFB stores; a Down unit's producer acquires it at kDsHxTarget before its first copy
// of the expert's stages.
constexpr int kDsGuTilesPerExpert = kDsGuTiles / 4; // 10
constexpr uint32_t kDsHxTarget = uint32_t(kDsGuTilesPerExpert);
constexpr int kDsDnStagesPerExpert = kDsDnStages / 4; // 4
__device__ __forceinline__ int ds_hx_index(int j, int e) { return 289 + 4 * j + e; }
__device__ __forceinline__ uint32_t *ds_hx_word(uint8_t *arena, int j, int e) {
  return ds_word(arena, ds_hx_index(j, e));
}
// The consumers' release of a non-last split's data word i (192 + 40 j + mt) is run by the
// publisher thread: tid 0 posts it after the consumer barrier that follows every thread's covered
// stores (release.cta into the mailbox), the publisher takes it (acquire.cta) and issues
// red.release.gpu +1 (cumulative: it covers those stores), so warp 0 does not wait for the
// GPU-scope release. (The expert words 289 + 4 j + e and the tile-1 slice words 300 + o are
// released by tid 0 itself, red.release.gpu at their sites.)
__device__ __forceinline__ void ds_post_release(int i) {
  mb_post(&gd_stage[0].pad, kMbRel | uint32_t(i));
}
// Normed tokens of N tile 0 (the publisher thread adds 1 behind the token's release fence, as on
// kCntNormDone): tile 0's GU units acquire it at the tile's token count instead of waiting for all
// N tokens.
__device__ __forceinline__ uint32_t *ds_norm0_word(uint8_t *arena) { return ds_word(arena, 288); }
// Boundary word of the Down blocks bq - 1, bq of owner slice o (N tile 0), bq in 1 .. 6, used only
// when the 128-B destination line of the RS records that contains slice row 128 bq (the boundary
// line, eight records) holds rows of both blocks (this depends on the run's line phase, the same on
// both blocks): the arrival count of the two blocks (each block: red.release.gpu +1 after it stored
// its rows of the line into partial slot 0); the boundary's helper task (ds_bnd_help) waits for 2,
// issues fence.acquire.gpu, reads both blocks' rows and writes the whole line of every tile-0
// token.
constexpr int kDsDnBlocksPerSlice = kOwnerRows / 128; // 7 Down blocks of 128 rows per owner slice
static_assert(kOwnerRows % 128 == 0 && kDsDnBlocksPerSlice <= 8,
              "whole Down blocks per owner slice");
__device__ __forceinline__ uint32_t *ds_bnd_word(uint8_t *arena, int j, int o, int bq) {
  return ds_word(arena, 320 + (j * kWorld + o) * 8 + bq);
}
static_assert(kDsNTiles * kDsGuTiles <= 128 && 160 + kDsNTiles <= 192 &&
                  192 + kDsNTiles * kDsGuTiles <= 288 && 289 + 4 * kDsNTiles <= 320 &&
                  kDsDnStages % 4 == 0 && kDsGuTiles % 4 == 0 && 320 + kWorld * 8 <= kDsWords &&
                  kDsWords % 32 == 0 && kDsWords <= mab::kDnImgGroupsCap &&
                  int(kCntGroupDone) + kDsWords / 32 <= int(moeb::kCntShQ),
              "the dense words lie inside the group lines");

// The RS inbox1 records are token-major: record (src, t, r) at inbox1_off(epoch, src, 0, r) + t x
// kDsInbox1TokStride.
constexpr size_t kDsInbox1TokStride = mab::inbox1_off(0u, 0, 1, 0) - mab::inbox1_off(0u, 0, 0, 0);
static_assert(mab::inbox1_off(1u, 5, 300, 17) ==
                      mab::inbox1_off(1u, 5, 0, 17) + 300 * kDsInbox1TokStride &&
                  mab::inbox1_off(0u, 7, 511, 298) ==
                      mab::inbox1_off(0u, 7, 0, 298) + 511 * kDsInbox1TokStride &&
                  mab::inbox1_off(1u, 0, 1, 0) - mab::inbox1_off(1u, 0, 0, 0) == kDsInbox1TokStride,
              "token-major RS inbox1 records");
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
// FIN tasks per token: kFinParts owner ranges of kWorld / kFinParts slices each (a constant: the
// same split for every N of the segment).
constexpr int kFinParts = 2;
static_assert(kWorld % kFinParts == 0, "whole owner slices per FIN task");
// FIN part p of a tile-1 token = owner slices 4 p .. 4 p + 3 = the Down blocks 28 p .. 28 p + 27
// (the rank-rotated block order completes the parts in the order ds_fin_first_part gives).
constexpr int kDsDnPartBlocks = kDsDnTiles / kFinParts; // 28
static_assert(kDsDnTiles % kFinParts == 0 && (kDsDnPartBlocks % kDsDnBlocksPerSlice) == 0 &&
                  kDsDnPartBlocks / kDsDnBlocksPerSlice == kWorld / kFinParts,
              "a FIN part's slices are exactly the blocks of one Down part");
// N tile 1's slice words, one per owner slice o (its 7 Down blocks 7 o .. 7 o + 6): +1 (release, by
// the block's tid 0) per tile-1 Down block after its partial-row stores; a FIN warp acquires slice
// o's word at kDsDnSliceTarget before its first read of that slice's rows (lane 0's relaxed poll +
// fence.acquire.gpu, then __syncwarp).
constexpr uint32_t kDsDnSliceTarget = uint32_t(kDsDnBlocksPerSlice);
__device__ __forceinline__ uint32_t *ds_dn_slice_word(uint8_t *arena, int o) {
  return ds_word(arena, 300 + o);
}
static_assert(300 + kWorld <= 320 && 289 + 4 * kDsNTiles <= 300,
              "the slice words between the expert and boundary words");
// The Down part a rank's tile-1 blocks complete first under the rotated block order (ds_dn_of): the
// half of the owner slices that does not hold the rank's own slice (its blocks come last).
__device__ __forceinline__ int ds_fin_first_part(int rank) {
  return 1 - rank / (kWorld / kFinParts);
}
static_assert(kFinParts == 2, "two Down parts: the FIN part order is p ^ ds_fin_first_part(rank)");
// First K stage of split ks (ks = kDsGuKs: the end) of the GU tiles of N tile j, in stages of 224
// channels: fixed per N tile (independent of N and of the arrival order). N tile 0: 8 / 8 / 16 (all
// of tile 0's units run in the first wave; its splits 0 / 1 free their CTAs for N tile 1's second
// wave after 8 stages, split 2 reduces). N tile 1: 6 / 13 / 13 (split 2 runs in the first wave for
// most tiles; splits 1 and 0 are claimed in the second wave, split 0's shorter range usually
// publishes its partial before split 1 needs it).
__host__ __device__ constexpr int ds_gu_ks_s0(int j, int ks) {
  return ks == 0
             ? 0
             : (ks == kDsGuKs ? kDsGuStages : (j == 0 ? (ks == 1 ? 8 : 16) : (ks == 1 ? 6 : 19)));
}
static_assert(kDsGuKs == 3 && ds_gu_ks_s0(0, kDsGuKs) == kDsGuStages &&
                  ds_gu_ks_s0(1, kDsGuKs) == kDsGuStages,
              "three K ranges covering the 32 GU stages");
struct DsGu {
  int j, mt, ks, s0, s1;
};
// Ticket u: N tile 0's units tile-major (a tile's splits consecutive). N tile 1's units: first
// split 2 of tiles 0 .. 39 (tickets 120 .. 159): the first wave's 28 tile-1 units (tickets 120 ..
// 147) are split 2 of tiles 0 .. 27 (13 stages), so after the second wave's splits 1 / 0 (13 / 6
// stages) those tiles are complete, and these units store their partials and leave (no tile
// epilogue in the first wave). Then groups of ten units (tickets 160 .. 239), expert-major but
// staggered: split 1 of experts 0, 1, split 0 of expert 0, split 1 of expert 2, split 0 of
// expert 1, split 1 of expert 3, split 0 of experts 2, 3. The tile-1 Down units stream K expert by
// expert behind each expert word, so expert 0's tiles complete first; the long split-1 units of the
// last experts are claimed before the short split-0 units of the earlier ones, so the end of the
// wave is made of short units.
__device__ __forceinline__ DsGu ds_gu_of(uint32_t u) {
  DsGu g;
  g.j = int(u / uint32_t(kDsGuTiles * kDsGuKs));
  const int r = int(u % uint32_t(kDsGuTiles * kDsGuKs));
  if (g.j == 0) {
    g.mt = r / kDsGuKs;
    g.ks = r % kDsGuKs;
  } else if (r < kDsGuTiles) {
    g.mt = r; // tile 1: split 2 of every tile first
    g.ks = kDsGuKs - 1;
  } else {
    // then staggered expert-major groups of ten units: split 1 of expert e + 1 before split 0 of
    // expert e, so the long split-1 units of the last experts are not among the last tickets (split
    // 1 of e0, 1 of e1, 0 of e0, 1 of e2, 0 of e1, 1 of e3, 0 of e2, 0 of e3).
    const int k = r - kDsGuTiles, grp = k / kDsGuTilesPerExpert, i = k % kDsGuTilesPerExpert;
    const int ks = grp == 0 || grp == 1 || grp == 3 || grp == 5 ? 1 : 0;
    const int e =
        grp < 2 ? grp : (grp == 2 ? 0 : (grp == 3 ? 2 : (grp == 4 ? 1 : (grp == 5 ? 3 : grp - 4))));
    g.mt = kDsGuTilesPerExpert * e + i;
    g.ks = ks;
  }
  // Unequal K ranges (ds_gu_ks_s0): in N tile 0 split 2 (16 stages) is the longest, so it usually
  // arrives last and finds the other two splits' partials already released (its epilogue does not
  // wait for their stores); in N tile 1 the first wave's split-2 units usually arrive first.
  // Whoever arrives last reduces; the sum order (p0 + p1) + p2 over a tile's fixed ranges is fixed.
  g.s0 = ds_gu_ks_s0(g.j, g.ks);
  g.s1 = ds_gu_ks_s0(g.j, g.ks + 1);
  return g;
}
struct DsDn {
  int j, pb, ksd, s0, s1;
};
// Both N tiles' blocks in a rank-rotated order: ticket r of a tile serves block (r + 7 (rank + 1))
// % 56, so this rank's own owner slice (blocks 7 rank .. 7 rank + 6, records stored locally) comes
// last and the remote owners' blocks (records over NVLink) first. For N tile 1 the rotation also
// decides which Down part (half of the owner slices) the rank completes first: the part without the
// rank's own slice (ds_fin_first_part); the ranks' early FIN records then go to both halves of the
// owners instead of all ranks' to owners 0 .. 3 first.
__device__ __forceinline__ DsDn ds_dn_of(uint32_t u, int rank) {
  DsDn d;
  d.j = int(u / uint32_t(kDsDnTiles * kDsDnKs));
  const int r = int(u % uint32_t(kDsDnTiles * kDsDnKs));
  d.pb = (r / kDsDnKs + kDsDnBlocksPerSlice * (rank + 1)) % kDsDnTiles;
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

// An L2-coherent float load of data read once in the call (FIN's slot rows), with an evict-first L2
// policy (a hint).
__device__ __forceinline__ float ldcg_ef(const float *p, uint64_t pol) {
  float v;
  asm("ld.global.cg.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol));
  return v;
}

// ---- NORM (dense rows) --------------------------------------------------------------------------
// The second residual row buffer of NORM's token pipeline (inside the stage pool, past NORM's
// scratch).
constexpr uint32_t kNormRes2Off = (kNormEnd + 127u) & ~127u;
// The second x row (the x row is double-buffered by token parity, use & 1) and the two NORM
// task words (words 60 / 61 of the reduction area; the seven warp sums use words 0 .. 6).
constexpr uint32_t kNormX1Off = kNormRes2Off + uint32_t(kH) * 2u;
constexpr uint32_t kNormTaskWordOff = kNormRedOff + 60u * 4u;
static_assert(kNormX1Off + uint32_t(kH) * 2u <= kDsSfaOff && kNormTaskWordOff + 8u <= kNormEnd,
              "NORM's second residual buffer, second x row and task words inside the pool");
// The consumer thread that posts each normed token to the publisher mailbox: the first thread past
// the kG active NORM threads (warp 7, lane 0), outside the token body's reduction barrier and its
// row work.
constexpr int kNormPoster = kG;
// The consumer thread that claims each next NORM ticket, issues its residual-row copy and writes
// the next-ticket task word: lane 1 of the same idle warp, so warp 0 (an active NORM warp, in
// both of the token's barriers) carries none of that per-token work.
constexpr int kNormIssuer = kG + 1;
static_assert(kG % 32 == 0 && kG < kConsumerThreads - 1 && kNormIssuer < kConsumerThreads - 1,
              "a whole idle warp beside the kG active NORM threads (poster lane 0, issuer lane 1)");
// norm_token_n of the expert-major kernel with the dense row images: residual_out, the norm factor
// records, the MXFP8 row in the GU operand layout and its scales in cp format, the route records
// and route_ids (experts 0..3, 0.5).
__device__ __forceinline__ void
ds_norm_token(const Args &a, uint8_t *arena, uint32_t epoch, int t, uint8_t *smem, int tid,
              int lane, int warp, uint32_t x_off, uint32_t res_off, const float (&gamma_one)[32],
              const uint32_t (&xq_off)[4], const uint32_t (&sfb_off)[4]) {
  float *red = reinterpret_cast<float *>(smem + kNormRedOff);
  const bool active = tid < kG;
  const int n = a.tokens;
  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  float factor = 0.f;
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      const uint4 x = *reinterpret_cast<const uint4 *>(smem + x_off + elem0 * 2);
      const uint4 r = *reinterpret_cast<const uint4 *>(smem + res_off + elem0 * 2);
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int w = 0; w < 4;
           ++w) // word w's pair into zsq[w], the order of norm_sum_sq_quad's (w, w + 1) quads
        norm_sum_sq_word(xw[w], rw[w], z[8 * i + 2 * w], z[8 * i + 2 * w + 1], zsq[w], i == 0);
    }
  }
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG);
    {
      // Every active thread forms the factor from the seven warp sums (the same order as a
      // single-thread sum, so the same value); tid 0 publishes it.
      static_assert(kG / 32 == 7, "seven active NORM warps");
      const float r0 = red[0], r1 = red[1], r2 = red[2], r3 = red[3], r4 = red[4], r5 = red[5],
                  r6 = red[6];
      const float sum = __fadd_rn(__fadd_rn(__fadd_rn(r0, r4), __fadd_rn(r2, r6)),
                                  __fadd_rn(__fadd_rn(r1, r5), r3));
      constexpr float kInvH = 1.0f / float(kH);
      const float mean = __fmul_rn(sum, kInvH);
      factor = gemma_rs_mean(mean, kRmsNormEps);
      if (tid == 0)
        publish_norm_factor(arena, t, factor, epoch);
    }
    // residual_out: written once here; in the call only OWNER (the rank's own slice) and, on the
    // last layer, TAIL read it, near the call's end: an L2 evict-first policy (a hint only), so
    // these rows do not displace the weight pages that N tile 1's GU / Down units re-read from L2.
    uint16_t *yrow = reinterpret_cast<uint16_t *>(a.residual_out) + size_t(t) * kH;
    const uint64_t ypol = l2_pol_first();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int elem0 = 8 * tid + 1792 * i;
      st_ef_v4(yrow + elem0,
               make_uint4(pack_bf16x2(z[8 * i], z[8 * i + 1]),
                          pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
                          pack_bf16x2(z[8 * i + 4], z[8 * i + 5]),
                          pack_bf16x2(z[8 * i + 6], z[8 * i + 7])),
               ypol);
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
  // (The proxy fence that orders this token's generic reads of its residual buffer before the
  // async-proxy copy into the same buffer two tokens later is executed at the next token's start,
  // ds_phase_norm; the last token's by the fence that ends NORM, before gd_norm_bar.)
  const float rs = factor;
  if (active) {
    // n = BF16((z x rs) x (1 + gamma)) on f32x2 pairs (the same RN products per element), kept as
    // BF16 pairs; the group amax as a BF16 pair max of the magnitudes (the same value as the FP32
    // max of the BF16 values).
    uint32_t nw[16], am2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      am2[i] = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e0 = 8 * i + 2 * j;
        float n0, n1;
        asm("{ .reg .b64 zz, rr, gg, tt;\n"
            "  mov.b64 zz, {%2, %3};\n"
            "  mov.b64 rr, {%4, %4};\n"
            "  mov.b64 gg, {%5, %6};\n"
            "  mul.rn.f32x2 tt, zz, rr;\n"
            "  mul.rn.f32x2 tt, tt, gg;\n"
            "  mov.b64 {%0, %1}, tt;\n"
            "}"
            : "=f"(n0), "=f"(n1)
            : "f"(z[e0]), "f"(z[e0 + 1]), "f"(rs), "f"(gamma_one[e0]), "f"(gamma_one[e0 + 1]));
        nw[4 * i + j] = pack_bf16x2(n0, n1);
        asm("max.bf16x2 %0, %1, %2;"
            : "=r"(am2[i])
            : "r"(am2[i]), "r"(nw[4 * i + j] & 0x7fff7fffu));
      }
    }
    // The token's per-token store offsets (the per-thread parts are xq_off / sfb_off): the token's
    // 16-B slot of its 8-token block, its cp-format scale position in its N tile.
    const int tt = ds_tile_tokens(n), j = t < tt ? 0 : 1, u = t - j * tt;
    uint8_t *xq_t = arena + kDsXq + size_t(t / 8) * kDsGuBBlk + size_t(t & 7) * 16u;
    uint8_t *sfb_t = arena + kDsSfbGu + size_t(j) * (size_t(kDsGuStages) * 2u * kDsSfbBlk) +
                     size_t(u >> 7) * 1024u + size_t(u & 31) * 16u + size_t((u >> 5) & 3) * 4u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float amax = fmaxf(bf16_lo(am2[i]), bf16_hi(am2[i]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const int e = mx_exponent_bf16_value(amax);
      // The scale 2^-e as an exact BF16 pair (its FP32 image has a zero low half), the codes
      // from bf16x2.
      const uint32_t mh = __float_as_uint(mx_scale_mul(e)) >> 16, m2 = mh | (mh << 16);
      const uint32_t mask = qmx_payload_mask(e);
      uint32_t words[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t p01 = e4m3x2_scaled_bf16x2(nw[4 * i + 2 * q], m2);
        const uint32_t p23 = e4m3x2_scaled_bf16x2(nw[4 * i + 2 * q + 1], m2);
        words[q] = (p01 | (p23 << 16)) & mask;
      }
      // Group g = 56 i + tid / 4 (elements 32 g .. + 31), quarter qu = tid % 4: bytes 8 (qu & 1) ..
      // + 7 of K16 chunk (k % 224) / 16 of GU stage g / 7, in the token's 8-token block of the
      // stage (xq_off[i]: the thread's part).
      *reinterpret_cast<uint2 *>(xq_t + xq_off[i]) = make_uint2(words[0], words[1]);
      if ((tid & 3) == 0)
        sfb_t[sfb_off[i]] = uint8_t(mx_scale_byte(e));
    }
  }
  // (No end barrier: the token is published behind the next token's x-row barrier, or the
  // barrier after the CTA's last token, which follow every thread's stores of it; ds_phase_norm.)
}

// norm_publish (proxy fence, release fence, stamp, kCntNormDone), then +1 on tile 0's normed-token
// word for its tokens (a relaxed add behind the same release fence). The tile-0 word counts the
// tokens t < min(w0, N) = tile 0's tokens: tile 0 holds exactly its MMA width w0 (a multiple of
// 16), so its GU units' B-row copies read only these tokens' rows.
__device__ __forceinline__ int ds_norm0_count(int n) { return min(ds_tile(n, 0).w, n); }
__device__ __forceinline__ void ds_norm_publish(uint8_t *arena, uint32_t epoch, int t, int n) {
  norm_publish(arena, epoch, t);
  if (t < ds_norm0_count(n))
    red_relaxed_gpu_add(ds_norm0_word(arena), 1u);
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
  // The thread's parts of the MXFP8 row stores (per call: they depend on N): group g = 56 i + tid /
  // 4, quarter qu = tid % 4 -> GU stage s = g / 7, K offset k = 32 (g % 7) + 8 qu: the codes at
  // stage s's block row (s N / 8 blocks of 1792 B), K16 chunk k / 16, byte 8 (qu & 1); the scale
  // byte of step g % 7 at set (step >> 2), byte step & 3 of stage s's [atom 2][set 2][512] block
  // (the token's part is added per token).
  uint32_t xq_off[4], sfb_off[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g = 56 * i + (tid >> 2), qu = tid & 3;
    const int s = g / kDsGuSteps, step = g - s * kDsGuSteps, k = 32 * step + 8 * qu;
    xq_off[i] =
        uint32_t(s) * uint32_t(n / 8) * kDsGuBBlk + uint32_t(k / 16) * 128u + 8u * uint32_t(qu & 1);
    sfb_off[i] = uint32_t(s) * (2u * kDsSfbBlk) + uint32_t(step >> 2) * 512u + uint32_t(step & 3);
  }
  static_assert(size_t(kDsGuStages) * size_t(kDsNMax / 8) * kDsGuBBlk < (size_t(1) << 32) &&
                    2u * kDsSfbBlk == 2048u,
                "32-bit per-thread offsets of the MXFP8 row image");
  // Software pipeline over the CTA's tokens: token t's attention records (registers) and residual
  // row (bulk copy into residual buffer u & 1, mbarrier nin_bar[1 - (u & 1)]) are issued while the
  // previous token is normalised. The x rows (smem, x row u & 1: double-buffered) are written
  // by dz_norm_row_finish2 of t while the previous token's body may still read the other one; x row
  // u & 1 was last read by token u - 2, which every thread finished before token u - 1's x-row
  // barrier. A residual buffer is refilled two tokens later, after the token that read it ended
  // (the next x-row barrier, then the copying thread's fence.proxy.async).
  uint32_t use = 0;
  uint64_t lo[kNormRecPer], hi[kNormRecPer];
  NormRecs nrec;
  dz_norm_recs_init(a, epoch, tid, nrec);
  if (tid == 0)
    *task_word = pre;
  consumer_sync();
  int t = int(*task_word);
  // The next tokens' tickets: task word use & 1 (two words: a token's word is rewritten two tokens
  // later, after the barrier that every thread passes after its read of it).
  uint32_t *task_words = reinterpret_cast<uint32_t *>(smem + kNormTaskWordOff);
  // Token tok's issue: thread kNormIssuer claims the CTA's next ticket and copies tok's
  // residual row; every thread issues its records of tok.
  const auto issue = [&](int tok, uint32_t u) {
    if (tid == kNormIssuer) {
      // The generic -> async proxy fence for the residual buffer this copy refills (its
      // readers' accesses precede the barrier this thread passed), executed by the copying thread
      // (no store of its own in flight).
      fence_proxy_async_smem();
      pre = dz_claim(arena, kCntNormTicket); // the CTA's next token, one ahead
      const uint32_t bar = nin_bar_s + ((u & 1u) ? 0u : 8u);
      mbar_arrive_expect_tx(bar, kH * 2);
      // The residual row is read once per call (this copy): an L2 evict-first cache policy (a hint
      // only), so it does not displace lines the call still reads.
      asm volatile(
          "{ .reg .b64 pol;\n"
          "  createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
          "  cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
          "[%0], [%1], %2, [%3], pol;\n"
          "}" ::"r"(smem_u32(smem + ((u & 1u) ? kNormRes2Off : kNormResOff))),
          "l"(a.residual_in + size_t(tok) * kH), "r"(uint32_t(kH * 2)), "r"(bar)
          : "memory");
    }
    dz_norm_row_issue2(nrec, tok, lo, hi);
  };
  if (t < n)
    issue(t, use);
  else if (tid == 0)
    mbar_arrive(ds_claim_bar()); // no NORM token: the producer may claim at once
  // The gamma row (bulk copy issued at entry) is awaited only after the first token's record loads
  // and residual-row copy are in flight, so the two latencies overlap.
  mbar_wait(nin_bar_s + 16, 0);
  // 1 + gamma of this thread's 32 elements, once per CTA (the gamma row landed: the wait above).
  float gamma_one[32];
  if (tid < kG) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int elem0 = 8 * tid + 1792 * q;
      const uint4 gv = *reinterpret_cast<const uint4 *>(smem + kNormGammaOff + elem0 * 2);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gamma_one[8 * q + 2 * j] = __fadd_rn(1.f, bf16_lo(gw[j]));
        gamma_one[8 * q + 2 * j + 1] = __fadd_rn(1.f, bf16_hi(gw[j]));
      }
    }
  }
  int pend = -1; // the previous token: published behind the next barrier
  for (;;) {
    if (t >= n)
      break;
    // x row use & 1 (double-buffered: the previous token's body may still read the other one).
    const uint32_t x_off = (use & 1u) ? kNormX1Off : kNormXOff;
    dz_norm_row_finish2(a, nrec, epoch, t, smem, x_off, last_layer, lo, hi);
    // (Every thread's generic reads of the previous token's residual buffer (its ds_norm_token)
    // precede this token's x-row barrier below; the issuer thread's fence.proxy.async.shared::cta
    // after that barrier, before its async-proxy copy into that buffer (issue), orders them before
    // the copy.)
    if (tid == kNormIssuer)
      task_words[use & 1u] = pre; // the issuer thread's claim of the previous iteration
    // The x row of t complete; the next token's ticket visible; every thread's stores of the
    // previous token done (its body precedes this barrier in every thread): the publisher thread
    // publishes the previous token.
    consumer_sync();
    if (tid == kNormPoster && pend >= 0)
      mb_post(&gd_stage[0].pad, uint32_t(pend));
    const int tn = int(task_words[use & 1u]);
    if (tn < n)
      issue(tn, use + 1u);
    else if (tid == 0)
      mbar_arrive(
          ds_claim_bar()); // t is this CTA's last NORM token: the producer claims its first unit
    mbar_wait(nin_bar_s + ((use & 1u) ? 0u : 8u), (use >> 1) & 1u);
    ds_norm_token(a, arena, epoch, t, smem, tid, lane, warp, x_off,
                  (use & 1u) ? kNormRes2Off : kNormResOff, gamma_one, xq_off, sfb_off);
    pend = t;
    t = tn;
    ++use;
  }
  if (pend >= 0) {
    // Every thread's stores of the CTA's last token precede this barrier: the publisher thread
    // publishes it.
    consumer_sync();
    if (tid == kNormPoster)
      mb_post(&gd_stage[0].pad, uint32_t(pend));
  }
}

// ---- tcgen05 helpers ----------------------------------------------------------------------------
// One stage's issue by the calling thread (the issuer's single lane): the A / B scale-factor copies
// (tcgen05.cp 32x128b.warpx4 from the cp-format blocks), then the stage's MMAs. kSteps K32 steps; A
// in TMEM at column a_col + 8 k; B descriptor b_desc + 16 k; SFA at sfa + 4 (k >> 2), SFB at sfb +
// sstride (k >> 2), scale-factor id k & 3 (instruction descriptor and the addresses' top bits);
// acc0: the first step accumulates.
template <int kSteps>
__device__ __forceinline__ void
ds_issue1(uint32_t d, uint32_t a_col, uint64_t b_desc, int npad, uint32_t sfa, uint32_t sfb,
          uint32_t sstride, uint64_t sfa_src, uint64_t sfb_src, int atoms, bool acc0) {
  tc_cp_32x128b_1(sfa, sfa_src);
  tc_cp_32x128b_1(sfa + 4u, sfa_src + 32u);
#pragma unroll
  for (int set = 0; set < 2; ++set)
#pragma unroll
    for (int at = 0; at < 2; ++at)
      if (at < atoms)
        tc_cp_32x128b_1(sfb + sstride * uint32_t(set) + 4u * uint32_t(at),
                        sfb_src + uint64_t(32 * set + 64 * at));
  const uint32_t ibase = idesc_mxf8(npad, 0u);
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    const uint32_t id = uint32_t(k & 3);
    const uint32_t idesc = ibase | (id << 4) | (id << 29);
    const uint32_t sa =
        sfa + 4u * uint32_t(k >> 2); // the scale-factor id is the instruction descriptor's
    const uint32_t sb = sfb + sstride * uint32_t(k >> 2);
    tc_mma_mxf8_ta_1(d, a_col + 8u * uint32_t(k), b_desc + uint64_t(16 * k), idesc, sa, sb,
                     (acc0 || k > 0) ? 1u : 0u);
  }
}

// ---- producer (the whole warp kConsumerWarps + 3; elected lane issues) --------------------------
__device__ __forceinline__ void ds_producer(const Args &a, uint8_t *arena, uint8_t *smem) {
  const int n = m3batch::seg::ThisRange::n(a.tokens);
  const uint32_t pool = smem_u32(smem);
  const uint32_t full_s = smem_u32(gd_bar), mdone_s = full_s + 2u * kDsBarStride;
  const uint32_t tfull_s = smem_u32(gd_tfull_bar), tfree_s = smem_u32(gd_tfree_bar);
  const int ln = int(threadIdx.x & 31u);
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
  // Buffer gs % kDsBufs: the MMAs / scale copies (mdone) of stage gs - kDsBufs done (only the async
  // proxy reads a buffer).
  const auto slot = [&](uint32_t g) {
    const uint32_t b = g % uint32_t(kDsBufs);
    if (g >= uint32_t(kDsBufs))
      mbar_wait(mdone_s + 8u * b, ((g - uint32_t(kDsBufs)) / uint32_t(kDsBufs)) & 1u);
    return b;
  };
  // Stage into buffer b, one elected lane per stage: the descriptor (.pad: mailbox, untouched), the
  // expected bytes, then both copies, the B rows and their scales (the arrival precedes the copies
  // in that lane's order; it also releases the descriptor to the issuer's full wait).
  const auto stage = [&](uint32_t b, uint32_t kind, int w, bool acc, const uint8_t *rows,
                         uint32_t bbytes, const uint8_t *sfb, uint32_t sfbb) {
    const uint32_t dst = pool + b * kDsBufBytes, full = full_s + 8u * b;
    if (elect_one()) {
      gd_stage[b].kind = kind, gd_stage[b].w = uint32_t(w), gd_stage[b].acc0 = acc ? 1u : 0u;
      mbar_arrive_expect_tx(full, bbytes + sfbb);
      l_bulk_g2s(dst + kDsOffB, rows, bbytes, full);
      l_bulk_g2s(dst + kDsOffSfb, sfb, sfbb, full);
    }
    __syncwarp();
  };
  // The CTA's first ticket, claimed once the consumers started their last NORM token
  // (ds_claim_bar). (No L2 prefetch of its weights: the consumers load a unit's first three stages
  // at its start, three stages ahead after that.) GU and Down units share one ticket counter
  // (kCntGuTicket): tickets 0 .. 239 are GU units, 240 .. 351 Down units.
  mbar_wait(ds_claim_bar(), 0u);
  const uint32_t u_first = dz_p_claim(arena, kCntGuTicket);
  // The CTA's first task is sent as soon as it is claimed, before the consumers leave NORM (the
  // task channel lies outside the pool; the consumers receive it after NORM), so they find it
  // without waiting for this warp's wake-up on gd_norm_bar; every bulk copy into the pool still
  // follows that wait and the fence below.
  send(u_first >= uint32_t(kDsGuUnits) ? kTaskEnd : u_first);
  // The pool covers NORM's scratch: the consumers left NORM (their generic accesses precede the
  // consumer barrier that precedes gd_norm_bar's arrival, release.cta); the generic -> async
  // proxy fence on that path is this warp's, after its acquire of gd_norm_bar and before its first
  // bulk copy into the pool.
  mbar_wait(smem_u32(&gd_norm_bar), 0u);
  fence_proxy_async_smem();
  uint32_t norm_acq = 0u; // N tiles whose NORM rows this producer acquired
  uint32_t held = 0u;     // the first ticket past the GU units (the CTA's first Down ticket)
  {
    const uint32_t R = uint32_t(kDsGuUnits); // one GU ticket at a time (the epilogue uses the pool)
    for (uint32_t i = 0;; ++i) {
      // The next ticket is claimed at the previous unit's early end (ds_early_bar, its i-th
      // arrival); the pool is reused only after that unit's task was freed (tfree).
      if (i >= 1u)
        mbar_wait(ds_early_bar(), (i - 1u) & 1u);
      const uint32_t u = i == 0 ? u_first : dz_p_claim(arena, kCntGuTicket);
      if (i >= 1u) {
        const uint32_t m = k - 1u;
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
        fence_proxy_async_smem(); // the freed unit's generic pool accesses -> this warp's next
                                  // bulk copies
      }
      if (u >= R) {
        held = u;
        if (i >= 1u)
          send(kTaskEnd); // (i == 0: sent before gd_norm_bar)
        break;
      }
      if (i >= 1u)
        send(u); // (i == 0: sent before gd_norm_bar)
      const DsGu g = ds_gu_of(u);
      const DsTile tl = ds_tile(n, g.j);
      const uint32_t bbytes = uint32_t(tl.w / 8) * kDsGuBBlk, sfbb = ds_sfb_bytes(tl.w);
      // (No L2 prefetch of the unit's weights: the consumers' fragment loads stream them, three
      // stages ahead.)
      if (!((norm_acq >> g.j) & 1u)) {
        // NORM's rows of the tile's tokens (tile 0: its normed-token word at its token count; tile
        // 1: every token, the NORM done count at N); every producer lane acquires them, then the
        // generic -> async proxy fence.
        {
          // Every lane acquires (the elected lane that copies is any of them).
          const uint32_t *w = g.j == 0 ? ds_norm0_word(arena) : dz_cnt(arena, kCntNormDone);
          const uint32_t target = g.j == 0 ? uint32_t(ds_norm0_count(n)) : uint32_t(n);
          while (static_cast<int32_t>(ld_relaxed_gpu(w) - target) < 0)
            __nanosleep(32);
          fence_acquire_gpu();
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        __syncwarp();
        norm_acq |= 1u << g.j;
      }
#pragma unroll 1
      for (int s = g.s0; s < g.s1; ++s) {
        stage(slot(gs), kStageGu | (uint32_t(g.s1 - g.s0) << 16), tl.w,
              s > g.s0, // + the unit's stage count
              arena + kDsXq + (size_t(s) * size_t(n / 8) + size_t(tl.t0 / 8)) * kDsGuBBlk, bbytes,
              arena + kDsSfbGu + size_t(tl.j * kDsGuStages + s) * 2 * kDsSfbBlk, sfbb);
        ++gs;
      }
    }
  }
  // The GU ring's last descriptor: the issuer continues on the Down ring (every GU stage of the CTA
  // completed: the last GU task ended before its kTaskEnd was sent).
  {
    const uint32_t b = slot(gs);
    if (ln == 0)
      gd_stage[b].kind = kStageSwitch, gd_stage[b].w = 0u, gd_stage[b].acc0 = 0u;
    __syncwarp();
    p_arrive(full_s + 8u * b);
  }
  // Down ring: buffer gd % kDnBufs, refilled after mdone of stage gd - kDnBufs; one elected lane
  // per stage writes the descriptor and the expected bytes and copies the B rows and their scales.
  uint32_t gd = 0;
  const auto slot_d = [&](uint32_t g) {
    const uint32_t b = g % uint32_t(kDnBufs);
    if (g >= uint32_t(kDnBufs))
      mbar_wait(ds_dn_mdone_bar(b), ((g - uint32_t(kDnBufs)) / uint32_t(kDnBufs)) & 1u);
    return b;
  };
  const auto stage_d = [&](uint32_t b, uint32_t desc, const uint8_t *rows, uint32_t bbytes,
                           const uint8_t *sfb, uint32_t sfbb) {
    const uint32_t dst = pool + b * kDnBufBytes, full = ds_dn_full_bar(b);
    if (elect_one()) {
      *reinterpret_cast<volatile uint32_t *>(ds_dn_desc(b)) = desc;
      mbar_arrive_expect_tx(full, bbytes + sfbb);
      l_bulk_g2s(dst, rows, bbytes, full);
      l_bulk_g2s(dst + kDnOffSfb, sfb, sfbb, full);
    }
    __syncwarp();
  };
  {
    const uint32_t R = uint32_t(kDsDnUnits), depth = R <= uint32_t(kGrid) ? 1u : 2u;
    for (uint32_t i = 0;; ++i) {
      if (i >= depth) {
        const uint32_t m = k - depth;
        mbar_wait(tfree_s + 8u * (m & 1u), (m >> 1) & 1u);
        fence_proxy_async_smem(); // as in the GU loop
      }
      // The Down ticket: the one that ended the GU loop first, then the shared counter (Down unit =
      // ticket - 240).
      const uint32_t tk = i == 0 ? held : dz_p_claim(arena, kCntGuTicket);
      if (tk >= uint32_t(kDsGuUnits) + R) {
        send(kTaskEnd);
        break;
      }
      const uint32_t u = tk - uint32_t(kDsGuUnits);
      send(u);
      const DsDn d = ds_dn_of(u, a.rank);
      const DsTile tl = ds_tile(n, d.j);
      const uint32_t bbytes = uint32_t(tl.w / 8) * kDsDnBBlk, sfbb = ds_sfb_bytes(tl.w);
      // The h image of the stages' expert (its 10 GU tiles' epilogues: ds_hx_word at kDsHxTarget),
      // acquired by every producer lane (then the async-proxy fence) before the first copy of each
      // expert's four stages; the consumers load the unit's first weight stages meanwhile.
#pragma unroll 1
      for (int sd = d.s0; sd < d.s1; ++sd) {
        if (sd % kDsDnStagesPerExpert == 0) {
          {
            // Every lane acquires (the elected lane that copies is any of them).
            const uint32_t *w = ds_hx_word(arena, tl.j, sd / kDsDnStagesPerExpert);
            while (static_cast<int32_t>(ld_relaxed_gpu(w) - kDsHxTarget) < 0)
              __nanosleep(32);
            fence_acquire_gpu();
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
        }
        // the ring slot after the expert word: the acquire's poll overlaps the slot's mdone
        const uint32_t b = slot_d(gd);
        stage_d(b,
                kStageDn | (uint32_t(tl.w) << 8) | (sd > d.s0 ? 1u << 20 : 0u) |
                    (uint32_t(d.s1 - d.s0) << 24),
                arena + kDsHb + size_t(tl.j) * kDsHbTile +
                    size_t(sd) * size_t(kDsWCap / 8) * kDsDnBBlk,
                bbytes, arena + kDsSfbDn + size_t(tl.j * kDsDnStages + sd) * 2 * kDsSfbBlk, sfbb);
        ++gd;
      }
    }
  }
  // The issuer's end: a Down-ring descriptor with no data (one plain arrival completes the buffer's
  // phase).
  {
    const uint32_t b = slot_d(gd);
    if (ln == 0)
      *reinterpret_cast<volatile uint32_t *>(ds_dn_desc(b)) = kStageEnd;
    __syncwarp();
    p_arrive(ds_dn_full_bar(b));
  }
  // The CTA's exit arrival, made here by the producer warp (its release waits for the SM's
  // outstanding stores on this warp, not on the consumers' OWNER work): once the publisher
  // (pub_done) and the consumers' FIN (fin_done) are done, i.e. after the CTA's last access to a
  // per-call word other than kCntOwnerTicket, lane 0 adds 1 on kCntExit (atom.acq_rel.gpu;
  // cumulative over the consumers' and the publisher's accesses through the barriers' release.cta /
  // acquire.cta). The CTA whose arrival makes the count a multiple of kGrid (the last to leave FIN)
  // resets the per-call lines except kCntOwnerTicket's, and the dense words; kCntOwnerTicket is
  // reset by the CTA whose failing OWNER claim takes its last value of the call (dense_body).
  mbar_wait(ds_pub_done_bar(), 0u);
  mbar_wait(ds_fin_done_bar(), 0u);
  uint32_t xv = 0u;
  if (ln == 0)
    xv = atom_add_acq_rel_gpu(dz_cnt(arena, kCntExit), 1u);
  xv = __shfl_sync(0xffffffffu, xv, 0);
  if ((xv + 1u) % uint32_t(kGrid) == 0u) {
    fence_acq_rel_gpu();
    uint32_t *lines = dz_cnt(arena, 0);
    constexpr int kLineWords = int(m3moe::arena::kCounterLine / 4);
    for (int i = ln; i < kCntPerCall * kLineWords; i += 32)
      if (i / kLineWords != int(kCntOwnerTicket))
        lines[i] = 0u;
    for (int i = ln; i < kDsWords; i += 32)
      ds_word(arena, i)[0] = 0u;
  }
  static_assert(int(kCntOwnerTicket) < kCntPerCall && int(kCntExit) >= kCntPerCall,
                "OWNER's ticket line is a per-call line; the exit counter is not reset");
}

// ---- MMA-issuing warp (warp kConsumerWarps + 2): the whole warp waits, one elected lane issues
// each stage: the data (full[b]) and the consumers' preparation of the stage's TMEM A / sfa staging
// buffer (ready; the same index as b), then the scale-factor copies, the stage's MMAs and its one
// commit (mdone[b]); ends on the producer's kStageEnd descriptor. The stage descriptor is read
// (plain shared loads) at a unit's first stage only.
__device__ __forceinline__ void ds_issuer(uint8_t *smem) {
  mbar_wait(smem_u32(&gd_norm_bar),
            0u); // TMEM allocated (after NORM, before gd_norm_bar) and the pool free
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gd_tmem);
  const uint32_t pool = smem_u32(smem);
  const uint32_t full_s = smem_u32(gd_bar), mdone_s = full_s + 2u * kDsBarStride,
                 ready_s = smem_u32(gd_ready);
  const uint32_t sfa0 = smem_u32(smem + kDsSfaOff);
  // ta / tph: the TMEM A / sfa staging buffer of the CTA's stage and its phase (GU and Down stages
  // in one count, as the consumers'); b / ph: the ring buffer and its phase.
  uint32_t ta = 0u, tph = 0u, gn = 0u; // gn: the CTA's GU stages
  const auto next_ta = [&]() {
    if (++ta == uint32_t(kDsTa)) {
      ta = 0u;
      tph ^= 1u;
    }
  };
  // The stage descriptors of ring buffer b (B rows, SFB) and of sfa staging slot ta: the buffer-0 /
  // slot-0 descriptors plus b (ta) times the buffer (slot) stride in the 16-B start-address field
  // (the pool lies below 256 KB: no carry out of the field), for the GU ring and the Down ring.
  static_assert(kDsSmemBytes + 32768u < (1u << 18) && kDsBufBytes % 16u == 0u &&
                    kDnBufBytes % 16u == 0u && kDsSfaStageBytes % 16u == 0u,
                "smem descriptors of the rings by offset (every shared address below 256 KB)");
  const uint64_t sfadesc0 = tc_desc(sfa0, 0u, 128u);
  // GU stages on the GU ring until its switch descriptor.
  {
    const uint64_t gbdesc0 = tc_desc(pool + kDsOffB, 128u, kDsGuBBlk),
                   gsfbdesc0 = tc_desc(pool + kDsOffSfb, 0u, 128u);
    uint32_t b = 0u, ph = 0u;
    uint32_t left = 0u; // the current unit's stages still to issue: its descriptor is read at its
                        // first stage only
    int w = 0;
#pragma unroll 1
    for (;;) {
      mbar_wait(full_s + 8u * b, ph);
      bool acc0 = true; // a unit's later stages accumulate
      if (left == 0u) {
        const volatile uint32_t *sd = reinterpret_cast<const volatile uint32_t *>(&gd_stage[b]);
        const uint32_t kw = sd[0];
        if ((kw & 0xffffu) == kStageSwitch)
          break;
        w = int(sd[1]);
        acc0 = sd[2] != 0u;
        left = kw >> 16;
      }
      --left;
      mbar_wait(ready_s + 8u * ta, tph);
      tc_fence_after();
      const uint64_t boff = uint64_t(b * (kDsBufBytes >> 4));
      const int atoms = w > 128 ? 2 : 1;
      const uint32_t sstride = w > 128 ? 8u : 4u;
      if (elect_one()) {
        ds_issue1<kDsGuSteps>(tmem + kDsAccCol, tmem + kDsACol + kDsABuf * ta, gbdesc0 + boff, w,
                              tmem + kDsSfaCol + 8u * ta, tmem + kDsSfbCol + 16u * ta, sstride,
                              sfadesc0 + uint64_t(ta * (kDsSfaStageBytes >> 4)), gsfbdesc0 + boff,
                              atoms, acc0);
        // One commit per stage: the GU ring buffer and the TMEM A / sfa buffer of a GU stage are
        // the same index (both count the CTA's GU stages modulo kDsBufs == kDsTa), so the consumers
        // wait on mdone[b] as well.
        tc_commit_1(mdone_s + 8u * b);
      }
      // Descriptor-consumed edge: every lane's generic reads of this slot's stage descriptor
      // precede lane 0's release arrival on mdone[b] (its second arrival; the commit is the first),
      // so the producer's mdone wait before it rewrites slot b also orders those reads (a
      // tcgen05.commit alone does not release generic reads).
      __syncwarp();
      if ((threadIdx.x & 31u) == 0u)
        mbar_arrive(mdone_s + 8u * b);
      next_ta();
      ++gn;
      if (++b == uint32_t(kDsBufs)) {
        b = 0u;
        ph ^= 1u;
      }
    }
  }
  // Down stages on the Down ring until its end descriptor.
  {
    uint32_t b = 0u, ph = 0u;
    // The Down ring's TMEM A / sfa buffer dt = Down stage gd % kDnTa, its use U = the buffer's GU
    // uses + gd / kDnTa: bit dt of gpar = the parity of buffer dt's GU uses.
    uint32_t gpar = 0u;
#pragma unroll
    for (uint32_t i = 0; i < uint32_t(kDnTa); ++i)
      gpar |= (ds_gu_uses(gn, i) & 1u) << i;
    uint32_t left = 0u; // the current unit's stages still to issue: its descriptor is read at its
                        // first stage only
    int w = 0;
    // The Down ring's buffer-0 descriptors (sfa staging slot dt from sfadesc0 above).
    const uint64_t bdesc0 = tc_desc(pool, 128u, kDsDnBBlk),
                   sfbdesc0 = tc_desc(pool + kDnOffSfb, 0u, 128u);
#pragma unroll 1
    for (uint32_t gd = 0;; ++gd) {
      const uint32_t dt = gd % uint32_t(kDnTa), upar = ((gpar >> dt) ^ (gd / uint32_t(kDnTa))) & 1u;
      mbar_wait(ds_dn_full_bar(b), ph);
      bool acc0 = true;
      if (left == 0u) {
        const uint32_t desc = *reinterpret_cast<const volatile uint32_t *>(ds_dn_desc(b));
        if ((desc & 0xffu) == kStageEnd)
          break;
        w = int((desc >> 8) & 0xfffu);
        acc0 = ((desc >> 20) & 1u) != 0u;
        left = desc >> 24;
      }
      --left;
      mbar_wait(ready_s + 8u * dt, upar);
      tc_fence_after();
      const uint64_t boff = uint64_t(b * (kDnBufBytes >> 4));
      const int atoms = w > 128 ? 2 : 1;
      const uint32_t sstride = w > 128 ? 8u : 4u;
      if (elect_one()) {
        ds_issue1<kDsDnSteps>(tmem + kDsAccCol, tmem + kDnACol + kDnABuf * dt, bdesc0 + boff, w,
                              tmem + kDnSfaCol + 8u * dt, tmem + kDnSfbCol + 16u * dt, sstride,
                              sfadesc0 + uint64_t(dt * (kDsSfaStageBytes >> 4)), sfbdesc0 + boff,
                              atoms, acc0);
        // One commit per stage: the Down ring buffer and the Down TMEM A / sfa buffer are the same
        // index (Down stage modulo kDnBufs == kDnTa), so the consumers wait on the Down mdone[b] as
        // well.
        tc_commit_1(ds_dn_mdone_bar(b));
      }
      // Descriptor-consumed edge (as in the GU loop): lane 0's release arrival on the Down mdone[b]
      // after every lane's descriptor reads; the producer rewrites slot b only after that mdone
      // phase.
      __syncwarp();
      if ((threadIdx.x & 31u) == 0u)
        mbar_arrive(ds_dn_mdone_bar(b));
      if (++b == uint32_t(kDnBufs)) {
        b = 0u;
        ph ^= 1u;
      }
    }
  }
}

// ---- GU unit (all consumer threads) -------------------------------------------------------------
__device__ __forceinline__ void ds_gu_unit(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t u, uint8_t *smem, int tid, int lane, int warp,
                                           uint32_t tmem, uint32_t &gs) {
  const int n = a.tokens;
  const DsGu g = ds_gu_of(u);
  const DsTile tl = ds_tile(n, g.j);
  const uint32_t mdone_s = smem_u32(gd_bar) + 2u * kDsBarStride;
  const uint32_t ready_s = smem_u32(gd_ready);
  const int q4 = warp & 3, sub = warp >> 2;
  const int jt =
      2 * q4 + sub; // this warp's 16-row tile: TMEM lanes 16 jt .. + 15 (its lane quarter q4)
  // The weights of this warp's 16-row tile jt (7 fragments: lane l's 16 B of each, the register
  // layout of the MMA's A fragments) and its 112-B scale panel (lanes 0..7): global -> registers in
  // three register sets (stage s + 3 is loaded into the set stage s was staged from, so a stage's
  // loads are in flight while the two stages before it are staged: the first read of a weight page
  // comes from HBM), then TMEM A buffer gs % kDsTa (tcgen05.st) and the sfa staging; the stage's B
  // rows reach the issuer through the ring (full[b]).
  uint4 fa[kDsGuSteps], fb[kDsGuSteps], fc[kDsGuSteps];
  uint32_t qa[4] = {0u, 0u, 0u, 0u}, qb[4] = {0u, 0u, 0u, 0u}, qc[4] = {0u, 0u, 0u, 0u};
  static_assert(kDsGuStagesPerPage == 8, "eight GU stages per K page");
  const uint8_t *const page0 =
      ds_gu_page(a, g.mt, jt, 0); // K page kp of the tile at page0 + 4 kp pages (mode 7)
  const auto load_w = [&](int s, uint4(&fn)[kDsGuSteps], uint32_t (&pn)[4]) {
    const uint8_t *page = page0 + size_t(s >> 3) * (4u * size_t(kGuPageBytes));
    const int q = s & 7;
    const uint8_t *frag = page + size_t(q) * kDsGuFragBytes + size_t(lane) * 16u;
#pragma unroll
    for (int st = 0; st < kDsGuSteps; ++st)
      fn[st] = ldg_nc_128(frag + size_t(st) * kFragBytes);
    if (lane < 8) {
      const uint8_t *ps = page + kDsGuPageScaleOff + size_t(q) * kDsGuPanelBytes;
      const uint2 x = ldg_nc_64(ps + size_t(lane) * 8u);
      pn[0] = x.x;
      pn[1] = x.y;
      pn[2] = ldg_nc_32(ps + 64u + size_t(lane) * 4u);
      pn[3] = ldg_nc_16(ps + 96u + size_t(lane) * 2u);
    }
  };
  // Stage s from a register set (its loads were issued three stages earlier); the loop reloads the
  // set afterwards.
  const auto stage = [&](int s, const uint4(&f)[kDsGuSteps], const uint32_t (&pw)[4]) {
    const uint32_t ta = gs % uint32_t(kDsTa);
    const uint32_t sfa_stage = smem_u32(smem + kDsSfaOff) + ta * kDsSfaStageBytes;
    // SFA words of tile jt's rows lane (low bytes) and lane + 8 (high bytes) from its panel (lanes
    // 0..7; step st's word is half st & 1 of pw[st / 2]: the low bytes of steps 4 qq .. 4 qq + 3
    // are bytes 0, 2, 4, 6 of {pw[2 qq], pw[2 qq + 1]}, the high bytes 1, 3, 5, 7; step 7's bytes
    // are zero: pw[3] is a zero-extended 16-bit load), formed before the buffer wait (register-only
    // work).
    const uint32_t s0l = prmt_b32(pw[0], pw[1], 0x6420u), s0h = prmt_b32(pw[0], pw[1], 0x7531u);
    const uint32_t s1l = prmt_b32(pw[2], pw[3], 0x6420u), s1h = prmt_b32(pw[2], pw[3], 0x7531u);
    if (gs >= uint32_t(kDsTa)) {
      // Stage gs - kDsTa's MMAs and scale copies are complete (its commit on mdone[ta]: ring buffer
      // == TMEM buffer for GU stages): TMEM A / SF buffer ta and sfa staging ta are free.
      mbar_wait(mdone_s + 8u * ta, ((gs / uint32_t(kDsTa)) - 1u) & 1u);
      tc_fence_after();
    }
    {
      const uint32_t taddr = tmem + (uint32_t(16 * jt) << 16) + kDsACol + kDsABuf * ta;
      tc_st_mx2(taddr + 0u, f[0], f[1]);
      tc_st_mx2(taddr + 16u, f[2], f[3]);
      tc_st_mx2(taddr + 32u, f[4], f[5]);
      tc_st_mx1(taddr + 48u, f[6]);
    }
    if (lane < 8) {
      // The SFA words into the sfa staging (set qq = steps 4 qq .. 4 qq + 3) while the TMEM stores
      // run; the writer lanes' generic smem stores -> async proxy (the issuer's tcgen05.cp reads
      // them after the ready barrier).
      const uint32_t c = uint32_t(jt >> 1), l0 = 16u * uint32_t(jt & 1) + uint32_t(lane);
      sts_u32(sfa_stage + l0 * 16u + c * 4u, s0l);
      sts_u32(sfa_stage + (l0 + 8u) * 16u + c * 4u, s0h);
      sts_u32(sfa_stage + 512u + l0 * 16u + c * 4u, s1l);
      sts_u32(sfa_stage + 512u + (l0 + 8u) * 16u + c * 4u, s1h);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    // TMEM stores retired; this warp's part of TMEM A / sfa staging buffer ta (the issuer waits all
    // 8).
    tc_wait_st();
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(ready_s + 8u * ta);
    ++gs;
  };
  load_w(g.s0, fa, qa);
  if (g.s0 + 1 < g.s1)
    load_w(g.s0 + 1, fb, qb);
  if (g.s0 + 2 < g.s1)
    load_w(g.s0 + 2, fc, qc);
#pragma unroll 1
  for (int s = g.s0; s < g.s1; s += 3) {
    stage(s, fa, qa);
    if (s + 3 < g.s1)
      load_w(s + 3, fa, qa);
    if (s + 1 < g.s1) {
      stage(s + 1, fb, qb);
      if (s + 4 < g.s1)
        load_w(s + 4, fb, qb);
    }
    if (s + 2 < g.s1) {
      stage(s + 2, fc, qc);
      if (s + 5 < g.s1)
        load_w(s + 5, fc, qc);
    }
  }
  // Arrival rank of this split on the tile's split word, taken while the unit's last MMAs run (a
  // relaxed RMW: it only decides which split reduces; the data word orders the partials). Published
  // to the consumers after the barrier below. The last split acquires the other splits' partials
  // (the data word) and issues its first partial loads before it waits for its own last MMAs, so
  // their L2 latency overlaps the MMA tail; the other splits wait for the MMAs and store their
  // partials.
  if (tid == 0) {
    const uint32_t rank = atomicAdd(ds_split_word(arena, g.j, g.mt), 1u);
    // The data word's first poll is issued right behind the rank RMW (it does not depend on its
    // result), so the two L2 round trips overlap; only the last split uses it (relaxed poll >= 2,
    // then fence.acquire.gpu).
    const uint32_t *dw = ds_data_word(arena, g.j, g.mt);
    uint32_t dv = ld_relaxed_gpu(dw);
    if (rank == uint32_t(kDsGuKs - 1)) {
      while (static_cast<int32_t>(dv - uint32_t(kDsGuKs - 1)) < 0) {
        __nanosleep(32);
        dv = ld_relaxed_gpu(dw);
      }
      fence_acquire_gpu();
    }
    gd_word = rank;
  }
  consumer_sync();
  const bool last = gd_word == uint32_t(kDsGuKs - 1);
  const auto wait_mma = [&]() {
    const uint32_t gl = gs - 1u;
    mbar_wait(mdone_s + 8u * (gl % uint32_t(kDsBufs)), (gl / uint32_t(kDsBufs)) & 1u);
    tc_fence_after();
  };
  const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
  const int row = 32 * q4 + lane;
  // The tile's partials: split sp at part + sp kDsGuPartSplit, element (column c, row r) at c * 128
  // + r.
  float *part = reinterpret_cast<float *>(arena + ds_gu_part_off(g.j)) +
                size_t(g.mt * kDsGuKs) * kDsGuPartSplit;
  const int ng = (tl.w + 31) / 32; // 32-token column groups of the tile
  if (!last) {
    wait_mma();
    // This split's FP32 partial as [column quad][128 rows][4] (16-B stores; a warp's 32 rows of one
    // quad are one 512-B run), released on the tile's data word; the split leaves without waiting
    // for the others.
    float4 *mine = reinterpret_cast<float4 *>(part + size_t(g.ks) * kDsGuPartSplit) + row;
#pragma unroll 1
    for (int c = sub; c < ng; c += 2) {
      float v[32];
      tc_ld32(acc_lane + uint32_t(32 * c), v);
      tc_wait_ld();
#pragma unroll
      for (int q = 0; q < 8; ++q)
        __stcg(mine + size_t(8 * c + q) * 128u,
               make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]));
    }
    tc_fence_before();
    consumer_sync();
    if (tid == 0) {
      // Every thread's partial stores precede the release (the barrier above).
      ds_post_release(192 + g.j * kDsGuTiles + g.mt); // ds_data_word(g.j, g.mt)
      mbar_arrive(ds_early_bar());
    }
    return;
  }
  // The last split: the other splits' partials (acquired above by tid 0 before the barrier: they
  // never wait before releasing), then the whole tile's epilogue. Phase 1: thread = (TMEM row 32 q4
  // + lane, column groups c = sub, sub + 2, ..): the three partials summed in split order (its own
  // from TMEM, the others from L2), gate / up of a channel paired across lanes l, l ^ 8 (the gate
  // lane evaluates tokens 0..15 of the group, the up lane tokens 16..31), h into the staging
  // hs[token][kDsHsPitch] at the stage pool's start (every stage of the unit is consumed: its MMAs
  // completed, and the producer copies nothing into the pool before this task is freed).
  float *hs = reinterpret_cast<float *>(smem);
  const bool up_lane = (lane & 8) != 0;
  const int ch = 16 * q4 + 8 * (lane >> 4) + (lane & 7); // the pair's channel among the tile's 64
  const int oa = g.ks == 0 ? 1 : 0, ob = g.ks == 2 ? 1 : 2; // the other two splits, in split order
  const float4 *pa = reinterpret_cast<const float4 *>(part + size_t(oa) * kDsGuPartSplit) + row;
  const float4 *pb = reinterpret_cast<const float4 *>(part + size_t(ob) * kDsGuPartSplit) + row;
  // The other splits' columns of group c (x, y; 16-B loads of the quad layout), loaded one group
  // ahead: the loads of group c + 2 are issued once group c's sums have consumed x, y, so they are
  // in flight during its activations.
  float x[32], y[32];
  const auto ldxy = [&](int c) {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float4 xv = __ldcg(pa + size_t(8 * c + q) * 128u),
                   yv = __ldcg(pb + size_t(8 * c + q) * 128u);
      x[4 * q] = xv.x, x[4 * q + 1] = xv.y, x[4 * q + 2] = xv.z, x[4 * q + 3] = xv.w;
      y[4 * q] = yv.x, y[4 * q + 1] = yv.y, y[4 * q + 2] = yv.z, y[4 * q + 3] = yv.w;
    }
  };
  if (sub < ng)
    ldxy(sub);
  wait_mma(); // the unit's last MMAs (its TMEM accumulator) complete, while the loads above are in
              // flight
#pragma unroll 1
  for (int c = sub; c < ng; c += 2) {
    float s[32];
    tc_ld32(acc_lane + uint32_t(32 * c), s);
    tc_wait_ld();
    // (p0 + p1) + p2 with p_ks = s (the addition commutes: (s + x) + y for ks 0 / 1, (x + y) + s
    // for ks 2). (f32x2 pairs: the same RN sums per element, in the same order.)
    if (g.ks == 2) {
#pragma unroll
      for (int i = 0; i < 32; i += 2)
        asm("{ .reg .b64 ss, xx, yy;\n"
            "  mov.b64 ss, {%0, %1};\n"
            "  mov.b64 xx, {%2, %3};\n"
            "  mov.b64 yy, {%4, %5};\n"
            "  add.rn.f32x2 xx, xx, yy;\n"
            "  add.rn.f32x2 ss, xx, ss;\n"
            "  mov.b64 {%0, %1}, ss;\n"
            "}"
            : "+f"(s[i]), "+f"(s[i + 1])
            : "f"(x[i]), "f"(x[i + 1]), "f"(y[i]), "f"(y[i + 1]));
    } else {
#pragma unroll
      for (int i = 0; i < 32; i += 2)
        asm("{ .reg .b64 ss, xx, yy;\n"
            "  mov.b64 ss, {%0, %1};\n"
            "  mov.b64 xx, {%2, %3};\n"
            "  mov.b64 yy, {%4, %5};\n"
            "  add.rn.f32x2 ss, ss, xx;\n"
            "  add.rn.f32x2 ss, ss, yy;\n"
            "  mov.b64 {%0, %1}, ss;\n"
            "}"
            : "+f"(s[i]), "+f"(s[i + 1])
            : "f"(x[i]), "f"(x[i + 1]), "f"(y[i]), "f"(y[i + 1]));
    }
    // (Group c's lines of the other two partials are dead after these sums: they are discarded
    // after phase 2b.)
    if (c + 2 < ng)
      ldxy(c + 2);
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      // The gate lane sends its gate of tokens 16 + i, 17 + i and receives the up of tokens i, i +
      // 1; the up lane the reverse; the pair's two activations on f32x2. The pairs rounded to BF16
      // before the exchange (the activation's first step, the same RN conversions), so one packed
      // word crosses the lane pair per token pair.
      const uint32_t pa = pack_bf16x2(s[i], s[i + 1]), pb = pack_bf16x2(s[16 + i], s[17 + i]);
      const uint32_t own = up_lane ? pb : pa;
      const uint32_t recv = __shfl_xor_sync(0xffffffffu, up_lane ? pa : pb, 8);
      float h0, h1;
      gu_activation_x2p(up_lane ? recv : own, up_lane ? own : recv, h0, h1);
      const int t0 = 32 * c + (up_lane ? 16 + i : i);
      hs[t0 * kDsHsPitch + ch] = h0;
      hs[(t0 + 1) * kDsHsPitch + ch] = h1;
    }
  }
  consumer_sync();
  const int e = g.mt / (kDsGuTiles / 4), mte = g.mt % (kDsGuTiles / 4);
  // Phase 2a: MXFP8(h) of (token t, quant group qg = channels 32 qg .. + 31): codes into the Down B
  // rows, the scale byte in cp format (a warp's lanes take consecutive tokens of one group).
#pragma unroll 1
  for (int task = tid; task < 2 * tl.w; task += kConsumerThreads) {
    const int qg = task / tl.w, t = task - qg * tl.w;
    if (t < tl.cnt) {
      float f[32];
      // amax over four independent partial maxima (max is exact: the same value as the serial
      // chain).
      float am[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        f[i] = hs[t * kDsHsPitch + 32 * qg + i];
        am[i & 3] = fmaxf(am[i & 3], fabsf(f[i]));
      }
      const float amax = fmaxf(fmaxf(am[0], am[1]), fmaxf(am[2], am[3]));
      const int ex = mx_exponent_f32_value(amax);
      const float mul = mx_scale_mul(ex);
      const uint32_t mask = qmx_payload_mask(ex);
      uint32_t w8[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // f x 2^-ex on f32x2 pairs (the same RN products per element).
        float y[4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
          asm("{ .reg .b64 xx, mm, pp;\n"
              "  mov.b64 xx, {%2, %3};\n"
              "  mov.b64 mm, {%4, %4};\n"
              "  mul.rn.f32x2 pp, xx, mm;\n"
              "  mov.b64 {%0, %1}, pp;\n"
              "}"
              : "=f"(y[2 * h]), "=f"(y[2 * h + 1])
              : "f"(f[4 * i + 2 * h]), "f"(f[4 * i + 2 * h + 1]), "f"(mul));
        const uint32_t p01 = e4m3x2_from_f32(y[0], y[1]);
        const uint32_t p23 = e4m3x2_from_f32(y[2], y[3]);
        w8[i] = (p01 | (p23 << 16)) & mask;
      }
      const int kd = kRoutedF * e + 64 * mte + 32 * qg; // Down K index of the group's first channel
      const int sd = kd / kDsDnStageK, kin = kd - sd * kDsDnStageK;
      uint8_t *dst = arena + kDsHb + size_t(tl.j) * kDsHbTile +
                     (size_t(sd) * size_t(kDsWCap / 8) + size_t(t / 8)) * kDsDnBBlk +
                     size_t(kin / 16) * 128u + size_t(t & 7) * 16u;
      *reinterpret_cast<uint4 *>(dst) = make_uint4(w8[0], w8[1], w8[2], w8[3]);
      *reinterpret_cast<uint4 *>(dst + 128) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
      const int gk = kin / 32;
      arena[kDsSfbDn +
            ((size_t(tl.j * kDsDnStages + sd) * 2 + size_t(t >> 7)) * 2 + size_t(gk >> 2)) * 512u +
            size_t(t & 31) * 16u + size_t((t >> 5) & 3) * 4u + size_t(gk & 3)] =
          uint8_t(mx_scale_byte(ex));
    }
  }
  // The tile's Down image and scales are complete: every thread's stores of them precede tid 0's
  // release of its expert word (the barrier). The h records below are an output for the validation
  // of the MoE numerics; no phase of this kernel reads them.
  consumer_sync();
  if (tid == 0) {
    // The expert word of this tile's channels, released by tid 0 itself (red.release.gpu behind the
    // barrier that follows every thread's Down-image / SFB stores; cumulative): the Down units of
    // the N tile wait for it, so it does not take the publisher mailbox's extra hop; warp 0's fence
    // stall falls on the h records below.
    red_release_gpu_add(ds_hx_word(arena, g.j, g.mt / kDsGuTilesPerExpert), 1u);
    mbar_arrive(ds_early_bar()); // the producer may claim the next ticket (it copies only after
                                 // this task's tfree)
  }
  // Phase 2b: the h records of (token t, record rec of the tile's 24: 16-channel chunk P = rec / 6,
  // record r = rec % 6 holding channels 16 P + 3 r .. + 2, one for r = 5), FP32. Thread tid < 240
  // keeps record rec = tid % 24 and takes tokens tid / 24, + 10, .. (pointer steps only).
  if (tid < 240) {
    const int rec = tid % 24, P = rec / 6, r = rec - 6 * P;
    const float *src = hs + (tid / 24) * kDsHsPitch + 16 * P + 3 * r;
    uint8_t *dst = arena + mab::hrec_off(tl.t0 + tid / 24, e) + size_t((4 * mte + P) * 6 + r) * 16;
    // Two tokens per iteration (t, t + 10): both records' staging reads before their two stores (a
    // store is an ordered asm statement, so reads after it would wait for it).
#pragma unroll 1
    for (int t = tid / 24; t < tl.cnt; t += 20) {
      // channels 16 P + 3 r .. + 2 of the chunk (one for r = 5)
      const bool two = t + 10 < tl.cnt;
      const float a0 = src[0], a1 = r < 5 ? src[1] : 0.f, a2 = r < 5 ? src[2] : 0.f;
      float b0 = 0.f, b1 = 0.f, b2 = 0.f;
      if (two) {
        const float *s2 = src + 10 * kDsHsPitch;
        b0 = s2[0];
        b1 = r < 5 ? s2[1] : 0.f;
        b2 = r < 5 ? s2[2] : 0.f;
      }
      routed_act_store(dst, a0, a1, a2, epoch);
      if (two)
        routed_act_store(dst + 10 * m3moe::arena::kActRoutedTok, b0, b1, b2, epoch);
      src += 20 * kDsHsPitch;
      dst += 20 * m3moe::arena::kActRoutedTok;
    }
  }
  // Deferred discard: the other two splits' partial lines of the tile (column quads 0 .. 8 ng
  // - 1, 128 rows each: 16 ng KB contiguous per split) are dead: phase 1's loads were their only
  // read in the call and every thread's values were consumed before the barrier that ended phase 1.
  // Thread tid drops lines tid, tid + 256, .. (no write-back to HBM), here instead of inside phase
  // 1's column-group loop (off the path to the expert-word release). The same for every tile width
  // (no width threshold).
  {
    const uint8_t *pa0 = reinterpret_cast<const uint8_t *>(part + size_t(oa) * kDsGuPartSplit);
    const uint8_t *pb0 = reinterpret_cast<const uint8_t *>(part + size_t(ob) * kDsGuPartSplit);
    const int lines = 128 * ng; // 128-B lines per split region: 8 ng quads x 128 rows x 16 B
#pragma unroll 1
    for (int i = tid; i < lines; i += kConsumerThreads) {
      discard_l2_line(pa0 + size_t(i) * 128u);
      discard_l2_line(pb0 + size_t(i) * 128u);
    }
  }
  // The staging's generic accesses precede the next unit's bulk copies into the pool (async proxy):
  // through this barrier and tid 0's tfree arrival; the proxy fence is the producer's, after its
  // tfree wait. (The tcgen05 fence before this barrier is the unit's last.)
  tc_fence_before();
  consumer_sync();
}

// ---- Down unit (all consumer threads) -----------------------------------------------------------
// Boundary helper task k (FIN tickets 0 .. kBndTasks - 1): boundary b = k % 6 + 1 of owner
// slice o = k / 6 (between tile-0 Down blocks 7 o + b - 1 and 7 o + b). When its 128-B destination
// line (records ls .. ls + 7, the line that contains slice row 128 b) is shared by the two blocks,
// tid 0 waits for both blocks' arrivals on the boundary word (relaxed poll >= 2, fence.acquire.gpu;
// each block arrived with red.release.gpu after the barrier that follows its rows of the line in
// partial slot 0), then the CTA writes the whole line of every tile-0 token from both blocks' rows
// (lane group k = tid & 7 takes record ls + k, tokens tid / 8 + 32 i). The line phase is the same
// for every owner slice (every arena has the same layout), so the geometry is the upper block's
// ds_t0-style computation.
constexpr int kBndTasks = kWorld * (kDsDnBlocksPerSlice - 1);
__device__ __forceinline__ void ds_bnd_help(const Args &a, uint8_t *arena, uint32_t epoch, int task,
                                            int tid) {
  const int o = task / (kDsDnBlocksPerSlice - 1), b = task % (kDsDnBlocksPerSlice - 1) + 1;
  const DsTile tl = ds_tile(a.tokens, 0);
  uint8_t *peer = a.peers[o];
  const int sh =
      int((reinterpret_cast<uintptr_t>(peer + mab::inbox1_off(epoch, a.rank, tl.t0, 0)) >> 4) & 7u);
  const int rb = 128 * b;            // the boundary row of the slice
  const int r = rb / 3;              // the record that contains it
  const int ls = r - ((r + sh) & 7); // its line's first record
  if (!(3 * ls < rb))
    return; // the line starts exactly at the boundary: each block wrote its own lines
  if (tid == 0) {
    const uint32_t *w = ds_bnd_word(arena, 0, o, b);
    while (ld_relaxed_gpu(w) < 2u)
      __nanosleep(32);
    fence_acquire_gpu();
  }
  consumer_sync();
  constexpr size_t kTokF = mab::kPartialTok / 4; // floats per token of the partial region
  const int k = tid & 7, t0 = tid >> 3;
  const float *pr = reinterpret_cast<const float *>(arena + mab::partial_off(tl.t0 + t0, 0)) +
                    o * kOwnerRows + 3 * (ls + k);
  uint8_t *dst = peer + mab::inbox1_off(epoch, a.rank, tl.t0 + t0, ls + k);
  static_assert(kConsumerThreads / 8 == 32 && kDsWCap <= 8 * 32,
                "eight tokens per thread cover the tile");
  float v[8][3];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const bool ok = t0 + 32 * i < tl.cnt;
    const float *p = pr + size_t(32 * i) * kTokF;
    v[i][0] = ok ? __ldcg(p) : 0.f;
    v[i][1] = ok ? __ldcg(p + 1) : 0.f;
    v[i][2] = ok ? __ldcg(p + 2) : 0.f;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
    if (t0 + 32 * i < tl.cnt)
      st_rec(dst + size_t(32 * i) * kDsInbox1TokStride, __float_as_uint(v[i][0]),
             __float_as_uint(v[i][1]), __float_as_uint(v[i][2]), epoch);
}

__device__ __forceinline__ void ds_dn_unit(const Args &a, uint8_t *arena, uint32_t epoch,
                                           uint32_t u, uint8_t *smem, int tid, int lane, int warp,
                                           uint32_t tmem, uint32_t &gs, uint32_t gn) {
  const int n = a.tokens;
  const DsDn d = ds_dn_of(u, a.rank);
  const DsTile tl = ds_tile(n, d.j);
  const uint32_t mdone_s = smem_u32(gd_bar) + 2u * kDsBarStride;
  const uint32_t ready_s = smem_u32(gd_ready);
  // Warp w stages 16-row tile jt = 2 (w & 3) + (w >> 2) of the block (TMEM lanes 16 jt .. + 15, its
  // lane quarter): page 2 pb + jt / 4, tile jt % 4 of the page; its 5 fragments of the stage's K
  // half and its 80-B scale panel (lanes 0..7), global -> registers in four register sets (stage sd
  // + 4 is loaded into the set stage sd was staged from), then the Down ring's TMEM A buffer (Down
  // stage) % kDnTa and its sfa staging slot.
  const int jt = 2 * (warp & 3) + (warp >> 2);
  uint4 fa[kDsDnSteps], fb[kDsDnSteps], fc[kDsDnSteps], fd[kDsDnSteps];
  uint32_t pa[3] = {0u, 0u, 0u}, pb[3] = {0u, 0u, 0u}, pc[3] = {0u, 0u, 0u}, pd[3] = {0u, 0u, 0u};
  // Stage sd's page: expert sd / 4, K half (sd % 4) / 2 of the tile's 64-row page (ds_dn_page),
  // from the unit's base.
  const uint8_t *const dpage0 = ds_dn_page(a, d.pb, jt >> 2, 0);
  const auto load_w = [&](int sd, uint4(&fn)[kDsDnSteps], uint32_t (&pn)[3]) {
    const uint8_t *page = dpage0 + size_t(sd >> 2) * kDownExpertBytes +
                          size_t((sd >> 1) & 1) * size_t(kDownPageBytes);
    const int t4 = jt & 3, p = sd % 2;
    const uint8_t *frag =
        page + size_t(t4) * (2u * kDsDnFragBytes) + size_t(p) * kDsDnFragBytes + size_t(lane) * 16u;
#pragma unroll
    for (int st = 0; st < kDsDnSteps; ++st)
      fn[st] = ldg_nc_128(frag + size_t(st) * kFragBytes);
    if (lane < 8) {
      const uint8_t *ps = page + kDsDnPageScaleOff + size_t(2 * t4 + p) * kDsDnPanelBytes;
      const uint2 x = ldg_nc_64(ps + size_t(lane) * 8u);
      pn[0] = x.x;
      pn[1] = x.y;
      pn[2] = ldg_nc_16(ps + 64u + size_t(lane) * 2u);
    }
  };
  // Stage sd from register set (fn, pn); the loop then reloads that set with stage sd + 4.
  const auto stage = [&](int sd, const uint4(&f)[kDsDnSteps], const uint32_t (&pw)[3]) {
    // The Down ring's buffer ta = Down stage % kDnTa, its use U continuing the GU stages' uses of
    // the buffer.
    const uint32_t gd = gs - gn, ta = gd % uint32_t(kDnTa);
    const uint32_t use = ds_gu_uses(gn, ta) + gd / uint32_t(kDnTa);
    const uint32_t sfa_stage = smem_u32(smem + kDsSfaOff) + ta * kDsSfaStageBytes;
    // SFA words of tile jt's rows lane / lane + 8 from its 80-B panel (lanes 0..7; steps 0..3 in
    // pw[0], pw[1], step 4 in pw[2]'s low 16 bits): set 0 = steps 0..3, set 1 = step 4; formed
    // before the buffer wait.
    const uint32_t s0l = prmt_b32(pw[0], pw[1], 0x6420u), s0h = prmt_b32(pw[0], pw[1], 0x7531u);
    const uint32_t s1l = pw[2] & 0xffu, s1h = (pw[2] >> 8) & 0xffu;
    if (gd >= uint32_t(kDnTa)) {
      // Down stage gd - kDnTa's MMAs and scale copies are complete (its commit on the Down
      // mdone[ta]: ring buffer == TMEM buffer for Down stages); a buffer's earlier GU uses
      // completed before the CTA's first Down stage.
      mbar_wait(ds_dn_mdone_bar(ta), ((gd / uint32_t(kDnTa)) - 1u) & 1u);
      tc_fence_after();
    }
    {
      const uint32_t taddr = tmem + (uint32_t(16 * jt) << 16) + kDnACol + kDnABuf * ta;
      tc_st_mx2(taddr + 0u, f[0], f[1]);
      tc_st_mx2(taddr + 16u, f[2], f[3]);
      tc_st_mx1(taddr + 32u, f[4]);
    }
    if (lane < 8) {
      // The SFA words into the sfa staging while the TMEM stores run; the writer lanes' generic
      // smem stores -> async proxy.
      const uint32_t c = uint32_t(jt >> 1), l0 = 16u * uint32_t(jt & 1) + uint32_t(lane);
      sts_u32(sfa_stage + l0 * 16u + c * 4u, s0l);
      sts_u32(sfa_stage + (l0 + 8u) * 16u + c * 4u, s0h);
      sts_u32(sfa_stage + 512u + l0 * 16u + c * 4u, s1l);
      sts_u32(sfa_stage + 512u + (l0 + 8u) * 16u + c * 4u, s1h);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    tc_wait_st();
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(ready_s + 8u * ta);
    ++gs;
  };
  load_w(d.s0, fa, pa);
  if (d.s0 + 1 < d.s1)
    load_w(d.s0 + 1, fb, pb);
  if (d.s0 + 2 < d.s1)
    load_w(d.s0 + 2, fc, pc);
  if (d.s0 + 3 < d.s1)
    load_w(d.s0 + 3, fd, pd);
#pragma unroll 1
  for (int sd = d.s0; sd < d.s1; sd += 4) {
    stage(sd, fa, pa);
    if (sd + 4 < d.s1)
      load_w(sd + 4, fa, pa);
    if (sd + 1 < d.s1) {
      stage(sd + 1, fb, pb);
      if (sd + 5 < d.s1)
        load_w(sd + 5, fb, pb);
    }
    if (sd + 2 < d.s1) {
      stage(sd + 2, fc, pc);
      if (sd + 6 < d.s1)
        load_w(sd + 6, fc, pc);
    }
    if (sd + 3 < d.s1) {
      stage(sd + 3, fd, pd);
      if (sd + 7 < d.s1)
        load_w(sd + 7, fd, pd);
    }
  }
  {
    const uint32_t gl = gs - 1u - gn; // the unit's last stage on the Down ring
    mbar_wait(ds_dn_mdone_bar(gl % uint32_t(kDnBufs)), (gl / uint32_t(kDnBufs)) & 1u);
    tc_fence_after();
  }
  // FIN fused into the epilogue: m = 0.5 x the K-complete block (rows 128 pb .. + 127 = rows rho0
  // .. rho0 + 127 of owner slice o) into the staging stg[token][128] f32 at the pool's start (every
  // stage of the unit is consumed: its last mdone; the producer copies nothing into the pool before
  // this task is freed, Down depth 1), then the RS records of the tile's tokens straight to
  // owner o (FIN's values: one exact product per row).
  static_assert(kDsDnKs == 1 && uint32_t(kDsWCap) * 128u * 4u <= kDsSfaOff,
                "K-complete blocks; the staging in the pool");
  if (d.j == 0) {
    const int o = d.pb / kDsDnBlocksPerSlice, bq = d.pb - o * kDsDnBlocksPerSlice, rho0 = 128 * bq;
    float *stg = reinterpret_cast<float *>(smem);
    {
      const int q4 = warp & 3, sub = warp >> 2;
      const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
      const int rr = 32 * q4 + lane;
#pragma unroll 1
      for (int c = sub; 32 * c < tl.cnt; c += 2) {
        float v[32];
        tc_ld32(acc_lane + uint32_t(32 * c), v);
        tc_wait_ld();
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
          // RN(0.5 x acc) on f32x2 pairs (the same exact products).
          float h0, h1;
          asm("{ .reg .b64 vv, hh;\n"
              "  mov.b64 vv, {%2, %3};\n"
              "  mov.b64 hh, {%4, %4};\n"
              "  mul.rn.f32x2 vv, vv, hh;\n"
              "  mov.b64 {%0, %1}, vv;\n"
              "}"
              : "=f"(h0), "=f"(h1)
              : "f"(v[i]), "f"(v[i + 1]), "f"(0.5f));
          stg[(32 * c + i) * 128 + rr] = h0;
          stg[(32 * c + i + 1) * 128 + rr] = h1;
        }
      }
    }
    tc_fence_before();
    consumer_sync();
    // Whole destination lines. Token t's run of this rank in owner o's inbox1 has the same line
    // phase sh for every token (kInbox1Tok is a multiple of 128 B): record r starts a 128-B line
    // when (r + sh) % 8 == 0. The line that contains the slice row R = 128 b of a block boundary b
    // (1..6) is the boundary line of b: records ls_b .. ls_b + 7, rows 3 ls_b .. 3 ls_b + 23. It is
    // shared by blocks b - 1 and b unless it starts exactly at R. A block writes only the lines
    // that lie inside it (its owned records lo_own .. hi_own: whole lines, except the run's first
    // line in block 0 and its last line in block 6, which hold no other block's rows); each shared
    // boundary line is written once, whole, by the boundary's helper task (ds_bnd_help) once both
    // blocks arrived on the boundary word, from both blocks' rows of the line, which each block
    // stores into the token's partial slot 0 at their FIN rows. So every line of a run is one
    // NVLink write except the run's two edge lines.
    uint8_t *peer = a.peers[o];
    const int sh = int(
        (reinterpret_cast<uintptr_t>(peer + mab::inbox1_off(epoch, a.rank, tl.t0, 0)) >> 4) & 7u);
    const auto line_start = [&](int r) { return r - ((r + sh) & 7); };
    const int r_lo_b = rho0, r_hi_b = rho0 + 128;          // the block's boundary rows
    const int ls_lo = bq > 0 ? line_start(r_lo_b / 3) : 0; // lower boundary line (b = bq)
    const int ls_hi = bq < kDsDnBlocksPerSlice - 1 ? line_start(r_hi_b / 3)
                                                   : 0; // upper boundary line (b = bq + 1)
    const bool sh_lo = bq > 0 && 3 * ls_lo < r_lo_b;
    const bool sh_hi = bq < kDsDnBlocksPerSlice - 1 && 3 * ls_hi < r_hi_b;
    const int lo_own = bq == 0 ? 0 : (sh_lo ? ls_lo + 8 : ls_lo);
    const int hi_own = bq == kDsDnBlocksPerSlice - 1 ? moeb::kRsRecPerSlice - 1 : ls_hi - 1;
    // This block's rows of the shared lines: lower line rows r_lo_b .. 3 ls_lo + 23 (local 0 .. nlo
    // - 1), upper line rows 3 ls_hi .. r_hi_b - 1 (local hi0 .. 127); at most 23 each.
    const int nlo = sh_lo ? 3 * ls_lo + 24 - r_lo_b : 0, hi0 = sh_hi ? 3 * ls_hi - rho0 : 128;
    static_assert(kDsDnBlocksPerSlice == 7 && 3 * 8 - 1 <= 24,
                  "a boundary line holds at most 23 rows of each block");
    if (sh_lo || sh_hi) {
      // warp w: tokens w, w + 8, ..; lane l: lower-line row l (< nlo), upper-line row hi0 + l (<
      // 128)
      float *slot =
          reinterpret_cast<float *>(arena + mab::partial_off(tl.t0, 0)) + o * kOwnerRows + rho0;
      constexpr size_t kTokF = mab::kPartialTok / 4; // floats per token of the partial region
      const bool lo_ok = lane < nlo, hi_ok = hi0 + lane < 128;
#pragma unroll 1
      for (int t = warp; t < tl.cnt; t += kConsumerWarps) {
        float *dst = slot + size_t(t) * kTokF;
        const float *src = stg + t * 128;
        if (lo_ok)
          __stcg(dst + lane, src[lane]);
        if (hi_ok)
          __stcg(dst + hi0 + lane, src[hi0 + lane]);
      }
    }
    // Every thread's boundary-row stores precede tid 0's red.release.gpu arrivals on the boundary
    // words of the block's shared lines (the barrier), which are issued before the block's records
    // (so their release covers the boundary rows, not the records' peer stores); the lines
    // themselves are written by the boundary's helper task (FIN tickets 0 .. kBndTasks - 1) once
    // both blocks arrived.
    if (sh_lo || sh_hi) {
      consumer_sync();
      if (tid == 0) {
        if (sh_lo)
          red_release_gpu_add(ds_bnd_word(arena, d.j, o, bq), 1u);
        if (sh_hi)
          red_release_gpu_add(ds_bnd_word(arena, d.j, o, bq + 1), 1u);
      }
    }
    // The owned records in 32-record warp windows aligned to the destination's 128-B lines: ra =
    // the largest line start
    // <= lo_own, window w = records ra + 32 w .. + 31 of a token.
    {
      const int ra = line_start(lo_own), nwt = (hi_own - ra) / 32 + 1;
      // nwt <= 2 (at most 43 records of the block plus 7 of line phase), so warp-task v = warp + 8
      // k keeps its window w = warp % nwt (the lane's record r is fixed) and takes the tokens warp
      // / nwt + k (8 / nwt): the same records, stores and values as the (token, window)
      // enumeration, without its per-task division; the destination address steps by the inbox1
      // token stride (token-major records).
      static_assert((128 + 2) / 3 + 7 <= 64, "two 32-record windows per token at most");
      const int tstep = kConsumerWarps / nwt, w = warp % nwt;
      const int r = ra + 32 * w + lane;
      if (r >= lo_own && r <= hi_own) {
        const int i0 = 3 * r - rho0;
        const bool has2 = i0 + 2 < 128; // the slice's last record 298 = rows 894, 895 and 0
        uint8_t *dst = peer + mab::inbox1_off(epoch, a.rank, tl.t0, r);
        // Four tokens per iteration: their staging reads before their four stores (a store is an
        // ordered asm statement, so reads after it would wait for it); the remainder one by one.
        // Same records, same per-thread store order.
        int t = warp / nwt;
#pragma unroll 1
        for (; t + 3 * tstep < tl.cnt; t += 4 * tstep) {
          float v[4][3];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float *row = stg + (t + q * tstep) * 128 + i0;
            v[q][0] = row[0];
            v[q][1] = row[1];
            v[q][2] = has2 ? row[2] : 0.f;
          }
#pragma unroll
          for (int q = 0; q < 4; ++q)
            st_rec(dst + size_t(t + q * tstep) * kDsInbox1TokStride, __float_as_uint(v[q][0]),
                   __float_as_uint(v[q][1]), __float_as_uint(v[q][2]), epoch);
        }
#pragma unroll 1
        for (; t < tl.cnt; t += tstep) {
          const float *row = stg + t * 128 + i0;
          const float m2 = has2 ? row[2] : 0.f;
          st_rec(dst + size_t(t) * kDsInbox1TokStride, __float_as_uint(row[0]),
                 __float_as_uint(row[1]), __float_as_uint(m2), epoch);
        }
      }
    }
    // The staging's generic accesses precede the next unit's bulk copies into the pool (async
    // proxy): through this barrier and tid 0's tfree arrival; the proxy fence is the producer's,
    // after its tfree wait.
    consumer_sync();
    return;
  }
  // N tile 1: the partial rows 128 pb + 32 q4 + lane of the tile's tokens into slot ksd (FIN reads
  // them).
  const int q4 = warp & 3, sub = warp >> 2;
  const uint32_t acc_lane = tmem + (uint32_t(32 * q4) << 16) + kDsAccCol;
  const int row = 128 * d.pb + 32 * q4 + lane;
#pragma unroll 1
  for (int c = sub; 32 * c < tl.cnt; c += 2) {
    float v[32];
    tc_ld32(acc_lane + uint32_t(32 * c), v);
    tc_wait_ld();
    float *dst = reinterpret_cast<float *>(arena + mab::partial_off(tl.t0 + 32 * c, d.ksd)) + row;
    constexpr size_t kTokF = mab::kPartialTok / 4; // floats per token of the partial region
    static_assert(mab::kPartialTok % 4 == 0 &&
                      mab::partial_off(1, 0) - mab::partial_off(0, 0) == mab::kPartialTok,
                  "token-major partial slots");
    if (32 * c + 32 <= tl.cnt) {
#pragma unroll
      for (int i = 0; i < 32; ++i)
        __stcg(dst + size_t(i) * kTokF, v[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i)
        if (32 * c + i < tl.cnt)
          __stcg(dst + size_t(i) * kTokF, v[i]);
    }
  }
  tc_fence_before();
  consumer_sync();
  if (tid == 0) {
    // The slice word of the block's owner slice, released by tid 0 itself (red.release.gpu behind
    // the barrier that follows every thread's partial-row stores; cumulative): FIN's warps wait for
    // it, so it does not take the publisher mailbox's extra hop.
    red_release_gpu_add(ds_dn_slice_word(arena, d.pb / kDsDnBlocksPerSlice), 1u);
  }
}

constexpr int kFinWinRecs = 32; // records per warp window (one 512-B run of the owner's inbox)
// ---- FIN (token t, owner slices o0 .. o1 - 1; all consumer threads) -----------------------------
// fin_rows of the expert-major kernel with the dense weights: m = 0.5 p of the partial slot row
// (each product exact), the windows' records as there. The window grid of slice o is shifted so
// that every full window is one 128-B aligned 512-B run of the owner's inbox: record r of (t, this
// rank) starts a line when r = al (mod 8) (al from the run's address); window w covers records al -
// 32 + 32 w .. + 31 (w = 0 only when al > 0: records 0 .. al - 1). acq: the slices whose slice word
// this warp already acquired (bit o; the same value in every lane of the warp): a slice's word is
// polled and acquired (lane 0, then the __syncwarp that orders every lane's slot-row loads after
// it) at the warp's first window of that slice only; the rows it covers do not change during the
// call.
__device__ __forceinline__ void ds_fin_task(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                            int o0, int o1, int tid, uint32_t &acq) {
  const float *p = reinterpret_cast<const float *>(arena + mab::partial_off(t, 0));
  const int lane = tid & 31, warp = int(warp_uni(uint32_t(tid >> 5)));
  constexpr int kWinPerSlice = 11; // windows per slice incl. the leading partial one (w = 0)
  const int wins = int(warp_uni(uint32_t((o1 - o0) * kWinPerSlice)));
  static_assert(kDsDnKs == 1 && moeb::kRsRecPerSlice <= 32 * (kWinPerSlice - 1),
                "one partial slot; 10 full windows");
  // The run of (t, this rank) lies at the same offset of every arena (same layout, 256-B aligned
  // bases): its offset and line phase al are one per task.
  const size_t run_off = mab::inbox1_off(epoch, a.rank, t, 0);
  const int al =
      int((8u - uint32_t((reinterpret_cast<uintptr_t>(a.peers[o0] + run_off) >> 4) & 7u)) & 7u);
  const uint64_t efpol = l2_pol_first(); // the slot rows' only read in the call
#pragma unroll 1
  for (int v = warp; v < wins; v += kConsumerWarps) {
    const int o = o0 + v / kWinPerSlice, w = v % kWinPerSlice;
    if (!((acq >> o) & 1u)) {
      // This warp's first window of slice o (in the CTA's lifetime): the slice's 7 tile-1 Down
      // blocks (lane 0 polls and acquires; the __syncwarp orders every lane's loads of the slice's
      // rows after it). acq: bit o per warp.
      if (lane == 0) {
        const uint32_t *sw = ds_dn_slice_word(arena, o);
        while (static_cast<int32_t>(ld_relaxed_gpu(sw) - kDsDnSliceTarget) < 0)
          __nanosleep(32);
        fence_acquire_gpu();
      }
      __syncwarp();
      acq |= 1u << o;
    }
    uint8_t *run = a.peers[o] + run_off;
    if (w == 0 && al == 0)
      continue;                      // no leading partial window
    const int r0 = al - 32 + 32 * w; // the window's first record (may be < 0 for w = 0)
    float m[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int row = 3 * r0 + 32 * k + lane;
      m[k] = row >= 0 && row < kOwnerRows
                 ? __fmul_rn(ldcg_ef(p + o * kOwnerRows + row, efpol), 0.5f)
                 : 0.f;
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
    const int rec = r0 + lane;
    if (rec >= 0 && rec < moeb::kRsRecPerSlice)
      st_rec(run + size_t(rec) * kRecBytes, rv[0], rv[1], rv[2], epoch);
  }
  consumer_sync();
  // The task's slot rows (token t, slices o0 .. o1 - 1: whole 128-B lines) are dead: this task was
  // their only reader in the call and every thread's loads were consumed before the barrier above.
  // Discard their L2 lines (no write-back).
  static_assert(mab::partial_off(0, 0) % 128 == 0 && mab::kPartialTok % 128 == 0 &&
                    (kOwnerRows * 4) % 128 == 0,
                "line-aligned slot slices");
  {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(p + size_t(o0) * kOwnerRows);
    const int lines = (o1 - o0) * (kOwnerRows * 4 / 128);
    for (int i = tid; i < lines; i += kConsumerThreads)
      discard_l2_line(base + size_t(i) * 128);
  }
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
    // mdone barriers (GU ring slots 0..2, Down ring slots 0..3) take two arrivals per phase: the
    // stage's tcgen05.commit and the issuing warp's release arrival after its descriptor reads
    // (descriptor-consumed edge, see ds_issuer).
#pragma unroll
    for (int b = 0; b < kDsBufs; ++b) {
      mbar_init(smem_u32(&gd_bar[b]), 1);
      // slots kDsBufMax + 0: Down full[3], + 1: Down mdone[3] (two arrivals), + 2: the claim
      // barrier
      mbar_init(smem_u32(&gd_bar[kDsBufMax + b]), b == 1 ? 2u : 1u);
      mbar_init(smem_u32(&gd_bar[2 * kDsBufMax + b]), 2);
    }
#pragma unroll
    for (uint32_t b = 0; b < uint32_t(kDnBufs); ++b) {
      if (b < 3u) {
        mbar_init(ds_dn_full_bar(b), 1);
        mbar_init(ds_dn_mdone_bar(b), 2);
      }
    }
    // (gd_mdt[] is initialised but neither committed nor waited by this kernel: one commit per
    // stage, on mdone[b], covers the TMEM A / sfa buffer of the same index.)
    mbar_init(ds_early_bar(), 1u);
    mbar_init(ds_pub_done_bar(), 1u);
    mbar_init(ds_fin_done_bar(), 1u);
#pragma unroll
    for (int b = 0; b < kDsSfaSlots; ++b) {
      mbar_init(smem_u32(&gd_ready[b]), uint32_t(kConsumerWarps));
      mbar_init(smem_u32(&gd_mdt[b]), 1);
    }
    mbar_fence_init();
  }
  if (tid == 0) {
    // The gamma row (a plan constant) first, so its copy overlaps the request-table read and the
    // first NORM claim.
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
    mbar_init(smem_u32(&gd_nin_bar[0]), 1);
    mbar_init(smem_u32(&gd_nin_bar[1]), 1);
    mbar_init(smem_u32(&gd_tfull_bar[0]), 1);
    mbar_init(smem_u32(&gd_tfull_bar[1]), 1);
    mbar_init(smem_u32(&gd_tfree_bar[0]), 1);
    mbar_init(smem_u32(&gd_tfree_bar[1]), 1);
    mbar_init(smem_u32(&gd_norm_bar), 1);
    gd_stage[0].pad =
        kMbEmpty; // the publisher's mailbox (the producer never writes a descriptor's .pad)
    mbar_fence_init();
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
      fused_pred_wait();
      if (!last_layer)
        pdl_launch_dependents();
    }
    if (warp == kConsumerWarps + 3)
      ds_producer(args, arena, smem);
    else if (warp == kConsumerWarps + 2)
      ds_issuer(smem);
    else if (tid == kConsumerThreads) {
      // The publisher: each posted NORM token's publication (ds_norm_publish) and each posted word
      // release, until the consumers' end mark (after their last GU / Down task).
      const uint32_t epoch_p = epoch_get(&gd_epoch);
      const int n = m3batch::seg::ThisRange::n(args.tokens);
      for (;;) {
        const uint32_t v = mb_take(&gd_stage[0].pad);
        if (v == kMbEnd) {
          mbar_arrive(ds_pub_done_bar()); // every release of this thread precedes it (release.cta)
          break;
        }
        if (v & kMbRel)
          red_release_gpu_add(ds_word(arena, int(v & 0xffffu)), 1u);
        else
          ds_norm_publish(arena, epoch_p, int(v), n);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  // TMEM is allocated after NORM (its first user is the CTA's first GU stage, behind
  // gd_norm_bar), so the allocation is not on NORM's path.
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
  // A GU / Down unit ends with a consumer barrier that follows every thread's work of the unit
  // (its TMEM loads retired behind tcgen05.fence::before_thread_sync, its generic pool accesses,
  // its reads of the task word), so tid 0 frees the task right after its own end-of-unit work
  // without another barrier (the kTaskEnd path keeps done_task).
  const auto done_unit = [&]() {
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
  // The CTA's TMEM (512 columns, once per CTA lifetime), allocated by warp 0 after its NORM
  // work; the barrier below publishes its address to the consumers and, through gd_norm_bar, to the
  // issuer.
  if (warp == 0)
    tc_alloc512(&gd_tmem);
  // The pool covers NORM's scratch: every thread's generic accesses of it precede this barrier and
  // tid 0's gd_norm_bar arrival (release.cta); the producer fences them to the async proxy after
  // its gd_norm_bar wait.
  tc_fence_before();
  consumer_sync();
  tc_fence_after();
  const uint32_t tmem = *reinterpret_cast<const volatile uint32_t *>(&gd_tmem);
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
    done_unit();
  }
  if (tid == 0)
    dz_stamp(args, cta, 6);
  const uint32_t gn = gs; // the CTA's GU stages (the Down ring counts from here)
  for (;;) {
    uint32_t u;
    recv(u);
    if (u == kTaskEnd) {
      done_task();
      break;
    }
    ds_dn_unit(args, arena, epoch, u, smem, tid, lane, warp, tmem, gs, gn);
    done_unit();
  }
  // The CTA's last GU / Down unit is complete (its last MMA's commit was waited, its TMEM loads
  // retired): TMEM is released here instead of at the exit (the FIN / OWNER / TAIL phases use
  // none).
  tc_fence_before();
  consumer_sync();
  if (warp == 0) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(512)
                 : "memory");
  }
  if (tid == 0) {
    mb_post(&gd_stage[0].pad, kMbEnd); // the CTA's last release was posted (its last task's)
    dz_stamp(args, cta, 7);
  }
  // FIN (tasks = tile-1 tokens x P, P = kFinParts owner ranges per token)
  {
    // N tile 0's RS records left with its Down blocks (fused); FIN serves tile 1's tokens, P = 2
    // tasks per token (four owner slices each) for every N of the segment.
    const int tb = ds_tile_tokens(n), tc = n - tb;
    constexpr int P = kFinParts;
    uint32_t fin_acq = 0u; // the tile-1 slice words this warp acquired (ds_fin_task)
    for (bool first = true;; first = false) {
      if (tid == 0) {
        const uint32_t tk = dz_claim(arena, kCntFinTicket);
        if (first) {
          // OWNER / TAIL read residual_out rows that other CTAs' NORM wrote: tid 0 acquires every
          // token's NORM (kCntNormDone at N; the producer may have acquired only tile 0's word)
          // here, its poll overlapping the first FIN claim; the barriers that follow order every
          // consumer's later reads after it.
          while (static_cast<int32_t>(ld_relaxed_gpu(dz_cnt(arena, kCntNormDone)) - uint32_t(n)) <
                 0)
            __nanosleep(32);
          fence_acquire_gpu();
        }
        gd_word = tk;
      }
      consumer_sync();
      const int tk = int(gd_word);
      if (tk >= kBndTasks + tc * P)
        break;
      if (tk < kBndTasks) {
        // FIN tickets 0 .. kBndTasks - 1 are the tile-0 boundary-line tasks.
        ds_bnd_help(args, arena, epoch, tk, tid);
        consumer_sync(); // gd_word read by every consumer before the next claim rewrites it
        continue;
      }
      const int task = tk - kBndTasks;
      // The rank's first-completing Down part first (ds_fin_first_part; the same tasks, a per-rank
      // order of p).
      const int t = tb + task / P, p = (task % P) ^ ds_fin_first_part(args.rank);
      ds_fin_task(args, arena, epoch, t, kWorld * p / P, kWorld * (p + 1) / P, tid, fin_acq);
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 8);
  // Every consumer's FIN work (its per-call word accesses) precedes this barrier; tid 0 then
  // signals the producer warp, which makes the CTA's exit arrival.
  consumer_sync();
  if (tid == 0)
    mbar_arrive(ds_fin_done_bar());
  // The predecessor wait without the async-proxy fence (OWNER / TAIL make no bulk copy or other
  // async-proxy access).
  pdl_wait();
  if (!last_layer && tid == 0)
    pdl_launch_dependents();
  // (The kCntNormDone acquire that OWNER / TAIL need was made by tid 0 at its first FIN claim,
  // above.)
  delay_consumers(args.delay_ns, tid);
  {
    // OWNER tasks (and, on the call's last layer, the TAIL tasks interleaved with them) from one
    // ticket sequence. A middle layer: ticket k = OWNER task k. The last layer (2 n P tickets):
    // tickets k < L are OWNER tasks 0 .. L - 1; then pairs (TAIL task x, OWNER task L + x) while
    // OWNER tasks remain; then the TAIL tasks left, in order. So the local, HBM-bound TAIL work
    // runs beside the NVLink-bound OWNER tasks instead of after them. OWNER task x is claimed
    // before TAIL task x on every rank and OWNER tasks wait on no TAIL task, so a TAIL task waits
    // only for OWNER tasks that some rank has claimed or will claim before its own TAIL tasks (no
    // cycle). Task -> token: N tile 1's tokens first (their RS records come from FIN,
    // every CTA; N tile 0's from the 56 tile-0 Down blocks' epilogues, which finish them later),
    // the TAIL tasks in the same order as OWNER (packets published first).
    const int P = tail_parts(n, kDownPagesPerSlice / 2);
    const int nt = n * P;                           // OWNER tasks (= TAIL tasks)
    const int L = last_layer ? min(kGrid, nt) : nt; // OWNER tasks before the first TAIL task
    const int total = last_layer ? 2 * nt : nt;
    const int tb = ds_tile_tokens(n);
    consumer_sync();
    for (;;) {
      if (tid == 0) {
        const uint32_t kc = dz_claim(arena, kCntOwnerTicket);
        // Every CTA's loop ends with exactly one failing claim, so the call's claims take the
        // values 0 .. total + kGrid - 1 and the one that takes the last value is the call's last
        // access to the counter (single-location coherence: this thread's reset follows its own
        // RMW, which follows every other claim of the call).
        if (kc == uint32_t(total + kGrid - 1))
          st_relaxed_gpu(dz_cnt(arena, kCntOwnerTicket), 0u);
        gd_word = kc;
      }
      consumer_sync();
      const int k = int(gd_word);
      if (k >= total)
        break;
      bool tail;
      int task;
      if (k < L) {
        tail = false, task = k;
      } else if (k < L + 2 * (nt - L)) {
        const int m = k - L;
        tail = (m & 1) == 0, task = tail ? m / 2 : L + m / 2;
      } else {
        tail = true, task = k - nt; // (nt - L) + (k - L - 2 (nt - L))
      }
      const int tq = task / P, p = task % P;
      const int t = tq < n - tb ? tb + tq : tq - (n - tb);
      if (!tail) {
        dz_owner_tok(args, arena, epoch, t, kDownPagesPerSlice * p / P,
                     kDownPagesPerSlice * (p + 1) / P, smem, tid);
      } else {
        dz_tail_tok(args, arena, epoch, t, kTailRecs * p / P, kTailRecs * (p + 1) / P, tid);
        consumer_sync();
      }
    }
  }
  if (tid == 0)
    dz_stamp(args, cta, 9);
  if (tid == 0)
    dz_stamp(args, cta, 10);
  // (Exit: the producer warp made the CTA's kCntExit arrival after FIN; the call's per-call
  // lines and dense words are reset by the last CTA to leave FIN, kCntOwnerTicket by the CTA that
  // took its last value.)
}

} // namespace dense
} // namespace m3moe
