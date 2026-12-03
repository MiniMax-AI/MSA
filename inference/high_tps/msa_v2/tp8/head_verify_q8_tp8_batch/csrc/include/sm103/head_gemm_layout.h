// Layout of the tensor-core shard GEMM of the request-table head (8 ranks, up to kBatchCap requests
// per call): the packed weight blocks, the normalized-row image NORM writes into the arena, the
// stream-K split of the (tile, stage) units over the persistent grid, the split-K partial scratch
// and the arena words of the GEMM. Host and device; no device code.
//
// Operands of logits[v][n] = sum_k W[v][k] Xn[n][k] (v: the kV16 vocab rows of this rank's shard,
// n: the call's kQ B rows):
//   A = the weights, M = kTileM = 128 vocab rows per tile (kTiles tiles, the last one kLastRows
//     rows);
//   B = the normalized rows, N = kQ B (a multiple of 8; at most kRowsCap = 512, one 512-column FP32
//     accumulator);
// both K-major in stages of kStageK = 64 BF16 (one 128-byte row per stage) with the 128-byte
// swizzle: inside every 1024-byte atom of 8 rows, the 16-byte chunk c of row r sits at chunk
// position c ^ (r & 7). One stage of either operand is one contiguous block, so every stage is one
// bulk copy.
#pragma once
#include "m3_abi.h"

namespace m3 {
namespace gemm {

// ---- tiles and stages ---------------------------------------------------------------------------
constexpr int kTileM = 128; // vocab rows per MMA tile (M of tcgen05.mma, cta_group::1)
constexpr int kTiles = (kV16 + kTileM - 1) / kTileM;    // 196 (25008 rows)
constexpr int kLastRows = kV16 - (kTiles - 1) * kTileM; // 48: rows of the last tile
static_assert(kLastRows > 0 && kLastRows % 8 == 0, "the last tile holds whole 8-row swizzle atoms");
constexpr int kStageK = 64;           // K per stage = one 128-byte swizzle row of BF16
constexpr int kStages = kH / kStageK; // 112
static_assert(kH % kStageK == 0, "K splits into whole stages");
constexpr uint32_t kRowBytes = uint32_t(kStageK) * 2; // 128
constexpr uint32_t kABytes =
    uint32_t(kTileM) * kRowBytes; // 16384: one weight stage block of a full tile
constexpr uint32_t kALastBytes =
    uint32_t(kLastRows) * kRowBytes; // 6144: of the last tile (no zero padding)

// ---- packed weight blocks: [tile][stage] blocks of [rows][128 B] (swizzled), exactly the shard's
// bytes ---------------
constexpr size_t kWeightBytes =
    size_t(kTiles - 1) * kStages * kABytes + size_t(kStages) * kALastBytes;
static_assert(kWeightBytes == size_t(kV16) * kH * 2,
              "the packed weight blocks hold every shard BF16 exactly once");
__host__ __device__ constexpr size_t a_block_off(int tile, int stage) {
  return tile < kTiles - 1 ? (size_t(tile) * kStages + stage) * kABytes
                           : size_t(kTiles - 1) * kStages * kABytes + size_t(stage) * kALastBytes;
}
__host__ __device__ constexpr uint32_t a_block_bytes(int tile) {
  return tile < kTiles - 1 ? kABytes : kALastBytes;
}
// byte offset of 16-byte chunk c (0..7) of row r inside a [rows][128 B] block with the 128-byte
// swizzle
__host__ __device__ constexpr uint32_t swz128_off(int r, int c) {
  return uint32_t(r) * kRowBytes + (uint32_t(c ^ (r & 7)) << 4);
}

// ---- the normalized-row image (arena, written by NORM): [stage][kRowsCap rows][128 B], same
// swizzle ----------------- A call's B operand of stage s is the first N = kQ B rows of block s
// (written by this call's NORM).
constexpr uint32_t kImgStageBytes = uint32_t(kRowsCap) * kRowBytes; // 65536
constexpr size_t kImgBytes = size_t(kStages) * kImgStageBytes;      // 7340032
static_assert(arena::kBImg + kImgBytes <= arena::kLocal,
              "the row image fits the arena's row-image region");
// byte offset of the 8-element vector `vec` (elements 8 vec .. 8 vec + 7) of row `row` in the image
__host__ __device__ constexpr size_t img_vec_off(int row, int vec) {
  return size_t(vec >> 3) * kImgStageBytes + swz128_off(row, vec & 7);
}

// ---- stream-K split: the kTiles x kStages (tile, stage) units in tile-major order, evenly over
// the kGrid CTAs ---------
constexpr int kUnits = kTiles * kStages; // 21952
__host__ __device__ constexpr int cta_unit_begin(int cta) {
  return int((long long)(kUnits)*cta / kGrid);
}
// A CTA's range is longer than a tile, so a tile is split between at most two CTAs: CTA c + 1 runs
// the tile's tail stages first (the start of its range) and publishes their FP32 partial, CTA c
// runs the head stages last and adds the partial.
static_assert(kUnits / kGrid > kStages, "every CTA range is longer than one tile");

// ---- split-K partial scratch (plan-owned, rank-local): [writer CTA][kRowsCap / 4 column
// quads][kTileM rows] float4 ----
constexpr size_t kPartialQuads = size_t(kRowsCap / 4) * kTileM;      // float4 per writer CTA
constexpr size_t kPartialBytes = size_t(kGrid) * kPartialQuads * 16; // 38797312

// ---- arena words of the GEMM (the arena is zeroed when it is created) ---------------------------
// The call count: NORM CTA 0 increments it once per call (stamp word 0, unused by the other kernels
// of the chain); the GEMM reads it after its programmatic wait as the call's epoch. The
// tail-partial flags: u32 [kGrid], flag c = the epoch of the call whose tail partial CTA c
// published, past the cross-rank inbox.
constexpr size_t kEpochWordOff = arena::kStamps;
constexpr size_t kFlagsOff =
    arena::round_up(arena::kInbox + size_t(2) * kWorld * kRowsCap * kRecBytes, 128);
static_assert(kFlagsOff + size_t(kGrid) * 4 <= arena::kArenaBytes,
              "the tail-partial flags fit the arena");

} // namespace gemm
} // namespace m3
