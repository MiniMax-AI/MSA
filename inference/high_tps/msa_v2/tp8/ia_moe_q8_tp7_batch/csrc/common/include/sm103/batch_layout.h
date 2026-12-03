#pragma once
// Compile-time shape of the multi-request layer kernels and the addressing of the paged caches.
//
// A call carries B requests of kTokensPerRequest rows each (the MTP verify rows): token t is row
// t % 8 of request slot t / 8, so N = 8 B. The arena layouts (ia_m3_abi.h, moe_m3_abi.h) are laid
// out for kNCap tokens (kMaxB requests): every record region is token-major and the arena headers
// keep one counter set and one use-count word array per request count, so a call of N tokens
// touches the front of each region. Every per-N bound of a layout is checked for each token count
// 8, 16, ..., kNCap (for_each_n) and every per-B bound for each request count 1 .. kMaxB
// (for_each_b).
//
// Paged caches. A page is kPageBlocks blocks of kBlockTokens tokens (kPageTokens = 512 tokens).
// Every pool of a layer has the same page count S on every rank and one block table addresses all
// of them: page p of a request is physical page block_tables[rid][p] of each pool, so rank0's
// index-key pool and the K pools of ranks 1..7 share the page ids with different page bytes.
// Block b (positions 16 b .. 16 b + 15) of a request lives at cache slot block_slot(page, b) =
// page * 32 + b % 32, page = block_tables[rid][b / 32]:
//   ranks 1..7  K cache     uint8 [512 S][1][256] (E4M3 K; V = K[64:256])  row k_row(slot, pos)
//   rank0       index keys  uint8 [32 S][4][64] codes, uint8 [32 S][4][8] scales
//                           (four centroids per block)                    entry ki_row(slot, c)
//   rank0       raw index-key ring bf16 [max_requests][32][128], row tail_slot(pos) of request rid
// Physical page ids are arbitrary (no order or contiguity is assumed); -1 marks an unallocated
// entry. When a request's block table is the ascending run p0, p0 + 1, ..., its K rows are
// p0 * 512 + pos and its index-key entries p0 * 32 + b: the single-request module's contiguous
// cache layout shifted by p0 pages.
#include <cstdint>
#include <cuda_runtime.h>

namespace m3batch {

constexpr int kTokensPerRequest = 8;             // the MTP verify rows of one request
constexpr int kMaxB = 64;                        // request counts the arena layout holds
constexpr int kNCap = kTokensPerRequest * kMaxB; // tokens the arena layout holds
constexpr int kGrid = 148;                       // one persistent CTA per SM (B300: 148 SMs)
constexpr int kWorld = 8;                        // ranks of the node: rank0 indexer, ranks 1..7 TP7
constexpr int kTopK = 128;                       // selected blocks per token at most
constexpr int kSelRecPerTok = 23;                // selection records per token (ia_m3_abi.h)
constexpr int kTailMaxHeads = 4;                 // tail query heads of an attention rank at most
static_assert(kNCap == 512 && kMaxB == 64, "the layout capacity of the multi-request kernels");

// pred(n) for every token count of the layout: n = 8, 16, ..., kNCap (pred: a constexpr function).
__host__ __device__ constexpr bool for_each_n(bool (*pred)(int)) {
  for (int n = kTokensPerRequest; n <= kNCap; n += kTokensPerRequest)
    if (!pred(n))
      return false;
  return true;
}
// pred(b) for every request count of the layout: b = 1 .. kMaxB.
__host__ __device__ constexpr bool for_each_b(bool (*pred)(int)) {
  for (int b = 1; b <= kMaxB; ++b)
    if (!pred(b))
      return false;
  return true;
}

// ---- pages and cache slots ----------------------------------------------------------------------
constexpr int kBlockTokens = 16;
constexpr int kPageBlocks = 32; // one SCORE tile of the index kernel: 128 key rows = 32 blocks
constexpr int kPageTokens = kPageBlocks * kBlockTokens;
constexpr int kKRowBytes = 256;    // E4M3 K row of ranks 1..7
constexpr int kKiCentroids = 4;    // index-key centroids per block
constexpr int kKiCodeBytes = 64;   // E2M1 codes of one centroid (128 dims)
constexpr int kKiScaleBytes = 8;   // E4M3 scales of one centroid (16-dim blocks)
constexpr int kTailRingSlots = 32; // raw index-key ring rows of a request (slot = pos mod 32)
constexpr int kIndexKeyDim = 128;  // bf16 elements of one ring row
constexpr size_t kKPageBytes = size_t(kPageTokens) * kKRowBytes;
constexpr size_t kKiPageCodeBytes = size_t(kPageBlocks) * kKiCentroids * kKiCodeBytes;
constexpr size_t kKiPageScaleBytes = size_t(kPageBlocks) * kKiCentroids * kKiScaleBytes;
static_assert(kPageTokens == 512 && kKPageBytes == 131072 && kKiPageCodeBytes == 8192 &&
                  kKiPageScaleBytes == 1024,
              "page = 32 blocks = 512 tokens: 128 KiB of K rows, 8 KiB + 1 KiB of index keys");

__host__ __device__ constexpr int block_of(int pos) { return pos / kBlockTokens; }
// The block-table entry of block b and the block's cache slot in physical page `page`.
__host__ __device__ constexpr int page_entry(int b) { return b / kPageBlocks; }
__host__ __device__ constexpr int64_t block_slot(int32_t page, int b) {
  return int64_t(page) * kPageBlocks + b % kPageBlocks;
}
// Row of position pos of a block at cache slot `slot` in a K pool ([512 S][1][256]).
__host__ __device__ constexpr int64_t k_row(int64_t slot, int pos) {
  return slot * kBlockTokens + pos % kBlockTokens;
}
// Entry (slot, centroid c) of an index-key pool ([32 S][4][64] codes, [32 S][4][8] scales).
__host__ __device__ constexpr int64_t ki_row(int64_t slot, int c) {
  return slot * kKiCentroids + c;
}
// Row of position pos in its request's raw index-key ring.
__host__ __device__ constexpr int tail_slot(int pos) { return pos & (kTailRingSlots - 1); }
// Block-table entries per request for contexts of up to max_context committed rows plus a step.
__host__ __device__ constexpr int64_t table_pitch_of(int64_t max_context) {
  return (max_context + kTokensPerRequest + kPageTokens - 1) / kPageTokens;
}
static_assert(block_slot(3, 33) == 97 && k_row(97, 16 * 33 + 5) == 97 * 16 + 5 &&
                  ki_row(97, 3) == 97 * 4 + 3 && tail_slot(37) == 5 && table_pitch_of(504) == 1 &&
                  table_pitch_of(505) == 2,
              "page addressing");

} // namespace m3batch
