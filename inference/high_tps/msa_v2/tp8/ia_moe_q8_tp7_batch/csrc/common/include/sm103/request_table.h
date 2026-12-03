#pragma once
// The request table of a step: the device words that every layer kernel of the step reads at
// entry.
//
// The table holds the authoritative per-step facts only: the token count N = 8 B, the request
// count B and, per request slot b < B, its committed rows past[b] (the slot's rows 8 b .. 8 b + 7
// are the positions past[b] .. past[b] + 7, so its context after the step is past[b] + 8) and its
// resident request id req_id[b] (the row of the block tables and of the raw index-key rings).
// Everything else (block counts, selection counts, the long-history decision, score strides and
// the prefix sums over the slots) is a pure function of these words and is computed by every CTA
// at entry with the functions below, so the host never writes derived words.
//
// Placement: one table of kRequestTableWords int32 per parity (the host tensor words[2][132]); a
// graph captured for parity p reads words[p]. The host writes a parity between replays, before
// the step that reads it; no kernel writes the table. Every rank holds its own copy (no cross-rank
// read). The block-table row of a request is written before the first step that writes one of its
// pages.
//
// Contents the kernels rely on without checking (the host's opt-in validation checks them):
// 1 <= B <= kMaxB and N = 8 B (the kernels trap otherwise, check_table_shape), the req_id of the
// slots pairwise distinct and below the block tables' row count, every page a position below
// past[b] + 8 needs allocated, and positions[8 b + j] = past[b] + j.
#include "batch_layout.h"
#include <cstddef>

namespace m3batch {

struct RequestTableTp7 {
  int32_t n_tokens;    // N = 8 B
  int32_t n_requests;  // B
  int32_t reserved[2]; // zero
  int32_t past[kMaxB]; // committed rows of request slot b before the step
  int32_t req_id[kMaxB];
};
constexpr int kRequestTableWords = 4 + 2 * kMaxB; // 132
// int32 word indices of the fields (the host packer writes these words).
constexpr int kWordNTokens = 0, kWordNRequests = 1, kWordPast = 4, kWordReqId = 4 + kMaxB;
static_assert(sizeof(RequestTableTp7) == size_t(kRequestTableWords) * 4 &&
                  sizeof(RequestTableTp7) == 528 &&
                  offsetof(RequestTableTp7, n_tokens) == size_t(kWordNTokens) * 4 &&
                  offsetof(RequestTableTp7, n_requests) == size_t(kWordNRequests) * 4 &&
                  offsetof(RequestTableTp7, past) == size_t(kWordPast) * 4 &&
                  offsetof(RequestTableTp7, req_id) == size_t(kWordReqId) * 4,
              "RequestTableTp7 ABI: 132 int32 words");

__host__ __device__ constexpr bool table_shape_valid(int n_tokens, int n_requests) {
  return n_requests >= 1 && n_requests <= kMaxB && n_tokens == kTokensPerRequest * n_requests;
}
__host__ __device__ constexpr int request_of(int tok) { return tok / kTokensPerRequest; }
__host__ __device__ constexpr int row_of(int tok) { return tok % kTokensPerRequest; }

// ---- derived quantities of one request slot (functions of its past alone) -----------------------
// The index kernel's long-history path: a request takes it when every one of its rows sees more
// than kLongMinBlocks blocks; its score rows then carry one group maximum per kSumBlocks blocks.
constexpr int kLongMinBlocks = 8192;
constexpr int kSumBlocks = 16;
constexpr int kScoreStrideAlign = 8;          // score row entries, a multiple of 8
constexpr int kScoreTileBlocks = kPageBlocks; // one SCORE tile: 128 key rows = 32 blocks

__host__ __device__ constexpr int context_of(int past) { return past + kTokensPerRequest; }
// Blocks of the request's context after the step: ceil((past + 8) / 16).
__host__ __device__ constexpr int blocks_of(int past) {
  return (context_of(past) + kBlockTokens - 1) / kBlockTokens;
}
// Blocks visible to row t (position past + t): its own block and every block before it.
__host__ __device__ constexpr int row_blocks(int past, int t) {
  return (past + t + kBlockTokens) / kBlockTokens;
}
// Selected blocks of row t: every visible block up to kTopK.
__host__ __device__ constexpr int selection_count(int past, int t) {
  return row_blocks(past, t) < kTopK ? row_blocks(past, t) : kTopK;
}
// Row 0 sees the fewest blocks, so the request is long when row 0 is.
__host__ __device__ constexpr bool is_long(int past) {
  return row_blocks(past, 0) > kLongMinBlocks;
}
__host__ __device__ constexpr int score_stride(int past) {
  return (blocks_of(past) + kScoreStrideAlign - 1) / kScoreStrideAlign * kScoreStrideAlign;
}
// Group-maximum entries per score row of a long request (four per 64 score entries). The group
// rows of a call lie in a token-major region of the index kernel's private arena whose row pitch
// is group_stride(max_context), the plan's sum_stride.
__host__ __device__ constexpr int group_stride(int past) {
  return (score_stride(past) + 4 * kSumBlocks - 1) / (4 * kSumBlocks) * 4;
}
// u32 key words of the request in the index kernel's key region: its 8 score rows of
// score_stride entries, at the prefix sum of the slots before it. index_key_capacity (a plan
// constant) bounds the sum over the slots of a call; the index kernel traps past it.
__host__ __device__ constexpr int64_t index_key_words(int past) {
  return int64_t(kTokensPerRequest) * score_stride(past);
}
// SCORE tiles of the request: ceil(4 blocks / 128) = one per page of its context.
__host__ __device__ constexpr int score_tiles(int past) {
  return (blocks_of(past) + kScoreTileBlocks - 1) / kScoreTileBlocks;
}
static_assert(blocks_of(0) == 1 && blocks_of(8) == 1 && blocks_of(9) == 2 &&
                  row_blocks(7, 8) == 1 && row_blocks(8, 7) == 1 && row_blocks(8, 8) == 2 &&
                  selection_count(4096, 0) == 128 && selection_count(100, 3) == 7 &&
                  score_stride(4088) == 256 && score_stride(4089) == 264 &&
                  group_stride(4088) == 16 && !is_long(8192 * 16 - 16) && is_long(8192 * 16) &&
                  index_key_words(4088) == 8 * 256 && score_tiles(4088) == 8 &&
                  score_tiles(4089) == 9,
              "derived request quantities");
// The extremes of the layout fit int32 arithmetic: 64 requests of a 2^20-token context.
static_assert(index_key_words((1 << 20) - 8) * kMaxB < (int64_t(1) << 31) &&
                  group_stride((1 << 20) - 8) == 4096,
              "key words fit int32");

#ifdef __CUDACC__
// Entry reads (L2, the host rewrites the words between replays).
__device__ __forceinline__ int table_n_tokens(const RequestTableTp7 *t) {
  return __ldcg(&t->n_tokens);
}
__device__ __forceinline__ int table_n_requests(const RequestTableTp7 *t) {
  return __ldcg(&t->n_requests);
}
__device__ __forceinline__ int table_past(const RequestTableTp7 *t, int b) {
  return __ldcg(t->past + b);
}
__device__ __forceinline__ int table_req_id(const RequestTableTp7 *t, int b) {
  return __ldcg(t->req_id + b);
}
// Physical page of block b of request rid (block_tables: [rows][table_pitch] int32).
__device__ __forceinline__ int32_t table_page(const int32_t *block_tables, int table_pitch, int rid,
                                              int b) {
  return __ldcg(block_tables + int64_t(rid) * table_pitch + page_entry(b));
}
// A table whose shape the layout cannot hold stops the kernel before any of its work: the
// counter set, the use-count words and every token-major region are indexed by B and N.
__device__ __forceinline__ void check_table_shape(int n_tokens, int n_requests) {
  if (!table_shape_valid(n_tokens, n_requests))
    __trap();
}
#endif

} // namespace m3batch
