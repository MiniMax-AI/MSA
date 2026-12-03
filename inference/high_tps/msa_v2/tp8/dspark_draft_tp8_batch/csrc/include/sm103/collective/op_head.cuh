#pragma once

// OP head: the vanilla markov head (greedy) after the lm_head GEMM (whose BF16-rounded base logits
// sit in the local scratch, token-major): seven sequential steps per request, the requests in
// parallel. Step i of request b adds markov_w2 . markov_w1[prev] (prev = the anchor, then the
// previous pick) to the base logits of block row i and takes the largest value, lowest id on ties,
// over the 8 ranks.
//
// CTA c owns the vocab rows [c V / grid, (c + 1) V / grid) of this rank's shard: their markov_w2
// rows (two 128-row tiles) come into shared memory by TMA and are copied once per call into tensor
// memory, and the step's bias is one tensor-core GEMM per tile, D[rows][requests] = W2[rows][256] x
// W1sel[requests][256]^T (kind::f16, BF16, FP32 accumulation; A = the W2 tile in tensor memory, B =
// the step's w1 rows in shared memory). A step's candidates meet in two hops: every CTA pushes its
// best key (ordered BF16 value | ~shard row) per request to the rank's aggregator warp, which
// pushes the rank's best to every rank; every CTA then reduces the 8 rank words of every request
// (after the last step only CTA 0, which writes the ids: no next step needs them). The aggregation
// of request b runs on warp b % 8 of CTA b / 8 (the requests' aggregations in parallel, every
// lane's words in flight together; every polling round re-loads all of a lane's missing words
// together). Every word carries the full 32-bit call generation as its tag (a slot (step, request,
// CTA or rank) is written once per call): a word read with this call's tag is this call's.

#include "collective/op_gemm.cuh" // (and common/sync.cuh)

namespace dspark_draft {
namespace {

// Markov words (a CTA's best, a rank's best): [63:32] the call generation (full 32 bits, the tag) |
// [31:0] the rank-local key [30:15] the order of the BF16 value, [14:0] 0x7fff - the row of this
// rank's vocab shard (0: no candidate). The rank of a rank word is its slot. The vocab key of a
// rank's best orders the candidates of the 8 ranks: [33:18] the value order, [17:0] 0x3ffff - the
// vocab id (rank x shard + row); the largest value wins, the lowest id on ties.
constexpr uint32_t kRowMask = 0x7fffu;
constexpr uint32_t kIdMask = 0x3ffffu;
static_assert(kVocabShard <= int(kRowMask) + 1 &&
                  int64_t(kVocabShard) * kTp <= int64_t(kIdMask) + 1,
              "shard rows and vocab ids fit the keys");
__device__ __forceinline__ uint64_t markov_tag(uint32_t epoch) { return uint64_t(epoch) << 32; }
// v is BF16-rounded (its low 16 bits are zero): the high half of the sign-magnitude -> unsigned
// order map is exact; -0 == +0. Every non-NaN value orders at 0x007f or above, so a candidate's key
// is never 0.
__device__ __forceinline__ uint32_t markov_key(float v, int row) {
  uint32_t const u = __float_as_uint(v == 0.0f ? 0.0f : v);
  uint32_t const ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((ord >> 16) << 15) | (kRowMask - uint32_t(row));
}
// The vocab key of rank `rank`'s local key (0 stays 0). Inside one rank the local keys order like
// the vocab keys.
__device__ __forceinline__ uint64_t markov_vocab_key(uint32_t local, int rank) {
  if (local == 0u)
    return 0;
  uint32_t const row = kRowMask - (local & kRowMask);
  return (uint64_t(local >> 15) << 18) |
         uint64_t(kIdMask - (uint32_t(rank) * uint32_t(kVocabShard) + row));
}
__device__ __forceinline__ uint64_t *markov_cta_word(uint8_t *scratch, int i, int b, int cta) {
  return reinterpret_cast<uint64_t *>(scratch + kScrMarkovCta) +
         (size_t(i) * kBatchCap + b) * kMaxGrid + cta;
}
// (a (step, request)'s eight rank words in a 128-byte line of their own: the ranks' stores and
// every CTA's polls of one request do not share a line with another request's)
__device__ __forceinline__ uint64_t *markov_rank_word(uint8_t *arena, int i, int b, int rank) {
  return at<uint64_t>(arena, kMarkovRankWords) + (size_t(i) * kBatchCap + b) * kMarkovRankStride +
         rank;
}
// A lane's words p(k) (k < kPer, `valid` bits) loaded until each carries the call's tag: every
// round re-loads all the lane's missing words together (one round trip per round, not per word).
template <int kPer, class Load>
__device__ __forceinline__ void poll_tagged_words(uint64_t (&v)[kPer], uint64_t valid,
                                                  uint32_t epoch, Load load) {
  uint64_t miss = 0;
#pragma unroll
  for (int k = 0; k < kPer; ++k)
    if (((valid >> k) & 1ull) && uint32_t(v[k] >> 32) != epoch)
      miss |= 1ull << k;
  if (miss == 0)
    return;
  unsigned long long const start = globaltimer();
  do {
    check_deadline(start);
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      if ((miss >> k) & 1ull)
        v[k] = load(k);
    uint64_t still = 0;
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      if (((miss >> k) & 1ull) && uint32_t(v[k] >> 32) != epoch)
        still |= 1ull << k;
    miss = still;
  } while (miss != 0);
}
// (32-bit unsigned: kVocabShard x kMaxGrid fits; the quotients of the 64-bit expression)
static_assert(uint64_t(kVocabShard) * (kMaxGrid + 1) < (uint64_t(1) << 32),
              "the vocab split fits 32 bits");
__host__ __device__ constexpr int head_row0(int cta, int grid) {
  return int(uint32_t(cta) * uint32_t(kVocabShard) / uint32_t(grid));
}

constexpr int kHeadW2Tiles = 2; // 128-row tiles of this CTA's rows (at most 209 rows)
constexpr int kSmemHeadW1s =
    kSmemHeadW2 + kHeadW2Tiles * kTileRows * kMarkovRank *
                      2; // the step's w1 rows, swizzled [8 K blocks][64 rows][64 B]
// u64 [8 warps][kBatchCap], then the requests' previous picks: in the staging buffer, which the
// head's weight ring covers during the lm_head pass (layout.h: ring_space) -- written only after
// the consumers saw every lm_head MMA of the CTA complete (the segment barriers of gemm_pass), so
// no bulk copy or MMA of the pass touches it any more.
constexpr int kSmemHeadBest = kSmemStage;
static_assert(kLmRowsMax <= kHeadW2Tiles * kTileRows, "the CTA's rows fit two tiles");
static_assert(kLmRowsMax + kTileRows - 1 <= (kHeadW2Tiles + 1) * kTileRows,
              "a CTA's rows span at most three aligned lm_head tiles");
static_assert(kSmemHeadW1s + (kMarkovRank * 2 / kSw64) * kBatchCap * kSw64 <=
                  kSmemRing + kSmemRingBytes,
              "head operands fit the ring space");

// The bias GEMMs' A operand (this CTA's markov_w2 tiles) in tensor memory: tile t at columns
// kHeadW2Col + 128 t (lane = row, column j = the BF16 pair of K values 2 j, 2 j + 1, the even one
// in the low half: the layout of an A operand in tensor memory, K step s of 16 values at columns 8
// s), copied once per call from the tiles' shared-memory image (head_w2_to_tmem). The step
// accumulators lie below it (tile t's D at columns 64 t, at most 64 requests).
constexpr uint32_t kHeadW2Col = 128;
static_assert(2 * 64 <= int(kHeadW2Col) && kHeadW2Col + kHeadW2Tiles * kTileRows <= kTmemCols,
              "the W2 tiles above the step accumulators");

// The step's bias GEMMs of the CTA's `ntiles` tiles (one or two): D[128 rows][N requests] = W2 tile
// x W1sel^T, 8 K blocks of 32 values, two K steps each, per tile (the caller commits once for the
// step), A (the W2 tile) from tensor memory, B (the w1 rows) from shared memory. The two tiles'
// MMAs are issued interleaved (each tile's accumulator still takes its 16 MMAs in K order); the B
// descriptor advances by its start-address field (the operand's 16-byte units: start addresses
// below 256 KiB never carry out of the field).
__device__ __forceinline__ void head_issue_bias(Ctx &c, int ntiles, int n) {
  uint32_t const a0 = c.misc->tmem + kHeadW2Col, a1 = a0 + uint32_t(kTileRows);
  uint64_t const b0 = desc_k64(smem_u32(c.smem + kSmemHeadW1s));
  uint32_t const id = idesc_bf16(n, kTileRows, false);
#pragma unroll
  for (int kb = 0; kb < kMarkovRank * 2 / kSw64; ++kb)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint32_t const ao =
          uint32_t(8 * (2 * kb + k)); // (K step 2 kb + k: eight columns of 16 values)
      uint64_t const bo = uint64_t((kb * (kBatchCap * kSw64) + 32 * k) >> 4);
      bool const accum = kb > 0 || k > 0;
      tc_mma_bf16_ta(c.misc->tmem, a0 + ao, b0 + bo, id, accum);
      if (ntiles > 1)
        tc_mma_bf16_ta(c.misc->tmem + 64u, a1 + ao, b0 + bo, id, accum);
    }
}

// Every consumer thread: its row of one W2 tile from the tiles' shared-memory image (8 K blocks of
// [128 rows][64 B], 64-byte swizzle, as the TMA wrote it) into the tile's tensor-memory columns:
// warp w copies tile w / 4 (when the CTA has it), lane quarter w % 4 = rows 32 (w % 4) + lane, 32
// columns (two K blocks) per store. The same BF16 values; the caller waits for the image (actbar)
// before and orders the stores before the bias MMAs (wait::st, fence, CTA barrier, fence).
__device__ __forceinline__ void head_w2_to_tmem(Ctx &c, int ntiles) {
  int const tile = c.warp >> 2, r = 32 * (c.warp & 3) + c.lane;
  if (tile >= ntiles) // (warp-uniform)
    return;
  uint32_t const src =
      smem_u32(c.smem + kSmemHeadW2) + uint32_t(tile * (kTileRows * kMarkovRank * 2));
  uint32_t const dst =
      c.misc->tmem + (uint32_t(32 * (c.warp & 3)) << 16) + kHeadW2Col + uint32_t(kTileRows * tile);
#pragma unroll
  for (int j = 0; j < kMarkovRank * 2 / (2 * kSw64);
       ++j) { // K blocks 2 j, 2 j + 1: columns 32 j .. 32 j + 31
    uint32_t w[32];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c16 = 0; c16 < 4; ++c16) {
        uint4 const v =
            lds_u128(src + uint32_t((2 * j + h) * (kTileRows * kSw64)) + swz64_off(r, c16));
        w[16 * h + 4 * c16] = v.x;
        w[16 * h + 4 * c16 + 1] = v.y;
        w[16 * h + 4 * c16 + 2] = v.z;
        w[16 * h + 4 * c16 + 3] = v.w;
      }
    tc_st32(dst + uint32_t(32 * j), w);
  }
}

// This CTA's markov_w2 rows (two tiles, 8 K blocks of [128 rows][64 B]) by TMA into the ring space,
// completing on `actbar` (phase 0): the weight-stream thread issues them once the CTA's lm_head
// MMAs retired, so they land during the lm_head epilogue and the logits' completion (the consumers
// then copy them into tensor memory: head_w2_to_tmem).
__device__ __forceinline__ void head_load_w2(uint8_t *smem, SmemMisc *misc, WeightMaps const &maps,
                                             int cta, int grid) {
  int const row0 = head_row0(cta, grid);
  uint32_t const abar = smem_u32(&misc->actbar);
  mbar_expect_tx(abar, uint32_t(kHeadW2Tiles * kTileRows * kMarkovRank * 2));
  for (int tile = 0; tile < kHeadW2Tiles; ++tile)
    for (int kb = 0; kb < kMarkovRank * 2 / kSw64; ++kb)
      tma_load_2d_plain(
          smem_u32(smem + kSmemHeadW2) +
              uint32_t(tile * (kTileRows * kMarkovRank * 2) + kb * (kTileRows * kSw64)),
          &maps.w2, kb * kSw64, row0 + tile * kTileRows, abar);
}

// The seven greedy steps of the call's requests.
// (The logits are awaited per lm_head tile: kLmTileCounters.)
__device__ void head_markov(Ctx &c, HeadArgs const &h) {
  int const B = c.misc->requests;
  int const row0 = head_row0(c.cta, c.grid), row1 = head_row0(c.cta + 1, c.grid),
            nrows = row1 - row0;
  int const n = (B + 7) / 8 * 8;
  uint64_t const tag = markov_tag(c.epoch);
  uint32_t const bar = smem_u32(&c.misc->abar[0]);
  uint64_t *s_best = reinterpret_cast<uint64_t *>(c.smem + kSmemHeadBest);
  int32_t *s_prev = reinterpret_cast<int32_t *>(c.smem + kSmemHeadBest +
                                                kConsumerWarps * kBatchCap * 8); // [kBatchCap]
  // (this CTA's markov_w2 rows come by TMA, issued by the weight-stream thread: head_load_w2)
  // the staging buffer and the ring space served the lm_head pass through the async proxy only
  // (bulk copies, MMAs), all complete (the segment barriers this thread waited for); a proxy fence
  // before this thread's first generic stores there
  fence_proxy_async_smem();
  if (c.tid < B)
    s_prev[c.tid] = c.misc->anchor[c.tid];
  tc_fence_before(); // (every warp's lm_head accumulator reads, then the barrier: the W2 tiles'
                     // tensor-memory stores below follow)
  consumer_sync();
  mbar_wait(smem_u32(&c.misc->actbar), 0);
  tc_fence_after();
  uint32_t phase = 0;
  uint16_t const *logits = at<uint16_t>(c.scratch, kScrLogits);
  for (int i = 0; i < kRows; ++i) {
    // step 0: the anchor tokens' w1 rows into the swizzled B operand: 64 x 512 B, 16 bytes per
    // copy; a thread's (at most eight) chunks are loaded together before their shared-memory
    // stores, then the proxy fence and a CTA barrier. Steps 1 .. 6: the previous step's winners'
    // lanes stored the rows, fenced and passed the step's last barrier.
    if (i == 0) {
      constexpr int kW1Per = kBatchCap * (kMarkovRank * 2 / 16) / kConsumerThreads; // 8
      uint4 v[kW1Per];
#pragma unroll
      for (int q = 0; q < kW1Per; ++q) {
        int const k = c.tid + q * kConsumerThreads;
        if (k < B * (kMarkovRank * 2 / 16)) {
          int const b = k / (kMarkovRank * 2 / 16),
                    c16 = k % (kMarkovRank * 2 / 16); // row b, 16-byte chunk of its 512 B
          v[q] =
              __ldg(reinterpret_cast<uint4 const *>(h.w1 + size_t(s_prev[b]) * kMarkovRank) + c16);
        }
      }
      // the W2 tiles into tensor memory (the bias GEMMs' A operand for the seven steps) while the
      // w1 loads are in flight
      head_w2_to_tmem(c, nrows > kTileRows ? 2 : 1);
      tc_st_wait();
#pragma unroll
      for (int q = 0; q < kW1Per; ++q) {
        int const k = c.tid + q * kConsumerThreads;
        if (k < B * (kMarkovRank * 2 / 16)) {
          int const b = k / (kMarkovRank * 2 / 16), c16 = k % (kMarkovRank * 2 / 16);
          sts_u128(smem_u32(c.smem + kSmemHeadW1s) + uint32_t(c16 >> 2) * (kBatchCap * kSw64) +
                       swz64_off(b, c16 & 3),
                   v[q]);
        }
      }
    }
    if (i == 0) { // (the w1 rows' shared-memory stores and the W2 tiles' tensor-memory stores, then
                  // the bias MMAs)
      fence_proxy_async_smem();
      tc_fence_before();
      consumer_sync();
    }
    if (c.warp == 0 && elect_one_sync()) { // the step's bias GEMMs, one commit (warp 0 converged
                                           // behind the barrier: lane 0)
      tc_fence_after();
      head_issue_bias(c, nrows > kTileRows ? 2 : 1, n);
      tc_commit(bar);
    }
    if (i == 0) { // every CTA's lm_head tiles landed: the base logits (the first step's bias GEMM
                  // runs meanwhile)
      // this CTA's vocab rows [row0, row1) lie in at most three lm_head tiles: thread t waits for
      // tile row0 / 128 + t (every contributor of the tile arrived: its logits are written)
      if (c.tid < kHeadW2Tiles + 1) {
        int const t = row0 / kTileRows + c.tid;
        if (t <= (row1 - 1) / kTileRows)
          wait_count(at<uint32_t>(c.arena, kLmTileCounters) + size_t(t) * 32,
                     c.epoch * uint32_t(sk_contributors(kGemmLm, t, c.grid)));
      }
      consumer_sync();
      fence_acquire_gpu(); // every thread acquires behind thread 0's read of the arrivals and the
                           // barrier, before its logits loads
    }
    // thread: row 32 (warp & 3) + lane of tile (warp >> 2); the requests' values of the row; the
    // CTA's best per request (the warp maxima, then the eight warps)
    int const tile = c.warp >> 2, lr = 32 * (c.warp & 3) + c.lane, r = tile * kTileRows + lr;
    bool const live = r < nrows;
    // token 7 b + i of row row0 + r: lrow[b x lstride] (token-major, write_logits_block)
    uint16_t const *lrow = logits + size_t(i) * kVocabShard + row0 + (live ? r : 0);
    size_t const lstride = size_t(kRows) * kVocabShard;
    uint32_t const taddr = c.misc->tmem + (uint32_t(32 * (c.warp & 3)) << 16) + uint32_t(64 * tile);
    // the base logits of the first 32 requests, loaded while the bias GEMM runs
    int const nb0 = B < 32 ? B : 32;
    uint16_t lg[32];
#pragma unroll
    for (int j = 0; j < 32; ++j)
      lg[j] = (live && j < nb0) ? lrow[size_t(j) * lstride] : uint16_t(0);
    mbar_wait(bar, phase & 1u);
    ++phase;
    tc_fence_after();
    for (int b0 = 0; b0 < B; b0 += 32) {
      int const nb = B - b0 < 32 ? B - b0 : 32; // the chunk's requests (warp-uniform)
      float v[32];
      tc_ld32(taddr + uint32_t(b0), v);
      if (b0 > 0) {
#pragma unroll
        for (int j = 0; j < 32; ++j)
          lg[j] = (live && j < nb) ? lrow[size_t(b0 + j) * lstride] : uint16_t(0);
      }
      tc_ld_wait();
      // the warp maxima of the chunk's requests, eight at a time: eight independent reductions with
      // no branch between them (the columns beyond the chunk's requests reduce values nobody
      // stores); lane j keeps request b0 + j's maximum and stores it
      uint32_t mine = 0;
#pragma unroll
      for (int j8 = 0; j8 < 32; j8 += 8) {
        if (j8 < nb) { // (warp-uniform)
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            int const j = j8 + jj;
            uint32_t key = 0;
            float const value = bf16r(bf2f(lg[j]) + bf16r(v[j]));
            if (live && value == value)
              key = markov_key(value, row0 + r);
            uint32_t const m = __reduce_max_sync(0xffffffffu, key);
            mine = c.lane == j ? m : mine;
          }
        }
      }
      if (c.lane < nb)
        s_best[c.warp * kBatchCap + b0 + c.lane] = mine;
    }
    consumer_sync();
    if (c.tid < B) {
      uint64_t m = s_best[c.tid];
#pragma unroll
      for (int w = 1; w < kConsumerWarps; ++w)
        m = s_best[w * kBatchCap + c.tid] > m ? s_best[w * kBatchCap + c.tid] : m;
      st_relaxed_gpu_u64(markov_cta_word(c.scratch, i, c.tid, c.cta), tag | m);
    }
    // the aggregators: request b on warp b % 8 of CTA b / 8 (one request per warp); a lane's words
    // of the grid are loaded together, the missing ones re-loaded together each round; then the
    // rank's best to every rank
    for (int b = c.cta * kConsumerWarps + c.warp; b < B; b += c.grid * kConsumerWarps) {
      constexpr int kPer = (kMaxGrid + 31) / 32;
      uint64_t v[kPer];
#pragma unroll
      for (int k = 0; k < kPer; ++k) {
        int const j = c.lane + 32 * k;
        v[k] = j < c.grid ? ld_relaxed_gpu_u64(markov_cta_word(c.scratch, i, b, j)) : tag;
      }
      uint64_t valid = 0;
#pragma unroll
      for (int k = 0; k < kPer; ++k)
        if (c.lane + 32 * k < c.grid)
          valid |= 1ull << k;
      poll_tagged_words(v, valid, c.epoch, [&](int k) {
        return ld_relaxed_gpu_u64(markov_cta_word(c.scratch, i, b, c.lane + 32 * k));
      });
      uint32_t m = 0;
#pragma unroll
      for (int k = 0; k < kPer; ++k) {
        int const j = c.lane + 32 * k;
        if (j < c.grid) {
          uint32_t const x = uint32_t(v[k]);
          m = x > m ? x : m;
        }
      }
      m = __reduce_max_sync(0xffffffffu, m);
      if (c.lane < kTp)
        st_ll(markov_rank_word(c.a.arena[c.lane], i, b, c.a.rank), tag | m);
    }
    // every CTA: the 8 rank words of every request (thread: request k / 8, rank k % 8; whole warps
    // take part in the shuffles); after the last step only CTA 0 needs the winners (it writes the
    // ids; no next-step operand), so the other CTAs leave that step's rank words to it
    // (CTA-uniform: every warp of a CTA skips the loop alike)
    for (int k0 = 0; k0 < B * kTp && (i + 1 < kRows || c.cta == 0); k0 += kConsumerThreads) {
      int const k = k0 + c.tid;
      bool const active = k < B * kTp;
      int const b = k / kTp, r8 = k % kTp;
      uint64_t m = 0;
      if (active) {
        uint64_t const *w = markov_rank_word(c.arena, i, b, r8);
        uint64_t v = ld_relaxed_sys_u64(w);
        if (uint32_t(v >> 32) != c.epoch) {
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            v = ld_relaxed_sys_u64(w);
          } while (uint32_t(v >> 32) != c.epoch);
        }
        m = markov_vocab_key(uint32_t(v), r8);
        // the candidate's w1 row into L2 (a cache hint, issued by CTA 0's thread as each rank's
        // word arrives: the L2 is shared by every CTA of the rank): the step's winner is one of the
        // eight ranks' candidates and its row is the next step's B operand, loaded below once the
        // eight words are in
        if (c.cta == 0 && m != 0 && i + 1 < kRows)
          bulk_prefetch_l2(h.w1 + size_t(kIdMask - uint32_t(m & kIdMask)) * kMarkovRank,
                           uint32_t(kMarkovRank) * 2u);
      }
#pragma unroll
      for (int o = 1; o < kTp; o <<= 1) {
        uint64_t const other = __shfl_xor_sync(0xffffffffu, m, o);
        m = other > m ? other : m;
      }
      int32_t const win =
          m != 0 ? int32_t(kIdMask - uint32_t(m & kIdMask)) : 0; // (the group's eight lanes agree)
      if (active && r8 == 0) {
        s_prev[b] = win;
        if (c.cta == 0) {
          h.ids[c.misc->oslot[b] * kRows + i] = win;
          if (h.ids2 != nullptr)
            h.ids2[((1 - c.a.prep.parity) * c.a.prep.requests + c.misc->rid[b]) * 8 + 1 + i] = win;
        }
      }
      // the next step's B operand row b straight from the winner's lanes: lane r8 copies 16-byte
      // chunks r8, r8 + 8, r8 + 16, r8 + 24 of the w1 row (so each load instruction's eight lanes
      // of a request read one whole 128-byte line of the row, which every CTA reads at once),
      // loaded together before their stores; chunk k goes to K block k / 4, column k % 4 of row b,
      // as at step 0; this step's bias MMAs, the last readers of the operand, completed (every
      // thread waited for their commit above)
      if (active && i + 1 < kRows) {
        uint4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[j] =
              __ldg(reinterpret_cast<uint4 const *>(h.w1 + size_t(win) * kMarkovRank) + r8 + 8 * j);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int const k16 = r8 + 8 * j;
          sts_u128(smem_u32(c.smem + kSmemHeadW1s) + uint32_t(k16 >> 2) * (kBatchCap * kSw64) +
                       swz64_off(b, k16 & 3),
                   v[j]);
        }
      }
    }
    fence_proxy_async_smem(); // the next step's w1 rows, then the barrier: its bias MMAs (async
                              // proxy) read them
    tc_fence_before();
    consumer_sync();
    tc_fence_after();
  }
}

} // namespace
} // namespace dspark_draft
