#pragma once

// OP attention (one layer, this rank's 8 heads of 256): q/k Gemma norm + NeoX RoPE on the first 64 dims and split-KV attention
// chunks over the block_end sliding window: every block row attends keys [kv_len - min(kv_len, 2048), kv_len), kv_len = P + 7;
// the window rows at positions >= P are the block's own fresh K / V (bidirectional inside the block), the earlier rows come
// from the context cache (row = position; the commit kernel wrote them). The block's K / V is not written back (the next
// commit overwrites those rows with the target-derived context K / V).

#include "common/sync.cuh"

namespace dspark_draft {
namespace {

// One work item = one 64-key chunk for the 4 heads of one half (28 query rows, local row token * 4 + head % 4) in two 16-row
// tiles (the last pads rows 28-31), spread over the eight warps: warp (tile m = warp / 4, quarter q = warp % 4) takes keys
// 16 q .. 16 q + 15 of the scores (the full 256-dim reduction, the same MMA sequence per score as one warp per tile) and dims
// 64 q .. 64 q + 63 of P x V (keys in order, the same MMA sequence per output). The row max over the chunk and the row sums go
// through shared memory, the BF16 numerators P through a padded shared tile. Unnormalized output and (max, sum) per row go to
// the arena at the query row token * 8 + head.
__device__ void attention_chunk(Ctx &c, int chunk, int half, int keys, int first) {
  static_assert(kConsumerWarps == 4 * kItemTiles && kChunk == 4 * 16 && kHeadDim == 4 * 64, "warp = (row tile, key / dim quarter)");
  int const lane = c.lane, g = lane >> 2, tig = lane & 3;
  int const m = c.warp >> 2, kq = c.warp & 3;
  int const m0 = m * 16;
  uint32_t const sq = smem_u32(c.smem + kSmemQ), sk = smem_u32(c.smem + kSmemK), sv = smem_u32(c.smem + kSmemV);
  uint16_t *sp = reinterpret_cast<uint16_t *>(c.smem + kSmemP);
  float *s_max = reinterpret_cast<float *>(c.smem + kSmemPStat); // [m][q][16 rows]
  float *s_sum = s_max + kItemTiles * 4 * 16;
  // scores over the 256 dims as two FP32 MMA chains (even / odd 16-dim steps, half the dependent depth), added at the end
  float s[2][4], s2[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
    s2[nt][0] = s2[nt][1] = s2[nt][2] = s2[nt][3] = 0.0f;
  }
#pragma unroll
  for (int ks = 0; ks < kHeadDim / 16; ++ks) {
    uint32_t qa[4], kb[4];
    ldsm_x4(qa, sq + ((m0 + (lane & 15)) * kARow + ks * 16 + (lane >> 4) * 8) * 2);
    ldsm_x4(kb, sk + ((kq * 16 + (lane & 7) + (lane >> 4) * 8) * kARow + ks * 16 + ((lane >> 3) & 1) * 8) * 2);
    if (ks & 1) {
      mma_bf16_reg(s2[0], qa, kb[0], kb[1]);
      mma_bf16_reg(s2[1], qa, kb[2], kb[3]);
    } else {
      mma_bf16_reg(s[0], qa, kb[0], kb[1]);
      mma_bf16_reg(s[1], qa, kb[2], kb[3]);
    }
  }
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      s[nt][j] += s2[nt][j];
  float row_max[2] = {kNegInf, kNegInf};
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const key = first + (2 * kq + nt) * 8 + tig * 2 + (j & 1);
      s[nt][j] = key < keys ? s[nt][j] * kSoftmaxScaleLog2 : kNegInf;
      row_max[j >> 1] = fmaxf(row_max[j >> 1], s[nt][j]);
    }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    row_max[h] = fmaxf(row_max[h], __shfl_xor_sync(0xffffffffu, row_max[h], 1));
    row_max[h] = fmaxf(row_max[h], __shfl_xor_sync(0xffffffffu, row_max[h], 2));
  }
  if (tig == 0) {
    s_max[(m * 4 + kq) * 16 + g] = row_max[0];
    s_max[(m * 4 + kq) * 16 + g + 8] = row_max[1];
  }
  consumer_sync();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float v = s_max[(m * 4) * 16 + g + 8 * h];
#pragma unroll
    for (int q = 1; q < 4; ++q)
      v = fmaxf(v, s_max[(m * 4 + q) * 16 + g + 8 * h]);
    row_max[h] = v;
  }
  float row_sum[2] = {0.0f, 0.0f};
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      s[nt][j] = exp2f(s[nt][j] - row_max[j >> 1]);
      row_sum[j >> 1] += s[nt][j];
    }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    row_sum[h] += __shfl_xor_sync(0xffffffffu, row_sum[h], 1);
    row_sum[h] += __shfl_xor_sync(0xffffffffu, row_sum[h], 2);
  }
  // the warp's BF16 numerators: rows g, g + 8 of the tile, keys 16 kq + 8 nt + 2 tig, + 1
  uint32_t *p0 = reinterpret_cast<uint32_t *>(sp + (m0 + g) * kPRow + kq * 16 + tig * 2);
  uint32_t *p1 = reinterpret_cast<uint32_t *>(sp + (m0 + g + 8) * kPRow + kq * 16 + tig * 2);
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    p0[4 * nt] = pack_bf16(s[nt][0], s[nt][1]);
    p1[4 * nt] = pack_bf16(s[nt][2], s[nt][3]);
  }
  if (tig == 0) {
    s_sum[(m * 4 + kq) * 16 + g] = row_sum[0];
    s_sum[(m * 4 + kq) * 16 + g + 8] = row_sum[1];
  }
  consumer_sync();
  // local rows lr0 = m0 + g, lr1 = lr0 + 8 -> query rows token * 8 + head
  int const lr0 = m0 + g, lr1 = lr0 + 8;
  int const r0 = (lr0 >> 2) * kQHeads + half * kHalfHeads + (lr0 & 3), r1 = (lr1 >> 2) * kQHeads + half * kHalfHeads + (lr1 & 3);
  bool const ok0 = lr0 < kItemRows, ok1 = lr1 < kItemRows;
  float *partial = at<float>(c.arena, kAttnPartial) + size_t(chunk) * kAttnRows * kHeadDim;
  // P x V for dims 64 kq .. 64 kq + 63 (keys in order)
  float o[8][4];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt)
    o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  uint32_t const spa = smem_u32(sp);
#pragma unroll
  for (int ks = 0; ks < kChunk / 16; ++ks) {
    uint32_t a[4];
    ldsm_x4(a, spa + ((m0 + (lane & 15)) * kPRow + ks * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      uint32_t vb[4];
      ldsm_x4_t(vb, sv + ((ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kARow + kq * 64 + dp * 16 + (lane >> 4) * 8) * 2);
      mma_bf16_reg(o[2 * dp], a, vb[0], vb[1]);
      mma_bf16_reg(o[2 * dp + 1], a, vb[2], vb[3]);
    }
  }
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    int const dim = kq * 64 + dt * 8 + tig * 2;
    if (ok0)
      *reinterpret_cast<float2 *>(partial + size_t(r0) * kHeadDim + dim) = make_float2(o[dt][0], o[dt][1]);
    if (ok1)
      *reinterpret_cast<float2 *>(partial + size_t(r1) * kHeadDim + dim) = make_float2(o[dt][2], o[dt][3]);
  }
  if (kq == 0 && tig == 0) {
    float total[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = s_sum[(m * 4) * 16 + g + 8 * h];
#pragma unroll
      for (int q = 1; q < 4; ++q)
        v += s_sum[(m * 4 + q) * 16 + g + 8 * h];
      total[h] = v;
    }
    float *stats = at<float>(c.arena, kAttnStats) + size_t(chunk) * 2;
    if (ok0)
      *reinterpret_cast<float2 *>(stats + size_t(r0) * kMaxChunks * 2) = make_float2(row_max[0], total[0]);
    if (ok1)
      *reinterpret_cast<float2 *>(stats + size_t(r1) * kMaxChunks * 2) = make_float2(row_max[1], total[1]);
  }
}

// Layer-constant attention inputs, staged at kernel entry without waiting: the raw q / k norm weights of the layer (BF16, 1 + w
// is formed at use) and the block rows' cos | sin, as 16-byte cp.async copies that the qkv prologue's mbarrier wait does not
// cover: build_qkv waits for them itself (cp.async.wait_all + barrier) before reading.
__device__ __forceinline__ uint16_t *qk_norm_raw(SmemMisc *misc) { return reinterpret_cast<uint16_t *>(&misc->qkw[1][0][0]); }
__device__ void stage_attention(Ctx &c, int layer) {
  static_assert(2 * kHeadDim / 8 + kRows * kRotaryDim / 4 <= kConsumerThreads, "one 16-byte copy per thread");
  static_assert(kLayers >= 2 && 2 * kHeadDim * 2 <= int(sizeof(float)) * 2 * kHeadDim, "raw norm weights in qkw[1]");
  constexpr int kNormChunks = 2 * kHeadDim / 8; // 64
  LayerArgs const &la = c.a.layer[layer];
  if (c.tid < kNormChunks) {
    uint16_t const *src = (c.tid < kHeadDim / 8 ? la.q_norm : la.k_norm) + (c.tid % (kHeadDim / 8)) * 8;
    cp_async_16(smem_u32(qk_norm_raw(c.misc) + c.tid * 8), src);
  } else if (c.tid < kNormChunks + kRows * kRotaryDim / 4) {
    int const i = c.tid - kNormChunks, t = i / (kRotaryDim / 4), j = i % (kRotaryDim / 4);
    cp_async_16(smem_u32(&c.misc->cs[t][4 * j]), c.a.cos_sin + size_t(c.misc->positions[t]) * kRotaryDim + 4 * j);
  }
}

// One q / k row (warp-wide: lane l holds words l, 32 + l, 64 + l, 96 + l of the raw row, i.e. dims 2l, 2l + 1 of each 64-dim
// quarter): Gemma norm over the 256 dims (wt = the raw bf16 norm weight), NeoX RoPE on the first 64 dims with the row's cos | sin
// (the RoPE partner of the lane's first two dims sits in lane l ^ 16), BF16 pairs to dst[32 h + l].
__device__ __forceinline__ void norm_rope_row(uint64_t const (&w)[4], uint16_t const *wt, float const *cs, float eps, int lane,
                                              uint32_t *dst) {
  constexpr int kQuarters = kHeadDim / 64;
  float x[kQuarters][2], ss = 0.0f;
#pragma unroll
  for (int h = 0; h < kQuarters; ++h) {
    x[h][0] = bf2f(uint16_t(w[h]));
    x[h][1] = bf2f(uint16_t(w[h] >> 16));
    ss += x[h][0] * x[h][0] + x[h][1] * x[h][1];
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, mask);
  float const inv_rms = rsqrtf(ss / float(kHeadDim) + eps);
  float n[kQuarters][2];
#pragma unroll
  for (int h = 0; h < kQuarters; ++h) {
    n[h][0] = x[h][0] * inv_rms * (1.0f + bf2f(wt[64 * h + 2 * lane]));
    n[h][1] = x[h][1] * inv_rms * (1.0f + bf2f(wt[64 * h + 2 * lane + 1]));
  }
  int const ci = (2 * lane) & 31; // cos / sin index of the lane's first two dims (mod the rotary half)
  float const p0 = __shfl_xor_sync(0xffffffffu, n[0][0], 16), p1 = __shfl_xor_sync(0xffffffffu, n[0][1], 16);
  float const cos0 = cs[ci], cos1 = cs[ci + 1], sin0 = cs[kRotaryDim / 2 + ci], sin1 = cs[kRotaryDim / 2 + ci + 1];
  // dims d < 32: n[d] cos - n[d + 32] sin; dims d + 32: n[d + 32] cos + n[d] sin
  float const o0 = lane < 16 ? n[0][0] * cos0 - p0 * sin0 : n[0][0] * cos0 + p0 * sin0;
  float const o1 = lane < 16 ? n[0][1] * cos1 - p1 * sin1 : n[0][1] * cos1 + p1 * sin1;
  dst[lane] = pack_bf16(o0, o1);
#pragma unroll
  for (int h = 1; h < kQuarters; ++h)
    dst[32 * h + lane] = pack_bf16(n[h][0], n[h][1]);
}

// The layer's attention operands of one head half in shared memory: q of the half's 28 block rows after the Gemma q norm + NeoX
// RoPE on the first 64 dims, and the block's fresh K (k norm + RoPE) and V rows, all BF16, polled from the qkv LL words. Warp w
// owns rows w, w + 8, ... (q rows 0-27: token * 4 + head % 4, k rows 28-34, v rows 35-41); lane l holds the words l, 32 + l,
// 64 + l, 96 + l (dims 2l, 2l + 1 of each 64-dim quarter), so the RoPE partner of its first two dims sits in lane l ^ 16.
// Only a chunk that holds block keys (fresh_keys) needs the fresh K / V rows: the other items poll their q rows only.
__device__ void build_qkv(Ctx &c, int layer, int half, bool fresh_keys) {
  constexpr int kAllRows = kItemRows + 2 * kRows; // 42
  constexpr int kPer = (kAllRows + kConsumerWarps - 1) / kConsumerWarps;
  int const nrows = fresh_keys ? kAllRows : kItemRows;
  constexpr int kQuarters = kHeadDim / 64; // 4 words per lane
  uint16_t *sq = reinterpret_cast<uint16_t *>(c.smem + kSmemQ);
  uint16_t *fresh = reinterpret_cast<uint16_t *>(c.smem + kSmemFresh);
  uint16_t const *s_qkw = qk_norm_raw(c.misc);
  float const *s_cs = &c.misc->cs[0][0];
  uint64_t const *src = qkv_ll(c.arena, layer);
  uint32_t const tag = ll_tag(c.epoch);
  int const lane = c.lane;
  auto row_words = [&](int row) -> uint64_t const * {
    int const t = row < kItemRows ? row / kHalfHeads : (row - kItemRows) % kRows;
    int const col = row < kItemRows ? (half * kHalfHeads + row % kHalfHeads) * kHeadDim : kQSize + (row - kItemRows) / kRows * kHeadDim;
    return src + t * kQkvLLRowWords + col / 2;
  };
  uint64_t w[kPer][kQuarters];
#pragma unroll
  for (int b = 0; b < kPer; ++b) {
    int const row = c.warp + kConsumerWarps * b;
#pragma unroll
    for (int h = 0; h < kQuarters; ++h)
      w[b][h] = row < nrows ? ld_relaxed_gpu_u64(row_words(row) + 32 * h + lane) : ll_word(0, tag);
  }
  unsigned long long start = 0;
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int b = 0; b < kPer; ++b)
#pragma unroll
      for (int h = 0; h < kQuarters; ++h)
        ready &= ll_ok(w[b][h], tag);
    if (ready)
      break;
    if (start == 0)
      start = globaltimer();
    else
      check_deadline(start);
    __nanosleep(128); // the rows land as a burst: fewer poll rounds keep L2 free for the GEMM's last wave
#pragma unroll
    for (int b = 0; b < kPer; ++b) {
      int const row = c.warp + kConsumerWarps * b;
#pragma unroll
      for (int h = 0; h < kQuarters; ++h)
        if (!ll_ok(w[b][h], tag))
          w[b][h] = ld_relaxed_gpu_u64(row_words(row) + 32 * h + lane);
    }
  }
  // the staged norm weights and cos | sin (entry cp.async) are complete and visible before the rows below read them
  cp_async_wait_all();
  consumer_sync();
  // the last tile's padding rows read zeros
  for (int i = c.tid; i < (kItemTiles * 16 - kItemRows) * (kHeadDim / 8); i += kConsumerThreads)
    *reinterpret_cast<int4 *>(sq + (kItemRows + i / (kHeadDim / 8)) * kARow + (i % (kHeadDim / 8)) * 8) = make_int4(0, 0, 0, 0);
  int const ci = (2 * lane) & 31; // cos / sin index of the lane's first two dims (mod the rotary half)
#pragma unroll
  for (int b = 0; b < kPer; ++b) {
    int const row = c.warp + kConsumerWarps * b;
    if (row >= nrows)
      continue;
    if (row >= kItemRows + kRows) { // v: stored as is
      uint32_t *dst = reinterpret_cast<uint32_t *>(fresh + (row - kItemRows) * kHeadDim);
#pragma unroll
      for (int h = 0; h < kQuarters; ++h)
        dst[32 * h + lane] = uint32_t(w[b][h]);
      continue;
    }
    bool const q = row < kItemRows;
    int const t = q ? row / kHalfHeads : row - kItemRows;
    float x[kQuarters][2], ss = 0.0f;
#pragma unroll
    for (int h = 0; h < kQuarters; ++h) {
      x[h][0] = bf2f(uint16_t(w[b][h]));
      x[h][1] = bf2f(uint16_t(w[b][h] >> 16));
      ss += x[h][0] * x[h][0] + x[h][1] * x[h][1];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      ss += __shfl_xor_sync(0xffffffffu, ss, mask);
    float const inv_rms = rsqrtf(ss / float(kHeadDim) + c.a.eps);
    uint16_t const *wt = s_qkw + (q ? 0 : kHeadDim);
    float n[kQuarters][2];
#pragma unroll
    for (int h = 0; h < kQuarters; ++h) {
      n[h][0] = x[h][0] * inv_rms * (1.0f + bf2f(wt[64 * h + 2 * lane]));
      n[h][1] = x[h][1] * inv_rms * (1.0f + bf2f(wt[64 * h + 2 * lane + 1]));
    }
    float const p0 = __shfl_xor_sync(0xffffffffu, n[0][0], 16), p1 = __shfl_xor_sync(0xffffffffu, n[0][1], 16);
    float const *cs = s_cs + t * kRotaryDim;
    float const cos0 = cs[ci], cos1 = cs[ci + 1], sin0 = cs[kRotaryDim / 2 + ci], sin1 = cs[kRotaryDim / 2 + ci + 1];
    // dims d < 32: n[d] cos - n[d + 32] sin; dims d + 32: n[d + 32] cos + n[d] sin
    float const o0 = lane < 16 ? n[0][0] * cos0 - p0 * sin0 : n[0][0] * cos0 + p0 * sin0;
    float const o1 = lane < 16 ? n[0][1] * cos1 - p1 * sin1 : n[0][1] * cos1 + p1 * sin1;
    uint32_t *dst = reinterpret_cast<uint32_t *>(q ? sq + row * kARow : fresh + t * kHeadDim);
    dst[lane] = pack_bf16(o0, o1);
#pragma unroll
    for (int h = 1; h < kQuarters; ++h)
      dst[32 * h + lane] = pack_bf16(n[h][0], n[h][1]);
  }
  consumer_sync();
}

// The combine's block operands of query row (token t, head): the row's q and the 7 block k rows (q / k norm + RoPE, BF16) and v
// rows (BF16) into shared memory, from the qkv LL6 words. Warp w builds rows w and w + 8 of [q, k 0-6, v 0-6].
__device__ void build_block_rows(Ctx &c, int layer, int t, int head) {
  constexpr int kBlockRows = 1 + 2 * kRows; // 15
  constexpr int kQuarters = kHeadDim / 64;
  uint64_t const *src = qkv_ll(c.arena, layer);
  uint32_t const tag = ll_tag(c.epoch);
  int const lane = c.lane;
  auto row_words = [&](int r) -> uint64_t const * {
    if (r == 0)
      return src + t * kQkvLLRowWords + head * (kHeadDim / 2);
    int const kv = (r - 1) / kRows, tt = (r - 1) % kRows;
    return src + tt * kQkvLLRowWords + (kQSize + kv * kHeadDim) / 2;
  };
  uint64_t w[2][kQuarters];
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    int const r = c.warp + kConsumerWarps * b;
#pragma unroll
    for (int h = 0; h < kQuarters; ++h)
      w[b][h] = r < kBlockRows ? ld_relaxed_gpu_u64(row_words(r) + 32 * h + lane) : ll_word(0, tag);
  }
  unsigned long long start = 0;
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int h = 0; h < kQuarters; ++h)
        ready &= ll_ok(w[b][h], tag);
    if (ready)
      break;
    if (start == 0)
      start = globaltimer();
    else
      check_deadline(start);
    __nanosleep(64);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      int const r = c.warp + kConsumerWarps * b;
#pragma unroll
      for (int h = 0; h < kQuarters; ++h)
        if (!ll_ok(w[b][h], tag))
          w[b][h] = ld_relaxed_gpu_u64(row_words(r) + 32 * h + lane);
    }
  }
  // the staged norm weights and cos | sin (stage_attention's entry cp.async) are complete and visible before the rows read them
  cp_async_wait_all();
  consumer_sync();
  uint16_t const *s_qkw = qk_norm_raw(c.misc);
  float const *s_cs = &c.misc->cs[0][0];
  uint32_t *s_q = reinterpret_cast<uint32_t *>(c.smem + kSmemCombQ);
  uint32_t *s_k = reinterpret_cast<uint32_t *>(c.smem + kSmemCombK);
  uint32_t *s_v = reinterpret_cast<uint32_t *>(c.smem + kSmemCombV);
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    int const r = c.warp + kConsumerWarps * b;
    if (r >= kBlockRows)
      continue;
    uint64_t const wr[kQuarters] = {w[b][0], w[b][1], w[b][2], w[b][3]};
    if (r == 0) {
      norm_rope_row(wr, s_qkw, s_cs + t * kRotaryDim, c.a.eps, lane, s_q);
    } else if (r <= kRows) {
      norm_rope_row(wr, s_qkw + kHeadDim, s_cs + (r - 1) * kRotaryDim, c.a.eps, lane, s_k + (r - 1) * (kHeadDim / 2));
    } else {
#pragma unroll
      for (int h = 0; h < kQuarters; ++h)
        s_v[(r - 1 - kRows) * (kHeadDim / 2) + 32 * h + lane] = uint32_t(wr[h]);
    }
  }
  consumer_sync();
}

__device__ void attention_phase(Ctx &c, int layer) {
  LayerArgs const &la = c.a.layer[layer];
  int const kv_len = c.misc->kv_len;
  int const keys = kv_len < kWindow ? kv_len : kWindow;
  int const start = kv_len - keys;
  // The chunks cover the window's context keys [start, P) only; the block's own 7 keys (positions >= P, bidirectional) are merged
  // by the combine (FP32 scores against the block's fresh K / V), so no item waits for the k / v units of qkv's last wave.
  int const ctx_keys = keys - kRows;
  int const chunks = (ctx_keys + kChunk - 1) / kChunk;
  int const items = 2 * chunks;
  uint16_t *sk = reinterpret_cast<uint16_t *>(c.smem + kSmemK);
  uint16_t *sv = reinterpret_cast<uint16_t *>(c.smem + kSmemV);
  int built_half = -1;
  for (int item = first_attention_item(c.cta); item < items; item += c.grid) {
    int const chunk = item_chunk(item), half = item_half(item);
    int const first = chunk * kChunk;
    for (int i = c.tid; i < kChunk * (kHeadDim / 8); i += kConsumerThreads) {
      int const row = i / (kHeadDim / 8), part = i % (kHeadDim / 8);
      int const pos = start + first + row;
      if (first + row < ctx_keys) {
        cp_async_16(smem_u32(sk + row * kARow + part * 8), la.k_cache + size_t(pos) * kHeadDim + part * 8);
        cp_async_16(smem_u32(sv + row * kARow + part * 8), la.v_cache + size_t(pos) * kHeadDim + part * 8);
      } else {
        *reinterpret_cast<int4 *>(sk + row * kARow + part * 8) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4 *>(sv + row * kARow + part * 8) = make_int4(0, 0, 0, 0);
      }
    }
    if (built_half != half) {
      build_qkv(c, layer, half, false); // polls the q words while the chunk's K / V copies are in flight
      built_half = half;
    }
    cp_async_wait_all();
    consumer_sync();
    attention_chunk(c, chunk, half, ctx_keys, first);
    consumer_sync();
  }
  cp_async_wait_all(); // CTAs without an item: the entry copies of stage_attention retire here
  if (c.tid == 0)
    red_add_release_gpu(signal(c.arena, kSigAttn, layer, c.cta), 1u);
}

} // namespace
} // namespace dspark_draft
