#pragma once
#include "include/sm100/collective/op_routed.cuh"

namespace mega_moe_b5_16::kernels {
// ---- Epilogue warps 0-3: B staging, accumulator drain, hand-offs ----
// FC1 B chunk j of group g into B buffer qb: N8 -> K half j (16-byte chunks
// 96j..96j+95 of each row); N16 -> K quarter j (chunks 48j..48j+47), column n
// in N8 block n / 8; N32 -> K eighth j (chunks 24j..24j+23), the same blocks.
// Padded
// columns are zero; the chunk's K64 scale words go to the resident scale
// columns of every lane group (lane n holds column n). Every thread requests
// all of its global words before storing any of them.
// One copy for every width (N8: 96-chunk halves, N16: 48-chunk quarters,
// N32: 24-chunk eighths).
// The copy itself, from the packed input row of column n's token (src, null
// for a padded column) and the scale row of column `lane`'s token (sf, null
// beyond the group).
__device__ inline void stage_fc1_rows(uint8_t const *src, uint4 const *sf, int width, int j, int qb,
                                      uint32_t tmem) {
  int const tid = threadIdx.x;
  bool const wide = width > kChunk;
  // Every call token's input rows are packed (relayed by consumer warp 6).
  if (j == 0)
    wait_bar(bar(kBarInputs), 0);
  bool const widest = width == kMaxWidth;
  int const row_chunks = widest ? kFc1QuarterChunks / 2
                         : wide ? kFc1QuarterChunks
                                : 2 * kFc1QuarterChunks;
  int const first = j * row_chunks;
  uint8_t *const input = dynamic_smem() + kFc1Input + qb * kFc1QuarterBytes;
  // Thread tid copies column n = tid % width, chunks tid / width + (128 / width) m: six
  // 16-byte words at every width.
  int const shift = widest ? 5 : wide ? 4 : 3, n = tid & (width - 1), step = 128 >> shift;
  constexpr int kPer = 6;
  static_assert(kPer * 128 == 2 * kFc1QuarterChunks * kChunk &&
                kPer * 128 == kFc1QuarterChunks * kWideN &&
                kPer * 128 == (kFc1QuarterChunks / 2) * kMaxWidth);
  uint4 v[kPer];
#pragma unroll
  for (int m = 0; m < kPer; ++m) {
    int const c = (tid >> shift) + step * m;
    v[m] = src ? *reinterpret_cast<uint4 const *>(src + (first + c) * 16) : make_uint4(0, 0, 0, 0);
  }
  // Scale words: one per K64 group (two 16-byte chunks), four per uint4
  // (twelve uint4 for an N8 half, six for an N16 quarter, three for an N32
  // eighth).
  constexpr int kMaxWords = 2 * kFc1QuarterChunks / 8;
  int const words = row_chunks / 8;
  uint4 const *scales = sf ? sf + first / 8 : nullptr;
  uint4 q[kMaxWords];
#pragma unroll
  for (int w = 0; w < kMaxWords; ++w)
    q[w] = scales && w < words ? scales[w] : make_uint4(0, 0, 0, 0);
  int const block = row_chunks * 128; // N8 column block stride of a wide chunk
#pragma unroll
  for (int m = 0; m < kPer; ++m) {
    int const c = (tid >> shift) + step * m;
    uint8_t *const dst = wide ? input + (n >> 3) * block + c * 128 + (n & 7) * 16
                              : input + c * 128 + n * 16;
    *reinterpret_cast<uint4 *>(dst) = v[m];
  }
  // The width is uniform over the epilogue warps: every warp runs the same
  // (aligned) tensor-memory stores.
#pragma unroll
  for (int jj = 0; jj < kMaxWords / 2; ++jj)
    if (jj < words / 2) {
      uint32_t const w[8] = {q[2 * jj].x,     q[2 * jj].y,     q[2 * jj].z,     q[2 * jj].w,
                             q[2 * jj + 1].x, q[2 * jj + 1].y, q[2 * jj + 1].z, q[2 * jj + 1].w};
      tmem_store_spaced8(tmem + kFc1Sfb + first + 16 * jj + lane_base(tid / 32), w);
    }
  // An N32 eighth's last four K64 groups.
  static_assert((kFc1QuarterChunks / 2) / 8 == 3 && kMaxWords > 2);
  if (widest) {
    uint32_t const w[4] = {q[2].x, q[2].y, q[2].z, q[2].w};
    tmem_store_spaced4(tmem + kFc1Sfb + first + 16 + lane_base(tid / 32), w);
  }
  tmem_wait_store();
}
__device__ inline void stage_fc1_chunk(Args const &a, int g, int width, int j, int qb,
                                       uint32_t tmem) {
  int const tid = threadIdx.x, lane = tid & 31, size = group_size(g), n = tid & (width - 1);
  uint8_t const *src =
      n < size ? routed_input(a) + size_t(group_route(g, n) / K) * (H / 2) : nullptr;
  uint4 const *sf =
      lane < size ? reinterpret_cast<uint4 const *>(routed_input_sf(a) +
                                                    size_t(group_route(g, lane) / K) * (H / 16))
                  : nullptr;
  stage_fc1_rows(src, sf, width, j, qb, tmem);
}
// N32 eighths 2..7 are staged from words requested two eighths ahead: an
// eighth spans one page, so its staging must not wait on the global round
// trip. The same copy as stage_fc1_chunk, split into the requests and the
// stores (eighth j: 16-byte chunks 24j..24j+23 in buffer qb).
struct Eighth {
  uint4 v[6];
  uint4 q[3];
};
__device__ __forceinline__ void load_eighth(Args const &a, int g, int j, Eighth &x) {
  int const tid = threadIdx.x, lane = tid & 31, size = group_size(g);
  // Every call token's input rows are packed (relayed by consumer warp 6).
  if (j == 0)
    wait_bar(bar(kBarInputs), 0);
  int const first = j * (kFc1QuarterChunks / 2), n = tid & (kMaxWidth - 1);
  uint8_t const *src =
      n < size ? routed_input(a) + size_t(group_route(g, n) / K) * (H / 2) : nullptr;
#pragma unroll
  for (int m = 0; m < 6; ++m) {
    int const c = (tid >> 5) + 4 * m;
    x.v[m] = src ? *reinterpret_cast<uint4 const *>(src + (first + c) * 16) : make_uint4(0, 0, 0, 0);
  }
  uint4 const *scales =
      lane < size ? reinterpret_cast<uint4 const *>(routed_input_sf(a) +
                                                    size_t(group_route(g, lane) / K) * (H / 16)) +
                        first / 8
                  : nullptr;
#pragma unroll
  for (int w = 0; w < 3; ++w)
    x.q[w] = scales ? scales[w] : make_uint4(0, 0, 0, 0);
}
__device__ __forceinline__ void store_eighth(int j, int qb, Eighth const &x, uint32_t tmem) {
  int const tid = threadIdx.x, first = j * (kFc1QuarterChunks / 2), n = tid & (kMaxWidth - 1);
  uint8_t *const input = dynamic_smem() + kFc1Input + qb * kFc1QuarterBytes;
#pragma unroll
  for (int m = 0; m < 6; ++m) {
    int const c = (tid >> 5) + 4 * m;
    *reinterpret_cast<uint4 *>(input + (n >> 3) * fc1_block(kMaxWidth) + c * 128 + (n & 7) * 16) =
        x.v[m];
  }
  uint32_t const sfb = tmem + kFc1Sfb + first + lane_base(tid / 32);
  uint32_t const w8[8] = {x.q[0].x, x.q[0].y, x.q[0].z, x.q[0].w,
                          x.q[1].x, x.q[1].y, x.q[1].z, x.q[1].w};
  tmem_store_spaced8(sfb, w8);
  uint32_t const w4[4] = {x.q[2].x, x.q[2].y, x.q[2].z, x.q[2].w};
  tmem_store_spaced4(sfb + 16, w4);
  tmem_wait_store();
}
// FC2 B operand of buffer b: the group's FC1 outputs, already in the column
// layout, and their six K64 scale words per column. With `published`, the
// epilogue has already acquired the group's six FC1 flags (fc1_published:
// one acquire per tile, then bar.red over the epilogue warps).
__device__ inline void stage_fc2(Args const &a, int g, int width, int b, uint32_t tmem,
                                 uint32_t generation, bool published) {
  int const tid = threadIdx.x, lane = tid & 31;
  if (!published) {
    if (tid < kFc1Units)
      wait_flag(mid_flag(a, g, tid), generation);
    epilogue_sync();
  }
  if (tid == 0) {
    expect_bytes(bar(kBarFc2Copy + b * 8), mid_scales(width));
    bulk_load(dynamic_smem() + kFc2Input + b * kFc2InputStride, mid(a, g), mid_scales(width),
              bar(kBarFc2Copy + b * 8));
  }
  uint32_t const *scales = reinterpret_cast<uint32_t const *>(
      mid(a, g) + mid_scales(width) + (lane & (width - 1)) * (I / 16));
  uint32_t w[8];
#pragma unroll
  for (int v = 0; v < 8; ++v)
    w[v] = lane < width && v < I / 64 ? scales[v] : 0u;
  tmem_store_spaced8(tmem + kFc2Sfb + kFc2SfbStride * b + lane_base(tid / 32), w);
  tmem_wait_store();
}
// Generic shared stores and tensor-memory stores precede the issuer's MMAs.
__device__ __forceinline__ void staged(uint32_t barrier) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  fence_before();
  epilogue_sync();
  if (threadIdx.x == 0)
    arrive_bar(barrier);
}
// The CTA's B chunk c = chunk j of group g's FC1 unit: once chunk c - 3 (the
// previous use of buffer c % 3) retired, stage it and release it to the
// issuer. The resident scale columns are indexed by K, not by buffer: the
// first two chunks of a unit wait for chunk c - 2 instead (the double-buffer
// distance: a unit's chunk 0 shares no K with the previous unit's last chunk,
// its chunk 1 waits for that chunk to retire), every later chunk only shares
// K with chunks c - 3 and before. Buffer (c - 2) % 3 is next used by chunk
// c + 1, so the parity of chunk c - 2's phase is unambiguous.
__device__ __forceinline__ void wait_fc1_buffer(int c, int j) {
  int const back = j < 2 ? 2 : kFc1Buffers;
  if (c >= back)
    wait_bar(bar(kBarBFree + ((c - back) % kFc1Buffers) * 8), ((c - back) / kFc1Buffers) & 1);
}
__device__ inline void prepare_fc1_chunk(Args const &a, Unit const &u, int c, int j,
                                         uint32_t tmem) {
  wait_fc1_buffer(c, j);
  stage_fc1_chunk(a, u.group(), u.width(), j, c % kFc1Buffers, tmem);
  staged(bar(kBarB + (c % kFc1Buffers) * 8));
}
// Warm start: the CTA's first unit is the FC1 unit of tile role % 6 of an
// own-first (claim-prefix) group, whose expert is known at kBarGroupsOwn. If
// the expert holds at most sixteen routes (one N8 or N16 group), the unit's
// first two B chunks (N8: both K halves, N16: K quarters 0-1) are staged as
// soon as the token masks are final (kBarMasks), while the producer warps
// still build the group tables: the group's column n is the expert's n-th
// route, this group's tokens first, then the other group's, each in token
// order (build_groups' slot order), so the unit's first MMAs need not wait
// for the tables and a B staging round trip after kBarGroups.
// Returns whether the chunks were staged (uniform over the epilogue warps).
__device__ inline bool prestage_first_unit(Args const &a, int role, uint32_t tmem) {
  int const tid = threadIdx.x, tokens = a.tokens, own = own_group(a);
  int const first = group_begin(a, own), last = group_end(a, own);
  int const e = group_expert(role / kFc1Units);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  int const words = (tokens + 63) / 64;
  auto below = [](int x, int word) -> unsigned long long {
    int const b = x - 64 * word;
    return b <= 0 ? 0ull : b >= 64 ? ~0ull : (1ull << b) - 1ull;
  };
  int count = 0;
#pragma unroll
  for (int w = 0; w < kMaskWords; ++w)
    if (w < words)
      count += __popcll(masks[kMaskWords * e + w]);
  if (count > kWideN)
    return false;
  int const width = count > kChunk ? kWideN : kChunk;
  // Column n's token: the n-th set bit of this group's part of the mask,
  // then of the other group's part.
  int const n = tid & (width - 1);
  int token = -1, rank = n;
#pragma unroll 1
  for (int part = 0; part < 2 && token < 0; ++part)
#pragma unroll 1
    for (int w = 0; w < words && token < 0; ++w) {
      unsigned long long const own_w = below(last, w) & ~below(first, w);
      unsigned long long m = masks[kMaskWords * e + w] & (part == 0 ? own_w : ~own_w);
      int const c = __popcll(m);
      if (rank < c) {
#pragma unroll 1
        for (int k = 0; k < rank; ++k)
          m &= m - 1ull;
        token = 64 * w + __ffsll(static_cast<long long>(m)) - 1;
      } else {
        rank -= c;
      }
    }
  int const lane = tid & 31;
  uint8_t const *src = token >= 0 ? routed_input(a) + size_t(token) * (H / 2) : nullptr;
  // Lanes 0..width-1 hold columns 0..width-1 (n = lane): the scale rows of
  // the group.
  uint4 const *sf = lane < width && token >= 0
                        ? reinterpret_cast<uint4 const *>(routed_input_sf(a) + size_t(token) * (H / 16))
                        : nullptr;
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    stage_fc1_rows(src, sf, width, j, j, tmem);
    staged(bar(kBarB + j * 8));
  }
  return true;
}
// Chunk c = eighth j of an N32 unit, from words already requested
// (load_eighth): once its buffer's previous chunk retired, store and release.
__device__ __forceinline__ void prepare_eighth(int c, int j, Eighth const &x, uint32_t tmem) {
  wait_fc1_buffer(c, j);
  store_eighth(j, c % kFc1Buffers, x, tmem);
  staged(bar(kBarB + (c % kFc1Buffers) * 8));
}
// The chunks of an FC1 unit staged before the previous unit is drained: an
// N32 unit's first three eighths (pages 0..2: its staging runs a page per
// chunk), otherwise the first two chunks.
__device__ __forceinline__ int fc1_early_chunks(int width) { return width == kMaxWidth ? 3 : 2; }
// FC2 unit ordinal s uses B buffer s & 1, last used by unit s - 2.
__device__ inline void prepare_fc2(Args const &a, Unit const &u, int s, uint32_t tmem,
                                   uint32_t generation, bool published) {
  int const b = s & 1;
  if (s >= 2)
    wait_bar(bar(kBarFc2Free + b * 8), ((s - 2) >> 1) & 1);
  stage_fc2(a, u.group(), u.width(), b, tmem, generation, published);
  staged(bar(kBarFc2B + b * 8));
}

// Round-to-nearest-even FP32 -> BF16 pair in one hardware conversion.
__device__ __forceinline__ uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// Drain unit i (its MMAs have completed): FC1 activates and quantizes its 64
// channels into the group's intermediate and publishes them; FC2 writes the
// BF16 alpha-scaled route rows as flag-in-data records.
__device__ __forceinline__ void release_acc(int mask) {
  if (threadIdx.x == 0)
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if ((mask >> x) & 1)
        arrive_bar(bar(kBarAccFree + x * 8));
}
// One copy for every width (N8: one block of eight columns, N16: two, N32: four).
__device__ inline void drain_unit_w(Args const &a, Unit const &u, int base, int mask, float alpha,
                                    uint32_t tmem, uint32_t generation, int width) {
  int const tid = threadIdx.x, warp = tid / 32;
  float *const bridge = smem_at<float>(kBridge);
  int const g = u.group(), tile = u.tile();
  uint32_t const acc = tmem + kAcc + base * kAccBuffer + lane_base(warp);
  int const row = tid; // accumulator row = TMEM lane
  if (u.fc1()) {
    // Rows 0-63 are gate, 64-127 up channels tile*64 + c. The bridge holds
    // kBridgeCols columns: an N32 unit drains in two rounds of two blocks
    // (the accumulator is released after the last round's loads). Epilogue
    // warp w quantizes the NVFP4 block of channels 16w..16w+15 of every
    // column: in a round of `cols` columns (8 or 16), lane part * cols + nl
    // activates channels 16w + part * cpl .. + cpl - 1 (cpl = cols / 2) of
    // column nl, and the block's amax is reduced over its 16 / cpl lanes; the
    // values, roundings and stored bytes are those of the per-channel form.
    // Only the column blocks holding routes are drained: a padded block's
    // intermediate columns are never read by the group's FC2 drains (their
    // FC2 columns are computed but never stored).
    int const warp = tid / 32, lane = tid & 31;
    int const used = (group_size(g) + kChunk - 1) / kChunk;
    uint8_t *const group_mid = mid(a, g);
    constexpr int kRoundBlocks = kBridgeCols / kChunk;
#pragma unroll 1
    for (int h0 = 0; h0 < used; h0 += kRoundBlocks) {
      int const hn = min(kRoundBlocks, used - h0);
      // The previous round's bridge reads are done.
      if (h0 > 0)
        epilogue_sync();
#pragma unroll 1
      for (int h = 0; h < hn; ++h) {
        float v[8];
        tmem_load8(acc + (h0 + h) * kChunk, v);
#pragma unroll
        for (int n = 0; n < kChunk; ++n)
          bridge[(h * kChunk + n) * kBridgeStride + row] = v[n];
      }
      fence_before();
      epilogue_sync();
      if (h0 + hn == used)
        release_acc(mask);
      bool const wide_round = hn == 2; // 16 columns, 8 channels per lane
      int const nl = wide_round ? lane & 15 : lane & 7;
      int const part = wide_round ? lane >> 4 : lane >> 3;
      int const cpl = wide_round ? 8 : 4;
      int const c0 = 16 * warp + part * cpl;
      float4 const *gp = reinterpret_cast<float4 const *>(bridge + nl * kBridgeStride + c0);
      float4 const *up = reinterpret_cast<float4 const *>(bridge + nl * kBridgeStride + 64 + c0);
      float x[8];
      {
        float4 const g0 = gp[0], u0 = up[0];
        x[0] = gated(g0.x * alpha, u0.x * alpha);
        x[1] = gated(g0.y * alpha, u0.y * alpha);
        x[2] = gated(g0.z * alpha, u0.z * alpha);
        x[3] = gated(g0.w * alpha, u0.w * alpha);
      }
      if (wide_round) {
        float4 const g1 = gp[1], u1 = up[1];
        x[4] = gated(g1.x * alpha, u1.x * alpha);
        x[5] = gated(g1.y * alpha, u1.y * alpha);
        x[6] = gated(g1.z * alpha, u1.z * alpha);
        x[7] = gated(g1.w * alpha, u1.w * alpha);
      }
      float amax = fabsf(x[0]);
#pragma unroll
      for (int c = 1; c < 8; ++c)
        if (c < cpl)
          amax = fmaxf(amax, fabsf(x[c]));
      // The block's other parts: lanes nl + cols * k.
      if (!wide_round)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
      uint8_t const code = m3::to_e4m3(fminf(amax * (1.f / 6.f), 448.f));
      float const scale = e4m3_scale(code);
      float inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
      if (!(scale > 0.f))
        inv = 0.f;
      uint32_t bytes = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (2 * k < cpl)
          bytes |= uint32_t(pack_fp4(x[2 * k] * inv, x[2 * k + 1] * inv)) << (8 * k);
      int const n = h0 * kChunk + nl, i = tile * 64 + c0;
      uint8_t *const dst =
          group_mid + (n >> 3) * kFc2Block + (i / 32) * 128 + (n & 7) * 16 + (i % 32) / 2;
      if (wide_round)
        *reinterpret_cast<uint32_t *>(dst) = bytes;
      else
        *reinterpret_cast<uint16_t *>(dst) = uint16_t(bytes);
      if (part == 0)
        group_mid[mid_scales(width) + n * (I / 16) + (tile * 64 + 16 * warp) / 16] = code;
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    epilogue_sync();
    if (threadIdx.x == 0)
      store_release(mid_flag(a, g, tile), generation);
  } else {
    // Six accumulators of N columns: rows 768u + 128m + lane, m = 0..5; read
    // and written eight columns at a time, only the blocks holding routes.
    int const size = group_size(g), used = (size + kChunk - 1) / kChunk;
#pragma unroll 1
    for (int h = 0; h < used; ++h) {
      float v[6][8];
#pragma unroll
      for (int m = 0; m < 6; ++m)
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=f"(v[m][0]), "=f"(v[m][1]), "=f"(v[m][2]), "=f"(v[m][3]), "=f"(v[m][4]),
                       "=f"(v[m][5]), "=f"(v[m][6]), "=f"(v[m][7])
                     : "r"(acc + m * width + h * kChunk)
                     : "memory");
      tmem_wait_load();
      if (h == used - 1) {
        fence_before();
        epilogue_sync();
        release_acc(mask);
      }
      // BF16 alpha-scaled route rows as flag-in-data records: the combine
      // polls each record's generation word.
#pragma unroll
      for (int n = 0; n < kChunk; ++n)
        if (h * kChunk + n < size)
          record_store(routed_record(a, group_route(g, h * kChunk + n), tile, row),
                       bf16x2_rn(v[1][n] * alpha, v[0][n] * alpha),
                       bf16x2_rn(v[3][n] * alpha, v[2][n] * alpha),
                       bf16x2_rn(v[5][n] * alpha, v[4][n] * alpha), generation);
    }
  }
}

__device__ __forceinline__ void drain_unit(Args const &a, Unit const &u, int base, int mask,
                                           float alpha, uint32_t tmem, uint32_t generation) {
  drain_unit_w(a, u, base, mask, alpha, tmem, generation, u.width());
}
// Whether all six FC1 tiles of group g are already published (no wait):
// one acquire per tile, AND-reduced over the epilogue warps.
__device__ inline bool fc1_published(Args const &a, int g, uint32_t generation) {
  int const tid = threadIdx.x;
  uint32_t ok = 1;
  if (tid < kFc1Units)
    ok = int32_t(load_acquire(mid_flag(a, g, tid)) - generation) >= 0;
  uint32_t all;
  asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.and.pred q, 3, 128, p; "
               "selp.u32 %0, 1, 0, q; }"
               : "=r"(all)
               : "r"(ok)
               : "memory");
  return all != 0;
}
// Whether the MMAs of the current unit (accumulator buffer x, its use count
// `uses`) have completed (thread 0's non-blocking test, OR-reduced so every
// epilogue thread takes the same branch).
__device__ inline bool unit_complete(int x, int uses) {
  uint32_t done = 0;
  if (threadIdx.x == 0)
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; "
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(bar(kBarAccFull + x * 8)), "r"(uint32_t(uses & 1))
                 : "memory");
  uint32_t any;
  asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 3, 128, p; "
               "selp.u32 %0, 1, 0, q; }"
               : "=r"(any)
               : "r"(done)
               : "memory");
  return any != 0;
}

// The epilogue follows the unit queue one entry ahead: while unit i streams
// it stages the B operand of unit i + 1. FC1 B half 0 is staged once unit
// i's half-0 MMAs retired (during its half-1 pages), half 1 once all of unit
// i's MMAs retired. An FC2 B operand waits on FC1 publications: a CTA never
// waits on FC1 flags while it holds an undrained FC1 unit, so it is staged
// before unit i drains when unit i is an FC2 unit or when the group's FC1
// tiles get published before unit i's MMAs complete (polled without
// waiting), otherwise after unit i drained.
// The unit's FC1 or FC2 alpha (requested one queue entry ahead of its use).
__device__ __forceinline__ float unit_alpha(Args const &a, Unit const &u) {
  return (u.fc1() ? a.fc1_alpha : a.fc2_alpha)[group_expert(u.group())];
}
__device__ inline void routed_epilogue(Args const &a, uint32_t tmem, uint32_t generation,
                                       bool prestaged) {
  Unit cur = queue_read(0);
  if (!cur.valid())
    return;
  float alpha = unit_alpha(a, cur);
  // c: the CTA's FC1 B chunks staged so far; s: FC2 units whose B operand has
  // been prepared; early: chunks of the current FC1 unit staged before it
  // started; acct: the issuer's accumulator bookkeeping, replayed.
  int c = 0, s = 0, early = 0;
  Acct acct;
  // An N32 unit's eighth `early`, requested before the previous unit's drain
  // (loaded: it is in flight).
  Eighth x;
  bool loaded = false;
  if (cur.fc1() && cur.width() == kMaxWidth) {
    // An N32 first unit: eighths 0..2 from words requested two ahead, eighth
    // 3 left in flight for the loop.
    early = fc1_early_chunks(kMaxWidth);
    Eighth y;
    load_eighth(a, cur.group(), 0, x);
    load_eighth(a, cur.group(), 1, y);
#pragma unroll 1
    for (int j = 0; j < early; ++j) {
      prepare_eighth(c++, j, x, tmem);
      x = y;
      if (j + 2 <= early)
        load_eighth(a, cur.group(), j + 2, y);
    }
    loaded = true;
  } else if (cur.fc1()) {
    early = fc1_early_chunks(cur.width());
    // A warm-started first unit (N8, N16: its first two chunks) is staged
    // already.
    if (prestaged)
      c = early;
#pragma unroll 1
    for (int j = c; j < early; ++j)
      prepare_fc1_chunk(a, cur, c++, j, tmem);
  } else {
    prepare_fc2(a, cur, s++, tmem, generation, false);
  }
  for (int i = 0;; ++i) {
    // The current FC1 unit's later chunks (N16: quarters 2-3, N32: eighths
    // 3-7), each once the chunk three before it retired. Before the next
    // queue entry: that entry is published with this unit's last page
    // request, which waits on the MMAs of page 4 (N8 half 1, N16 quarter 2,
    // N32 eighth 4). An N32 eighth spans one page: the words of the next two
    // eighths are always in flight, so a staging waits on its buffer, not on
    // the global round trip.
    if (cur.fc1() && acct.width(cur) == kMaxWidth) {
      if (!loaded)
        load_eighth(a, cur.group(), early, x);
      Eighth y;
      load_eighth(a, cur.group(), early + 1, y);
#pragma unroll 1
      for (int j = early; j < fc1_chunks(kMaxWidth); ++j, ++c) {
        wait_fc1_buffer(c, j);
        store_eighth(j, c % kFc1Buffers, x, tmem);
        staged(bar(kBarB + (c % kFc1Buffers) * 8));
        x = y;
        if (j + 2 < fc1_chunks(kMaxWidth))
          load_eighth(a, cur.group(), j + 2, y);
      }
    } else if (cur.fc1()) {
#pragma unroll 1
      for (int j = early; j < acct.chunks(cur); ++j)
        prepare_fc1_chunk(a, cur, c++, j, tmem);
    }
    Unit const next = queue_read(i + 1);
    bool const next_fc1 = next.valid() && next.fc1(), next_fc2 = next.valid() && !next.fc1();
    float const next_alpha = next.valid() ? unit_alpha(a, next) : 0.f;
    // The next unit's first two chunks (their buffers' previous chunks are
    // this unit's, retired before its last pages).
    int const next_early = next_fc1 ? fc1_early_chunks(next.width()) : 0;
    bool const next_n32 = next_fc1 && next.width() == kMaxWidth;
    if (next_n32) {
      // Eighths 0 and 1 from words requested before their waits; eighth 2's
      // words stay in flight (x) until this unit's MMAs complete.
      Eighth y;
      load_eighth(a, next.group(), 0, x);
      load_eighth(a, next.group(), 1, y);
      prepare_eighth(c++, 0, x, tmem);
      load_eighth(a, next.group(), 2, x);
      prepare_eighth(c++, 1, y, tmem);
    } else if (next_fc1) {
#pragma unroll 1
      for (int j = 0; j < 2; ++j)
        prepare_fc1_chunk(a, next, c++, j, tmem);
    }
    int const base = acct.base(cur), mask = acct.mask(cur);
    // An FC2 operand is staged as soon as its group's FC1 tiles are
    // published, but the current unit is never left undrained while they are
    // not: the flags are polled until they are set or its MMAs complete (an
    // undrained FC1 unit would hold back publications FC2 units wait for, an
    // undrained FC2 unit the combine records of its routes).
    bool early_fc2 = false;
    if (next_fc2) {
      for (int spins = 0;; ++spins) {
        if (fc1_published(a, next.group(), generation)) {
          early_fc2 = true;
          break;
        }
        if (unit_complete(base, base ? acct.uses[1] : acct.uses[0]))
          break;
        __nanosleep(spins < 8 ? 64 : 256);
      }
    }
    if (early_fc2)
      prepare_fc2(a, next, s++, tmem, generation, true);
#pragma unroll
    for (int b = 0; b < 2; ++b)
      if ((mask >> b) & 1)
        wait_bar(bar(kBarAccFull + b * 8), acct.uses[b] & 1);
    fence_after();
    // An N32 next unit's third eighth (its page 2) is staged before this
    // unit's drain (its buffer held this unit's last chunk); its fourth
    // eighth's words stay in flight across the drain.
    loaded = next_n32;
    if (next_n32) {
      prepare_eighth(c++, 2, x, tmem);
      load_eighth(a, next.group(), next_early, x);
    }
    drain_unit(a, cur, base, mask, alpha, tmem, generation);
    acct.advance(cur);
    if (next_fc2 && !early_fc2)
      prepare_fc2(a, next, s++, tmem, generation, false);
    if (!next.valid())
      break;
    cur = next;
    alpha = next_alpha;
    early = next_early;
  }
}
} // namespace mega_moe_b5_16::kernels
