#pragma once
#include "include/sm100/collective/op_routed.cuh"

namespace mega_moe_b3_4::kernels {
// ---- Epilogue warps 0-3: B staging, accumulator drain, hand-offs ----
// FC1 B operand half h (K 3072h..3072h+3071): the group's token rows in the
// column layout (16-byte chunks 96h..96h+95), padded columns zero; their 48
// K64 scale words go to every lane group (lane n holds column n). Every
// thread requests all of its global words before storing any of them.
__device__ inline void stage_fc1_half(Args const &a, int g, int h, uint32_t tmem) {
  int const tid = threadIdx.x, lane = tid & 31, size = group_size(g);
  // Every call token's input rows are packed (relayed by consumer warp 6).
  if (h == 0)
    wait_bar(bar(kBarInputs), 0);
  uint8_t *const input = dynamic_smem() + kFc1Input;
  // Thread tid copies column n = tid % 8, chunks 96h + tid / 8 + 16 m; lane n
  // of every warp also holds column n's 48 scale words of the half. All
  // global words are requested before any is stored (one round trip).
  int const n = tid & 7;
  uint8_t const *src =
      n < size ? routed_input(a) + size_t(group_route(g, n) / K) * (H / 2) : nullptr;
  constexpr int kChunks = (H / 32) / 16 / 2;
  uint4 v[kChunks];
#pragma unroll
  for (int m = 0; m < kChunks; ++m) {
    int const chunk = h * (H / 64) + (tid >> 3) + 16 * m;
    v[m] = src ? *reinterpret_cast<uint4 const *>(src + chunk * 16) : make_uint4(0, 0, 0, 0);
  }
  uint4 const *scales = lane < size
                            ? reinterpret_cast<uint4 const *>(
                                  routed_input_sf(a) + size_t(group_route(g, lane) / K) * (H / 16))
                            : nullptr;
  constexpr int kHalf = (H / 64) / 2 / 4; // uint4 words per half of the scale row
  uint4 q[kHalf];
#pragma unroll
  for (int w = 0; w < kHalf; ++w)
    q[w] = scales ? scales[h * kHalf + w] : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int m = 0; m < kChunks; ++m) {
    int const chunk = h * (H / 64) + (tid >> 3) + 16 * m;
    *reinterpret_cast<uint4 *>(input + chunk * 128 + n * 16) = v[m];
  }
#pragma unroll
  for (int j = 0; j < kHalf / 2; ++j) {
    uint32_t const w[8] = {q[2 * j].x,     q[2 * j].y,     q[2 * j].z,     q[2 * j].w,
                           q[2 * j + 1].x, q[2 * j + 1].y, q[2 * j + 1].z, q[2 * j + 1].w};
    tmem_store_spaced8(tmem + kFc1Sfb + 16 * (h * (kHalf / 2) + j) + lane_base(tid / 32), w);
  }
  tmem_wait_store();
}
// FC2 B operand of buffer b: the group's FC1 outputs (column layout) and
// their six K64 scale words per column, from the six tiles' flag-in-data
// records: every epilogue thread polls its records (relaxed loads; a record's
// generation word validates its payload), stores the value words into the B
// buffer and the scale words into the staging area; once all are in, lane n
// of every warp moves column n's six scale words to tensor memory.
__device__ __forceinline__ uint8_t *mid_record(Args const &a, int g, int r) {
  return arena(a) + kMid + (size_t(g) * kFc1Units * kMidRecords + r) * 8;
}
__device__ __forceinline__ uint64_t mid_record_load(Args const &a, int g, int r) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.b64 %0,[%1];"
               : "=l"(v)
               : "l"(mid_record(a, g, r))
               : "memory");
  return v;
}
// One polling pass stages the operand: every round loads only this thread's
// missing records and stores each arrived record's word into the B buffer or
// the scale staging at once; the round ends with an AND-reduction over the
// epilogue warps (whose barrier also orders the stores). Returns true once
// every record is in. A round that leaves records missing ends the attempt
// if give_up() (an epilogue-collective test) is true: the caller drains its
// unit, then resumes the same pending set without giving up.
constexpr int kFc2Records = kFc1Units * kMidRecords, kFc2PerThread = (kFc2Records + 127) / 128;
__device__ __forceinline__ unsigned fc2_pending_all() {
  unsigned pending = 0;
#pragma unroll
  for (int k = 0; k < kFc2PerThread; ++k)
    if (int(threadIdx.x) + 128 * k < kFc2Records)
      pending |= 1u << k;
  return pending;
}
template <class GiveUp>
__device__ inline bool poll_fc2(Args const &a, int g, int b, uint32_t generation, unsigned &pending,
                                GiveUp const &give_up) {
  int const tid = threadIdx.x;
  uint8_t *const values = dynamic_smem() + kFc2Input + b * kFc2InputStride;
  uint32_t *const scale_words = smem_at<uint32_t>(kFc2ScaleStage + b * kChunk * (I / 64) * 4);
  for (int spins = 0;; ++spins) {
    uint64_t rec[kFc2PerThread];
#pragma unroll
    for (int k = 0; k < kFc2PerThread; ++k)
      if (pending & (1u << k))
        rec[k] = mid_record_load(a, g, tid + 128 * k);
#pragma unroll
    for (int k = 0; k < kFc2PerThread; ++k)
      if ((pending & (1u << k)) && uint32_t(rec[k] >> 32) == generation) {
        pending &= ~(1u << k);
        int const r = tid + 128 * k, t = r / kMidRecords, w = r % kMidRecords;
        if (w < 64)
          *reinterpret_cast<uint32_t *>(values + 256 * t + 4 * w) = uint32_t(rec[k]);
        else
          scale_words[(w - 64) * (I / 64) + t] = uint32_t(rec[k]);
      }
    uint32_t all;
    asm volatile("{ .reg .pred p, q; setp.eq.u32 p, %1, 0; bar.red.and.pred q, 3, 128, p; "
                 "selp.u32 %0, 1, 0, q; }"
                 : "=r"(all)
                 : "r"(pending)
                 : "memory");
    if (all)
      return true;
    if (give_up())
      return false;
    __nanosleep(spins < 8 ? 64 : 256);
  }
}
// Every record of buffer b is in shared memory (the final reduction ordered
// the stores): lane n of every warp moves column n's six scale words to
// tensor memory, then the operand is released to the MMA issuer.
__device__ inline void finish_fc2(int b, uint32_t tmem) {
  int const tid = threadIdx.x, lane = tid & 31;
  uint32_t const *const scale_words = smem_at<uint32_t>(kFc2ScaleStage + b * kChunk * (I / 64) * 4);
  uint32_t w[8];
#pragma unroll
  for (int v = 0; v < 8; ++v)
    w[v] = lane < kChunk && v < I / 64 ? scale_words[(lane & 7) * (I / 64) + v] : 0u;
  tmem_store_spaced8(tmem + kFc2Sfb + kFc2SfbStride * b + lane_base(tid / 32), w);
  tmem_wait_store();
  // The values are in shared memory too (no copy in flight): the copy
  // barrier completes with this plain arrival.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  fence_before();
  epilogue_sync();
  if (threadIdx.x == 0) {
    arrive_bar(bar(kBarFc2Copy + b * 8));
    arrive_bar(bar(kBarFc2B + b * 8));
  }
}
// Generic shared stores and tensor-memory stores precede the issuer's MMAs.
__device__ __forceinline__ void staged(uint32_t barrier) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  fence_before();
  epilogue_sync();
  if (threadIdx.x == 0)
    arrive_bar(barrier);
}
// Half h of FC1 unit ordinal f (> 0): once the previous FC1 unit's half-h
// MMAs retired, restage the half if the group changes, then release it.
__device__ inline void prepare_fc1_half(Args const &a, int g, int previous, int h, int f,
                                        uint32_t tmem) {
  wait_bar(bar(kBarBFree + h * 8), (f - 1) & 1);
  if (g != previous)
    stage_fc1_half(a, g, h, tmem);
  staged(bar(kBarB + h * 8));
}
// FC2 unit ordinal s uses B buffer s & 1, last used by unit s - 2: wait
// until that unit's MMAs retired before any record lands in the buffer.
__device__ __forceinline__ void fc2_buffer_free(int s) {
  if (s >= 2)
    wait_bar(bar(kBarFc2Free + (s & 1) * 8), ((s - 2) >> 1) & 1);
}

// NVFP4 quantization of one routed FC1 output channel i of column n into
// the group's FC2 input (the b1 kernel's rounding exactly).
// The bytes go to the tile's staging image: value bytes (c/32)*128 + n*16 +
// (c%32)/2 and scale bytes 256 + 4n + c/16 of tile channel c = i - 64*tile.
__device__ inline void quant_mid(float v, uint8_t *stage, int n, int c) {
  float amax = group_max(fabsf(v), 16);
  uint8_t s = m3::to_e4m3(fminf(amax * (1.f / 6.f), 448.f));
  float scale = m3::e4m3(s), inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
  if (!(scale > 0.f))
    inv = 0.f;
  float q = v * inv, next = __shfl_down_sync(0xffffffffu, q, 1, 16);
  if (!(c & 1))
    stage[(c / 32) * 128 + n * 16 + (c % 32) / 2] = pack_fp4(q, next);
  if (!(c & 15))
    stage[256 + n * 4 + c / 16] = s;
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
__device__ inline void drain_unit(Args const &a, Unit const &u, int i, float alpha, uint32_t tmem,
                                  uint32_t generation) {
  int const tid = threadIdx.x, warp = tid / 32;
  float *const bridge = smem_at<float>(kBridge);
  int const g = u.group(), tile = u.tile(), buffer = i & 1;
  uint32_t const acc = tmem + kAcc + buffer * kAccBuffer + lane_base(warp);
  int const row = tid; // accumulator row = TMEM lane
  if (u.fc1()) {
    float v[8];
    tmem_load8(acc, v);
#pragma unroll
    for (int n = 0; n < kChunk; ++n)
      bridge[n * 128 + row] = v[n];
    fence_before();
    epilogue_sync();
    if (tid == 0)
      arrive_bar(bar(kBarAccFree + buffer * 8));
    // Rows 0-63 are gate, 64-127 up channels tile*64 + ch. Thread tid
    // activates channel tid&63 of columns 4*(tid>>6) .. +3.
    int const ch = tid & 63;
    uint8_t *const stage = smem_at<uint8_t>(kMidStage);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const n = 4 * (tid >> 6) + j;
      float const h = gated(bridge[n * 128 + ch] * alpha, bridge[n * 128 + 64 + ch] * alpha);
      quant_mid(h, stage, n, ch);
    }
    epilogue_sync();
    // The tile's 72 record words as single-copy-atomic {word, generation}
    // records: no release (the generation word validates each record).
    if (tid < kMidRecords) {
      uint32_t const word = *reinterpret_cast<uint32_t const *>(stage + 4 * tid);
      uint64_t const record = uint64_t(word) | (uint64_t(generation) << 32);
      asm volatile("st.relaxed.gpu.global.b64 [%0],%1;" ::"l"(
                       arena(a) + kMid + ((size_t(g) * kFc1Units + tile) * kMidRecords + tid) * 8),
                   "l"(record)
                   : "memory");
    }
  } else {
    // Six N8 accumulators: rows 768u + 128m + lane, m = 0..5.
    float v[6][8];
#pragma unroll
    for (int m = 0; m < 6; ++m)
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                   : "=f"(v[m][0]), "=f"(v[m][1]), "=f"(v[m][2]), "=f"(v[m][3]), "=f"(v[m][4]),
                     "=f"(v[m][5]), "=f"(v[m][6]), "=f"(v[m][7])
                   : "r"(acc + m * kChunk)
                   : "memory");
    tmem_wait_load();
    fence_before();
    epilogue_sync();
    if (tid == 0)
      arrive_bar(bar(kBarAccFree + buffer * 8));
    // BF16 alpha-scaled route rows as flag-in-data records: the combine
    // polls each record's generation word.
    int const size = group_size(g);
#pragma unroll
    for (int n = 0; n < kChunk; ++n)
      if (n < size)
        record_store(routed_record(a, group_route(g, n), tile, row),
                     bf16x2_rn(v[1][n] * alpha, v[0][n] * alpha),
                     bf16x2_rn(v[3][n] * alpha, v[2][n] * alpha),
                     bf16x2_rn(v[5][n] * alpha, v[4][n] * alpha), generation);
  }
}

// Whether the MMAs of unit i have completed (thread 0's non-blocking test,
// OR-reduced so every epilogue thread takes the same branch).
__device__ inline bool unit_complete(int i) {
  uint32_t done = 0;
  if (threadIdx.x == 0)
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; "
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(done)
                 : "r"(bar(kBarAccFull + (i & 1) * 8)), "r"(uint32_t((i >> 1) & 1))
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
__device__ inline void routed_epilogue(Args const &a, uint32_t tmem, uint32_t generation) {
  Unit cur = queue_read(0);
  if (!cur.valid())
    return;
  float alpha = unit_alpha(a, cur);
  int f = 0, s = 0; // FC1 / FC2 units whose B operand has been prepared
  if (cur.fc1()) {
    stage_fc1_half(a, cur.group(), 0, tmem);
    staged(bar(kBarB));
    stage_fc1_half(a, cur.group(), 1, tmem);
    staged(bar(kBarB + 8));
    ++f;
  } else {
    unsigned pending = fc2_pending_all();
    fc2_buffer_free(s);
    poll_fc2(a, cur.group(), s & 1, generation, pending, [] { return false; });
    finish_fc2(s & 1, tmem);
    ++s;
  }
  for (int i = 0;; ++i) {
    Unit const next = queue_read(i + 1);
    bool const next_fc1 = next.valid() && next.fc1(), next_fc2 = next.valid() && !next.fc1();
    float const next_alpha = next.valid() ? unit_alpha(a, next) : 0.f;
    if (next_fc1)
      prepare_fc1_half(a, next.group(), cur.group(), 0, f, tmem);
    // An FC2 operand is staged as soon as its group's FC1 tiles are
    // published, but unit i is never left undrained while they are not: the
    // records are polled (and staged as they arrive) until all are in or
    // unit i's MMAs complete (an undrained FC1 unit would hold back
    // publications FC2 units wait for, an undrained FC2 unit the combine
    // records of its routes); then unit i drains and the poll resumes.
    bool early_fc2 = false;
    unsigned fc2_pending = 0;
    if (next_fc2) {
      fc2_pending = fc2_pending_all();
      fc2_buffer_free(s);
      early_fc2 = poll_fc2(a, next.group(), s & 1, generation, fc2_pending,
                           [&] { return unit_complete(i); });
      if (early_fc2) {
        finish_fc2(s & 1, tmem);
        ++s;
      }
    }
    wait_bar(bar(kBarAccFull + (i & 1) * 8), (i >> 1) & 1);
    fence_after();
    // An FC1 unit drains (and publishes its tile) before the next unit's
    // half-1 operand is restaged: that half is first read by the next unit's
    // fifth page, while FC2 units of the group may already wait on the tile.
    drain_unit(a, cur, i, alpha, tmem, generation);
    if (next_fc1) {
      prepare_fc1_half(a, next.group(), cur.group(), 1, f, tmem);
      ++f;
    }
    if (next_fc2 && !early_fc2) {
      poll_fc2(a, next.group(), s & 1, generation, fc2_pending, [] { return false; });
      finish_fc2(s & 1, tmem);
      ++s;
    }
    if (!next.valid())
      break;
    cur = next;
    alpha = next_alpha;
  }
}
} // namespace mega_moe_b3_4::kernels
