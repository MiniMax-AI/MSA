#pragma once
#include "include/sm100/common/schedule.cuh"
#include "include/sm100/common/tma.cuh"
namespace moe_b1::kernels {
// One completion-arrival counter line in the once-initialized private arena.
constexpr size_t kCombineArrive = 2 * 1024 * 1024;
static_assert(kCombineArrive >= (size_t(1) << 20));
// Sender-pushed single-copy-atomic 16B records in the receiver's arena:
// [parity][role][sender][record] = {bf16 x6, epoch}. Every routed CTA owns
// one 384-row output chunk of its token, carried by 64 records per sender.
// Parity double buffering (comm_epoch&1) makes call N+1's writes land in the
// slab last read at call N-1, never the one read at call N.
constexpr int kFusedRecords = kChunkRows / 6;
constexpr size_t kCombinePayload = 4 * 1024 * 1024;
constexpr size_t kCombineRecBytes = 16;
constexpr size_t kCombineParityBytes = size_t(kRouted) * WORLD * kFusedRecords * kCombineRecBytes;
static_assert(kFusedRecords == 64 && kChunkRows == 6 * kFusedRecords);
static_assert(kCombinePayload + 2 * kCombineParityBytes <= kRoutedRecords);
__device__ inline void *combine_record(Args const &a, int receiver, uint32_t parity, int role,
                                       int sender, int record) {
  return arena(a, receiver) + kCombinePayload + size_t(parity) * kCombineParityBytes +
         ((size_t(role) * WORLD + sender) * size_t(kFusedRecords) + size_t(record)) *
             kCombineRecBytes;
}
// Round-to-nearest-even FP32 -> BF16 in one hardware conversion. For every
// non-NaN input (subnormals and overflow to infinity included) this is
// bit-identical to m3::to_bf16; a NaN stays a NaN.
__device__ __forceinline__ uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf16_round_rn(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(r) : "f"(x));
  return __uint_as_float(uint32_t(r) << 16);
}
__device__ __forceinline__ uint64_t combine_pair(float lo, float hi) {
  return uint64_t(__float_as_uint(lo)) | (uint64_t(__float_as_uint(hi)) << 32);
}
__device__ __forceinline__ uint64_t combine_expand_pair(uint32_t bits) {
  // The wire codes are already rounded BF16 values. Expand their bits into
  // two full FP32 operands without another conversion or rounding boundary.
  return uint64_t(bits << 16) | (uint64_t(bits & 0xffff0000u) << 32);
}
// Rank-ordered reduction of one packed BF16 pair, then the residual add.
__device__ __forceinline__ uint32_t combine_reduce_pair(uint32_t const (&bits)[WORLD],
                                                        float residual_lo, float residual_hi) {
  uint64_t total = 0;
  // Each packed lane retains the rank 0..7 FP32 addition sequence.
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    uint64_t const r = combine_expand_pair(bits[q]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r));
  }
  uint32_t const reduced =
      bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
  uint64_t output = combine_expand_pair(reduced);
  uint64_t const residual = combine_pair(residual_lo, residual_hi);
  asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
  return bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
}

// Combine staging written by two idle consumer warps during routed FC2: the
// FP32 shared down rows of this CTA's chunk.
constexpr int kCombineShared = kBridgeOffset;
static_assert(kCombineShared + kChunkRows * 4 <= kDownInputScales && kCombineShared % 16 == 0 &&
              kCombineShared >= kSharedSeenBar + 8);

// Warps 2-3 poll the shared down records (this kernel's shared CTAs, see
// kSharedRecords) covering this CTA's chunk while routed FC2 runs, and stage
// the chunk's BF16 rows on chip as exact FP32 values. Epilogue column j
// (0..127) needs rows row0 + j + 128m (m = 0..2), i.e. 128-row tile
// g = 3c + m of the token: record (t, g / 4, j), half g % 4. A 384-row chunk
// spans at most two 512-row shared CTAs; thread i polls columns i, i + 64.
static_assert(kChunkRows <= kSharedRows && kChunkTiles == 3 && kSharedRows == 512);
__device__ inline void stage_combine_inputs(Context const &c, Args const &a, int role, int i) {
  int const t = token(role), g0 = kChunkTiles * chunk(role);
  int const s_lo = g0 >> 2, s_hi = (g0 + kChunkTiles - 1) >> 2;
  uint4 const *const rec[4] = {shared_record(a, t, s_lo, i), shared_record(a, t, s_hi, i),
                               shared_record(a, t, s_lo, i + 64),
                               shared_record(a, t, s_hi, i + 64)};
  uint32_t const epoch = c.local_epoch;
  uint32_t words[4][2];
  unsigned pending = 0xfu;
  // Two interleaved polls, offset by about half an L2 round trip, halve the
  // delay between a record landing and its detection. A record is adopted
  // only with this call's generation (payload and tag are one atomic record).
  uint64_t lo_a[4], hi_a[4], lo_b[4], hi_b[4];
  auto issue = [&](uint64_t(&lo)[4], uint64_t(&hi)[4]) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      routed_record_load(rec[p], lo[p], hi[p]);
  };
  auto adopt = [&](uint64_t const(&lo)[4], uint64_t const(&hi)[4]) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      if (((pending >> p) & 1u) && uint32_t(hi[p] >> 32) == epoch) {
        words[p][0] = uint32_t(lo[p]);
        words[p][1] = uint32_t(lo[p] >> 32);
        pending &= ~(1u << p);
      }
  };
  issue(lo_a, hi_a);
  __nanosleep(128);
  issue(lo_b, hi_b);
  for (int spins = 0;; ++spins) {
    adopt(lo_a, hi_a);
    if (!pending)
      break;
    issue(lo_a, hi_a);
    adopt(lo_b, hi_b);
    if (!pending)
      break;
    if (spins > 64)
      __nanosleep(32);
    issue(lo_b, hi_b);
  }
  float *const dst = reinterpret_cast<float *>(c.smem + kCombineShared);
#pragma unroll
  for (int col = 0; col < 2; ++col) {
#pragma unroll
    for (int m = 0; m < kChunkTiles; ++m) {
      int const g = g0 + m, q = g & 3;
      bool const low = (g >> 2) == s_lo;
      // Register selects only (no dynamically indexed arrays).
      uint32_t const w0 = low ? words[col * 2][0] : words[col * 2 + 1][0];
      uint32_t const w1 = low ? words[col * 2][1] : words[col * 2 + 1][1];
      uint32_t const bits = q < 2 ? w0 : w1;
      uint32_t const half = (q & 1) ? (bits & 0xffff0000u) : (bits << 16);
      dst[m * 128 + i + col * 64] = __uint_as_float(half);
    }
  }
  // Every staging warp's stores precede the arrival.
  asm volatile("bar.sync 8, 64;" ::: "memory");
  if (i == 0)
    arrive_bar(smem_address(c.smem + kSharedSeenBar));
}

// This rank's partial of one 384-row chunk (FC2 kernel). Epilogue thread
// j<128 holds the FP32 FC2 rows j+128m (m=0..2) of all four routes. It forms
// its three BF16 partials in the fixed arithmetic order (BF16 alpha-scaled
// route outputs, BF16 route weights, route-order FP32 sum, BF16(BF16(shared)
// + routed)); lanes l and l^16 then share one 16B record {six BF16, epoch},
// pushed into the arena of every owner-group rank (an owner rank's own record
// goes to its own arena, read there by its combine kernel).
//
// Why the combine kernel's generation-equality poll always terminates and
// reads call-N data: sender r writes records for call N with parity N&1 and
// generation N into owner q. The only other writes that ever land in that
// slab are r's calls N-2/N+2. If r is an owner, r enters call N+2 only after
// its call N+1 combine observed q's call-N+1 records, which q wrote after its
// call-N combine kernel fully exited. If r is not an owner, r enters call N+2
// only after adopting the call-N+2 gather records of its owner peer
// o = r ^ GROUP_RANKS, which o pushes at the start of its call N+2, after its
// call N+1 combine observed q's call-N+1 records - again written after q's
// call N exited. Either way q's call-N reads of parity N&1 have finished.
// Kernel boundaries on every rank are full fences, and the b128 record
// accesses are morally-strong relaxed atomics on the same location, so a
// call-N reader can only ever observe generation N-2 (stale, keeps polling)
// or N (correct) in its slab.
__device__ inline void combine_push(Context const &c, Args const &a, int role,
                                    float const (&value)[12], float const (&alpha)[K],
                                    float const (&weight)[K]) {
  static_assert(WORLD == 8 && kChunkTiles == 3);
  int const tid = c.tid, lane = tid & 31, warp = tid >> 5;
  uint32_t const epoch = c.comm_epoch, parity = epoch & 1u;
  // The staged shared rows of this chunk.
  wait_bar(smem_address(c.smem + kSharedSeenBar), 0);
  float const *const shared_s = reinterpret_cast<float const *>(c.smem + kCombineShared);
  float sum[kChunkTiles];
#pragma unroll
  for (int m = 0; m < kChunkTiles; ++m) {
    float const shared = bf16_round_rn(shared_s[m * 128 + tid]);
    float routed = 0.f;
#pragma unroll
    for (int s = 0; s < K; ++s)
      routed = fmaf(bf16_round_rn(value[s * kChunkTiles + m] * alpha[s]), weight[s], routed);
    sum[m] = shared + routed;
  }
  // own01 = {row tid, row tid+128}, own2 = {row tid+256} in its low half.
  uint32_t const own01 = bf16x2_rn(sum[1], sum[0]), own2 = bf16x2_rn(sum[2], sum[2]);
  uint32_t const other01 = __shfl_xor_sync(0xffffffffu, own01, 16);
  uint32_t const other2 = __shfl_xor_sync(0xffffffffu, own2, 16);
  bool const low = lane < 16;
  // Record {lo-lane rows +0,+128,+256, hi-lane rows +0,+128,+256}.
  uint32_t const lo01 = low ? own01 : other01, lo2 = low ? own2 : other2;
  uint32_t const hi01 = low ? other01 : own01, hi2 = low ? other2 : own2;
  uint32_t const w0 = lo01, w1 = (lo2 & 0xffffu) | (hi01 << 16), w2 = (hi01 >> 16) | (hi2 << 16);
  int const record = warp * 16 + (lane & 15);
  // Reduce to the owner group: the chunk's partial goes only to the four ranks
  // of the data-parallel group holding the tokens. Lanes l<16 push to the
  // group's first two ranks, lanes l>=16 to its last two.
  int const group_base = a.owner_group * GROUP_RANKS;
#pragma unroll
  for (int g = 0; g < GROUP_RANKS; ++g) {
    int const q = group_base + g;
    if ((g < GROUP_RANKS / 2) == low)
      combine_st_rec(combine_record(a, q, parity, role, a.rank, record), w0, w1, w2, epoch);
  }
}

// Combine kernel, CTA `role` (token, 384-row chunk), 128 threads: owner-group
// ranks read their own record once (written by this rank's FC2 kernel), poll
// the seven remote records for generation equality and reduce all eight rank
// payloads in rank order, then add the residual; the other group only counts
// its arrival.
//
// Completion: thread 0 of every combine CTA adds one to a monotonic arena
// counter; the final arrival (previous == epoch*kRouted-1) publishes the ready
// epoch. The counter is never reset, so repeated calls and graph replays stay
// valid.
__device__ inline void combine_reduce(Args const &a, int role, uint32_t epoch,
                                      float const (&residual)[kChunkTiles], uint32_t arrival) {
  static_assert(WORLD == 8 && kChunkTiles == 3);
  int const tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  int const t = token(role), row0 = chunk(role) * kChunkRows;
  uint32_t const parity = epoch & 1u;
  // The completion counter only elects which CTA publishes the completion
  // epoch, whose sole reader is this rank's next call, ordered after this
  // kernel by the stream. Thread 0's relaxed arrival is issued in
  // combine_kernel before its wait; `arrival` is the counter value before it.
  if (!is_owner(a)) {
    if (tid == 0 && arrival + 1u == epoch * uint32_t(kRouted))
      asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(a.ready[a.rank]), "r"(epoch)
                   : "memory");
    return;
  }
  bool const low = lane < 16;
  int const record = warp * 16 + (lane & 15);
  // Both lanes of a pair read the same records; each keeps its own half.
  // This rank's own record (written by this rank's FC2 kernel, complete once
  // pdl_wait() has returned) is loaded in the same pass as the seven remote
  // polls: one round trip, not two.
  uint32_t bits0[WORLD], bits1[WORLD], bits2[WORLD];
  {
    unsigned pending = 0xffu;
    // All independent record loads of a pass issue before any returned epoch
    // is inspected; only current-generation words are adopted. Two passes
    // stay in flight, offset by about half an L2 round trip, halving the
    // delay between the last remote record landing and its detection.
    uint64_t lo_a[WORLD], hi_a[WORLD], lo_b[WORLD], hi_b[WORLD];
    auto issue = [&](uint64_t(&lo)[WORLD], uint64_t(&hi)[WORLD]) {
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        combine_ld_rec(combine_record(a, a.rank, parity, role, q, record), lo[q], hi[q]);
    };
    auto adopt = [&](uint64_t const(&lo)[WORLD], uint64_t const(&hi)[WORLD]) {
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        if (((pending >> q) & 1u) && uint32_t(hi[q] >> 32) == epoch) {
          bits0[q] = uint32_t(lo[q]);
          bits1[q] = uint32_t(lo[q] >> 32);
          bits2[q] = uint32_t(hi[q]);
          pending &= ~(1u << q);
        }
    };
    issue(lo_a, hi_a);
    __nanosleep(128);
    issue(lo_b, hi_b);
    adopt(lo_a, hi_a);
    // The own record (this rank's FC2 kernel, complete once pdl_wait() has
    // returned) is read once, never polled: a stale tag after the wait is a
    // protocol violation.
    if (pending & (1u << a.rank))
      __trap();
    for (int spins = 0; pending; ++spins) {
      issue(lo_a, hi_a);
      adopt(lo_b, hi_b);
      if (!pending)
        break;
      if (spins > 128)
        __nanosleep(32);
      issue(lo_b, hi_b);
      adopt(lo_a, hi_a);
    }
  }
  // Unpack this lane's three rows from each rank payload: lo-lane rows are
  // {w0.lo, w0.hi, w1.lo}, hi-lane rows are {w1.hi, w2.lo, w2.hi}.
  uint32_t first[WORLD], second[WORLD];
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    first[q] = low ? bits0[q] : __byte_perm(bits1[q], bits2[q], 0x5432);
    second[q] = low ? (bits1[q] & 0xffffu) : (bits2[q] >> 16);
  }
  uint32_t const r01 = combine_reduce_pair(first, residual[0], residual[1]);
  uint32_t const r2 = combine_reduce_pair(second, residual[2], residual[2]);
  uint16_t *const out = a.out + size_t(t) * H + row0 + tid;
  out[0] = uint16_t(r01);
  out[128] = uint16_t(r01 >> 16);
  out[256] = uint16_t(r2);
  // The final arrival publishes the epoch after its own chunk's stores.
  // Kernel completion orders every chunk's stores before the next call, the
  // epoch's only reader.
  if (tid == 0 && arrival + 1u == epoch * uint32_t(kRouted))
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(a.ready[a.rank]), "r"(epoch)
                 : "memory");
}
} // namespace moe_b1::kernels
