#pragma once
#include "include/sm100/collective/op_routed_epilogue.cuh"
#include "include/sm100/collective/op_shared.cuh"

namespace mega_moe_b3_4::kernels {
// Sender-pushed single-copy-atomic 16-byte records in the receiver's arena:
// [parity][segment][sender][j] = {BF16 x6, generation}. Every rank computes
// its partial of every segment and pushes it to the four ranks of the
// segment token's group; only those ranks poll, reduce and write it.
// Parity double buffering (generation & 1) makes call N+1's writes land in
// the slab last read at call N-1, never the one read at call N: both groups
// hold tokens, so every rank receives a record of every peer in each call,
// and a rank enters call N+2 only after its call N+1 observed a call-N+1
// record of every peer, written after that peer's call N had fully exited.
// The same argument covers the entry gather and the route records.
constexpr int kCombineCols = 6;
static_assert(kCombineCols * 128 == kFc2Rows);
__device__ __forceinline__ uint8_t *combine_record(Args const &a, int receiver, uint32_t parity,
                                                   int segment, int sender, int j) {
  return a.arena[receiver] + kCombineRecords + size_t(parity) * kCombineParityBytes +
         ((size_t(segment) * WORLD + sender) * 128 + j) * 16;
}
__device__ __forceinline__ float bf16_round_rn(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(r) : "f"(x));
  return __uint_as_float(uint32_t(r) << 16);
}
__device__ __forceinline__ uint64_t combine_pair(float lo, float hi) {
  return uint64_t(__float_as_uint(lo)) | (uint64_t(__float_as_uint(hi)) << 32);
}
// Expand two rounded BF16 wire codes into two exact FP32 operands.
__device__ __forceinline__ uint64_t combine_expand_pair(uint32_t bits) {
  return uint64_t(bits << 16) | (uint64_t(bits & 0xffff0000u) << 32);
}
__device__ __forceinline__ float bf16_lo(uint32_t bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t bits) {
  return __uint_as_float(bits & 0xffff0000u);
}
// Segment (token t, FC2 unit u) covers rows 768u..768u+767; record j of a
// segment holds rows 768u + j + 128m, m = 0..5. The arithmetic is the
// b1 kernel's: each route's alpha-scaled FC2 row rounded to BF16
// (done by the FC2 epilogue) times its route weight rounded to BF16, a
// route-order FP32 sum, BF16(BF16(shared) + routed), a rank-order FP32 TP8
// sum rounded to BF16, then the residual addition rounded to BF16.
//
// Push: a pusher group of two warps of the segment's CTA forms this rank's
// partial as soon as the segment's four route records and its shared
// partials exist (usually while stage 2 still streams), and stores it into
// the arenas of the four ranks of the token's group, this rank's included.
// Each of the 64 threads owns records j = i and i + 64. Groups 0 (producer
// warps 2-3) and 1 (consumer warps 6-7) push from the start of stage 2;
// group 2 (producer warps 0-1) joins once the TMA producer and the MMA
// issuer have finished.
// Whether this CTA's stage 2 has drained or every unit of the call has been
// claimed (the stream is ending): the pushers then poll at the drained rate.
__device__ __forceinline__ bool push_fast() {
  return *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) != 0 ||
         *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) != 0;
}
__device__ __forceinline__ void pusher_sync(int group) {
  if (group == 0)
    asm volatile("bar.sync 7,64;" ::: "memory");
  else if (group == 1)
    asm volatile("bar.sync 6,64;" ::: "memory");
  else
    asm volatile("bar.sync 8,64;" ::: "memory");
}
__device__ inline void op_push(Args const &a, int segment, int i, int group, uint32_t generation,
                               bool &downs) {
  int const t = segment / kFc2Units, u = segment % kFc2Units;
  uint32_t const parity = generation & 1u;
  int const g = token_group(a, t);
  // The twelve shared down flags, acquired once per pusher group (before its
  // first push; the barrier below orders every later read of the shared
  // partials after them). They are usually published long before the first
  // segment's routes complete: while this CTA still streams its stage-2
  // units they are polled every two microseconds, so the pollers do not keep
  // their L2 lines hot under the weight stream; afterwards at the usual rate.
  // The first group to acquire them releases a CTA-scope note: a later
  // group's first push (group 2 joins only once this CTA's stream has ended,
  // usually for its last segment) acquires the note instead of making a GPU
  // round trip (the note's release follows the group's barrier, which orders
  // every one of its flag acquires before it).
  bool acquired = false;
  if (!downs) {
    uint32_t noted;
    asm volatile("ld.acquire.cta.shared::cta.u32 %0,[%1];"
                 : "=r"(noted)
                 : "r"(smem_address(smem_at<int>(kDownsNoted)))
                 : "memory");
    if (noted == 0u && i < kShared) {
      uint32_t const *const down = down_flag(a, i);
      while (int32_t(load_acquire(down) - generation) < 0)
        __nanosleep(push_fast() ? 64 : 2000);
    }
    acquired = noted == 0u;
    downs = true;
  }
  pusher_sync(group);
  if (acquired && i == 0)
    asm volatile(
        "st.release.cta.shared::cta.u32 [%0],%1;" ::"r"(smem_address(smem_at<int>(kDownsNoted))),
        "r"(1u)
        : "memory");
  float weight[K];
#pragma unroll
  for (int s = 0; s < K; ++s)
    weight[s] = bf16_round_rn(route_weight_of(t, s));
  // Both record slots of this thread (j = i, i + 64) at once: their shared
  // partials and their eight route records are requested together.
  float shared_v[2][kCombineCols];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint16_t const *const shared = shared_partials(a) + size_t(t) * H + u * kFc2Rows + i + 64 * h;
#pragma unroll
    for (int m = 0; m < kCombineCols; ++m)
      shared_v[h][m] = __uint_as_float(uint32_t(shared[m * 128]) << 16);
  }
  // While this CTA still streams its stage-2 units, only lane 0 of each
  // pusher warp watches the routes (one record of each: a route's records
  // of one unit are stored together by one drain), so the pushers' polls do
  // not compete with the weight stream for L2 bandwidth; the warp polls all
  // of its records once the four routes have landed or the CTA has drained.
  {
    int const lane = int(threadIdx.x) & 31;
    unsigned seen = 0;
    for (;;) {
      int stop = 0;
      if (lane == 0) {
        // Once the stream is ending (every unit claimed) or this CTA has
        // drained, the warp polls all of its records directly.
        if (push_fast()) {
          stop = 1;
        } else {
          unsigned const before = seen;
          uint4 probe[K];
#pragma unroll
          for (int s = 0; s < K; ++s)
            if (!(before & (1u << s)))
              probe[s] = record_load(routed_record(a, t * K + s, u, i));
#pragma unroll
          for (int s = 0; s < K; ++s)
            if (!(before & (1u << s)) && probe[s].w == generation)
              seen |= 1u << s;
          stop = seen == (1u << K) - 1u;
        }
      }
      // The decision is lane 0's, so the warp leaves the loop together.
      if (__shfl_sync(0xffffffffu, stop, 0))
        break;
      __nanosleep(push_fast() ? 32 : 256);
    }
  }
  uint4 rec[2][K];
  unsigned pending = (1u << (2 * K)) - 1u;
  for (int spins = 0; pending; ++spins) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s < K; ++s)
        if (pending & (1u << (h * K + s)))
          rec[h][s] = record_load(routed_record(a, t * K + s, u, i + 64 * h));
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s < K; ++s)
        if ((pending & (1u << (h * K + s))) && rec[h][s].w == generation)
          pending &= ~(1u << (h * K + s));
    if (pending && spins > 2)
      __nanosleep(push_fast() ? 32 : 512);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int const j = i + 64 * h;
    float sum[kCombineCols];
#pragma unroll
    for (int m = 0; m < kCombineCols; ++m) {
      float value = 0.f;
#pragma unroll
      for (int s = 0; s < K; ++s) {
        uint32_t const bits = m < 2 ? rec[h][s].x : m < 4 ? rec[h][s].y : rec[h][s].z;
        float const down = (m & 1) ? bf16_hi(bits) : bf16_lo(bits);
        value = fmaf(down, weight[s], value);
      }
      sum[m] = shared_v[h][m] + value;
    }
    uint32_t const w0 = bf16x2_rn(sum[1], sum[0]), w1 = bf16x2_rn(sum[3], sum[2]),
                   w2 = bf16x2_rn(sum[5], sum[4]);
#pragma unroll
    for (int r = 0; r < GROUP_RANKS; ++r)
      record_store_sys(combine_record(a, g * GROUP_RANKS + r, parity, segment, a.rank, j), w0, w1,
                       w2, generation);
  }
  // Every thread of the group has read its records: the segment's routed
  // records (four routes x 16 lines, read by this push only) and its shared
  // partial rows (12 lines) are dead until the next call rewrites them.
  pusher_sync(group);
  discard_line(routed_record(a, t * K + i / 16, u, 8 * (i % 16)));
  if (i < kFc2Rows * 2 / 128)
    discard_line(shared_partials(a) + size_t(t) * H + u * kFc2Rows + 64 * i);
}

// All segments of routed CTA `role` (role, role + R, ...: at most three) in
// the order they are expected to complete: FC2 tickets are group-major and
// claimed in order, so a segment's last route record is written by the unit
// of its route with the largest group. A segment completed early is then
// rarely queued behind a late one.
constexpr int kMaxPushSegments = 3;
static_assert(kFc2Units * kMaxTokens <= kMaxPushSegments * kMinRouted);
__device__ __forceinline__ int segment_last_group(int segment) {
  int const t = segment / kFc2Units;
  int last = 0;
#pragma unroll
  for (int s = 0; s < K; ++s)
    last = max(last, route_slot(t * K + s) / kChunk);
  return last;
}
// Every pusher group computes the same order and claims its slots from the
// CTA's shared counter, so a group that becomes free takes the next segment
// expected to complete.
__device__ inline void op_push_all(Args const &a, int role, int routed, int i, int group,
                                   uint32_t generation) {
  int const total = kFc2Units * a.tokens;
  int segment[kMaxPushSegments], key[kMaxPushSegments];
#pragma unroll
  for (int n = 0; n < kMaxPushSegments; ++n) {
    segment[n] = role + n * routed;
    key[n] = segment[n] < total ? segment_last_group(segment[n]) : 0x7fffffff;
  }
  // Three-element sorting network on (key, segment).
  auto order = [&](int x, int y) {
    if (key[y] < key[x] || (key[y] == key[x] && segment[y] < segment[x])) {
      int const k0 = key[x], s0 = segment[x];
      key[x] = key[y];
      segment[x] = segment[y];
      key[y] = k0;
      segment[y] = s0;
    }
  };
  order(0, 1);
  order(1, 2);
  order(0, 1);
  int count = 0;
#pragma unroll
  for (int n = 0; n < kMaxPushSegments; ++n)
    count += segment[n] < total ? 1 : 0;
  int volatile *const claim = smem_at<int>(kPushClaim) + group;
  bool downs = false;
  for (;;) {
    // Every thread of the group has read the previous claim.
    pusher_sync(group);
    if (i == 0)
      *claim = atomicAdd(smem_at<int>(kPushNext), 1);
    pusher_sync(group);
    int const slot = *claim;
    if (slot >= count)
      break;
    int const chosen = slot == 0 ? segment[0] : slot == 1 ? segment[1] : segment[2];
    op_push(a, chosen, i, group, generation, downs);
    // This rank's partial of the segment is out: the receive half of this
    // CTA that collects it (if this rank is in the token's group) may poll.
    if (i == 0)
      *reinterpret_cast<int volatile *>(smem_at<int>(kPushDone) + chosen / routed) = 1;
  }
}

// Receive: the ranks of the token's group poll the eight ranks' records of
// the segment (one record slot j per thread of a 128-thread half), sum them
// in rank order, add the residual and write their output rows.
__device__ inline void op_receive(Args const &a, int segment, int routed, uint32_t generation) {
  int const t = segment / kFc2Units, u = segment % kFc2Units, j = threadIdx.x & 127;
  uint32_t const parity = generation & 1u;
  int const g = token_group(a, t);
  int const row0 = u * kFc2Rows + j;
  size_t const local = size_t(t - group_begin(a, g)) * H + row0;
  float xf[kCombineCols];
#pragma unroll
  for (int m = 0; m < kCombineCols; ++m)
    xf[m] = m3::bf16(a.attention_residual[local + m * 128]);
  // No receive completes before this CTA has pushed its own partial of the
  // segment: the half polls the eight senders' records only then, so a CTA
  // whose stage 2 drained early does not load the L2 with polls while the
  // call's last units still stream (a shared-memory wait only).
  int volatile const *const pushed = smem_at<int>(kPushDone) + segment / routed;
  while (*pushed == 0)
    __nanosleep(64);
  uint3 payload[WORLD];
  unsigned waiting = (1u << WORLD) - 1u;
  for (int spins = 0; waiting;) {
    uint4 value[WORLD];
#pragma unroll
    for (int q = 0; q < WORLD; ++q)
      if (waiting & (1u << q))
        value[q] = record_load_sys(combine_record(a, a.rank, parity, segment, q, j));
#pragma unroll
    for (int q = 0; q < WORLD; ++q)
      if ((waiting & (1u << q)) && value[q].w == generation) {
        payload[q] = make_uint3(value[q].x, value[q].y, value[q].z);
        waiting &= ~(1u << q);
      }
    if (waiting && ++spins > 256)
      __nanosleep(32);
  }
#pragma unroll
  for (int m = 0; m < kCombineCols; m += 2) {
    uint64_t total = 0;
#pragma unroll
    for (int q = 0; q < WORLD; ++q) {
      uint32_t const bits = m < 2 ? payload[q].x : m < 4 ? payload[q].y : payload[q].z;
      uint64_t const r = combine_expand_pair(bits);
      asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r));
    }
    uint32_t const reduced =
        bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
    uint64_t output = combine_expand_pair(reduced);
    uint64_t const residual = combine_pair(xf[m], xf[m + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
    a.out[local + m * 128] = uint16_t(result);
    a.out[local + (m + 1) * 128] = uint16_t(result >> 16);
  }
  // Every thread of this half has read its eight records: the segment's
  // received records (eight senders x 16 lines, read by this receive only)
  // are dead until the parity's next call rewrites them.
  if (threadIdx.x < 128)
    epilogue_sync();
  else
    asm volatile("bar.sync 9,128;" ::: "memory");
  discard_line(combine_record(a, a.rank, parity, segment, j / 16, 8 * (j % 16)));
}
} // namespace mega_moe_b3_4::kernels
