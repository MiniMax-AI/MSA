#pragma once
#include "include/sm100/collective/op_routed_epilogue.cuh"
#include "include/sm100/collective/op_shared.cuh"

namespace mega_moe_b5_16::kernels {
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
__device__ __forceinline__ uint8_t *result_record(Args const &a, int receiver, uint32_t parity,
                                                  int segment, int j) {
  return a.arena[receiver] + kResultRecords + size_t(parity) * kResultParityBytes +
         (size_t(segment) * 128 + j) * 16;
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
// issuer have finished, group 3 (consumer warps 4-5) once the scale
// formatters have.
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
  else if (group == 2)
    asm volatile("bar.sync 8,64;" ::: "memory");
  else
    asm volatile("bar.sync 10,64;" ::: "memory");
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
  if (!downs) {
    if (i < kShared) {
      uint32_t const *const down = down_flag(a, i);
      while (int32_t(load_acquire(down) - generation) < 0)
        __nanosleep(push_fast() ? 64 : 2000);
    }
    downs = true;
  }
  pusher_sync(group);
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
  // Once this CTA's stream is ending (every unit claimed or drained: no
  // weight stream left to compete with), every record slot of this thread is
  // requested once up front: a segment whose four routes have completed by
  // the time it is claimed (mostly a queued segment on the tail) is pushed
  // after one round trip. Otherwise, while this CTA still streams its
  // stage-2 units, only lane 0 of each pusher warp watches the routes (one
  // record of each: a route's records of one unit are stored together by one
  // drain), so the pushers' polls do not compete with the weight stream for
  // L2 bandwidth; the warp polls all of its pending records once the four
  // routes have landed or the stream is ending (a segment completing on the
  // tail is then pushed one round trip after its last route record lands).
  uint4 rec[2][K];
  unsigned pending = (1u << (2 * K)) - 1u;
  // The decision is lane 0's (the flags may change while the lanes read
  // them), so the warp takes the same branch.
  if (__shfl_sync(0xffffffffu, int(push_fast()), 0)) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s < K; ++s)
        rec[h][s] = record_load(routed_record(a, t * K + s, u, i + 64 * h));
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s < K; ++s)
        if (rec[h][s].w == generation)
          pending &= ~(1u << (h * K + s));
  }
  // The probe is a warp's: a warp whose records have all landed skips it.
  if (__any_sync(0xffffffffu, pending != 0)) {
    int const lane = int(threadIdx.x) & 31;
    unsigned seen = 0;
    for (;;) {
      int stop = 0;
      if (lane == 0) {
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
    if (owner_mode(a)) {
      record_store_sys(combine_record(a, segment_owner(g, segment), parity, segment, a.rank, j), w0,
                       w1, w2, generation);
    } else {
#pragma unroll
      for (int r = 0; r < GROUP_RANKS; ++r)
        record_store_sys(combine_record(a, g * GROUP_RANKS + r, parity, segment, a.rank, j), w0, w1,
                         w2, generation);
    }
  }
  // Every thread of the group has read its records: the segment's routed
  // records (four routes x 16 lines, read by this push only) and its shared
  // partial rows (12 lines) are dead until the next call rewrites them.
  pusher_sync(group);
  discard_line(routed_record(a, t * K + i / 16, u, 8 * (i % 16)));
  if (i < kFc2Rows * 2 / 128)
    discard_line(shared_partials(a) + size_t(t) * H + u * kFc2Rows + 64 * i);
}

// All segments of routed CTA `role` (role, role + R, ...: at most
// kMaxPushSegments) in the order they are expected to complete: FC2 tickets
// are group-major and claimed in group order (groups are numbered in their
// claim order, build_groups), so a segment's last route record is written by
// the unit of its route whose group comes last in that order. A segment
// completed early is then rarely queued behind a late one.
__device__ __forceinline__ int segment_last_group(int segment) {
  int const t = segment / kFc2Units;
  int last = 0;
#pragma unroll
  for (int s = 0; s < K; ++s)
    last = max(last, route_group(t * K + s));
  return last;
}
// Every pusher group computes the same order and claims its slots from the
// CTA's shared counter, so a group that becomes free takes the next segment
// expected to complete. The group's first thread orders its at most
// kMaxPushSegments segments by (key, segment) with an insertion sort in shared
// memory.
__device__ inline void op_push_all(Args const &a, int role, int routed, int i, int group,
                                   uint32_t generation) {
  int const total = kFc2Units * a.tokens;
  // Calls of more than kClaimTokens tokens push in op_combine_large.
  int const count = role < total && a.tokens <= kClaimTokens ? (total - 1 - role) / routed + 1 : 0;
  int *const list = smem_at<int>(kPushOrder) + group * 2 * kMaxPushSegments;
  int *const keys = list + kMaxPushSegments;
  if (i == 0)
    for (int n = 0; n < count; ++n) {
      int const segment = role + n * routed, key = segment_last_group(segment);
      int m = n;
      for (; m > 0 && keys[m - 1] > key; --m) {
        keys[m] = keys[m - 1];
        list[m] = list[m - 1];
      }
      keys[m] = key;
      list[m] = segment;
    }
  int volatile *const claim = smem_at<int>(kPushClaim) + group;
  bool downs = false;
  for (;;) {
    // Every thread of the group has read the previous claim (and the order
    // is stored).
    pusher_sync(group);
    if (i == 0)
      *claim = atomicAdd(smem_at<int>(kPushNext), 1);
    pusher_sync(group);
    int const slot = *claim;
    if (slot >= count)
      break;
    op_push(a, list[slot], i, group, generation, downs);
  }
}

// Receive: the ranks of the token's group poll the eight ranks' records of
// the segment (one record slot j per thread of a 128-thread half), sum them
// in rank order, add the residual and write their output rows.
__device__ inline void op_receive(Args const &a, int segment, uint32_t generation) {
  int const t = segment / kFc2Units, u = segment % kFc2Units, j = threadIdx.x & 127;
  uint32_t const parity = generation & 1u;
  int const g = token_group(a, t);
  int const row0 = u * kFc2Rows + j;
  size_t const local = size_t(t - group_begin(a, g)) * H + row0;
  float xf[kCombineCols];
#pragma unroll
  for (int m = 0; m < kCombineCols; ++m)
    xf[m] = m3::bf16(load_last_u16(a.attention_residual + local + m * 128));
  // The reduced BF16 pairs of rows m = 0|1, 2|3, 4|5: this rank's own rank
  // order reduction, or the owner's result record in owner mode.
  bool const owners = owner_mode(a), reduce = !owners || segment_owner(g, segment) == a.rank;
  uint32_t reduced[kCombineCols / 2];
  if (reduce) {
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
      reduced[m / 2] =
          bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
    }
    if (owners) {
#pragma unroll
      for (int r = 0; r < GROUP_RANKS; ++r)
        if (g * GROUP_RANKS + r != a.rank)
          record_store_sys(result_record(a, g * GROUP_RANKS + r, parity, segment, j), reduced[0],
                           reduced[1], reduced[2], generation);
    }
  } else {
    uint4 const v = record_wait_sys(result_record(a, a.rank, parity, segment, j), generation);
    reduced[0] = v.x;
    reduced[1] = v.y;
    reduced[2] = v.z;
  }
#pragma unroll
  for (int m = 0; m < kCombineCols; m += 2) {
    uint64_t output = combine_expand_pair(reduced[m / 2]);
    uint64_t const residual = combine_pair(xf[m], xf[m + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
    a.out[local + m * 128] = uint16_t(result);
    a.out[local + (m + 1) * 128] = uint16_t(result >> 16);
  }
  // Every thread of this half has read its records: the segment's received
  // records (eight senders x 16 lines, or the 16 result lines) are read by
  // this receive only and dead until the parity's next call rewrites them.
  if (threadIdx.x < 128)
    epilogue_sync();
  else if (threadIdx.x < kConsumers)
    asm volatile("bar.sync 9,128;" ::: "memory");
  else
    producer_sync();
  if (reduce)
    discard_line(combine_record(a, a.rank, parity, segment, j / 16, 8 * (j % 16)));
  else if (j < 16)
    discard_line(result_record(a, a.rank, parity, segment, 8 * j));
}

// ---- Large combine: calls of more than kClaimTokens tokens ----
// Up to 16 segments per routed CTA, most of them on the tail, and pusher
// groups that join at the end of stage 2. Its pushes and receives run in one
// out-of-line call from the receive site (op_combine_large), so the combine
// code of smaller calls stays separate. Large calls are owner-mode calls.
static_assert(kClaimTokens >= kOwnerTokens);
// The launch arguments of the large combine, read once at its entry and
// held in registers: out of line, the kernel's parameters are reachable only
// through a generic pointer, which every record access (a memory clobber)
// would make the compiler reload in front of the next poll. The arenas are
// indexed by compile-time constants only (peer_arena selects).
struct LargeArgs {
  uint8_t *arena[WORLD];
  uint8_t *own;
  uint16_t const *residual;
  uint16_t *out;
  int rank, tokens, split;
};
__device__ __forceinline__ uint8_t *peer_arena(LargeArgs const &v, int r) {
  uint8_t *p = v.arena[0];
#pragma unroll
  for (int q = 1; q < WORLD; ++q)
    p = r == q ? v.arena[q] : p;
  return p;
}
__device__ __forceinline__ LargeArgs large_args(Args const &a) {
  LargeArgs v;
#pragma unroll
  for (int r = 0; r < WORLD; ++r)
    v.arena[r] = a.arena[r];
  v.rank = a.rank;
  v.tokens = a.tokens;
  v.split = a.split;
  v.residual = a.attention_residual;
  v.out = a.out;
  v.own = peer_arena(v, v.rank);
  return v;
}
// The record addresses of routed_record, combine_record and result_record.
__device__ __forceinline__ uint8_t *routed_record_at(LargeArgs const &v, int r, int u, int j) {
  return v.own + kRoutedOut + size_t(r) * kRoutedOutRouteBytes + (size_t(u) * 128 + j) * 16;
}
__device__ __forceinline__ uint8_t *combine_record_at(LargeArgs const &v, int receiver,
                                                      uint32_t parity, int segment, int sender,
                                                      int j) {
  return peer_arena(v, receiver) + kCombineRecords + size_t(parity) * kCombineParityBytes +
         ((size_t(segment) * WORLD + sender) * 128 + j) * 16;
}
__device__ __forceinline__ uint8_t *result_record_at(LargeArgs const &v, int receiver,
                                                     uint32_t parity, int segment, int j) {
  return peer_arena(v, receiver) + kResultRecords + size_t(parity) * kResultParityBytes +
         (size_t(segment) * 128 + j) * 16;
}

// op_push of large calls, with three differences on the tail. The twelve
// shared down flags are acquired once per CTA (by the first pusher group to
// get here; the groups that join later acquire the CTA's ready word instead
// of the flags: no round trip on their first push, which usually lies on the
// tail). Every record slot of this thread is requested once at once: a
// segment whose four routes have completed by the time it is claimed (a
// queued segment) is pushed after one round trip. The lane-0 route probe
// stops once the stream is ending (every unit claimed: the remaining
// segments are pushed one round trip each).
__device__ __forceinline__ void op_push_large(LargeArgs const &v, int segment, int i, int group,
                                              uint32_t generation, bool &downs) {
  int const t = segment / kFc2Units, u = segment % kFc2Units;
  uint32_t const parity = generation & 1u;
  int const g = t >= v.split ? 1 : 0;
  // Route s's record of slot i + 64 h is records + s * kRoutedOutRouteBytes
  // + 1024 h; this rank's record of slot i + 64 h at the owner is dest +
  // 1024 h.
  uint8_t const *const records = routed_record_at(v, t * K, u, i);
  uint8_t *const dest = combine_record_at(v, segment_owner(g, segment), parity, segment, v.rank, i);
  uint16_t const *const shared =
      reinterpret_cast<uint16_t const *>(v.own + kSharedPartials) + size_t(t) * H + u * kFc2Rows;
  if (!downs && i < kShared) {
    uint32_t ready;
    asm volatile("ld.acquire.cta.shared::cta.b32 %0,[%1];"
                 : "=r"(ready)
                 : "r"(smem_address(smem_at<int>(kDownsReady)))
                 : "memory");
    if (ready == 0) {
      uint32_t const *const down =
          reinterpret_cast<uint32_t const *>(v.own + kDownLines + size_t(i) * kLine);
      while (int32_t(load_acquire(down) - generation) < 0)
        __nanosleep(push_fast() ? 64 : 2000);
    }
  }
  pusher_sync(group);
  if (!downs) {
    // Every thread of this group has acquired the flags (or the word).
    if (i == 0)
      asm volatile(
          "st.release.cta.shared::cta.b32 [%0],%1;" ::"r"(smem_address(smem_at<int>(kDownsReady))),
          "r"(1)
          : "memory");
    downs = true;
  }
  float weight[K];
#pragma unroll
  for (int s = 0; s < K; ++s)
    weight[s] = bf16_round_rn(route_weight_of(t, s));
  float shared_v[2][kCombineCols];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int m = 0; m < kCombineCols; ++m)
      shared_v[h][m] = __uint_as_float(uint32_t(shared[i + 64 * h + m * 128]) << 16);
  uint4 rec[2][K];
  unsigned pending = (1u << (2 * K)) - 1u;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int s = 0; s < K; ++s)
      rec[h][s] = record_load(records + size_t(s) * kRoutedOutRouteBytes + 1024 * h);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int s = 0; s < K; ++s)
      if (rec[h][s].w == generation)
        pending &= ~(1u << (h * K + s));
  // The probe is a warp's: a warp whose records have all landed skips it.
  if (__any_sync(0xffffffffu, pending != 0)) {
    int const lane = int(threadIdx.x) & 31;
    unsigned seen = 0;
    for (;;) {
      int stop = 0;
      if (lane == 0) {
        if (push_fast()) {
          stop = 1;
        } else {
          unsigned const before = seen;
          uint4 probe[K];
#pragma unroll
          for (int s = 0; s < K; ++s)
            if (!(before & (1u << s)))
              probe[s] = record_load(records + size_t(s) * kRoutedOutRouteBytes);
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
  for (int spins = 0; pending; ++spins) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s < K; ++s)
        if (pending & (1u << (h * K + s)))
          rec[h][s] = record_load(records + size_t(s) * kRoutedOutRouteBytes + 1024 * h);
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
    record_store_sys(dest + 1024 * h, w0, w1, w2, generation);
  }
  // Every thread of the group has read its records: the segment's routed
  // records and its shared partial rows are dead until the next call
  // rewrites them.
  pusher_sync(group);
  discard_line(routed_record_at(v, t * K + i / 16, u, 8 * (i % 16)));
  if (i < kFc2Rows * 2 / 128)
    discard_line(shared + 64 * i);
}
// op_push_all of large calls: the push order is computed by every pusher
// warp in registers (lane n < count keys segment n and ranks it by (key,
// segment): a stable parallel rank sort, the insertion sort's order, ready a
// few instructions after the group starts, also for the groups that join at
// the end of stage 2).
static_assert(kMaxPushSegments <= 32);
__device__ __forceinline__ void op_push_all_large(LargeArgs const &v, int role, int routed, int i,
                                                  int group, uint32_t generation) {
  int const lane = i & 31;
  int const total = kFc2Units * v.tokens;
  int const count = role < total ? (total - 1 - role) / routed + 1 : 0;
  int const segment = role + lane * routed;
  int const key = lane < count ? segment_last_group(segment) : 0;
  int rank = 0;
  for (int n = 0; n < count; ++n) {
    int const other = __shfl_sync(0xffffffffu, key, n);
    rank += other < key || (other == key && n < lane);
  }
  int volatile *const claim = smem_at<int>(kPushClaim) + group;
  bool downs = false;
  for (;;) {
    // Every thread of the group has read the previous claim.
    pusher_sync(group);
    if (i == 0)
      *claim = atomicAdd(smem_at<int>(kPushNextLarge), 1);
    pusher_sync(group);
    int const slot = *claim;
    if (slot >= count)
      break;
    unsigned const holder = __ballot_sync(0xffffffffu, lane < count && rank == slot);
    op_push_large(v, __shfl_sync(0xffffffffu, segment, __ffs(int(holder)) - 1), i, group,
                  generation, downs);
  }
}
// op_receive of large calls (owner mode): sender q's record of slot j is
// records + 2048 q.
__device__ __forceinline__ void op_receive_large(LargeArgs const &v, int segment,
                                                 uint32_t generation) {
  int const t = segment / kFc2Units, u = segment % kFc2Units, j = threadIdx.x & 127;
  uint32_t const parity = generation & 1u;
  int const g = t >= v.split ? 1 : 0;
  int const row0 = u * kFc2Rows + j;
  size_t const local = size_t(t - (g ? v.split : 0)) * H + row0;
  bool const reduce = segment_owner(g, segment) == v.rank;
  uint8_t const *const records = combine_record_at(v, v.rank, parity, segment, 0, j);
  float xf[kCombineCols];
#pragma unroll
  for (int m = 0; m < kCombineCols; ++m)
    xf[m] = m3::bf16(v.residual[local + m * 128]);
  uint32_t reduced[kCombineCols / 2];
  if (reduce) {
    uint3 payload[WORLD];
    unsigned waiting = (1u << WORLD) - 1u;
    for (int spins = 0; waiting;) {
      uint4 value[WORLD];
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        if (waiting & (1u << q))
          value[q] = record_load_sys(records + 2048 * q);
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
      reduced[m / 2] =
          bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
    }
#pragma unroll
    for (int r = 0; r < GROUP_RANKS; ++r)
      if (g * GROUP_RANKS + r != v.rank)
        record_store_sys(result_record_at(v, g * GROUP_RANKS + r, parity, segment, j), reduced[0],
                         reduced[1], reduced[2], generation);
  } else {
    uint4 const value =
        record_wait_sys(result_record_at(v, v.rank, parity, segment, j), generation);
    reduced[0] = value.x;
    reduced[1] = value.y;
    reduced[2] = value.z;
  }
#pragma unroll
  for (int m = 0; m < kCombineCols; m += 2) {
    uint64_t output = combine_expand_pair(reduced[m / 2]);
    uint64_t const residual = combine_pair(xf[m], xf[m + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
    v.out[local + m * 128] = uint16_t(result);
    v.out[local + (m + 1) * 128] = uint16_t(result >> 16);
  }
  // Every thread of this half has read its records (op_receive).
  if (threadIdx.x < 128)
    epilogue_sync();
  else if (threadIdx.x < kConsumers)
    asm volatile("bar.sync 9,128;" ::: "memory");
  else
    producer_sync();
  if (reduce)
    discard_line(combine_record_at(v, v.rank, parity, segment, j / 16, 8 * (j % 16)));
  else if (j < 16)
    discard_line(result_record_at(v, v.rank, parity, segment, 8 * j));
}

// The combine of large calls, from the end of this thread's stage-2 role
// (op_push_all found no segment of its own): its pushes (op_push_all_large,
// the pusher groups as in op_push_all), then stage 3, whose received
// segments role + k R are claimed in order (owned ones first, which the
// group's other ranks await: received_segment in owner mode) from a shared
// counter by whichever of the three 128-thread receive shares is free (in
// large calls the pushers, consumer warps 4-7 and the producer warps, stay
// busy well after the epilogue warps are free).
__device__ __noinline__ void op_combine_large(Args const &a, int role, int routed,
                                              uint32_t generation) {
  LargeArgs const v = large_args(a);
  int const tid = int(threadIdx.x), ptid = tid - kConsumers;
  bool const produces = tid >= kConsumers;
  if (produces || tid >= 128)
    op_push_all_large(v, role, routed, produces ? (ptid & 63) : (tid & 63),
                      produces ? (ptid < 64 ? 2 : 0) : (tid >= kConsumers - 64 ? 1 : 3),
                      generation);
  int const own = v.rank / GROUP_RANKS, first = own ? v.split : 0;
  int const n = (own ? v.tokens : v.split) - first, i = v.rank & (GROUP_RANKS - 1);
  int const share = tid / 128, total = kFc2Units * n;
  int const count = role < total ? (total - 1 - role) / routed + 1 : 0;
  int volatile *const claim = smem_at<int>(kRecvClaim) + share;
  for (;;) {
    // Every thread of the share has read its previous claim (the receive
    // ends with the share's barrier).
    if ((tid & 127) == 0)
      *claim = atomicAdd(smem_at<int>(kRecvNext), 1);
    if (share == 0)
      epilogue_sync();
    else if (share == 1)
      asm volatile("bar.sync 9,128;" ::: "memory");
    else
      producer_sync();
    int const k = *claim;
    if (k >= count)
      break;
    // received_segment in owner mode.
    int m = role + k * routed, segment;
    if (m < 2 * n) {
      segment = (first + (m >> 1)) * kFc2Units + i + GROUP_RANKS * (m & 1);
    } else {
      m -= 2 * n;
      int const w = m % 6;
      segment = (first + m / 6) * kFc2Units + (w < i ? w : w < i + 3 ? w + 1 : w + 2);
    }
    op_receive_large(v, segment, generation);
  }
}
} // namespace mega_moe_b5_16::kernels
