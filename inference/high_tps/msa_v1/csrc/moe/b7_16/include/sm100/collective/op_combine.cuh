#pragma once
#include "include/sm100/collective/op_routed_epilogue.cuh"
#include "include/sm100/collective/op_shared.cuh"

namespace moe_b7_16::kernels {
// Sender-pushed single-copy-atomic 16-byte records in the receiver's arena:
// [parity][segment][sender][j] = {BF16 x6, generation}. Every rank computes
// its partial of every segment and pushes it to the four ranks of the
// segment token's group; only those ranks poll, reduce and write it.
// Parity double buffering (generation & 1) makes call N+1's writes land in
// the slab last read at call N-1, never the one read at call N: both groups
// hold tokens, so every rank receives a record of every peer in each call,
// and a rank enters call N+2 only after its call N+1 observed a call-N+1
// record of every peer, written after that peer's call N had fully exited.
// The same argument covers the packed rows crossing to the peer and the
// route records.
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
// Push: a pusher group of two warps of the CTA that claimed the segment forms
// this rank's partial as soon as the segment's four route records and its
// shared records exist (usually while stage 2 still streams), and stores it
// into the arenas of the four ranks of the token's group, this rank's
// included (an owned pass: into its owner's only). Each of the 64 threads
// owns records j = i and i + 64. In the FC2 kernel, groups 1 (consumer warps
// 6-7) and 3 (consumer warps 4-5), which have no FC2 role, push from the
// start; group 0 (producer warps 2-3) once the scale formatters, group 2
// (producer warps 0-1) once the TMA producer and the MMA issuer have
// finished.
// Whether this CTA's stage 2 has drained or its producer has claimed into the
// call's last FC2 pass (the stream is ending): the pushers then poll at the
// drained rate.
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
  else if (group == 3)
    asm volatile("bar.sync 10,64;" ::: "memory");
}
__device__ inline void op_push(Args const &a, int segment, int i, int group, uint32_t generation) {
  int const t = segment / kFc2Units, u = segment % kFc2Units;
  uint32_t const parity = generation & 1u;
  int const g = token_group(a, t);
  // The token's route record (its BF16 route weights), requested with the
  // segment's records (one round trip).
  uint4 route = record_load_sys(route_record(a, a.rank, parity, t));
  // Both record slots of this thread (j = i, i + 64) at once: the segment's
  // shared record (s = K, written by its shared down job) and its four route
  // records (s < K) are requested together; each is ready once it carries
  // this call's generation (flag in data, no other wait).
  uint4 rec[2][K + 1];
  auto record_at = [&](int s, int j) -> uint8_t const * {
    return s < K ? routed_record(a, t * K + s, u, j) : shared_record(a, t, u, j);
  };
  unsigned pending = (1u << (2 * (K + 1))) - 1u;
  auto poll_records = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s <= K; ++s)
        if (pending & (1u << (h * (K + 1) + s)))
          rec[h][s] = record_load(record_at(s, i + 64 * h));
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int s = 0; s <= K; ++s)
        if ((pending & (1u << (h * (K + 1) + s))) && rec[h][s].w == generation)
          pending &= ~(1u << (h * (K + 1) + s));
  };
  // FC2 kernel: the token's route record (route kernel, complete once the
  // pusher has passed pdl_wait) is read once, a stale one is a protocol
  // violation; the segment's route records and shared records are written by
  // this FC2 kernel's routed epilogues and shared down jobs, and polled.
  poll_records();
  if (route.w != generation)
    __trap();
  float weight[K];
#pragma unroll
  for (int s = 0; s < K; ++s) {
    uint32_t const w = (s >> 1) ? route.z : route.y;
    weight[s] = bf16_round_rn(__uint_as_float((s & 1) ? (w & 0xffff0000u) : (w << 16)));
  }
  if (__any_sync(0xffffffffu, pending != 0u)) {
    int const lane = int(threadIdx.x) & 31;
    // Lane 0's probe records are its own h = 0 records (j = i): one of each
    // route and the shared record (a unit's records of one route, or of one
    // shared job's token, are stored together by one drain).
    unsigned seen = ~pending & ((1u << (K + 1)) - 1u);
    for (;;) {
      int stop = 0;
      if (lane == 0) {
        if (*reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done))) {
          stop = 1;
        } else {
          unsigned const before = seen;
          uint4 probe[K + 1];
#pragma unroll
          for (int s = 0; s <= K; ++s)
            if (!(before & (1u << s)))
              probe[s] = record_load(record_at(s, i));
#pragma unroll
          for (int s = 0; s <= K; ++s)
            if (!(before & (1u << s)) && probe[s].w == generation)
              seen |= 1u << s;
          // At the stream's end (fast polling), the group polls the last
          // missing source itself: its records then need no second round trip.
          stop = seen == (1u << (K + 1)) - 1u ||
                 (push_fast() && __popc(~seen & ((1u << (K + 1)) - 1u)) <= 1);
        }
      }
      // The decision is lane 0's, so the warp leaves the loop together.
      if (__shfl_sync(0xffffffffu, stop, 0))
        break;
      __nanosleep(push_fast() ? 32 : 256);
    }
    for (int spins = 0; pending; ++spins) {
      poll_records();
      if (pending && spins > 2)
        __nanosleep(push_fast() ? 32 : 512);
    }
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
      uint32_t const shared_bits = m < 2 ? rec[h][K].x : m < 4 ? rec[h][K].y : rec[h][K].z;
      sum[m] = ((m & 1) ? bf16_hi(shared_bits) : bf16_lo(shared_bits)) + value;
    }
    uint32_t const w0 = bf16x2_rn(sum[1], sum[0]), w1 = bf16x2_rn(sum[3], sum[2]),
                   w2 = bf16x2_rn(sum[5], sum[4]);
    if (owned_pass(a, u)) {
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
  // records (four routes x 16 lines) and its shared records (16 lines), read
  // by this push only, are dead until the next call rewrites them.
  pusher_sync(group);
  discard_line(routed_record(a, t * K + i / 16, u, 8 * (i % 16)));
  if (i < 16)
    discard_line(shared_record(a, t, u, 8 * i));
}

// Every pusher group claims push indices m (FC2 pass-major: the segments
// complete pass by pass) from the call's push counter and pushes segment
// push_segment(m), until the counter passes the call's 8 T segments. The FC2
// kernel's pushers are the routed CTAs' pusher groups; a routed CTA's
// consumer warps 4-7 push while its stream runs, slow-polling until its
// stream is ending or drained.
__device__ inline void op_push_global(Args const &a, int i, int group, uint32_t generation) {
  int const total = kFc2Units * a.tokens;
  uint32_t *const counter = push_counter(a, generation & 1u);
  int volatile *const claim = smem_at<int>(kPushSlots) + group;
  // A routed CTA's pusher groups start as soon as their warps' FC2 roles end
  // (consumer warps 4-7 have none): the pushes of the earlier FC2 passes leave
  // while the later passes stream.
  pusher_sync(group);
  if (i == 0)
    *claim = int(atomicAdd(counter, 1u));
  pusher_sync(group);
  int m = *claim;
  while (m < total) {
    // The next claim's round trip overlaps this push (its result is read
    // after the push).
    uint32_t next = 0;
    if (i == 0)
      next = atomicAdd(counter, 1u);
    // op_push meets every thread of the group after they read the claim.
    op_push(a, push_segment(a, m), i, group, generation);
    if (i == 0)
      *claim = int(next);
    pusher_sync(group);
    m = *claim;
  }
}

// Stage-3 shares: consumer warps 0-3 (named barrier 3), 4-7 (9), producer
// warps (2), 128 threads each.
__device__ __forceinline__ void receive_sync() {
  if (threadIdx.x < 128)
    epilogue_sync();
  else if (threadIdx.x < kConsumers)
    asm volatile("bar.sync 9,128;" ::: "memory");
  else
    producer_sync();
}
__device__ __forceinline__ bool receive_any(bool v) {
  uint32_t any;
  uint32_t const in = v ? 1u : 0u;
  if (threadIdx.x < 128)
    asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 3, 128, p; "
                 "selp.u32 %0, 1, 0, q; }"
                 : "=r"(any)
                 : "r"(in)
                 : "memory");
  else if (threadIdx.x < kConsumers)
    asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 9, 128, p; "
                 "selp.u32 %0, 1, 0, q; }"
                 : "=r"(any)
                 : "r"(in)
                 : "memory");
  else
    asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 2, 128, p; "
                 "selp.u32 %0, 1, 0, q; }"
                 : "=r"(any)
                 : "r"(in)
                 : "memory");
  return any != 0;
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
    xf[m] = m3::bf16(a.attention_residual[local + m * 128]);
  // The reduced BF16 pairs of rows m = 0|1, 2|3, 4|5: this rank's own rank
  // order reduction, or the owner's result record in owner mode.
  bool const owners = owned_pass(a, u), reduce = !owners || segment_owner(g, segment) == a.rank;
  uint32_t reduced[kCombineCols / 2];
  if (reduce) {
    uint3 payload[WORLD];
    unsigned waiting = (1u << WORLD) - 1u;
    auto poll = [&]() {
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
    };
    poll();
    // A sender's records of a segment land together (one push): while two
    // or more are missing, only the share's first thread polls (one line per
    // sender); every thread then polls its own records, so the last sender's
    // need no second round trip.
    if (receive_any(waiting != 0u)) {
      // The leader polls at the shortest pause: an owned receive parked
      // since mid-stream (the last pass's) is on the call's critical path,
      // and its poll is one line per sender.
      if (j == 0)
        while (__popc(waiting) > 1) {
          poll();
          if (__popc(waiting) > 1)
            __nanosleep(32);
        }
      receive_sync();
      for (int spins = 0; waiting; ++spins) {
        poll();
        if (waiting && spins > 2)
          __nanosleep(spins < 64 ? 32 : 128);
      }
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
    // Every thread polls its own result record (one line per four threads).
    uint4 v = record_load_sys(result_record(a, a.rank, parity, segment, j));
    for (int spins = 0; v.w != generation; ++spins) {
      __nanosleep(spins < 16 ? 32 : 128);
      v = record_load_sys(result_record(a, a.rank, parity, segment, j));
    }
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

// Owner mode: the results of one block of four of this group's tokens in one
// FC2 pass, the three tokens this rank does not own (each forwarded by its own
// owner), received together: every thread requests its record slot j of the
// three segments and their residual rows at once, so the share pays one round
// trip for three segments. Same arithmetic per segment as op_receive.
constexpr int kResultBatch = GROUP_RANKS - 1;
__device__ inline void op_receive_results(Args const &a, int const (&segment)[kResultBatch],
                                          uint32_t generation) {
  int const j = threadIdx.x & 127, first = group_begin(a, own_group(a));
  uint32_t const parity = generation & 1u;
  // Every residual word is requested before any output store (the compiler
  // cannot reorder a load past a possibly aliasing store), with the records.
  size_t local[kResultBatch];
  float xf[kResultBatch][kCombineCols];
  uint4 v[kResultBatch];
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b) {
    int const t = segment[b] / kFc2Units, u = segment[b] % kFc2Units;
    local[b] = size_t(t - first) * H + u * kFc2Rows + j;
#pragma unroll
    for (int m = 0; m < kCombineCols; ++m)
      xf[b][m] = m3::bf16(a.attention_residual[local[b] + m * 128]);
    v[b] = record_load_sys(result_record(a, a.rank, parity, segment[b], j));
  }
  // Every thread polls its own records of the three segments (each owner's
  // forward lands together), all missing ones at once per round, at the
  // shortest pause (the last pass's results are on the critical path).
  for (;;) {
    bool missing = false;
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      missing |= v[b].w != generation;
    if (!missing)
      break;
    __nanosleep(32);
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      if (v[b].w != generation)
        v[b] = record_load_sys(result_record(a, a.rank, parity, segment[b], j));
  }
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b) {
    uint32_t const reduced[kCombineCols / 2] = {v[b].x, v[b].y, v[b].z};
#pragma unroll
    for (int m = 0; m < kCombineCols; m += 2) {
      uint64_t output = combine_expand_pair(reduced[m / 2]);
      uint64_t const residual = combine_pair(xf[b][m], xf[b][m + 1]);
      asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
      uint32_t const result =
          bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
      a.out[local[b] + m * 128] = uint16_t(result);
      a.out[local[b] + (m + 1) * 128] = uint16_t(result >> 16);
    }
  }
  // Every thread of this share has read its records: the segments' result
  // lines are dead until the parity's next call rewrites them.
  receive_sync();
  if (j < 16)
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      discard_line(result_record(a, a.rank, parity, segment[b], 8 * j));
}

// Stage 3: the receives of this rank's group, claimed one at a time from the
// call's receive counter by whichever 128-thread share of any CTA is free
// (receive_position below gives the order).
static_assert(kMaxGroupTokens % (kChunk * GROUP_RANKS) == 0 && kChunk % GROUP_RANKS == 0);
__device__ __forceinline__ void share_sync(int share) {
  if (share == 0)
    epilogue_sync();
  else if (share == 1)
    asm volatile("bar.sync 9,128;" ::: "memory");
  else
    producer_sync();
}
// Receive position m of this rank's group (n tokens from `first`, q = n / 4
// blocks of four tokens, S = spread_passes, owned passes S..7). Combine
// kernel (receives only: the ranks' FC2 kernels push every partial):
//   1. the owned segments of the owned passes, O(S), ..., O(7), q positions
//      each (pass u, block k: the token t of tokens 4k.. with (t + u) & 3 =
//      this rank's index in its group);
//   2. every segment of the spread passes 0..S-1, n positions each (token
//      order), reduced by every rank of the group;
//   3. the owned passes' results R(S), ..., R(7), q positions each (the three
//      results of a block of four tokens, op_receive_results).
// The (8 - S) q <= 2 n owned positions are all among the shares' static first
// positions (op_receive_all: 2 n <= 2 kMaxGroupTokens is below the kernel's
// share count), held by the lowest CTAs, which become resident first (as the
// FC2 kernel's CTAs exit). An owned or spread receive waits only on pushes, a
// result only on an owned receive (each held by a running share): no wait
// cycle.
static_assert(2 * kMaxGroupTokens <= kGrid * (kThreads / 128));
__device__ __forceinline__ int receive_total(Args const &a, int n) {
  int const spread = spread_passes(a);
  return 2 * (kFc2Units - spread) * (n / GROUP_RANKS) + spread * n;
}
__device__ __forceinline__ bool receive_position(Args const &a, int first, int n, int m,
                                                 int (&segment)[kResultBatch]) {
  int const q = n / GROUP_RANKS, spread = spread_passes(a),
            owned_positions = (kFc2Units - spread) * q;
  int const i = a.rank & (GROUP_RANKS - 1);
  // Within each section the passes run last first: the last FC2 pass's
  // receives (the call's critical path) are the lowest positions, held by
  // the lowest CTAs, which become resident first.
  if (m >= owned_positions && m < owned_positions + spread * n) {
    m -= owned_positions;
    int const v = m / n;
    segment[0] = (first + m - v * n) * kFc2Units + (spread - 1 - v);
    return true;
  }
  bool const owned = m < owned_positions;
  if (!owned)
    m -= owned_positions + spread * n;
  int const blk = m / q, k = m - blk * q, u = kFc2Units - 1 - blk;
  int const r = (i - u - first) & (GROUP_RANKS - 1);
  int const t0 = first + GROUP_RANKS * k;
  if (owned) {
    segment[0] = (t0 + r) * kFc2Units + u;
  } else {
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      segment[b] = (t0 + (b < r ? b : b + 1)) * kFc2Units + u;
  }
  return owned;
}
__device__ inline void op_receive_all(Args const &a, int share, uint32_t generation) {
  int const own = own_group(a), first = group_begin(a, own), n = group_end(a, own) - first;
  int const total = receive_total(a, n);
  uint32_t *const counter = receive_counter(a, generation & 1u);
  int volatile *const slot = smem_at<int>(kPushClaim) + share;
  bool const leader = (threadIdx.x & 127) == 0;
  // Combine kernel (receives only): the call's first S positions (S = the
  // kernel's shares) are the shares' own, share c of CTA b position 3 b + c,
  // so no claim's round trip precedes the first receive; the later positions
  // are claimed from the counter, offset by S. Every position below S is held
  // by a share of a CTA that runs it (all CTAs become resident: the FC2
  // kernel's CTAs all exit), so the order argument above is unchanged.
  constexpr int kShares = kThreads / 128;
  int const shares = int(gridDim.x) * kShares;
  int m = int(blockIdx.x) * kShares + share;
  // A call whose receives the static positions cover (total <= shares) claims
  // none: no atomic on the counter, the share ends after its own position.
  bool const claims = total > shares;
  while (m < total) {
    // The next claim's round trip overlaps this receive (its result is read
    // after it; the receive meets every thread of the share after they read
    // the claim).
    uint32_t next = 0;
    if (leader && claims)
      next = atomicAdd(counter, 1u);
    int segment[kResultBatch];
    if (receive_position(a, first, n, m, segment))
      op_receive(a, segment[0], generation);
    else
      op_receive_results(a, segment, generation);
    if (leader)
      *slot = claims ? shares + int(next) : total;
    share_sync(share);
    m = *slot;
  }
}
} // namespace moe_b7_16::kernels
