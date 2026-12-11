#pragma once
#include "include/sm100/collective/op_routed_epilogue.cuh"
#include "include/sm100/collective/op_shared.cuh"

namespace moe_b17_32::kernels {
// Sender-pushed single-copy-atomic 16-byte records in the receiver's arena:
// [parity][segment][sender][j] = {BF16 x6, generation}. Every rank computes
// its partial of every segment and pushes it to the segment token's group
// (its four ranks, or the segment's owner alone: owned_pass); only the
// group's ranks poll, reduce and write it.
// Parity double buffering (generation & 1) makes call N+1's writes land in
// the slab last read at call N-1, never the one read at call N: both groups
// hold tokens, so every rank receives a record of every peer in each call,
// and a rank enters call N+2 only after its call N+1 observed a call-N+1
// record of every peer, written after that peer's call N had fully exited.
// The same argument covers the packed inputs and the route records.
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
// segment holds rows 768u + j + 128m, m = 0..5. The arithmetic:
// each route's alpha-scaled FC2 row rounded to BF16 (done by the FC2
// epilogue) times its route weight rounded to BF16, a
// route-order FP32 sum, BF16(BF16(shared) + routed), a rank-order FP32 TP8
// sum rounded to BF16, then the residual addition rounded to BF16.
//
// Push: a pusher group of two warps forms this rank's partial of a claimed
// segment as soon as the segment's four route records and its shared
// records exist (usually while the FC2 stream still runs), and stores it into
// the arenas of the token's group's ranks (all four, or the segment's owner
// alone: owned_pass). Each of the 64 threads owns records j = i and i + 64.
// On a routed CTA, groups 1 (consumer warps 6-7) and 3 (consumer warps 4-5),
// which have no FC2 role, push from the start; on a shared CTA, groups 0 and
// 1 (consumer warps 0-3) once its down jobs are done; on an idle CTA, groups
// 0-5 (every warp) from the start.
// Whether this CTA's stage 2 has drained or its stream is ending (kTail: the
// call's last FC2 pass is claimed; set at once on a shared or idle CTA): the
// pushers then poll at the drained rate.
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
  else if (group == 4)
    asm volatile("bar.sync 11,64;" ::: "memory");
  else
    asm volatile("bar.sync 12,64;" ::: "memory");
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
          // At the stream's end (fast polling), the group polls the last two
          // missing sources itself: their records then need no second round
          // trip (the last pass's units of a segment's routes drain close
          // together).
          stop = seen == (1u << (K + 1)) - 1u ||
                 (push_fast() && __popc(~seen & ((1u << (K + 1)) - 1u)) <= 2);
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
      record_store_sys_keep(
          combine_record(a, segment_owner(g, segment), parity, segment, a.rank, j), w0, w1, w2,
          generation);
    } else {
#pragma unroll
      for (int r = 0; r < GROUP_RANKS; ++r)
        record_store_sys_keep(combine_record(a, g * GROUP_RANKS + r, parity, segment, a.rank, j),
                              w0, w1, w2, generation);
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
// push_segment(m), until the counter passes the call's 8 T segments. The
// shared CTAs (once their down jobs are done) and the idle CTAs push while
// the routed CTAs stream; on a routed CTA the pusher groups of consumer
// warps 4-7 push from the start, slow-polling until the stream is ending
// (kTail) or drained (kStage2Done).
__device__ inline void op_push_global(Args const &a, int i, int group, uint32_t generation,
                                      bool routed) {
  int const total = kFc2Units * a.tokens;
  uint32_t *const counter = push_counter(a, generation & 1u);
  int volatile *const claim = smem_at<int>(kPushSlots) + group;
  // A routed CTA's pusher groups (consumer warps 4-7, which have no FC2 role)
  // start at once: the pushes of the earlier FC2 passes leave while the
  // later passes stream.
  if (!routed && i == 0 && group == 0) {
    // A shared or idle CTA carries no weight stream: its pushers poll at the
    // drained rate.
    *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
  }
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
// Receive: the ranks of the token's group poll the eight ranks' records of
// the segment (one record slot j per thread of a 128-thread half), sum them
// in rank order, add the residual and write their output rows.
// live false: the combine kernel's warm-up pass before its wait (op_receive_all):
// the same code with every record load, record store, output store and line
// discard skipped (only the call's own residual rows are read).
__device__ inline void op_receive(Args const &a, int segment, uint32_t generation, bool live) {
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
#pragma unroll
    for (int q = 0; q < WORLD; ++q)
      payload[q] = make_uint3(0u, 0u, 0u);
    unsigned waiting = live ? (1u << WORLD) - 1u : 0u;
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
    if (live)
      poll();
    // Combine kernel: every receive starts once this rank's FC2 kernel has
    // completed, so a missing sender is one of the last ranks' last pushes,
    // a short wait. Every thread polls its own records of the missing
    // senders from the first miss on: the last senders' records (several
    // ranks' last pushes land close together) are seen one round trip after
    // they land, with no leader poll in front of them.
    for (int spins = 0; waiting; ++spins) {
      __nanosleep(spins < 64 ? 32 : 128);
      poll();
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
    if (owners && live) {
#pragma unroll
      for (int r = 0; r < GROUP_RANKS; ++r)
        if (g * GROUP_RANKS + r != a.rank)
          record_store_sys_keep(result_record(a, g * GROUP_RANKS + r, parity, segment, j),
                                reduced[0], reduced[1], reduced[2], generation);
    }
  } else {
    // Every thread polls its own result record (one line per four threads).
    uint4 v = make_uint4(0u, 0u, 0u, generation);
    if (live)
      v = record_load_sys(result_record(a, a.rank, parity, segment, j));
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
    if (live) {
      a.out[local + m * 128] = uint16_t(result);
      a.out[local + (m + 1) * 128] = uint16_t(result >> 16);
    }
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
  if (live && reduce)
    discard_line(combine_record(a, a.rank, parity, segment, j / 16, 8 * (j % 16)));
  else if (live && j < 16)
    discard_line(result_record(a, a.rank, parity, segment, 8 * j));
}

// The stagger of a results position's second poll set (cycles, about half a
// loaded record round trip).
constexpr long long kPollStagger = 700;
// Owner mode: the results of one block of four of this group's tokens in one
// FC2 pass, the three tokens this rank does not own (each forwarded by its own
// owner), received together: every thread requests its record slot j of the
// three segments and their residual rows at once, so the share pays one round
// trip for three segments. Same arithmetic per segment as op_receive.
constexpr int kResultBatch = GROUP_RANKS - 1;
__device__ inline void op_receive_results(Args const &a, int const (&segment)[kResultBatch],
                                          uint32_t generation, bool live) {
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
    v[b] = make_uint4(0u, 0u, 0u, generation);
    if (live)
      v[b] = record_load_sys(result_record(a, a.rank, parity, segment[b], j));
  }
  // Every thread polls its own records of the three segments (each owner's
  // forward lands together), all missing ones at once per round (the last
  // pass's results are on the critical path), with two polls of each missing
  // record in flight half a round trip apart: set v, then set w after
  // kPollStagger cycles, each set requested again as soon as it has been
  // checked, so a forward is seen about half a round trip after it lands
  // instead of up to a whole one. f holds the adopted records.
  uint4 w[kResultBatch], f[kResultBatch];
  unsigned done = 0u;
  if (live) {
    long long const until = clock64() + kPollStagger;
    while (clock64() < until)
      ;
  }
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b) {
    f[b] = v[b];
    w[b] = v[b];
    if (live)
      w[b] = record_load_sys(result_record(a, a.rank, parity, segment[b], j));
  }
  auto adopt = [&](uint4 const (&x)[kResultBatch]) {
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      if (!((done >> b) & 1u) && x[b].w == generation) {
        f[b] = x[b];
        done |= 1u << b;
      }
  };
  auto request = [&](uint4 (&x)[kResultBatch]) {
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      if (!((done >> b) & 1u))
        x[b] = record_load_sys(result_record(a, a.rank, parity, segment[b], j));
  };
  constexpr unsigned kAll = (1u << kResultBatch) - 1u;
  for (;;) {
    adopt(v);
    if (done == kAll)
      break;
    request(v);
    adopt(w);
    if (done == kAll)
      break;
    request(w);
  }
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b) {
    uint32_t const reduced[kCombineCols / 2] = {f[b].x, f[b].y, f[b].z};
#pragma unroll
    for (int m = 0; m < kCombineCols; m += 2) {
      uint64_t output = combine_expand_pair(reduced[m / 2]);
      uint64_t const residual = combine_pair(xf[b][m], xf[b][m + 1]);
      asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
      uint32_t const result =
          bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
      if (live) {
        a.out[local[b] + m * 128] = uint16_t(result);
        a.out[local[b] + (m + 1) * 128] = uint16_t(result >> 16);
      }
    }
  }
  // Every thread of this share has read its records: the segments' result
  // lines are dead until the parity's next call rewrites them.
  receive_sync();
  if (live && j < 16)
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      discard_line(result_record(a, a.rank, parity, segment[b], 8 * j));
}

// Stage 3: the receives of this rank's group, at static positions of the
// combine kernel's 128-thread shares (op_receive_all; receive_position below
// gives the order).
static_assert(kMaxGroupTokens % (kChunk * GROUP_RANKS) == 0 && kChunk % GROUP_RANKS == 0);
// Receive position m of this rank's group (n tokens from `first`, q = n / 4
// blocks of four tokens, S = spread_passes, owned passes S..7). Combine
// kernel (receives only; every partial is pushed by the ranks' FC2 kernels):
//   1. the owned segments of the owned passes, O(S), ..., O(7), q positions
//      each (pass u, block k: the token t of tokens 4k.. with (t + u) & 3 =
//      this rank's index in its group);
//   2. the owned passes' results R(S), ..., R(7), q positions each (the three
//      results of a block of four tokens, op_receive_results);
//   3. every segment of the spread passes 0..S-1, n positions each (token
//      order), reduced by every rank of the group.
// The (8 - S) q owned and as many results positions (3 n <= 3
// kMaxGroupTokens, below the kernel's share count) are all among the shares'
// static first positions, the owned ones held by the lowest CTAs, which
// become resident first (as the FC2 kernel's CTAs exit): every result is
// polled from the wait on, never behind another receive. An owned or spread
// receive waits only on pushes, a result only on an owned receive (each held
// by a running share): no wait cycle.
static_assert(3 * kMaxGroupTokens <= kGrid * (kThreads / 128));
__device__ __forceinline__ int receive_total(Args const &a, int n) {
  int const spread = spread_passes(a);
  return 2 * (kFc2Units - spread) * (n / GROUP_RANKS) + spread * n;
}
// Whether position m is a reduction (owned or spread segment, op_receive) or
// a results position (op_receive_results).
__device__ __forceinline__ bool receive_reduces(int m, int owned_positions) {
  return m < owned_positions || m >= 2 * owned_positions;
}
__device__ __forceinline__ bool receive_position(Args const &a, int first, int n, int m,
                                                 int (&segment)[kResultBatch]) {
  int const q = n / GROUP_RANKS, spread = spread_passes(a),
            owned_positions = (kFc2Units - spread) * q;
  int const i = a.rank & (GROUP_RANKS - 1);
  if (m >= 2 * owned_positions) {
    m -= 2 * owned_positions;
    int const u = m / n;
    segment[0] = (first + m - u * n) * kFc2Units + u;
    return true;
  }
  bool const owned = m < owned_positions;
  if (!owned)
    m -= owned_positions;
  int const blk = m / q, k = m - blk * q, u = spread + blk;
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
// The deferral of a non-owned first position after the wait on a CTA holding
// owned positions (cycles): a spread segment's until the owned receives' first
// poll has returned, a results position's by about the owners' reduction.
constexpr long long kDeferSpread = 2000, kDeferResults = 2400;
// The CTAs whose shares hold the owned positions first (op_receive_all).
constexpr int kOwnedCtas = 96;
__device__ inline void op_receive_all(Args const &a, int share, uint32_t generation) {
  int const own = own_group(a), first = group_begin(a, own), n = group_end(a, own) - first;
  int const total = receive_total(a, n);
  // Combine kernel (receives only), static positions: the call's first S
  // positions (S = the kernel's shares) are the shares' own, share c of CTA b
  // holding the position m given below. Every position beyond S is a spread
  // segment (the owned and results positions are all below S): the share
  // holding owned position m takes positions S + m, S + m + O, ... (O = the
  // owned positions) once its owned receive is done (its forwards left), so
  // the overflow spread receives (calls whose receive_total exceeds S; their
  // records are all present at the wait) run on the shares done first,
  // while the results shares await the forwards. Every position is held by
  // exactly one share of a CTA that runs it (all CTAs become resident: the
  // FC2 kernel's CTAs all exit), so the order argument above holds.
  constexpr int kShares = kThreads / 128;
  int const shares = int(gridDim.x) * kShares;
  int const owned_positions = (kFc2Units - spread_passes(a)) * (n / GROUP_RANKS);
  // Share c of CTA b < kOwnedCtas holds position c kOwnedCtas + b, the
  // others position 3 b + c (a bijection onto [0, S)): the owned positions
  // (at most (8 - kSpreadPasses) kMaxGroupTokens / 4 <= 2 kOwnedCtas) take
  // share 0 of the first kOwnedCtas CTAs before any CTA's share 1, so no SM
  // holds more than two owned receives (each pulls eight 2 KiB partials at
  // the wait), and the CTAs holding them are among the first resident (dispatched
  // in index order as the FC2 kernel's CTAs exit). The other shares of those
  // CTAs defer their first loads (below).
  static_assert((kFc2Units - kSpreadPasses) * (kMaxGroupTokens / GROUP_RANKS) <= 2 * kOwnedCtas && kOwnedCtas <= kGrid);
  int const b = int(blockIdx.x);
  int m = b < kOwnedCtas ? share * kOwnedCtas + b : b * kShares + share;
  // One warm-up pass runs before the wait (live false: no record is read or
  // written), of the share's own kind (index -1: a reduction receive for an
  // owned or spread position, whose further positions are spread ones; -2: a
  // results receive), so the share's code is resident when the FC2 kernel
  // completes (every share starts at once behind its completion, on the
  // call's path) and a share landing as the FC2 kernel ends reaches its wait
  // after one cold pass. A share without a position neither warms up nor
  // waits (it reads nothing). The index is opaque: one copy of the loop body
  // serves the warm-up pass and the receives.
  //
  // A share holding an owned position runs no warm-up pass and waits at
  // once: its owned reduction, whose forwards are the call's path, starts as
  // soon as a CTA landing as the FC2 kernel ends is resident. The other
  // shares of a CTA holding owned positions (share 0's position b is owned)
  // run both passes (index -3: a reduction receive, then -2: a results
  // receive), so the owned shares' reduction code is resident too.
  bool const owned_cta = b < kOwnedCtas && b < owned_positions;
  int warm;
  asm volatile("mov.b32 %0, %1;"
               : "=r"(warm)
               : "r"(m >= total ? 0 : m < owned_positions ? 0 : owned_cta ? -3
                     : receive_reduces(m, owned_positions) ? -1 : -2));
  if (m < owned_positions)
    pdl_wait();
  for (;;) {
    bool const live = warm >= 0;
    if (live && m >= total)
      break;
    int segment[kResultBatch];
    bool reduce;
    if (live) {
      reduce = receive_position(a, first, n, m, segment);
    } else {
      reduce = warm == -1 || warm == -3;
#pragma unroll
      for (int x = 0; x < kResultBatch; ++x)
        segment[x] = first * kFc2Units;
    }
    if (reduce)
      op_receive(a, segment[0], generation, live);
    else
      op_receive_results(a, segment, generation, live);
    if (live) {
      m = m < owned_positions ? shares + m : m >= shares ? m + owned_positions : total;
    } else if (warm == -3) {
      warm = -2;
    } else {
      warm = 0;
      // This rank's own partials were pushed by its FC2 kernel: complete once
      // it has (the peers' partials are polled by their generation).
      pdl_wait();
      // The owned reductions feed the forwards on the call's path: every
      // share starts its first loads at the wait, so on the first kOwnedCtas
      // CTAs (they hold the owned positions) a share whose first position is
      // not owned (the results, forwarded a reduction and a link crossing
      // later, or a spread segment, whose output has slack behind the
      // results) lets their record loads go first (the SM's load bandwidth
      // bounds the owned receives' first poll). The CTAs beyond kOwnedCtas,
      // resident last, start at once.
      if (b < kOwnedCtas && m >= owned_positions) {
        long long const until = clock64() + (m < 2 * owned_positions ? kDeferResults : kDeferSpread);
        while (clock64() < until)
          __nanosleep(64);
      }
    }
  }
}
} // namespace moe_b17_32::kernels
