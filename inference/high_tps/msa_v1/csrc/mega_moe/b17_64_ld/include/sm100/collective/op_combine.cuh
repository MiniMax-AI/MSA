#pragma once
#include "include/sm100/collective/op_routed_epilogue.cuh"
#include "include/sm100/collective/op_shared.cuh"

namespace mega_moe_b17_64_ld::kernels {
// Sender-pushed single-copy-atomic 16-byte records in the receiver's arena:
// [parity][segment][sender][j] = {BF16 x6, generation}. Every rank computes
// its partial of every segment and pushes it to the four ranks of the
// segment token's group (in owner mode to the segment's owner only,
// op_input_pack.cuh); only those ranks poll, reduce and write it.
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
// segment holds rows 768u + 256p + 2j + r, m = 2p + r = 0..5 (word p: the
// adjacent rows 2j, 2j + 1 of 256-row page p). The arithmetic:
// each route's alpha-scaled FC2 row rounded to BF16 (done by the FC2
// epilogue) times its route weight rounded to BF16, a
// route-order FP32 sum, BF16(BF16(shared) + routed), a rank-order FP32 TP8
// sum rounded to BF16, then the residual addition rounded to BF16.
//
// Push: a pusher group of two warps (of whichever CTA claimed the segment's
// push index) forms this rank's partial as soon as the segment's four route
// records and its shared records exist (usually while stage 2 still
// streams), and stores it into the arenas of the four ranks of the token's
// group, this rank's included (in owner mode into the segment owner's only).
// Each of the 64 threads owns records j = i and i + 64. On a routed CTA,
// groups 1 (consumer warps 6-7) and 3 (consumer warps 4-5), the FC1 B
// stager, push once the CTA's FC1 chunks are staged (no segment completes
// before its FC2 units); group 0 (producer warps 2-3) once the scale
// formatters, group 2 (producer warps 0-1) once the TMA producer and the MMA
// issuer have finished, groups 4 (consumer warps 0-1) and 5 (consumer warps
// 2-3) once the epilogue has drained. On a shared CTA, groups 1 and 3 push
// once its share of the shared expert is done.
// Whether this CTA's stage 2 has drained or its stream is ending (kTail: its
// producer has claimed a unit of the call's last FC2 pass or past its list;
// always set on a shared CTA): the pushers then poll at the drained rate.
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
  // segment's records (one round trip): a routed CTA adopted it in stage 1,
  // but a shared CTA's pusher may get here before the record has crossed
  // from its routing rank, so its generation is checked.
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
  poll_records();
  if (route.w != generation)
    route = record_wait_sys(route_record(a, a.rank, parity, t), generation);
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
      __nanosleep(push_fast() ? 32 : 1024);
    }
    for (int spins = 0; pending; ++spins) {
      poll_records();
      if (pending && spins > 2)
        __nanosleep(push_fast() ? 32 : 1024);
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
// shared CTAs push once their share of the shared expert is done, while the
// routed CTAs stream; a routed CTA's pusher groups join once their warps'
// stage-2 roles have ended (the FC1 B stager's once the CTA's FC1 units are
// staged, the producer warps' at the end of its stream, the epilogue warps'
// once it has drained). The idle CTAs do not push.
__device__ inline void op_push_global(Args const &a, int i, int group, uint32_t generation) {
  int const total = kFc2Units * a.tokens;
  uint32_t *const counter = push_counter(a, generation & 1u);
  int volatile *const claim = smem_at<int>(kPushSlots) + group;
  // A routed CTA's pusher groups start as soon as their warps' stage-2 roles
  // end (the FC1 B stager's after the CTA's last FC1 unit is staged): the
  // pushes of the earlier FC2 passes leave while the later passes stream.
  pusher_sync(group);
  if (i == 0)
    *claim = int(atomicAdd(counter, 1u));
  pusher_sync(group);
  int m = *claim;
  // The last two FC2 passes' segments complete only as the stream ends. When
  // the call has at most one of them per pusher group of the rank (the routed
  // CTAs' six groups and the shared CTAs' two), a group holding one claims its
  // next index only once it has pushed it: a claimed-ahead tail segment would
  // only wait queued behind a blocked one while other groups idle. With more
  // tail segments than groups the claim stays ahead (its round trip hidden).
  constexpr int kPusherGroups = kStreamCtas * 6 + kShared * 2;
  int const tail = 2 * a.tokens <= kPusherGroups ? (kFc2Units - 2) * a.tokens : total;
  uint32_t const magic = index_magic(a.tokens);
  while (m < total) {
    // The next claim's round trip overlaps this push (its result is read
    // after the push), before the tail passes.
    bool const ahead = m < tail;
    uint32_t next = 0;
    if (i == 0 && ahead)
      next = atomicAdd(counter, 1u);
    // op_push meets every thread of the group after they read the claim.
    op_push(a, push_segment(a, m, magic), i, group, generation);
    if (i == 0)
      *claim = ahead ? int(next) : int(atomicAdd(counter, 1u));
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
// the segment (one record slot j per thread of a 128-thread share), sum them
// in rank order, add the residual and write their output rows. In owner mode
// only the segment's owner reduces (and forwards the reduced row as result
// records); the group's other ranks poll its result record instead.
__device__ inline void op_receive(Args const &a, int segment, uint32_t generation) {
  int const t = segment / kFc2Units, u = segment % kFc2Units, j = threadIdx.x & 127;
  uint32_t const parity = generation & 1u;
  int const g = token_group(a, t);
  // Rows 2j, 2j + 1 of page p of the unit: one 32-bit word per page.
  int const row0 = u * kFc2Rows + 2 * j;
  size_t const local = size_t(t - group_begin(a, g)) * H + row0;
  float xf[kCombineCols];
#pragma unroll
  for (int m = 0; m < kCombineCols; m += 2) {
    // The residual is read once per call: streaming (evict-first) loads.
    uint32_t const w = load_cs_u32(a.attention_residual + local + (m / 2) * 256);
    xf[m] = bf16_lo(w);
    xf[m + 1] = bf16_hi(w);
  }
  // The reduced BF16 pairs of rows m = 0|1, 2|3, 4|5: this rank's own rank
  // order reduction.
  bool const owners = owner_mode(a);
  uint32_t reduced[kCombineCols / 2];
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
    if (j == 0)
      for (int spins = 0; __popc(waiting) > 1; ++spins) {
        poll();
        if (__popc(waiting) > 1)
          __nanosleep(spins < 16 ? 32 : 128);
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
#pragma unroll
  for (int m = 0; m < kCombineCols; m += 2) {
    uint64_t output = combine_expand_pair(reduced[m / 2]);
    uint64_t const residual = combine_pair(xf[m], xf[m + 1]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
    uint32_t const result =
        bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
    *reinterpret_cast<uint32_t *>(a.out + local + (m / 2) * 256) = result;
  }
  // Every thread of this share has read its records: the segment's received
  // records (eight senders x 16 lines) are read by this receive only and dead
  // until the parity's next call rewrites them.
  if (threadIdx.x < 128)
    epilogue_sync();
  else if (threadIdx.x < kConsumers)
    asm volatile("bar.sync 9,128;" ::: "memory");
  else
    producer_sync();
  discard_line(combine_record(a, a.rank, parity, segment, j / 16, 8 * (j % 16)));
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
    local[b] = size_t(t - first) * H + u * kFc2Rows + 2 * j;
#pragma unroll
    for (int m = 0; m < kCombineCols; m += 2) {
      uint32_t const w = load_cs_u32(a.attention_residual + local[b] + (m / 2) * 256);
      xf[b][m] = bf16_lo(w);
      xf[b][m + 1] = bf16_hi(w);
    }
    v[b] = record_load_sys(result_record(a, a.rank, parity, segment[b], j));
  }
  // Every thread polls its own records of the three segments (each owner's
  // forward lands together), all missing ones at once per round.
  for (int spins = 0;; ++spins) {
    bool missing = false;
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      missing |= v[b].w != generation;
    if (!missing)
      break;
    __nanosleep(spins < 16 ? 32 : 128);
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
      *reinterpret_cast<uint32_t *>(a.out + local[b] + (m / 2) * 256) = result;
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
// (the routed CTAs' shares once their stage-2 roles and pushes have ended,
// the shared CTAs' once their shared-expert roles and pushes have ended, the
// idle CTAs' from the start), so no receive waits for a CTA still streaming.
// Receive index m of the group's n tokens from `first` (op_receive_all
// orders owner mode by owner_position below instead): pass by pass. A share
// only claims once its warps' pushes are all claimed (the idle CTAs never
// push), and an owned index precedes every result index: a blocked receive
// waits on pushes (which never wait on a receive) or on an owned receive
// already claimed on the owner.
__device__ __forceinline__ int receive_segment(int first, int n, int m) {
  int const u = m / n;
  return (first + m - u * n) * kFc2Units + u;
}
static_assert(kMaxGroupTokens % (kChunk * GROUP_RANKS) == 0 && kChunk % GROUP_RANKS == 0);
__device__ __forceinline__ void share_sync(int share) {
  if (share == 0)
    epilogue_sync();
  else if (share == 1)
    asm volatile("bar.sync 9,128;" ::: "memory");
  else
    producer_sync();
}
// Owner mode: receive position m of this rank's group (n tokens from `first`,
// q = n / 4 blocks of four tokens) in blocks of q positions. The owned
// segments go FC2 pass by pass, O(0), O(1), ... (the group's other ranks await
// their results), and the results R(u) of pass u (the three results of a
// block of four tokens per position, op_receive_results) follow
// O(u + kResultLag): O(0), ..., O(3), R(0), O(4), R(1), O(5), R(2), O(6),
// R(3), O(7), R(4), ..., R(7). The earlier passes' results are then received
// while the stream still runs (their owners reduced them about kResultLag
// passes before, so a share claiming one rarely waits on a forward), and only
// the last passes' receives remain after it. Every R(u) follows O(u) by more
// than kResultLag blocks on every rank of the group, so a blocked result
// waits on an owned receive that is being received (it waits only on pushes)
// or that a share holds as its claimed-ahead next position behind a result
// of a pass at least kResultLag lower: the chain of waits descends in pass
// and ends at a running receive.
constexpr int kResultLag = 3;
__device__ __forceinline__ bool owner_position(Args const &a, int first, int q, uint32_t q_magic,
                                               int m, int (&segment)[kResultBatch]) {
  int const blk = index_div(m, q_magic), k = m - blk * q;
  // Block blk of the order: owned pass blk for blk <= kResultLag, then
  // alternately R(j) and O(j + kResultLag + 1), then the last results.
  constexpr int kAlternate = 2 * (kFc2Units - kResultLag - 1);
  int const x = blk - (kResultLag + 1);
  bool const owned = blk <= kResultLag || (x < kAlternate && (x & 1));
  int const u = blk <= kResultLag ? blk
                : x >= kAlternate ? blk - kFc2Units
                : (x & 1)         ? (x >> 1) + kResultLag + 1
                                  : (x >> 1);
  int const i = a.rank & (GROUP_RANKS - 1), r = (i - u - first) & (GROUP_RANKS - 1);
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
  bool const owners = owner_mode(a);
  // Owner mode: 2 kFc2Units blocks of n / 4 positions; otherwise one segment
  // per position.
  int const total = owners ? 2 * kFc2Units * (n / GROUP_RANKS) : kFc2Units * n;
  uint32_t const q_magic = index_magic(n / GROUP_RANKS);
  uint32_t *const counter = receive_counter(a, generation & 1u);
  int volatile *const slot = smem_at<int>(kPushClaim) + share;
  bool const leader = (threadIdx.x & 127) == 0;
  // The share's warps have all left their earlier roles.
  share_sync(share);
  if (leader)
    *slot = int(atomicAdd(counter, 1u));
  share_sync(share);
  int m = *slot;
  while (m < total) {
    // The next claim's round trip overlaps this receive (its result is read
    // after it; the receive meets every thread of the share after they read
    // the claim).
    uint32_t next = 0;
    if (leader)
      next = atomicAdd(counter, 1u);
    int segment[kResultBatch];
    bool single = true;
    if (owners)
      single = owner_position(a, first, n / GROUP_RANKS, q_magic, m, segment);
    else
      segment[0] = receive_segment(first, n, m);
    if (single)
      op_receive(a, segment[0], generation);
    else
      op_receive_results(a, segment, generation);
    if (leader)
      *slot = int(next);
    share_sync(share);
    m = *slot;
  }
}
} // namespace mega_moe_b17_64_ld::kernels
