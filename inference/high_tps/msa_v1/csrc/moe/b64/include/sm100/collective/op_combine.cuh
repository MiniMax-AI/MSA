#pragma once
#include "include/sm100/collective/op_routed_epilogue.cuh"
#include "include/sm100/collective/op_shared.cuh"

namespace moe_b64::kernels {
// Sender-pushed single-copy-atomic 16-byte records in the receiver's arena:
// [parity][segment][sender][j] = {BF16 x6, generation}. Every rank computes
// its partial of every segment and pushes it to the four ranks of the
// segment token's group; only those ranks poll, reduce and write it.
// Parity double buffering (generation & 1) makes call N+1's writes land in
// the slab last read at call N-1, never the one read at call N: both groups
// hold tokens, so every rank receives a record of every peer in each call,
// and a rank enters call N+2 only after its call N+1 observed a call-N+1
// record of every peer, written after that peer's call N had fully exited.
// The same argument covers the packed inputs and the route records written
// into a peer's arena.
constexpr int kCombineCols = 6;
static_assert(kCombineCols * 128 == kFc2Rows);
// Hold after the combine kernel's wait, on a unit's first receive when it
// forwards nothing (owner mode), in ns.
constexpr unsigned kLocalHoldNs = 2000;
// Hold after the wait, on a unit's first result receive, before its first
// poll, in ns: no owner's forward can land before the owner's own record
// copy, reduce and NVLink hop, and the result units' 16-byte polls (six per
// thread) would meet the owned receives' record copies in L2 right after the
// wait.
constexpr unsigned kResultHoldNs = 1000;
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
// Push (FC2 kernel, its epilogue's partial formation): a pusher group of two
// warps forms this rank's partial of a segment as soon as its four route
// records and its shared records (this kernel's routed FC2 drains and shared
// down jobs) exist, usually while the FC2 stream still runs, and stores it
// into the arena of the segment's owner rank (owner mode) or of the four
// ranks of the token's group, tagged with the call generation the combine
// kernel polls for. Each of the 64 threads owns records j = i and i + 64.
// Whether this CTA's stage 2 has drained or kTail is set (a claim of FC2 pass
// kEarlyPushPass or later, or a shared CTA): the pushers then poll at the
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
  // segment's records (one round trip); the route kernel wrote it, so it is
  // complete (its generation is checked below).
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
  // FC2 kernel: the token's route record (route kernel) is complete once the
  // pusher has passed pdl_wait (op_push_global), so it is read once; a stale
  // record is a protocol violation. The segment's route records and shared
  // records are written by this kernel's own routed units and shared down
  // jobs (flag in data: each is ready once it carries this call's generation).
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
          // With fast polling (push_fast), the group polls the last missing
          // source itself: its records then need no second round trip.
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
    if (owned_segment(a, segment)) {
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

// FC2 kernel: every pusher group claims push indices m (FC2 pass-major: the
// segments complete pass by pass) from the call's push counter and pushes
// segment push_segment(m), until the counter passes the call's 8 T segments.
// The shared CTAs push once their shared down jobs are done, a routed CTA's
// groups as soon as their warps' FC2 roles end (the idle FC1 B stager warps
// once they have retired the routed input rows; push_fast sets the polling
// rate).
__device__ inline void op_push_global(Args const &a, int i, int group, uint32_t generation,
                                      bool routed) {
  // The token route records (route kernel) are read by every pusher thread.
  pdl_wait();
  int const total = kFc2Units * a.tokens;
  uint32_t *const counter = push_counter(a, generation & 1u);
  int volatile *const claim = smem_at<int>(kPushSlots) + group;
  // A routed CTA's pusher groups start as soon as their warps' FC2 roles end:
  // the pushes of the earlier FC2 passes leave while the later passes stream.
  if (!routed && i == 0 && group == 0) {
    // A shared CTA (its shared down jobs done) carries no weight stream: its
    // pushers poll at the drained rate.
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
  // The combine kernel reads a reduced segment's records first by bulk copy
  // (async proxy, op_receive_reduce): this thread's record stores are ordered
  // before such copies, once, after its last push.
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// ---- Combine kernel: receive units ----
// kCombineUnits receive units of 64 threads per CTA (threads 64v .. 64v + 63,
// on the pusher groups' named barriers, free in the combine kernel): thread i
// of a unit owns record slots j = i and i + 64 of every segment it receives,
// so a CTA has kCombineUnits segments in flight.
__device__ __forceinline__ void unit_sync(int unit) { pusher_sync(unit); }
// Receive and reduce one segment of this rank's group: poll the eight ranks'
// records of the segment, sum them in rank order, forward the reduced row to
// the group's three other ranks (owner mode), add the residual and write the
// output rows. Rows 2j, 2j + 1 of page p of the unit: one 32-bit word per page.
__device__ inline void op_receive_reduce(Args const &a, int segment, int i, int unit,
                                         uint32_t generation, bool wait, uint32_t uses) {
  int const t = segment / kFc2Units, u = segment % kFc2Units;
  uint32_t const parity = generation & 1u;
  int const g = token_group(a, t);
  size_t const local = size_t(t - group_begin(a, g)) * H + u * kFc2Rows;
  float xf[2][kCombineCols];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int m = 0; m < kCombineCols; m += 2) {
      // The residual is read once per call: streaming (evict-first) loads.
      uint32_t const w =
          load_cs_u32(a.attention_residual + local + 2 * (i + 64 * h) + (m / 2) * 256);
      xf[h][m] = bf16_lo(w);
      xf[h][m + 1] = bf16_hi(w);
    }
  // On a unit's first position (wait) the residual words are requested before
  // the FC2 kernel has completed (call-invariant caller input), every record
  // after. The owned receives' forwards are what the group's other ranks
  // await: a receive without a forward (an early FC2 pass, every rank reducing
  // it) requests its records a little later, so the owners' record loads meet
  // less L2 traffic right after the wait.
  if (wait) {
    pdl_wait();
    if (owner_mode(a) && !owned_segment(a, segment)) {
      // The owned receives' first polls go first: a kLocalHoldNs hold on the
      // global timer (__nanosleep alone sleeps anywhere in [0, 2t]).
      unsigned long long t0, now;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      do {
        __nanosleep(128);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      } while (now - t0 < kLocalHoldNs);
    }
  }
  // The first read of the segment's records: the eight senders' records (16
  // KiB, contiguous) in one bulk copy into the unit's staging buffer, not
  // sixteen 16-byte loads per thread (the receives' record reads right after
  // the wait are bound by the SMs' outstanding loads). The copy only replaces
  // the first polling round: each record is still adopted only once it
  // carries this call's generation (flag in data, whole 16-byte records), and
  // a record still awaited is polled in global memory below.
  uint8_t const *const stage = dynamic_smem() + kCombineStage + unit * kCombineStageBytes;
  uint32_t const staged = bar(kCombineBar + 8 * unit);
  if (i == 0) {
    expect_bytes(staged, kCombineStageBytes);
    bulk_load(dynamic_smem() + kCombineStage + unit * kCombineStageBytes,
              combine_record(a, a.rank, parity, segment, 0, 0), kCombineStageBytes, staged);
  }
  // A record still awaited is reloaded straight into its payload slot (its
  // payload is only read once every record carries this call's generation).
  uint3 payload[2][WORLD];
  unsigned waiting = 0u;
  auto poll = [&]() {
    uint32_t stamp[2][WORLD];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        if (waiting & (1u << (h * WORLD + q))) {
          uint4 const value =
              record_load_sys(combine_record(a, a.rank, parity, segment, q, i + 64 * h));
          payload[h][q] = make_uint3(value.x, value.y, value.z);
          stamp[h][q] = value.w;
        }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        if ((waiting & (1u << (h * WORLD + q))) && stamp[h][q] == generation)
          waiting &= ~(1u << (h * WORLD + q));
  };
  wait_bar(staged, uses & 1u);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int q = 0; q < WORLD; ++q) {
      uint4 const value = *reinterpret_cast<uint4 const *>(stage + (size_t(q) * 128 + i + 64 * h) * 16);
      payload[h][q] = make_uint3(value.x, value.y, value.z);
      if (value.w != generation)
        waiting |= 1u << (h * WORLD + q);
    }
  // Every thread polls its own missing records (all at once per round) from
  // the copy on: a record still crossing (the last pushes of the call's last
  // FC2 pass) is adopted one round trip after it lands.
  for (int spins = 0; waiting; ++spins) {
    poll();
    if (waiting && spins > 2)
      __nanosleep(spins < 64 ? 32 : 128);
  }
  uint32_t reduced[2][kCombineCols / 2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int m = 0; m < kCombineCols; m += 2) {
      uint64_t total = 0;
#pragma unroll
      for (int q = 0; q < WORLD; ++q) {
        uint32_t const bits = m < 2 ? payload[h][q].x : m < 4 ? payload[h][q].y : payload[h][q].z;
        uint64_t const r = combine_expand_pair(bits);
        asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r));
      }
      reduced[h][m / 2] =
          bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
    }
  if (owned_segment(a, segment)) {
#pragma unroll
    for (int r = 0; r < GROUP_RANKS; ++r)
      if (g * GROUP_RANKS + r != a.rank)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          record_store_sys(result_record(a, g * GROUP_RANKS + r, parity, segment, i + 64 * h),
                           reduced[h][0], reduced[h][1], reduced[h][2], generation);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int m = 0; m < kCombineCols; m += 2) {
      uint64_t output = combine_expand_pair(reduced[h][m / 2]);
      uint64_t const residual = combine_pair(xf[h][m], xf[h][m + 1]);
      asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
      uint32_t const result =
          bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
      *reinterpret_cast<uint32_t *>(a.out + local + 2 * (i + 64 * h) + (m / 2) * 256) = result;
    }
  // Every thread of the unit has read its records: the segment's received
  // records (eight senders x 16 lines) are read by this receive only and dead
  // until the parity's next call rewrites them.
  unit_sync(unit);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int const j = i + 64 * h;
    discard_line(combine_record(a, a.rank, parity, segment, j / 16, 8 * (j % 16)));
  }
}

// Owner mode: the results of one block of four of this group's tokens in one
// FC2 pass, the three tokens this rank does not own (each forwarded by its own
// owner), received together: every thread requests its record slots of the
// three segments and their residual rows at once, so the unit pays one round
// trip for three segments. Same arithmetic per segment as op_receive_reduce.
constexpr int kResultBatch = GROUP_RANKS - 1;
__device__ inline void op_receive_results(Args const &a, int const (&segment)[kResultBatch], int i,
                                          int unit, uint32_t generation, bool wait) {
  int const first = group_begin(a, own_group(a));
  uint32_t const parity = generation & 1u;
  // Every residual word is requested before any output store (the compiler
  // cannot reorder a load past a possibly aliasing store), with the records.
  size_t local[kResultBatch];
  float xf[kResultBatch][2][kCombineCols];
  uint4 v[kResultBatch][2];
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b) {
    int const t = segment[b] / kFc2Units, u = segment[b] % kFc2Units;
    local[b] = size_t(t - first) * H + u * kFc2Rows;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int m = 0; m < kCombineCols; m += 2) {
        uint32_t const w =
            load_cs_u32(a.attention_residual + local[b] + 2 * (i + 64 * h) + (m / 2) * 256);
        xf[b][h][m] = bf16_lo(w);
        xf[b][h][m + 1] = bf16_hi(w);
      }
    }
  }
  // The first (static) position's residual words are requested before the
  // FC2 kernel has completed; every record after, following a kResultHoldNs
  // hold on the global timer (__nanosleep alone sleeps anywhere in [0, 2t]).
  if (wait) {
    pdl_wait();
    unsigned long long t0, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(128);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - t0 < kResultHoldNs);
  }
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h)
      v[b][h] = record_load_sys(result_record(a, a.rank, parity, segment[b], i + 64 * h));
  // Every thread polls its own records of the three segments (each owner's
  // forward lands together), all missing ones at once per round.
  for (int spins = 0;; ++spins) {
    bool missing = false;
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        missing |= v[b][h].w != generation;
    if (!missing)
      break;
    __nanosleep(spins < 16 ? 32 : 128);
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (v[b][h].w != generation)
          v[b][h] = record_load_sys(result_record(a, a.rank, parity, segment[b], i + 64 * h));
  }
#pragma unroll
  for (int b = 0; b < kResultBatch; ++b)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t const reduced[kCombineCols / 2] = {v[b][h].x, v[b][h].y, v[b][h].z};
#pragma unroll
      for (int m = 0; m < kCombineCols; m += 2) {
        uint64_t output = combine_expand_pair(reduced[m / 2]);
        uint64_t const residual = combine_pair(xf[b][h][m], xf[b][h][m + 1]);
        asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
        uint32_t const result =
            bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
        *reinterpret_cast<uint32_t *>(a.out + local[b] + 2 * (i + 64 * h) + (m / 2) * 256) = result;
      }
    }
  // Every thread of this unit has read its records: the segments' result
  // lines are dead until the parity's next call rewrites them.
  unit_sync(unit);
  if (i < 16)
#pragma unroll
    for (int b = 0; b < kResultBatch; ++b)
      discard_line(result_record(a, a.rank, parity, segment[b], 8 * i));
}

// The combine kernel's receives of this rank's group (n tokens from `first`,
// q = n / 4 blocks of four tokens), taken in static round robin by every
// receive unit of every CTA. Owner mode: the owned segments first (FC2 pass
// by pass from pass kLocalPasses: pass u holds the q tokens t of the group
// with (t + u) & 3 == this rank's index in its group), then every segment of
// the first kLocalPasses passes, then the result positions (the three other
// tokens of a block of four, pass by pass). Every pushed partial was stored by
// an FC2 kernel, which never waits on a combine kernel; every owned position
// is a unit's first position, so a blocked result waits on an owned receive
// that is under way and waits only on pushes. Otherwise (calls below
// kOwnerTokens tokens) every position is one segment, pass by pass, reduced
// without a forward.
__device__ inline void op_receive_all(Args const &a, int i, int unit, uint32_t generation) {
  int const own = own_group(a), first = group_begin(a, own), n = group_end(a, own) - first;
  bool const owners = owner_mode(a);
  int const q = n / GROUP_RANKS, index = a.rank & (GROUP_RANKS - 1);
  // Owner mode: the owned positions of passes kLocalPasses.. ([0, owned)),
  // then every segment of the first kLocalPasses passes, reduced here without
  // a forward ([owned, owned + local)), then the result positions of passes
  // kLocalPasses.. (each the three other tokens of a block of four).
  constexpr int kOwnerPasses = kFc2Units - kLocalPasses;
  static_assert(kLocalPasses >= 0 && kOwnerPasses >= 1);
  int const owned = kOwnerPasses * q, local = kLocalPasses * n;
  int const total = owners ? 2 * owned + local : kFc2Units * n;
  // Unit s = U blockIdx + unit of the grid's S = U gridDim units (U per CTA)
  // takes positions s, s + S, s + 2S, ... (static round robin: no claim
  // atomics, whose same-line requests would queue the receives' record
  // copies behind them in that line's L2 slice, and no claim round trip; its
  // first position's residual words requested before the FC2 kernel has
  // completed). Every owned position is a first position (owned < S), so a
  // result position waits only on owned receives, which wait on pushes only.
  int const per_cta = int(blockDim.x) / 64, units = per_cta * int(gridDim.x);
  int m = per_cta * int(blockIdx.x) + unit;
  bool wait = true;
  // The unit's staged reduces so far (its staging barrier's phase).
  uint32_t uses = 0;
  while (m < total) {
    // One call site per receive kind (a reduce or a result batch): the
    // receive code runs once per position, mostly cold on the call's last
    // hops, so the kernel keeps one copy of it in the instruction stream.
    if (!owners || m < owned + local) {
      int segment;
      if (!owners) {
        int const u = m / n;
        segment = (first + m - u * n) * kFc2Units + u;
      } else if (m < owned) {
        int const v = m / q, k = m - v * q, u = kLocalPasses + v,
                  r = (index - u - first) & (GROUP_RANKS - 1);
        segment = (first + GROUP_RANKS * k + r) * kFc2Units + u;
      } else {
        int const x = m - owned, u = x / n;
        segment = (first + x - u * n) * kFc2Units + u;
      }
      op_receive_reduce(a, segment, i, unit, generation, wait, uses);
      ++uses;
    } else {
      int const x = m - owned - local, v = x / q, k = x - v * q, u = kLocalPasses + v;
      int const r = (index - u - first) & (GROUP_RANKS - 1);
      int segment[kResultBatch];
#pragma unroll
      for (int b = 0; b < kResultBatch; ++b)
        segment[b] = (first + GROUP_RANKS * k + (b < r ? b : b + 1)) * kFc2Units + u;
      op_receive_results(a, segment, i, unit, generation, wait);
    }
    wait = false;
    m += units;
  }
}
} // namespace moe_b64::kernels
