#pragma once
#include "include/sm100/common/numeric.cuh"
#include "include/sm100/common/sync.cuh"

namespace mega_moe_b5_16::kernels {
// Arena views of the activation hand-offs of this rank.
__device__ __forceinline__ uint8_t *shared_input(Args const &a) { return arena(a) + kSharedInput; }
__device__ __forceinline__ uint8_t *shared_input_sf(Args const &a) {
  return arena(a) + kSharedInputScale;
}
__device__ __forceinline__ uint8_t *routed_input(Args const &a) { return arena(a) + kRoutedInput; }
__device__ __forceinline__ uint8_t *routed_input_sf(Args const &a) {
  return arena(a) + kRoutedInputScale;
}

// ---- Data-parallel groups ----
// Call tokens [0, split) belong to group 0, [split, tokens) to group 1.
__device__ __forceinline__ int own_group(Args const &a) { return a.rank / GROUP_RANKS; }
__device__ __forceinline__ int token_group(Args const &a, int t) { return t >= a.split ? 1 : 0; }
__device__ __forceinline__ int group_begin(Args const &a, int g) { return g ? a.split : 0; }
__device__ __forceinline__ int group_end(Args const &a, int g) { return g ? a.tokens : a.split; }

// ---- Combine ownership ----
// Calls of kOwnerTokens tokens and more push each combine segment's partial
// to one owner rank of the token's group only; the owner reduces the eight
// partials in rank order (rounded once, the same arithmetic) and forwards
// the reduced BF16 row to the group's three other ranks as result records,
// and every rank of the group adds its own residual. A segment then crosses
// the links 8 + 3 times instead of 8 x 4: the combine pushes of large calls
// are bound by the links, small calls keep the single crossing. Rank 4g + i
// owns the segments (t, u) of its group's tokens with u & 3 == i, so every
// rank still receives a record of every peer in each call (the parity
// argument of the combine records). Up to 64 call tokens the pushes
// are few enough for the links, and the single crossing keeps the owner's
// reduction and forward off the tail.
constexpr int kOwnerTokens = 72;
__device__ __forceinline__ bool owner_mode(Args const &a) { return a.tokens >= kOwnerTokens; }
__device__ __forceinline__ int segment_owner(int g, int segment) {
  return g * GROUP_RANKS + (segment & (GROUP_RANKS - 1));
}
// Received segment m (0 <= m < 8 n, n = this group's tokens from `first`):
// in owner mode the owned segments first (the group's other ranks await
// their results), then the others' results; otherwise token-major.
__device__ __forceinline__ int received_segment(Args const &a, int first, int n, int m) {
  if (!owner_mode(a))
    return first * kFc2Units + m;
  int const i = a.rank & (GROUP_RANKS - 1);
  if (m < 2 * n)
    return (first + (m >> 1)) * kFc2Units + i + GROUP_RANKS * (m & 1);
  m -= 2 * n;
  int const v = m % 6;
  return (first + m / 6) * kFc2Units + (v < i ? v : v < i + 3 ? v + 1 : v + 2);
}

// ---- DP2 entry gather ----
// Record (t, c) = {BF16 columns 6c..6c+5 of call token t, generation} in the
// receiver's arena, parity double buffered by the call generation (three
// payload words per single-copy-atomic 16-byte record). A record is read in
// place (no gathered copy, no flag): its generation word is the arrival
// signal.
constexpr int kGatherValues = 6, kGatherCols = H / kGatherValues;
static_assert(kGatherCols * kGatherValues == H);
__device__ __forceinline__ uint8_t *gather_record(Args const &a, int receiver, uint32_t parity,
                                                  int t, int c) {
  return a.arena[receiver] + kGather + size_t(parity) * kGatherParityBytes +
         (size_t(t) * kGatherCols + c) * 16;
}
// The producers of CTAs 96..127 push this group's rows to the peer rank of
// the other group at entry; nothing precedes it. Every thread loads the words
// of the group's first kPushPreTokens tokens before the CTA's entry barrier
// (the loads depend on nothing and land while the CTA initializes) and stores
// their records right after it; the records of later tokens are loaded and
// stored in a loop after those.
constexpr int kPushPreTokens = 64;
constexpr int kPushPerThread = kPushPreTokens * kGatherCols / (kPackCtas * kProducers);
static_assert(kPushPerThread * kPackCtas * kProducers == kPushPreTokens * kGatherCols);
struct PushWords {
  uint32_t v[kPushPerThread][3];
};
__device__ inline void push_load(Args const &a, int role, int ptid, PushWords &w) {
  int const own = own_group(a), base = group_begin(a, own);
  int const records = (group_end(a, own) - base) * kGatherCols;
#pragma unroll
  for (int i = 0; i < kPushPerThread; ++i) {
    int const index = role * kProducers + ptid + i * kPackCtas * kProducers;
    if (index < records) {
      uint32_t const *const src = reinterpret_cast<uint32_t const *>(
          a.post_attention_norm + size_t(index / kGatherCols) * H +
          kGatherValues * (index % kGatherCols));
#pragma unroll
      for (int j = 0; j < 3; ++j)
        w.v[i][j] = src[j];
    }
  }
}
__device__ inline void push_hidden(Args const &a, int role, int ptid, uint32_t generation,
                                   PushWords const &w) {
  int const own = own_group(a), base = group_begin(a, own);
  int const records = (group_end(a, own) - base) * kGatherCols;
  int const peer = a.rank ^ GROUP_RANKS;
  uint32_t const parity = generation & 1u;
#pragma unroll
  for (int i = 0; i < kPushPerThread; ++i) {
    int const index = role * kProducers + ptid + i * kPackCtas * kProducers;
    if (index < records)
      record_store_sys(gather_record(a, peer, parity, base + index / kGatherCols,
                                     index % kGatherCols),
                       w.v[i][0], w.v[i][1], w.v[i][2], generation);
  }
  // The records of later tokens, kPushBatch at a time: every load of a batch
  // is in flight before its first store (the stores are ordered after all
  // earlier memory accesses), one round trip per batch instead of one per
  // record. Twelve per batch: a 128-token group's later records (24 per
  // thread) cross in two round trips, and the peer's last tokens (packed by
  // the second pack round) are not gated by a chain of load round trips.
  constexpr int kPushBatch = 12, kStride = kPackCtas * kProducers;
  for (int first = role * kProducers + ptid + kPushPerThread * kStride; first < records;
       first += kPushBatch * kStride) {
    uint32_t v[kPushBatch][3];
#pragma unroll
    for (int b = 0; b < kPushBatch; ++b) {
      int const index = first + b * kStride;
      if (index < records) {
        uint32_t const *const src = reinterpret_cast<uint32_t const *>(
            a.post_attention_norm + size_t(index / kGatherCols) * H +
            kGatherValues * (index % kGatherCols));
#pragma unroll
        for (int j = 0; j < 3; ++j)
          v[b][j] = src[j];
      }
    }
#pragma unroll
    for (int b = 0; b < kPushBatch; ++b) {
      int const index = first + b * kStride;
      if (index < records)
        record_store_sys(gather_record(a, peer, parity, base + index / kGatherCols,
                                       index % kGatherCols),
                         v[b][0], v[b][1], v[b][2], generation);
    }
  }
}
// The b1 kernel's input quantization of eight adjacent values:
// one MXFP8 group per four lanes, one NVFP4 group per two lanes.
__device__ inline void quantize_input8(Args const &a, int t, int base, float const (&value)[8]) {
  int lane = int(threadIdx.x) & 31;
  float local_amax = fabsf(value[0]);
#pragma unroll
  for (int j = 1; j < 8; ++j)
    local_amax = fmaxf(local_amax, fabsf(value[j]));

  float shared_amax = group_max(local_amax, 4);
  uint32_t shared_code = 0;
  float shared_inv = 0.f;
  if (!(lane & 3)) {
    shared_code = m3::ue8m0_up(shared_amax * (1.f / 448.f));
    shared_inv = m3::input_inv_scale(uint8_t(shared_code));
  }
  int shared_leader = lane & ~3;
  shared_code = __shfl_sync(0xffffffffu, shared_code, shared_leader);
  shared_inv = __shfl_sync(0xffffffffu, shared_inv, shared_leader);
  uint64_t shared_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t pair;
    float lo = value[2 * j] * shared_inv, hi = value[2 * j + 1] * shared_inv;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(pair) : "f"(lo), "f"(hi));
    shared_bits |= uint64_t(pair) << (16 * j);
  }
  *reinterpret_cast<uint64_t *>(shared_input(a) + size_t(t) * H + base) = shared_bits;
  if (!(lane & 3))
    shared_input_sf(a)[size_t(t) * (H / 32) + base / 32] = uint8_t(shared_code);

  float routed_amax = group_max(local_amax, 2);
  uint32_t routed_code = 0;
  float routed_inv = 0.f;
  if (!(lane & 1)) {
    routed_code = m3::to_e4m3(fminf(routed_amax * (1.f / 6.f), 448.f));
    float scale = e4m3_scale(uint8_t(routed_code));
    routed_inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
    if (!(scale > 0.f))
      routed_inv = 0.f;
  }
  int routed_leader = lane & ~1;
  routed_code = __shfl_sync(0xffffffffu, routed_code, routed_leader);
  routed_inv = __shfl_sync(0xffffffffu, routed_inv, routed_leader);
  uint32_t routed_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    routed_bits |= uint32_t(pack_fp4(value[2 * j] * routed_inv, value[2 * j + 1] * routed_inv))
                   << (8 * j);
  *reinterpret_cast<uint32_t *>(routed_input(a) + size_t(t) * (H / 2) + base / 2) = routed_bits;
  if (!(lane & 1))
    routed_input_sf(a)[size_t(t) * (H / 16) + base / 16] = uint8_t(routed_code);
}

// Pack one call token row: 256 consumer threads, three blocks of eight
// values each. Load the stored BF16 boundary exactly; no renormalization.
// This group's rows come from the caller tensor, the peer group's from the
// entry gather records of this call: all six records of a thread are
// requested together and only the missing ones are polled again.
__device__ inline void op_input_pack(Args const &a, int t, int tid, uint32_t generation) {
  constexpr int blocks = H / 8 / kConsumers;
  uint32_t w[blocks][4];
  int const g = token_group(a, t);
  if (g == own_group(a)) {
    uint16_t const *row = a.post_attention_norm + size_t(t - group_begin(a, g)) * H;
#pragma unroll
    for (int b = 0; b < blocks; ++b) {
      uint4 const v = load_last_v4(row + (tid + b * kConsumers) * 8);
      w[b][0] = v.x;
      w[b][1] = v.y;
      w[b][2] = v.z;
      w[b][3] = v.w;
    }
  } else {
    // Block q = tid + b * 256 holds columns 8q..8q+7: records c0 = 8q / 6 and
    // c0 + 1, starting at payload word s = (8q % 6) / 2 of record c0.
    uint8_t const *records = gather_record(a, a.rank, generation & 1u, t, 0);
    uint4 r[blocks][2];
    unsigned pending = (1u << (2 * blocks)) - 1u;
    for (int spins = 0; pending; ++spins) {
#pragma unroll
      for (int b = 0; b < blocks; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (pending & (1u << (2 * b + h)))
            r[b][h] = record_load_sys(
                records + size_t(8 * (tid + b * kConsumers) / kGatherValues + h) * 16);
#pragma unroll
      for (int b = 0; b < blocks; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if ((pending & (1u << (2 * b + h))) && r[b][h].w == generation)
            pending &= ~(1u << (2 * b + h));
      if (pending && spins > 2)
        __nanosleep(32);
    }
#pragma unroll
    for (int b = 0; b < blocks; ++b) {
      int const s = (8 * (tid + b * kConsumers)) % kGatherValues / 2;
      uint4 const r0 = r[b][0], r1 = r[b][1];
      w[b][0] = s == 0 ? r0.x : s == 1 ? r0.y : r0.z;
      w[b][1] = s == 0 ? r0.y : s == 1 ? r0.z : r1.x;
      w[b][2] = s == 0 ? r0.z : s == 1 ? r1.x : r1.y;
      w[b][3] = s == 0 ? r1.x : s == 1 ? r1.y : r1.z;
    }
  }
  float value[blocks][8];
#pragma unroll
  for (int b = 0; b < blocks; ++b)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      value[b][2 * q] = m3::from_bits((w[b][q] & 0xffffu) << 16);
      value[b][2 * q + 1] = m3::from_bits(w[b][q] & 0xffff0000u);
    }
#pragma unroll
  for (int b = 0; b < blocks; ++b)
    quantize_input8(a, t, (tid + b * kConsumers) * 8, value[b]);
  // The packed rows are read by later bulk/tensor copies (async proxy).
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    asm volatile("red.release.gpu.global.add.u32 [%0],1;" ::"l"(packed_count(a, generation & 1u))
                 : "memory");
  // Every consumer has read its gather records (read by this pack only):
  // the token's 128 record lines are dead until the parity's next call.
  if (g != own_group(a) && tid < kGatherCols * 16 / 128)
    discard_line(gather_record(a, a.rank, generation & 1u, t, 8 * tid));
}
} // namespace mega_moe_b5_16::kernels
