#pragma once
#include "include/sm100/common/numeric.cuh"
#include "include/sm100/common/sync.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b33_63::kernels {
// Arena views of the packed inputs, parity double buffered by the call
// generation (layout.hpp, kPackedParity): `base` is a rank's arena.
__device__ __forceinline__ uint8_t *packed_slab(uint8_t *base, uint32_t parity) {
  return base + size_t(parity) * kPackedParity;
}
__device__ __forceinline__ uint8_t *shared_input(uint8_t *slab) { return slab + kSharedInput; }
__device__ __forceinline__ uint8_t *shared_input_sf(uint8_t *slab) {
  return slab + kSharedInputScale;
}
__device__ __forceinline__ uint8_t *routed_input(uint8_t *slab) { return slab + kRoutedInput; }
__device__ __forceinline__ uint8_t *routed_input_sf(uint8_t *slab) {
  return slab + kRoutedInputScale;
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
// owns the segments (t, u) of its group's tokens with (t + u) & 3 == i (every
// FC2 pass u spreads its segments over the group's four ranks), so every
// rank still receives a record of every peer in each call (the parity
// argument of the combine records; a group holds at least eight tokens).
constexpr int kOwnerTokens = 64;
__device__ __forceinline__ bool owner_mode(Args const &a) { return a.tokens >= kOwnerTokens; }
// Owner mode covers FC2 passes kLocalPasses.. only: the segments of the
// first kLocalPasses passes (pushed early in the FC2 stream, when the links
// are otherwise idle) go to all four ranks of the token's group, and every
// one of them reduces them itself: no result forward of those passes is left
// for the combine kernel, whose forwards cross the links after the FC2
// kernel has completed.
constexpr int kLocalPasses = 2;
__device__ __forceinline__ bool owned_segment(Args const &a, int segment) {
  return owner_mode(a) && segment % kFc2Units >= kLocalPasses;
}
__device__ __forceinline__ int segment_owner(int g, int segment) {
  return g * GROUP_RANKS + (((segment / kFc2Units) + segment) & (GROUP_RANKS - 1));
}

// Input quantization of eight adjacent values:
// one MXFP8 group per four lanes, one NVFP4 group per two lanes. The packed
// words go to the row's staging copy in shared memory (the slab's pieces at
// row offsets: shared values, shared scales, routed values, routed scales),
// which pack_cross stores as whole 16-byte pieces into this call's slab of
// this rank's arena and of the peer's.
constexpr int kStageSharedSf = H, kStageRouted = kStageSharedSf + H / 32;
constexpr int kStageRoutedSf = kStageRouted + H / 2;
static_assert(kStageRoutedSf + H / 16 == kPackedRowBytes);
// The block maxima are exchanged once (pairs, then quads: max is exact and
// order-free) and every lane of a block derives the block's scale itself, so
// no scale is broadcast: the same codes and values as one lane's computation.
__device__ inline void quantize_input8(uint8_t *stage, int base, float const (&value)[8]) {
  int lane = int(threadIdx.x) & 31;
  float local_amax = fabsf(value[0]);
#pragma unroll
  for (int j = 1; j < 8; ++j)
    local_amax = fmaxf(local_amax, fabsf(value[j]));

  float const routed_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, 1));
  float const shared_amax = fmaxf(routed_amax, __shfl_xor_sync(0xffffffffu, routed_amax, 2));
  uint32_t const shared_code = m3::ue8m0_up(shared_amax * (1.f / 448.f));
  float const shared_inv = m3::input_inv_scale(uint8_t(shared_code));
  uint64_t shared_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t pair;
    float lo = value[2 * j] * shared_inv, hi = value[2 * j + 1] * shared_inv;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(pair) : "f"(lo), "f"(hi));
    shared_bits |= uint64_t(pair) << (16 * j);
  }
  *reinterpret_cast<uint64_t *>(stage + base) = shared_bits;
  if (!(lane & 3))
    stage[kStageSharedSf + base / 32] = uint8_t(shared_code);

  uint32_t const routed_code = m3::to_e4m3(fminf(routed_amax * (1.f / 6.f), 448.f));
  float const routed_scale = e4m3_scale(uint8_t(routed_code));
  float routed_inv = fminf(reciprocal(routed_scale), 3.4028234663852886e38f);
  if (!(routed_scale > 0.f))
    routed_inv = 0.f;
  // The eight E2M1 codes as one word; the signed-zero rule (a code whose
  // magnitude bits are zero loses its sign bit) applied to the whole word:
  // the same codes as pack_fp4 per pair.
  uint32_t routed_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t pair;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u32.u8 %0, q; }"
        : "=r"(pair)
        : "f"(value[2 * j] * routed_inv), "f"(value[2 * j + 1] * routed_inv));
    routed_bits |= pair << (8 * j);
  }
  uint32_t const magnitude = (routed_bits | (routed_bits >> 1) | (routed_bits >> 2)) & 0x11111111u;
  routed_bits &= 0x77777777u | (magnitude << 3);
  *reinterpret_cast<uint32_t *>(stage + kStageRouted + base / 2) = routed_bits;
  if (!(lane & 1))
    stage[kStageRoutedSf + base / 16] = uint8_t(routed_code);
}

// Pack this group's call token rows: all kThreads threads, two blocks of
// eight values each per thread and row. Load the stored BF16 boundary
// exactly; no renormalization. Every rank packs only its own group's tokens
// (their rows are local from the call's start) and writes the packed rows
// into its own arena and into its peer's: the peer group's tokens arrive
// packed, as the peer quantized them from the exact BF16 rows (the same bits
// this rank's quantization of those rows would give).
struct PackRaw {
  // Block b's eight BF16 values in r[b].
  uint4 r[2];
};
// A pack round runs on all kThreads threads of a pack CTA.
constexpr int kPackBlocks = H / 8 / kThreads;
static_assert(kPackBlocks == 2 && kPackBlocks * kThreads * 8 == H);
__device__ __forceinline__ void pack_sync() { asm volatile("bar.sync 13,384;" ::: "memory"); }
// The call token of pack item i (layout.hpp): this group's tokens in order.
__device__ __forceinline__ int pack_item_token(Args const &a, int i) {
  return group_begin(a, own_group(a)) + i;
}
// Token t's BF16 row in the caller's input.
__device__ __forceinline__ uint16_t const *pack_row(Args const &a, int t) {
  return a.post_attention_norm + size_t(t - group_begin(a, own_group(a))) * H;
}
// The words of a row's shared-memory copy.
__device__ __forceinline__ void pack_read(uint8_t const *row, int tid, PackRaw &raw) {
#pragma unroll
  for (int b = 0; b < kPackBlocks; ++b)
    raw.r[b] = *reinterpret_cast<uint4 const *>(row + (tid + b * kThreads) * 16);
}
__device__ __forceinline__ void pack_quantize(uint8_t *stage, int tid, PackRaw const &raw) {
  float value[kPackBlocks][8];
#pragma unroll
  for (int b = 0; b < kPackBlocks; ++b) {
    uint32_t const w[4] = {raw.r[b].x, raw.r[b].y, raw.r[b].z, raw.r[b].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      value[b][2 * q] = m3::from_bits((w[q] & 0xffffu) << 16);
      value[b][2 * q + 1] = m3::from_bits(w[q] & 0xffff0000u);
    }
  }
#pragma unroll
  for (int b = 0; b < kPackBlocks; ++b)
    quantize_input8(stage, (tid + b * kThreads) * 8, value[b]);
}
// The staged packed row of token t to this rank's slab and the peer's: whole
// 16-byte pieces (piece q of the row's 612), at most two per thread, each
// stored to both (one 16-byte store per arena instead of the quantization's
// 8-, 4- and 1-byte stores).
constexpr int kPackPieces = kPackedRowBytes / 16,
              kPackCrossPieces = (kPackPieces + kThreads - 1) / kThreads;
// A thread's pieces q = tid + k kThreads lie in the same slab region for
// every row: their slab offsets are base + t * stride (row t), the region's
// base and row stride resolved once per call instead of every round.
struct PackCross {
  uint32_t base[kPackCrossPieces], stride[kPackCrossPieces];
};
__device__ __forceinline__ PackCross pack_cross_plan(int tid) {
  PackCross plan;
#pragma unroll
  for (int k = 0; k < kPackCrossPieces; ++k) {
    int const o = 16 * (tid + k * kThreads);
    plan.base[k] = o < kStageSharedSf   ? uint32_t(kSharedInput) + o
                   : o < kStageRouted   ? uint32_t(kSharedInputScale) + (o - kStageSharedSf)
                   : o < kStageRoutedSf ? uint32_t(kRoutedInput) + (o - kStageRouted)
                                        : uint32_t(kRoutedInputScale) + (o - kStageRoutedSf);
    plan.stride[k] = o < kStageSharedSf   ? H
                     : o < kStageRouted   ? H / 32
                     : o < kStageRoutedSf ? H / 2
                                          : H / 16;
  }
  return plan;
}
static_assert(kRoutedInputScale + size_t(kMaxTokens) * (H / 16) < (size_t(1) << 32));
__device__ __forceinline__ void pack_cross(uint8_t *local, uint8_t *peer, uint8_t const *stage,
                                           int t, int tid, PackCross const &plan, bool live) {
#pragma unroll
  for (int k = 0; k < kPackCrossPieces; ++k) {
    int const q = tid + k * kThreads, o = 16 * q;
    if (live && q < kPackPieces) {
      // The piece's offset in a slab (the same in both arenas).
      size_t const off = size_t(plan.base[k]) + size_t(t) * plan.stride[k];
      uint4 const v = *reinterpret_cast<uint4 const *>(stage + o);
      *reinterpret_cast<uint4 *>(local + off) = v;
      *reinterpret_cast<uint4 *>(peer + off) = v;
    }
  }
}
// This CTA's packing is complete (its rows written in both arenas, ordered
// before by a GPU-scope release or nothing to pack): take a completion ticket
// (relaxed; the release precedes it), and the call's last packing CTA
// acquires every other one's (the tickets form one read-modify-write chain)
// and publishes the group's packed rows to the peer rank with one
// system-scope release (a system-scope fence is expensive: one per call).
__device__ __forceinline__ void pack_complete(Args const &a, uint32_t generation) {
  uint32_t *const counter =
      reinterpret_cast<uint32_t *>(arena(a) + kPackCounter + 16 * (generation & 1u));
  uint32_t ticket;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0,[%1],1;"
               : "=r"(ticket)
               : "l"(counter)
               : "memory");
  if (ticket == uint32_t(kPackers - 1)) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    asm volatile("st.relaxed.sys.global.u32 [%0],%1;" ::"l"(
                     a.arena[a.rank ^ GROUP_RANKS] + kPackedFlags + size_t(own_group(a)) * kLine),
                 "r"(generation)
                 : "memory");
  }
}
// The number of pack items item0 + stride r (r < rounds) of this CTA within
// its group.
__device__ __forceinline__ int pack_count(Args const &a, int item0, int stride, int rounds) {
  int const n = group_end(a, own_group(a)) - group_begin(a, own_group(a));
  int count = 0;
  while (count < rounds && item0 + stride * count < n)
    ++count;
  return count;
}
// The row copies of a pack CTA's items (one bulk copy per round, into the
// row buffers kPackRows), requested by thread 0 at the call's entry, right
// after its barrier initialization: they overlap the entry's generation round
// trip and barrier instead of following them. The caller's rows are read once
// per call here (and by the router's chunk loads): evict-first, so they never
// displace the call's normal-priority L2 working set (prefetched weights,
// records).
__device__ inline void pack_request_rows(Args const &a, int item0, int stride, int rounds) {
  int const count = pack_count(a, item0, stride, rounds);
#pragma unroll 1
  for (int r = 0; r < count; ++r) {
    uint32_t const full = bar(kBarXFull + r * 8);
    expect_bytes(full, kPackRowBytes);
    bulk_load_ef(dynamic_smem() + kPackRows + r * kPackRowBytes,
                 pack_row(a, pack_item_token(a, item0 + stride * r)), kPackRowBytes, full);
  }
}
static_assert(kPackRows + (kPackCtaRounds + 1) * kPackRowBytes <= kStage1Scratch,
              "the pack warm-up round reads one row-sized area past the row buffers");
// The pack items item0 + stride r (r < rounds) of this CTA, in one rolled
// loop over rows already requested into shared memory (pack_request_rows:
// thread 0's bulk copies at entry, one write-once barrier per round). Each
// round's staged row crosses to both arenas after one barrier (the staging
// buffers alternate, so the next round's quantization never waits for the
// crossing reads); the rows are published together at the end: every thread
// fences its packed words (the async proxy reads them here, the peer at
// system scope), one barrier, then producer thread 0 releases the items'
// flags in this rank's arena and takes the CTA's completion ticket
// (pack_complete). `before(tid)` runs on every thread ahead of the first
// round (the head-time prefetch of the pack CTAs).
template <class Before>
__device__ inline void op_input_pack(Args const &a, int item0, int stride, int rounds, int tid,
                                     uint32_t generation, Before const &before) {
  int const count = pack_count(a, item0, stride, rounds);
  if (count == 0) {
    if (tid == 0) {
      pack_complete(a, generation);
    }
    before(tid);
    return;
  }
  before(tid);
  uint32_t const parity = generation & 1u;
  uint8_t *const local = packed_slab(arena(a), parity);
  uint8_t *const peer = packed_slab(a.arena[a.rank ^ GROUP_RANKS], parity);
  PackCross const plan = pack_cross_plan(tid);
  // Round -1 runs the round's instructions once with no effect while the
  // rows are still in flight (it waits for no row: a parity wait could not
  // be vacuous, row 0 may have landed already; it quantizes the stale words
  // of the row-sized area past the row buffers, which nothing touches until
  // the pack is done, into stage slot 1 and stores nothing): the loop body
  // is fetched into the SM's instruction cache before the first row lands,
  // instead of cold behind it.
  // The same rolled loop (one copy of the body); the start is opaque to the
  // compiler, so the warm-up iteration is not peeled into a second copy.
  int first_round = -1;
  asm volatile("" : "+r"(first_round));
#pragma unroll 1
  for (int r = first_round; r < count; ++r) {
    bool const live = r >= 0;
    int const rr = live ? r : 0;
    int const t = pack_item_token(a, item0 + stride * rr);
    uint8_t *const stage = dynamic_smem() + kPackStage + (r & 1) * kPackedRowBytes;
    if (live)
      wait_bar(bar(kBarXFull + r * 8), 0);
    PackRaw cur;
    pack_read(dynamic_smem() + kPackRows + (live ? r : kPackCtaRounds) * kPackRowBytes, tid, cur);
    pack_quantize(stage, tid, cur);
    pack_sync();
    pack_cross(local, peer, stage, t, tid, plan, live);
  }
  // No shared-memory proxy fence: in the route kernel nothing writes a pack
  // CTA's row buffers through the async proxy after the pack (no FC1 pages
  // in this kernel), and a proxy fence would hold the publication below until
  // this thread's outstanding stores and loads have completed.
  // The packed rows are read by later bulk/tensor copies (async proxy) here
  // and by the peer rank: one barrier orders every thread's packed words
  // before producer thread 0's GPU-scope release, which publishes this CTA's
  // tokens here; its completion ticket then carries them to the call's last
  // packer, whose one system-scope release publishes the whole group to the
  // peer.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  pack_sync();
  // Published by producer thread 0 (thread kConsumers): consumer thread 0
  // goes on to its first-unit L2 prefetch (route_kernel) without the
  // publication's fences and ticket round trip.
  if (tid == kConsumers) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll 1
    for (int r = 0; r < count; ++r)
      asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(
                       input_flag(a, pack_item_token(a, item0 + stride * r))),
                   "r"(generation)
                   : "memory");
    pack_complete(a, generation);
  }
}
} // namespace moe_b33_63::kernels
