#pragma once
#include "include/sm100/common/numeric.cuh"
#include "include/sm100/common/sync.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b7_16::kernels {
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
// The pushes leave from the FC2 kernel under the weight stream, as 16-byte
// stores: with the single crossing, a large call's last passes' pushes queue
// on the links behind the stream's end, and its 8 n receives per rank (n:
// the group's tokens) can exceed the combine kernel's shares; the owner's
// 8 + 3 crossings keep those request counts off the links. Smaller calls take
// the single crossing: the combine kernel's receives wait for one link hop,
// with no owner forward after the FC2 kernel ends.
constexpr int kOwnerTokens = 97;
__device__ __forceinline__ bool owner_mode(Args const &a) { return a.tokens >= kOwnerTokens; }
// The first kSpreadPasses FC2 passes push every segment's partial to the
// four ranks of the token's group, as without owners (each of them reduces it
// in the combine kernel), the later passes to the segment's owner. The
// spread passes complete early in the FC2 stream (the lead passes, group
// major), so their extra link crossings leave under the stream, while the
// combine kernel, which runs every reduction only once the FC2 kernel has
// completed, forwards the owned passes' results alone: its link traffic
// shrinks to theirs, and the spread passes' reductions read local records.
constexpr int kSpreadPasses = 3;
__device__ __forceinline__ int spread_passes(Args const &a) {
  return owner_mode(a) ? kSpreadPasses : kFc2Units;
}
__device__ __forceinline__ bool owned_pass(Args const &a, int u) { return u >= spread_passes(a); }
__device__ __forceinline__ int segment_owner(int g, int segment) {
  return g * GROUP_RANKS + (((segment / kFc2Units) + segment) & (GROUP_RANKS - 1));
}

// The b1 kernel's input quantization of eight adjacent values:
// one MXFP8 group per four lanes, one NVFP4 group per two lanes. The packed
// words go to this call's slab of this rank's arena and to the row's staging
// copy in shared memory (the same pieces at row offsets: shared values,
// shared scales, routed values, routed scales), which crosses to the peer.
constexpr int kStageSharedSf = H, kStageRouted = kStageSharedSf + H / 32;
constexpr int kStageRoutedSf = kStageRouted + H / 2;
static_assert(kStageRoutedSf + H / 16 == kPackedRowBytes);
// The block maxima are exchanged once (pairs, then quads: max is exact and
// order-free) and every lane of a block derives the block's scale itself, so
// no scale is broadcast: the same codes and values as one lane's computation.
__device__ inline void quantize_input8(uint8_t *local, uint8_t *stage, int t, int base,
                                       float const (&value)[8]) {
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
  *reinterpret_cast<uint64_t *>(shared_input(local) + size_t(t) * H + base) = shared_bits;
  *reinterpret_cast<uint64_t *>(stage + base) = shared_bits;
  if (!(lane & 3)) {
    shared_input_sf(local)[size_t(t) * (H / 32) + base / 32] = uint8_t(shared_code);
    stage[kStageSharedSf + base / 32] = uint8_t(shared_code);
  }

  uint32_t const routed_code = m3::to_e4m3(fminf(routed_amax * (1.f / 6.f), 448.f));
  float const routed_scale = e4m3_scale(uint8_t(routed_code));
  float routed_inv = fminf(reciprocal(routed_scale), 3.4028234663852886e38f);
  if (!(routed_scale > 0.f))
    routed_inv = 0.f;
  uint32_t routed_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    routed_bits |= uint32_t(pack_fp4(value[2 * j] * routed_inv, value[2 * j + 1] * routed_inv))
                   << (8 * j);
  *reinterpret_cast<uint32_t *>(routed_input(local) + size_t(t) * (H / 2) + base / 2) = routed_bits;
  *reinterpret_cast<uint32_t *>(stage + kStageRouted + base / 2) = routed_bits;
  if (!(lane & 1)) {
    routed_input_sf(local)[size_t(t) * (H / 16) + base / 16] = uint8_t(routed_code);
    stage[kStageRoutedSf + base / 16] = uint8_t(routed_code);
  }
}

// Pack this group's call token rows: all 384 threads of a pack CTA, two
// blocks of eight values each per thread and row. Load the stored BF16
// boundary exactly; no renormalization. Every rank packs only its own group's
// tokens (their rows are local from the call's start) and writes the packed
// rows into its own
// arena and into its peer's: the peer group's tokens arrive packed, as the
// peer quantized them from the exact BF16 rows (the same bits this rank's
// quantization of those rows would give).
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
__device__ __forceinline__ void pack_quantize(uint8_t *local, uint8_t *stage, int t, int tid,
                                              PackRaw const &raw) {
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
    quantize_input8(local, stage, t, (tid + b * kThreads) * 8, value[b]);
}
// The staged packed row of token t to the peer's slab: whole 16-byte pieces
// (piece q of the row's 612), at most two per thread.
__device__ __forceinline__ void pack_cross(uint8_t *peer, uint8_t const *stage, int t, int tid) {
  constexpr int kPieces = kPackedRowBytes / 16;
#pragma unroll
  for (int k = 0; k < (kPieces + kThreads - 1) / kThreads; ++k) {
    int const q = tid + k * kThreads, o = 16 * q;
    if (q < kPieces) {
      uint8_t *const dst =
          o < kStageSharedSf ? shared_input(peer) + size_t(t) * H + o
          : o < kStageRouted ? shared_input_sf(peer) + size_t(t) * (H / 32) + (o - kStageSharedSf)
          : o < kStageRoutedSf
              ? routed_input(peer) + size_t(t) * (H / 2) + (o - kStageRouted)
              : routed_input_sf(peer) + size_t(t) * (H / 16) + (o - kStageRoutedSf);
      *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<uint4 const *>(stage + o);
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
// The pack items item0 + stride r (r < rounds) of this pack CTA, in one
// rolled loop over rows already requested into shared memory (thread 0's
// bulk copies here, one write-once barrier per round). Each round's staged
// row crosses to the peer after one barrier (the staging buffers alternate,
// so the next round's quantization never waits for the crossing reads); the
// rows are published together at the end: every thread fences its packed
// words (the async proxy reads them here, the peer at system scope), one
// barrier, then thread 0 releases the items' flags in this rank's arena and
// takes the CTA's completion ticket (pack_complete publishes to the peer).
// `entry` runs on thread 0 once its row copies are requested (the call's
// entry-time weight prefetch, op_routed.cuh), before its first row has landed;
// `round` on thread 0 at the start of every pack round (the CTA's paced weight
// prefetch, one page per round, while its warps pack).
template <class Entry, class Round>
__device__ inline void op_input_pack(Args const &a, int item0, int stride, int rounds, int tid,
                                     uint32_t generation, Entry const &entry, Round const &round) {
  int const n = group_end(a, own_group(a)) - group_begin(a, own_group(a));
  int count = 0;
  while (count < rounds && item0 + stride * count < n)
    ++count;
  if (count == 0) {
    if (tid == 0) {
      pack_complete(a, generation);
      entry();
    }
    return;
  }
  if (tid == 0) {
#pragma unroll 1
    for (int r = 0; r < count; ++r) {
      uint32_t const full = bar(kBarXFull + r * 8);
      expect_bytes(full, kPackRowBytes);
      bulk_load(dynamic_smem() + kPackRows + r * kPackRowBytes,
                pack_row(a, pack_item_token(a, item0 + stride * r)), kPackRowBytes, full);
    }
    entry();
  }
  uint32_t const parity = generation & 1u;
  uint8_t *const local = packed_slab(arena(a), parity);
  uint8_t *const peer = packed_slab(a.arena[a.rank ^ GROUP_RANKS], parity);
#pragma unroll 1
  for (int r = 0; r < count; ++r) {
    int const t = pack_item_token(a, item0 + stride * r);
    uint8_t *const stage = dynamic_smem() + kPackStage + (r & 1) * kPackedRowBytes;
    if (tid == 0)
      round();
    wait_bar(bar(kBarXFull + r * 8), 0);
    PackRaw cur;
    pack_read(dynamic_smem() + kPackRows + r * kPackRowBytes, tid, cur);
    pack_quantize(local, stage, t, tid, cur);
    pack_sync();
    pack_cross(peer, stage, t, tid);
  }
  // The row buffers of a pack CTA are next written by its early weight pages
  // (async proxy): this thread's reads of them are ordered before those copies.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  // The packed rows are read by later bulk/tensor copies (async proxy) here
  // and by the peer rank: one barrier orders every thread's packed words
  // before thread 0's GPU-scope release, which publishes this CTA's tokens
  // here; its completion ticket then carries them to the call's last packer,
  // whose one system-scope release publishes the whole group to the peer.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  pack_sync();
  if (tid == 0) {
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
} // namespace moe_b7_16::kernels
