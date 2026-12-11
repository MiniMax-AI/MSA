/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// OPROJ + FINAL. OPROJ item (Wo tile of 128 channels, K half) multiplies its 8 K128 blocks of Wo
// (moved into tensor memory) by the MXFP8 attention output of every token (block-scaled MXF8F6F4);
// the two K splits of a tile (the two CTAs of a cluster) exchange 8-token partial chunks through
// distributed shared memory (st.async), each adds the partner's chunks to its own in split order,
// rounds to BF16 and publishes its chunks' rows of the tile into the multi-token TP4 mailbox
// (generation = this CTA's call count modulo 3, see params.cuh). One FINAL CTA per token sums the
// four ranks in rank order, adds the residual and applies the post-attention RMSNorm.
#pragma once

#include "tc_attn.cuh"

namespace mega_attention_b13_16::MEGA_ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut =
    0; // bf16 [8 queue slots][8 tokens][128 channels]: the reduced chunks (OPROJ)
// FINAL (after the CTA's OPROJ; the CTA's other worker groups may still be in OPROJ): the warp sums
// and the post-norm gammas lie past OPROJ's staging, exchange buffers and pair atoms, over ATTN's P
// images and the Wo scale atoms (read by the issue thread before the first pair's products, which
// every worker group waited for).
constexpr uint32_t kWarpSq = 81920; // f32 [12 warps]
constexpr uint32_t kFinalGamma =
    kWarpSq + 64; // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma + kHidden * 2 <= kScratchBytes, "FINAL's scratch fits");

// OPROJ's Wo scale atoms: after ATTN's scratch (they land while ATTN runs) and after the OPROJ
// operands.
constexpr uint32_t kOWeightScale = attn::kGScratchEnd;
static_assert(kOWeightScale >= kWeightScale, "the Wo scale atoms lie past PROJ's weight scales");
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes,
              "the Wo scale atoms fit the scratch");
static_assert(kWarpSq >= attn::kGPImage, "FINAL's scratch lies past ATTN's V images");
static_assert(kOWeightScale >= kActScale + kOprojBlocks * kSfAtomBytes,
              "the Wo scale atoms follow the O image");

__device__ __forceinline__ uint32_t *mt_epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_mt_epoch_offset) + cta;
}
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token,
                                                   int channel) {
  return p.tp_mt_payload_offset +
         (uint64_t((stage * kWorld + rank) * mailbox::kMtTokens + token) * kHidden + channel) * 2u;
}
__device__ __forceinline__ bool incomplete(uint32_t w) {
  return (w & 0xffffu) == mailbox::kEmpty || (w >> 16) == mailbox::kEmpty;
}
// A reduced value as BF16 with -0 mapped to +0: 0x8000 is the mailbox's empty sentinel.
__device__ __forceinline__ __nv_bfloat16 bf16_publishable(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return __bfloat16_as_ushort(b) == mailbox::kEmpty ? __ushort_as_bfloat16(0) : b;
}
// 16 bytes (8 BF16 channels) to every rank's copy of a multicast address (the LSU path: each thread
// stores its own pieces, no copy-engine queue).
__device__ __forceinline__ void multimem_st_128(uint64_t address, const uint4 &v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(address),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
// 16 bytes to one rank's copy through its unicast mapping (local or peer address; relaxed at system
// scope as the multicast store: the mailbox's sentinel protocol needs no flag, FINAL polls the data
// itself).
__device__ __forceinline__ void st_relaxed_sys_128(const uint8_t *address, const uint4 &v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(address), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 ld_volatile_128(uint64_t address) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(address)
               : "memory");
  return v;
}

// Tensor memory of the Wo item (after the CTA's ATTN): scale columns and the accumulator as PROJ's,
// then the item's 8 Wo blocks as A operands (block b at kTmemOprojWo + 32 b).
constexpr uint32_t kTmemOprojWo = 256;
static_assert(kTmemOprojWo >= kTmemProjAcc + kTmemProjTile &&
                  kTmemOprojWo + kOprojBlocks * 32 <= kTmemCols,
              "the Wo blocks fit tensor memory");
// The O image of the item's 8 K blocks in the ring's region (free once the issue thread copied the
// Wo blocks to tensor memory): [request b][block j][8 tokens][128 B] (128B swizzle), one TMA box of
// 8 tokens x 8 K128 blocks (8 KB) per request, loaded as soon as the request's rows are merged (its
// OReady counter), so the image streams in while the other rows still merge. Block j of request b
// starts at b kOReqBytes + 1024 j (one 128B-swizzle atom per block), consecutive 8-token groups
// kOReqBytes apart.
constexpr uint32_t kOReqBytes = uint32_t(kRows) * 128u * uint32_t(kOprojBlocks); // 8192
static_assert(kOBoxBlocks == kOprojBlocks && uint32_t(kBatch) * kOReqBytes <= kRingBytes,
              "the O image fits the ring's region");

// OPROJ per request pair (requests 2 q, 2 q + 1 = tokens 16 q .. 16 q + 15; the last pair of an odd
// B one request), in the order the pairs' rows finish merging: the producer loads a ready pair's O
// image boxes and its B-scale atoms into queue slot n (the n-th ready pair: o_pair_id[n],
// pair_full[n]), the issue thread multiplies the pair's 16 tokens by the Wo tile (N = 16, A from
// tensor memory) into accumulator columns 16 q .. 16 q + 15 (pair_mma[n]), and the workers exchange
// / publish the pair's chunks at once, so the TP4 mailbox traffic starts with the first merged
// pairs instead of after the last row.
constexpr int kPairs = kReqPairs;
static_assert(kPairs <= 8, "at most 8 request pairs");
constexpr uint32_t kOPairAtoms =
    49152; // scratch: [slot][8 blocks][512 B] B-scale atoms of the queued pairs
constexpr uint32_t kOPairAtomBytes = uint32_t(kOprojBlocks) * kSfAtomBytes; // 4 KB per slot
static_assert(
    kOPairAtoms >= kOut + 8u * 8u * kTileM * 2u && kOPairAtoms >= attn::kRowPart + 16384 &&
        kOPairAtoms + kPairs * kOPairAtomBytes <= kOWeightScale &&
        kOPairAtoms + 8u * kOPairAtomBytes <= kWarpSq,
    "the pair atoms lie after the publish staging and the merge state, before the Wo scale atoms");
// An issue thread that finds at least kBatchMinPairs pairs queued once it may start (its own row
// merged late: the others were ready first) waits for the rest and multiplies every pair in one N =
// kTokens chain instead of one chain per pair (the same products, accumulation order and
// accumulator columns: token t at kTmemProjAcc + t). The issue thread publishes its choice
// (o_batched, then o_decided); for a batched issue the producer copies the item's full-token
// B-scale atoms (the merges' o_sf_out) into queue slot 0's pair-atom bytes (unused by a batched
// issue) once slot 0's own copies landed, so no copy is issued that is not waited for.
// The 14..16-request instances may batch (N = kTokens = 112 .. 128: the projection's own N, a
// multiple of 8); 13 requests keep one chain per pair.
constexpr bool kBatchedIssue = kBatch != 13;
constexpr int kBatchMinPairs = kPairs - 2;
constexpr uint32_t kTmemPairSfb1 =
    192; // the second B-scale column set (split columns 12..13, free after the merge)
constexpr uint32_t kTmemPairSfb2 =
    224; // the third B-scale column set (split columns 14..15, free after the merge)
static_assert(kTmemPairSfb2 >= kTmemPairSfb1 + 4 * kOprojBlocks &&
                  kTmemPairSfb2 + 4 * kOprojBlocks <= kTmemOprojWo,
              "the third B-scale set lies between the second and the Wo blocks");
static_assert(kTmemPairSfb1 >= kTmemProjAcc + kTmemProjTile &&
                  kTmemPairSfb1 + 4 * kOprojBlocks <= kTmemOprojWo,
              "the second B-scale set lies between the accumulator and the Wo blocks");
__device__ __forceinline__ uint32_t pair_requests(int q) {
  return 2 * q + 1 < kBatch ? 3u << (2 * q) : 1u << (2 * q);
}

// The item's Wo blocks (TMA boxes of two K128 blocks) and their scale atoms into L2 (no
// shared-memory destination).
__device__ __forceinline__ void prefetch_wo(const Params &p, const ProjItem &it) {
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot)
    tma_prefetch_3d(&p.tm_wo, 0, it.head * kTileM, it.block0 + b);
  prefetch_l2(p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes,
              uint32_t(it.blocks) * kSfAtomBytes);
}

// The producer lane: the item's Wo blocks (ring items from item0, terminal: the issue thread copies
// them to tensor memory) and their scale atoms; then, once the copies have read the ring
// (wo_moved), every request pair as soon as its requests' OReady counters complete (each sweep
// loads every pending counter at once).
template <bool kDiag>
__device__ __forceinline__ void
produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t scratch_u32,
              const ProjItem &it, uint32_t item0, uint32_t sfa_full, uint32_t pair_full,
              int *pair_id, uint32_t wo_moved, uint32_t batch_full, uint32_t decided,
              const int *batched, uint64_t epoch) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot) {
    const uint32_t item = item0 + uint32_t(b / kBlocksPerSlot);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_wo, 0, it.head * kTileM, it.block0 + b, ring.full_bar(item), policy);
  }
  // The Wo scale atoms (weights) at once: their scratch region (after ATTN's) is free.
  mbar_arrive_expect_tx(sfa_full, sf_bytes);
  bulk_g2s(scratch_u32 + kOWeightScale,
           p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes, sf_bytes, sfa_full,
           policy);
  const uint64_t keep = l2_evict_last(); // every Wo tile reads the same output blocks
  mbar_wait<kDiag>(p, dl, 0x321u, wo_moved, 0u);
  const uint64_t target = uint64_t(kRows) * epoch;
  // request b: + b * kLine / 8 words; odd tiles poll the second copy (kCntOReadyReq1)
  const uint64_t *ready =
      Counter::at(p.arena, (it.head & 1) ? arena::kCntOReadyReq1 : arena::kCntOReadyReq0).word;
  uint32_t seen = 0u, pairs_left = (1u << kPairs) - 1u;
  int slot = 0;
  while (pairs_left) {
    uint32_t want = 0u;
#pragma unroll
    for (int q = 0; q < kPairs; ++q)
      if ((pairs_left >> q) & 1u)
        want |= pair_requests(q);
    want &= ~seen;
    uint64_t v[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      v[b] = (want >> b) & 1u ? ld_relaxed_u64(ready + size_t(b) * (arena::kLine / 8)) : 0ull;
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      if (((want >> b) & 1u) && v[b] >= target)
        seen |= 1u << b;
    uint32_t done = 0u;
#pragma unroll
    for (int q = 0; q < kPairs; ++q)
      if (((pairs_left >> q) & 1u) && (seen & pair_requests(q)) == pair_requests(q))
        done |= 1u << q;
    if (done) {
      fence_acquire_gpu();
      fence_proxy_async_global();
#pragma unroll 1
      for (uint32_t m = done; m; m &= m - 1u) {
        const int q = __ffs(int(m)) - 1, nreq = 2 * q + 1 < kBatch ? 2 : 1;
        const uint32_t bar = pair_full + 8u * uint32_t(slot);
        pair_id[slot] = q; // read by the issue thread and the workers after the slot's barrier
        mbar_arrive_expect_tx(bar, uint32_t(nreq) * kOReqBytes + kOPairAtomBytes);
        for (int r = 0; r < nreq; ++r) {
          const int b = 2 * q + r;
          tma_load_3d(ring.base + uint32_t(b) * kOReqBytes, &p.tm_o, 0, kRows * b, it.block0, bar,
                      keep);
        }
        bulk_g2s(scratch_u32 + kOPairAtoms + uint32_t(slot) * kOPairAtomBytes,
                 p.arena + arena::kOPairSf +
                     (size_t(q) * kHeads + size_t(it.block0)) * kSfAtomBytes,
                 kOPairAtomBytes, bar, keep);
        ++slot;
      }
      pairs_left &= ~done;
    } else {
      dl.check(p, 0x320u, uint64_t(pairs_left), target);
    }
  }
  // Every request's rows are merged (acquired above, proxy-fenced). The issue thread's choice (it
  // decided once the merge and the Wo scale atoms were ready, waiting for nothing of this lane's
  // later work), then a batched issue's atoms.
  if constexpr (kBatchedIssue) {
    mbar_wait<kDiag>(p, dl, 0x322u, decided, 0u);
    if (*reinterpret_cast<const volatile int *>(batched) != 0) {
      mbar_wait<kDiag>(p, dl, 0x323u, pair_full,
                       0u); // slot 0's own atoms landed before they are overwritten
      mbar_arrive_expect_tx(batch_full, uint32_t(kOprojBlocks) * kSfAtomBytes);
      bulk_g2s(scratch_u32 + kOPairAtoms, p.o_sf_out + size_t(it.block0) * kSfAtomBytes,
               uint32_t(kOprojBlocks) * kSfAtomBytes, batch_full, keep);
    }
  }
}

// The issue thread, once every ATTN product of the CTA is complete (its group columns of tensor
// memory are free): the item's 8 Wo blocks from the ring (items item0 .. item0 + 3, terminal) into
// tensor memory as A operands (lane = weight row, column c = K bytes 4c .. 4c + 3 of the block,
// block b at kTmemOprojWo + 32 b), 4 x 32 bytes per block row by tcgen05.cp from the SW128 images;
// wo_moved once the copies completed.
template <bool kDiag>
__device__ __forceinline__ void copy_wo_tmem(const Params &p, const Deadline<kDiag> &dl,
                                             const Ring &ring, uint32_t tmem, uint32_t item0,
                                             uint32_t wo_moved) {
#pragma unroll 1
  for (int s = 0; s < kOprojBlocks / kBlocksPerSlot; ++s) {
    const uint32_t item = item0 + uint32_t(s);
    mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kBlocksPerSlot; ++j) {
      const int b = s * kBlocksPerSlot + j;
      const uint64_t a = sw128_desc(ring.slot(item) + uint32_t(j) * kBlockBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        tc_copy_128x256b(tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), a + 2 * k);
    }
  }
  tc_commit(wo_moved);
}

// The issue thread after the Wo copies: once the CTA's merge has read the split columns
// (merge_done), the Wo scale atoms into tensor memory, then per queue slot n (in order) the pair's
// B-scale atoms into the slot's column set (three sets rotate; a set is rewritten once the products
// of slot n - 3 completed) and its 8 x 4 block-scaled K32 products (N = 16, one FP32 accumulation
// chain per pair in K-block order), committed to pair_mma[n].
template <bool kDiag>
__device__ __forceinline__ void
issue_oproj_pairs(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
                  uint32_t ring_base, uint32_t sfa_full, uint32_t merge_done, uint32_t pair_full,
                  uint32_t pair_mma, const int *pair_id, uint32_t batch_full, uint32_t decided,
                  int *batched, bool cp4_call) {
  const uint32_t sfa = tmem + kTmemProjSfa;
  mbar_wait<kDiag>(p, dl, 0x715u, merge_done, 0u);
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kOWeightScale + uint32_t(b) * kSfAtomBytes);
  // The pairs queued so far (the producer fills the slots in order). Most of them queued already:
  // this CTA's own row merged late; the remaining ones follow shortly (every row's merge precedes
  // its OReady, none waits for this CTA's OPROJ), so every pair is multiplied in one chain (N =
  // kTokens over the whole O image in the ring's region, B scales from the full-token atoms)
  // instead of one 32-product chain per pair, every slot's pair_mma committed after it.
  int queued = 0;
  bool batch = false;
  if constexpr (kBatchedIssue) {
    while (queued < kPairs && mbar_test(pair_full + 8u * uint32_t(queued), 0u))
      ++queued;
    // A call with CP4 requests (CP4: the context-parallel indexer mode, cp4.cuh) batches only when
    // every pair is queued: a CP4 request's pair merges last (its TopK waits for the candidate
    // exchange), and a batched issue would hold every queued pair's chunks until then.
    batch = queued >= (cp4_call ? kPairs : kBatchMinPairs);
    *reinterpret_cast<volatile int *>(batched) = batch ? 1 : 0;
    mbar_arrive(decided);
  }
  if (kBatchedIssue && batch) {
    for (int n = queued; n < kPairs; ++n)
      mbar_wait<kDiag>(p, dl, 0x716u, pair_full + 8u * uint32_t(n), 0u);
    mbar_wait<kDiag>(p, dl, 0x714u, batch_full, 0u);
    tc_fence_after();
    const uint32_t sfb = tmem + kTmemProjSfb;
    for (int b = 0; b < kOprojBlocks; ++b)
      tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kOPairAtoms + uint32_t(b) * kSfAtomBytes);
    const uint32_t d = tmem + kTmemProjAcc;
#pragma unroll 1
    for (int b = 0; b < kOprojBlocks; ++b) {
      const uint64_t x = sw128_desc_sbo(ring_base + uint32_t(b) * 1024u, kOReqBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<kTokens>(d, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k),
                             x + 2 * k, sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b),
                             (b | k) != 0, uint32_t(k));
    }
    for (int n = 0; n < kPairs; ++n)
      tc_commit(pair_mma + 8u * uint32_t(n));
    return;
  }
#pragma unroll 1
  for (int n = 0; n < kPairs; ++n) {
    mbar_wait<kDiag>(p, dl, 0x716u, pair_full + 8u * uint32_t(n), 0u);
    if (n >= 3)
      mbar_wait<kDiag>(p, dl, 0x717u, pair_mma + 8u * uint32_t(n - 3), 0u);
    tc_fence_after();
    const int q = *reinterpret_cast<const volatile int *>(pair_id + n);
    const uint32_t sfb =
        tmem + (n % 3 == 0 ? kTmemProjSfb : (n % 3 == 1 ? kTmemPairSfb1 : kTmemPairSfb2));
    const uint32_t atoms = scratch_u32 + kOPairAtoms + uint32_t(n) * kOPairAtomBytes;
    for (int b = 0; b < kOprojBlocks; ++b)
      tc_copy_sf(sfb + 4u * uint32_t(b), atoms + uint32_t(b) * kSfAtomBytes);
    const uint32_t d = tmem + kTmemProjAcc + 16u * uint32_t(q);
    // The pair's 32 products fully unrolled from one B descriptor (block b, step k: + 64 b + 2 k in
    // 16-byte units; the image's blocks are 1024 B apart and never cross the descriptor's 18-bit
    // address field within the ring's region).
    const uint64_t x0 = sw128_desc_sbo(ring_base + uint32_t(2 * q) * kOReqBytes, kOReqBytes);
#pragma unroll
    for (int b = 0; b < kOprojBlocks; ++b) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<16>(d, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k),
                        x0 + uint64_t(64 * b + 2 * k), sfa + 4u * uint32_t(b),
                        sfb + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
    }
    tc_commit(pair_mma + 8u * uint32_t(n));
  }
}

// The workers: worker group g takes the queue slots g, g + 4, .. (at most two: kPairs <= 8). Split
// s reduces and publishes chunk 2 q + s of the slot's pair q (tokens 16 q + 8 s .. + 7; the single
// chunk of an odd B's last pair is split 0's) and hands the other chunk of its accumulator to the
// partner split. The two K splits of a tile are the two CTAs of one cluster (consecutive CTAs of
// the OPROJ set: cluster rank = split): the hand-over is a distributed shared memory transfer into
// the partner's exchange buffer of pair q ([2 halves][128 channels][4 FP32], st.async with
// complete_tx on the partner's x_full[q], which expects the pair's 4096 bytes from the kernel's
// entry), so a chunk crosses in one SM-to-SM hop instead of a store to L2 and the partner's polls.
// A CTA's exchange buffers overlay the ATTN images of its scratch: the partner writes them only
// after this CTA's arrival on the partner's x_ready (at this function's entry, once every worker
// left ATTN and the merge). Thread = channel (warp quadrant). The four warps of a group stage their
// 32 channels of a chunk, meet on the group's named barrier (bar.sync) and publish a quarter of the
// chunk's stores each (p2p: one rank's copy per warp; multicast: two tokens per warp).
// Progress argument (every wait a worker warp reaches, and its producer):
// - pair_full[n]: this CTA's producer lane (TMA of the pair's O image); it waits only for the issue
// thread's Wo copies
//   (wo_moved), the requests' OReady counters (released by the row CTAs at the end of their merges,
//   which precede every CTA's OPROJ) and its own copies; never for a worker warp.
// - pair_mma[n]: this CTA's issue thread; it waits only for merge_done (arrived inside this CTA's
// merge, before the
//   workers enter OPROJ), the producer's barriers and the tensor cores' completion of its own
//   earlier products.
// - x_ready (before a hand-over): the partner's arrival at its entry to this function, which
// follows only its own
//   ATTN / merge / OReady release (never this CTA's OPROJ).
// - x_full[q] (the partner's chunk of pair q): written by the partner's warps of the group holding
// q when they hand
//   over that slot, which they do after waiting only for their own CTA's pair_full / pair_mma and
//   x_ready (above): at the slot's start, or for a group's second slot during its first slot's wait
//   once complete, else right after it.
// - the group's bar.sync: its four warps, each arriving once it handed over its own channels of the
// slot (before any
//   barrier) and passed x_full (the partner's hand-overs, which precede the partner's barriers), so
//   they always arrive.
// Hence no wait's producer waits (even transitively) on the waiter, whatever order the two CTAs of
// a tile queue the pairs in. The partner's chunk is added in split order (split 0 + split 1),
// rounded to BF16, staged [slot][token][128 channels] and published by the group's four warps
// (unicast stores to every rank's copy, or one multicast store per lane; see below). Both CTAs
// receive every chunk sent to them before they leave this function, so neither exits while its
// partner may still access its shared memory.
constexpr int kChunks = kTokens / 8; // 13 .. 16
constexpr uint32_t kXBuf = 16384; // scratch: [pair][2 halves][128 channels][16 B] exchange buffers
constexpr uint32_t kXBufPair = 2u * kTileM * 16u; // 4096 bytes per pair
static_assert(kXBuf >= kOut + 8u * 8u * kTileM * 2u && kXBuf + 8u * kXBufPair <= kOPairAtoms,
              "the exchange buffers lie after the publish staging and before the pair atoms");
static_assert(kXBuf >= attn::kRowPart + kTopK * attn::kRowPartSlot * 4,
              "the exchange buffers lie after the merge state");
__device__ __forceinline__ uint32_t peer_smem(uint32_t local) {
  uint32_t r;
  asm volatile("{\n\t.reg .u32 rk;\n\tmov.u32 rk, %%cluster_ctarank;\n\txor.b32 rk, rk, 1;\n\t"
               "mapa.shared::cluster.u32 %0, %1, rk;\n\t}"
               : "=r"(r)
               : "r"(local));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t w0, uint32_t w1, uint32_t w2,
                                            uint32_t w3, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, "
               "%4}, [%5];" ::"r"(remote),
               "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(remote_bar)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar)
               : "memory");
}
__device__ __forceinline__ bool mbar_test_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 "
               "P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
// As mbar_try_cluster, with a suspend-time hint (ns) instead of the system-dependent time limit.
__device__ __forceinline__ bool mbar_try_cluster_for(uint32_t bar, uint32_t parity, uint32_t ns) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
               "P1, [%1], %2, %3;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity), "r"(ns)
               : "memory");
  return ok != 0;
}
__device__ __forceinline__ bool mbar_try_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
               "P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
template <bool kDiag>
__device__ __forceinline__ void
reduce_publish_pairs(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem,
                     const ProjItem &it, int stage, uint32_t x_full, uint32_t x_ready,
                     uint32_t pair_full, uint32_t pair_mma, const int *pair_id, int warp, int lane,
                     uint32_t p2p_req) {
  static_assert(kOprojSplits == 2, "two K splits");
  static_assert(kPairs <= 2 * kGroups && kPairs >= kGroups,
                "one or two queue slots per worker group");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const int split = it.split, other = 1 - split;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
  const uint32_t xbuf = smem_u32(scratch + kXBuf);
  const int nslots = group + kGroups < kPairs ? 2 : 1;
  // The partner CTA has started (cluster barrier: every thread arrived at the kernel's entry), then
  // this CTA's exchange buffers are free (every worker left ATTN and the merge: the caller's worker
  // barriers): the partner may write them.
  asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
  if (warp == 0 && lane == 0)
    mbar_arrive_remote(peer_smem(x_ready));
  // The partner's chunk of slot n's pair into its exchange buffer (nothing for split 0 of a
  // single-chunk pair). The caller waited for the slot's barriers. Warp-collective (tensor-memory
  // load).
  auto hand_over = [&](int n) {
    const int q = *reinterpret_cast<const volatile int *>(pair_id + n);
    const int nch = 2 * q + 1 < kChunks ? 2 : 1;
    if (other < nch) {
      const int c = 2 * q + other;
      uint32_t w[8];
      tmem_ld8(col + uint32_t(8 * c), w);
      while (!mbar_try_cluster(x_ready, 0u))
        dl.check(p, 0x332u, uint64_t(q), 0u); // the partner's buffers are free
      const uint32_t dst = peer_smem(xbuf + uint32_t(q) * kXBufPair + uint32_t(channel) * 16u);
      const uint32_t bar = peer_smem(x_full + 8u * uint32_t(q));
      st_async_v4(dst, w[0], w[1], w[2], w[3], bar);
      st_async_v4(dst + uint32_t(kTileM) * 16u, w[4], w[5], w[6], w[7], bar);
    }
  };
  bool second_handed =
      false; // slot group + kGroups's chunk handed over (while waiting for the first slot)
#pragma unroll 1
  for (int idx = 0; idx < nslots; ++idx) {
    const int n = group + kGroups * idx;
    mbar_wait<kDiag>(p, dl, 0x718u, pair_full + 8u * uint32_t(n),
                     0u); // the slot's pair id is visible
    mbar_wait<kDiag>(p, dl, 0x719u, pair_mma + 8u * uint32_t(n), 0u);
    tc_fence_after();
    if (idx == 0 || !second_handed)
      hand_over(n);
    const int q = *reinterpret_cast<const volatile int *>(pair_id + n);
    const int nch = 2 * q + 1 < kChunks ? 2 : 1;
    if (split >= nch)
      continue; // split 1 of a single-chunk pair: nothing to reduce (group-uniform)
    const int c = 2 * q + split;
    uint32_t v[8];
    tmem_ld8(col + uint32_t(8 * c), v);
    // The partner's chunk c: wait for its 4096 bytes. While waiting on the first slot, the group
    // hands its second slot's chunk over as soon as that slot's products are complete (warp-uniform
    // barrier tests: the four warps may decide at different polls, each writes its own channels
    // once).
    const uint32_t xq = x_full + 8u * uint32_t(q);
    while (true) {
      if (__shfl_sync(0xffffffffu, int(mbar_test_cluster(xq, 0u)), 0) != 0)
        break;
      if (idx == 0 && nslots > 1 && !second_handed) {
        const uint32_t n2 = uint32_t(group + kGroups);
        // Lane 0's view for the whole warp (hand_over's tensor-memory load is warp-collective);
        // single-use barriers (phase 0 per call): a completed phase stays completed.
        const bool ready = __shfl_sync(0xffffffffu,
                                       int(mbar_test(pair_full + 8u * n2, 0u) &&
                                           mbar_test(pair_mma + 8u * n2, 0u)),
                                       0) != 0;
        if (ready) {
          tc_fence_after();
          hand_over(int(n2));
          second_handed = true;
          continue;
        }
      }
      dl.check(p, 0x331u, uint64_t(q), 0u);
      (void)mbar_try_cluster_for(xq, 0u, 200u); // sleeps until the chunk lands, at most ~200 ns
    }
    // Every lane observed the phase (lane 0's test above, then each lane's own acquire).
    while (!mbar_try_cluster(xq, 0u)) {
    }
    const uint4 r0 = lds_128(xbuf + uint32_t(q) * kXBufPair + uint32_t(channel) * 16u);
    const uint4 r1 = lds_128(xbuf + uint32_t(q) * kXBufPair + uint32_t(kTileM + channel) * 16u);
    const uint32_t theirs_w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __uint_as_float(v[i]), theirs = __uint_as_float(theirs_w[i]);
      out[(8 * n + i) * kTileM + channel] =
          bf16_publishable(split == 0 ? __fadd_rn(a, theirs) : __fadd_rn(theirs, a));
    }
    // The chunk's 8 tokens to every rank's copy of their mailbox rows, after the group's named
    // barrier (ID 7 + g for the first slot, 12 + g for the second: each used once per call here;
    // all their other uses complete with balanced arrivals before OPROJ). 16-byte piece i: channels
    // 8 (i % 16) .. + 7 of token 8 c + i / 16, so a warp's store of 32 consecutive pieces covers
    // two tokens' 256 contiguous bytes each; the warps' pieces are given per path below.
    const int named = (idx == 0 ? 7 : 12) + group;
    // p2p_req: the requests whose pairs publish through the unicast mappings (every request of a
    // call without CP4 requests; in a call with CP4 requests only the CP4 requests' pairs, which
    // merge last). Uniform over the group (one pair per slot).
    const bool p2p = (p2p_req & pair_requests(q)) != 0u;
    if (p2p) {
      // p2p: every rank's copy is written through its unicast mapping, the three peers' copies
      // crossing NVLink once each and the own copy staying local, instead of one multicast store
      // whose copies all leave the switch (the mailbox drain bounds the call's tail). The same
      // bytes at the same offsets: FINAL's polls and re-poison are unchanged. The head-sharded
      // pairs of a call with CP4 requests keep the multicast store (three times less egress while
      // that call's candidate exchanges cross NVLink); its CP4 pairs merge last, alone on the
      // links. The four warps of the group write the four copies in parallel: each waits for the
      // staged chunk (every warp of the CTA passed this pair's x_full and handed over its own
      // channels before, so the barrier waits for no hand-over), then warp w writes rank (rank + 1
      // + w) % 4's copy (warp 3: the own copy), lane l the 16-byte pieces l, l + 32, l + 64, l
      // + 96.
      asm volatile("bar.sync %0, %1;" ::"r"(named), "n"(kGroupWarps * 32) : "memory");
      const uint8_t *const copy = p.tp_peer[(p.tp_rank + 1 + quad) & (kWorld - 1)];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = lane + 32 * k, t = 8 * c + (i >> 4), ch = 8 * (i & 15);
        const uint4 val = *reinterpret_cast<const uint4 *>(out + (8 * n + (i >> 4)) * kTileM + ch);
        st_relaxed_sys_128(copy + mailbox_offset(p, stage, p.tp_rank, t, it.head * kTileM + ch),
                           val);
      }
    } else {
      // Multicast (the head-sharded pairs of a call with CP4 requests, or a context without peer
      // mappings): the four warps of the group store the chunk's pieces in parallel after the
      // group's named barrier (warp w: pieces 32 w + lane, i.e. tokens 8 c + 2 w, 8 c + 2 w + 1),
      // one multicast store per lane (the same wait argument as the p2p path's: every warp handed
      // its channels over and passed x_full before it).
      asm volatile("bar.sync %0, %1;" ::"r"(named), "n"(kGroupWarps * 32) : "memory");
      const int i = lane + 32 * quad, t = 8 * c + (i >> 4), ch = 8 * (i & 15);
      const uint4 val = *reinterpret_cast<const uint4 *>(out + (8 * n + (i >> 4)) * kTileM + ch);
      multimem_st_128(reinterpret_cast<uint64_t>(p.tp_multicast) +
                          mailbox_offset(p, stage, p.tp_rank, t, it.head * kTileM + ch),
                      val);
    }
  }
}

// ---- FINAL (kFinalThreads worker threads, one token) ----------------------------------------
// Twelve warps (two vectors of 8 channels per thread and rank), named barrier 11.
constexpr int kFinalWarps = 12;
constexpr int kFinalThreads = kFinalWarps * 32;
static_assert(kHidden / 8 % kFinalThreads == 0 && kFinalThreads <= kWorkerThreads &&
                  kFinalWarps * 4 <= 64,
              "FINAL's vectors split evenly; its warp sums fit before the gammas");
__device__ __forceinline__ void final_sync() {
  asm volatile("bar.sync 11, %0;" ::"n"(kFinalThreads) : "memory");
}
template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl,
                                            uint8_t *scratch, int token, int stage, int tid,
                                            int warp, int lane, uint32_t cp4mask, uint64_t epoch) {
  float *warp_sq = reinterpret_cast<float *>(scratch + kWarpSq);
  constexpr int kVec = kHidden / 8;          // 768 vectors per token
  constexpr int kPer = kVec / kFinalThreads; // 2
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  // Inputs first (they do not depend on any rank). Four lanes per warp poll with a back-off (the
  // FINAL CTAs wait through OPROJ; full-rate polls by every lane would compete with its streams),
  // then every lane loads its 2 x 4 vectors at once. The gammas go to shared memory by asynchronous
  // copies (no registers held across the polls).
  uint4 res[kPer], peer[kPer][kWorld];
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGamma);
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    res[i] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
    cp_async_16(gamma_smem + uint32_t(channel) * 2u, p.post_norm + channel);
  }
  cp_async_commit();
  // A token of a request pair with a CP4 request: the pair's chunks follow the CP4 request's merges
  // (the call's last), so once its rows merged (its OReady counter: every rank's chunks of the pair
  // follow that rank's own count) every lane polls its vectors directly below, one L2 round trip
  // after the chunks land instead of the poll gate's two, and only for the few microseconds of the
  // pair's OPROJ on the pair's tokens.
  const uint32_t pair_cp4 = cp4mask & pair_requests(token / kRows / 2);
  if (pair_cp4 != 0u) {
    if (tid == 0)
      for (uint32_t m = pair_cp4; m; m &= m - 1u) {
        const int rb = __ffs(int(m)) - 1;
        Counter::at(p.arena, arena::kCntOReadyReq0 + rb)
            .spin<kDiag>(p, dl, 0x6c0u + uint32_t(rb), uint64_t(kRows) * epoch);
      }
    final_sync();
  }
  // Gate: lane 4 q + r (q < 4) polls rank r's piece of the warp's tile chunk q with a back-off: the
  // warp's vectors come from four tile chunks of the token (the first vectors' tiles 2 w, 2 w + 1,
  // the second vectors' 2 w + 24, 2 w + 25), each published by one store round of one CTA per rank;
  // the full loads below then rarely re-poll (a few lanes polling instead of every lane's pending
  // vectors keeps the mailbox L2 traffic low while the ranks still publish).
  if (pair_cp4 == 0u && lane < 4 * kWorld) {
    const int q = lane >> 2, r = lane & 3;
    const int vec = 32 * warp + 16 * (q & 1) + kFinalThreads * (q >> 1); // the chunk's first vector
    while (true) {
      const uint4 v = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, vec * 8));
      if (!(incomplete(v.x) || incomplete(v.y) || incomplete(v.z) || incomplete(v.w)))
        break;
      dl.check(p, 0x600u + token, uint64_t(q), uint64_t(stage));
    }
  }
  __syncwarp();
  uint32_t pending = (1u << (kPer * kWorld)) - 1u;
  while (pending) {
#pragma unroll
    for (int i = 0; i < kPer; ++i)
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (pending & (1u << (i * kWorld + r)))
          peer[i][r] = ld_volatile_128(
              unicast + mailbox_offset(p, stage, r, token, (tid + i * kFinalThreads) * 8));
#pragma unroll
    for (int i = 0; i < kPer; ++i)
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint4 v = peer[i][r];
        if (!(incomplete(v.x) || incomplete(v.y) || incomplete(v.z) || incomplete(v.w)))
          pending &= ~(1u << (i * kWorld + r));
      }
    if (pending) {
      dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
    }
  }
  // Clear only the local copies (the data is in registers); three generations separate this reuse
  // from a peer's next publish into the same generation. Plain (weak) stores: the next publish into
  // these words follows this kernel's completion (three calls later, after every rank's FINAL of
  // the calls in between), which orders them; no system-scope strength is needed, and the token's
  // 48 KB drain like ordinary output stores. With an L2 evict_last hint, so the re-poisoned lines
  // (rewritten by the peers' publishes three calls later) stay in L2 behind the streamed weights
  // and KI pages instead of being written back to HBM in between.
  uint64_t repoison_policy = l2_evict_last();
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%1,%1,%1}, %2;" ::"l"(
                       unicast + mailbox_offset(p, stage, r, token, channel)),
                   "r"(kEmptyPair), "l"(repoison_policy)
                   : "memory");
    }
  }
  float x[kPer][8];
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    const uint32_t rw[4] = {res[i].x, res[i].y, res[i].z, res[i].w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 sum = make_float2(0.f, 0.f); // (lo, hi) channels of word j, ranks in order
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint32_t w = j == 0   ? peer[i][r].x
                           : j == 1 ? peer[i][r].y
                           : j == 2 ? peer[i][r].z
                                    : peer[i][r].w;
        sum = add2_rn(sum, make_float2(bf16_lo(w), bf16_hi(w)));
      }
      const float2 with_res = add2_rn(sum, make_float2(bf16_lo(rw[j]), bf16_hi(rw[j])));
      const __nv_bfloat162 pre = __floats2bfloat162_rn(with_res.x, with_res.y);
      outw[j] = *reinterpret_cast<const uint32_t *>(&pre);
      x[i][2 * j] = bf16_lo(outw[j]);
      x[i][2 * j + 1] = bf16_hi(outw[j]);
      sq = __fmaf_rn(x[i][2 * j], x[i][2 * j], sq);
      sq = __fmaf_rn(x[i][2 * j + 1], x[i][2 * j + 1], sq);
    }
    *reinterpret_cast<uint4 *>(p.attention_residual + size_t(token) * kHidden + channel) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
  sq = warp_sum(sq);
  if (lane == 0)
    warp_sq[warp] = sq;
  final_sync();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w)
    total = __fadd_rn(total, warp_sq[w]);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.post_eps));
  cp_async_wait_all(); // this thread's gamma copies
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    const uint4 g = lds_128(gamma_smem + uint32_t(channel) * 2u);
    const uint32_t gw[4] = {g.x, g.y, g.z, g.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xs = mul2_rn(make_float2(x[i][2 * j], x[i][2 * j + 1]), make_float2(inv, inv));
      const float2 g1 = add2_rn(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[j]), bf16_hi(gw[j])));
      const float2 nn = mul2_rn(xs, g1);
      const __nv_bfloat162 n = __floats2bfloat162_rn(nn.x, nn.y);
      outw[j] = *reinterpret_cast<const uint32_t *>(&n);
    }
    *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS::oproj
