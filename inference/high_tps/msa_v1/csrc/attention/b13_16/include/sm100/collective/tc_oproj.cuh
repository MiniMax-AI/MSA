/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// OPROJ + FINAL. OPROJ item (Wo tile of 128 channels, K half) multiplies its 8 K128 blocks of Wo (moved into
// tensor memory) by the MXFP8 attention output of every token (block-scaled MXF8F6F4); the two K splits of a
// tile exchange token halves as partial records, each adds them to its own accumulator in split order, rounds
// to BF16 and publishes its tokens' rows of the tile into the multi-token TP4 mailbox (generation = this CTA's
// call count modulo 3, see params.cuh). One FINAL CTA per token sums the four ranks in rank order, adds
// the residual and applies the post-attention RMSNorm.
#pragma once

#include "tc_attn.cuh"

namespace attention_b13_16::ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut = 0;  // bf16 [8 queue slots][8 tokens][128 channels]: the reduced chunks (OPROJ)
// FINAL (after the CTA's OPROJ; the CTA's other worker groups may still be in OPROJ): the warp sums and the post-norm
// gammas lie past OPROJ's staging, exchange buffers and pair atoms, over ATTN's P images and the Wo scale atoms (read
// by the issue thread before the first pair's products, which every worker group waited for).
constexpr uint32_t kWarpSq = 81920;  // f32 [12 warps]
constexpr uint32_t kFinalGamma = kWarpSq + 64;  // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma + kHidden * 2 <= kScratchBytes, "FINAL's scratch fits");

// OPROJ's Wo scale atoms: after ATTN's scratch (they land while ATTN runs) and after the OPROJ operands.
constexpr uint32_t kOWeightScale = kWeightScale >= attn::kGScratchEnd ? kWeightScale : attn::kGScratchEnd;
static_assert(attn::kGScratchEnd >= attn::kAttnScratchEnd, "the group items' scratch covers the joint items'");
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes, "the Wo scale atoms fit the scratch");
static_assert(kWarpSq >= attn::kGPImage, "FINAL's scratch lies past ATTN's V images");
static_assert(kOWeightScale >= kActScale + kOprojBlocks * kSfAtomBytes, "the Wo scale atoms follow the O image");

__device__ __forceinline__ uint32_t *mt_epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_mt_epoch_offset) + cta;
}
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token, int channel) {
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
// One bulk copy of shared-memory bytes to every rank's copy of a multicast address range (16-byte multiples).
__device__ __forceinline__ void multicast_bulk(uint64_t address, uint32_t smem, uint32_t bytes) {
  asm volatile("multimem.cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(address), "r"(smem),
               "r"(bytes)
               : "memory");
}
// 16 bytes (8 BF16 channels) to every rank's copy of a multicast address (the LSU path: each thread stores its own
// pieces, no copy-engine queue).
__device__ __forceinline__ void multimem_st_128(uint64_t address, const uint4 &v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(address), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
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
// Split exchange records: 16 B {3 FP32, tag} per (tile, 8-token chunk, record q, channel); record q holds tokens
// 8 c + 3 q .. 8 c + 3 q + 2 of the chunk (q = 2: two tokens and an unused word), so a warp's store / load of one
// (chunk, q) covers 512 contiguous bytes and a thread moves a chunk in three single-copy-atomic .b128 accesses.
__device__ __forceinline__ uint8_t *part_rec(const Params &p, int tile, int split, int chunk, int q, int channel) {
  return p.arena + arena::kOprojPart +
         ((((size_t(tile) * 2 + split) * (kTokens / 8) + chunk) * 3 + q) * kTileM + channel) * 16;
}

// Tensor memory of the Wo item (after the CTA's ATTN): scale columns and the accumulator as PROJ's, then the item's 8
// Wo blocks as A operands (block b at kTmemOprojWo + 32 b).
constexpr uint32_t kTmemOprojWo = 256;
static_assert(kTmemOprojWo >= kTmemProjAcc + kTmemProjTile && kTmemOprojWo + kOprojBlocks * 32 <= kTmemCols,
              "the Wo blocks fit tensor memory");
// The O image of the item's 8 K blocks in the ring's region (free once the issue thread copied the Wo blocks to tensor
// memory): [request b][block j][8 tokens][128 B] (128B swizzle), one TMA box of 8 tokens x 8 K128 blocks (8 KB) per
// request, loaded as soon as the request's rows are merged (its OReady counter), so the image streams in while the
// other rows still merge. Block j of request b starts at b kOReqBytes + 1024 j (one 128B-swizzle atom per block),
// consecutive 8-token groups kOReqBytes apart.
constexpr uint32_t kOReqBytes = uint32_t(kRows) * 128u * uint32_t(kOprojBlocks);  // 8192
static_assert(kOBoxBlocks == kOprojBlocks && uint32_t(kBatch) * kOReqBytes <= kRingBytes, "the O image fits the ring's region");

// OPROJ per request pair (requests 2 q, 2 q + 1 = tokens 16 q .. 16 q + 15; the last pair of an odd B one request):
// queue slot n holds pair n (o_pair_id[n], pair_full[n]: its O image boxes landed; the item's full-token B-scale atoms
// land first, on sfb_full). Non-mega: every pair is ready at the stage's wait, so the issue thread runs three
// product chains over disjoint tokens (the same products, accumulation order and values as one chain per pair: every
// output element is the same K-ordered block-scaled FP32 accumulation, whatever N):
//   chain A:  pairs 0 and 1 (tokens 0 .. 31, N = 32) into a side accumulator (kTmemPairAcc0), committed to
//             pair_mma[0, 1], so the first mailbox chunks leave as early as with one chain per pair;
//   chain B1: pairs 2 and 3 (tokens 32 .. 63, N = 32), committed to pair_mma[2, 3];
//   chain B2: pairs 4 .. kPairs - 1 (tokens 64 .. kTokens - 1, N = kTokens - 64), committed to pair_mma[4 ..];
//   (B1, B2: token t at kTmemProjAcc + t.) Worker groups 2 and 3 publish B1's pairs while B2 runs, so after the last
//   chain every group has one pair left (one chain over every token left groups 2 and 3 two pairs each).
// The workers exchange / publish each pair's chunks as soon as its barrier completes.
constexpr int kPairs = kReqPairs;
static_assert(kPairs <= 8 && kPairs >= 2, "two to eight request pairs");
constexpr uint32_t kOPairAtoms = 49152;  // scratch: [8 blocks][512 B] the item's full-token B-scale atoms (slot 0)
constexpr uint32_t kOPairAtomBytes = uint32_t(kOprojBlocks) * kSfAtomBytes;  // 4 KB
static_assert(kOPairAtoms >= kOut + 8u * 8u * kTileM * 2u && kOPairAtoms >= attn::kRowPart + 16384 &&
                  kOPairAtoms + kPairs * kOPairAtomBytes <= kOWeightScale && kOPairAtoms + 8u * kOPairAtomBytes <= kWarpSq,
              "the pair atoms lie after the publish staging and the merge state, before the Wo scale atoms");
constexpr int kChainAPairs = 2;          // chain A: pairs 0, 1 (requests 0 .. 3, its own O image kOSideA; N = 32)
// Chain A's own O image (requests 0 .. 3, the ring's [request][block][8 tokens][128 B] layout) in the scratch between the
// slot-0 pair atoms and the Wo scale atoms (non-mega: no merge state or FINAL scratch there), loaded at the stage's wait
// instead of after ring slot 0's Wo blocks moved to tensor memory (chains B1 / B2 read ring slots 1 .. 3; ring slot 0
// takes no O image).
constexpr uint32_t kOSideA = kOPairAtoms + kOPairAtomBytes;  // 53248
static_assert(kOSideA % 1024 == 0 && kOSideA + 2u * kChainAPairs * kOReqBytes <= kOWeightScale,
              "chain A's O image keeps the 128B-swizzle alignment and lies before the Wo scale atoms");
constexpr uint32_t kTmemPairAcc0 = 224;  // chain A's accumulator: its 32 tokens (columns 224 .. 255)
static_assert(kChainAPairs * 2 * kRows == 32 && kPairs > kChainAPairs, "chain A covers ring slot 0's four requests");
static_assert(kTmemPairAcc0 >= kTmemProjAcc + kTmemProjTile && kTmemPairAcc0 + 32 <= kTmemOprojWo &&
                  kTmemPairAcc0 >= kTmemProjSfb + 4 * kOprojBlocks,
              "pair 0's accumulator lies past chain B's columns and the B scales, before the Wo blocks");
constexpr int kChainBPairs = 4;            // chain B1: pairs 2, 3; chain B2: pairs 4 .. kPairs - 1
constexpr uint32_t kChainB1Token = 32;     // chain B1's first token (ring slot 1)
constexpr uint32_t kChainB2Token = 64;     // chain B2's first token (ring slot 2)
static_assert(kChainB1Token == 16u * kChainAPairs && kChainB2Token == 16u * kChainBPairs && kPairs > kChainBPairs &&
                  kTokens > int(kChainB2Token) && (kTokens - int(kChainB2Token)) % 8 == 0 &&
                  kChainB2Token / kRows * kOReqBytes <= kRingBytes,
              "chains B1 / B2 start at ring slots 1 and 2");
// A block-scaled product reads the B scale of its token n from lane n % 32, column base + n / 32 of a 4-column aligned
// base: chains B1 / B2 take the full-token atoms rotated by one / two words (rotation j: row L holds tokens 32 j + L,
// 32 (j + 1) + L, .. in words 0, 1, ..; the wrapped words are not read), rotated by warp 18 into the publish staging of
// queue slots 4 .. 7 (kORot1, kORot2: the workers stage a slot n >= kChainBPairs only after its pair_mma, chain B2's
// commit, which also tracks the issue thread's earlier copies of the rotated atoms) and copied to their own aligned
// columns: B1's at the main accumulator's token 0 .. 31 columns (no chain writes them: chain A accumulates in its side
// columns), B2's past the last token's column.
constexpr uint32_t kTmemSfbB1 = kTmemProjAcc;       // [8 blocks][4 columns]
constexpr uint32_t kTmemSfbB2 = kTmemPairAcc0 - 32;  // [8 blocks][4 columns]
static_assert(kTmemSfbB1 + 4 * kOprojBlocks <= kTmemProjAcc + kChainB1Token &&
                  kTmemSfbB2 >= kTmemProjAcc + uint32_t(kTokens) && kTmemSfbB2 + 4 * kOprojBlocks <= kTmemPairAcc0 &&
                  kTmemSfbB1 % 4 == 0 && kTmemSfbB2 % 4 == 0,
              "the rotated B scales lie in columns no chain accumulates in, 4-column aligned");
constexpr uint32_t kOStageSlot = 8u * kTileM * 2u;  // one queue slot's publish staging (8 tokens x 128 channels, bf16)
constexpr uint32_t kORot1 = kOut + uint32_t(kChainBPairs) * kOStageSlot;  // rotation 1 (chain B1's B scales)
constexpr uint32_t kORot2 = kORot1 + kOPairAtomBytes;                      // rotation 2 (chain B2's B scales)
static_assert(kOStageSlot * 2u == kOPairAtomBytes && kORot2 + kOPairAtomBytes <= kOut + 8u * kOStageSlot,
              "the rotated atoms lie in the staging of queue slots 4 .. 7 (before the exchange buffers: see kXBuf)");
__device__ __forceinline__ uint32_t pair_requests(int q) { return 2 * q + 1 < kBatch ? 3u << (2 * q) : 1u << (2 * q); }

// The item's Wo blocks (TMA boxes of two K128 blocks) and their scale atoms into L2 (no shared-memory destination).
__device__ __forceinline__ void prefetch_wo(const Params &p, const ProjItem &it) {
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot) tma_prefetch_3d(&p.tm_wo, 0, it.head * kTileM, it.block0 + b);
  prefetch_l2(p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes, uint32_t(it.blocks) * kSfAtomBytes);
}

// The item's weights, before the stage's wait (no stage of the call writes them): its Wo blocks (ring items from item0,
// terminal: the issue thread copies them to tensor memory) and their scale atoms. Issued by a thread other than the
// producer lane below: that lane's proxy fence after griddepcontrol.wait then has no weight copy of its own in flight
// to order (it orders this thread's earlier async-proxy operations too), so the O image copies leave at the wait's
// return instead of after the item's 128 KB of Wo blocks landed.
template <bool kDiag>
__device__ __forceinline__ void produce_oproj_weights(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                      uint32_t scratch_u32, const ProjItem &it, uint32_t item0,
                                                      uint32_t sfa_full) {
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
  bulk_g2s(scratch_u32 + kOWeightScale, p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes,
           sf_bytes, sfa_full, policy);
}

// The producer lane, after the stage's wait (the ATTN stage's o_out, o_sf_out): every pair's barrier with its O image
// boxes, preceded by the item's full-token B-scale atoms on their own barrier (sfb_full; the merges' o_sf_out, rows =
// tokens), which every product chain reads (pair 0's 16 rows of them are its own atoms). The boxes go into the ring's region once the
// issue thread moved the Wo blocks out of it (wo_moved).
template <bool kDiag>
__device__ __forceinline__ void produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint32_t scratch_u32, const ProjItem &it, uint32_t sfb_full,
                                              uint32_t pair_full, int *pair_id, uint32_t wo_moved) {
  const uint64_t keep = l2_evict_last();  // every Wo tile reads the same output blocks
  // (Non-mega: every request's rows were merged by the ATTN stage, completed by this griddepcontrol.wait; no OReady
  // counters. Every pair is then ready at once: queued in pair order.)
  pdl_wait();
  fence_proxy_async_global();
  // (diagnostics: id 5 carries chain A's operands landing, rotate_pair_atoms)
#pragma unroll 1
  // Chain A's operands first, at once: requests 0 .. 3 into its own image (kOSideA: no wait for ring slot 0's Wo moves)
  // and the full-token B-scale atoms, on slot 0's barrier.
  constexpr int kFirstReqs = 2 * kChainAPairs;  // chain A's four requests (pairs 0, 1)
  pair_id[0] = 0;  // read by the issue thread and the workers after the slot's barrier
  // The full-token B-scale atoms first, on their own barrier (sfb_full): the issue thread's scale copies and warp 18's
  // rotations no longer wait for chain A's 32 KB of O image boxes.
  mbar_arrive_expect_tx(sfb_full, kOPairAtomBytes);
  bulk_g2s(scratch_u32 + kOPairAtoms, p.o_sf_out + size_t(it.block0) * kSfAtomBytes, kOPairAtomBytes, sfb_full, keep);
  mbar_arrive_expect_tx(pair_full, uint32_t(kFirstReqs) * kOReqBytes);
  for (int b = 0; b < kFirstReqs; ++b)
    tma_load_3d(scratch_u32 + kOSideA + uint32_t(b) * kOReqBytes, &p.tm_o, 0, kRows * b, it.block0, pair_full, keep);
#pragma unroll 1
  for (int q = 1; q < kPairs; ++q) {
    const int slot = q, nreq = 2 * q + 1 < kBatch ? 2 : 1;
    const uint32_t bar = pair_full + 8u * uint32_t(slot);
    pair_id[slot] = q;  // read by the issue thread and the workers after the slot's barrier
    if (q < kChainAPairs)
      mbar_arrive(bar);  // (pair 1's boxes ride on slot 0's barrier)
    else
      mbar_arrive_expect_tx(bar, uint32_t(nreq) * kOReqBytes);
  }
  // Chains B1 / B2's O image boxes: request b into ring slot b / 4 (8 KB each) once that slot's Wo blocks moved to
  // tensor memory (wo_moved[s], one commit per slot, each tracking every earlier copy). Ring slot s >= 1 holds requests
  // 4 s .. 4 s + 3 (slot 1: chain B1, slots 2, 3: chain B2; slot 0 none: chain A's requests have their own image); each
  // slot's boxes leave as soon as its own Wo blocks moved, so chain B1's operands land while chain A runs.
  static_assert(kSlotBytes == 4u * kOReqBytes && kBatch <= 4 * kRingSlots, "four requests' O images per ring slot");
  static_assert((kOprojBlocks / kBlocksPerSlot - 1) * 4 < kBatch, "every ring slot from 1 on holds some request's O image");
  static_assert(kFirstReqs == 4, "chain A covers ring slot 0's four requests");
#pragma unroll 1
  for (int s = 1; s < kRingSlots; ++s) {
    mbar_wait<kDiag>(p, dl, 0x321u, wo_moved + 8u * uint32_t(s), 0u);
    const int b1 = 4 * s + 4 < kBatch ? 4 * s + 4 : kBatch;
#pragma unroll 1
    for (int b = 4 * s; b < b1; ++b)
      tma_load_3d(ring.base + uint32_t(b) * kOReqBytes, &p.tm_o, 0, kRows * b, it.block0, pair_full + 8u * uint32_t(b / 2),
                  keep);
  }
}

// The issue thread, once every ATTN product of the CTA is complete (its group columns of tensor memory are free): the
// item's 8 Wo blocks from the ring (items item0 .. item0 + 3, terminal) into tensor memory as A operands (lane = weight
// row, column c = K bytes 4c .. 4c + 3 of the block, block b at kTmemOprojWo + 32 b), 4 x 32 bytes per block row by
// tcgen05.cp from the SW128 images; wo_moved once the copies completed.
template <bool kDiag>
__device__ __forceinline__ void copy_wo_tmem(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                             uint32_t tmem, uint32_t item0, uint32_t wo_moved) {
  static_assert(kOprojBlocks / kBlocksPerSlot == kRingSlots, "the Wo item fills the ring once");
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
      for (int k = 0; k < 4; ++k) tc_copy_128x256b(tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), a + 2 * k);
    }
    // Slot s's copies (and the earlier slots') complete: wo_moved[s] (the producer's O image boxes may overwrite it).
    tc_commit(wo_moved + 8u * uint32_t(item % kRingSlots));
  }
}

// Warp 18 (after its Wo issue it has no other OPROJ role), once the full-token B-scale atoms landed (sfb_full, ahead of
// chain A's O image boxes): rotations 1 and 2 of each atom row for chains B1 and B2 (generic shared-memory stores, made
// visible to the tensor-core copies by each thread's proxy fence), then one arrival on sfb_rot.
template <bool kDiag>
__device__ __forceinline__ void rotate_pair_atoms(const Params &p, const Deadline<kDiag> &dl, uint32_t scratch_u32,
                                                  uint32_t sfb_full, uint32_t sfb_rot, int lane) {
  mbar_wait<kDiag>(p, dl, 0x71au, sfb_full, 0u);
  if (lane == 0) trace_here<kDiag>(p, 5);  // diagnostics: chain A's O image boxes and the B-scale atoms landed
#pragma unroll
  for (int b = 0; b < kOprojBlocks; ++b) {
    const uint32_t off = uint32_t(b) * kSfAtomBytes + uint32_t(lane) * 16u;
    const uint4 v = lds_128(scratch_u32 + kOPairAtoms + off);
    sts_128(scratch_u32 + kORot1 + off, make_uint4(v.y, v.z, v.w, v.x));
    sts_128(scratch_u32 + kORot2 + off, make_uint4(v.z, v.w, v.x, v.y));
  }
  fence_proxy_async_shared();
  __syncwarp();
  if (lane == 0) mbar_arrive(sfb_rot);
}

// The issue thread after the Wo copies: once the CTA's merge has read the split columns (merge_done), the Wo scale atoms
// into tensor memory; once slot 0 landed (pairs 0, 1's boxes and the full-token B-scale atoms) the B scales, chain A
// (pairs 0, 1, N = 32, side accumulator) committed to pair_mma[0, 1]; once pairs 2, 3 landed, chain B1 (N = 32)
// committed to pair_mma[2, 3]; once the other pairs landed, chain B2 (N = kTokens - 64) committed to pair_mma[4 ..] (B1
// and B2 with the B scales warp 18 rotated, sfb_rot). Each
// chain is one FP32 accumulation in K-block order (8 x 4 block-scaled K32 products).
template <bool kDiag>
__device__ __forceinline__ void issue_oproj_pairs(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                                  uint32_t scratch_u32, uint32_t ring_base, uint32_t sfa_full,
                                                  uint32_t merge_done, uint32_t sfb_full, uint32_t pair_full,
                                                  uint32_t pair_mma, uint32_t sfb_rot) {
  const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemProjSfb;
  mbar_wait<kDiag>(p, dl, 0x715u, merge_done, 0u);
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kOWeightScale + uint32_t(b) * kSfAtomBytes);
  mbar_wait<kDiag>(p, dl, 0x71bu, sfb_full, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kOPairAtoms + uint32_t(b) * kSfAtomBytes);
  mbar_wait<kDiag>(p, dl, 0x716u, pair_full, 0u);
  tc_fence_after();
  // Chain A: pairs 0, 1 (requests 0 .. 3: chain A's own O image, kOSideA).
#pragma unroll 1
  for (int b = 0; b < kOprojBlocks; ++b) {
    const uint64_t x = sw128_desc_sbo(scratch_u32 + kOSideA + uint32_t(b) * 1024u, kOReqBytes);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8_ta<16 * kChainAPairs>(tmem + kTmemPairAcc0, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                      sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
  }
  for (int n = 0; n < kChainAPairs; ++n) tc_commit(pair_mma + 8u * uint32_t(n));
  trace_here<kDiag>(p, 11);  // diagnostics: chain A issued (the issue thread)
  // The rotated B scales of chains B1 and B2 (warp 18, while chain A runs) into their columns.
  mbar_wait<kDiag>(p, dl, 0x717u, sfb_rot, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b) {
    tc_copy_sf(tmem + kTmemSfbB1 + 4u * uint32_t(b), scratch_u32 + kORot1 + uint32_t(b) * kSfAtomBytes);
    tc_copy_sf(tmem + kTmemSfbB2 + 4u * uint32_t(b), scratch_u32 + kORot2 + uint32_t(b) * kSfAtomBytes);
  }
  // Chain B1: pairs 2, 3 (tokens 32 .. 63: requests 4 .. 7, ring slot 1), once their boxes landed; then chain B2: pairs
  // 4 .. kPairs - 1 (tokens 64 .. kTokens - 1: ring slots 2, 3). Both accumulate into the token-indexed columns (token t
  // at kTmemProjAcc + t), with their rotated B scales.
  for (int n = kChainAPairs; n < kChainBPairs; ++n) mbar_wait<kDiag>(p, dl, 0x716u, pair_full + 8u * uint32_t(n), 0u);
  tc_fence_after();
#pragma unroll 1
  for (int b = 0; b < kOprojBlocks; ++b) {
    const uint64_t x = sw128_desc_sbo(ring_base + kChainB1Token / kRows * kOReqBytes + uint32_t(b) * 1024u, kOReqBytes);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8_ta<kChainB2Token - kChainB1Token>(tmem + kTmemProjAcc + kChainB1Token,
                                                 tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                                                 sfa + 4u * uint32_t(b), tmem + kTmemSfbB1 + 4u * uint32_t(b),
                                                 (b | k) != 0, uint32_t(k));
  }
  for (int n = kChainAPairs; n < kChainBPairs; ++n) tc_commit(pair_mma + 8u * uint32_t(n));
  for (int n = kChainBPairs; n < kPairs; ++n) mbar_wait<kDiag>(p, dl, 0x716u, pair_full + 8u * uint32_t(n), 0u);
  tc_fence_after();
#pragma unroll 1
  for (int b = 0; b < kOprojBlocks; ++b) {
    const uint64_t x = sw128_desc_sbo(ring_base + kChainB2Token / kRows * kOReqBytes + uint32_t(b) * 1024u, kOReqBytes);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8_ta<kTokens - kChainB2Token>(tmem + kTmemProjAcc + kChainB2Token,
                                           tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                                           sfa + 4u * uint32_t(b), tmem + kTmemSfbB2 + 4u * uint32_t(b),
                                           (b | k) != 0, uint32_t(k));
  }
  for (int n = kChainBPairs; n < kPairs; ++n) tc_commit(pair_mma + 8u * uint32_t(n));
}

// The workers: worker group g takes the queue slots g, g + 4, .. (at most two: kPairs <= 8). Split s reduces and
// publishes chunk 2 q + s of the slot's pair q (tokens 16 q + 8 s .. + 7; the single chunk of an odd B's last pair is
// split 0's) and hands the other chunk of its accumulator to the partner split. The two K splits of a tile are the two
// CTAs of one cluster (consecutive CTAs of the OPROJ set: cluster rank = split): the hand-over is a distributed shared
// memory transfer into the partner's exchange buffer of pair q ([2 halves][128 channels][4 FP32], st.async with
// complete_tx on the partner's x_full[q], which expects the pair's 4096 bytes from the kernel's entry), so a chunk
// crosses in one SM-to-SM hop instead of a store to L2 and the partner's polls. A CTA's exchange buffers overlay the
// ATTN images of its scratch: the partner writes them only after this CTA's arrival on the partner's x_ready (at this
// function's entry, once every worker left ATTN and the merge). Thread = channel (warp quadrant). Each warp of a group
// stages its 32 channels of a chunk, then the four warps meet at the group's named barrier and publish the chunk
// together (one 16-byte piece per thread).
// Progress argument (every wait a worker warp reaches, and its producer):
// - pair_full[n]: this CTA's producer lane (TMA of the pair's O image); it waits only for the issue thread's Wo copies
//   (wo_moved), the requests' OReady counters (released by the row CTAs at the end of their merges, which precede
//   every CTA's OPROJ) and its own copies; never for a worker warp.
// - pair_mma[n]: this CTA's issue thread; it waits only for merge_done (arrived inside this CTA's merge, before the
//   workers enter OPROJ), the producer's barriers and the tensor cores' completion of its own earlier products.
// - x_ready (before a hand-over): the partner's arrival at its entry to this function, which follows only its own
//   ATTN / merge / OReady release (never this CTA's OPROJ).
// - x_full[q] (the partner's chunk of pair q): written by the partner's warps of the group holding q when they hand
//   over that slot, which they do after waiting only for their own CTA's pair_full / pair_mma and x_ready (above): at
//   the slot's start, or for a group's second slot during its first slot's wait once complete, else right after it.
// - the group's named barrier of a slot: the group's four warps, each after its own hand-over of the slot and the
//   partner's chunk of it (x_full). Both CTAs of a tile hold pair n in queue slot n (pair order), and a hand-over of a
//   slot needs at most (a second slot handed after the first) the CTA's own barrier of its earlier slot, which needs
//   only the other CTA's hand-overs of that earlier slot (made at its start): the dependencies run from earlier to
//   later slots only, so every warp reaches every barrier.
// Hence no wait's producer waits (even transitively) on the waiter. The partner's chunk is added in split order
// (split 0 + split 1), rounded to BF16, staged [slot][token][128 channels] and published (multimem.st) by the group's
// four warps. Both CTAs receive every chunk sent to them before they leave this function, so neither exits while its
// partner may still access its shared memory.
constexpr int kChunks = kTokens / 8;  // 13 .. 16
constexpr uint32_t kXBuf = 16384;      // scratch: [pair][2 halves][128 channels][16 B] exchange buffers
constexpr uint32_t kXBufPair = 2u * kTileM * 16u;  // 4096 bytes per pair
static_assert(kXBuf >= kOut + 8u * 8u * kTileM * 2u && kXBuf + 8u * kXBufPair <= kOPairAtoms,
              "the exchange buffers lie after the publish staging and before the pair atoms");
static_assert(kXBuf >= attn::kRowPart + kTopK * attn::kRowPartSlot * 4, "the exchange buffers lie after the merge state");
__device__ __forceinline__ uint32_t peer_smem(uint32_t local) {
  uint32_t r;
  asm volatile("{\n\t.reg .u32 rk;\n\tmov.u32 rk, %%cluster_ctarank;\n\txor.b32 rk, rk, 1;\n\t"
               "mapa.shared::cluster.u32 %0, %1, rk;\n\t}"
               : "=r"(r)
               : "r"(local));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                            uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
                   remote),
               "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(remote_bar)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
__device__ __forceinline__ bool mbar_test_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
__device__ __forceinline__ bool mbar_try_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
template <bool kDiag>
__device__ __forceinline__ void reduce_publish_pairs(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                                     uint32_t tmem, const ProjItem &it, int stage, uint32_t x_full,
                                                     uint32_t x_ready, uint32_t pair_full, uint32_t pair_mma,
                                                     const int *pair_id, int warp, int lane) {
  static_assert(kOprojSplits == 2, "two K splits");
  static_assert(kPairs <= 2 * kGroups, "at most two queue slots per worker group");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const int split = it.split, other = 1 - split;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
  // Chunk c (tokens 8 c .. 8 c + 7) of pair q: chain A's side accumulator for pair 0, chain B's columns otherwise.
  auto chunk_col = [&](int q, int c) {
    return q < kChainAPairs ? tmem + kTmemPairAcc0 + (uint32_t(32 * quad) << 16) + 8u * uint32_t(c) : col + 8u * uint32_t(c);
  };
  const uint32_t xbuf = smem_u32(scratch + kXBuf);
  const int nslots = group < kPairs ? (group + kGroups < kPairs ? 2 : 1) : 0;
  // The partner CTA has started (cluster barrier: every thread arrived at the kernel's entry), then this CTA's exchange
  // buffers are free (every worker left ATTN and the merge: the caller's worker barriers): the partner may write them.
  asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
  if (warp == 0 && lane == 0) mbar_arrive_remote(peer_smem(x_ready));
  // The partner's chunk of slot n's pair into its exchange buffer (nothing for split 0 of a single-chunk pair). The
  // caller waited for the slot's barriers. Warp-collective (tensor-memory load).
  auto hand_over = [&](int n) {
    const int q = *reinterpret_cast<const volatile int *>(pair_id + n);
    const int nch = 2 * q + 1 < kChunks ? 2 : 1;
    if (other < nch) {
      const int c = 2 * q + other;
      uint32_t w[8];
      tmem_ld8(chunk_col(q, c), w);
      while (!mbar_try_cluster(x_ready, 0u)) dl.check(p, 0x332u, uint64_t(q), 0u);  // the partner's buffers are free
      const uint32_t dst = peer_smem(xbuf + uint32_t(q) * kXBufPair + uint32_t(channel) * 16u);
      const uint32_t bar = peer_smem(x_full + 8u * uint32_t(q));
      st_async_v4(dst, w[0], w[1], w[2], w[3], bar);
      st_async_v4(dst + uint32_t(kTileM) * 16u, w[4], w[5], w[6], w[7], bar);
    }
  };
  bool second_handed = false;  // slot group + kGroups's chunk handed over (while waiting for the first slot)
#pragma unroll 1
  for (int idx = 0; idx < nslots; ++idx) {
    const int n = group + kGroups * idx;
    mbar_wait<kDiag>(p, dl, 0x718u, pair_full + 8u * uint32_t(n), 0u);  // the slot's pair id is visible
    mbar_wait<kDiag>(p, dl, 0x719u, pair_mma + 8u * uint32_t(n), 0u);
    if (quad == 0 && lane == 0 && group == 0 && idx == 0) trace_here<kDiag>(p, 17);  // diagnostics: chain A complete
    tc_fence_after();
    if (idx == 0 || !second_handed) hand_over(n);
    const int q = *reinterpret_cast<const volatile int *>(pair_id + n);
    const int nch = 2 * q + 1 < kChunks ? 2 : 1;
    if (split >= nch) continue;  // split 1 of a single-chunk pair: nothing to reduce (group-uniform)
    const int c = 2 * q + split;
    uint32_t v[8];
    tmem_ld8(chunk_col(q, c), v);
    // The partner's chunk c: wait for its 4096 bytes. While waiting on the first slot, the group hands its second
    // slot's chunk over as soon as that slot's products are complete (warp-uniform barrier tests: the four warps may
    // decide at different polls, each writes its own channels once).
    const uint32_t xq = x_full + 8u * uint32_t(q);
    while (true) {
      if (__shfl_sync(0xffffffffu, int(mbar_test_cluster(xq, 0u)), 0) != 0) break;
      if (idx == 0 && nslots > 1 && !second_handed) {
        const uint32_t n2 = uint32_t(group + kGroups);
        // Lane 0's view for the whole warp (hand_over's tensor-memory load is warp-collective); single-use
        // barriers (phase 0 per call): a completed phase stays completed.
        const bool ready =
            __shfl_sync(0xffffffffu, int(mbar_test(pair_full + 8u * n2, 0u) && mbar_test(pair_mma + 8u * n2, 0u)), 0) != 0;
        if (ready) {
          tc_fence_after();
          hand_over(int(n2));
          second_handed = true;
          continue;
        }
      }
      dl.check(p, 0x331u, uint64_t(q), 0u);
      __nanosleep(20);
    }
    // Every lane observed the phase (lane 0's test above, then each lane's own acquire).
    while (!mbar_try_cluster(xq, 0u)) {
    }
    if (quad == 0 && lane == 0 && group == 0 && idx == 0) trace_here<kDiag>(p, 9);  // diagnostics: partner's chunk landed
    const uint4 r0 = lds_128(xbuf + uint32_t(q) * kXBufPair + uint32_t(channel) * 16u);
    const uint4 r1 = lds_128(xbuf + uint32_t(q) * kXBufPair + uint32_t(kTileM + channel) * 16u);
    const uint32_t theirs_w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __uint_as_float(v[i]), theirs = __uint_as_float(theirs_w[i]);
      out[(8 * n + i) * kTileM + channel] = bf16_publishable(split == 0 ? __fadd_rn(a, theirs) : __fadd_rn(theirs, a));
    }
    // The chunk's 8 tokens to every rank's copy of their mailbox rows, by the group's four warps after a named barrier
    // (ID 7 + g for the first slot, 12 + g for the second: each used once per call here; all their other uses complete
    // with balanced arrivals before OPROJ): warp q's lane l stores the 16-byte piece 32 q + l (piece i: 8 channels
    // 8 (i % 16) .. of token 8 c + i / 16), so each store instruction covers two tokens' 256 contiguous bytes and the
    // chunk leaves in one store round of the four warps instead of four rounds of warp 0. Every warp of the group
    // reaches the barrier: it waits there only after its own hand-over of this slot, and the partner's hand-over of
    // the slot (its x_full, waited above) precedes the partner's own wait at its barrier of the same slot (both CTAs of
    // the tile queue the pairs in pair order), so no wait's producer waits on the waiter.
    const int named = (idx == 0 ? 7 : 12) + group;
    asm volatile("bar.sync %0, %1;" ::"r"(named), "n"(kGroupWarps * 32) : "memory");
    {
      const int i = lane + 32 * quad, t = 8 * c + (i >> 4), ch = 8 * (i & 15);
      const uint4 val = *reinterpret_cast<const uint4 *>(out + (8 * n + (i >> 4)) * kTileM + ch);
      multimem_st_128(reinterpret_cast<uint64_t>(p.tp_multicast) +
                          mailbox_offset(p, stage, p.tp_rank, t, it.head * kTileM + ch),
                      val);
    }
    if (quad == 0 && lane == 0) trace_max<kDiag>(p, 13);  // diagnostics: the CTA's last chunk published
    if (quad == 0 && lane == 0 && group == 0 && idx == 0) trace_here<kDiag>(p, 6);  // diagnostics: group 0's first chunk
  }
  (void)dl;
}

// ---- FINAL (kFinalThreads worker threads, one token) ----------------------------------------
// Twelve warps (two vectors of 8 channels per thread and rank), named barrier 11.
// (Non-mega: FINAL is a kernel of its own: 24 warps, one 16-byte vector of 8 channels per thread and rank.)
constexpr int kFinalWarps = 24;
constexpr int kFinalThreads = kFinalWarps * 32;
static_assert(kHidden / 8 % kFinalThreads == 0 && kFinalThreads <= 1024 && kFinalWarps * 4 <= 128,
              "FINAL's vectors split evenly; its warp sums fit before the gammas");
__device__ __forceinline__ void final_sync() { asm volatile("bar.sync 11, %0;" ::"n"(kFinalThreads) : "memory"); }
// Non-mega FINAL stage scratch (its own kernel: from offset 0): the warp sums, then the post-norm gammas.
constexpr uint32_t kFinalSqOff = 0;
constexpr uint32_t kFinalGammaOff = 128;
constexpr uint32_t kFinalScratchBytes = kFinalGammaOff + kHidden * 2;
constexpr int kFinalVec = kHidden / 8;              // 768 vectors per token
constexpr int kFinalPer = kFinalVec / kFinalThreads;  // 1
// The token's inputs (they depend on no rank and no stage of the call: issued before the stage's wait): the residual
// vectors into registers, the gammas into shared memory by asynchronous copies.
__device__ __forceinline__ void final_inputs(const Params &p, uint8_t *scratch, int token, int tid,
                                             uint4 (&res)[kFinalPer]) {
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGammaOff);
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    res[i] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
    cp_async_16(gamma_smem + uint32_t(channel) * 2u, p.post_norm + channel);
  }
  cp_async_commit();
}
// Some 16-bit half of w is the empty sentinel 0x8000 iff (holes(w) & 0x80008000) != 0 (the 16-bit lane form of the
// zero-lane test on w ^ 0x80008000: exact for the word; OR-ed over words, the mask is applied once).
__device__ __forceinline__ uint32_t sentinel_holes(uint32_t w) {
  const uint32_t h = w ^ kEmptyPair;
  return (h - 0x00010001u) & ~h;
}
__device__ __forceinline__ uint32_t sentinel_holes(const uint4 &v) {
  return sentinel_holes(v.x) | sentinel_holes(v.y) | sentinel_holes(v.z) | sentinel_holes(v.w);
}
template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int token,
                                            int stage, int tid, int warp, int lane, const uint4 (&res)[kFinalPer]) {
  float *warp_sq = reinterpret_cast<float *>(scratch + kFinalSqOff);
  constexpr int kPer = kFinalPer;
  static_assert(kPer == 1, "one vector of 8 channels per thread and rank");
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGammaOff);
  // The thread's vector in rank 0's copy of this generation; rank r's copy lies r kRankBytes further (mailbox_offset).
  constexpr uint64_t kRankBytes = uint64_t(mailbox::kMtTokens) * kHidden * 2u;
  const uint64_t mine = unicast + mailbox_offset(p, stage, 0, token, tid * 8);
  uint4 peer[kPer][kWorld];
  // Every vector of every rank at once (one round trip: the local OPROJ stage completed, the peers' publishes are
  // usually in place by then); only a warp with a missing vector polls (a few lanes with a back-off), then re-loads the
  // missing ones.
#pragma unroll
  for (int r = 0; r < kWorld; ++r) peer[0][r] = ld_volatile_128(mine + uint64_t(r) * kRankBytes);
  uint32_t holes = 0u;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) holes |= sentinel_holes(peer[0][r]);
  if (__any_sync(0xffffffffu, (holes & 0x80008000u) != 0u)) {
    uint32_t pending = 0u;
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      if ((sentinel_holes(peer[0][r]) & 0x80008000u) != 0u) pending |= 1u << r;
    // Gate: lane 4 q + r (q < 2) polls rank r's piece of the warp's tile chunk q with a back-off: the warp's vectors come
    // from two tile chunks of the token (tiles 2 w, 2 w + 1), each published by one store round of one CTA per rank; the
    // re-loads below then rarely re-poll.
    if (lane < 4 * kWorld && (lane >> 2) < 2 * kFinalPer) {  // (the warp's 2 kFinalPer tile chunks)
      const int q = lane >> 2, r = lane & 3;
      const int vec = 32 * warp + 16 * (q & 1) + kFinalThreads * (q >> 1);  // the chunk's first vector
      while (true) {
        const uint4 v = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, vec * 8));
        if ((sentinel_holes(v) & 0x80008000u) == 0u) break;
        dl.check(p, 0x600u + token, uint64_t(q), uint64_t(stage));
        __nanosleep(48);
      }
    }
    __syncwarp();
    while (pending) {
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (pending & (1u << r)) peer[0][r] = ld_volatile_128(mine + uint64_t(r) * kRankBytes);
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if ((sentinel_holes(peer[0][r]) & 0x80008000u) == 0u) pending &= ~(1u << r);
      if (pending) {
        dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
        __nanosleep(32);  // the remaining tiles are on their way: a short back-off off the L2 they land in
      }
    }
  }
  trace<kDiag>(p, 15, tid);  // diagnostics: thread 0's vectors of every rank arrived
  // Clear only the local copies (the data is in registers); three generations separate this reuse
  // from a peer's next publish into the same generation. Plain (weak) stores: the next publish into these words
  // follows this kernel's completion (three calls later, after every rank's FINAL of the calls in between), which
  // orders them; no system-scope strength is needed, and the token's 48 KB drain like ordinary output stores.
  // 14..16 requests: with an L2 evict_last hint, so the re-poisoned lines (rewritten by the peers' multicast three calls
  // later) stay in L2 behind the streamed weights and KI pages instead of being written back to HBM in between.
  uint64_t repoison_policy = 0ull;
  if constexpr (kBatch != 13) repoison_policy = l2_evict_last();
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      if constexpr (kBatch == 13)
        asm volatile("st.global.v4.u32 [%0], {%1,%1,%1,%1};" ::"l"(mine + uint64_t(r) * kRankBytes), "r"(kEmptyPair)
                     : "memory");
      else
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%1,%1,%1}, %2;" ::"l"(mine + uint64_t(r) * kRankBytes),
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
      float2 sum = make_float2(0.f, 0.f);  // (lo, hi) channels of word j, ranks in order
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint32_t w = j == 0 ? peer[i][r].x : j == 1 ? peer[i][r].y : j == 2 ? peer[i][r].z : peer[i][r].w;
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
  if (lane == 0) warp_sq[warp] = sq;
  final_sync();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w) total = __fadd_rn(total, warp_sq[w]);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.post_eps));
  cp_async_wait_all();  // this thread's gamma copies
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

}  // namespace attention_b13_16::ATTENTION_NS::oproj
