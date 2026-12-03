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

namespace attention_b9_12::ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut = 0;  // bf16 [kTokens][128 channels]: the reduced tile (after the MMAs read kActImage)
constexpr uint32_t kWarpSq = kOut + kTokens * kTileM * 2;  // f32 [8 warps] (FINAL, after the CTA's OPROJ)
constexpr uint32_t kFinalGamma = kWarpSq + 64;  // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma + kHidden * 2 <= kQiTile, "OPROJ / FINAL scratch fits before SCORE's");

// OPROJ's Wo scale atoms: after ATTN's scratch (they land while ATTN runs) and after the OPROJ operands.
constexpr uint32_t kOWeightScale = kWeightScale >= attn::kGScratchEnd ? kWeightScale : attn::kGScratchEnd;
static_assert(attn::kGScratchEnd >= attn::kAttnScratchEnd, "the group items' scratch covers the joint items'");
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes, "the Wo scale atoms fit the scratch");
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
// One 16-byte vector (8 BF16 values) to every rank's copy of a multicast address.
__device__ __forceinline__ void multicast_st_128(uint64_t address, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(address), "r"(v.x), "r"(v.y),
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
__device__ __forceinline__ uint8_t *part_rec(const Params &p, int tile, int token, int channel) {
  return p.arena + arena::kOprojPart + ((size_t(tile) * kTokens + token) * kTileM + channel) * 8;
}

// Tensor memory of the Wo item (after the CTA's ATTN): scale columns and the accumulator as PROJ's, then the item's 8
// Wo blocks as A operands (block b at kTmemOprojWo + 32 b).
constexpr uint32_t kTmemOprojWo = 256;
static_assert(kTmemOprojWo >= kTmemProjAcc + kTmemProjTile && kTmemOprojWo + kOprojBlocks * 32 <= kTmemCols,
              "the Wo blocks fit tensor memory");
// The O image of the item's 8 K blocks in the ring's region (once its Wo blocks moved to tensor memory): block b at
// b kTokens 128 bytes (box 0: blocks 0..3, box 1: blocks 4..7).
static_assert(kOprojBlocks * kTokens * 128 <= kRingBytes, "the O image fits the ring's region");

// The O image of token group j in the ring's region (once its Wo blocks moved to tensor memory): [8 K blocks][32 rows]
// [128 B] (one TMA box, rows past the tokens zero-filled) at j kOGroupBytes; its 8 scale atoms in the scratch.
constexpr uint32_t kOGroupBytes = uint32_t(kOGroupTokens * kOprojBlocks * 128);  // 32 KB
static_assert(kOGroups * kOGroupBytes <= kRingBytes, "every group's O image fits the ring's region");
// Scratch of the grouped OPROJ (after FINAL's region, before the Wo scale atoms): the groups' O scale atoms, then the
// receive buffer of the split exchange (FP32 [slot 2 j + i][token quad][128 channels][4 tokens], i = this split's chunk
// of group j: one 16-byte vector per (channel, token quad), written by the other split's thread of that channel).
constexpr uint32_t kOGrpSf = kActScale;
constexpr uint32_t kOGrpSfBytes = uint32_t(kOGroups) * kOprojBlocks * kSfAtomBytes;
// Chunks of 8 tokens: worker group w takes chunk c = kChunksPerGroup j + w of token group j (w < kChunksPerGroup).
constexpr int kChunks = kTokens / 8;  // 9 .. 12
constexpr int kChunksPerGroup = kOGroupTokens / 8;  // 4 (B = 10) or 3 (B = 9, 11, 12)
static_assert(kChunksPerGroup == 4 || kChunksPerGroup == 3, "three or four chunks per token group");
// The split owning chunk c (= kChunksPerGroup j + w) and its slot in the owner's receive buffer: with four chunks per group
// split w / 2 owns chunk w (slot 2 j + w % 2); with three the chunks alternate between the splits (owner c % 2, slot c / 2:
// each split owns half of them).
__host__ __device__ constexpr int chunk_owner(int j, int w) {
  return kChunksPerGroup == 4 ? w / 2 : (kChunksPerGroup * j + w) % 2;
}
__host__ __device__ constexpr int chunk_slot(int j, int w) {
  return kChunksPerGroup == 4 ? 2 * j + w % 2 : (kChunksPerGroup * j + w) / 2;
}
constexpr int kXchgSlots = kChunksPerGroup == 4 ? 2 * kOGroups : (kChunks + 1) / 2;
constexpr uint32_t kXchg = kOGrpSf + kOGrpSfBytes;
constexpr uint32_t kXchgBytes = uint32_t(kXchgSlots) * 8 * kTileM * 4;
static_assert(attn::kPairStageO == kXchg && attn::kPairStageO % 16 == 0 &&
                  attn::kPairStageO + attn::kPairRecvOBytes <= kXchg + kXchgBytes &&
                  attn::kPairStageO >= attn::kPairRecvO + attn::kPairRecvOBytes,
              "the pair merge stages its partials in the (then idle) split-exchange receive buffer");
static_assert(kOGrpSf >= kFinalGamma + kHidden * 2, "the grouped OPROJ scratch follows FINAL's");
static_assert(kXchg + kXchgBytes <= kOWeightScale, "the receive buffer precedes the Wo scale atoms");
// Non-mega OPROJ kernel (no ATTN or FINAL runs on its CTA): B = 9 and 12 land token group 0's O image in a scratch region
// no other operand of this kernel uses (B = 12: the mega's FINAL region after kOut; B = 9: after the receive buffer, the
// Wo scale atoms moving into the mega's FINAL region), so the producer copies it right after the stage's wait, next to
// the Wo item's copies, instead of once ring slot 0's Wo blocks moved to tensor memory (the O image's L2 latency then
// overlaps the Wo copies; B = 10, 11: no such region, as before).
constexpr bool kOImg0Scratch = kBatch == 9 || kBatch == 12;
constexpr uint32_t kOOutEnd = kOut + uint32_t(kTokens) * uint32_t(kTileM) * 2u;
constexpr uint32_t kOImg0 = kBatch == 12 ? (kOOutEnd + 1023u) / 1024u * 1024u : (kXchg + kXchgBytes + 1023u) / 1024u * 1024u;
constexpr uint32_t kOWoScale = kBatch == 9 ? kOOutEnd : kOWeightScale;  // the Wo scale atoms (8 x 512 B)
constexpr uint32_t kOWoScaleEnd = kOWoScale + uint32_t(kOprojBlocks) * kSfAtomBytes;
constexpr uint32_t kOImg0End = kOImg0Scratch ? kOImg0 + kOGroupBytes : 0u;
__host__ __device__ constexpr uint32_t omax(uint32_t a, uint32_t b) { return a > b ? a : b; }
// The OPROJ kernel's scratch extent (its dynamic shared memory after the ring).
constexpr uint32_t kOScratchEnd = omax(omax(kXchg + kXchgBytes, kOWoScaleEnd), kOImg0End);
__host__ __device__ constexpr bool o_disjoint(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) { return a1 <= b0 || b1 <= a0; }
static_assert(!kOImg0Scratch ||
                  (kOImg0 % 1024u == 0u && o_disjoint(kOImg0, kOImg0End, kOut, kOOutEnd) &&
                   o_disjoint(kOImg0, kOImg0End, kOGrpSf, kOGrpSf + kOGrpSfBytes) &&
                   o_disjoint(kOImg0, kOImg0End, kXchg, kXchg + kXchgBytes) &&
                   o_disjoint(kOImg0, kOImg0End, kOWoScale, kOWoScaleEnd)),
              "token group 0's scratch image overlaps no other OPROJ operand");
static_assert(kOWoScale % 128u == 0u && o_disjoint(kOWoScale, kOWoScaleEnd, kOut, kOOutEnd) &&
                  o_disjoint(kOWoScale, kOWoScaleEnd, kOGrpSf, kOGrpSf + kOGrpSfBytes) &&
                  o_disjoint(kOWoScale, kOWoScaleEnd, kXchg, kXchg + kXchgBytes) && kOScratchEnd <= kScratchBytes,
              "the Wo scale atoms overlap no other OPROJ operand; the OPROJ scratch fits");
// Token group j's O image (group 0: the scratch region above when kOImg0Scratch; else at j kOGroupBytes of the ring's region).
__device__ __forceinline__ uint32_t o_group_image(uint32_t ring_base, uint32_t scratch_u32, int j) {
  return kOImg0Scratch && j == 0 ? scratch_u32 + kOImg0 : ring_base + uint32_t(j) * kOGroupBytes;
}
// Tensor memory: the Wo scale columns (kTmemProjSfa), the accumulator (token t at kTmemProjAcc + t), the Wo blocks at
// kTmemOprojWo; group j's O scale columns: group 0 at kTmemProjSfb, the others after the accumulator.
// (rounded up to 32 columns: the groups' scale columns keep the alignment of the 32-row groups' layout)
constexpr uint32_t kTmemOAccEnd = (kTmemProjAcc + uint32_t(kOGroups * kOGroupTokens) + 31u) / 32u * 32u;
__device__ __forceinline__ uint32_t o_sfb_cols(int j) {
  return j == 0 ? kTmemProjSfb : kTmemOAccEnd + 4u * uint32_t(kOprojBlocks) * uint32_t(j - 1);
}
static_assert(kTmemProjSfb + 4 * kOprojBlocks <= kTmemProjAcc, "group 0's scale columns precede the accumulator");
static_assert(kTmemOAccEnd + 4 * kOprojBlocks * (kOGroups - 1) <= kTmemOprojWo, "the groups' scale columns fit");

// The producer lane: the item's Wo blocks (ring items from item0) and their scale atoms, then, once the workers moved
// the Wo blocks to tensor memory (wo_moved: this CTA's ATTN is over, the ring's region and the scratch are free), the O
// image group by group, each once the group's rows are merged (its counter): per K-block half h one TMA box of the
// group's 32 rows x 4 K blocks and their 4 scale atoms on act_full[2 j + h] (the MMAs of half 0 then run while half 1
// lands).
template <bool kDiag>
__device__ __forceinline__ void produce_oproj_wo(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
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
  bulk_g2s(scratch_u32 + kOWoScale, p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes,
           sf_bytes, sfa_full, policy);
}
template <bool kDiag>
__device__ __forceinline__ void produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint32_t scratch_u32, const ProjItem &it, uint32_t item0,
                                              uint32_t sfa_full, uint32_t act_full, uint32_t sf_full,
                                              uint32_t wo_moved, uint32_t wo_slot0, uint64_t epoch) {
  // (the Wo blocks and their scale atoms were issued by this thread at the CTA start: produce_oproj_wo)
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  const uint64_t keep = l2_evict_last();  // every Wo tile reads the same output blocks
  // Token group j's 8 scale atoms first, on their own barrier (4 KB: they land ahead of the image, and the issue thread
  // copies them into tensor memory while the image is in flight), then its image (one TMA box) at j kOGroupBytes of the
  // ring's region.
  auto load_group = [&](int j) {
    static_assert(kOprojBlocks == kOParts * kOBoxBlocks, "kOParts O boxes per token group");
    static_assert(kOParts == 1, "one O box per token group (its scale atoms on their own barrier)");
    const uint32_t sbar = sf_full + 8u * uint32_t(j);
    mbar_arrive_expect_tx(sbar, sf_bytes);
    bulk_g2s(scratch_u32 + kOGrpSf + uint32_t(j) * sf_bytes,
             p.arena + arena::kOGroupSf + (size_t(j) * kHeads + it.block0) * kSfAtomBytes, sf_bytes, sbar, keep);
    const uint32_t bar = act_full + 8u * uint32_t(j);
    mbar_arrive_expect_tx(bar, kOGroupBytes);
    tma_load_3d(o_group_image(ring.base, scratch_u32, j), &p.tm_o, 0, kOGroupTokens * j, it.block0, bar, keep);
  };
  // Token group 0's image lies in ring slot 0: it is loaded as soon as that slot's Wo blocks are in tensor memory (the
  // other slots' copies still run); the later groups' images take the following slots once every Wo block moved.
  // (kOImg0Scratch: group 0's image lies in the scratch, so no wait for ring slot 0.)
  static_assert(kOGroupBytes <= kSlotBytes, "token group 0's O image fits ring slot 0");
  if constexpr (!kOImg0Scratch) mbar_wait<kDiag>(p, dl, 0x322u, wo_slot0, 0u);
  // (Non-mega: every token group's rows were merged by the ATTN stage, completed by this griddepcontrol.wait; no OGroup
  // counters. The Wo blocks and their scale atoms above are weights, copied before it.)
  pdl_wait();
  fence_proxy_async_global();
  load_group(0);
  mbar_wait<kDiag>(p, dl, 0x321u, wo_moved, 0u);
#pragma unroll 1
  for (int j = 1; j < kOGroups; ++j) load_group(j);
}

// The item's 8 Wo blocks from the ring into tensor memory (A operands: lane = weight row, column c = K bytes 4c ..
// 4c + 3 of the block): warp w copies its lane quadrant of blocks w / 4 and w / 4 + 4 (its row's 8 x 16 B, undoing
// the TMA's 128B swizzle). Every worker thread; the caller orders the stores before the MMAs and the O image.
template <bool kDiag>
__device__ __forceinline__ void wo_to_tmem(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                           uint32_t item0, int warp, int lane) {
  const int quad = warp % kGroupWarps, row = 32 * quad + lane;
#pragma unroll 1
  for (int j = 0; j < kOprojBlocks / kGroups; ++j) {
    const int b = warp / kGroupWarps + kGroups * j;
    const uint32_t item = item0 + uint32_t(b / kBlocksPerSlot);
    const uint32_t src = ring_acquire<kDiag>(p, dl, ring, item) + uint32_t(b % kBlocksPerSlot) * kBlockBytes +
                         uint32_t(row) * 128u;
    uint32_t v[32];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint4 x = lds_128(src + (uint32_t(c ^ (row & 7)) << 4));
      v[4 * c] = x.x;
      v[4 * c + 1] = x.y;
      v[4 * c + 2] = x.z;
      v[4 * c + 3] = x.w;
    }
    tmem_st32(tmem + kTmemOprojWo + 32u * uint32_t(b) + (uint32_t(32 * quad) << 16), v);
  }
  tmem_wait_st();
}

// The issuing thread of the Wo item (an elected lane of the issue warp, idle by then): once ATTN left the columns from
// kTmemOprojWo on (attn_done), the item's 8 Wo blocks from the ring into tensor memory by tensor-core copies (block b at
// kTmemOprojWo + 32 b, one 128x256b copy per K32 slice; they overlap the row merge), committed to wo_moved (the producer
// then loads the O image into the ring's region); once the merge read its split columns (merge_done), the Wo scale atoms
// into tensor memory, then per token group (in order, once its O image landed) its scale atoms into the group's columns
// and per K128 block 4 x K32 block-scaled MMAs (A: the Wo block in tensor memory, B: the group's O rows) into the group's
// 32 accumulator columns, in block order (one FP32 accumulation chain per token); committed to acc_bar[j].
template <bool kDiag>
__device__ __forceinline__ void issue_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                            uint32_t scratch_u32, uint32_t item_base, const int *attn_count,
                                            uint32_t act_full, uint32_t sf_full, uint32_t sfa_full, uint32_t acc_bar,
                                            uint32_t wo_moved, uint32_t wo_slot0, uint32_t attn_done,
                                            uint32_t merge_done) {
  const uint32_t sfa = tmem + kTmemProjSfa;
  const uint32_t ring_base = ring.base;
  mbar_wait<kDiag>(p, dl, 0x715u, attn_done, 0u);
  // The Wo copies into tensor memory once the row merge has read its split columns too (merge_done: every worker warp's
  // split loads completed, early in the merge; the copies then overlap its arithmetic, not its tensor-memory loads):
  // queued while the merge's tensor-memory loads run, they would delay them, and the O image (after the token groups'
  // merges) is needed later anyway.
  mbar_wait<kDiag>(p, dl, 0x717u, merge_done, 0u);
  tc_fence_after();
  // The Wo items follow the CTA's ATTN items: their count is final once ATTN is over (this thread may skip the
  // TopK waits, e.g. on short requests, so it is read only after attn_done).
  const uint32_t wo_item0 = item_base + uint32_t(*attn_count);
#pragma unroll 1
  for (int s = 0; s < kOprojBlocks / kBlocksPerSlot; ++s) {
    const uint32_t item = wo_item0 + uint32_t(s);
    mbar_wait<kDiag>(p, dl, 0x100u | (item & 0xffu), ring.full_bar(item), Ring::phase(item));
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kBlocksPerSlot; ++j) {
      const int b = s * kBlocksPerSlot + j;
      const uint64_t a = sw128_desc(ring.slot(item) + uint32_t(j) * kBlockBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k) tc_copy_k32(tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), a + 2 * k);
    }
    if (s == 0) tc_commit(wo_slot0);  // slot 0's copies have read it (token group 0's O image may take it)
  }
  tc_commit(wo_moved);  // the copies have read the ring's region (and precede this thread's MMAs in the tensor pipe)
  trace<kDiag>(p, 3, 0);  // DIAGMAP: OPROJ every Wo slot landed, copies issued -> 3
  mbar_wait<kDiag>(p, dl, 0x716u, merge_done, 0u);
  mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kOWoScale + uint32_t(b) * kSfAtomBytes);
#pragma unroll 1
  for (int j = 0; j < kOGroups; ++j) {
    const uint32_t sfb = tmem + o_sfb_cols(j);
    const uint32_t d = tmem + kTmemProjAcc + uint32_t(kOGroupTokens * j);
    // Per K-block half (its own O box and scale atoms): its scale columns, then its blocks' MMAs (the accumulation chain
    // in block order across the halves, as one box: the tensor pipe executes this thread's copies and MMAs in order).
    // The group's scale atoms into its scale columns as soon as they landed (their own barrier), then its image.
    mbar_wait<kDiag>(p, dl, 0x718u + uint32_t(j), sf_full + 8u * uint32_t(j), 0u);
    tc_fence_after();
    for (int b = 0; b < kOprojBlocks; ++b)
      tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kOGrpSf + uint32_t(j * kOprojBlocks + b) * kSfAtomBytes);
#pragma unroll 1
    for (int h = 0; h < kOParts; ++h) {
      mbar_wait<kDiag>(p, dl, 0x711u + uint32_t(j), act_full + 8u * uint32_t(kOParts * j + h), 0u);
      tc_fence_after();
      if (j == 0) trace<kDiag>(p, 11, 0);  // DIAGMAP: OPROJ group 0 O image landed -> 11
#pragma unroll 1
      for (int b = kOBoxBlocks * h; b < kOBoxBlocks * (h + 1); ++b) {
        const uint64_t x =
            sw128_desc(o_group_image(ring_base, scratch_u32, j) + uint32_t(b) * uint32_t(kOGroupTokens * 128));
#pragma unroll
        for (int k = 0; k < 4; ++k)
          mma_mxf8_ta<kOGroupTokens>(d, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                                     sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
      }
    }
    tc_commit(acc_bar + 8u * uint32_t(j));
  }
}

// The accumulator (lane = channel, column = token) of a finished group, on the 16 worker warps. The two K splits of a
// tile (CTAs 2 t, 2 t + 1: one cluster of two) exchange token chunks through distributed shared memory: worker group w
// takes chunk c = 4 j + w of group j (8 tokens x 128 channels, thread = channel), owned by split w / 2. The other split
// writes its values of the chunk into the owner's receive buffer (slot 2 j + w % 2) by asynchronous stores that complete
// the transaction count of the owner's exchange barrier of group j (its owner armed it with the group's bytes before
// releasing peer_free; no release fence per chunk); the owner adds them to its own in split order, rounds
// to BF16, stages [token][128 channels] in shared memory and publishes one 256-byte multicast bulk copy per token. The
// first write into the other CTA waits for its peer_free arrival (its ATTN, whose scratch holds the receive buffer, is
// over).
// Chunks of token group j a CTA owns, and the bytes the other split's asynchronous stores deliver for them into its
// receive buffer (128 channels x 8 tokens x FP32 each: one 32-byte pair of 16-byte stores per channel thread).
__host__ __device__ constexpr int xchg_chunks(int split, int j) {
  int n = 0;
  for (int w = 0; w < kChunksPerGroup; ++w)
    n += kChunksPerGroup * j + w < kChunks && chunk_owner(j, w) == split ? 1 : 0;
  return n;
}
constexpr uint32_t kXchgChunkBytes = uint32_t(kTileM) * 8u * 4u;
template <bool kDiag>
__device__ __forceinline__ void reduce_publish(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                               uint32_t tmem, const ProjItem &it, int stage, uint32_t acc_bar,
                                               uint32_t xchg_bar, uint32_t peer_free, int tid, int warp, int lane) {
  static_assert(kOprojSplits == 2, "two K splits exchange chunks");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const int other = 1 - it.split;  // = the other CTA's rank in the cluster
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  const float *recv = reinterpret_cast<const float *>(scratch + kXchg);
  // The publish's multicast base (with the payload offset) and this rank pinned in registers (see attn::pin_param).
  const uint64_t mc_base = attn::pin_param(reinterpret_cast<uint64_t>(p.tp_multicast) + p.tp_mt_payload_offset);
  const int my_rank = int(attn::pin_param(uint64_t(p.tp_rank)));
  const uint32_t remote_buf = cluster_map(smem_u32(scratch + kXchg), uint32_t(other));
  bool peer_ok = false;
#pragma unroll 1
  for (int j = 0; j < kOGroups; ++j) {
    if (group >= kChunksPerGroup) continue;  // (three chunks per group: worker group 3 has none)
    const int c = kChunksPerGroup * j + group;
    if (c >= kChunks) continue;  // the last group's missing chunks (B = 9, 10, 11)
    const bool own = chunk_owner(j, group) == it.split;
    const int slot = chunk_slot(j, group);
    mbar_wait<kDiag>(p, dl, 0x712u, acc_bar + 8u * uint32_t(j), 0u);
    tc_fence_after();
    uint32_t v[8];
    proj::load_acc8(tmem, 0, c, quad, v);
    if (!own) {
      if (!peer_ok) {
        mbar_wait_cluster<kDiag>(p, dl, 0x331u, peer_free, 0u);
        peer_ok = true;
      }
      const uint32_t remote_bar = cluster_map(xchg_bar + 8u * uint32_t(j), uint32_t(other));
#pragma unroll
      for (int h = 0; h < 2; ++h)
        st_async_cluster_v4(remote_buf + uint32_t(((2 * slot + h) * kTileM + channel) * 16), v[4 * h], v[4 * h + 1],
                            v[4 * h + 2], v[4 * h + 3], remote_bar);
    } else {
      mbar_wait_cluster<kDiag>(p, dl, 0x330u, xchg_bar + 8u * uint32_t(j), 0u);
      const float4 r0 = *reinterpret_cast<const float4 *>(recv + ((2 * slot) * kTileM + channel) * 4);
      const float4 r1 = *reinterpret_cast<const float4 *>(recv + ((2 * slot + 1) * kTileM + channel) * 4);
      const float rv[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
      for (int i = 0; i < 8; i += 2) {  // (token pairs as f32x2: each lane is the scalar split-order sum, bitwise)
        const uint64_t a = f2_pack(__uint_as_float(v[i]), __uint_as_float(v[i + 1]));
        const uint64_t theirs = f2_pack(rv[i], rv[i + 1]);
        const float2 sum = f2_unpack(it.split == 0 ? f2_add(a, theirs) : f2_add(theirs, a));
        out[(8 * c + i) * kTileM + channel] = bf16_publishable(sum.x);
        out[(8 * c + i + 1) * kTileM + channel] = bf16_publishable(sum.y);
      }
      group_sync(group);
      // The staged chunk [8 tokens][128 channels] as one 16-byte multicast store per thread of the group: thread gtid
      // takes token 8 c + gtid / 16, channels 8 (gtid % 16) .. + 7 (each staged row is written once per call).
      const int gtid = 32 * quad + lane, t = 8 * c + (gtid >> 4), ch = 8 * (gtid & 15);
      multicast_st_128(mc_base + (uint64_t((stage * kWorld + my_rank) * mailbox::kMtTokens + t) * kHidden +
                                  uint64_t(it.head * kTileM + ch)) * 2u,
                       *reinterpret_cast<const uint4 *>(out + t * kTileM + ch));
      // diagnostics: split 0's thread 0 published its chunk of token group 0 (id 2)
      if (it.split == 0 && j == 0) trace<kDiag>(p, 2, tid);
    }
  }
}

// ---- FINAL (kFinalThreads = every worker thread, one token) ------------------------------
// 1536 units of 4 channels (8 bytes) per token, three per thread; sixteen warps in the norm's reduction (bar 1).
constexpr int kFinalWarps = kWorkerWarps;
constexpr int kFinalThreads = kFinalWarps * 32;
constexpr int kFinalUnits = kHidden / 4;
constexpr int kFinalPer = kFinalUnits / kFinalThreads;  // 3
static_assert(kFinalThreads <= kWorkerThreads && kFinalUnits % kFinalThreads == 0 && kFinalWarps * 4 <= 64,
              "whole units per FINAL thread; the warp sums fit before the gammas");
__device__ __forceinline__ void final_sync() { asm volatile("bar.sync 1, %0;" ::"n"(kFinalThreads) : "memory"); }
__device__ __forceinline__ uint2 ld_volatile_64(uint64_t address) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(address) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ldg_nc_64(const void *a) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a));
  return v;
}
// The token's inputs of FINAL (no stage of the call writes them: loaded before the stage's griddepcontrol.wait): the
// residual row and the post-norm gammas, three 4-channel units per thread.
struct FinalInputs {
  uint2 res[kFinalPer], gam[kFinalPer];
};
__device__ __forceinline__ void final_load(const Params &p, int token, int tid, FinalInputs &in) {
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 4;
    in.res[i] = ldg_nc_64(p.layer_input + size_t(token) * kHidden + channel);
    in.gam[i] = ldg_nc_64(p.post_norm + channel);
  }
}
// warp_sq: f32 [kFinalWarps] in shared memory (the norm's warp sums).
template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl, float *warp_sq, int token,
                                            int stage, int tid, int warp, int lane, const FinalInputs &in) {
  // The tail's kernel parameters pinned in registers at FINAL's start (asm moves: the compiler cannot re-read them from
  // the constant bank at their uses): this late in the kernel their constant-bank lines miss, and a re-read after the
  // last mailbox unit landed would put an L2 round trip on the call's critical path (the stores' addresses, post_eps).
  uint64_t unicast, payload, res_out, norm_out;
  float post_eps;
  asm volatile("mov.b64 %0, %1;" : "=l"(unicast) : "l"(reinterpret_cast<uint64_t>(p.tp_unicast)));
  asm volatile("mov.b64 %0, %1;" : "=l"(payload) : "l"(uint64_t(p.tp_mt_payload_offset)));
  asm volatile("mov.b64 %0, %1;" : "=l"(res_out) : "l"(reinterpret_cast<uint64_t>(p.attention_residual)));
  asm volatile("mov.b64 %0, %1;" : "=l"(norm_out) : "l"(reinterpret_cast<uint64_t>(p.post_attention_norm)));
  asm volatile("mov.b32 %0, %1;" : "=f"(post_eps) : "f"(p.post_eps));
  // The local mailbox copy of unit (rank r, channel) of this token (mailbox_offset with the pinned payload offset).
  auto unit = [&](int r, int channel) {
    return unicast + payload +
           (uint64_t((stage * kWorld + r) * mailbox::kMtTokens + token) * kHidden + uint64_t(channel)) * 2u;
  };
  // The residual and the gammas are in registers (final_load, before the stage's wait). Every lane loads its 3 x 4
  // mailbox units at once (one round trip: the local OPROJ completed at this stage's wait and the other ranks publish
  // in the same window); the gate and the polling below run only while some unit is still missing.
  const uint2(&res)[kFinalPer] = in.res;
  const uint2(&gam)[kFinalPer] = in.gam;
  uint2 peer[kFinalPer][kWorld];
  uint32_t pending = (1u << (kFinalPer * kWorld)) - 1u;
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i)
#pragma unroll
    for (int r = 0; r < kWorld; ++r) peer[i][r] = ld_volatile_64(unit(r, (tid + i * kFinalThreads) * 4));
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i)
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const uint2 v = peer[i][r];
      if (!(incomplete(v.x) || incomplete(v.y))) pending &= ~(1u << (i * kWorld + r));
    }
  // Gate (only when no unit of this warp landed yet): only lanes 0 .. 11 test lane 0's three units of rank lane % 4
  // (tiles w, w + 16, w + 32 of the token) with a back-off; the full polling below (every missing unit of every lane, no
  // back-off) then runs only while the ranks' publishes arrive. (The gate opens no later than the warp's last unit
  // lands: that unit's rank published.)
  if (__all_sync(0xffffffffu, pending == (1u << (kFinalPer * kWorld)) - 1u)) {
    const uint64_t probe = unit(lane & (kWorld - 1), ((tid & ~31) + (lane >> 2) * kFinalThreads) * 4);
    for (;;) {
      bool seen = false;
      if (lane < kWorld * kFinalPer) {
        const uint2 v = ld_volatile_64(probe);
        seen = !(incomplete(v.x) || incomplete(v.y));
      }
      if (__any_sync(0xffffffffu, seen)) break;
      dl.check(p, 0x5f0u, 0u, uint64_t(stage));
      __nanosleep(96);
    }
  }
  while (pending) {
#pragma unroll
    for (int i = 0; i < kFinalPer; ++i)
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (pending & (1u << (i * kWorld + r)))
          peer[i][r] = ld_volatile_64(unit(r, (tid + i * kFinalThreads) * 4));
#pragma unroll
    for (int i = 0; i < kFinalPer; ++i)
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint2 v = peer[i][r];
        if (!(incomplete(v.x) || incomplete(v.y))) pending &= ~(1u << (i * kWorld + r));
      }
    if (pending) dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
  }
  // Clear only the local copies (the data is in registers); three generations separate this reuse
  // from a peer's next publish into the same generation.
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 4;
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      asm volatile("st.volatile.global.v2.u32 [%0], {%1,%1};" ::"l"(unit(r, channel)),
                   "r"(kEmptyPair)
                   : "memory");
  }
  float x[kFinalPer][4];
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 4;
    const uint32_t rw[2] = {res[i].x, res[i].y};
    uint32_t outw[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      // (the rank-ordered FP32 sum and the residual add of both channels of the word, one f32x2 add per step)
      uint64_t lohi = f2_pack(0.f, 0.f);
#pragma unroll
      for (int r = 0; r < kWorld; ++r) lohi = f2_add(lohi, f2_from_bf16x2(j == 0 ? peer[i][r].x : peer[i][r].y));
      outw[j] = f2_to_bf16x2(f2_add(lohi, f2_from_bf16x2(rw[j])));
      x[i][2 * j] = bf16_lo(outw[j]);
      x[i][2 * j + 1] = bf16_hi(outw[j]);
      sq = __fmaf_rn(x[i][2 * j], x[i][2 * j], sq);
      sq = __fmaf_rn(x[i][2 * j + 1], x[i][2 * j + 1], sq);
    }
    *reinterpret_cast<uint2 *>(reinterpret_cast<__nv_bfloat16 *>(res_out) + size_t(token) * kHidden + channel) =
        make_uint2(outw[0], outw[1]);
  }
  sq = warp_sum(sq);
  if (lane == 0) warp_sq[warp] = sq;
  final_sync();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w) total = __fadd_rn(total, warp_sq[w]);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), post_eps));
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 4;
    const uint32_t gw[2] = {gam[i].x, gam[i].y};
    uint32_t outw[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      outw[j] = f2_to_bf16x2(f2_mul(f2_mul(f2_pack(x[i][2 * j], x[i][2 * j + 1]), f2_pack(inv, inv)),
                                    f2_add(f2_pack(1.f, 1.f), f2_from_bf16x2(gw[j]))));
    *reinterpret_cast<uint2 *>(reinterpret_cast<__nv_bfloat16 *>(norm_out) + size_t(token) * kHidden + channel) =
        make_uint2(outw[0], outw[1]);
  }
}

}  // namespace attention_b9_12::ATTENTION_NS::oproj
