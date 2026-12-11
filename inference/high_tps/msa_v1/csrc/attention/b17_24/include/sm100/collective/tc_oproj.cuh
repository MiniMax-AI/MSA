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

namespace attention_b17_24::ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut = 0;  // bf16 [round tokens][128 channels]: a round's reduced tile (after its MMAs read the scratch)
constexpr int kOutTokens = kOprojOneRound ? kTokens : kRoundTokens;
// FINAL's scratch (its own stage kernel, compact: it fits beside an OPROJ CTA): the warp sums, then the gammas.
constexpr uint32_t kWarpSq = 0;                 // f32 [12 warps]
constexpr uint32_t kFinalGamma = kWarpSq + 64;  // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma + kHidden * 2 <= kScratchBytes, "OPROJ / FINAL scratch fits");
// Per round the O image arrives as two token halves of the item's 8 K blocks (kOBoxRows tokens x 8 blocks x 128 B
// each, rows past the tokens zero-filled; the first half's MMAs read its first 64 rows): the partner split's half
// first, then the own half; round 0 takes the scratch (kOBox0) for the partner's half and the ring's region (once the
// Wo blocks moved to tensor memory) for the own half, round 1 the reverse (the ring's region is free once round 0's
// products read it, the scratch once round 0 published from it). The round's O scale atoms (kOScaleTiles 128x4 atoms
// per K block: [tile][block][512 B]) follow the scratch box.
constexpr uint32_t kOHalfBlockBytes = uint32_t(kOBoxRows) * 128u;             // 8 / 9 / 10 KB: one K block of a half
constexpr uint32_t kOHalfBytes = uint32_t(kOprojBlocks) * kOHalfBlockBytes;  // 64 / 72 / 80 KB
constexpr uint32_t kOScale = kOHalfBytes;
constexpr uint32_t kOScaleTileBytes = uint32_t(kOprojBlocks) * kSfAtomBytes;  // 4 KB
static_assert(kOBoxBlocks == kOprojBlocks && kOHalfTokens == kOHalf0 && kOHalfBlockBytes % 1024 == 0,
              "OPROJ multiplies two token halves per round (1024-aligned SW128 blocks)");
static_assert(kOprojOneRound || (kOHalf1 == kOHalf0 && 2 * kOHalf0 == kRoundTokens), "two rounds: halves of 64");
// OPROJ's Wo scale atoms right after the O scale atoms (the OPROJ stage kernel's scratch holds nothing else; its compact
// footprint lets a FINAL CTA be resident beside it).
constexpr uint32_t kOWeightScale = (kOScale + kOScaleTiles * kOScaleTileBytes + 127u) / 128u * 128u;
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes, "the Wo scale atoms fit the scratch");
static_assert(kOWeightScale >= kOScale + kOScaleTiles * kOScaleTileBytes, "the Wo scale atoms follow the O scale atoms");
static_assert(kOut + kOutTokens * kTileM * 2 <= kOHalfBytes, "the reduced tile lies inside the scratch box");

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
// One 16-byte vector to every rank's copy of a multicast address: a relaxed system-scope multimem store from registers
// (strong: FINAL polls the words with volatile loads on every rank; no bulk-copy queue on the SM's copy unit, no wait
// for a source read).
__device__ __forceinline__ void multicast_st16(uint64_t address, uint4 v) {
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
// Tensor memory of the Wo item (after the CTA's ATTN): scale columns and the round's accumulator (two halves of 64
// token columns) as PROJ's, then the item's 8 Wo blocks as A operands (block b at kTmemOprojWo + 32 b).
constexpr uint32_t kTmemOprojWo = 256;
static_assert(kTmemOprojWo >= kTmemProjAcc + kOHalf0 + kOHalf1 && kTmemOprojWo + kOprojBlocks * 32 <= kTmemCols,
              "the Wo blocks fit tensor memory");
// The round's O scale columns: kOScaleTiles atoms (4 columns each) per K block; half h of a round (tokens 64 h ..) reads
// from column 2 h of its block's (column n / 32 holds rows 32 n .. of the round's atoms).
constexpr uint32_t kTmemOSfbBlockCols = 4u * uint32_t(kOScaleTiles);
static_assert(kTmemProjSfb + kTmemOSfbBlockCols * kOprojBlocks <= kTmemProjAcc, "the O scale columns fit");
constexpr uint32_t kOBox0 = 0;
static_assert(kOBox0 + kOHalfBytes <= kOScale && kOBox0 % 1024 == 0, "the scratch half fits before the scales");
static_assert(kOHalfBytes <= kRingBytes, "a half fits the ring's region");
// Where (round t, part) lands: part 0 = the partner's half, part 1 = the own half.
__host__ __device__ constexpr bool image_in_ring(int t, int part) { return (t + part) % 2 == 1; }
// The token half of (round t, part) for split s: the partner's (1 - s) first, then the own (s).
__host__ __device__ constexpr int image_tokens0(int t, int part, int s) {
  return kRoundTokens * t + kOHalf0 * (part == 0 ? 1 - s : s);
}
// A half with no token (every row past T: the last round's second half when T - 128 t <= 64): its box is all zeros and
// no split reduces or publishes from it, so it is neither loaded nor multiplied (its barriers still complete; part 0
// still brings the round's O scale atoms, which the own half's products read).
__host__ __device__ constexpr bool dead_half(int t, int part, int s) { return image_tokens0(t, part, s) >= kTokens; }
// Where split s's half of (round t, part) lands: as image_in_ring, except that a later round's live half whose partner
// half is dead takes the ring's region (free once the previous round's products read it, img_free): its products then
// run while the previous round still publishes from the scratch.
__host__ __device__ constexpr bool half_in_ring(int t, int part, int s) {
  return image_in_ring(t, part) || (t > 0 && dead_half(t, 1 - part, s));
}
// A last round of exactly 64 tokens (B = 24: tokens 128..191) is split evenly between the two K splits: one 64-row
// image (both halves) lands in the ring's region (free once round 0's products read it), and each split multiplies the
// partner's 32 tokens (records), then its own 32 tokens, instead of one split multiplying and publishing all 64 tokens
// while the other only multiplies them for records. Every block-scale operand starts at a scale atom's first column:
// half 0 (tokens 0..31) is N = 32 into accumulator columns 0..31, half 1 (tokens 32..63) the N = 64 product of every
// token into columns 64..127 (its tokens at columns 96..127; the products of tokens 0..31 there are unused).
constexpr bool kSplitLastRound = !kOprojOneRound && kOprojRounds == 2 && kTokens - kRoundTokens == 2 * 32;
constexpr int kLastHalf = 32;
static_assert(!kSplitLastRound || kOBoxRows == 2 * kLastHalf, "the last round's image holds both 32-token halves");
__host__ __device__ constexpr bool split_round(int t) { return kSplitLastRound && t == 1; }
static_assert(!kSplitLastRound || kTmemProjAcc + 128 <= kTmemOprojWo, "the split round's accumulator columns fit");
// Accumulator column of a round's 8-token chunk c (split round: half 1's chunks lie 64 columns further).
__host__ __device__ constexpr uint32_t chunk_col(int t, int c) {
  return uint32_t(8 * c) + (split_round(t) && c >= kLastHalf / 8 ? 64u : 0u);
}

// The producer lane: the item's Wo blocks (ring items from item0) and their scale atoms (before the stage wait:
// weights), then per round (after the stage wait: every row is merged; the persistent kernel's OReady / OReady1
// acquires) the attention output image of the item's K blocks by token half (TMA from o_out): the partner split's half
// (whose sums this CTA hands over) with the round's O scale atoms on act_full[0], the own half on act_full[1]. Round 0's
// partner half lands in the stage's free scratch, its own half once the Wo blocks left the ring (wo_moved); round 1's
// halves wait for round 0's products (img_free: the ring's region) and publish (pub_free: the scratch).
template <bool kDiag>
__device__ __forceinline__ void produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint32_t scratch_u32, const ProjItem &it, uint32_t item0,
                                              uint32_t sfa_full, uint32_t act_full, uint32_t wo_moved,
                                              uint32_t img_free, uint32_t pub_free) {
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
  const uint64_t keep = l2_evict_last();  // every Wo tile reads the same output blocks
#pragma unroll 1
  for (int t = 0; t < kOprojRounds; ++t) {
    if (t == 0) {
      stage_wait();  // every row's o_out / o_sf_out (the ATTN and COMBINE stages' generic stores)
      trace_here<kDiag>(p, 7);  // diagnostics: the stage wait passed
    }
    fence_proxy_async_global();
    if (split_round(t)) {
      // Both 32-token halves in one image in the ring's region (part 0, with the round's O scale atoms); part 1 only
      // completes its phase.
      mbar_wait_lane<kDiag>(p, dl, 0x323u, img_free, 0u);
      mbar_arrive_expect_tx(act_full, kOHalfBytes + sf_bytes);
      tma_load_3d(ring.base, &p.tm_o, 0, kRoundTokens * t, it.block0, act_full, keep);
      bulk_g2s(scratch_u32 + kOScale, p.o_sf_out + size_t(t) * (kHeads * kSfAtomBytes) + size_t(it.block0) * kSfAtomBytes,
               sf_bytes, act_full, keep);
      mbar_arrive(act_full + 8u);
      continue;
    }
    for (int part = 0; part < 2; ++part) {
      if (t == 0 && part == 1) mbar_wait_lane<kDiag>(p, dl, 0x321u, wo_moved, 0u);
      if (t == 1 && part == 0) mbar_wait_lane<kDiag>(p, dl, 0x323u, img_free, 0u);
      if (t == 1 && part == 1 && !half_in_ring(t, part, it.split)) mbar_wait_lane<kDiag>(p, dl, 0x324u, pub_free, 0u);
      const uint32_t bar = act_full + 8u * uint32_t(part);
      const uint32_t dst = half_in_ring(t, part, it.split) ? ring.base : scratch_u32 + kOBox0;
      const bool dead = dead_half(t, part, it.split);
      if (dead && part == 1) {  // nothing lands: complete the phase
        mbar_arrive(bar);
        continue;
      }
      mbar_arrive_expect_tx(bar, (dead ? 0u : kOHalfBytes) + (part == 0 ? uint32_t(kOScaleTiles) * sf_bytes : 0u));
      if (!dead) tma_load_3d(dst, &p.tm_o, 0, image_tokens0(t, part, it.split), it.block0, bar, keep);
      if (part == 0)
        for (int u = 0; u < kOScaleTiles; ++u)
          bulk_g2s(scratch_u32 + kOScale + uint32_t(u) * kOScaleTileBytes,
                   p.o_sf_out + size_t(t + u) * (kHeads * kSfAtomBytes) + size_t(it.block0) * kSfAtomBytes, sf_bytes,
                   bar, keep);
    }
  }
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

// The issuing thread of the Wo item: the scale atoms into tensor memory, then per round and token half (the partner's
// first, committed to acc_bars[0], then the own half, committed to acc_bars[1]) and K128 block 4 x K32 block-scaled
// MMAs (A: the block in tensor memory, B: the half's block, N = 64 tokens) into the half's 64 accumulator columns
// (token t at column t % 128), in block order (one FP32 accumulation chain per token). Round 1 waits until the workers
// read round 0's accumulator (acc_free); img_free commits once round 0's products read both images. The round's O
// scale atoms hold its 128 tokens: half h reads its 64 rows from scale columns 2 h, 2 h + 1 of each block's four.
template <bool kDiag>
__device__ __forceinline__ void issue_oproj(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, uint32_t ring_base, uint32_t act_full,
                                            uint32_t sfa_full, uint32_t acc_bars, uint32_t img_free, uint32_t acc_free,
                                            int split) {
  const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemProjSfb;
  mbar_wait_lane<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kOWeightScale + uint32_t(b) * kSfAtomBytes);
#pragma unroll 1
  for (int t = 0; t < kOprojRounds; ++t) {
    if (t > 0) mbar_wait_lane<kDiag>(p, dl, 0x715u, acc_free, 0u);
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
      mbar_wait_lane<kDiag>(p, dl, 0x711u + uint32_t(part), act_full + 8u * uint32_t(part), uint32_t(t) & 1u);
      tc_fence_after();
      if (part == 0)
        for (int b = 0; b < kOprojBlocks; ++b)
          for (int u = 0; u < kOScaleTiles; ++u)
            tc_copy_sf(sfb + kTmemOSfbBlockCols * uint32_t(b) + 4u * uint32_t(u),
                       scratch_u32 + kOScale + uint32_t(u) * kOScaleTileBytes + uint32_t(b) * kSfAtomBytes);
      const uint32_t half = uint32_t(part == 0 ? 1 - split : split);
      if (split_round(t)) {
        // Half 0: N = 32 (image rows 0..31) into columns 0..31; half 1: N = 64 (rows 0..63) into columns 64..127.
        const uint32_t d = tmem + kTmemProjAcc + 64u * half;
#pragma unroll 1
        for (int b = 0; b < kOprojBlocks; ++b) {
          const uint64_t x = sw128_desc(ring_base + uint32_t(b) * kOHalfBlockBytes);
          const uint32_t a = tmem + kTmemOprojWo + 32u * uint32_t(b), sfa_b = sfa + 4u * uint32_t(b);
          const uint32_t sfb_b = sfb + kTmemOSfbBlockCols * uint32_t(b);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if (half == 0)
              mma_mxf8_ta<kLastHalf>(d, a + 8u * uint32_t(k), x + 2 * k, sfa_b, sfb_b, (b | k) != 0, uint32_t(k));
            else
              mma_mxf8_ta<2 * kLastHalf>(d, a + 8u * uint32_t(k), x + 2 * k, sfa_b, sfb_b, (b | k) != 0, uint32_t(k));
          }
        }
        tc_commit(acc_bars + 8u * uint32_t(part));
        continue;
      }
      const uint32_t d = tmem + kTmemProjAcc + uint32_t(kOHalf0) * half;
      const uint32_t image = half_in_ring(t, part, split) ? ring_base : scratch_u32 + kOBox0;
      const int nblocks = dead_half(t, part, split) ? 0 : kOprojBlocks;  // a dead half: only the commit below
#pragma unroll 1
      for (int b = 0; b < nblocks; ++b) {
        const uint64_t x = sw128_desc(image + uint32_t(b) * kOHalfBlockBytes);
        const uint32_t a = tmem + kTmemOprojWo + 32u * uint32_t(b), sfa_b = sfa + 4u * uint32_t(b);
        const uint32_t sfb_b = sfb + kTmemOSfbBlockCols * uint32_t(b) + 2u * half;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (half == 0)
            mma_mxf8_ta<kOHalf0>(d, a + 8u * uint32_t(k), x + 2 * k, sfa_b, sfb_b, (b | k) != 0, uint32_t(k));
          else
            mma_mxf8_ta<kOHalf1>(d, a + 8u * uint32_t(k), x + 2 * k, sfa_b, sfb_b, (b | k) != 0, uint32_t(k));
        }
      }
      tc_commit(acc_bars + 8u * uint32_t(part));
    }
    if (t + 1 < kOprojRounds) tc_commit(img_free);
  }
}

// The round's accumulator (lane = channel, column = token % 128) of the item, on the 16 worker warps. The two K splits
// of a tile exchange token halves: split s reduces and publishes the round's 8-token chunks [own_begin(s), own_end(s))
// (token half s) for all 128 channels (its own accumulator plus the other split's partial records, added in split
// order) and writes the other split's chunks of its accumulator as partial records, as soon as the partner's half was
// multiplied (it is multiplied first, so the records travel while the own half's image lands). Thread = channel (warp
// quadrant), group g takes the chunks c = g (mod 4) of each half, so every thread writes and reads. The reduced chunks
// are rounded to BF16, staged [token][128 channels] in shared memory and published by 16-byte multimem stores (a
// half-warp per token). After round 0 the workers release the accumulator (acc_free) once read and the staging scratch (pub_free)
// once published.
constexpr int kOwnSplit = kOHalf0 / 8;                                  // split 0: chunks [0, 8) of a round, split 1: [8, ..)
constexpr int kOwnPerThread = (kOHalf1 / 8 + kGroups - 1) / kGroups;  // chunks of one half per group: 2 / 3
__device__ __forceinline__ int round_chunks(int t) { return (round_tokens(t) + 7) / 8; }
// Chunks of split 0's token half in round t (split 1 takes the rest): 8, or 4 in a split last round.
__device__ __forceinline__ int half_chunks(int t) { return split_round(t) ? kLastHalf / 8 : kOwnSplit; }
__device__ __forceinline__ int own_begin(int split, int t) { return split == 0 ? 0 : half_chunks(t); }
__device__ __forceinline__ int own_end(int split, int t) {
  return split == 0 ? (round_chunks(t) < half_chunks(t) ? round_chunks(t) : half_chunks(t)) : round_chunks(t);
}
// ---- The split exchange through distributed shared memory (non-mega) ----
// The OPROJ stage runs in clusters of two CTAs: the two K splits of a tile (adjacent blocks). Each split writes the
// partner's chunks of its accumulator (the partner's token half, multiplied first) straight into the partner's inbox
// (st.shared::cluster) and arrives on the partner's inbox_full[t] barrier (one arrival per worker warp, release at
// cluster scope); the partner waits on it (acquire at cluster scope) and adds the chunks in split order, as the tagged
// partial records of the global exchange did (the same values and FP32 order). The inbox of round t lies in the ring's
// region past the round's O image (the ring's upper half); a split writes into it only after the partner's Wo blocks
// left the ring (peer_free: the partner's remote arrival once its Wo blocks are in tensor memory).
constexpr uint32_t kInbox = kOHalfBytes;                          // round t's inbox: kInbox + t * kInboxRound in the ring
constexpr uint32_t kInboxRound = 8u * 2u * uint32_t(kTileM) * 16u;  // [8 chunks][2 token quads][128 channels][16 B]
static_assert(kOHalfBytes == 64u * 1024u && kInbox + uint32_t(kOprojRounds) * kInboxRound <= kRingBytes,
              "the rounds' inboxes fit the ring's region past the O images");
__device__ __forceinline__ uint32_t peer_smem(uint32_t addr) {
  uint32_t rank, r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank ^ 1u));
  return r;
}
__device__ __forceinline__ void st_peer_v4(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
}
__device__ __forceinline__ void arrive_peer(uint32_t raddr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(raddr) : "memory");
}
// A wait on a local barrier completed by the partner CTA's arrivals (acquire at cluster scope: the partner's
// distributed shared memory stores before its release arrivals are visible).
template <bool kDiag>
__device__ __forceinline__ void mbar_wait_cluster(const Params &p, const Deadline<kDiag> &d, uint32_t site, uint32_t bar,
                                                  uint32_t parity) {
  for (;;) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, P1;\n\t}"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity)
                 : "memory");
    if (ok != 0) return;
    d.check(p, site, parity, bar);
  }
}
// Every thread of both CTAs of the cluster.
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
}
// reduce_publish with the exchange in distributed shared memory: inbox_full = this CTA's two round barriers (count
// kWorkerWarps each, one phase per call), peer_free = this CTA's barrier completed by the partner's Wo move (count 1).
template <bool kDiag>
__device__ __forceinline__ void reduce_publish_dsm(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                                   uint32_t tmem, const ProjItem &it, int stage, uint32_t ring_base,
                                                   uint32_t acc_bars, uint32_t acc_free, uint32_t pub_free,
                                                   uint32_t inbox_full, uint32_t peer_free, int tid, int warp,
                                                   int lane) {
  static_assert(kOprojSplits == 2 && kOprojRounds <= 2, "two K splits exchange halves, one inbox per round");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const int other = 1 - it.split;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  static_assert(kOwnPerThread * kGroups >= kOHalf1 / 8 && kOHalf1 / 8 <= 8, "every chunk of a half has a group");
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
  const uint32_t peer_inbox = peer_smem(ring_base + kInbox), peer_full = peer_smem(inbox_full);
#pragma unroll 1
  for (int t = 0; t < kOprojRounds; ++t) {
    // The partner's chunks of this thread's group (the partner's half, multiplied first) into the partner's inbox.
    {
      mbar_wait<kDiag>(p, dl, 0x712u, acc_bars, uint32_t(t) & 1u);
      tc_fence_after();
      uint32_t theirs_acc[kOwnPerThread][8];
#pragma unroll
      for (int j = 0; j < kOwnPerThread; ++j)
        tmem_ld8_nowait(col + chunk_col(t, own_begin(other, t) + group + kGroups * j), theirs_acc[j]);
      tmem_wait_ld();
      if (t == 0) mbar_wait_cluster<kDiag>(p, dl, 0x718u, peer_free, 0u);  // the partner's Wo blocks left its ring
      const uint32_t box = peer_inbox + uint32_t(t) * kInboxRound;
#pragma unroll
      for (int j = 0; j < kOwnPerThread; ++j) {
        const int c = own_begin(other, t) + group + kGroups * j;
        if (c < own_end(other, t)) {
          const uint32_t(&v)[8] = theirs_acc[j];
          const uint32_t dst = box + (uint32_t(2 * (c - own_begin(other, t))) * kTileM + uint32_t(channel)) * 16u;
          st_peer_v4(dst, v[0], v[1], v[2], v[3]);
          st_peer_v4(dst + uint32_t(kTileM) * 16u, v[4], v[5], v[6], v[7]);
        }
      }
      __syncwarp();  // (orders the warp's stores before its lane 0's release arrival)
      if (lane == 0) arrive_peer(peer_full + 8u * uint32_t(t));
    }
    // The own half's accumulator once its products are complete.
    uint32_t mine[kOwnPerThread][8];
    mbar_wait<kDiag>(p, dl, 0x713u, acc_bars + 8u, uint32_t(t) & 1u);
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j)
      tmem_ld8_nowait(col + chunk_col(t, own_begin(it.split, t) + group + kGroups * j), mine[j]);
    tmem_wait_ld();
    if (t + 1 < kOprojRounds) {
      // Every warp read the round's accumulator: the issue thread may multiply the next round into it.
      tc_fence_before();
      worker_sync();
      if (tid == 0) mbar_arrive(acc_free);
    }
    // The partner's chunks of this split: every partner warp arrived on the round's inbox barrier.
    mbar_wait_cluster<kDiag>(p, dl, 0x719u, inbox_full + 8u * uint32_t(t), 0u);
    const uint32_t inbox = ring_base + kInbox + uint32_t(t) * kInboxRound;
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j) {
      const int c = own_begin(it.split, t) + group + kGroups * j;
      if (c < own_end(it.split, t)) {
        const uint32_t src = inbox + (uint32_t(2 * (c - own_begin(it.split, t))) * kTileM + uint32_t(channel)) * 16u;
        const uint4 lo = lds_128(src), hi = lds_128(src + uint32_t(kTileM) * 16u);
        const uint32_t tw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a = __uint_as_float(mine[j][i]), theirs = __uint_as_float(tw[i]);
          out[(8 * c + i) * kTileM + channel] =
              bf16_publishable(it.split == 0 ? __fadd_rn(a, theirs) : __fadd_rn(theirs, a));
        }
      }
    }
    // Each group publishes its own chunks once its four warps staged them (all 128 channels): per chunk every thread
    // stores one 16-byte vector of the tile's 128 channels of a token's mailbox row (a half-warp covers one token's 256
    // bytes) by a multimem store, no wait for the other groups.
    group_sync(group);
    const int gtid = 32 * quad + lane;
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j) {
      const int c = own_begin(it.split, t) + group + kGroups * j;
      if (c < own_end(it.split, t)) {
        const int tr = 8 * c + gtid / 16, piece = gtid % 16;  // token of the round, its 16-byte piece
        multicast_st16(reinterpret_cast<uint64_t>(p.tp_multicast) +
                           mailbox_offset(p, stage, p.tp_rank, kRoundTokens * t + tr, it.head * kTileM + 8 * piece),
                       lds_128(smem_u32(out + tr * kTileM) + 16u * uint32_t(piece)));
      }
    }
    if (t + 1 < kOprojRounds) {
      // Every staged chunk was read (its stores issued): the producer may load the next round's own half into the scratch.
      worker_sync();
      if (tid == 0) mbar_arrive(pub_free);
      trace<kDiag>(p, 17, tid);  // diagnostics: round 0 published (its stores read the staging scratch)
    }
  }
  // The mailbox publish (multimem, system scope) completes inside the stage: one system-scope fence once every worker
  // issued its stores (mailbox layout, protocol and FINAL's polling are unchanged).
  worker_sync();
  trace<kDiag>(p, 8, tid);  // diagnostics: every mailbox store of the CTA issued (the fence follows)
  if (tid == 0) asm volatile("fence.acq_rel.sys;" ::: "memory");
}

// ---- FINAL (kFinalThreads worker threads, one token per call; two tokens per CTA past the grid) ----------
// Twelve warps (two vectors of 8 channels per thread and rank), named barrier 11.
constexpr int kFinalWarps = 12;
constexpr int kFinalThreads = kFinalWarps * 32;
static_assert(kHidden / 8 % kFinalThreads == 0 && kFinalThreads <= kWorkerThreads && kFinalWarps * 4 <= 64,
              "FINAL's vectors split evenly; its warp sums fit before the gammas");
__device__ __forceinline__ void final_sync() { asm volatile("bar.sync 11, %0;" ::"n"(kFinalThreads) : "memory"); }
constexpr int kFinalPer = kHidden / 8 / kFinalThreads;  // 2 vectors of 8 channels per thread and rank
constexpr bool kFinalPollGate = false;  // see final_token
// The FINAL inputs no stage of the call writes, issued before the FINAL stage's wait: the token's residual vectors
// (registers) and, once per CTA (gammas), the post-norm gammas into shared memory by asynchronous copies (each thread
// copies the channels it reads itself; final_token waits for them with cp_async_wait_all).
__device__ __forceinline__ void final_inputs(const Params &p, uint8_t *scratch, int token, int tid, bool gammas,
                                             uint4 (&res)[kFinalPer]) {
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGamma);
#pragma unroll
  for (int i = 0; i < kFinalPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    res[i] = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
    if (gammas) cp_async_16(gamma_smem + uint32_t(channel) * 2u, p.post_norm + channel);
  }
  if (gammas) cp_async_commit();
}
// After the FINAL stage's wait (this rank's OPROJ publish is complete): the token's vectors of every rank (the gated
// poll only with kFinalPollGate; the residual and gammas were loaded before the wait, final_inputs).
template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int token,
                                            int stage, int tid, int warp, int lane, const uint4 (&res)[kFinalPer],
                                            bool stamp = true) {
  float *warp_sq = reinterpret_cast<float *>(scratch + kWarpSq);
  constexpr int kPer = kFinalPer;
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  uint4 peer[kPer][kWorld];
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGamma);
  // Non-mega: the FINAL stage starts once this rank's OPROJ stage completed its publish (each OPROJ CTA's system-scope
  // fence precedes its exit), so the poll gate (lanes 0, 8, 16, 24 polling their first vector of every rank first: one
  // extra round trip) is off: every lane loads its vectors of every rank at once and re-polls only the missing ones.
  if (kFinalPollGate && (lane & 7) == 0) {
    for (uint32_t first = (1u << kWorld) - 1u; first;) {
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (first & (1u << r)) {
          const uint4 v = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, tid * 8));
          if (!(incomplete(v.x) || incomplete(v.y) || incomplete(v.z) || incomplete(v.w))) first &= ~(1u << r);
        }
      if (first) {
        dl.check(p, 0x600u + token, uint64_t(first), uint64_t(stage));
        __nanosleep(48);
      }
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
          peer[i][r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, (tid + i * kFinalThreads) * 8));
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
      __nanosleep(32);  // the remaining tiles are on their way: a short back-off off the L2 they land in
    }
  }
  if (stamp) trace<kDiag>(p, 21, tid);  // diagnostics: every rank's vectors observed (FINAL; id 1 keeps NORM's end)
  // Clear only the local copies (the data is in registers); three generations separate this reuse
  // from a peer's next publish into the same generation.
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%1,%1,%1};" ::"l"(
                       unicast + mailbox_offset(p, stage, r, token, channel)),
                   "r"(kEmptyPair)
                   : "memory");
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
      float lo = 0.f, hi = 0.f;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint32_t w = j == 0 ? peer[i][r].x : j == 1 ? peer[i][r].y : j == 2 ? peer[i][r].z : peer[i][r].w;
        lo = __fadd_rn(lo, bf16_lo(w));
        hi = __fadd_rn(hi, bf16_hi(w));
      }
      const __nv_bfloat162 pre =
          __floats2bfloat162_rn(__fadd_rn(lo, bf16_lo(rw[j])), __fadd_rn(hi, bf16_hi(rw[j])));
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
  cp_async_wait_all();  // this thread's gamma copies (final_inputs; a no-op for a second token)
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kFinalThreads) * 8;
    const uint4 g = lds_128(gamma_smem + uint32_t(channel) * 2u);
    const uint32_t gw[4] = {g.x, g.y, g.z, g.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 n = __floats2bfloat162_rn(
          __fmul_rn(__fmul_rn(x[i][2 * j], inv), __fadd_rn(1.f, bf16_lo(gw[j]))),
          __fmul_rn(__fmul_rn(x[i][2 * j + 1], inv), __fadd_rn(1.f, bf16_hi(gw[j]))));
      outw[j] = *reinterpret_cast<const uint32_t *>(&n);
    }
    *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
}

}  // namespace attention_b17_24::ATTENTION_NS::oproj
