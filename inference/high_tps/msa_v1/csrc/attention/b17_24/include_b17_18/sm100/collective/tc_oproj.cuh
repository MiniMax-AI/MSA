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
constexpr uint32_t kOut = 0;  // bf16 [128 tokens][128 channels]: a round's reduced tile (after its MMAs read the scratch)
constexpr uint32_t kWarpSq = 0;  // f32 [12 warps] (FINAL: its own stage kernel, compact so it fits beside an OPROJ CTA)
constexpr uint32_t kFinalGamma = kWarpSq + 64;  // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma + kHidden * 2 <= kQiTile, "OPROJ / FINAL scratch fits before SCORE's");

// Per round the O image arrives as two token halves of the item's 8 K blocks (64 tokens x 8 blocks x 128 B each, rows
// past the tokens zero-filled): the partner split's half first, then the own half; round 0 takes the scratch (kOBox0)
// for the partner's half and the ring's region (once the Wo blocks moved to tensor memory) for the own half, round 1
// the reverse (the ring's region is free once round 0's products read it, the scratch once round 0 published from it).
// The round's O scale atoms (one 128x4 atom per K block) follow the scratch box.
constexpr uint32_t kOHalfBlockBytes = uint32_t(kOHalfTokens) * 128u;          // 8 KB: one K block of a half
constexpr uint32_t kOHalfBytes = uint32_t(kOprojBlocks) * kOHalfBlockBytes;  // 64 KB
constexpr uint32_t kOScale = kOHalfBytes;                                     // [block][512 B]
static_assert(kOBoxBlocks == kOprojBlocks && kOHalfTokens == 64 && 2 * kOHalfTokens == kRoundTokens,
              "OPROJ multiplies two token halves of 64 rows per round");
static_assert(kOut + kRoundTokens * kTileM * 2 <= kOHalfBytes, "the reduced tile lies inside the scratch box");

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
static_assert(kTmemOprojWo >= kTmemProjAcc + kRoundTokens && kTmemOprojWo + kOprojBlocks * 32 <= kTmemCols,
              "the Wo blocks fit tensor memory");
constexpr uint32_t kOBox0 = 0;
static_assert(kOBox0 + kOHalfBytes <= kOScale && kOBox0 % 1024 == 0, "the scratch half fits before the scales");
static_assert(kOHalfBytes <= kRingBytes, "a half fits the ring's region");
// Where (round t, part) lands: part 0 = the partner's half, part 1 = the own half.
__host__ __device__ constexpr bool image_in_ring(int t, int part) { return (t + part) % 2 == 1; }
// The token half of (round t, part) for split s: the partner's (1 - s) first, then the own (s).
__host__ __device__ constexpr int image_tokens0(int t, int part, int s) {
  return kRoundTokens * t + kOHalfTokens * (part == 0 ? 1 - s : s);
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
// Round 1 (tokens 128 .. T - 1: 8 or 16 at 17 / 18 requests, half 0 of its 128-token tile; half 1 is dead) runs beside
// round 0 rather than behind it: its live half lands in the ring's upper 64 KB (free once the Wo blocks moved to tensor
// memory; round 0's own half takes the lower 64 KB) with its O scale atoms after round 0's, right after OReady1, on its
// own barrier (act1); both splits multiply it (N = kR1N rows of the box) into their own accumulator columns past round
// 0's with their own O scale columns, right after round 0's products (committed to acc1): no round-0 accumulator read,
// image or staging release gates it. Split 1 hands its round-1 records over before its own round-0 reduce, split 0
// reduces and publishes round 1 after round 0.
constexpr int kR1Tokens = kTokens - kRoundTokens;  // 8 / 16
constexpr int kR1N = 16;                           // MMA N of round 1 (rows past T are zero-filled by the TMA box)
constexpr int kR1Chunks = (kR1Tokens + 7) / 8;     // 1 / 2: group g < kR1Chunks takes chunk g
static_assert(kOprojRounds == 2 && kR1Tokens >= 8 && kR1Tokens % 8 == 0 && kR1Tokens <= kR1N && kR1Chunks <= kGroups,
              "round 1 is one or two 8-token chunks of half 0");
static_assert(kR1N % 8 == 0 && kR1N <= kOHalfTokens, "round 1's MMA rows lie inside the box");
constexpr uint32_t kR1Image = kOHalfBytes;  // offset in the ring's region (round 0's own half takes [0, kOHalfBytes))
static_assert(kR1Image % 1024 == 0 && kR1Image + kOHalfBytes <= kRingBytes, "round 1's half fits the ring's upper half");
constexpr uint32_t kOScale1 = kOScale + kOprojBlocks * kSfAtomBytes;  // round 1's O scale atoms [block][512 B]
// OPROJ's Wo scale atoms right after round 1's O scale atoms (the OPROJ stage kernel's scratch holds nothing else: its
// compact footprint lets a FINAL CTA be resident beside it).
constexpr uint32_t kOWeightScale = kOScale1 + kOprojBlocks * kSfAtomBytes;
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes, "the Wo scale atoms fit the scratch");
// The split exchange through distributed shared memory (reduce_publish_dsm): round 0's inbox in the upper half of the
// partner half's box (free once this CTA's partner-half products are complete: the partner writes it only after this
// CTA's box_free arrival), round 1's (split 0's, kR1Chunks chunks) past the Wo scale atoms.
constexpr uint32_t kInbox0 = kOBox0 + kOHalfBytes / 2;  // [8 chunks][2 token quads][128 channels][16 B]
constexpr uint32_t kInbox1 = kOWeightScale + kOprojBlocks * kSfAtomBytes;
constexpr uint32_t kOprojScratchEnd = kInbox1 + uint32_t(kR1Chunks) * 2u * kTileM * 16u;
static_assert(kOut + kRoundTokens * kTileM * 2 <= kInbox0 && kInbox0 + uint32_t(kOHalfTokens / 8) * 2u * kTileM * 16u <= kOScale,
              "round 0's inbox lies past the reduced tile, inside the partner half's box");
static_assert(kOprojScratchEnd <= kScratchBytes, "round 1's inbox fits the scratch");
constexpr uint32_t kTmemOSfb1 = kTmemProjSfb + 4u * uint32_t(kOprojBlocks);  // 64: round 1's O scale columns
static_assert(kTmemOSfb1 + 4u * uint32_t(kOprojBlocks) <= kTmemProjAcc, "round 1's O scale columns fit");
constexpr uint32_t kTmemAcc1 = kTmemProjAcc + uint32_t(kRoundTokens);  // 224: round 1's accumulator (kR1N columns)
static_assert(kTmemAcc1 + kR1N <= kTmemOprojWo, "round 1's accumulator fits before the Wo blocks");

// The producer lane: the item's Wo blocks (ring items from item0) and their scale atoms (weights: before the stage
// wait), then, once the ATTN stage is complete (stage_wait: the persistent kernel's OReady acquire; OReady1's as well),
// round 0's attention output image of the item's K blocks by token half (TMA from o_out): the partner split's half
// (whose sums this CTA hands over) with the round's O scale atoms on act_full[0] (into the scratch, which holds nothing
// else in this stage: the persistent kernel waited until the CTA's ATTN left it), the own half on act_full[1] once the
// Wo blocks left the ring (wo_moved); then round 1's live half and its O scale atoms on act1 (see kR1Image).
template <bool kDiag>
__device__ __forceinline__ void produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint32_t scratch_u32, const ProjItem &it, uint32_t item0,
                                              uint32_t sfa_full, uint32_t act_full, uint32_t act1, uint32_t wo_moved) {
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
  stage_wait();  // every row's o_out / o_sf_out (generic stores of the ATTN stage, read by the async proxy)
  fence_proxy_async_global();
  for (int part = 0; part < 2; ++part) {
    if (part == 1) mbar_wait_lane<kDiag>(p, dl, 0x321u, wo_moved, 0u);
    const uint32_t bar = act_full + 8u * uint32_t(part);
    const uint32_t dst = half_in_ring(0, part, it.split) ? ring.base : scratch_u32 + kOBox0;
    mbar_arrive_expect_tx(bar, kOHalfBytes + (part == 0 ? sf_bytes : 0u));
    tma_load_3d(dst, &p.tm_o, 0, image_tokens0(0, part, it.split), it.block0, bar, keep);
    if (part == 0)
      bulk_g2s(scratch_u32 + kOScale, p.o_sf_out + size_t(it.block0) * kSfAtomBytes, sf_bytes, bar, keep);
  }
  // Round 1's live half (tokens 128 ..) into the ring's upper half (the Wo blocks left the ring: wo_moved above; its
  // rows were merged before the stage wait as well).
  mbar_arrive_expect_tx(act1, kOHalfBytes + sf_bytes);
  tma_load_3d(ring.base + kR1Image, &p.tm_o, 0, kRoundTokens, it.block0, act1, keep);
  bulk_g2s(scratch_u32 + kOScale1, p.o_sf_out + size_t(kHeads * kSfAtomBytes) + size_t(it.block0) * kSfAtomBytes,
           sf_bytes, act1, keep);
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

// The issuing thread of the Wo item: the scale atoms into tensor memory, then round 0 by token half (the partner's
// first, committed to acc_bars[0], then the own half, committed to acc_bars[1]) and K128 block 4 x K32 block-scaled
// MMAs (A: the block in tensor memory, B: the half's block, N = 64 tokens) into the half's 64 accumulator columns
// (token t at column t % 128), in block order (one FP32 accumulation chain per token); the round's O scale atoms hold
// its 128 tokens: half h reads its 64 rows from scale columns 2 h, 2 h + 1 of each block's four. Then round 1's live
// half (N = kR1N, its own scale and accumulator columns, the same block order), committed to acc1.
template <bool kDiag>
__device__ __forceinline__ void issue_oproj(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, uint32_t ring_base, uint32_t act_full, uint32_t act1,
                                            uint32_t sfa_full, uint32_t acc_bars, uint32_t acc1, int split) {
  const uint32_t sfa = tmem + kTmemProjSfa, sfb = tmem + kTmemProjSfb;
  mbar_wait_lane<kDiag>(p, dl, 0x710u, sfa_full, 0u);
  tc_fence_after();
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kOWeightScale + uint32_t(b) * kSfAtomBytes);
#pragma unroll 1
  for (int part = 0; part < 2; ++part) {
    mbar_wait_lane<kDiag>(p, dl, 0x711u + uint32_t(part), act_full + 8u * uint32_t(part), 0u);
    tc_fence_after();
    if (part == 0)
      for (int b = 0; b < kOprojBlocks; ++b)
        tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kOScale + uint32_t(b) * kSfAtomBytes);
    const uint32_t half = uint32_t(part == 0 ? 1 - split : split);
    const uint32_t d = tmem + kTmemProjAcc + uint32_t(kOHalfTokens) * half;
    const uint32_t image = half_in_ring(0, part, split) ? ring_base : scratch_u32 + kOBox0;
#pragma unroll 1
    for (int b = 0; b < kOprojBlocks; ++b) {
      const uint64_t x = sw128_desc(image + uint32_t(b) * kOHalfBlockBytes);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ta<kOHalfTokens>(d, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                                  sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b) + 2u * half, (b | k) != 0,
                                  uint32_t(k));
    }
    tc_commit(acc_bars + 8u * uint32_t(part));
  }
  // Round 1's live half (both splits): its scale atoms, then its products right behind round 0's.
  mbar_wait_lane<kDiag>(p, dl, 0x715u, act1, 0u);
  tc_fence_after();
  const uint32_t sfb1 = tmem + kTmemOSfb1;
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(sfb1 + 4u * uint32_t(b), scratch_u32 + kOScale1 + uint32_t(b) * kSfAtomBytes);
#pragma unroll 1
  for (int b = 0; b < kOprojBlocks; ++b) {
    const uint64_t x = sw128_desc(ring_base + kR1Image + uint32_t(b) * kOHalfBlockBytes);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8_ta<kR1N>(tmem + kTmemAcc1, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(k), x + 2 * k,
                        sfa + 4u * uint32_t(b), sfb1 + 4u * uint32_t(b), (b | k) != 0, uint32_t(k));
  }
  tc_commit(acc1);
}

// The round's accumulator (lane = channel, column = token % 128) of the item, on the 16 worker warps. The two K splits
// of a tile exchange token halves: split s reduces and publishes the round's 8-token chunks [own_begin(s), own_end(s))
// (token half s) for all 128 channels (its own accumulator plus the other split's partial records, added in split
// order) and writes the other split's chunks of its accumulator as partial records, as soon as the partner's half was
// multiplied (it is multiplied first, so the records travel while the own half's image lands). Thread = channel (warp
// quadrant), group g takes the chunks c = g (mod 4) of each half, so every thread writes and reads. The reduced chunks
// are rounded to BF16, staged [token][128 channels] in shared memory and published by 16-byte multimem stores (a
// half-warp per token). Round 1 (half 0 of tokens 128 ..: split 0's) follows on its own accumulator (acc1): split 1 writes its
// records right after round 0's partner records, split 0 reduces and publishes it after round 0 (the staging reused
// once round 0's copies read it).
constexpr int kOwnSplit = kOHalfTokens / 8;                         // split 0: chunks [0, 8) of a round, split 1: [8, ..)
constexpr int kOwnPerThread = (kOwnSplit + kGroups - 1) / kGroups;  // chunks of one half per group: 2
__device__ __forceinline__ int own_begin(int split) { return split == 0 ? 0 : kOwnSplit; }
__device__ __forceinline__ int own_end(int split) { return split == 0 ? kOwnSplit : 2 * kOwnSplit; }
// ---- The split exchange through distributed shared memory (non-mega) ----
// The OPROJ stage runs in clusters of two CTAs: the two K splits of a tile (blocks 2 q, 2 q + 1). Each split writes the
// partner's chunks of its accumulator straight into the partner's inbox (st.shared::cluster) and arrives on the
// partner's inbox_full[t] barrier (one arrival per worker warp, release at cluster scope); the partner waits on it
// (acquire at cluster scope) and adds them in split order, as the tagged partial records of the global exchange did (the
// same values and FP32 order). Round 0's inbox lies in the upper half of the partner half's box: a split writes it only
// after the partner's box_free arrival (the partner's partner-half products, which read the box, are complete).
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
// reduce_publish with the exchange in distributed shared memory: inbox_full = this CTA's two barriers (round 0, split 0's
// round 1; count kWorkerWarps each, one phase per call), box_free = completed by the partner once its box may be written
// (count 1).
template <bool kDiag>
__device__ __forceinline__ void reduce_publish_dsm(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                                   uint32_t tmem, const ProjItem &it, int stage, uint32_t acc_bars,
                                                   uint32_t acc1, uint32_t inbox_full, uint32_t box_free, int tid,
                                                   int warp, int lane) {
  static_assert(kOprojSplits == 2, "two K splits exchange halves");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const int other = 1 - it.split;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  static_assert(kOwnPerThread * kGroups == kOwnSplit, "two chunks of a half per thread");
  const uint32_t col = tmem + kTmemProjAcc + (uint32_t(32 * quad) << 16);
  const uint32_t col1 = tmem + kTmemAcc1 + (uint32_t(32 * quad) << 16);
  const int gtid = 32 * quad + lane;
  const uint32_t scr = smem_u32(scratch);
  const uint32_t peer_scr = peer_smem(scr), peer_full = peer_smem(inbox_full), peer_box = peer_smem(box_free);
  // ---- round 0: the partner's chunks (the partner's half, multiplied first) into the partner's inbox ----
  {
    mbar_wait<kDiag>(p, dl, 0x712u, acc_bars, 0u);  // the partner-half products read this CTA's box: complete
    tc_fence_after();
    if (tid == 0) arrive_peer(peer_box);  // the partner may write this CTA's round-0 inbox
    uint32_t theirs_acc[kOwnPerThread][8];
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j)
      tmem_ld8_nowait(col + uint32_t(8 * (own_begin(other) + group + kGroups * j)), theirs_acc[j]);
    tmem_wait_ld();
    mbar_wait_cluster<kDiag>(p, dl, 0x718u, box_free, 0u);  // the partner's box is free
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j) {
      const int c = group + kGroups * j;  // the chunk within the partner's half
      const uint32_t(&v)[8] = theirs_acc[j];
      const uint32_t dst = peer_scr + kInbox0 + (uint32_t(2 * c) * kTileM + uint32_t(channel)) * 16u;
      st_peer_v4(dst, v[0], v[1], v[2], v[3]);
      st_peer_v4(dst + uint32_t(kTileM) * 16u, v[4], v[5], v[6], v[7]);
    }
    __syncwarp();  // (orders the warp's stores before its lane 0's release arrival)
    if (lane == 0) arrive_peer(peer_full);
  }
  // Split 1: round 1's chunks (split 0's) into split 0's round-1 inbox, before its own round-0 reduce when round 1's
  // products are already complete, else right after it.
  auto round1_send = [&]() {
    mbar_wait<kDiag>(p, dl, 0x714u, acc1, 0u);
    tc_fence_after();
    if (group < kR1Chunks) {
      uint32_t v[8];
      tmem_ld8_nowait(col1 + uint32_t(8 * group), v);
      tmem_wait_ld();
      const uint32_t dst = peer_scr + kInbox1 + (uint32_t(2 * group) * kTileM + uint32_t(channel)) * 16u;
      st_peer_v4(dst, v[0], v[1], v[2], v[3]);
      st_peer_v4(dst + uint32_t(kTileM) * 16u, v[4], v[5], v[6], v[7]);
    }
    __syncwarp();
    if (lane == 0) arrive_peer(peer_full + 8u);
  };
  // (Warp-uniform: a lane that saw the phase complete decides for its warp; the warps decide independently.)
  const bool r1_first = it.split == 1 && __any_sync(0xffffffffu, mbar_test(acc1, 0u));
  if (r1_first) round1_send();
  // The own half's accumulator once its products are complete, plus the partner's chunks from the inbox.
  {
    uint32_t mine[kOwnPerThread][8];
    mbar_wait<kDiag>(p, dl, 0x713u, acc_bars + 8u, 0u);
    tc_fence_after();
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j)
      tmem_ld8_nowait(col + uint32_t(8 * (own_begin(it.split) + group + kGroups * j)), mine[j]);
    tmem_wait_ld();
    mbar_wait_cluster<kDiag>(p, dl, 0x719u, inbox_full, 0u);
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j) {
      const int cl = group + kGroups * j, c = own_begin(it.split) + cl;
      const uint32_t src = scr + kInbox0 + (uint32_t(2 * cl) * kTileM + uint32_t(channel)) * 16u;
      const uint4 lo = lds_128(src), hi = lds_128(src + uint32_t(kTileM) * 16u);
      const uint32_t tw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __uint_as_float(mine[j][i]), theirs = __uint_as_float(tw[i]);
        out[(8 * c + i) * kTileM + channel] =
            bf16_publishable(it.split == 0 ? __fadd_rn(a, theirs) : __fadd_rn(theirs, a));
      }
    }
    // Each group publishes its own chunks once its four warps staged them (all 128 channels).
    group_sync(group);
#pragma unroll
    for (int j = 0; j < kOwnPerThread; ++j) {
      const int c = own_begin(it.split) + group + kGroups * j;
      const int tr = 8 * c + gtid / 16, piece = gtid % 16;  // token of the round, its 16-byte piece
      multicast_st16(reinterpret_cast<uint64_t>(p.tp_multicast) +
                         mailbox_offset(p, stage, p.tp_rank, tr, it.head * kTileM + 8 * piece),
                     lds_128(smem_u32(out + tr * kTileM) + 16u * uint32_t(piece)));
    }
  }
  if (it.split == 1 && !r1_first) round1_send();
  // ---- round 1 (split 0): its chunks from acc1 plus split 1's from the round-1 inbox, staged over round 0's ----
  if (it.split == 0) {
    worker_sync();  // every round-0 store read its staged chunk
    mbar_wait<kDiag>(p, dl, 0x716u, acc1, 0u);
    tc_fence_after();
    uint32_t mine[8];
    if (group < kR1Chunks) {
      tmem_ld8_nowait(col1 + uint32_t(8 * group), mine);
      tmem_wait_ld();
    }
    mbar_wait_cluster<kDiag>(p, dl, 0x71au, inbox_full + 8u, 0u);
    if (group < kR1Chunks) {
      const uint32_t src = scr + kInbox1 + (uint32_t(2 * group) * kTileM + uint32_t(channel)) * 16u;
      const uint4 lo = lds_128(src), hi = lds_128(src + uint32_t(kTileM) * 16u);
      const uint32_t tw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        out[(8 * group + i) * kTileM + channel] =
            bf16_publishable(__fadd_rn(__uint_as_float(mine[i]), __uint_as_float(tw[i])));
    }
    group_sync(group);
    if (group < kR1Chunks) {
      const int tr = 8 * group + gtid / 16, piece = gtid % 16;  // token of round 1, its 16-byte piece
      multicast_st16(reinterpret_cast<uint64_t>(p.tp_multicast) +
                         mailbox_offset(p, stage, p.tp_rank, kRoundTokens + tr, it.head * kTileM + 8 * piece),
                     lds_128(smem_u32(out + tr * kTileM) + 16u * uint32_t(piece)));
    }
  }
  // The mailbox publish (multimem, system scope) completes inside the stage: one system-scope fence once every worker
  // issued its stores.
  worker_sync();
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
                                            int stage, int tid, int warp, int lane, const uint4 (&res)[kFinalPer]) {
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
