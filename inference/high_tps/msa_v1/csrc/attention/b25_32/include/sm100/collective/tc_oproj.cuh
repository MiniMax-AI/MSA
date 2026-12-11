/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// OPROJ + FINAL. OPROJ item (Wo tile of 128 channels, token half) multiplies the tile's 16 K128 blocks of Wo by the
// MXFP8 attention output of its 64 tokens of the round (block-scaled MXF8F6F4, one FP32 accumulation chain over K: K
// blocks 0..7 of Wo moved into tensor memory once per tile, K blocks 8..15 streamed through the scratch per job), rounds
// to BF16 and publishes its tokens' rows of the tile into the multi-token TP4 mailbox (generation = this CTA's call
// count modulo 3, see params.cuh). One FINAL CTA per token sums the four ranks in rank order, adds the residual
// and applies the post-attention RMSNorm.
#pragma once

#include "tc_attn.cuh"

namespace attention_b25_32::ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut = 0;  // bf16 [64 tokens][128 channels]: a job's reduced tile (after its products read the scratch)
// FINAL (after the CTA's OPROJ, every product and copy of it complete) keeps its warp sums and gammas from 32 KB on.
constexpr uint32_t kWarpSq = kOut + kRoundTokens * kTileM * 2;  // f32 [12 warps] (FINAL, after the CTA's OPROJ)
constexpr uint32_t kFinalGamma = kWarpSq + 64;  // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma + kHidden * 2 <= kQiTile, "OPROJ / FINAL scratch fits before SCORE's");
static_assert(attn::kGScratchEnd >= attn::kAttnScratchEnd, "the group items' scratch covers the joint items'");
// A job's O image: its 64 tokens (rows past the tokens zero-filled) x 16 K128 blocks of 128 B, as two TMA boxes of 8
// blocks (heads 0..7, 8..15); the round's O scale atoms (one 128x4 atom per K block) with the second box.
constexpr uint32_t kOHalfBlockBytes = uint32_t(kOHalfTokens) * 128u;          // 8 KB: one K block of 64 tokens
constexpr uint32_t kOHalfBytes = uint32_t(kOprojBlocks) * kOHalfBlockBytes;  // 64 KB: one box
static_assert(kOBoxBlocks == kOprojBlocks && kOHalfTokens == 64 && 2 * kOHalfTokens == kRoundTokens &&
                  2 * kOprojBlocks == kAttnBlocks,
              "OPROJ multiplies the round's two token halves of 64 rows, each over two 8-block boxes");

// Scratch of the OPROJ jobs (after the CTA's ATTN): two Wo stream buffers of two K128 blocks each (a job's K blocks 8..11,
// then 12..15), the tile's Wo scale atoms and the round's O scale atoms ([16 blocks][512 B] each). A job's reduced tile is
// staged at kOut (Wo buffer 0) once its products are complete. The O image of the job's 64 tokens lands in the ring's
// region: K blocks 0..7 from offset 0, K blocks 8..15 from kOHalfBytes.
constexpr int kWoBufs = 2;
constexpr uint32_t kWoBuf = 0;
constexpr uint32_t kWoBufBytes = uint32_t(kBlocksPerSlot) * kBlockBytes;  // 32 KB
constexpr int kWoStreamBlocks = kAttnBlocks - kOprojBlocks;               // 8: K blocks 8..15
constexpr uint32_t kOWoScale = kWoBuf + kWoBufs * kWoBufBytes;           // 64 KB
constexpr uint32_t kORoundScale = kOWoScale + kAttnBlocks * kSfAtomBytes;  // 72 KB
static_assert(kWoStreamBlocks == 2 * kWoBufs * kBlocksPerSlot, "the streamed blocks fill the two buffers twice");
static_assert(kORoundScale + kAttnBlocks * kSfAtomBytes <= kScratchBytes, "the OPROJ scratch fits");
// A job's reduced tile, bf16 [64 tokens][128 channels], is staged for its multicast stores in its own buffer past the
// scale atoms (the next job's Wo stream fill does not wait for the publish).
constexpr uint32_t kOStage = kORoundScale + kAttnBlocks * kSfAtomBytes;  // 80 KB
constexpr uint32_t kOStageBytes = uint32_t(kOHalfTokens) * kTileM * 2u;  // 16 KB
static_assert(2 * kOHalfBytes <= kRingBytes, "the job's O image fits the ring's region");
// Tensor memory of the OPROJ jobs: the 16 Wo / O scale atoms (4 columns each), the job's 64-token accumulator, then the
// tile's K blocks 0..7 of Wo (block b at kTmemOprojWo + 32 b).
constexpr uint32_t kTmemOSfa = 0;
constexpr uint32_t kTmemOSfb = kTmemOSfa + 4 * kAttnBlocks;  // 64
constexpr uint32_t kTmemOAcc = kTmemOSfb + 4 * kAttnBlocks;  // 128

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
// 16 bytes (eight BF16 values) stored to every rank's copy of a multicast address.
__device__ __forceinline__ void multimem_st_128(uint64_t address, uint4 v) {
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
// Tensor memory of the tile's K blocks 0..7 of Wo as A operands (block b at kTmemOprojWo + 32 b), after the job's scale
// columns and accumulator.
constexpr uint32_t kTmemOprojWo = 256;
static_assert(kTmemOprojWo + kOprojBlocks * 32 <= kTmemCols, "the Wo blocks fit tensor memory");
static_assert(kTmemOAcc + kOHalfTokens <= kTmemOprojWo, "the OPROJ scale columns and accumulator precede the Wo blocks");

// The producer lane over the CTA's OPROJ jobs (config.cuh oproj_job; job.split = the job's token half of the round).
// Per job, once the previous job's products are complete (img_free): a job that loads its tile (not reuse) streams the
// tile's K blocks 0..7 of Wo through the ring (4 ring items from the running index item; the workers move them into tensor
// memory and release them). Its Wo scale atoms (a new tile) and K blocks 8..11 (fill 0 of the two Wo buffers) take the
// scratch (first job: at once, the OPROJ stage kernel's scratch holds nothing else; later jobs: once the previous job's
// products are complete, img_free; the publish stages in its own buffer, kOStage); all of it ahead of the stage wait (the
// ATTN stage kernel's o_out / o_sf_out; the persistent kernel's OReady acquire per round). Then the O image of the job's
// 64 tokens: K blocks 8..15 with the round's O scale atoms on act_full[0], K blocks 0..7 on act_full[1], into the ring's
// region once the Wo blocks left it (wo_moved; a reused tile: the previous job's products read it, img_free); then K
// blocks 12..15 (fill 1) as the products of 8..11 release the buffers (wbuf_free).
// Every Wo tile of the CTA's OPROJ jobs into L2 (hints).
__device__ __forceinline__ void prefetch_wo_items(const Params &p, int cta) {
  const int jobs = oproj_jobs(cta);
  for (int k = 0; k < jobs; ++k) {
    const OprojJob j = oproj_job(cta, k);
    if (!j.reuse) {
#pragma unroll 1
      for (int b = 0; b < kAttnBlocks; b += kBlocksPerSlot) tma_prefetch_3d(&p.tm_wo, 0, j.tile * kTileM, b);
    }
  }
}
template <bool kDiag>
__device__ __forceinline__ void produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint32_t scratch_u32, int cta, uint32_t item, uint32_t sfa_full,
                                              uint32_t act_full, uint32_t wo_moved, uint32_t img_free,
                                              uint32_t pub_free, uint32_t wbuf_full, uint32_t wbuf_free) {
  // A tile's Wo blocks are read by both CTAs of its pair, its streamed blocks once per job: normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  const uint64_t keep = l2_evict_last();  // every Wo tile reads the same output blocks
  constexpr uint32_t kScaleBytes = uint32_t(kAttnBlocks) * kSfAtomBytes;
  const int jobs = oproj_jobs(cta);
  // Every Wo tile of the CTA into L2 at once (before the stage wait: weights). (The OPROJ stage kernel's ring region
  // holds no ATTN pages: the persistent kernel's page-empty waits are gone.)
  prefetch_wo_items(p, cta);
  bool attn_done = false;  // the stage wait was passed (the ATTN stage's o_out / o_sf_out)
  uint32_t loads = 0;  // tiles loaded so far (sfa_full / wo_moved phases)
#pragma unroll 1
  for (int k = 0; k < jobs; ++k) {
    const OprojJob j = oproj_job(cta, k);
    const uint32_t prev = uint32_t(k - 1) & 1u;
    if (k > 0) mbar_wait<kDiag>(p, dl, 0x326u, img_free, prev);  // the ring's image, the buffers and atoms were read
    if (!j.reuse) {
#pragma unroll 1
      for (int b = 0; b < kOprojBlocks; b += kBlocksPerSlot) {
        const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
        ring_expect(ring, item, kSlotBytes);
        tma_load_3d(slot, &p.tm_wo, 0, j.tile * kTileM, b, ring.full_bar(item), policy);
        ++item;
      }
    }
    if (!j.reuse) {
      mbar_arrive_expect_tx(sfa_full, kScaleBytes);
      bulk_g2s(scratch_u32 + kOWoScale, p.wo_sf + size_t(j.tile) * kAttnBlocks * kSfAtomBytes, kScaleBytes, sfa_full,
               policy);
      ++loads;
    }
#pragma unroll 1
    for (int w = 0; w < kWoBufs; ++w) {
      const uint32_t bar = wbuf_full + 8u * uint32_t(w);
      mbar_arrive_expect_tx(bar, kWoBufBytes);
      tma_load_3d(scratch_u32 + kWoBuf + uint32_t(w) * kWoBufBytes, &p.tm_wo, 0, j.tile * kTileM,
                  kOprojBlocks + kBlocksPerSlot * w, bar, policy);
    }
    if (!attn_done) {
      stage_wait();  // every round's o_out / o_sf_out (generic stores of the ATTN stage, read by the async proxy)
      attn_done = true;
      trace_here<kDiag>(p, 7);  // diagnostics: the stage wait passed (the persistent kernel: OReady observed)
      fence_proxy_async_global();
    }
    if (!j.reuse) mbar_wait<kDiag>(p, dl, 0x321u, wo_moved, (loads - 1u) & 1u);
    const int tok0 = kRoundTokens * j.round + kOHalfTokens * j.split;
    mbar_arrive_expect_tx(act_full, kOHalfBytes + kScaleBytes);
    tma_load_3d(ring.base + kOHalfBytes, &p.tm_o, 0, tok0, kOprojBlocks, act_full, keep);
    bulk_g2s(scratch_u32 + kORoundScale, p.o_sf_out + size_t(j.round) * (kHeads * kSfAtomBytes), kScaleBytes, act_full,
             keep);
    mbar_arrive_expect_tx(act_full + 8u, kOHalfBytes);
    tma_load_3d(ring.base, &p.tm_o, 0, tok0, 0, act_full + 8u, keep);
#pragma unroll 1
    for (int w = 0; w < kWoBufs; ++w) {
      mbar_wait<kDiag>(p, dl, 0x327u, wbuf_free + 8u * uint32_t(w), uint32_t(k) & 1u);
      const uint32_t bar = wbuf_full + 8u * uint32_t(w);
      mbar_arrive_expect_tx(bar, kWoBufBytes);
      tma_load_3d(scratch_u32 + kWoBuf + uint32_t(w) * kWoBufBytes, &p.tm_wo, 0, j.tile * kTileM,
                  kOprojBlocks + kBlocksPerSlot * (kWoBufs + w), bar, policy);
    }
  }
}

// The item's 8 Wo blocks from the ring into tensor memory (A operands: lane = weight row, column c = K bytes 4c ..
// 4c + 3 of the block): warp w copies its lane quadrant of blocks w / 4 and w / 4 + 4 (its row's 8 x 16 B, undoing
// the TMA's 128B swizzle). Every worker thread; the caller orders the stores before the MMAs and the O image and
// releases the ring items.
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

// The issuing thread over the CTA's OPROJ jobs: a job that loads its tile waits until the workers moved its K blocks 0..7
// into tensor memory (wo_moved) and copies the tile's 16 Wo scale atoms; every job but the first waits until the workers
// read the previous job's accumulator (acc_free), then copies the round's 16 O scale atoms (act_full[0]). One FP32
// accumulation chain over K per job, 4 x K32 block-scaled MMAs per K128 block (B: the block of the job's 64-token O image,
// N = 64), in the fixed order K blocks 8..11 (A: Wo fill 0 in the scratch; each buffer released by wbuf_free), 0..7 (A:
// tensor memory, act_full[1]), 12..15 (A: Wo fill 1); acc_bar, then img_free commit once every product is complete. The
// round's O scale atoms hold its 128 tokens: token half h reads its 64 rows from scale columns 2 h, 2 h + 1 of each
// block's four.
template <bool kDiag>
__device__ __forceinline__ void issue_oproj(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                            uint32_t scratch_u32, uint32_t ring_base, int cta, uint32_t act_full,
                                            uint32_t sfa_full, uint32_t wo_moved, uint32_t acc_bar, uint32_t img_free,
                                            uint32_t acc_free, uint32_t wbuf_full, uint32_t wbuf_free) {
  const uint32_t sfa = tmem + kTmemOSfa, sfb = tmem + kTmemOSfb, d = tmem + kTmemOAcc;
  const int jobs = oproj_jobs(cta);
  uint32_t loads = 0;
  // A streamed fill (buffer w, fill f: K blocks 8 + 4 f + 2 w, + 1) of the job's chain.
  auto stream_fill = [&](int w, int f, uint32_t half, bool first) {
    mbar_wait<kDiag>(p, dl, 0x716u + uint32_t(f), wbuf_full + 8u * uint32_t(w), uint32_t(f));
    tc_fence_after();
#pragma unroll 1
    for (int i = 0; i < kBlocksPerSlot; ++i) {
      const int b = kOprojBlocks + kBlocksPerSlot * (kWoBufs * f + w) + i;
      const uint64_t a = sw128_desc(scratch_u32 + kWoBuf + uint32_t(w) * kWoBufBytes + uint32_t(i) * kBlockBytes);
      const uint64_t x = sw128_desc(ring_base + kOHalfBytes + uint32_t(b - kOprojBlocks) * kOHalfBlockBytes);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_mxf8<kOHalfTokens>(d, a + 2 * kk, x + 2 * kk, sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b) + 2u * half,
                               !(first && i == 0 && kk == 0), uint32_t(kk));
    }
  };
#pragma unroll 1
  for (int k = 0; k < jobs; ++k) {
    const OprojJob j = oproj_job(cta, k);
    const uint32_t ph = uint32_t(k) & 1u, half = uint32_t(j.split);
    if (!j.reuse) {
      mbar_wait<kDiag>(p, dl, 0x748u, wo_moved, loads & 1u);
      mbar_wait<kDiag>(p, dl, 0x710u, sfa_full, loads & 1u);
      tc_fence_after();
      for (int b = 0; b < kAttnBlocks; ++b)
        tc_copy_sf(sfa + 4u * uint32_t(b), scratch_u32 + kOWoScale + uint32_t(b) * kSfAtomBytes);
      ++loads;
    }
    if (k > 0) mbar_wait<kDiag>(p, dl, 0x715u, acc_free, uint32_t(k - 1) & 1u);
    mbar_wait<kDiag>(p, dl, 0x711u, act_full, ph);
    tc_fence_after();
    for (int b = 0; b < kAttnBlocks; ++b)
      tc_copy_sf(sfb + 4u * uint32_t(b), scratch_u32 + kORoundScale + uint32_t(b) * kSfAtomBytes);
#pragma unroll 1
    for (int w = 0; w < kWoBufs; ++w) {
      stream_fill(w, 0, half, w == 0);
      tc_commit(wbuf_free + 8u * uint32_t(w));
    }
    mbar_wait<kDiag>(p, dl, 0x712u, act_full + 8u, ph);
    tc_fence_after();
#pragma unroll 1
    for (int b = 0; b < kOprojBlocks; ++b) {
      const uint64_t x = sw128_desc(ring_base + uint32_t(b) * kOHalfBlockBytes);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_mxf8_ta<kOHalfTokens>(d, tmem + kTmemOprojWo + 32u * uint32_t(b) + 8u * uint32_t(kk), x + 2 * kk,
                                  sfa + 4u * uint32_t(b), sfb + 4u * uint32_t(b) + 2u * half, true, uint32_t(kk));
    }
#pragma unroll 1
    for (int w = 0; w < kWoBufs; ++w) stream_fill(w, 1, half, false);
    tc_commit(acc_bar);
    tc_commit(img_free);
  }
}

// The job's accumulator (lane = channel, column = token of its half) on the 16 worker warps: thread = channel (warp
// quadrant), group g takes the 8-token chunks g and g + 4 of the half; the accumulator is released (acc_free) once read.
// The chunks are rounded to BF16, staged [token][128 channels] at kOut and published as one 256-byte multicast bulk
// copy per token (chunks past the tokens are neither staged nor published); the staging scratch is released (pub_free)
// once every copy read it. acc_bar / acc_free / pub_free run one phase per job.
constexpr int kHalfChunks = kOHalfTokens / 8;                       // 8
constexpr int kChunksPerGroup = kHalfChunks / kGroups;              // 2
static_assert(kChunksPerGroup * kGroups == kHalfChunks, "two chunks of a half per group");
template <bool kDiag>
__device__ __forceinline__ void publish_job(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                            uint32_t tmem, const OprojJob &job, int k, int stage, uint32_t acc_bar,
                                            uint32_t acc_free, uint32_t pub_free, int tid, int warp, int lane) {
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const int tok0 = kRoundTokens * job.round + kOHalfTokens * job.split;
  const int left = kTokens - tok0, ntok = left < 0 ? 0 : (left < kOHalfTokens ? left : kOHalfTokens);
  const int nchunks = ntok / 8;  // kTokens is a multiple of 8
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOStage);
  const uint32_t col = tmem + kTmemOAcc + (uint32_t(32 * quad) << 16);
  mbar_wait<kDiag>(p, dl, 0x713u, acc_bar, uint32_t(k) & 1u);
  tc_fence_after();
  uint32_t v[kChunksPerGroup][8];
#pragma unroll
  for (int j = 0; j < kChunksPerGroup; ++j) tmem_ld8_nowait(col + uint32_t(8 * (group + kGroups * j)), v[j]);
  tmem_wait_ld();
  tc_fence_before();
  worker_sync();  // every warp read the accumulator: the next job's products may overwrite it
  if (tid == 0) mbar_arrive(acc_free);
#pragma unroll
  for (int j = 0; j < kChunksPerGroup; ++j) {
    const int c = group + kGroups * j;
    if (c < nchunks) {
#pragma unroll
      for (int i = 0; i < 8; ++i) out[(8 * c + i) * kTileM + channel] = bf16_publishable(__uint_as_float(v[j][i]));
    }
  }
  // Each group publishes its own chunks once its four warps staged them (all 128 channels), no wait for the other
  // groups: its 128 threads store the chunks' tokens (the tile's 128 channels = 256 contiguous bytes of each token's
  // mailbox row) as 16-byte multimem stores, sixteen lanes per token (two whole rows per warp instruction).
  group_sync(group);
  {
    constexpr int kPieces = kTileM * 2 / 16;                                       // 16-byte pieces of a token's row
    constexpr int kPerThread = kChunksPerGroup * 8 * kPieces / (kGroupWarps * 32);  // 2
    static_assert(kPerThread * kGroupWarps * 32 == kChunksPerGroup * 8 * kPieces, "the group's pieces split evenly");
    const int gtid = 32 * quad + lane;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int piece = gtid + kGroupWarps * 32 * i, tg = piece / kPieces, q = piece % kPieces;
      const int c = group + kGroups * (tg / 8);
      if (c < nchunks) {
        const int tr = 8 * c + tg % 8;  // token of the half
        multimem_st_128(reinterpret_cast<uint64_t>(p.tp_multicast) +
                            mailbox_offset(p, stage, p.tp_rank, tok0 + tr, job.tile * kTileM + 8 * q),
                        lds_128(smem_u32(out + tr * kTileM + 8 * q)));
      }
    }
  }
  // Every staged chunk was read (shared-memory loads): the producer may load the next job's Wo blocks into the scratch.
  worker_sync();
  if (tid == 0) mbar_arrive(pub_free);
}

// ---- FINAL (kFinalThreads worker threads, one token per call; two tokens per CTA past the grid) ----------
// Twelve warps (two vectors of 8 channels per thread and rank), named barrier 11.
constexpr int kFinalWarps = 12;
constexpr int kFinalThreads = kFinalWarps * 32;
static_assert(kHidden / 8 % kFinalThreads == 0 && kFinalThreads <= kWorkerThreads && kFinalWarps * 4 <= 64,
              "FINAL's vectors split evenly; its warp sums fit before the gammas");
__device__ __forceinline__ void final_sync() { asm volatile("bar.sync 11, %0;" ::"n"(kFinalThreads) : "memory"); }
// The token's residual row and the post-norm gammas into shared memory by asynchronous copies (inputs of the call: the
// FINAL stage kernel issues them before its stage wait). Thread tid of kT copies exactly the vectors it reads in
// final_token (channels (tid + i kT) 8 ..), so its own cp.async wait orders them; the residual follows the gammas.
template <int kT>
__device__ __forceinline__ void final_inputs(const Params &p, uint8_t *scratch, int token, int tid, uint32_t gamma_off) {
  constexpr int kPer = kHidden / 8 / kT;
  static_assert(kPer * kT * 8 == kHidden, "the token's vectors split evenly");
  const uint32_t gamma_smem = smem_u32(scratch + gamma_off), res_smem = gamma_smem + uint32_t(kHidden) * 2u;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kT) * 8;
    cp_async_16(res_smem + uint32_t(channel) * 2u, p.layer_input + size_t(token) * kHidden + channel);
    cp_async_16(gamma_smem + uint32_t(channel) * 2u, p.post_norm + channel);
  }
  cp_async_commit();
}
// kT threads per token (thread tid of them, warp index warp among them, named barrier bar; the warp sums and the
// gammas / residual (final_inputs) at the given scratch offsets): 384 threads (12 warps) for a CTA's single token, 256
// (one half of the workers) for each of a two-token CTA's tokens at once (final_token_pair).
template <bool kDiag, int kT = kFinalThreads>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int token,
                                            int stage, int tid, int warp, int lane, uint32_t bar = 11u,
                                            uint32_t sq_off = kWarpSq, uint32_t gamma_off = kFinalGamma,
                                            bool stamp = true) {
  float *warp_sq = reinterpret_cast<float *>(scratch + sq_off);
  constexpr int kVec = kHidden / 8;  // 768 vectors per token
  constexpr int kPer = kVec / kT;    // 2 (384 threads) or 3 (256)
  static_assert(kPer * kT == kVec, "the token's vectors split evenly");
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  uint4 res[kPer], peer[kPer][kWorld];
  const uint32_t gamma_smem = smem_u32(scratch + gamma_off), res_smem = gamma_smem + uint32_t(kHidden) * 2u;
  // Every rank's vectors of this thread at once (one round trip): the FINAL stage starts once this rank's OPROJ stage
  // completed (its multicast stores delivered), so the peers' rows have normally landed as well.
#pragma unroll
  for (int i = 0; i < kPer; ++i)
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      peer[i][r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, (tid + i * kT) * 8));
  uint32_t pending = 0u;
#pragma unroll
  for (int i = 0; i < kPer; ++i)
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const uint4 v = peer[i][r];
      if (incomplete(v.x) || incomplete(v.y) || incomplete(v.z) || incomplete(v.w)) pending |= 1u << (i * kWorld + r);
    }
  if (__any_sync(0xffffffffu, pending != 0u)) {
    // A peer's rows are still on their way: lanes 0, 8, 16, 24 poll their first vector of every rank with a back-off
    // (low L2 pressure while the NVLink stores land), then every lane re-polls its pending vectors.
    if ((lane & 7) == 0) {
      for (uint32_t first = (1u << kWorld) - 1u; first;) {
        uint4 v[kWorld];
#pragma unroll
        for (int r = 0; r < kWorld; ++r)
          v[r] = (first & (1u << r)) ? ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, tid * 8))
                                     : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int r = 0; r < kWorld; ++r)
          if (!(incomplete(v[r].x) || incomplete(v[r].y) || incomplete(v[r].z) || incomplete(v[r].w)))
            first &= ~(1u << r);
        if (first) {
          dl.check(p, 0x600u + token, uint64_t(first), uint64_t(stage));
          __nanosleep(48);
        }
      }
    }
    __syncwarp();
    while (pending) {
#pragma unroll
      for (int i = 0; i < kPer; ++i)
#pragma unroll
        for (int r = 0; r < kWorld; ++r)
          if (pending & (1u << (i * kWorld + r)))
            peer[i][r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, (tid + i * kT) * 8));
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
  }
  if (stamp) trace<kDiag>(p, 18, tid);  // diagnostics: every rank's rows of the token landed (this thread's vectors)
  // Clear only the local copies (the data is in registers); three generations separate this reuse
  // from a peer's next publish into the same generation.
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kT) * 8;
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      asm volatile("st.volatile.global.v4.u32 [%0], {%1,%1,%1,%1};" ::"l"(
                       unicast + mailbox_offset(p, stage, r, token, channel)),
                   "r"(kEmptyPair)
                   : "memory");
  }
  float x[kPer][8];
  float sq = 0.f;
  cp_async_wait_all();  // this thread's residual and gamma copies (final_inputs)
#pragma unroll
  for (int i = 0; i < kPer; ++i) res[i] = lds_128(res_smem + uint32_t((tid + i * kT) * 8) * 2u);
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kT) * 8;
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
  asm volatile("bar.sync %0, %1;" ::"r"(bar), "n"(kT) : "memory");
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kT / 32; ++w) total = __fadd_rn(total, warp_sq[w]);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.post_eps));
  if (stamp) trace<kDiag>(p, 20, tid);  // diagnostics: the token's sum of squares is complete
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int channel = (tid + i * kT) * 8;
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
// A two-token FINAL CTA: warps 0..7 finish `token`, warps 8..15 `token + kFinalCtas`, concurrently (named barriers
// 12 / 13; warp sums and gamma copies per half). The tokens' outputs are those of final_token except for the grouping of
// the post-norm sum of squares (eight warps of three vectors per thread: a reassociation of that FP32 sum).
// Per half: the gammas, then the residual (bf16 [6144] each), from kFinalGamma.
constexpr int kPairHalf = kWorkerThreads / 2;
constexpr uint32_t kHalfInputs = 2u * kHidden * 2u;
// A two-token FINAL CTA's inputs (final_inputs per half; before the stage wait).
__device__ __forceinline__ void final_inputs_pair(const Params &p, uint8_t *scratch, int token, int tid) {
  const int half = tid >= kPairHalf ? 1 : 0, t = tid - half * kPairHalf;
  final_inputs<kPairHalf>(p, scratch, token + half * kFinalCtas, t, kFinalGamma + uint32_t(half) * kHalfInputs);
}
template <bool kDiag>
__device__ __forceinline__ void final_token_pair(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                                 int token, int stage, int tid, int lane) {
  constexpr int kHalf = kPairHalf;
  static_assert(kWarpSq + 2 * (kHalf / 32) * 4 <= kFinalGamma, "both halves' warp sums fit");
  static_assert(kFinalGamma + 2 * kHalfInputs <= kScratchBytes, "both halves' gammas and residuals fit the scratch");
  const int half = tid >= kHalf ? 1 : 0, t = tid - half * kHalf;
  final_token<kDiag, kHalf>(p, dl, scratch, token + half * kFinalCtas, stage, t, t >> 5, lane, 12u + uint32_t(half),
                            kWarpSq + uint32_t(half) * (kHalf / 32) * 4u, kFinalGamma + uint32_t(half) * kHalfInputs,
                            half == 1);
}

}  // namespace attention_b25_32::ATTENTION_NS::oproj
