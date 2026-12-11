/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// OPROJ + FINAL. OPROJ item (Wo tile of 128 channels, K half) multiplies its 8 K128 blocks of Wo by
// the MXFP8 attention output of every token (block-scaled MXF8F6F4, N = kTokens); the two K splits
// of a tile (the two CTAs of a cluster) exchange token halves through distributed shared memory,
// each adds the peer's partial (split order), rounds to BF16 and publishes its half of the tile
// into the multi-token TP4 mailbox (generation = this CTA's call count modulo 3, see params.cuh).
// One FINAL CTA per token sums the four ranks in rank order, adds the residual and applies the
// post-attention RMSNorm.
#pragma once

#include "tc_attn.cuh"

namespace mega_attention_b3_8::MEGA_ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut =
    0; // bf16 [kTokens][128 channels]: the reduced tile (after the MMAs read kActImage)
constexpr uint32_t kWarpSq =
    kOut + kTokens * kTileM * 2; // f32 [12 warps] (FINAL, after the CTA's OPROJ)
constexpr uint32_t kFinalGamma =
    kWarpSq + 48; // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kFinalGamma % 16 == 0, "the gamma copies and the sentinel row are 16-byte aligned");
static_assert(kFinalGamma + kHidden * 2 <= kQiTile, "OPROJ / FINAL scratch fits before SCORE's");
// A FINAL CTA of a row pair may start while its peer still reads its staged partials: FINAL's
// region precedes them.
static_assert(kFinalGamma + kHidden * 2 <= attn::kPairOwn,
              "FINAL's scratch precedes the row pair's exchange regions");

// OPROJ's Wo scale atoms: after ATTN's scratch (they land while ATTN runs) and after the OPROJ
// operands.
constexpr uint32_t kOWeightScale =
    kWeightScale >= attn::kGScratchEnd ? kWeightScale : attn::kGScratchEnd;
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes,
              "the Wo scale atoms fit the scratch");
static_assert(kOWeightScale >= kActScale + kOprojBlocks * kSfAtomBytes,
              "the Wo scale atoms follow the O image");

// The two K splits own token halves: split 0 the 8-token chunks [0, ceil(chunks / 2)), split 1 the
// rest.
constexpr int kChunks = kTokens / 8;
__host__ __device__ constexpr int chunk_lo(int split) { return split == 0 ? 0 : (kChunks + 1) / 2; }
__host__ __device__ constexpr int owned_chunks(int split) {
  return split == 0 ? (kChunks + 1) / 2 : kChunks / 2;
}
// The peer split's FP32 partial of this CTA's chunks, written by the peer CTA of the cluster
// (st.async): f32 [owned chunk][token half][128 channels][4 tokens] (16-byte runs per channel:
// conflict-free on both sides). After the O image's scale atoms and above every region the pair
// merge reads (kPairOwn .. the merge weights), below the Wo scale atoms: the peer writes it after
// OReady of its own split, which does not include this CTA's pair merge; at kPairStage, whose bulk
// copy completed before the peer's merge (and so before that OReady).
constexpr uint32_t kORecvAfterAct = kActScale + kOprojBlocks * kSfAtomBytes;
constexpr uint32_t kORecv = kORecvAfterAct < attn::kPairStage ? attn::kPairStage : kORecvAfterAct;
static_assert(kORecv >= attn::kPairMergeW + 1024,
              "the peer partial lies above the pair merge's regions");
__host__ __device__ constexpr uint32_t recv_bytes(int split) {
  return uint32_t(owned_chunks(split)) * 2u * uint32_t(kTileM) * 16u;
}
constexpr uint32_t kORecvBytes = recv_bytes(0); // the larger share
// Two-pass OPROJ (oproj_late_requests): the chunks of pass `pass` (chunk c = request c's 8 tokens;
// late = 0: one pass, every chunk in pass 0) and the bytes of the peer's partials of this split's
// owned chunks among them.
__host__ __device__ inline uint32_t pass_chunks(uint32_t late, int pass) {
  constexpr uint32_t kAll = (1u << kChunks) - 1u;
  return late == 0u ? (pass == 0 ? kAll : 0u) : (pass == 0 ? ~late & kAll : late & kAll);
}
__host__ __device__ inline uint32_t recv_bytes_pass(int split, uint32_t late, int pass) {
  const uint32_t own = ((1u << owned_chunks(split)) - 1u) << chunk_lo(split);
  uint32_t n = 0u;
  for (uint32_t m = own & pass_chunks(late, pass); m != 0u; m &= m - 1u)
    ++n;
  return n * 2u * uint32_t(kTileM) * 16u;
}
static_assert(kChunks == kBatch, "an 8-token chunk is one request");
static_assert(kORecv % 16 == 0 && kORecv + kORecvBytes <= kOWeightScale,
              "the peer partial fits before the Wo scales");
static_assert(kOut + kTokens * kTileM * 2 <= kActScale,
              "the staged tile precedes the peer partial");

__device__ __forceinline__ uint32_t *mt_epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_mt_epoch_offset) + cta;
}
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token,
                                                   int channel) {
  return p.tp_mt_payload_offset +
         (uint64_t((stage * kWorld + rank) * mailbox::kMtTokens + token) * kHidden + channel) * 2u;
}
__device__ __forceinline__ uint32_t sanitize(uint32_t w) {
  if ((w & 0xffffu) == mailbox::kEmpty)
    w &= 0xffff0000u;
  if ((w >> 16) == mailbox::kEmpty)
    w &= 0x0000ffffu;
  return w;
}
// A mailbox vector holds no empty sentinel (no 16-bit half equals 0x8000): t = w ^ 0x80008000 has a
// zero half exactly where w holds the sentinel, and (t - 0x00010001) & ~t & 0x80008000 is nonzero
// iff t has a zero half (a borrow out of a zero low half can only add a bit to a word already
// flagged). Three operations per word instead of a compare chain per half: the FINAL poll loop's
// turnaround, which every token's last vector waits on.
__device__ __forceinline__ uint32_t empty_halves(uint32_t w) {
  const uint32_t t = w ^ ((uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty);
  return (t - 0x00010001u) & ~t;
}
__device__ __forceinline__ bool complete_vec(uint4 v) {
  return ((empty_halves(v.x) | empty_halves(v.y) | empty_halves(v.z) | empty_halves(v.w)) &
          0x80008000u) == 0u;
}
// The mailbox publish: 16-byte multimem stores from every worker thread (one 256-byte bulk
// multicast copy per owned token row would be few, large NVLink writes, but issued one after
// another by the CTA's copy engine). A reduced value as BF16 with -0 mapped to +0: 0x8000 is the
// mailbox's empty sentinel.
__device__ __forceinline__ __nv_bfloat16 bf16_publishable(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return __bfloat16_as_ushort(b) == mailbox::kEmpty ? __ushort_as_bfloat16(0) : b;
}
__device__ __forceinline__ void multicast_store(uint64_t address, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(address),
               "r"(sanitize(v.x)), "r"(sanitize(v.y)), "r"(sanitize(v.z)), "r"(sanitize(v.w))
               : "memory");
}
// multicast_store issued only when real != 0 (a predicated instruction: the warmup run executes the
// same instructions, storing nothing).
__device__ __forceinline__ void multicast_store_if(uint64_t address, uint4 v, uint32_t real) {
  asm volatile(
      "{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %5, 0;\n\t"
      "@q multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};\n\t}" ::"l"(address),
      "r"(sanitize(v.x)), "r"(sanitize(v.y)), "r"(sanitize(v.z)), "r"(sanitize(v.w)), "r"(real)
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

__device__ __forceinline__ void prefetch_wo(const Params &p, const ProjItem &it) {
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot)
    tma_prefetch_3d(&p.tm_wo, 0, it.head * kTileM, it.block0 + b);
  prefetch_l2(p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes,
              uint32_t(it.blocks) * kSfAtomBytes);
}
// The producer lane: the item's Wo blocks (ring items from item0), then, once every CTA has merged
// its heads (OReady), the Wo scale atoms and the attention output image of the item's K blocks (TMA
// from o_out) with its scale atoms (o_sf_out, the 128x4 layout; o_sf_src: its address in
// SharedControl::late_params).
template <bool kDiag>
__device__ __forceinline__ void
produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t scratch_u32,
              const ProjItem &it, uint32_t item0, uint32_t sfa_full, uint32_t act_full,
              uint64_t epoch, uint32_t late, uint32_t pass0_done, uint32_t o_sf_src) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot) {
    const uint32_t item = item0 + uint32_t(b / kBlocksPerSlot);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_wo, 0, it.head * kTileM, it.block0 + b, ring.full_bar(item), policy);
  }
  // The Wo scale atoms (weights) at once: their scratch region (after ATTN's, PROJ's scale atoms
  // consumed by the PROJ MMAs before the item list) is free.
  mbar_arrive_expect_tx(sfa_full, sf_bytes);
  bulk_g2s(scratch_u32 + kOWeightScale,
           p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes, sf_bytes, sfa_full,
           policy);
  // The output image and its scale atoms (ATTN's scratch) once every row pair has merged this
  // split's heads (two passes: once the pass-0 rows have, then again once every row has). The image
  // holds every row; a pass reduces and publishes only its own chunks' columns (each product column
  // depends on its own row only), so pass 0's columns of rows still being merged are computed from
  // whatever those rows hold and discarded. rows (pass 1 of a two-pass call): bit r = request r's 8
  // rows are loaded (into their place of the image, 1024-aligned so the 128B swizzle matches the
  // whole box); the other rows keep stale bytes, whose product columns that pass discards.
  const uint8_t *const o_sf = reinterpret_cast<const uint8_t *>(score::lds_word64(o_sf_src)) +
                              size_t(it.block0) * kSfAtomBytes;
  auto image = [&](int counter, uint32_t site, uint32_t rows = 0u) {
    Counter::at(p.arena, counter).spin<kDiag>(p, dl, site, uint64_t(kTokens) * epoch);
    fence_proxy_async_global();
    const uint64_t keep = l2_evict_last(); // every Wo tile reads the same output blocks
    // Box 0 with the scale atoms on act_full[0] (= act_full), box 1 on act_full[1] (act_full + 8).
    for (int b = 0; b < it.blocks; b += kXqBoxBlocks) {
      const uint32_t act = act_full + 8u * uint32_t(b / kXqBoxBlocks);
      if (rows == 0u) {
        mbar_arrive_expect_tx(act,
                              uint32_t(kXqBoxBlocks * kTokens * 128) + (b == 0 ? sf_bytes : 0u));
        tma_load_3d(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128), &p.tm_o, 0, 0,
                    it.block0 + b, act, keep);
      } else {
        mbar_arrive_expect_tx(act, uint32_t(__popc(rows)) * uint32_t(kXqBoxBlocks * kRows * 128) +
                                       (b == 0 ? sf_bytes : 0u));
#pragma unroll 1
        for (uint32_t m = rows; m != 0u; m &= m - 1u) {
          const int r = __ffs(int(m)) - 1;
#pragma unroll
          for (int k = 0; k < kXqBoxBlocks; ++k)
            tma_load_3d(scratch_u32 + kActImage + uint32_t(b + k) * (kTokens * 128) +
                            uint32_t(r) * (kRows * 128),
                        &p.tm_o8, 0, kRows * r, it.block0 + b + k, act, keep);
        }
      }
      if (b == 0)
        bulk_g2s(scratch_u32 + kActScale, o_sf, sf_bytes, act, keep);
    }
  };
  if (late == 0u) {
    image(it.split ? arena::kCntOReady1 : arena::kCntOReady, 0x320u);
    return;
  }
  image(it.split ? arena::kCntOReadyEarly1 : arena::kCntOReadyEarly0, 0x321u);
  if (late_out_records(late))
    return; // (the second pass's rows: gathered from output records by the worker threads)
  // Pass 1's image once pass 0 is published: the workers' staged rows (kOut) and the image share
  // the region, and pass 0's products have read the image (their commits precede pass0_done).
  mbar_wait<kDiag>(p, dl, 0x322u, pass0_done, 0u);
  image(it.split ? arena::kCntOReady1 : arena::kCntOReady, 0x323u, late);
}

// The item's attention-output image (K-major SW128 [block][token][128 B]) and its scale atoms
// (128x4 per block) from the merge's output records (16 per (token, head)), on the 512 worker
// threads: every record of the tokens of `chunks` (bit c = request c's 8 tokens; the image's other
// rows are left as they are, their product columns unused by the pass) polled until it carries this
// call's tag, then a proxy fence for the tensor cores (the caller's worker barrier follows). Row
// pairs (a two-pass item's second pass, late_out_records): the pass waits for the long request's
// merges, microseconds after its first pass, so warp 0 first probes one record per row of the pass
// (a row's merge stores its records together) until at most kOutProbeSlack rows are pending, while
// the other warps wait at the worker barrier instead of polling every record meanwhile; then every
// thread polls its own records at full rate.
// (__noinline__: inlined, it would shift the register allocation of unrelated code.)
constexpr int kOutProbeSlack = 4;
template <bool kDiag>
__device__ __noinline__ void gather_out(const Params &p, const Deadline<kDiag> dl, uint8_t *scratch,
                                        const ProjItem it, uint32_t tag, int tid,
                                        uint32_t chunks = (1u << kChunks) - 1u) {
  constexpr int kChunkRecs =
      kRows * kOprojBlocks * 16;       // records of one 8-token chunk: [token][block][16]
  uint8_t *const arena_base = p.arena; // (once: see out_rec_at)
  static_assert(kChunkRecs % kWorkerThreads == 0, "whole records per thread");
  if (tid < 32) {
    for (;;) {
      int pend = 0;
#pragma unroll
      for (int j = 0; j < (kTokens + 31) / 32; ++j) {
        const int t = tid + 32 * j;
        const bool wait =
            t < kTokens && ((chunks >> (t / kRows)) & 1u) != 0u &&
            ld_rec(attn::out_rec_at(arena_base, t, it.block0 + kOprojBlocks - 1, 15)).w != tag;
        pend += __popc(__ballot_sync(0xffffffffu, wait));
      }
      if (pend <= kOutProbeSlack)
        break;
      dl.check(p, 0x5e1u, uint64_t(pend), tag);
    }
  }
  worker_sync();
  // One chunk at a time (a pass has few; a thread's two records of the chunk in flight together):
  // record w = tid + 512 i of chunk c is token 8 c + w / 128, head it.block0 + (w / 16) % 8, record
  // w % 16.
  constexpr int kPer = kChunkRecs / kWorkerThreads;
#pragma unroll 1
  for (uint32_t m = chunks; m != 0u; m &= m - 1u) {
    const int c = __ffs(int(m)) - 1;
    uint4 v[kPer];
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int w = tid + kWorkerThreads * i;
      v[i] = ld_rec(attn::out_rec_at(arena_base, kRows * c + w / (kOprojBlocks * 16),
                                     it.block0 + (w / 16) % kOprojBlocks, w % 16));
      pending |= v[i].w != tag ? 1u << i : 0u;
    }
    while (pending) {
      dl.check(p, 0x5e0u, pending, tag);
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        if (pending & (1u << i)) {
          const int w = tid + kWorkerThreads * i;
          v[i] = ld_rec(attn::out_rec_at(arena_base, kRows * c + w / (kOprojBlocks * 16),
                                         it.block0 + (w / 16) % kOprojBlocks, w % 16));
          if (v[i].w == tag)
            pending &= ~(1u << i);
        }
    }
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int w = tid + kWorkerThreads * i, t = kRows * c + w / (kOprojBlocks * 16),
                b = (w / 16) % kOprojBlocks, r = w % 16;
      *reinterpret_cast<uint2 *>(scratch + kActImage + b * (kTokens * 128) +
                                 sw128_offset(t, 8 * r)) = make_uint2(v[i].x, v[i].y);
      if ((r & 3) == 0)
        scratch[kActScale + b * kSfAtomBytes + sf_atom_offset(t, r >> 2)] = uint8_t(v[i].z);
    }
  }
  fence_proxy_async_shared(); // the image and its scale atoms are read by the tensor cores (async
                              // proxy)
}

// The Wo half-tile (the CTA's ring items item0 .. item0 + 3, two K128 blocks each) into tensor
// memory as the MMA's A operand, on the 16 worker warps once the CTA's ATTN left tensor memory:
// warp w copies K blocks 2 (w / 4), 2 (w / 4) + 1 of the rows of its lane quadrant (thread = weight
// row; the 128B swizzle undone by the loads).
template <bool kDiag>
__device__ __forceinline__ void stage_wo(const Params &p, const Deadline<kDiag> &dl,
                                         const Ring &ring, uint32_t tmem, uint32_t item0, int warp,
                                         int lane) {
  const int quad = warp % kGroupWarps, g = warp / kGroupWarps, row = 32 * quad + lane;
  const uint32_t item = item0 + uint32_t(g);
  const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item);
#pragma unroll 1
  for (int i = 0; i < kBlocksPerSlot; ++i) {
    const int b = kBlocksPerSlot * g + i;
    uint32_t v[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint4 c = lds_128(slot + uint32_t(i) * kBlockBytes + sw128_offset(row, 16 * j));
      v[4 * j] = c.x;
      v[4 * j + 1] = c.y;
      v[4 * j + 2] = c.z;
      v[4 * j + 3] = c.w;
    }
    tmem_st32(tmem + kTmemOprojA + uint32_t(32 * b) + (uint32_t(32 * quad) << 16), v);
  }
  tmem_wait_st();
}

// With at most 32 tokens the products are short and their single issue chain is latency-bound: four
// parts of two K blocks, each issued by its own worker warp into its own accumulator (part 0 at
// kTmemProjAcc, parts 1 .. 3 after the Wo operand, columns free once the CTA's ATTN left tensor
// memory), added in part order by the epilogue (an FP32 reassociation of the K sum). With more
// tokens two parts of four K blocks each (box 0 / box 1).
constexpr int kOprojParts =
    kTokens <= 32 ? 4 : 2; // more tokens: two parts of four K blocks (box 0 / box 1)
constexpr uint32_t kOAccHi = kTmemOprojA + 32u * uint32_t(kOprojBlocks); // 384
__host__ __device__ constexpr uint32_t part_col(int part) {
  return part == 0 ? kTmemProjAcc : kOAccHi + uint32_t(part - 1) * 32u;
}
static_assert(kOprojParts <= kMaxProjParts && (kOprojParts == 2 || kTokens <= 32) &&
                  part_col(kOprojParts - 1) + uint32_t(kTokens) <= kTmemCols,
              "the OPROJ accumulator parts fit tensor memory");
// Part p's Wo scale atoms into tensor memory (its issuing thread; issue_oproj_part with weight_sf =
// false follows on the same thread, whose tensor-core operations run in order).
template <bool kDiag>
__device__ __forceinline__ void oproj_part_weight_sf(const Params &p, const Deadline<kDiag> &dl,
                                                     uint32_t tmem, uint32_t scratch_u32,
                                                     uint32_t sfa_full, int part) {
  constexpr int kPartBlocks = kOprojBlocks / kOprojParts;
  const int b0 = kPartBlocks * part;
  mbar_wait<kDiag>(p, dl, 0x714u, sfa_full, 0u);
  tc_fence_after();
#pragma unroll
  for (int i = 0; i < kPartBlocks; ++i)
    tc_copy_sf(tmem + kTmemProjSfa + 4 * (b0 + i),
               scratch_u32 + kOWeightScale + (b0 + i) * kSfAtomBytes);
}
// Part p (one issuing thread): K blocks 2 p, 2 p + 1 (box p / 2 of the O image), committed to
// acc_bars + 8 p. kRuntimeCols: the products cover ncols columns (pass_cols; a two-pass call's
// passes), otherwise every token with a constant descriptor.
template <bool kDiag, bool kRuntimeCols = false>
__device__ __forceinline__ void
issue_oproj_part(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
                 uint32_t act_full, uint32_t sfa_full, uint32_t acc_bars, int part,
                 bool weight_sf = true, uint32_t parity = 0u, uint32_t ncols = uint32_t(kTokens)) {
  constexpr int kPartBlocks = kOprojBlocks / kOprojParts;
  const int b0 = kPartBlocks * part;
  if (weight_sf)
    oproj_part_weight_sf<kDiag>(p, dl, tmem, scratch_u32, sfa_full, part);
  mbar_wait<kDiag>(p, dl, 0x715u, act_full,
                   parity); // box 0 with every scale atom (the pass's phase)
  if (b0 >= kXqBoxBlocks)
    mbar_wait<kDiag>(p, dl, 0x716u, act_full + 8u, parity);
  tc_fence_after();
#pragma unroll
  for (int i = 0; i < kPartBlocks; ++i)
    tc_copy_sf(tmem + kTmemProjSfb + 4 * (b0 + i),
               scratch_u32 + kActScale + (b0 + i) * kSfAtomBytes);
  const uint32_t d = tmem + part_col(part);
#pragma unroll
  for (int i = 0; i < kPartBlocks; ++i) {
    const int b = b0 + i;
    const uint64_t x = sw128_desc(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if constexpr (kRuntimeCols)
        mma_mxf8_ts_n(d, tmem + kTmemOprojA + uint32_t(32 * b + 8 * k), x + 2 * k,
                      tmem + kTmemProjSfa + 4 * b, tmem + kTmemProjSfb + 4 * b, (i | k) != 0,
                      uint32_t(k), ncols);
      else
        mma_mxf8_ts<kTokens>(d, tmem + kTmemOprojA + uint32_t(32 * b + 8 * k), x + 2 * k,
                             tmem + kTmemProjSfa + 4 * b, tmem + kTmemProjSfb + 4 * b, (i | k) != 0,
                             uint32_t(k));
    }
  }
  tc_commit(acc_bars + 8u * uint32_t(part));
}
// The accumulator columns a two-pass call's pass needs (product columns 0 .. n - 1): pass 0 every
// token, pass 1 up to the last late request's 8 tokens (at least 16), so that the late pass's
// products, on the call's critical path, skip the columns of the requests after it (their pass-0
// columns are not read again).
__device__ __forceinline__ uint32_t pass_cols(uint32_t late, int pass) {
  if (pass == 0 || late == 0u)
    return uint32_t(kTokens);
  const uint32_t n = 8u * (32u - uint32_t(__clz(late))); // 8 (the last late request + 1)
  return n < 16u ? 16u : n;
}
// Columns 8 c .. 8 c + 7 of the OPROJ accumulator (this warp's lane quadrant): the parts' loads in
// flight at once and the parts added in part order.
__device__ __forceinline__ void load_oacc8(uint32_t tmem, int c, int quad, uint32_t (&v)[8]) {
  const uint32_t at = tmem + uint32_t(8 * c) + (uint32_t(32 * quad) << 16);
  uint32_t u[kOprojParts - 1][8];
  tmem_ld8_nowait(at + part_col(0), v);
#pragma unroll
  for (int j = 1; j < kOprojParts; ++j)
    tmem_ld8_nowait(at + part_col(j), u[j - 1]);
  tmem_wait_ld();
  tmem_pin8(v);
#pragma unroll
  for (int j = 1; j < kOprojParts; ++j) {
    tmem_pin8(u[j - 1]);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = __float_as_uint(__fadd_rn(__uint_as_float(v[i]), __uint_as_float(u[j - 1][i])));
  }
}

// The accumulator (lane = channel, column = token) of a finished item, on the 16 worker warps. The
// two K splits of a tile (the two CTAs of a cluster) exchange token halves through distributed
// shared memory: split s reduces and publishes the 8-token chunks [chunk_lo(s), chunk_lo(s) +
// owned_chunks(s)) of all 128 channels (its own accumulator plus the peer's partial, added in split
// order) and writes the other chunks of its accumulator into the peer's kORecv (st.async,
// completing on the peer's recv_bar, armed with recv_bytes(peer split) at the entry). The reduced
// rows are rounded to BF16, staged [token][128] in shared memory and published to the multi-token
// mailbox: whole 256-byte tile rows, one 16-byte multicast store per vector from every worker
// thread (multicast_store). Three, four, seven and eight requests run an instruction-cache warm-up
// of this epilogue (the kernel's warmup run of reduce_publish at three, four and seven,
// kOprojWarmup below at eight; at seven and eight also FINAL's, kFinalWarmup) and compile
// reduce_publish and final_token with their warm-up support; five and six requests run none and
// compile the plain reduce_publish and final_token after #else.
#if MEGA_ATTENTION_BATCH <= 4 || MEGA_ATTENTION_BATCH >= 7
// warmup (an instruction-cache warm-up of this code, worker warps kOprojParts .. 15 of a one-pass
// call, before the accumulator wait; see the caller): the same instructions, with no tensor-memory
// load, no st.async, no wait, no worker barrier and no publish; its shared-memory reads and stores
// go to the page ring (scratch - kRingBytes), which nothing reads or writes after the Wo half-tile
// was staged into tensor memory (stage_wo, before this) - its own slots.
constexpr uint32_t kWarmupRingOut = 0, kWarmupRingRecv = 65536;
static_assert(kWarmupRingOut + uint32_t(kTokens) * kTileM * 2 <= kWarmupRingRecv &&
                  kWarmupRingRecv + kORecvBytes <= kRingBytes &&
                  kWarmupRingRecv + uint32_t(kTokens) * kTileM * 2 <= kRingBytes,
              "the warmup run's staged tile, peer partial and publish loads fit the ring");
template <bool kDiag>
__device__ __forceinline__ void reduce_publish(const Params &p, const Deadline<kDiag> &dl,
                                               uint8_t *scratch, uint32_t tmem, const ProjItem &it,
                                               int stage, uint32_t recv_bar, uint32_t chunks,
                                               int tid, int warp, int lane, bool warmup = false) {
  // chunks: bit c = chunk c belongs to this pass (the others are left alone: another pass reduces
  // them).
  static_assert(kOprojSplits == 2, "two K splits exchange token halves");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(
      warmup ? scratch - kRingBytes + kWarmupRingOut : scratch + kOut);
  // This thread's token chunks c = group + kGroups j (8 tokens each).
  constexpr int kPerThread = (kChunks + kGroups - 1) / kGroups;
  const uint32_t recv =
      warmup ? smem_u32(scratch - kRingBytes + kWarmupRingRecv) : smem_u32(scratch + kORecv);
  const int lo = chunk_lo(it.split), hi = lo + owned_chunks(it.split),
            peer_lo = chunk_lo(it.split ^ 1);
  // (The caller's worker warps waited the entry's cluster arrival before TOPK: the peer's barrier
  // initialization precedes every st.async.)
  uint32_t mine[kPerThread][8];
  if (warmup) {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        mine[j][i] = 0u;
  }
  {
    // The peer's chunks first (its reduction waits for them): [chunk - peer_lo][half][128
    // channels][4 tokens].
    const uint32_t peer = uint32_t(it.split ^ 1);
    const uint32_t remote = mapa_shared(recv, peer), remote_bar = mapa_shared(recv_bar, peer);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const int c = group + kGroups * j;
      if (c < kChunks && (c < lo || c >= hi) && ((chunks >> c) & 1u) != 0u) {
        if (!warmup)
          load_oacc8(tmem, c, quad, mine[j]);
        const uint32_t(&v)[8] = mine[j];
        const int cl = c - peer_lo;
        if (!warmup) {
          st_async_128(remote + uint32_t((2 * cl * kTileM + channel) * 16),
                       make_uint4(v[0], v[1], v[2], v[3]), remote_bar);
          st_async_128(remote + uint32_t(((2 * cl + 1) * kTileM + channel) * 16),
                       make_uint4(v[4], v[5], v[6], v[7]), remote_bar);
        }
      }
    }
  }
  // This CTA's own chunks (their tensor-memory loads overlap the peer's st.async), then the peer's
  // partial.
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi && ((chunks >> c) & 1u) != 0u && !warmup)
      load_oacc8(tmem, c, quad, mine[j]);
  }
  if (!warmup)
    mbar_wait<kDiag>(p, dl, 0x331u, recv_bar, 0u);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi && ((chunks >> c) & 1u) != 0u) {
      const int cl = c - lo;
      const uint32_t(&v)[8] = mine[j];
      const uint4 o0 = lds_128(recv + uint32_t((2 * cl * kTileM + channel) * 16));
      const uint4 o1 = lds_128(recv + uint32_t(((2 * cl + 1) * kTileM + channel) * 16));
      const uint32_t r[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __uint_as_float(v[i]), b = __uint_as_float(r[i]);
        out[(8 * c + i) * kTileM + channel] =
            bf16_publishable(it.split == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a));
      }
    }
  }
  if (!warmup)
    worker_sync();
  const int t0 = 8 * lo, tokens = 8 * (hi - lo);
  {
    // One 16-byte multicast store per vector of the pass's owned tokens, from every worker thread
    // at once (no copy engine queue: a CTA's 16 or 32 bulk copies issue one after another); a
    // two-pass call's other chunks are left to their own pass. (The warmup run executes the same
    // instructions - the loop, the load, the address and the store, predicated off - but its loads
    // read its peer-partial slots, which nothing writes during the warmup run, not the staged
    // vectors: other warmup threads staged those without the worker barrier.) (kBatch <= 7 in this
    // block: three, four and seven requests, whose one-pass calls run the warmup run. Eight
    // requests reach this function only from their two-pass calls, never as a warmup run - their
    // one-pass calls run reduce_publish_dry - and keep the plain loop.)
    if constexpr (kBatch <= 7) {
      const uint32_t pub =
          warmup ? smem_u32(scratch - kRingBytes + kWarmupRingRecv) : smem_u32(out);
      const uint32_t real = warmup ? 0u : 1u;
      for (int i = tid; i < tokens * (kTileM / 8); i += kWorkerThreads) {
        const int token = t0 + i / (kTileM / 8), vec = i % (kTileM / 8);
        if (((chunks >> (token / 8)) & 1u) == 0u)
          continue;
        const uint4 value = lds_128(pub + uint32_t((token * kTileM + vec * 8) * 2));
        multicast_store_if(
            reinterpret_cast<uint64_t>(p.tp_multicast) +
                mailbox_offset(p, stage, p.tp_rank, token, it.head * kTileM + vec * 8),
            value, real);
      }
    } else {
      for (int i = tid; i < tokens * (kTileM / 8); i += kWorkerThreads) {
        const int token = t0 + i / (kTileM / 8), vec = i % (kTileM / 8);
        if (((chunks >> (token / 8)) & 1u) == 0u)
          continue;
        const uint4 value = *reinterpret_cast<const uint4 *>(out + token * kTileM + vec * 8);
        multicast_store(reinterpret_cast<uint64_t>(p.tp_multicast) +
                            mailbox_offset(p, stage, p.tp_rank, token, it.head * kTileM + vec * 8),
                        value);
      }
    }
  }
  // (FINAL's start signals - the pass's publishes are issued - are the caller's.)
}

// ---- FINAL (kFinalThreads worker threads, one half of a token) -----------------------------
// A token's two halves (channels 3072 h .. 3072 h + 3071) run on the two CTAs of a cluster: each
// polls, sums, clears and stores half of the token's vectors (half the polling and stores per CTA),
// and the halves exchange their warps' sums of squares (kFinalWarps 4-byte st.async each way) for
// the post-attention RMSNorm statistic (half 0's first).
constexpr int kFinalThreads = 384;
constexpr int kFinalWarps = kFinalThreads / 32;
// The FINAL threads hand the consumed mailbox rows to the re-poison warp (named barrier 11:
// kFinalThreads arrivals + the warp's 32 threads).
constexpr int kBarRepoison = 11;
static_assert(kFinalWarps < kWorkerWarps, "an idle worker warp re-poisons the mailbox rows");
__device__ __forceinline__ void final_repoison_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kBarRepoison), "n"(kFinalThreads + 32) : "memory");
}
static_assert(kHidden / 2 / 8 == kFinalThreads && kWarpSq + kFinalWarps * 4 <= kFinalGamma,
              "one vector per FINAL thread, the warp sums before the gammas");
__device__ __forceinline__ void final_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kFinalThreads) : "memory");
}
// Two FP32 lanes at once (add.rn.f32x2 / mul.rn.f32x2: per lane exactly add.rn.f32 / mul.rn.f32):
// FINAL's per-thread arithmetic after its last vector lands, on every token's tail.
__device__ __forceinline__ void final_add2(float &d0, float &d1, float a0, float a1) {
  asm("{\n\t.reg .b64 a, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 d, {%0, %1};\n\tadd.rn.f32x2 d, d, "
      "a;\n\t"
      "mov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(a0), "f"(a1));
}
__device__ __forceinline__ void final_mul2(float &d0, float &d1, float a0, float a1) {
  asm("{\n\t.reg .b64 a, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 d, {%0, %1};\n\tmul.rn.f32x2 d, d, "
      "a;\n\t"
      "mov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(a0), "f"(a1));
}
// The FINAL threads (tid < kFinalThreads) and, at seven and eight requests (kFinalWarmup; three and
// four requests: the FINAL threads only), as an instruction-cache warm-up, the idle worker warps
// past the re-poison warp (kFinalWarmupWarp0 .. 15, `warmup`): those enter this function at the
// same call site as the FINAL threads (so they execute the same instruction addresses) as soon as
// their CTA reaches FINAL, and run the per-thread arithmetic after the polls on synthetic register
// values (zeros; their shared-memory reads of the warp sums and gammas go to the staged OPROJ
// tile's region, kOut, which nothing writes during FINAL) - no global load or store, no
// shared-memory store, no poll, no wait, no st.async, no named-barrier operation and no arrival:
// every guarded access below is skipped for them. The FINAL threads then reach that code, right
// after their last vector lands (the wait that precedes it: the four ranks' publishes), with its
// lines in the SM's instruction cache instead of fetching them on every token's tail.
constexpr int kFinalWarmupWarp0 = kFinalWarps + 1;
static_assert(kFinalWarmupWarp0 < kWorkerWarps, "idle worker warps after the re-poison warp");
constexpr bool kFinalWarmup = kBatch >= 7;
template <bool kDiag>
__device__ __forceinline__ void
final_token(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int token, int half,
            int stage, uint64_t epoch, uint32_t recv_bar, const float *peer_sq, int tid, int warp,
            int lane, int gate, uint32_t post_eps_src) {
  const bool warmup =
      kFinalWarmup && tid >= kFinalThreads; // (warp-uniform: worker warps kFinalWarmupWarp0 ..)
  float *warp_sq = reinterpret_cast<float *>(scratch + kWarpSq);
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  const int channel = (kHidden / 2) * half + tid * 8;
  // Inputs first (they do not depend on any rank). The gammas go to shared memory by an
  // asynchronous copy (no registers held across the polls).
  uint4 peer[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r)
    peer[r] = make_uint4(0u, 0u, 0u, 0u);
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGamma) + uint32_t(tid) * 16u;
  uint4 res = make_uint4(0u, 0u, 0u, 0u);
  if (!warmup) {
    res = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
    cp_async_16(gamma_smem, p.post_norm + channel);
    cp_async_commit();
    // The half row of empty sentinels (bf16 [3072] of 0x8000) that re-poisons the consumed mailbox
    // rows by bulk copies, in the second half of FINAL's gamma region (a half token's gammas use
    // its first 6 KB).
    const uint32_t poison_smem = smem_u32(scratch + kFinalGamma) + uint32_t(kHidden / 2) * 2u;
    sts_128(poison_smem + uint32_t(tid) * 16u,
            make_uint4(kEmptyPair, kEmptyPair, kEmptyPair, kEmptyPair));
    fence_proxy_async_shared(); // read by the bulk copies (async proxy)
  }
  // Gate: every OPROJ CTA of this rank has issued its publishes of the token's pass (gate:
  // OprojDone, or OprojDone0 for a pass-0 token of a two-pass call; the peers publish at about the
  // same time). Thread 0 waits for that start signal, backed off (the FINAL CTAs wait through
  // OPROJ, whose streams full-rate polls would slow), then every lane polls its vectors at full
  // rate.
  if (!warmup) {
    if (tid == 0) {
      const uint64_t *word = Counter::at(p.arena, gate).word;
      const uint64_t target = uint64_t(kOprojItems) * epoch;
      for (uint64_t v = ld_relaxed_u64(word); v < target; v = ld_relaxed_u64(word)) {
        dl.check(p, 0x5f0u, v, target);
        __nanosleep(64);
      }
    }
    final_sync();
    uint32_t pending = (1u << kWorld) - 1u;
    while (pending) {
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (pending & (1u << r))
          peer[r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, channel));
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        if (complete_vec(peer[r]))
          pending &= ~(1u << r);
      if (pending)
        dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
    }
    // This thread holds its vectors (and wrote its part of the sentinel row): the re-poison warp
    // may clear the rows.
    final_repoison_arrive();
  }
  float x[8];
  float sq = 0.f;
  {
    const uint32_t rw[4] = {res.x, res.y, res.z, res.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float lo = 0.f, hi = 0.f;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint32_t w = j == 0 ? peer[r].x : j == 1 ? peer[r].y : j == 2 ? peer[r].z : peer[r].w;
        final_add2(lo, hi, bf16_lo(w), bf16_hi(w));
      }
      final_add2(lo, hi, bf16_lo(rw[j]), bf16_hi(rw[j]));
      const __nv_bfloat162 pre = __floats2bfloat162_rn(lo, hi);
      outw[j] = *reinterpret_cast<const uint32_t *>(&pre);
      x[2 * j] = bf16_lo(outw[j]);
      x[2 * j + 1] = bf16_hi(outw[j]);
      sq = __fmaf_rn(x[2 * j], x[2 * j], sq);
      sq = __fmaf_rn(x[2 * j + 1], x[2 * j + 1], sq);
    }
    if (!warmup)
      *reinterpret_cast<uint4 *>(p.attention_residual + size_t(token) * kHidden + channel) =
          make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
  sq = warp_sum(sq);
  // Each warp's sum goes to the peer half at once (its recv_bar was armed with the kFinalWarps
  // words at the entry), while this half's warps finish: both halves then add the same 24 warp sums
  // in the same order (half 0's twelve, then half 1's).
  if (lane == 0 && !warmup) {
    warp_sq[warp] = sq;
    const uint32_t peer_rank = uint32_t(half ^ 1);
    attn::st_async_32(mapa_shared(smem_u32(peer_sq + warp), peer_rank), __float_as_uint(sq),
                      mapa_shared(recv_bar, peer_rank));
  }
  if (!warmup)
    final_sync();
  // (The warmup warps read the same words from the staged OPROJ tile's region instead, kOut:
  // nothing writes it during FINAL.)
  const float *own_sq = warmup ? reinterpret_cast<const float *>(scratch + kOut) : warp_sq;
  const float *other_sq = warmup ? reinterpret_cast<const float *>(scratch + kOut) : peer_sq;
  float own = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w)
    own = __fadd_rn(own, own_sq[w]);
  if (!warmup)
    while (!mbar_try(recv_bar, 0u))
      dl.check(p, 0x5f8u, 0u, 0u);
  float other = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w)
    other = __fadd_rn(other, *reinterpret_cast<const volatile float *>(other_sq + w));
  const float total = half == 0 ? __fadd_rn(own, other) : __fadd_rn(other, own);
  const float inv =
      rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), __uint_as_float(lds_u32(post_eps_src))));
  if (!warmup)
    cp_async_wait_all(); // this thread's gamma copy
  {
    const uint4 g = lds_128(warmup ? smem_u32(scratch + kOut) + uint32_t(tid - kFinalThreads) * 16u
                                   : gamma_smem);
    const uint32_t gw[4] = {g.x, g.y, g.z, g.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = x[2 * j], b = x[2 * j + 1], g0 = 1.f, g1 = 1.f;
      final_mul2(a, b, inv, inv);
      final_add2(g0, g1, bf16_lo(gw[j]), bf16_hi(gw[j]));
      final_mul2(a, b, g0, g1);
      const __nv_bfloat162 n = __floats2bfloat162_rn(a, b);
      outw[j] = *reinterpret_cast<const uint32_t *>(&n);
    }
    if (!warmup)
      *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
          make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
}

#else
template <bool kDiag>
__device__ __forceinline__ void reduce_publish(const Params &p, const Deadline<kDiag> &dl,
                                               uint8_t *scratch, uint32_t tmem, const ProjItem &it,
                                               int stage, uint32_t recv_bar, uint32_t chunks,
                                               int tid, int warp, int lane) {
  // chunks: bit c = chunk c belongs to this pass (the others are left alone: another pass reduces
  // them).
  static_assert(kOprojSplits == 2, "two K splits exchange token halves");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  // This thread's token chunks c = group + kGroups j (8 tokens each).
  constexpr int kPerThread = (kChunks + kGroups - 1) / kGroups;
  const uint32_t recv = smem_u32(scratch + kORecv);
  const int lo = chunk_lo(it.split), hi = lo + owned_chunks(it.split),
            peer_lo = chunk_lo(it.split ^ 1);
  // (The caller's worker warps waited the entry's cluster arrival before TOPK: the peer's barrier
  // initialization precedes every st.async.)
  uint32_t mine[kPerThread][8];
  {
    // The peer's chunks first (its reduction waits for them): [chunk - peer_lo][half][128
    // channels][4 tokens].
    const uint32_t peer = uint32_t(it.split ^ 1);
    const uint32_t remote = mapa_shared(recv, peer), remote_bar = mapa_shared(recv_bar, peer);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const int c = group + kGroups * j;
      if (c < kChunks && (c < lo || c >= hi) && ((chunks >> c) & 1u) != 0u) {
        load_oacc8(tmem, c, quad, mine[j]);
        const uint32_t(&v)[8] = mine[j];
        const int cl = c - peer_lo;
        st_async_128(remote + uint32_t((2 * cl * kTileM + channel) * 16),
                     make_uint4(v[0], v[1], v[2], v[3]), remote_bar);
        st_async_128(remote + uint32_t(((2 * cl + 1) * kTileM + channel) * 16),
                     make_uint4(v[4], v[5], v[6], v[7]), remote_bar);
      }
    }
  }
  // This CTA's own chunks (their tensor-memory loads overlap the peer's st.async), then the peer's
  // partial.
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi && ((chunks >> c) & 1u) != 0u)
      load_oacc8(tmem, c, quad, mine[j]);
  }
  mbar_wait<kDiag>(p, dl, 0x331u, recv_bar, 0u);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi && ((chunks >> c) & 1u) != 0u) {
      const int cl = c - lo;
      const uint32_t(&v)[8] = mine[j];
      const uint4 o0 = lds_128(recv + uint32_t((2 * cl * kTileM + channel) * 16));
      const uint4 o1 = lds_128(recv + uint32_t(((2 * cl + 1) * kTileM + channel) * 16));
      const uint32_t r[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __uint_as_float(v[i]), b = __uint_as_float(r[i]);
        out[(8 * c + i) * kTileM + channel] =
            bf16_publishable(it.split == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a));
      }
    }
  }
  worker_sync();
  const int t0 = 8 * lo, tokens = 8 * (hi - lo);
  // One 16-byte multicast store per vector of the pass's owned tokens, from every worker thread at
  // once (no copy engine queue: a CTA's 16 or 32 bulk copies issue one after another); a two-pass
  // call's other chunks are left to their own pass.
  for (int i = tid; i < tokens * (kTileM / 8); i += kWorkerThreads) {
    const int token = t0 + i / (kTileM / 8), vec = i % (kTileM / 8);
    if (((chunks >> (token / 8)) & 1u) == 0u)
      continue;
    const uint4 value = *reinterpret_cast<const uint4 *>(out + token * kTileM + vec * 8);
    multicast_store(reinterpret_cast<uint64_t>(p.tp_multicast) +
                        mailbox_offset(p, stage, p.tp_rank, token, it.head * kTileM + vec * 8),
                    value);
  }
  // (FINAL's start signals - the pass's publishes are issued - are the caller's.)
}

// ---- FINAL (kFinalThreads worker threads, one half of a token) -----------------------------
// A token's two halves (channels 3072 h .. 3072 h + 3071) run on the two CTAs of a cluster: each
// polls, sums, clears and stores half of the token's vectors (half the polling and stores per CTA),
// and the halves exchange their warps' sums of squares (kFinalWarps 4-byte st.async each way) for
// the post-attention RMSNorm statistic (half 0's first).
constexpr int kFinalThreads = 384;
constexpr int kFinalWarps = kFinalThreads / 32;
// The FINAL threads hand the consumed mailbox rows to the re-poison warp (named barrier 11:
// kFinalThreads arrivals + the warp's 32 threads).
constexpr int kBarRepoison = 11;
static_assert(kFinalWarps < kWorkerWarps, "an idle worker warp re-poisons the mailbox rows");
__device__ __forceinline__ void final_repoison_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kBarRepoison), "n"(kFinalThreads + 32) : "memory");
}
static_assert(kHidden / 2 / 8 == kFinalThreads && kWarpSq + kFinalWarps * 4 <= kFinalGamma,
              "one vector per FINAL thread, the warp sums before the gammas");
__device__ __forceinline__ void final_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kFinalThreads) : "memory");
}
// Two FP32 lanes at once (add.rn.f32x2 / mul.rn.f32x2: per lane exactly add.rn.f32 / mul.rn.f32):
// FINAL's per-thread arithmetic after its last vector lands, on every token's tail.
__device__ __forceinline__ void final_add2(float &d0, float &d1, float a0, float a1) {
  asm("{\n\t.reg .b64 a, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 d, {%0, %1};\n\tadd.rn.f32x2 d, d, "
      "a;\n\t"
      "mov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(a0), "f"(a1));
}
__device__ __forceinline__ void final_mul2(float &d0, float &d1, float a0, float a1) {
  asm("{\n\t.reg .b64 a, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 d, {%0, %1};\n\tmul.rn.f32x2 d, d, "
      "a;\n\t"
      "mov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(a0), "f"(a1));
}
// post_eps_src: the bits of p.post_eps in SharedControl::late_params.
template <bool kDiag>
__device__ __forceinline__ void
final_token(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int token, int half,
            int stage, uint64_t epoch, uint32_t recv_bar, const float *peer_sq, int tid, int warp,
            int lane, int gate, uint32_t post_eps_src) {
  float *warp_sq = reinterpret_cast<float *>(scratch + kWarpSq);
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  const int channel = (kHidden / 2) * half + tid * 8;
  // Inputs first (they do not depend on any rank). The gammas go to shared memory by an
  // asynchronous copy (no registers held across the polls).
  uint4 peer[kWorld];
  const uint32_t gamma_smem = smem_u32(scratch + kFinalGamma) + uint32_t(tid) * 16u;
  const uint4 res = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
  cp_async_16(gamma_smem, p.post_norm + channel);
  cp_async_commit();
  // The half row of empty sentinels (bf16 [3072] of 0x8000) that re-poisons the consumed mailbox
  // rows by bulk copies, in the second half of FINAL's gamma region (a half token's gammas use its
  // first 6 KB).
  const uint32_t poison_smem = smem_u32(scratch + kFinalGamma) + uint32_t(kHidden / 2) * 2u;
  sts_128(poison_smem + uint32_t(tid) * 16u,
          make_uint4(kEmptyPair, kEmptyPair, kEmptyPair, kEmptyPair));
  fence_proxy_async_shared(); // read by the bulk copies (async proxy)
  // Gate: every OPROJ CTA of this rank has issued its publishes of the token's pass (gate:
  // OprojDone, or OprojDone0 for a pass-0 token of a two-pass call; the peers publish at about the
  // same time). Thread 0 waits for that start signal, backed off (the FINAL CTAs wait through
  // OPROJ, whose streams full-rate polls would slow), then every lane polls its vectors at full
  // rate.
  if (tid == 0) {
    const uint64_t *word = Counter::at(p.arena, gate).word;
    const uint64_t target = uint64_t(kOprojItems) * epoch;
    for (uint64_t v = ld_relaxed_u64(word); v < target; v = ld_relaxed_u64(word)) {
      dl.check(p, 0x5f0u, v, target);
      __nanosleep(64);
    }
  }
  final_sync();
  uint32_t pending = (1u << kWorld) - 1u;
  while (pending) {
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      if (pending & (1u << r))
        peer[r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, channel));
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      if (complete_vec(peer[r]))
        pending &= ~(1u << r);
    if (pending)
      dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
  }
  // This thread holds its vectors (and wrote its part of the sentinel row): the re-poison warp may
  // clear the rows.
  final_repoison_arrive();
  float x[8];
  float sq = 0.f;
  {
    const uint32_t rw[4] = {res.x, res.y, res.z, res.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float lo = 0.f, hi = 0.f;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const uint32_t w = j == 0 ? peer[r].x : j == 1 ? peer[r].y : j == 2 ? peer[r].z : peer[r].w;
        final_add2(lo, hi, bf16_lo(w), bf16_hi(w));
      }
      final_add2(lo, hi, bf16_lo(rw[j]), bf16_hi(rw[j]));
      const __nv_bfloat162 pre = __floats2bfloat162_rn(lo, hi);
      outw[j] = *reinterpret_cast<const uint32_t *>(&pre);
      x[2 * j] = bf16_lo(outw[j]);
      x[2 * j + 1] = bf16_hi(outw[j]);
      sq = __fmaf_rn(x[2 * j], x[2 * j], sq);
      sq = __fmaf_rn(x[2 * j + 1], x[2 * j + 1], sq);
    }
    *reinterpret_cast<uint4 *>(p.attention_residual + size_t(token) * kHidden + channel) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
  sq = warp_sum(sq);
  // Each warp's sum goes to the peer half at once (its recv_bar was armed with the kFinalWarps
  // words at the entry), while this half's warps finish: both halves then add the same 24 warp sums
  // in the same order (half 0's twelve, then half 1's).
  if (lane == 0) {
    warp_sq[warp] = sq;
    const uint32_t peer_rank = uint32_t(half ^ 1);
    attn::st_async_32(mapa_shared(smem_u32(peer_sq + warp), peer_rank), __float_as_uint(sq),
                      mapa_shared(recv_bar, peer_rank));
  }
  final_sync();
  float own = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w)
    own = __fadd_rn(own, warp_sq[w]);
  while (!mbar_try(recv_bar, 0u))
    dl.check(p, 0x5f8u, 0u, 0u);
  float other = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w)
    other = __fadd_rn(other, *reinterpret_cast<const volatile float *>(peer_sq + w));
  const float total = half == 0 ? __fadd_rn(own, other) : __fadd_rn(other, own);
  const float inv =
      rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), __uint_as_float(lds_u32(post_eps_src))));
  cp_async_wait_all(); // this thread's gamma copy
  {
    const uint4 g = lds_128(gamma_smem);
    const uint32_t gw[4] = {g.x, g.y, g.z, g.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = x[2 * j], b = x[2 * j + 1], g0 = 1.f, g1 = 1.f;
      final_mul2(a, b, inv, inv);
      final_add2(g0, g1, bf16_lo(gw[j]), bf16_hi(gw[j]));
      final_mul2(a, b, g0, g1);
      const __nv_bfloat162 n = __floats2bfloat162_rn(a, b);
      outw[j] = *reinterpret_cast<const uint32_t *>(&n);
    }
    *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
}

#endif
// Eight requests (kOprojWarmup), one-pass calls: while the item's products run (the parts' issuing
// warps 0 .. kOprojParts - 1 wait for the output image), the other worker warps run
// reduce_publish's instructions once as a warmup run (reduce_publish_dry with warmup != 0):
// reduce_publish runs once per call, right after the accumulator wait, on the path to FINAL's
// start, cold in the instruction caches. The warmup run loads nothing from global memory and polls
// nothing (no receive-barrier wait), makes no arrival and no st.async (the peer's receive barrier
// is untouched), stores nothing to the mailbox, reads tensor memory only where the products do not
// write (tmem + kOprojWarmupTmem: the Wo operand and the free columns past part 1's accumulator)
// and keeps its shared-memory stores and loads in its own slots in the ring (idle once stage_wo has
// copied the Wo half-tile into tensor memory); its worker barrier is named barrier kBarOprojWarmup
// with the warmup warps only.
constexpr bool kOprojWarmup = kBatch == 8;
constexpr int kOprojWarmupThreads = kWorkerThreads - kOprojParts * 32; // 448
constexpr int kBarOprojWarmup = 13; // (TOPK's CP4 rankers use it in an earlier phase)
constexpr uint32_t kOprojWarmupTmem =
    64; // part 0 at 128 .. (the Wo operand, read by the products), part 1 at 448 .. 511
static_assert(!kOprojWarmup ||
                  (kOprojParts == 2 && part_col(0) + kOprojWarmupTmem == kTmemOprojA &&
                   part_col(1) + kOprojWarmupTmem + 8u * uint32_t(kChunks) <= kTmemCols &&
                   part_col(1) + kOprojWarmupTmem >= part_col(1) + uint32_t(kTokens)),
              "the warmup run's tensor-memory reads miss the products' accumulators");
// (Its staged tile at the ring's base, its peer-partial reads 64 KB above it.)
constexpr uint32_t kOprojWarmupRecv = 65536;
static_assert(!kOprojWarmup || (uint32_t(kTokens) * kTileM * 2 <= kOprojWarmupRecv &&
                                kOprojWarmupRecv + kORecvBytes <= kRingBytes),
              "the warmup run's slots fit the ring");
// reduce_publish with the warmup run's predicate (warmup: see kOprojWarmup; warmup_base = the
// ring's shared address).
template <bool kDiag>
__device__ __forceinline__ void
reduce_publish_dry(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, uint32_t tmem,
                   const ProjItem &it, int stage, uint32_t recv_bar, uint32_t chunks, int tid,
                   int warp, int lane, uint32_t warmup, uint32_t warmup_base) {
  // chunks: bit c = chunk c belongs to this pass (the others are left alone: another pass reduces
  // them).
  static_assert(kOprojSplits == 2, "two K splits exchange token halves");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  const uint32_t out_u32 = warmup != 0u ? warmup_base : smem_u32(scratch + kOut);
  // This thread's token chunks c = group + kGroups j (8 tokens each).
  constexpr int kPerThread = (kChunks + kGroups - 1) / kGroups;
  const uint32_t recv = warmup != 0u ? warmup_base + kOprojWarmupRecv : smem_u32(scratch + kORecv);
  const uint32_t acc_tmem = warmup != 0u ? tmem + kOprojWarmupTmem : tmem;
  const int lo = chunk_lo(it.split), hi = lo + owned_chunks(it.split),
            peer_lo = chunk_lo(it.split ^ 1);
  uint32_t mine[kPerThread][8];
  {
    // The peer's chunks first (its reduction waits for them): [chunk - peer_lo][half][128
    // channels][4 tokens].
    const uint32_t peer = uint32_t(it.split ^ 1);
    const uint32_t remote = mapa_shared(smem_u32(scratch + kORecv), peer),
                   remote_bar = mapa_shared(recv_bar, peer);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const int c = group + kGroups * j;
      if (c < kChunks && (c < lo || c >= hi) && ((chunks >> c) & 1u) != 0u) {
        load_oacc8(acc_tmem, c, quad, mine[j]);
        const uint32_t(&v)[8] = mine[j];
        const int cl = c - peer_lo;
        if (warmup == 0u) {
          st_async_128(remote + uint32_t((2 * cl * kTileM + channel) * 16),
                       make_uint4(v[0], v[1], v[2], v[3]), remote_bar);
          st_async_128(remote + uint32_t(((2 * cl + 1) * kTileM + channel) * 16),
                       make_uint4(v[4], v[5], v[6], v[7]), remote_bar);
        }
      }
    }
  }
  // This CTA's own chunks (their tensor-memory loads overlap the peer's st.async), then the peer's
  // partial.
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi && ((chunks >> c) & 1u) != 0u)
      load_oacc8(acc_tmem, c, quad, mine[j]);
  }
  if (warmup == 0u)
    mbar_wait<kDiag>(p, dl, 0x331u, recv_bar, 0u);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi && ((chunks >> c) & 1u) != 0u) {
      const int cl = c - lo;
      const uint32_t(&v)[8] = mine[j];
      const uint4 o0 = lds_128(recv + uint32_t((2 * cl * kTileM + channel) * 16));
      const uint4 o1 = lds_128(recv + uint32_t(((2 * cl + 1) * kTileM + channel) * 16));
      const uint32_t r[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __uint_as_float(v[i]), b = __uint_as_float(r[i]);
        const __nv_bfloat16 o = bf16_publishable(it.split == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a));
        asm volatile("st.shared.b16 [%0], %1;" ::"r"(
                         out_u32 + uint32_t(((8 * c + i) * kTileM + channel) * 2)),
                     "h"(*reinterpret_cast<const unsigned short *>(&o))
                     : "memory");
      }
    }
  }
  // (The FINAL-bound worker barrier: barrier 6 of the 512 workers, or the warmup warps' own.)
  asm volatile("bar.sync %0, %1;" ::"r"(warmup != 0u ? uint32_t(kBarOprojWarmup) : 6u),
               "r"(warmup != 0u ? uint32_t(kOprojWarmupThreads) : uint32_t(kWorkerThreads))
               : "memory");
  const int t0 = 8 * lo, tokens = 8 * (hi - lo);
  // One 16-byte multicast store per vector of the pass's owned tokens, from every worker thread at
  // once.
  for (int i = tid; i < tokens * (kTileM / 8); i += kWorkerThreads) {
    const int token = t0 + i / (kTileM / 8), vec = i % (kTileM / 8);
    if (((chunks >> (token / 8)) & 1u) == 0u)
      continue;
    const uint4 value = lds_128(out_u32 + uint32_t((token * kTileM + vec * 8) * 2));
    if (warmup == 0u)
      multicast_store(reinterpret_cast<uint64_t>(p.tp_multicast) +
                          mailbox_offset(p, stage, p.tp_rank, token, it.head * kTileM + vec * 8),
                      value);
  }
  // (FINAL's start signals - the pass's publishes are issued - are the caller's.)
}

// The re-poison warp (worker warp kFinalWarps, idle in FINAL): once every FINAL thread of the half
// holds its vectors (and wrote its part of the sentinel half row), the local copies of the half's
// mailbox rows are cleared, one bulk copy of the sentinel half row per rank (6 KB each) instead of
// per-vector strong stores; three generations separate this reuse from a peer's next publish into
// the same generation. Off the FINAL threads' path (their sums, the residual and the post-attention
// norm run meanwhile).
__device__ __forceinline__ void final_repoison(const Params &p, uint8_t *scratch, int token,
                                               int half, int stage, int lane) {
  asm volatile("bar.sync %0, %1;" ::"n"(kBarRepoison), "n"(kFinalThreads + 32) : "memory");
  if (lane == 0) {
    const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
    const uint32_t poison_smem = smem_u32(scratch + kFinalGamma) + uint32_t(kHidden / 2) * 2u;
    fence_proxy_async_global(); // the FINAL threads' mailbox loads (ordered by the barrier) precede
                                // the async writes
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(
                       unicast + mailbox_offset(p, stage, r, token, (kHidden / 2) * half)),
                   "r"(poison_smem), "r"(uint32_t(kHidden))
                   : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    // The sentinel half row is read before the CTA leaves (its shared memory).
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  __syncwarp();
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS::oproj
