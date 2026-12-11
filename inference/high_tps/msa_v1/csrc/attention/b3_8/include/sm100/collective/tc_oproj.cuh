/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// OPROJ + FINAL. OPROJ item (Wo tile of 128 channels, K half) multiplies its 8 K128 blocks of Wo by
// the MXFP8 attention output of every token (block-scaled MXF8F6F4, N = kTokens); the CTA of split 1
// adds split 0's partial records to its accumulator (split order), rounds to BF16 and publishes the
// tile into the multi-token TP4 mailbox (generation = this CTA's call count modulo 3, see
// params.cuh). One FINAL CTA per token sums the four ranks in rank order, adds the residual and
// applies the post-attention RMSNorm.
#pragma once

#include "tc_attn.cuh"

namespace attention_b3_8::ATTENTION_NS::oproj {

constexpr uint32_t kEmptyPair = (uint32_t(mailbox::kEmpty) << 16) | mailbox::kEmpty;
constexpr uint32_t kOut = 0;  // bf16 [kTokens][128 channels]: the reduced tile (after the MMAs read kActImage)
constexpr uint32_t kWarpSq = kOut + kTokens * kTileM * 2;  // f32 [12 warps] (FINAL, after the CTA's OPROJ)
constexpr uint32_t kFinalGamma = kWarpSq + 64;  // bf16 [6144] post-norm gammas, copied asynchronously (FINAL)
static_assert(kWarpSq + 56 <= kFinalGamma, "diag word fits");
// A FINAL CTA of a row pair may start while its peer still reads its staged partials: FINAL's region precedes them.
static_assert(kFinalGamma + kHidden * 2 <= attn::kPairOwn, "FINAL's scratch precedes the row pair's exchange regions");

// OPROJ's Wo scale atoms: after ATTN's scratch (they land while ATTN runs) and after the OPROJ operands.
constexpr uint32_t kOWeightScale = kWeightScale >= attn::kGScratchEnd ? kWeightScale : attn::kGScratchEnd;
static_assert(attn::kGScratchEnd >= attn::kAttnScratchEnd, "the group items' scratch covers the joint items'");
static_assert(kOWeightScale + kOprojBlocks * kSfAtomBytes <= kScratchBytes, "the Wo scale atoms fit the scratch");
static_assert(kOWeightScale >= kActScale + kOprojBlocks * kSfAtomBytes, "the Wo scale atoms follow the O image");

// The two K splits own token halves: split 0 the 8-token chunks [0, ceil(chunks / 2)), split 1 the rest.
constexpr int kChunks = kTokens / 8;
__host__ __device__ constexpr int chunk_lo(int split) { return split == 0 ? 0 : (kChunks + 1) / 2; }
__host__ __device__ constexpr int owned_chunks(int split) { return split == 0 ? (kChunks + 1) / 2 : kChunks / 2; }
// The peer split's FP32 partial of this CTA's chunks, written by the peer CTA of the cluster (st.async):
// f32 [owned chunk][token half][128 channels][4 tokens] (16-byte runs per channel: conflict-free on both sides).
// Between the O image's scale atoms and the Wo scale atoms (free from the end of ATTN; the peer writes it only
// after OReady, when this CTA has left ATTN and COMBINE). Row pairs: the peer writes it after OReady of its own split,
// which does not include this CTA's pair merge, so it lies above every region the merge reads (kPairOwn .. the merge
// weights): at kPairStage, whose bulk copy completed before the peer's merge (and so before that OReady).
constexpr uint32_t kORecvAfterAct = kActScale + kOprojBlocks * kSfAtomBytes;
constexpr uint32_t kORecv = kRowPair && kORecvAfterAct < attn::kPairStage ? attn::kPairStage : kORecvAfterAct;
static_assert(!kRowPair || kORecv >= attn::kPairMergeW + 1024, "the peer partial lies above the pair merge's regions");
__host__ __device__ constexpr uint32_t recv_bytes(int split) {
  return uint32_t(owned_chunks(split)) * 2u * uint32_t(kTileM) * 16u;
}
constexpr uint32_t kORecvBytes = recv_bytes(0);  // the larger share
static_assert(kORecv % 16 == 0 && kORecv + kORecvBytes <= kOWeightScale, "the peer partial fits before the Wo scales");
static_assert(kOut + kTokens * kTileM * 2 <= kActScale, "the staged tile precedes the peer partial");

__device__ __forceinline__ uint32_t *mt_epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint32_t *>(p.tp_unicast + p.tp_mt_epoch_offset) + cta;
}
__device__ __forceinline__ uint64_t mailbox_offset(const Params &p, int stage, int rank, int token, int channel) {
  return p.tp_mt_payload_offset +
         (uint64_t((stage * kWorld + rank) * mailbox::kMtTokens + token) * kHidden + channel) * 2u;
}
__device__ __forceinline__ uint32_t sanitize(uint32_t w) {
  if ((w & 0xffffu) == mailbox::kEmpty) w &= 0xffff0000u;
  if ((w >> 16) == mailbox::kEmpty) w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ bool incomplete(uint32_t w) {
  return (w & 0xffffu) == mailbox::kEmpty || (w >> 16) == mailbox::kEmpty;
}
// The mailbox publish: one 256-byte bulk multicast copy per owned token row (whole tile rows since the two splits
// own token halves: few, large NVLink writes).
constexpr bool kBulkPublish = true;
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
__device__ __forceinline__ void multicast_store(uint64_t address, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(address),
               "r"(sanitize(v.x)), "r"(sanitize(v.y)), "r"(sanitize(v.z)), "r"(sanitize(v.w))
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

// Calls whose SCORE streams few KI pages (kWoPrefetchPages over the grid: SCORE reads them from L2, prefetched during
// the front) leave HBM idle between PROJ and ATTN: the OPROJ CTAs bring their Wo half-tile and its scale atoms into L2
// then, so that the copies into shared memory during ATTN read L2 and the HBM stream of 12.6 MB stays out of the
// latency-bound ATTN / COMBINE window. (With more pages the prefetch would compete with SCORE's stream.)
constexpr int kWoPrefetchPages = 16 * kGrid;
__device__ __forceinline__ bool wo_prefetch_call(const int (&kv)[kBatch]) {
  int total = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) total += history_pages(kv[b]);
  return total <= kWoPrefetchPages;
}
__device__ __forceinline__ void prefetch_wo(const Params &p, const ProjItem &it) {
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot) tma_prefetch_3d(&p.tm_wo, 0, it.head * kTileM, it.block0 + b);
  prefetch_l2(p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes, uint32_t(it.blocks) * kSfAtomBytes);
}
// The producer lane: the item's Wo blocks (ring items from item0) and the Wo scale atoms (weights: before the stage
// kernel's griddepcontrol.wait), then (row pairs) after the wait (the TOPK_ATTN stage kernel merged every row's heads)
// the attention output image of the item's K blocks (TMA from o_out) with its scale atoms (o_sf_out, the 128x4
// layout). fenced (if not 0): the copies into shared memory wait for its phase 0.
template <bool kDiag>
__device__ __forceinline__ void produce_oproj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint32_t scratch_u32, const ProjItem &it, uint32_t item0,
                                              uint32_t sfa_full, uint32_t act_full, uint32_t fenced = 0u,
                                              bool weights = true, bool weights_only = false) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  if (weights) {
  if (fenced != 0u) mbar_wait<kDiag>(p, dl, 0x74bu, fenced, 0u);
  for (int b = 0; b < it.blocks; b += kBlocksPerSlot) {
    const uint32_t item = item0 + uint32_t(b / kBlocksPerSlot);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_wo, 0, it.head * kTileM, it.block0 + b, ring.full_bar(item), policy);
  }
  // The Wo scale atoms (weights) at once: their scratch region (after ATTN's, PROJ's scale atoms consumed by
  // the PROJ MMAs before the item list) is free.
  mbar_arrive_expect_tx(sfa_full, sf_bytes);
  bulk_g2s(scratch_u32 + kOWeightScale, p.wo_sf + (size_t(it.head) * kAttnBlocks + it.block0) * kSfAtomBytes,
           sf_bytes, sfa_full, policy);
  }
  if (weights_only) return;
  if constexpr (kOutRecords) {
    // (The output image and its scale atoms are gathered from the output records by the worker threads: gather_out.)
    (void)act_full;
    return;
  }
  // The output image and its scale atoms once every row pair has merged this split's heads (the predecessor stage).
  pdl_sync();
  trace_here<kDiag>(p, 16);  // diagnostics: the predecessor stage complete (OPROJ producer)
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_normal();  // every Wo tile reads the same output blocks (normal priority, see PROJ)
  // Box 0 with the scale atoms on act_full[0] (= act_full), box 1 on act_full[1] (act_full + 8).
  for (int b = 0; b < it.blocks; b += kXqBoxBlocks) {
    const uint32_t act = act_full + 8u * uint32_t(b / kXqBoxBlocks);
    mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128) + (b == 0 ? sf_bytes : 0u));
    tma_load_3d(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128), &p.tm_o, 0, 0, it.block0 + b, act, keep);
    if (b == 0) bulk_g2s(scratch_u32 + kActScale, p.o_sf_out + size_t(it.block0) * kSfAtomBytes, sf_bytes, act, keep);
  }
}

// The item's attention-output image (K-major SW128 [block][token][128 B]) and its scale atoms (128x4 per block) from the
// merge's output records (16 per (token, head)), on the 512 worker threads: every record read once (eight in flight per
// thread; the COMBINE stage kernel wrote them before this stage's griddepcontrol.wait), then a proxy fence for the
// tensor cores (the caller's worker barrier follows).
template <bool kDiag>
__device__ __forceinline__ void gather_out(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, const ProjItem &it,
                                           uint32_t tag, int tid) {
  constexpr int kRecs = kTokens * kOprojBlocks * 16;  // records of the item: [token][block][16]
  constexpr int kBatch8 = 8;
  static_assert(kRecs % kWorkerThreads == 0, "whole records per thread");
#pragma unroll 1
  for (int i0 = 0; i0 < kRecs; i0 += kWorkerThreads * kBatch8) {
    uint4 v[kBatch8];
#pragma unroll
    for (int i = 0; i < kBatch8; ++i) {
      const int id = i0 + tid + kWorkerThreads * i, t = id / (kOprojBlocks * 16), rest = id % (kOprojBlocks * 16);
      v[i] = id < kRecs ? ld_rec(attn::out_rec(p, t, it.block0 + rest / 16, rest % 16)) : make_uint4(0u, 0u, 0u, tag);
    }
#pragma unroll
    for (int i = 0; i < kBatch8; ++i) {
      const int id = i0 + tid + kWorkerThreads * i, t = id / (kOprojBlocks * 16), rest = id % (kOprojBlocks * 16);
      const int b = rest / 16, r = rest % 16;
      if (id >= kRecs) continue;
      *reinterpret_cast<uint2 *>(scratch + kActImage + b * (kTokens * 128) + sw128_offset(t, 8 * r)) = make_uint2(v[i].x, v[i].y);
      if ((r & 3) == 0) scratch[kActScale + b * kSfAtomBytes + sf_atom_offset(t, r >> 2)] = uint8_t(v[i].z);
    }
  }
  fence_proxy_async_shared();  // the image and its scale atoms are read by the tensor cores (async proxy)
}

// The Wo half-tile (the CTA's ring items item0 .. item0 + 3, two K128 blocks each) into tensor memory as the MMA's A
// operand, on the 16 worker warps once the CTA's ATTN left tensor memory: warp w copies K blocks 2 (w / 4), 2 (w / 4) + 1
// of the rows of its lane quadrant (thread = weight row; the 128B swizzle undone by the loads).
template <bool kDiag>
__device__ __forceinline__ void stage_wo(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                         uint32_t item0, int warp, int lane) {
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
// Row-aligned groups: the same copy on the worker warps without a COMBINE task (kStageWarp0 .. 15, while COMBINE runs):
// warp w serves lane quadrant w % 4 and the K blocks i, i + n, .. of it, where i is its index among the n stage warps of
// that quadrant.
constexpr int kStageWarp0 = (attn::kCombineTasks + kGrid - 1) / kGrid;
static_assert(!kRowAligned || kStageWarp0 + kGroupWarps <= kWorkerWarps, "every lane quadrant has a stage warp");
template <bool kDiag>
__device__ __forceinline__ void stage_wo_warps(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, uint32_t tmem,
                                               uint32_t item0, int warp, int lane) {
  const int quad = warp % kGroupWarps, row = 32 * quad + lane;
  const int first = kStageWarp0 + (quad - kStageWarp0 % kGroupWarps + kGroupWarps) % kGroupWarps;  // of this quadrant
  const int n = (kWorkerWarps - 1 - first) / kGroupWarps + 1, i = (warp - first) / kGroupWarps;
#pragma unroll 1
  for (int b = i; b < kOprojBlocks; b += n) {
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(b / kBlocksPerSlot));
    uint32_t v[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint4 c = lds_128(slot + uint32_t(b % kBlocksPerSlot) * kBlockBytes + sw128_offset(row, 16 * j));
      v[4 * j] = c.x;
      v[4 * j + 1] = c.y;
      v[4 * j + 2] = c.z;
      v[4 * j + 3] = c.w;
    }
    tmem_st32(tmem + kTmemOprojA + uint32_t(32 * b) + (uint32_t(32 * quad) << 16), v);
  }
  tmem_wait_st();
}
// The item's products (one issuing thread): Wo scale atoms, then once the O image's box 0 and its scale atoms landed
// blocks 0 .. 3 and after box 1 blocks 4 .. 7, all into one accumulator (kTmemProjAcc), committed to acc_bar.
template <bool kDiag>
__device__ __forceinline__ void issue_oproj(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem, uint32_t scratch_u32,
                                            uint32_t act_full, uint32_t sfa_full, uint32_t acc_bar) {
  mbar_wait<kDiag>(p, dl, 0x714u, sfa_full, 0u);
  tc_fence_after();
#pragma unroll 1
  for (int b = 0; b < kOprojBlocks; ++b)
    tc_copy_sf(tmem + kTmemProjSfa + 4 * b, scratch_u32 + kOWeightScale + b * kSfAtomBytes);
#pragma unroll 1
  for (int box = 0; box < kOprojBlocks / kXqBoxBlocks; ++box) {
    mbar_wait<kDiag>(p, dl, 0x715u, act_full + 8u * uint32_t(box), 0u);
    if (box == 0) trace_here<kDiag>(p, 17);  // diagnostics: the O image's box 0 landed
    tc_fence_after();
    if (box == 0) {
#pragma unroll 1
      for (int b = 0; b < kOprojBlocks; ++b)
        tc_copy_sf(tmem + kTmemProjSfb + 4 * b, scratch_u32 + kActScale + b * kSfAtomBytes);
    }
#pragma unroll 1
    for (int b = kXqBoxBlocks * box; b < kXqBoxBlocks * (box + 1); ++b) {
      const uint64_t x = sw128_desc(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128));
#pragma unroll
      for (int k = 0; k < 4; ++k)
        mma_mxf8_ts<kTokens>(tmem + kTmemProjAcc, tmem + kTmemOprojA + uint32_t(32 * b + 8 * k), x + 2 * k,
                             tmem + kTmemProjSfa + 4 * b, tmem + kTmemProjSfb + 4 * b, (b | k) != 0, uint32_t(k));
    }
  }
  tc_commit(acc_bar);
}

// With at most 32 tokens the products are short and their single issue chain is latency-bound: four parts of two K
// blocks, each issued by its own worker warp into its own accumulator (part 0 at kTmemProjAcc, parts 1 .. 3 after the Wo
// operand, columns free once the CTA's ATTN left tensor memory), added in part order by the epilogue (an FP32
// reassociation of the K sum). With more tokens one chain (issue_oproj, one accumulator).
constexpr int kOprojParts = kTokens <= 32 ? 4 : 2;  // more tokens: two parts of four K blocks (box 0 / box 1)
constexpr uint32_t kOAccHi = kTmemOprojA + 32u * uint32_t(kOprojBlocks);  // 384
__host__ __device__ constexpr uint32_t part_col(int part) {
  return part == 0 ? kTmemProjAcc : kOAccHi + uint32_t(part - 1) * 32u;
}
static_assert(kOprojParts == 1 ||
                  (kOprojParts <= kMaxProjParts && (kOprojParts == 2 || kTokens <= 32) &&
                   part_col(kOprojParts - 1) + uint32_t(kTokens) <= kTmemCols),
              "the OPROJ accumulator parts fit tensor memory");
// Part p's Wo scale atoms into tensor memory (its issuing thread; issue_oproj_part with weight_sf = false follows on the
// same thread, whose tensor-core operations run in order).
template <bool kDiag>
__device__ __forceinline__ void oproj_part_weight_sf(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                                     uint32_t scratch_u32, uint32_t sfa_full, int part) {
  constexpr int kPartBlocks = kOprojBlocks / (kOprojParts > 1 ? kOprojParts : 1);
  const int b0 = kPartBlocks * part;
  mbar_wait<kDiag>(p, dl, 0x714u, sfa_full, 0u);
  tc_fence_after();
#pragma unroll
  for (int i = 0; i < kPartBlocks; ++i)
    tc_copy_sf(tmem + kTmemProjSfa + 4 * (b0 + i), scratch_u32 + kOWeightScale + (b0 + i) * kSfAtomBytes);
}
// Part p (one issuing thread): K blocks 2 p, 2 p + 1 (box p / 2 of the O image), committed to acc_bars + 8 p.
template <bool kDiag>
__device__ __forceinline__ void issue_oproj_part(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                                 uint32_t scratch_u32, uint32_t act_full, uint32_t sfa_full,
                                                 uint32_t acc_bars, int part, bool weight_sf = true) {
  constexpr int kPartBlocks = kOprojBlocks / (kOprojParts > 1 ? kOprojParts : 1);
  const int b0 = kPartBlocks * part;
  if (weight_sf) oproj_part_weight_sf<kDiag>(p, dl, tmem, scratch_u32, sfa_full, part);
  mbar_wait<kDiag>(p, dl, 0x715u, act_full, 0u);  // box 0 with every scale atom
  if (part == 0) trace_here<kDiag>(p, 17);  // diagnostics: the O image's box 0 landed
  if (b0 >= kXqBoxBlocks) mbar_wait<kDiag>(p, dl, 0x716u, act_full + 8u, 0u);
  tc_fence_after();
#pragma unroll
  for (int i = 0; i < kPartBlocks; ++i)
    tc_copy_sf(tmem + kTmemProjSfb + 4 * (b0 + i), scratch_u32 + kActScale + (b0 + i) * kSfAtomBytes);
  const uint32_t d = tmem + part_col(part);
#pragma unroll
  for (int i = 0; i < kPartBlocks; ++i) {
    const int b = b0 + i;
    const uint64_t x = sw128_desc(scratch_u32 + kActImage + uint32_t(b) * (kTokens * 128));
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_mxf8_ts<kTokens>(d, tmem + kTmemOprojA + uint32_t(32 * b + 8 * k), x + 2 * k, tmem + kTmemProjSfa + 4 * b,
                           tmem + kTmemProjSfb + 4 * b, (i | k) != 0, uint32_t(k));
  }
  tc_commit(acc_bars + 8u * uint32_t(part));
}
// Columns 8 c .. 8 c + 7 of the OPROJ accumulator (this warp's lane quadrant): one accumulator, or the parts' loads
// in flight at once and the parts added in part order.
__device__ __forceinline__ void load_oacc8(uint32_t tmem, int c, int quad, uint32_t (&v)[8]) {
  if constexpr (kOprojParts == 1) {
    proj::load_acc8(tmem, 1, c, quad, v);
  } else {
    const uint32_t at = tmem + uint32_t(8 * c) + (uint32_t(32 * quad) << 16);
    uint32_t u[kOprojParts > 1 ? kOprojParts - 1 : 1][8];
    tmem_ld8_nowait(at + part_col(0), v);
#pragma unroll
    for (int j = 1; j < kOprojParts; ++j) tmem_ld8_nowait(at + part_col(j), u[j - 1]);
    tmem_wait_ld();
    tmem_pin8(v);
#pragma unroll
    for (int j = 1; j < kOprojParts; ++j) {
      tmem_pin8(u[j - 1]);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = __float_as_uint(__fadd_rn(__uint_as_float(v[i]), __uint_as_float(u[j - 1][i])));
    }
  }
}

// The accumulator (lane = channel, column = token) of a finished item, on the 16 worker warps. The two K
// splits of a tile (the two CTAs of a cluster) exchange token halves through distributed shared memory: split s
// reduces and publishes the 8-token chunks [chunk_lo(s), chunk_lo(s) + owned_chunks(s)) of all 128 channels (its
// own accumulator plus the peer's partial, added in split order) and writes the other chunks of its accumulator
// into the peer's kORecv (st.async, completing on the peer's recv_bar, armed with recv_bytes(peer split) at the
// entry). The reduced rows are rounded to BF16, staged [token][128] in shared memory and published to the
// multi-token mailbox: whole 256-byte tile rows (one bulk copy per token with many tokens).
template <bool kDiag>
__device__ __forceinline__ void reduce_publish(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                               uint32_t tmem, const ProjItem &it, int stage, uint32_t recv_bar,
                                               int tid, int warp, int lane) {
  static_assert(kOprojSplits == 2, "two K splits exchange token halves");
  const int quad = warp % kGroupWarps, channel = 32 * quad + lane, group = warp / kGroupWarps;
  __nv_bfloat16 *out = reinterpret_cast<__nv_bfloat16 *>(scratch + kOut);
  // This thread's token chunks c = group + kGroups j (8 tokens each).
  constexpr int kPerThread = (kChunks + kGroups - 1) / kGroups;
  const uint32_t recv = smem_u32(scratch + kORecv);
  const int lo = chunk_lo(it.split), hi = lo + owned_chunks(it.split), peer_lo = chunk_lo(it.split ^ 1);
  // (The caller's worker warps waited the entry's cluster arrival, after NORM or, with row pairs, before TOPK: the
  // peer's barrier initialization precedes every st.async.)
  // With one accumulator every chunk of this thread's columns is loaded at once (all loads in flight, one wait).
  uint32_t mine[kPerThread][8];
  if constexpr (kOprojParts == 1) {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const int c = group + kGroups * j;
      if (c < kChunks) tmem_ld8_nowait(tmem + kTmemProjAcc + uint32_t(8 * c) + (uint32_t(32 * quad) << 16), mine[j]);
    }
    tmem_wait_ld();
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) tmem_pin8(mine[j]);
  }
  {
    // The peer's chunks first (its reduction waits for them): [chunk - peer_lo][half][128 channels][4 tokens].
    const uint32_t peer = uint32_t(it.split ^ 1);
    const uint32_t remote = mapa_shared(recv, peer), remote_bar = mapa_shared(recv_bar, peer);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const int c = group + kGroups * j;
      if (c < kChunks && (c < lo || c >= hi)) {
        if constexpr (kOprojParts != 1) load_oacc8(tmem, c, quad, mine[j]);
        const uint32_t(&v)[8] = mine[j];
        const int cl = c - peer_lo;
        st_async_128(remote + uint32_t((2 * cl * kTileM + channel) * 16), make_uint4(v[0], v[1], v[2], v[3]), remote_bar);
        st_async_128(remote + uint32_t(((2 * cl + 1) * kTileM + channel) * 16), make_uint4(v[4], v[5], v[6], v[7]),
                     remote_bar);
      }
    }
  }
  // This CTA's own chunks (with parts: their tensor-memory loads overlap the peer's st.async), then the peer's partial.
  if constexpr (kOprojParts != 1) {
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
      const int c = group + kGroups * j;
      if (c >= lo && c < hi) load_oacc8(tmem, c, quad, mine[j]);
    }
  }
  mbar_wait<kDiag>(p, dl, 0x331u, recv_bar, 0u);
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int c = group + kGroups * j;
    if (c >= lo && c < hi) {
      const int cl = c - lo;
      const uint32_t(&v)[8] = mine[j];
      const uint4 o0 = lds_128(recv + uint32_t((2 * cl * kTileM + channel) * 16));
      const uint4 o1 = lds_128(recv + uint32_t(((2 * cl + 1) * kTileM + channel) * 16));
      const uint32_t r[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = __uint_as_float(v[i]), b = __uint_as_float(r[i]);
        out[(8 * c + i) * kTileM + channel] = bf16_publishable(it.split == 0 ? __fadd_rn(a, b) : __fadd_rn(b, a));
      }
    }
  }
  if constexpr (kBulkPublish) fence_proxy_async_shared();  // the staged rows are read by the bulk copies (async proxy)
  worker_sync();
  const int t0 = 8 * lo, tokens = 8 * (hi - lo);
  if constexpr (kBulkPublish) {
    // One bulk multicast copy per owned token: its whole 256-byte tile row (-0 already mapped to +0), all issued by one
    // thread of the CTA, which waits for their full completion (the rows written to every rank's mailbox copy) and then
    // releases them at system scope with a single fence: the stage kernel then completes with no multicast write left
    // to make visible (its completion would otherwise run that system-scope flush for every write of the grid).
    // (The wait and the fence follow in publish_complete, after the stage kernel's tensor-memory teardown: the CTA's
    // teardown then overlaps the copies' completion instead of following it.)
    if (tid == 0) {
      for (int t = 0; t < tokens; ++t)
        multicast_bulk(reinterpret_cast<uint64_t>(p.tp_multicast) +
                           mailbox_offset(p, stage, p.tp_rank, t0 + t, it.head * kTileM),
                       smem_u32(out + (t0 + t) * kTileM), uint32_t(kTileM * 2));
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  } else {
    for (int i = tid; i < tokens * (kTileM / 8); i += kWorkerThreads) {
      const int token = t0 + i / (kTileM / 8), vec = i % (kTileM / 8);
      const uint4 value = *reinterpret_cast<const uint4 *>(out + token * kTileM + vec * 8);
      multicast_store(reinterpret_cast<uint64_t>(p.tp_multicast) +
                          mailbox_offset(p, stage, p.tp_rank, token, it.head * kTileM + vec * 8),
                      value);
    }
  }
  // (FINAL is the next stage kernel: every mailbox vector carries its own completeness, no start signal.)
}

// The publishing thread (tid 0 of the OPROJ CTA): its bulk multicast copies fully complete (the rows written to every
// rank's mailbox copy), then released at system scope with a single fence, so the stage kernel completes with no
// multicast write left to make visible (its completion would otherwise run that system-scope flush for every write of
// the grid). Before the CTA's exit (the copies read the staged rows from its shared memory).
__device__ __forceinline__ void publish_complete() {
  if constexpr (kBulkPublish) {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("fence.acq_rel.sys;" ::: "memory");
  }
}

// ---- FINAL (kFinalThreads worker threads, one half of a token) -----------------------------
// A token's two halves (channels 3072 h .. 3072 h + 3071) run on the two CTAs of a cluster: each polls, sums, clears
// and stores half of the token's vectors (half the polling and stores per CTA), and the halves exchange their sums of
// squares (one 4-byte st.async each way) for the post-attention RMSNorm statistic (half 0's sum first).
constexpr int kFinalThreads = 384;
constexpr int kFinalWarps = kFinalThreads / 32;
static_assert(kFinalWarps < kWorkerWarps, "an idle worker warp advances the call state");
static_assert(kHidden / 2 / 8 == kFinalThreads && kFinalWarps * 4 <= 64, "one vector per FINAL thread");
__device__ __forceinline__ void final_sync() { asm volatile("bar.sync 1, %0;" ::"n"(kFinalThreads) : "memory"); }
// FINAL's whole shared state (static, no dynamic shared memory): a FINAL block then fits beside an OPROJ block on one
// SM, so the FINAL stage kernel becomes resident (and loads its inputs) while its predecessor still runs.
struct FinalSmem {
  uint64_t recv;                // the peer half's sum of squares landed (4 bytes of st.async)
  unsigned long long diag_own;  // diagnostics: this rank's own vectors seen
  uint32_t peer_sq;             // the peer half's sum of squares (FP32 bits)
  int mt_stage;                 // multi-token mailbox generation of this call
  float warp_sq[kFinalWarps];   // per-warp sums of squares
};
__device__ __forceinline__ void st_global_128(uint64_t address, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
template <bool kDiag>
__device__ __forceinline__ void final_token(const Params &p, const Deadline<kDiag> &dl, FinalSmem &fs, int token,
                                            int half, int tid, int warp, int lane) {
  const uint64_t unicast = reinterpret_cast<uint64_t>(p.tp_unicast);
  const int channel = (kHidden / 2) * half + tid * 8, stage = fs.mt_stage;
  const uint32_t recv_bar = smem_u32(&fs.recv);
  // Inputs first (they do not depend on any rank): the residual and this thread's eight post-norm gammas (registers).
  uint4 peer[kWorld];
  const uint4 res = ldg_nc_128(p.layer_input + size_t(token) * kHidden + channel);
  const uint4 g = ldg_nc_128(p.post_norm + channel);
  trace<kDiag>(p, 13, tid);  // EXPERIMENT diagnostics: FINAL at its griddepcontrol.wait
  // Gate: this rank's OPROJ stage kernel (every local publish issued) is complete after griddepcontrol.wait (the peers
  // publish at about the same time); then every lane polls its vectors (the four ranks' copies) at full rate.
  pdl_sync();
  trace<kDiag>(p, 9, tid);  // diagnostics: FINAL past its griddepcontrol.wait (the OPROJ stage complete)
  // (diag_own was cleared at the entry, before the CTA barrier.)
  unsigned long long t_own = 0ull;
  uint32_t pending = (1u << kWorld) - 1u;
  while (pending) {
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      if (pending & (1u << r)) peer[r] = ld_volatile_128(unicast + mailbox_offset(p, stage, r, token, channel));
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const uint4 v = peer[r];
      if (!(incomplete(v.x) || incomplete(v.y) || incomplete(v.z) || incomplete(v.w))) pending &= ~(1u << r);
    }
    if constexpr (kDiag) {
      if (t_own == 0ull && !(pending & (1u << p.tp_rank))) t_own = globaltimer();
    }
    if (pending) dl.check(p, 0x600u + token, uint64_t(pending), uint64_t(stage));
  }
  if constexpr (kDiag) atomicMax(&fs.diag_own, t_own);
  // This thread holds its vectors: its four rows of this rank's mailbox copy back to the empty sentinel (each thread its
  // own 16 bytes, after its own loads of them; three generations separate this reuse from a peer's next publish into the
  // same generation, which follows this call's completion).
#pragma unroll
  for (int r = 0; r < kWorld; ++r)
    st_global_128(unicast + mailbox_offset(p, stage, r, token, channel),
                  make_uint4(kEmptyPair, kEmptyPair, kEmptyPair, kEmptyPair));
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
        lo = __fadd_rn(lo, bf16_lo(w));
        hi = __fadd_rn(hi, bf16_hi(w));
      }
      const __nv_bfloat162 pre =
          __floats2bfloat162_rn(__fadd_rn(lo, bf16_lo(rw[j])), __fadd_rn(hi, bf16_hi(rw[j])));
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
  if (lane == 0) fs.warp_sq[warp] = sq;
  final_sync();
  trace<kDiag>(p, 20, tid);  // diagnostics: every rank's vectors of the half landed (sums done)
  if constexpr (kDiag) {  // diagnostics: this rank's own vectors of the half seen (the latest thread)
    if (tid == 0 && p.trace != nullptr) p.trace[stage_cta(p) * 32 + 5] = fs.diag_own;
  }
  float own = 0.f;
#pragma unroll
  for (int w = 0; w < kFinalWarps; ++w) own = __fadd_rn(own, fs.warp_sq[w]);
  // This half's sum into the peer half (its recv_bar was armed with 4 bytes at the entry), then the peer's sum.
  if (tid == 0) {
    const uint32_t peer_rank = uint32_t(half ^ 1);
    attn::st_async_32(mapa_shared(smem_u32(&fs.peer_sq), peer_rank), __float_as_uint(own),
                      mapa_shared(recv_bar, peer_rank));
  }
  while (!mbar_try(recv_bar, 0u)) dl.check(p, 0x5f8u, 0u, 0u);
  // The halves' exchange is complete (this CTA received the peer's sum; the peer waits for this one's before it arrives):
  // the exit arrival of the cluster barrier (its wait follows the CTA's post-norm stores).
  cluster_arrive_relaxed();
  const float other = __uint_as_float(*reinterpret_cast<const volatile uint32_t *>(&fs.peer_sq));
  const float total = half == 0 ? __fadd_rn(own, other) : __fadd_rn(other, own);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kHidden)), p.post_eps));
  {
    const uint32_t gw[4] = {g.x, g.y, g.z, g.w};
    uint32_t outw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 n = __floats2bfloat162_rn(
          __fmul_rn(__fmul_rn(x[2 * j], inv), __fadd_rn(1.f, bf16_lo(gw[j]))),
          __fmul_rn(__fmul_rn(x[2 * j + 1], inv), __fadd_rn(1.f, bf16_hi(gw[j]))));
      outw[j] = *reinterpret_cast<const uint32_t *>(&n);
    }
    *reinterpret_cast<uint4 *>(p.post_attention_norm + size_t(token) * kHidden + channel) =
        make_uint4(outw[0], outw[1], outw[2], outw[3]);
  }
}

}  // namespace attention_b3_8::ATTENTION_NS::oproj
