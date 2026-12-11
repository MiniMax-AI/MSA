/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// ATTN + COMBINE on the tensor cores, row-centric (MegaAttention numerics per split: S = Q . QMUL4(K),
// P = exp2(s c - m c + log2 448) -> E4M3, l = sum of FP32 P, O = P . QMUL4(V); the unnormalized BF16(O * scale_v)
// partials with (m, l) per split are merged in FP32 in split order).
//
// Row r runs on CTA r, right after its own TOPK: the producer streams the row's selected K / V pages (one split
// per slot, ascending) through the CTA's K / V page buffers, and worker group g takes slots g, g + 4, ... Per slot
// the group decodes the page's keys into its tensor-memory operand (thread = key), multiplies them by the row's Q
// tile (S^T [128 keys][16 heads], TS form),
// runs the softmax (P^T K-major in its own P image), multiplies the decoded values by P (O^T [128 dims][16 heads],
// kept in tensor memory: one 16-column accumulator per slot) and records (m, l) in shared memory. The next slot's
// keys and QK product overlap the current slot's PV product. Once every slot is done, the CTA merges the 16
// splits (COMBINE arithmetic, split order) into the MXFP8 output (o_out, o_sf_out in the 128x4 scale layout),
// read back by OPROJ.
#pragma once

#include "tc_score.cuh"

namespace attention_b13_16::ATTENTION_NS::attn {

static_assert(proj::kQStash >= score::kTopkTable + kMaxPages * 4 && proj::kQStash >= kKiSideEnd,
              "the row's Q stash survives SCORE's side KI buffers and TOPK's page table");

// Scratch (after TOPK: the whole region is free): the row's Q tile [16 heads][128 B] (128B swizzle), the splits'
// (m, l) and merge weights, then per worker group a V image [128 keys][128 B] (128B swizzle, MN-major for the PV
// product), a P image [16 heads][128 keys] (K-major, 128B swizzle) and the per-quadrant column maxima / sums.
constexpr uint32_t kQTile = 0;
constexpr uint32_t kRowStatM = 2048;                    // f32 [16 slots][16 heads]
constexpr uint32_t kRowStatL = kRowStatM + kTopK * kHeads * 4;  // f32 [16 slots][16 heads]
constexpr uint32_t kRowW = kRowStatL + kTopK * kHeads * 4;      // f32 [16 slots][16 heads]: merge weights
constexpr uint32_t kRowInvL = kRowW + kTopK * kHeads * 4;       // f32 [16 heads]: 1 / L
// The softmax partials of every slot (kept until the merge): f32 [16 slots][max | sum][4 quadrants][16 head positions],
// 132 floats apart (16-byte aligned: a softmax thread reads its four heads' quadrant maxima as one 16-byte vector).
constexpr uint32_t kRowPart = 5248;
constexpr uint32_t kRowPartSlot = 2 * kGroupWarps * kHeads + 4;  // floats per slot
static_assert(kRowPart % 16 == 0 && kRowPartSlot % 4 == 0, "16-byte aligned partial vectors");
// Head positions: the P image row of a key, the per-quadrant partials, the split columns of O^T, the merge weights and
// 1 / L order the 16 heads as [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15] (position 4 t + k holds head
// 2 t + (k & 1) + 8 (k >> 1)): a softmax thread's four heads (2 t, 2 t + 1, 8 + 2 t, 9 + 2 t of its S^T fragments) are
// four adjacent bytes of P and four adjacent floats of the partials. The PV product's N order is the P image's, so the
// O^T columns follow it; the merge maps positions back to heads for its outputs. (Values and summation orders are the
// ones of the natural order; only storage positions differ.)
__host__ __device__ constexpr int head_pos(int h) { return 4 * ((h & 7) >> 1) + (h & 1) + 2 * (h >> 3); }
__host__ __device__ constexpr int pos_head(int n) { return 2 * (n >> 2) + (n & 1) + 8 * ((n >> 1) & 1); }
static_assert(pos_head(head_pos(5)) == 5 && pos_head(head_pos(10)) == 10 && head_pos(pos_head(7)) == 7,
              "the head positions are a permutation");
// 14..16 requests: the row merge's weights are formed while the groups' last PV products run (13 requests keep the
// accepted c11 schedule).
constexpr bool kMergeOverlap = kBatch != 13;
constexpr uint32_t kGVImage = 16384;                     // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage = kGVImage + 4 * 16384;      // [4 groups][128 keys][16 heads] (MN-major, no swizzle)
constexpr uint32_t kGPart = kGPImage + 4 * 2048;         // f32 [4 groups][max | sum][4 quadrants][16 heads]
constexpr uint32_t kGScratchEnd = kGPart + 4 * 512;
constexpr uint32_t kAttnScratchEnd = kGScratchEnd;
static_assert(kRowInvL + kHeads * 4 <= kRowPart && kRowPart + kTopK * kRowPartSlot * 4 <= kGVImage,
              "the row's Q tile, merge state and softmax partials fit before the V images");
static_assert(kGScratchEnd <= kAttnScratchBytes, "the row ATTN images fit the scratch");
// Tensor memory: the 16 splits' O^T accumulators (16 columns each, slot j at kTmemRowO + 16 j), then per worker
// group a key operand (32 columns) and S^T (16 columns), 64 columns apart.
constexpr uint32_t kTmemRowO = 0;
constexpr uint32_t kTmemRowGroup = kTmemRowO + kTopK * kHeads;  // 256
constexpr uint32_t kTmemGroupStride = 64;
static_assert(kTmemRowGroup + kGroups * kTmemGroupStride <= kTmemCols, "the row ATTN columns fit");

// ---- K / V page buffers: kAttnBufs single-page buffers of kKvBytes (18 KB, 1024-byte aligned) packed into the ring's
// region (seven pages in flight instead of the four 32 KB ring slots). Page j of the row uses buffer j % kAttnBufs. The
// groups take the pages round robin, so one buffer's successive pages belong to different groups that are not ordered
// with each other: every page has its own single-use barriers (one phase per call, parity 0), full[j] completing on the
// producer's transaction count and freed[j] on the one release of the group that decoded page j; page j is copied once
// page j - kAttnBufs (the buffer's previous page) was freed. The ring's item sequence (PROJ weights, then OPROJ's Wo
// blocks) does not count them: the producer writes the region only once the ring items before attn_item0 were released
// (wait_ring_released) and SCORE left it (ring_free), and OPROJ's Wo blocks only once every page was freed (drain). ----
constexpr int kAttnBufs = int(kRingBytes / kKvBytes);  // 7
static_assert(kKvBytes % 1024 == 0 && kAttnBufs >= kGroups && kAttnBufs * kKvBytes <= kRingBytes,
              "the K / V page buffers keep the 128B-swizzle alignment and fit the ring's region");
struct AttnBufs {
  uint32_t base, full, freed;  // shared addresses: buffer 0, full[0], freed[0] (kTopK barriers each, 8 bytes apart)
  __device__ __forceinline__ uint32_t buffer(int j) const { return base + uint32_t(j % kAttnBufs) * kKvBytes; }
  __device__ __forceinline__ uint32_t full_bar(int j) const { return full + 8u * uint32_t(j); }
  __device__ __forceinline__ uint32_t freed_bar(int j) const { return freed + 8u * uint32_t(j); }
};
// The ring items before next_item have been released (every slot's previous phase completed): the region is free of
// PROJ's weights (a CTA without PROJ item: at once).
template <bool kDiag>
__device__ __forceinline__ void wait_ring_released(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                                   uint32_t next_item) {
  for (int s = 0; s < kRingSlots; ++s) {
    const uint32_t reuse = next_item + (uint32_t(s) + kRingSlots - next_item % kRingSlots) % kRingSlots;
    mbar_wait<kDiag>(p, dl, 0x2b0u + uint32_t(s), ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
  }
}
// Every page of the row (count pages) was freed: the ring's region may take OPROJ's Wo blocks.
template <bool kDiag>
__device__ __forceinline__ void drain_row_pages(const Params &p, const Deadline<kDiag> &dl, const AttnBufs &bufs,
                                                int count) {
  for (int j = count > kAttnBufs ? count - kAttnBufs : 0; j < count; ++j)
    mbar_wait<kDiag>(p, dl, 0x2b8u + uint32_t(j), bufs.freed_bar(j), 0u);
}

// ---- the row's selected K / V pages: page i into buffer i % kAttnBufs once page i - kAttnBufs was freed (slot
// order). A row whose selection comes out of TOPK has the first slot of every worker group (slots 0 .. kGroups - 1)
// copied, when it holds no row written by this call, right after the selection by one elected lane of worker warp 0 (the
// warp of the slot threads), in slot order (early_page: no hand-over through the producer's wake-up, and no per-copy
// ELECT loop of lane-divergent slot threads); the producer copies the rest (the groups' second slots are needed a slot
// later: issued with the first ones they would share the SM's copy bandwidth with them). direct >= 0: the row sees at most
// kTopK pages, so its selection is pages 0 .. count - 1 of request `direct` (read from the page table here; TOPK
// writes the same selection) ----
__device__ __forceinline__ bool early_page(int slot, int logical, int kv) {
  return slot < kGroups && logical >= 0 && logical < new_row_page(kv);
}
// One page (K data by TMA, K scales, V data and V scales by bulk copies) into the buffer of slot j.
__device__ __forceinline__ void copy_row_page(const Params &p, const AttnBufs &bufs, int j, int phys) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  const uint32_t slot = bufs.buffer(j), full = bufs.full_bar(j);
  mbar_arrive_expect_tx(full, kKvBytes);
  tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, full, policy);
  bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(phys) * p.k_scale_stride, kPageScaleBytes, full, policy);
  bulk_g2s(slot + kKvVData, p.v_data + int64_t(phys) * p.v_data_stride, kPageDataBytes, full, policy);
  bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(phys) * p.v_scale_stride, kPageScaleBytes, full, policy);
}
template <bool kDiag>
__device__ __forceinline__ void produce_row_pages(const Params &p, const Deadline<kDiag> &dl, const AttnBufs &bufs,
                                                  int kv, const int *logical, const int *physical, int count,
                                                  uint64_t epoch, int direct = -1, bool early = false) {
  // A page may serve several rows of its request (each row CTA reads it once): normal L2 priority.
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
  bool kv_ready = false;
  // The griddepcontrol.wait and proxy fence that order the FIN stage's K / V cache rows before the copy of a page that
  // may hold them (the local page: the last slot) are taken where this thread has no copy of its own in flight or
  // blocks anyway: the fence orders this thread's earlier async-proxy copies too, so taken at the local page it would
  // hold that copy until every earlier page landed. A selection made by TOPK (direct < 0) follows the stage's wait (the
  // workers'): the predecessor is complete and nothing is in flight yet. A row reading its pages from the page table
  // (direct >= 0, before the stage's wait) takes them before its first buffer-reuse wait, which follows them anyway.
  if (direct < 0) {
    pdl_wait();
    fence_proxy_async_global();
    kv_ready = true;
  }
  for (int i = 0; i < count; ++i) {
    if (early && early_page(i, logical[i], kv)) continue;  // copied by TOPK
    if (i >= kAttnBufs) {
      if (!kv_ready) {
        pdl_wait();
        fence_proxy_async_global();
        kv_ready = true;
      }
      mbar_wait<kDiag>(p, dl, 0x2a0u + uint32_t(i), bufs.freed_bar(i - kAttnBufs), 0u);
    }
    const uint32_t slot = bufs.buffer(i), full = bufs.full_bar(i);
    const int phys = direct >= 0 ? __ldg(p.kv_indices + p.kv_table_stride * direct + i) : physical[i];
    const int page = direct >= 0 ? i : logical[i];
    if (!kv_ready && page >= new_row_page(kv)) {
      // (Non-mega: a page that may hold this call's rows: the FIN stage's K / V cache rows, ordered by this thread's
      // griddepcontrol.wait; the history pages before it are inputs that no stage of the call writes.)
      pdl_wait();
      fence_proxy_async_global();
      kv_ready = true;
    }
    mbar_arrive_expect_tx(full, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, phys, full, policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(phys) * p.k_scale_stride, kPageScaleBytes, full, policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(phys) * p.v_data_stride, kPageDataBytes, full, policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(phys) * p.v_scale_stride, kPageScaleBytes, full, policy);
  }
}

// The row's Q tile [16 heads][128 B] (SW128, the layout of the mega's Q stash: 16-byte piece k of head h at
// h 128 + ((k ^ (h & 7)) << 4)) from the FIN stage's arena copy kQ8 [token][16 heads][128 dims] (thread = piece), then a
// proxy fence and the worker barrier. (Non-mega: the Q stash was shared memory of the row CTA that finished the heads;
// the caller's griddepcontrol.wait orders these loads after the FIN stage.)
__device__ __forceinline__ void copy_row_q(const Params &p, uint8_t *scratch, int row, int tid) {
  constexpr int kChunks = kHeads * kHeadDim / 16;  // 128 pieces of 16 bytes
  if (tid < kChunks) {
    const int h = tid / (kHeadDim / 16), k = tid % (kHeadDim / 16);
    const uint4 v = ld_cg_128(p.arena + arena::kQ8 + (size_t(row) * kHeads + h) * kHeadDim + 16 * k);
    *reinterpret_cast<uint4 *>(scratch + kQTile + sw128_offset(h, 16 * k)) = v;
  }
  fence_proxy_async_shared();
  worker_sync();
}
// copy_row_q in two steps: the thread's piece loaded right after the stage's wait (its L2 round trip overlaps TOPK),
// stored into the Q tile once TOPK left the scratch.
__device__ __forceinline__ uint4 load_row_q(const Params &p, int row, int tid) {
  constexpr int kChunks = kHeads * kHeadDim / 16;
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (tid < kChunks) {
    const int h = tid / (kHeadDim / 16), k = tid % (kHeadDim / 16);
    v = ld_cg_128(p.arena + arena::kQ8 + (size_t(row) * kHeads + h) * kHeadDim + 16 * k);
  }
  return v;
}
__device__ __forceinline__ void store_row_q(uint8_t *scratch, const uint4 &v, int tid) {
  constexpr int kChunks = kHeads * kHeadDim / 16;
  if (tid < kChunks) {
    const int h = tid / (kHeadDim / 16), k = tid % (kHeadDim / 16);
    *reinterpret_cast<uint4 *>(scratch + kQTile + sw128_offset(h, 16 * k)) = v;
  }
  fence_proxy_async_shared();
  worker_sync();
}

// A quarter (dims 32 qq .. 32 qq + 31) of one key row of a K/V page decoded (QMUL4) into a [key][128 B]
// 128B-swizzled image. K: TMA-loaded 128B-swizzled 64-byte rows; V: dense rows.
template <bool kIsK>
__device__ __forceinline__ void decode_kv_quarter(uint32_t slot, uint32_t image, int key, int qq) {
  const uint4 packed = kIsK ? lds_128(slot + kKvKData + score::swizzled_page_offset(key, qq))
                            : lds_128(slot + kKvVData + key * 64 + qq * 16);
  const uint32_t sw = lds_u32(slot + (kIsK ? kKvKScale : kKvVScale) + key * 8 + (qq >> 1) * 4);
  const uint32_t s0 = __byte_perm(sw, 0, (2 * (qq & 1)) * 0x1111), s1 = __byte_perm(sw, 0, (2 * (qq & 1) + 1) * 0x1111);
  uint4 o0, o1;
  o0.x = qmul4(uint16_t(packed.x), s0);
  o0.y = qmul4(uint16_t(packed.x >> 16), s0);
  o0.z = qmul4(uint16_t(packed.y), s0);
  o0.w = qmul4(uint16_t(packed.y >> 16), s0);
  o1.x = qmul4(uint16_t(packed.z), s1);
  o1.y = qmul4(uint16_t(packed.z >> 16), s1);
  o1.z = qmul4(uint16_t(packed.w), s1);
  o1.w = qmul4(uint16_t(packed.w >> 16), s1);
  sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq) ^ (key & 7)) << 4), o0);
  sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq + 1) ^ (key & 7)) << 4), o1);
}

// The 128 values of a K/V page decoded (QMUL4) into the group's [key][128 B] 128B-swizzled V image (the same bytes
// as decode_kv_quarter<false> over every (key, quarter)). Warp quad covers keys 32 quad .. 32 quad + 31; in step i
// lane l takes key 32 quad + 8 i + l / 4, dims 32 (l % 4) .. + 31: consecutive lanes read consecutive 16 bytes of
// the dense 64-byte V rows (one key per lane would put four lanes of each quarter-warp on the same banks).
__device__ __forceinline__ void decode_v_page(uint32_t slot, uint32_t image, int quad, int lane) {
  const int qq = lane & 3;
#pragma unroll 2
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    const uint4 packed = lds_128(slot + kKvVData + key * 64 + qq * 16);
    const uint32_t sw = lds_u16(slot + kKvVScale + key * 8 + qq * 2);  // scales of dims 32 qq .. + 15, + 16 .. + 31
    const uint32_t s0 = __byte_perm(sw, 0, 0x0000), s1 = __byte_perm(sw, 0, 0x1111);
    uint4 o0, o1;
    o0.x = qmul4(uint16_t(packed.x), s0);
    o0.y = qmul4(uint16_t(packed.x >> 16), s0);
    o0.z = qmul4(uint16_t(packed.y), s0);
    o0.w = qmul4(uint16_t(packed.y >> 16), s0);
    o1.x = qmul4(uint16_t(packed.z), s1);
    o1.y = qmul4(uint16_t(packed.z >> 16), s1);
    o1.z = qmul4(uint16_t(packed.w), s1);
    o1.w = qmul4(uint16_t(packed.w >> 16), s1);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq) ^ (key & 7)) << 4), o0);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq + 1) ^ (key & 7)) << 4), o1);
  }
}

// decode_v_page in two steps: the thread's raw V chunks (its four (key, quarter) 16-byte code chunks and their two
// scale bytes each) into registers, so that the ring slot can be released before the group's V image is free (PV of
// the previous slot), then the decode of those registers into the V image.
struct VRaw {
  uint4 packed[4];
  uint32_t sw[4];
};
__device__ __forceinline__ void load_v_raw(uint32_t slot, int quad, int lane, VRaw &r) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    r.packed[i] = lds_128(slot + kKvVData + key * 64 + qq * 16);
    r.sw[i] = lds_u16(slot + kKvVScale + key * 8 + qq * 2);
  }
}
__device__ __forceinline__ void decode_v_raw(const VRaw &r, uint32_t image, int quad, int lane) {
  const int qq = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = 32 * quad + 8 * i + (lane >> 2);
    const uint4 packed = r.packed[i];
    const uint32_t s0 = __byte_perm(r.sw[i], 0, 0x0000), s1 = __byte_perm(r.sw[i], 0, 0x1111);
    uint4 o0, o1;
    o0.x = qmul4(uint16_t(packed.x), s0);
    o0.y = qmul4(uint16_t(packed.x >> 16), s0);
    o0.z = qmul4(uint16_t(packed.y), s0);
    o0.w = qmul4(uint16_t(packed.y >> 16), s0);
    o1.x = qmul4(uint16_t(packed.z), s1);
    o1.y = qmul4(uint16_t(packed.z >> 16), s1);
    o1.z = qmul4(uint16_t(packed.w), s1);
    o1.w = qmul4(uint16_t(packed.w >> 16), s1);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq) ^ (key & 7)) << 4), o0);
    sts_128(image + uint32_t(key * 128) + (uint32_t((2 * qq + 1) ^ (key & 7)) << 4), o1);
  }
}
// The group's four warps have read a ring slot (named barriers 12 .. 15: warps 1..3 arrive, warp 0 waits and its
// lane 0 then releases the slot). A barrier completes only once every participant's prior shared-memory reads are
// performed, so the producer's next copy into the slot follows them.
__device__ __forceinline__ void slot_read_sync(int group, int quad) {
  if (quad == 0)
    asm volatile("bar.sync %0, %1;" ::"r"(12 + group), "n"(kGroupWarps * 32) : "memory");
  else
    asm volatile("bar.arrive %0, %1;" ::"r"(12 + group), "n"(kGroupWarps * 32) : "memory");
}

// Transposing butterfly over the warp: v[c] (16 columns per lane) -> the reduction over all 32 lanes of
// column lane >> 1 (both lanes of a pair hold it). op is commutative, so pair partners agree bitwise.
template <bool kMax>
__device__ __forceinline__ float butterfly16(const float (&v)[16], int lane) {
  auto op = [](float a, float b) { return kMax ? fmaxf(a, b) : __fadd_rn(a, b); };
  float w[8], x[4], y[2];
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0, b1 = (lane & 2) != 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float send = b4 ? v[j] : v[j + 8], keep = b4 ? v[j + 8] : v[j];
    w[j] = op(keep, __shfl_xor_sync(0xffffffffu, send, 16));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float send = b3 ? w[j] : w[j + 4], keep = b3 ? w[j + 4] : w[j];
    x[j] = op(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float send = b2 ? x[j] : x[j + 2], keep = b2 ? x[j + 2] : x[j];
    y[j] = op(keep, __shfl_xor_sync(0xffffffffu, send, 4));
  }
  const float send = b1 ? y[0] : y[1], keep = b1 ? y[1] : y[0];
  const float z = op(keep, __shfl_xor_sync(0xffffffffu, send, 2));
  return op(z, __shfl_xor_sync(0xffffffffu, z, 1));
}

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P^T into the group's
// MN-major P image ([key][16 heads] bytes) and the FP32 partial maxima / sums per quadrant. S^T is read as four
// 16-lane x 8-column fragments: thread T = 4 u + t holds keys 32 quad + u + 8 i (i = 0..3) of heads 2 t, 2 t + 1,
// 8 + 2 t, 9 + 2 t, so each column reduces over the thread's four keys first and over the eight threads of equal t
// with three butterfly levels (four shuffles per reduction instead of sixteen; the biases come from shared memory).
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, uint32_t s_col, int valid, float c,
                                                  int group, int quad, int lane, uint32_t pready_bar, float (&xs)[4],
                                                  bool dg = false, unsigned long long *dt = nullptr) {
  unsigned long long t_sm = 0;
  if (dg) t_sm = globaltimer();
  const int t = lane & 3, u = lane >> 2;
  const uint32_t q0 = uint32_t(32 * quad) << 16, q16 = uint32_t(32 * quad + 16) << 16;
  uint32_t a0[4], a1[4], b0[4], b1[4];
  tmem_ld16x256b_nowait(s_col + q0, a0);        // keys u, u + 8; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q0 + 8u, a1);   // keys u, u + 8; heads 8 + 2t, 9 + 2t
  tmem_ld16x256b_nowait(s_col + q16, b0);       // keys 16 + u, 24 + u; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q16 + 8u, b1);  // keys 16 + u, 24 + u; heads 8 + 2t, 9 + 2t
  tmem_wait_ld();
  // s[i][j]: key 32 quad + u + 8 i, head h_j (h = 2t, 2t + 1, 8 + 2t, 9 + 2t).
  float s[4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    s[i][0] = __uint_as_float(a0[2 * i]);
    s[i][1] = __uint_as_float(a0[2 * i + 1]);
    s[i][2] = __uint_as_float(a1[2 * i]);
    s[i][3] = __uint_as_float(a1[2 * i + 1]);
    s[i + 2][0] = __uint_as_float(b0[2 * i]);
    s[i + 2][1] = __uint_as_float(b0[2 * i + 1]);
    s[i + 2][2] = __uint_as_float(b1[2 * i]);
    s[i + 2][3] = __uint_as_float(b1[2 * i + 1]);
  }
  if (valid < kPage) {  // the local page: keys past the row's position are masked (group-uniform branch)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) s[i][j] = 32 * quad + u + 8 * i < valid ? s[i][j] : -3.402823466e+38f;
  }
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  // Column reduction over the warp's 32 keys: the thread's four keys, then lanes ^16, ^8 (transposing: the thread
  // keeps heads h_{2 b4}, h_{2 b4 + 1}, then h_{2 b4 + b3}) and ^4. Lane T ends with head 8 b4 + 2 t + b3.
  auto reduce = [&](const float (&x)[4], auto op) {
    const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2], z1 = b4 ? x[1] : x[3];
    const float w0 = op(y0, __shfl_xor_sync(0xffffffffu, z0, 16)), w1 = op(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
    const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
    const float w = op(keep, __shfl_xor_sync(0xffffffffu, send, 8));
    return op(w, __shfl_xor_sync(0xffffffffu, w, 4));
  };
  const auto fmax_op = [](float a, float b) { return fmaxf(a, b); };
  const int hmine = 8 * int(b4) + 2 * t + int(b3);  // its position: 4 t + b3 + 2 b4 (head_pos)
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = fmaxf(fmaxf(s[0][j], s[1][j]), fmaxf(s[2][j], s[3][j]));
  const float wmax = reduce(x, fmax_op);
  if ((lane & 4) == 0) pmax[quad * kHeads + 4 * t + int(b3) + 2 * int(b4)] = wmax;
  if (dg) { const unsigned long long t1 = globaltimer(); dt[0] += t1 - t_sm; t_sm = t1; }
  group_sync(group);
  if (dg) { const unsigned long long t1 = globaltimer(); dt[1] += t1 - t_sm; t_sm = t1; }
  // The four heads' maxima over the group's 128 keys (one 16-byte load per quadrant: positions 4 t .. 4 t + 3 hold
  // heads 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t) and their biases.
  float bias[4];
  {
    float m[4];
#pragma unroll
    for (int qd = 0; qd < kGroupWarps; ++qd) {
      const float4 q4 = *reinterpret_cast<const float4 *>(pmax + qd * kHeads + 4 * t);
      m[0] = qd == 0 ? q4.x : fmaxf(m[0], q4.x);
      m[1] = qd == 0 ? q4.y : fmaxf(m[1], q4.y);
      m[2] = qd == 0 ? q4.z : fmaxf(m[2], q4.z);
      m[3] = qd == 0 ? q4.w : fmaxf(m[3], q4.w);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) bias[j] = __fmaf_rn(m[j], -c, 8.807354922057604f);
  }
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; i += 2)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 t = fma2_rn(make_float2(s[i][j], s[i + 1][j]), make_float2(c, c), make_float2(bias[j], bias[j]));
      e[i][j] = ex2_approx(t.x);
      e[i + 1][j] = ex2_approx(t.y);
    }
  // P of key 32 quad + u + 8 i: heads 2t, 2t + 1, 8 + 2t, 9 + 2t at bytes 4t .. 4t + 3 (their positions) of its 16-byte
  // row, one 4-byte store per key.
  const uint32_t prow = smem_u32(pimg) + uint32_t(32 * quad + u) * 16u + uint32_t(4 * t);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(prow + uint32_t(128 * i)),
                 "r"(f32x4_to_e4m3x4(e[i][0], e[i][1], e[i][2], e[i][3]))
                 : "memory");
  }
  // P to the PV product (async proxy) before the sums, which only the merge reads; S^T read (the next QK product
  // follows this warp's next arrival).
  fence_proxy_async_shared();
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(pready_bar);
  if (dg) { const unsigned long long t1 = globaltimer(); dt[2] += t1 - t_sm; t_sm = t1; }
  // The thread's partial row sums (its four keys of each head); the caller finishes the reduction once the next
  // slot's keys went to the issue thread (only the merge reads the sums).
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    const float2 x01 = add2_rn(make_float2(e[0][j], e[0][j + 1]), make_float2(e[1][j], e[1][j + 1]));
    const float2 x23 = add2_rn(make_float2(e[2][j], e[2][j + 1]), make_float2(e[3][j], e[3][j + 1]));
    const float2 s2 = add2_rn(x01, x23);
    xs[j] = s2.x;
    xs[j + 1] = s2.y;
  }
  if (dg) dt[3] += globaltimer() - t_sm;
}
// softmax_group_row in three steps, so that independent work fills its latencies (run_row_items): the S^T loads issued
// without a wait (softmax_issue_s; the next slot's keys go to the operand meanwhile), the masked values and the warp's
// column maxima stored as the quadrant's partials after tmem_wait_ld (softmax_row_max; the V image and the next slot's
// raw values follow, ahead of the group barrier), then, after the group barrier, the biases, exponentials, P image,
// proxy fence, pready arrival and the thread's partial sums (softmax_row_exp). Values, operations and rounding points
// are softmax_group_row's.
struct SFrag {
  uint32_t a0[4], a1[4], b0[4], b1[4];
};
__device__ __forceinline__ void softmax_issue_s(uint32_t s_col, int quad, SFrag &f) {
  const uint32_t q0 = uint32_t(32 * quad) << 16, q16 = uint32_t(32 * quad + 16) << 16;
  tmem_ld16x256b_nowait(s_col + q0, f.a0);        // keys u, u + 8; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q0 + 8u, f.a1);   // keys u, u + 8; heads 8 + 2t, 9 + 2t
  tmem_ld16x256b_nowait(s_col + q16, f.b0);       // keys 16 + u, 24 + u; heads 2t, 2t + 1
  tmem_ld16x256b_nowait(s_col + q16 + 8u, f.b1);  // keys 16 + u, 24 + u; heads 8 + 2t, 9 + 2t
}
// (Caller: tmem_wait_ld before.)
__device__ __forceinline__ void softmax_row_max(const SFrag &f, float (&s)[4][4], float *pmax, int valid, int quad,
                                                int lane) {
  const int t = lane & 3, u = lane >> 2;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    s[i][0] = __uint_as_float(f.a0[2 * i]);
    s[i][1] = __uint_as_float(f.a0[2 * i + 1]);
    s[i][2] = __uint_as_float(f.a1[2 * i]);
    s[i][3] = __uint_as_float(f.a1[2 * i + 1]);
    s[i + 2][0] = __uint_as_float(f.b0[2 * i]);
    s[i + 2][1] = __uint_as_float(f.b0[2 * i + 1]);
    s[i + 2][2] = __uint_as_float(f.b1[2 * i]);
    s[i + 2][3] = __uint_as_float(f.b1[2 * i + 1]);
  }
  if (valid < kPage) {  // the local page: keys past the row's position are masked (group-uniform branch)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) s[i][j] = 32 * quad + u + 8 * i < valid ? s[i][j] : -3.402823466e+38f;
  }
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = fmaxf(fmaxf(s[0][j], s[1][j]), fmaxf(s[2][j], s[3][j]));
  const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2], z1 = b4 ? x[1] : x[3];
  const float w0 = fmaxf(y0, __shfl_xor_sync(0xffffffffu, z0, 16)), w1 = fmaxf(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
  const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
  const float w = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  const float wmax = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 4));
  if ((lane & 4) == 0) pmax[quad * kHeads + 4 * t + int(b3) + 2 * int(b4)] = wmax;
}
// (Caller: the group barrier after every quadrant's softmax_row_max, and the group's previous PV product complete.)
__device__ __forceinline__ void softmax_row_exp(const float (&s)[4][4], uint8_t *pimg, const float *pmax, float c,
                                                int quad, int lane, uint32_t pready_bar, float (&xs)[4]) {
  const int t = lane & 3, u = lane >> 2;
  float bias[4];
  {
    float m[4];
#pragma unroll
    for (int qd = 0; qd < kGroupWarps; ++qd) {
      const float4 q4 = *reinterpret_cast<const float4 *>(pmax + qd * kHeads + 4 * t);
      m[0] = qd == 0 ? q4.x : fmaxf(m[0], q4.x);
      m[1] = qd == 0 ? q4.y : fmaxf(m[1], q4.y);
      m[2] = qd == 0 ? q4.z : fmaxf(m[2], q4.z);
      m[3] = qd == 0 ? q4.w : fmaxf(m[3], q4.w);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) bias[j] = __fmaf_rn(m[j], -c, 8.807354922057604f);
  }
  // (Pairs of heads, not of keys: s[i][j], s[i][j + 1] are adjacent registers of one S^T fragment, so the packed FMAs
  // need no operand moves; each element is the same RN fma(s, c, bias) as softmax_group_row's.)
  float e[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const float2 t2 = fma2_rn(make_float2(s[i][j], s[i][j + 1]), make_float2(c, c), make_float2(bias[j], bias[j + 1]));
      e[i][j] = ex2_approx(t2.x);
      e[i][j + 1] = ex2_approx(t2.y);
    }
  const uint32_t prow = smem_u32(pimg) + uint32_t(32 * quad + u) * 16u + uint32_t(4 * t);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(prow + uint32_t(128 * i)),
                 "r"(f32x4_to_e4m3x4(e[i][0], e[i][1], e[i][2], e[i][3]))
                 : "memory");
  }
  // P (and the V image the caller decoded before the barrier) to the PV product (async proxy).
  fence_proxy_async_shared();
  tc_fence_before();
  __syncwarp();
  if (lane == 0) mbar_arrive(pready_bar);
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    const float2 x01 = add2_rn(make_float2(e[0][j], e[0][j + 1]), make_float2(e[1][j], e[1][j + 1]));
    const float2 x23 = add2_rn(make_float2(e[2][j], e[2][j + 1]), make_float2(e[3][j], e[3][j + 1]));
    const float2 s2 = add2_rn(x01, x23);
    xs[j] = s2.x;
    xs[j + 1] = s2.y;
  }
}
// The row sums of softmax_group_row's partials over the warp's 32 keys (the same transposing reduction as its maxima:
// lane T ends with head 8 b4 + 2 t + b3), stored as the quadrant's partial sums.
__device__ __forceinline__ void softmax_row_sums(const float (&x)[4], float *psum, int quad, int lane,
                                                 bool store = true) {
  const int t = lane & 3;
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float y0 = b4 ? x[2] : x[0], y1 = b4 ? x[3] : x[1], z0 = b4 ? x[0] : x[2], z1 = b4 ? x[1] : x[3];
  const float w0 = __fadd_rn(y0, __shfl_xor_sync(0xffffffffu, z0, 16));
  const float w1 = __fadd_rn(y1, __shfl_xor_sync(0xffffffffu, z1, 16));
  const float keep = b3 ? w1 : w0, send = b3 ? w0 : w1;
  const float w = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  const float wsum = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 4));
  if (store && (lane & 4) == 0) psum[quad * kHeads + 4 * t + int(b3) + 2 * int(b4)] = wsum;  // head 8 b4 + 2 t + b3
}

// One worker group over its slots j = group, group + 4, .. < count (software-pipelined). Slot j (the group's n-th):
// once QK(j) is complete, S^T(j) is loaded (no wait) while slot j + 4's keys go to the (free) operand; then the warp's
// column maxima, and while the group's other quadrants reach theirs, PV(j - 4) is waited (issued a whole softmax ago),
// slot j's values are decoded into the (free) V image and slot j + 4's raw values loaded (its page released); after
// the group barrier the softmax's second half writes P(j) and arrives for PV(j), then the row sums. QK(j + 4) is
// issued as soon as every warp holds S^T(j) and the next keys (kready, before pready(j): the issue thread runs
// QK(n + 1) before PV(n)), so it runs during softmax(j); PV(j) runs during the next slot's keys and maxima. The products
// are issued by the CTA's issue thread (issue_row_mma), committed to qk_bar / pv_bar.
template <bool kDiag>
__device__ __forceinline__ void run_row_items(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                              uint8_t *scratch, uint32_t tmem, const int *logical, int count, int kv,
                                              int r, const AttnBufs &bufs, uint32_t qk_bar, uint32_t pv_bar,
                                              uint32_t kready_bar, uint32_t pready_bar, uint32_t gmax_bar,
                                              int group, int quad, int lane, bool trigger_last = false) {
  int j = group;
  if (j >= count) return;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int gtid = 32 * quad + lane;
  const float c = p.softmax_log2_scale;
  const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(group);  // lane 0
  const uint32_t kop = gcols, s_col = gcols + 32u, quadrant = uint32_t(32 * quad) << 16;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *part = reinterpret_cast<float *>(scratch + kRowPart);  // slot j: part + kRowPartSlot j (max, then sum)
  // The group's n-th slot: QK(j) completes qk_bar's phase n, PV(j - 4) (waited in slot n) pv_bar's phase n - 1.
  uint32_t phase = 0u;
  auto warp_arrive = [&](uint32_t bar) {
    __syncwarp();
    if (lane == 0) mbar_arrive(bar);
  };
  VRaw vraw;
  float xs[4] = {0.f, 0.f, 0.f, 0.f};  // the thread's partial row sums of the previous slot (finished in the next slot,
                                       // or after the loop)
  {
    mbar_wait<kDiag>(p, dl, 0x7a0u + uint32_t(j), bufs.full_bar(j), 0u);
    const uint32_t slot = bufs.buffer(j);
    if (group == 0) trace<kDiag>(p, 19, gtid);  // diagnostics: group 0's first page landed (thread 0)
    tc_fence_after();
    score::decode_page(slot + kKvKData, gtid, kop + quadrant);
    tc_fence_before();
    warp_arrive(kready_bar);
    // Its values into registers, then the slot back to the producer at once, then the V image (free).
    load_v_raw(slot, quad, lane, vraw);
    warp_arrive(bufs.freed_bar(j));
    decode_v_raw(vraw, vimg, quad, lane);  // ordered for PV by softmax(j)'s proxy fence before its pready arrival
  }
#pragma unroll 1
  for (int n = 0; j < count; j += kGroups, ++n) {
    const int jn = j + kGroups;
    const bool next = jn < count;
    // Non-mega: the CTA lets the next stage kernel launch once a worker group starts its last slot (the first such group;
    // repeated triggers of a CTA have no further effect).
    if (trigger_last && !next && gtid == 0) pdl_trigger();
    const int valid = score::valid_tokens(kv, r, logical[j]);
    const uint32_t nslot = next ? bufs.buffer(jn) : 0u;
    mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, phase);
    tc_fence_after();
    SFrag f;
    softmax_issue_s(s_col, quad, f);
    // QK(j) is complete, so the operand is free: slot j + 4's keys go in while S^T(j) loads if its page has landed
    // (warp-uniform; otherwise after softmax(j), as late keys).
    const bool early = next && __all_sync(0xffffffffu, mbar_test(bufs.full_bar(jn), 0u));
    if (early) {
      tc_fence_after();
      score::decode_page(nslot + kKvKData, gtid, kop + quadrant);
    }
    tmem_wait_ld();
    if (early) {
      // S^T(j) is in registers and the operand holds slot j + 4's keys: QK(j + 4) may overwrite S^T.
      tc_fence_before();
      warp_arrive(kready_bar);
    }
    float s[4][4];
    softmax_row_max(f, s, part + kRowPartSlot * j, valid, quad, lane);
    // This quadrant's partial maxima to the group (release; the other quadrants' are waited after the V work below).
    warp_arrive(gmax_bar);
    // The previous slot's row sums (only the merge reads them): their shuffles interleave with the maxima's.
    softmax_row_sums(xs, part + kRowPartSlot * (j - kGroups) + kGroupWarps * kHeads, quad, lane, n > 0);
    if (n > 0) {
      // PV(j - 4) is complete: the V and P images are free. Slot j's values into the V image (ordered for PV(j) by
      // the proxy fence of softmax_row_exp).
      mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, phase ^ 1u);
      tc_fence_after();
      decode_v_raw(vraw, vimg, quad, lane);
    }
    if (early) {
      // Slot j + 4's values into registers, then its page back to the producer.
      load_v_raw(nslot, quad, lane, vraw);
      warp_arrive(bufs.freed_bar(jn));
    }
    // Every quadrant's partial maxima of slot j (acquire; phase n).
    mbar_wait<kDiag>(p, dl, 0x7b0u + uint32_t(group), gmax_bar, phase);
    softmax_row_exp(s, pimg, part + kRowPartSlot * j, c, quad, lane, pready_bar, xs);
    if (next && !early) {
      // Late keys (slot j + 4's page landed after S^T(j) was loaded): the baseline order. (The issue thread runs
      // QK(j + 4) before PV(j): PV(j) waits for this arrival.)
      mbar_wait<kDiag>(p, dl, 0x7a0u + uint32_t(jn), bufs.full_bar(jn), 0u);
      tc_fence_after();
      score::decode_page(nslot + kKvKData, gtid, kop + quadrant);
      tc_fence_before();
      warp_arrive(kready_bar);
      load_v_raw(nslot, quad, lane, vraw);
      warp_arrive(bufs.freed_bar(jn));
    }
    phase ^= 1u;
  }
  // The last slot's row sums.
  softmax_row_sums(xs, part + kRowPartSlot * (j - kGroups) + kGroupWarps * kHeads, quad, lane);
  // The group's last PV product: 14..16 requests leave its wait to the caller (merge_wait_last_pv, after the merge
  // weights); 13 requests wait here.
  if (!kMergeOverlap) {
    mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, phase ^ 1u);
    tc_fence_after();
  }
  if (gtid == 0 && group == 0) trace_add<kDiag>(p, 3, 0, 0ull);
}

// An issue thread of a row CTA: the QK and PV products of two groups' slots (groups g0, g0 + 1; the CTA's two issue
// threads serve groups 0, 1 and 2, 3, as SCORE's), in readiness order. Group g's slot n (j = g + 4 n): QK once its
// four warps decoded the keys (kready[g] phase n), committed to qk[g]; PV once they wrote P(j) (pready[g] phase n),
// committed to pv[g]. Per group the events run QK(0), then QK(n + 1) before PV(n) (run_row_items arrives for slot
// n + 1's keys before slot n's P image), then PV(N - 1) (N: the group's slots).
template <bool kDiag>
__device__ __forceinline__ void issue_row_mma(const Params &p, const Deadline<kDiag> &dl, uint32_t tmem,
                                              uint32_t scratch_u32, int count, uint32_t kready, uint32_t pready,
                                              uint32_t qk, uint32_t pv, const int *prefetch, int npre, int g0) {
  constexpr int kIssueGroups = 2;
  const uint64_t qd = sw128_desc(scratch_u32 + kQTile);
  // Group g's event e of 2 N: 0: QK(0); odd e: QK((e + 1) / 2), or PV(N - 1) for the last; even e > 0: PV(e / 2 - 1).
  int ev[kIssueGroups] = {0, 0};
  int nslots[kIssueGroups];
  int ipre = 0;
  int left = 0;
#pragma unroll
  for (int i = 0; i < kIssueGroups; ++i) {
    const int g = g0 + i;
    nslots[i] = g < count ? (count - g + kGroups - 1) / kGroups : 0;
    left += 2 * nslots[i];
  }
  bool started = false;  // an event was issued: the first ring round of the row's pages is landing
  while (left > 0) {
    bool issued = false;
#pragma unroll
    for (int i = 0; i < kIssueGroups; ++i) {
      const int g = g0 + i, e = ev[i];
      if (e >= 2 * nslots[i]) continue;
      const int h = (e + 1) >> 1;
      const bool is_pv = (e & 1) ? h >= nslots[i] : e != 0;
      const int n = (e & 1) ? (is_pv ? nslots[i] - 1 : h) : (is_pv ? h - 1 : 0), j = g + kGroups * n;
      if (!mbar_test((is_pv ? pready : kready) + 8u * uint32_t(g), uint32_t(n) & 1u)) continue;
      issued = true;
      tc_fence_after();
      const uint32_t gcols = tmem + kTmemRowGroup + kTmemGroupStride * uint32_t(g);
      if (!is_pv) {
#pragma unroll
        for (int k = 0; k < kHeadDim / 32; ++k)
          mma_f8_ts<kHeads>(gcols + 32u, gcols + uint32_t(8 * k), qd + uint64_t(2 * k), k != 0);
        tc_commit(qk + 8u * uint32_t(g));
      } else {
        const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(g);
        const uint32_t pimg = scratch_u32 + kGPImage + 2048u * uint32_t(g);
        const uint32_t o_col = tmem + kTmemRowO + uint32_t(kHeads * j);
#pragma unroll
        for (int k = 0; k < kPage / 32; ++k)
          mma_f8_ss_t<kHeads, true, true>(o_col, sw128_mn_desc(vimg) + uint64_t(k * (32 * 128 / 16)),
                                          mn16_desc(pimg) + uint64_t(k * (32 * 16 / 16)), k != 0);
        tc_commit(pv + 8u * uint32_t(g));
      }
      ++ev[i];
      --left;
    }
    started = started || issued;
    // Nothing ready: the next page of the selection beyond the first ring round into L2 (ahead of the producer's
    // copies), in slot order, once this thread issued its first product (the first round's pages, which every group
    // needs first, are landing by then: issued earlier, these prefetches shared the HBM with the first-round copies);
    // with nothing left to prefetch, the next sweep at once (every event's reaction time is on its group's critical path).
    if (!issued && ipre < npre && started) {
      if (prefetch[ipre] >= 0) score::prefetch_kv_page(p, prefetch[ipre]);
      ++ipre;
    } else if (!issued) {
      // Nothing ready and nothing to prefetch: a short back-off, so the sweep does not take issue slots from the worker
      // warps sharing this warp's SM sub-partition (their softmax and decodes are the groups' critical path).
      __nanosleep(32);
    }
    dl.check(p, 0x790u + uint32_t(g0), uint64_t(left), uint64_t(count));
  }
}

// 32 lanes x 4 columns of 32 bits (this warp's lane quadrant), no wait.
__device__ __forceinline__ void tmem_ld4_nowait(uint32_t addr, uint32_t (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(addr)
               : "memory");
}

// ---- COMBINE (local): the row's 16 splits merged in split order (the arithmetic of the split-record COMBINE:
// M = max of the valid splits' m (l > 0), w = exp2(c (m - M)), L = sum l w, O = sum BF16(O_s scale_v) w, then
// O / L as MXFP8). All 512 worker threads; every PV product is complete and visible (caller: tc_fence_before,
// worker barrier, tc_fence_after). Warp w: head positions 4 (w / 4) .. + 3 (head_pos order: the split columns, the
// partials, the weights and 1 / L are all stored by position; heads only at the outputs), dims 32 (w % 4) + lane. The
// warp's split columns
// are read from tensor memory 8 splits per round trip (unconditional loads: columns past count are allocated tensor
// memory whose values are never used) and rounded to the BF16 partials while warps 0..7 form the weights; the FP32
// sums follow the weights' barrier.
// The merge's weights and 1 / L of every (head, split) from the splits' softmax partials (thread t < 256 = (head
// position t / 16, slot t % 16); a half-warp holds one head's 16 slots): the arithmetic of merge_row's inline block,
// formed before the last PV products are complete (they only read the partials). Every worker thread calls, after a
// worker barrier (every slot's partials are written).
__device__ __forceinline__ void merge_weights(const Params &p, uint8_t *scratch, int count, int tid) {
  const float c = p.softmax_log2_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *lsp = reinterpret_cast<float *>(scratch + kRowStatL);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  if (tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK;
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      const float *pm = part + kRowPartSlot * s + h, *ps = pm + kGroupWarps * kHeads;
      m_mine = fmaxf(fmaxf(pm[0], pm[kHeads]), fmaxf(pm[2 * kHeads], pm[3 * kHeads]));
      l_mine = __fadd_rn(__fadd_rn(__fadd_rn(ps[0], ps[kHeads]), ps[2 * kHeads]), ps[3 * kHeads]);
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wts[s * kHeads + h] = w_mine;
    lsp[s * kHeads + h] = l_mine;
    __syncwarp();
    if (s == 0) {
      float ls[kTopK], ws[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        ls[k] = lsp[k * kHeads + h];
        ws[k] = wts[k * kHeads + h];
      }
      float L = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        if (!(ls[k] > 0.f)) continue;
        L = __fmaf_rn(ls[k], ws[k], L);
      }
      inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
    }
  }
}
// The group's last PV product (run_row_items leaves its wait to the caller under kMergeOverlap): the group's n-th
// product completes phase n - 1 of its PV barrier.
template <bool kDiag>
__device__ __forceinline__ void merge_wait_last_pv(const Params &p, const Deadline<kDiag> &dl, uint32_t pv_bar,
                                                   int count, int group) {
  if (group < count) {
    const int n = (count - group + kGroups - 1) / kGroups;  // the group's slots
    mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, uint32_t(n - 1) & 1u);
  }
}
// The merge's epilogue from the accumulated FP32 sums of heads h0 .. h0 + 3 (positions) at dim: 1 / L, the MXFP8 scale of
// each head's K32 group (this warp's 32 dims) and the o_out / o_sf_out / pair-atom stores (merge_row's arithmetic).
__device__ __forceinline__ void merge_store(const Params &p, uint8_t *scratch, int row, int h0, int quad, int dim, int lane,
                                            float2 acc01, float2 acc23) {
  const float *inv_l = reinterpret_cast<const float *>(scratch + kRowInvL);
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  const float2 o01 = mul2_rn(acc01, make_float2(il.x, il.y)), o23 = mul2_rn(acc23, make_float2(il.z, il.w));
  const float o[4] = {o01.x, o01.y, o23.x, o23.y};
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + pos_head(h0 + i)) * kHeadDim + dim] =
        uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0) {
    p.o_sf_out[pos_head(h0 + (lane >> 3)) * kSfAtomBytes + sf_atom_offset(row, quad)] = uint8_t(code);
  }
}

// 14..16 requests, a row with all kTopK slots (every group's last slot is 12 + g): the merge with the split columns of
// slots 0..7 (no group's last slot, so complete once the caller's barrier passed every group's earlier PV waits) read,
// rounded to the BF16 partials and accumulated before the groups' last PV products are waited, so only splits 8..15
// remain behind the last products. The same values, rounding and split-order FP32 chain as merge_row (merge_weights
// forms the weights in between). Every worker thread calls, right after the barrier that follows run_row_items (whose
// tcgen05 before-fence the caller issued); it waits the group's last PV product itself (merge_wait_last_pv).
template <bool kDiag>
__device__ __forceinline__ void merge_row_early(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                                uint32_t tmem, int row, int tid, int warp, int lane, uint32_t pv_bar,
                                                int group, uint32_t merge_done) {
  constexpr int count = kTopK;
  const float vs = p.v_out_scale;
  const float *wts = reinterpret_cast<const float *>(scratch + kRowW);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t ocol = tmem + kTmemRowO + uint32_t(h0) + (uint32_t(32 * quad) << 16);
  uint32_t v[8][4];
  uint32_t pk[8][2];
  auto load8 = [&](int s0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) tmem_ld4_nowait(ocol + uint32_t(kHeads * (s0 + k)), v[k]);
  };
  auto pack8 = [&]() {
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 a = mul2_rn(make_float2(__uint_as_float(v[k][0]), __uint_as_float(v[k][1])), make_float2(vs, vs));
      const float2 b = mul2_rn(make_float2(__uint_as_float(v[k][2]), __uint_as_float(v[k][3])), make_float2(vs, vs));
      pk[k][0] = f32x2_to_bf16x2_rn(a.x, a.y);
      pk[k][1] = f32x2_to_bf16x2_rn(b.x, b.y);
    }
  };
  float2 acc01 = make_float2(0.f, 0.f), acc23 = make_float2(0.f, 0.f);  // heads h0, h0 + 1 | h0 + 2, h0 + 3
  auto fma8 = [&](int s0) {
#pragma unroll
    for (int q = 0; q < 8; q += 4) {
      float4 w4[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) w4[k] = *reinterpret_cast<const float4 *>(wts + (s0 + q + k) * kHeads + h0);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc01 = fma2_rn(make_float2(bf16_lo(pk[q + k][0]), bf16_hi(pk[q + k][0])), make_float2(w4[k].x, w4[k].y), acc01);
        acc23 = fma2_rn(make_float2(bf16_lo(pk[q + k][1]), bf16_hi(pk[q + k][1])), make_float2(w4[k].z, w4[k].w), acc23);
      }
    }
  };
  tc_fence_after();  // every group's PV waits before the caller's barrier precede these reads
  load8(0);          // splits 0..7, in flight while the weights are formed
  merge_weights(p, scratch, count, tid);
  pack8();
  merge_wait_last_pv<kDiag>(p, dl, pv_bar, count, group);
  tc_fence_before();
  worker_sync();  // every PV product is complete (each group waited its own) and the weights are written
  tc_fence_after();
  load8(8);  // splits 8..15, in flight while splits 0..7 accumulate
  fma8(0);
  pack8();
  // Every split column this warp reads is read (pack8 waited its loads): the warp releases them to OPROJ's issue thread
  // (one of merge_done's kWorkerWarps arrivals; 0: no OPROJ item, nothing to release), whose scale copies and products
  // overwrite them, before the last FP32 sums.
  if (merge_done != 0u) {
    tc_fence_before();
    __syncwarp();
    if (lane == 0) mbar_arrive(merge_done);
  }
  fma8(8);
  merge_store(p, scratch, row, h0, quad, dim, lane, acc01, acc23);
}

template <bool kDiag>
__device__ __forceinline__ void merge_row(const Params &p, uint8_t *scratch, uint32_t tmem, int row, int count, int tid,
                                          int warp, int lane, uint32_t merge_done) {
  const float c = p.softmax_log2_scale, vs = p.v_out_scale;
  const float *part = reinterpret_cast<const float *>(scratch + kRowPart);
  float *wts = reinterpret_cast<float *>(scratch + kRowW);
  float *lsp = reinterpret_cast<float *>(scratch + kRowStatL);
  float *inv_l = reinterpret_cast<float *>(scratch + kRowInvL);
  const int h0 = 4 * (warp / kGroupWarps), quad = warp % kGroupWarps, dim = 32 * quad + lane;
  const uint32_t ocol = tmem + kTmemRowO + uint32_t(h0) + (uint32_t(32 * quad) << 16);
  // pk[s]: BF16(O_s s_v) of heads h0, h0 + 1 (word 0) and h0 + 2, h0 + 3 (word 1), one packed RN conversion per pair.
  uint32_t pk[kTopK][2];
  uint32_t v[8][4];
  auto load8 = [&](int s0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) tmem_ld4_nowait(ocol + uint32_t(kHeads * (s0 + k)), v[k]);
  };
  auto pack8 = [&](int s0) {
    tmem_wait_ld();
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 a = mul2_rn(make_float2(__uint_as_float(v[k][0]), __uint_as_float(v[k][1])), make_float2(vs, vs));
      const float2 b = mul2_rn(make_float2(__uint_as_float(v[k][2]), __uint_as_float(v[k][3])), make_float2(vs, vs));
      pk[s0 + k][0] = f32x2_to_bf16x2_rn(a.x, a.y);
      pk[s0 + k][1] = f32x2_to_bf16x2_rn(b.x, b.y);
    }
  };
  load8(0);  // in flight while the weights are formed
  // Weights and 1 / L: thread t < 256 = (head position t / 16, slot t % 16); a half-warp holds one head's 16 slots.
  // (kMergeOverlap: formed by merge_weights before the last PV products completed.)
  if (!kMergeOverlap && tid < kHeads * kTopK) {
    const int h = tid / kTopK, s = tid % kTopK;
    // Split s's (m, l) of head h: the maximum over the four quadrants' partial maxima, the quadrants' partial sums
    // added in quadrant order.
    float m_mine = -3.402823466e+38f, l_mine = 0.f;
    if (s < count) {
      const float *pm = part + kRowPartSlot * s + h, *ps = pm + kGroupWarps * kHeads;
      m_mine = fmaxf(fmaxf(pm[0], pm[kHeads]), fmaxf(pm[2 * kHeads], pm[3 * kHeads]));
      l_mine = __fadd_rn(__fadd_rn(__fadd_rn(ps[0], ps[kHeads]), ps[2 * kHeads]), ps[3 * kHeads]);
    }
    float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
    for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
    wts[s * kHeads + h] = w_mine;
    lsp[s * kHeads + h] = l_mine;
    // L = sum of l w over the head's splits in split order, by the head's slot-0 lane from shared memory (one load
    // round instead of 32 dependent shuffles; the same FMA chain).
    __syncwarp();
    if (s == 0) {
      float ls[kTopK], ws[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        ls[k] = lsp[k * kHeads + h];
        ws[k] = wts[k * kHeads + h];
      }
      float L = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        if (!(ls[k] > 0.f)) continue;
        L = __fmaf_rn(ls[k], ws[k], L);
      }
      inv_l[h] = L > 0.f ? __frcp_rn(L) : 0.f;
    }
  }
  pack8(0);
  if (count > 8) {
    load8(8);
    pack8(8);
  }
  // Every split column is read (each thread waited its loads): the barrier also releases them to OPROJ's issue thread
  // (merge_done, 0: no OPROJ item), whose scale copies and products overwrite them, before the merge's FP32 sums.
  tc_fence_before();
  worker_sync();
  if (tid == 0 && merge_done != 0u) mbar_arrive_count(merge_done, kWorkerWarps);
  // (trace id 20: ATTN diagnostics)
  float2 acc01 = make_float2(0.f, 0.f), acc23 = make_float2(0.f, 0.f);  // heads h0, h0 + 1 | h0 + 2, h0 + 3
  // Every valid split has l > 0 (its maximum key has P = 448) and the splits past count are not read, so the weight
  // alone selects (w = 0 for l <= 0 adds +-0 to an accumulator that is never -0): no per-element predicate.
  // The weights four splits at a time ahead of their FMAs (16-byte broadcast loads; every slot's weight is written,
  // 0 past count), so the split-order chain runs at FMA latency instead of a shared-load round trip per split.
#pragma unroll
  for (int s0 = 0; s0 < kTopK; s0 += 4) {
    if (s0 >= count) break;
    float4 w4[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w4[k] = *reinterpret_cast<const float4 *>(wts + (s0 + k) * kHeads + h0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int s = s0 + k;
      if (s >= count) break;
      acc01 = fma2_rn(make_float2(bf16_lo(pk[s][0]), bf16_hi(pk[s][0])), make_float2(w4[k].x, w4[k].y), acc01);
      acc23 = fma2_rn(make_float2(bf16_lo(pk[s][1]), bf16_hi(pk[s][1])), make_float2(w4[k].z, w4[k].w), acc23);
    }
  }
  const float4 il = *reinterpret_cast<const float4 *>(inv_l + h0);
  const float2 o01 = mul2_rn(acc01, make_float2(il.x, il.y)), o23 = mul2_rn(acc23, make_float2(il.z, il.w));
  const float o[4] = {o01.x, o01.y, o23.x, o23.y};
  // The MXFP8 scale of each head's K32 group (this warp's 32 dims): the four maxima in one transposing butterfly
  // (lanes ^16, ^8 exchange heads, then ^4, ^2, ^1); lanes 8 i .. 8 i + 7 end with head h0 + i.
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0;
  const float a0 = fabsf(o[0]), a1 = fabsf(o[1]), a2 = fabsf(o[2]), a3 = fabsf(o[3]);
  const float x0 = fmaxf(b4 ? a2 : a0, __shfl_xor_sync(0xffffffffu, b4 ? a0 : a2, 16));
  const float x1 = fmaxf(b4 ? a3 : a1, __shfl_xor_sync(0xffffffffu, b4 ? a1 : a3, 16));
  float amax = fmaxf(b3 ? x1 : x0, __shfl_xor_sync(0xffffffffu, b3 ? x0 : x1, 8));
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float inv_i = __shfl_sync(0xffffffffu, inv, 8 * i);
    p.o_out[(size_t(row) * kHeads + pos_head(h0 + i)) * kHeadDim + dim] =
        uint8_t(f32x2_to_e4m3x2(__fmul_rn(o[i], inv_i), 0.f) & 0xffu);
  }
  if ((lane & 7) == 0) {
    p.o_sf_out[pos_head(h0 + (lane >> 3)) * kSfAtomBytes + sf_atom_offset(row, quad)] = uint8_t(code);
    // (Non-mega: OPROJ reads the full-token atoms of o_sf_out; no per-pair atom copy.)
  }
}

}  // namespace attention_b13_16::ATTENTION_NS::attn
