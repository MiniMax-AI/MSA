/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// ATTN + COMBINE on the tensor cores, page-centric (MegaAttention numerics per split: S = Q . QMUL4(K),
// P = exp2(s c - m c + log2 448) -> E4M3, l = sum of FP32 P, O = P . QMUL4(V), published as the
// unnormalized BF16(O * scale_v) with (m, l) per (row, slot) in tagged records).
//
// Request b is served by CTAs b G .. b G + G - 1 (G = kAttnGroup). Each of them reads the request's
// 128 TopK records, orders the distinct selected pages by their first (row, slot) and takes every
// G-th: one item per distinct page. An item multiplies the request's Q tile (M = 128 columns = 8 rows x
// 16 heads) by the page's decoded keys (N = 128), runs the softmax per column (each thread owns one
// column's 32 keys of its worker group), multiplies P by the decoded values (N = 128 dims, B
// MN-major) and writes the split records of every (row, slot) that selected the page. TOPK writes the
// empty slots' records. COMBINE task (row, head), one per warp, merges the 16 splits in slot order and
// writes the MXFP8 output (o_out, o_sf_out in the 128x4 scale layout), read back by OPROJ.
#pragma once

#include "tc_score.cuh"

namespace attention_b3_8::ATTENTION_NS::attn {

constexpr int kCols = kRows * kHeads;  // 128: the MMA M of one request
constexpr int kCombineTasks = kTokens * kHeads * 2;  // (row, head, half of the head's dims)
static_assert(kCombineTasks <= kGrid * kWorkerWarps, "one COMBINE task per warp");
static_assert(kCols == kTileM, "a request's (row, head) columns fill the 128 tensor-memory lanes");

// Scratch (after SCORE: the whole region is free): the request's Q tile [128 columns][128 B], the page's
// decoded K and V [128 keys][128 B] (128B swizzle), P [128 keys][128 columns] (128B swizzle, MN-major) and
// the per-(row, quadrant, head) column maxima / sums.
constexpr uint32_t kQTile = 0;
constexpr uint32_t kKImage = kQTile + 16384;
constexpr uint32_t kVImage = kKImage + 16384;
constexpr uint32_t kPImage = kVImage + 16384;
constexpr uint32_t kPartMax = kPImage + 16384;     // f32 [8 rows][4 quadrants][16 heads]
constexpr uint32_t kPartSum = kPartMax + 2048;     // f32 [8 rows][4 quadrants][16 heads]
constexpr uint32_t kAttnScratchEnd = kPartSum + 2048;
static_assert(kAttnScratchEnd <= kAttnScratchBytes, "the ATTN images fit the scratch");

struct AttnItem {
  int logical, physical;
  uint8_t slot[kRows];  // the slot of each row that selected the page (0xff: not selected)
};
// Items whose page was selected by at most kGroupRows rows run on one worker group each (run_group_items);
// the others on all four groups together (run_items).
constexpr int kGroupRows = 2;
// A CTA runs its eligible items on the groups only when it has at least kGroupMinItems of them (fewer items
// gain little from the parallelism and lose the joint path's K/V prefetch and QK / PV overlap); with split
// items (every item has at most two rows, mostly one) from kGroupMinSplitItems.
constexpr int kGroupMinItems = 4;
constexpr int kGroupMinSplitItems = 3;

__device__ __forceinline__ uint8_t *rec_o(const Params &p, int row, int split, int head, int pair) {
  return p.arena + arena::kSplitORec + (((size_t(row) * kTopK + split) * kHeads + head) * (kHeadDim / 2) + pair) * 8;
}
__device__ __forceinline__ uint8_t *rec_stat(const Params &p, int row, int split, int head) {
  return p.arena + arena::kSplitStatRec + ((size_t(row) * kTopK + split) * kHeads + head) * 16;
}
// Output record r (dims 8 r .. 8 r + 7) of (row, head), see arena::kOutRec.
__device__ __forceinline__ uint8_t *out_rec(const Params &p, int row, int head, int r) {
  return p.arena + arena::kOutRec + ((size_t(row) * kHeads + head) * 16 + r) * 16;
}
// The merged E4M3 pair of this lane (dims 2 pair, 2 pair + 1 of the head, pair = 32 half + lane) as output records: lanes
// 4 j .. 4 j + 3 hold one record's eight dims (lane 4 j stores it with the group's scale code). Whole warp.
__device__ __forceinline__ void store_out_rec(const Params &p, int row, int head, int half, uint32_t q, uint32_t code,
                                              int lane, uint32_t tag) {
  const uint32_t n1 = __shfl_down_sync(0xffffffffu, q, 1), n2 = __shfl_down_sync(0xffffffffu, q, 2),
                 n3 = __shfl_down_sync(0xffffffffu, q, 3);
  if ((lane & 3) == 0) st_rec(out_rec(p, row, head, 8 * half + (lane >> 2)), q | (n1 << 16), n2 | (n3 << 16), code, tag);
}

// An empty split: m = -FLT_MAX, l = 0 and zero partials (COMBINE polls every record).
__device__ __forceinline__ void split_empty(const Params &p, int row, int split, int tid, int threads, uint32_t tag) {
  for (int i = tid; i < kHeads * (kHeadDim / 2); i += threads)
    st_rec64(rec_o(p, row, split, i / (kHeadDim / 2), i % (kHeadDim / 2)), 0u, tag);
  if (tid < kHeads) st_rec(rec_stat(p, row, split, tid), __float_as_uint(-3.402823466e+38f), 0u, 0u, tag);
}

// Every request's visible K / V pages fit a small L2 budget (18 KB per page): the producers prefetch them all after
// SCORE (see the kernel), so the copies after TOPK read L2.
constexpr int kKvPrefetchPages = 512;
__device__ __forceinline__ bool kv_prefetch_all(const int (&kv)[kBatch]) {
  int total = 0;
#pragma unroll
  for (int b = 0; b < kBatch; ++b) total += visible_pages(kv[b], kRows - 1);
  return total <= kKvPrefetchPages;
}

// The row clusters' K / V ring: one item (a K / V page pair, kKvBytes) per slot, kKvRingSlots of them in the page ring's
// 128 KB (instead of kRingSlots slots of kSlotBytes): every item of a CTA but the last kPairSlots - kKvRingSlots has its own
// slot, so the second round's copies are issued with the first round's instead of after its slots were released.
constexpr int kKvRingSlots = int(kRingBytes / kKvBytes);  // 7
static_assert(kKvBytes % 1024 == 0 && kKvRingSlots >= kGroups, "the K / V slots keep the 128B-swizzle alignment");
using KvRing = RingN<kKvRingSlots, kKvBytes>;
// The row-pair TOPK_ATTN kernel's K / V ring: item j is consumed by worker group j % kGroups, so a reused slot stays
// with its group (item 7 -> slot 3 at kPairSlots = 8; see GroupRingN).
using KvPairRing = GroupRingN<kKvRingSlots, kGroups, kKvBytes>;

// Two FP32 lanes at once (fma.rn.f32x2 / mul.rn.f32x2: per element exactly fma.rn.f32 / mul.rn.f32).
__device__ __forceinline__ void fma2_rn(float &d0, float &d1, float a0, float a1, float b) {
  asm("{\n\t.reg .b64 a, b, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 b, {%4, %4};\n\tmov.b64 d, {%0, %1};\n\t"
      "fma.rn.f32x2 d, a, b, d;\n\tmov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(a0), "f"(a1), "f"(b));
}
__device__ __forceinline__ void mul2_rn(float &d0, float &d1, float b) {
  asm("{\n\t.reg .b64 b, d;\n\tmov.b64 b, {%2, %2};\n\tmov.b64 d, {%0, %1};\n\t"
      "mul.rn.f32x2 d, d, b;\n\tmov.b64 {%0, %1}, d;\n\t}"
      : "+f"(d0), "+f"(d1)
      : "f"(b));
}

// ---- the item list (the 512 worker threads; thread = TopK record) ----
// The request's distinct item keys in ascending order: key = (logical page << 2) | row pair. When the request
// has more than kSplitPages pages (enough items for every group of its CTAs), a page's selecting rows are
// split into row pairs (rows 2 q, 2 q + 1 ->
// pair q), so every item holds at most two rows (the local page, which every row selects, becomes up to four
// items on different CTAs); otherwise the pair is 0 (one item per page: such pages are shared by many rows
// and served at once by the joint path). A presence bitmap over the keys, the key's item index = its rank
// (popcount of the bitmap below it) and this CTA takes every kAttnGroup-th item. The record that set a key's
// bit first writes the item's pages; every record of the item writes its row's slot. Returns the CTA's item
// count (on every thread). When every row of the request sees at most kTopK pages, TOPK selects all of them in
// page order (no ranking): the records are built here from the page table instead of being waited for.
// Scratch: the bitmap and its prefix counts (in ATTN's region, free until the first item).
constexpr int kSplitPages = 2 * kAttnGroup;  // more than two pages per CTA of the request's group
// One-row items (key = (logical page << 3) | row) when every (row, slot) selection fits one round of the group's
// CTAs' worker groups, or when a split list needs two rounds anyway: a one-row item costs one row's softmax / PV /
// epilogue (a page selected by both rows of a pair is decoded twice, on two groups that run in parallel).
constexpr bool kSingleRowFits = 4 * kAttnGroup >= kRows * kTopK;  // B <= 4
// Split lists of B >= 6 need two rounds of the groups anyway (B = 5 keeps its row pairs: about one round).
constexpr bool kSingleRowSplit = 4 * kAttnGroup < 100;
constexpr int kKeyWords = kMaxPages * 8 / 32;                       // 2048
constexpr int kWordsPerThread = kKeyWords / kWorkerThreads;         // 4
constexpr uint32_t kListBitmap = kPartMax;                          // u32 [kKeyWords]
constexpr uint32_t kListPrefix = kListBitmap + kKeyWords * 4;       // u32 [kKeyWords]
constexpr uint32_t kListWarpTotal = kListPrefix + kKeyWords * 4;    // u32 [kWorkerWarps]
static_assert(kListWarpTotal + 4 * kWorkerWarps <= kAttnScratchBytes, "the list scratch fits ATTN's region");
static_assert(kKeyWords == kWordsPerThread * kWorkerThreads && kKeyWords / kWorkerWarps == 32 * kWordsPerThread,
              "whole bitmap words per worker thread");
// One-row item t of request-group CTA jc: row r, slot s (false: no such item). The TOPK CTA of row r (jc = kTopkGroupBase
// + r) takes slots 0 .. kTopkSlots - 1 of its own row; the other kAttnGroup - kRows CTAs take the remaining slots
// i = 8 (s - kTopkSlots) + r round robin (slot-major: the local page, which waits for this call's cache rows, last).
constexpr int kTopkSlots = kRows * kTopK / kAttnGroup;
constexpr int kOtherCtas = kAttnGroup - kRows;
static_assert(kTopkSlots <= kMaxAttnItems && (kRows * (kTopK - kTopkSlots) + kOtherCtas - 1) / kOtherCtas <= kMaxAttnItems,
              "every CTA's one-row items fit its list");
__device__ __forceinline__ bool one_row_item(int jc, int t, int &r, int &s) {
  if (jc >= kTopkGroupBase) {
    r = jc - kTopkGroupBase;
    s = t;
    return t < kTopkSlots;
  }
  const int i = jc + kOtherCtas * t;
  r = i % kRows;
  s = kTopkSlots + i / kRows;
  return s < kTopK;
}
// own_row: this CTA ran its row's TOPK (its selection: logical pages at score::kIds, physical pages in own_phys).
template <bool kDiag>
__device__ __forceinline__ int build_items(const Params &p, const Deadline<kDiag> &dl, int cta, int kv, uint8_t *scratch,
                                           AttnItem *items, int *joint, bool own_row, const int *own_phys, uint32_t tag,
                                           int tid) {
  const int b = attn_request(cta);
  if (b < 0) return 0;
  constexpr int kRecs = kRows * kTopK;     // 128
  constexpr uint32_t kNone = 0xffffffffu;  // an empty slot (logical page -1)
  const bool split = visible_pages(kv, kRows - 1) > kSplitPages;
  const bool single = kSingleRowFits || (split && kSingleRowSplit);
  uint32_t *bitmap = reinterpret_cast<uint32_t *>(scratch + kListBitmap);
  uint32_t *prefix = reinterpret_cast<uint32_t *>(scratch + kListPrefix);
  uint32_t *warp_total = reinterpret_cast<uint32_t *>(scratch + kListWarpTotal);
  const int lane = tid & 31, warp = tid >> 5;
  if (single) {
    // One-row items: every (row, slot) selection is its own item (a row's slots hold distinct pages), so the list
    // needs no ranking: a static assignment (one_row_item) where each CTA polls only the TopK records of its own items
    // and a TOPK CTA reads its own row's selection from shared memory. Without TopK (every row sees at most 16 pages)
    // the slots beyond a row's pages are compacted out; with TopK every slot of every row holds a page (each row sees
    // at least 16), so the count is known to every thread without a record.
    const int jc = cta - b * kAttnGroup;
    const bool direct = visible_pages(kv, kRows - 1) <= kTopK;
    const bool own = own_row && jc >= kTopkGroupBase && !direct;
    int count = 0;
#pragma unroll
    for (int t = 0; t < kMaxAttnItems; ++t) {
      int r, s;
      count += one_row_item(jc, t, r, s) && (!direct || s < visible_pages(kv, r)) ? 1 : 0;
    }
    if (warp == 0) {
      int r = 0, s = 0;
      const bool valid = lane < kMaxAttnItems && one_row_item(jc, lane, r, s) && (!direct || s < visible_pages(kv, r));
      uint4 t = make_uint4(kNone, 0u, 0u, 0u);
      if (valid) {
        if (direct) {
          t.x = uint32_t(s);
          t.y = uint32_t(__ldg(p.kv_indices + p.kv_table_stride * b + s));
        } else if (own) {
          t.x = uint32_t(reinterpret_cast<const int *>(scratch + score::kIds)[s]);
          t.y = uint32_t(own_phys[s]);
        } else {
          t = ld_rec(score::topk_record(p, kRows * b + r, s));  // written by the TOPK stage kernel (read once)
        }
      }
      const uint32_t vm = __ballot_sync(0xffffffffu, valid);
      if (valid) {
        // The slot bytes: 0xff except row r's (two little-endian words of four rows each).
        AttnItem &it = items[__popc(vm & ((1u << lane) - 1u))];
        const uint32_t mine = (0xffffffffu & ~(0xffu << (8 * (r & 3)))) | (uint32_t(s) << (8 * (r & 3)));
        it.logical = int(t.x);
        it.physical = int(t.y);
        reinterpret_cast<uint32_t *>(it.slot)[0] = r < 4 ? mine : 0xffffffffu;
        reinterpret_cast<uint32_t *>(it.slot)[1] = r < 4 ? 0xffffffffu : mine;
      }
      if (lane == 0) *joint = count >= 2 ? 0 : count;  // one item: the joint path (all four groups)
    }
    worker_sync();
    return count;
  }
  for (int i = tid; i < kMaxAttnItems * kRows; i += kWorkerThreads) items[i / kRows].slot[i % kRows] = 0xffu;
#pragma unroll
  for (int k = 0; k < kWordsPerThread; ++k) bitmap[kWordsPerThread * tid + k] = 0u;
  uint4 t = make_uint4(kNone, 0u, 0u, 0u);
  if (tid < kRecs) {
    const int r = tid / kTopK, s = tid % kTopK;
    if (visible_pages(kv, kRows - 1) <= kTopK) {
      if (s < visible_pages(kv, r)) {
        t.x = uint32_t(s);
        t.y = uint32_t(__ldg(p.kv_indices + p.kv_table_stride * b + s));
      }
    } else {
      t = ld_rec(score::topk_record(p, kRows * b + r, s));  // written by the TOPK stage kernel (read once)
    }
  }
  worker_sync();
  const uint32_t page = t.x;
  const uint32_t key = page == kNone ? kNone : (page << 3) | (single ? uint32_t(tid / kTopK) : 0u);
  bool owner = false;
  if (tid < kRecs && key != kNone) {
    const uint32_t bit = 1u << (key & 31u);
    owner = (atomicOr(bitmap + (key >> 5), bit) & bit) == 0u;
  }
  worker_sync();
  {
    int cw[kWordsPerThread], c = 0;
#pragma unroll
    for (int k = 0; k < kWordsPerThread; ++k) {
      cw[k] = __popc(bitmap[kWordsPerThread * tid + k]);
      c += cw[k];
    }
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    int run = incl - c;
#pragma unroll
    for (int k = 0; k < kWordsPerThread; ++k) {
      prefix[kWordsPerThread * tid + k] = uint32_t(run);
      run += cw[k];
    }
    if (lane == 31) warp_total[warp] = uint32_t(incl);
  }
  worker_sync();
  int distinct = 0;
#pragma unroll
  for (int w = 0; w < kWorkerWarps; ++w) distinct += int(warp_total[w]);
  const int jc = cta - b * kAttnGroup;
  if (tid < kRecs && key != kNone) {
    const int word = int(key >> 5);
    int rank = int(prefix[word]) + __popc(bitmap[word] & ((1u << (key & 31u)) - 1u));
    for (int w = 0; w < word / (32 * kWordsPerThread); ++w) rank += int(warp_total[w]);
    if (rank % kAttnGroup == jc) {
      AttnItem &it = items[rank / kAttnGroup];
      if (owner) {
        it.logical = int(page);
        it.physical = int(t.y);
      }
      it.slot[tid / kTopK] = uint8_t(tid % kTopK);
    }
  }
  worker_sync();
  const int count = distinct > jc ? (distinct - jc + kAttnGroup - 1) / kAttnGroup : 0;
  // With at least kGroupMinItems group items (pages selected by at most kGroupRows rows): joint items first,
  // then the group items, each in page order (stable partition by warp 0, lane = item; kMaxAttnItems <= 32).
  // Otherwise every item is a joint item, in page order.
  static_assert(kMaxAttnItems <= 32, "one lane per item");
  if (tid < 32) {
    AttnItem mine{};
    bool is_joint = false;
    if (tid < count) {
      mine = items[tid];
      int rows = 0;
#pragma unroll
      for (int r = 0; r < kRows; ++r) rows += mine.slot[r] != 0xffu ? 1 : 0;
      is_joint = rows > kGroupRows;
    }
    const uint32_t valid = __ballot_sync(0xffffffffu, tid < count);
    const uint32_t jm = __ballot_sync(0xffffffffu, is_joint) & valid;
    const int nj = __popc(jm);
    const bool grouped = count - nj >= (single ? 2 : split ? kGroupMinSplitItems : kGroupMinItems);
    __syncwarp();
    if (grouped && tid < count) {
      const uint32_t below = (1u << tid) - 1u;
      items[is_joint ? __popc(jm & below) : nj + __popc(valid & ~jm & below)] = mine;
    }
    if (tid == 0) *joint = grouped ? nj : count;
  }
  worker_sync();
  return count;
}

// ---- producer: the K / V page of every item (ring items from item0) ----
// Pages that may hold rows written by this call (the FIN stage kernel's K / V cache rows) are copied after
// griddepcontrol.wait.
template <bool kDiag>
__device__ __forceinline__ void produce_attn(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, int kv,
                                             const AttnItem *items, int count, uint32_t item0) {
  const uint64_t policy = l2_evict_first();
  bool kv_ready = false;
  for (int i = 0; i < count; ++i) {
    const AttnItem &it = items[i];
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    if (!kv_ready && it.logical >= new_row_page(kv)) {
      pdl_wait();  // (the stage kernel's trigger: its workers)
      fence_proxy_async_global();
      kv_ready = true;
    }
    ring_expect(ring, item, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, it.physical, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(it.physical) * p.k_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(it.physical) * p.v_data_stride, kPageDataBytes,
             ring.full_bar(item), policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(it.physical) * p.v_scale_stride, kPageScaleBytes,
             ring.full_bar(item), policy);
  }
}

// The K / V pages of one row's selection slots s0, s0 + step, .. (at most max_items; the selection's valid slots, logical
// page >= 0, are a prefix) as ring items item0 ..: the same items, in the same order, as the workers' list built from that
// selection (ra_build_items / build_pair_items). The producer issues them as soon as the selection exists (topk_done)
// instead of after the workers' list. table (not null): every row of the request sees at most kTopK pages, so the
// selection is the row's vis pages in order (slot s = page s, no TopK ranking): the slots from the page table, issued
// without waiting for the selection (pages that may hold this call's rows after griddepcontrol.wait, the others before
// it). Returns the item count.
template <bool kDiag, class R>
__device__ __forceinline__ int produce_attn_slots(const Params &p, const Deadline<kDiag> &dl, const R &ring, int kv,
                                                  const int *ids, const int *phys, int s0, int step, int max_items,
                                                  uint32_t item0, const int *table = nullptr, int vis = 0) {
  const uint64_t policy = l2_evict_first();
  bool kv_ready = false;
  int i = 0;
  for (int s = s0; s < kTopK && i < max_items; s += step, ++i) {
    const int logical = table != nullptr ? (s < vis ? s : -1) : ids[s];
    if (logical < 0) break;
    const int physical = table != nullptr ? __ldg(table + s) : phys[s];
    const uint32_t item = item0 + uint32_t(i);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    if (!kv_ready && logical >= new_row_page(kv)) {
      pdl_wait();  // (the stage kernel's trigger: its workers)
      fence_proxy_async_global();
      kv_ready = true;
    }
    ring_expect(ring, item, kKvBytes);
    tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, physical, ring.full_bar(item), policy);
    bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes, ring.full_bar(item),
             policy);
    bulk_g2s(slot + kKvVData, p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes, ring.full_bar(item),
             policy);
    bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes, ring.full_bar(item),
             policy);
  }
  return i;
}

// The request's Q tile (column = 16 r + h, 128 B of E4M3 dims, 128B swizzle) from the Q finishers'
// tagged records (all 512 worker threads, every load of a thread in flight at once; written by the FIN stage kernel,
// read once after griddepcontrol.wait), then a proxy fence and the worker barrier.
template <bool kDiag>
__device__ __forceinline__ void stage_q_tile(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int b,
                                             uint32_t tag, int tid) {
  constexpr int kRecs = kCols * (kHeadDim / 8);  // 2048
  constexpr int kPer = kRecs / kWorkerThreads;   // 4
  static_assert(kRecs % kWorkerThreads == 0, "whole Q records per thread");
  const uint8_t *base = p.arena + arena::kQRec + size_t(kRows * b) * kHeads * (kHeadDim / 8) * 16;
  uint4 v[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k) v[k] = ld_rec(base + size_t(tid + k * kWorkerThreads) * 16);
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    // record i = (col = 16 r + h) * 16 + m (records of a request are [row][head][m])
    const int i = tid + k * kWorkerThreads, col = i / (kHeadDim / 8), m = i % (kHeadDim / 8);
    *reinterpret_cast<uint2 *>(scratch + kQTile + sw128_offset(col, 8 * m)) = make_uint2(v[k].x, v[k].y);
  }
  fence_proxy_async_shared();
  worker_sync();
}

// A quarter (dims 32 qq .. 32 qq + 31) of one key row of a K/V page decoded (QMUL4) into a [key][128 B]
// 128B-swizzled image. K: TMA-loaded 128B-swizzled 64-byte rows; V: dense rows. Callers give a warp eight keys x four
// quarters (key = unit / 4, qq = unit % 4): the dense V rows are then read as 512 contiguous bytes per warp (one key per
// lane would put 16 lanes on the same banks), the swizzled K rows and both image stores stay conflict-free.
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

// decode_kv_quarter<false> in two halves: the quarter's codes and scale word into registers (while the slot is held),
// then the QMUL4 decode into the V image (after the slot was released; same values, same image).
__device__ __forceinline__ void load_v_quarter(uint32_t slot, int key, int qq, uint4 &packed, uint32_t &sw) {
  packed = lds_128(slot + kKvVData + key * 64 + qq * 16);
  sw = lds_u32(slot + kKvVScale + key * 8 + (qq >> 1) * 4);
}
__device__ __forceinline__ void store_v_quarter(uint32_t image, int key, int qq, const uint4 &packed, uint32_t sw) {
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

// Per column (16 per lane) the maximum over the warp's 32 lanes (redux.sync: the exact maximum, as the max
// butterfly), returned on lane h < 16 for column h.
__device__ __forceinline__ float column_max16(const float (&v)[16], int lane) {
  float mine = 0.f;
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    float m = v[h];
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(m) : "f"(m));
    mine = lane == h ? m : mine;
  }
  return mine;
}

// The item's tensor-core products, transposed so that a page selected by few rows costs few warps:
// S^T [128 keys (lanes)][128 columns 16 r + h] = K . Q^T (both K-major), and O^T [128 dims (lanes)][128
// columns] = V^T . P with P [keys][columns] (both operands MN-major). Region: 128 columns.
__device__ __forceinline__ void issue_qk(uint32_t region, uint32_t scratch_u32) {
#pragma unroll
  for (int k = 0; k < kHeadDim / 32; ++k)
    mma_f8_ss_t<kCols, false, false>(region, sw128_desc(scratch_u32 + kKImage) + uint64_t(2 * k),
                                     sw128_desc(scratch_u32 + kQTile) + uint64_t(2 * k), k != 0);
}
__device__ __forceinline__ void issue_pv(uint32_t region, uint32_t scratch_u32) {
#pragma unroll
  for (int k = 0; k < kPage / 32; ++k)
    mma_f8_ss_t<kCols, true, true>(region, sw128_mn_desc(scratch_u32 + kVImage) + uint64_t(k * (32 * 128 / 16)),
                                   sw128_mn_desc(scratch_u32 + kPImage) + uint64_t(k * (32 * 128 / 16)), k != 0);
}

// Softmax of row r's 16 columns over the page's keys (the four warps of one worker group; thread = key
// 32 quad + lane): per column the max over the valid keys, P = exp2(s c - m c + log2 448) as E4M3 into the
// P image (MN-major: [key][column]) and the FP32 partial sums of P (per quadrant) into part_sum.
__device__ __forceinline__ void softmax_row(uint8_t *scratch, uint32_t region, int r, int valid, float c, int group,
                                            int quad, int lane) {
  float *part_max = reinterpret_cast<float *>(scratch + kPartMax) + r * 64;
  float *part_sum = reinterpret_cast<float *>(scratch + kPartSum) + r * 64;
  const int key = 32 * quad + lane;
  uint32_t v[16];
  tmem_ld16(region + uint32_t(kHeads * r) + (uint32_t(32 * quad) << 16), v);
  float s[16];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) s[h] = key < valid ? __uint_as_float(v[h]) : -3.402823466e+38f;
  const float wmax = column_max16(s, lane);
  if (lane < kHeads) part_max[quad * kHeads + lane] = wmax;
  group_sync(group);
  const int hc = lane >> 1;
  const float m = fmaxf(fmaxf(part_max[hc], part_max[kHeads + hc]), fmaxf(part_max[2 * kHeads + hc], part_max[3 * kHeads + hc]));
  const float bias_mine = __fmaf_rn(m, -c, 8.807354922057604f);
  float e[16];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) e[h] = ex2_approx(__fmaf_rn(s[h], c, __shfl_sync(0xffffffffu, bias_mine, 2 * h)));
  const uint4 pw = make_uint4(f32x4_to_e4m3x4(e[0], e[1], e[2], e[3]), f32x4_to_e4m3x4(e[4], e[5], e[6], e[7]),
                              f32x4_to_e4m3x4(e[8], e[9], e[10], e[11]), f32x4_to_e4m3x4(e[12], e[13], e[14], e[15]));
  *reinterpret_cast<uint4 *>(scratch + kPImage + key * 128 + ((r ^ (key & 7)) << 4)) = pw;
  const float wsum = butterfly16<false>(e, lane);
  if ((lane & 1) == 0) part_sum[quad * kHeads + (lane >> 1)] = wsum;
}

// Row r's split records from O^T (thread = dim 32 quad + lane, 16 heads): BF16 (O * scale_v) pairs (dims
// 2p, 2p + 1) per head, written by whole warps (even lanes heads 0..7, odd lanes heads 8..15: two 128 B
// runs per store), then the (m, l) stat records of the 16 heads (quadrant 0's warp).
__device__ __forceinline__ void epilogue_row(const Params &p, uint8_t *scratch, uint32_t region, int r, int row,
                                             int slot, int quad, int lane, uint32_t tag) {
  const int dim = 32 * quad + lane;
  uint32_t v[16];
  tmem_ld16(region + uint32_t(kHeads * r) + (uint32_t(32 * quad) << 16), v);
  const float vs = p.v_out_scale;
  const bool odd = (lane & 1) != 0;
#pragma unroll
  for (int j = 0; j < kHeads / 2; ++j) {
    const __nv_bfloat162 o =
        __floats2bfloat162_rn(__fmul_rn(__uint_as_float(v[j]), vs), __fmul_rn(__uint_as_float(v[j + 8]), vs));
    const uint32_t mine = *reinterpret_cast<const uint32_t *>(&o);  // lo: head j, hi: head j + 8
    const uint32_t other = __shfl_xor_sync(0xffffffffu, mine, 1);
    const uint32_t rec = odd ? __byte_perm(other, mine, 0x7632) : __byte_perm(mine, other, 0x5410);
    st_rec64(rec_o(p, row, slot, odd ? j + 8 : j, dim >> 1), rec, tag);
  }
  if (quad == 0 && lane < kHeads) {
    const float *part_max = reinterpret_cast<const float *>(scratch + kPartMax) + r * 64;
    const float *part_sum = reinterpret_cast<const float *>(scratch + kPartSum) + r * 64;
    const float m = fmaxf(fmaxf(part_max[lane], part_max[kHeads + lane]),
                          fmaxf(part_max[2 * kHeads + lane], part_max[3 * kHeads + lane]));
    const float l = __fadd_rn(__fadd_rn(__fadd_rn(part_sum[lane], part_sum[kHeads + lane]), part_sum[2 * kHeads + lane]),
                              part_sum[3 * kHeads + lane]);
    st_rec(rec_stat(p, row, slot, lane), __float_as_uint(m), __float_as_uint(l), 0u, tag);
  }
}

// The CTA's items on the 512 worker threads, software-pipelined over two tensor-memory regions (item i in
// columns 128 (i & 1) ..): while PV(i) runs, the next page's K is decoded and QK(i + 1) issued; its V is
// decoded after PV(i) has read the V image. Worker group g owns rows g and g + 4 (softmax and epilogue of
// the rows that selected the page); thread tid (key / dim = 32 quad + lane) of quadrant quad = warp % 4.
// Decode: thread (key = tid / 4, quarter = tid % 4).
template <bool kDiag>
__device__ __forceinline__ void run_items(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                          uint8_t *scratch, uint32_t tmem, const AttnItem *items, int count, int b,
                                          int kv, uint32_t item0, uint32_t qk_bar, uint32_t pv_bar, uint32_t tag,
                                          int tid, int warp, int lane) {
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int g = warp / kGroupWarps, quad = warp % kGroupWarps;
  const int dkey = tid >> 2, dq = tid & 3;
  const float c = p.softmax_log2_scale;
  uint32_t qk_phase = 0u, pv_phase = 0u;
  {
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item0);
    decode_kv_quarter<true>(slot, scratch_u32 + kKImage, dkey, dq);
    decode_kv_quarter<false>(slot, scratch_u32 + kVImage, dkey, dq);
    fence_proxy_async_shared();
    worker_sync();
    if (warp == 0) {
      if (elect_one()) {
        ring_release(ring, item0);
        tc_fence_after();
        issue_qk(tmem + kTmemAttn, scratch_u32);
        tc_commit(qk_bar);
      }
      __syncwarp();
    }
  }
  for (int i = 0; i < count; ++i) {
    const AttnItem &it = items[i];
    const uint32_t region = tmem + kTmemAttn + uint32_t(kCols * (i & 1));
    const bool next = i + 1 < count;
    mbar_wait<kDiag>(p, dl, 0x760u, qk_bar, qk_phase);
    qk_phase ^= 1u;
    tc_fence_after();
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
      const int r = g + 4 * j;
      if (it.slot[r] != 0xffu)
        softmax_row(scratch, region, r, score::valid_tokens(kv, r, it.logical), c, g, quad, lane);
    }
    fence_proxy_async_shared();
    tc_fence_before();
    worker_sync();
    if (warp == 0) {
      if (elect_one()) {
        tc_fence_after();
        issue_pv(region, scratch_u32);
        tc_commit(pv_bar);
      }
      __syncwarp();
    }
    uint32_t nslot = 0u;
    if (next) {
      // QK(i) is complete (waited above): the K image is free.
      nslot = ring_acquire<kDiag>(p, dl, ring, item0 + uint32_t(i + 1));
      decode_kv_quarter<true>(nslot, scratch_u32 + kKImage, dkey, dq);
      fence_proxy_async_shared();
      tc_fence_before();
      worker_sync();
      if (warp == 0) {
        if (elect_one()) {
          tc_fence_after();
          issue_qk(tmem + kTmemAttn + uint32_t(kCols * ((i + 1) & 1)), scratch_u32);
          tc_commit(qk_bar);
        }
        __syncwarp();
      }
    }
    mbar_wait<kDiag>(p, dl, 0x761u, pv_bar, pv_phase);
    pv_phase ^= 1u;
    tc_fence_after();
#pragma unroll 1
    for (int j = 0; j < 2; ++j) {
      const int r = g + 4 * j;
      if (it.slot[r] != 0xffu) epilogue_row(p, scratch, region, r, kRows * b + r, it.slot[r], quad, lane, tag);
    }
    if (next) {
      // PV(i) is complete: the V image is free.
      decode_kv_quarter<false>(nslot, scratch_u32 + kVImage, dkey, dq);
      fence_proxy_async_shared();
    }
    tc_fence_before();
    worker_sync();  // the region, the P image and the partials are read; the next V image is complete
    if (next && tid == 0) ring_release(ring, item0 + uint32_t(i + 1));
  }
}

// ---- group items: pages selected by one or two rows, one item per worker group ----
// Item j of the list -> group j % 4 (ring item item0 + j: a group always uses the same ring slot). The group
// decodes the page's keys into its tensor-memory operand (thread = key, the SCORE decode) and its values
// into its own V image, issues the QK products of the item's rows (TS form, S^T [128 keys][16 heads] per row)
// and per row runs the softmax (P^T K-major in its own P image), the PV product (O^T [128 dims][16 heads],
// N = 16) and the epilogue. Same per-split arithmetic as run_items (scores, P, l, O partials and stats).
// Scratch (after the joint items: the whole region is free): the request's Q tile at kQTile, then per group
// a V image, a P image [16 heads][128 keys] and the per-quadrant column maxima / sums.
constexpr uint32_t kGVImage = kQTile + 16384;          // [4 groups][128 keys][128 B] (SW128)
constexpr uint32_t kGPImage = kGVImage + 4 * 16384;    // [4 groups][128 keys][16 B] (MN-major, no swizzle)
constexpr uint32_t kGPart = kGPImage + 4 * 2048;       // f32 [4 groups][max | sum][4 quadrants][16 heads]
constexpr uint32_t kGScratchEnd = kGPart + 4 * 512;
static_assert(kGScratchEnd <= kAttnScratchBytes, "the group ATTN images fit the scratch");
// Tensor memory per group (after the joint items): key operand (32 columns), S^T and O^T of two rows.
constexpr uint32_t kTmemGroupCols = 32 + 2 * 16 * kGroupRows;
static_assert(kTmemAttn + kGroups * kTmemGroupCols <= kTmemCols, "the group ATTN columns fit");

// Softmax of row r's 16 columns (S^T at s_col, this warp's quadrant) over the page's keys: P into the
// group's MN-major P image ([key][head] bytes) and the FP32 partial maxima per quadrant; e keeps the FP32 P values for
// the partial sums (group_row_sum, while the PV product runs).
__device__ __forceinline__ void softmax_group_row(uint8_t *pimg, float *pmax, uint32_t s_col, int valid, float c,
                                                  int group, int quad, int lane, float (&e)[16]) {
  const int key = 32 * quad + lane;
  uint32_t v[16];
  tmem_ld16(s_col + (uint32_t(32 * quad) << 16), v);
  float s[16];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) s[h] = __uint_as_float(v[h]);
  if (valid < kPage) {  // the row's local page (uniform over the group): its keys >= valid are masked
#pragma unroll
    for (int h = 0; h < kHeads; ++h) s[h] = key < valid ? s[h] : -3.402823466e+38f;
  }
  const float wmax = column_max16(s, lane);
  if (lane < kHeads) pmax[quad * kHeads + lane] = wmax;
  group_sync(group);
  const int hc = lane >> 1;
  const float m = fmaxf(fmaxf(pmax[hc], pmax[kHeads + hc]), fmaxf(pmax[2 * kHeads + hc], pmax[3 * kHeads + hc]));
  const float bias_mine = __fmaf_rn(m, -c, 8.807354922057604f);
#pragma unroll
  for (int h = 0; h < kHeads; ++h) e[h] = ex2_approx(__fmaf_rn(s[h], c, __shfl_sync(0xffffffffu, bias_mine, 2 * h)));
  // P [key][16 heads]: one 16-byte row per key (the PV product's MN-major B operand, see mn16_desc).
  *reinterpret_cast<uint4 *>(pimg + key * 16) =
      make_uint4(f32x4_to_e4m3x4(e[0], e[1], e[2], e[3]), f32x4_to_e4m3x4(e[4], e[5], e[6], e[7]),
                 f32x4_to_e4m3x4(e[8], e[9], e[10], e[11]), f32x4_to_e4m3x4(e[12], e[13], e[14], e[15]));
}
// The FP32 partial sums of the row's P per quadrant (the butterfly of the FP32 P values of softmax_group_row).
__device__ __forceinline__ void group_row_sum(float *psum, const float (&e)[16], int quad, int lane) {
  const float wsum = butterfly16<false>(e, lane);
  if ((lane & 1) == 0) psum[quad * kHeads + (lane >> 1)] = wsum;
}

// Row r's split records from O^T at o_col (thread = dim 32 quad + lane), as epilogue_row; the (m, l) stat
// records from the group's partials (quadrant 0's warp).
__device__ __forceinline__ void epilogue_group_row(const Params &p, const float *pmax, const float *psum,
                                                   uint32_t o_col, int row, int slot, int quad, int lane,
                                                   uint32_t tag) {
  const int dim = 32 * quad + lane;
  uint32_t v[16];
  tmem_ld16(o_col + (uint32_t(32 * quad) << 16), v);
  const float vs = p.v_out_scale;
  const bool odd = (lane & 1) != 0;
#pragma unroll
  for (int j = 0; j < kHeads / 2; ++j) {
    const __nv_bfloat162 o =
        __floats2bfloat162_rn(__fmul_rn(__uint_as_float(v[j]), vs), __fmul_rn(__uint_as_float(v[j + 8]), vs));
    const uint32_t mine = *reinterpret_cast<const uint32_t *>(&o);  // lo: head j, hi: head j + 8
    const uint32_t other = __shfl_xor_sync(0xffffffffu, mine, 1);
    const uint32_t rec = odd ? __byte_perm(other, mine, 0x7632) : __byte_perm(mine, other, 0x5410);
    st_rec64(rec_o(p, row, slot, odd ? j + 8 : j, dim >> 1), rec, tag);
  }
  if (quad == 0 && lane < kHeads) {
    const float m = fmaxf(fmaxf(pmax[lane], pmax[kHeads + lane]), fmaxf(pmax[2 * kHeads + lane], pmax[3 * kHeads + lane]));
    const float l = __fadd_rn(__fadd_rn(__fadd_rn(psum[lane], psum[kHeads + lane]), psum[2 * kHeads + lane]),
                              psum[3 * kHeads + lane]);
    st_rec(rec_stat(p, row, slot, lane), __float_as_uint(m), __float_as_uint(l), 0u, tag);
  }
}

// ---- row pairs (kRowPair, see config.cuh) ----
// Tensor memory (after the four groups' item columns): the BF16 split partials of the CTA's eight slots, 8 columns per
// local slot (lane = dim d; column j = the record word of epilogue_group_row: dims 2 (d >> 1), 2 (d >> 1) + 1 of head
// j + 8 (d & 1)), then the slots' (m, l), 2 columns per local slot (lane = head, quadrant 0).
constexpr uint32_t kTmemPairStage = kTmemAttn + kGroups * kTmemGroupCols;
constexpr uint32_t kTmemPairStats = kTmemPairStage + kPairSlots * 8;
static_assert(kTmemPairStats + kPairSlots * 2 <= kTmemCols, "the staged split partials fit tensor memory");
// Scratch, written after the CTA's items (their V images are free): the words of this CTA's heads (kRankHeads k ..) of
// every rank's slots, [source rank][kPairSlots local slots][kRankHeads heads][64 dim pairs] (u32): this CTA's own block
// at its rank, the other ranks' blocks pushed by them (one bulk copy each once this CTA freed the region); then this
// CTA's own (m, l) [local slot][head of the rank] (float2). Above FINAL's region.
constexpr uint32_t kPairOwn = 32768;
constexpr uint32_t kPairRankBytes = kPairSlots * kRankHeads * (kHeadDim / 2) * 4;  // one rank's block (16 / 4 KB)
constexpr uint32_t kPairOwnStats = kPairOwn + kRowCtas * kPairRankBytes;
constexpr uint32_t kPairRecvStats = kPairOwnStats + kPairSlots * kRankHeads * 8;
// st.async bytes of the other ranks' statistics (peer_stats) and bulk-copy bytes of their words (pair_full) per call.
constexpr uint32_t kPairStatsBytes = (kRowCtas - 1) * kPairSlots * kRankHeads * 8;
constexpr uint32_t kPairRecvBytes = (kRowCtas - 1) * kPairRankBytes;
// The block of CTA rank `of` in the compact per-peer arrays of CTA rank `at` (the staged words, peer_stats): 0 .. R - 2.
__host__ __device__ constexpr int peer_index(int at, int of) { return (of - at - 1 + kRowCtas) % kRowCtas; }
// The merge's per-head split weights (f32 [kRankHeads heads][32]: w of the 16 splits, then 1 / L and the mask of the
// non-empty splits), computed by pair_merge_weights while the peers' words are in flight.
constexpr uint32_t kPairMergeW = kPairRecvStats + kPairStatsBytes;
// The words of the other ranks' heads, staged [peer_index][local slot][head of that rank][dim pair] and pushed by one bulk
// copy per peer into its receive block (pair_push). Above every region FINAL writes and below the Wo scale atoms.
constexpr uint32_t kPairStage = 69632;
static_assert(kPairOwn >= kGVImage && kPairRecvStats + kPairStatsBytes <= kGPImage,
              "the row cluster's exchange regions reuse the V images");
static_assert(kPairMergeW % 16 == 0 && kPairMergeW + kRankHeads * 32 * 4 <= kGPImage, "the merge weights fit");
static_assert(kPairStage % 16 == 0 && kPairStage >= kPairMergeW + kRankHeads * 32 * 4 &&
                  kPairStage + kPairRecvBytes <= kGScratchEnd,
              "the staged peer words fit after the merge weights");

__device__ __forceinline__ void tmem_st2(uint32_t addr, uint32_t v0, uint32_t v1) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(v0), "r"(v1) : "memory");
}

// Row-pair epilogue of row r's split: the BF16 (O * scale_v) record words of epilogue_group_row into the tensor-memory
// stage of the slot (stage_col), the (m, l) of the 16 heads into its statistics columns (quadrant 0's warp, lane = head).
__device__ __forceinline__ void epilogue_pair_row(const Params &p, const float *pmax, const float *psum, uint32_t o_col,
                                                  uint32_t stage_col, uint32_t stats_col, int quad, int lane) {
  const uint32_t lanes = uint32_t(32 * quad) << 16;
  uint32_t v[16];
  tmem_ld16(o_col + lanes, v);
  const float vs = p.v_out_scale;
  const bool odd = (lane & 1) != 0;
  uint32_t rec[kHeads / 2];
#pragma unroll
  for (int j = 0; j < kHeads / 2; ++j) {
    const __nv_bfloat162 o =
        __floats2bfloat162_rn(__fmul_rn(__uint_as_float(v[j]), vs), __fmul_rn(__uint_as_float(v[j + 8]), vs));
    const uint32_t mine = *reinterpret_cast<const uint32_t *>(&o);  // lo: head j, hi: head j + 8
    const uint32_t other = __shfl_xor_sync(0xffffffffu, mine, 1);
    rec[j] = odd ? __byte_perm(other, mine, 0x7632) : __byte_perm(mine, other, 0x5410);
  }
  tmem_st8(stage_col + lanes, rec);
  if (quad == 0) {  // lanes >= 16 store values the merge never reads
    const int h = lane & (kHeads - 1);
    const float m = fmaxf(fmaxf(pmax[h], pmax[kHeads + h]), fmaxf(pmax[2 * kHeads + h], pmax[3 * kHeads + h]));
    const float l = __fadd_rn(__fadd_rn(__fadd_rn(psum[h], psum[kHeads + h]), psum[2 * kHeads + h]), psum[3 * kHeads + h]);
    tmem_st2(stats_col, __float_as_uint(m), __float_as_uint(l));
  }
  tmem_wait_st();
}

// One worker group over its items (j = group, group + 4, ..). qk_bar / pv_bar: the group's own barriers
// (one commit each per item / per row). kPair: row-pair items (epilogue_pair_row; slot0 = the CTA's first slot).
// fenced_bar (if not 0): one arrival per group once it has passed its last proxy fence (the P image of its last item's
// last row; a group without items at once): the producer's OPROJ weight copies may then land without holding a fence.
template <bool kDiag, bool kPair = false, class R = Ring>
__device__ __forceinline__ void run_group_items(const Params &p, const Deadline<kDiag> &dl, const R &ring,
                                                uint8_t *scratch, uint32_t tmem, const AttnItem *items, int count,
                                                int b, int kv, uint32_t item0, uint32_t qk_bar, uint32_t pv_bar,
                                                uint32_t tag, int group, int quad, int lane, int slot0 = 0,
                                                uint32_t fenced_bar = 0u, uint32_t tmem_free_bar = 0u) {
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int gtid = 32 * quad + lane;
  const float c = p.softmax_log2_scale;
  const uint32_t cols = tmem + kTmemAttn + uint32_t(kTmemGroupCols * group);  // lane 0
  const uint32_t kop = cols, s_col = cols + 32u, o_col = cols + 32u + 16u * kGroupRows;
  const uint32_t vimg = scratch_u32 + kGVImage + 16384u * uint32_t(group);
  const uint32_t pimg_u32 = scratch_u32 + kGPImage + 2048u * uint32_t(group);
  uint8_t *pimg = scratch + kGPImage + 2048 * group;
  float *pmax = reinterpret_cast<float *>(scratch + kGPart + 512 * group);
  float *psum = pmax + 4 * kHeads;
  uint32_t qk_phase = 0u, pv_phase = 0u;
  if (fenced_bar != 0u && group >= count && gtid == 0) mbar_arrive(fenced_bar);
#pragma unroll 1
  for (int j = group; j < count; j += kGroups) {
    const AttnItem &it = items[j];
    const uint32_t item = item0 + uint32_t(j);
    const bool last_item = j + kGroups >= count;
    // Row clusters: the CTA lets the OPROJ stage kernel launch once a group starts its last item (the CTA's first trigger
    // counts), so the early OPROJ blocks' Wo streams start behind this stage's TOPK loads and first K / V copies.
    if (kPair && last_item && gtid == 0) pdl_trigger();
    static_assert(kGroupRows == 2, "rows r0 (and r1) of a group item");
    // The item's rows (one or two): the bytes of its slot words that are not 0xff, lowest first.
    const uint32_t sw0 = reinterpret_cast<const uint32_t *>(it.slot)[0], sw1 = reinterpret_cast<const uint32_t *>(it.slot)[1];
    const uint64_t rows = (uint64_t(~__vcmpeq4(sw1, 0xffffffffu)) << 32) | uint64_t(~__vcmpeq4(sw0, 0xffffffffu));
    const int r0 = (__ffsll(int64_t(rows)) - 1) >> 3;
    const uint64_t rest = rows & ~(uint64_t(0xff) << (8 * r0));
    const int r1 = rest != 0ull ? (__ffsll(int64_t(rest)) - 1) >> 3 : -1;
    const int nrows = r1 >= 0 ? 2 : 1;
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, item);
    tc_fence_after();  // the group's (or the joint items') earlier tensor-memory reads are ordered before this
    // The values' codes and scales into registers with the keys' decode (8-column stores: fewer live registers): after
    // the decode barrier no thread reads the slot, so it is released before the QK products (the producer's next copy
    // into it starts one step earlier).
    uint4 vpk[4];
    uint32_t vsw[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) load_v_quarter(slot, 32 * u + (gtid >> 2), gtid & 3, vpk[u], vsw[u]);
    score::decode_page<false>(slot + kKvKData, gtid, kop + (uint32_t(32 * quad) << 16));
    tc_fence_before();
    group_sync(group);
    if (gtid == 0) ring_release(ring, item);
    if (quad == 0) {
      if (elect_one()) {
        tc_fence_after();
        for (int i = 0; i < nrows; ++i) {
          const uint64_t qd = sw128_desc(scratch_u32 + kQTile + uint32_t(2048 * (i == 0 ? r0 : r1)));
#pragma unroll
          for (int k = 0; k < kHeadDim / 32; ++k)
            mma_f8_ts<kHeads>(s_col + uint32_t(16 * i), kop + uint32_t(8 * k), qd + uint64_t(2 * k), k != 0);
        }
        tc_commit(qk_bar);
      }
      __syncwarp();
    }
    // The values (from registers) while the QK products run. (The V image is read by the PV products only: the proxy
    // fence and the group barrier after the P image cover it, one fence per item.)
#pragma unroll
    for (int u = 0; u < 4; ++u) store_v_quarter(vimg, 32 * u + (gtid >> 2), gtid & 3, vpk[u], vsw[u]);
    mbar_wait<kDiag>(p, dl, 0x770u + uint32_t(group), qk_bar, qk_phase);
    qk_phase ^= 1u;
    tc_fence_after();
#pragma unroll 1
    for (int i = 0; i < nrows; ++i) {
      const int r = i == 0 ? r0 : r1;
      float e[kHeads];
      softmax_group_row(pimg, pmax, s_col + uint32_t(16 * i), score::valid_tokens(kv, r, it.logical), c, group, quad,
                        lane, e);
      fence_proxy_async_shared();  // the P image and (first row) the V image, for the PV products
      tc_fence_before();
      group_sync(group);
      if (fenced_bar != 0u && last_item && i == nrows - 1 && gtid == 0) mbar_arrive(fenced_bar);
      if (quad == 0) {
        if (elect_one()) {
          tc_fence_after();
#pragma unroll
          for (int k = 0; k < kPage / 32; ++k)
            mma_f8_ss_t<kHeads, true, true>(o_col + uint32_t(16 * i),
                                            sw128_mn_desc(vimg) + uint64_t(k * (32 * 128 / 16)),
                                            mn16_desc(pimg_u32) + uint64_t(k * (32 * 16 / 16)), k != 0);
          tc_commit(pv_bar);
        }
        __syncwarp();
      }
      // The partial sums while the PV product runs (the epilogue's statistics read them after the barrier).
      group_row_sum(psum, e, quad, lane);
      group_sync(group);
      mbar_wait<kDiag>(p, dl, 0x778u + uint32_t(group), pv_bar, pv_phase);
      pv_phase ^= 1u;
      tc_fence_after();
      if constexpr (kPair) {
        const int js = int(it.slot[r]) - slot0;  // the slot's local index
        epilogue_pair_row(p, pmax, psum, o_col + uint32_t(16 * i), tmem + kTmemPairStage + uint32_t(8 * js),
                          tmem + kTmemPairStats + uint32_t(2 * js), quad, lane);
      } else {
        epilogue_group_row(p, pmax, psum, o_col + uint32_t(16 * i), kRows * b + r, it.slot[r], quad, lane, tag);
      }
      tc_fence_before();
      // The P image, the partials, S / O and (after the last row) the V image are free. After an item's last row with
      // another item of the group to follow, that item's key-decode barrier orders every access of this one first (its
      // V image, P image and partial writes, S / O tensor memory follow that barrier).
      if (i < nrows - 1 || last_item) group_sync(group);
    }
  }
  // tmem_free_bar (if not 0): one arrival per group once its items' tensor-memory accesses are complete (after the
  // group barrier that follows its last epilogue; a group without items at once).
  if (tmem_free_bar != 0u && gtid == 0) mbar_arrive(tmem_free_bar);
}

// ---- row pairs: list, Q row, TopK hand-off, staged partials and the merge ----
// Row R's block of the Q tile (columns 16 r .. 16 r + 15, the only one its items multiply) from the Q finishers'
// records (one record per worker thread 0 .. 255), then a proxy fence and the worker barrier.
template <bool kDiag>
__device__ __forceinline__ void stage_q_row(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int row,
                                            uint32_t tag, int tid) {
  constexpr int kRecs = kHeads * (kHeadDim / 8);  // 256: [head][m]
  if (tid < kRecs) {
    const uint4 v = ld_rec(p.arena + arena::kQRec + (size_t(row) * kRecs + tid) * 16);  // FIN stage (read once)
    const int col = kHeads * (row % kRows) + tid / (kHeadDim / 8), m = tid % (kHeadDim / 8);
    *reinterpret_cast<uint2 *>(scratch + kQTile + sw128_offset(col, 8 * m)) = make_uint2(v.x, v.y);
  }
  fence_proxy_async_shared();
  worker_sync();
}

// Row-pair list of CTA cta (row R = cta / 2, rank k = cta % 2): the slots 8 k .. 8 k + 7 that hold a page, in slot
// order, as one-row items (warp 0, lane = local slot). Without TopK (every row of the request sees at most kTopK pages)
// slot s holds page s while s < the row's visible pages; with TopK each rank reads its own selection of the row (logical
// pages at score::kIds, physical pages in own_phys). Writes the count to *count_out; returns it on every worker thread.
template <bool kDiag>
__device__ __forceinline__ int build_pair_items(const Params &p, const Deadline<kDiag> &dl, int cta, int kv,
                                                const uint8_t *scratch, AttnItem *items, int *count_out,
                                                const int *own_phys, int tid) {
  const int row = cta / kRowCtas, rank = cta % kRowCtas, b = row / kRows, r = row % kRows;
  const bool direct = visible_pages(kv, kRows - 1) <= kTopK;
  if (tid < 32) {
    const int lane = tid, s = kPairSlots * rank + lane;
    int logical = -1, physical = -1;
    if (lane < kPairSlots) {
      if (direct) {
        if (s < visible_pages(kv, r)) {
          logical = s;
          physical = __ldg(p.kv_indices + p.kv_table_stride * b + s);
        }
      } else {
        logical = reinterpret_cast<const int *>(scratch + score::kIds)[s];
        physical = own_phys[s];
      }
    }
    const bool valid = lane < kPairSlots && logical >= 0;
    const uint32_t vm = __ballot_sync(0xffffffffu, valid);
    if (valid) {
      // The slot bytes: 0xff except row r's (two little-endian words of four rows each).
      AttnItem &it = items[__popc(vm & ((1u << lane) - 1u))];
      const uint32_t mine = (0xffffffffu & ~(0xffu << (8 * (r & 3)))) | (uint32_t(s) << (8 * (r & 3)));
      it.logical = logical;
      it.physical = physical;
      reinterpret_cast<uint32_t *>(it.slot)[0] = r < 4 ? mine : 0xffffffffu;
      reinterpret_cast<uint32_t *>(it.slot)[1] = r < 4 ? 0xffffffffu : mine;
    }
    if (lane == 0) *reinterpret_cast<volatile int *>(count_out) = __popc(vm);
  }
  worker_sync();
  return *reinterpret_cast<volatile int *>(count_out);
}

__device__ __forceinline__ void st_async_32(uint32_t remote, uint32_t v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote), "r"(v),
               "r"(remote_bar)
               : "memory");
}
__device__ __forceinline__ void st_async_64(uint32_t remote, uint32_t v0, uint32_t v1, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(remote),
               "r"(v0), "r"(v1), "r"(remote_bar)
               : "memory");
}

// After every item of the CTA: the staged words and statistics from tensor memory, those of this CTA's heads into its
// own block, the other ranks' into their staging blocks at kPairStage (pushed to their receive blocks by pair_push after
// the worker barrier that follows; this function ends with the proxy fence for those bulk copies). Warp w: lane quadrant
// w % 4, local slots kSlotsPerGroup (w / 4) ..; the words of dim d hold heads j + 8 (d & 1) (column j), so the head and
// with it the owning rank (head / kRankHeads) follow from the column and the lane parity (quadrant 0's lanes h < 16: the
// (m, l) of head h). The selected slots of a row are a prefix (ascending pages, empty slots last): local slots >= count
// have no item, their statistics are m = -FLT_MAX, l = 0 (the merge skips them) and their words stale ones it never
// reads. peer_stats / stats_bar: this CTA's addresses of the statistics array and its barrier (mapped to each peer).
template <bool kDiag>
__device__ __forceinline__ void pair_exchange(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch,
                                              uint32_t tmem, int count, int rank, uint32_t peer_stats,
                                              uint32_t stats_bar, int warp, int lane) {
  constexpr int kSlotsPerGroup = kPairSlots / kGroups;  // 2 (row pairs) or 1 (row quads)
  const int quad = warp % kGroupWarps, g = warp / kGroupWarps;
  const int pr = 16 * quad + (lane >> 1);
  uint32_t v[kSlotsPerGroup][8], ml[kSlotsPerGroup][8];
  // Every load in flight, one wait.
#pragma unroll
  for (int i = 0; i < kSlotsPerGroup; ++i)
    tmem_ld8_nowait(tmem + kTmemPairStage + uint32_t(8 * (kSlotsPerGroup * g + i)) + (uint32_t(32 * quad) << 16), v[i]);
  if (quad == 0) {
#pragma unroll
    for (int i = 0; i < kSlotsPerGroup; ++i)
      tmem_ld8_nowait(tmem + kTmemPairStats + uint32_t(2 * (kSlotsPerGroup * g + i)), ml[i]);  // columns 0, 1
  }
  tmem_wait_ld();
#pragma unroll
  for (int i = 0; i < kSlotsPerGroup; ++i) {
    tmem_pin8(v[i]);
    tmem_pin8(ml[i]);
  }
  const uint32_t words = smem_u32(scratch + kPairOwn), stage = smem_u32(scratch + kPairStage);
  {
    // Own heads into the own block, the other ranks' heads into their staging blocks, all in the receiver's
    // [local slot][head of the rank][dim pair] layout.
#pragma unroll
    for (int i = 0; i < kSlotsPerGroup; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int h = j + 8 * (lane & 1), dst = h / kRankHeads, hr = h % kRankHeads;
        const uint32_t base = dst == rank ? words + uint32_t(rank) * kPairRankBytes
                                          : stage + uint32_t(peer_index(rank, dst)) * kPairRankBytes;
        sts_u32(base + uint32_t((((kSlotsPerGroup * g + i) * kRankHeads + hr) * (kHeadDim / 2) + pr) * 4), v[i][j]);
      }
  }
  const int h = lane & (kHeads - 1), hdst = h / kRankHeads, hr = h % kRankHeads;
  const bool stats_lane = quad == 0 && lane < kHeads;
#pragma unroll
  for (int i = 0; i < kSlotsPerGroup; ++i) {
    const int js = kSlotsPerGroup * g + i;
    const uint32_t m = js < count ? ml[i][0] : __float_as_uint(-3.402823466e+38f), l = js < count ? ml[i][1] : 0u;
    if (stats_lane && hdst == rank)
      *reinterpret_cast<uint2 *>(scratch + kPairOwnStats + (js * kRankHeads + hr) * 8) = make_uint2(m, l);
    // The other ranks' heads' statistics into their dedicated arrays (always free: no wait), completing on their stats
    // barriers.
    if (stats_lane && hdst != rank)
      st_async_64(mapa_shared(peer_stats + uint32_t(((peer_index(hdst, rank) * kPairSlots + js) * kRankHeads + hr) * 8),
                              uint32_t(hdst)),
                  m, l, mapa_shared(stats_bar, uint32_t(hdst)));
  }
  fence_proxy_async_shared();  // the staged words are read by pair_push's bulk copies (async proxy)
  (void)dl;
}
// One thread, after the worker barrier that follows pair_exchange: once every peer's receive block is free (their items
// are complete: kRowCtas - 1 arrivals on free_bar), the staged words of each peer's heads as one bulk copy into this
// rank's block of its receive region, completing kPairRankBytes on its pair_full (full_bar: this CTA's address).
template <bool kDiag>
__device__ __forceinline__ void pair_push(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int rank,
                                          uint32_t free_bar, uint32_t full_bar) {
  while (!mbar_try(free_bar, 0u)) dl.check(p, 0x746u, 0u, 0u);
#pragma unroll
  for (int q = 1; q < kRowCtas; ++q) {
    const uint32_t dst = uint32_t((rank + q) % kRowCtas);  // peer_index(rank, dst) = q - 1
    const uint32_t remote = mapa_shared(smem_u32(scratch + kPairOwn) + uint32_t(rank) * kPairRankBytes, dst);
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(remote),
                 "r"(smem_u32(scratch + kPairStage) + uint32_t(q - 1) * kPairRankBytes), "r"(kPairRankBytes),
                 "r"(mapa_shared(full_bar, dst))
                 : "memory");
  }
}

// The merge weights of the row's heads kRankHeads k .. (rank k) over its 16 splits (slots kPairSlots k' .. of rank k':
// this CTA's statistics when k' = k, else rank k''s in peer_stats), once per head (the even worker warps, warp 2 hl: head
// hl; lane s < 16 holds split s's (m, l)): M, w_s = exp2(c (m_s - M)), L = sum of l_s w_s in split order, 1 / L and the
// mask of the non-empty splits, into kPairMergeW. The arithmetic of combine_warp; a worker barrier follows.
__device__ __forceinline__ void pair_merge_weights(const Params &p, uint8_t *scratch, const uint8_t *peer_stats, int rank,
                                                   int warp, int lane) {
  if (warp & 1) return;
  const int hl = warp >> 1;
  if (hl >= kRankHeads) return;
  const float c = p.softmax_log2_scale;
  const int sl = lane & (kTopK - 1), src = sl / kPairSlots, js = sl % kPairSlots;
  const uint2 st = *reinterpret_cast<const uint2 *>(
      src == rank ? scratch + kPairOwnStats + (js * kRankHeads + hl) * 8
                  : peer_stats + ((peer_index(rank, src) * kPairSlots + js) * kRankHeads + hl) * 8);
  const float m_mine = __uint_as_float(st.x), l_mine = __uint_as_float(st.y);
  float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
  for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
  const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
  float L = 0.f;
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const float ws = __shfl_sync(0xffffffffu, w_mine, s), ls = __shfl_sync(0xffffffffu, l_mine, s);
    if (!(ls > 0.f)) continue;
    L = __fmaf_rn(ls, ws, L);
  }
  const uint32_t mask = __ballot_sync(0xffffffffu, l_mine > 0.f) & ((1u << kTopK) - 1u);
  float *w = reinterpret_cast<float *>(scratch + kPairMergeW) + 32 * hl;
  if (lane < kTopK) w[lane] = w_mine;
  if (lane == kTopK) w[kTopK] = L > 0.f ? __frcp_rn(L) : 0.f;
  if (lane == kTopK + 1) w[kTopK + 1] = __uint_as_float(mask);
}

// The row's merge of heads kRankHeads k .. (rank k), one (head, half of its dims) per warp (warps 2 kRankHeads ..
// idle), after pair_merge_weights, the peers' words and a worker barrier: per dim the split partials in split order (the
// non-empty splits), two dims per lane.
template <bool kDiag>
__device__ __forceinline__ void pair_merge(const Params &p, const uint8_t *scratch, int row, int rank, int warp,
                                           int lane, uint32_t tag) {
  const int hl = warp >> 1, h = kRankHeads * rank + hl, pr = 32 * (warp & 1) + lane;
  if (hl >= kRankHeads) return;
  const uint32_t words = smem_u32(scratch + kPairOwn);
  uint32_t o[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s)
    o[s] = lds_u32(words + uint32_t(s / kPairSlots) * kPairRankBytes +
                   uint32_t((((s % kPairSlots) * kRankHeads + hl) * (kHeadDim / 2) + pr) * 4));
  const uint32_t wa = smem_u32(scratch + kPairMergeW) + uint32_t(128 * hl);
  float w[kTopK + 4];
#pragma unroll
  for (int q = 0; q < (kTopK + 4) / 4; ++q) {
    const uint4 v = lds_128(wa + uint32_t(16 * q));
    w[4 * q] = __uint_as_float(v.x);
    w[4 * q + 1] = __uint_as_float(v.y);
    w[4 * q + 2] = __uint_as_float(v.z);
    w[4 * q + 3] = __uint_as_float(v.w);
  }
  const float inv_l = w[kTopK];
  const uint32_t mask = __float_as_uint(w[kTopK + 1]);
  float acc[2] = {0.f, 0.f};
#pragma unroll
  for (int s = 0; s < kTopK; ++s)
    if (mask & (1u << s)) fma2_rn(acc[0], acc[1], bf16_lo(o[s]), bf16_hi(o[s]), w[s]);
  mul2_rn(acc[0], acc[1], inv_l);
  // The MXFP8 scale of the K32 group (16 lanes = 32 dims).
  float amax = fmaxf(fabsf(acc[0]), fabsf(acc[1]));
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
  const uint16_t q = f32x2_to_e4m3x2(__fmul_rn(acc[0], inv), __fmul_rn(acc[1], inv));
  *reinterpret_cast<uint16_t *>(p.o_out + (size_t(row) * kHeads + h) * kHeadDim + 2 * pr) = q;
  if ((lane & 15) == 0) p.o_sf_out[h * kSfAtomBytes + sf_atom_offset(row, pr >> 4)] = uint8_t(code);
  if constexpr (kOutRecords) store_out_rec(p, row, h, warp & 1, q, code, lane, tag);
}

// ---- row-aligned groups (B <= 4, kRowAligned) ----
// One row's Q columns (16 heads x 128 B, 128B swizzle) from the Q finishers' tagged records, at byte offset at of the
// Q tile (row rr's place in the request's tile), then a proxy fence and the worker barrier.
template <bool kDiag>
__device__ __forceinline__ void ra_stage_q(const Params &p, const Deadline<kDiag> &dl, uint8_t *scratch, int row,
                                           uint32_t tag, int tid, uint32_t at) {
  constexpr int kRecs = kHeads * (kHeadDim / 8);  // 256
  if (tid < kRecs) {
    const uint4 v = ld_rec(p.arena + arena::kQRec + (size_t(row) * kRecs + tid) * 16);  // FIN stage (read once)
    const int h = tid / (kHeadDim / 8), m = tid % (kHeadDim / 8);
    *reinterpret_cast<uint2 *>(scratch + kQTile + at + sw128_offset(h, 8 * m)) = make_uint2(v.x, v.y);
  }
  fence_proxy_async_shared();
  worker_sync();
}
// The CTA's items (warp 0; lane t: slot k + n t of its row rr, from its own selection). The selection's valid slots
// are a prefix, so the valid lanes are too.
static_assert(!kRowAligned || (kTopK + ra_row_ctas(kRows - 1) - 1) / ra_row_ctas(kRows - 1) <= kMaxAttnItems,
              "every row-aligned CTA's slots fit its item list");
__device__ __forceinline__ int ra_build_items(const uint8_t *scratch, const int *phys, int jc, AttnItem *items, int lane) {
  const int *ids = reinterpret_cast<const int *>(scratch + score::kIds);
  const int rr = jc % kRows, k = jc / kRows, n = ra_row_ctas(rr);
  const int s = k + n * lane;
  const int logical = lane < kMaxAttnItems && s < kTopK ? ids[s] : -1;
  const bool valid = logical >= 0;
  const uint32_t vm = __ballot_sync(0xffffffffu, valid);
  if (valid) {
    AttnItem &it = items[__popc(vm & ((1u << lane) - 1u))];
    const uint32_t mine = (0xffffffffu & ~(0xffu << (8 * (rr & 3)))) | (uint32_t(s) << (8 * (rr & 3)));
    it.logical = logical;
    it.physical = phys[s];
    reinterpret_cast<uint32_t *>(it.slot)[0] = rr < 4 ? mine : 0xffffffffu;
    reinterpret_cast<uint32_t *>(it.slot)[1] = rr < 4 ? 0xffffffffu : mine;
  }
  return __popc(vm);
}

// ---- COMBINE: one (row, head, half) task per warp ----
// Lane l owns dims 2 pair, 2 pair + 1 (pair = 32 half + l: record pair of every split); lanes s < 16 the
// (m, l) record of split s. Per dim the merge arithmetic and the slot order are those of the mega kernel.
template <bool kDiag>
__device__ __forceinline__ void combine_warp(const Params &p, const Deadline<kDiag> &dl, int row, int head, int half,
                                             uint32_t tag, int lane, bool stamp) {
  const float c = p.softmax_log2_scale;
  const int pair = 32 * half + lane;
  // The slots' stat records (lane = slot) and the output records of every slot, each read once: the ATTN stage kernel
  // (and TOPK, the empty slots) wrote them before this stage's griddepcontrol.wait.
  uint4 st = make_uint4(0u, 0u, 0u, 0u);
  if (lane < kTopK) st = ld_rec(rec_stat(p, row, lane, head));
  uint2 o[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) o[s] = ld_rec64(rec_o(p, row, s, head, pair));
  // Merge in split order. Lane s < 16 holds split s's (m, l); no per-split arrays (with the shared
  // memory carve-out, local memory is an L2 round trip).
  const float m_mine = __uint_as_float(__shfl_sync(0xffffffffu, st.x, lane & (kTopK - 1)));
  const float l_mine = __uint_as_float(__shfl_sync(0xffffffffu, st.y, lane & (kTopK - 1)));
  float M = l_mine > 0.f ? m_mine : -3.402823466e+38f;
#pragma unroll
  for (int off = kTopK / 2; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
  const float w_mine = l_mine > 0.f ? ex2_approx(__fmul_rn(c, __fsub_rn(m_mine, M))) : 0.f;
  float L = 0.f, acc[2] = {0.f, 0.f};
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    const float ws = __shfl_sync(0xffffffffu, w_mine, s), ls = __shfl_sync(0xffffffffu, l_mine, s);
    if (!(ls > 0.f)) continue;
    L = __fmaf_rn(ls, ws, L);
    fma2_rn(acc[0], acc[1], bf16_lo(o[s].x), bf16_hi(o[s].x), ws);
  }
  const float inv_l = L > 0.f ? __frcp_rn(L) : 0.f;
  mul2_rn(acc[0], acc[1], inv_l);
  // The MXFP8 scale of the K32 group (16 lanes = 32 dims).
  float amax = fmaxf(fabsf(acc[0]), fabsf(acc[1]));
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  uint32_t code;
  float inv;
  attn_out_scale(amax, code, inv);
  const uint16_t q = f32x2_to_e4m3x2(__fmul_rn(acc[0], inv), __fmul_rn(acc[1], inv));
  *reinterpret_cast<uint16_t *>(p.o_out + (size_t(row) * kHeads + head) * kHeadDim + 2 * pair) = q;
  if ((lane & 15) == 0) p.o_sf_out[head * kSfAtomBytes + sf_atom_offset(row, pair >> 4)] = uint8_t(code);
  if constexpr (kOutRecords) store_out_rec(p, row, head, half, q, code, lane, tag);
}

}  // namespace attention_b3_8::ATTENTION_NS::attn
