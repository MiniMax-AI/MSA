#pragma once
#include "include/sm100/collective/expert_body.cuh"
#include "include/sm100/collective/op_combine_allreduce.cuh"
namespace mega_moe_b2::kernels {
// Fused FC2 inputs: the FC1 output blocks of both units' four routes (four
// slabs each) arrive as epoch-tagged records. The pollers adopt only this
// invocation's records and place route unit v = u * K + s's bytes in its own
// B operand: slab q's 48 code bytes at 48q, its six scale bytes at 6q of
// route unit v's scales. Each B operand is followed by 128 zero bytes for the
// shifted N columns.
constexpr int kRouteUnits = kUnits * K;
constexpr int kDownInput = 5632;
constexpr int kDownInputStride = 320;
constexpr int kDownInputScales = kRoutedMidStage + kUnits * kRoutedMidStageStride;
static_assert(kDownInput % 16 == 0 && kDownInputStride >= I / 2 + 128 &&
              kDownInput + kRouteUnits * kDownInputStride <= kRingOffset);
static_assert(kDownInputScales + kRouteUnits * 4 * kMidScaleBytes <= kDownInput);
__device__ inline void prepare_routed_down_records(Context const &c, Args const &a, int role,
                                                   uint32_t sfb_base) {
  int const lane = c.tid & 31;
  uint8_t *const in = c.smem + kDownInput;
  uint8_t *const sfb = c.smem + kDownInputScales;
  // Thread t adopts records t and t + 128 (if any). Both polls are issued
  // together on every pass, so a late first record never delays the second
  // record's round trip; only this invocation's records are adopted.
  constexpr int kRecords = kRouteUnits * 4 * kMidParts;
  static_assert(kRecords > 128 && kRecords <= 256);
  auto record_of = [&](int i) {
    int const s = i / (4 * kMidParts), q = (i / kMidParts) % 4, p = i % kMidParts;
    return routed_mid_record(a, unit_token(role, s / K) * K + s % K, q, p);
  };
  auto place = [&](int i, uint64_t lo, uint64_t hi) {
    int const s = i / (4 * kMidParts), q = (i / kMidParts) % 4, p = i % kMidParts;
    if (p < kMidParts - 1) {
      uint32_t *dst =
          reinterpret_cast<uint32_t *>(in + s * kDownInputStride + kMidCodeBytes * q + 12 * p);
      dst[0] = uint32_t(lo);
      dst[1] = uint32_t(lo >> 32);
      dst[2] = uint32_t(hi);
    } else {
      uint16_t *dst =
          reinterpret_cast<uint16_t *>(sfb + s * 4 * kMidScaleBytes + kMidScaleBytes * q);
      dst[0] = uint16_t(lo);
      dst[1] = uint16_t(lo >> 16);
      dst[2] = uint16_t(lo >> 32);
    }
  };
  int const i0 = c.tid, i1 = c.tid + 128;
  bool const has1 = i1 < kRecords;
  uint4 const *const rec0 = record_of(i0);
  uint4 const *const rec1 = record_of(has1 ? i1 : i0);
  uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
  bool need0 = true, need1 = has1;
  while (need0 || need1) {
    uint64_t l0 = 0, h0 = 0, l1 = 0, h1 = 0;
    if (need0)
      routed_record_load(rec0, l0, h0);
    if (need1)
      routed_record_load(rec1, l1, h1);
    if (need0 && uint32_t(h0 >> 32) == c.local_epoch) {
      lo0 = l0;
      hi0 = h0;
      need0 = false;
    }
    if (need1 && uint32_t(h1 >> 32) == c.local_epoch) {
      lo1 = l1;
      hi1 = h1;
      need1 = false;
    }
  }
  place(i0, lo0, hi0);
  if (has1)
    place(i1, lo1, hi1);
  // Warp w zeroes the 128 pad bytes of route units w and w + 4.
  static_assert(kRouteUnits == 8);
  *reinterpret_cast<uint32_t *>(in + (c.tid / 32) * kDownInputStride + I / 2 + lane * 4) = 0u;
  *reinterpret_cast<uint32_t *>(in + (c.tid / 32 + 4) * kDownInputStride + I / 2 + lane * 4) = 0u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  // Six K64 activation scale words per route unit at the legal two-column
  // spacing.
  static_assert(kDownChunks == 6);
  uint32_t const target = c.tmem + sfb_base + (uint32_t(c.tid / 32) << 21);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int s = 0; s < kRouteUnits; ++s) {
    uint32_t sf[kDownChunks];
#pragma unroll
    for (int g = 0; g < kDownChunks; ++g)
      sf[g] = reinterpret_cast<uint32_t const *>(sfb + s * 4 * kMidScaleBytes)[g];
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],"
                 "{%1,%5,%2,%5,%3,%5,%4,%5};" ::"r"(target + s * 12),
                 "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(0)
                 : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],"
                 "{%1,%3,%2,%3};" ::"r"(target + s * 12 + 8),
                 "r"(sf[4]), "r"(sf[5]), "r"(0)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// FC2 weight scales reach their TMEM bank without the tensor-core copy path:
// each of four consumer warps (one per TMEM lane quarter) reads the tile's raw
// 24-byte scale rows and stores its quarter's replica with tcgen05.st, so the
// tensor pipe executes only MMAs. Quarter lane L, bank column G * 4 + C holds
// row L + 32C's four UE4M3 codes of K64 group G, the layout the replicating
// 32x128b.warpx4 copy of a native panel produces. The raw rows are only read,
// so no in-place rendezvous is needed.
__device__ inline void store_down_scale_bank(Context const &c, uint8_t const *buffer, int bank,
                                             uint32_t ready) {
  static_assert(kDownChunks == 6 && kDownScaleBank == 24);
  uint8_t const *const raw = buffer + kDownScales;
  int const lane = c.tid & 31;
  uint32_t const quarter = uint32_t((c.tid / 32) & 3) << 21;
  uint32_t v[24];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint2 const *const row = reinterpret_cast<uint2 const *>(raw + (lane + r * 32) * (I / 16));
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      uint2 const x = row[h];
      v[(2 * h) * 4 + r] = x.x;
      v[(2 * h + 1) * 4 + r] = x.y;
    }
  }
  uint32_t const address = c.tmem + quarter + kDownScaleBase + uint32_t(bank) * kDownScaleBank;
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15])
               : "memory");
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address + 16),
      "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(ready);
}

// Fused mapped FC2 against produce_down_overlap's buffers: 24 tiles, tile i
// covering rows 128*(i%3) of this CTA's output chunk for route unit i/3. The
// formatter warps enter only after this CTA's FC1 publication join, so FC1's
// TMEM accumulators, scale banks and its shared input/bridge are all retired.
// The epilogue then combines both units' chunks and pushes each to its
// request's group.
// routed_tc::issue_down_tile hardcodes the compact tile layout.
static_assert(kDownScaleBank == 24 && kDownPanel1 == 16384);
__device__ inline void op_routed_down_overlap(Context &c, Args const &a, int role) {
  uint32_t const sfb_base = uint32_t(kDownScaleBase + kDownSlots * kDownScaleBank);
  static_assert(kDownScaleBase + kDownSlots * kDownScaleBank + kRouteUnits * 12 <= 512);
  // The route units' FC2 alphas depend on route selection only. Request them
  // before the FC1->FC2 record intake, overlapping the hand-off and the FC2
  // stream.
  float alpha[kRouteUnits];
  if (c.tid < 128) {
    wait_routes();
#pragma unroll
    for (int v = 0; v < kRouteUnits; ++v)
      alpha[v] = a.fc2_alpha[route_expert(v / K, v % K)];
    prepare_routed_down_records(c, a, role, sfb_base);
  }
  uint8_t *const payload = c.smem + kRingOffset;
  uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
  uint32_t const done = smem_address(c.smem + kOvDone);
  uint32_t const loaded = smem_address(c.smem + kOvLoaded);
  // Two issuers alternate independent output tiles; each tile's scale bank
  // and buffer are released by the completion commit of its own issuer.
  // Stream position j carries FC2 tile down_tile(j) (its TMEM bank).
  auto issue = [&](int first, int last) {
    for (int j = first + c.tid / 32; j < last; j += 2) {
      int const tile = down_tile(j);
      int const slot = j % kDownSlots, use = j / kDownSlots, s = tile / kChunkTiles;
      wait_bar(loaded + slot * 8, use & 1);
      wait_bar(full + slot * 8, use & 1);
      routed_tc::issue_down_tile(
          payload + slot * kDownFullStride, c.smem + kDownInput + s * kDownInputStride, c.tmem,
          tile, uint32_t(kDownScaleBase + slot * kDownScaleBank), sfb_base + uint32_t(s) * 12u);
      shared_tc::commit(empty + slot * 8);
    }
  };
  uint32_t const rows_ab = smem_address(c.smem + kRowsAB);
  static_assert(kExitSplitTiles == 2 * kDownSlots && kDownTiles == 3 * kDownSlots);
  if (c.tid < 64) {
    // Positions 0..15 are row tiles 0 and 1 of all eight route units. Each
    // issuer's commit after its last of them tracks all of its earlier MMAs.
    if (down_elect_one()) {
      issue(0, kExitSplitTiles);
      shared_tc::commit(rows_ab);
    }
    __syncwarp();
  } else if (c.tid < 128) {
    stage_combine_inputs(c, a, role, c.tid - 64);
  } else {
    // Four warps store each buffer use's weight-scale bank (stream order).
    for (int tile = 0; tile < kDownTiles; ++tile) {
      int const slot = tile % kDownSlots, use = tile / kDownSlots;
      wait_bar(done + slot * 8, use & 1);
      store_down_scale_bank(c, payload + slot * kDownFullStride, slot, loaded + slot * 8);
    }
  }
  if (c.tid < 128) {
    // Numerical contract: each route's alpha-scaled FC2 output and its route
    // weight are rounded to BF16 before the weighted FP32 sum.
    float weight[kRouteUnits];
#pragma unroll
    for (int v = 0; v < kRouteUnits; ++v)
      weight[v] = bf16_round_rn(route_weight(v / K, v % K));
    uint32_t const lane_quarter = uint32_t(c.tid / 32) << 21;
    // Phase 0: row tiles 0 and 1 have retired (both issuers' kRowsAB commits).
    wait_bar(rows_ab, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    float v01[kRouteUnits][2];
#pragma unroll
    for (int v = 0; v < kRouteUnits; ++v)
#pragma unroll
      for (int m = 0; m < 2; ++m)
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                     : "=f"(v01[v][m])
                     : "r"(c.tmem + (v * kChunkTiles + m) * 8 + lane_quarter)
                     : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    // The staged shared rows and residual rows of this chunk.
    wait_bar(smem_address(c.smem + kSharedSeenBar), 0);
#pragma unroll
    for (int u = 0; u < kUnits; ++u) {
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        // Rows 0..191: row tile 0, and row tile 1 for threads 0..63.
        if (m == 0 || c.tid < kExitSplitRows - 128) {
          float const vals[K] = {v01[u * K][m], v01[u * K + 1][m], v01[u * K + 2][m],
                                 v01[u * K + 3][m]};
          combine_stage_row(c, u, m, vals, alpha, weight);
        }
      }
    }
    asm volatile("bar.sync 3,128;" ::: "memory");
    combine_push_phase(c, a, role, 0);
    if (c.tid < 64) {
      if (down_elect_one())
        issue(kExitSplitTiles, kDownTiles);
      __syncwarp();
    }
    // Down buffers 7 and 6 last retire stream positions 23 and 22: one commit
    // from each issuer, covering all of that issuer's MMAs since kRowsAB
    // (third phase each; their loads followed the observed retirement of the
    // buffers' second phases).
    static_assert(kDownTiles == 24 && 23 % kDownSlots == 7 && 22 % kDownSlots == 6 &&
                  23 / kDownSlots == 2);
    wait_bar(empty + 7 * 8, 0);
    wait_bar(empty + 6 * 8, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    float v2[kRouteUnits];
#pragma unroll
    for (int v = 0; v < kRouteUnits; ++v)
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                   : "=f"(v2[v])
                   : "r"(c.tmem + (v * kChunkTiles + 2) * 8 + lane_quarter)
                   : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    // Every TMEM read of this CTA is complete: release consumer warp 4 to
    // deallocate (see the end of moe_kernel) while these warps combine, push
    // and reduce.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.arrive 9, 160;" ::: "memory");
    // Phase 1: rows 192..383 (row tile 1 for threads 64..127, row tile 2).
#pragma unroll
    for (int u = 0; u < kUnits; ++u) {
      if (c.tid >= kExitSplitRows - 128) {
        float const vals[K] = {v01[u * K][1], v01[u * K + 1][1], v01[u * K + 2][1],
                               v01[u * K + 3][1]};
        combine_stage_row(c, u, 1, vals, alpha, weight);
      }
      float const vals2[K] = {v2[u * K], v2[u * K + 1], v2[u * K + 2], v2[u * K + 3]};
      combine_stage_row(c, u, 2, vals2, alpha, weight);
    }
    asm volatile("bar.sync 3,128;" ::: "memory");
    combine_push_phase(c, a, role, 1);
    combine_reduce_own(c, a, role);
  }
}
} // namespace mega_moe_b2::kernels
