#pragma once
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b33_63::kernels {
// Dynamic stage-2 schedule. The call's work units are numbered by tickets:
// tickets [0, F) are FC1 units (group-major: six single tiles or three tile
// pairs per group, F = Fc1Plan::tickets), tickets [F, F + 8G) FC2 units
// (unit-major: pass u = tile u of every group); larger tickets end a CTA's
// stream. The FC1 kernel streams the FC1 tickets, the FC2 kernel the FC2
// tickets: a CTA's producer thread claims tickets from its kernel's per-call
// counter, one unit ahead of the unit it streams, and publishes them in order
// through the unit queue. The FC2 kernel reads the FC1 outputs only after its
// pdl_wait, once the FC1 kernel has completed.
// A unit as published in the queue: the producer decodes its ticket once
// (bit 31: past the end of the stream; bit 29: an FC1 tile pair; bits
// 16..28: group; bits 8..11: tile (a pair's first); bits 0..7: the group's
// width), so the readers unpack it with shifts instead of dividing the ticket
// and looking the width up.
// An FC1 tile pair streams tiles t and t + 1 of its group as one unit of
// sixteen pages, interleaved by K (page p: tile t + p % 2, K page p / 2), so
// each FC1 B chunk of the group (its token rows of one K range) is staged
// once for both tiles: half the B staging and its L2 reads per tile.
struct Unit {
  int code;
  __device__ bool valid() const { return code >= 0; }
  __device__ bool paired() const { return ((code >> 29) & 1) != 0; }
  __device__ int group() const { return (code >> 16) & 0x1fff; }
  __device__ int tile() const { return (code >> 8) & 0xf; }
  __device__ int width() const { return code & 0xff; }
};
static_assert(kMaxGroups <= 8192 && kFc2Units <= 16 && kMaxWidth < 256);
// One unit kind per kernel: the FC1 kernel streams FC1 units only (a ticket
// past the FC1 tickets ends its stream), the FC2 kernel FC2 units only (its
// tickets follow the FC1 tickets). The roles take the kind from their kernel
// (fc2), not from the unit, so the other kind's branches are not compiled
// into either kernel (same instructions on every path that runs).
__device__ __forceinline__ int unit_pages(Unit const &u, bool fc2) {
  return !fc2 ? (u.paired() ? 2 * kFc1UnitPages : kFc1UnitPages) : kFc2UnitPages;
}
// FC1 tickets by claim position k (group_at): the first `lead` positions (the
// routed CTAs' first tickets, single tiles: the route kernel L2-prefetches
// their first pages) and the last kLateSingleWaves `lead` positions (the last
// FC1 claim waves, single tiles: the FC1 -> FC2 transition keeps its one-tile
// granularity; two waves of eight-page tiles stream about as long as one
// sixteen-page pair) take six tickets each, the positions between three tile
// pairs each (lead = ceil(R / 6)): a pair stages each FC1 B chunk once for two
// pages. The last `lead` positions (the FC1 kernel's last claim wave, from k3)
// claim their groups widest first (kLastPassOrder, built by the FC1 kernel's
// epilogue): the kernel's last B stagings and drains, which the FC2 kernel
// waits for, are the narrow groups'. A call of at most E groups (no more
// groups than routed experts) streams single tiles throughout (k2 = k1: no
// tile pairs).
constexpr int kLateSingleWaves = 4;
struct Fc1Plan {
  int lead, k1, k2, k3, tickets;
  __device__ Fc1Plan(int groups, int routed) {
    lead = (routed + kFc1Units - 1) / kFc1Units;
    k1 = min(groups, lead);
    k2 = groups > E ? max(k1, groups - kLateSingleWaves * lead) : k1;
    k3 = max(k2, groups - lead);
    tickets = groups * kFc1Units - (k2 - k1) * (kFc1Units / 2);
  }
};
static_assert((32 * kFc1Units + kFc1Units - 1) / kFc1Units <= 32);
// The FC2 kernel's last kLateFc2Prefetch CTAs (every routed CTA of a device
// of up to kMaxGrid SMs) L2-prefetch the first kLateFc2PrefetchPages pages of
// their preclaimed unit before the wait (routed_produce): the unit's first
// MMAs after the wait start from L2, its later pages stream from HBM behind
// them, and few bytes queue ahead of the FC1 kernel's last units.
constexpr int kLateFc2Prefetch = kMaxGrid, kLateFc2PrefetchPages = 1;
static_assert(kLateFc2PrefetchPages <= kFc2UnitPages);
// The FC2 pass from whose first claim on a routed CTA's pushers start.
constexpr int kEarlyPushPass = kFc2Units - 1;
// fc2: the decoding kernel's kind (the FC1 kernel decodes FC1 tickets only,
// the FC2 kernel FC2 tickets only).
__device__ __forceinline__ Unit decode_unit(int ticket, int groups, Fc1Plan const &plan, bool fc2) {
  if (ticket >= plan.tickets + groups * kFc2Units)
    return {int(0x80000000u)};
  bool const fc1 = !fc2;
  // FC1 tickets are group-major (6 single tiles or 3 tile pairs per group,
  // Fc1Plan); FC2 tickets are unit-major (tile u of every group in claim
  // order, then tile u + 1), so the combine segments (token, FC2 unit u)
  // complete pass by pass while the later passes still stream. The
  // position's group in the claim order (group_at).
  int k, tile;
  bool paired = false;
  if (fc1) {
    int const s0 = plan.k1 * kFc1Units, s1 = s0 + (plan.k2 - plan.k1) * (kFc1Units / 2);
    if (ticket >= s0 && ticket < s1) {
      int const x = ticket - s0, q = x / (kFc1Units / 2);
      k = plan.k1 + q;
      tile = 2 * (x - q * (kFc1Units / 2));
      paired = true;
    } else {
      int const x = ticket < s0 ? ticket : ticket - s1, k0 = ticket < s0 ? 0 : plan.k2;
      int const q = x / kFc1Units;
      k = k0 + q;
      tile = x - q * kFc1Units;
    }
  } else {
    // The first two passes hold back the groups of the last FC1 claim wave
    // (the last `late` positions: the routed CTAs' last FC1 tickets, single
    // tiles, still streaming when the FC2 tickets start): passes 0 and 1 of
    // the other groups, then passes 0 and 1 of those; from pass 2 on every
    // pass runs in claim order. So no early FC2 unit waits on an FC1 tile
    // that has only just been claimed.
    int const x = ticket - plan.tickets;
    int const late = min(groups, plan.lead), early = groups - late;
    if (x < 2 * early) {
      tile = x >= early ? 1 : 0;
      k = x - tile * early;
    } else if (x < 2 * groups) {
      int const y = x - 2 * early;
      tile = y >= late ? 1 : 0;
      k = early + y - tile * late;
    } else {
      tile = x / groups;
      k = x - tile * groups;
    }
  }
  // The last FC2 pass claims its groups widest first (kLastPassOrder): the
  // call's final drains are the narrow groups' (fewest records, fewest
  // tokens waiting on them).
  int g;
  if (!fc1 && tile == kFc2Units - 1) {
    wait_bar(bar(kBarLastPassOrder), 0);
    g = smem_at<uint16_t>(kLastPassOrder)[k];
  } else if (fc1 && !paired && k >= plan.k3 && plan.k3 > plan.k1) {
    wait_bar(bar(kBarLastPassOrder), 0);
    g = smem_at<uint16_t>(kLastPassOrder)[k - plan.k3];
  } else {
    g = group_at(k);
  }
  return {(int(paired) << 29) | (g << 16) | (tile << 8) | group_n(g)};
}
__device__ __forceinline__ uint32_t *work_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kWorkCounter + 16 * parity);
}
__device__ __forceinline__ uint32_t *work2_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kWork2Counter + 16 * parity);
}
__device__ __forceinline__ uint32_t *push_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kPushCounter + 16 * parity);
}
__device__ __forceinline__ uint32_t *receive_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kReceiveCounter + 16 * parity);
}
// Queue entry i, read by every lane of a reader warp (or by the MMA issuer
// thread alone, single = true); lane 0 releases the entry.
__device__ __forceinline__ Unit queue_read(int i, bool single = false) {
  int const slot = i % kQueueDepth;
  wait_bar(bar(kBarUnitFull + slot * 8), (i / kQueueDepth) & 1);
  int const code = *reinterpret_cast<int volatile *>(smem_at<int>(kUnitQueue) + slot);
  if (!single)
    __syncwarp();
  if (single || (threadIdx.x & 31) == 0)
    arrive_bar(bar(kBarUnitEmpty + slot * 8));
  return {code};
}
__device__ __forceinline__ void queue_push(int i, int code) {
  int const slot = i % kQueueDepth;
  if (i >= kQueueDepth)
    wait_bar(bar(kBarUnitEmpty + slot * 8), ((i / kQueueDepth) - 1) & 1);
  *reinterpret_cast<int volatile *>(smem_at<int>(kUnitQueue) + slot) = code;
  arrive_bar(bar(kBarUnitFull + slot * 8));
}
// The stager queue: entry k = the CTA's k-th FC1 unit, then one end marker.
// Entry k is pushed when the unit is claimed; the stager has read entry
// k - 4 by then (it stages every chunk of the FC1 unit streaming now).
__device__ __forceinline__ void stager_push(int k, int code) {
  int const slot = k % kQueueDepth;
  if (k >= kQueueDepth)
    wait_bar(bar(kBarStagerEmpty + slot * 8), ((k / kQueueDepth) - 1) & 1);
  *reinterpret_cast<int volatile *>(smem_at<int>(kStagerQueue) + slot) = code;
  arrive_bar(bar(kBarStagerFull + slot * 8));
}
// Read by every lane of a stager warp; lane 0 releases the entry.
__device__ __forceinline__ Unit stager_read(int k) {
  int const slot = k % kQueueDepth;
  wait_bar(bar(kBarStagerFull + slot * 8), (k / kQueueDepth) & 1);
  int const code = *reinterpret_cast<int volatile *>(smem_at<int>(kStagerQueue) + slot);
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    arrive_bar(bar(kBarStagerEmpty + slot * 8));
  return {code};
}

__device__ __forceinline__ uint8_t *mid(Args const &a, int g) {
  return arena(a) + kMid + size_t(g) * kMidGroup;
}
// FC2 output record of route r, FC2 unit u, accumulator lane j.
__device__ __forceinline__ uint8_t *routed_record(Args const &a, int r, int u, int j) {
  return arena(a) + kRoutedOut + size_t(r) * kRoutedOutRouteBytes + (size_t(u) * 128 + j) * 16;
}
__device__ __forceinline__ uint8_t *ring_page(int slot) {
  return dynamic_smem() + kRing + slot * kPageBytes;
}

// Page p of FC1 unit (expert, tile) into ring slot `slot` in two requests:
// the values (HBM) first, K256 panels 0-1 (PANEL, request_fc1_lo), then
// panel 2 (LOADED) and the scale panel (prefetched into L2 in the head, so it
// still lands first; request_fc1_hi). Each copy is issued before its
// barrier's expect-tx arrival.
__device__ __forceinline__ void request_fc1_lo(KernelArgs const &k, int expert, int tile, int p,
                                               int slot) {
  uint32_t const panel = bar(kBarPanel + slot * 8);
  tensor_load5(ring_page(slot), &k.maps.map[RoutedFc1Lo], 0, 0, p * 3, 2 * expert, tile * 8, panel);
  expect_bytes(panel, kFc1LoBytes);
}
__device__ __forceinline__ void request_fc1_hi(KernelArgs const &k, int expert, int tile, int p,
                                               int slot) {
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
  tensor_load5(dst + kFc1LoBytes, &k.maps.map[RoutedFc1Hi], 0, 0, p * 3 + 2, 2 * expert, tile * 8,
               loaded);
  expect_bytes(loaded, kFc1HiBytes);
  expect_bytes(raw, kPageScales);
  tensor_load4_ef(dst + kPageValues, &k.maps.map[RoutedFc1Scale], p * 48, 0, 2 * expert, tile * 8,
                  raw);
}
// Request page p of FC2 unit (expert, tile) into ring slot `slot`: 256
// output rows over K384 as 128 row pairs (two 192-byte rows are three whole
// 128-byte lines). The raw 256 x 24-byte scale panel first: unlike an FC1
// page's (prefetched into L2 in the head) it comes from HBM, so requested
// first it lands, and its formatting runs, while the 48 KiB of values still
// stream. Then the values: each group of eight pairs' contiguous 3 KiB block
// as 24 consecutive whole-line requests (layout.hpp kFc2LineAtom).
__device__ __forceinline__ void request_fc2_page(KernelArgs const &k, int expert, int tile, int p,
                                                 int slot) {
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
  int const row = expert * H + tile * kFc2Rows + p * 256;
  expect_bytes(raw, kPageScales);
  bulk_load_ef(dst + kPageValues, k.a.routed_fc2_sf + size_t(row) * (I / 16), kPageScales, raw);
  tensor_load4_ef(dst, &k.maps.map[RoutedFc2Full], 0, 0, 0, row / 16, loaded);
  expect_bytes(loaded, kPageValues);
}
// L2 prefetch of FC2 unit u's first `pages` weight pages and their scale
// panels.
__device__ __forceinline__ void prefetch_fc2_unit(KernelArgs const &k, Unit const &u, int pages) {
  int const expert = group_expert(u.group()), tile = u.tile();
#pragma unroll 1
  for (int p = 0; p < pages; ++p) {
    int const row = expert * H + tile * kFc2Rows + p * 256;
    asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0,{%1,%2,%3,%4}];" ::"l"(
                     &k.maps.map[RoutedFc2Full]),
                 "r"(0), "r"(0), "r"(0), "r"(row / 16)
                 : "memory");
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(k.a.routed_fc2_sf +
                                                                   size_t(row) * (I / 16)),
                 "r"(kPageScales)
                 : "memory");
  }
}
// Head-time L2 prefetch of every expert's FC1 weight scales (all six tiles), by
// the route kernel's CTAs without a stage-1 role (the shared CTAs' consumer
// warp 7 before its shared-weight prefetch, the idle CTAs' warp 0): an expert's
// FC1 scales are one contiguous 288 KiB range, which the stream otherwise reads
// as 128 scattered 48-byte row pieces per page; issuer c of `issuers` takes
// pieces c + issuers i, every expert's piece 0 first. HBM is otherwise idle
// between the router weights and the first weight pages. Released once the
// router weights have landed (the router's latency-critical HBM loads are not
// delayed: kRouterLanded, as the shared-weight prefetch). Plain prefetches: no
// eviction-priority policy (the stream's evict-first hits demote the lines).
constexpr int kHeadScalePieces = 4;
constexpr int kFc1ScaleExpertBytes = 2 * I * (H / 16);
constexpr int kHeadScalePieceBytes = kFc1ScaleExpertBytes / kHeadScalePieces;
static_assert(kHeadScalePieceBytes * kHeadScalePieces == kFc1ScaleExpertBytes &&
              kHeadScalePieceBytes % 16 == 0);
__device__ inline void prefetch_first_tiles(KernelArgs const &k, int c, int issuers, int lane,
                                            uint32_t generation) {
  if (lane == 0) {
    uint32_t const *const landed = flag(k.a, kRouterLanded, c % kRouterSplits);
    for (;;) {
      uint32_t value;
      asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(landed) : "memory");
      if (int32_t(value - generation) >= 0)
        break;
      __nanosleep(128);
    }
  }
  __syncwarp();
#pragma unroll 1
  for (int x = c + issuers * lane; x < E * kHeadScalePieces; x += issuers * 32) {
    int const p = x / E;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
                     k.a.routed_fc1_sf + size_t(x - p * E) * kFc1ScaleExpertBytes +
                     size_t(p) * kHeadScalePieceBytes),
                 "r"(kHeadScalePieceBytes)
                 : "memory");
  }
}
// K value pages 0 .. kPackTile0Pages - 1 of every expert's FC1 tile 0 (the
// scales are in the shared and idle CTAs' prefetch above), prefetched by the
// 32 pack CTAs' consumer warp 5 before their input pack's first round (its
// row copies already requested), once the router weights have landed (as
// prefetch_first_tiles): in parallel with the shared and idle CTAs' pieces,
// so the head-time prefetch carries more bytes and still ends before the
// route exchange. Pack CTA p takes pieces p + kPackCtas i (one per lane), an
// expert's pages adjacent. Plain prefetches, like prefetch_first_tiles.
constexpr int kPackTile0Pages = 2;
static_assert(kPackTile0Pages <= kFc1UnitPages);
// Paced by this CTA's own first input row (if it packs one) instead of the
// router CTAs' landed flag: the rows are requested after the router weights
// (which the entry requests first), so they land after them, and the pack's
// first round waits for that row anyway (no cross-CTA flag round trip ahead
// of the pack). A pack CTA without items (a group of fewer tokens than pack
// CTAs) loads no row: it polls the landed flag.
__device__ inline void prefetch_pack_tiles(KernelArgs const &k, int p, int lane,
                                           uint32_t generation, bool own_row) {
  if (own_row) {
    wait_bar(bar(kBarXFull), 0);
  } else {
    if (lane == 0) {
      uint32_t const *const landed = flag(k.a, kRouterLanded, p % kRouterSplits);
      for (;;) {
        uint32_t value;
        asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(landed) : "memory");
        if (int32_t(value - generation) >= 0)
          break;
        __nanosleep(128);
      }
    }
    __syncwarp();
  }
  // An expert's pages are adjacent pieces x (page x % kPackTile0Pages): the
  // pack CTAs taking them request each row's 768 contiguous bytes together.
#pragma unroll 1
  for (int x = p + kPackCtas * lane; x < E * kPackTile0Pages; x += kPackCtas * 32) {
    int const q = x % kPackTile0Pages;
    asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                     &k.maps.map[RoutedFc1Value]),
                 "r"(0), "r"(0), "r"(q * 3), "r"(2 * (x / kPackTile0Pages)), "r"(0)
                 : "memory");
  }
}
// K value pages 0 .. kTile1Pages - 1 of every expert's FC1 tile 1 (call-
// invariant weight bytes, like the pack CTAs' tile-0 pages above), prefetched
// by the 32 route-selection CTAs' first producer warp once their selections
// are stored: HBM is otherwise idle while the route records cross and the
// groups are built, and every group's tile 1 (a single tile or the second
// tile of pair 0) then starts on L2-resident pages. CTA s takes pieces
// s + kSelectCtas i (one per lane). Plain prefetches.
constexpr int kTile1Pages = 2;
static_assert(kTile1Pages <= kFc1UnitPages && E * kTile1Pages <= 32 * kSelectCtas);
__device__ inline void prefetch_tile1_pages(KernelArgs const &k, int s, int lane) {
  // An expert's pages are adjacent pieces x (page x % kTile1Pages), as the
  // tile-0 pages above.
  int const x = s + kSelectCtas * lane;
  if (x < E * kTile1Pages) {
    int const q = x % kTile1Pages;
    asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                     &k.maps.map[RoutedFc1Value]),
                 "r"(0), "r"(0), "r"(q * 3), "r"(2 * (x / kTile1Pages)), "r"(8)
                 : "memory");
  }
}
// Route kernel, builder CTA: once region 1 is in shared memory (kBarGroupsOwn),
// lane r < kRegion1Records of the publishing warp (consumer warp 5) writes
// record r of its first n = min(n_cold, kFirstWaveGroups) groups' experts
// (kRegion1): the FC1 kernel's first tickets 0..6n-1 are their single tiles
// (decode_unit; group_at is the identity, the claim order starting with the
// region-1 prefix, build_groups).
// Every record carries n and the generation, so each is complete in itself (no
// release fence: the record is one single-copy-atomic store).
__device__ inline void publish_region1(Args const &a, int lane, int n_cold, uint32_t generation) {
  if (lane >= kRegion1Records)
    return;
  uint8_t const *const experts = smem_at<uint8_t>(kGroupExpert);
  int const n = min(n_cold, kFirstWaveGroups);
  uint32_t word = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b)
    word |= (4 * lane + b < n ? uint32_t(experts[4 * lane + b]) : 0u) << (8 * b);
  record_store(arena(a) + kRegion1 + 16 * size_t(lane), word, uint32_t(n), 0u, generation);
}
// Route kernel, stage-1 CTA thread: once the builder has published region 1,
// L2-prefetch the first value page of FC1 ticket c (the first unit of FC1
// CTA c, if it is a region-1 tile; its scales are in the head-time prefetch),
// so the FC1 kernel's first wave starts from L2. Plain prefetches, like the
// head-time ones (the stream's evict-first hits demote the lines). One poll
// of the ticket's record yields n and the expert together.
__device__ inline void prefetch_first_unit(KernelArgs const &k, int c, uint32_t generation) {
  int const q = c / kFc1Units;
  if (q >= kFirstWaveGroups)
    return;
  uint4 const record = record_wait(arena(k.a) + kRegion1 + 16 * size_t(q / 4), generation);
  int const n = int(record.y);
  if (q >= n)
    return;
  int const expert = int((record.x >> (8 * (q % 4))) & 255u), tile = c - q * kFc1Units;
  // The unit's first page only: its later pages are requested from HBM
  // while the first one streams from L2, and the boundary's L2 footprint and
  // HBM queue stay small (the L2 already holds the head-time scale and
  // shared-weight prefetches, and every expert's tile 0 and 1 K pages 0-1).
  constexpr int kFirstUnitPrefetchPages = kFc1UnitPages / 8;
#pragma unroll 1
  for (int p = 0; p < kFirstUnitPrefetchPages; ++p)
    asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                     &k.maps.map[RoutedFc1Value]),
                 "r"(0), "r"(0), "r"(p * 3), "r"(2 * expert), "r"(tile * 8)
                 : "memory");
}

// The FC2 B operand of the CTA's FC2 unit ordinal s (buffer b = s & 1, last
// used by unit s - 2) of group g: the group's FC1 outputs (already in the
// column layout) and their three cp-format scale panels, by bulk copy, once
// the FC1 kernel has completed (the caller has passed its pdl_wait); the MMA
// issuer moves the panels to tensor memory.
__device__ __forceinline__ void issue_fc2_operand(Args const &a, int g, int width, int s) {
  int const b = s & 1;
  if (s >= 2)
    wait_bar(bar(kBarFc2Free + b * 8), ((s - 2) >> 1) & 1);
  uint32_t const copy = bar(kBarFc2Copy + b * 8);
  expect_bytes(copy, mid_scales(width) + kFc2PanelBytes);
  bulk_load(dynamic_smem() + kFc2Input + b * kFc2InputStride, mid(a, g), mid_scales(width), copy);
  bulk_load(dynamic_smem() + kFc2KernelPanels + b * kFc2PanelBytes, mid(a, g) + kMidPanels,
            kFc2PanelBytes, copy);
  arrive_bar(bar(kBarFc2B + b * 8));
}

// Combine push index m of a call of T tokens enumerates the segments
// (token t, FC2 unit u) unit-major, m = u T + t: the pushers claim them in
// FC2 pass order (FC2 tickets are unit-major), so the segments of the earlier
// passes complete while the later passes stream.
__device__ __forceinline__ int push_segment(Args const &a, int m) {
  int const u = m / a.tokens;
  return (m - u * a.tokens) * kFc2Units + u;
}
// ---- TMA producer: one thread claims the units and streams every page ----
// FC1 kernel (kFc2 false): the FC1 tickets only (a ticket past them ends the
// CTA's stream). FC2 kernel: the FC2 tickets, numbered after the FC1 tickets
// (decode_unit), from the FC2 counter. The first ticket of routed CTA `role`
// is its own (no claim on the critical path); later tickets come from the
// counter, offset by the number of routed CTAs. Every FC1 tile is complete
// once the FC2 kernel's pdl_wait returns, so the producer stages every FC2
// unit's B operand itself (after its wait). FC2 kernel: the first unit's
// pages (all kFc2UnitPages == kRingSlots of them: weights only, the unit from
// the route kernel's tables) are requested before the producer's pdl_wait,
// while the FC1 kernel may still drain, and the unit is published at once
// (the formatters format its scales while the producer waits).
template <bool kFc2>
__device__ inline void routed_produce(KernelArgs const &k, int role, int routed, uint32_t generation,
                                      int fc1_early) {
  static_assert(kFc2UnitPages == kRingSlots);
  uint32_t *const counter =
      kFc2 ? work2_counter(k.a, generation & 1u) : work_counter(k.a, generation & 1u);
  int const groups = group_total();
  Fc1Plan const plan(groups, routed);
  int const first_ticket = kFc2 ? plan.tickets : 0;
  auto decode = [&](int ticket) -> Unit {
    if (!kFc2 && ticket >= plan.tickets)
      return {int(0x80000000u)};
    return decode_unit(ticket, groups, plan, kFc2);
  };
  Unit u = decode(first_ticket + role);
  // FC2 kernel: the CTA's second ticket, claimed before the wait (the work2
  // counter was last written by the previous call's route kernel; this call's
  // FC1 kernel never touches it), so no claim round trip follows the wait.
  uint32_t preclaimed = 0;
  // Pages below `early` (the FC2 kernel's first unit; the FC1 kernel's
  // region-1 first unit, request_region1_pages) are already requested.
  int early = 0;
  if (!kFc2 && fc1_early > 0) {
    // The early pages are those of single tile role % kFc1Units of group
    // role / kFc1Units (a region-1 group, numbered as its claim position).
    if (!u.valid() || u.paired() || u.group() != role / kFc1Units || u.tile() != role % kFc1Units)
      __trap();
    early = fc1_early;
  }
  if (kFc2 && u.valid()) {
    int const expert = group_expert(u.group()), tile = u.tile();
#pragma unroll 1
    for (int p = 0; p < kFc2UnitPages; ++p)
      request_fc2_page(k, expert, tile, p, p);
    early = kFc2UnitPages;
    preclaimed = atomicAdd(counter, 1u);
    // Every routed CTA also requests its preclaimed unit's first page into
    // L2 before the wait (one page: the early-landing CTAs' requests queue
    // little ahead of the FC1 kernel's last units), so the unit's first MMAs
    // after the wait start from L2.
    if (int(blockIdx.x) >= int(gridDim.x) - kLateFc2Prefetch) {
      Unit const pre = decode(first_ticket + routed + int(preclaimed));
      if (pre.valid())
        prefetch_fc2_unit(k, pre, kLateFc2PrefetchPages);
    }
  }
  queue_push(0, u.code);
  // FC2 kernel: the preclaimed unit's pages are requested after the wait like
  // every later unit's (its first page prefetched into L2 above). The
  // successors' B operands (FC1 tiles) follow the wait.
  if (kFc2) {
    pdl_wait();
    if (u.valid())
      issue_fc2_operand(k.a, u.group(), u.width(), 0);
  }
  // The stager queue (FC1 kernel): this CTA's FC1 units, then the end marker.
  int stager_k = 0;
  bool stager_done = !(u.valid() && !kFc2);
  if (!kFc2)
    stager_push(stager_k++, stager_done ? int(0x80000000u) : u.code);
  // The FC2 unit ordinal of the next FC2 unit published (the issuer's FC2 B
  // buffer numbering, in queue order).
  int fc2_s = u.valid() && kFc2 ? 1 : 0;
  int page = 0;
  for (int i = 0; u.valid(); ++i) {
    // The next unit is claimed with this unit's last page request (an FC1
    // unit's two pages earlier, so the FC1 B stager learns it while the
    // current unit still has two pages to stream) and published in the unit
    // queue with its last page request. The claim's round trip overlaps that
    // page's request and the next page's slot wait. A late claim keeps the
    // call's last claims close to their CTAs' free time: the CTA that takes
    // the last ticket of a kernel has at most one unit plus one (FC2) or two
    // (FC1) pages left, which bounds the kernel's tail.
    int const pages = unit_pages(u, kFc2), claim_page = !kFc2 ? pages - 2 : pages - 1;
    Unit next{0};
    int const expert = group_expert(u.group()), tile = u.tile();
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      uint32_t claimed = 0;
      if (p == claim_page)
        claimed = kFc2 && i == 0 ? preclaimed : atomicAdd(counter, 1u);
      if (page >= early) {
        if (!kFc2) {
          // A tile pair's page p: tile + p % 2, K page p / 2. Panels 0-1 once
          // the slot's previous (FC1) page's first eight MMAs have retired,
          // panel 2 and the scales once all of its MMAs have.
          int const ps = u.paired() ? 1 : 0;
          if (use > 0)
            wait_bar(bar(kBarEmptyLo + slot * 8), (use - 1) & 1);
          request_fc1_lo(k, expert, tile + (p & ps), p >> ps, slot);
          if (use > 0)
            wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
          request_fc1_hi(k, expert, tile + (p & ps), p >> ps, slot);
        } else {
          if (use > 0)
            wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
          request_fc2_page(k, expert, tile, p, slot);
        }
      }
      if (p == claim_page) {
        int const ticket = first_ticket + routed + int(claimed);
        next = decode(ticket);
        // FC2 kernel: from the call's last FC2 pass on (or past the end of
        // the stream), this CTA's pushers poll at the drained rate: the
        // backlog of the earlier passes leaves while the last pass streams.
        if (kFc2 && ticket >= plan.tickets + groups * kEarlyPushPass)
          *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
        if (!kFc2 && !stager_done) {
          stager_done = !(next.valid() && !kFc2);
          stager_push(stager_k++, stager_done ? int(0x80000000u) : next.code);
        }
      }
      if (p == pages - 1) {
        // An FC2 successor's B operand is requested now, a unit ahead of the
        // formatter reaching it, into the buffer its unit s - 2 has left
        // (that unit's last page was the slot this page request waited for).
        if (next.valid() && kFc2) {
          issue_fc2_operand(k.a, next.group(), next.width(), fc2_s);
          ++fc2_s;
        }
        queue_push(i + 1, next.code);
      }
    }
    u = next;
  }
}

// ---- Scale formatters: producer warps 2-3 each own six K64 scale groups ----
// The raw panel of a page becomes twelve native 32x128b panels (one per
// scale group G); native copies place row l+32j of group G in column 4G+j
// of the slot's weight-scale bank, replicated over the four lane groups.
// FC1 pages: 128 rows x 48 bytes, group G = K64 group G. FC2 pages: 256 rows
// x 24 bytes, group G = (row tile G/6, K64 group G%6), so formatter p owns
// row tile p. The native panels overwrite the raw panel in place (native
// panel G at byte 512 G of it): both warps read all of their raw words, then
// meet at a 64-thread barrier before either stores.
constexpr int kFormatGroups = 12 / kFormatters;
static_assert(kFormatGroups * kFormatters == 12 && kFormatGroups % 2 == 0);
__device__ __forceinline__ void formatter_sync() {
  asm volatile("bar.sync 4,%0;" ::"n"(32 * kFormatters) : "memory");
}
__device__ inline void routed_format(uint32_t tmem, int piece, bool fc2) {
  int const lane = threadIdx.x & 31;
  int page = 0;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i);
    if (!u.valid())
      break;
    for (int p = 0; p < unit_pages(u, fc2); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      wait_bar(bar(kBarRaw + slot * 8), use & 1);
      uint8_t const *raw = ring_page(slot) + kPageValues;
      // Word q of this warp's groups for native row l + 32 j: FC1 pages, group
      // 6 piece + q of row i = l + 32 j (48 bytes per row); FC2 pages, K64
      // group q of row tile r = piece, i.e. of row 2i + r (24 bytes per row:
      // the row pair i holds 48 bytes). Both are bytes 24 piece + 4 q of the
      // 48-byte line i: one 16-byte and one 8-byte load per line (the 16-byte
      // loads of a quarter warp hit distinct banks).
      uint32_t w[kFormatGroups][4];
      static_assert(kFormatGroups == 6 && kFormatters == 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint8_t const *line = raw + (lane + j * 32) * 48 + piece * 24;
        uint4 const v4 = *reinterpret_cast<uint4 const *>(line + 8 * piece);
        uint2 const v2 = *reinterpret_cast<uint2 const *>(line + 16 * (1 - piece));
        if (piece == 0) {
          w[0][j] = v4.x;
          w[1][j] = v4.y;
          w[2][j] = v4.z;
          w[3][j] = v4.w;
          w[4][j] = v2.x;
          w[5][j] = v2.y;
        } else {
          w[0][j] = v2.x;
          w[1][j] = v2.y;
          w[2][j] = v4.x;
          w[3][j] = v4.y;
          w[4][j] = v4.z;
          w[5][j] = v4.w;
        }
      }
      // This warp's copies of the slot's previous page have retired.
      if (use > 0)
        wait_bar(bar(kBarScaled + slot * 8), (use - 1) & 1);
      // Both formatter warps hold their raw words: the panel is dead.
      formatter_sync();
      uint8_t *native = ring_page(slot) + kPageValues + piece * kFormatGroups * 512;
#pragma unroll
      for (int q = 0; q < kFormatGroups; ++q)
        *reinterpret_cast<uint4 *>(native + q * 512 + lane * 16) =
            make_uint4(w[q][0], w[q][1], w[q][2], w[q][3]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      // FC2 kernel: the page's weight-scale bank (page parity) is last read
      // by page - 2's MMAs (their EMPTY commit); FC1 kernel: the slot's bank.
      if (fc2 && page >= 2)
        wait_bar(bar(kBarEmpty + ((page - 2) % kRingSlots) * 8), ((page - 2) / kRingSlots) & 1);
      uint32_t const bank = fc2 ? kFc2KernelSfaBank + (page & 1) * 48 : kSfaBank + slot * 48;
      __syncwarp();
      if (elect_one()) {
        fence_after();
#pragma unroll
        for (int q = 0; q < kFormatGroups; ++q)
          copy_scales(tmem + bank + (piece * kFormatGroups + q) * 4, scale_desc(native + q * 512));
        // Every slice commits once per page.
        commit(bar(kBarScaled + slot * 8));
      }
      __syncwarp();
    }
  }
}

// ---- Per-unit bookkeeping shared by the MMA issuer and the epilogue ----
// Width N of a unit = its group's bucket. FC1 B chunks: an N8 FC1 unit takes
// two (its K halves, four pages each), an N16 FC1 unit four (K quarters, two
// pages each), an N32 FC1 unit eight (K eighths, one page each); chunk c of
// the CTA's sequence is in B buffer c % kFc1Buffers (phase (c / kFc1Buffers)
// & 1). Accumulators: a unit of either kernel takes buffer nb (alternating;
// an FC2 kernel buffer holds a whole FC2 unit of any width). Both sides
// advance the same counters per unit, so their barrier phases agree.
struct Acct {
  bool fc2; // the kernel's unit kind (its units are all FC2 or all FC1)
  int nb = 0, uses[2] = {0, 0}, chunk = 0;
  __device__ explicit Acct(bool fc2_kernel) : fc2(fc2_kernel) {}
  __device__ int width(Unit const &u) const { return u.width(); }
  __device__ int chunks(Unit const &u) const { return fc1_chunks(width(u)); }
  __device__ int base() const { return nb; }
  __device__ int mask() const { return 1 << nb; }
  // After a unit: count the buffer uses, advance the alternation and chunks.
  __device__ void advance(Unit const &u) {
    int const m = mask();
    for (int b = 0; b < 2; ++b)
      uses[b] += (m >> b) & 1;
    if (!fc2)
      chunk += chunks(u);
    nb = nb ^ 1;
  }
};

// ---- MMA issuer: one elected thread of producer warp 1 ----
// Every accumulator covers its full K in increasing K64 order (a fixed
// per-column instruction sequence). An FC1 unit uses
// accumulator 0 of its buffer (N columns); FC2 page p, row tile r uses
// accumulator 2p+r (N columns each). FC1 B chunk c is waited for before its
// first page and released once its pages' MMAs retire. FC2 unit s uses B
// buffer s & 1.
// One page's MMAs from descriptor bases formed before the page's waits:
// a0 = the page's A descriptor (SW128; FC2: eight-row atoms 3 KiB apart; FC1:
// panels 0-1, atoms 2 KiB apart, with a1 = panel 2, issue_fc1_steps),
// b0 = the page's B descriptor (FC1: the chunk's K-page rows; FC2: the B
// buffer's column descriptor), sfa = the page's weight-scale bank (FC1: the
// slot's; FC2: by page parity), sfb = the K page's first input-scale
// column; every MMA adds an immediate to them (the encoded addresses never
// carry out of their 14-bit field: shared memory ends below 2^18 bytes).
// FC1 K64 steps q0 .. q1 - 1 of a page: A from panels 0-1 (a0: eight-row
// atoms 2 KiB apart, panel 1 KiB in) for q < 8, else from panel 2 (a1: atoms
// 1 KiB apart); B from the chunk's three panels per atom (b0, 1 KiB apart).
template <int q0, int q1>
__device__ __forceinline__ void issue_fc1_steps(uint64_t a0, uint64_t a1, uint64_t b0, uint32_t sfa,
                                                uint32_t sfb, uint32_t acc, int p, int n) {
#pragma unroll
  for (int q = q0; q < q1; ++q) {
    uint64_t const a =
        q < 8 ? a0 + uint64_t(64 * (q / 4) + 2 * (q & 3)) : a1 + uint64_t(2 * (q & 3));
    uint64_t const off = uint64_t(64 * (q / 4) + 2 * (q & 3));
    mma_nvf4(acc, a, b0 + off, sfa + 4 * q, sfb + 2 * q, p != 0 || q != 0, n);
  }
}
__device__ __forceinline__ void issue_page_pre(uint64_t a0, uint64_t b0, uint32_t sfa, uint32_t sfb,
                                               uint32_t acc, int p, int n) {
  // The page's two row tiles are independent accumulator chains: their
  // MMAs alternate so consecutive MMAs never depend on each other (each
  // accumulator still sees its K64 steps in increasing order). Row tile r
  // holds the page's rows 2i + r (i = 0..127, accumulator lane i). Line l
  // of row pair i (SW128 block l, row i): l = 0 the even row's K bytes
  // 0..127; l = 1 its bytes 128..191, then the odd row's bytes 0..63; l = 2
  // the odd row's bytes 64..191. K64 step q (32 bytes) of tile 0: block
  // q / 4 at 32 (q % 4); of tile 1: block 1 at 64 + 32 q (q < 2), else
  // block 2 at 32 (q - 2).
#pragma unroll
  for (int q = 0; q < 6; ++q) {
    uint64_t const bd = b0 + uint64_t(q) * 16;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      // Line atom l of the page at kFc2LineAtom l (descriptor units of 16
      // bytes: 64 l).
      constexpr int kLine = kFc2LineAtom / 16;
      uint64_t const off = r == 0  ? uint64_t(kLine * (q / 4) + 2 * (q % 4))
                           : q < 2 ? uint64_t(kLine + 4 + 2 * q)
                                   : uint64_t(2 * kLine + 2 * (q - 2));
      mma_nvf4(acc + (2 * p + r) * n, a0 + off, bd, sfa + 4 * (6 * r + q), sfb + 2 * q, q != 0, n);
    }
  }
}
__device__ inline void routed_issue(uint32_t tmem, bool fc2) {
  uint8_t *const smem = dynamic_smem();
  int page = 0, s = 0;
  Acct acct(fc2);
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i, true);
    if (!u.valid())
      break;
    bool const fc1 = !fc2;
    int const b = s & 1, n = acct.width(u), mask = acct.mask();
    // Pages per FC1 B chunk as a shift (N8: 4, N16: 2, N32: 1 K page; a
    // tile pair streams two pages per K page: page p is tile p % 2's K page
    // p / 2, its accumulator N columns after the first tile's).
    int const ps = fc1 && u.paired() ? 1 : 0;
    int const chunk_shift = (n == kChunk ? 2 : n == kWideN ? 1 : 0) + ps;
    int const chunk_mask = (1 << chunk_shift) - 1;
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if (((mask >> x) & 1) && acct.uses[x] > 0)
        wait_bar(bar(kBarAccFree + x * 8), (acct.uses[x] - 1) & 1);
    if (!fc1) {
      wait_bar(bar(kBarFc2B + b * 8), (s >> 1) & 1);
      wait_bar(bar(kBarFc2Copy + b * 8), (s >> 1) & 1);
    }
    fence_after();
    // An FC2 unit's B scale panels (landed with its values) go to the
    // buffer's resident scale columns: column n's word q at column 2q of lane n
    // (tcgen05.cp precedes the unit's MMAs in this thread's tensor stream).
    if (!fc1)
#pragma unroll
      for (int k = 0; k < 3; ++k)
        copy_scales(tmem + kFc2KernelSfb + kFc2SfbStride * b + 4 * k,
                    scale_desc(smem + kFc2KernelPanels + b * kFc2PanelBytes + 512 * k));
    uint32_t const acc = tmem + kAcc + acct.base() * (fc2 ? kFc2AccBuffer : kAccBuffer);
    for (int p = 0; p < unit_pages(u, fc2); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      int const chunk = acct.chunk + (p >> chunk_shift), qb = chunk % kFc1Buffers;
      // The page's descriptor bases are formed before its waits, so a page
      // that lands while the issuer waits is issued at once. kp = the K page
      // (a tile pair's page p is tile p % 2's K page p / 2).
      int const kp = fc1 ? p >> ps : p;
      uint8_t const *values = ring_page(slot);
      uint32_t const sfa = tmem + (fc2 ? kFc2KernelSfaBank + (page & 1) * 48 : kSfaBank + slot * 48);
      uint64_t a0, a1 = 0, b0;
      uint32_t sfb;
      if (fc1) {
        // K page kp's chunk is in buffer qb. N8: kp is the (kp % 4)-th page of
        // half kp / 4; N16: the (kp % 2)-th page of quarter kp / 2; N32: kp is
        // eighth kp. The page's B rows are K-major SW128 like its A rows: N / 8
        // eight-column atoms 3 KiB apart, three K256 panels each.
        int const pp = n == kChunk ? kp % 4 : n == kWideN ? kp % kFc1QuarterPages : 0;
        a0 = value_desc_sbo(values, 2 * 1024);
        a1 = value_desc_sbo(values + kFc1LoBytes, 1024);
        b0 = value_desc_sbo(smem + kFc1Input + qb * kFc1QuarterBytes + pp * (n >> 3) * 3 * 1024,
                            3 * 1024);
        sfb = tmem + kFc1Sfb + 2 * (kp * 12);
      } else {
        a0 = value_desc_sbo(values, kFc2GroupStride);
        b0 = column_desc_blocks(smem + kFc2Input + b * kFc2InputStride, kFc2Block);
        sfb = tmem + kFc2KernelSfb + kFc2SfbStride * b;
      }
      asm volatile("" ::"l"(a0), "l"(a1), "l"(b0), "r"(sfa), "r"(sfb));
      if (fc1 && (p & chunk_mask) == 0)
        wait_bar(bar(kBarB + qb * 8), (chunk / kFc1Buffers) & 1);
      if (fc1) {
        // K steps 0-7 once panels 0-1 have landed, 8-11 once panel 2 has.
        uint32_t const acc_p = acc + uint32_t((p & ps) * n);
        wait_bar(bar(kBarPanel + slot * 8), use & 1);
        wait_bar(bar(kBarScaled + slot * 8), use & 1);
        fence_after();
        issue_fc1_steps<0, 8>(a0, a1, b0, sfa, sfb, acc_p, kp, n);
        commit(bar(kBarEmptyLo + slot * 8));
        wait_bar(bar(kBarLoaded + slot * 8), use & 1);
        fence_after();
        issue_fc1_steps<8, 12>(a0, a1, b0, sfa, sfb, acc_p, kp, n);
      } else {
        wait_bar(bar(kBarLoaded + slot * 8), use & 1);
        wait_bar(bar(kBarScaled + slot * 8), use & 1);
        fence_after();
        issue_page_pre(a0, b0, sfa, sfb, acc, kp, n);
      }
      commit(bar(kBarEmpty + slot * 8));
      if (fc1 && (p & chunk_mask) == chunk_mask)
        commit(bar(kBarBFree + qb * 8));
    }
    if (!fc1) {
      commit(bar(kBarFc2Free + b * 8));
      ++s;
    }
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if ((mask >> x) & 1)
        commit(bar(kBarAccFull + x * 8));
    acct.advance(u);
  }
}
} // namespace moe_b33_63::kernels
