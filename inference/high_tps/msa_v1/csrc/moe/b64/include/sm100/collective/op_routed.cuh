#pragma once
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b64::kernels {
// Dynamic stage-2 schedule. The call's work units are numbered by tickets:
// tickets [0, F) are FC1 units (group-major: six single tiles or three tile
// pairs per group, F = Fc1Plan::tickets), tickets [F, F + 8G) FC2 units
// (unit-major: pass u = tile u of every group), larger tickets end a CTA's
// stream. The FC1 kernel's CTAs claim the FC1 tickets from the work counter,
// the FC2 kernel's the FC2 tickets from the work2 counter; a CTA's producer
// thread claims one unit ahead of the unit it streams and publishes the
// units in order through the unit queue.
// A unit as published in the queue: the producer decodes its ticket once
// (bit 31: past the end of the stream; bit 30: FC1; bit 29: an FC1 tile
// pair; bits 16..28: group; bit 12: an FC2 unit whose B operand the producer
// staged; bits 8..11: tile (a pair's first); bits 0..7: the group's width), so
// the readers unpack it with shifts instead of dividing the ticket and looking
// the width up.
// An FC1 tile pair streams tiles t and t + 1 of its group as one unit of
// sixteen pages, interleaved by K (page p: tile t + p % 2, K page p / 2), so
// each FC1 B chunk of the group (its token rows of one K range) is staged
// once for both tiles: half the B staging and its L2 reads per tile.
struct Unit {
  int code;
  __device__ bool valid() const { return code >= 0; }
  __device__ bool fc1() const { return ((code >> 30) & 1) != 0; }
  __device__ bool paired() const { return ((code >> 29) & 1) != 0; }
  __device__ int group() const { return (code >> 16) & 0x1fff; }
  __device__ int tile() const { return (code >> 8) & 0xf; }
  __device__ int width() const { return code & 0xff; }
  // An FC2 unit whose B operand the TMA producer has already staged (bit 12).
  __device__ bool prestaged() const { return ((code >> 12) & 1) != 0; }
  __device__ int pages() const {
    return fc1() ? (paired() ? 2 * kFc1UnitPages : kFc1UnitPages) : kFc2UnitPages;
  }
};
static_assert(kMaxGroups <= 8192 && kFc2Units <= 16 && kMaxWidth < 256);
// FC1 tickets by claim position k (group_at): the first `lead` positions
// (the routed CTAs' first tickets, single tiles) and the last
// kLateSingleWaves `lead` positions (the last FC1 claim waves, single tiles:
// the FC1 kernel's tail keeps its one-tile granularity; two waves of
// eight-page tiles stream about as long as one sixteen-page pair) take six
// tickets each, the positions between three tile pairs each (lead =
// ceil(R / 6)): a pair stages each FC1 B chunk once for two pages.
constexpr int kLateSingleWaves = 2;
struct Fc1Plan {
  int lead, k1, k2, tickets;
  __device__ Fc1Plan(int groups, int routed) {
    lead = (routed + kFc1Units - 1) / kFc1Units;
    k1 = min(groups, lead);
    k2 = max(k1, groups - kLateSingleWaves * lead);
    tickets = groups * kFc1Units - (k2 - k1) * (kFc1Units / 2);
  }
};
// The FC2 pass from whose first claim on a routed CTA's pushers poll at the
// drained rate (kTail); pass 0: from the CTA's first claimed FC2 ticket on.
constexpr int kEarlyPushPass = 0;
__device__ __forceinline__ Unit decode_unit(int ticket, int groups, int routed, Fc1Plan const &plan) {
  if (ticket >= plan.tickets + groups * kFc2Units)
    return {int(0x80000000u)};
  bool const fc1 = ticket < plan.tickets;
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
    // Every pass runs in claim order: the FC1 kernel has completed before any
    // FC2 unit reads its tiles, so no FC2 unit waits on an FC1 tile.
    int const x = ticket - plan.tickets;
    tile = x / groups;
    k = x - tile * groups;
  }
  // The last two FC2 passes claim their groups widest first (kLastPassOrder):
  // the call's final drains are the narrow groups' (fewest records, fewest
  // tokens waiting on them), and no wide unit of the second-to-last pass is
  // claimed at its end.
  int g;
  if (!fc1 && tile >= kFc2Units - 2) {
    wait_bar(bar(kBarLastPassOrder), 0);
    g = smem_at<uint16_t>(kLastPassOrder)[k];
  } else {
    g = group_at(k, routed);
  }
  return {(int(fc1) << 30) | (int(paired) << 29) | (g << 16) | (tile << 8) | group_n(g)};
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

// Request page p of FC1 unit (expert, tile) into ring slot `slot`.
__device__ __forceinline__ void request_fc1_page(KernelArgs const &k, int expert, int tile, int p,
                                                 int slot) {
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
  // 64 gate + 64 up rows of the unit's tile over one K768 page: the values
  // (HBM) first, then the scale panel (prefetched into L2 in the head, so it
  // still lands first). The value copy is issued before its barrier's
  // expect-tx arrival: a transfer that completes first leaves the transaction
  // count transiently negative, and the phase cannot complete before the
  // arrival.
  tensor_load5(dst, &k.maps.map[RoutedFc1Value], 0, 0, p * 3, 2 * expert, tile * 8, loaded);
  expect_bytes(loaded, kPageValues);
  expect_bytes(raw, kPageScales);
  tensor_load4_ef(dst + kPageValues, &k.maps.map[RoutedFc1Scale], p * 48, 0, 2 * expert, tile * 8,
                  raw);
}
// Request page p of FC2 unit (expert, tile) into ring slot `slot`: 256
// output rows over K384 as 128 row pairs (two 192-byte rows are three whole
// 128-byte lines), one load of the pairs' three lines (three SW128 blocks of
// 128 rows, kFc2PairLine), then the raw 256 x 24-byte scale panel.
__device__ __forceinline__ void request_fc2_page(KernelArgs const &k, int expert, int tile, int p,
                                                 int slot) {
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
  int const row = expert * H + tile * kFc2Rows + p * 256;
  tensor_load3(dst, &k.maps.map[RoutedFc2Full], 0, row / 2, 0, loaded, true);
  expect_bytes(loaded, kPageValues);
  expect_bytes(raw, kPageScales);
  bulk_load_ef(dst + kPageValues, k.a.routed_fc2_sf + size_t(row) * (I / 16), kPageScales, raw);
}
// Head-time L2 prefetch of every expert's FC1 weight scales (all six tiles:
// 128 x 288 KiB = 36 MiB), by the route kernel's CTAs without a stage-1 role
// (the shared CTAs' consumer warp 6, beside warp 7's shared-weight prefetch;
// the idle CTAs' warp 0, an idle builder's consumer warp 5): an expert's FC1
// scales are one contiguous 288 KiB range, which the stream otherwise reads
// as 128 scattered 48-byte row pieces per page; issuer c of `issuers` takes
// pieces c + issuers i, every expert's piece 0 first. HBM is otherwise idle
// between the router weights and the first weight pages. Released once the
// router weights have landed (the router's latency-critical HBM loads are not
// delayed: kRouterLanded, as the shared-weight prefetch), then paced: piece x
// is issued kHeadScalePaceNs x / (all pieces) after the release, so the 36
// MiB do not enter the memory system as one burst whose queue every
// latency-critical stage-1 access (router records, route records, adoption
// polls) would wait behind; they still land well before the FC1 kernel
// streams. Plain prefetches: no eviction-priority policy (the stream's
// evict-first hits demote the lines).
constexpr int kHeadScalePieces = 8;
constexpr unsigned kHeadScalePaceNs = 10000;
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
  // Lane 0 issues the issuer's pieces in due order, each at its own due time
  // (one piece every issuers x kHeadScalePaceNs / (all pieces) ns): a warp
  // whose lanes each waited for their own piece would reconverge after every
  // round and issue the round's 32 pieces together at its last lane's due
  // time.
  if (lane == 0) {
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
#pragma unroll 1
    for (int x = c; x < E * kHeadScalePieces; x += issuers) {
      unsigned long long const due = start + (unsigned long long)(x) * kHeadScalePaceNs / (E * kHeadScalePieces);
      for (;;) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now >= due)
          break;
        __nanosleep(64);
      }
      int const p = x / E;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
                       k.a.routed_fc1_sf + size_t(x - p * E) * kFc1ScaleExpertBytes + size_t(p) * kHeadScalePieceBytes),
                   "r"(kHeadScalePieceBytes)
                   : "memory");
    }
  }
  __syncwarp();
}
// K value pages 0 .. kPackTile0Pages - 1 of every expert's FC1 tile 0 (the
// scales are in the shared and idle CTAs' prefetch above), prefetched by the
// 32 pack CTAs' consumer warp 5 before their input pack's first round (its
// row copies already requested), once the router weights have landed (as
// prefetch_first_tiles): in parallel with the shared and idle CTAs' pieces,
// so the head-time prefetch carries more bytes and still ends before the
// route exchange. Pack CTA p takes pages p + kPackCtas i (one per lane), all
// experts' page 0 first. Plain prefetches, like prefetch_first_tiles.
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
#pragma unroll 1
  for (int x = p + kPackCtas * lane; x < E * kPackTile0Pages; x += kPackCtas * 32) {
    int const q = x / E;
    asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                     &k.maps.map[RoutedFc1Value]),
                 "r"(0), "r"(0), "r"(q * 3), "r"(2 * (x - q * E)), "r"(0)
                 : "memory");
  }
}
// FC1 kernel, before its wait: CTA c of `issuers` (consumer warp 7, lane l)
// L2-prefetches pieces c + issuers (l + 32 i) of call-invariant routed FC1
// weight pages the route kernel's head-time prefetch leaves out: K pages 2-3
// of every expert's tile 0 (q = 0, 1), then K pages 0-1 of its tile 1 (q = 2,
// 3). The FC1 CTAs are resident once their SMs' route CTAs have exited, so
// these requests fill the HBM time of the route kernel's tail and the
// kernel boundary instead of extending the route kernel. Plain prefetches,
// like the head-time ones (the stream's evict-first hits demote the lines).
// The routed FC1 CTAs carrying these requests land as the route kernel's
// router CTAs exit, while the route selections' records still cross to the
// other ranks and the builder adopts them (latency-critical stage-1 traffic):
// each routed issuer holds its requests kSpecFc1DelayNs after it lands, so
// the 24 MiB of weight pages do not queue ahead of that exchange; they still
// land before FC1 streams. The shared CTAs (the last kShared issuers, landing last)
// issue at once: their up/gate work starts after their entry barrier.
constexpr int kSpecFc1Pieces = 4 * E;
constexpr unsigned kSpecFc1DelayNs = 2000;
__device__ inline void prefetch_spec_fc1_pages(KernelArgs const &k, int c, int issuers, int lane) {
  if (lane == 0 && c < issuers - kShared) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
      __nanosleep(256);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now < start + kSpecFc1DelayNs);
  }
  __syncwarp();
#pragma unroll 1
  for (int x = c + issuers * lane; x < kSpecFc1Pieces; x += issuers * 32) {
    int const q = x / E, expert = x - q * E, tile = q >> 1, p = q < 2 ? 2 + q : q - 2;
    asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                     &k.maps.map[RoutedFc1Value]),
                 "r"(0), "r"(0), "r"(p * 3), "r"(2 * expert), "r"(tile * 8)
                 : "memory");
  }
}

// The FC2 B operand of the CTA's FC2 unit ordinal s (buffer b = s & 1, last
// used by unit s - 2) of group g: the group's FC1 outputs (already in the
// column layout) and their three cp-format scale panels, by bulk copy, once
// the group's six FC1 tiles are complete (the caller has passed pdl_wait);
// the MMA issuer moves the panels to tensor memory.
__device__ __forceinline__ void issue_fc2_operand(Args const &a, int g, int width, int s) {
  int const b = s & 1;
  if (s >= 2)
    wait_bar(bar(kBarFc2Free + b * 8), ((s - 2) >> 1) & 1);
  uint32_t const copy = bar(kBarFc2Copy + b * 8);
  expect_bytes(copy, mid_scales(width) + kFc2PanelBytes);
  bulk_load(dynamic_smem() + kFc2Input + b * kFc2InputStride, mid(a, g), mid_scales(width), copy);
  bulk_load(dynamic_smem() + kFc2Panels + b * kFc2PanelBytes, mid(a, g) + kMidPanels,
            kFc2PanelBytes, copy);
  arrive_bar(bar(kBarFc2B + b * 8));
}

// Combine push index m of a call of T tokens enumerates the segments
// (token t, FC2 unit u) unit-major, m = u T + t: the pushers claim m in
// order from the call's push counter, so the segments are pushed pass by
// pass (FC2 tickets are unit-major) while the later passes stream.
__device__ __forceinline__ int push_segment(Args const &a, int m) {
  int const u = m / a.tokens;
  return (m - u * a.tokens) * kFc2Units + u;
}
// ---- TMA producer: one thread claims the units and streams every page ----
// FC1 kernel (kFc2 false): the FC1 tickets only (a ticket past them ends the
// CTA's stream). FC2 kernel: the FC2 tickets, numbered after the FC1 tickets
// (decode_unit), from the FC2 counter. The first ticket of routed CTA `role`
// is its own (no claim on the critical path); later tickets come from the
// counter, offset by the number of routed CTAs. Every FC1 tile is published
// before the FC2 kernel's pdl_wait returns, so the producer stages every FC2
// successor's B operand itself (after its wait). FC2 kernel: the first unit's
// pages (all kFc2UnitPages == kRingSlots of them: weights only, the unit from
// the route kernel's tables) are requested before the producer's pdl_wait,
// while the FC1 kernel may still drain, and the unit is published at once
// (the formatters format its scales before their own wait).
template <bool kFc2>
__device__ inline void routed_produce(KernelArgs const &k, int role, int routed,
                                      uint32_t generation) {
  static_assert(kFc2UnitPages == kRingSlots);
  uint32_t *const counter =
      kFc2 ? work2_counter(k.a, generation & 1u) : work_counter(k.a, generation & 1u);
  int const groups = group_total();
  Fc1Plan const plan(groups, routed);
  int const first_ticket = kFc2 ? plan.tickets : 0;
  auto decode = [&](int ticket) -> Unit {
    if (!kFc2 && ticket >= plan.tickets)
      return {int(0x80000000u)};
    return decode_unit(ticket, groups, routed, plan);
  };
  Unit u = decode(first_ticket + role);
  // FC2 kernel: the CTA's second ticket, claimed before the wait (the work2
  // counter was last written by the previous call's route kernel; this call's
  // FC1 kernel never touches it), so no claim round trip follows the wait.
  uint32_t preclaimed = 0;
  // Pages below `early` (the FC2 kernel's first unit) are already requested.
  int early = 0;
  if (kFc2 && u.valid()) {
    int const expert = group_expert(u.group()), tile = u.tile();
#pragma unroll 1
    for (int p = 0; p < kFc2UnitPages; ++p)
      request_fc2_page(k, expert, tile, p, p);
    early = kFc2UnitPages;
    preclaimed = atomicAdd(counter, 1u);
  }
  queue_push(0, u.code);
  // FC2 kernel: the successors' B operands (FC1 tiles) follow the wait.
  if (kFc2)
    pdl_wait();
  // The stager queue (FC1 kernel): this CTA's FC1 units, then the end marker.
  int stager_k = 0;
  bool stager_done = !(u.valid() && u.fc1());
  if (!kFc2)
    stager_push(stager_k++, stager_done ? int(0x80000000u) : u.code);
  // The FC2 unit ordinal of the next FC2 unit published (the formatter's and
  // the issuer's FC2 B buffer numbering, in queue order).
  int fc2_s = u.valid() && !u.fc1() ? 1 : 0;
  int page = 0;
  for (int i = 0; u.valid(); ++i) {
    // The next unit is claimed with this unit's second-to-last page request
    // (an FC1 unit's two pages earlier, so the FC1 B stager learns it while
    // the current unit still has four pages to stream) and published in the
    // unit queue with its last page request. The claim's round trip overlaps
    // that page's slot wait and request.
    int const pages = u.pages(), claim_page = u.fc1() ? pages - 4 : pages - 2;
    Unit next{0};
    int const expert = group_expert(u.group()), tile = u.tile();
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      uint32_t claimed = 0;
      if (p == claim_page)
        claimed = kFc2 && i == 0 ? preclaimed : atomicAdd(counter, 1u);
      if (page >= early) {
        if (use > 0)
          wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
        if (u.fc1()) {
          // A tile pair's page p: tile + p % 2, K page p / 2.
          int const ps = u.paired() ? 1 : 0;
          request_fc1_page(k, expert, tile + (p & ps), p >> ps, slot);
        } else {
          request_fc2_page(k, expert, tile, p, slot);
        }
      }
      if (p == claim_page) {
        int const ticket = first_ticket + routed + int(claimed);
        next = decode(ticket);
        // FC2 kernel: from a ticket of FC2 pass kEarlyPushPass on (or past
        // the end of the stream), this CTA's pushers poll at the drained rate.
        if (kFc2 && ticket >= plan.tickets + groups * kEarlyPushPass)
          *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
        if (!kFc2 && !stager_done) {
          stager_done = !(next.valid() && next.fc1());
          stager_push(stager_k++, stager_done ? int(0x80000000u) : next.code);
        }
      }
      if (p == pages - 1) {
        // An FC2 successor's B operand is requested now, a unit ahead of the
        // formatter reaching it, into the buffer its unit s - 2 has left
        // (that unit's last page was the slot this page request waited for).
        if (next.valid() && !next.fc1()) {
          issue_fc2_operand(k.a, next.group(), next.width(), fc2_s);
          next.code |= 1 << 12;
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
// FC2 B operand of the CTA's FC2 unit ordinal s (issue_fc2_operand), unless
// the TMA producer staged it when it published the unit (Unit::prestaged: every
// FC2 unit but the CTA's first). Staged by formatter warp 0 once it has
// formatted the unit's pages (their scales are weights, formatted before the
// formatters' pdl_wait; the B operand is the FC1 kernel's output, after it).
__device__ inline void format_stage_fc2(Args const &a, Unit const &u, int s) {
  // FC2 kernel: the group's FC1 tiles were published by the FC1 kernel.
  if ((threadIdx.x & 31) == 0)
    issue_fc2_operand(a, u.group(), u.width(), s);
  __syncwarp();
}
__device__ inline void routed_format(Args const &a, uint32_t tmem, int piece) {
  int const lane = threadIdx.x & 31;
  int page = 0, s = 0;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
    for (int p = 0; p < u.pages(); ++p, ++page) {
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
      __syncwarp();
      if (elect_one()) {
        fence_after();
#pragma unroll
        for (int q = 0; q < kFormatGroups; ++q)
          copy_scales(tmem + kSfaBank + slot * 48 + (piece * kFormatGroups + q) * 4,
                      scale_desc(native + q * 512));
        // Every slice commits once per page.
        commit(bar(kBarScaled + slot * 8));
      }
      __syncwarp();
    }
    if (!fc1) {
      if (!u.prestaged()) {
        pdl_wait();
        if (piece == 0)
          format_stage_fc2(a, u, s);
      }
      ++s;
    }
  }
}

// ---- Per-unit bookkeeping shared by the MMA issuer and the epilogue ----
// Width N of a unit = its group's bucket. FC1 B chunks: an N8 FC1 unit takes
// two (its K halves, four pages each), an N16 FC1 unit four (K quarters, two
// pages each), an N32 FC1 unit eight (K eighths, one page each); chunk c of
// the CTA's sequence is in B buffer c % kFc1Buffers (phase (c / kFc1Buffers)
// & 1). Accumulators: a unit takes buffer nb (alternating), a wide (N16
// or N32) FC2 unit both buffers as one (buffer base 0), after which the
// alternation restarts at 0. Both sides advance the same counters per unit,
// so their barrier phases agree.
struct Acct {
  int nb = 0, uses[2] = {0, 0}, chunk = 0;
  __device__ int width(Unit const &u) const { return u.width(); }
  __device__ bool wide_fc2(Unit const &u) const { return !u.fc1() && width(u) > kChunk; }
  __device__ int chunks(Unit const &u) const { return fc1_chunks(width(u)); }
  __device__ int base(Unit const &u) const { return wide_fc2(u) ? 0 : nb; }
  __device__ int mask(Unit const &u) const { return wide_fc2(u) ? 3 : 1 << nb; }
  // After a unit: count the buffer uses, advance the alternation and chunks.
  __device__ void advance(Unit const &u) {
    int const m = mask(u);
    for (int b = 0; b < 2; ++b)
      uses[b] += (m >> b) & 1;
    if (u.fc1())
      chunk += chunks(u);
    nb = wide_fc2(u) ? 0 : nb ^ 1;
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
// a0 = the page's A descriptor (FC1: SBO 3 KiB; FC2: the standard SW128 one),
// b0 = the page's B descriptor (FC1: the chunk's K-page rows; FC2: the B
// buffer's column descriptor), sfa = the slot's weight-scale bank, sfb = the
// K page's first input-scale column; every MMA adds an immediate to them (the
// encoded addresses never carry out of their 14-bit field: shared memory ends
// below 2^18 bytes).
__device__ __forceinline__ void issue_page_pre(uint64_t a0, uint64_t b0, uint32_t sfa, uint32_t sfb,
                                               uint32_t acc, bool fc1, int p, int n) {
  if (fc1) {
#pragma unroll
    for (int q = 0; q < 12; ++q) {
      uint64_t const off = uint64_t(64 * (q / 4) + 2 * (q & 3));
      mma_nvf4(acc, a0 + off, b0 + off, sfa + 4 * q, sfb + 2 * q, p != 0 || q != 0, n);
    }
  } else {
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
        uint64_t const off = r == 0  ? uint64_t(1024 * (q / 4) + 2 * (q % 4))
                             : q < 2 ? uint64_t(1024 + 4 + 2 * q)
                                     : uint64_t(2048 + 2 * (q - 2));
        mma_nvf4(acc + (2 * p + r) * n, a0 + off, bd, sfa + 4 * (6 * r + q), sfb + 2 * q, q != 0,
                 n);
      }
    }
  }
}
__device__ inline void routed_issue(uint32_t tmem) {
  uint8_t *const smem = dynamic_smem();
  int page = 0, s = 0;
  Acct acct;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i, true);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
    int const b = s & 1, n = acct.width(u), mask = acct.mask(u);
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
        copy_scales(tmem + kFc2Sfb + kFc2SfbStride * b + 4 * k,
                    scale_desc(smem + kFc2Panels + b * kFc2PanelBytes + 512 * k));
    uint32_t const acc = tmem + kAcc + acct.base(u) * kAccBuffer;
    for (int p = 0; p < u.pages(); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      int const chunk = acct.chunk + (p >> chunk_shift), qb = chunk % kFc1Buffers;
      // The page's descriptor bases are formed before its waits, so a page
      // that lands while the issuer waits is issued at once. kp = the K page
      // (a tile pair's page p is tile p % 2's K page p / 2).
      int const kp = fc1 ? p >> ps : p;
      uint8_t const *values = ring_page(slot);
      uint32_t const sfa = tmem + kSfaBank + slot * 48;
      uint64_t a0, b0;
      uint32_t sfb;
      if (fc1) {
        // K page kp's chunk is in buffer qb. N8: kp is the (kp % 4)-th page of
        // half kp / 4; N16: the (kp % 2)-th page of quarter kp / 2; N32: kp is
        // eighth kp. The page's B rows are K-major SW128 like its A rows: N / 8
        // eight-column atoms 3 KiB apart, three K256 panels each.
        int const pp = n == kChunk ? kp % 4 : n == kWideN ? kp % kFc1QuarterPages : 0;
        a0 = value_desc_sbo(values, 3 * 1024);
        b0 = value_desc_sbo(smem + kFc1Input + qb * kFc1QuarterBytes + pp * (n >> 3) * 3 * 1024,
                            3 * 1024);
        sfb = tmem + kFc1Sfb + 2 * (kp * 12);
      } else {
        a0 = value_desc(values);
        b0 = column_desc_blocks(smem + kFc2Input + b * kFc2InputStride, kFc2Block);
        sfb = tmem + kFc2Sfb + kFc2SfbStride * b;
      }
      asm volatile("" ::"l"(a0), "l"(b0), "r"(sfa), "r"(sfb));
      if (fc1 && (p & chunk_mask) == 0)
        wait_bar(bar(kBarB + qb * 8), (chunk / kFc1Buffers) & 1);
      wait_bar(bar(kBarLoaded + slot * 8), use & 1);
      wait_bar(bar(kBarScaled + slot * 8), use & 1);
      fence_after();
      issue_page_pre(a0, b0, sfa, sfb, acc + uint32_t((p & ps) * n), fc1, kp, n);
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
} // namespace moe_b64::kernels
