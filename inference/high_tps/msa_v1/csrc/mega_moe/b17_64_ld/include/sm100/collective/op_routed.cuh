#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b17_64_ld::kernels {
// Dynamic stage-2 schedule. The work units of each locality domain's groups are
// numbered by the tickets of the domain's list (routed_produce): FC1 tickets
// [0, P_d) by claim position (single tiles or tile pairs, Fc1Plan), FC2 tickets
// [P_d, P_d + 8 G_d) (pass-major: pass u = tile u of every group of the domain,
// decode_dom); larger tickets end a CTA's stage 2. A CTA's producer thread
// claims tickets from its home domain's counter, one unit ahead of the unit it
// streams, and publishes them in order through the unit queue. A list's FC1
// tickets precede its FC2 tickets and a CTA claims from one list (its first
// ticket from its entry home's FC1 list), so a CTA's units are its FC1 units,
// then its FC2 units, and a CTA that waits on FC1 publications (staging an FC2
// B operand) has drained all of its own FC1 units first.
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
// FC1 tickets of a domain's list by claim position k (group_at): the first
// kDomainLead positions (its entry-home CTAs' first tickets, single tiles:
// their early pages) and the last kLateSingleWaves `lead` positions (the
// last FC1 claim waves, single tiles: the FC1 -> FC2 transition keeps its
// one-tile granularity; two waves of eight-page tiles stream about as long
// as one sixteen-page pair) take six tickets each, the positions between
// three tile pairs each (lead = ceil(R_d / 6), one claim wave of the R_d
// CTAs the domain is the home of after the re-homing): a pair stages each FC1
// B chunk once for two pages. kLateSingleWaves late waves: in calls of about
// one group per streaming CTA the pairs' sixteen-page granularity would
// otherwise reach the FC1 -> FC2 transition.
constexpr int kLateSingleWaves = 5;
struct Fc1Plan {
  int routed, lead, k1, k2, tickets;
  __device__ Fc1Plan(int groups, int routed_d) {
    routed = routed_d;
    lead = (routed_d + kFc1Units - 1) / kFc1Units;
    k1 = min(groups, kDomainLead);
    k2 = max(k1, groups - kLateSingleWaves * lead);
    tickets = groups * kFc1Units - (k2 - k1) * (kFc1Units / 2);
  }
};
// The FC2 pass from whose first claim on a routed CTA's pushers poll at the
// drained rate (kTail).
constexpr int kEarlyPushPass = kFc2Units - 1;
// ---- Locality-domain claiming ----
// Two ticket lists, one per locality domain: the FC1, then the FC2 units of
// the groups of the domain's experts (domain-major numbering, op_router.cuh).
// A CTA claims from its home domain's list only (routed_produce): each list's
// FC1 tickets precede its FC2 tickets, so a CTA's units are its FC1 units,
// then its FC2 units. The domain steers the claim order only: every unit is
// claimed exactly once whatever the SM table says.
__device__ __forceinline__ uint32_t *ld_counter(Args const &a, int c, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kLdCounter + 256 * c + 16 * parity);
}
// The domain of this CTA's SM (an SM of no domain, or no table: CTA parity),
// looked up once at entry (kCtaDomain).
__device__ __forceinline__ int cta_domain_lookup(Args const &a, int role) {
  if (a.sm_domain != nullptr) {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    int d;
    asm volatile("ld.global.nc.s8 %0,[%1];" : "=r"(d) : "l"(a.sm_domain + (s & 255u)));
    if (d >= 0)
      return d & 1;
  }
  return role & 1;
}
// Ticket t of a domain's FC1 or FC2 tickets (its groups are
// start .. start + groups - 1): FC1 tickets group-major by claim position
// (Fc1Plan), FC2 tickets pass-major with the last FC1 claim wave's groups held
// back in the first passes, the last pass widest first.
__device__ __forceinline__ Unit decode_dom(int t, bool fc1, int groups, int start,
                                           Fc1Plan const &plan) {
  int k, tile;
  bool paired = false;
  if (fc1) {
    int const s0 = plan.k1 * kFc1Units, s1 = s0 + (plan.k2 - plan.k1) * (kFc1Units / 2);
    static_assert(kDomainLead * kFc1Units >= kDomainRouted,
                  "the first wave covers every first ticket");
    if (t >= s0 && t < s1) {
      int const x = t - s0, q = x / (kFc1Units / 2);
      k = plan.k1 + q;
      tile = 2 * (x - q * (kFc1Units / 2));
      paired = true;
    } else {
      int const x = t < s0 ? t : t - s1, k0 = t < s0 ? 0 : plan.k2;
      int const q = x / kFc1Units;
      k = k0 + q;
      tile = x - q * kFc1Units;
    }
  } else {
    // The first `hold` passes hold back the groups of the last FC1 claim
    // wave (the last `late` positions: the domain CTAs' last FC1 tickets,
    // single tiles, still streaming when the FC2 tickets start): passes
    // 0 .. hold - 1 of the other groups, then those passes of these; from
    // pass `hold` on every pass runs in claim order. A last-wave tile is
    // claimed three pages before its claimer's unit ends (claim_page,
    // routed_produce) and streams eight more pages, so it publishes about
    // eleven page times after its claim. With fewer groups than the domain's
    // streaming CTAs (R_d, the CTAs it is the home of after the re-homing) a
    // pass is claimed in less than one claim wave: five passes are held. With
    // at least as many groups as CTAs four are held. A domain's FC1 -> FC2
    // transition is its own: with fewer held passes the late groups' first
    // FC2 units stall on their FC1 tiles.
    int const hold = groups < plan.routed ? 5 : 4;
    static_assert(5 < kFc2Units - 1);
    int const late = min(groups, plan.lead), early = groups - late;
    if (t < hold * early) {
      tile = t / early;
      k = t - tile * early;
    } else if (t < hold * groups) {
      int const y = t - hold * early;
      tile = y / late;
      k = early + y - tile * late;
    } else {
      tile = t / groups;
      k = t - tile * groups;
    }
  }
  // The last FC2 pass claims the domain's groups widest first
  // (kLastPassOrder, the domain's from `start`): the call's final drains are the
  // narrow groups' (fewest records, fewest tokens waiting on them).
  int g;
  if (!fc1 && tile == kFc2Units - 1) {
    wait_bar(bar(kBarLastPassOrder), 0);
    g = smem_at<uint16_t>(kLastPassOrder)[start + k];
  } else {
    g = group_at(k, start);
  }
  return {(int(fc1) << 30) | (int(paired) << 29) | (g << 16) | (tile << 8) | group_n(g)};
}
__device__ __forceinline__ uint32_t *push_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kPushCounter + 16 * parity);
}
__device__ __forceinline__ uint32_t *receive_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kReceiveCounter + 16 * parity);
}
__device__ __forceinline__ uint32_t *staged_counter(Args const &a, uint32_t parity) {
  return reinterpret_cast<uint32_t *>(arena(a) + kStagedCounter + 16 * parity);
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
// Publication flag of FC1 tile `tile` of group g (one line per group).
__device__ __forceinline__ uint32_t *mid_flag(Args const &a, int g, int tile) {
  return reinterpret_cast<uint32_t *>(arena(a) + kMidFlags + size_t(g) * kMidFlagLine +
                                      size_t(tile) * 16);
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
// still lands first; request_fc1_hi). Each value copy is issued before its
// barrier's expect-tx arrival (a transfer that completes first leaves the
// transaction count transiently negative, and the phase cannot complete
// before the arrival); the scale panel's copy after RAW's.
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
// Request page p of FC1 unit (expert, tile) into a free ring slot `slot`.
__device__ __forceinline__ void request_fc1_page(KernelArgs const &k, int expert, int tile, int p,
                                                 int slot) {
  request_fc1_lo(k, expert, tile, p, slot);
  request_fc1_hi(k, expert, tile, p, slot);
}
// Head-time L2 prefetch of every expert's FC1 weight scales (all six tiles), by
// the CTAs without routed work (the shared CTAs' consumer warp 7 after its
// shared-weight prefetch, the idle CTAs' warp 0, on the pack-only CTAs after
// their pack): an expert's FC1 scales are one contiguous 288 KiB range, which
// the stream otherwise reads as 128 scattered 48-byte row pieces per page.
// Tile-major: piece q = 2 t + h of an expert is tile t's 64 gate (h = 0) or up
// (h = 1) rows (24 KiB contiguous), every expert's piece q before any piece
// q + 1, so a tile's whole scales (every FC1 page reads both its gate and its
// up rows) land after 2 (t + 1) / 12 of the burst rather than after the up
// half's pieces, which a gate-then-up order requests in the burst's second
// half: the first claim wave's units (tiles 0-5 of the first groups) find their
// scales in L2 earlier. Issuer c of `issuers` takes pieces c + issuers i. HBM
// is otherwise idle between the router weights and the first weight pages.
// Released once the router weights have landed in calls of more than
// kEntryReleaseTokens tokens (the router's latency-critical HBM loads are not
// delayed: kRouterLanded, as the shared-weight prefetch), at entry in smaller
// calls (layout.hpp).
// Plain prefetches: no eviction-priority policy (the stream's evict-first hits
// demote the lines).
constexpr int kHeadScalePieces = 2 * kFc1Units;
constexpr int kFc1ScaleExpertBytes = 2 * I * (H / 16);
constexpr int kHeadScalePieceBytes = kFc1ScaleExpertBytes / kHeadScalePieces;
static_assert(kHeadScalePieceBytes * kHeadScalePieces == kFc1ScaleExpertBytes &&
              kHeadScalePieceBytes % 16 == 0 && kHeadScalePieceBytes == 64 * (H / 16));
// Head-time L2 warm-up of the head's polled hand-off lines: this rank's
// router partial records (every split of the chunks it routes, 8 KiB per
// split and chunk), this call's route records and the packed-input flag lines.
// They are written once per call and polled by the route selection, the route
// adoption and the input confirmation on the head's critical path; written a
// whole call earlier, they have usually left L2, so each poll before their
// writer's store would take a DRAM round trip, and the poll in flight when the
// data lands returns late. Plain L2 prefetches (at most about 0.9 MB), issued
// at entry by the shared CTAs and the idle CTAs beyond kMinRouted (no stage-1
// role; prefetch_first_tiles below): scheduling only.
__device__ inline void warm_head_lines(Args const &a, int c, int issuers, int lane,
                                       uint32_t generation) {
  int const chunks = router_chunks(a), first = group_begin(a, own_group(a));
  constexpr int kPiece = 8192;
  static_assert(kChunk * E * 8 == kPiece && 16 * kMaxTokens == kPiece &&
                (kLine * kMaxTokens) % kPiece == 0);
  int const records = kRouterSplits * chunks,
            total = records + 1 + int(kLine * kMaxTokens / kPiece) + 1;
#pragma unroll 1
  for (int x = c + issuers * lane; x < total; x += issuers * 32) {
    uint8_t const *p;
    uint32_t bytes = kPiece;
    if (x < records) {
      int const split = x / chunks, ch = x - split * chunks;
      p = reinterpret_cast<uint8_t const *>(
          router_records(a) +
          (size_t(split) * kMaxTokens + first + router_chunk(a, ch) * kChunk) * E);
    } else if (x == records) {
      p = route_record(a, a.rank, generation & 1u, 0);
    } else if (x < total - 1) {
      p = arena(a) + kInputLines + size_t(x - records - 1) * kPiece;
    } else {
      p = arena(a) + kPackedFlags;
      bytes = 2 * kLine;
    }
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(p), "r"(bytes) : "memory");
  }
}
// `first` runs on the issuing warp once the router weights have landed (at
// once in calls of at most kEntryReleaseTokens tokens), before the scale
// pieces (a shared CTA's own expert weights: its expert starts as soon as its
// token part is packed).
// The warm-up of the polled hand-off lines goes to the issuers free at entry
// only (c >= kWarmSkip: the idle CTAs beyond the stage-1 roles and the shared
// CTAs): the first kWarmSkip issuers are the pack-only CTAs, which reach this
// after their input pack, too late for the route selection's polls of the
// router partial records.
constexpr int kWarmSkip = kMinRouted - kStreamCtas;
template <class First>
__device__ inline void prefetch_first_tiles(KernelArgs const &k, int c, int issuers, int lane,
                                            uint32_t generation, First const &first) {
  if (c >= kWarmSkip)
    warm_head_lines(k.a, c - kWarmSkip, issuers - kWarmSkip, lane, generation);
  if (lane == 0 && k.a.tokens > kEntryReleaseTokens) {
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
  first();
  // Within each piece q the domains' experts alternate in ascending order (0,
  // 64, 1, 65, ...): each domain's claim order starts at its lowest experts
  // (region-1 numbering), whose scales so land first.
#pragma unroll 1
  for (int x = c + issuers * lane; x < E * kHeadScalePieces; x += issuers * 32) {
    // Piece q of expert e: tile q / 2's gate (q even) or up (q odd) rows.
    int const q = x / E, r = x - q * E, t = q >> 1, h = q & 1;
    int const e = (r & 1) * (E / 2) + (r >> 1);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
                     k.a.routed_fc1_sf + size_t(e) * kFc1ScaleExpertBytes +
                     size_t(h * I + 64 * t) * (H / 16)),
                 "r"(kHeadScalePieceBytes)
                 : "memory");
  }
  // Then one line at every expert's FC2 values (1.125 MiB apart) and at every
  // eighth expert's FC2 scales (1.125 MiB apart): the head touches every page
  // of the FC2 weights, whose address translations the FC2 passes otherwise
  // take cold mid-stream (the FC1 tensors are touched above and by the tile-0
  // page prefetch). 128 bytes each, plain prefetches.
  constexpr int kFc2ValueExpertBytes = H * (I / 2), kFc2ScaleExpertBytes = H * (I / 16);
#pragma unroll 1
  for (int x = c + issuers * lane; x < E + E / 8; x += issuers * 32)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],128;" ::"l"(
                     x < E ? k.a.routed_fc2 + size_t(x) * kFc2ValueExpertBytes
                           : k.a.routed_fc2_sf + size_t(8 * (x - E)) * kFc2ScaleExpertBytes)
                 : "memory");
}
// K value pages 0 .. kPackTile0Pages - 1 of every expert's FC1 tile 0 (the
// scales are in the shared and idle CTAs' prefetch above), prefetched by the
// kPackCtas pack CTAs' consumer warp 5 before their input pack's first round
// (its row copies already requested), once its first row has landed (below):
// in parallel with the shared and idle CTAs' pieces, so the head-time
// prefetch carries more bytes ahead of the route exchange. Pack CTA p takes
// the prefetches x = p + kPackCtas i (one per lane and round), all experts'
// page 0 first. Plain prefetches, like prefetch_first_tiles.
constexpr int kPackTile0Pages = 2;
static_assert(kPackTile0Pages <= kFc1UnitPages);
// Paced by this CTA's own first input row (if it packs one), not by the router
// CTAs' landed flag: the rows are requested after the router weights (which the
// router CTAs' entries request first), so they usually land after them, and the
// pack's first round waits for that row anyway (no cross-CTA flag round trip
// ahead of the pack). A pack CTA without items (a group of fewer tokens than
// pack CTAs) loads no row: it polls the landed flag.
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
  // Page 0 of every expert first, the experts in the scale prefetch's order
  // (domains alternating, ascending): every copy engine's first requests are
  // both domains' first-claimed experts.
#pragma unroll 1
  for (int x = p + kPackCtas * lane; x < E * kPackTile0Pages; x += kPackCtas * 32) {
    int const q = x / E, r = x - q * E;
    int const e = (r & 1) * (E / 2) + (r >> 1);
    asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                     &k.maps.map[RoutedFc1Value]),
                 "r"(0), "r"(0), "r"(q * 3), "r"(2 * e), "r"(0)
                 : "memory");
  }
}
// Early page p of the CTA's first unit (an early first unit: FC1 tile `tile`
// of a prefix group, the first split of cold own expert `expert`), requested
// before the groups are complete.
__device__ inline void request_early_page(KernelArgs const &k, int expert, int tile, int p) {
  request_fc1_page(k, expert, tile, p, p);
}
// The CTA's first unit when it is an early first unit (first ticket t0 <
// 6 prefix_n of its home domain d), before the group tables exist: the
// single FC1 tile t0 % 6 of claim position t0 / 6, which is region-1 group
// (d ? n_cold0 : 0) + t0 / 6 of cold own expert cold_expert(d, t0 / 6) (both
// final at kBarGroupsOwn: own_tables), whose MMA width is the bucket of its
// first split's size: min(count, 32) of the expert's routes (decode_dom gives
// the same code once the tables exist; stage_first_unit derives the same
// list from the token masks). Read by the producer thread once every route
// record is adopted; its reads of the masks are ordered before the
// async-proxy writes that later reuse their region (FC2 B operands).
__device__ inline Unit early_unit(Args const &a, int d, int t0) {
  int const r = t0 / kFc1Units, e = cold_expert(d, r), words = (a.tokens + 63) / 64;
  int const g = (d ? domain_cold(0) : 0) + r;
  auto masks = smem_at<unsigned long long>(kExpertMask);
  int count = 0;
#pragma unroll 1
  for (int w = 0; w < words; ++w)
    count += __popcll(masks[E * w + e]);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  return {(1 << 30) | (g << 16) | ((t0 - r * kFc1Units) << 8) |
          width_bucket(min(count, kMaxWidth))};
}

// The FC2 B operand of the CTA's FC2 unit ordinal s (buffer b = s & 1, last
// used by unit s - 2) of group g: the group's FC1 outputs (already in the
// column layout) and their three cp-format scale panels, by bulk copy, once
// the group's six FC1 tiles are published (acquired by the caller); the MMA
// issuer moves the panels to tensor memory.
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
// (token t, FC2 unit u) unit-major, m = u T + t, claimed in order from the
// call's push counter (op_combine.cuh op_push_global): the segments complete
// pass by pass (FC2 tickets are pass-major) while the later passes stream.
// u = m / T by a multiply-high with the call's reciprocal (index_magic):
// every push decodes its index on its critical path.
__device__ __forceinline__ uint32_t index_magic(int d) { return 0xffffffffu / uint32_t(d) + 1u; }
// floor(m / d) for 0 <= m < 2^20 and 2 <= d <= 2^11 (magic = ceil(2^32 / d)):
// the product's error m (magic - 2^32 / d) / 2^32 < 2^-12 stays below the
// distance 1 / d of a non-integer m / d to the next integer.
__device__ __forceinline__ int index_div(int m, uint32_t magic) {
  return int(__umulhi(uint32_t(m), magic));
}
__device__ __forceinline__ int push_segment(Args const &a, int m, uint32_t magic) {
  int const u = index_div(m, magic);
  return (m - u * a.tokens) * kFc2Units + u;
}
// ---- TMA producer: one thread claims the units and streams every page ----
// Each locality domain d has one ticket list, [FC1 tickets 0 .. P_d - 1]
// [FC2 tickets P_d .. P_d + 8 G_d - 1] (P_d = its Fc1Plan's FC1 tickets): a
// claim past the FC1 tickets is already an FC2 ticket (one atomic at the
// FC1 -> FC2 switch, not a second dependent one).
// The first ticket of a routed CTA is its index among its entry-home domain's
// CTAs (first_ticket, op_router.cuh build_groups: no claim on the critical
// path); the domain's counter hands out the tickets after the first
// min(P_d, kDomainRouted). A CTA claims only from its home domain's list:
// every FC1 ticket of the list precedes its FC2 tickets, so a CTA's units are
// its FC1 units, then its FC2 units; each domain is the home of at least one
// CTA while it has groups (the re-homing below), which drain its FC1 tickets
// themselves (FC1 units never wait) and then its FC2 tickets (an FC2 unit
// waits only on its own domain's FC1 tiles); the CTAs of the domain that
// finishes first move on to the combine instead of queueing behind the other
// die's last units. Scheduling only: every ticket of every list is claimed
// exactly once.
__device__ inline void routed_produce(KernelArgs const &k, int role, bool router_job,
                                      uint32_t generation) {
  uint32_t const parity = generation & 1u;
  int const home0 = cta_home(), t0 = first_ticket();
  int groups = 0, dg0 = 0, dg1 = 0, home = home0;
  Fc1Plan plan0(0, kDomainRouted), plan1(0, kDomainRouted);
  // The group tables (kBarGroups): awaited before any ticket is decoded or
  // claimed (an early first unit's pages, one per ring slot, are requested
  // before them).
  // Work-proportional homes: for the claims (a first ticket stays in its entry
  // home's FC1 list), domain d is the home of round(2 kDomainRouted G_d / G)
  // CTAs (at least one while it has groups): the domain with more home CTAs
  // than that hands its highest home indices (first tickets) to the other
  // domain, so each die's HBM serves streams in proportion to its domain's
  // groups. Every CTA computes the same targets from the same group counts;
  // each domain with groups keeps a home CTA (its list is drained by its home
  // CTAs). Each domain's FC1 plan and FC2 hold rule count the CTAs it is the
  // home of after the re-homing (R_d).
  auto tables = [&]() {
    wait_bar(bar(kBarGroups), 0);
    groups = group_total();
    dg0 = domain_groups0();
    dg1 = groups - dg0;
    constexpr int kTotal = 2 * kDomainRouted;
    int target0 = groups > 0 ? (2 * kTotal * dg0 + groups) / (2 * groups) : kDomainRouted;
    if (dg0 > 0 && dg1 > 0)
      target0 = min(max(target0, 1), kTotal - 1);
    plan0 = Fc1Plan(dg0, target0);
    plan1 = Fc1Plan(dg1, kTotal - target0);
    home = t0 >= (home0 == 0 ? target0 : kTotal - target0) ? 1 - home0 : home0;
  };
  auto ctr = [&](int d) { return ld_counter(k.a, d, parity); };
  // The first min(P_d, kDomainRouted) tickets of domain d's list are its
  // entry-home CTAs' first tickets: its counter counts the tickets after them.
  auto base = [&](int d) {
    return uint32_t(min(d ? plan1.tickets : plan0.tickets, kDomainRouted));
  };
  // Ticket t of domain d's list; past the list: the end of this CTA's stream.
  auto resolve = [&](int d, uint32_t t) -> Unit {
    int const fc1 = d ? plan1.tickets : plan0.tickets, dg = d ? dg1 : dg0;
    if (int(t) < fc1)
      return decode_dom(int(t), true, dg, d ? dg0 : 0, d ? plan1 : plan0);
    if (int(t) - fc1 < dg * kFc2Units)
      return decode_dom(int(t) - fc1, false, dg, d ? dg0 : 0, d ? plan1 : plan0);
    return {int(0x80000000u)};
  };
  if (router_job)
    wait_bar(bar(kBarRouterRetired), 0);
  // The producer starts at the route adoption, while the epilogue warps still
  // build the group tables and place the routes (kBarGroups): an early first
  // unit (pages 0 .. kEarlyPages - 1 requested early) is published at once
  // from the token masks (early_unit), so its scales are formatted and its
  // first MMAs issued meanwhile. Any other first unit awaits the groups
  // first: ticket t0 of the entry home's FC1 list; past that list, the CTA
  // claims from its (work) home's.
  int const early = early_first_unit() ? kEarlyPages : 0;
  static_assert(
      kEarlyPages == 2 && kRingSlots == 3,
      "the early unit's first own request is page 2 into the free slot 2 (claim_page follows it)");
  Unit u;
  if (early) {
    u = early_unit(k.a, home0, t0);
  } else {
    tables();
    if (t0 < (home0 ? plan1.tickets : plan0.tickets))
      u = decode_dom(t0, true, home0 ? dg1 : dg0, home0 ? dg0 : 0, home0 ? plan1 : plan0);
    else
      u = resolve(home, base(home) + atomicAdd(ctr(home), 1u));
  }
  queue_push(0, u.code);
  // The stager queue: this CTA's FC1 units (they precede its FC2 units),
  // then the end marker.
  int stager_k = 0;
  bool stager_done = !(u.valid() && u.fc1());
  stager_push(stager_k++, stager_done ? int(0x80000000u) : u.code);
  // The first pages of an early first unit were requested early.
  // A pack CTA's ring slots 0-1 hold its input rows until its pack is done:
  // its early pages (requested after the pack) or this wait order every
  // request into them after the pack's last reads.
  if (early == 0 && role >= kPackBase && role < kPackBase + kPackCtas)
    wait_bar(bar(kBarPacked), 0);
  // The FC2 unit ordinal of the next FC2 unit published (the formatter's and
  // the issuer's FC2 B buffer numbering, in queue order).
  int fc2_s = u.valid() && !u.fc1() ? 1 : 0;
  int page = 0;
  for (int i = 0; u.valid(); ++i) {
    // The next unit is claimed with this unit's second-to-last page request
    // (the stager learns an FC1 unit a page earlier) and published in the
    // unit queue with its last page request: late, to keep the CTAs balanced
    // at the end of the stage, yet ahead of the MMAs (which trail the
    // requests by the ring) enough to stage its B operand while this unit's
    // last pages stream. The claim's round trip overlaps that page's slot
    // wait and request: its ticket is first read once the page is requested.
    // An FC1 unit (eight pages, a tile pair sixteen) claims its successor
    // with its third-to-last page request, a page earlier than an FC2 unit
    // (three pages): the FC1 B stager learns the next unit while the current
    // one still has three pages to request, so the next unit's first chunks
    // can be loaded and staged before its first page is issued. A list's FC1
    // tickets all precede its FC2 tickets, so this early claim never reserves
    // a unit at the stream's end.
    int const pages = u.pages(), claim_page = u.fc1() ? pages - 3 : pages - 2;
    Unit next{0};
    // An FC2 successor's six FC1 publication flags, requested once it is
    // decoded and read with its publication (relaxed; the round trip overlaps
    // the page requests in between).
    uint32_t next_flags[kFc1Units];
    int const expert = group_expert(u.group()), tile = u.tile();
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      uint32_t claimed = 0;
      // An early first unit's producer awaits the groups before its claim
      // (page 5 of the unit's eight): its own page requests before it (page
      // 2 into the free slot 2 at the route adoption, pages 3 and 4 into the
      // slots its early pages leave) need no table.
      if (early && i == 0 && p == claim_page)
        tables();
      if (p == claim_page)
        claimed = base(home) + atomicAdd(ctr(home), 1u);
      if (page >= early) {
        uint8_t *const dst = ring_page(slot);
        uint32_t const raw = bar(kBarRaw + slot * 8), loaded = bar(kBarLoaded + slot * 8);
        if (u.fc1()) {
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
          // 256 output rows over K384 as 128 row pairs (two 192-byte rows are
          // three whole 128-byte lines), one load of the page's sixteen
          // eight-pair groups (each three SW128 atoms, one per line), and the
          // raw 256 x 24-byte scale panel.
          // The scale panel first: requested behind the 48 KiB of values it
          // would land with their last lines (the formatters' native scales
          // on the page's MMA path); requested first, it lands while the
          // values still stream.
          int const row = expert * H + tile * kFc2Rows + p * 256;
          expect_bytes(raw, kPageScales);
          bulk_load_ef(dst + kPageValues, k.a.routed_fc2_sf + size_t(row) * (I / 16), kPageScales,
                       raw);
          tensor_load4_ef(dst, &k.maps.map[RoutedFc2Full], 0, 0, 0, row / 16, loaded);
          expect_bytes(loaded, kPageValues);
        }
      }
      if (p == claim_page) {
        next = resolve(home, claimed);
        if (next.valid() && !next.fc1())
#pragma unroll
          for (int t = 0; t < kFc1Units; ++t)
            asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];"
                         : "=r"(next_flags[t])
                         : "l"(mid_flag(k.a, next.group(), t))
                         : "memory");
        // From the call's last FC2 pass on (or past the end of the stream),
        // this CTA's pushers poll at the drained rate (kTail, op_combine.cuh
        // push_fast): the backlog of the earlier passes leaves while the last
        // pass streams.
        if (!next.valid() || (!next.fc1() && next.tile() >= kEarlyPushPass))
          *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
        if (!stager_done) {
          stager_done = !(next.valid() && next.fc1());
          stager_push(stager_k++, stager_done ? int(0x80000000u) : next.code);
        }
      }
      if (p == pages - 1) {
        // An FC2 successor whose group's FC1 tiles are all published already
        // (every FC2 unit past the FC1 -> FC2 transition): its B operand is
        // requested now, a unit ahead of the formatter reaching it, into the
        // buffer its unit s - 2 has left (that unit's last page was the slot
        // this page request waited for). Otherwise formatter warp 0 stages
        // it as it reaches the unit (and polls the flags).
        if (next.valid() && !next.fc1()) {
          bool published = true;
#pragma unroll
          for (int t = 0; t < kFc1Units; ++t)
            published = published && int32_t(next_flags[t] - generation) >= 0;
          if (published) {
            asm volatile("fence.acquire.gpu;" ::: "memory");
            issue_fc2_operand(k.a, next.group(), next.width(), fc2_s);
            next.code |= 1 << 12;
          }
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
// the TMA producer staged it when it published the unit (its group's FC1
// tiles were all published by then: Unit::prestaged): once the group's six
// FC1 tiles are published (lanes 0-5 acquire one flag each). Staged by
// formatter warp 0 as it reaches the unit in the queue, so the epilogue warps
// never poll FC1 flags: they only drain. The formatter waits on FC1 flags only
// for an FC2 unit, after it has formatted every page of the CTA's FC1 units
// (queue order), so no FC1 drain of this or any CTA waits on it; the producer
// never waits on a flag. Buffer 1 (the FC1 B stager's scale staging slots
// until then) is first written for the second FC2 unit, at the earliest when
// the producer requests the first FC2 unit's last page, i.e. after the MMAs
// of the CTA's last FC1 page (the ring slot it reuses) have completed, after
// every FC1 chunk has been staged and its staging slot read.
__device__ inline void format_stage_fc2(Args const &a, Unit const &u, int s, uint32_t generation) {
  int const lane = threadIdx.x & 31, g = u.group();
  if (lane < kFc1Units)
    wait_flag(mid_flag(a, g, lane), generation);
  __syncwarp();
  if (lane == 0)
    issue_fc2_operand(a, g, u.width(), s);
  __syncwarp();
}
__device__ inline void routed_format(Args const &a, uint32_t tmem, int piece, uint32_t generation) {
  int const lane = threadIdx.x & 31;
  int page = 0, s = 0;
  for (int i = 0;; ++i) {
    Unit const u = queue_read(i);
    if (!u.valid())
      break;
    bool const fc1 = u.fc1();
    if (!fc1) {
      if (piece == 0 && !u.prestaged())
        format_stage_fc2(a, u, s, generation);
      ++s;
    }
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
  }
}

// ---- Per-unit bookkeeping shared by the MMA issuer and the epilogue ----
// Width N of a unit = its group's bucket. FC1 B chunks: an N8 FC1 unit takes
// two (its K halves, four pages each), an N16 FC1 unit four (K quarters, two
// pages each), an N32 FC1 unit eight (K eighths, one page each); chunk c of
// the CTA's sequence is in B buffer c % kFc1Buffers (phase (c / kFc1Buffers)
// & 1). Accumulators: a unit takes buffer nb (alternating), a wide (N32) FC2
// unit both buffers as one (base column 0), after which the alternation
// restarts at 0. Both sides advance the same counters per unit, so their
// barrier phases agree.
// FC2 accumulator regions: a CTA's FC2 units follow all of its FC1 units, so
// from its first FC2 unit on the FC1 input-scale columns are dead and the two
// accumulator buffers widen to kFc2Region columns each (columns 0 .. 2
// kFc2Region - 1, below the FC2 input scales): an N8 or N16 FC2 unit (six N
// accumulators) takes one region, alternating as the FC1 units do, so its MMAs
// overlap the previous unit's drain; an N32 unit takes both.
constexpr int kFc2Region = 6 * kWideN;
static_assert(6 * kMaxWidth <= 2 * kFc2Region && 2 * kFc2Region <= kFc2Sfb &&
              kFc2Region % kMaxWidth == 0);
struct Acct {
  int nb = 0, uses[2] = {0, 0}, chunk = 0;
  bool fc2 = false;
  __device__ int width(Unit const &u) const { return u.width(); }
  __device__ bool wide_fc2(Unit const &u) const { return !u.fc1() && width(u) > kWideN; }
  __device__ int chunks(Unit const &u) const { return fc1_chunks(width(u)); }
  // The unit's first accumulator column.
  __device__ int base(Unit const &u) const {
    return u.fc1() ? nb * kAccBuffer : wide_fc2(u) ? 0 : nb * kFc2Region;
  }
  // The buffers the unit fills (its FULL commits, its drain's FREE arrivals).
  __device__ int mask(Unit const &u) const { return wide_fc2(u) ? 3 : 1 << nb; }
  // The buffers whose FREE the issuer awaits before the unit's MMAs: the CTA's
  // first FC2 unit awaits both (every earlier MMA has completed and been
  // drained: its region may overlap FC1 buffer 1 and the FC1 input-scale
  // columns, which no FC1 MMA reads any more).
  __device__ int wait_mask(Unit const &u) const { return !u.fc1() && !fc2 ? 3 : mask(u); }
  // After a unit: count the buffer uses, advance the alternation and chunks.
  __device__ void advance(Unit const &u) {
    int const m = mask(u);
    for (int b = 0; b < 2; ++b)
      uses[b] += (m >> b) & 1;
    if (u.fc1())
      chunk += chunks(u);
    else
      fc2 = true;
    nb = wide_fc2(u) ? 0 : nb ^ 1;
  }
};

// ---- MMA issuer: one elected thread of producer warp 1 ----
// Every accumulator covers its full K in increasing K64 order (a fixed
// per-column instruction sequence). An FC1 unit uses accumulator 0 of its
// buffer (N columns; a tile pair one per tile, N columns apart); FC2 page p,
// row tile r uses accumulator 2p+r (N columns each). FC1 B chunk c is waited
// for before its first page and released once its pages' MMAs retire. FC2 unit
// s uses B buffer s & 1.
// One page's MMAs from descriptor bases formed before the page's waits:
// a0 = the page's A descriptor (FC1 (issue_fc1_steps): panels 0-1, SBO 2 KiB,
// and a1 = panel 2, SBO 1 KiB; FC2: SW128, SBO 3 KiB, pair line k at 1 KiB k
// of each eight-row atom group), b0 = the page's B
// descriptor (FC1: the chunk's K-page rows; FC2: the B buffer's column
// descriptor), sfa = the slot's weight-scale bank, sfb = the K page's first
// input-scale column; every MMA adds an immediate to them (the encoded
// addresses never carry out of their 14-bit field: shared memory ends below
// 2^18 bytes).
// FC2: the page's two row tiles are independent accumulator chains: their
// MMAs alternate so consecutive MMAs never depend on each other (each
// accumulator still sees its K64 steps in increasing order). Row tile r holds
// the page's rows 2i + r (i = 0..127, accumulator lane i). Line l of row pair
// i (row i of the group atoms of line l): l = 0 the even row's K bytes 0..127;
// l = 1 its bytes 128..191, then the odd row's bytes 0..63; l = 2 the odd
// row's bytes 64..191. K64 step q (32 bytes) of tile 0: line q / 4 at 32 (q %
// 4); of tile 1: line 1 at 64 + 32 q (q < 2), else line 2 at 32 (q - 2).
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
      uint64_t const off = r == 0  ? uint64_t(64 * (q / 4) + 2 * (q % 4))
                           : q < 2 ? uint64_t(64 + 4 + 2 * q)
                                   : uint64_t(128 + 2 * (q - 2));
      mma_nvf4(acc + (2 * p + r) * n, a0 + off, bd, sfa + 4 * (6 * r + q), sfb + 2 * q, q != 0, n);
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
    int const b = s & 1, n = acct.width(u), mask = acct.mask(u), wait_mask = acct.wait_mask(u);
    // Pages per FC1 B chunk as a shift (N8: 4, N16: 2, N32: 1 K page; a
    // tile pair streams two pages per K page: page p is tile p % 2's K page
    // p / 2, its accumulator N columns after the first tile's).
    int const ps = fc1 && u.paired() ? 1 : 0;
    int const chunk_shift = (n == kChunk ? 2 : n == kWideN ? 1 : 0) + ps;
    int const chunk_mask = (1 << chunk_shift) - 1;
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if (((wait_mask >> x) & 1) && acct.uses[x] > 0)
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
    uint32_t const acc = tmem + kAcc + acct.base(u);
    for (int p = 0; p < u.pages(); ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      int const chunk = acct.chunk + (p >> chunk_shift), qb = chunk % kFc1Buffers;
      // The page's descriptor bases are formed before its waits, so a page
      // that lands while the issuer waits is issued at once. kp = the K page
      // (a tile pair's page p is tile p % 2's K page p / 2).
      int const kp = fc1 ? p >> ps : p;
      uint8_t const *values = ring_page(slot);
      uint32_t const sfa = tmem + kSfaBank + slot * 48;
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
        a0 = value_desc_sbo(values, 3 * 1024);
        b0 = column_desc_blocks(smem + kFc2Input + b * kFc2InputStride, kFc2Block);
        sfb = tmem + kFc2Sfb + kFc2SfbStride * b;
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
} // namespace mega_moe_b17_64_ld::kernels
