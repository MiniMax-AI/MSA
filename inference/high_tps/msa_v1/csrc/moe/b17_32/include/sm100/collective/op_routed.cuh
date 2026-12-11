#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b17_32::kernels {
// Dynamic stage-2 schedule. The call's work units are numbered by tickets:
// tickets [0, 6G) are FC1 units (fc1_ticket: tile 0 of every group
// interleaved with the other tiles, group-major), tickets [6G, 14G) FC2 units
// (the lead passes group-major, then unit-major: pass u = tile u of every
// group; decode_unit); a ticket past its kernel's units ends a CTA's stream.
// The FC1 kernel runs the FC1 tickets, the FC2 kernel the FC2 tickets, each
// from its own per-call counter (kWorkCounter, kWork2Counter): a CTA's
// producer thread claims tickets one unit ahead of the unit it streams and
// publishes them in order through the unit queue. Every FC2 B operand is
// staged after the FC1 kernel has completed.
// A unit as published in the queue: the producer decodes its ticket once
// (bit 31: past the end of the stream; bit 30: FC1; bits 16..28: group;
// bits 8..11: tile; bits 0..7: the group's width), so the readers unpack it
// with shifts instead of dividing the ticket and looking the width up.
struct Unit {
  int code;
  __device__ bool valid() const { return code >= 0; }
  __device__ bool fc1() const { return ((code >> 30) & 1) != 0; }
  __device__ int group() const { return (code >> 16) & 0x1fff; }
  __device__ int tile() const { return (code >> 8) & 0xf; }
  __device__ int width() const { return code & 0xff; }
  __device__ int pages() const { return fc1() ? kFc1UnitPages : kFc2UnitPages; }
};
static_assert(kMaxGroups <= 8192 && kFc2Units <= 16 && kMaxWidth < 256);
// Every unit of the FC1 kernel is an FC1 unit and every unit of the FC2 kernel
// an FC2 unit: kStage 1 (FC1) or 2 (FC2) lets a kernel's routed roles compile
// only their own stage's paths.
template <int kStage> __device__ __forceinline__ bool unit_fc1() {
  if constexpr (kStage == 1)
    return true;
  else
    return false;
}
// The FC2 pass from whose first claim on a routed CTA's pushers poll at the
// drained rate (kTail).
constexpr int kEarlyPushPass = kFc2Units - 1;
// Claim position k and tile of FC1 ticket t of a call of G groups. Below
// kTile0Every G the tickets come in triples 3q, 3q + 1, 3q + 2: tile 0 of
// group q (prefetched into L2 during stage 1, fc1_prefetch_tile0), tile 1 of
// group q, then the q-th unit of tiles 2-5 in group-major order; tiles 2-5
// continue group-major through every ticket from kTile0Every G on. The
// L2-resident tile-0 pages are consumed within the first claim rounds (a
// short L2 residency), interleaved with the units that keep the HBM stream
// busy.
// Below kTile0Every G the decoding does not depend on G.
constexpr int kTile0Every = 3;
static_assert(kClaimPrefixDivisor == kTile0Every);
__device__ __forceinline__ void fc1_ticket(int t, int groups, int &k, int &tile) {
  if (t < kTile0Every * groups) {
    int const q = t / kTile0Every, r = t - q * kTile0Every;
    if (r < 2) {
      k = q;
      tile = r;
      return;
    }
    t = q;
  } else {
    t -= 2 * groups;
  }
  k = t / (kFc1Units - 2);
  tile = 2 + t - k * (kFc1Units - 2);
}
// The first kLeadPasses FC2 passes are claimed group-major (a group's tiles
// 0..kLeadPasses-1 adjacent), the later ones unit-major.
constexpr int kLeadPasses = 3;
static_assert(kLeadPasses < kEarlyPushPass);
__device__ __forceinline__ Unit decode_unit(int ticket, int groups) {
  if (ticket >= groups * (kFc1Units + kFc2Units))
    return {int(0x80000000u)};
  bool const fc1 = ticket < groups * kFc1Units;
  // FC1 tickets as fc1_ticket; FC2 tickets after the lead passes are
  // unit-major (tile u of every group in claim order, then tile u + 1), so
  // the combine segments (token, FC2 unit u) complete pass by pass while the
  // later passes still stream. The position's group in the claim order
  // (group_at).
  int k, tile;
  if (fc1) {
    fc1_ticket(ticket, groups, k, tile);
  } else {
    int const x = ticket - groups * kFc1Units;
    if (x < kLeadPasses * groups) {
      k = x / kLeadPasses;
      tile = x - k * kLeadPasses;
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
  } else {
    g = group_at(k);
  }
  return {(int(fc1) << 30) | (g << 16) | (tile << 8) | group_n(g)};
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
// The stager queue: entry k = the CTA's k-th FC1 unit, then one end marker.
// Entry k is pushed when the unit is claimed; the stager has read entry
// k - 4 by then (it stages every chunk of the FC1 unit streaming now).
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

// The landing barrier of value panel j (0..2) of ring slot `slot`.
__device__ __forceinline__ uint32_t panel_bar(int slot, int j) {
  return j < kPanelBarriers ? bar(kBarPanel + slot * 16 + j * 8) : bar(kBarLoaded + slot * 8);
}
// The three K256 value panels of page p of FC1 unit (expert, tile) in one
// request (the RoutedFc1Value box): the slot holds the page's eight-row atoms
// atom-major, gate then up, each atom's three K256 panels 1 KiB apart (an
// atom 3 KiB, as the FC1 B operand's), and the request walks every eight-row
// atom's three panels together, so a weight row's 384 bytes are requested
// eight lines apart (one request per panel would request them 128 lines
// apart, opening every row's DRAM page up to three times). The page lands on
// PANEL 0; PANEL 1 and LOADED complete on their arrivals alone.
constexpr int kFc1PanelBytes = kPageValues / 3;
static_assert(kFc1PanelBytes == 16384);
__device__ __forceinline__ void request_fc1_panels(KernelArgs const &k, uint8_t *dst, int expert,
                                                   int tile, int p, int slot) {
  uint32_t const first = panel_bar(slot, 0);
  expect_bytes(first, kPageValues);
  arrive_bar(panel_bar(slot, 1));
  arrive_bar(panel_bar(slot, 2));
  tensor_load5(dst, &k.maps.map[RoutedFc1Value], 0, 0, p * 3, 2 * expert, tile * 8, first);
}
// A ring page in two requests: its raw scale panel (RAW) and its values
// (LOADED). The stream requests a page's scale panel one page ahead of its
// values (routed_produce).
template <int kStage>
__device__ __forceinline__ void request_page_scales(KernelArgs const &k, Unit const &v, int p,
                                                    int slot) {
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8);
  int const expert = group_expert(v.group()), tile = v.tile();
  expect_bytes(raw, kPageScales);
  if (unit_fc1<kStage>()) {
    tensor_load4_ef(dst + kPageValues, &k.maps.map[RoutedFc1Scale], p * 48, 0, 2 * expert, tile * 8,
                    raw);
  } else {
    // The raw 256 x 24-byte scale panel of 256 output rows.
    int const row = expert * H + tile * kFc2Rows + p * 256;
    bulk_load_ef(dst + kPageValues, k.a.routed_fc2_sf + size_t(row) * (I / 16), kPageScales, raw);
  }
}
template <int kStage>
__device__ __forceinline__ void request_page_values(KernelArgs const &k, Unit const &v, int p,
                                                    int slot) {
  uint8_t *const dst = ring_page(slot);
  int const expert = group_expert(v.group()), tile = v.tile();
  if (unit_fc1<kStage>()) {
    request_fc1_panels(k, dst, expert, tile, p, slot);
  } else {
    // 256 output rows over K384: the SW128 K256 panel (PANEL 0) and the SW64
    // K128 panel (LOADED); PANEL 1 completes on its arrival alone.
    int const row = expert * H + tile * kFc2Rows + p * 256;
    uint32_t const first = panel_bar(slot, 0), loaded = bar(kBarLoaded + slot * 8);
    expect_bytes(first, kFc2PagePanel);
    expect_bytes(loaded, kPageValues - kFc2PagePanel);
    arrive_bar(panel_bar(slot, 1));
    tensor_load2(dst, &k.maps.map[RoutedFc2Full], 0, row, first);
    tensor_load2(dst + kFc2PagePanel, &k.maps.map[RoutedFc2K128], 128, row, loaded);
  }
}
// FC2 kernel: page 0 of the CTA's second unit, whose K256 panel is staged
// into kFc2Extra before the wait: only its K128 panel (LOADED) is requested;
// PANEL 0 and PANEL 1 complete on their arrivals alone.
__device__ __forceinline__ void request_fc2_k128(KernelArgs const &k, Unit const &v, int slot) {
  uint8_t *const dst = ring_page(slot);
  int const row = group_expert(v.group()) * H + v.tile() * kFc2Rows;
  uint32_t const loaded = bar(kBarLoaded + slot * 8);
  expect_bytes(loaded, kPageValues - kFc2PagePanel);
  arrive_bar(panel_bar(slot, 0));
  arrive_bar(panel_bar(slot, 1));
  tensor_load2(dst + kFc2PagePanel, &k.maps.map[RoutedFc2K128], 128, row, loaded);
}
// L2 prefetch of page p of FC1 unit (expert, tile): its values and scales.
__device__ __forceinline__ void prefetch_fc1_page(KernelArgs const &k, int expert, int tile,
                                                  int p) {
  asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(
                   &k.maps.map[RoutedFc1Value]),
               "r"(0), "r"(0), "r"(p * 3), "r"(2 * expert), "r"(tile * 8)
               : "memory");
  asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0,{%1,%2,%3,%4}];" ::"l"(
                   &k.maps.map[RoutedFc1Scale]),
               "r"(p * 48), "r"(0), "r"(2 * expert), "r"(tile * 8)
               : "memory");
}
// L2 prefetch of row block b (0..7) of FC1 unit (expert, tile): the same
// bytes as its eight pages, in contiguous runs: block b is sixteen whole
// weight rows (48 KiB) of the gate (b < 4) or up (b >= 4) half, and blocks 0
// and 4 also take that half's 64 rows of scales (24 KiB). A page reads 384
// bytes of each of 128 rows 3 KiB apart; the blocks read every row's 3 KiB
// at once.
__device__ __forceinline__ void prefetch_fc1_rows(KernelArgs const &k, int expert, int tile, int b) {
  int const half = b >> 2, row = 64 * tile + 16 * (b & 3);
  size_t const first = size_t(expert) * (2 * I) + size_t(half) * I + size_t(row);
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(k.a.routed_fc1 + first * (H / 2)),
               "r"(uint32_t(16 * (H / 2)))
               : "memory");
  if ((b & 3) == 0)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(k.a.routed_fc1_sf + first * (H / 16)),
                 "r"(uint32_t(64 * (H / 16)))
                 : "memory");
}
// Page 0 of every expert's tile 0 is requested at the call's entry, by the
// pack CTAs (pack CTA p: experts kPackExperts p ..), once kEntryBurstCycles
// after their entry: behind the router weights' requests (issued first by the
// router CTAs), well ahead of their landing, while the HBM is otherwise idle
// at the call's start (the router weights, token rows and input rows are
// small). The paced pages (routed_prefetch_first, fc1_prefetch_tile0) then
// follow the router weights' landing. Timing only.
constexpr int kPackExperts = E / kPackCtas;
constexpr long long kEntryBurstCycles = 600;
static_assert(kPackExperts * kPackCtas == E);
__device__ inline void prefetch_entry_burst(KernelArgs const &k, int pack, long long entry_clock) {
  while (clock64() - entry_clock < kEntryBurstCycles)
    ;
#pragma unroll 1
  for (int e = pack * kPackExperts; e < (pack + 1) * kPackExperts; ++e)
    prefetch_fc1_rows(k, e, 0, 0);
}
// Stage 1 leaves the HBM idle (the router, pack, route exchange and group
// construction are latency bound): every routed CTA prefetches FC1 tile 0 of
// expert `role` into L2 with the default eviction priority. Page 0 of every
// expert goes at the call's entry (prefetch_entry_burst); the producer warp 3
// of router CTA j (idle between its token-chunk stores and the selection or
// adoption) requests, from the router weights' landing (the shared CTAs'
// prefetch trigger, routed_prefetch_first) while its consumer warps run the
// router pass, the later pages of expert j, one per kPrefetchCycles (a pack
// CTA, one page per pack round during its input pack); the epilogue warp 3
// leader of FC1 kernel CTA `role` requests the later pages of expert `role`
// (tile 0, and tile 1: fc1_prefetch_order) before its wait, one per
// kFc1PrefetchCycles (staggered over the CTAs, in pieces small enough that
// no stage-1 hand-off queues behind a burst), from its start (the route
// kernel's CTA there has exited) until the route kernel has completed
// (fc1_prefetch_tile0). Tile 0 units take every third FC1 ticket below 3G
// (fc1_ticket): the prefetched lines of an active expert are read by the
// first claim rounds, whose evict_first loads demote them. Timing only: a
// page not yet prefetched is simply loaded from HBM.
constexpr long long kPrefetchCycles = 2500;
// The weight prefetch fills L2 with default-priority lines, so the stage-1
// hand-off lines of this call's arena are requested into L2 first (one line
// per lane, plain prefetches, before any of them is written or polled): the
// router partial lines router job `job` writes (one per routed token of this
// rank: split, token, the job's sixteen experts), and, spread over the router
// jobs, the call's route-record lines (this parity) and this group's
// packed-input flag lines. Their writes and polls then hit L2 instead of
// queueing behind the weight prefetch in HBM. Timing only.
__device__ __forceinline__ void prefetch_line(void const *p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory");
}
__device__ inline void warm_stage1_lines(Args const &a, int job, uint32_t generation) {
  int const lane = threadIdx.x & 31, own = own_group(a), first = group_begin(a, own);
  static_assert(kRouterPreload * kChunk == 32);
  if (lane < router_chunks(a) * kChunk) {
    int const t = first + router_chunk(a, lane / kChunk) * kChunk + lane % kChunk;
    prefetch_line(router_records(a) + (size_t(job % kRouterSplits) * kMaxTokens + t) * E +
                  (job / kRouterSplits) * 16);
  }
  int const t = job + kRouterJobs * lane;
  if (t < a.tokens)
    prefetch_line(route_record(a, a.rank, generation & 1u, t));
  if (t < group_end(a, own) - first)
    prefetch_line(input_flag(a, first + t));
}
// The CTA's next prefetch page (kPrefetchNext), claimed once: pages 1..7 of
// FC1 tile 0 of the CTA's expert (page 0 goes with the call-entry burst),
// then page 0 of its tile 1 if the groups are still not built (the pacing
// loops stop once the route kernel has completed): a stage 1 long enough to
// prefetch all of tile 0 would otherwise leave the HBM idle until the stream
// starts. Tile 1 units are the second of every ticket triple of the first
// claim rounds (fc1_ticket), so the page is read soon after the stream
// starts; one page per expert keeps the extra L2 residency small.
constexpr int kPrefetchPages = kFc1UnitPages + 1;
__device__ __forceinline__ int claim_prefetch_page() {
  return atomicAdd(smem_at<int>(kPrefetchNext), 1);
}
// Tile 0 goes as its eight contiguous row blocks (prefetch_fc1_rows), the
// further page (tile 1, page 0) as a page.
__device__ __forceinline__ void prefetch_claimed_page(KernelArgs const &k, int expert, int p) {
  if (p < kFc1UnitPages)
    prefetch_fc1_rows(k, expert, 0, p);
  else
    prefetch_fc1_page(k, expert, p / kFc1UnitPages, p % kFc1UnitPages);
}
// A pack CTA's own expert's paced pages during its input pack: one page per
// pack round (about the pacing period), claimed like the later ones.
__device__ inline void prefetch_pack_round(KernelArgs const &k, int role) {
  int const p = claim_prefetch_page();
  if (p < kPrefetchPages)
    prefetch_claimed_page(k, role, p);
}
__device__ inline void routed_prefetch_first(KernelArgs const &k, int role, uint32_t generation) {
  warm_stage1_lines(k.a, role - kRouterBase, generation);
  if ((threadIdx.x & 31) == 0) {
    // The wait ends at the latest with this CTA's first router pass (after
    // which its producers select or adopt routes): never on their path.
    int volatile *const passes = smem_at<int>(kRouterPassesDone);
    uint32_t const *const landed = flag(k.a, kRouterLanded, role % kRouterSplits);
    for (;;) {
      uint32_t value;
      asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(landed) : "memory");
      if (int32_t(value - generation) >= 0 || *passes > 0)
        break;
      __nanosleep(128);
    }
    // The paced pages of expert `role` start here (page 0 went at the call's
    // entry), while the consumer warps run the router pass, one page per
    // kPrefetchCycles (staggered over the CTAs), until the CTA's first
    // router pass is done or its router has retired (a rank of a split group
    // may route no chunk): the FC1 kernel's CTA then takes the remaining
    // pages over before its wait (fc1_prefetch_tile0). The producers' next
    // waits (selection, adoption) are on those same events.
    uint32_t const retired = bar(kBarRouterRetired);
    long long due = clock64() + (role & 7) * (kPrefetchCycles / 8);
#pragma unroll 1
    for (;;) {
      bool done = *passes > 0 || test_bar(retired, 0);
      while (!done && clock64() < due) {
        __nanosleep(128);
        done = *passes > 0 || test_bar(retired, 0);
      }
      if (done)
        break;
      int const p = claim_prefetch_page();
      if (p >= kPrefetchPages)
        break;
      prefetch_claimed_page(k, role, p);
      due += kPrefetchCycles;
    }
  }
  __syncwarp();
}
// FC1 kernel, before its pdl_wait: the epilogue warp 3 leader of routed CTA
// `role` (< E) requests pages of FC1 tiles 0 and 1 of expert `role` into L2,
// one per kFc1PrefetchCycles (staggered over the CTAs), from the CTA's start
// until thread 0's pdl_wait has returned (kWaited). The route kernel's CTAs
// exit once their own stage-1 roles end, so this kernel's CTAs are resident
// while the builder still builds the groups, and the call-invariant weight
// pages keep streaming into L2 meanwhile. Timing only.
// The list runs over tiles 0 and 1 of the expert (pages 0..15 of
// prefetch_claimed_page), in the order the pre-wait window serves best:
// tile 0's later pages 7..3 (the route kernel's paced requests climb from
// page 1 and end with the CTA's first router pass or input pack), then tile
// 1's pages 0..7 (tile 1 units are the second of every ticket triple of the
// first claim rounds: pages 0..2 are their first ring fill), then tile 0's
// pages 2 and 1 (requested again they are L2 hits). The period is shorter
// than the route kernel's (kPrefetchCycles): the window between this CTA's
// start and its wait is otherwise the call's last HBM-idle stretch before
// the stream.
constexpr int kFc1PrefetchList = 2 * kFc1UnitPages - 1;
constexpr long long kFc1PrefetchCycles = 2000;
__device__ __forceinline__ int fc1_prefetch_order(int i) {
  return i < 5 ? kFc1UnitPages - 1 - i : i < 5 + kFc1UnitPages ? i + (kFc1UnitPages - 5) : kFc1PrefetchList - i;
}
static_assert(kFc1PrefetchList == 15 && kFc1UnitPages == 8);
__device__ inline void fc1_prefetch_tile0(KernelArgs const &k, int role) {
  if ((threadIdx.x & 31) == 0) {
    int volatile *const waited = smem_at<int>(kWaited);
    long long due = clock64() + (role & 7) * (kFc1PrefetchCycles / 8);
#pragma unroll 1
    for (int i = 0; i < kFc1PrefetchList; ++i) {
      bool done = *waited != 0;
      while (!done && clock64() < due) {
        __nanosleep(128);
        done = *waited != 0;
      }
      if (done)
        break;
      prefetch_claimed_page(k, role, fc1_prefetch_order(i));
      due += kFc1PrefetchCycles;
    }
  }
  __syncwarp();
}

// The route kernel's idle CTAs (no stage-1 role) touch one line of every
// 64 KiB of the four routed weight tensors at the call's entry, so the
// address translations of the call's weight stream are walked while stage 1
// runs instead of in front of the stream's page requests. Timing only (plain
// L2 prefetches).
__device__ inline void touch_routed_weights(Args const &a, int index, int count,
                                            int per_cta = kThreads) {
  constexpr size_t kTouchStride = size_t(64) << 10;
  int const thread = index * per_cta + int(threadIdx.x) % per_cta, threads = count * per_cta;
  auto touch = [&](uint8_t const *base, size_t bytes) {
    int const lines = int((bytes + kTouchStride - 1) / kTouchStride);
#pragma unroll 1
    for (int i = thread; i < lines; i += threads)
      prefetch_line(base + size_t(i) * kTouchStride);
  };
  touch(a.routed_fc1, size_t(E) * (2 * I) * (H / 2));
  touch(a.routed_fc1_sf, size_t(E) * (2 * I) * (H / 16));
  touch(a.routed_fc2, size_t(E) * H * (I / 2));
  touch(a.routed_fc2_sf, size_t(E) * H * (I / 16));
}

// FC2 kernel, once this CTA's producer claims into the call's last FC2 pass
// (or past the end): the L2 prefetch of the residual row `role` of this
// rank's group (call input, read by the combine kernel's receives).
__device__ inline void prefetch_residual_row(Args const &a, int role) {
  int const own = own_group(a);
  if (role < group_end(a, own) - group_begin(a, own))
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(a.attention_residual + size_t(role) * H),
                 "r"(uint32_t(H * 2))
                 : "memory");
}

// Combine push index m of a call of T tokens enumerates the segments
// (token t, FC2 unit u) unit-major, m = u T + t: the pusher groups claim m in
// order from the call's push counter (op_push_global), so the claimed
// segments follow the FC2 passes (FC2 tickets are unit-major after the lead
// passes) and complete while the later passes stream.
__device__ __forceinline__ int push_segment(Args const &a, int m) {
  int const u = m / a.tokens;
  return (m - u * a.tokens) * kFc2Units + u;
}
// Predicated forms of the producer's side effects (en false: the
// instruction is fetched and skipped), for the FC1 producer's warm-up pass
// (routed_produce, live false).
__device__ __forceinline__ void arrive_bar_if(uint32_t p, bool en) {
  asm volatile(
      "{ .reg .pred en; setp.ne.b32 en,%1,0; @en mbarrier.arrive.release.cta.shared::cta.b64 _,[%0],1; }" ::"r"(
          p),
      "r"(int(en))
      : "memory");
}
__device__ __forceinline__ void expect_bytes_if(uint32_t barrier, uint32_t bytes, bool en) {
  asm volatile("{ .reg .pred en; setp.ne.b32 en,%2,0; @en mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 "
               "_,[%0],%1; }" ::"r"(barrier),
               "r"(bytes), "r"(int(en))
               : "memory");
}
__device__ __forceinline__ void wait_bar_if(uint32_t p, uint32_t phase, bool en) {
  asm volatile("{ .reg .pred done, en; setp.ne.b32 en,%2,0; @!en bra skip; again: "
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done,[%0],%1; @!done bra again; skip: }" ::"r"(p),
               "r"(phase), "r"(int(en))
               : "memory");
}
__device__ __forceinline__ void store_shared_if(int *p, int v, bool en) {
  asm volatile("{ .reg .pred en; setp.ne.b32 en,%2,0; @en st.volatile.shared.b32 [%0],%1; }" ::"r"(smem_address(p)),
               "r"(v), "r"(int(en))
               : "memory");
}
__device__ __forceinline__ uint32_t atomic_add_if(uint32_t *counter, bool en) {
  uint32_t old = 0u;
  asm volatile("{ .reg .pred en; setp.ne.b32 en,%2,0; @en atom.global.add.u32 %0,[%1],1; }"
               : "+r"(old)
               : "l"(counter), "r"(int(en))
               : "memory");
  return old;
}
__device__ __forceinline__ void tensor_load5_if(void *dst, CUtensorMap const *map, int c0, int c1, int c2, int c3,
                                                int c4, uint32_t barrier, bool en) {
  asm volatile("{ .reg .pred en; setp.ne.b32 en,%9,0; @en cp.async.bulk.tensor.5d.shared::cluster.global.tile."
               "mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8; }" ::"r"(
                   smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier), "l"(evict_first_policy()),
               "r"(int(en))
               : "memory");
}
__device__ __forceinline__ void tensor_load4_ef_if(void *dst, CUtensorMap const *map, int c0, int c1, int c2,
                                                   int c3, uint32_t barrier, bool en) {
  asm volatile("{ .reg .pred en; setp.ne.b32 en,%8,0; @en cp.async.bulk.tensor.4d.shared::cluster.global.tile."
               "mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3,%4,%5}],[%6],%7; }" ::"r"(
                   smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(barrier), "l"(evict_first_policy()), "r"(int(en))
               : "memory");
}
// The unit and stager queue pushes and the page requests with every side
// effect predicated on `en` (an FC2 unit's page requests take the plain
// forms: the FC2 kernel's producer runs no warm-up pass).
__device__ __forceinline__ void queue_push_if(int i, int code, bool en) {
  int const slot = i % kQueueDepth;
  if (i >= kQueueDepth)
    wait_bar_if(bar(kBarUnitEmpty + slot * 8), ((i / kQueueDepth) - 1) & 1, en);
  store_shared_if(smem_at<int>(kUnitQueue) + slot, code, en);
  arrive_bar_if(bar(kBarUnitFull + slot * 8), en);
}
__device__ __forceinline__ void stager_push_if(int k, int code, bool en) {
  int const slot = k % kQueueDepth;
  if (k >= kQueueDepth)
    wait_bar_if(bar(kBarStagerEmpty + slot * 8), ((k / kQueueDepth) - 1) & 1, en);
  store_shared_if(smem_at<int>(kStagerQueue) + slot, code, en);
  arrive_bar_if(bar(kBarStagerFull + slot * 8), en);
}
template <int kStage>
__device__ __forceinline__ void request_page_scales_if(KernelArgs const &k, Unit const &v, int p, int slot, bool en) {
  if (!unit_fc1<kStage>()) {
    request_page_scales<kStage>(k, v, p, slot);
    return;
  }
  uint8_t *const dst = ring_page(slot);
  uint32_t const raw = bar(kBarRaw + slot * 8);
  int const expert = group_expert(v.group()), tile = v.tile();
  expect_bytes_if(raw, kPageScales, en);
  tensor_load4_ef_if(dst + kPageValues, &k.maps.map[RoutedFc1Scale], p * 48, 0, 2 * expert, tile * 8, raw, en);
}
template <int kStage>
__device__ __forceinline__ void request_page_values_if(KernelArgs const &k, Unit const &v, int p, int slot, bool en) {
  if (!unit_fc1<kStage>()) {
    request_page_values<kStage>(k, v, p, slot);
    return;
  }
  uint8_t *const dst = ring_page(slot);
  int const expert = group_expert(v.group()), tile = v.tile();
  uint32_t const first = panel_bar(slot, 0);
  expect_bytes_if(first, kPageValues, en);
  arrive_bar_if(panel_bar(slot, 1), en);
  arrive_bar_if(panel_bar(slot, 2), en);
  tensor_load5_if(dst, &k.maps.map[RoutedFc1Value], 0, 0, p * 3, 2 * expert, tile * 8, first, en);
}
// ---- TMA producer: one thread claims the units and streams every page ----
// FC1 kernel (kFc2 false): the FC1 tickets only (a ticket past them ends the
// CTA's stream). FC2 kernel: the FC2 tickets, numbered after the FC1 tickets
// (decode_unit), from the FC2 counter. The first ticket of routed CTA `role`
// is its own (no claim on the critical path); later tickets come from the
// counter, offset by the number of routed CTAs.
// live false (FC1 kernel, before its wait): the warm-up pass. Two pages of a
// stand-in FC1 unit (ticket `role` of a 64-group call) run through the loop
// body with every side effect predicated off (no queue entry, barrier
// operation, claim or copy; the stand-in reads only the CTA's shared memory,
// whose tables are not imported yet), then return: one call site serves the
// warm-up and the stream, so the stream's first claims and page requests run
// on resident code instead of fetching it cold at the wait, on the path of
// every CTA's first chunk and pages.
constexpr int kWarmGroups = 64;
template <bool kFc2>
__device__ inline void routed_produce(KernelArgs const &k, int role, int routed, uint32_t generation,
                                      bool live = true) {
  uint32_t *const counter = kFc2 ? work2_counter(k.a, generation & 1u) : work_counter(k.a, generation & 1u);
  int const groups = live ? group_total() : kWarmGroups;
  int const first_ticket = kFc2 ? groups * kFc1Units : 0;
  auto decode = [&](int ticket) -> Unit {
    if (!kFc2 && ticket >= groups * kFc1Units)
      return {int(0x80000000u)};
    return decode_unit(ticket, groups);
  };
  Unit u = decode(first_ticket + role);
  queue_push_if(0, u.code, live);
  // The stager queue (FC1 kernel): this CTA's FC1 units, then the end marker.
  int stager_k = 0;
  bool stager_done = !(u.valid() && u.fc1());
  if (!kFc2)
    stager_push_if(stager_k++, stager_done ? int(0x80000000u) : u.code, live);
  // FC1: the rest of the first ring fill is requested once the loads of the
  // CTA's first two B chunks are issued (kBarBIssued; page 0 goes at once):
  // the stager's input reads (L2) then never queue behind the call's burst
  // of first-fill weight pages (which would hold every CTA's first chunk,
  // and so its first MMAs, until the whole burst has landed), and the burst
  // does not wait for the chunks' stores. (Chunk 0 needs only the queue
  // entry pushed above.)
  bool hold = !kFc2 && !stager_done;
  // FC2 kernel: once the CTA claims into the call's last FC2 pass (or past
  // the end), the pushers' fast polling (kTail) and the L2 prefetch of a
  // residual row.
  bool tail = false;
  auto last_pass = [&]() {
    if (tail)
      return;
    tail = true;
    *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
    prefetch_residual_row(k.a, role);
  };
  if (kFc2 && !u.valid())
    last_pass();
  int page = 0;
  // Every page's raw scale panel is requested one page ahead of its values
  // (below); the first page's here.
  if (u.valid())
    request_page_scales_if<kFc2 ? 2 : 1>(k, u, 0, 0, live);
  for (int i = 0; u.valid(); ++i) {
    // The next unit is claimed with this unit's second-to-last page request
    // and published in the unit queue with its last page request: late, to
    // keep the CTAs balanced at the end of the stage, yet ahead of the MMAs
    // (which trail the requests by the ring) enough to stage its B operand
    // while this unit's last pages stream. The claim's round trip overlaps
    // that page's slot wait and request.
    int const pages = live ? u.pages() : 2, claim_page = pages - 2;
    Unit next{0};
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      uint32_t claimed = 0;
      if (p == claim_page)
        claimed = atomic_add_if(counter, live);
      if (use > 0)
        wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
      if (kFc2 && i == 1 && p == 0)
        request_fc2_k128(k, u, slot);
      else
        request_page_values_if<kFc2 ? 2 : 1>(k, u, p, slot, live);
      if (hold) {
        hold = false;
        wait_bar_if(bar(kBarBIssued), 0, live);
      }
      // The next page's raw scale panel, one page ahead of its values: its
      // slot's scale area is dead once the slot's previous page's native
      // panels are in tensor memory (SCALED), well before that page's MMAs
      // retire (EMPTY). Requested before this page's claim is decoded: on the
      // claim page the next page is this unit's last, and the next unit was
      // decoded on the claim page.
      {
        int const q = page + 1, qslot = q % kRingSlots, quse = q / kRingSlots;
        Unit const w = p + 1 < pages ? u : next;
        if (w.valid()) {
          if (quse > 0)
            wait_bar(bar(kBarScaled + qslot * 8), (quse - 1) & 1);
          request_page_scales_if<kFc2 ? 2 : 1>(k, w, p + 1 < pages ? p + 1 : 0, qslot, live);
        }
      }
      if (p == claim_page) {
        int const ticket = first_ticket + routed + int(claimed);
        next = decode(ticket);
        // FC2 kernel: the K256 panel of the second unit's first page
        // (weights) goes to kFc2Extra at once (on a CTA resident during the
        // FC1 kernel's tail, before the CTA's wait returns).
        if (kFc2 && i == 0 && next.valid()) {
          int const row = group_expert(next.group()) * H + next.tile() * kFc2Rows;
          expect_bytes(bar(kBarExtra), kFc2PagePanel);
          tensor_load2(dynamic_smem() + kFc2Extra, &k.maps.map[RoutedFc2Full], 0, row, bar(kBarExtra));
        }
        // FC2: from the call's last FC2 pass on (or past the end of the
        // stream), the CTA's idle pusher warps poll at the drained rate: the
        // backlog of the earlier passes leaves while the last pass streams.
        if (kFc2 && ticket >= groups * (kFc1Units + kEarlyPushPass))
          last_pass();
        if (!kFc2 && !stager_done) {
          stager_done = !(next.valid() && next.fc1());
          stager_push_if(stager_k++, stager_done ? int(0x80000000u) : next.code, live);
        }
      }
      if (p == pages - 1)
        queue_push_if(i + 1, next.code, live);
    }
    // The warm-up pass ends after its stand-in unit.
    u = live ? next : Unit{int(0x80000000u)};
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
// FC2 B operand of the CTA's FC2 unit ordinal s (buffer b = s & 1, last used
// by unit s - 2): the group's FC1 outputs (already in the column layout) and
// their three cp-format scale panels, by bulk copy (FC2 kernel: every FC1 tile
// is published); the MMA issuer moves the panels to tensor memory. Staged by
// formatter warp 0 as it reaches the unit in the queue.
// live false: the warm-up pass of the CTA's first FC2 unit before the wait
// (routed_format): the same instructions with the barrier operations and the
// copies predicated off (nothing read, written or arrived).
__device__ inline void format_stage_fc2(Args const &a, Unit const &u, int s, bool live = true) {
  int const lane = threadIdx.x & 31, b = s & 1, g = u.group();
  // FC2 kernel: the group's FC1 tiles were published by the FC1 kernel.
  if (lane == 0) {
    if (s >= 2)
      wait_bar(bar(kBarFc2Free + b * 8), ((s - 2) >> 1) & 1);
    uint32_t const copy = bar(kBarFc2Copy + b * 8), bytes = mid_scales(u.width());
    uint8_t const *const source = mid(a, g);
    asm volatile("{ .reg .pred en; setp.ne.b32 en,%6,0;\n\t"
                 "@en mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;\n\t"
                 "@en cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%2],[%3],%4,[%0];\n\t"
                 "@en cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5],[%7],%8,[%0];\n\t"
                 "@en mbarrier.arrive.release.cta.shared::cta.b64 _,[%9],1; }" ::"r"(copy),
                 "r"(bytes + uint32_t(kFc2PanelBytes)),
                 "r"(smem_address(dynamic_smem() + kFc2Input + b * kFc2InputStride)), "l"(source),
                 "r"(bytes), "r"(smem_address(dynamic_smem() + kFc2Panels + b * kFc2PanelBytes)),
                 "r"(int(live)), "l"(source + kMidPanels), "r"(uint32_t(kFc2PanelBytes)),
                 "r"(bar(kBarFc2B + b * 8))
                 : "memory");
  }
  __syncwarp();
}
// Whether either formatter warp sees the CTA's wait returned (kWaited):
// one decision for both (named barrier 4, as formatter_sync).
__device__ __forceinline__ bool formatter_waited() {
  uint32_t any;
  uint32_t const in = *reinterpret_cast<int volatile *>(smem_at<int>(kWaited)) != 0 ? 1u : 0u;
  asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 4, 64, p; selp.u32 %0, 1, 0, q; }"
               : "=r"(any)
               : "r"(in)
               : "memory");
  return any != 0;
}
// warm: the FC1 kernel's warm-up call before its wait: one page of an FC1
// unit through the loop body with every barrier wait, tensor copy and commit
// disabled (its raw reads and native stores touch ring slot 0's scale panel,
// which no request has filled yet), then return; skipped once the CTA's wait
// has returned. One call site serves the warm-up and the stream (one copy of
// the code), so the stream's first page runs on resident code.
template <int kStage>
__device__ inline void routed_format(Args const &a, uint32_t tmem, int piece, bool warm) {
  int const lane = threadIdx.x & 31;
  int page = 0, s = 0;
  if (warm && formatter_waited())
    return;
  for (int i = warm ? -1 : 0;; ++i) {
    bool const live = i >= 0;
    if (warm && live)
      break;
    Unit const u = live ? queue_read(i) : Unit{(1 << 30) | kChunk};
    if (!u.valid())
      break;
    bool const fc1 = unit_fc1<kStage>();
    // FC2 kernel: the CTA's first FC2 unit's pages are formatted before the
    // wait (weight scales only: its ring pages land while the FC1 kernel
    // drains), and its B operand is staged after them, once the FC1 kernel's
    // outputs are complete; a later unit's B operand is staged first, so its
    // copies overlap the formatting of its pages.
    bool const stage_after = !fc1 && s == 0;
    if (!fc1 && !stage_after && piece == 0)
      format_stage_fc2(a, u, s);
    int const pages = live ? u.pages() : 1;
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      if (live)
        wait_bar(bar(kBarRaw + slot * 8), use & 1);
      uint8_t const *raw = ring_page(slot) + kPageValues;
      uint32_t w[kFormatGroups][4];
      if (fc1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint2 const *row = reinterpret_cast<uint2 const *>(raw + (lane + j * 32) * 48 +
                                                             piece * 4 * kFormatGroups);
#pragma unroll
          for (int h = 0; h < kFormatGroups / 2; ++h) {
            uint2 const v = row[h];
            w[2 * h][j] = v.x;
            w[2 * h + 1][j] = v.y;
          }
        }
      } else {
#pragma unroll
        for (int q = 0; q < kFormatGroups; ++q) {
          int const group = piece * kFormatGroups + q, rows = (group / 6) * 128, kg = group % 6;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            w[q][j] = *reinterpret_cast<uint32_t const *>(raw + (rows + lane + j * 32) * 24 + kg * 4);
        }
      }
      // This warp's copies of the slot's previous page have retired.
      if (live && use > 0)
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
        // The slot's tensor-memory scale bank is read by its previous page's
        // MMAs: their retirement (EMPTY; this page's scale panel may land
        // before it) precedes the copies.
        if (live && use > 0)
          wait_bar(bar(kBarEmpty + slot * 8), (use - 1) & 1);
        fence_after();
#pragma unroll
        for (int q = 0; q < kFormatGroups; ++q)
          copy_scales_if(tmem + kSfaBank + slot * 48 + (piece * kFormatGroups + q) * 4,
                         scale_desc(native + q * 512), live);
        // Every slice commits once per page.
        commit_if(bar(kBarScaled + slot * 8), live);
      }
      __syncwarp();
    }
    if (stage_after && piece == 0) {
      // FC2 kernel: the FC1 kernel's outputs are complete once it has. The
      // staging runs once before the wait with everything predicated off
      // (pass -1), so its code is resident when the wait returns (the CTA's
      // restart path); the loop's first index is opaque, so one copy of the
      // body serves both passes.
      int pass;
      asm volatile("mov.b32 %0, -1;" : "=r"(pass));
      for (; pass < 1; ++pass) {
        if (pass == 0)
          pdl_wait();
        format_stage_fc2(a, u, s, pass == 0);
      }
    }
    if (!fc1)
      ++s;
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
// Accumulator regions. FC1 units alternate buffers 0 and 1 (columns 0..47
// and 48..95, barrier pairs 0 and 1). The FC2 kernel runs no FC1 unit, so
// its FC1 input scale columns 96..287 hold nothing: FC2 units alternate
// region X (columns 0..191, barrier pair 0, any width) and region Y (columns
// 192..287, barrier pair 1, N8 and N16 only; an N32 unit takes X), so one
// FC2 unit's drain overlaps the next one's MMAs instead of every wide unit
// waiting for both buffers. The CTA's first FC2 unit (region X) takes both
// barrier pairs' FREE waits (wait_mask; with no earlier use, none is issued).
constexpr int kFc2RegionY = 192;
static_assert(6 * kMaxWidth <= kFc2RegionY && kFc2RegionY + 6 * kWideN <= kFc2Sfb &&
              kFc1Sfb <= kFc2RegionY && 2 * kAccBuffer <= kFc1Sfb);
struct Acct {
  // nb: bit 0 the next buffer / region, bit 1 set once an FC2 unit was issued.
  int nb = 0, uses[2] = {0, 0}, chunk = 0;
  __device__ int width(Unit const &u) const { return u.width(); }
  __device__ int chunks(Unit const &u) const { return fc1_chunks(width(u)); }
  // The unit's barrier pair (FC1 buffer, or FC2 region X = 0 / Y = 1),
  // evaluated once per unit by each side.
  __device__ int region(Unit const &u) const {
    return !u.fc1() && (nb < 2 || width(u) == kMaxWidth) ? 0 : nb & 1;
  }
  // The unit's first accumulator column.
  __device__ static int base(Unit const &u, int region) {
    return region * (u.fc1() ? kAccBuffer : kFc2RegionY);
  }
  // FREE barriers the issuer waits on before the unit's MMAs (its own pair,
  // and for the CTA's first FC2 unit both).
  __device__ int wait_mask(Unit const &u, int region) const {
    return !u.fc1() && nb < 2 ? 3 : 1 << region;
  }
  // After a unit: count the pair's uses, advance the alternation and chunks.
  __device__ void advance(Unit const &u, int region) {
    uses[0] += region == 0;
    uses[1] += region == 1;
    if (u.fc1())
      chunk += chunks(u);
    nb = (region ^ 1) | (u.fc1() ? nb & 2 : 2);
  }
};

// One page's MMAs of an FC1 (B chunk buffer qb) or FC2 (B buffer b) unit of width n.
// One copy for both widths: n only selects the FC1 B descriptor of the page,
// the accumulator stride and the instruction descriptor's N field.
// extra (FC2 kernel, the first page of the CTA's second unit): the page's
// K256 panel is in kFc2Extra (landed on EXTRA), its K128 panel in the slot.
__device__ __forceinline__ void issue_page(uint8_t *smem, uint8_t const *values, uint32_t sfa,
                                           uint32_t tmem, uint32_t acc, bool fc1, int p, int qb,
                                           int b, int n, int slot, uint32_t parity, bool live,
                                           bool extra = false) {
  // A value panel's MMAs follow its own landing (panel_bar). The warm-up pass
  // (live false) waits on nothing and issues no MMA.
  auto landed = [&](int j) {
    if (live) {
      if (extra && j == 0)
        wait_bar(bar(kBarExtra), 0);
      else
        wait_bar(panel_bar(slot, j), parity);
    }
    fence_after();
  };
  if (fc1) {
    // Page p's chunk is in buffer qb. N8: page p is the (p % 4)-th page of
    // half p / 4; N16: the (p % 2)-th page of quarter p / 2; N32: page p is
    // eighth p. The page's B rows are K-major SW128 like its A rows: N / 8
    // eight-column atoms 3 KiB apart, three K256 panels each.
    int const pp = n == kChunk ? p % 4 : n == kWideN ? p % kFc1QuarterPages : 0;
    uint8_t *const input = smem + kFc1Input + qb * kFc1QuarterBytes + pp * (n >> 3) * 3 * 1024;
#pragma unroll
    for (int q = 0; q < 12; ++q) {
      if ((q & 3) == 0)
        landed(q / 4);
      // Panel q / 4 of the page: eight-row atoms 3 KiB apart (request_fc1_panels).
      uint64_t const a = value_desc_sbo(values + (q / 4) * 1024, 3 * 1024) + (q & 3) * 2;
      uint64_t const b = value_desc_sbo(input + (q / 4) * 1024, 3 * 1024) + (q & 3) * 2;
      mma_nvf4_if(acc, a, b, sfa + 4 * q, tmem + kFc1Sfb + 2 * (p * 12 + q), p != 0 || q != 0, n, live);
    }
  } else {
    // The page's two row tiles are independent accumulator chains: their
    // MMAs alternate so consecutive MMAs never depend on each other (each
    // accumulator still sees its K64 steps in increasing order).
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      if (q == 0 || q == 4)
        landed(q == 0 ? 0 : 2);
      uint64_t const bd =
          column_desc_blocks(smem + kFc2Input + b * kFc2InputStride, kFc2Block) + uint64_t(q) * 16;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t const d = acc + (2 * p + r) * n;
        uint64_t const a =
            q < 4 ? value_desc((extra ? smem + kFc2Extra : values) + r * 16384) + q * 2
                  : value_desc_sw64(values + kFc2PagePanel + r * 8192) + (q - 4) * 2;
        mma_nvf4_if(d, a, bd, sfa + 4 * (6 * r + q), tmem + kFc2Sfb + kFc2SfbStride * b + 2 * q,
                    q != 0, n, live);
      }
    }
  }
}

// ---- MMA issuer: one elected thread of producer warp 1 ----
// Every accumulator covers its full K in increasing K64 order (a fixed
// per-column instruction sequence). An FC1 unit uses
// accumulator 0 of its buffer (N columns); FC2 page p, row tile r uses
// accumulator 2p+r (N columns each). FC1 B chunk c is waited for before its
// first page and released once its pages' MMAs retire. FC2 unit s uses B
// buffer s & 1.
// warm_unit: a unit code of this kernel's stage (FC1 or FC2, width N8),
// run first as a warm-up pass of one page (live false): no queue entry, no
// barrier wait, every tensor copy, MMA and commit disabled, no state
// advanced. A kernel's first units start on every CTA at once (behind the
// predecessor kernel's completion, or right after the table import), so the
// issuer's once-per-call MMA code would otherwise be fetched cold on the
// stream's path; the pass runs while the first operands are still in flight
// (FC1: the first pages and B chunk; FC2: before its wait). The loop's first
// index is opaque, so one copy of the loop body serves both.
// warm_only: the FC1 kernel's call before its wait (the warm-up pass alone,
// then return); its call after the wait passes warm_unit 0 (no warm-up pass),
// so one call site serves both and the stream runs on the code the warm-up
// fetched.
template <int kStage>
__device__ inline void routed_issue(uint32_t tmem, int warm_unit, bool warm_only = false) {
  uint8_t *const smem = dynamic_smem();
  int page = 0, s = 0;
  Acct acct;
  int first;
  asm volatile("mov.b32 %0, %1;" : "=r"(first) : "r"(warm_unit != 0 ? -1 : 0));
  for (int i = first;; ++i) {
    bool const live = i >= 0;
    if (warm_only && live)
      break;
    Unit const u = live ? queue_read(i, true) : Unit{warm_unit};
    if (!u.valid())
      break;
    bool const fc1 = unit_fc1<kStage>();
    int const b = s & 1, n = acct.width(u), region = acct.region(u), mask = 1 << region,
              wait_mask = acct.wait_mask(u, region);
    // Pages per FC1 B chunk as a shift (N8: 4, N16: 2, N32: 1 page).
    int const chunk_shift = n == kChunk ? 2 : n == kWideN ? 1 : 0;
    int const chunk_mask = (1 << chunk_shift) - 1;
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if (live && ((wait_mask >> x) & 1) && acct.uses[x] > 0)
        wait_bar(bar(kBarAccFree + x * 8), (acct.uses[x] - 1) & 1);
    if (!fc1 && live) {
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
        copy_scales_if(tmem + kFc2Sfb + kFc2SfbStride * b + 4 * k,
                       scale_desc(smem + kFc2Panels + b * kFc2PanelBytes + 512 * k), live);
    uint32_t const acc = tmem + kAcc + Acct::base(u, region);
    int const pages = live ? u.pages() : 1;
    for (int p = 0; p < pages; ++p, ++page) {
      int const slot = page % kRingSlots, use = page / kRingSlots;
      int const chunk = acct.chunk + (p >> chunk_shift), qb = chunk % kFc1Buffers;
      if (live && fc1 && (p & chunk_mask) == 0)
        wait_bar(bar(kBarB + qb * 8), (chunk / kFc1Buffers) & 1);
      if (live)
        wait_bar(bar(kBarScaled + slot * 8), use & 1);
      uint8_t const *values = ring_page(slot);
      uint32_t const sfa = tmem + kSfaBank + slot * 48;
      issue_page(smem, values, sfa, tmem, acc, fc1, p, qb, b, n, slot, use & 1, live,
                 !fc1 && i == 1 && p == 0);
      commit_if(bar(kBarEmpty + slot * 8), live);
      if (fc1 && (p & chunk_mask) == chunk_mask)
        commit_if(bar(kBarBFree + qb * 8), live);
    }
    if (!fc1) {
      commit_if(bar(kBarFc2Free + b * 8), live);
      s += live ? 1 : 0;
    }
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if ((mask >> x) & 1)
        commit_if(bar(kBarAccFull + x * 8), live);
    if (live)
      acct.advance(u, region);
    else
      page = 0;
  }
}
} // namespace moe_b17_32::kernels
