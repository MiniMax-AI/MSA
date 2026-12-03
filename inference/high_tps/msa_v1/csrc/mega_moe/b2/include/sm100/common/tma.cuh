#pragma once
#include "include/sm100/common/schedule.cuh"
#include <cuda.h>
#include <cuda_runtime.h>

namespace mega_moe_b2::kernels {
__device__ __forceinline__ void prefetch_map(CUtensorMap const *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}

__device__ inline void expect_bytes(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(barrier),
               "r"(bytes)
               : "memory");
}
__device__ inline void expect_page(uint32_t barrier, uint32_t bytes) {
  if (bytes)
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0],%1;" ::"r"(barrier),
                 "r"(bytes)
                 : "memory");
}
// Single-use weight streams are evict_first: they must not displace the L2
// working set of the surrounding layer.
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(policy));
  return policy;
}
__device__ inline void bulk_load_ef(void *dst, void const *src, uint32_t bytes, uint32_t barrier) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0],[%1],%2,[%3],%4;" ::"r"(smem_address(dst)),
               "l"(src), "r"(bytes), "r"(barrier), "l"(evict_first_policy())
               : "memory");
}
__device__ inline void bulk_load(void *dst, void const *src, uint32_t bytes, uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(
          smem_address(dst)),
      "l"(src), "r"(bytes), "r"(barrier)
      : "memory");
}
// One routed FC2 value panel at byte column x: the SW128 K256 panel (x=0)
// or the SW64 K128 panel (x=128, K256..383) of the tile's 128 rows.
__device__ inline void tensor_load_fc2_panel(void *dst, CUtensorMap const *map, int x, int row,
                                             uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint "
               "[%0],[%1,{%2,%3}],[%4],%5;" ::"r"(smem_address(dst)),
               "l"(map), "r"(x), "r"(row), "r"(barrier), "l"(evict_first_policy())
               : "memory");
}
// One quad of FC1 weight scales: rows [row, row+32) of the gate and the up
// half, K2048 of codes (128 bytes) per row, into an SW128 staging buffer.
__device__ inline void tensor_load_upgate_quad_scales(void *dst, CUtensorMap const *map, int row,
                                                      int expert, int quad, uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_"
      "hint [%0],[%1,{%2,%3,%4,%5}],[%6],%7;" ::"r"(smem_address(dst)),
      "l"(map), "r"(0), "r"(row), "r"(expert * 2), "r"(quad), "r"(barrier),
      "l"(evict_first_policy())
      : "memory");
}
// L2-only prefetch of a contiguous byte range (16-byte aligned, size a
// multiple of 16). It moves no data to shared memory.
__device__ inline void prefetch_l2_bulk(void const *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(src), "r"(bytes) : "memory");
}
// L2-only prefetch of one shared FC1 slice of this call. It moves no data to
// shared memory; the later demand loads read the same bytes, L2-resident.
// Normal priority: under the routed evict_first stream an evict_first line
// would be evicted before the shared demand loads reach it, so it would be
// fetched twice. The demand loads carry evict_first and demote each line
// once it has been consumed.
__device__ inline void prefetch_shared16_pair(CUtensorMap const *map, int slice, int group) {
  asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%1,%1,%2,%3}];" ::"l"(map),
               "r"(0), "r"(slice), "r"(group)
               : "memory");
}

// Each K512 item holds two K256 panels in eight-row atoms. Five independently
// retired slots keep up to kUpgateInFlight items in flight.
constexpr int kUpgateK = 512, kUpgateScaleWidth = kUpgateK / 16;
// Every routed FC1 tile is a full M128 tile over the same 32 channels of both
// units: rows 0..31 unit 0's gate rows, 32..63 its up rows, 64..95 unit 1's
// gate rows, 96..127 its up rows (no padding rows: every MMA row is a product
// row), so both requests' CTAs stream an expert slab's rows in the same order
// and window. A slot holds one item (K512) of a tile, 32 KiB; its weight
// scales go straight from the quad staging to TMEM (tcgen05.st by four
// consumer warps).
constexpr int kFc1TileChannels = 32;
static_assert(kSlabChannels % kFc1TileChannels == 0 && kFc1TileChannels % 16 == 0);
constexpr int kUpgateSlotBytes = 2 * kUnits * kFc1TileChannels * (kUpgateK / 2);
static_assert(H % kUpgateK == 0 && kUpgateK % 512 == 0);
// The FC1 slot payloads overlay a router job's entry-staged pages, which the
// first FC1 transfer may overwrite only after kRouterRetired (see
// select_routes); FC2 later reuses the retired FC1 slots.
constexpr int kUpgateMegaSlots = 5;
// FC1 runs kFc1Tiles tiles, each over both units, in channel order.
constexpr int kFc1Tiles = kSlabChannels / kFc1TileChannels;
static_assert(kUpgateSlotBytes == 32768 && kFc1Tiles == 3);
// Routed up/gate weight requests in flight per CTA (at most the slot count).
constexpr int kUpgateInFlight = 5;
static_assert(kUpgateInFlight >= 2 && kUpgateInFlight <= kUpgateMegaSlots);
constexpr int kUpgateFull = 640, kUpgateEmpty = 688;
// Quad scale staging barriers, one pair per staging buffer: READY (TMA bytes)
// and FREE (the four scale-storing warps).
constexpr int kUpgateQuadBuffers = 2;
constexpr int kUpgateQuadReady = 256, kUpgateQuadFree = kUpgateQuadReady + 8 * kUpgateQuadBuffers;
static_assert(kRouteWeights + kUnits * K * 4 <= kUpgateQuadReady &&
              kUpgateQuadFree + 8 * kUpgateQuadBuffers <= kUpgateFull);
// FC1 weight scales are staged per quad of four K512 items of one tile: each
// of the 128 rows contributes one contiguous 128-byte segment (K2048 of UE4M3
// codes), a quarter of the transfer requests of four 32-byte item slices.
// Tiles run one after the other, so one quad is live at a time: two staging
// buffers (SW128) follow the five slots; a quad's buffer is released by the
// four scale-storing warps once they have read its last item.
constexpr int kUpgateQuadItems = 4;
constexpr int kUpgateQuadBytes = 2 * kUnits * kFc1TileChannels * 128;
constexpr int kUpgateQuadScale = kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes;
static_assert(kUpgateQuadScale % 1024 == 0 && kUpgateQuadBytes % 1024 == 0);
constexpr int kUpgateTileReady = 896;
// The routed FC1 B operand holds both units' NVFP4 inputs interleaved in
// 16-byte K32 chunks (chunk c of unit u at (2c + u) * 16), followed by 128
// zero bytes: a non-swizzled descriptor with a 32-byte K stride reads unit
// u's input as N column u (the other six columns read finite neighbouring
// codes and are never read back). It sits past the FC1 ring and the quad
// scale staging, below FC2 buffer 7, which is written only after every FC1
// MMA has retired; the units' input scales follow it.
constexpr int kUpgateInputBytes = kUnits * (H / 2) + 128;
constexpr int kUpgateInput = kUpgateQuadScale + kUpgateQuadBuffers * kUpgateQuadBytes;
constexpr int kUpgateInputScale = kUpgateInput + kUpgateInputBytes;
static_assert(kUpgateInput % 1024 == 0 && kUpgateInputScale % 16 == 0);
// One-shot barrier: the routed input's scales are resident in TMEM for the
// issuing warp.
constexpr int kUpgateScalesBar = 152;
static_assert(kUpgateScalesBar + 8 <= kRouteIds);
static_assert((H / 2) % 16 == 0 && (H / 16) % 16 == 0);
static_assert(kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes <= kSmemBytes);
// Columns 0..23 hold the three tile accumulators, 24..215 the resident input
// scales at their legal two-column spacing (TMEM lane l holds unit l & 1's,
// the scales of B row l), and 224.. the per-slot weight-scale banks of
// kUpgateScaleWidth columns each.
constexpr int kUpgateInputScaleColumn = 8 * kFc1Tiles, kUpgateWeightScaleColumn = 224;
static_assert(kUpgateInputScaleColumn + 2 * (H / 64) <= kUpgateWeightScaleColumn);
static_assert(kUpgateWeightScaleColumn + kUpgateMegaSlots * kUpgateScaleWidth <= 512);
static_assert(kUpgateTileReady + kFc1Tiles * 8 <= kRouteBar);
static_assert(kUpgateFull + kUpgateMegaSlots * 8 <= kUpgateEmpty &&
              kUpgateEmpty + kUpgateMegaSlots * 8 <= kRouterBar &&
              kRouterBar + 6 * 8 <= kUpgateTileReady);
// FC1 items rotate over the five slots starting at slot 4 (item n uses slot
// (n + 4) % 5), so the final five items 31..35 occupy slots 0..4 in order and
// the FC2 buffers that overlay the slots see them retire in address order.
// Slot 4 carries items 0, 5, .., 35 (eight uses), slot s < 4 items s + 1,
// s + 6, .. (seven uses); fc1_use(n) is item n's use index in its slot, and
// item n - 5 is always the previous use of item n's slot.
constexpr int kFc1Items = kFc1Tiles * (H / kUpgateK);
static_assert(kUpgateMegaSlots == 5 && kFc1Items == 36);
__device__ __forceinline__ uint32_t fc1_slot(uint32_t n) { return (n + 4u) % 5u; }
__device__ __forceinline__ uint32_t fc1_use(uint32_t n) {
  return (n + 4u) / 5u - (fc1_slot(n) != 4u ? 1u : 0u);
}
// Use index of slot s's final item (item 31 + s).
__device__ __forceinline__ uint32_t fc1_final_use(int s) { return fc1_use(uint32_t(31 + s)); }
__device__ inline uint8_t *upgate_slot(uint8_t *smem, uint32_t item) {
  return smem + kRingOffset + fc1_slot(item) * kUpgateSlotBytes;
}

// Shared up/gate groups three K128 contractions into one ownership transfer.
// Distinct native pages and TMEM scale panels preserve the K32 MMA order.
// A slot holds three K128 pages of the CTA's 32 gate then 32 up rows (8 KiB
// each, SW128), then the three pages of the T-token input (2 KiB each), then
// the weight and input scale panels (512 bytes per page each). The M128 MMA
// window of a page also reads the following 8 KiB of the slot as rows
// 64..127; their accumulator lanes are never read.
constexpr int kSharedGuPagesPerSlot = 3;
constexpr int kSharedGuRingSlots = 4;
constexpr int kSharedGuResumeItems = 16;
constexpr int kSharedGuPageBytes = 2 * kSharedChannels * 128, kSharedGuInputPage = T * 128;
constexpr int kSharedGuSlotBytes =
    kSharedGuPagesPerSlot * (kSharedGuPageBytes + kSharedGuInputPage + 1024);
static_assert(kSharedGuPageBytes == 8192 && kSharedGuSlotBytes % 1024 == 0 &&
              (kSharedGuPagesPerSlot - 1) * kSharedGuPageBytes + 16384 <= kSharedGuSlotBytes);
constexpr int kSharedGuSmemBytes = kRingOffset + kSharedGuRingSlots * kSharedGuSlotBytes;
// Shared up/gate uses columns 0..127; shared down adds per-tile accumulators.
constexpr int kSharedGuTmemColumns = 256;
static_assert(kSharedGuSmemBytes < 227 * 1024);

// Request one quad of routed FC1 weight scales (four K512 items of one tile)
// into its staging buffer; the formatters fill TMEM while the values arrive.
// Rows 0..63 are unit 0's 32 gate then 32 up rows, rows 64..127 unit 1's.
// Quads are numbered in request order; quad q uses buffer q % 2.
__device__ inline void stage_routed_quad_scales(uint8_t *smem, KernelArgs const &k,
                                                int const (&experts)[kUnits], int row,
                                                int quad_in_tile, int quad) {
  constexpr int nb = kUpgateQuadBuffers;
  uint32_t const ready = smem_address(smem + kUpgateQuadReady) + (quad % nb) * 8;
  // A buffer is refilled only after every formatter read the quad two back.
  if (quad >= nb)
    wait_bar(smem_address(smem + kUpgateQuadFree) + (quad % nb) * 8, ((quad / nb) - 1) & 1);
  expect_bytes(ready, kUpgateQuadBytes);
#pragma unroll
  for (int u = 0; u < kUnits; ++u)
    tensor_load_upgate_quad_scales(
        smem + kUpgateQuadScale + (quad % nb) * kUpgateQuadBytes + u * (kUpgateQuadBytes / kUnits),
        &k.maps.map[RoutedFc1Scale], row, experts[u], quad_in_tile, ready);
}
// FC1 item order: item n is K page n % 12 of tile n / 12; every item carries
// both units' rows of the tile's channels, so a shared expert of the two
// requests is read by both requests' CTAs in the same time window (L2 hits
// instead of a second HBM read). Each tile accumulates its K pages in order
// into its own TMEM bank.
struct Fc1Item {
  int tile, page, quad;
};
__device__ __forceinline__ Fc1Item fc1_item(uint32_t n) {
  static_assert(kUnits == 2 && H / kUpgateK == 12 && kUpgateQuadItems == 4);
  int const tile = int(n / 12u), page = int(n % 12u);
  return {tile, page, tile * 3 + page / kUpgateQuadItems};
}
// Request one routed FC1 item's values: unit u's 32 gate then 32 up rows of the
// tile's channels at slot offset u * 16 KiB (MMA rows 64u..64u+63).
__device__ inline void stage_routed_upgate(uint8_t *page, KernelArgs const &k,
                                           int const (&experts)[kUnits], int row, int k0,
                                           uint32_t barrier) {
  expect_page(barrier, kUpgateSlotBytes);
  uint64_t const policy = evict_first_policy();
#pragma unroll
  for (int u = 0; u < kUnits; ++u)
    // Rank-five traversal keeps adjacent K panels inside each eight-row atom.
    asm volatile(
        "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::"
        "cache_hint [%0],[%1,{%2,%2,%3,%4,%5}],[%6],%7;" ::"r"(
            smem_address(page + u * (kUpgateSlotBytes / kUnits))),
        "l"(&k.maps.map[RoutedFc1Value]), "r"(0), "r"(k0 / 256), "r"(row / 8), "r"(experts[u] * 2),
        "r"(barrier), "l"(policy)
        : "memory");
}
// Routed down stages each K384 tile compactly: one SW128 K256 panel (16 KiB),
// one SW64 K128 panel (8 KiB) and the raw scale rows (3 KiB), which four
// consumer warps store into the tile's TMEM scale bank with tcgen05.st. Eight
// 27 KiB buffers fill the retired FC1 ring, so eight of a CTA's 24 FC2 tiles
// are resident before the FC1->FC2 hand-off.
constexpr int kDownPanel1 = 16384, kDownScales = kDownPanel1 + 8192, kDownFullStride = 27648;
constexpr int kDownChunks = I / 64, kDownScaleBytes = 128 * (I / 16);
static_assert(kDownScales + kDownScaleBytes == kDownFullStride && kDownScaleBytes == 6 * 512);
constexpr int kDownSlots = 8, kDownSmemBytes = kRingOffset + kDownSlots * kDownFullStride;
static_assert(kDownSmemBytes < 227 * 1024 && kDownFullStride % 1024 == 0);
// TMEM columns of one FC2 tile's weight-scale bank: six K64 groups at four
// columns each (K0..255 in columns 0..15, K256..383 in 16..23). The banks
// follow the 24 tile accumulators.
constexpr int kDownScaleBank = 24, kDownScaleBase = 8 * kDownTiles;
// Routed CTAs stage each unit's 60-byte FC1 output block below the ring,
// past the FC1 bridge and the route scratch.
constexpr int kRoutedMidStage = 5120, kRoutedMidStageStride = 64;
static_assert(kUpgateQuadScale == kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes &&
              kUpgateInputScale + kUnits * (H / 16) <= kRingOffset + 8 * 27648);

// Fused mapped execution streams FC2 straight after FC1 without a ring reset.
// Its tiles reuse the kDownSlots compact down buffers over the retired FC1
// ring: before down buffer j is first written, every FC1 slot it overlaps
// must have retired its final MMA (FC1 slots retire in order); later tiles
// acquire the same buffer's previous MMA retirement. Dedicated
// one-shot-per-call barriers replace the ring.
// The eight-slot FC2 barriers live past the combine staging at the end of
// shared memory, a region no copy ever writes.
constexpr int kOvFull = 231936, kOvEmpty = kOvFull + 64, kOvDone = kOvEmpty + 64,
              kOvLoaded = kOvDone + 64;
static_assert(kOvLoaded + kDownSlots * 8 <= kSmemBytes && kDownSlots * 8 == 64);
// The FC2 buffers cover every FC1 slot and both quad scale buffers.
static_assert(kRingOffset + kDownSlots * kDownFullStride >=
              kUpgateQuadScale + kUpgateQuadBuffers * kUpgateQuadBytes);
// FC2 tile t covers rows 128*(t%3) of this CTA's output chunk for route
// (t/3)%4 of unit t/12 and accumulates in TMEM bank t. Tiles are streamed
// row-tile major, route units in expert order (stream position j holds row
// tile j/8 of route unit fc2_route_unit(j%8)): the CTAs of one output chunk
// read a shared expert's rows close together in time.
__device__ __forceinline__ int down_tile(int j) {
  static_assert(kChunkTiles == 3 && kUnits * K == 8 && kDownTiles == 24);
  return fc2_route_unit(j % 8) * kChunkTiles + j / 8;
}
__device__ inline void produce_down_overlap(Context &c, KernelArgs const &k, int role) {
  int const first = chunk(role) * kChunkRows;
  uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
  uint32_t const done = smem_address(c.smem + kOvDone);
  uint32_t const fc1_empty = smem_address(c.smem + kUpgateEmpty);
  static_assert(kFc1Items - kUpgateMegaSlots == 31);
  int fc1_retired = 0;
  for (int tile = 0; tile < kDownTiles; ++tile) {
    int const t = down_tile(tile);
    int const slot = tile % kDownSlots, row = first + (t % kChunkTiles) * 128;
    int const route_unit = t / kChunkTiles;
    int const expert = route_expert(route_unit / K, route_unit % K);
    if (tile < kDownSlots) {
      // The last buffers also cover the quad scale staging, whose last reads
      // precede the final FC1 item's formatting and hence its MMA (the last
      // slot's final use, awaited before any buffer beyond it is written).
      // With the rotated slots the final items 31..35 retire in slot order
      // 0..4.
      int const last =
          min(((tile + 1) * kDownFullStride - 1) / kUpgateSlotBytes, kUpgateMegaSlots - 1);
      for (; fc1_retired <= last; ++fc1_retired)
        wait_bar(fc1_empty + fc1_retired * 8, fc1_final_use(fc1_retired) & 1);
    } else
      wait_bar(empty + slot * 8, ((tile / kDownSlots) - 1) & 1);
    // One request budget across the FC1->FC2 seam: FC2 tiles 0 and 1 also
    // wait for FC1 items N-4+2t and N-3+2t to land, so the seam never stacks
    // the FC1 tail and the FC2 head on top of each other.
    if (tile < 2) {
      uint32_t const fc1_full = smem_address(c.smem + kUpgateFull);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int const item = kFc1Items - 4 + 2 * tile + j;
        wait_bar(fc1_full + fc1_slot(uint32_t(item)) * 8, fc1_use(uint32_t(item)) & 1);
      }
    }
    uint8_t *page = c.smem + kRingOffset + slot * kDownFullStride;
    expect_bytes(done + slot * 8, kDownScaleBytes);
    bulk_load_ef(page + kDownScales, k.a.routed_fc2_sf + (size_t(expert) * H + row) * (I / 16),
                 kDownScaleBytes, done + slot * 8);
    expect_bytes(full + slot * 8, kDownScales);
    tensor_load_fc2_panel(page, &k.maps.routed_fc2_full, 0, expert * H + row, full + slot * 8);
    tensor_load_fc2_panel(page + kDownPanel1, &k.maps.routed_fc2_k128, 128, expert * H + row,
                          full + slot * 8);
  }
}

} // namespace mega_moe_b2::kernels
