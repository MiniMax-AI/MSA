#pragma once
#include "include/sm100/common/schedule.cuh"
#include <cuda.h>
#include <cuda_runtime.h>

namespace mega_moe::token_parallel {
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
// One quad of FC1 weight scales: rows [row, row+48) of the gate and the up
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
__device__ inline void prefetch_shared16_pair(CUtensorMap const *map, int slice, int group) {
  asm volatile(
      "cp.async.bulk.prefetch.tensor.5d.L2.global.tile.L2::cache_hint [%0,{%1,%1,%1,%2,%3}],%4;" ::
          "l"(map),
      "r"(0), "r"(slice), "r"(group), "l"(evict_first_policy())
      : "memory");
}

constexpr int kUpgateInput = 4864, kUpgateInputScale = 256;
// Each K512 item holds two K256 panels in eight-row atoms. Six independently
// retired slots keep up to kUpgateInFlight items in flight while one slot is
// in its format/MMA turnaround.
constexpr int kUpgateK = 512, kUpgateScaleWidth = kUpgateK / 16;
// A slot holds the item's 96 transferred rows (24 KiB) and then its 4 KiB
// native TMEM-copy scale panel. The M128 A window also covers 32 padding rows
// that run into the next slot (or the quad scale staging after the last
// slot): their accumulator lanes are never read, so the bytes are irrelevant.
constexpr int kUpgateSlotBytes = 2 * kRoutedTileRows * (kUpgateK / 2) + 4096;
static_assert(H % kUpgateK == 0 && kUpgateK % 512 == 0);
// The FC1 slot payloads overlay a router job's entry-staged pages, which the
// first FC1 transfer may overwrite only after kRouterRetired (see
// select_routes); FC2 later reuses the retired FC1 slots.
constexpr int kUpgateMegaSlots = 6;
// Routed up/gate weight requests in flight per CTA (at most the slot count).
constexpr int kUpgateInFlight = 4;
static_assert(kUpgateInFlight >= 2 && kUpgateInFlight <= kUpgateMegaSlots);
constexpr int kUpgateFull = 640, kUpgateEmpty = 688, kUpgateScaleReady = 736;
// Quad scale staging barriers: READY (TMA bytes) and FREE (two formatters).
constexpr int kUpgateQuadReady = kUpgateScaleReady, kUpgateQuadFree = kUpgateScaleReady + 16;
constexpr int kUpgateRawScale = 2 * kRoutedTileRows * (kUpgateK / 2);
// FC1 weight scales are staged per quad of four K512 items: each of the 96
// rows contributes one contiguous 128-byte segment (K2048 of UE4M3 codes), a
// quarter of the transfer requests of four 32-byte item slices. Two staging
// buffers (SW128) follow the six slots; a quad's buffer is released by both
// formatter warps once they have read its last item.
constexpr int kUpgateQuadItems = 4;
constexpr int kUpgateQuadBytes = 2 * kRoutedTileRows * 128;
constexpr int kUpgateQuadScale = kRingOffset + 6 * kUpgateSlotBytes;
static_assert(kUpgateQuadScale % 1024 == 0 && kUpgateQuadBytes % 1024 == 0);
constexpr int kUpgateTileReady = 896;
// One-shot barriers: the staged routed input has landed, and its scales are
// resident in TMEM for the issuing warp.
constexpr int kUpgateInputBar = 144, kUpgateScalesBar = 152;
static_assert(kUpgateInputBar + 8 == kUpgateScalesBar && kUpgateScalesBar + 8 <= kUpgateInputScale);
static_assert(kRoutedInput % 16 == 0 && kRoutedInputScale % 16 == 0 && (H / 2) % 16 == 0 &&
              (H / 16) % 16 == 0);
static_assert(kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes <= kSmemBytes);
// Columns 0..15 hold the two tile accumulators, 24..215 the resident input
// scales at their legal two-column spacing, and 216.. the per-slot
// weight-scale banks of kUpgateScaleWidth columns each.
static_assert(216 + kUpgateMegaSlots * kUpgateScaleWidth <= 512);
static_assert(kUpgateTileReady + kRoutedTiles * 8 <= 1024);
static_assert(kUpgateFull + kUpgateMegaSlots * 8 <= kUpgateEmpty &&
              kUpgateEmpty + kUpgateMegaSlots * 8 <= kUpgateScaleReady &&
              kUpgateScaleReady + kUpgateMegaSlots * 8 <= kRouterBar &&
              kRouterBar + 2 * 8 <= kUpgateTileReady);
__device__ inline uint8_t *upgate_slot(uint8_t *smem, uint32_t item, int slots) {
  return smem + kRingOffset + (item % slots) * kUpgateSlotBytes;
}
static_assert(kUpgateInput + H / 2 + 128 <= kRingOffset);
static_assert(kUpgateInputScale + H / 16 <= kBridgeOffset);

// The input is reused by both output tiles of this invocation. One otherwise
// idle consumer warp stages this small operand while the producers
// immediately begin streaming the much larger weights.
__device__ inline void stage_upgate_input(Context const &c, Args const &a, int role) {
  int lane = c.tid & 31;
  // Acquire this token's packed input before the bulk copies read it.
  if (lane == 0)
    wait_local(a, kInputReady, token(role), c.local_epoch);
  __syncwarp();
  // Arena rows are 16-byte aligned, as bulk copies require.
  auto x = a.routed_input + size_t(token(role)) * (H / 2);
  auto s = a.routed_input_sf + size_t(token(role)) * (H / 16);
  uint32_t barrier = smem_address(c.smem + kUpgateInputBar);
  // Pad the unused N columns of the direct, non-swizzled routed up/gate B operand.
  reinterpret_cast<uint32_t *>(c.smem + kUpgateInput + H / 2)[lane] = 0;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0) {
    expect_bytes(barrier, H / 2 + H / 16);
    bulk_load(c.smem + kUpgateInput, x, H / 2, barrier);
    bulk_load(c.smem + kUpgateInputScale, s, H / 16, barrier);
  }
}

// Shared up/gate groups three K128 contractions into one ownership transfer.
// Distinct native pages and TMEM scale panels preserve the K32 MMA order.
constexpr int kSharedGuPagesPerSlot = 3;
constexpr int kSharedGuRingSlots = 4;
constexpr int kSharedGuResumeItems = 16;
constexpr int kSharedGuNativeBytes = 18432;
constexpr int kSharedGuSlotBytes = kSharedGuPagesPerSlot * kSharedGuNativeBytes;
constexpr int kSharedGuSmemBytes = kRingOffset + kSharedGuRingSlots * kSharedGuSlotBytes;
// Shared up/gate uses columns 0..127; shared down adds per-tile accumulators.
constexpr int kSharedGuTmemColumns = 256;
static_assert(kSharedGuSmemBytes < 227 * 1024);

// Request one quad of routed FC1 weight scales (four K512 items of one tile)
// into its staging buffer; the formatters fill TMEM while the values arrive.
__device__ inline void stage_routed_quad_scales(uint8_t *smem, KernelArgs const &k, int role,
                                                int row, int quad_in_tile, int quad) {
  int const expert = route_expert(selected(role));
  uint32_t const ready = smem_address(smem + kUpgateQuadReady) + (quad & 1) * 8;
  // A buffer is refilled only after both formatters read the quad two back.
  if (quad >= 2)
    wait_bar(smem_address(smem + kUpgateQuadFree) + (quad & 1) * 8, ((quad >> 1) - 1) & 1);
  expect_bytes(ready, kUpgateQuadBytes);
  tensor_load_upgate_quad_scales(smem + kUpgateQuadScale + (quad & 1) * kUpgateQuadBytes,
                                 &k.maps.map[RoutedFc1Scale], row, expert, quad_in_tile, ready);
}
// Request one routed FC1 item's values.
__device__ inline void stage_routed_upgate(uint8_t *page, KernelArgs const &k, int role, int row,
                                           int k0, uint32_t barrier) {
  int const expert = route_expert(selected(role));
  // Gate rows 0..47 and up rows 48..95 of the M128 tile; rows 96..127 are
  // never transferred and their accumulator lanes are never read.
  expect_page(barrier, 2 * kRoutedTileRows * (kUpgateK / 2));
  // Rank-five traversal keeps adjacent K panels inside each eight-row atom.
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::"
      "cache_hint [%0],[%1,{%2,%2,%3,%4,%5}],[%6],%7;" ::"r"(smem_address(page)),
      "l"(&k.maps.map[RoutedFc1Value]), "r"(0), "r"(k0 / 256), "r"(row / 8), "r"(expert * 2),
      "r"(barrier), "l"(evict_first_policy())
      : "memory");
}
// Routed down stages each K384 tile compactly: one SW128 K256 panel (16 KiB),
// one SW64 K128 panel (8 KiB) and the raw scale rows (3 KiB), which the
// formatter warps rewrite in place into the native tcgen05.cp layout. Eight
// 27 KiB buffers fill the retired FC1 ring, so eight of a CTA's twelve FC2
// tiles are resident before the FC1->FC2 hand-off.
constexpr int kDownPanel1 = 16384, kDownScales = kDownPanel1 + 8192, kDownFullStride = 27648;
constexpr int kDownPanels = 2, kDownChunks = I / 64, kDownScaleBytes = 128 * (I / 16);
static_assert(kDownScales + kDownScaleBytes == kDownFullStride && kDownScaleBytes == 6 * 512);
constexpr int kDownSlots = 8, kDownSmemBytes = kRingOffset + kDownSlots * kDownFullStride;
// Routed FC2 value tiles in flight per CTA before the hand-off.
constexpr int kDownInFlight = 4;
static_assert(kDownInFlight >= 1 && kDownInFlight <= kDownSlots);
static_assert(kDownSmemBytes < 227 * 1024 && kDownFullStride % 1024 == 0);
// TMEM columns of one FC2 tile's weight-scale bank: six K64 groups at four
// columns each (K0..255 in columns 0..15, K256..383 in 16..23).
constexpr int kDownScaleBank = 24;
// Routed CTAs stage the FC1->FC2 record blocks beyond every routed ring:
// the 60-byte FC1 output block, then the FC2 input scales of the four routes
// (kDownInputScales) and the combine staging.
constexpr int kRoutedMidStage = 229376;
static_assert(kRoutedMidStage >= kDownSmemBytes &&
              kRoutedMidStage >= kUpgateQuadScale + 2 * kUpgateQuadBytes &&
              kUpgateQuadScale == kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes &&
              kRoutedMidStage + 128 + 4 * kMidScaleBytes <= kSmemBytes);
// Base of the routed FC2 B operands (kDownInput) below the ring.
constexpr int kDownNativeScaleScratch = 1536;
static_assert(1024 + I / 2 + 128 <= kDownNativeScaleScratch);
static_assert(kDownNativeScaleScratch + 6144 <= kRingOffset);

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
              kUpgateQuadScale + 2 * kUpgateQuadBytes);
// Tile i covers rows 128*(i%3) of this CTA's output chunk for route i/3.
__device__ inline void produce_down_overlap(Context &c, KernelArgs const &k, int role) {
  int const first = chunk(role) * kChunkRows;
  uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
  uint32_t const done = smem_address(c.smem + kOvDone);
  uint32_t const fc1_empty = smem_address(c.smem + kUpgateEmpty);
  constexpr int fc1_uses = kRoutedTiles * (H / kUpgateK) / kUpgateMegaSlots;
  static_assert(kRoutedTiles * (H / kUpgateK) % kUpgateMegaSlots == 0);
  int fc1_retired = 0;
  for (int tile = 0; tile < 12; ++tile) {
    int const slot = tile % kDownSlots, row = first + (tile % kChunkTiles) * 128;
    int const expert = route_expert(tile / kChunkTiles);
    if (tile < kDownSlots) {
      // The last buffers also cover the quad scale staging, whose last reads
      // precede the final FC1 item's formatting and hence its MMA (slot 5's
      // last use, awaited before any buffer beyond it is written).
      int const last =
          min(((tile + 1) * kDownFullStride - 1) / kUpgateSlotBytes, kUpgateMegaSlots - 1);
      for (; fc1_retired <= last; ++fc1_retired)
        wait_bar(fc1_empty + fc1_retired * 8, (fc1_uses - 1) & 1);
    } else
      wait_bar(empty + slot * 8, ((tile / kDownSlots) - 1) & 1);
    // One request budget across the FC1->FC2 seam: FC2 tiles 0 and 1 also
    // wait for FC1 items N-4+2t and N-3+2t to land, so the seam never stacks
    // the FC1 tail and the FC2 head on top of each other.
    if (tile < 2) {
      constexpr int fc1_items = kRoutedTiles * (H / kUpgateK);
      uint32_t const fc1_full = smem_address(c.smem + kUpgateFull);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int const item = fc1_items - 4 + 2 * tile + j;
        wait_bar(fc1_full + (item % kUpgateMegaSlots) * 8, (item / kUpgateMegaSlots) & 1);
      }
    }
    // Bound the value requests in flight below the buffer count: tile t is
    // requested only once tile t-kDownInFlight has landed (arrival, not MMA
    // completion, so the FC1->FC2 activation hand-off never stalls the
    // stream). Tile t-kDownInFlight is the only phase of its buffer's FULL
    // issued so far.
    // Past the seam every buffer reuse already waits for the retirement of
    // tile t-kDownSlots (its MMA ran after the FC1->FC2 hand-off), so the
    // stream runs kDownSlots tiles deep there.
    if (tile >= kDownInFlight && tile < kDownSlots) {
      int const prior = tile - kDownInFlight;
      wait_bar(full + (prior % kDownSlots) * 8, (prior / kDownSlots) & 1);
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

} // namespace mega_moe::token_parallel
