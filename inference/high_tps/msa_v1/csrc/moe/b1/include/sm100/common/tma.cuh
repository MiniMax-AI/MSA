#pragma once
#include "include/sm100/common/schedule.cuh"
#include <cuda.h>
#include <cuda_runtime.h>

namespace moe_b1::kernels {
__device__ __forceinline__ void prefetch_map(CUtensorMap const *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}

__device__ inline void expect_bytes(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(barrier),
               "r"(bytes)
               : "memory");
}
__device__ inline void expect_page(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0],%1;" ::"r"(barrier), "r"(bytes)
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
// Normal priority: under the routed evict_first stream an evict_first line
// would be evicted before the shared demand loads reach it, so it would be
// fetched twice. The demand loads carry evict_first and demote each line
// once it has been consumed.
__device__ inline void prefetch_shared16_pair(CUtensorMap const *map, int slice, int group) {
  asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%1,%1,%2,%3}];" ::"l"(map),
               "r"(0), "r"(slice), "r"(group)
               : "memory");
}

constexpr int kUpgateInput = 4864, kUpgateInputScale = 256;
// Expert-grouped routed FC1: the unit of work is a block = (expert, 32
// channels): its 32 gate and 32 up rows over K6144, applied to the NVFP4
// inputs of all eight tokens at once (one M128 x N8 MMA chain, column n =
// token n; tokens not routed to the expert are computed and discarded). Every
// distinct expert of the call is streamed exactly once per rank: 12 blocks per
// distinct expert, block b handled by routed CTA b % active (see
// build_upgate_schedule).
constexpr int kUpgateBlockChannels = 32, kUpgateBlocksPerExpert = I / kUpgateBlockChannels;
constexpr int kUpgateMaxBlocks = (kUpgateBlocksPerExpert * R + kRouted - 1) / kRouted;
static_assert(kUpgateBlocksPerExpert == 12 && kUpgateMaxBlocks == 3);
// Blocks are processed as M128 tiles: two blocks side by side (rows 0..63 the
// first block's gate and up rows, rows 64..127 the second's), or one block
// alone (rows 0..63). A ring item is one 32 KiB slot: a paired tile's K512
// page of both blocks, or a single block's two consecutive K512 pages (the
// second page's MMAs read their M128 window 16 KiB further; rows 64..127 of
// a window are never-read accumulator lanes). Each tile accumulates in order
// over K into its own TMEM columns.
constexpr int kUpgateK = 512, kUpgateScaleWidth = kUpgateK / 16;
constexpr int kUpgateHalfBytes = 2 * kUpgateBlockChannels * (kUpgateK / 2);
constexpr int kUpgateSlotBytes = 2 * kUpgateHalfBytes;
static_assert(H % kUpgateK == 0 && kUpgateK % 512 == 0 && kUpgateHalfBytes == 16384);
constexpr int kUpgateMegaSlots = 4;
// Routed up/gate weight requests in flight per CTA: kUpgateInFlight with at
// most kUpgateDeepExperts distinct experts in the call, kUpgateShallow above
// (both the whole ring).
constexpr int kUpgateInFlight = 4, kUpgateShallow = 4, kUpgateDeepExperts = 20;
static_assert(kUpgateShallow >= 2 && kUpgateShallow <= kUpgateInFlight &&
              kUpgateInFlight <= kUpgateMegaSlots);
// TMEM weight-scale bank of a slot: two K512 pages of eight K64 groups x four
// columns (column G * 4 + C: rows 32C..32C+31).
constexpr int kUpgateBankCols = 2 * kUpgateScaleWidth;
// FC1 kernel barriers. kRouterBar / kRouterRetired (784..807) belong to the
// route kernel only, so the quad FREE barriers may overlay them.
constexpr int kUpgateFull = 640, kUpgateEmpty = 704, kUpgateScaleReady = 768;
// Quad scale staging barriers: READY (TMA bytes) and FREE (four formatters).
constexpr int kUpgateQuadReady = kUpgateScaleReady, kUpgateQuadFree = kUpgateScaleReady + 16;
// FC1 weight scales are staged per quad of four K512 pages of a tile: each
// of the tile's rows contributes one contiguous 128-byte segment (K2048 of
// UE4M3 codes), 64 rows per block. Two staging buffers (SW128) follow the
// slots; a quad's buffer is released by the four formatter warps once they
// have read its last page.
constexpr int kUpgateQuadPages = 4;
constexpr int kUpgateQuadBlockBytes = 2 * kUpgateBlockChannels * 128;
constexpr int kUpgateQuadBytes = 2 * kUpgateQuadBlockBytes;
constexpr int kUpgateQuadScale = kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes;
static_assert(kUpgateQuadScale % 1024 == 0 && kUpgateQuadBytes % 1024 == 0);
// The B operand of every routed FC1 MMA: the eight tokens' NVFP4 input codes,
// K-major without swizzle, core matrix (K32 block j, tokens 0..7) at j * 128
// (token n at +16n), packed once per call by the select kernel (arena
// routed_input) and bulk-copied here; then the tokens' raw scale rows
// (routed_input_sf, 384 bytes per token).
constexpr int kUpgateB = kUpgateQuadScale + 2 * kUpgateQuadBytes;
constexpr int kUpgateBBytes = T * (H / 2), kUpgateBScale = 5120, kUpgateBScaleBytes = T * (H / 16);
static_assert(kUpgateB % 1024 == 0 && kUpgateB + kUpgateBBytes <= kSmemBytes);
static_assert(kUpgateBScale >= 1024 + 4 * 1024 &&
              kUpgateBScale + kUpgateBScaleBytes <= kRingOffset);
// The last slot's second window stays inside the quad scale staging.
static_assert(kUpgateHalfBytes + kUpgateSlotBytes <= kUpgateSlotBytes + 2 * kUpgateQuadBytes);
// One-shot barriers: tile j's accumulator is complete (j < kUpgateMaxTiles),
// and the B operand bytes have landed.
constexpr int kUpgateMaxTiles = 3;
constexpr int kUpgateTileReady = 896, kUpgateInputBar = 928;
// The call's block schedule, published by producer warp 0 through kRouteBar:
// word 0 = block count, words 1..3 = {most, busiest, routed} (see
// fc2_tail_warmup), then from word 4 per block {expert, first channel, route
// mask} (bit r of the mask: route r = token * K + slot uses the expert).
constexpr int kUpgateSched = 256;
// The 32 route experts of the call (route r = token * K + slot), stored by
// producer warp 0 with the schedule (read by the FC2 tail warm-up).
constexpr int kUpgateRouteIds = 320;
static_assert(kUpgateSched + 16 * 4 <= kUpgateRouteIds && kUpgateRouteIds + R * 4 <= kUpgateFull);
// One-shot barrier: the routed input's scales are resident in TMEM for the
// issuing warp.
constexpr int kUpgateScalesBar = 152;
static_assert(kUpgateScalesBar + 8 <= kUpgateSched && kUpgateSched + 16 * 4 <= kUpgateFull);
static_assert(kRoutedInput % 16 == 0 && kRoutedInputScale % 16 == 0 && (H / 2) % 16 == 0 &&
              (H / 16) % 16 == 0);
static_assert(kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes <= kSmemBytes);
// Columns 0..23 hold the tile accumulators (eight token columns each),
// 24..215 the resident input scales at their legal two-column spacing, and
// 216.. the per-slot weight-scale banks of kUpgateBankCols columns each.
static_assert(kUpgateMaxTiles * 8 <= 24 && 216 + kUpgateMegaSlots * kUpgateBankCols <= 512);
static_assert(kUpgateTileReady + kUpgateMaxTiles * 8 <= kUpgateInputBar &&
              kUpgateInputBar + 8 <= kRouteBar);
static_assert(kUpgateFull + kUpgateMegaSlots * 8 <= kUpgateEmpty &&
              kUpgateEmpty + kUpgateMegaSlots * 8 <= kUpgateScaleReady &&
              kUpgateScaleReady + 4 * 8 <= kUpgateTileReady &&
              kRouterBar + 2 * 8 <= kUpgateTileReady);
// Tile shapes of a CTA with n blocks: tile j is block j alone, six items of
// two pages each (the paired form, twelve items of one page of
// two blocks, is not scheduled).
struct UpgateTile {
  int first, items;
};
__device__ __forceinline__ int upgate_tile_count(int blocks) { return blocks; }
__device__ __forceinline__ UpgateTile upgate_tile(int tile) {
  // Every block is its own tile: each item carries two consecutive K512
  // pages of one block, so every weight row is read 512 contiguous bytes at a
  // time (a paired item would read 256 bytes of each of twice the rows).
  return {tile, H / kUpgateK / 2};
}
__device__ inline uint8_t *upgate_slot(uint8_t *smem, uint32_t item, int slots) {
  return smem + kRingOffset + (item % slots) * kUpgateSlotBytes;
}
static_assert(kUpgateInput + H / 2 + 128 <= kRingOffset);
static_assert(kUpgateInputScale + H / 16 <= kBridgeOffset);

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

// Request one block's quad of routed FC1 weight scales (four K512 pages, 64
// rows) into the given part of a staging buffer.
__device__ inline void stage_routed_quad_scales(uint8_t *dst, KernelArgs const &k, int expert,
                                                int row, int quad_in_block, uint32_t ready) {
  tensor_load_upgate_quad_scales(dst, &k.maps.map[RoutedFc1Scale], row, expert, quad_in_block,
                                 ready);
}
// Request one block's K512 page of values (its 32 gate rows, then its 32 up
// rows: 16 KiB) into half of a slot.
__device__ inline void stage_routed_upgate(uint8_t *half, KernelArgs const &k, int expert, int row,
                                           int k0, uint32_t barrier) {
  // Rank-five traversal keeps adjacent K panels inside each eight-row atom.
  asm volatile(
      "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::"
      "cache_hint [%0],[%1,{%2,%2,%3,%4,%5}],[%6],%7;" ::"r"(smem_address(half)),
      "l"(&k.maps.map[RoutedFc1Value]), "r"(0), "r"(k0 / 256), "r"(row / 8), "r"(expert * 2),
      "r"(barrier), "l"(evict_first_policy())
      : "memory");
}
// Routed down stages each K384 tile compactly: one SW128 K256 panel (16 KiB),
// one SW64 K128 panel (8 KiB) and the raw scale rows (3 KiB), which four
// consumer warps store into the tile's TMEM scale bank with tcgen05.st. Eight
// 27 KiB buffers (the FC2 kernel's ring), so eight of a CTA's twelve FC2
// tiles are requested before the FC1 outputs are read.
constexpr int kDownPanel1 = 16384, kDownScales = kDownPanel1 + 8192, kDownFullStride = 27648;
constexpr int kDownPanels = 2, kDownChunks = I / 64, kDownScaleBytes = 128 * (I / 16);
static_assert(kDownScales + kDownScaleBytes == kDownFullStride && kDownScaleBytes == 6 * 512);
constexpr int kDownSlots = 8, kDownSmemBytes = kRingOffset + kDownSlots * kDownFullStride;
// Routed FC2 value tiles in flight per CTA while the FC1 kernel may still
// be streaming (its slowest CTA gates the FC2 inputs): a CTA that lands as
// FC1 CTAs exit takes little HBM from the FC1 stragglers. Once this CTA's
// consumers have passed griddepcontrol.wait (kFc1DoneBar), the stream is
// bounded only by the buffers.
constexpr int kDownInFlight = 4;
static_assert(kDownInFlight >= 1 && kDownInFlight <= kDownSlots);
static_assert(kDownSmemBytes < 227 * 1024 && kDownFullStride % 1024 == 0);
// TMEM columns of one FC2 tile's weight-scale bank: six K64 groups at four
// columns each (K0..255 in columns 0..15, K256..383 in 16..23).
constexpr int kDownScaleBank = 24;
// An offset beyond every routed ring (FC1 slots and quad scale staging, FC2
// buffers) with 128 + 4 * kMidScaleBytes bytes left before the end of shared
// memory.
constexpr int kRoutedMidStage = 229376;
static_assert(kRoutedMidStage >= kDownSmemBytes &&
              kRoutedMidStage >= kUpgateQuadScale + 2 * kUpgateQuadBytes &&
              kUpgateQuadScale == kRingOffset + kUpgateMegaSlots * kUpgateSlotBytes &&
              kRoutedMidStage + 128 + 4 * kMidScaleBytes <= kSmemBytes);
// Base of the routed FC2 B operands (kDownInput) below the ring.
constexpr int kDownNativeScaleScratch = 1536;
static_assert(1024 + I / 2 + 128 <= kDownNativeScaleScratch);
static_assert(kDownNativeScaleScratch + 6144 <= kRingOffset);

// The FC2 kernel streams its tiles through the kDownSlots compact down
// buffers; a reused buffer acquires its previous MMA's retirement. The
// buffers' own barriers (not the generic Ring's) live below the ring, in the
// routed FC2 CTA's otherwise unused bytes [1024, kDownInput) (with the combine
// staging and the FC2 input scales), so the FC2 kernel needs only
// kFc2SmemBytes and combine CTAs co-reside with it.
constexpr int kDownInputScales = 2560;
constexpr int kOvFull = 2688, kOvEmpty = kOvFull + 64, kOvDone = kOvEmpty + 64,
              kOvLoaded = kOvDone + 64;
static_assert(kOvLoaded + kDownSlots * 8 <= kSmemBytes && kDownSlots * 8 == 64);
// FC2 tiles 0..2 move into free tensor-memory columns as they land (their
// MMAs then read A from TMEM), releasing buffers 0..2 to tiles 8..10: eleven
// of twelve tiles are resident before the FC1 outputs are read. Tile t's K384
// rows occupy columns kDownTmemA + 48t .. +47 (lane r = row r, column
// 8G..8G+7 = K64 group G); a one-shot barrier (one arrival per copying warp)
// publishes them.
constexpr int kDownTmemTiles = 3, kDownTmemA = 336, kDownTmemACols = I / 8;
constexpr int kDownACopied = kOvLoaded + kDownSlots * 8;
// One-shot barrier: a consumer thread of this FC2 CTA has returned from
// griddepcontrol.wait (the FC1 kernel has completed).
constexpr int kFc1DoneBar = kDownACopied + 8;
static_assert(kFc1DoneBar + 8 <= kDownNativeScaleScratch + kDownPanels * 2048);
// The FC2 kernel's dynamic shared memory: the ring (routed) or the shared down
// payload (shared CTAs); every other FC2 byte lies below kRingOffset.
constexpr int kFc2SmemBytes = kDownSmemBytes;
static_assert(kFc2SmemBytes == 224 * 1024 && kSharedGuSmemBytes <= kFc2SmemBytes);
static_assert(kDownTmemA + kDownTmemTiles * kDownTmemACols <= 512);
static_assert(kDownTmemTiles + kDownSlots == 11 && kDownTmemTiles <= 12 - kDownSlots);
// The FC2 buffers cover every FC1 slot and both quad scale buffers.
static_assert(kRingOffset + kDownSlots * kDownFullStride >=
              kUpgateQuadScale + 2 * kUpgateQuadBytes);
// Tile i covers rows 128*(i%3) of this CTA's output chunk for route i/3.
// Tiles [begin, end) of the stream (the first kDownInFlight before the CTA
// startup join, the rest after it).
__device__ inline void produce_down_overlap(uint8_t *smem, KernelArgs const &k, int role, int begin,
                                            int end) {
  int const first = chunk(role) * kChunkRows;
  uint32_t const full = smem_address(smem + kOvFull), empty = smem_address(smem + kOvEmpty);
  uint32_t const done = smem_address(smem + kOvDone);
  uint32_t const loaded = smem_address(smem + kOvLoaded);
  for (int tile = begin; tile < end; ++tile) {
    int const slot = tile % kDownSlots, row = first + (tile % kChunkTiles) * 128;
    int const expert = route_expert(tile / kChunkTiles);
    if (tile >= kDownSlots && tile < kDownSlots + kDownTmemTiles) {
      // Buffers 0..2 are free once tiles 0..2 have moved into tensor memory
      // (kDownACopied: their values were read) and their raw scales were
      // stored into their scale banks (first phase of LOADED). The refill's
      // own scale bank waits for the old tile's MMA (consumer warps 4-7), so
      // tiles 8..10 land without waiting for the FC1 outputs; only tile 11
      // waits for a retired MMA (tile 3's).
      wait_bar(smem_address(smem + kDownACopied), 0);
      wait_bar(loaded + slot * 8, 0);
    } else if (tile >= kDownSlots) {
      wait_bar(empty + slot * 8, ((tile / kDownSlots) - 1) & 1);
    }
    // Bound the value requests in flight while the FC1 kernel may still run:
    // tile t is requested once tile t-kDownInFlight has landed (arrival, not
    // MMA completion) or once the FC1 kernel has completed, whichever comes
    // first. Tile t-kDownInFlight is the only phase of its buffer's FULL
    // issued so far.
    if (tile >= kDownInFlight && tile < kDownSlots + kDownTmemTiles) {
      int const prior = tile - kDownInFlight;
      uint32_t const landed = full + (prior % kDownSlots) * 8, parity = (prior / kDownSlots) & 1;
      while (!test_bar(smem_address(smem + kFc1DoneBar), 0) && !test_bar(landed, parity)) {
      }
    }
    uint8_t *page = smem + kRingOffset + slot * kDownFullStride;
    expect_bytes(done + slot * 8, kDownScaleBytes);
    bulk_load_ef(page + kDownScales, k.a.routed_fc2_sf + (size_t(expert) * H + row) * (I / 16),
                 kDownScaleBytes, done + slot * 8);
    expect_bytes(full + slot * 8, kDownScales);
    tensor_load_fc2_panel(page, &k.maps.routed_fc2_full, 0, expert * H + row, full + slot * 8);
    tensor_load_fc2_panel(page + kDownPanel1, &k.maps.routed_fc2_k128, 128, expert * H + row,
                          full + slot * 8);
  }
}

} // namespace moe_b1::kernels
