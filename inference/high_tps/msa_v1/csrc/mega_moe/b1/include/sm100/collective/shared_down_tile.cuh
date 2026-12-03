#pragma once
#include "include/sm100/common/shared_tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b1::kernels {
// Shared down holds all four of the CTA's complete K384 weight tiles at once,
// one per ring slot. The weights and their raw scales depend on no stage of
// this invocation, so they are requested as soon as the shared up/gate ring
// retires, before the cross-CTA up/gate hand-off; only the shared
// intermediate (B operand) and its scales wait for the twelve publications.
// Each output tile accumulates into its own TMEM columns and preserves the
// K-page MMA order.
constexpr int kSharedDownWBytes = kSharedPanels * 16384;
static_assert(kSharedTiles == kSlots, "one ring slot per shared down tile");
constexpr int kSharedDownB = kSharedTiles * kSharedDownWBytes;
constexpr int kSharedDownRaw = kSharedDownB + kSharedPanels * 1024;
// Raw UE8M0 weight scales of the CTA's rows: one byte per K32 group.
constexpr int kSharedScaleRow = I / 32;
constexpr int kSharedDownPayloadBytes = kSharedDownRaw + kSharedRows * kSharedScaleRow;
static_assert(kSharedDownPayloadBytes <= kSmemBytes - kRingOffset && kSharedDownRaw % 16 == 0);
static_assert((kSharedRows * kSharedScaleRow) % 16 == 0 && (T * kSharedScaleRow) % 16 == 0);
constexpr int kSharedDownInputScale = kBridgeOffset;
static_assert(kSharedDownInputScale + T * kSharedScaleRow <= kRingOffset);

// Each output tile owns one scale bank of four columns per K128 panel for
// this invocation. The kSharedTiles banks and the common input scales fit in
// the 128 columns below the accumulators (kSharedDownAccBase).
constexpr int kSharedDownTmemColumns = 128;
constexpr int kSharedDownBank = 4 * kSharedPanels;
constexpr int kSharedDownScaleBase = 8;
constexpr int kSharedDownInputScaleBase = kSharedDownScaleBase + kSharedTiles * kSharedDownBank;
static_assert(kSharedDownInputScaleBase + kSharedDownBank <= kSharedDownTmemColumns);
// Output tile t accumulates in columns kSharedDownAccBase + 8t, beyond the
// scale banks and beyond every shared up/gate accumulator.
constexpr int kSharedDownAccBase = 128;
static_assert(kSharedDownAccBase >= kSharedDownTmemColumns &&
              kSharedDownAccBase + kSharedTiles * 8 <= kSharedGuTmemColumns);

__device__ inline void store_down_scale8(uint32_t address, uint32_t x0, uint32_t y0, uint32_t z0,
                                         uint32_t w0, uint32_t x1, uint32_t y1, uint32_t z1,
                                         uint32_t w1) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 "
               "[%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address),
               "r"(x0), "r"(y0), "r"(z0), "r"(w0), "r"(x1), "r"(y1), "r"(z1), "r"(w1)
               : "memory");
}

__device__ __forceinline__ bool down_elect_one() {
  uint32_t one;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\t"
               "selp.u32 %0,1,0,p;\n\t}"
               : "=r"(one)::"memory");
  return one != 0;
}

__device__ inline void issue_down_tile(Context const &c, uint32_t a_base, uint32_t b_base,
                                       int tile) {
  // One fused asm block: 12 ordered block-scale MMAs with running 64-bit
  // descriptor adds, four immediate instruction descriptors, and two
  // predicates hoisted out of the chain.
  static_assert(kSharedPanels == 3);
  constexpr uint64_t upper = 0x4000404000000000ull;
  uint32_t const a_tile = a_base + uint32_t(tile) * (kSharedDownWBytes / 16);
  uint32_t const accumulator = c.tmem + kSharedDownAccBase + tile * 8;
  uint64_t const ad0 = upper | uint64_t(a_tile);
  uint64_t const bd0 = upper | uint64_t(b_base);
  uint32_t const sfa0 = c.tmem + kSharedDownScaleBase + tile * kSharedDownBank;
  uint32_t const sfb0 = c.tmem + kSharedDownInputScaleBase;
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  asm volatile("{\n\t"
               ".reg .pred pf,pt;\n\t"
               ".reg .b64 ad,bd;\n\t"
               ".reg .b32 sa,sb,d0,d1,d2,d3;\n\t"
               "setp.eq.b32 pf,1,0;\n\t"
               "setp.ne.b32 pt,1,0;\n\t"
               "mov.b32 d0,0x08820000;\n\t"
               "mov.b32 d1,0x28820010;\n\t"
               "mov.b32 d2,0x48820020;\n\t"
               "mov.b32 d3,0x68820030;\n\t"
               "mov.b64 ad,%1;\n\t"
               "mov.b64 bd,%2;\n\t"
               "mov.b32 sa,%3;\n\t"
               "mov.b32 sb,%4;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d0,[sa],[sb],pf;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d1,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d2,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d3,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,1018;\n\t"
               "add.u64 bd,bd,58;\n\t"
               "add.u32 sa,sa,4;\n\t"
               "add.u32 sb,sb,4;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d0,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d1,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d2,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d3,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,1018;\n\t"
               "add.u64 bd,bd,58;\n\t"
               "add.u32 sa,sa,4;\n\t"
               "add.u32 sb,sb,4;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d0,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d1,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d2,[sa],[sb],pt;\n\t"
               "add.u64 ad,ad,2;\n\t"
               "add.u64 bd,bd,2;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0],ad,bd,d3,[sa],[sb],pt;\n\t"
               "}" ::"r"(accumulator),
               "l"(ad0), "l"(bd0), "r"(sfa0), "r"(sfb0)
               : "memory");
}

__device__ inline void load_down_full(void *dst, CUtensorMap const *map, int row,
                                      uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint "
               "[%0],[%1,{%5,%2,%3}],[%4],%6;" ::"r"(smem_address(dst)),
               "l"(map), "r"(row), "r"(0), "r"(barrier), "r"(0), "l"(evict_first_policy())
               : "memory");
}

__device__ inline void prefetch_down_full(CUtensorMap const *map, int row) {
  int const zero = 0;
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0,{%1,%2,%3}];" ::"l"(map),
               "r"(zero), "r"(row), "r"(zero)
               : "memory");
}

__device__ inline void store_down_scale4(uint32_t address, uint32_t x, uint32_t y, uint32_t z,
                                         uint32_t w) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 "
               "[%0], {%1,%2,%3,%4};" ::"r"(address),
               "r"(x), "r"(y), "r"(z), "r"(w)
               : "memory");
}

__device__ inline void stage_down_scales(Context const &c, uint8_t const *raw,
                                         uint8_t const *input_scales, int tile) {
  int const lane = c.producer.ptid & 31;
  uint32_t const partition = uint32_t(c.producer.ptid / 32) << 21;
  auto weight = [&](int m, int p) {
    return *reinterpret_cast<uint32_t const *>(raw + (tile * 128 + m) * kSharedScaleRow + p * 4);
  };
  auto input = [&](int p) {
    return lane < T
               ? *reinterpret_cast<uint32_t const *>(input_scales + lane * kSharedScaleRow + p * 4)
               : 0u;
  };
  uint32_t const bank = c.tmem + partition + kSharedDownScaleBase + tile * kSharedDownBank;
  uint32_t const inputs = c.tmem + partition + kSharedDownInputScaleBase;
  // Panels 0 and 1 share one eight-column copy; panel 2 uses four columns.
  store_down_scale8(bank, weight(lane, 0), weight(lane + 32, 0), weight(lane + 64, 0),
                    weight(lane + 96, 0), weight(lane, 1), weight(lane + 32, 1),
                    weight(lane + 64, 1), weight(lane + 96, 1));
  store_down_scale4(bank + 8, weight(lane, 2), weight(lane + 32, 2), weight(lane + 64, 2),
                    weight(lane + 96, 2));
  if (tile == 0) {
    store_down_scale8(inputs, input(0), 0, 0, 0, input(1), 0, 0, 0);
    store_down_scale4(inputs + 8, input(2), 0, 0, 0);
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ inline void produce_shared_down_tile(Context &c, KernelArgs const &k, int role) {
  auto &prod = c.producer;
  uint8_t *buf = prod.ring.payload;
  int const first_row = (role - kRouted) * kSharedRows;
  // Shared up/gate and shared down reuse this allocation. Retire every prior
  // ring slot (items 16..19 reuse slots 0..3) before overlaying the payload.
  // Most producer threads return from up/gate issue at once; the producer
  // barrier orders every thread after the three issuing roles, which each
  // acquired item 12+i only after item 8+i retired. Slot i's EMPTY has then
  // completed at least three phases, so parity one names item 12+i exactly.
  producer_sync();
  uint32_t const weight_scales = prod.ring.loaded, input_scales_ready = prod.ring.loaded + 8;
  // Tile t's 48 KiB lie inside up/gate slots t-1..t (slot bytes 55296), and
  // the raw scales after the tiles inside slot 3: thread 0 requests each tile
  // as soon as slot t's final up/gate use retires, so the weight stream
  // continues through the up/gate tail instead of pausing for the last slot.
  static_assert(kSharedTiles == kSlots && kSharedDownWBytes <= kSharedGuSlotBytes &&
                kSharedDownRaw >= 3 * kSharedGuSlotBytes &&
                kSharedDownPayloadBytes <= 4 * kSharedGuSlotBytes);
#pragma unroll
  for (int i = 0; i < kSlots; ++i) {
    uint32_t next = prod.item + uint32_t(i);
    wait_bar(prod.ring.empty + (next & 3) * 8, ((next >> 2) & 1) ^ 1);
    if (prod.ptid == 0) {
      // Weights and their raw scales: no dependency on this invocation's
      // up/gate stage. Tile t joins slot t's FULL; slot 0 also expects the
      // shared intermediate requested after the hand-off below.
      uint32_t const full = prod.ring.full + ((prod.item + uint32_t(i)) & 3) * 8;
      expect_page(full, kSharedDownWBytes + (i == 0 ? kSharedPanels * 1024 : 0));
      load_down_full(buf + i * kSharedDownWBytes, &k.maps.map[SharedFc2Value], first_row + i * 128,
                     full);
      if (i == kSlots - 1) {
        expect_bytes(weight_scales, kSharedRows * kSharedScaleRow);
        bulk_load_ef(buf + kSharedDownRaw, k.a.shared_fc2_sf + size_t(first_row) * kSharedScaleRow,
                     kSharedRows * kSharedScaleRow, weight_scales);
      }
    }
  }
  // One poller per shared up/gate publication; the producer barrier extends
  // the gpu-scope acquires to every producer thread.
  if (prod.ptid < kShared)
    wait_local(k.a, kGuReady, kRouted + prod.ptid, c.local_epoch);
  producer_sync();
  if (prod.ptid == 0) {
    expect_bytes(input_scales_ready, T * kSharedScaleRow);
    bulk_load(c.smem + kSharedDownInputScale, k.a.shared_mid_sf, T * kSharedScaleRow,
              input_scales_ready);
    load_down_full(buf + kSharedDownB, &k.maps.map[SharedMidValue], 0,
                   prod.ring.full + (prod.item & 3) * 8);
  }
  // Every producer thread acquires both scale transfers itself before it
  // reads them; each tile owns a scale bank disjoint from every other tile.
  wait_bar(weight_scales, 0);
  wait_bar(input_scales_ready, 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint8_t const *raw = buf + kSharedDownRaw;
  uint8_t const *input_scales = c.smem + kSharedDownInputScale;
  for (int tile = 0; tile < kSharedTiles; ++tile) {
    stage_down_scales(c, raw, input_scales, tile);
    prod.publish();
  }
}

__device__ inline void consume_shared_down_tile(Context &c, Args const &a, int role) {
  auto &con = c.consumer;
  uint8_t const *buf = con.ring.payload;
  uint32_t const a_base = uint32_t(shared_tc::value_desc(buf));
  uint32_t const b_base = uint32_t(shared_tc::value_desc(buf + kSharedDownB));
  uint32_t const done = con.ring.done;
  if (c.tid < 32 && down_elect_one()) {
#pragma unroll 1
    for (int tile = 0; tile < kSharedTiles; ++tile) {
      uint32_t const item = con.item + uint32_t(tile);
      // FULL carries the tile's weights (and for tile 0 the shared
      // intermediate) plus the producers' TMEM scale staging.
      wait_bar(con.ring.full + (item & 3) * 8, (item >> 2) & 1);
      issue_down_tile(c, a_base, b_base, tile);
    }
    // One commit tracks completion of every MMA of this single issuer.
    shared_tc::commit(done);
  }
  if (c.tid < 128) {
    wait_bar(done, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    int const row = (role - kRouted) * kSharedRows + c.tid;
#pragma unroll 1
    for (int tile = 0; tile < kSharedTiles; ++tile) {
      float v[8];
      shared_tc::load_acc8(c.tmem + (uint32_t(c.tid / 32) << 21) + kSharedDownAccBase + tile * 8,
                           v);
#pragma unroll
      for (int t = 0; t < T; ++t)
        c.shared_down[size_t(t) * H + row + tile * 128] = v[t];
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  // Publish readiness for the in-kernel combine.
  publish_local(c, a, kDownReady, role);
}
} // namespace mega_moe_b1::kernels
