#pragma once
#include "include/sm100/collective/expert_body.cuh"
#include "include/sm100/collective/op_router_pack.cuh"
namespace mega_moe_b1::kernels {
// Refill all input scale words for this invocation. N8 addresses one scale
// live column per K64 contraction at the legal two-column spacing, duplicated
// across the four TMEM lane groups.
// The scales were written to kUpgateInputScale by quantize_upgate_input,
// whose join orders them before these loads.
__device__ inline void upgate_input_scales(Context const &c) {
  uint32_t lane_group = uint32_t(c.tid / 32) << 21;
  auto sf = reinterpret_cast<uint32_t const *>(c.smem + kUpgateInputScale);
  for (int g = 0; g < H / 64; g += 16) {
    uint32_t address = c.tmem + 24 + g * 2 + lane_group;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
                 "{%1,%17,%2,%17,%3,%17,%4,%17,%5,%17,%6,%17,%7,%17,%8,%17,"
                 "%9,%17,%10,%17,%11,%17,%12,%17,%13,%17,%14,%17,%15,%17,%16,%17};" ::"r"(address),
                 "r"(sf[g]), "r"(sf[g + 1]), "r"(sf[g + 2]), "r"(sf[g + 3]), "r"(sf[g + 4]),
                 "r"(sf[g + 5]), "r"(sf[g + 6]), "r"(sf[g + 7]), "r"(sf[g + 8]), "r"(sf[g + 9]),
                 "r"(sf[g + 10]), "r"(sf[g + 11]), "r"(sf[g + 12]), "r"(sf[g + 13]),
                 "r"(sf[g + 14]), "r"(sf[g + 15]), "r"(0)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ inline void upgate_issue(uint8_t const *page, uint32_t base, int kpage,
                                    uint8_t const *input, int slot, int tile) {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Only N0 is a public result for this token-owned CTA. A non-swizzled
  // descriptor reads its two K32 byte vectors directly from the input prefix.
  // The other seven N columns read initialized shifted/padded input bytes.
  uint64_t db = shared_tc::scale_desc(input + kpage * (kUpgateK / 2));
  constexpr uint32_t descriptor = (1u << 7) | (1u << 10) | (1u << 17) | (1u << 27);
  uint32_t acc = base + uint32_t(tile) * 8;
#pragma unroll
  for (int g = 0; g < kUpgateK / 64; ++g) {
    uint64_t da = shared_tc::value_desc(page + (g / 4) * 1024);
    da = (da & ~(0x3fffull << 32)) | (shared_tc::desc_encode((kUpgateK / 256) * 1024) << 32);
    da += (g & 3) * 2;
    uint32_t sfa = base + 216 + slot * kUpgateScaleWidth + g * 4,
             sfb = base + 24 + (kpage * (kUpgateK / 64) + g) * 2;
    asm volatile("{ .reg .pred acc; setp.ne.b32 acc,%6,0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                 "[%0],%1,%2,%3,[%4],[%5],acc; }" ::"r"(acc),
                 "l"(da), "l"(db + g * 2), "r"(descriptor), "r"(sfa), "r"(sfb),
                 "r"(int(kpage != 0 || g != 0))
                 : "memory");
  }
}

// The mapped path uses a producer warp for issue, so all four TMEM reader
// warps are available for epilogues while later weight pages are in flight.
__device__ inline void routed_upgate_mapped_issue(Context &c) {
  constexpr int pages = H / kUpgateK, slots = kUpgateMegaSlots;
  if (down_elect_one()) {
    wait_bar(smem_address(c.smem + kUpgateScalesBar), 0);
    uint32_t const full = smem_address(c.smem + kUpgateFull);
    uint32_t const empty = smem_address(c.smem + kUpgateEmpty);
    uint32_t const ready = smem_address(c.smem + kUpgateTileReady);
    uint32_t item = 0;
    for (int tile = 0; tile < kRoutedTiles; ++tile)
      for (int page = 0; page < pages; ++page, ++item) {
        int const slot = item % slots;
        wait_bar(full + slot * 8, (item / slots) & 1);
        upgate_issue(upgate_slot(c.smem, item, slots), c.tmem, page, c.smem + kUpgateInput, slot,
                     tile);
        // EMPTY retires all value/scale readers. READY independently
        // publishes the complete tile to its four physical owner warps.
        shared_tc::commit(empty + slot * 8);
        if (page == pages - 1)
          shared_tc::commit(ready + tile * 8);
      }
  }
  c.producer.item += kRoutedTiles * (H / 256);
}

// FC1 weight scales reach TMEM without the tensor-core copy path: each of four
// consumer warps (one per TMEM lane quarter) reads the staged quad scales and
// stores its quarter's replica of the slot's scale bank with tcgen05.st, so
// the tensor pipe executes only MMAs. Quarter lane L, column G * 4 + C holds
// row L + 32C's four UE4M3 codes of K64 group G (rows 96..127 are padding:
// their accumulator lanes are never read), exactly the layout the replicating
// 32x128b.warpx4 copy of a native panel produces.
constexpr int kUpgateStFormatters = 4;
__device__ inline void routed_upgate_st_format(Context const &c) {
  constexpr int pages = H / kUpgateK, slots = kUpgateMegaSlots;
  static_assert(kUpgateK == 512 && kUpgateQuadItems == 4 && kUpgateScaleWidth == 32);
  int const lane = c.tid & 31;
  uint32_t const quarter = uint32_t((c.tid / 32) & 3) << 21;
  uint32_t const full = smem_address(c.smem + kUpgateFull);
  for (uint32_t item = 0; item < kRoutedTiles * pages; ++item) {
    uint32_t const quad = item / kUpgateQuadItems;
    if (item % kUpgateQuadItems == 0)
      wait_bar(smem_address(c.smem + kUpgateQuadReady) + (quad & 1) * 8, (quad >> 1) & 1);
    // The slot's previous MMA must have completed before its bank is rewritten.
    wait_bar(smem_address(c.smem + kUpgateEmpty) + (item % slots) * 8, ((item / slots) & 1) ^ 1);
    uint8_t const *const q =
        c.smem + kUpgateQuadScale + ((item / kUpgateQuadItems) & 1) * kUpgateQuadBytes;
    int const chunk0 = 2 * int(item % kUpgateQuadItems);
    uint4 w[3][2];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      int const m = lane + r * 32;
#pragma unroll
      for (int piece = 0; piece < 2; ++piece)
        w[r][piece] =
            *reinterpret_cast<uint4 const *>(q + m * 128 + (((chunk0 + piece) ^ (m & 7)) << 4));
    }
    // The quad's last item: release its staging buffer (all formatter warps).
    if (item % kUpgateQuadItems == kUpgateQuadItems - 1) {
      __syncwarp();
      if (lane == 0)
        arrive_bar(smem_address(c.smem + kUpgateQuadFree) + ((item / kUpgateQuadItems) & 1) * 8);
    }
    uint32_t v[32];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#pragma unroll
      for (int r = 0; r < 3; ++r) {
        uint4 const x = w[r][g / 4];
        v[g * 4 + r] = (g & 3) == 0 ? x.x : (g & 3) == 1 ? x.y : (g & 3) == 2 ? x.z : x.w;
      }
      v[g * 4 + 3] = 0u;
    }
    uint32_t const address = c.tmem + quarter + 216 + (item % slots) * kUpgateScaleWidth;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
                 "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
                 "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
                 "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
                 "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
                 "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]),
                 "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
                 "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
                 : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncwarp();
    if (lane == 0)
      arrive_bar(full + (item % slots) * 8);
  }
}
// NVFP4 quantization of one routed FC1 output, staging each code and scale
// byte for the FC1->FC2 records (their only consumer). Lanes without a
// channel (store is false) only complete their sixteen-lane shuffle group.
// Channel bases (slab and tile) are multiples of 16, so the staged index li
// has the parity and 16-alignment of the global channel index.
static_assert(kSlabChannels % 16 == 0 && kRoutedTileRows % 16 == 0);
__device__ inline void quant_routed_staged(float v, uint8_t *code_stage, uint8_t *scale_stage,
                                           int li, bool store) {
  float amax = group_max(fabsf(v), 16);
  uint8_t s = m3::to_e4m3(fminf(amax * (1.f / 6.f), 448.f));
  float scale = m3::e4m3(s), inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
  if (!(scale > 0.f))
    inv = 0.f;
  float q = v * inv, next = __shfl_down_sync(0xffffffffu, q, 1, 16);
  if (!store)
    return;
  if (!(li & 1))
    code_stage[li / 2] = pack_fp4(q, next);
  if (!(li & 15))
    scale_stage[li / 16] = s;
}
__device__ inline void routed_upgate_mapped_epilogue(Context &c, Args const &a, int role) {
  quantize_upgate_input(c, a, role);
  upgate_input_scales(c);
  if (c.tid == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    arrive_bar(smem_address(c.smem + kUpgateScalesBar));
  }
  int const r = route(role);
  // The route's FC1 alpha is requested once, before the first tile's
  // accumulator is ready, so the last tile's epilogue never waits on it.
  float alpha = 0.f;
  if (c.tid < 64) {
    wait_routes();
    alpha = a.fc1_alpha[route_expert(selected(role))];
  }
  // Record block: 48 code bytes, then six scale bytes, then six zero pad bytes.
  uint8_t *const stage = c.smem + kRoutedMidStage;
  if (c.tid < kMidParts * 12 - kMidCodeBytes - kMidScaleBytes)
    stage[kMidCodeBytes + kMidScaleBytes + c.tid] = 0;
  for (int tile = 0; tile < kRoutedTiles; ++tile) {
    wait_bar(smem_address(c.smem + kUpgateTileReady) + tile * 8, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint32_t const address = c.tmem + tile * 8 + (uint32_t(c.tid / 32) << 21);
    float value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(value)
                 : "r"(address)
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    c.bridge[tile * 128 + c.tid] = value;
    asm volatile("bar.sync 3,128;" ::: "memory");
    if (c.tid < 64) {
      // Accumulator lanes 0..47 hold the gate rows and 48..95 the up rows.
      bool const valid = c.tid < kRoutedTileRows;
      float const h = valid ? gated(c.bridge[tile * 128 + c.tid] * alpha,
                                    c.bridge[tile * 128 + c.tid + kRoutedTileRows] * alpha)
                            : 0.f;
      quant_routed_staged(h, stage + tile * (kRoutedTileRows / 2),
                          stage + kMidCodeBytes + tile * (kRoutedTileRows / 16), c.tid, valid);
    }
  }
  // Publish the 60-byte output block as five epoch-tagged records; the
  // token's FC2 CTAs read data and readiness in one round trip.
  asm volatile("bar.sync 3,128;" ::: "memory");
  if (c.tid < kMidParts) {
    uint32_t const *w = reinterpret_cast<uint32_t const *>(stage + c.tid * 12);
    record_store_words(routed_mid_record(a, r, slab(role), c.tid), w[0], w[1], w[2], c.local_epoch);
  }
}

__device__ inline void op_routed_upgate(Context &c, Args const &a, int role) {
  static_assert(128 + kUpgateStFormatters * 32 == kConsumers);
  if (c.tid < 128) {
    routed_upgate_mapped_epilogue(c, a, role);
  } else {
    routed_upgate_st_format(c);
    // Warps 4..7 enter routed FC2 once every FC1 MMA has completed (tile 1's
    // final commit covers all of them): FC1's TMEM scale banks and input
    // operand are retired, so the FC2 scale stores start before the FC1
    // epilogue's record stores. The epilogue warps' FC2 record intake orders
    // their own FC1 accumulator reads before the FC2 MMAs (bar.sync 3 with
    // tcgen05 fences).
    wait_bar(smem_address(c.smem + kUpgateTileReady) + 8, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
}
} // namespace mega_moe_b1::kernels
