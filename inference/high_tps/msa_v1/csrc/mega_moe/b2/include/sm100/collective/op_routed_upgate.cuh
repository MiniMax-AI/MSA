#pragma once
#include "include/sm100/collective/expert_body.cuh"
#include "include/sm100/collective/op_router_pack.cuh"
namespace mega_moe_b2::kernels {
// Refill all input scale words for this invocation. N8 addresses one scale
// live column per K64 contraction at the legal two-column spacing; TMEM lane
// l holds the scales of B row l, i.e. unit l & 1's (both lane parities in
// each of the four TMEM lane groups).
// The scales were written to kUpgateInputScale by quantize_upgate_input,
// whose join orders them before these loads.
__device__ inline void upgate_input_scales(Context const &c) {
  uint32_t lane_group = uint32_t(c.tid / 32) << 21;
  auto sf = reinterpret_cast<uint32_t const *>(c.smem + kUpgateInputScale + (c.tid & 1) * (H / 16));
  // One store at a time: unrolled, the 96 scale loads stay live together and spill.
#pragma unroll 1
  for (int g = 0; g < H / 64; g += 16) {
    uint32_t address = c.tmem + kUpgateInputScaleColumn + g * 2 + lane_group;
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

// Non-swizzled K-major B descriptor over the interleaved two-unit input: the
// eight rows of a core matrix are 16 bytes apart and its two K32 chunks
// 32 bytes apart, so N column u reads unit u's chunks.
__device__ __forceinline__ uint64_t interleaved_input_desc(void const *p) {
  return shared_tc::desc_encode(shared_tc::smem_addr(p)) | (shared_tc::desc_encode(32) << 16) |
         (shared_tc::desc_encode(8 * 16) << 32) | (1ull << 46);
}
__device__ inline void upgate_issue(uint8_t const *page, uint32_t base, int kpage,
                                    uint8_t const *input, int slot, int tile) {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Column u is unit u's result for accumulator lanes 64u..64u+63 (the tile's
  // rows of unit u). The other N columns read finite neighbouring input bytes
  // and are never read back.
  uint64_t db = interleaved_input_desc(input + kpage * kUnits * (kUpgateK / 2));
  constexpr uint32_t descriptor = (1u << 7) | (1u << 10) | (1u << 17) | (1u << 27);
  uint32_t acc = base + uint32_t(tile) * 8;
#pragma unroll
  for (int g = 0; g < kUpgateK / 64; ++g) {
    uint64_t da = shared_tc::value_desc(page + (g / 4) * 1024);
    da = (da & ~(0x3fffull << 32)) | (shared_tc::desc_encode((kUpgateK / 256) * 1024) << 32);
    da += (g & 3) * 2;
    uint32_t sfa = base + kUpgateWeightScaleColumn + slot * kUpgateScaleWidth + g * 4,
             sfb = base + kUpgateInputScaleColumn + (kpage * (kUpgateK / 64) + g) * 2;
    asm volatile("{ .reg .pred acc; setp.ne.b32 acc,%6,0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                 "[%0],%1,%2,%3,[%4],[%5],acc; }" ::"r"(acc),
                 "l"(da), "l"(db + g * 4), "r"(descriptor), "r"(sfa), "r"(sfb),
                 "r"(int(kpage != 0 || g != 0))
                 : "memory");
  }
}

// The mapped path uses a producer warp for issue, so all four TMEM reader
// warps are available for epilogues while later weight pages are in flight.
__device__ inline void routed_upgate_mapped_issue(Context &c) {
  constexpr int pages = H / kUpgateK;
  if (down_elect_one()) {
    wait_bar(smem_address(c.smem + kUpgateScalesBar), 0);
    uint32_t const full = smem_address(c.smem + kUpgateFull);
    uint32_t const empty = smem_address(c.smem + kUpgateEmpty);
    uint32_t const ready = smem_address(c.smem + kUpgateTileReady);
    for (uint32_t item = 0; item < uint32_t(kFc1Tiles * pages); ++item) {
      Fc1Item const it = fc1_item(item);
      int const slot = int(fc1_slot(item)), tile = it.tile;
      wait_bar(full + slot * 8, fc1_use(item) & 1);
      upgate_issue(upgate_slot(c.smem, item), c.tmem, it.page, c.smem + kUpgateInput, slot, tile);
      // EMPTY retires all value/scale readers. READY independently
      // publishes the complete tile to its four physical owner warps.
      shared_tc::commit(empty + slot * 8);
      if (it.page == pages - 1)
        shared_tc::commit(ready + tile * 8);
    }
  }
}

// FC1 weight scales reach TMEM without the tensor-core copy path: each of four
// consumer warps (one per TMEM lane quarter) reads the staged quad scales and
// stores its quarter's replica of the slot's scale bank with tcgen05.st, so
// the tensor pipe executes only MMAs. Quarter lane L, column G * 4 + C holds
// row L + 32C's four UE4M3 codes of K64 group G, the layout the replicating
// 32x128b.warpx4 copy of a native panel produces.
constexpr int kUpgateStFormatters = 4;
__device__ inline void routed_upgate_st_format(Context const &c) {
  constexpr int pages = H / kUpgateK, nb = kUpgateQuadBuffers;
  static_assert(kUpgateK == 512 && kUpgateQuadItems == 4 && kUpgateScaleWidth == 32 &&
                2 * kUnits * kFc1TileChannels == 128);
  int const lane = c.tid & 31;
  uint32_t const quarter = uint32_t((c.tid / 32) & 3) << 21;
  uint32_t const full = smem_address(c.smem + kUpgateFull);
  for (uint32_t item = 0; item < uint32_t(kFc1Tiles * pages); ++item) {
    Fc1Item const it = fc1_item(item);
    int const qb = it.quad % nb;
    if (it.page % kUpgateQuadItems == 0)
      wait_bar(smem_address(c.smem + kUpgateQuadReady) + qb * 8, (it.quad / nb) & 1);
    // The slot's previous MMA must have completed before its bank is rewritten.
    wait_bar(smem_address(c.smem + kUpgateEmpty) + fc1_slot(item) * 8, (fc1_use(item) & 1) ^ 1);
    uint8_t const *const q = c.smem + kUpgateQuadScale + qb * kUpgateQuadBytes;
    // Row m's 128-byte quad segment holds four items' 32-byte slices; this
    // item's K256 halves are 16-byte chunks 2j and 2j+1, placed by the SW128
    // swizzle.
    int const chunk0 = 2 * (it.page % kUpgateQuadItems);
    uint4 w[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int const m = lane + r * 32;
#pragma unroll
      for (int piece = 0; piece < 2; ++piece)
        w[r][piece] =
            *reinterpret_cast<uint4 const *>(q + m * 128 + (((chunk0 + piece) ^ (m & 7)) << 4));
    }
    // The quad's last item: release its staging buffer (all four warps).
    if (it.page % kUpgateQuadItems == kUpgateQuadItems - 1) {
      __syncwarp();
      if (lane == 0)
        arrive_bar(smem_address(c.smem + kUpgateQuadFree) + qb * 8);
    }
    uint32_t v[32];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        uint4 const x = w[r][g / 4];
        v[g * 4 + r] = (g & 3) == 0 ? x.x : (g & 3) == 1 ? x.y : (g & 3) == 2 ? x.z : x.w;
      }
    }
    uint32_t const address =
        c.tmem + quarter + kUpgateWeightScaleColumn + fc1_slot(item) * kUpgateScaleWidth;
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
      arrive_bar(full + fc1_slot(item) * 8);
  }
}

// NVFP4 quantization of one routed FC1 output, staging each code and scale
// byte for the FC1->FC2 records (their only consumer).
// Channel bases (slab and tile) are multiples of 16, so the staged index li
// has the parity and 16-alignment of the global channel index.
static_assert(kSlabChannels % 16 == 0 && kFc1TileChannels % 16 == 0);
__device__ inline void quant_routed_staged(float v, uint8_t *code_stage, uint8_t *scale_stage,
                                           int li) {
  float amax = group_max(fabsf(v), 16);
  uint8_t s = m3::to_e4m3(fminf(amax * (1.f / 6.f), 448.f));
  float scale = m3::e4m3(s), inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
  if (!(scale > 0.f))
    inv = 0.f;
  float q = v * inv, next = __shfl_down_sync(0xffffffffu, q, 1, 16);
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
  // Each unit's FC1 alpha is requested once, before the first tile's
  // accumulator is ready, so the last tile's epilogue never waits on it.
  float alpha[kUnits] = {};
  if (c.tid < 64) {
    wait_routes();
#pragma unroll
    for (int u = 0; u < kUnits; ++u)
      alpha[u] = a.fc1_alpha[route_expert(u, selected(role))];
  }
  // Record block of unit u: 48 code bytes, then six scale bytes, then six
  // zero pad bytes, at kRoutedMidStage + u * kRoutedMidStageStride.
  static_assert(kMidParts * 12 <= kRoutedMidStageStride &&
                kRoutedMidStage + kUnits * kRoutedMidStageStride <= kRingOffset);
  if (c.tid < kUnits * (kMidParts * 12 - kMidCodeBytes - kMidScaleBytes)) {
    int const u = c.tid / (kMidParts * 12 - kMidCodeBytes - kMidScaleBytes),
              j = c.tid % (kMidParts * 12 - kMidCodeBytes - kMidScaleBytes);
    c.smem[kRoutedMidStage + u * kRoutedMidStageStride + kMidCodeBytes + kMidScaleBytes + j] = 0;
  }
  // Tiles complete in channel order; tile t holds channels 32t..32t+31 of the
  // slab for both units (accumulator lanes 64u..64u+31 unit u's gate rows,
  // 64u+32..64u+63 its up rows, N column u its token).
  static_assert(kFc1Tiles == 3 && kFc1TileChannels == 32 && kUnits == 2);
  for (int tile = 0; tile < kFc1Tiles; ++tile) {
    wait_bar(smem_address(c.smem + kUpgateTileReady) + tile * 8, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // Lane l belongs to unit l / 64, whose products are N column l / 64.
    uint32_t const address = c.tmem + tile * 8 + c.tid / 64 + (uint32_t(c.tid / 32) << 21);
    float value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(value)
                 : "r"(address)
                 : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    c.bridge[tile * 128 + c.tid] = value;
    asm volatile("bar.sync 3,128;" ::: "memory");
    if (c.tid < 64) {
      // Warp u forms unit u's 32 channels of this tile.
      int const u = c.tid / 32, ch = c.tid & 31;
      uint8_t *const stage = c.smem + kRoutedMidStage + u * kRoutedMidStageStride;
      float const al = u ? alpha[1] : alpha[0];
      float const h = gated(c.bridge[tile * 128 + u * 64 + ch] * al,
                            c.bridge[tile * 128 + u * 64 + 32 + ch] * al);
      quant_routed_staged(h, stage + tile * (kFc1TileChannels / 2),
                          stage + kMidCodeBytes + tile * (kFc1TileChannels / 16), ch);
    }
    if (tile == kFc1Tiles - 1) {
      // Publish both units' 60-byte output blocks as five epoch-tagged
      // records each; the token's FC2 CTAs read data and readiness in one
      // round trip.
      asm volatile("bar.sync 3,128;" ::: "memory");
      if (c.tid < kUnits * kMidParts) {
        int const u = c.tid / kMidParts, part = c.tid % kMidParts;
        uint32_t const *w = reinterpret_cast<uint32_t const *>(
            c.smem + kRoutedMidStage + u * kRoutedMidStageStride + part * 12);
        record_store_words(routed_mid_record(a, route(role, u), slab(role), part), w[0], w[1], w[2],
                           c.local_epoch);
      }
    }
  }
}

__device__ inline void op_routed_upgate(Context &c, Args const &a, int role) {
  static_assert(128 + kUpgateStFormatters * 32 == kConsumers);
  if (c.tid < 128)
    routed_upgate_mapped_epilogue(c, a, role);
  else
    routed_upgate_st_format(c);
  // FC2 inputs travel as records. This join retires FC1's TMEM banks and
  // shared input before the FC2 formatter warps enter.
  consumer_sync();
}
} // namespace mega_moe_b2::kernels
