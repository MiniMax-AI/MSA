#pragma once
#include "include/sm100/collective/expert_body.cuh"
namespace moe_b1::kernels {
// The call's expert-grouped FC1 schedule (see kUpgateBlockChannels).
struct UpgateBlock {
  int expert, row;
  uint32_t mask;
};
__device__ __forceinline__ int upgate_block_count(uint8_t const *smem) {
  return reinterpret_cast<int const *>(smem + kUpgateSched)[0];
}
__device__ __forceinline__ UpgateBlock upgate_block(uint8_t const *smem, int j) {
  int const *const w = reinterpret_cast<int const *>(smem + kUpgateSched) + 4 + 4 * j;
  return {w[0], w[1], uint32_t(w[2])};
}
// Producer warp 0, after its griddepcontrol.wait: lane r reads route r's
// expert. The distinct experts in first-appearance order are the call's
// expert slots; block b = (slot b / 12, channels 32 (b % 12)) belongs to
// routed CTA b % active (active <= routed, and routed >= kRouted keeps every
// CTA at kUpgateMaxBlocks blocks or fewer). Every CTA derives the same
// schedule from the same table. The schedule is published to the CTA
// through kRouteBar.
__device__ inline void build_upgate_schedule(Context &c, Args const &a, int role, int routed) {
  int const lane = c.producer.ptid;
  int const id = __ldcg(route_table_ids(a) + lane);
  unsigned const same = __match_any_sync(0xffffffffu, id);
  int const first = __ffs(same) - 1;
  unsigned const leaders = __ballot_sync(0xffffffffu, first == lane);
  int const distinct = __popc(leaders);
  int const slot = __popc(leaders & ((1u << first) - 1u));
  int *const w = reinterpret_cast<int *>(c.smem + kUpgateSched);
  // The blocks go to the first `active` routed CTAs. `most` is the least
  // possible block count of the busiest CTA; every CTA count from
  // ceil(total / most) to `routed` keeps it, and `active` is the one that
  // leaves about three fifths of the CTAs with `most` blocks: the others finish a
  // block early, so their FC2 successors land and stream while the busiest
  // FC1 CTAs (still most of the HBM demand) finish, instead of every FC2 CTA
  // landing at once when all FC1 CTAs end together.
  int const total = distinct * kUpgateBlocksPerExpert;
  int const most = (total + routed - 1) / routed;
  int const fewest_ctas = (total + most - 1) / most;
  int active = (5 * total) / (5 * most - 2);
  active = active < fewest_ctas ? fewest_ctas : (active > routed ? routed : active);
  int count = 0;
#pragma unroll
  for (int j = 0; j < kUpgateMaxBlocks; ++j) {
    int const b = role + j * active;
    if (role < active && b < total) {
      int const x = b / kUpgateBlocksPerExpert;
      unsigned const mask = __ballot_sync(0xffffffffu, slot == x);
      int const expert = __shfl_sync(0xffffffffu, id, __ffs(mask) - 1);
      if (lane == 0) {
        w[4 + 4 * j] = expert;
        w[5 + 4 * j] = (b % kUpgateBlocksPerExpert) * kUpgateBlockChannels;
        w[6 + 4 * j] = int(mask);
      }
      ++count;
    }
  }
  if (lane == 0) {
    w[0] = count;
    w[1] = most;
    w[2] = total - (most - 1) * active;
    w[3] = routed;
  }
  // Every route's expert (lane r: route r), read by the FC2 tail warm-up.
  reinterpret_cast<int *>(c.smem + kUpgateRouteIds)[lane] = id;
  c.producer.deep = distinct <= kUpgateDeepExperts;
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(c.smem + kRouteBar));
}

// Input scale words of all eight tokens for this invocation: TMEM lane L of
// every lane quarter is B row (token) L; lanes 8..31 hold a copy of token
// L & 7 (rows the N8 MMA never reads). One live column per K64 contraction at
// the legal two-column spacing. The scales were bulk-copied to
// kUpgateBScale after the select kernel completed.
__device__ inline void upgate_input_scales(Context const &c) {
  uint32_t lane_group = uint32_t(c.tid / 32) << 21;
  auto sf = reinterpret_cast<uint32_t const *>(c.smem + kUpgateBScale + (c.tid & 7) * (H / 16));
#pragma unroll 1
  for (int g = 0; g < H / 64; g += 8) {
    uint32_t address = c.tmem + 24 + g * 2 + lane_group;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                 "{%1,%9,%2,%9,%3,%9,%4,%9,%5,%9,%6,%9,%7,%9,%8,%9};" ::"r"(address),
                 "r"(sf[g]), "r"(sf[g + 1]), "r"(sf[g + 2]), "r"(sf[g + 3]), "r"(sf[g + 4]),
                 "r"(sf[g + 5]), "r"(sf[g + 6]), "r"(sf[g + 7]), "r"(0)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// B operand of the eight tokens: K-major without swizzle, core matrices of
// eight tokens x 16 bytes (K32); K-adjacent core matrices 128 bytes apart.
__device__ __forceinline__ uint64_t upgate_b_desc(void const *p) {
  return shared_tc::desc_encode(shared_tc::smem_addr(p)) | (shared_tc::desc_encode(128) << 16) |
         (shared_tc::desc_encode(256) << 32) | (1ull << 46);
}

// One K512 page of a tile: eight K64 MMAs with the M128 A window at `window`
// (SW128, two K256 panels per eight-row atom), the weight scales at bank
// column `sfa_col`, the eight tokens' B page `kpage`.
__device__ inline void upgate_issue(uint8_t const *window, uint32_t base, int kpage,
                                    uint8_t const *input, uint32_t sfa_col, int tile) {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // Column n of the N8 product is token n.
  uint64_t db = upgate_b_desc(input + kpage * (kUpgateK / 64) * 256);
  constexpr uint32_t descriptor = (1u << 7) | (1u << 10) | (1u << 17) | (1u << 27);
  uint32_t acc = base + uint32_t(tile) * 8;
#pragma unroll
  for (int g = 0; g < kUpgateK / 64; ++g) {
    uint64_t da = shared_tc::value_desc(window + (g / 4) * 1024);
    da = (da & ~(0x3fffull << 32)) | (shared_tc::desc_encode((kUpgateK / 256) * 1024) << 32);
    da += (g & 3) * 2;
    uint32_t sfa = base + sfa_col + g * 4, sfb = base + 24 + (kpage * (kUpgateK / 64) + g) * 2;
    asm volatile("{ .reg .pred acc; setp.ne.b32 acc,%6,0; "
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                 "[%0],%1,%2,%3,[%4],[%5],acc; }" ::"r"(acc),
                 "l"(da), "l"(db + g * 16), "r"(descriptor), "r"(sfa), "r"(sfb),
                 "r"(int(kpage != 0 || g != 0))
                 : "memory");
  }
}

// The mapped path uses a producer warp for issue, so all four TMEM reader
// warps are available for epilogues while later weight pages are in flight.
__device__ inline void routed_upgate_mapped_issue(Context &c) {
  constexpr int slots = kUpgateMegaSlots;
  if (down_elect_one()) {
    wait_routes();
    int const blocks = upgate_block_count(c.smem);
    if (blocks > 0) {
      wait_bar(smem_address(c.smem + kUpgateScalesBar), 0);
      uint32_t const full = smem_address(c.smem + kUpgateFull);
      uint32_t const empty = smem_address(c.smem + kUpgateEmpty);
      uint32_t const ready = smem_address(c.smem + kUpgateTileReady);
      uint8_t const *const input = c.smem + kUpgateB;
      uint32_t item = 0;
      for (int tile = 0; tile < upgate_tile_count(blocks); ++tile) {
        UpgateTile const tl = upgate_tile(tile);
        for (int it = 0; it < tl.items; ++it, ++item) {
          int const slot = item % slots;
          wait_bar(full + slot * 8, (item / slots) & 1);
          uint8_t const *const window = upgate_slot(c.smem, item, slots);
          uint32_t const bank = 216u + uint32_t(slot) * kUpgateBankCols;
          upgate_issue(window, c.tmem, 2 * it, input, bank, tile);
          upgate_issue(window + kUpgateHalfBytes, c.tmem, 2 * it + 1, input,
                       bank + kUpgateScaleWidth, tile);
          // EMPTY retires all value/scale readers. READY independently
          // publishes the complete tile to its epilogue warps.
          shared_tc::commit(empty + slot * 8);
          if (it == tl.items - 1)
            shared_tc::commit(ready + tile * 8);
        }
      }
    }
  }
}

// FC1 weight scales reach TMEM without the tensor-core copy path: each of four
// consumer warps (one per TMEM lane quarter) reads the staged quad scales and
// stores its quarter's replica of the slot's scale bank with tcgen05.st, so
// the tensor pipe executes only MMAs. Quarter lane L, column G * 4 + C holds
// row L + 32C's four UE4M3 codes of K64 group G of the page, the layout the
// replicating 32x128b.warpx4 copy of the native panel produces. A paired
// item's page fills all four C columns; a single item's two pages fill C = 0
// and 1 (rows 64..127 are never-read accumulator lanes) of the bank's two
// halves.
constexpr int kUpgateStFormatters = 4;
__device__ inline void upgate_store_bank(uint32_t address, uint32_t const (&v)[32]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]),
               "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
               "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
               : "memory");
}
// The bank words of one staged page: rows lane + 32r (r < nrows / 32) of the
// staging buffer q, K64 groups 0..7 of the page (quad position chunk0).
template <int Rows>
__device__ __forceinline__ void upgate_bank_words(uint8_t const *q, int lane, int chunk0,
                                                  uint32_t (&v)[32]) {
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (r < Rows) {
      int const m = lane + r * 32;
#pragma unroll
      for (int piece = 0; piece < 2; ++piece) {
        uint4 const x =
            *reinterpret_cast<uint4 const *>(q + m * 128 + (((chunk0 + piece) ^ (m & 7)) << 4));
        v[(4 * piece + 0) * 4 + r] = x.x;
        v[(4 * piece + 1) * 4 + r] = x.y;
        v[(4 * piece + 2) * 4 + r] = x.z;
        v[(4 * piece + 3) * 4 + r] = x.w;
      }
    } else {
#pragma unroll
      for (int g = 0; g < 8; ++g)
        v[g * 4 + r] = 0u;
    }
  }
}
__device__ inline void routed_upgate_st_format(Context const &c) {
  constexpr int slots = kUpgateMegaSlots;
  static_assert(kUpgateK == 512 && kUpgateQuadPages == 4 && kUpgateScaleWidth == 32);
  int const lane = c.tid & 31;
  uint32_t const quarter = uint32_t((c.tid / 32) & 3) << 21;
  uint32_t const full = smem_address(c.smem + kUpgateFull);
  wait_routes();
  int const blocks = upgate_block_count(c.smem);
  uint32_t item = 0;
  for (int tile = 0; tile < upgate_tile_count(blocks); ++tile) {
    UpgateTile const tl = upgate_tile(tile);
    for (int it = 0; it < tl.items; ++it, ++item) {
      int const page0 = 2 * it;
      int const quad = tile * 3 + page0 / kUpgateQuadPages;
      if (page0 % kUpgateQuadPages == 0)
        wait_bar(smem_address(c.smem + kUpgateQuadReady) + (quad & 1) * 8, (quad >> 1) & 1);
      // The slot's previous MMA must have completed before its bank is rewritten.
      wait_bar(smem_address(c.smem + kUpgateEmpty) + (item % slots) * 8, ((item / slots) & 1) ^ 1);
      uint8_t const *const q = c.smem + kUpgateQuadScale + (quad & 1) * kUpgateQuadBytes;
      uint32_t const bank = c.tmem + quarter + 216 + (item % slots) * kUpgateBankCols;
      uint32_t v[32];
      upgate_bank_words<2>(q, lane, 2 * (page0 % kUpgateQuadPages), v);
      upgate_store_bank(bank, v);
      upgate_bank_words<2>(q, lane, 2 * (page0 % kUpgateQuadPages) + 2, v);
      upgate_store_bank(bank + kUpgateScaleWidth, v);
      // The quad's last page has been read: release its staging buffer.
      if ((page0 + 1) % kUpgateQuadPages == kUpgateQuadPages - 1) {
        __syncwarp();
        if (lane == 0)
          arrive_bar(smem_address(c.smem + kUpgateQuadFree) + (quad & 1) * 8);
      }
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0)
        arrive_bar(full + (item % slots) * 8);
    }
  }
}

// Epilogue of the CTA's tiles (consumer warps 0..3). Accumulator lane quarter
// 2b (gate) and 2b + 1 (up) of a tile hold its block b's 32 channels (lane c =
// channel row + c) for the eight tokens in columns 0..7. Each warp finishes
// (block, token) pairs: for each token routed to the block's expert (route
// r), SwiGLU on the alpha-scaled accumulators and the NVFP4 quantization of
// the 32 channels (two 16-channel groups), stored as route r's FC2 input codes
// (routed_mid, I/2 bytes per route) and scales (routed_mid_sf, I/16 bytes per
// route), read by the FC2 kernel after its griddepcontrol.wait.
__device__ inline void routed_upgate_epilogue(Context &c, Args const &a) {
  int const warp = c.tid / 32, lane = c.tid & 31;
  wait_routes();
  // The B operand's bytes (issued after producer warp 2's wait) land on
  // kUpgateInputBar; every CTA waits for them before it may exit.
  wait_bar(smem_address(c.smem + kUpgateInputBar), 0);
  if (upgate_block_count(c.smem) == 0)
    return;
  upgate_input_scales(c);
  int const blocks = upgate_block_count(c.smem);
  if (c.tid == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    arrive_bar(smem_address(c.smem + kUpgateScalesBar));
  }
  // bridge[quarter][token][lane]
  float *const bridge = c.bridge;
  for (int tile = 0; tile < upgate_tile_count(blocks); ++tile) {
    UpgateTile const tl = upgate_tile(tile);
    float const alpha0 = a.fc1_alpha[upgate_block(c.smem, tl.first).expert];
    wait_bar(smem_address(c.smem + kUpgateTileReady) + tile * 8, 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (warp < 2) {
      float v[T];
      uint32_t const address = c.tmem + uint32_t(tile) * 8 + (uint32_t(warp) << 21);
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                     "=f"(v[6]), "=f"(v[7])
                   : "r"(address)
                   : "memory");
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int t = 0; t < T; ++t)
        bridge[(warp * T + t) * kUpgateBlockChannels + lane] = v[t];
    }
    asm volatile("bar.sync 3,128;" ::: "memory");
    for (int combo = warp; combo < T; combo += 4) {
      int const t = combo % T;
      UpgateBlock const blk = upgate_block(c.smem, tl.first);
      uint32_t const routes = (blk.mask >> (t * K)) & ((1u << K) - 1u);
      if (routes) {
        int const r = t * K + __ffs(routes) - 1;
        float const h = gated(bridge[t * kUpgateBlockChannels + lane] * alpha0,
                              bridge[(T + t) * kUpgateBlockChannels + lane] * alpha0);
        float const amax = group_max(fabsf(h), 16);
        uint8_t const s = m3::to_e4m3(fminf(amax * (1.f / 6.f), 448.f));
        float const scale = m3::e4m3(s);
        float inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
        if (!(scale > 0.f))
          inv = 0.f;
        float const q = h * inv, next = __shfl_down_sync(0xffffffffu, q, 1, 16);
        uint32_t const code = pack_fp4(q, next);
        uint32_t const c1 = __shfl_down_sync(0xffffffffu, code, 2);
        uint32_t const c2 = __shfl_down_sync(0xffffffffu, code, 4);
        uint32_t const c3 = __shfl_down_sync(0xffffffffu, code, 6);
        if ((lane & 7) == 0)
          *reinterpret_cast<uint32_t *>(a.routed_mid + size_t(r) * (I / 2) + blk.row / 2 +
                                        lane / 2) = code | (c1 << 8) | (c2 << 16) | (c3 << 24);
        if ((lane & 15) == 0)
          a.routed_mid_sf[size_t(r) * (I / 16) + blk.row / 16 + lane / 16] = s;
      }
    }
    // The bridge is rewritten by the next tile.
    asm volatile("bar.sync 3,128;" ::: "memory");
  }
}

__device__ inline void op_routed_upgate(Context &c, Args const &a) {
  static_assert(128 + kUpgateStFormatters * 32 == kConsumers);
  if (c.tid < 128) {
    routed_upgate_epilogue(c, a);
  } else {
    routed_upgate_st_format(c);
  }
}
} // namespace moe_b1::kernels
