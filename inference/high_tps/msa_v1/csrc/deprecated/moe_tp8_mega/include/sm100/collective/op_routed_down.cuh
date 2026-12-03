#pragma once
#include "include/sm100/collective/expert_body.cuh"
#include "include/sm100/collective/op_combine_allreduce.cuh"
namespace mega_moe::token_parallel {
// Fused FC2 inputs: the FC1 output blocks of this token's four routes (four
// slabs each) arrive as epoch-tagged records. 80 pollers adopt only this
// invocation's records and place route s's bytes in its own B operand: slab
// q's 48 code bytes at 48q, its six scale bytes at 6q of route s's scales.
// Each B operand is followed by 128 zero bytes for the shifted N columns.
constexpr int kDownInput = kDownNativeScaleScratch + kDownPanels * 2048;
constexpr int kDownInputStride = 320;
constexpr int kDownInputScales = kRoutedMidStage + 128;
static_assert(kDownInput % 16 == 0 && kDownInputStride >= I / 2 + 128 &&
              kDownInput + K * kDownInputStride <= kRingOffset);
static_assert(kDownInputScales + K * 4 * kMidScaleBytes <= kSmemBytes);
__device__ inline void prepare_routed_down_records(Context const &c, Args const &a, int role,
                                                   uint32_t sfb_base) {
  int const t = token(role), lane = c.tid & 31;
  uint8_t *const in = c.smem + kDownInput;
  uint8_t *const sfb = c.smem + kDownInputScales;
  if (c.tid < K * 4 * kMidParts) {
    int const s = c.tid / (4 * kMidParts), q = (c.tid / kMidParts) % 4, p = c.tid % kMidParts;
    uint4 const *rec = routed_mid_record(a, t * K + s, q, p);
    uint64_t lo, hi;
    do
      routed_record_load(rec, lo, hi);
    while (uint32_t(hi >> 32) != c.local_epoch);
    if (p < kMidParts - 1) {
      uint32_t *dst =
          reinterpret_cast<uint32_t *>(in + s * kDownInputStride + kMidCodeBytes * q + 12 * p);
      dst[0] = uint32_t(lo);
      dst[1] = uint32_t(lo >> 32);
      dst[2] = uint32_t(hi);
    } else {
      uint16_t *dst =
          reinterpret_cast<uint16_t *>(sfb + s * 4 * kMidScaleBytes + kMidScaleBytes * q);
      dst[0] = uint16_t(lo);
      dst[1] = uint16_t(lo >> 16);
      dst[2] = uint16_t(lo >> 32);
    }
  }
  // Warp w zeroes the 128 pad bytes of route w's B operand.
  *reinterpret_cast<uint32_t *>(in + (c.tid / 32) * kDownInputStride + I / 2 + lane * 4) = 0u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  // Six K64 activation scale words per route at the legal two-column spacing.
  static_assert(kDownChunks == 6);
  uint32_t const target = c.tmem + sfb_base + (uint32_t(c.tid / 32) << 21);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int s = 0; s < K; ++s) {
    uint32_t sf[kDownChunks];
#pragma unroll
    for (int g = 0; g < kDownChunks; ++g)
      sf[g] = reinterpret_cast<uint32_t const *>(sfb + s * 4 * kMidScaleBytes)[g];
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],"
                 "{%1,%5,%2,%5,%3,%5,%4,%5};" ::"r"(target + s * 12),
                 "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(0)
                 : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],"
                 "{%1,%3,%2,%3};" ::"r"(target + s * 12 + 8),
                 "r"(sf[4]), "r"(sf[5]), "r"(0)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// Each formatter owns a disjoint K-slice of the tile's raw 24-byte scale rows:
// formatter 0 copies K0..255 (four K64 scale words), formatter 1 copies
// K256..383 (two words). The native copy source overwrites the raw rows in
// place (six 512-byte K64 groups fill the same 3 KiB), so the pair joins
// after both have read their raw words and before either writes. Buffer
// reuse is ordered after the previous tile's MMA, which itself follows that
// tile's scale copies (LOADED).
__device__ inline void copy_down_scale_panel(Context const &c, uint8_t *buffer, int bank,
                                             uint32_t ready) {
  uint8_t *const raw = buffer + kDownScales;
  int const lane = c.tid & 31, piece = (c.tid - 128) / 32;
  static_assert(kDownPanels == 2);
  uint4 s[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint8_t const *row = raw + (lane + q * 32) * (I / 16) + piece * 16;
    uint2 const lo = *reinterpret_cast<uint2 const *>(row);
    uint2 const hi = piece ? make_uint2(0u, 0u) : *reinterpret_cast<uint2 const *>(row + 8);
    s[q] = make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
  asm volatile("bar.sync 6,64;" ::: "memory");
  uint8_t *native = raw + piece * 2048;
  *reinterpret_cast<uint4 *>(native + lane * 16) = make_uint4(s[0].x, s[1].x, s[2].x, s[3].x);
  *reinterpret_cast<uint4 *>(native + 512 + lane * 16) = make_uint4(s[0].y, s[1].y, s[2].y, s[3].y);
  if (!piece) {
    *reinterpret_cast<uint4 *>(native + 1024 + lane * 16) =
        make_uint4(s[0].z, s[1].z, s[2].z, s[3].z);
    *reinterpret_cast<uint4 *>(native + 1536 + lane * 16) =
        make_uint4(s[0].w, s[1].w, s[2].w, s[3].w);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (down_elect_one()) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
    for (int g = 0; g < 4; ++g)
      if (g < (piece ? kDownChunks - 4 : 4))
        shared_tc::copy_scales(c.tmem + 96 + bank * kDownScaleBank + piece * 16 + g * 4,
                               shared_tc::scale_desc(native + g * 512));
    // The common readiness carries both formatter groups.
    shared_tc::commit(ready);
  }
}

// Fused mapped FC2 against produce_down_overlap's buffers: twelve tiles, tile
// i covering rows 128*(i%3) of this CTA's output chunk for route i/3. The
// formatter warps enter only after this CTA's FC1 publication join, so FC1's
// TMEM accumulators, scale banks and its shared input/bridge are all retired.
// The epilogue then combines the chunk and runs its share of the eight-rank all-reduce.
// routed_tc::issue_down_tile hardcodes the compact tile layout.
static_assert(kDownScaleBank == 24 && kDownPanel1 == 16384);
__device__ inline void op_routed_down_overlap(Context &c, Args const &a, int role) {
  uint32_t const sfb_base = 96u + uint32_t(kDownSlots) * uint32_t(kDownScaleBank);
  static_assert(96 + kDownSlots * kDownScaleBank + K * 12 <= 512);
  // The four routes' FC2 alphas depend on route selection only. Request them
  // before the FC1->FC2 record intake, overlapping the hand-off and the FC2
  // stream.
  float alpha[K];
  if (c.tid < 128) {
    wait_routes();
#pragma unroll
    for (int s = 0; s < K; ++s)
      alpha[s] = a.fc2_alpha[route_expert(s)];
    prepare_routed_down_records(c, a, role, sfb_base);
  }
  uint8_t *const payload = c.smem + kRingOffset;
  uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
  uint32_t const done = smem_address(c.smem + kOvDone);
  uint32_t const loaded = smem_address(c.smem + kOvLoaded);
  // Two issuers alternate independent output tiles; each tile's scale bank
  // and buffer are released by the completion commit of its own issuer.
  if (c.tid < 64 && down_elect_one()) {
    for (int tile = c.tid / 32; tile < 12; tile += 2) {
      int const slot = tile % kDownSlots, use = tile / kDownSlots, s = tile / kChunkTiles;
      wait_bar(loaded + slot * 8, use & 1);
      wait_bar(full + slot * 8, use & 1);
      routed_tc::issue_down_tile(payload + slot * kDownFullStride,
                                 c.smem + kDownInput + s * kDownInputStride, c.tmem, tile, slot,
                                 sfb_base + uint32_t(s) * 12u);
      shared_tc::commit(empty + slot * 8);
    }
  } else if (c.tid >= 128 && c.tid < 128 + 32 * kDownPanels) {
    for (int tile = 0; tile < 12; ++tile) {
      int const slot = tile % kDownSlots, use = tile / kDownSlots;
      wait_bar(done + slot * 8, use & 1);
      copy_down_scale_panel(c, payload + slot * kDownFullStride, slot, loaded + slot * 8);
    }
  } else if (c.tid >= 192)
    stage_combine_inputs(c, a, role);
  consumer_sync();
  if (c.tid < 128) {
    // msa_v1 rounds each route's alpha-scaled FC2 output and its route
    // weight to BF16 before the weighted FP32 sum.
    float weight[K];
#pragma unroll
    for (int s = 0; s < K; ++s)
      weight[s] = bf16_round_rn(route_weight(s));
    // Down buffers 3 and 2 last retire tiles 11 and 10: one commit from each
    // issuer, covering all of that issuer's ordered MMAs (second phase each;
    // the first phases were observed before those tiles were loaded).
    static_assert(12 / kDownSlots == 1 && 11 % kDownSlots == 3 && 10 % kDownSlots == 2);
    wait_bar(empty + 3 * 8, 1);
    wait_bar(empty + 2 * 8, 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    float values[12];
#pragma unroll
    for (int tile = 0; tile < 12; ++tile) {
      uint32_t address = c.tmem + tile * 8 + (uint32_t(c.tid / 32) << 21);
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                   : "=f"(values[tile])
                   : "r"(address)
                   : "memory");
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    fused_combine_allreduce(c, a, role, values, alpha, weight);
  }
}
} // namespace mega_moe::token_parallel
