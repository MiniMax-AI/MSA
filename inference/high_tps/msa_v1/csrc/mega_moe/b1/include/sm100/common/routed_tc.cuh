#pragma once
#include "include/sm100/common/numeric.cuh"
#include "include/sm100/common/shared_tc.cuh"

namespace mega_moe_b1::routed_tc {
// Routed down keeps all six activation scale groups after the per-buffer weight
// scale banks. N8 uses two columns per group; two groups share one
// four-column native scale copy. Weight-scale bank reuse is ordered by the
// producer's empty wait, which already carries the prior tensor completion.
// K384 is six K64 contractions: four in the SW128 K256 panel, two in the SW64
// K128 panel (64-byte rows, eight-row atoms 512 bytes apart).
__device__ __forceinline__ uint64_t value_desc_sw64(void const *p) {
  return shared_tc::desc_encode(shared_tc::smem_addr(p)) | (shared_tc::desc_encode(16) << 16) |
         (shared_tc::desc_encode(8 * 64) << 32) | (1ull << 46) | (4ull << 61);
}
__device__ inline void issue_down_tile(uint8_t const *p, uint8_t const *b, uint32_t base, int tile,
                                       int slot, uint32_t sfb_base) {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int kp = 0; kp < 2; ++kp) {
    uint64_t const da = kp ? value_desc_sw64(p + 16384) : shared_tc::value_desc(p);
    uint64_t const db = shared_tc::scale_desc(b + kp * 128);
    constexpr uint32_t descriptor = (1u << 7) | (1u << 10) | (1u << 17) | (1u << 27);
#pragma unroll
    for (int g = 0; g < (kp ? 2 : 4); ++g) {
      uint64_t const a_desc = da + g * 2, b_desc = db + g * 2;
      uint32_t const sfa = base + 96 + slot * 24 + kp * 16 + g * 4,
                     sfb = base + sfb_base + kp * 8 + g * 2;
      asm volatile("{ .reg .pred acc; setp.ne.b32 acc,%6,0; "
                   "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                   "[%0],%1,%2,%3,[%4],[%5],acc; }" ::"r"(base + tile * 8),
                   "l"(a_desc), "l"(b_desc), "r"(descriptor), "r"(sfa), "r"(sfb),
                   "r"(int(kp != 0 || g != 0))
                   : "memory");
    }
  }
}
// The same six K-ordered block-scaled MMAs with the tile's weight rows read
// from tensor memory: K64 group G (four in the K256 panel, then two in the
// K128 panel) occupies columns a_tmem + 8G of lanes 0..127.
__device__ inline void issue_down_tile_tmem(uint32_t a_tmem, uint8_t const *b, uint32_t base,
                                            int tile, int slot, uint32_t sfb_base) {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int kp = 0; kp < 2; ++kp) {
    uint64_t const db = shared_tc::scale_desc(b + kp * 128);
    constexpr uint32_t descriptor = (1u << 7) | (1u << 10) | (1u << 17) | (1u << 27);
#pragma unroll
    for (int g = 0; g < (kp ? 2 : 4); ++g) {
      uint32_t const a = a_tmem + uint32_t(kp * 4 + g) * 8u;
      uint64_t const b_desc = db + g * 2;
      uint32_t const sfa = base + 96 + slot * 24 + kp * 16 + g * 4,
                     sfb = base + sfb_base + kp * 8 + g * 2;
      asm volatile("{ .reg .pred acc; setp.ne.b32 acc,%6,0; "
                   "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                   "[%0],[%1],%2,%3,[%4],[%5],acc; }" ::"r"(base + tile * 8),
                   "r"(a), "l"(b_desc), "r"(descriptor), "r"(sfa), "r"(sfb),
                   "r"(int(kp != 0 || g != 0))
                   : "memory");
    }
  }
}
} // namespace mega_moe_b1::routed_tc
