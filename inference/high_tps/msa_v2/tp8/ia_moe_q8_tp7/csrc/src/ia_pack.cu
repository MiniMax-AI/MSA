#include "ia_m3_abi.h"

namespace m3ia {
namespace {

__device__ __forceinline__ uint16_t ue8m0_bf16_bits(uint8_t e) {
  return e ? uint16_t(e) << 7 : uint16_t(0x0040);
}

__global__ void pack_mxfp8_kernel(const uint8_t *__restrict__ payload,
                                  const uint8_t *__restrict__ scales, int rows, int K,
                                  int rows_per_page, int k_per_page, int bf16_scales,
                                  uint8_t *__restrict__ out) {
  const int tiles = rows_per_page / 16, groups = k_per_page / 32;
  const int row_blocks = rows / rows_per_page;
  const int k_blocks = K / k_per_page;
  const uint32_t pbytes = bf16_scales ? page_bytes_bf(tiles, groups) : page_bytes(tiles, groups);
  const uint32_t frag_words = uint32_t(tiles) * groups * 32;
  const uint32_t scale_pairs = uint32_t(tiles) * groups * 8;
  const uint64_t per_page = frag_words + scale_pairs;
  const uint64_t total = uint64_t(row_blocks) * k_blocks * per_page;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / per_page;
    const uint32_t rem = uint32_t(idx - page * per_page);
    const int rb = int(page / k_blocks), kb = int(page % k_blocks);
    uint8_t *dst = out + page * pbytes;
    const int G = groups;
    if (rem < frag_words) {
      const int lane = rem & 31, tg = rem >> 5, t = tg / G, g = tg % G;
      const int g8 = lane >> 2, tig = lane & 3;
      uint32_t w[4];
#pragma unroll
      for (int reg = 0; reg < 4; ++reg) {
        const int rr = g8 + ((reg & 1) ? 8 : 0);
        const int kk = tig * 4 + ((reg & 2) ? 16 : 0);
        const int r = rb * rows_per_page + t * 16 + rr;
        const uint8_t *src = payload + size_t(r) * K + size_t(kb) * k_per_page + g * 32 + kk;
        w[reg] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) |
                 (uint32_t(src[3]) << 24);
      }
      *reinterpret_cast<uint4 *>(dst + size_t(tg) * kFragBytes + lane * 16) =
          make_uint4(w[0], w[1], w[2], w[3]);
    } else {
      const uint32_t s = rem - frag_words;
      const int p = s & 7, tg = s >> 3, t = tg / G, g = tg % G;
      const int r0 = rb * rows_per_page + t * 16 + p;
      const int r1 = r0 + 8;
      const int sg = kb * (k_per_page / 32) + g;
      const uint8_t s0 = scales[size_t(r0) * (K / 32) + sg];
      const uint8_t s1 = scales[size_t(r1) * (K / 32) + sg];
      if (bf16_scales) {
        uint16_t *sd = reinterpret_cast<uint16_t *>(dst + page_scale_off(tiles, groups) +
                                                    size_t(tg) * 32 + p * 4);
        sd[0] = ue8m0_bf16_bits(s0);
        sd[1] = ue8m0_bf16_bits(s1);
      } else {
        uint8_t *sd = dst + page_scale_off(tiles, groups) + size_t(tg) * 16 + p * 2;
        sd[0] = s0;
        sd[1] = s1;
      }
    }
  }
}

} // namespace
} // namespace m3ia

extern "C" {

// Packs the MXFP8 rows payload [rows, K] (E4M3) with their E8M0 scales [rows, K / 32] into the
// kernels' page format: pages of rows_per_page rows x k_per_page columns, the scales stored as E8M0
// bytes or, with bf16_scales, as BF16 words.
int m3ia_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K,
                          int rows_per_page, int k_per_page, int bf16_scales, void *out,
                          cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page)
    return -2;
  if (rows % rows_per_page)
    return -3;
  m3ia::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(
      static_cast<const uint8_t *>(payload), static_cast<const uint8_t *>(scales), rows, K,
      rows_per_page, k_per_page, bf16_scales, static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}
}
