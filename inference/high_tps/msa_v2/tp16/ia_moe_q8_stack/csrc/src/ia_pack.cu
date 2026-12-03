#include "ia_m3_abi.h"

namespace m3ia {
namespace {

__device__ __forceinline__ int src_row(int mode, int rb, int r, int rows_per_page, int half_rows) {
  if (mode == 1 || mode == 2)
    return r < 8 ? 8 * rb + r : half_rows + 8 * rb + (r - 8);
  return rb * rows_per_page + r;
}
__device__ __forceinline__ uint16_t ue8m0_bf16_bits(uint8_t e) {
  return e ? uint16_t(e) << 7 : uint16_t(0x0040);
}

__global__ void pack_mxfp8_kernel(const uint8_t *__restrict__ payload,
                                  const uint8_t *__restrict__ scales, int rows, int K,
                                  int rows_per_page, int k_per_page, int mode, int half_rows,
                                  uint8_t *__restrict__ out) {
  const int tiles = rows_per_page / 16, groups = k_per_page / 32;
  const int row_blocks = (mode == 1 || mode == 2) ? half_rows / 8 : rows / rows_per_page;
  const int k_blocks = K / k_per_page;
  const uint32_t pbytes = mode >= 2 ? page_bytes_bf(tiles, groups) : page_bytes(tiles, groups);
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
        const int r = src_row(mode, rb, t * 16 + rr, rows_per_page, half_rows);
        const uint8_t *src = payload + size_t(r) * K + size_t(kb) * k_per_page + g * 32 + kk;
        w[reg] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) |
                 (uint32_t(src[3]) << 24);
      }
      *reinterpret_cast<uint4 *>(dst + size_t(tg) * kFragBytes + lane * 16) =
          make_uint4(w[0], w[1], w[2], w[3]);
    } else {
      const uint32_t s = rem - frag_words;
      const int p = s & 7, tg = s >> 3, t = tg / G, g = tg % G;
      const int r0 = src_row(mode, rb, t * 16 + p, rows_per_page, half_rows);
      const int r1 = src_row(mode, rb, t * 16 + p + 8, rows_per_page, half_rows);
      const int sg = kb * (k_per_page / 32) + g;
      const uint8_t s0 = scales[size_t(r0) * (K / 32) + sg];
      const uint8_t s1 = scales[size_t(r1) * (K / 32) + sg];
      if (mode >= 2) {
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

__global__ void pack_bf16_kernel(const uint16_t *__restrict__ w, int rows, int K, int k_per_page,
                                 uint16_t *__restrict__ out) {
  const int tiles = rows / 16, k_blocks = K / k_per_page, ksteps = k_per_page / 16;
  const uint64_t per_page = uint64_t(ksteps) * 32;
  const uint64_t total = uint64_t(tiles) * k_blocks * per_page;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / per_page;
    const uint32_t rem = uint32_t(idx - page * per_page);
    const int tile = int(page / k_blocks), kb = int(page % k_blocks);
    const int ks = rem >> 5, lane = rem & 31, g8 = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g8, r1 = r0 + 8;
    const int k0 = kb * k_per_page + ks * 16 + tig * 2;
    const uint16_t *row0 = w + size_t(r0) * K;
    const uint16_t *row1 = w + size_t(r1) * K;
    uint16_t *dst = out + page * (uint64_t(k_per_page) * 16) + (size_t(ks) * 32 + lane) * 8;
    dst[0] = row0[k0];
    dst[1] = row0[k0 + 1];
    dst[2] = row1[k0];
    dst[3] = row1[k0 + 1];
    dst[4] = row0[k0 + 8];
    dst[5] = row0[k0 + 9];
    dst[6] = row1[k0 + 8];
    dst[7] = row1[k0 + 9];
  }
}

} // namespace
} // namespace m3ia

extern "C" {

int m3ia_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K,
                          int rows_per_page, int k_per_page, int mode, void *out,
                          cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page)
    return -2;
  if ((mode == 0 || mode == 3) && rows % rows_per_page)
    return -3;
  if ((mode == 1 || mode == 2) && (rows_per_page != 16 || rows % 16))
    return -4;
  const int half_rows = rows / 2;
  m3ia::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(
      static_cast<const uint8_t *>(payload), static_cast<const uint8_t *>(scales), rows, K,
      rows_per_page, k_per_page, mode, half_rows, static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}
int m3ia_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                         cudaStream_t stream) {
  if (rows % 16 || K % k_per_page || k_per_page % 16)
    return -2;
  m3ia::pack_bf16_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint16_t *>(w), rows, K,
                                                   k_per_page, static_cast<uint16_t *>(out));
  return int(cudaGetLastError());
}
size_t m3ia_mxfp8_pages_bytes(int rows, int K, int rows_per_page, int k_per_page) {
  return size_t(rows / rows_per_page) * (K / k_per_page) *
         m3ia::page_bytes(rows_per_page / 16, k_per_page / 32);
}
}
