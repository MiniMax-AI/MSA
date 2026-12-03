// Setup-time lossless weight re-layout into the page formats of m3_abi.h.
// E4M3 bytes are copied verbatim. Each UE8M0 power of two is encoded losslessly
// as BF16 bits: s==0 maps to 0x0040 (2^-127), otherwise s<<7. No rounding occurs.
#include "m3_abi.h"

namespace m3 {
namespace {

// Source row of packed row `r` (0..rows_per_page-1) of row block `rb`.
//   mode 0: plain          -> rb*rows_per_page + r
//   mode 1: gate_up tile   -> rows_per_page == 16: r<8 ? 8*rb + r : F + 8*rb + (r-8)   (F = half
//   rows)
__device__ __forceinline__ int src_row(int mode, int rb, int r, int rows_per_page, int half_rows) {
  if (mode >= 1)
    return r < 8 ? 8 * rb + r : half_rows + 8 * rb + (r - 8);
  return rb * rows_per_page + r;
}

// One thread per 16 output bytes (one lane fragment of one (tile, group)) plus scale bytes handled
// by the first threads of each page.
__global__ void pack_mxfp8_kernel(const uint8_t *__restrict__ payload,
                                  const uint8_t *__restrict__ scales, int rows, int K,
                                  int rows_per_page, int k_per_page, int mode, int half_rows,
                                  uint8_t *__restrict__ out) {
  const int tiles = rows_per_page / 16, groups = k_per_page / 32;
  const int row_blocks = (mode >= 1 ? half_rows / 8 : rows / rows_per_page);
  const int k_blocks = K / k_per_page;
  const uint32_t pbytes = page_bytes(tiles, groups);
  const uint32_t frag_words = uint32_t(tiles) * groups * 32; // lane fragments per page
  const uint32_t scale_pairs = uint32_t(tiles) * groups * 8; // four-byte exact scale pairs per page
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
      const uint32_t s = rem - frag_words; // pair index
      const int p = s & 7, tg = s >> 3, t = tg / G, g = tg % G;
      const int r0 = src_row(mode, rb, t * 16 + p, rows_per_page, half_rows);
      const int r1 = src_row(mode, rb, t * 16 + p + 8, rows_per_page, half_rows);
      const int sg = kb * (k_per_page / 32) + g; // global scale group
      const uint8_t s0 = scales[size_t(r0) * (K / 32) + sg];
      const uint8_t s1 = scales[size_t(r1) * (K / 32) + sg];
      // PROJ consumes four consecutive groups per warp. Store each row-pair's
      // four exact scale words contiguously for a single vector shared load.
      // Wo keeps its existing group-major scale layout.
      const size_t scale_word =
          k_per_page == kProjPageK ? (size_t(tg >> 2) * 8 + p) * 4 + (tg & 3) : size_t(tg) * 8 + p;
      uint8_t *sd = dst + page_scale_off(tiles, groups) + scale_word * 4;
      const uint32_t b0 = s0 == 0 ? 0x0040u : uint32_t(s0) << 7;
      const uint32_t b1 = s1 == 0 ? 0x0040u : uint32_t(s1) << 7;
      *reinterpret_cast<uint32_t *>(sd) = b0 | (b1 << 16);
    }
  }
}

} // namespace
} // namespace m3

extern "C" {
// payload [rows][K] e4m3 (row-major), scales [rows][K/32] u8 -> pages
// [row_block][k_block][page_bytes]. mode 0 plain (row block = rows_per_page consecutive rows); mode
// 1 gate/up interleave (rows_per_page must be 16, half_rows = rows/2: packed rows 0..7 = gate
// channels 8*rb.., rows 8..15 = up channels). The dense kernel uses mode 0.
int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                        int k_per_page, int mode, void *out, cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page)
    return -2;
  if (mode == 0 && rows % rows_per_page)
    return -3;
  if (mode >= 1 && (rows_per_page != 16 || rows % 16))
    return -4;
  const int half_rows = rows / 2;
  m3::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(
      static_cast<const uint8_t *>(payload), static_cast<const uint8_t *>(scales), rows, K,
      rows_per_page, k_per_page, mode, half_rows, static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}
size_t m3_mxfp8_pages_bytes(int rows, int K, int rows_per_page, int k_per_page) {
  return size_t(rows / rows_per_page) * (K / k_per_page) *
         m3::page_bytes(rows_per_page / 16, k_per_page / 32);
}
}
