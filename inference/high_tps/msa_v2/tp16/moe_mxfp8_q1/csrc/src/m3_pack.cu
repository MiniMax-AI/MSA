// Setup-time lossless weight re-layout into the kernel page formats.
// Every E4M3/UE8M0/BF16 byte is copied verbatim; only the order changes.
#include "m3_abi.h"

namespace m3 {
namespace {

// Source row of packed row `r` (0..rows_per_page-1) of row block `rb`.
//   mode 0: plain          -> rb*rows_per_page + r
//   mode 1: gate_up tile   -> rows_per_page == 16: r<8 ? 8*rb + r : F + 8*rb + (r-8)   (F = half
//   rows) mode 2: gate_up tile rows like mode 1, scales stored as BF16-encoded powers of two
//   ([g][pair][2 u16],
//           page = page_bytes_bf): bits = e ? e<<7 : 0x0040 — value-identical to ue8m0_f32(e) after
//           <<16.
__device__ __forceinline__ int src_row(int mode, int rb, int r, int rows_per_page, int half_rows) {
  if (mode >= 1)
    return r < 8 ? 8 * rb + r : half_rows + 8 * rb + (r - 8);
  return rb * rows_per_page + r;
}
__device__ __forceinline__ uint16_t ue8m0_bf16_bits(uint8_t e) {
  return e ? uint16_t(e) << 7 : uint16_t(0x0040);
}

// One thread per 16 output bytes (one lane fragment of one (tile, group)) plus scale bytes handled
// by the first threads of each page. Page order: perm_p == 0 stores logical page q at position q;
// perm_p > 0 splits the pages into streams of perm_p consecutive logical pages and stores page j of
// stream l (q = perm_p l + j) at position j (pages / perm_p) + l, so page j of every stream is
// adjacent to page j of the other streams. Both orders are bijections of the pages (the caller
// guarantees pages % perm_p == 0).
__global__ void pack_mxfp8_kernel(const uint8_t *__restrict__ payload,
                                  const uint8_t *__restrict__ scales, int rows, int K,
                                  int rows_per_page, int k_per_page, int mode, int half_rows,
                                  uint8_t *__restrict__ out, int perm_p) {
  const int tiles = rows_per_page / 16, groups = k_per_page / 32;
  const int row_blocks = (mode >= 1 ? half_rows / 8 : rows / rows_per_page);
  const int k_blocks = K / k_per_page;
  const uint32_t pbytes = mode == 2 ? page_bytes_bf(tiles, groups) : page_bytes(tiles, groups);
  const uint32_t frag_words = uint32_t(tiles) * groups * 32; // lane fragments per page
  const uint32_t scale_pairs = uint32_t(tiles) * groups * 8; // 2-byte scale pairs per page
  const uint64_t per_page = frag_words + scale_pairs;
  const uint64_t total = uint64_t(row_blocks) * k_blocks * per_page;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / per_page;
    const uint32_t rem = uint32_t(idx - page * per_page);
    const int rb = int(page / k_blocks), kb = int(page % k_blocks);
    const uint64_t npages = uint64_t(row_blocks) * k_blocks;
    const uint64_t dpage = perm_p > 0 ? (page % uint64_t(perm_p)) * (npages / uint64_t(perm_p)) +
                                            page / uint64_t(perm_p)
                                      : page;
    uint8_t *dst = out + dpage * pbytes;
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
      if (mode == 2) {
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

// BF16 router pages: tile of 16 rows x k_per_page, m16n8k16 A-fragment order: [k16 step][lane][16
// B] with lane's 16 B = {a0=(row g8, k 2t,2t+1), a1=(g8+8, same), a2=(g8, k+8,+9), a3=(g8+8,
// k+8,+9)}.
__global__ void pack_bf16_kernel(const uint16_t *__restrict__ w, int rows, int K, int k_per_page,
                                 uint16_t *__restrict__ out) {
  const int tiles = rows / 16, k_blocks = K / k_per_page, ksteps = k_per_page / 16;
  const uint64_t per_page = uint64_t(ksteps) * 32; // lane fragments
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
} // namespace m3

extern "C" {
// payload [rows][K] e4m3 (row-major), scales [rows][K/32] u8 -> pages
// [row_block][k_block][page_bytes]. mode 0 plain (row block = rows_per_page consecutive rows); mode
// 1 gate/up interleave (rows_per_page must be 16, half_rows = rows/2: packed rows 0..7 = gate
// channels 8*rb.., rows 8..15 = up channels); mode 2 = mode 1 rows with BF16-encoded scales (page =
// page_bytes_bf, MoE GU pages only — additive, no existing caller changes mode).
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
      rows_per_page, k_per_page, mode, half_rows, static_cast<uint8_t *>(out), 0);
  return int(cudaGetLastError());
}
// The pages of m3_pack_mxfp8_pages in the stream-interleaved order of pack_mxfp8_kernel (streams
// of perm_p logical pages); the page count must be a multiple of perm_p (else -5).
int m3_pack_mxfp8_pages_perm(const void *payload, const void *scales, int rows, int K,
                             int rows_per_page, int k_per_page, int mode, int perm_p, void *out,
                             cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page || perm_p <= 0)
    return -2;
  if (mode == 0 && rows % rows_per_page)
    return -3;
  if (mode >= 1 && (rows_per_page != 16 || rows % 16))
    return -4;
  const int half_rows = rows / 2;
  const long long pages =
      (long long)(mode >= 1 ? half_rows / 8 : rows / rows_per_page) * (K / k_per_page);
  if (pages % perm_p)
    return -5;
  m3::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(
      static_cast<const uint8_t *>(payload), static_cast<const uint8_t *>(scales), rows, K,
      rows_per_page, k_per_page, mode, half_rows, static_cast<uint8_t *>(out), perm_p);
  return int(cudaGetLastError());
}
int m3_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                       cudaStream_t stream) {
  if (rows % 16 || K % k_per_page || k_per_page % 16)
    return -2;
  m3::pack_bf16_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint16_t *>(w), rows, K,
                                                 k_per_page, static_cast<uint16_t *>(out));
  return int(cudaGetLastError());
}
size_t m3_mxfp8_pages_bytes(int rows, int K, int rows_per_page, int k_per_page) {
  return size_t(rows / rows_per_page) * (K / k_per_page) *
         m3::page_bytes(rows_per_page / 16, k_per_page / 32);
}
}
