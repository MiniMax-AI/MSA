#include "moe_m3_abi.h"

namespace m3moe {
namespace {

__device__ __forceinline__ int src_row(int mode, int rb, int r, int rows_per_page, int half_rows) {
  if (mode >= 1)
    return r < 8 ? 8 * rb + r : half_rows + 8 * rb + (r - 8);
  return rb * rows_per_page + r;
}
__device__ __forceinline__ uint16_t ue8m0_bf16_bits(uint8_t e) { return e ? uint16_t(e) << 7 : uint16_t(0x0040); }

__global__ void pack_mxfp8_kernel(const uint8_t *__restrict__ payload, const uint8_t *__restrict__ scales, int rows,
                                  int K, int rows_per_page, int k_per_page, int mode, int half_rows,
                                  uint8_t *__restrict__ out, int perm_p) {
  const int tiles = rows_per_page / 16, groups = k_per_page / 32;
  const int row_blocks = (mode >= 1 ? half_rows / 8 : rows / rows_per_page);
  const int k_blocks = K / k_per_page;
  const uint32_t pbytes = mode == 2 ? page_bytes_bf(tiles, groups) : page_bytes(tiles, groups);
  const uint32_t frag_words = uint32_t(tiles) * groups * 32;
  const uint32_t scale_pairs = uint32_t(tiles) * groups * 8;
  const uint64_t per_page = frag_words + scale_pairs;
  const uint64_t total = uint64_t(row_blocks) * k_blocks * per_page;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / per_page;
    const uint32_t rem = uint32_t(idx - page * per_page);
    const int rb = int(page / k_blocks), kb = int(page % k_blocks);
    const uint64_t npages = uint64_t(row_blocks) * k_blocks;
    const uint64_t dpage =
        perm_p > 0 ? (page % uint64_t(perm_p)) * (npages / uint64_t(perm_p)) + page / uint64_t(perm_p) : page;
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
        w[reg] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) | (uint32_t(src[3]) << 24);
      }
      *reinterpret_cast<uint4 *>(dst + size_t(tg) * kFragBytes + lane * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
      const uint32_t s = rem - frag_words;
      const int p = s & 7, tg = s >> 3, t = tg / G, g = tg % G;
      const int r0 = src_row(mode, rb, t * 16 + p, rows_per_page, half_rows);
      const int r1 = src_row(mode, rb, t * 16 + p + 8, rows_per_page, half_rows);
      const int sg = kb * (k_per_page / 32) + g;
      const uint8_t s0 = scales[size_t(r0) * (K / 32) + sg];
      const uint8_t s1 = scales[size_t(r1) * (K / 32) + sg];
      if (mode == 2) {
        uint16_t *sd = reinterpret_cast<uint16_t *>(dst + page_scale_off(tiles, groups) + size_t(tg) * 32 + p * 4);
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

// NVFP4 routed pages (moe_m3_abi.h): lossless byte permutations of the checkpoint's packed E2M1 rows (two codes per
// byte, low nibble = even K) and E4M3 block scales (one per 16 K), in the routed worker page permutations.
// GU: payload [640 rows][3584 B] (rows [gate 320; up 320]), scales [640][448]; logical page tile * 4 + kpage (8 gate +
// 8 up channels of tile), stored at (page % kGuPagesPerWorker) * (160 / kGuPagesPerWorker) + page / kGuPagesPerWorker.
// Page layout: eight regions of kGuPage4WarpBytes (2048 B); region w holds the 14 K16 blocks 14 w + 2 i + word of
// consumer warp w (pair i = 0..6, word 0 / 1) as four [32 lanes][16 B] groups: group g = 0..2 holds the lane's code
// words of pairs 2 g, 2 g + 1 (slot words 0..3 = blocks 4 g .. 4 g + 3 of the warp), group 3 its pair-6 code words
// (slot words 0, 1) and its scale words q, q + 4 (slot words 2, 3), so a lane's input of a page is four 16-B slots at
// stride 512 B. Code word (block, lane): E2M1 bytes of rows g8, g8 + 8 at K 2 q, 2 q + 1 then at K 2 q + 8, 2 q + 9 of
// the block (g8 = lane >> 2, q = lane & 3: the lane's A fragment of the 16 x 16 block). Scale word i of row pair p =
// {s[p][2 i], s[p + 8][2 i], s[p][2 i + 1], s[p + 8][2 i + 1]}, the E4M3 scales of the warp's blocks 2 i, 2 i + 1;
// word 7 is a zero pad.
__global__ void pack_nvfp4_gu_kernel(const uint8_t *__restrict__ payload, const uint8_t *__restrict__ scales,
                                     uint8_t *__restrict__ out, int perm_p) {
  constexpr int kKPages = kGuPages, kRowBytes = kH / 2;
  constexpr uint32_t kWords = kGuPage4PayloadBytes / 4, kScaleWords = (kGuPage4Bytes - kGuPage4PayloadBytes) / 4;
  constexpr uint64_t kPerPage = kWords + kScaleWords, kPages = uint64_t(kGuPagesPerExpert);
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < kPages * kPerPage;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / kPerPage;
    const uint32_t rem = uint32_t(idx - page * kPerPage);
    const int tile = int(page / kKPages), kp = int(page % kKPages);
    const uint64_t dpage = (page % uint64_t(perm_p)) * (kPages / uint64_t(perm_p)) + page / uint64_t(perm_p);
    uint8_t *dst = out + dpage * kGuPage4Bytes;
    const auto src_row = [&](int rr) { return rr < 8 ? 8 * tile + rr : kRoutedF + 8 * tile + rr - 8; };
    if (rem < kWords) {
      const int word = int(rem & 1), lane = int((rem >> 1) & 31), wg = int(rem >> 6);
      const int g8 = lane >> 2, q = lane & 3, k0 = kp * kGuPageK + 16 * (2 * wg + word) + 2 * q;
      const uint8_t *r0 = payload + size_t(src_row(g8)) * kRowBytes;
      const uint8_t *r1 = payload + size_t(src_row(g8 + 8)) * kRowBytes;
      // Region wg / 7 of the page; pair i = wg % 7 of the region. Pairs 0..5: slot word 2 (i % 2) + word of the
      // lane's slot in group i / 2; pair 6: slot words 0, 1 of the lane's group-3 slot (words 2, 3 are its scales).
      const int i = wg % 7, wbase = (wg / 7) * int(kGuPage4WarpBytes / 4);
      const int widx = i < 6 ? (i / 2) * 128 + lane * 4 + (i % 2) * 2 + word : 384 + lane * 4 + word;
      reinterpret_cast<uint32_t *>(dst)[wbase + widx] = uint32_t(r0[k0 / 2]) | (uint32_t(r1[k0 / 2]) << 8) |
                                                       (uint32_t(r0[(k0 + 8) / 2]) << 16) |
                                                       (uint32_t(r1[(k0 + 8) / 2]) << 24);
    } else {
      const uint32_t s = rem - kWords;
      const int i = int(s & 7), p = int((s >> 3) & 7), warp = int(s >> 6);
      uint32_t w = 0;
      if (i < 7) {
        const int b = kp * (kGuPageK / 16) + 2 * (warp * 7 + i);
        const uint8_t *s0 = scales + size_t(src_row(p)) * kG16, *s1 = scales + size_t(src_row(p + 8)) * kG16;
        w = uint32_t(s0[b]) | (uint32_t(s1[b]) << 8) | (uint32_t(s0[b + 1]) << 16) | (uint32_t(s1[b + 1]) << 24);
      }
      // Scale word i of row pair p -> lane (g8 = p, q = i % 4) of region warp, slot word 2 + i / 4 of its group-3
      // slot. The pad word i = 7 (q = 3, slot word 3) is stored as zero: the reader decodes it like a scale word.
      const int sidx = 384 + (p * 4 + (i & 3)) * 4 + 2 + (i >> 2);
      reinterpret_cast<uint32_t *>(dst)[warp * int(kGuPage4WarpBytes / 4) + sidx] = w;
    }
  }
}
// Down: payload [7168 rows][160 B], scales [7168][20]; logical page p = rows [64 p, 64 p + 64), stored at
// (p % kDownPagesPerWorker) * (112 / kDownPagesPerWorker) + p / kDownPagesPerWorker.
__global__ void pack_nvfp4_down_kernel(const uint8_t *__restrict__ payload, const uint8_t *__restrict__ scales,
                                       uint8_t *__restrict__ out, int perm_p) {
  constexpr int kRowBytes = kRoutedF / 2;
  constexpr uint32_t kWords = kDownPage4PayloadBytes / 4, kPanelWords = (kDownPage4Bytes - kDownPage4PayloadBytes) / 4;
  constexpr uint32_t kPanelW = kDownPage4PanelBytes / 4;
  constexpr uint64_t kPerPage = kWords + kPanelWords, kPages = uint64_t(kDownPagesPerExpert);
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < kPages * kPerPage;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / kPerPage;
    const uint32_t rem = uint32_t(idx - page * kPerPage);
    const uint64_t dpage = (page % uint64_t(perm_p)) * (kPages / uint64_t(perm_p)) + page / uint64_t(perm_p);
    uint8_t *dst = out + dpage * kDownPage4Bytes;
    const int row0 = int(page) * kDownRowsPerPage;
    if (rem < kWords) {
      const int word = int(rem & 1), lane = int((rem >> 1) & 31), tj = int(rem >> 6);
      const int tile = tj / 10, j = tj % 10, block = 2 * j + word;
      const int g8 = lane >> 2, q = lane & 3, k0 = 16 * block + 2 * q;
      const uint8_t *r0 = payload + size_t(row0 + 16 * tile + g8) * kRowBytes, *r1 = r0 + size_t(8) * kRowBytes;
      reinterpret_cast<uint32_t *>(dst)[rem] = uint32_t(r0[k0 / 2]) | (uint32_t(r1[k0 / 2]) << 8) |
                                               (uint32_t(r0[(k0 + 8) / 2]) << 16) | (uint32_t(r1[(k0 + 8) / 2]) << 24);
    } else {
      const uint32_t s = rem - kWords;
      const int j = int(s % kPanelW), tp = int(s / kPanelW), p = tp & 7, tile = tp >> 3;
      const uint8_t *s0 = scales + size_t(row0 + 16 * tile + p) * kRoutedFBlocks, *s1 = s0 + size_t(8) * kRoutedFBlocks;
      const int b = 2 * j;
      reinterpret_cast<uint32_t *>(dst + kDownPage4PayloadBytes)[s] =
          uint32_t(s0[b]) | (uint32_t(s1[b]) << 8) | (uint32_t(s0[b + 1]) << 16) | (uint32_t(s1[b + 1]) << 24);
    }
  }
}

} // namespace
} // namespace m3moe

extern "C" {

int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page, int k_per_page,
                        int mode, void *out, cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page)
    return -2;
  if (mode == 0 && rows % rows_per_page)
    return -3;
  if (mode >= 1 && (rows_per_page != 16 || rows % 16))
    return -4;
  const int half_rows = rows / 2;
  m3moe::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t *>(payload),
                                                     static_cast<const uint8_t *>(scales), rows, K, rows_per_page,
                                                     k_per_page, mode, half_rows, static_cast<uint8_t *>(out), 0);
  return int(cudaGetLastError());
}

int m3_pack_mxfp8_pages_perm(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                             int k_per_page, int mode, int perm_p, void *out, cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page || perm_p <= 0)
    return -2;
  if (mode == 0 && rows % rows_per_page)
    return -3;
  if (mode >= 1 && (rows_per_page != 16 || rows % 16))
    return -4;
  const int half_rows = rows / 2;
  const long long pages = (long long)(mode >= 1 ? half_rows / 8 : rows / rows_per_page) * (K / k_per_page);
  if (pages % perm_p)
    return -5;
  m3moe::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t *>(payload),
                                                     static_cast<const uint8_t *>(scales), rows, K, rows_per_page,
                                                     k_per_page, mode, half_rows, static_cast<uint8_t *>(out), perm_p);
  return int(cudaGetLastError());
}
int m3_pack_nvfp4_gu_pages(const void *payload, const void *scales, int perm_p, void *out, cudaStream_t stream) {
  if (perm_p <= 0 || m3moe::kGuPagesPerExpert % perm_p)
    return -2;
  m3moe::pack_nvfp4_gu_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t *>(payload),
                                                        static_cast<const uint8_t *>(scales),
                                                        static_cast<uint8_t *>(out), perm_p);
  return int(cudaGetLastError());
}
int m3_pack_nvfp4_down_pages(const void *payload, const void *scales, int perm_p, void *out, cudaStream_t stream) {
  if (perm_p <= 0 || m3moe::kDownPagesPerExpert % perm_p)
    return -2;
  m3moe::pack_nvfp4_down_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t *>(payload),
                                                          static_cast<const uint8_t *>(scales),
                                                          static_cast<uint8_t *>(out), perm_p);
  return int(cudaGetLastError());
}
}
