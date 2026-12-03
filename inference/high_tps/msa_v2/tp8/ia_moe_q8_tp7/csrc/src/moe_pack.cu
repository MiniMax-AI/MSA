#include "moe_m3_abi.h"

namespace m3moe {
namespace {

__device__ __forceinline__ int src_row(int mode, int rb, int r, int rows_per_page, int half_rows) {
  if ((mode >= 1 && mode <= 3) || mode == 7)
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
  const int row_blocks =
      ((mode >= 1 && mode <= 3) || mode == 7 ? half_rows / 8 : rows / rows_per_page);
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
    uint64_t packed_page = page;
    if (mode == 3 || mode == 4) {
      const int slab_tiles = row_blocks / 4;
      const uint64_t logical_item = uint64_t(rb % slab_tiles) * k_blocks + kb;
      packed_page = ((logical_item / 2) * 4 + rb / slab_tiles) * 2 + logical_item % 2;
    } else if (mode == 7) {
      const int slab_tiles = row_blocks / 4;
      const uint64_t logical_item = uint64_t(rb % slab_tiles) * k_blocks + kb;
      packed_page = logical_item * 4 + rb / slab_tiles;
    }
    uint8_t *dst = out + packed_page * pbytes;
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
      if (mode == 2) {
        uint16_t *sd = reinterpret_cast<uint16_t *>(dst + page_scale_off(tiles, groups) +
                                                    size_t(tg) * 32 + p * 4);
        sd[0] = ue8m0_bf16_bits(s0);
        sd[1] = ue8m0_bf16_bits(s1);
      } else if (mode == 3 || mode == 7) {
        uint8_t *sd = dst + page_scale_off(tiles, groups) + routed_gu_scale_offset(g, p);
        sd[0] = s0;
        sd[1] = s1;
      } else if (mode == 4 || mode == 5) {
        uint8_t *sd = dst + page_scale_off(tiles, groups) + routed_down_scale_offset(t, g, p);
        sd[0] = s0;
        sd[1] = s1;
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

// NVFP4 routed pages (moe_m3_abi.h): lossless byte permutations of the checkpoint's packed E2M1
// rows (two codes per byte, low nibble = even K) and E4M3 block scales (one per 16 K).
// Grid-stride loops: each loop index assembles one 32-bit output word, little-endian, from four
// consecutive source bytes, and the loop covers every word of an expert's image exactly once.
// GU: payload [1280 rows][3584 B] (rows [gate 640; up 640]), scales [1280][448]. Page 8 kp + slab
// (K-page kp = 0..27 of 256 K, slab = 0..7) holds 160 rows of its slab: row i < 80 is gate channel
// 80 slab + i; row i >= 80 is up channel 80 slab + (i - 80), payload row 640 + 80 slab + (i - 80).
// Codes [0, 20480): rows 0..127 as [kc 8][row 128][16 B] (K32 column kc, stride 2048 B = the
// consumer's A-descriptor LBO; 8-row core-matrix stride 128 B = its SBO), then rows 128..159 from
// +16384 as [kc-in-group 2][K64 group 4][row 32][16 B]: the remainder rows of the four K64 groups
// stacked into one 128-virtual-row K64 tile (virtual row 32 g + (i - 128)) for the fifth MMA.
// Scales [20480, 23040): one 640-B block per K64 group g; word r holds the four E4M3 scales
// (K blocks 16 kp + 4 g .. + 3) of one row: words 4 l .. 4 l + 3 the rows l, l + 32, l + 64,
// l + 96 (one 16-B load per TMEM lane l), words 128..159 the rows 128..159, one per lane.
__global__ void pack_nvfp4_gu_kernel(const uint8_t *__restrict__ payload,
                                     const uint8_t *__restrict__ scales,
                                     uint8_t *__restrict__ out) {
  constexpr int kRowBytes = kH / 2;
  constexpr uint32_t kWords = kGuPage4PayloadBytes / 4,         // 5120: code words per page
      kPanelWords = (kGuPage4Bytes - kGuPage4PayloadBytes) / 4; // 640: scale words
  constexpr uint32_t kGroupWords = kGuTcGroupScaleBytes / 4;    // 160: scale words per K64 group
  constexpr uint64_t kPerPage = kWords + kPanelWords;           // 5760: words per page
  constexpr int kCh = kGuTcSlabChannels; // 80: gate (and up) channels of one slab
  static_assert(kPanelWords == uint32_t(kGuTcGroups) * kGroupWords && kGroupWords == 160u &&
                    kWords == 8u * kGuTcRows * 4u,
                "GU page words: [kc][row][4 words] codes, [group][128 + 32] scale words");
  const uint64_t total = uint64_t(kGuTcSlabs) * kGuTcPages * kPerPage;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / kPerPage;
    const uint32_t rem = uint32_t(idx - page * kPerPage);
    const int slab = int(page % kGuTcSlabs), kp = int(page / kGuTcSlabs);
    uint8_t *dst = out + page * kGuPage4Bytes;
    const auto src_row = [&](int i) {
      return i < kCh ? kCh * slab + i : kRoutedF + kCh * slab + (i - kCh);
    };
    if (rem < kWords) {
      constexpr uint32_t kT0Words = 8u * 128u * 4u; // 4096: code words of rows 0..127
      const int w = int(rem & 3);
      int i, kc;
      if (rem < kT0Words) {
        i = int((rem >> 2) % 128u);
        kc = int((rem >> 2) / 128u);
      } else {
        // Remainder 16-B unit r2 = 32 cj + rr (remainder words 4 r2 .. + 3): K64 group g = cj % 4,
        // K32 column 2 g + cj / 4, row 128 + rr (virtual row 32 g + rr of the K64 remainder tile).
        const uint32_t r2 = (rem - kT0Words) >> 2;
        const int cj = int(r2 / 32u);
        i = 128 + int(r2 % 32u);
        kc = 2 * (cj % 4) + cj / 4;
      }
      const uint8_t *src =
          payload + size_t(src_row(i)) * kRowBytes + kp * (kGuTcK / 2) + kc * 16 + 4 * w;
      reinterpret_cast<uint32_t *>(dst)[rem] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) |
                                               (uint32_t(src[2]) << 16) | (uint32_t(src[3]) << 24);
    } else {
      const uint32_t s = rem - kWords;
      const int g = int(s / kGroupWords), r = int(s % kGroupWords);
      const int prow = r < 128 ? 32 * (r & 3) + (r >> 2) : 128 + (r - 128); // TMEM lane order
      const uint8_t *src = scales + size_t(src_row(prow)) * kG16 + kp * (kGuTcK / 16) + 4 * g;
      reinterpret_cast<uint32_t *>(dst + kGuPage4PayloadBytes)[s] =
          uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) |
          (uint32_t(src[3]) << 24);
    }
  }
}
// Down: payload [7168 rows][320 B], scales [7168][40]; page p = rows [64 p, 64 p + 64). Item
// 28 g + 2 i + h (sibling g = p % 4, pair i = 0..13, K half h) pairs pa = down_spread_page(g, rank,
// 2 i) and pb = down_spread_page(g, rank, 2 i + 1), the sibling's page order for this rank (owners
// rank + 1 .. rank - 1 first, the local owner block last), over slice columns [320 h, 320 h + 320),
// so a sibling's 28 items are contiguous and the image is specific to rank. Codes [0, 20480): pa's
// then pb's 64 rows as [rb 8][kc 10][row 8][16 B] (K32 column kc, stride 128 B = the consumer's
// A-descriptor LBO; 8-row block rb, stride 1280 B = its SBO), the 16 row blocks forming one M =
// 128 K-major tile. Scales [20480, 23040): one 512-B block per K64 group grp = 0..4 of the half,
// [lane 32][c 4] with word c of lane l = the four E4M3 scales of K blocks 20 h + 4 grp .. + 3 of
// tile row 32 c + l (rows 0..63 pa's, 64..127 pb's), one 16-B load per TMEM lane.
__global__ void pack_nvfp4_down_kernel(const uint8_t *__restrict__ payload,
                                       const uint8_t *__restrict__ scales, int rank,
                                       uint8_t *__restrict__ out) {
  constexpr int kRowBytes = kRoutedF / 2;
  constexpr int kHalfBytes = kDownPageK / 2;                  // 160: code bytes of a row's K half
  constexpr int kHalfBlocks = kDownPageK / 16;                // 20: scale bytes of a row's K half
  constexpr uint32_t kPageWords = kDownPage4PayloadBytes / 4, // 2560: code words per page
      kCodeWords = 2u * kPageWords,                           // 5120: code words per item
      kItemWords = kDownItem4Bytes / 4;                       // 5760: words per item
  constexpr uint32_t kRbWords = kDownTcSbo / 4; // 320: words per 8-row block, [kc 10][row 8][4]
  static_assert(
      kItemWords == kCodeWords + uint32_t(kDownTcGroups) * 128u && kRbWords == 320u &&
          kPageWords == 8u * kRbWords && kHalfBytes * kDownKPages == kRowBytes &&
          kHalfBlocks * kDownKPages == kRoutedFBlocks,
      "Down item words: two pages of [rb 8][kc 10][row 8][4 words] codes, [g 5][lane 32][c 4] "
      "scale words, over one K half of the slice");
  const uint64_t total = uint64_t(4) * kDownItems4PerSlab * kItemWords;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint32_t item = uint32_t(idx / kItemWords);
    const uint32_t rem = uint32_t(idx - uint64_t(item) * kItemWords);
    const int g = int(item) / kDownItems4PerSlab, within = int(item) % kDownItems4PerSlab;
    const int i = within / kDownKPages, h = within % kDownKPages;
    const int pa = down_spread_page(g, rank, 2 * i), pb = down_spread_page(g, rank, 2 * i + 1);
    uint32_t *dst = reinterpret_cast<uint32_t *>(out + size_t(item) * kDownItem4Bytes);
    const uint8_t *src;
    if (rem < kCodeWords) {
      const int row0 = (rem < kPageWords ? pa : pb) * kDownRowsPerPage;
      const uint32_t pw = rem % kPageWords;
      const int rb = int(pw / kRbWords), q = int(pw % kRbWords);
      const int kc = q >> 5, r = (q >> 2) & 7, w = q & 3;
      src = payload + size_t(row0 + 8 * rb + r) * kRowBytes + h * kHalfBytes + kc * 16 + 4 * w;
    } else {
      const uint32_t sw = rem - kCodeWords;
      const int grp = int(sw / 128u), lane = int((sw >> 2) & 31u), c = int(sw & 3u);
      const int row = (c < 2 ? pa : pb) * kDownRowsPerPage + 32 * (c & 1) + lane;
      src = scales + size_t(row) * kRoutedFBlocks + h * kHalfBlocks + 4 * grp;
    }
    dst[rem] = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16) |
               (uint32_t(src[3]) << 24);
  }
}

} // namespace
} // namespace m3moe

extern "C" {

int m3moe_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K,
                           int rows_per_page, int k_per_page, int mode, void *out,
                           cudaStream_t stream) {
  if (rows % 16 || K % 32 || rows_per_page % 16 || k_per_page % 32 || K % k_per_page)
    return -2;
  if ((mode == 0 || mode == 4 || mode == 5) && rows % rows_per_page)
    return -3;
  if (((mode >= 1 && mode <= 3) || mode == 7) && (rows_per_page != 16 || rows % 16))
    return -4;
  if (mode == 3 && (rows % 64 || (K / k_per_page) % 2))
    return -5;
  if (mode == 4 &&
      ((rows / rows_per_page) % 4 || ((rows / rows_per_page / 4) * (K / k_per_page)) % 2))
    return -6;
  if ((mode == 3 || mode == 7) && (rows_per_page != 16 || k_per_page != 1792))
    return -7;
  if (mode == 7 && rows % 64)
    return -9;
  if ((mode == 4 || mode == 5) && (rows_per_page != 64 || k_per_page != 320))
    return -8;
  const int half_rows = rows / 2;
  m3moe::pack_mxfp8_kernel<<<1024, 256, 0, stream>>>(
      static_cast<const uint8_t *>(payload), static_cast<const uint8_t *>(scales), rows, K,
      rows_per_page, k_per_page, mode, half_rows, static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}
int m3moe_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                          cudaStream_t stream) {
  if (rows % 16 || K % k_per_page || k_per_page % 16)
    return -2;
  m3moe::pack_bf16_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint16_t *>(w), rows, K,
                                                    k_per_page, static_cast<uint16_t *>(out));
  return int(cudaGetLastError());
}
int m3moe_pack_nvfp4_gu_pages(const void *payload, const void *scales, void *out,
                              cudaStream_t stream) {
  m3moe::pack_nvfp4_gu_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t *>(payload),
                                                        static_cast<const uint8_t *>(scales),
                                                        static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}
int m3moe_pack_nvfp4_down_pages(const void *payload, const void *scales, int rank, void *out,
                                cudaStream_t stream) {
  if (rank < 0 || rank >= m3moe::kWorld)
    return -10;
  m3moe::pack_nvfp4_down_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint8_t *>(payload),
                                                          static_cast<const uint8_t *>(scales),
                                                          rank, static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}

// ---- Expert-image sizes and whole-layer packers (MoeArgsMx::*_pages buffers) -------------------
size_t m3moe_router_pages_bytes() { return m3moe::kRouterPagesBytes; }
// MXFP8 routed experts: `experts` routed slots followed by the shared expert's slot.
size_t m3moe_gu_pages_bytes(int experts) { return size_t(experts + 1) * m3moe::kGuExpertBytes; }
size_t m3moe_down_pages_bytes(int experts) { return size_t(experts + 1) * m3moe::kDownExpertBytes; }
size_t m3moe_gu_pages4_bytes() { return size_t(m3moe::kExperts) * m3moe::kGuExpert4Bytes; }
size_t m3moe_down_pages4_bytes() { return size_t(m3moe::kExperts) * m3moe::kDownExpert4Bytes; }
size_t m3moe_shared_gu_bytes() { return m3moe::kGuExpertBytes; }
size_t m3moe_shared_down_bytes() { return m3moe::kDownExpertBytes; }

// NVFP4 routed experts 0..383: gate_up [384][1280][3584], scales [384][1280][448];
// down [384][7168][320], scales [384][7168][40].
int m3moe_pack_gu4(const void *payload, const void *scales, void *gu_pages, cudaStream_t stream) {
  using namespace m3moe;
  for (int e = 0; e < kExperts; ++e) {
    const int rc = m3moe_pack_nvfp4_gu_pages(
        static_cast<const uint8_t *>(payload) + size_t(e) * kRoutedGateUpRows * (kH / 2),
        static_cast<const uint8_t *>(scales) + size_t(e) * kRoutedGateUpRows * kG16,
        static_cast<uint8_t *>(gu_pages) + size_t(e) * kGuExpert4Bytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
// The down pages of each expert go out in this rank's Down page order, down_spread_page(g, rank, k)
// (the other owners' pages first, the rank's own block last), so a buffer packed for one rank
// serves that rank only; the packer rejects a rank outside 0..7.
int m3moe_pack_down4(const void *payload, const void *scales, int rank, void *down_pages,
                     cudaStream_t stream) {
  using namespace m3moe;
  for (int e = 0; e < kExperts; ++e) {
    const int rc = m3moe_pack_nvfp4_down_pages(
        static_cast<const uint8_t *>(payload) + size_t(e) * kH * (kRoutedF / 2),
        static_cast<const uint8_t *>(scales) + size_t(e) * kH * kRoutedFBlocks, rank,
        static_cast<uint8_t *>(down_pages) + size_t(e) * kDownExpert4Bytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
// The shared expert's MXFP8 pages into a one-slot buffer (packer modes 1 / 0; the Down as K320
// half pages).
int m3moe_pack_shared(const void *gu, const void *gu_scales, const void *down,
                      const void *down_scales, void *sh_gu, void *sh_down, cudaStream_t stream) {
  using namespace m3moe;
  int rc = m3moe_pack_mxfp8_pages(gu, gu_scales, kRoutedGateUpRows, kH, 16, kGuPageK,
                                  kSharedGuPackMode, sh_gu, stream);
  if (!rc)
    rc = m3moe_pack_mxfp8_pages(down, down_scales, kH, kRoutedF, kDownRowsPerPage, kDownPageK,
                                kSharedDownPackMode, sh_down, stream);
  return rc;
}

int m3moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream) {
  return m3moe_pack_bf16_pages(router_bf16, m3moe::kExperts, m3moe::kH, m3moe::kRouterPageK,
                               router_pages, stream);
}

// MXFP8 experts n of [n][1280][7168] (+ scales [n][1280][224]) into slots slot0 .. slot0 + n - 1 of
// a gu_pages buffer; shared != 0 packs them in the shared expert's page order (mode 1), otherwise
// in the routed order (mode 7).
int m3moe_pack_gu(const void *payload, const void *scales, int n, int slot0, int shared,
                  void *gu_pages, cudaStream_t stream) {
  using namespace m3moe;
  const int mode = shared ? kSharedGuPackMode : kRoutedGuPackMode;
  for (int i = 0; i < n; ++i) {
    const int rc = m3moe_pack_mxfp8_pages(
        static_cast<const uint8_t *>(payload) + size_t(i) * kRoutedGateUpRows * kH,
        static_cast<const uint8_t *>(scales) + size_t(i) * kRoutedGateUpRows * kG,
        kRoutedGateUpRows, kH, 16, kGuPageK, mode,
        static_cast<uint8_t *>(gu_pages) + size_t(slot0 + i) * kGuExpertBytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
// MXFP8 down [n][7168][640] (+ scales [n][7168][20]) as K320 half pages (modes 5 / 0).
int m3moe_pack_down(const void *payload, const void *scales, int n, int slot0, int shared,
                    void *down_pages, cudaStream_t stream) {
  using namespace m3moe;
  const int mode = shared ? kSharedDownPackMode : kRoutedDownPackMode;
  for (int i = 0; i < n; ++i) {
    const int rc = m3moe_pack_mxfp8_pages(
        static_cast<const uint8_t *>(payload) + size_t(i) * kH * kRoutedF,
        static_cast<const uint8_t *>(scales) + size_t(i) * kH * kRoutedFGroups, kH, kRoutedF,
        kDownRowsPerPage, kDownPageK, mode,
        static_cast<uint8_t *>(down_pages) + size_t(slot0 + i) * kDownExpertBytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
}
